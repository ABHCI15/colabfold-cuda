// MSA Pairformer (msap) and ESMFold2's MSA encoder (ef2/src/msa.cuh) for training. They share their
// module set - the pair-weighted averaging without a key mask, the SwiGLU transition, the pair-only pairformer block
// (grad/af3.cuh) - and differ in their outer product:
//
//   MSA Pairformer's query-biased OPM (msap.cu's qOpmF32):
//     nm = LN(m); q = nm[query rows] Wq, k = nm Wk (256 = two halves of 128, each LayerNormed, one scale for both);
//     raw_t[s] = mean_l q_t[l] . k_t[s, l] / sqrt(128);  lambda = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init;
//     w = softmax_s(raw_0 - lambda raw_1);  P = sum_s (w_s + 1e-32) a_s (x) b_s / (sum w + 1e-32);  a, b = nm Wl, nm Wr
//     pair += SwiGLU(P Wp + bp)   (the gate the first half)
//   ESMFold2's: one projection [Cm, 2H] split blocked, times the mask, Wout + b over max(count, 1) (pair.cuh's Opm,
//     fused and countClamp)
#pragma once
#include <algorithm>
#include "af3.cuh"

namespace grad {
namespace msap {

// ---------------------------------------------------------------- deterministic partial-sum helper & C=464 register LN backward
__global__ void sumPartsMsapK(real* dst, const real* part, int parts, int M, int ld, int off) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  real s = 0;
  for (int b = 0; b < parts; ++b) s += part[(size_t)b * ld + off + m];
  dst[m] += s;
}
inline void addPartsMsap(real* dst, const real* part, int parts, int M, int ld = 0, int off = 0) {
  if (!dst || !parts || !M) return;
  if (!ld) ld = M;
  sumPartsMsapK<<<blocks(M), 256, 0, STREAM>>>(dst, part, parts, M, ld, off);
}

// MSA Pairformer's MSA width is 464 = 14 * 32 + 16 (not a multiple of 32, so ops.cuh's LNREG misses it):
// 15 channels per lane in registers, one CTA reduction into block partials, zero atomics
template <class X = real, class DY = real>
__global__ void msapLnBwd464K(const X* __restrict__ x, const DY* __restrict__ dy, const real* __restrict__ g,
                              const real* __restrict__ mean, const real* __restrict__ rstd, real* __restrict__ dx,
                              real* __restrict__ part, size_t rows, bool accumulate) {
  constexpr int C = 464, N = 15;
  __shared__ real sh[8][C];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  real pg[N], pb[N];
#pragma unroll
  for (int k = 0; k < N; ++k) pg[k] = pb[k] = 0;
  for (size_t r = (size_t)blockIdx.x * 8 + warp; r < rows; r += (size_t)gridDim.x * 8) {
    const X* xr = x + r * C;
    const DY* dr = dy + r * C;
    const real mu = mean ? mean[r] : (real)0, rs = rstd[r];
    real xh[N], dh[N], s1 = 0, s2 = 0;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      int c = lane + 32 * k;
      if (c < C) {
        real xv = (ldr(xr + c) - mu) * rs, dv = ldr(dr + c), gv = g ? g[c] : (real)1;
        xh[k] = xv; dh[k] = dv * gv;
        s1 += dh[k]; s2 += dh[k] * xv;
        pg[k] += dv * xv; pb[k] += dv;
      } else {
        xh[k] = 0; dh[k] = 0;
      }
    }
    for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
    s1 /= C; s2 /= C;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      int c = lane + 32 * k;
      if (c < C) {
        real v = rs * (dh[k] - s1 - xh[k] * s2);
        dx[r * C + c] = accumulate ? dx[r * C + c] + v : v;
      }
    }
  }
  if (!part) return;
#pragma unroll
  for (int k = 0; k < N; ++k) { int c = lane + 32 * k; if (c < C) sh[warp][c] = pg[k]; }
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += 256) {
    real a = 0;
    for (int w = 0; w < 8; ++w) a += sh[w][c];
    part[(size_t)blockIdx.x * 2 * C + c] = a;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < N; ++k) { int c = lane + 32 * k; if (c < C) sh[warp][c] = pb[k]; }
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += 256) {
    real b = 0;
    for (int w = 0; w < 8; ++w) b += sh[w][c];
    part[(size_t)blockIdx.x * 2 * C + C + c] = b;
  }
}
template <class DY>
inline void msapLnBackward(LayerNorm& ln, const LnSave& s, const DY* dy, real* dx, size_t rows, bool accumulate) {
  if (ln.C == 464 && rows > 0) {
    Scratch sc;
    unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 8), 512);
    bool wantP = ln.g.g || ln.b.g;
    real* part = wantP ? ARENA.get((size_t)gr * 2 * 464) : nullptr;
#ifndef GRAD_F64
    if (s.xb) {
      msapLnBwd464K<bf, DY><<<gr, 256, 0, STREAM>>>(static_cast<const bf*>(s.xb), dy, ln.g.w, nullptr, s.rstd, dx, part, rows, accumulate);
    } else
#endif
    {
      msapLnBwd464K<real, DY><<<gr, 256, 0, STREAM>>>(s.x, dy, ln.g.w, s.mean, s.rstd, dx, part, rows, accumulate);
    }
    if (wantP) {
      addPartsMsap(ln.g.g, part, (int)gr, 464, 928, 0);
      addPartsMsap(ln.b.g, part, (int)gr, 464, 928, 464);
    }
    return;
  }
  lnBackward(ln, s, dy, dx, rows, accumulate);
}

// GatedTransition using msapLnBackward (and save=false for checkpointed model forwards)
inline af3::GtSave msapGtForward(const af3::GatedTransition& t, const real* x, real* out, size_t rows, real beta, bool save = true) {
  if (af3::gtChunkRows(t, rows) < rows) return af3::gtForwardChunked(t, x, out, rows, beta);
#ifndef GRAD_F64
  if (BF16) {
    af3::GtSave s{}; s.rows = rows;
    if (!save) {
      Scratch sc;
      bf* xb = bfGet(rows * t.C); lnForward(t.ln, x, xb, rows, false);
      bf* hb = bfGet(rows * 2 * t.F); linearFwdBf(t.t1, xb, hb, rows);
      bf* gb = bfGet(rows * t.F); swigluBf(hb, gb, rows, t.F);
      linearFwdBf(t.t2, gb, out, rows, (float)beta);
      return s;
    }
    bf* xb = bfGet(rows * t.C);
    s.ln = lnForward(t.ln, x, xb, rows, true);
    bf* hb = bfGet(rows * 2 * t.F);
    linearFwdBf(t.t1, xb, hb, rows);
    bf* gb = bfGet(rows * t.F);
    swigluBf(hb, gb, rows, t.F);
    linearFwdBf(t.t2, gb, out, rows, (float)beta);
    s.xb = xb; s.hb = hb; s.gb = gb;
    return s;
  }
#endif
  if (!save) {
    Scratch sc;
    af3::GtSave s{}; s.rows = rows;
    real* xn = ARENA.get(rows * t.C); lnForward(t.ln, x, xn, rows);
    real* h = ARENA.get(rows * 2 * t.F); t.t1.forward(xn, h, rows);
    real* g = ARENA.get(rows * t.F); swigluK<<<blocks(rows * t.F), 256, 0, STREAM>>>(h, g, rows, t.F);
    t.t2.forward(g, out, rows, beta);
    return s;
  }
  return af3::gtForward(t, x, out, rows, beta);
}
inline void msapGtBackward(af3::GatedTransition& t, const af3::GtSave& s, const real* dout, real* dx) {
  if (s.x) { af3::gtBackward(t, s, dout, dx); return; }
  Scratch sc;
  const size_t rows = s.rows;
#ifndef GRAD_F64
  if (s.xb) {
    const bf *xb = static_cast<const bf*>(s.xb), *hb = static_cast<const bf*>(s.hb), *gb = static_cast<const bf*>(s.gb);
    const bf* db = toBf(dout, rows * t.C);
    bf* dg = bfGet(rows * t.F); linearBwdBf(t.t2, gb, db, dg, rows);
    bf* dh = bfGet(rows * 2 * t.F); swigluBwdBf(hb, dg, dh, rows, t.F);
    bf* dxn = bfGet(rows * t.C); linearBwdBf(t.t1, xb, dh, dxn, rows);
    msapLnBackward(t.ln, s.ln, dxn, dx, rows, true);
    return;
  }
#endif
  real* g = ARENA.get(rows * t.F);
  swigluK<<<blocks(rows * t.F), 256, 0, STREAM>>>(s.h, g, rows, t.F);
  real* dg = ARENA.get(rows * t.F); t.t2.backward(g, dout, dg, rows);
  real* dh = ARENA.get(rows * 2 * t.F); swigluBwdK<<<blocks(rows * t.F), 256, 0, STREAM>>>(s.h, dg, dh, rows, t.F);
  real* dxn = ARENA.get(rows * t.C); t.t1.backward(s.xn, dh, dxn, rows);
  msapLnBackward(t.ln, s.ln, dxn, dx, rows, true);
}

// ---------------------------------------------------------------- packed input-major linears (FP32 / FP64)
__global__ void pack2LinK(const real* w0, const real* w1, real* W, int K, int N0, int N1) {
  const int Nt = N0 + N1;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  int c = (int)(i % Nt), k = (int)(i / Nt);
  W[i] = c < N0 ? w0[(size_t)k * N0 + c] : w1[(size_t)k * N1 + (c - N0)];
}
__global__ void unpack2LinGradK(const real* dW, real* g0, real* g1, int K, int N0, int N1) {
  const int Nt = N0 + N1;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  int c = (int)(i % Nt), k = (int)(i / Nt);
  if (c < N0) { if (g0) g0[(size_t)k * N0 + c] += dW[i]; }
  else { if (g1) g1[(size_t)k * N1 + (c - N0)] += dW[i]; }
}
__global__ void pack3LinK(const real* w0, const real* w1, const real* w2, real* W, int K, int N0, int N1, int N2) {
  const int Nt = N0 + N1 + N2;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  int c = (int)(i % Nt), k = (int)(i / Nt);
  W[i] = c < N0 ? w0[(size_t)k * N0 + c]
       : c < N0 + N1 ? w1[(size_t)k * N1 + (c - N0)]
       : w2[(size_t)k * N2 + (c - N0 - N1)];
}
__global__ void unpack3LinGradK(const real* dW, real* g0, real* g1, real* g2, int K, int N0, int N1, int N2) {
  const int Nt = N0 + N1 + N2;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  int c = (int)(i % Nt), k = (int)(i / Nt);
  if (c < N0) { if (g0) g0[(size_t)k * N0 + c] += dW[i]; }
  else if (c < N0 + N1) { if (g1) g1[(size_t)k * N1 + (c - N0)] += dW[i]; }
  else { if (g2) g2[(size_t)k * N2 + (c - N0 - N1)] += dW[i]; }
}

// ---------------------------------------------------------------- fast no-mask PWA (FP32 / FP64 & BF16 Tensor Cores)
__global__ void pwaSoftmaxNoMaskK(const real* flat, real* w, int n, int H) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * n) return;
  int h = (int)(row / n), i = (int)(row % n);
  real* wr = w + row * n;
  real mx = -INFINITY;
  for (int j = lane; j < n; j += 32) { real v = flat[((size_t)i * n + j) * H + h]; wr[j] = v; mx = fmax(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
  real sum = 0;
  for (int j = lane; j < n; j += 32) { real e = exp(wr[j] - mx); wr[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  for (int j = lane; j < n; j += 32) wr[j] /= sum;
}
template <class T>
__global__ void pwaSplitGateK(const T* vg, T* vh, T* g, int S, int n, int H, int D) {
  const int HD = H * D;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * HD) return;
  int d = (int)(t % D); size_t r = t / D; int h = (int)(r % H); r /= H; int j = (int)(r % n); int s = (int)(r / n);
  size_t row = (size_t)s * n + j, col = (size_t)h * D + d;
  vh[(((size_t)h * n + j) * S + s) * D + d] = vg[row * 2 * HD + col];
  real gp = ldr(vg + row * 2 * HD + HD + col);
  str(g + t, (real)1 / ((real)1 + exp(-gp)));
}
template <class T>
__global__ void pwaJoinGateK(const T* oh, const T* g, T* og, int S, int n, int H, int D) {
  const int HD = H * D;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * HD) return;
  int d = (int)(t % D); size_t r = t / D; int h = (int)(r % H); r /= H; int j = (int)(r % n); int s = (int)(r / n);
  real ov = ldr(oh + (((size_t)h * n + j) * S + s) * D + d), gv = ldr(g + t);
  str(og + t, ov * gv);
}
template <class T>
__global__ void pwaGateSplitBwdK(const T* dog, const T* oh, const T* g, T* doh, T* dvg, int S, int n, int H, int D) {
  const int HD = H * D;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * HD) return;
  int d = (int)(t % D); size_t r = t / D; int h = (int)(r % H); r /= H; int j = (int)(r % n); int s = (int)(r / n);
  size_t q = (((size_t)h * n + j) * S + s) * D + d;
  size_t row = (size_t)s * n + j, col = (size_t)h * D + d;
  real dy = ldr(dog + t), ov = ldr(oh + q), sig = ldr(g + t);
  str(doh + q, dy * sig);
  str(dvg + row * 2 * HD + HD + col, dy * ov * sig * ((real)1 - sig));
}
template <class T>
__global__ void pwaJoinVGradK(const T* dvh, T* dvg, int S, int n, int H, int D) {
  const int HD = H * D;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * HD) return;
  int d = (int)(t % D); size_t r = t / D; int h = (int)(r % H); r /= H; int j = (int)(r % n); int s = (int)(r / n);
  dvg[((size_t)s * n + j) * 2 * HD + (size_t)h * D + d] = dvh[(((size_t)h * n + j) * S + s) * D + d];
}
#ifndef GRAD_F64
__global__ void pwaSoftmaxNoMaskBfK(const float* flat, float* w, bf* wb, int n, int H) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * n) return;
  int h = (int)(row / n), i = (int)(row % n);
  float* wr = w + row * n;
  bf* wbr = wb + row * n;
  float mx = -INFINITY;
  for (int j = lane; j < n; j += 32) { float v = flat[((size_t)i * n + j) * H + h]; wr[j] = v; mx = fmaxf(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
  for (int j = lane; j < n; j += 32) { float e = expf(wr[j] - mx); wr[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  for (int j = lane; j < n; j += 32) { float p = wr[j] / sum; wr[j] = p; wbr[j] = __float2bfloat16(p); }
}

// Fused pairNorm (Cz=256) + pairLogits (H=8) directly into [H, n, n], eliminating s.pn / dpn [n^2, 256] and both GEMMs
__global__ void pwaPairLnLogitsFwd256x8K(const float* __restrict__ pair, const float* __restrict__ g,
                                         const float* __restrict__ b, const float* __restrict__ wLogits,
                                         float* __restrict__ wOut, float* __restrict__ mean, float* __restrict__ rstd,
                                         bf* __restrict__ xb, size_t rows, float eps) {
  constexpr int C = 256, H = 8, TR = 32;
  __shared__ float Ws[H][C];
  __shared__ float nbS[H][TR + 1];
  for (int i = threadIdx.x; i < H * C; i += 256) Ws[i % H][i / H] = wLogits[i];
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float gg[8], bb[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    gg[k] = g ? g[lane + 32 * k] : 1.f;
    bb[k] = b ? b[lane + 32 * k] : 0.f;
  }
  const size_t t0 = (size_t)blockIdx.x * TR;
  for (int j = warp; j < TR; j += 8) {
    const size_t r = t0 + (size_t)j;
    if (r >= rows) continue;
    const float* xr = pair + r * C;
    float xv[8], s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { xv[k] = xr[lane + 32 * k]; s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mu = s / C;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { float d = xv[k] - mu; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    const float rs = rsqrtf(v / C + eps);
    if (lane == 0) {
      if (mean) mean[r] = mu;
      if (rstd) rstd[r] = rs;
    }
    float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h) acc[h] = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = lane + 32 * k;
      const float yv = (xv[k] - mu) * rs * gg[k] + bb[k];
      if (xb) xb[r * C + c] = __float2bfloat16(xv[k] - mu);
#pragma unroll
      for (int h = 0; h < H; ++h) acc[h] += yv * Ws[h][c];
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
      float sum = acc[h];
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      if (lane == 0) nbS[h][j] = sum;
    }
  }
  __syncthreads();
  const size_t r = t0 + (size_t)lane;
  if (r < rows && warp < H) wOut[(size_t)warp * rows + r] = nbS[warp][lane];
}
__global__ void pwaSoftmaxInPlaceK(float* w, bf* wb, int n, int H) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * n) return;
  float* wr = w + row * n;
  bf* wbr = wb ? wb + row * n : nullptr;
  float mx = -INFINITY;
  for (int j = lane; j < n; j += 32) mx = fmaxf(mx, wr[j]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
  for (int j = lane; j < n; j += 32) { float e = expf(wr[j] - mx); wr[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  for (int j = lane; j < n; j += 32) {
    float p = wr[j] / sum;
    wr[j] = p;
    if (wbr) wbr[j] = __float2bfloat16(p);
  }
}
__global__ void pwaWeightsBwdInPlaceK(float* dw, const float* w, int n, int H) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * n) return;
  float* d = dw + row * n;
  const float* p = w + row * n;
  float s = 0.f;
  for (int j = lane; j < n; j += 32) s += d[j] * p[j];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  for (int j = lane; j < n; j += 32) d[j] = p[j] * (d[j] - s);
}
template <class X>
__global__ void pwaPairLnLogitsBwd256x8K(const X* __restrict__ x, const float* __restrict__ g,
                                         const float* __restrict__ b, const float* __restrict__ wLogits,
                                         const float* __restrict__ mean, const float* __restrict__ rstd,
                                         const float* __restrict__ dnb, float* __restrict__ dpair,
                                         float* __restrict__ part, size_t rows) {
  constexpr int C = 256, H = 8, TR = 64;
  __shared__ float Ws[H][C], Gs[C], Bs[C];
  __shared__ float nbS[H][TR];
  __shared__ float sh[8][C];
  for (int i = threadIdx.x; i < H * C; i += 256) Ws[i % H][i / H] = wLogits[i];
  Gs[threadIdx.x] = g ? g[threadIdx.x] : 1.f;
  Bs[threadIdx.x] = b ? b[threadIdx.x] : 0.f;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float pg[8], pb[8], pw[8][H];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    pg[k] = pb[k] = 0.f;
#pragma unroll
    for (int h = 0; h < H; ++h) pw[k][h] = 0.f;
  }
  const size_t nTiles = (rows + TR - 1) / TR;
  const size_t per = (nTiles + gridDim.x - 1) / gridDim.x;
  const size_t r0 = (size_t)blockIdx.x * per * TR;
  const size_t r1 = r0 + per * TR < rows ? r0 + per * TR : rows;
  for (size_t t0 = r0; t0 < r1; t0 += TR) {
    __syncthreads();
    for (int i = threadIdx.x; i < H * TR; i += 256) {
      int h = i / TR, j = i % TR;
      nbS[h][j] = (t0 + (size_t)j < r1) ? dnb[(size_t)h * rows + t0 + (size_t)j] : 0.f;
    }
    __syncthreads();
    for (int j = warp; j < TR && t0 + (size_t)j < r1; j += 8) {
      const size_t r = t0 + (size_t)j;
      float nb[H];
#pragma unroll
      for (int h = 0; h < H; ++h) nb[h] = nbS[h][j];
      const X* xr = x + r * C;
      const float mu = mean ? mean[r] : 0.f, rs = rstd[r];
      float xh[8], dh[8], s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int c = lane + 32 * k;
        const float xv = (ldr(xr + c) - mu) * rs;
        const float y = xv * Gs[c] + Bs[c];
        float dv = 0.f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
          dv += nb[h] * Ws[h][c];
          pw[k][h] += y * nb[h];
        }
        xh[k] = xv;
        dh[k] = dv * Gs[c];
        s1 += dh[k];
        s2 += dh[k] * xv;
        pg[k] += dv * xv;
        pb[k] += dv;
      }
      for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
      s1 /= C; s2 /= C;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int c = lane + 32 * k;
        dpair[r * C + c] += rs * (dh[k] - s1 - xh[k] * s2);
      }
    }
  }
  if (!part) return;
  float* dst = part + (size_t)blockIdx.x * 2560;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) sh[warp][lane + 32 * k] = pg[k];
  __syncthreads();
  {
    float a = 0.f;
    for (int w = 0; w < 8; ++w) a += sh[w][threadIdx.x];
    dst[threadIdx.x] = a;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) sh[warp][lane + 32 * k] = pb[k];
  __syncthreads();
  {
    float a = 0.f;
    for (int w = 0; w < 8; ++w) a += sh[w][threadIdx.x];
    dst[C + threadIdx.x] = a;
  }
#pragma unroll
  for (int h = 0; h < H; ++h) {
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) sh[warp][lane + 32 * k] = pw[k][h];
    __syncthreads();
    float a = 0.f;
    for (int w = 0; w < 8; ++w) a += sh[w][threadIdx.x];
    dst[2 * C + threadIdx.x * H + h] = a;
  }
}
#endif

inline bool msapPwaFastFits(const af3::Pwa& a) {
  return a.noKeyMask && !a.chaiMask && !a.logits.hasBias && !a.v.hasBias && !a.gate.hasBias && !a.out.hasBias &&
         !a.v.trans && !a.gate.trans && !a.logits.trans;
}
inline af3::PwaSave msapPwaForward(const af3::Pwa& a, const real* msa, const real* msaMask, const real* pair,
                                   real* msaOut, int S, int n, bool save, bool& wasBf) {
  wasBf = false;
  if (!msapPwaFastFits(a)) return af3::pwaForward(a, msa, msaMask, nullptr, pair, msaOut, S, n);
  const size_t rows = (size_t)S * n, nn = (size_t)n * n;
  const int HD = a.H * a.D, SD = S * a.D;
  af3::PwaSave s{}; s.S = S; s.n = n;
#ifndef GRAD_F64
  const bool fusedPair = (a.Cz == 256 && a.H == 8);
  if (BF16) {
    wasBf = true;
    if (!save) {
      Scratch sc;
      bf* xn = bfGet(rows * a.Cm);
      lnForward(a.ln, msa, xn, rows, false);
      float* w = ARENA.get((size_t)a.H * nn);
      bf* wb = bfGet((size_t)a.H * nn);
      if (fusedPair) {
        pwaPairLnLogitsFwd256x8K<<<(unsigned)((nn + 31) / 32), 256, 0, STREAM>>>(pair, a.pn.g.w, a.pn.b.w, a.logits.w.w,
                                                                                 w, nullptr, nullptr, nullptr, nn, a.pn.eps);
        pwaSoftmaxInPlaceK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(w, wb, n, a.H);
      } else {
        bf* pn = bfGet(nn * a.Cz);
        float* flat = ARENA.get(nn * a.H);
        lnForward(a.pn, pair, pn, nn, false);
        linearFwdBf(a.logits, pn, flat, nn);
        pwaSoftmaxNoMaskBfK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(flat, w, wb, n, a.H);
      }
      const Linear* roles[2] = {&a.v, &a.gate};
      bf* Wvg = packLinears(roles, 2, nullptr);
      bf *vg = bfGet(rows * 2 * HD), *vh = bfGet(rows * HD), *oh = bfGet(rows * HD), *g = bfGet(rows * HD), *og = bfGet(rows * HD);
      mmBf(xn, Wvg, vg, (int)rows, a.Cm, 2 * HD);
      pwaSplitGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(vg, vh, g, S, n, a.H, a.D);
      bmmBf(false, false, n, SD, n, wb, (long long)nn, vh, (long long)n * SD, oh, (long long)n * SD, a.H);
      pwaJoinGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(oh, g, og, S, n, a.H, a.D);
      linearFwdBf(a.out, og, msaOut, rows, 1.f);
      return s;
    }
    bf* xn = bfGet(rows * a.Cm);
    s.ln = lnForward(a.ln, msa, xn, rows, true);
    const size_t nw = (size_t)a.H * nn;
    s.w = ARENA.get(nw + (nw + 1) / 2);
    bf* wb = reinterpret_cast<bf*>(s.w + nw);
    bf* pn = nullptr;
    if (fusedPair) {
      bf* pxb = bfGet(nn * 256);
      s.lp = {nullptr, nullptr, ARENA.get(nn), pxb};
      pwaPairLnLogitsFwd256x8K<<<(unsigned)((nn + 31) / 32), 256, 0, STREAM>>>(pair, a.pn.g.w, a.pn.b.w, a.logits.w.w,
                                                                               s.w, nullptr, s.lp.rstd, pxb, nn, a.pn.eps);
      pwaSoftmaxInPlaceK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(s.w, wb, n, a.H);
    } else {
      pn = bfGet(nn * a.Cz);
      s.lp = lnForward(a.pn, pair, pn, nn, true);
      Scratch sc;
      float* flat = ARENA.get(nn * a.H);
      linearFwdBf(a.logits, pn, flat, nn);
      pwaSoftmaxNoMaskBfK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(flat, s.w, wb, n, a.H);
    }
    const Linear* roles[2] = {&a.v, &a.gate};
    bf *vh = bfGet(rows * HD), *oh = bfGet(rows * HD), *g = bfGet(rows * HD);
    bf* ogW = bfGet(rows * HD + (size_t)a.Cm * 2 * HD);
    bf *og = ogW, *Wvg = ogW + rows * HD;
    {
      const Pack4 pk = pack4(roles, 2);
      packLinK<<<blocks((size_t)a.Cm * 2 * HD), 256, 0, STREAM>>>(pk, Wvg, nullptr, a.Cm, false);
      Scratch sc;
      bf* vg = bfGet(rows * 2 * HD);
      mmBf(xn, Wvg, vg, (int)rows, a.Cm, 2 * HD);
      pwaSplitGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(vg, vh, g, S, n, a.H, a.D);
    }
    bmmBf(false, false, n, SD, n, wb, (long long)nn, vh, (long long)n * SD, oh, (long long)n * SD, a.H);
    pwaJoinGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(oh, g, og, S, n, a.H, a.D);
    linearFwdBf(a.out, og, msaOut, rows, 1.f);
    s.xn = reinterpret_cast<real*>(xn); s.pn = reinterpret_cast<real*>(pn);
    s.vh = reinterpret_cast<real*>(vh); s.oh = reinterpret_cast<real*>(oh);
    s.g = reinterpret_cast<real*>(g); s.km = reinterpret_cast<real*>(ogW);
    return s;
  }
#endif
  if (!save) {
    Scratch sc;
    real *xn = ARENA.get(rows * a.Cm), *w = ARENA.get((size_t)a.H * nn);
    lnForward(a.ln, msa, xn, rows);
#ifndef GRAD_F64
    if (fusedPair) {
      pwaPairLnLogitsFwd256x8K<<<(unsigned)((nn + 31) / 32), 256, 0, STREAM>>>(pair, a.pn.g.w, a.pn.b.w, a.logits.w.w,
                                                                               w, nullptr, nullptr, nullptr, nn, a.pn.eps);
      pwaSoftmaxInPlaceK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(w, nullptr, n, a.H);
    } else
#endif
    {
      real *pn = ARENA.get(nn * a.Cz), *flat = ARENA.get(nn * a.H);
      lnForward(a.pn, pair, pn, nn);
      a.logits.forward(pn, flat, nn);
      pwaSoftmaxNoMaskK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(flat, w, n, a.H);
    }
    real *Wvg = ARENA.get((size_t)a.Cm * 2 * HD), *vg = ARENA.get(rows * 2 * HD);
    pack2LinK<<<blocks((size_t)a.Cm * 2 * HD), 256, 0, STREAM>>>(a.v.w.w, a.gate.w.w, Wvg, a.Cm, HD, HD);
    mm(xn, Wvg, vg, (int)rows, a.Cm, 2 * HD);
    real *vh = ARENA.get(rows * HD), *oh = ARENA.get(rows * HD), *g = ARENA.get(rows * HD), *og = ARENA.get(rows * HD);
    pwaSplitGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(vg, vh, g, S, n, a.H, a.D);
    bmm(false, false, n, SD, n, w, (long long)nn, vh, (long long)n * SD, oh, (long long)n * SD, a.H);
    pwaJoinGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(oh, g, og, S, n, a.H, a.D);
    a.out.forward(og, msaOut, rows, 1);
    return s;
  }
  s.xn = ARENA.get(rows * a.Cm); s.ln = lnForward(a.ln, msa, s.xn, rows);
  s.w = ARENA.get((size_t)a.H * nn);
#ifndef GRAD_F64
  if (fusedPair) {
    s.pn = nullptr;
    s.lp = {pair, ARENA.get(nn), ARENA.get(nn), nullptr};
    pwaPairLnLogitsFwd256x8K<<<(unsigned)((nn + 31) / 32), 256, 0, STREAM>>>(pair, a.pn.g.w, a.pn.b.w, a.logits.w.w,
                                                                             s.w, s.lp.mean, s.lp.rstd, nullptr, nn, a.pn.eps);
    pwaSoftmaxInPlaceK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(s.w, nullptr, n, a.H);
  } else
#endif
  {
    s.pn = ARENA.get(nn * a.Cz); s.lp = lnForward(a.pn, pair, s.pn, nn);
    Scratch sc;
    real* flat = ARENA.get(nn * a.H);
    a.logits.forward(s.pn, flat, nn);
    pwaSoftmaxNoMaskK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(flat, s.w, n, a.H);
  }
  s.vh = ARENA.get(rows * HD); s.oh = ARENA.get(rows * HD); s.g = ARENA.get(rows * HD);
  s.km = ARENA.get(rows * HD + (size_t)a.Cm * 2 * HD);
  real *og = s.km, *Wvg = s.km + rows * HD;
  pack2LinK<<<blocks((size_t)a.Cm * 2 * HD), 256, 0, STREAM>>>(a.v.w.w, a.gate.w.w, Wvg, a.Cm, HD, HD);
  {
    Scratch sc;
    real* vg = ARENA.get(rows * 2 * HD);
    mm(s.xn, Wvg, vg, (int)rows, a.Cm, 2 * HD);
    pwaSplitGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(vg, s.vh, s.g, S, n, a.H, a.D);
  }
  bmm(false, false, n, SD, n, s.w, (long long)nn, s.vh, (long long)n * SD, s.oh, (long long)n * SD, a.H);
  pwaJoinGateK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.oh, s.g, og, S, n, a.H, a.D);
  a.out.forward(og, msaOut, rows, 1);
  return s;
}
inline void msapPwaBackward(af3::Pwa& a, const af3::PwaSave& s, bool wasBf, const real* msaMask,
                            const real* dout, real* dmsa, real* dpair) {
  if (!msapPwaFastFits(a)) { af3::pwaBackward(a, s, msaMask, dout, dmsa, dpair); return; }
  Scratch sc;
  const int S = s.S, n = s.n, HD = a.H * a.D, SD = S * a.D;
  const size_t rows = (size_t)S * n, nn = (size_t)n * n;
#ifndef GRAD_F64
  if (wasBf) {
    const bf *xn = reinterpret_cast<const bf*>(s.xn), *pn = reinterpret_cast<const bf*>(s.pn),
             *vh = reinterpret_cast<const bf*>(s.vh), *oh = reinterpret_cast<const bf*>(s.oh),
             *g = reinterpret_cast<const bf*>(s.g), *og = reinterpret_cast<const bf*>(s.km),
             *Wvg = og + rows * HD, *wb = reinterpret_cast<const bf*>(s.w + (size_t)a.H * nn);
    const bf* db = toBf(dout, rows * a.Cm);
    bf* dog = bfGet(rows * HD);
    linearBwdBf(a.out, og, db, dog, rows);
    bf *doh = bfGet(rows * HD), *dvg = bfGet(rows * 2 * HD);
    pwaGateSplitBwdK<<<blocks(rows * HD), 256, 0, STREAM>>>(dog, oh, g, doh, dvg, S, n, a.H, a.D);
    float* dw = ARENA.get((size_t)a.H * nn);
    bf* dvh = bfGet(rows * HD);
    bmmBf(false, true, n, n, SD, doh, (long long)n * SD, vh, (long long)n * SD, dw, (long long)nn, a.H);
    bmmBf(true, false, n, SD, n, wb, (long long)n * n, doh, (long long)n * SD, dvh, (long long)n * SD, a.H);
    pwaJoinVGradK<<<blocks(rows * HD), 256, 0, STREAM>>>(dvh, dvg, S, n, a.H, a.D);
    if (a.v.w.g || a.gate.w.g) {
      Scratch scw;
      float* dW = ARENA.get((size_t)a.Cm * 2 * HD);
      mmATBf(xn, dvg, dW, (int)rows, a.Cm, 2 * HD, 0.f);
      const Linear* roles[2] = {&a.v, &a.gate};
      unpackLinearGrads(roles, 2, dW);
    }
    bf* dxn = bfGet(rows * a.Cm);
    mmBTBf(dvg, Wvg, dxn, (int)rows, a.Cm, 2 * HD);
    msapLnBackward(a.ln, s.ln, dxn, dmsa, rows, true);
    if (!pn) {
      pwaWeightsBwdInPlaceK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(dw, s.w, n, a.H);
      unsigned gr = (unsigned)std::min<size_t>(blocks(nn, 64), 512);
      bool wantP = a.pn.g.g || a.pn.b.g || a.logits.w.g;
      float* part = wantP ? ARENA.get((size_t)gr * 2560) : nullptr;
      pwaPairLnLogitsBwd256x8K<bf><<<gr, 256, 0, STREAM>>>(static_cast<const bf*>(s.lp.xb), a.pn.g.w, a.pn.b.w,
                                                           a.logits.w.w, nullptr, s.lp.rstd, dw, dpair, part, nn);
      if (wantP) {
        addPartsMsap(a.pn.g.g, part, (int)gr, 256, 2560, 0);
        addPartsMsap(a.pn.b.g, part, (int)gr, 256, 2560, 256);
        addPartsMsap(a.logits.w.g, part, (int)gr, 2048, 2560, 512);
      }
    } else {
      float* dflat = ARENA.get(nn * a.H);
      af3::pwaWeightsBwdK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(dw, s.w, dflat, n, a.H);
      bf* dpn = bfGet(nn * a.Cz);
      linearBwdBf(a.logits, pn, toBf(dflat, nn * a.H), dpn, nn);
      lnBackward(a.pn, s.lp, dpn, dpair, nn, true);
    }
    return;
  }
#endif
  const real *og = s.km, *Wvg = s.km + rows * HD;
  real* dog = ARENA.get(rows * HD);
  a.out.backward(og, dout, dog, rows);
  real *doh = ARENA.get(rows * HD), *dvg = ARENA.get(rows * 2 * HD);
  pwaGateSplitBwdK<<<blocks(rows * HD), 256, 0, STREAM>>>(dog, s.oh, s.g, doh, dvg, S, n, a.H, a.D);
  real *dw = ARENA.get((size_t)a.H * nn), *dvh = ARENA.get(rows * HD);
  bmm(false, true, n, n, SD, doh, (long long)n * SD, s.vh, (long long)n * SD, dw, (long long)nn, a.H);
  bmm(true, false, n, SD, n, s.w, (long long)nn, doh, (long long)n * SD, dvh, (long long)n * SD, a.H);
  pwaJoinVGradK<<<blocks(rows * HD), 256, 0, STREAM>>>(dvh, dvg, S, n, a.H, a.D);
  if (a.v.w.g || a.gate.w.g) {
    Scratch scw;
    real* dW = ARENA.get((size_t)a.Cm * 2 * HD);
    mmAT(s.xn, dvg, dW, (int)rows, a.Cm, 2 * HD, 0);
    unpack2LinGradK<<<blocks((size_t)a.Cm * 2 * HD), 256, 0, STREAM>>>(dW, a.v.w.g, a.gate.w.g, a.Cm, HD, HD);
  }
  real* dxn = ARENA.get(rows * a.Cm);
  mmBT(dvg, Wvg, dxn, (int)rows, a.Cm, 2 * HD);
  msapLnBackward(a.ln, s.ln, dxn, dmsa, rows, true);
#ifndef GRAD_F64
  if (!s.pn) {
    pwaWeightsBwdInPlaceK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(dw, s.w, n, a.H);
    unsigned gr = (unsigned)std::min<size_t>(blocks(nn, 64), 512);
    bool wantP = a.pn.g.g || a.pn.b.g || a.logits.w.g;
    float* part = wantP ? ARENA.get((size_t)gr * 2560) : nullptr;
    pwaPairLnLogitsBwd256x8K<float><<<gr, 256, 0, STREAM>>>(s.lp.x, a.pn.g.w, a.pn.b.w, a.logits.w.w,
                                                            s.lp.mean, s.lp.rstd, dw, dpair, part, nn);
    if (wantP) {
      addPartsMsap(a.pn.g.g, part, (int)gr, 256, 2560, 0);
      addPartsMsap(a.pn.b.g, part, (int)gr, 256, 2560, 256);
      addPartsMsap(a.logits.w.g, part, (int)gr, 2048, 2560, 512);
    }
    return;
  }
#endif
  real* dflat = ARENA.get(nn * a.H);
  af3::pwaWeightsBwdK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(dw, s.w, dflat, n, a.H);
  real* dpn = ARENA.get(nn * a.Cz);
  a.logits.backward(s.pn, dflat, dpn, nn);
  lnBackward(a.pn, s.lp, dpn, dpair, nn, true);
}

// ---------------------------------------------------------------- query-biased outer product (QOpm)
struct QOpm {
  LayerNorm ln, qn, kn;            // qn, kn over 128, applied to both halves
  Linear q, k, left, right, toPair;
  Param lq1, lk1, lq2, lk2;        // [128]
  double lambdaInit = 0;
  int Cm = 464, O = 16, Cz = 256;
};
struct QOpmSave {
  LnSave ln, lq, lk;
  real *nm, *qraw, *kraw, *qn, *kn, *a, *b, *raw, *w, *outer, *h, *Wkab = nullptr;
  double* stats = nullptr;         // device [5]: e1, e2, lambda, ws, 1 / (ws + 1e-32)
  double lambda = 0, e1 = 0, e2 = 0, ws = 0;
  int S = 0, L = 0;
  bool bf = false;
};

// raw[t * S + s] = coef sum_l sum_c qn[(l, t), c] kn[s, (l, t), c]: a block a (s, t)
template <class T>
__global__ void seqScoresTK(const T* qn, const T* kn, real* raw, int S, int L, real coef) {
  int s = blockIdx.x, t = blockIdx.y;
  real acc = 0;
  for (int l = threadIdx.x / 32; l < L; l += blockDim.x / 32) {
    const T* qv = qn + ((size_t)l * 2 + t) * 128;
    const T* kv = kn + (((size_t)s * L + l) * 2 + t) * 128;
    for (int c = threadIdx.x & 31; c < 128; c += 32) acc += ldr(qv + c) * ldr(kv + c);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
  __shared__ real red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    real a = 0;
    for (int w = 0; w < (int)blockDim.x / 32; ++w) a += red[w];
    raw[(size_t)t * S + s] = a * coef;
  }
}
template <class T, class D = T>
__global__ void seqScoresBwdKTK(const T* qn, const real* draw, D* dkn, int S, int L, real coef) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)S * L * 256) return;
  int c = (int)(i % 128); size_t r = i / 128; int t = (int)(r % 2); r /= 2; int l = (int)(r % L); int s = (int)(r / L);
  str(dkn + i, coef * draw[(size_t)t * S + s] * ldr(qn + ((size_t)l * 2 + t) * 128 + c));
}
template <class T, class D = T>
__global__ void seqScoresBwdQTK(const T* kn, const real* draw, D* dqn, int S, int L, real coef) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)L * 256) return;
  int c = (int)(i % 128); size_t r = i / 128; int t = (int)(r % 2); int l = (int)(r / 2);
  real a = 0;
  for (int s = 0; s < S; ++s) a += draw[(size_t)t * S + s] * ldr(kn + (((size_t)s * L + l) * 2 + t) * 128 + c);
  str(dqn + i, coef * a);
}

// device-resident lambda and sequence weights (no D2H/H2D or stream sync)
__global__ void qopmLambdaWeightsK(const real* lq1, const real* lk1, const real* lq2, const real* lk2,
                                   const real* raw, double lambdaInit, real* w, double* stats, int S) {
  __shared__ double sd1[8], sd2[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  double d1 = tid < 128 ? (double)lq1[tid] * (double)lk1[tid] : 0.0;
  double d2 = tid < 128 ? (double)lq2[tid] * (double)lk2[tid] : 0.0;
  for (int o = 16; o; o >>= 1) { d1 += __shfl_xor_sync(~0u, d1, o); d2 += __shfl_xor_sync(~0u, d2, o); }
  if (lane == 0) { sd1[warp] = d1; sd2[warp] = d2; }
  __syncthreads();
  const double e1 = exp(sd1[0] + sd1[1] + sd1[2] + sd1[3]);
  const double e2 = exp(sd2[0] + sd2[1] + sd2[2] + sd2[3]);
  const double lam = e1 - e2 + lambdaInit;
  __syncthreads();
  double mx = -INFINITY;
  for (int i = tid; i < S; i += 256) mx = fmax(mx, (double)raw[i] - lam * (double)raw[S + i]);
  for (int o = 16; o; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
  if (lane == 0) sd1[warp] = mx;
  __syncthreads();
  mx = sd1[0];
  for (int k = 1; k < 8; ++k) mx = fmax(mx, sd1[k]);
  __syncthreads();
  double sm = 0.0;
  for (int i = tid; i < S; i += 256) sm += exp((double)raw[i] - lam * (double)raw[S + i] - mx);
  for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(~0u, sm, o);
  if (lane == 0) sd1[warp] = sm;
  __syncthreads();
  const double sum = sd1[0] + sd1[1] + sd1[2] + sd1[3] + sd1[4] + sd1[5] + sd1[6] + sd1[7];
  __syncthreads();
  double wsp = 0.0;
  for (int i = tid; i < S; i += 256) {
    real wi = (real)(exp((double)raw[i] - lam * (double)raw[S + i] - mx) / sum);
    w[i] = wi;
    wsp += (double)wi;
  }
  for (int o = 16; o; o >>= 1) wsp += __shfl_xor_sync(~0u, wsp, o);
  if (lane == 0) sd1[warp] = wsp;
  __syncthreads();
  if (tid == 0) {
    double ws = sd1[0] + sd1[1] + sd1[2] + sd1[3] + sd1[4] + sd1[5] + sd1[6] + sd1[7];
    stats[0] = e1; stats[1] = e2; stats[2] = lam; stats[3] = ws; stats[4] = 1.0 / (ws + 1e-32);
  }
}
// device-resident softmax & lambda backward (dws = -sum_s (w_s + eps) dwv_s / (ws + eps): avoids scanning P * O^2)
__global__ void qopmWeightsBwdK(const real* w, const real* dwv, const real* raw, const double* stats, real* draw,
                                const real* lq1, const real* lk1, const real* lq2, const real* lk2,
                                real* glq1, real* glk1, real* glq2, real* glk2, int S) {
  __shared__ double sd1[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const double e1 = stats[0], e2 = stats[1], lam = stats[2], inv = stats[4];
  double acc = 0.0;
  for (int i = tid; i < S; i += 256) acc += (double)(w[i] + (real)1e-32) * (double)dwv[i];
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
  if (lane == 0) sd1[warp] = acc;
  __syncthreads();
  const real dws = (real)(-(sd1[0] + sd1[1] + sd1[2] + sd1[3] + sd1[4] + sd1[5] + sd1[6] + sd1[7]) * inv);
  __syncthreads();
  double wdw = 0.0;
  for (int i = tid; i < S; i += 256) wdw += (double)w[i] * (double)(dwv[i] + dws);
  for (int o = 16; o; o >>= 1) wdw += __shfl_xor_sync(~0u, wdw, o);
  if (lane == 0) sd1[warp] = wdw;
  __syncthreads();
  const double wdwSum = sd1[0] + sd1[1] + sd1[2] + sd1[3] + sd1[4] + sd1[5] + sd1[6] + sd1[7];
  __syncthreads();
  double dlam = 0.0;
  for (int i = tid; i < S; i += 256) {
    double dz = (double)w[i] * ((double)(dwv[i] + dws) - wdwSum);
    draw[i] = (real)dz;
    draw[S + i] = (real)(-lam * dz);
    dlam += -dz * (double)raw[S + i];
  }
  for (int o = 16; o; o >>= 1) dlam += __shfl_xor_sync(~0u, dlam, o);
  if (lane == 0) sd1[warp] = dlam;
  __syncthreads();
  const double dlambda = sd1[0] + sd1[1] + sd1[2] + sd1[3] + sd1[4] + sd1[5] + sd1[6] + sd1[7];
  if (tid < 128) {
    real c1 = (real)(dlambda * e1), c2 = (real)(-dlambda * e2);
    if (glq1) glq1[tid] += c1 * lk1[tid];
    if (glk1) glk1[tid] += c1 * lq1[tid];
    if (glq2) glq2[tid] += c2 * lk2[tid];
    if (glk2) glk2[tid] += c2 * lq2[tid];
  }
}

template <class T>
__global__ void splitKabK(const T* kab, T* kraw, T* a, T* b, size_t R, int O) {
  const int W = 256 + 2 * O;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= R * W) return;
  size_t r = i / W; int c = (int)(i % W);
  if (c < 256) kraw[r * 256 + c] = kab[i];
  else if (c < 256 + O) a[r * O + (c - 256)] = kab[i];
  else b[r * O + (c - 256 - O)] = kab[i];
}
template <class T>
__global__ void joinDkrK(const T* dkr, T* dkab, size_t R, int O) {
  const int W = 256 + 2 * O;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= R * 256) return;
  dkab[(i / 256) * W + (i % 256)] = dkr[i];
}
template <class T>
__global__ void rowScaleInvK(const T* x, const real* w, const double* stats, T* y, int S, int W) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * W) return;
  real f = (w[t / W] + (real)1e-32) * (real)stats[4];
  str(y + t, ldr(x + t) * f);
}
template <class T>
__global__ void rowScalePackAbK(const real* X, const real* Y, const real* w, const double* stats, T* dkab, int S, int L, int O) {
  const int LC = L * O, W = 256 + 2 * O;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * LC) return;
  int s = (int)(t / LC), lc = (int)(t % LC), l = lc / O, c = lc % O;
  real f = (w[s] + (real)1e-32) * (real)stats[4];
  size_t row = ((size_t)s * L + l) * W;
  str(dkab + row + 256 + c, X[t] * f);
  str(dkab + row + 256 + O + c, Y[t] * f);
}
template <class TA>
__global__ void rowDotInvK(const TA* a, const real* x, const double* stats, real* out, int S, int W) {
  int s = blockIdx.x;
  real acc = 0;
  for (int c = threadIdx.x; c < W; c += blockDim.x) acc += ldr(a + (size_t)s * W + c) * x[(size_t)s * W + c];
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
  __shared__ real red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    real t = 0;
    for (int w = 0; w < (int)blockDim.x / 32; ++w) t += red[w];
    out[s] = t * (real)stats[4];
  }
}
// h [P, 2C] -> pair += silu(h[:, :C]) h[:, C:]  (and its backward)
__global__ void gluAddK(const real* h, real* pair, size_t P, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * C) return;
  size_t r = t / C; int c = (int)(t % C);
  real g = h[r * 2 * C + c], x = h[r * 2 * C + C + c];
  pair[t] += g / (1 + exp(-g)) * x;
}
__global__ void gluBwdK(const real* h, const real* dpair, real* dh, size_t P, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * C) return;
  size_t r = t / C; int c = (int)(t % C);
  real g = h[r * 2 * C + c], x = h[r * 2 * C + C + c], s = 1 / (1 + exp(-g));
  dh[r * 2 * C + c] = dpair[t] * x * (s + g * s * (1 - s));
  dh[r * 2 * C + C + c] = dpair[t] * g * s;
}
#ifndef GRAD_F64
__global__ void gluAddBfK(const bf* __restrict__ h, float* __restrict__ pair, size_t P, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = __bfloat162float(h[r * 2 * C + c]), x = __bfloat162float(h[r * 2 * C + C + c]);
  pair[t] += g / (1.f + __expf(-g)) * x;
}
__global__ void gluAddBf8K(const uint4* __restrict__ h, float4* __restrict__ pair, size_t P, int C) {
  const size_t C8 = C / 8, t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * C8) return;
  const size_t r = t / C8, c8 = t % C8;
  float g[8], x[8];
  bf8(h[r * 2 * C8 + c8], g); bf8(h[r * 2 * C8 + C8 + c8], x);
  float4 p0 = pair[2 * t], p1 = pair[2 * t + 1];
  p0.x += g[0] / (1.f + __expf(-g[0])) * x[0]; p0.y += g[1] / (1.f + __expf(-g[1])) * x[1];
  p0.z += g[2] / (1.f + __expf(-g[2])) * x[2]; p0.w += g[3] / (1.f + __expf(-g[3])) * x[3];
  p1.x += g[4] / (1.f + __expf(-g[4])) * x[4]; p1.y += g[5] / (1.f + __expf(-g[5])) * x[5];
  p1.z += g[6] / (1.f + __expf(-g[6])) * x[6]; p1.w += g[7] / (1.f + __expf(-g[7])) * x[7];
  pair[2 * t] = p0; pair[2 * t + 1] = p1;
}
__global__ void gluBwdBfK(const bf* __restrict__ h, const float* __restrict__ dpair, bf* __restrict__ dh, size_t P, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = __bfloat162float(h[r * 2 * C + c]), x = __bfloat162float(h[r * 2 * C + C + c]);
  float sg = 1.f / (1.f + __expf(-g)), d = dpair[t];
  dh[r * 2 * C + c] = __float2bfloat16(d * x * (sg + g * sg * (1.f - sg)));
  dh[r * 2 * C + C + c] = __float2bfloat16(d * g * sg);
}
__global__ void gluBwdBf8K(const uint4* __restrict__ h, const float4* __restrict__ dpair, uint4* __restrict__ dh, size_t P, int C) {
  const size_t C8 = C / 8, t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * C8) return;
  const size_t r = t / C8, c8 = t % C8;
  float g[8], x[8], dg[8], dx[8];
  bf8(h[r * 2 * C8 + c8], g); bf8(h[r * 2 * C8 + C8 + c8], x);
  const float4 d0 = dpair[2 * t], d1 = dpair[2 * t + 1];
  const float d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float sg = 1.f / (1.f + __expf(-g[i]));
    dg[i] = d[i] * x[i] * (sg + g[i] * sg * (1.f - sg));
    dx[i] = d[i] * g[i] * sg;
  }
  dh[r * 2 * C8 + c8] = bf8(dg); dh[r * 2 * C8 + C8 + c8] = bf8(dx);
}
#endif

// pair [L, L, Cz] += qopm(m [S, L, Cm]); row 0 is the query
inline QOpmSave qopmForward(const QOpm& o, const real* m, real* pair, int S, int L, bool save = true) {
  const size_t R = (size_t)S * L, P = (size_t)L * L, LC = (size_t)L * o.O;
  const int OO = o.O * o.O, KLR = 256 + 2 * o.O;
  const real coef = (real)1 / sqrt((real)128) / L;
  QOpmSave s{}; s.S = S; s.L = L;
  const bool canPack = !o.k.hasBias && !o.left.hasBias && !o.right.hasBias && !o.k.trans && !o.left.trans && !o.right.trans;
#ifndef GRAD_F64
  if (BF16 && canPack && o.O % 8 == 0 && o.Cm % 8 == 0 && o.Cz % 8 == 0) {
    s.bf = true;
    if (!save) {
      Scratch sc;
      bf *nm = bfGet(R * o.Cm), *qraw = bfGet((size_t)L * 256), *qn = bfGet((size_t)L * 256);
      lnForward(o.ln, m, nm, R, false);
      linearFwdBf(o.q, nm, qraw, L);
      lnForward(o.qn, qraw, qn, (size_t)L * 2, false);
      const Linear* roles[3] = {&o.k, &o.left, &o.right};
      bf *Wkab = packLinears(roles, 3, nullptr), *kab = bfGet(R * KLR);
      mmBf(nm, Wkab, kab, (int)R, o.Cm, KLR);
      bf *kraw = bfGet(R * 256), *kn = bfGet(R * 256), *a = bfGet(R * o.O), *b = bfGet(R * o.O);
      splitKabK<<<blocks(R * KLR), 256, 0, STREAM>>>(kab, kraw, a, b, R, o.O);
      lnForward(o.kn, kraw, kn, R * 2, false);
      float *raw = ARENA.get((size_t)2 * S), *w = ARENA.get(S);
      double* stats = reinterpret_cast<double*>(ARENA.get(10));
      seqScoresTK<<<dim3(S, 2), 256, 0, STREAM>>>(qn, kn, raw, S, L, coef);
      qopmLambdaWeightsK<<<1, 256, 0, STREAM>>>(o.lq1.w, o.lk1.w, o.lq2.w, o.lk2.w, raw, o.lambdaInit, w, stats, S);
      bf *aw = bfGet(R * o.O), *p2 = bfGet(LC * LC), *outer = bfGet(P * OO), *h = bfGet(P * 2 * o.Cz);
      rowScaleInvK<<<blocks(R * o.O), 256, 0, STREAM>>>(a, w, stats, aw, S, (int)LC);
      gemmEx(CUBLAS_OP_N, CUBLAS_OP_T, (int)LC, (int)LC, S, b, CUDA_R_16BF, (int)LC, aw, CUDA_R_16BF, (int)LC, 0.f, p2, CUDA_R_16BF, (int)LC);
      outerToPair(p2, outer, L, o.O, false);
      linearFwdBf(o.toPair, outer, h, P);
      if (((uintptr_t)h | (uintptr_t)pair) % 16 == 0)
        gluAddBf8K<<<blocks(P * o.Cz / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h), reinterpret_cast<float4*>(pair), P, o.Cz);
      else gluAddBfK<<<blocks(P * o.Cz), 256, 0, STREAM>>>(h, pair, P, o.Cz);
      return s;
    }
    bf *nm = bfGet(R * o.Cm), *qn = bfGet((size_t)L * 256), *kn = bfGet(R * 256);
    bf *a = bfGet(R * o.O), *b = bfGet(R * o.O), *Wkab = bfGet((size_t)o.Cm * KLR);
    s.ln = lnForward(o.ln, m, nm, R, true);
    bf *qxb = bfGet((size_t)L * 256), *kxb = bfGet(R * 256);
    s.lq = {nullptr, ARENA.get((size_t)L * 2), ARENA.get((size_t)L * 2), qxb};
    s.lk = {nullptr, ARENA.get(R * 2), ARENA.get(R * 2), kxb};
    {
      const Linear* roles[3] = {&o.k, &o.left, &o.right};
      const Pack4 pk = pack4(roles, 3);
      packLinK<<<blocks((size_t)o.Cm * KLR), 256, 0, STREAM>>>(pk, Wkab, nullptr, o.Cm, false);
      Scratch sc;
      bf* qraw = bfGet((size_t)L * 256);
      linearFwdBf(o.q, nm, qraw, L);
      lnFwdK<bf, bf, bf><<<blocks((size_t)L * 2, 8), 256, 0, STREAM>>>(qraw, o.qn.g.w, o.qn.b.w, qn, s.lq.mean, s.lq.rstd,
                                                                       (size_t)L * 2, 128, o.qn.eps, qxb);
      bf *kab = bfGet(R * KLR), *kraw = bfGet(R * 256);
      mmBf(nm, Wkab, kab, (int)R, o.Cm, KLR);
      splitKabK<<<blocks(R * KLR), 256, 0, STREAM>>>(kab, kraw, a, b, R, o.O);
      lnFwdK<bf, bf, bf><<<blocks(R * 2, 8), 256, 0, STREAM>>>(kraw, o.kn.g.w, o.kn.b.w, kn, s.lk.mean, s.lk.rstd,
                                                               R * 2, 128, o.kn.eps, kxb);
    }
    s.raw = ARENA.get((size_t)2 * S);
    s.w = ARENA.get(S);
    s.stats = reinterpret_cast<double*>(ARENA.get(10));
    seqScoresTK<<<dim3(S, 2), 256, 0, STREAM>>>(qn, kn, s.raw, S, L, coef);
    qopmLambdaWeightsK<<<1, 256, 0, STREAM>>>(o.lq1.w, o.lk1.w, o.lq2.w, o.lk2.w, s.raw, o.lambdaInit, s.w, s.stats, S);
    bf *outer = bfGet(P * OO), *h = bfGet(P * 2 * o.Cz);
    {
      Scratch sc;
      bf *aw = bfGet(R * o.O), *p2 = bfGet(LC * LC);
      rowScaleInvK<<<blocks(R * o.O), 256, 0, STREAM>>>(a, s.w, s.stats, aw, S, (int)LC);
      gemmEx(CUBLAS_OP_N, CUBLAS_OP_T, (int)LC, (int)LC, S, b, CUDA_R_16BF, (int)LC, aw, CUDA_R_16BF, (int)LC, 0.f, p2, CUDA_R_16BF, (int)LC);
      outerToPair(p2, outer, L, o.O, false);
    }
    linearFwdBf(o.toPair, outer, h, P);
    if (((uintptr_t)h | (uintptr_t)pair) % 16 == 0)
      gluAddBf8K<<<blocks(P * o.Cz / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h), reinterpret_cast<float4*>(pair), P, o.Cz);
    else gluAddBfK<<<blocks(P * o.Cz), 256, 0, STREAM>>>(h, pair, P, o.Cz);
    s.nm = reinterpret_cast<real*>(nm); s.qn = reinterpret_cast<real*>(qn); s.kn = reinterpret_cast<real*>(kn);
    s.a = reinterpret_cast<real*>(a); s.b = reinterpret_cast<real*>(b);
    s.outer = reinterpret_cast<real*>(outer); s.h = reinterpret_cast<real*>(h); s.Wkab = reinterpret_cast<real*>(Wkab);
    return s;
  }
#endif
  if (!save) {
    Scratch sc;
    real *nm = ARENA.get(R * o.Cm), *qraw = ARENA.get((size_t)L * 256), *kraw = ARENA.get(R * 256);
    real *qn = ARENA.get((size_t)L * 256), *kn = ARENA.get(R * 256), *a = ARENA.get(R * o.O), *b = ARENA.get(R * o.O);
    lnForward(o.ln, m, nm, R);
    o.q.forward(nm, qraw, L);
    if (canPack) {
      real *Wkab = ARENA.get((size_t)o.Cm * KLR), *kab = ARENA.get(R * KLR);
      pack3LinK<<<blocks((size_t)o.Cm * KLR), 256, 0, STREAM>>>(o.k.w.w, o.left.w.w, o.right.w.w, Wkab, o.Cm, 256, o.O, o.O);
      mm(nm, Wkab, kab, (int)R, o.Cm, KLR);
      splitKabK<<<blocks(R * KLR), 256, 0, STREAM>>>(kab, kraw, a, b, R, o.O);
    } else {
      o.k.forward(nm, kraw, R); o.left.forward(nm, a, R); o.right.forward(nm, b, R);
    }
    lnForward(o.qn, qraw, qn, (size_t)L * 2);
    lnForward(o.kn, kraw, kn, R * 2);
    real *raw = ARENA.get((size_t)2 * S), *w = ARENA.get(S);
    double* stats = reinterpret_cast<double*>(ARENA.get(10));
    seqScoresTK<<<dim3(S, 2), 256, 0, STREAM>>>(qn, kn, raw, S, L, coef);
    qopmLambdaWeightsK<<<1, 256, 0, STREAM>>>(o.lq1.w, o.lk1.w, o.lq2.w, o.lk2.w, raw, o.lambdaInit, w, stats, S);
    real *aw = ARENA.get(R * o.O), *p2 = ARENA.get(LC * LC), *outer = ARENA.get(P * OO), *h = ARENA.get(P * 2 * o.Cz);
    rowScaleInvK<<<blocks(R * o.O), 256, 0, STREAM>>>(a, w, stats, aw, S, (int)LC);
    mmAT(aw, b, p2, S, (int)LC, (int)LC, 0);
    outerToPair(p2, outer, L, o.O, false);
    o.toPair.forward(outer, h, P);
    gluAddK<<<blocks(P * o.Cz), 256, 0, STREAM>>>(h, pair, P, o.Cz);
    return s;
  }
  s.nm = ARENA.get(R * o.Cm);
  s.ln = lnForward(o.ln, m, s.nm, R);
  s.qraw = ARENA.get((size_t)L * 256); s.kraw = ARENA.get(R * 256);
  s.a = ARENA.get(R * o.O); s.b = ARENA.get(R * o.O);
  o.q.forward(s.nm, s.qraw, L);
  if (canPack) {
    s.Wkab = ARENA.get((size_t)o.Cm * KLR);
    pack3LinK<<<blocks((size_t)o.Cm * KLR), 256, 0, STREAM>>>(o.k.w.w, o.left.w.w, o.right.w.w, s.Wkab, o.Cm, 256, o.O, o.O);
    Scratch sc;
    real* kab = ARENA.get(R * KLR);
    mm(s.nm, s.Wkab, kab, (int)R, o.Cm, KLR);
    splitKabK<<<blocks(R * KLR), 256, 0, STREAM>>>(kab, s.kraw, s.a, s.b, R, o.O);
  } else {
    o.k.forward(s.nm, s.kraw, R); o.left.forward(s.nm, s.a, R); o.right.forward(s.nm, s.b, R);
  }
  s.qn = ARENA.get((size_t)L * 256); s.kn = ARENA.get(R * 256);
  s.lq = lnForward(o.qn, s.qraw, s.qn, (size_t)L * 2);
  s.lk = lnForward(o.kn, s.kraw, s.kn, R * 2);
  s.raw = ARENA.get((size_t)2 * S);
  s.w = ARENA.get(S);
  s.stats = reinterpret_cast<double*>(ARENA.get(10));
  seqScoresTK<<<dim3(S, 2), 256, 0, STREAM>>>(s.qn, s.kn, s.raw, S, L, coef);
  qopmLambdaWeightsK<<<1, 256, 0, STREAM>>>(o.lq1.w, o.lk1.w, o.lq2.w, o.lk2.w, s.raw, o.lambdaInit, s.w, s.stats, S);
  s.outer = ARENA.get(P * OO);
  s.h = ARENA.get(P * 2 * o.Cz);
  {
    Scratch sc;
    real *aw = ARENA.get(R * o.O), *p2 = ARENA.get(LC * LC);
    rowScaleInvK<<<blocks(R * o.O), 256, 0, STREAM>>>(s.a, s.w, s.stats, aw, S, (int)LC);
    mmAT(aw, s.b, p2, S, (int)LC, (int)LC, 0);
    outerToPair(p2, s.outer, L, o.O, false);
  }
  o.toPair.forward(s.outer, s.h, P);
  gluAddK<<<blocks(P * o.Cz), 256, 0, STREAM>>>(s.h, pair, P, o.Cz);
  return s;
}

// dpair -> dm (added); every parameter's gradient
inline void qopmBackward(QOpm& o, const QOpmSave& s, const real* dpair, real* dm) {
  Scratch scratch;
  const int S = s.S, L = s.L, OO = o.O * o.O, KLR = 256 + 2 * o.O;
  const size_t R = (size_t)S * L, P = (size_t)L * L, LC = (size_t)L * o.O;
  const real coef = (real)1 / sqrt((real)128) / L;
#ifndef GRAD_F64
  if (s.bf) {
    const bf *nm = reinterpret_cast<const bf*>(s.nm), *qn = reinterpret_cast<const bf*>(s.qn),
             *kn = reinterpret_cast<const bf*>(s.kn), *a = reinterpret_cast<const bf*>(s.a),
             *b = reinterpret_cast<const bf*>(s.b), *outer = reinterpret_cast<const bf*>(s.outer),
             *h = reinterpret_cast<const bf*>(s.h), *Wkab = reinterpret_cast<const bf*>(s.Wkab);
    bf* dh = bfGet(P * 2 * o.Cz);
    if (((uintptr_t)h | (uintptr_t)dpair | (uintptr_t)dh) % 16 == 0)
      gluBwdBf8K<<<blocks(P * o.Cz / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h),
          reinterpret_cast<const float4*>(dpair), reinterpret_cast<uint4*>(dh), P, o.Cz);
    else gluBwdBfK<<<blocks(P * o.Cz), 256, 0, STREAM>>>(h, dpair, dh, P, o.Cz);
    bf *douter = bfGet(P * OO), *dp2 = bfGet(LC * LC);
    linearBwdBf(o.toPair, outer, dh, douter, P);
    outerToPair(douter, dp2, L, o.O, true);
    float *X = ARENA.get(R * o.O), *Y = ARENA.get(R * o.O), *dwv = ARENA.get(S), *drawD = ARENA.get(2 * S);
    mmBTBf(b, dp2, X, S, (int)LC, (int)LC);
    mmBf(a, dp2, Y, S, (int)LC, (int)LC);
    rowDotInvK<<<S, 256, 0, STREAM>>>(a, X, s.stats, dwv, S, (int)LC);
    bf* dkab = bfGet(R * KLR);
    rowScalePackAbK<<<blocks(R * o.O), 256, 0, STREAM>>>(X, Y, s.w, s.stats, dkab, S, L, o.O);
    qopmWeightsBwdK<<<1, 256, 0, STREAM>>>(s.w, dwv, s.raw, s.stats, drawD, o.lq1.w, o.lk1.w, o.lq2.w, o.lk2.w,
                                           o.lq1.g, o.lk1.g, o.lq2.g, o.lk2.g, S);
    float *dkn = ARENA.get(R * 256), *dqn = ARENA.get((size_t)L * 256);
    seqScoresBwdKTK<<<blocks(R * 256), 256, 0, STREAM>>>(qn, drawD, dkn, S, L, coef);
    seqScoresBwdQTK<<<blocks((size_t)L * 256), 256, 0, STREAM>>>(kn, drawD, dqn, S, L, coef);
    bf *dqr = bfGet((size_t)L * 256), *dkr = bfGet(R * 256);
    lnBackward(o.qn, s.lq, dqn, dqr, (size_t)L * 2, false);
    lnBackward(o.kn, s.lk, dkn, dkr, R * 2, false);
    joinDkrK<<<blocks(R * 256), 256, 0, STREAM>>>(dkr, dkab, R, o.O);
    if (o.k.w.g || o.left.w.g || o.right.w.g) {
      Scratch scw;
      float* dW = ARENA.get((size_t)o.Cm * KLR);
      mmATBf(nm, dkab, dW, (int)R, o.Cm, KLR, 0.f);
      const Linear* roles[3] = {&o.k, &o.left, &o.right};
      unpackLinearGrads(roles, 3, dW);
    }
    bf* dnm = bfGet(R * o.Cm);
    mmBTBf(dkab, Wkab, dnm, (int)R, o.Cm, KLR);
    linearBwdBf(o.q, nm, dqr, dnm, L, true);
    msapLnBackward(o.ln, s.ln, dnm, dm, R, true);
    return;
  }
#endif
  real* dh = ARENA.get(P * 2 * o.Cz);
  gluBwdK<<<blocks(P * o.Cz), 256, 0, STREAM>>>(s.h, dpair, dh, P, o.Cz);
  real *douter = ARENA.get(P * OO), *dp2 = ARENA.get(LC * LC);
  o.toPair.backward(s.outer, dh, douter, P);
  outerToPair(douter, dp2, L, o.O, true);
  real *X = ARENA.get(R * o.O), *Y = ARENA.get(R * o.O), *dwv = ARENA.get(S), *drawD = ARENA.get(2 * S);
  mmBT(s.b, dp2, X, S, (int)LC, (int)LC, 0);
  mm(s.a, dp2, Y, S, (int)LC, (int)LC, 0);
  rowDotInvK<<<S, 256, 0, STREAM>>>(s.a, X, s.stats, dwv, S, (int)LC);
  qopmWeightsBwdK<<<1, 256, 0, STREAM>>>(s.w, dwv, s.raw, s.stats, drawD, o.lq1.w, o.lk1.w, o.lq2.w, o.lk2.w,
                                         o.lq1.g, o.lk1.g, o.lq2.g, o.lk2.g, S);
  real *dkn = ARENA.get(R * 256), *dqn = ARENA.get((size_t)L * 256);
  seqScoresBwdKTK<<<blocks(R * 256), 256, 0, STREAM>>>(s.qn, drawD, dkn, S, L, coef);
  seqScoresBwdQTK<<<blocks((size_t)L * 256), 256, 0, STREAM>>>(s.kn, drawD, dqn, S, L, coef);
  real *dqr = ARENA.get((size_t)L * 256), *dkr = ARENA.get(R * 256);
  lnBackward(o.qn, s.lq, dqn, dqr, (size_t)L * 2, false);
  lnBackward(o.kn, s.lk, dkn, dkr, R * 2, false);
  real* dnm = ARENA.get(R * o.Cm);
  if (s.Wkab) {
    real* dkab = ARENA.get(R * KLR);
    rowScalePackAbK<<<blocks(R * o.O), 256, 0, STREAM>>>(X, Y, s.w, s.stats, dkab, S, L, o.O);
    joinDkrK<<<blocks(R * 256), 256, 0, STREAM>>>(dkr, dkab, R, o.O);
    if (o.k.w.g || o.left.w.g || o.right.w.g) {
      Scratch scw;
      real* dW = ARENA.get((size_t)o.Cm * KLR);
      mmAT(s.nm, dkab, dW, (int)R, o.Cm, KLR, 0);
      unpack3LinGradK<<<blocks((size_t)o.Cm * KLR), 256, 0, STREAM>>>(dW, o.k.w.g, o.left.w.g, o.right.w.g, o.Cm, 256, o.O, o.O);
    }
    mmBT(dkab, s.Wkab, dnm, (int)R, o.Cm, KLR);
  } else {
    real *da = ARENA.get(R * o.O), *db = ARENA.get(R * o.O);
    rowScaleInvK<<<blocks(R * o.O), 256, 0, STREAM>>>(X, s.w, s.stats, da, S, (int)LC);
    rowScaleInvK<<<blocks(R * o.O), 256, 0, STREAM>>>(Y, s.w, s.stats, db, S, (int)LC);
    o.k.backward(s.nm, dkr, dnm, R);
    o.left.backward(s.nm, da, dnm, R, true);
    o.right.backward(s.nm, db, dnm, R, true);
  }
  o.q.backward(s.nm, dqr, dnm, L, true);                // the query's rows lead
  msapLnBackward(o.ln, s.ln, dnm, dm, R, true);
}

// ---------------------------------------------------------------- pair-only Pairformer block (Cz=256 TriMul + transition)
#ifndef GRAD_F64
__global__ void gateResidAddBfK(float* __restrict__ out, const bf* __restrict__ po, const bf* __restrict__ og,
                                size_t rows, int C, int GS) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) out[t] += bfv(po[t]) * bfv(og[(t / C) * GS + t % C]);
}
__global__ void gateResidOutBfK(float* __restrict__ out, const float* __restrict__ in, const bf* __restrict__ po,
                                const bf* __restrict__ og, size_t rows, int C, int GS) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) out[t] = in[t] + bfv(po[t]) * bfv(og[(t / C) * GS + t % C]);
}
__global__ void gateResid4InPlaceK(float4* __restrict__ out, const uint2* __restrict__ a, const bf* __restrict__ g,
                                   size_t rows, int C, int P) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t * 4 >= rows * C) return;
  const size_t r = t * 4 / C; const int c = (int)(t * 4 % C);
  const uint2 av = a[t], gv = *reinterpret_cast<const uint2*>(g + r * P + c);
  const uint32_t aw[2] = {av.x, av.y}, gw[2] = {gv.x, gv.y};
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x = aw[i >> 1], y = gw[i >> 1];
    v[i] = __uint_as_float(i & 1 ? x & 0xffff0000u : x << 16) * __uint_as_float(i & 1 ? y & 0xffff0000u : y << 16);
  }
  const float4 x = out[t];
  out[t] = make_float4(x.x + v[0], x.y + v[1], x.z + v[2], x.w + v[3]);
}
inline void msapGateResidAdd(float* out, const float* in, const bf* po, const bf* og, int L, int C, int GS) {
  const size_t rows = (size_t)L * L;
  const bool vec4 = (C % 4 == 0 && GS % 4 == 0 && ((uintptr_t)out % 16 == 0) && ((uintptr_t)in % 16 == 0) &&
                     ((uintptr_t)po % 8 == 0) && ((uintptr_t)og % 8 == 0));
  if (out == in) {
    if (vec4) gateResid4InPlaceK<<<blocks(rows * C / 4), 256, 0, STREAM>>>(
        reinterpret_cast<float4*>(out), reinterpret_cast<const uint2*>(po), og, rows, C, GS);
    else gateResidAddBfK<<<blocks(rows * C), 256, 0, STREAM>>>(out, po, og, rows, C, GS);
  } else {
    if (vec4) gateResid4K<<<blocks(rows * C / 4), 256, 0, STREAM>>>(
        reinterpret_cast<float4*>(out), reinterpret_cast<const float4*>(in), reinterpret_cast<const uint2*>(po),
        og, nullptr, L, L, C, GS, true, 0.f);
    else gateResidOutBfK<<<blocks(rows * C), 256, 0, STREAM>>>(out, in, po, og, rows, C, GS);
  }
}
inline bool canTriProj256() {
  if (!flash::hasSm80()) return false;
  int dev = 0;
  GK(cudaGetDevice(&dev));
  static int ok[64] = {
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
  };
  auto probe = [](int d) -> int {
    int maxSm = 0;
    GK(cudaDeviceGetAttribute(&maxSm, cudaDevAttrMaxSharedMemoryPerBlockOptin, d));
    const int need = (int)triProjSmem<256, 64>();
    if (maxSm < need) return 0;
    const cudaError_t e = cudaFuncSetAttribute(triProjK<256, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
    if (e != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    return 1;
  };
  if (dev < 0 || dev >= 64) return probe(dev) == 1;
  if (ok[dev] < 0) ok[dev] = probe(dev);
  return ok[dev] == 1;
}
// BF16 TriMul with saveBf input LayerNorm (allowing in-place residual updates on pairOut), ARENA scratch (no cudaMallocAsync),
// and triProjK<256, 64> on Hopper/Blackwell where opt-in shared memory holds the 118.5 KB tile
inline TriMulSave msapTriMulForwardBf(const TriMul& m, const float* pair, const float* mask, float* out, int L, bool save) {
  const size_t rows = (size_t)L * L;
  const int I2 = 2 * m.I, P = 2 * I2 + m.C, GS = I2 + m.C;
  TriMulSave s{}; s.L = L; s.bf = true;
  if (!save) {
    Scratch sc;
    bf* xn = bfGet(rows * m.C);
    lnForward(m.lnIn, pair, xn, rows, false);
    const Linear* roles[3] = {&m.proj, &m.gate, &m.gating};
    bf* bias = nullptr;
    bf* W = packLinears(roles, 3, &bias);
    bf *gs = bfGet(rows * GS), *ab = bfGet(rows * I2);
    if (m.C == 256 && I2 % 32 == 0 && canTriProj256()) {
      triProjK<256, 64><<<(unsigned)((rows + 63) / 64), 256, triProjSmem<256, 64>(), STREAM>>>(xn, W, bias,
          m.masked ? mask : nullptr, ab, gs, rows, I2, m.C, m.interleaved);
    } else {
      Scratch scp;
      bf* pre = bfGet(rows * P);
      if (bias) ltLinear(xn, W, false, bias, false, pre, (int)rows, m.C, P, 0.f);
      else mmBf(xn, W, pre, (int)rows, m.C, P);
      dim3 b(32, 8), g((unsigned)((rows + 31) / 32), (I2 + 31) / 32);
      triPrepBfK<<<g, b, 0, STREAM>>>(pre, mask, ab, rows, I2, P, m.interleaved, m.masked, gs, GS);
      gateSigCopyBfK<<<blocks(rows * m.C), 256, 0, STREAM>>>(pre + 2 * I2, P, gs + I2, GS, rows, m.C);
    }
    bf* cn = bfGet(rows * m.I);
    {
      Scratch scc;
      const bf *A = ab, *B = ab + (size_t)m.I * rows;
      if (m.swapAB) std::swap(A, B);
      bf* ccm = bfGet(rows * m.I);
      const long long st = (long long)L * L;
      const float alpha = m.divideByLength ? 1.f / L : 1.f;
      if (m.outgoing) bmmBf(false, true, L, L, L, A, st, B, st, ccm, st, m.I, alpha);
      else bmmBf(true, false, L, L, L, B, st, A, st, ccm, st, m.I, alpha);
      if (m.I == 32 || m.I == 64 || m.I == 96 || m.I == 128 || m.I == 256) {
        LnSave tmp{nullptr, ARENA.get(rows), ARENA.get(rows), bfGet(rows * m.I)};
        lnCenterFwdCmBf(m.lnCenter, ccm, cn, tmp, rows);
      } else {
        float* center = ARENA.get(rows * m.I);
        dim3 b(32, 8), g2((unsigned)((rows + 31) / 32), (m.I + 31) / 32);
        channelsTBf<<<g2, b, 0, STREAM>>>(ccm, nullptr, center, rows, m.I, false, 1);
        lnForward(m.lnCenter, center, cn, rows, false);
      }
    }
    bf* po = bfGet(rows * m.C);
    linearFwdBf(m.out, cn, po, rows);
    msapGateResidAdd(out, pair, po, gs + I2, L, m.C, GS);
    return s;
  }
  bf* xn = bfGet(rows * m.C);
  s.lnIn = lnForward(m.lnIn, pair, xn, rows, true);
  const Linear* roles[3] = {&m.proj, &m.gate, &m.gating};
  bf* bias = nullptr;
  bf* W = packLinears(roles, 3, &bias);
  bf *gs = bfGet(rows * GS), *ab = bfGet(rows * I2);
  if (m.C == 256 && I2 % 32 == 0 && canTriProj256()) {
    triProjK<256, 64><<<(unsigned)((rows + 63) / 64), 256, triProjSmem<256, 64>(), STREAM>>>(xn, W, bias,
        m.masked ? mask : nullptr, ab, gs, rows, I2, m.C, m.interleaved);
  } else {
    Scratch scp;
    bf* pre = bfGet(rows * P);
    if (bias) ltLinear(xn, W, false, bias, false, pre, (int)rows, m.C, P, 0.f);
    else mmBf(xn, W, pre, (int)rows, m.C, P);
    dim3 b(32, 8), g((unsigned)((rows + 31) / 32), (I2 + 31) / 32);
    triPrepBfK<<<g, b, 0, STREAM>>>(pre, mask, ab, rows, I2, P, m.interleaved, m.masked, gs, GS);
    gateSigCopyBfK<<<blocks(rows * m.C), 256, 0, STREAM>>>(pre + 2 * I2, P, gs + I2, GS, rows, m.C);
  }
  bf* cn = bfGet(rows * m.I);
  if (m.I == 32 || m.I == 64 || m.I == 96 || m.I == 128 || m.I == 256) {
    s.center = nullptr;
    s.lnC = {nullptr, ARENA.get(rows), ARENA.get(rows), bfGet(rows * m.I)};
    Scratch scc;
    const bf *A = ab, *B = ab + (size_t)m.I * rows;
    if (m.swapAB) std::swap(A, B);
    bf* ccm = bfGet(rows * m.I);
    const long long st = (long long)L * L;
    const float alpha = m.divideByLength ? 1.f / L : 1.f;
    if (m.outgoing) bmmBf(false, true, L, L, L, A, st, B, st, ccm, st, m.I, alpha);
    else bmmBf(true, false, L, L, L, B, st, A, st, ccm, st, m.I, alpha);
    lnCenterFwdCmBf(m.lnCenter, ccm, cn, s.lnC, rows);
  } else {
    s.center = nullptr;
    bf* cxb = bfGet(rows * m.I);
    s.lnC = {nullptr, ARENA.get(rows), ARENA.get(rows), cxb};
    Scratch scc;
    const bf *A = ab, *B = ab + (size_t)m.I * rows;
    if (m.swapAB) std::swap(A, B);
    bf* ccm = bfGet(rows * m.I);
    float* center = ARENA.get(rows * m.I);
    const long long st = (long long)L * L;
    const float alpha = m.divideByLength ? 1.f / L : 1.f;
    if (m.outgoing) bmmBf(false, true, L, L, L, A, st, B, st, ccm, st, m.I, alpha);
    else bmmBf(true, false, L, L, L, B, st, A, st, ccm, st, m.I, alpha);
    dim3 b(32, 8), g2((unsigned)((rows + 31) / 32), (m.I + 31) / 32);
    channelsTBf<<<g2, b, 0, STREAM>>>(ccm, nullptr, center, rows, m.I, false, 1);
    lnFwdK<bf, bf><<<blocks(rows, 8), 256, 0, STREAM>>>(center, m.lnCenter.g.w, m.lnCenter.b.w, cn, s.lnC.mean, s.lnC.rstd,
                                                        rows, m.I, m.lnCenter.eps, cxb);
  }
  bf* po = bfGet(rows * m.C);
  linearFwdBf(m.out, cn, po, rows);
  msapGateResidAdd(out, pair, po, gs + I2, L, m.C, GS);
  s.xn = reinterpret_cast<real*>(xn); s.proj = reinterpret_cast<real*>(gs); s.gate = reinterpret_cast<real*>(W);
  s.ab = reinterpret_cast<real*>(ab); s.cn = reinterpret_cast<real*>(cn); s.og = reinterpret_cast<real*>(po);
  return s;
}
#endif

inline bool msapPairBlockFastFits(const af3::Pairformer& b, size_t nn) {
  return !b.parallel && !b.hasGrid && !b.hasSingle && b.dropRate == 0.f && af3::gtChunkRows(b.pairTrans, nn) == nn;
}
inline af3::PairformerSave msapPairBlockForward(af3::Pairformer& b, const real* p1, const real* pairMask,
                                                const real* maskT, real* pairOut, int L, bool save) {
  const size_t nn = (size_t)L * L;
  if (!msapPairBlockFastFits(b, nn))
    return af3::pairformerForward(b, {}, p1, nullptr, pairMask, maskT, nullptr, nullptr, pairOut, nullptr, L);
  const int Cz = b.triOut.C;
  b.triOut.divideByLength = b.triIn.divideByLength = false;
  af3::PairformerSave s{}; s.n = L; s.pair0 = p1;
#ifndef GRAD_F64
  if (BF16) {
    if (!save) {
      Scratch sc;
      float* p2 = ARENA.get(nn * Cz);
      msapTriMulForwardBf(b.triOut, p1, pairMask, p2, L, false);
      msapTriMulForwardBf(b.triIn, p2, pairMask, pairOut, L, false);
      msapGtForward(b.pairTrans, pairOut, pairOut, nn, 1.f, false);
      return s;
    }
    if (pairOut != p1) GK(cudaMemcpyAsync(pairOut, p1, nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    s.tOut = msapTriMulForwardBf(b.triOut, pairOut, pairMask, pairOut, L, true);
    s.tIn = msapTriMulForwardBf(b.triIn, pairOut, pairMask, pairOut, L, true);
    s.pt = msapGtForward(b.pairTrans, pairOut, pairOut, nn, 1.f, true);
    return s;
  }
#endif
  if (!save) {
    Scratch sc;
    real* p2 = ARENA.get(nn * Cz);
    { Scratch s1; triMulForward(b.triOut, p1, pairMask, p2, L, Resid{p1, nullptr, true, 0.f}); }
    { Scratch s2; triMulForward(b.triIn, p2, pairMask, pairOut, L, Resid{p2, nullptr, true, 0.f}); }
    msapGtForward(b.pairTrans, pairOut, pairOut, nn, 1, false);
    return s;
  }
  s.p1 = ARENA.get(nn * Cz);
  s.tOut = triMulForward(b.triOut, p1, pairMask, s.p1, L, Resid{p1, nullptr, true, 0.f});
  s.p2 = ARENA.get(nn * Cz);
  s.tIn = triMulForward(b.triIn, s.p1, pairMask, s.p2, L, Resid{s.p1, nullptr, true, 0.f});
  GK(cudaMemcpyAsync(pairOut, s.p2, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.pt = af3::gtForward(b.pairTrans, s.p2, pairOut, nn, 1);
  return s;
}
inline void msapPairBlockBackward(af3::Pairformer& b, const af3::PairformerSave& s, const real* pairMask,
                                  const real* maskT, const real* dpairOut, real* dpair) {
  const int n = s.n, Cz = b.triOut.C;
  const size_t nn = (size_t)n * n;
  if (!msapPairBlockFastFits(b, nn)) {
    af3::pairformerBackward(b, {}, s, pairMask, maskT, nullptr, dpairOut, nullptr, dpair, nullptr, nullptr);
    return;
  }
#ifndef GRAD_F64
  if (BF16) {
    Scratch sc;
    bf* dpb = toBf(dpairOut, nn * Cz);
    af3::gtBackward(b.pairTrans, s.pt, dpb, dpb);
    { Scratch s1; triMulBackward(b.triIn, s.tIn, pairMask, dpb, dpb); }
    { Scratch s2; triMulBackward(b.triOut, s.tOut, pairMask, dpb, dpb); }
    bfToFK<<<blocks(nn * Cz), 256, 0, STREAM>>>(dpb, dpair, nn * Cz);
    return;
  }
#endif
  if (dpair != dpairOut) GK(cudaMemcpyAsync(dpair, dpairOut, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  { Scratch s0; real* du = af3::cloneR(dpair, nn * Cz); af3::gtBackward(b.pairTrans, s.pt, du, dpair); }
  { Scratch s1; real* du = af3::cloneR(dpair, nn * Cz); triMulBackward(b.triIn, s.tIn, pairMask, du, dpair); }
  { Scratch s2; real* du = af3::cloneR(dpair, nn * Cz); triMulBackward(b.triOut, s.tOut, pairMask, du, dpair); }
}

// ---------------------------------------------------------------- MSA Pairformer's layer
//   msa += PWA(msa, pair); msa += T(msa); pair += qOPM(msa); pair += the pair-only block
struct Layer {
  af3::Pwa pwa;
  af3::GatedTransition trans;
  QOpm opm;
  af3::Pairformer pairBlock;
};
struct LayerSave { af3::PwaSave pwa; af3::GtSave tr; QOpmSave opm; af3::PairformerSave pb; real *m1, *p1; bool pwaBf = false; };
inline LayerSave layerForward(Layer& l, const real* m, const real* pair, const real* msaMask, const real* pairMask,
                              const real* maskT, real* mOut, real* pairOut, int S, int L, int Cz, bool save = true) {
  const size_t R = (size_t)S * L, P = (size_t)L * L;
  const int Cm = l.pwa.Cm;
  LayerSave s{};
  if (!save) {
    Scratch sc;
    real* m1 = af3::cloneR(m, R * Cm);
    msapPwaForward(l.pwa, m, msaMask, pair, m1, S, L, false, s.pwaBf);
    GK(cudaMemcpyAsync(mOut, m1, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    msapGtForward(l.trans, mOut, mOut, R, 1, false);
    real* p1 = af3::cloneR(pair, P * Cz);
    qopmForward(l.opm, mOut, p1, S, L, false);
    msapPairBlockForward(l.pairBlock, p1, pairMask, maskT, pairOut, L, false);
    return s;
  }
#ifndef GRAD_F64
  if (BF16 && msapPwaFastFits(l.pwa) && af3::gtChunkRows(l.trans, R) == R &&
      msapPairBlockFastFits(l.pairBlock, P)) {
    if (mOut != m) GK(cudaMemcpyAsync(mOut, m, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.pwa = msapPwaForward(l.pwa, mOut, msaMask, pair, mOut, S, L, true, s.pwaBf);
    s.tr = msapGtForward(l.trans, mOut, mOut, R, 1, true);
    if (pairOut != pair) GK(cudaMemcpyAsync(pairOut, pair, P * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = qopmForward(l.opm, mOut, pairOut, S, L, true);
    s.pb = msapPairBlockForward(l.pairBlock, pairOut, pairMask, maskT, pairOut, L, true);
    return s;
  }
#endif
  if (mOut == m) m = af3::cloneR(m, R * Cm);
  if (pairOut == pair) pair = af3::cloneR(pair, P * Cz);
  s.m1 = af3::cloneR(m, R * Cm);
  s.pwa = msapPwaForward(l.pwa, m, msaMask, pair, s.m1, S, L, true, s.pwaBf);
  GK(cudaMemcpyAsync(mOut, s.m1, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.tr = msapGtForward(l.trans, s.m1, mOut, R, 1, true);
  s.p1 = af3::cloneR(pair, P * Cz);
  s.opm = qopmForward(l.opm, mOut, s.p1, S, L, true);
  s.pb = msapPairBlockForward(l.pairBlock, s.p1, pairMask, maskT, pairOut, L, true);
  return s;
}
inline void layerBackward(Layer& l, const LayerSave& s, const real* msaMask, const real* pairMask, const real* maskT,
                          const real* dmOut, const real* dpairOut, real* dm, real* dpair, int S, int L, int Cz) {
  Scratch sc;
  const size_t R = (size_t)S * L;
  const int Cm = l.pwa.Cm;
  msapPairBlockBackward(l.pairBlock, s.pb, pairMask, maskT, dpairOut, dpair);
  if (dm != dmOut) GK(cudaMemcpyAsync(dm, dmOut, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  qopmBackward(l.opm, s.opm, dpair, dm);                            // pair1 = pair + qOPM(mOut)
  { Scratch sct; real* du = af3::cloneR(dm, R * Cm); msapGtBackward(l.trans, s.tr, du, dm); }
  { Scratch scp; real* du = af3::cloneR(dm, R * Cm); msapPwaBackward(l.pwa, s.pwa, s.pwaBf, msaMask, du, dm, dpair); }
}

// every parameter of layer l under `pre` ("f/msap/blocks/0"), the export's names
inline void forEachParam(Layer& l, const std::string& pre, int Cm, int Cz, int H, int D, int I, double lambdaInit,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto ln = [&](const std::string& n, LayerNorm& x, int C, const std::string& s = "Scale", const std::string& o = "Offset") {
    x.C = C; f(n + s, x.g, C); f(n + o, x.b, C);
  };
  auto lin = [&](const std::string& n, Linear& x, int K, int N, const std::string& bias = "") {
    x.K = K; x.N = N; x.hasBias = !bias.empty(); f(n, x.w, (size_t)K * N); if (!bias.empty()) f(bias, x.b, N);
  };
  const std::string Pw = pre + "/pwa/";
  l.pwa.Cm = Cm; l.pwa.Cz = Cz; l.pwa.H = H; l.pwa.D = D; l.pwa.noKeyMask = true;
  ln(Pw + "norm", l.pwa.ln, Cm);
  ln(Pw + "pairNorm", l.pwa.pn, Cz);
  lin(Pw + "pairLogits", l.pwa.logits, Cz, H);
  lin(Pw + "value", l.pwa.v, Cm, H * D);
  lin(Pw + "gate", l.pwa.gate, Cm, H * D);
  lin(Pw + "output", l.pwa.out, H * D, Cm);
  const std::string Tr = pre + "/msaTransition/";
  l.trans.C = Cm; l.trans.F = I;
  ln(Tr + "inputLayerNorm", l.trans.ln, Cm);
  lin(Tr + "transition1", l.trans.t1, Cm, 2 * I);
  lin(Tr + "transition2", l.trans.t2, I, Cm);
  const std::string O = pre + "/opm/";
  QOpm& o = l.opm;
  o.Cm = Cm; o.Cz = Cz; o.lambdaInit = lambdaInit;
  ln(O + "norm", o.ln, Cm);
  lin(O + "q", o.q, Cm, 256);
  lin(O + "k", o.k, Cm, 256);
  ln(O + "qNorm", o.qn, 128);
  ln(O + "kNorm", o.kn, 128);
  f(O + "lambdaQ1", o.lq1, 128); f(O + "lambdaK1", o.lk1, 128); f(O + "lambdaQ2", o.lq2, 128); f(O + "lambdaK2", o.lk2, 128);
  lin(O + "left", o.left, Cm, o.O);
  lin(O + "right", o.right, Cm, o.O);
  lin(O + "toPair", o.toPair, o.O * o.O, 2 * Cz, O + "toPairBias");
  const int pf = 4;
  af3::forEachParam(l.pairBlock, pre, Cz, 0, 0, 0, 0, 0, pf, 0, false, false, f, false, false, "/");
}

}  // namespace msap
}  // namespace grad
