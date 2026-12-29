// AlphaFold 2's Evoformer block for training: forward with saves, backward to the inputs and to every parameter.
// af3-any-model's EvoformerIteration (alphafold3/af2/model/modules.py) - the multimer graph every AF2 checkpoint
// runs on - with the main stack's column attention or the extra-MSA stack's global column attention, and the outer
// product mean before the MSA track (multimer) or after it (a converted monomer). Fused triangle multiplication
// projections, as both regimes use.
//
// Held to grad/oracle_af2_block.py (jax.vjp in float64) by grad/test_af2_block.cu.
#pragma once
#include <functional>
#include <type_traits>
#include <map>
#include "pair.cuh"

namespace grad {
namespace af2 {

// ---------------------------------------------------------------- global column attention (the extra stack)
// per batch b (a residue column) over S rows: qa = masked mean of x; q = qa Wq D^-1/2 [H, D]; k = x Wk, v = x Wv
// [S, D] (one head's worth, shared); w = softmax_s(q k^T + mask); wa = w v [H, D]; out = (wa * sigmoid(x Wg + bg))
// Wo + bo.
struct GlobalAttention {
  Param wq, wk, wv, wg, bg, wo, bo;
  int C = 64, H = 8, D = 8;
};
struct GaSave {
  const void* x;        // [B S, C] (real* in float, bf* in BF16)
  void *kvg, *y, *W;    // [B S, 2 D + H D], [B S, H D], packed [wk | wv | wg] (+ wo in BF16)
  real *w, *wa, *q;     // [B, H, S], [B, H D], [B, H D]
  real *qa, *invMsum;   // [B, C], [B]
  int B, S;
  bool bf = false;
};

inline size_t align256(size_t bytes) { return (bytes + 255) & ~(size_t)255; }

// Coalesced 32 x 32 2D transpose [R, C] -> [C, R]
__global__ void transpose2DK(const real* __restrict__ in, real* __restrict__ out, int R, int C) {
  __shared__ real tile[32][33];
  const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
  for (int k = ty; k < 32; k += 8) {
    if (r0 + k < R && c0 + tx < C) tile[k][tx] = in[(size_t)(r0 + k) * C + c0 + tx];
  }
  __syncthreads();
  for (int k = ty; k < 32; k += 8) {
    if (c0 + k < C && r0 + tx < R) out[(size_t)(c0 + k) * R + r0 + tx] = tile[tx][k];
  }
}
inline void transpose2D(const real* in, real* out, int R, int C) {
  if (!R || !C) return;
  dim3 b(32, 8), g((C + 31) / 32, (R + 31) / 32);
  transpose2DK<<<g, b, 0, STREAM>>>(in, out, R, C);
}

// Register-cached LayerNorm forward (C = 32 N): reads each row once instead of three passes
template <int N, class Y, class XC, class X>
__global__ void af2LnFwdRegK(const X* __restrict__ x, const real* __restrict__ g, const real* __restrict__ b,
                             Y* __restrict__ y, real* __restrict__ mean, real* __restrict__ rstd, size_t rows,
                             real eps, XC* __restrict__ xc, int inner) {
  constexpr int C = 32 * N;
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const size_t srcR = inner ? (r % inner) * (rows / inner) + r / inner : r;
  const X* xr = x + srcR * C;
  real xv[N], s = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) { xv[k] = ldr(xr + lane + 32 * k); s += xv[k]; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s * ((real)1 / C);
  real v = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) { xv[k] -= mu; v += xv[k] * xv[k]; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v * ((real)1 / C) + eps);
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int c = lane + 32 * k;
    if (xc) str(xc + r * C + c, xv[k]);
    if (y) str(y + r * C + c, xv[k] * rs * (g ? g[c] : (real)1) + (b ? b[c] : (real)0));
  }
  if (lane == 0) {
    if (mean) mean[r] = mu;
    rstd[r] = rs;
  }
}

// Fused LayerNorm (C = 128) + pair-bias projection [rows, 128] x [128, HB] -> transposed nb [HB, rows] (+ mask bias)
template <int HB, class Y, class XC, class X>
__global__ void af2LnPairBiasFwdK(const X* __restrict__ x, const real* __restrict__ g, const real* __restrict__ b,
                                  Y* __restrict__ y, real* __restrict__ mean, real* __restrict__ rstd, size_t rows,
                                  real eps, XC* __restrict__ xc, int inner, const real* __restrict__ w,
                                  real* __restrict__ nb, const real* __restrict__ pairMask) {
  constexpr int C = 128, TR = 64;
  __shared__ real Ws[HB][C];
  __shared__ real nbS[HB][TR];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < HB * C; i += 256) Ws[i % HB][i / HB] = w[i];
  real gg[4], bb[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    gg[k] = g ? g[lane + 32 * k] : (real)1;
    bb[k] = b ? b[lane + 32 * k] : (real)0;
  }
  __syncthreads();
  for (size_t t0 = (size_t)blockIdx.x * TR; t0 < rows; t0 += (size_t)gridDim.x * TR) {
    const int rem = (int)(rows - t0 < (size_t)TR ? rows - t0 : (size_t)TR);
    for (int j = warp; j < rem; j += 8) {
      const size_t r = t0 + j;
      const size_t srcR = inner ? (r % inner) * (rows / inner) + r / inner : r;
      const X* xr = x + srcR * C;
      real xv[4], s = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) { xv[k] = ldr(xr + lane + 32 * k); s += xv[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const real mu = s * ((real)1 / C);
      real v = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) { xv[k] -= mu; v += xv[k] * xv[k]; }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      const real rs = rsqrt(v * ((real)1 / C) + eps);
      real yv[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int c = lane + 32 * k;
        if (xc) str(xc + r * C + c, xv[k]);
        yv[k] = xv[k] * rs * gg[k] + bb[k];
        if (y) str(y + r * C + c, yv[k]);
      }
      if (lane == 0) {
        if (mean) mean[r] = mu;
        rstd[r] = rs;
      }
      const real mTerm = pairMask ? (real)1e9f * (pairMask[r] - (real)1.f) : (real)0;
#pragma unroll
      for (int h = 0; h < HB; ++h) {
        real dot = yv[0] * Ws[h][lane] + yv[1] * Ws[h][lane + 32] + yv[2] * Ws[h][lane + 64] + yv[3] * Ws[h][lane + 96];
        for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
        if (lane == 0) nbS[h][j] = dot + mTerm;
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HB * TR; i += 256) {
      const int h = i >> 6, j = i & 63;
      if (j < rem) nb[(size_t)h * rows + t0 + j] = nbS[h][j];
    }
    __syncthreads();
  }
}

template <class Y, class X>
inline LnSave af2LnFwd(const LayerNorm& ln, const X* x, Y* y, size_t rows, int inner = 0) {
  if (!rows || ln.C <= 0) return {};
#ifndef GRAD_F64
  const bool sb = BF16 && (ln.saveBf || sizeof(X) == 2);
  if (sb) {
    const bool reg = ln.C == 64 || ln.C == 128 || ln.C == 256;
    LnSave s{nullptr, reg ? nullptr : ARENA.get(rows), ARENA.get(rows)};
    bf* xb = bfGet(rows * ln.C);
    if (ln.C == 64) af2LnFwdRegK<2, Y, bf, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, nullptr, s.rstd, rows, ln.eps, xb, inner);
    else if (ln.C == 128) af2LnFwdRegK<4, Y, bf, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, nullptr, s.rstd, rows, ln.eps, xb, inner);
    else if (ln.C == 256) af2LnFwdRegK<8, Y, bf, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, nullptr, s.rstd, rows, ln.eps, xb, inner);
    else lnFwdK<Y, bf, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.C, ln.eps, xb, inner);
    s.xb = xb;
    return s;
  }
#endif
  if (inner) { fprintf(stderr, "af2LnFwd: a transposed read needs BF16 and saveBf\n"); exit(1); }
  LnSave s{reinterpret_cast<const real*>(x), ARENA.get(rows), ARENA.get(rows)};
  if (ln.C == 64) af2LnFwdRegK<2, Y, real, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.eps, (real*)nullptr, 0);
  else if (ln.C == 128) af2LnFwdRegK<4, Y, real, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.eps, (real*)nullptr, 0);
  else if (ln.C == 256) af2LnFwdRegK<8, Y, real, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.eps, (real*)nullptr, 0);
  else lnFwdK<Y, Y, X><<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.C, ln.eps);
  return s;
}

// Packed [wk | wv | wg] [C, 2 D + H D] for GlobalAttention (and wo [H D, C] in BF16)
template <class WT>
__global__ void packGaWbK(WT* __restrict__ W, const real* __restrict__ wk, const real* __restrict__ wv,
                          const real* __restrict__ wg, const real* __restrict__ wo, int C, int D, int HD,
                          size_t wOff, size_t nWo) {
  const int P = 2 * D + HD;
  const size_t n1 = (size_t)C * P, t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n1) {
    const int col = (int)(t % P), c = (int)(t / P);
    const real v = col < D ? wk[(size_t)c * D + col]
                 : col < 2 * D ? wv[(size_t)c * D + (col - D)]
                 : wg[(size_t)c * HD + (col - 2 * D)];
    str(W + t, v);
  } else if (wo && t - n1 < nWo) {
    str(W + wOff + (t - n1), wo[t - n1]);
  }
}
__global__ void unpackGaGradK(const real* __restrict__ dW, real* __restrict__ gwk, real* __restrict__ gwv,
                              real* __restrict__ gwg, int C, int D, int HD) {
  const int P = 2 * D + HD;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * P) return;
  const int col = (int)(t % P), c = (int)(t / P);
  if (col < D) { if (gwk) gwk[(size_t)c * D + col] += dW[t]; }
  else if (col < 2 * D) { if (gwv) gwv[(size_t)c * D + (col - D)] += dW[t]; }
  else if (gwg) gwg[(size_t)c * HD + (col - 2 * D)] += dW[t];
}

// One block a column b; all 256 threads reduce msum, qa [C] and q [H D], then 8 warps compute softmax + wa [H, D]
template <class XT, class KVGT>
__global__ void gaFwdFastK(const XT* __restrict__ x, const real* __restrict__ mask, const real* __restrict__ wq,
                           const KVGT* __restrict__ kvg, real* __restrict__ q, real* __restrict__ w,
                           real* __restrict__ wa, real* __restrict__ qaOut, real* __restrict__ invMsum,
                           int B, int S, int C, int H, int D) {
  const int b = blockIdx.x, HD = H * D, P = 2 * D + HD;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  extern __shared__ real sh[];
  real* qa = sh;                  // [C]
  real* qs = qa + C;              // [HD]
  real* part = qs + HD;           // [256]
  __shared__ real warpM[8], sInvM;
  const XT* xb = x + (size_t)b * S * C;
  const real* mb = mask + (size_t)b * S;
  real ms = 0;
  for (int s = threadIdx.x; s < S; s += 256) ms += mb[s];
  for (int o = 16; o; o >>= 1) ms += __shfl_xor_sync(~0u, ms, o);
  if (lane == 0) warpM[warp] = ms;
  __syncthreads();
  if (threadIdx.x == 0) {
    real tot = 0;
    for (int u = 0; u < 8; ++u) tot += warpM[u];
    sInvM = (real)1 / (tot + (real)1e-10f);
    invMsum[b] = sInvM;
  }
  const int RG = (C <= 128 && 256 % C == 0) ? 256 / C : 1;
  if (RG > 1) {
    const int rg = (int)threadIdx.x / C, c = (int)threadIdx.x % C;
    real a = 0;
    for (int s = rg; s < S; s += RG) a += mb[s] * (real)ldr(xb + (size_t)s * C + c);
    part[rg * C + c] = a;
    __syncthreads();
    if (rg == 0) {
      real sumA = part[c];
      for (int r = 1; r < RG; ++r) sumA += part[r * C + c];
      const real v = sumA * sInvM;
      qa[c] = v;
      qaOut[(size_t)b * C + c] = v;
    }
  } else {
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += 256) {
      real a = 0;
      for (int s = 0; s < S; ++s) a += mb[s] * (real)ldr(xb + (size_t)s * C + c);
      const real v = a * sInvM;
      qa[c] = v;
      qaOut[(size_t)b * C + c] = v;
    }
  }
  __syncthreads();
  const real scale = rsqrt((real)D);
  const int QG = (HD <= 128 && 256 % HD == 0) ? 256 / HD : 1;
  if (QG > 1) {
    const int qg = (int)threadIdx.x / HD, t = (int)threadIdx.x % HD;
    real a = 0;
    for (int c = qg; c < C; c += QG) a += qa[c] * wq[(size_t)c * HD + t];
    part[qg * HD + t] = a;
    __syncthreads();
    if (qg == 0) {
      real sumQ = part[t];
      for (int r = 1; r < QG; ++r) sumQ += part[r * HD + t];
      const real v = sumQ * scale;
      qs[t] = v;
      q[(size_t)b * HD + t] = v;
    }
  } else {
    for (int t = threadIdx.x; t < HD; t += 256) {
      real a = 0;
      for (int c = 0; c < C; ++c) a += qa[c] * wq[(size_t)c * HD + t];
      const real v = a * scale;
      qs[t] = v;
      q[(size_t)b * HD + t] = v;
    }
  }
  __syncthreads();
  for (int h = warp; h < H; h += 8) {
    real* wr = w + ((size_t)b * H + h) * S;
    real mx = -INFINITY;
    for (int s = lane; s < S; s += 32) {
      const KVGT* kr = kvg + ((size_t)b * S + s) * P;
      real a = 0;
      for (int d = 0; d < D; ++d) a += qs[h * D + d] * (real)ldr(kr + d);
      a += (real)1e9f * (mb[s] - (real)1.f);
      wr[s] = a;
      mx = fmax(mx, a);
    }
    for (int o = 16; o; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
    real sum = 0;
    for (int s = lane; s < S; s += 32) {
      const real e = exp(wr[s] - mx);
      wr[s] = e;
      sum += e;
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if (D == 8) {
      real acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int s = lane; s < S; s += 32) {
        const real p = wr[s] / sum;
        wr[s] = p;
        const KVGT* vr = kvg + ((size_t)b * S + s) * P + 8;
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[d] += p * (real)ldr(vr + d);
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        real v = acc[d];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
        if (lane == 0) wa[((size_t)b * H + h) * 8 + d] = v;
      }
    } else {
      for (int s = lane; s < S; s += 32) wr[s] /= sum;
      __syncwarp();
      for (int d = 0; d < D; ++d) {
        real a = 0;
        for (int s = lane; s < S; s += 32) a += wr[s] * (real)ldr(kvg + ((size_t)b * S + s) * P + D + d);
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
        if (lane == 0) wa[((size_t)b * H + h) * D + d] = a;
      }
    }
  }
}

// y[b, s, hd] = wa[b, hd] * g[b, s, hd] (g at kvg + 2 D, row stride P)
template <class KVGT, class YT>
__global__ void gaMixFastK(const real* __restrict__ wa, const KVGT* __restrict__ kvg, YT* __restrict__ y,
                           int B, int S, int HD, int D) {
  const int P = 2 * D + HD;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)B * S * HD) return;
  const int hd = (int)(t % HD);
  const size_t bs = t / HD;
  const int b = (int)(bs / S);
  str(y + t, wa[(size_t)b * HD + hd] * (real)ldr(kvg + bs * P + 2 * D + hd));
}

// dwa[b, hd] = sum_s dy g ; dgp (at dkvg + 2 D, stride P) = dy wa g (1 - g) ; gGate += sum_{b,s} dgp
template <class DYT, class KVGT, class DKVGT>
__global__ void gaMixBwdFastK(const DYT* __restrict__ dy, const real* __restrict__ wa, const KVGT* __restrict__ kvg,
                              real* __restrict__ dwa, DKVGT* __restrict__ dkvg, int B, int S, int HD, int D,
                              real* __restrict__ gGate, unsigned long long* __restrict__ fx) {
  const int b = blockIdx.x, P = 2 * D + HD;
  __shared__ real partA[256], partB[256];
  const int RG = (HD <= 128 && 256 % HD == 0) ? 256 / HD : 1;
  if (RG > 1) {
    const int rg = (int)threadIdx.x / HD, hd = (int)threadIdx.x % HD;
    const real wv = wa[(size_t)b * HD + hd];
    real a = 0, bs = 0;
    for (int s = rg; s < S; s += RG) {
      const size_t row = (size_t)b * S + s;
      const real dyv = ldr(dy + row * HD + hd), gv = ldr(kvg + row * P + 2 * D + hd);
      a += dyv * gv;
      DKVGT dg;
      str(&dg, dyv * wv * gv * ((real)1 - gv));
      dkvg[row * P + 2 * D + hd] = dg;
      bs += (real)ldr(&dg);
    }
    partA[rg * HD + hd] = a;
    partB[rg * HD + hd] = bs;
    __syncthreads();
    if (rg == 0) {
      real sumA = partA[hd], sumB = partB[hd];
      for (int r = 1; r < RG; ++r) { sumA += partA[r * HD + hd]; sumB += partB[r * HD + hd]; }
      dwa[(size_t)b * HD + hd] = sumA;
      if (gGate) addFx(gGate + hd, fx ? fx + hd : nullptr, sumB);
    }
    return;
  }
  for (int hd = threadIdx.x; hd < HD; hd += 256) {
    const real wv = wa[(size_t)b * HD + hd];
    real a = 0, bs = 0;
    for (int s = 0; s < S; ++s) {
      const size_t row = (size_t)b * S + s;
      const real dyv = ldr(dy + row * HD + hd), gv = ldr(kvg + row * P + 2 * D + hd);
      a += dyv * gv;
      DKVGT dg;
      str(&dg, dyv * wv * gv * ((real)1 - gv));
      dkvg[row * P + 2 * D + hd] = dg;
      bs += (real)ldr(&dg);
    }
    dwa[(size_t)b * HD + hd] = a;
    if (gGate) addFx(gGate + hd, fx ? fx + hd : nullptr, bs);
  }
}

// Softmax/attention backward for one column: dwa [H, D] -> dq [H D], dk & dv into dkvg [S, P]
template <class KVGT, class DKVGT>
__global__ void gaBwdFastK(const real* __restrict__ q, const KVGT* __restrict__ kvg, const real* __restrict__ w,
                           const real* __restrict__ dwa, real* __restrict__ dq, DKVGT* __restrict__ dkvg,
                           int B, int S, int H, int D, real* __restrict__ dsAll) {
  const int b = blockIdx.x, HD = H * D, P = 2 * D + HD;
  __shared__ real part[256];
  real* ds = dsAll + (size_t)b * H * S;
  for (int t = threadIdx.x; t < H * S; t += 256) {
    const int h = t / S, s = t % S;
    const KVGT* vr = kvg + ((size_t)b * S + s) * P + D;
    real dp = 0;
    for (int d = 0; d < D; ++d) dp += dwa[((size_t)b * H + h) * D + d] * (real)ldr(vr + d);
    ds[t] = dp;
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int h = warp; h < H; h += 8) {
    const real* wr = w + ((size_t)b * H + h) * S;
    real a = 0;
    for (int s = lane; s < S; s += 32) a += ds[h * S + s] * wr[s];
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
    for (int s = lane; s < S; s += 32) ds[h * S + s] = wr[s] * (ds[h * S + s] - a);
  }
  __syncthreads();
  const int RG = (HD <= 128 && 256 % HD == 0) ? 256 / HD : 1;
  if (RG > 1) {
    const int rg = (int)threadIdx.x / HD, hd = (int)threadIdx.x % HD;
    const int h = hd / D, d = hd % D;
    real a = 0;
    for (int s = rg; s < S; s += RG) a += ds[h * S + s] * (real)ldr(kvg + ((size_t)b * S + s) * P + d);
    part[rg * HD + hd] = a;
    __syncthreads();
    if (rg == 0) {
      real sumQ = part[hd];
      for (int r = 1; r < RG; ++r) sumQ += part[r * HD + hd];
      dq[(size_t)b * HD + hd] = sumQ;
    }
  } else {
    for (int hd = threadIdx.x; hd < HD; hd += 256) {
      const int h = hd / D, d = hd % D;
      real a = 0;
      for (int s = 0; s < S; ++s) a += ds[h * S + s] * (real)ldr(kvg + ((size_t)b * S + s) * P + d);
      dq[(size_t)b * HD + hd] = a;
    }
  }
  for (int t = threadIdx.x; t < S * D; t += 256) {
    const int s = t / D, d = t % D;
    real ak = 0, av = 0;
    for (int h = 0; h < H; ++h) {
      ak += ds[h * S + s] * q[((size_t)b * H + h) * D + d];
      av += w[((size_t)b * H + h) * S + s] * dwa[((size_t)b * H + h) * D + d];
    }
    DKVGT* dst = dkvg + ((size_t)b * S + s) * P;
    str(dst + d, ak);
    str(dst + D + d, av);
  }
}

template <class DXT>
__global__ void gaMeanBwdFastK(const real* __restrict__ mask, const real* __restrict__ invMsum,
                               const real* __restrict__ dqa, DXT* __restrict__ dx, int B, int S, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)B * S * C) return;
  const int c = (int)(t % C);
  const size_t bs = t / C;
  const int b = (int)(bs / S);
  str(dx + t, (real)ldr(dx + t) + mask[bs] * invMsum[b] * dqa[(size_t)b * C + c]);
}

#ifndef GRAD_F64
// Vectorized 8-channel bf16 gate bias+sigmoid and gate multiply
__global__ void af2GateFwdBf8K(bf* __restrict__ g, const float* __restrict__ b, size_t rows, int HD8, int ld8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * HD8) return;
  const size_t r = t / HD8, c8 = t % HD8;
  uint4* p = reinterpret_cast<uint4*>(g) + r * ld8 + c8;
  float v[8];
  bf8(*p, v);
  const float4 b0 = *reinterpret_cast<const float4*>(b + c8 * 8);
  const float4 b1 = *reinterpret_cast<const float4*>(b + c8 * 8 + 4);
  const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = 1.f / (1.f + __expf(-(v[i] + bv[i])));
  *p = bf8(v);
}
__global__ void af2GateMulBf8K(uint4* __restrict__ og, const uint4* __restrict__ ob, const uint4* __restrict__ g,
                               size_t rows, int HD8, int ld8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * HD8) return;
  const size_t r = t / HD8, c8 = t % HD8;
  float o[8], s[8], y[8];
  bf8(ob[t], o);
  bf8(g[r * ld8 + c8], s);
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = o[i] * s[i];
  og[t] = bf8(y);
}
inline void af2GateFwdBf(bf* g, const float* b, size_t rows, int HD, int ld) {
  if (!rows || HD <= 0) return;
  if (HD % 8 == 0 && ld % 8 == 0 && !(((uintptr_t)g | (uintptr_t)b) & 15))
    af2GateFwdBf8K<<<blocks(rows * (HD / 8)), 256, 0, STREAM>>>(g, b, rows, HD / 8, ld / 8);
  else gateFwdBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(g, b, rows, HD, ld);
}
inline void af2GateMulBf(bf* og, const bf* ob, const bf* g, size_t rows, int HD, int ld) {
  if (!rows || HD <= 0) return;
  if (HD % 8 == 0 && ld % 8 == 0 && !(((uintptr_t)og | (uintptr_t)ob | (uintptr_t)g) & 15))
    af2GateMulBf8K<<<blocks(rows * (HD / 8)), 256, 0, STREAM>>>(reinterpret_cast<uint4*>(og),
        reinterpret_cast<const uint4*>(ob), reinterpret_cast<const uint4*>(g), rows, HD / 8, ld / 8);
  else gateMulBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(og, ob, g, rows, HD, ld);
}
__global__ void gaMixBf8K(const float* __restrict__ wa, const uint4* __restrict__ kvg, uint4* __restrict__ y,
                          int S, int HD8, int P8, int off8) {
  const int c8 = threadIdx.x, s = blockIdx.x * blockDim.y + threadIdx.y, b = blockIdx.y;
  if (s >= S) return;
  const size_t row = (size_t)b * S + s;
  float g[8], o[8];
  bf8(kvg[row * P8 + off8 + c8], g);
  const float4 w0 = *reinterpret_cast<const float4*>(wa + ((size_t)b * HD8 + c8) * 8);
  const float4 w1 = *reinterpret_cast<const float4*>(wa + ((size_t)b * HD8 + c8) * 8 + 4);
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = wv[i] * g[i];
  y[row * HD8 + c8] = bf8(o);
}

inline GaSave gaForwardBf(const GlobalAttention& a, const bf* xb, const real* mask, real* out, int B, int S,
                          bool addBias = true) {
  if (B <= 0 || S <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0) return {};
  const size_t rows = (size_t)B * S;
  const int HD = a.H * a.D, P = 2 * a.D + HD;
  const size_t n1 = (size_t)a.C * P, wOff = align256(n1 * sizeof(bf)) / sizeof(bf), nWo = (size_t)HD * a.C;
  bf* W = bfGet(wOff + nWo);
  packGaWbK<<<blocks(n1 + nWo), 256, 0, STREAM>>>(W, a.wk.w, a.wv.w, a.wg.w, a.wo.w, a.C, a.D, HD, wOff, nWo);
  bf* kvg = bfGet(rows * P);
  mmBf(xb, W, kvg, (int)rows, a.C, P);
  af2GateFwdBf(kvg + 2 * a.D, a.bg.w, rows, HD, P);
  GaSave s{xb, kvg, bfGet(rows * HD), W, ARENA.get((size_t)B * a.H * S), ARENA.get((size_t)B * HD),
           ARENA.get((size_t)B * HD), ARENA.get((size_t)B * a.C), ARENA.get(B), B, S, true};
  gaFwdFastK<<<B, 256, (a.C + HD + 256) * sizeof(real), STREAM>>>(xb, mask, a.wq.w, kvg, s.q, s.w, s.wa,
                                                                  s.qa, s.invMsum, B, S, a.C, a.H, a.D);
  bf* y = static_cast<bf*>(s.y);
  if (HD % 8 == 0 && (HD / 8) <= 32 && 256 % (HD / 8) == 0 && P % 8 == 0 && (2 * a.D) % 8 == 0 && B <= 65535 &&
      !(((uintptr_t)kvg | (uintptr_t)y | (uintptr_t)s.wa) & 15)) {
    const int HD8 = HD / 8, by = 256 / HD8;
    gaMixBf8K<<<dim3((S + by - 1) / by, B), dim3(HD8, by), 0, STREAM>>>(s.wa, reinterpret_cast<const uint4*>(kvg),
        reinterpret_cast<uint4*>(y), S, HD8, P / 8, (2 * a.D) / 8);
  } else {
    gaMixFastK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.wa, kvg, y, B, S, HD, a.D);
  }
  mmBf(y, W + wOff, out, (int)rows, HD, a.C);
  if (addBias) biasK<<<blocks(rows * a.C), 256, 0, STREAM>>>(out, a.bo.w, rows, a.C);
  return s;
}

template <class DOUT, class DX>
inline void gaBackwardBf(GlobalAttention& a, const GaSave& s, const real* mask, const DOUT* dout, DX* dx,
                         bool accumulate) {
  if (s.B <= 0 || s.S <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0) return;
  Scratch scratch;
  const int B = s.B, S = s.S, HD = a.H * a.D, P = 2 * a.D + HD;
  const size_t rows = (size_t)B * S;
  const size_t n1 = (size_t)a.C * P, wOff = align256(n1 * sizeof(bf)) / sizeof(bf);
  const bf *xb = static_cast<const bf*>(s.x), *kvg = static_cast<const bf*>(s.kvg),
           *y = static_cast<const bf*>(s.y), *W = static_cast<const bf*>(s.W);
  const bf* db;
  if constexpr (sizeof(DOUT) == 2) {
    db = dout;
    colSumBf(a.bo.g, db, rows, a.C, a.C);
  } else {
    colSum(a.bo.g, dout, rows, a.C);
    db = toBf(dout, rows * a.C);
  }
  mmATBf(y, db, a.wo.g, (int)rows, HD, a.C);
  bf* dy = bfGet(rows * HD);
  mmBTBf(db, W + wOff, dy, (int)rows, HD, a.C);
  real* dwa = ARENA.get((size_t)B * HD);
  bf* dkvg = bfGet(rows * P);
  {
    const FixedSum fs(a.bg.g, (size_t)HD);
    gaMixBwdFastK<<<B, 256, 0, STREAM>>>(dy, s.wa, kvg, dwa, dkvg, B, S, HD, a.D, a.bg.g, fs.fx());
    fs.finish();
  }
  real* dq = ARENA.get((size_t)B * HD);
  real* dsAll = ARENA.get((size_t)B * a.H * S);
  gaBwdFastK<<<B, 256, 0, STREAM>>>(s.q, kvg, s.w, dwa, dq, dkvg, B, S, a.H, a.D, dsAll);
  GK(cudaGetLastError());
  const float scale = 1.f / sqrtf((float)a.D);
  mmAT(s.qa, dq, a.wq.g, B, a.C, HD, 1.f, scale);
  real* dqa = ARENA.get((size_t)B * a.C);
  mmBT(dq, a.wq.w, dqa, B, a.C, HD, 0.f, scale);
  if (a.wk.g || a.wv.g || a.wg.g) {
    real* dW = ARENA.get(n1);
    mmATBf(xb, dkvg, dW, (int)rows, a.C, P, 0.f);
    unpackGaGradK<<<blocks(n1), 256, 0, STREAM>>>(dW, a.wk.g, a.wv.g, a.wg.g, a.C, a.D, HD);
  }
  mmBTBf(dkvg, W, dx, (int)rows, a.C, P, accumulate ? 1.f : 0.f);
  gaMeanBwdFastK<<<blocks(rows * a.C), 256, 0, STREAM>>>(mask, s.invMsum, dqa, dx, B, S, a.C);
}
#endif

inline GaSave gaForward(const GlobalAttention& a, const real* x, const real* mask, real* out, int B, int S,
                        bool addBias = true) {
  if (B <= 0 || S <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0) return {};
  const size_t rows = (size_t)B * S;
  const int HD = a.H * a.D, P = 2 * a.D + HD;
  real* W = ARENA.get((size_t)a.C * P);
  packGaWbK<<<blocks((size_t)a.C * P), 256, 0, STREAM>>>(W, a.wk.w, a.wv.w, a.wg.w, (const real*)nullptr, a.C, a.D, HD, 0, 0);
  real* kvg = ARENA.get(rows * P);
  mm(x, W, kvg, (int)rows, a.C, P);
  gateFwdK<<<blocks(rows * HD), 256, 0, STREAM>>>(kvg + 2 * a.D, a.bg.w, rows, HD, P);
  GaSave s{x, kvg, ARENA.get(rows * HD), W, ARENA.get((size_t)B * a.H * S), ARENA.get((size_t)B * HD),
           ARENA.get((size_t)B * HD), ARENA.get((size_t)B * a.C), ARENA.get(B), B, S, false};
  gaFwdFastK<<<B, 256, (a.C + HD + 256) * sizeof(real), STREAM>>>(x, mask, a.wq.w, kvg, s.q, s.w, s.wa,
                                                                  s.qa, s.invMsum, B, S, a.C, a.H, a.D);
  real* y = static_cast<real*>(s.y);
  gaMixFastK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.wa, kvg, y, B, S, HD, a.D);
  mm(y, a.wo.w, out, (int)rows, HD, a.C);
  if (addBias) biasK<<<blocks(rows * a.C), 256, 0, STREAM>>>(out, a.bo.w, rows, a.C);
  return s;
}
inline void gaBackward(GlobalAttention& a, const GaSave& s, const real* mask, const real* dout, real* dx,
                       bool accumulate) {
  if (s.B <= 0 || s.S <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0) return;
#ifndef GRAD_F64
  if (s.bf) { gaBackwardBf(a, s, mask, dout, dx, accumulate); return; }
#endif
  Scratch scratch;
  const int B = s.B, S = s.S, HD = a.H * a.D, P = 2 * a.D + HD;
  const size_t rows = (size_t)B * S, n1 = (size_t)a.C * P;
  const real *x = static_cast<const real*>(s.x), *kvg = static_cast<const real*>(s.kvg),
             *y = static_cast<const real*>(s.y), *W = static_cast<const real*>(s.W);
  colSum(a.bo.g, dout, rows, a.C);
  mmAT(y, dout, a.wo.g, (int)rows, HD, a.C);
  real* dy = ARENA.get(rows * HD);
  mmBT(dout, a.wo.w, dy, (int)rows, HD, a.C);
  real *dwa = ARENA.get((size_t)B * HD), *dkvg = ARENA.get(rows * P);
  {
    const FixedSum fs(a.bg.g, (size_t)HD);
    gaMixBwdFastK<<<B, 256, 0, STREAM>>>(dy, s.wa, kvg, dwa, dkvg, B, S, HD, a.D, a.bg.g, fs.fx());
    fs.finish();
  }
  real *dq = ARENA.get((size_t)B * HD), *dsAll = ARENA.get((size_t)B * a.H * S);
  gaBwdFastK<<<B, 256, 0, STREAM>>>(s.q, kvg, s.w, dwa, dq, dkvg, B, S, a.H, a.D, dsAll);
  GK(cudaGetLastError());
  const real scale = (real)1 / sqrt((real)a.D);
  mmAT(s.qa, dq, a.wq.g, B, a.C, HD, 1.f, scale);
  real* dqa = ARENA.get((size_t)B * a.C);
  mmBT(dq, a.wq.w, dqa, B, a.C, HD, 0.f, scale);
  if (a.wk.g || a.wv.g || a.wg.g) {
    real* dW = ARENA.get(n1);
    mmAT(x, dkvg, dW, (int)rows, a.C, P, 0.f);
    unpackGaGradK<<<blocks(n1), 256, 0, STREAM>>>(dW, a.wk.g, a.wv.g, a.wg.g, a.C, a.D, HD);
  }
  mmBT(dkvg, W, dx, (int)rows, a.C, P, accumulate ? 1.f : 0.f);
  gaMeanBwdFastK<<<blocks(rows * a.C), 256, 0, STREAM>>>(mask, s.invMsum, dqa, dx, B, S, a.C);
}

// ---------------------------------------------------------------- attention modules with their norms
struct RowAttn {           // MSA row attention with pair bias
  LayerNorm qn, pn;
  Param feat2d;            // [Cz, H]
  Attention at;
};
struct TriAttn {           // triangle attention (starting node: per_row; ending node: per_column)
  LayerNorm qn;
  Param feat2d;            // [Cz, H]
  Attention at;
  bool perColumn = false;
};
struct ColAttn {           // the main stack's MSA column attention
  LayerNorm qn;
  Attention at;
};
struct ColGlobal {
  LayerNorm qn;
  GlobalAttention at;
};

// nb[h, q, k] = sum_c pn[q, k, c] w[c, h] (+ 1e9 (pairMask - 1) for the row attention): pn [L L, Cz] -> [H, L L]
inline void pairBias(const real* pn, const real* w, real* nb, int L, int Cz, int H) {
  Scratch scratch;
  real* t = ARENA.get((size_t)L * L * H);
  mm(pn, w, t, L * L, Cz, H);
  transpose2D(t, nb, L * L, H);
}
__global__ void addMaskBiasK(real* nb, const real* pairMask, int H, size_t LL) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)H * LL) nb[t] += 1e9f * (pairMask[t % LL] - 1.f);
}

template <int HB, class Y, class X>
inline LnSave af2LnPairBiasFwd(const LayerNorm& ln, const X* x, Y* y, size_t rows, const real* w, real* nb,
                               const real* pairMask = nullptr, int inner = 0) {
  if (!rows || ln.C <= 0) return {};
  const unsigned gr = (unsigned)std::min<size_t>((rows + 63) / 64, 1024);
#ifndef GRAD_F64
  const bool sb = BF16 && (ln.saveBf || sizeof(X) == 2);
  if (sb && ln.C == 128) {
    LnSave s{nullptr, nullptr, ARENA.get(rows)};
    bf* xb = bfGet(rows * 128);
    if (gr) af2LnPairBiasFwdK<HB, Y, bf, X><<<gr, 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, nullptr, s.rstd, rows, ln.eps, xb, inner, w, nb, pairMask);
    s.xb = xb;
    return s;
  }
#endif
  if (ln.C == 128 && !inner) {
    LnSave s{reinterpret_cast<const real*>(x), ARENA.get(rows), ARENA.get(rows)};
    if (gr) af2LnPairBiasFwdK<HB, Y, real, X><<<gr, 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.eps, (real*)nullptr, 0, w, nb, pairMask);
    return s;
  }
  real* tmpY = nullptr;
  if constexpr (std::is_same<Y, real>::value) {
    tmpY = y ? y : ARENA.get(rows * ln.C);
  } else {
    tmpY = ARENA.get(rows * ln.C);
  }
  LnSave s = af2LnFwd(ln, x, tmpY, rows, inner);
#ifndef GRAD_F64
  if constexpr (!std::is_same<Y, real>::value) {
    if (y) toBf(tmpY, y, rows * ln.C);
  }
#endif
  const int L = (int)sqrt((double)rows + 0.5);
  pairBias(tmpY, w, nb, L, ln.C, HB);
  if (pairMask) addMaskBiasK<<<blocks(rows * HB), 256, 0, STREAM>>>(nb, pairMask, HB, rows);
  return s;
}

// ---------------------------------------------------------------- the block
struct Block {
  bool extra = false, opmFirst = true;
  // BF16, the main stack: the residual states inside the block in bf16 rather than float (each link added in float
  // and rounded once; the block's input and output stay float) - a pure-bf16 PyTorch block's residual, opt-in: it
  // halves the forward's state traffic and doubles the block's error against float32
  bool bf16Res = false;
  // training's shared dropout (AF2's dropout_wrapper): off unless set; the masks come from a counter hash of
  // (dropSeed, module, position), so the remat replay and the backward regenerate them and none is stored
  bool dropout = false;
  unsigned long long dropSeed = 0;
  int Cm = 256, Cz = 128;
  Opm opm;
  RowAttn row;
  ColAttn col;
  ColGlobal colg;
  Transition msaTrans, pairTrans;
  TriMul triOut, triIn;
  TriAttn triStart, triEnd;
  Params params;
};

// every parameter, by haiku's name under the block
inline void forEachParam(Block& b, const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "/scale", l.g, C); f(n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; f(n + "/weights", l.w, (size_t)K * N); f(n + "/bias", l.b, N); };
  auto att = [&](const std::string& n, Attention& a, int C, int H, int D, int O) {
    a.C = C; a.H = H; a.D = D; a.O = O; a.gating = true;
    size_t HD = (size_t)H * D;
    f(n + "/query_w", a.wq, C * HD); f(n + "/key_w", a.wk, C * HD); f(n + "/value_w", a.wv, C * HD);
    f(n + "/gating_w", a.wg, C * HD); f(n + "/gating_b", a.bg, HD);
    f(n + "/output_w", a.wo, HD * O); f(n + "/output_b", a.bo, O);
  };
  const int Cm = b.Cm, Cz = b.Cz;
  ln("outer_product_mean/layer_norm_input", b.opm.ln, Cm);
  b.opm.C = Cm;
  lin("outer_product_mean/left_projection", b.opm.left, Cm, 32);
  lin("outer_product_mean/right_projection", b.opm.right, Cm, 32);
  f("outer_product_mean/output_w", b.opm.wo, (size_t)32 * 32 * Cz); f("outer_product_mean/output_b", b.opm.bo, Cz);
  ln("msa_row_attention_with_pair_bias/query_norm", b.row.qn, Cm);
  ln("msa_row_attention_with_pair_bias/feat_2d_norm", b.row.pn, Cz);
  f("msa_row_attention_with_pair_bias/feat_2d_weights", b.row.feat2d, (size_t)Cz * 8);
  att("msa_row_attention_with_pair_bias/attention", b.row.at, Cm, 8, Cm / 8, Cm);
  if (!b.extra) {
    ln("msa_column_attention/query_norm", b.col.qn, Cm);
    att("msa_column_attention/attention", b.col.at, Cm, 8, Cm / 8, Cm);
  } else {
    auto& g = b.colg.at;
    ln("msa_column_global_attention/query_norm", b.colg.qn, Cm);
    g.C = Cm; g.H = 8; g.D = Cm / 8;
    const std::string n = "msa_column_global_attention/attention";
    size_t HD = (size_t)g.H * g.D;
    f(n + "/query_w", g.wq, Cm * HD); f(n + "/key_w", g.wk, (size_t)Cm * g.D); f(n + "/value_w", g.wv, (size_t)Cm * g.D);
    f(n + "/gating_w", g.wg, Cm * HD); f(n + "/gating_b", g.bg, HD);
    f(n + "/output_w", g.wo, HD * Cm); f(n + "/output_b", g.bo, Cm);
  }
  ln("msa_transition/input_layer_norm", b.msaTrans.ln, Cm);
  lin("msa_transition/transition1", b.msaTrans.l1, Cm, 4 * Cm);
  lin("msa_transition/transition2", b.msaTrans.l2, 4 * Cm, Cm);
  for (auto* t : {&b.triOut, &b.triIn}) {
    std::string n = t == &b.triOut ? "triangle_multiplication_outgoing" : "triangle_multiplication_incoming";
    t->C = Cz; t->I = Cz; t->outgoing = t == &b.triOut;
    ln(n + "/left_norm_input", t->lnIn, Cz);
    ln(n + "/center_norm", t->lnCenter, Cz);
    lin(n + "/projection", t->proj, Cz, 2 * Cz);
    lin(n + "/gate", t->gate, Cz, 2 * Cz);
    lin(n + "/output_projection", t->out, Cz, Cz);
    lin(n + "/gating_linear", t->gating, Cz, Cz);
  }
  for (auto* t : {&b.triStart, &b.triEnd}) {
    std::string n = t == &b.triStart ? "triangle_attention_starting_node" : "triangle_attention_ending_node";
    t->perColumn = t == &b.triEnd;
    ln(n + "/query_norm", t->qn, Cz);
    f(n + "/feat_2d_weights", t->feat2d, (size_t)Cz * 4);
    att(n + "/attention", t->at, Cz, 4, Cz / 4, Cz);
  }
  ln("pair_transition/input_layer_norm", b.pairTrans.ln, Cz);
  lin("pair_transition/transition1", b.pairTrans.l1, Cz, 4 * Cz);
  lin("pair_transition/transition2", b.pairTrans.l2, 4 * Cz, Cz);
}

// AF2's apply_dropout on an update [A, B, C] in place: keep / (1 - rate), one draw per position with the broadcast
// axis (per_row: A, per_column: B) dropped. trans: the update is held [B, A, C] (an ending-node or column
// update before it is swapped back), its draws still those of [A, B, C]. The forward scales the update, the backward
// the update's gradient, with the same draws.
__host__ __device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
template <class T>
__global__ void dropoutK(T* x, int A, int B, int C, bool perRow, bool trans, float rate, unsigned long long seed) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C) return;
  const int c = (int)(t % C);
  const size_t r = t / C;
  int a, b;
  if (trans) { a = (int)(r % A); b = (int)(r / A); } else { a = (int)(r / B); b = (int)(r % B); }
  const unsigned long long key = perRow ? (unsigned long long)b * C + c : ((unsigned long long)a * C + c) | (1ull << 62);
  const float u = (float)(mix64(seed ^ mix64(key)) >> 40) * (1.f / 16777216.f);
  if (u < rate) str(x + t, 0); else str(x + t, ldr(x + t) / (1 - (real)rate));   // (real arithmetic: the f64 gate's)
}
// rates by module (AF2's config): row attention 0.15 per row, the four pair modules 0.25 (the ending node per
// column), every other 0
enum DropMod { DROP_ROW = 1, DROP_TRI_OUT, DROP_TRI_IN, DROP_TRI_START, DROP_TRI_END };
inline float dropRateOf(DropMod m) { return m == DROP_ROW ? 0.15f : 0.25f; }
inline const unsigned char* af2DropKeep(const Block& b, DropMod m, int A, int Bd, int C) {
  if (!b.dropout || A <= 0 || Bd <= 0 || C <= 0) return nullptr;
  return dropTable(A, Bd, C, m != DROP_TRI_END, dropRateOf(m), mix64(b.dropSeed * 8 + m));
}
inline Resid af2Resid(const Block& b, DropMod m, const real* in, int A, int Bd, int C) {
  const float rate = b.dropout ? dropRateOf(m) : 0.f;
  const bool perRow = m != DROP_TRI_END;
  return Resid{in, af2DropKeep(b, m, A, Bd, C), perRow, rate};
}
template <class T>
inline void dropout(const Block& b, DropMod m, T* x, int A, int Bd, int C, bool trans) {
  if (!b.dropout || A <= 0 || Bd <= 0 || C <= 0) return;
  const float rate = dropRateOf(m);
  dropoutK<<<blocks((size_t)A * Bd * C), 256, 0, STREAM>>>(x, A, Bd, C, m != DROP_TRI_END, trans, rate,
                                                          mix64(b.dropSeed * 8 + m));
}

// Fused output bias + optional dropout + residual add: out = base + drop(u + bias) (u may alias out when Y == real)
// With real residuals the row, triangle start and transition GEMMs can write u directly into out.
template <class Y, class BaseT>
__global__ void biasDropResK(Y* out, const real* u, const BaseT* __restrict__ base,
                             const real* __restrict__ bias, const unsigned char* __restrict__ keep,
                             int A, int B, int C, bool perRow, float rate) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C) return;
  const int c = (int)(t % C);
  real v = u[t] + (bias ? bias[c] : (real)0);
  if (keep) v = keep[dropAt(t, B, C, perRow)] == 0 ? (real)0 : v / (1 - (real)rate);
  str(out + t, (real)ldr(base + t) + v);
}
// Transposed fused output bias + optional dropout + residual add: out[b, a, c] = base[b, a, c] + drop(u[a, b, c] + bias[c])
template <class Y, class BaseT>
__global__ void swapBiasDropResK(const real* __restrict__ u, Y* __restrict__ out, const BaseT* __restrict__ base,
                                 const real* __restrict__ bias, const unsigned char* __restrict__ keep,
                                 int A, int B, int C, bool perRow, float rate) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C) return;
  const int c = (int)(t % C);
  const size_t ab = t / C;
  const int b = (int)(ab % B), a = (int)(ab / B);
  const size_t o = ((size_t)b * A + a) * C + c;
  real v = u[t] + (bias ? bias[c] : (real)0);
  if (keep) v = keep[((size_t)(perRow ? a : b) * C + c)] == 0 ? (real)0 : v / (1 - (real)rate);
  str(out + o, (real)ldr(base + o) + v);
}
__global__ void af2DropCopyK(const real* __restrict__ x, real* __restrict__ y, const unsigned char* __restrict__ keep,
                             int A, int B, int C, bool perRow, float rate) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C) return;
  y[t] = keep[dropAt(t, B, C, perRow)] == 0 ? (real)0 : x[t] / (1 - (real)rate);
}

#ifndef GRAD_F64
__global__ void biasDropRes4K(float4* out, const float4* u, const float4* __restrict__ base,
                              const float4* __restrict__ bias, const unsigned char* __restrict__ keep,
                              int A, int B, int C4, bool perRow, float rate) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C4) return;
  const int c4 = (C4 & (C4 - 1)) == 0 ? (int)(t & (C4 - 1)) : (int)(t % C4);
  const float4 uv = u[t], bv = bias ? bias[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  float v[4] = {__fadd_rn(uv.x, bv.x), __fadd_rn(uv.y, bv.y), __fadd_rn(uv.z, bv.z), __fadd_rn(uv.w, bv.w)};
  if (keep) {
    const unsigned kw = *reinterpret_cast<const unsigned*>(keep + dropAt(t * 4, B, C4 * 4, perRow));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ((kw >> (8 * i)) & 0xff) == 0 ? 0.f : v[i] / (1.f - rate);
  }
  const float4 wv = base[t];
  out[t] = make_float4(__fadd_rn(wv.x, v[0]), __fadd_rn(wv.y, v[1]), __fadd_rn(wv.z, v[2]), __fadd_rn(wv.w, v[3]));
}
__global__ void swapBiasDropRes4K(const float4* __restrict__ u, float4* __restrict__ out, const float4* __restrict__ base,
                                  const float4* __restrict__ bias, const unsigned char* __restrict__ keep,
                                  int A, int B, int C4, bool perRow, float rate) {
  const int b = blockIdx.x * blockDim.y + threadIdx.y, a = blockIdx.y;
  if (b >= B) return;
  for (int c4 = threadIdx.x; c4 < C4; c4 += (int)blockDim.x) {
    const float4 uv = u[((size_t)a * B + b) * C4 + c4];
    const float4 bv = bias ? bias[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
    float v[4] = {__fadd_rn(uv.x, bv.x), __fadd_rn(uv.y, bv.y), __fadd_rn(uv.z, bv.z), __fadd_rn(uv.w, bv.w)};
    if (keep) {
      const unsigned kw = *reinterpret_cast<const unsigned*>(keep + (size_t)(perRow ? a : b) * C4 * 4 + c4 * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = ((kw >> (8 * i)) & 0xff) == 0 ? 0.f : v[i] / (1.f - rate);
    }
    const size_t o = ((size_t)b * A + a) * C4 + c4;
    const float4 wv = base[o];
    out[o] = make_float4(__fadd_rn(wv.x, v[0]), __fadd_rn(wv.y, v[1]), __fadd_rn(wv.z, v[2]), __fadd_rn(wv.w, v[3]));
  }
}
// Division-free 2D-tiled [A, B, C] -> [B, A, C] transpose (+ optional accumulate or dropout)
__global__ void af2SwapV4K(const float4* __restrict__ in, float4* __restrict__ out, const unsigned char* __restrict__ keep,
                           int A, int B, int C4, bool accumulate, bool perRow, float rate) {
  const int b = blockIdx.x * blockDim.y + threadIdx.y, a = blockIdx.y;
  if (b >= B) return;
  for (int c4 = threadIdx.x; c4 < C4; c4 += (int)blockDim.x) {
    const float4 x = in[((size_t)a * B + b) * C4 + c4];
    float v[4] = {x.x, x.y, x.z, x.w};
    if (keep) {
      const unsigned kw = *reinterpret_cast<const unsigned*>(keep + (size_t)(perRow ? b : a) * C4 * 4 + c4 * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = ((kw >> (8 * i)) & 0xff) == 0 ? 0.f : v[i] / (1.f - rate);
    }
    const size_t o = ((size_t)b * A + a) * C4 + c4;
    if (accumulate) {
      const float4 w = out[o];
      v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
    }
    out[o] = make_float4(v[0], v[1], v[2], v[3]);
  }
}
__global__ void af2SwapBf8K(const uint4* __restrict__ in, uint4* __restrict__ out, const unsigned char* __restrict__ keep,
                            int A, int B, int C8, bool accumulate, bool perRow, float rate) {
  const int c8 = threadIdx.x, b = blockIdx.x * blockDim.y + threadIdx.y, a = blockIdx.y;
  if (b >= B) return;
  uint4 v = in[((size_t)a * B + b) * C8 + c8];
  if (keep) {
    const uint2 kk = *reinterpret_cast<const uint2*>(keep + (size_t)(perRow ? b : a) * C8 * 8 + c8 * 8);
    const unsigned kw[2] = {kk.x, kk.y};
    uint32_t* vw = &v.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned k2 = kw[i >> 1] >> (16 * (i & 1));
      const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&vw[i]);
      const __nv_bfloat162 r = __floats2bfloat162_rn(
          (k2 & 0xff) ? __low2float(x2) / (1.f - rate) : 0.f,
          ((k2 >> 8) & 0xff) ? __high2float(x2) / (1.f - rate) : 0.f);
      vw[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
  }
  const size_t o = ((size_t)b * A + a) * C8 + c8;
  if (accumulate) {
    const uint4 w = out[o];
    uint32_t* vw = &v.x;
    const uint32_t* ww = &w.x;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162 r = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(ww + k),
                                       *reinterpret_cast<const __nv_bfloat162*>(vw + k));
      vw[k] = *reinterpret_cast<const uint32_t*>(&r);
    }
  }
  out[o] = v;
}
#endif

template <class Y, class BaseT>
inline void af2BiasResAdd(Y* out, const real* u, const BaseT* base, const real* bias, const unsigned char* keep,
                          int A, int B, int C, bool perRow, float rate) {
  if (A <= 0 || B <= 0 || C <= 0) return;
#ifndef GRAD_F64
  if constexpr (std::is_same<Y, float>::value && std::is_same<BaseT, float>::value) {
    if (C % 4 == 0 && !(((uintptr_t)out | (uintptr_t)u | (uintptr_t)base | (uintptr_t)bias) & 15)) {
      biasDropRes4K<<<blocks((size_t)A * B * (C / 4)), 256, 0, STREAM>>>(reinterpret_cast<float4*>(out),
          reinterpret_cast<const float4*>(u), reinterpret_cast<const float4*>(base),
          reinterpret_cast<const float4*>(bias), keep, A, B, C / 4, perRow, rate);
      return;
    }
  }
#endif
  biasDropResK<<<blocks((size_t)A * B * C), 256, 0, STREAM>>>(out, u, base, bias, keep, A, B, C, perRow, rate);
}

template <class Y, class BaseT>
inline void af2SwapBiasResAdd(const real* u, Y* out, int A, int B, int C, const BaseT* base, const real* bias,
                              const unsigned char* keep, bool perRow, float rate) {
  if (A <= 0 || B <= 0 || C <= 0) return;
#ifndef GRAD_F64
  if constexpr (std::is_same<Y, float>::value && std::is_same<BaseT, float>::value) {
    const int C4 = C / 4;
    if (C % 4 == 0 && A <= 65535 && (C4 <= 32 ? 256 % C4 == 0 : C4 % 32 == 0) &&
        !(((uintptr_t)u | (uintptr_t)out | (uintptr_t)base | (uintptr_t)bias) & 15)) {
      const int bx = C4 <= 32 ? C4 : 32, by = 256 / bx;
      swapBiasDropRes4K<<<dim3((B + by - 1) / by, A), dim3(bx, by), 0, STREAM>>>(reinterpret_cast<const float4*>(u),
          reinterpret_cast<float4*>(out), reinterpret_cast<const float4*>(base),
          reinterpret_cast<const float4*>(bias), keep, A, B, C4, perRow, rate);
      return;
    }
  }
#endif
  swapBiasDropResK<<<blocks((size_t)A * B * C), 256, 0, STREAM>>>(u, out, base, bias, keep, A, B, C, perRow, rate);
}

template <class PD>
__global__ void af2SwapDropScalarK(const PD* __restrict__ in, PD* __restrict__ out,
                                   const unsigned char* __restrict__ keep, int A, int B, int C, bool accumulate,
                                   bool perRow, float rate) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C) return;
  const int c = (int)(t % C);
  const size_t ab = t / C;
  const int b = (int)(ab % B), a = (int)(ab / B);
  const unsigned char k = keep[(size_t)(perRow ? b : a) * C + c];
  const size_t o = ((size_t)b * A + a) * C + c;
#ifndef GRAD_F64
  if constexpr (sizeof(PD) == 2) {
    float v = k == 0 ? 0.f : __bfloat162float(in[t]) / (1.f - rate);
    if (accumulate) v += __bfloat162float(out[o]);
    out[o] = __float2bfloat16(v);
  } else
#endif
  if constexpr (sizeof(PD) == 4) {
    PD v = k == 0 ? (PD)0 : (PD)((float)in[t] / (1.f - rate));
    if (accumulate) v += out[o];
    out[o] = v;
  } else {
    PD v = k == 0 ? (PD)0 : in[t] / ((PD)1 - (PD)rate);
    if (accumulate) v += out[o];
    out[o] = v;
  }
}

template <class PD>
inline void af2Swap01(const PD* in, PD* out, int A, int B, int C, bool accumulate = false,
                      const unsigned char* keep = nullptr, bool perRow = false, float rate = 0.f) {
  if (A <= 0 || B <= 0 || C <= 0) return;
#ifndef GRAD_F64
  if constexpr (sizeof(PD) == 2) {
    const int C8 = C / 8;
    if (C % 8 == 0 && C8 <= 32 && 256 % C8 == 0 && A <= 65535 && !(((uintptr_t)in | (uintptr_t)out) & 15)) {
      const int by = 256 / C8;
      af2SwapBf8K<<<dim3((B + by - 1) / by, A), dim3(C8, by), 0, STREAM>>>(reinterpret_cast<const uint4*>(in),
          reinterpret_cast<uint4*>(out), keep, A, B, C8, accumulate, perRow, rate);
      return;
    }
  } else {
    const int C4 = C / 4;
    if (C % 4 == 0 && A <= 65535 && (C4 <= 32 ? 256 % C4 == 0 : C4 % 32 == 0) &&
        !(((uintptr_t)in | (uintptr_t)out) & 15)) {
      const int bx = C4 <= 32 ? C4 : 32, by = 256 / bx;
      af2SwapV4K<<<dim3((B + by - 1) / by, A), dim3(bx, by), 0, STREAM>>>(reinterpret_cast<const float4*>(in),
          reinterpret_cast<float4*>(out), keep, A, B, C4, accumulate, perRow, rate);
      return;
    }
  }
#endif
  if (!keep) {
    swap01(in, out, A, B, C, accumulate);
  } else {
    af2SwapDropScalarK<<<blocks((size_t)A * B * C), 256, 0, STREAM>>>(in, out, keep, A, B, C, accumulate, perRow, rate);
  }
}

// Single-kernel pack of [wq | wk | wv | wg] [C, P] + wo [H D, O] straight to bf16, and vectorized unpack of dW
#ifndef GRAD_F64
__global__ void packAttnWbK(bf* __restrict__ W, const float* __restrict__ w0, const float* __restrict__ w1,
                            const float* __restrict__ w2, const float* __restrict__ w3, const float* __restrict__ wo,
                            int C, int HD, int roles, size_t wOff, size_t nWo) {
  const int P = roles * HD;
  const size_t n1 = (size_t)C * P, t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n1) {
    const int j = (int)(t % HD);
    const size_t r = t / HD;
    const int role = (int)(r % roles), c = (int)(r / roles);
    const float* src[4] = {w0, w1, w2, w3};
    W[t] = __float2bfloat16(src[role][(size_t)c * HD + j]);
  } else if (wo && t - n1 < nWo) {
    W[wOff + (t - n1)] = __float2bfloat16(wo[t - n1]);
  }
}
__global__ void unpackAttnGradK(const float* __restrict__ dW, float* g0, float* g1, float* g2, float* g3,
                                int C, int HD, int roles) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * roles * HD) return;
  const int j = (int)(t % HD);
  const size_t r = t / HD;
  const int role = (int)(r % roles), c = (int)(r / roles);
  float* dst[4] = {g0, g1, g2, g3};
  if (dst[role]) dst[role][(size_t)c * HD + j] += dW[t];
}

// BF16 attention forward taking pre-normalised bf16 xb directly (no float staging or toBf pass)
inline AttnSave af2AttnForwardBf(const Attention& a, const bf* xb, const real* mask, const real* nb, real* out,
                                 int B, int Q, bool addBias = true) {
  if (B <= 0 || Q <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0 || a.O <= 0) return {};
  const int HD = a.H * a.D, roles = a.gating ? 4 : 3, P = roles * HD;
  const size_t rows = (size_t)B * Q;
  const size_t n1 = (size_t)a.C * P, wOff = align256(n1 * sizeof(bf)) / sizeof(bf), nWo = (size_t)HD * a.O;
  AttnSave s{};
  s.B = B; s.Q = Q; s.bf = true;
  bf* W = bfGet(wOff + nWo);
  packAttnWbK<<<blocks(n1 + nWo), 256, 0, STREAM>>>(W, a.wq.w, a.wk.w, a.wv.w, a.gating ? a.wg.w : nullptr,
                                                    a.wo.w, a.C, HD, roles, wOff, nWo);
  bf* qkvg = bfGet(rows * P);
  const bool cached = a.cachedO != nullptr;
  bf* ob;
  if (cached) { ob = reinterpret_cast<bf*>(a.cachedO); s.lse = a.cachedLse; }
  else if (a.recordTo) {
    ob = reinterpret_cast<bf*>(a.recordTo->get((rows * HD + 1) / 2)); s.lse = a.recordTo->get(2 * rows * a.H);
    a.cachedO = reinterpret_cast<real*>(ob); a.cachedLse = s.lse;
  } else { ob = bfGet(rows * HD); s.lse = ARENA.get(2 * rows * a.H); }
  s.o = reinterpret_cast<real*>(ob);
  bf* og = bfGet(rows * HD);
  mmBf(xb, W, qkvg, (int)rows, a.C, P);
  if (a.gating) af2GateFwdBf(qkvg + 3 * HD, a.bg.w, rows, HD, P);
  if (!cached) sdpaForwardBf(af2Sdpa(a, B, Q, mask, nb), qkvg, P, qkvg + HD, P, qkvg + 2 * HD, P, ob, HD, s.lse);
  if (a.gating) af2GateMulBf(og, ob, qkvg + 3 * HD, rows, HD, P);
  else GK(cudaMemcpyAsync(og, ob, rows * HD * 2, cudaMemcpyDeviceToDevice, STREAM));
  mmBf(og, W + wOff, out, (int)rows, HD, a.O);
  if (addBias) biasK<<<blocks(rows * a.O), 256, 0, STREAM>>>(out, a.bo.w, rows, a.O);
  s.x = reinterpret_cast<const real*>(xb); s.W = reinterpret_cast<real*>(W);
  s.qkvg = reinterpret_cast<real*>(qkvg); s.og = reinterpret_cast<real*>(og);
  return s;
}

template <class DOUT, class DX = real>
inline void af2AttnBackwardBf(Attention& a, const AttnSave& s, const real* mask, const real* nb, const DOUT* dout,
                              DX* dx, real* dnb, bool accumulate) {
  if (s.B <= 0 || s.Q <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0 || a.O <= 0) return;
  Scratch scratch;
  const int B = s.B, Q = s.Q, HD = a.H * a.D, roles = a.gating ? 4 : 3, P = roles * HD;
  const size_t rows = (size_t)B * Q;
  const size_t n1 = (size_t)a.C * P, wOff = align256(n1 * sizeof(bf)) / sizeof(bf);
  const bf *xb = reinterpret_cast<const bf*>(s.x), *W = reinterpret_cast<const bf*>(s.W),
           *qkvg = reinterpret_cast<const bf*>(s.qkvg), *og = reinterpret_cast<const bf*>(s.og);
  const bf* db;
  if constexpr (sizeof(DOUT) == 2) {
    db = dout;
    colSumBf(a.bo.g, db, rows, a.O, a.O);
  } else {
    colSum(a.bo.g, dout, rows, a.O);
    db = toBf(dout, rows * a.O);
  }
  mmATBf(og, db, a.wo.g, (int)rows, HD, a.O);
  bf* dog = bfGet(rows * HD);
  mmBTBf(db, W + wOff, dog, (int)rows, HD, a.O);
  const bf* ob = reinterpret_cast<const bf*>(s.o);
  bf* dqb = bfGet(rows * P);
  real* dq = ARENA.get(rows * HD);
  bool gateSummed = false;
  if (a.gating) {
    bf* dO = bfGet(rows * HD);
    real* Di = ARENA.get(rows * a.H);
    if (a.D % 8 == 0 && a.D <= 256 && !((a.D / 8) & (a.D / 8 - 1)) && P % 8 == 0 && 256 % (HD / 8) == 0) {
      gateSummed = true;
      const FixedSum fs(a.bg.g, (size_t)HD);
      gateBwdLdDiBf8K<<<432, 256, 256 / (HD / 8) * HD * sizeof(float), STREAM>>>(reinterpret_cast<const uint4*>(dog),
          reinterpret_cast<const uint4*>(ob), reinterpret_cast<const uint4*>(qkvg + 3 * HD), reinterpret_cast<uint4*>(dO),
          reinterpret_cast<uint4*>(dqb + 3 * HD), Di, rows, a.H, a.D, P, Q, a.bg.g, fs.fx());
      fs.finish();
    } else {
      gateBwdLdDiBfK<<<blocks(rows * a.H * 32), 256, 0, STREAM>>>(dog, ob, qkvg + 3 * HD, dO, dqb + 3 * HD, Di, rows,
                                                                 a.H, a.D, P, Q);
    }
    sdpaBackwardBf(af2Sdpa(a, B, Q, mask, nb, dnb), qkvg, P, qkvg + HD, P, qkvg + 2 * HD, P, dO, HD,
                   dq, HD, dqb + HD, P, dqb + 2 * HD, P, nullptr, HD, s.lse, Di, dqb, P);
  } else {
    real* Di = ARENA.get(rows * a.H);
    rowDotBfK<<<blocks(rows * a.H * 32), 256, 0, STREAM>>>(dog, ob, Di, rows, a.H, a.D, Q);
    sdpaBackwardBf(af2Sdpa(a, B, Q, mask, nb, dnb), qkvg, P, qkvg + HD, P, qkvg + 2 * HD, P, (const bf*)dog, HD,
                   dq, HD, dqb + HD, P, dqb + 2 * HD, P, nullptr, HD, s.lse, Di, dqb, P);
  }
  if (a.gating && !gateSummed) colSumBf(a.bg.g, dqb + 3 * HD, rows, HD, P);
  if (a.wq.g || a.wk.g || a.wv.g || (a.gating && a.wg.g)) {
    real* dW = ARENA.get(n1);
    mmATBf(xb, dqb, dW, (int)rows, a.C, P, 0.f);
    unpackAttnGradK<<<blocks(n1), 256, 0, STREAM>>>(dW, a.wq.g, a.wk.g, a.wv.g, a.gating ? a.wg.g : nullptr,
                                                    a.C, HD, roles);
  }
  mmBTBf(dqb, W, dx, (int)rows, a.C, P, accumulate ? 1.f : 0.f);
}
#endif

inline AttnSave af2AttnForwardFp(const Attention& a, const real* x, const real* mask, const real* nb, real* out,
                                 int B, int Q, bool addBias = true) {
  if (B <= 0 || Q <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0 || a.O <= 0) return {};
  const int HD = a.H * a.D, roles = a.gating ? 4 : 3, P = roles * HD;
  const size_t rows = (size_t)B * Q;
  AttnSave s{x, ARENA.get(rows * P), ARENA.get(rows * HD), ARENA.get(rows * HD), B, Q, ARENA.get(2 * rows * a.H),
             ARENA.get((size_t)a.C * P)};
  packRolesK<<<blocks((size_t)a.C * P), 256, 0, STREAM>>>(s.W, a.wq.w, a.wk.w, a.wv.w, a.gating ? a.wg.w : nullptr,
                                                         a.C, HD, roles, false);
  mm(x, s.W, s.qkvg, (int)rows, a.C, P);
  if (a.gating) gateFwdK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.qkvg + 3 * HD, a.bg.w, rows, HD, P);
  sdpaForward(af2Sdpa(a, B, Q, mask, nb), s.qkvg, P, s.qkvg + HD, P, s.qkvg + 2 * HD, P, s.o, HD, s.lse);
  if (a.gating) gateMulK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.og, s.o, s.qkvg + 3 * HD, rows, HD, P);
  else GK(cudaMemcpyAsync(s.og, s.o, rows * HD * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  mm(s.og, a.wo.w, out, (int)rows, HD, a.O);
  if (addBias) biasK<<<blocks(rows * a.O), 256, 0, STREAM>>>(out, a.bo.w, rows, a.O);
  return s;
}

// Transition forward with l2's bias and the residual link out = x + l2(relu(l1(LN(x)))) fused into one epilogue pass
template <class Y, class X>
inline TransSave af2TransForwardRes(const Transition& t, const X* x, Y* out, real* tmpU, size_t rows) {
  if (!rows || t.l2.N <= 0) return {};
#ifndef GRAD_F64
  if (BF16) {
    TransSave s; s.rows = rows; s.bf = true;
    bf* xn = bfGet(rows * t.ln.C);
    s.ln = af2LnFwd(t.ln, x, xn, rows);
    bf* h = bfGet(rows * t.l1.N);
    linearFwdBf(t.l1, xn, h, rows, 0.f, true);
    real* gemmOut = nullptr;
    if constexpr (std::is_same<Y, real>::value) {
      gemmOut = out;
    } else {
      gemmOut = tmpU;
    }
    {
      Scratch sc;
      const bf* w2 = toBf(t.l2.w.w, (size_t)t.l2.K * t.l2.N);
      if (t.l2.trans) mmBTBf(h, w2, gemmOut, (int)rows, t.l2.N, t.l2.K, 0.f);
      else mmBf(h, w2, gemmOut, (int)rows, t.l2.K, t.l2.N, 0.f);
    }
    af2BiasResAdd(out, gemmOut, x, t.l2.hasBias ? t.l2.b.w : nullptr, nullptr, (int)rows, 1, t.l2.N, true, 0.f);
    s.xn = reinterpret_cast<real*>(xn); s.h = reinterpret_cast<real*>(h);
    return s;
  }
#endif
  TransSave s{};
  s.rows = rows;
  s.xn = ARENA.get(rows * t.ln.C);
  s.ln = af2LnFwd(t.ln, x, s.xn, rows);
  s.h = ARENA.get(rows * t.l1.N);
  t.l1.forward(s.xn, s.h, rows);
  reluK<<<blocks(rows * t.l1.N), 256, 0, STREAM>>>(s.h, s.h, rows * t.l1.N);
  real* gemmOut = nullptr;
  if constexpr (std::is_same<Y, real>::value) {
    gemmOut = out;
  } else {
    gemmOut = tmpU;
  }
  if (t.l2.trans) mmBT(s.h, t.l2.w.w, gemmOut, (int)rows, t.l2.N, t.l2.K);
  else mm(s.h, t.l2.w.w, gemmOut, (int)rows, t.l2.K, t.l2.N);
  af2BiasResAdd(out, gemmOut, x, t.l2.hasBias ? t.l2.b.w : nullptr, nullptr, (int)rows, 1, t.l2.N, true, 0.f);
  return s;
}

// What the backward needs from the forward, per module.
struct BlockSave {
  int S, L;
  const real *msa0, *pair0;      // the block's inputs (owned by the caller)
  real *msa1, *msa2, *msa3;      // the MSA track after row attention, column attention (transposed back), transition
  real *pair1, *pair2, *pair3, *pair4, *pair5;   // after OPM (or the input), triOut, triIn, triStart, triEnd
  OpmSave opm;
  LnSave rowQ, rowP; real *rowXn, *rowPn, *rowNb; AttnSave rowA;
  LnSave colQ; real *colX, *colXn, *colMask; AttnSave colA; GaSave colG;
  TransSave msaT, pairT;
  TriMulSave tOut, tIn;
  LnSave stQ, enQ; real *stXn, *enX, *enXn, *stNb, *enNb, *pairMaskT; AttnSave stA, enA;
  real *pairOpm;                 // the pair after OPM when opm runs last
  bool enSwap80 = false;
};

inline real* clone(const real* x, size_t n) {
  real* y = ARENA.get(n);
  GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  return y;
}

// the residual chain's links on either type of state (T real: the float chain, the kernels above; T bf: a block's
// bf16 residual chain, Block::bf16Res - each link computed in float and the state rounded once)
inline void resAdd(real* y, const real* a, const real* b, size_t n) { add3(y, a, b, n); }
inline void resSwapAdd(const real* in, real* out, int A, int B, int C, const real* base) { swap01(in, out, A, B, C, false, base); }
inline void resWiden(real* y, const real* x, size_t n) {
  if (y != x) GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}
#ifndef GRAD_F64
template <class Y, class A>
__global__ void resAddK(Y* __restrict__ y, const A* __restrict__ a, const real* __restrict__ b, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) str(y + t, ldr(a + t) + b[t]);
}
__global__ void resSwapAddBfK(const real* __restrict__ in, bf* __restrict__ out, const bf* __restrict__ base, int A,
                              int B, int C) {   // out[b, a] = base[b, a] + in[a, b]
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * B * C) return;
  const int c = t % C; const size_t ab = t / C; const int b = ab % B, a = (int)(ab / B);
  const size_t o = ((size_t)b * A + a) * C + c;
  out[o] = __float2bfloat16(__bfloat162float(base[o]) + in[t]);
}
inline void resAdd(bf* y, const real* a, const real* b, size_t n) { resAddK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n); }
inline void resAdd(bf* y, const bf* a, const real* b, size_t n) { resAddK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n); }
inline void resAdd(real* y, const bf* a, const real* b, size_t n) { resAddK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n); }
inline void resSwapAdd(const real* in, bf* out, int A, int B, int C, const bf* base) {
  resSwapAddBfK<<<blocks((size_t)A * B * C), 256, 0, STREAM>>>(in, out, base, A, B, C);
}
inline void resWiden(real* y, const bf* x, size_t n) { bfToF(x, y, n); }
// the three modules a residual state feeds, from a bf16 state (BF16 only)
inline TransSave transForward(const Transition& t, const bf* x, real* out, size_t rows) { return transForwardBf(t, x, out, rows); }
inline TriMulSave triMulForward(const TriMul& m, const bf* x, const real* mask, real* out, int L) {
  return triMulForwardBf(m, x, mask, out, L);
}
inline OpmSave opmForward(const Opm& m, const bf* msa, const real* msaMask, real* pair, int S, int L) {
  return opmForwardBf(m, msa, msaMask, pair, S, L);
}
#endif

// Bytes of reusable forward scratch for one block in BF16 mode: pcur [pr Cz], tmpU [Nmax], and two ping-pong T states
inline size_t blockFwdScratchBytes(int S, int L, int Cm, int Cz, size_t elemT = sizeof(real)) {
  const size_t mr = (size_t)S * L, pr = (size_t)L * L, nmax = std::max(mr * Cm, pr * Cz);
  return align256(pr * Cz * sizeof(real)) + align256(nmax * sizeof(real)) + 2 * align256(nmax * elemT);
}

// msa [S, L, Cm], pair [L, L, Cz] -> msaOut, pairOut (may alias nothing). msaMask [S, L], pairMask [L, L].
// T: the residual states' type inside the block (real; bf with Block::bf16Res).
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
template <class T>
inline BlockSave blockForwardGemm80T(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                               real* msaOut, real* pairOut, int S, int L) {
  BlockSave s{};
  s.S = S; s.L = L; s.msa0 = msa; s.pair0 = pair;
  const int Cm = b.Cm, Cz = b.Cz;
  size_t mr = (size_t)S * L, pr = (size_t)L * L;
  // (BF16: the LayerNorms' float outputs that only the forward reads - every attention keeps its own bf16 copy of its
  // input, and the pair biases' backward recomputes theirs - from the stream-ordered pool, freed at the end: 168 MB a
  // block at L 256 that a kept block no longer holds)
  std::vector<void*> tmps;
  auto tmpOf = [&](auto* tag, size_t n) {
    using E = std::remove_pointer_t<decltype(tag)>;
#ifndef GRAD_F64
    if (BF16) { E* p; GK(cudaMallocAsync(&p, n * sizeof(E), STREAM)); tmps.push_back(p); return p; }
#endif
    return reinterpret_cast<E*>(ARENA.get((n * sizeof(E) + sizeof(real) - 1) / sizeof(real)));
  };
  auto tmp = [&](size_t n) { return tmpOf((real*)nullptr, n); };   // a float temporary
  auto st = [&](size_t n) { return tmpOf((T*)nullptr, n); };       // a residual state
  auto keep = [](T* p) { return reinterpret_cast<real*>(p); };     // (BlockSave's fields, nulled below either way)
  // (each residual link out of place, y = a + b - a copy then an add was five passes where this is three; and without
  // an OPM first the block's input is pair1 itself, not a copy of it)
  // (BF16: every residual state the block makes is a temporary - its LayerNorm saves x - mean in bf16, saveBf - so
  // only the block's own input stays float; ~10% of a block's saves)
  {
    const bool f = BF16;
    b.col.qn.saveBf = b.colg.qn.saveBf = b.triStart.qn.saveBf = b.triEnd.qn.saveBf = f;
    b.msaTrans.ln.saveBf = b.pairTrans.ln.saveBf = b.triOut.lnIn.saveBf = b.triIn.lnIn.saveBf = f;
    b.row.pn.saveBf = f && b.opmFirst;   // (otherwise its input is the block's own)
    b.opm.ln.saveBf = f && !b.opmFirst;
  }
  real* pcur = const_cast<real*>(pair);
  if (b.opmFirst) {   // (the OPM adds into its pair, which therefore stays float)
    pcur = tmp(pr * Cz);
    GK(cudaMemcpyAsync(pcur, pair, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = opmForward(b.opm, msa, msaMask, pcur, S, L);
  }
  s.pair1 = pcur;
  // MSA row attention with pair bias
  real* upd = ARENA.get(mr * Cm);
  T* msa1 = st(mr * Cm);
  bool fusedRow = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if constexpr (sizeof(T) == 4) {
    if (BF16 && Cz == 128) {
      fusedRow = true;
      bf* rowXb = bfGet(mr * Cm);
      s.rowQ = lnForward(b.row.qn, msa, rowXb, mr);
      s.rowNb = ARENA.get(pr * 8);
      s.rowP = lnForwardPairBias(b.row.pn, s.pair1, (bf*)nullptr, pr, b.row.feat2d, s.rowNb, 8, nullptr, 0, b.row.pn.saveBf, 0);
      addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(s.rowNb, pairMask, 8, pr);
      if (!b.dropout) {
        s.rowA = attnForwardBf(b.row.at, nullptr, msaMask, s.rowNb, upd, S, L, true, rowXb);
        if (!addBiasResidFloat(msa1, msa, upd, b.row.at.bo.w, mr, Cm)) {
          biasAddFloat(upd, b.row.at.bo.w, mr, Cm);
          resAdd(msa1, msa, upd, mr * Cm);
        }
      } else {
        s.rowA = attnForwardBf(b.row.at, nullptr, msaMask, s.rowNb, upd, S, L, false, rowXb);
        dropout(b, DROP_ROW, upd, S, L, Cm, false);
        resAdd(msa1, msa, upd, mr * Cm);
      }
    }
  }
#endif
  if (!fusedRow) {
    s.rowXn = tmp(mr * Cm);
    s.rowQ = lnForward(b.row.qn, msa, s.rowXn, mr);
    s.rowPn = tmp(pr * Cz);
    s.rowP = lnForward(b.row.pn, s.pair1, s.rowPn, pr);
    s.rowNb = ARENA.get(pr * 8);
    pairBias(s.rowPn, b.row.feat2d.w, s.rowNb, L, Cz, 8);
    addMaskBiasK<<<blocks(pr * 8), 256, 0, STREAM>>>(s.rowNb, pairMask, 8, pr);
    s.rowA = attnForward(b.row.at, s.rowXn, msaMask, s.rowNb, upd, S, L);
    dropout(b, DROP_ROW, upd, S, L, Cm, false);
    resAdd(msa1, msa, upd, mr * Cm);
  }
  s.msa1 = keep(msa1);
  // MSA column attention, on the transposed MSA [L, S, C]
  // (BF16: no transposed copy - the column LayerNorm reads msa1's rows in [L, S] order itself, its saved copy in that
  // order; float keeps the copy, the backward's x)
  const bool tr = BF16;
  T* colX = msa1;
  if (!tr) { colX = st(mr * Cm); swap01(msa1, colX, S, L, Cm); }
  s.colX = keep(colX);
  s.colMask = ARENA.get(mr);
  transpose(msaMask, s.colMask, S, L);
  real* updT = ARENA.get(mr * Cm);
  T* msa2 = st(mr * Cm);
  if (!b.extra) {
    bool fusedCol = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
    if constexpr (sizeof(T) == 4) {
      if (BF16) {
        fusedCol = true;
        bf* colXb = bfGet(mr * Cm);
        s.colQ = lnForward(b.col.qn, colX, colXb, mr, true, S);
        s.colA = attnForwardBf(b.col.at, nullptr, s.colMask, nullptr, updT, L, S, true, colXb);
        if (!swapBiasResidFloat(updT, msa2, msa1, b.col.at.bo.w, L, S, Cm)) {
          biasAddFloat(updT, b.col.at.bo.w, mr, Cm);
          resSwapAdd(updT, msa2, L, S, Cm, msa1);
        }
      }
    }
#endif
    if (!fusedCol) {
      s.colXn = tmp(mr * Cm);
      s.colQ = lnForward(b.col.qn, colX, s.colXn, mr, tr ? S : 0);
      s.colA = attnForward(b.col.at, s.colXn, s.colMask, nullptr, updT, L, S);
      resSwapAdd(updT, msa2, L, S, Cm, msa1);
    }
  } else {
    s.colXn = ARENA.get(mr * Cm);   // (the global attention keeps a pointer to it)
    s.colQ = lnForward(b.colg.qn, colX, s.colXn, mr, tr ? S : 0);
    s.colG = gaForward(b.colg.at, s.colXn, s.colMask, updT, L, S);
    resSwapAdd(updT, msa2, L, S, Cm, msa1);
  }
  s.msa2 = keep(msa2);
  // MSA transition
  T* msa3 = st(mr * Cm);
  bool fusedMsaT = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if constexpr (sizeof(T) == 4) {
    if (BF16 && b.msaTrans.l2.hasBias && !b.msaTrans.l2.trans) {
      fusedMsaT = true;
      s.msaT = transForwardBf(b.msaTrans, msa2, upd, mr, true);
      if (!addBiasResidFloat(msa3, msa2, upd, b.msaTrans.l2.b.w, mr, Cm)) {
        biasAddFloat(upd, b.msaTrans.l2.b.w, mr, Cm);
        resAdd(msa3, msa2, upd, mr * Cm);
      }
    }
  }
#endif
  if (!fusedMsaT) {
    s.msaT = transForward(b.msaTrans, msa2, upd, mr);
    resAdd(msa3, msa2, upd, mr * Cm);
  }
  s.msa3 = keep(msa3);
  real* pc = s.pair1;
  if (!b.opmFirst) {
    pc = tmp(pr * Cz);
    GK(cudaMemcpyAsync(pc, s.pair1, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = opmForward(b.opm, msa3, msaMask, pc, S, L);
    s.pairOpm = pc;
  }
  // triangle multiplications
  real* pu = ARENA.get(pr * Cz);
  T* pair2 = st(pr * Cz);
  T* pair3 = st(pr * Cz);
  bool fusedTri = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if constexpr (sizeof(T) == 4) {
    if (BF16 && !b.dropout) {
      fusedTri = true;
      s.tOut = triMulForwardBf(b.triOut, pc, pairMask, pair2, L, Resid{pc});
      s.tIn  = triMulForwardBf(b.triIn, pair2, pairMask, pair3, L, Resid{pair2});
    }
  }
#endif
  if (!fusedTri) {
    s.tOut = triMulForward(b.triOut, pc, pairMask, pu, L);
    dropout(b, DROP_TRI_OUT, pu, L, L, Cz, false);
    resAdd(pair2, pc, pu, pr * Cz);
    s.tIn = triMulForward(b.triIn, pair2, pairMask, pu, L);
    dropout(b, DROP_TRI_IN, pu, L, L, Cz, false);
    resAdd(pair3, pair2, pu, pr * Cz);
  }
  // triangle attention, starting node (per row)
  T* pair4 = st(pr * Cz);
  bool fusedSt = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if constexpr (sizeof(T) == 4) {
    if (BF16 && Cz == 128) {
      fusedSt = true;
      bf* stXb = bfGet(pr * Cz);
      s.stNb = ARENA.get(pr * 4);
      s.stQ = lnForwardPairBias(b.triStart.qn, pair3, stXb, pr, b.triStart.feat2d, s.stNb, 4, nullptr, 0, true, 0);
      if (!b.dropout) {
        bool done = false;
        s.stA = attnForwardBf(b.triStart.at, nullptr, pairMask, s.stNb, pair4, L, L, true, stXb, pair3, false, &done);
        if (!done) {
          if (!addBiasResidFloat(pair4, pair3, pair4, b.triStart.at.bo.w, pr, Cz)) {
            biasAddFloat(pair4, b.triStart.at.bo.w, pr, Cz);
            add(pair4, pair3, pr * Cz);
          }
        }
      } else {
        s.stA = attnForwardBf(b.triStart.at, nullptr, pairMask, s.stNb, pu, L, L, false, stXb);
        dropout(b, DROP_TRI_START, pu, L, L, Cz, false);
        resAdd(pair4, pair3, pu, pr * Cz);
      }
    }
  }
#endif
  if (!fusedSt) {
    s.stXn = tmp(pr * Cz);
    s.stQ = lnForward(b.triStart.qn, pair3, s.stXn, pr);
    s.stNb = ARENA.get(pr * 4);
    pairBias(s.stXn, b.triStart.feat2d.w, s.stNb, L, Cz, 4);
    s.stA = attnForward(b.triStart.at, s.stXn, pairMask, s.stNb, pu, L, L);
    dropout(b, DROP_TRI_START, pu, L, L, Cz, false);
    resAdd(pair4, pair3, pu, pr * Cz);
  }
  // ending node: on the transposed pair, with the transposed mask
  T* enX = pair4;   // (BF16: read transposed by the LayerNorm, as colX)
  if (!tr) { enX = st(pr * Cz); swap01(pair4, enX, L, L, Cz); }
  s.pairMaskT = ARENA.get(pr);
  transpose(pairMask, s.pairMaskT, L, L);
  T* pair5 = st(pr * Cz);
  bool fusedEn = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if constexpr (sizeof(T) == 4) {
    if (BF16 && Cz == 128) {
      fusedEn = true;
      bf* enXb = bfGet(pr * Cz);
      s.enNb = ARENA.get(pr * 4);
      s.enQ = lnForwardPairBias(b.triEnd.qn, pair4, enXb, pr, b.triEnd.feat2d, s.enNb, 4, nullptr, L, true, L);
      s.enSwap80 = true;
      if (!b.dropout) {
        bool done = false;
        s.enA = attnForwardBf(b.triEnd.at, nullptr, s.pairMaskT, s.enNb, pair5, L, L, true, enXb, pair4, true, &done);
        if (!done) {
          if (!swapBiasResidFloat(pair5, pu, pair4, b.triEnd.at.bo.w, L, L, Cz)) {
            biasAddFloat(pair5, b.triEnd.at.bo.w, pr, Cz);
            resSwapAdd(pair5, pu, L, L, Cz, pair4);
          }
          GK(cudaMemcpyAsync(pair5, pu, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
        }
      } else {
        s.enA = attnForwardBf(b.triEnd.at, nullptr, s.pairMaskT, s.enNb, pu, L, L, false, enXb);
        dropout(b, DROP_TRI_END, pu, L, L, Cz, true);
        resSwapAdd(pu, pair5, L, L, Cz, pair4);
      }
    }
  }
#endif
  if (!fusedEn) {
    s.enXn = tmp(pr * Cz);
    s.enQ = lnForward(b.triEnd.qn, enX, s.enXn, pr, tr ? L : 0);
    s.enNb = ARENA.get(pr * 4);
    pairBias(s.enXn, b.triEnd.feat2d.w, s.enNb, L, Cz, 4);
    s.enA = attnForward(b.triEnd.at, s.enXn, s.pairMaskT, s.enNb, pu, L, L);
    dropout(b, DROP_TRI_END, pu, L, L, Cz, true);
    resSwapAdd(pu, pair5, L, L, Cz, pair4);
  }
  s.pair2 = keep(pair2); s.pair3 = keep(pair3); s.pair4 = keep(pair4); s.enX = keep(enX); s.pair5 = keep(pair5);
  // pair transition
  bool fusedPairT = false;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if constexpr (sizeof(T) == 4) {
    if (BF16 && b.pairTrans.l2.hasBias && !b.pairTrans.l2.trans) {
      fusedPairT = true;
      s.pairT = transForwardBf(b.pairTrans, pair5, pu, pr, true);
      if (!addBiasResidFloat(pairOut, pair5, pu, b.pairTrans.l2.b.w, pr, Cz)) {
        biasAddFloat(pu, b.pairTrans.l2.b.w, pr, Cz);
        resAdd(pairOut, pair5, pu, pr * Cz);
      }
    }
  }
#endif
  if (!fusedPairT) {
    s.pairT = transForward(b.pairTrans, pair5, pu, pr);
    resAdd(pairOut, pair5, pu, pr * Cz);
  }
  resWiden(msaOut, msa3, mr * Cm);
  for (void* p : tmps) GK(cudaFreeAsync(p, STREAM));
  if (!tmps.empty()) {
    s.rowXn = s.rowPn = s.stXn = s.enXn = nullptr; if (!b.extra) s.colXn = nullptr;
    s.msa1 = s.msa2 = s.msa3 = s.colX = s.pair2 = s.pair3 = s.pair4 = s.enX = s.pair5 = s.pairOpm = nullptr;
    if (b.opmFirst) s.pair1 = nullptr;
  }
  return s;
}
#endif
template <class T>
inline BlockSave blockForwardT(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                               real* msaOut, real* pairOut, int S, int L, char* extScratch = nullptr) {
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  (void)extScratch;
  return blockForwardGemm80T<T>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L);
#endif
  BlockSave s{};
  s.S = S; s.L = L; s.msa0 = msa; s.pair0 = pair;
  const int Cm = b.Cm, Cz = b.Cz;
  const size_t mr = (size_t)S * L, pr = (size_t)L * L, nmax = std::max(mr * Cm, pr * Cz);
  {
    const bool f = BF16;
    b.col.qn.saveBf = b.colg.qn.saveBf = b.triStart.qn.saveBf = b.triEnd.qn.saveBf = f;
    b.msaTrans.ln.saveBf = b.pairTrans.ln.saveBf = b.triOut.lnIn.saveBf = b.triIn.lnIn.saveBf = f;
    b.row.pn.saveBf = f && b.opmFirst;
    b.opm.ln.saveBf = f && !b.opmFirst;
  }
  char* ownedScratch = nullptr;
  real *pBuf = nullptr, *tmpU = nullptr;
  T *st0 = nullptr, *st1 = nullptr;
#ifndef GRAD_F64
  if (BF16) {
    char* base = extScratch;
    if (!base) {
      GK(cudaMallocAsync(&ownedScratch, blockFwdScratchBytes(S, L, Cm, Cz, sizeof(T)), STREAM));
      base = ownedScratch;
    }
    const size_t o0 = 0, o1 = o0 + align256(pr * Cz * sizeof(real)),
                 o2 = o1 + align256(nmax * sizeof(real)), o3 = o2 + align256(nmax * sizeof(T));
    pBuf = reinterpret_cast<real*>(base + o0);
    tmpU = reinterpret_cast<real*>(base + o1);
    st0 = reinterpret_cast<T*>(base + o2);
    st1 = reinterpret_cast<T*>(base + o3);
  }
#else
  (void)extScratch;
#endif
  if (!BF16) tmpU = ARENA.get(nmax);   // (shared across modules: replaces three separate 32 MiB ARENA buffers)

  real* pcur = const_cast<real*>(pair);
  if (b.opmFirst) {
    pcur = BF16 ? pBuf : ARENA.get(pr * Cz);
    GK(cudaMemcpyAsync(pcur, pair, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = opmForward(b.opm, msa, msaMask, pcur, S, L);
  }
  s.pair1 = BF16 && b.opmFirst ? nullptr : pcur;

  // MSA row attention with pair bias: LN(pair1) -> feat2d -> transposed rowNb + maskBias in one fused pass
  s.rowNb = ARENA.get(pr * 8);
  s.rowP = af2LnPairBiasFwd<8>(b.row.pn, pcur, (real*)nullptr, pr, b.row.feat2d.w, s.rowNb, pairMask);
  T* msa1 = BF16 ? st0 : reinterpret_cast<T*>(ARENA.get(mr * Cm));
  real* rowGemm = nullptr;
  if constexpr (std::is_same<T, real>::value) {
    rowGemm = msa1;
  } else {
    rowGemm = tmpU;
  }
#ifndef GRAD_F64
  if (BF16) {
    bf* rowXb = bfGet(mr * Cm);
    s.rowQ = af2LnFwd(b.row.qn, msa, rowXb, mr);
    s.rowA = af2AttnForwardBf(b.row.at, rowXb, msaMask, s.rowNb, rowGemm, S, L, false);
  } else
#endif
  {
    s.rowXn = ARENA.get(mr * Cm);
    s.rowQ = af2LnFwd(b.row.qn, msa, s.rowXn, mr);
    s.rowA = af2AttnForwardFp(b.row.at, s.rowXn, msaMask, s.rowNb, rowGemm, S, L, false);
  }
  {
    Scratch sc;
    const unsigned char* keep = af2DropKeep(b, DROP_ROW, S, L, Cm);
    af2BiasResAdd(msa1, rowGemm, msa, b.row.at.bo.w, keep, S, L, Cm, true, dropRateOf(DROP_ROW));
  }

  // MSA column attention on transposed MSA [L, S, Cm]
  const bool tr = BF16;
  T* colX = msa1;
  if (!tr) {
    colX = reinterpret_cast<T*>(ARENA.get(mr * Cm));
    af2Swap01(msa1, colX, S, L, Cm);
    s.colX = reinterpret_cast<real*>(colX);
  }
  s.colMask = ARENA.get(mr);
  transpose2D(msaMask, s.colMask, S, L);
#ifndef GRAD_F64
  if (BF16) {
    bf* colXb = bfGet(mr * Cm);
    if (!b.extra) {
      s.colQ = af2LnFwd(b.col.qn, colX, colXb, mr, S);
      s.colA = af2AttnForwardBf(b.col.at, colXb, s.colMask, nullptr, tmpU, L, S, false);
    } else {
      s.colQ = af2LnFwd(b.colg.qn, colX, colXb, mr, S);
      s.colG = gaForwardBf(b.colg.at, colXb, s.colMask, tmpU, L, S, false);
    }
  } else
#endif
  {
    s.colXn = ARENA.get(mr * Cm);
    if (!b.extra) {
      s.colQ = af2LnFwd(b.col.qn, colX, s.colXn, mr, 0);
      s.colA = af2AttnForwardFp(b.col.at, s.colXn, s.colMask, nullptr, tmpU, L, S, false);
    } else {
      s.colQ = af2LnFwd(b.colg.qn, colX, s.colXn, mr, 0);
      s.colG = gaForward(b.colg.at, s.colXn, s.colMask, tmpU, L, S, false);
    }
  }
  T* msa2 = BF16 ? st1 : reinterpret_cast<T*>(ARENA.get(mr * Cm));
  af2SwapBiasResAdd(tmpU, msa2, L, S, Cm, msa1, b.extra ? b.colg.at.bo.w : b.col.at.bo.w, nullptr, true, 0.f);
  if (!BF16) s.msa2 = reinterpret_cast<real*>(msa2);

  // MSA transition: write straight into msaOut when opmFirst and T == real (avoids msa3 buffer + 32 MiB copy)
  T* msa3 = nullptr;
  if constexpr (std::is_same<T, real>::value) {
    msa3 = b.opmFirst ? msaOut : (BF16 ? st0 : ARENA.get(mr * Cm));
  } else {
    msa3 = st0;
  }
  s.msaT = af2TransForwardRes(b.msaTrans, msa2, msa3, tmpU, mr);
  if (!BF16 && !b.opmFirst) s.msa3 = reinterpret_cast<real*>(msa3);

  real* pc = pcur;
  if (!b.opmFirst) {
    pc = BF16 ? pBuf : ARENA.get(pr * Cz);
    GK(cudaMemcpyAsync(pc, pcur, pr * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.opm = opmForward(b.opm, msa3, msaMask, pc, S, L);
    if (!BF16) s.pairOpm = pc;
  }
  resWiden(msaOut, msa3, mr * Cm);

  // Triangle multiplications (msa1 / st0 and msa2 / st1 are now dead in BF16; msa1 is dead in FP32 too)
  T* pair2 = BF16 ? st0 : reinterpret_cast<T*>(ARENA.get(pr * Cz));
  if constexpr (std::is_same<T, real>::value) {
    s.tOut = triMulForward(b.triOut, pc, pairMask, pair2, L, af2Resid(b, DROP_TRI_OUT, pc, L, L, Cz));
  } else {
    s.tOut = triMulForward(b.triOut, pc, pairMask, tmpU, L);
    Scratch sc;
    const unsigned char* keep = af2DropKeep(b, DROP_TRI_OUT, L, L, Cz);
    af2BiasResAdd(pair2, tmpU, pc, nullptr, keep, L, L, Cz, true, dropRateOf(DROP_TRI_OUT));
  }
  T* pair3 = BF16 ? st1 : reinterpret_cast<T*>(ARENA.get(pr * Cz));
  if constexpr (std::is_same<T, real>::value) {
    s.tIn = triMulForward(b.triIn, pair2, pairMask, pair3, L, af2Resid(b, DROP_TRI_IN, pair2, L, L, Cz));
  } else {
    s.tIn = triMulForward(b.triIn, pair2, pairMask, tmpU, L);
    Scratch sc;
    const unsigned char* keep = af2DropKeep(b, DROP_TRI_IN, L, L, Cz);
    af2BiasResAdd(pair3, tmpU, pair2, nullptr, keep, L, L, Cz, true, dropRateOf(DROP_TRI_IN));
  }

  // Triangle attention, starting node (per row): fused LN + pairBias + bf16 output
  s.stNb = ARENA.get(pr * 4);
  // In FP32, msa1 is never referenced by any backward save when mr * Cm >= pr * Cz; allocate fresh if smaller
  T* pair4 = BF16 ? st0 : (mr * Cm >= pr * Cz ? msa1 : reinterpret_cast<T*>(ARENA.get(pr * Cz)));
  real* stGemm = nullptr;
  if constexpr (std::is_same<T, real>::value) {
    stGemm = pair4;
  } else {
    stGemm = tmpU;
  }
#ifndef GRAD_F64
  if (BF16) {
    bf* stXb = bfGet(pr * Cz);
    s.stQ = af2LnPairBiasFwd<4>(b.triStart.qn, pair3, stXb, pr, b.triStart.feat2d.w, s.stNb);
    s.stA = af2AttnForwardBf(b.triStart.at, stXb, pairMask, s.stNb, stGemm, L, L, false);
  } else
#endif
  {
    s.stXn = ARENA.get(pr * Cz);
    s.stQ = af2LnPairBiasFwd<4>(b.triStart.qn, pair3, s.stXn, pr, b.triStart.feat2d.w, s.stNb);
    s.stA = af2AttnForwardFp(b.triStart.at, s.stXn, pairMask, s.stNb, stGemm, L, L, false);
  }
  {
    Scratch sc;
    const unsigned char* keep = af2DropKeep(b, DROP_TRI_START, L, L, Cz);
    af2BiasResAdd(pair4, stGemm, pair3, b.triStart.at.bo.w, keep, L, L, Cz, true, dropRateOf(DROP_TRI_START));
  }

  // Triangle attention, ending node (per column): transposed LN + pairBias in one fused pass
  T* enX = pair4;
  if (!tr) {
    enX = reinterpret_cast<T*>(ARENA.get(pr * Cz));
    af2Swap01(pair4, enX, L, L, Cz);
    s.enX = reinterpret_cast<real*>(enX);
  }
  s.pairMaskT = ARENA.get(pr);
  transpose2D(pairMask, s.pairMaskT, L, L);
  s.enNb = ARENA.get(pr * 4);
#ifndef GRAD_F64
  if (BF16) {
    bf* enXb = bfGet(pr * Cz);
    s.enQ = af2LnPairBiasFwd<4>(b.triEnd.qn, enX, enXb, pr, b.triEnd.feat2d.w, s.enNb, nullptr, L);
    s.enA = af2AttnForwardBf(b.triEnd.at, enXb, s.pairMaskT, s.enNb, tmpU, L, L, false);
  } else
#endif
  {
    s.enXn = ARENA.get(pr * Cz);
    s.enQ = af2LnPairBiasFwd<4>(b.triEnd.qn, enX, s.enXn, pr, b.triEnd.feat2d.w, s.enNb);
    s.enA = af2AttnForwardFp(b.triEnd.at, s.enXn, s.pairMaskT, s.enNb, tmpU, L, L, false);
  }
  T* pair5 = BF16 ? st1 : reinterpret_cast<T*>(ARENA.get(pr * Cz));
  {
    Scratch sc;
    const unsigned char* keep = af2DropKeep(b, DROP_TRI_END, L, L, Cz);
    af2SwapBiasResAdd(tmpU, pair5, L, L, Cz, pair4, b.triEnd.at.bo.w, keep, false, dropRateOf(DROP_TRI_END));
  }
  if (!BF16) {
    s.pair2 = reinterpret_cast<real*>(pair2);
    s.pair3 = reinterpret_cast<real*>(pair3);
    s.pair5 = reinterpret_cast<real*>(pair5);
  }

  // Pair transition: write straight into pairOut
  s.pairT = af2TransForwardRes(b.pairTrans, pair5, pairOut, tmpU, pr);
  if (ownedScratch) GK(cudaFreeAsync(ownedScratch, STREAM));
  return s;
}
inline BlockSave blockForward(Block& b, const real* msa, const real* pair, const real* msaMask, const real* pairMask,
                              real* msaOut, real* pairOut, int S, int L, char* extScratch = nullptr) {
#ifndef GRAD_F64
  if (BF16 && b.bf16Res && !b.extra) return blockForwardT<bf>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, extScratch);
#endif
  return blockForwardT<real>(b, msa, pair, msaMask, pairMask, msaOut, pairOut, S, L, extScratch);
}

// the gradient of a pair bias nb = transpose(pn W) to pn and W: dnb [H, L L]
inline void pairBiasBackward(const real* pn, Param& w, const real* dnb, real* dpn, int L, int Cz, int H,
                             bool accumulate) {
  Scratch scratch;
  real* t = ARENA.get((size_t)L * L * H);
  transpose2D(dnb, t, H, L * L);              // [L L, H]
  mmAT(pn, t, w.g, L * L, Cz, H);
  mmBT(t, w.w, dpn, L * L, Cz, H, accumulate ? 1.f : 0.f);
}

// the pair gradient's buffers either way (blockBackwardT)
#ifndef GRAD_F64
inline bf* bfGetT(size_t n) { return bfGet(n); }
inline void toP(const real* x, bf* y, size_t n) { toBf(x, y, n); }
inline void fromP(const bf* x, real* y, size_t n) { bfToF(x, y, n); }
#else
inline real* bfGetT(size_t n) { return ARENA.get(n); }
#endif
inline void toP(const real* x, real* y, size_t n) { GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); }
inline void fromP(const real* x, real* y, size_t n) { GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); }

template <class DOUT, class DX>
inline void af2AttnBackward(Attention& a, const AttnSave& s, const real* mask, const real* nb, const DOUT* dout,
                            DX* dx, real* dnb, bool accumulate) {
  if (s.B <= 0 || s.Q <= 0 || a.C <= 0 || a.H <= 0 || a.D <= 0 || a.O <= 0) return;
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  attnBackward(a, s, mask, nb, dout, dx, dnb, accumulate);
  return;
#endif
#ifndef GRAD_F64
  if (s.bf) { af2AttnBackwardBf(a, s, mask, nb, dout, dx, dnb, accumulate); return; }
#endif
  if constexpr (sizeof(DOUT) == sizeof(real) && sizeof(DX) == sizeof(real)) {
    attnBackward(a, s, mask, nb, reinterpret_cast<const real*>(dout), reinterpret_cast<real*>(dx), dnb, accumulate);
  }
}

// PD: the running gradients' type - real, or bf16 in BF16 mode (the pair's and the MSA's: bindcraft2 keeps its MSA
// cotangent float; test-bf16 holds this one to autocast's level)
// dm, dp: the running gradients of the MSA and the pair, the block's output's in and its input's out (in place;
// bf16 in BF16 mode, where a stack keeps them so between blocks)
template <class PD>
inline void blockBackwardRun(Block& b, const BlockSave& s, const real* msaMask, const real* pairMask, PD* dm, PD* dp) {
  const int S = s.S, L = s.L, Cm = b.Cm, Cz = b.Cz;
  const size_t mr = (size_t)S * L, pr = (size_t)L * L;
  constexpr bool BP = sizeof(PD) == 2;
  auto getP = [&](size_t n) { return reinterpret_cast<PD*>(BP ? (real*)bfGetT(n) : ARENA.get(n)); };
  auto dropCopyP = [&](const PD* x, int A, int Bd, int C, DropMod m) -> const PD* {
    if (!b.dropout || A <= 0 || Bd <= 0 || C <= 0) return x;
    const size_t n = (size_t)A * Bd * C;
    PD* y = getP(n);
    const float rate = dropRateOf(m);
    const bool perRow = m != DROP_TRI_END;
    const unsigned char* keep = dropTable(A, Bd, C, perRow, rate, mix64(b.dropSeed * 8 + m));
#ifndef GRAD_F64
    if constexpr (BP) {
      if (C % 8 == 0 && !(((uintptr_t)x | (uintptr_t)y) & 15))
        dropCopyBf8K<<<blocks(n / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), keep, A, Bd, C, perRow, rate);
      else dropCopyBfK<<<blocks(n), 256, 0, STREAM>>>(x, y, keep, A, Bd, C, perRow, rate);
      return y;
    }
#endif
    if constexpr (!BP) {
      af2DropCopyK<<<blocks(n), 256, 0, STREAM>>>(x, y, keep, A, Bd, C, perRow, rate);
    }
    return y;
  };
  // pair transition
  { Range r("bw.pairTrans"); transBackward(b.pairTrans, s.pairT, (const PD*)dp, dp, true); }
  // ending node: pair5 = pair4 + swap(attn(enXn))
  {
    Range r("bw.triEnd");
    Scratch scratch;
    PD* dupdT = getP(pr * Cz);
    if (b.dropout) {
      const unsigned char* keep = af2DropKeep(b, DROP_TRI_END, L, L, Cz);
      af2Swap01(dp, dupdT, L, L, Cz, false, keep, false, dropRateOf(DROP_TRI_END));
    } else {
      af2Swap01(dp, dupdT, L, L, Cz);
    }
    real* dnb = ARENA.zeros(pr * 4);
    PD* dxn = getP(pr * Cz);
    af2AttnBackward(b.triEnd.at, s.enA, s.pairMaskT, s.enNb, dupdT, dxn, dnb, false);
    if (s.enSwap80) {
      lnBackwardPairBias(b.triEnd.qn, s.enQ, dxn, dp, pr, true, dnb, b.triEnd.feat2d, 4, L, L);
    } else {
      PD* dx = dupdT;   // (dupdT is dead after af2AttnBackward)
    lnBackwardPairBias(b.triEnd.qn, s.enQ, dxn, dx, pr, false, dnb, b.triEnd.feat2d, 4);
      af2Swap01(dx, dp, L, L, Cz, true);
    }
  }
  // starting node
  {
    Range r("bw.triStart");
    Scratch scratch;
    real* dnb = ARENA.zeros(pr * 4);
    PD* dxn = getP(pr * Cz);
    const PD* dst = dropCopyP(dp, L, L, Cz, DROP_TRI_START);
    af2AttnBackward(b.triStart.at, s.stA, pairMask, s.stNb, dst, dxn, dnb, false);
    lnBackwardPairBias(b.triStart.qn, s.stQ, dxn, dp, pr, true, dnb, b.triStart.feat2d, 4);
  }
  // triangle multiplications: pair3 = pair2 + tIn(pair2); pair2 = pc + tOut(pc)
  // (in place when dropout is off: both float and bf16 triMulBackward read dout whole before adding into dpair)
  {
    Scratch scratch;
    { Range r("bw.triIn"); Scratch s1; const PD* dpu = dropCopyP(dp, L, L, Cz, DROP_TRI_IN); triMulBackward(b.triIn, s.tIn, pairMask, dpu, dp); }
    { Range r("bw.triOut"); Scratch s2; const PD* dpu = dropCopyP(dp, L, L, Cz, DROP_TRI_OUT); triMulBackward(b.triOut, s.tOut, pairMask, dpu, dp); }
  }
  if (!b.opmFirst) opmBackward(b.opm, s.opm, msaMask, dp, dm);    // pc = pair1 + opm(msa3)
  // MSA transition: msa3 = msa2 + T(msa2)
  { Range r("bw.msaTrans"); transBackward(b.msaTrans, s.msaT, dm, dm, true); }
  // column attention: msa2 = msa1 + swap(col(swap(msa1)))
  {
    Scratch scratch;
    Range r("bw.col");
    PD* dupdT = getP(mr * Cm);
    af2Swap01(dm, dupdT, S, L, Cm);
    PD* dxn = getP(mr * Cm);
    PD* dx = dupdT;   // (reused after the attention backward consumes dupdT)
    if (!b.extra) {
      af2AttnBackward(b.col.at, s.colA, s.colMask, nullptr, (const PD*)dupdT, dxn, nullptr, false);
      lnBackward(b.col.qn, s.colQ, (const PD*)dxn, dx, mr, false);
    } else {
#ifndef GRAD_F64
      if (s.colG.bf) {
        gaBackwardBf(b.colg.at, s.colG, s.colMask, (const PD*)dupdT, dxn, false);
        lnBackward(b.colg.qn, s.colQ, (const PD*)dxn, dx, mr, false);
      } else
#endif
      {
        if constexpr (!BP) {
          gaBackward(b.colg.at, s.colG, s.colMask, dupdT, dxn, false);
          lnBackward(b.colg.qn, s.colQ, dxn, dx, mr, false);
        } else {
          real* t = ARENA.get(mr * Cm);
          fromP(dupdT, t, mr * Cm);
          real* dxnf = ARENA.get(mr * Cm);
          gaBackward(b.colg.at, s.colG, s.colMask, t, dxnf, false);
          lnBackward(b.colg.qn, s.colQ, dxnf, dx, mr, false);
        }
      }
    }
    af2Swap01(dx, dm, L, S, Cm, true);
  }
  // row attention: msa1 = msa + row(LN(msa), bias(LN(pair1)))
  {
    Scratch scratch;
    Range r("bw.row");
    real* dnb = ARENA.zeros(pr * 8);
    PD* dxn = getP(mr * Cm);
    const PD* drow = dropCopyP(dm, S, L, Cm, DROP_ROW);
    af2AttnBackward(b.row.at, s.rowA, msaMask, s.rowNb, drow, dxn, dnb, false);
    lnBackward(b.row.qn, s.rowQ, (const PD*)dxn, dm, mr, true);
    lnBackwardPairBias(b.row.pn, s.rowP, (const real*)nullptr, dp, pr, true, dnb, b.row.feat2d, 8);
  }
  if (b.opmFirst) { Range r("bw.opm"); opmBackward(b.opm, s.opm, msaMask, dp, dm); }    // pair1 = pair + opm(msa)
}
template <class PD>
inline void blockBackwardT(Block& b, const BlockSave& s, const real* msaMask, const real* pairMask,
                           const real* dmsaOut, const real* dpairOut, real* dmsa, real* dpair) {
  const size_t mr = (size_t)s.S * s.L, pr = (size_t)s.L * s.L;
  constexpr bool BP = sizeof(PD) == 2;
  auto getP = [&](size_t n) { return reinterpret_cast<PD*>(BP ? (real*)bfGetT(n) : ARENA.get(n)); };
  PD* dp = getP(pr * b.Cz);                   // the running gradient of the pair
  toP(dpairOut, dp, pr * b.Cz);
  PD* dm = getP(mr * b.Cm);                   // and of the MSA (bf16 as well in BF16 mode)
  toP(dmsaOut, dm, mr * b.Cm);
  blockBackwardRun(b, s, msaMask, pairMask, dm, dp);
  fromP(dm, dmsa, mr * b.Cm);
  fromP(dp, dpair, pr * b.Cz);
}
// dmsaOut, dpairOut -> dmsa, dpair (written). Every parameter gradient accumulates.
inline void blockBackward(Block& b, const BlockSave& s, const real* msaMask, const real* pairMask,
                          const real* dmsaOut, const real* dpairOut, real* dmsa, real* dpair) {
#ifndef GRAD_F64
  if (BF16) { blockBackwardT<bf>(b, s, msaMask, pairMask, dmsaOut, dpairOut, dmsa, dpair); return; }
#endif
  blockBackwardT<real>(b, s, msaMask, pairMask, dmsaOut, dpairOut, dmsa, dpair);
}

}  // namespace af2
}  // namespace grad

namespace grad {
namespace af2 {

// ---------------------------------------------------------------- a stack of blocks, rematerialised
// The forward keeps every block's INPUT (msa and pair, fp32) and nothing else; the backward replays block i's
// forward with its saves straight before block i's backward, and resets the arena after. Held: n block inputs plus
// ONE block's activations, for the price of one extra forward - AF2's own use_remat.
// KEEP TIERS (bindcraft2's): where the device has the room, the forward keeps the LAST blocks' whole saves - the
// first the backward reaches - and their backward runs on them with no replay. They live in the stack's own arena
// (`keep`, swapped in for those blocks' forwards), which a caller's Scratch around forward() cannot rewind. How many:
// keepBytes of saves, or by default what the device has free past one block's working set, measured on block 0.
// THE BF16 CARRY (BF16 mode, bf16Carry): the blocks' inputs kept in bf16 - half the stack's saved inputs - and every
// block, the first too, reads its input widened from that copy, so the forward and the backward's replay see the
// same numbers: the residual stream rounded to bf16 where one block hands it to the next (bindcraft2's bf16 chain at
// the block boundary; a pure-bf16 PyTorch block rounds it after every op). The output, msaIn/pairIn.back(), is float.
struct Stack {
  std::vector<Block> blocks;
  std::vector<real*> msaIn, pairIn;     // [n + 1]: block i's input (float; with the carry only the output, [n]), and the stack's output last
  int S = 0, L = 0;
  size_t keepBytes = SIZE_MAX;          // the kept saves' budget (SIZE_MAX: the free memory; 0: none, every block replays)
  bool bf16Carry = false;               // (BF16 mode only; off: at L 256 it is 1% slower and frees 1.4 of 3.1 GiB)
  // each block's replay and backward captured as a CUDA graph and launched as one, the exec updated in place from
  // block to block (same kernels, other pointers): 2.6% of the stack's backward at L 256. Only on a capturable STREAM
  // - not the legacy default one.
  bool graphs = true;
  Arena keep;
  std::vector<BlockSave> kept;
  std::vector<Arena::Mark> keptAt;
  size_t firstKept = 0;                 // blocks [firstKept, n) kept by the last forward
  size_t keptBlocks() const { return blocks.size() - firstKept; }
  // GRADED KEEP (bindcraft2's per-tensor tiers, BF16): blocks [1, 1 + graded) of the replayed ones keep their four
  // attentions' outputs and lse in `keep`, so their replay skips the flash forwards - ~0.8 ms of a block's forward for
  // ~70 MB at L 256, about three times what a whole kept block buys a GB. Priced before the whole blocks.
  bool gradedKeep = true;
  size_t graded = 0;
  std::vector<bool> isGraded;
  static void attnRecord(Block& b, Arena* to) {
    for (Attention* a : {&b.row.at, &b.col.at, &b.triStart.at, &b.triEnd.at}) a->recordTo = to;
  }
  static void attnClear(Block& b) {
    for (Attention* a : {&b.row.at, &b.col.at, &b.triStart.at, &b.triEnd.at}) a->recordTo = nullptr, a->cachedO = a->cachedLse = nullptr;
  }
  // the bytes a block's graded keep takes: four attentions' bf16 O and float lse (the extra stack's global column
  // attention keeps nothing)
  size_t gradedBytes(const Block& b) const {
    auto one = [](size_t rows, const Attention& a) { return rows * a.H * a.D * 2 + 2 * rows * a.H * sizeof(real); };
    const size_t mr = (size_t)S * L, pr = (size_t)L * L;
    return one(mr, b.row.at) + (b.extra ? 0 : one(mr, b.col.at)) + one(pr, b.triStart.at) + one(pr, b.triEnd.at);
  }
#ifndef GRAD_F64
  std::vector<bf*> msaInB, pairInB;     // the carry: block i's input in bf16, [n]
  real *outM = nullptr, *outP = nullptr;   // a block's float output before it is narrowed into the next's input
  bool carry = false;
#else
  static constexpr bool carry = false;
#endif
  size_t nm() const { return (size_t)S * L * blocks[0].Cm; }
  size_t np() const { return (size_t)L * L * 128; }
  size_t inputBytes() const {
    const size_t f = (size_t)(carry ? 2 : blocks.size() + 1) * (nm() + np()) * sizeof(real);
    return carry ? f + blocks.size() * (nm() + np()) * 2 : f;
  }
  void ensure(int S_, int L_) {
#ifndef GRAD_F64
    const bool c = BF16 && bf16Carry;
#else
    const bool c = false;
#endif
    if (S_ == S && L_ == L && !msaIn.empty() && c == carry) return;
    if (STREAM) {   // (the buffers are allocated here, which a stream capture forbids: prepare first)
      cudaStreamCaptureStatus cs;
      GK(cudaStreamIsCapturing(STREAM, &cs));
      if (cs != cudaStreamCaptureStatusNone) {
        fprintf(stderr, "af2::Stack: S %d, L %d first seen inside a stream capture - call prepare(S, L) (or one call) "
                "before capturing\n", S_, L_);
        exit(1);
      }
    }
    for (real* p : msaIn) if (p) GK(cudaFree(p));
    for (real* p : pairIn) if (p) GK(cudaFree(p));
    const size_t n = blocks.size();
    msaIn.assign(n + 1, nullptr); pairIn.assign(n + 1, nullptr);
    S = S_; L = L_;
#ifndef GRAD_F64
    for (bf* p : msaInB) GK(cudaFree(p));
    for (bf* p : pairInB) GK(cudaFree(p));
    msaInB.clear(); pairInB.clear();
    if (outM) { GK(cudaFree(outM)); GK(cudaFree(outP)); outM = outP = nullptr; }
    carry = c;
    if (carry) {
      msaInB.assign(n, nullptr); pairInB.assign(n, nullptr);
      for (size_t i = 0; i < n; ++i) {
        GK(cudaMalloc(&msaInB[i], nm() * sizeof(bf)));
        GK(cudaMalloc(&pairInB[i], np() * sizeof(bf)));
      }
      GK(cudaMalloc(&outM, nm() * sizeof(real))); GK(cudaMalloc(&outP, np() * sizeof(real)));
      GK(cudaMalloc(&msaIn[n], nm() * sizeof(real))); GK(cudaMalloc(&pairIn[n], np() * sizeof(real)));
      return;
    }
#endif
    for (size_t i = 0; i <= n; ++i) {
      GK(cudaMalloc(&msaIn[i], nm() * sizeof(real)));
      GK(cudaMalloc(&pairIn[i], np() * sizeof(real)));
    }
  }
  // block i's input as the forward and the replay both read it: in place, or widened from its bf16 copy into the
  // arena in use (the keep arena for a kept block, whose saves point at it)
  void input(size_t i, const real*& m, const real*& p) {
#ifndef GRAD_F64
    if (carry) {
      real *a = ARENA.get(nm()), *b = ARENA.get(np());
      fromP(msaInB[i], a, nm()); fromP(pairInB[i], b, np());
      m = a; p = b;
      return;
    }
#endif
    m = msaIn[i]; p = pairIn[i];
  }
  char* fwdScratch = nullptr;
#ifndef GRAD_F64
  void allocFwdScratch(size_t count) {
#if LF_GRAD_GEMM80
    (void)count;  // blockForwardGemm80T owns its temporaries.
#else
    if (!BF16) return;
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
      const Block& b = blocks[i];
      // Match blockForward's choice of T for the two alternating residual buffers.
      const size_t width = b.bf16Res && !b.extra ? sizeof(bf) : sizeof(real);
      bytes = std::max(bytes, blockFwdScratchBytes(S, L, b.Cm, b.Cz, width));
    }
    if (bytes) GK(cudaMallocAsync(&fwdScratch, bytes, STREAM));
#endif
  }
#endif
  // block i's forward, its output into the next block's input (narrowed, with the carry)
  BlockSave run(size_t i, const real* msaMask, const real* pairMask) {
    const size_t n = blocks.size();
    const real *m, *p;
    input(i, m, p);
    if (!carry || i + 1 == n) return blockForward(blocks[i], m, p, msaMask, pairMask, msaIn[i + 1], pairIn[i + 1], S, L, fwdScratch);
#ifndef GRAD_F64
    BlockSave s = blockForward(blocks[i], m, p, msaMask, pairMask, outM, outP, S, L, fwdScratch);
    toBf(outM, msaInB[i + 1], nm()); toBf(outP, pairInB[i + 1], np());
    return s;
#else
    return BlockSave{};
#endif
  }
  // msa/pair -> msaIn.back()/pairIn.back()
  void forward(const real* msa, const real* pair, const real* msaMask, const real* pairMask, int S_, int L_) {
    ensure(S_, L_);
#ifndef GRAD_F64
    allocFwdScratch(blocks.size());
    if (carry) { toBf(msa, msaInB[0], nm()); toBf(pair, pairInB[0], np()); }
    else
#endif
    {
      GK(cudaMemcpyAsync(msaIn[0], msa, nm() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(pairIn[0], pair, np() * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    const size_t n = blocks.size();
    keep.reset();
    kept.assign(n, BlockSave{}); keptAt.assign(n, Arena::Mark{});
    firstKept = n;
    graded = 0;
    isGraded.assign(n, false);
    for (Block& b : blocks) attnClear(b);
    size_t K = 0;
    for (size_t i = 0; i < n; ++i) {
      if (i >= 1 && i <= graded && i < n - K) {   // a graded block: its attentions' outputs into `keep`
        Scratch sc;
        keptAt[i] = keep.mark();
        isGraded[i] = true;
        attnRecord(blocks[i], &keep);
        run(i, msaMask, pairMask);
        for (Attention* a : {&blocks[i].row.at, &blocks[i].col.at, &blocks[i].triStart.at, &blocks[i].triEnd.at})
          a->recordTo = nullptr;
        continue;
      }
      if (i >= n - K) {   // a kept block: its saves (and its widened input) into `keep`
        std::swap(ARENA, keep);
        keptAt[i] = ARENA.mark();
        kept[i] = run(i, msaMask, pairMask);
        std::swap(ARENA, keep);
        continue;
      }
      Scratch sc;          // (a scope, not a reset: a caller's saves in the arena outlive the stack)
      if (i > 0 || keepBytes == 0) { run(i, msaMask, pairMask); continue; }
      // block 0 sizes the tiers: its saves' bytes, and its forward's working set as the backward's stand-in
      const Arena::Mark m = ARENA.mark();
      const size_t high = ARENA.high;
      ARENA.high = ARENA.used;
      run(i, msaMask, pairMask);
      const size_t save = ARENA.used - m.used, peak = ARENA.high - m.used;
      ARENA.high = std::max(high, ARENA.high);
      size_t budget = keepBytes;
      if (budget == SIZE_MAX) {
        size_t fr = 0, tot = 0;
        GK(cudaMemGetInfo(&fr, &tot));
        // the keep arena grows into what is free (and its own chunks); the backward's working set - one block's
        // replay and backward - comes out of the main arena's spare chunks first and what is free after
        const size_t spare = ARENA.held() - m.used, have = fr + keep.held();
        const size_t need = (size_t)(1.5 * peak) + ((size_t)1 << 30);   // (one block's backward, cuBLAS, slack)
        const size_t reserve = need > spare ? need - spare : 0;
        budget = have > reserve ? have - reserve : 0;
      }
      const size_t whole = save + save / 6 + (16u << 20);   // (an arena chunk's tail is lost: 14% measured)
      size_t g = 0;
#ifndef GRAD_F64
      if (BF16 && gradedKeep && save) g = gradedBytes(blocks[0]) + gradedBytes(blocks[0]) / 6 + (4u << 20);
#endif
      if (!save) K = 0;
      else if (!g) K = std::min(n - 1, budget / whole);
      else if (budget >= (n - 1) * g) {   // every replayed block graded, then as many whole blocks as the rest buys
        K = std::min(n - 1, (budget - (n - 1) * g) / (whole - g));
        graded = n - 1 - K;
      } else { K = 0; graded = budget / g; }
      firstKept = n - K;
    }
    if (fwdScratch) { GK(cudaFreeAsync(fwdScratch, STREAM)); fwdScratch = nullptr; }
  }
  // block i's saves for its backward: kept, or replayed into the scratch the caller holds
  BlockSave saves(size_t i, const real* msaMask, const real* pairMask) {
    if (i >= firstKept) return kept[i];
#ifndef GRAD_F64
    if (carry) {
      const real *m, *p;
      input(i, m, p);
      return blockForward(blocks[i], m, p, msaMask, pairMask, outM, outP, S, L, fwdScratch);
    }
#endif
    return blockForward(blocks[i], msaIn[i], pairIn[i], msaMask, pairMask, scratchM, scratchP, S, L, fwdScratch);
  }
  real *scratchM = nullptr, *scratchP = nullptr;
  void freeReplayOutputs() {
    if (!scratchM) return;
    GK(cudaFreeAsync(scratchM, STREAM)); GK(cudaFreeAsync(scratchP, STREAM));
    scratchM = scratchP = nullptr;
  }
  // gradients of the stack's output -> of its input (dmsa, dpair: in place)
  // PREPARE: the stack's buffers for S x L allocated now, outside any stream capture - what a caller that captures the
  // whole call into a CUDA graph (an XLA command buffer) runs once first. The kernels' other one-off work (a GEMM's
  // plan, a kernel attribute) is capture-safe under setDeterministic(true), with the arenas growable (ARENA.growable(), as
  // the training programs run it; prepare makes the stack's own); otherwise one launched call before capturing does it
  // (a GEMM's timed plan synchronises).
  void prepare(int S_, int L_) {
    ensure(S_, L_);
    if (!keep.base && keep.chunks.empty()) keep.growable();   // (the kept saves' arena mapping as it grows: no cudaMalloc)
#ifndef GRAD_F64
    ltWorkspace();   // (cuBLASLt's handle and workspace, the bf16 GEMMs')
#endif
  }
  // FORWARD ONLY: a pass no backward follows (a stopped recycle, whose output only feeds the next): every block run in
  // its own scratch with nothing kept - no keep tiers, no graded attention outputs - the output msaIn.back() /
  // pairIn.back() as forward's. (A backward after it would replay every block from its saved input, as keepBytes 0.)
  void forwardOnly(const real* msa, const real* pair, const real* msaMask, const real* pairMask, int S_, int L_) {
    const size_t kb = keepBytes;
    keepBytes = 0;
    forward(msa, pair, msaMask, pairMask, S_, L_);
    keepBytes = kb;
  }
  void backward(const real* msaMask, const real* pairMask, real* dmsa, real* dpair) {
    // With carry, saves() writes into outM and outP. Kept blocks never replay.
    if (!carry && firstKept) {
      GK(cudaMallocAsync(&scratchM, nm() * sizeof(real), STREAM));
      GK(cudaMallocAsync(&scratchP, np() * sizeof(real), STREAM));
    }
#ifndef GRAD_F64
    if (BF16) {   // the running gradients bf16 from block to block (each block's would round them on entry anyway)
      allocFwdScratch(firstKept);
      bf *bm, *bp;
      GK(cudaMallocAsync(&bm, nm() * sizeof(bf), STREAM)); GK(cudaMallocAsync(&bp, np() * sizeof(bf), STREAM));
      toBf(dmsa, bm, nm()); toBf(dpair, bp, np());
      cudaGraphExec_t ge = nullptr;
      int geKind = -1;   // (the kind of block ge was built from: kept, graded, replayed)
      // (inside a caller's capture - the whole call made a CUDA graph, as an XLA command buffer does - the blocks run
      // into that capture rather than each into its own)
      cudaStreamCaptureStatus outer = cudaStreamCaptureStatusNone;
      if (STREAM) GK(cudaStreamIsCapturing(STREAM, &outer));
      bool ranKept = false, ranReplay = false, ranGraded = false;
      for (size_t i = blocks.size(); i-- > 0;) {
        {
          Scratch sc;
          // (the first kept and the first replayed block run uncaptured: whatever a first call does once - a GEMM's
          // timed plan, an arena chunk - it does there, where nothing is being captured)
          const int kind = i >= firstKept ? 0 : isGraded[i] ? 1 : 2;
          bool& ran = kind == 0 ? ranKept : kind == 1 ? ranGraded : ranReplay;
          const bool cap = graphs && STREAM && ran && outer == cudaStreamCaptureStatusNone;
          ran = true;
          if (cap) GK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
          const BlockSave s = saves(i, msaMask, pairMask);
          blockBackwardRun<bf>(blocks[i], s, msaMask, pairMask, bm, bp);
          if (cap) {
            cudaGraph_t g;
            GK(cudaStreamEndCapture(STREAM, &g));
            cudaGraphExecUpdateResultInfo info;
            // (an exec is updated only from a block of its own kind: a graded block's replay is the plain replay
            // less its flash forwards, and cudaGraphExecUpdate from one to the other was measured to SUCCEED and
            // compute the wrong gradient - 1.4e-1 in test-bf16 - rather than refuse)
            if (ge && geKind != kind) { GK(cudaGraphExecDestroy(ge)); ge = nullptr; }
            geKind = kind;
            if (ge && cudaGraphExecUpdate(ge, g, &info) != cudaSuccess) {
              (void)cudaGetLastError();
              GK(cudaGraphExecDestroy(ge)); ge = nullptr;
            }
            if (!ge) GK(cudaGraphInstantiate(&ge, g, 0));
            GK(cudaGraphLaunch(ge, STREAM));
            GK(cudaGraphDestroy(g));
          }
        }
        if (i >= firstKept || isGraded[i]) keep.rewind(keptAt[i]);
        if (isGraded[i]) attnClear(blocks[i]);
      }
      if (ge) GK(cudaGraphExecDestroy(ge));
      firstKept = blocks.size();
      fromP(bm, dmsa, nm()); fromP(bp, dpair, np());
      GK(cudaFreeAsync(bm, STREAM)); GK(cudaFreeAsync(bp, STREAM));
      if (fwdScratch) { GK(cudaFreeAsync(fwdScratch, STREAM)); fwdScratch = nullptr; }
      freeReplayOutputs();
      return;
    }
#endif
    for (size_t i = blocks.size(); i-- > 0;) {
      {
        Scratch sc;
        const BlockSave s = saves(i, msaMask, pairMask);
        blockBackward(blocks[i], s, msaMask, pairMask, dmsa, dpair, dmsa, dpair);
      }
      if (i >= firstKept) keep.rewind(keptAt[i]);
    }
    firstKept = blocks.size();
    freeReplayOutputs();
  }
};

}  // namespace af2
}  // namespace grad
