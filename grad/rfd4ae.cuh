// RFD4-Proteina's autoencoder for training: the layer both halves share (LayerNorm throughout, no pair bias, a
// conditioning that is identically zero - so each layer's gammas, betas and output gates are one row each, made from
// norm_cond's bias and the projections, and those weights train through that row), the decoder's ends (the per-token
// features with their two embedding tables, the three heads) and the encoder's (the per-atom features with their three
// embedding tables, the mean / log-scale head). rfd4p/src/decoder.cuh's decode() and encoder.cuh's encode() (the
// deterministic arm) are what they are held to.
#pragma once
#include "rfd4p.cuh"

namespace grad {
namespace rfd4p {

#ifndef GRAD_F64
#ifndef GRAD_RFD4_BF16_COMMON
#define GRAD_RFD4_BF16_COMMON
template <class SRC>
__global__ void rfd4Pad2DBfK(const SRC* __restrict__ src, bf* __restrict__ dst, size_t rows, int C, int Cp, int maxRows) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Cp) return;
  const int c = (int)(t % Cp); const size_t r = t / Cp;
  dst[t] = (r < (size_t)maxRows && c < C) ? __float2bfloat16(ldr(src + r * C + c)) : __float2bfloat16(0.f);
}
__global__ void rfd4UnpadBiasK(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ b,
                               size_t rows, int C, int Cp, float beta) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const int c = (int)(t % C); const size_t r = t / C;
  float v = src[r * Cp + c] + (b ? b[c] : 0.f);
  dst[t] = beta == 0.f ? v : beta * dst[t] + v;
}
__global__ void rfd4UnpadAdd2DK(float* __restrict__ dst, const float* __restrict__ src, int R, int C, int Cp) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)R * C) return;
  const int c = (int)(t % C), r = (int)(t / C);
  dst[t] += src[(size_t)r * Cp + c];
}
__global__ void rfd4UnpackLinSafeK(Pack4 p, const float* __restrict__ dW, int K) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt);
  int r = 0, offR = 0, offNext = p.off[1];
  if (p.n > 1 && col >= p.off[1]) { r = 1; offR = p.off[1]; offNext = p.off[2]; }
  if (p.n > 2 && col >= p.off[2]) { r = 2; offR = p.off[2]; offNext = p.off[3]; }
  if (p.n > 3 && col >= p.off[3]) { r = 3; offR = p.off[3]; offNext = p.off[4]; }
  float* gr = r == 0 ? p.g[0] : (r == 1 ? p.g[1] : (r == 2 ? p.g[2] : p.g[3]));
  if (!gr) return;
  const bool tr = r == 0 ? p.trans[0] : (r == 1 ? p.trans[1] : (r == 2 ? p.trans[2] : p.trans[3]));
  const int j = col - offR, N = offNext - offR;
  const size_t at = tr ? (size_t)j * K + k : (size_t)k * N + j;
  gr[at] += dW[i];
}
inline void rfd4UnpackLinSafe(const Linear* const* L, int n, const float* dW) {
  const Pack4 p = pack4(L, n);
  rfd4UnpackLinSafeK<<<blocks((size_t)L[0]->K * p.off[n]), 256, 0, STREAM>>>(p, dW, L[0]->K);
}
inline float* rfd4Widen(const bf* x, size_t n) {
  float* y = ARENA.get(n);
  bfToFK<<<blocks(n), 256, 0, STREAM>>>(x, y, n);
  return y;
}
inline void rfd4ToBf(const float* x, bf* y, size_t n) {
  if (!n) return;
  if (!((uintptr_t)x & 7) && !((uintptr_t)y & 3)) toBf(x, y, n);
  else rfd4Pad2DBfK<<<blocks(n), 256, 0, STREAM>>>(x, y, 1, (int)n, (int)n, 1);
}
inline bf* rfd4ToBf(const float* x, size_t n) {
  bf* y = bfGet(n);
  rfd4ToBf(x, y, n);
  return y;
}
template <class DY>
__global__ void rfd4LnBwdFromBfK(const bf* __restrict__ xb, const DY* __restrict__ dy, const float* __restrict__ g,
                                 const float* __restrict__ rstd, float* __restrict__ dx, float* __restrict__ dg,
                                 float* __restrict__ db, unsigned long long* __restrict__ fg,
                                 unsigned long long* __restrict__ fb, size_t rows, int C, bool accumulate) {
  extern __shared__ float sh[];   // [8][2 * C]
  const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const bool needParam = (dg != nullptr) || (db != nullptr);
  if (needParam) {
    for (int i = threadIdx.x; i < warps * 2 * C; i += blockDim.x) sh[i] = 0.f;
    __syncthreads();
  }
  for (size_t r = (size_t)blockIdx.x * warps + warp; r < rows; r += (size_t)gridDim.x * warps) {
    const float rs = rstd[r];
    float s1 = 0.f, s2 = 0.f;
    for (int c = lane; c < C; c += 32) {
      const float xh = __bfloat162float(xb[r * C + c]) * rs;
      const float dv = ldr(dy + r * C + c);
      const float dh = dv * (g ? g[c] : 1.f);
      s1 += dh;
      s2 += dh * xh;
      if (needParam) {
        sh[warp * 2 * C + c] += dv * xh;
        sh[warp * 2 * C + C + c] += dv;
      }
    }
    for (int o = 16; o > 0; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
    s1 /= C; s2 /= C;
    for (int c = lane; c < C; c += 32) {
      const float xh = __bfloat162float(xb[r * C + c]) * rs;
      const float dv = ldr(dy + r * C + c);
      const float v = rs * (dv * (g ? g[c] : 1.f) - s1 - xh * s2);
      if (accumulate) dx[r * C + c] += v;
      else dx[r * C + c] = v;
    }
  }
  if (needParam) {
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
      float ag = 0.f, ab = 0.f;
      for (int w = 0; w < warps; ++w) { ag += sh[w * 2 * C + c]; ab += sh[w * 2 * C + C + c]; }
      if (dg) addFx(&dg[c], fg ? fg + c : nullptr, ag);
      if (db) addFx(&db[c], fb ? fb + c : nullptr, ab);
    }
  }
}
template <class DY>
inline void rfd4LnBwd(LayerNorm& ln, const LnSave& s, const DY* dy, float* dx, size_t rows, bool accumulate) {
  if (s.xb && lnBackwardBf(ln, s, dy, dx, rows, accumulate)) return;
  if (s.xb && ln.C <= 768) {
    const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 8), 1024);
    const bool needParam = (ln.g.g != nullptr) || (ln.b.g != nullptr);
    const size_t sh = needParam ? 8 * 2 * (size_t)ln.C * sizeof(float) : 0;
    const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C);
    rfd4LnBwdFromBfK<DY><<<gr, 256, sh, STREAM>>>(static_cast<const bf*>(s.xb), dy, ln.g.w, s.rstd, dx, ln.g.g, ln.b.g,
                                                  fg.fx(), fb.fx(), rows, ln.C, accumulate);
    fg.finish(); fb.finish();
    return;
  }
  if (s.xb && !s.x) {
    Scratch sc;
    LnSave f = s; f.xb = nullptr;
    f.x = rfd4Widen(static_cast<const bf*>(s.xb), rows * ln.C);
    f.mean = ARENA.zeros(rows);
    lnBackward(ln, f, dy, dx, rows, accumulate);
    return;
  }
  lnBackward(ln, s, dy, dx, rows, accumulate);
}
// BF16 Tensor-Core Linear forward/backward for any (K, N) (pads unaligned widths to 16-byte-aligned multiples of 8)
inline void linFwdPadBf(const Linear& l, const float* xF, const bf* xBf, float* y, size_t rows, float beta = 0.f) {
  if (!rows) return;
  const int K = l.K, N = l.N;
  if (K % 8 == 0 && N % 8 == 0) {
    Scratch sc;
    linearFwdBf(l, xBf ? xBf : rfd4ToBf(xF, rows * K), y, rows, beta);
    return;
  }
  Scratch sc;
  const int Kp = (K + 7) & ~7, Np = (N + 7) & ~7;
  const bf* xp = nullptr;
  if (Kp == K) xp = xBf ? xBf : rfd4ToBf(xF, rows * K);
  else {
    bf* buf = bfGet(rows * Kp);
    if (xBf) rfd4Pad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xBf, buf, rows, K, Kp, (int)rows);
    else rfd4Pad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xF, buf, rows, K, Kp, (int)rows);
    xp = buf;
  }
  bf* wp = bfGet((size_t)Np * Kp);
  if (l.trans) rfd4Pad2DBfK<<<blocks((size_t)Np * Kp), 256, 0, STREAM>>>(l.w.w, wp, Np, K, Kp, N);
  else rfd4Pad2DBfK<<<blocks((size_t)Kp * Np), 256, 0, STREAM>>>(l.w.w, wp, Kp, N, Np, K);
  if (Np == N) {
    if (l.trans) mmBTBf(xp, wp, y, (int)rows, N, Kp, beta);
    else mmBf(xp, wp, y, (int)rows, Kp, N, beta);
    if (l.hasBias) biasK<<<blocks(rows * N), 256, 0, STREAM>>>(y, l.b.w, rows, N);
  } else {
    float* yp = ARENA.get(rows * Np);
    if (l.trans) mmBTBf(xp, wp, yp, (int)rows, Np, Kp, 0.f);
    else mmBf(xp, wp, yp, (int)rows, Kp, Np, 0.f);
    rfd4UnpadBiasK<<<blocks(rows * N), 256, 0, STREAM>>>(y, yp, l.hasBias ? l.b.w : nullptr, rows, N, Np, beta);
  }
}
template <class DX>
inline void linBwdPadBf(Linear& l, const float* xF, const bf* xBf, const float* dyF, const bf* dyBf, DX* dx,
                        size_t rows, bool accumulate = false) {
  if (!rows) return;
  const int K = l.K, N = l.N;
  if (K % 8 == 0 && N % 8 == 0) {
    Scratch sc;
    linearBwdBf(l, xBf ? xBf : rfd4ToBf(xF, rows * K), dyBf ? dyBf : rfd4ToBf(dyF, rows * N), dx, rows, accumulate);
    return;
  }
  Scratch sc;
  const int Kp = (K + 7) & ~7, Np = (N + 7) & ~7;
  const bf* dyp = nullptr;
  if (Np == N) dyp = dyBf ? dyBf : rfd4ToBf(dyF, rows * N);
  else {
    bf* buf = bfGet(rows * Np);
    if (dyBf) rfd4Pad2DBfK<<<blocks(rows * Np), 256, 0, STREAM>>>(dyBf, buf, rows, N, Np, (int)rows);
    else rfd4Pad2DBfK<<<blocks(rows * Np), 256, 0, STREAM>>>(dyF, buf, rows, N, Np, (int)rows);
    dyp = buf;
  }
  if (l.hasBias && l.b.g) {
    if (!dyBf) colSum(l.b.g, dyF, rows, N);
    else if ((N & 1) == 0 && !((uintptr_t)dyBf & 3)) colSumBf(l.b.g, dyBf, rows, N, N);
    else {
      float* bp = ARENA.zeros(Np);
      colSumBf(bp, dyp, rows, Np, Np);
      add(l.b.g, bp, N);
    }
  }
  if (l.w.g) {
    const bf* xp = nullptr;
    if (Kp == K) xp = xBf ? xBf : rfd4ToBf(xF, rows * K);
    else {
      bf* buf = bfGet(rows * Kp);
      if (xBf) rfd4Pad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xBf, buf, rows, K, Kp, (int)rows);
      else rfd4Pad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xF, buf, rows, K, Kp, (int)rows);
      xp = buf;
    }
    if (Kp == K && Np == N) {
      if (l.trans) mmATBf(dyp, xp, l.w.g, (int)rows, N, K);
      else mmATBf(xp, dyp, l.w.g, (int)rows, K, N);
    } else {
      float* dWp = ARENA.get((size_t)Np * Kp);
      if (l.trans) {
        mmATBf(dyp, xp, dWp, (int)rows, Np, Kp, 0.f);
        rfd4UnpadAdd2DK<<<blocks((size_t)N * K), 256, 0, STREAM>>>(l.w.g, dWp, N, K, Kp);
      } else {
        mmATBf(xp, dyp, dWp, (int)rows, Kp, Np, 0.f);
        rfd4UnpadAdd2DK<<<blocks((size_t)K * N), 256, 0, STREAM>>>(l.w.g, dWp, K, N, Np);
      }
    }
  }
  if (!dx) return;
  bf* wp = bfGet((size_t)Np * Kp);
  if (l.trans) rfd4Pad2DBfK<<<blocks((size_t)Np * Kp), 256, 0, STREAM>>>(l.w.w, wp, Np, K, Kp, N);
  else rfd4Pad2DBfK<<<blocks((size_t)Kp * Np), 256, 0, STREAM>>>(l.w.w, wp, Kp, N, Np, K);
  if (Kp == K) {
    if (l.trans) mmBf(dyp, wp, dx, (int)rows, Np, K, accumulate ? 1.f : 0.f);
    else mmBTBf(dyp, wp, dx, (int)rows, K, Np, accumulate ? 1.f : 0.f);
  } else {
    float* dxp = ARENA.get(rows * Kp);
    if (l.trans) mmBf(dyp, wp, dxp, (int)rows, Np, Kp, 0.f);
    else mmBTBf(dyp, wp, dxp, (int)rows, Kp, Np, 0.f);
    if constexpr (sizeof(DX) == 4) {
      rfd4UnpadBiasK<<<blocks(rows * K), 256, 0, STREAM>>>(reinterpret_cast<float*>(dx), dxp, nullptr, rows, K, Kp,
                                                           accumulate ? 1.f : 0.f);
    } else {
      float* dxf = ARENA.get(rows * K);
      if (accumulate) bfToFK<<<blocks(rows * K), 256, 0, STREAM>>>(reinterpret_cast<const bf*>(dx), dxf, rows * K);
      rfd4UnpadBiasK<<<blocks(rows * K), 256, 0, STREAM>>>(dxf, dxp, nullptr, rows, K, Kp, accumulate ? 1.f : 0.f);
      toBf(dxf, reinterpret_cast<bf*>(dx), rows * K);
    }
  }
}
__global__ void swiSecondBfK(const bf* __restrict__ h, bf* __restrict__ g, size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  const size_t r = t / I; const int i = (int)(t % I);
  const float a = __bfloat162float(h[r * 2 * I + i]), b = __bfloat162float(h[r * 2 * I + I + i]);
  g[t] = __float2bfloat16((b / (1.f + expf(-b))) * a);
}
__global__ void swiSecondFromFBfK(const float* __restrict__ h, bf* __restrict__ hBf, bf* __restrict__ g,
                                  size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  const size_t r = t / I; const int i = (int)(t % I);
  const float a = h[r * 2 * I + i], b = h[r * 2 * I + I + i];
  if (hBf) { hBf[r * 2 * I + i] = __float2bfloat16(a); hBf[r * 2 * I + I + i] = __float2bfloat16(b); }
  g[t] = __float2bfloat16((b / (1.f + expf(-b))) * a);
}
__global__ void swiSecondBwdBfK(const bf* __restrict__ h, const bf* __restrict__ dg, bf* __restrict__ dh,
                                size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  const size_t r = t / I; const int i = (int)(t % I);
  const float a = __bfloat162float(h[r * 2 * I + i]), b = __bfloat162float(h[r * 2 * I + I + i]);
  const float d = __bfloat162float(dg[t]), s = 1.f / (1.f + expf(-b));
  dh[r * 2 * I + i] = __float2bfloat16(d * b * s);
  dh[r * 2 * I + I + i] = __float2bfloat16(d * a * (s + b * s * (1.f - s)));
}
__global__ void maskRowsToBfK(const float* __restrict__ x, const float* __restrict__ mask, bf* __restrict__ y,
                              size_t rows, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) y[t] = mask[t / C] == 0.f ? __float2bfloat16(0.f) : __float2bfloat16(x[t]);
}
struct Rfd4SgBfSave { const bf* xBf = nullptr; bf* hBf = nullptr; size_t rows = 0; };
inline Rfd4SgBfSave swiGluFwdBf(const SwiGluR& w, const bf* xBf, const float* mask, float* out, size_t rows,
                                bool save, bf* hSaveBf = nullptr) {
  Rfd4SgBfSave s{xBf, save ? (hSaveBf ? hSaveBf : bfGet(rows * 2 * w.I)) : nullptr, rows};
  Scratch sc;
  bf* gBf = bfGet(rows * w.I);
  if (w.D % 8 == 0 && (2 * w.I) % 8 == 0) {
    bf* h = save ? s.hBf : bfGet(rows * 2 * w.I);
    linearFwdBf(w.w1, xBf, h, rows);
    swiSecondBfK<<<blocks(rows * w.I), 256, 0, STREAM>>>(h, gBf, rows, w.I);
  } else {
    float* hF = ARENA.get(rows * 2 * w.I);
    linFwdPadBf(w.w1, nullptr, xBf, hF, rows);
    swiSecondFromFBfK<<<blocks(rows * w.I), 256, 0, STREAM>>>(hF, s.hBf, gBf, rows, w.I);
  }
  linFwdPadBf(w.out, nullptr, gBf, out, rows);
  maskRowsK<<<blocks(rows * w.D), 256, 0, STREAM>>>(out, mask, rows, w.D);
  return s;
}
inline void swiGluBwdBf(SwiGluR& w, const Rfd4SgBfSave& s, const float* mask, const float* dout, float* dx,
                        bool accumulate = true) {
  Scratch sc;
  const size_t rows = s.rows;
  bf* dBf = bfGet(rows * w.D);
  maskRowsToBfK<<<blocks(rows * w.D), 256, 0, STREAM>>>(dout, mask, dBf, rows, w.D);
  bf *gBf = bfGet(rows * w.I), *dgBf = bfGet(rows * w.I), *dhBf = bfGet(rows * 2 * w.I);
  swiSecondBfK<<<blocks(rows * w.I), 256, 0, STREAM>>>(s.hBf, gBf, rows, w.I);
  linBwdPadBf(w.out, nullptr, gBf, nullptr, dBf, dgBf, rows, false);
  swiSecondBwdBfK<<<blocks(rows * w.I), 256, 0, STREAM>>>(s.hBf, dgBf, dhBf, rows, w.I);
  linBwdPadBf(w.w1, nullptr, s.xBf, nullptr, dhBf, dx, rows, accumulate);
}
#endif
#endif

// ---------------------------------------------------------------- the shared layer
struct AeLayer {
  LayerNorm ncA, ncT;                 // norm_cond (its bias is the whole of the normed zero conditioning)
  Linear gA, bA, gT, bT, sA, sT;      // to_gamma.0 (bias), to_beta, the two scale_output gammas (bias)
  LayerNorm node, qn, kn;
  Linear qkv, g, out;                 // to_qkv [3D] and to_g with biases, to_out_node with its bias
  SwiGluR sg;
  int D = 0, C = 0, H = 0;
};
inline void aeLayerParams(AeLayer& l, const std::string& L, int D, int C, int H, const ParamFn& f) {
  auto lin = [&](const std::string& n, Linear& x, int K, int N, bool bias) {
    x.K = K; x.N = N; x.trans = true; x.hasBias = bias; f(n + ".weight", x.w, (size_t)K * N); if (bias) f(n + ".bias", x.b, N);
  };
  auto ln = [&](const std::string& n, LayerNorm& x, int C_) { x.C = C_; f(n + ".weight", x.g, C_); f(n + ".bias", x.b, C_); };
  l.D = D; l.C = C; l.H = H;
  ln(L + ".mhba.adaln.norm_cond", l.ncA, C); lin(L + ".mhba.adaln.to_gamma.0", l.gA, C, D, true); lin(L + ".mhba.adaln.to_beta", l.bA, C, D, false);
  ln(L + ".transition.adaln.norm_cond", l.ncT, C); lin(L + ".transition.adaln.to_gamma.0", l.gT, C, D, true);
  lin(L + ".transition.adaln.to_beta", l.bT, C, D, false);
  lin(L + ".mhba.scale_output.to_adaln_zero_gamma.0", l.sA, C, D, true);
  lin(L + ".transition.scale_output.to_adaln_zero_gamma.0", l.sT, C, D, true);
  const std::string A = L + ".mhba.mha";
  ln(A + ".node_norm", l.node, D);
  lin(A + ".to_qkv", l.qkv, D, 3 * D, true); lin(A + ".to_g", l.g, D, D, true);
  ln(A + ".q_layer_norm", l.qn, D); ln(A + ".k_layer_norm", l.kn, D);
  lin(A + ".to_out_node", l.out, D, D, true);
  l.sg.D = D; l.sg.I = 4 * D;
  lin(L + ".transition.transition.swish_linear.0", l.sg.w1, D, 8 * D, false);
  lin(L + ".transition.transition.linear_out", l.sg.out, 4 * D, D, false);
}
// the layer's six conditioning rows from a zero conditioning: LN(0) = norm_cond's bias; gamma = it W + b, beta = it W;
// the output scales a zero input's projection, their biases
struct AeCond {
  real *nA, *nT, *gA, *bA, *gT, *bT, *sA, *sT, *zero;
  LnSave lA, lT;
  void *nABf = nullptr, *nTBf = nullptr;
};
inline AeCond aeCondForward(AeLayer& l) {
  AeCond c{};
  c.zero = ARENA.zeros(l.C);
  c.nA = ARENA.get(l.C); c.lA = lnForward(l.ncA, c.zero, c.nA, 1);
  c.nT = ARENA.get(l.C); c.lT = lnForward(l.ncT, c.zero, c.nT, 1);
  c.gA = ARENA.get(l.D); l.gA.forward(c.nA, c.gA, 1); c.bA = ARENA.get(l.D); l.bA.forward(c.nA, c.bA, 1);
  c.gT = ARENA.get(l.D); l.gT.forward(c.nT, c.gT, 1); c.bT = ARENA.get(l.D); l.bT.forward(c.nT, c.bT, 1);
  c.sA = ARENA.get(l.D); l.sA.forward(c.zero, c.sA, 1); c.sT = ARENA.get(l.D); l.sT.forward(c.zero, c.sT, 1);
  return c;
}
// the rows' gradients (each [D]) -> the conditioning weights
struct AeCondGrad { real *gA, *bA, *gT, *bT, *sA, *sT; };
inline void aeCondBackward(AeLayer& l, const AeCond& c, const AeCondGrad& d) {
  Scratch scratch;
  real *dnA = ARENA.get(l.C), *dnT = ARENA.get(l.C);
  l.gA.backward(c.nA, d.gA, dnA, 1); l.bA.backward(c.nA, d.bA, dnA, 1, true);
  l.gT.backward(c.nT, d.gT, dnT, 1); l.bT.backward(c.nT, d.bT, dnT, 1, true);
  l.sA.backward(c.zero, d.sA, nullptr, 1); l.sT.backward(c.zero, d.sT, nullptr, 1);
  real* t = ARENA.get(l.C);
  lnBackward(l.ncA, c.lA, dnA, t, 1, false); lnBackward(l.ncT, c.lT, dnT, t, 1, false);
}
// out = mask ? xn sigmoid(g) + b : 0, g and b one row; and back (dg, db summed over rows)
__global__ void aeAdaK(const real* xn, const real* g, const real* b, const real* mask, real* out, size_t rows, int D) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * D) return;
  int c = t % D;
  out[t] = mask[t / D] == 0 ? (real)0 : xn[t] / (1 + exp(-g[c])) + b[c];
}
__global__ void aeAdaBwdK(const real* xn, const real* g, const real* mask, const real* d, real* dxn, real* dg, real* db, size_t rows, int D) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  real s = 1 / (1 + exp(-g[c])), sg = 0, sb = 0;
  for (size_t r = 0; r < rows; ++r) {
    size_t t = r * D + c;
    real v = mask[r] == 0 ? (real)0 : d[t];
    dxn[t] = v * s; sg += v * xn[t] * s * (1 - s); sb += v;
  }
  dg[c] = sg; db[c] = sb;
}
// s += mask ? x sigmoid(gamma) : 0, and back
__global__ void aeScaleAddK(const real* x, const real* g, const real* mask, real* s, size_t rows, int D) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * D || mask[t / D] == 0) return;
  s[t] += x[t] / (1 + exp(-g[t % D]));
}
__global__ void aeScaleAddBwdK(const real* x, const real* g, const real* mask, const real* d, real* dx, real* dg, size_t rows, int D) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  real s = 1 / (1 + exp(-g[c])), sg = 0;
  for (size_t r = 0; r < rows; ++r) {
    size_t t = r * D + c;
    if (mask[r] == 0) { dx[t] = 0; continue; }
    dx[t] = d[t] * s; sg += d[t] * x[t] * s * (1 - s);
  }
  dg[c] = sg;
}
__global__ void gateSigK(const real* o, const real* g, real* y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = o[t] / (1 + exp(-g[t]));
}
__global__ void gateSigBwdK(const real* o, const real* g, const real* d, real* dO, real* dg, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  real s = 1 / (1 + exp(-g[t]));
  dO[t] = d[t] * s; dg[t] = d[t] * o[t] * s * (1 - s);
}
// q, k out of qkv [n, 3D] (v stays strided in place); their gradients back into the first 2D columns
__global__ void splitColsK(const real* qkv, real* q, real* k, real* v, int n, int D) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * 3 * D) return;
  size_t r = t / (3 * D); int c = t % (3 * D);
  if (c < D) q[r * D + c] = qkv[t]; else if (c < 2 * D) k[r * D + c - D] = qkv[t]; else if (v) v[r * D + c - 2 * D] = qkv[t];
}
__global__ void joinColsK(const real* dq, const real* dk, real* dqkv, int n, int D) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * 3 * D) return;
  size_t r = t / (3 * D); int c = t % (3 * D);
  if (c < D) dqkv[t] = dq[r * D + c]; else if (c < 2 * D) dqkv[t] = dk[r * D + c - D];
}
struct AeSave {
  AeCond c; LnSave l1, ln, lq, lk, l2; SgSave sg;
  real *xn1, *ada1, *nodes, *qkv, *q, *k, *gpre, *o, *og, *attn, *s1, *xn2, *ada2, *tr;
  real* lse = nullptr;   // the attention's logit max and log-sum, kept for its backward
  void *xn1Bf = nullptr, *nodesBf = nullptr, *qkvgBf = nullptr, *qBf = nullptr, *kBf = nullptr;
  void *oBf = nullptr, *ogBf = nullptr, *attnBf = nullptr, *xn2Bf = nullptr, *ada2Bf = nullptr;
  void *sgHBf = nullptr, *trBf = nullptr;
  real *rstd1 = nullptr, *rstd2 = nullptr;
  bool bf = false;
};
inline Sdpa aeSdpa(const AeLayer& l, const real* mask, int n) {
  Sdpa a; a.B = 1; a.H = l.H; a.Q = a.K = n; a.D = l.D / l.H; a.scale = 1 / sqrt((real)a.D); a.keyMask = mask;
  return a;
}
#ifndef GRAD_F64
// Fused plain LayerNorm (g=1, b=0) + aeAda (mask ? xn * sigmoid(g) + b : 0), writing real* or bf* adaOut
template <class OUT>
__global__ void aePlainLnAdaFwdBfK(const float* __restrict__ x, const float* __restrict__ g,
                                   const float* __restrict__ b, const float* __restrict__ mask,
                                   OUT* __restrict__ adaOut, bf* __restrict__ xnBf, float* __restrict__ rstd,
                                   int rows, int D, float eps) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= (size_t)rows) return;
  const float* xr = x + r * D;
  float s = 0.f;
  for (int c = lane; c < D; c += 32) s += xr[c];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mu = s / D;
  float v = 0.f;
  for (int c = lane; c < D; c += 32) { const float d = xr[c] - mu; v += d * d; }
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float rs = rsqrtf(v / D + eps);
  if (lane == 0 && rstd) rstd[r] = rs;
  const bool live = mask[r] != 0.f;
  OUT* yr = adaOut + r * D;
  bf* xnr = xnBf ? xnBf + r * D : nullptr;
  for (int c = lane; c < D; c += 32) {
    const float xh = (xr[c] - mu) * rs;
    if (xnr) xnr[c] = __float2bfloat16(xh);
    str(yr + c, live ? (xh / (1.f + expf(-g[c])) + b[c]) : 0.f);
  }
}
// Fused Q/K LayerNorms + gate sigmoid directly off packed qkvg [n, 4*D]
__global__ void aeQkLnSigFwdBfK(bf* __restrict__ qkvg, const float* __restrict__ gq, const float* __restrict__ bq,
                                const float* __restrict__ gk, const float* __restrict__ bk, bf* __restrict__ qOut,
                                bf* __restrict__ kOut, float* __restrict__ rstdQ, float* __restrict__ rstdK,
                                bf* __restrict__ xbQ, bf* __restrict__ xbK, int rows, int D, float eps) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= (size_t)rows) return;
  bf* row = qkvg + r * 4 * D;
  float sq = 0.f, sk = 0.f;
  for (int c = lane; c < D; c += 32) {
    sq += __bfloat162float(row[c]);
    sk += __bfloat162float(row[D + c]);
  }
  for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(~0u, sq, o); sk += __shfl_xor_sync(~0u, sk, o); }
  const float mq = sq / D, mk = sk / D;
  float vq = 0.f, vk = 0.f;
  for (int c = lane; c < D; c += 32) {
    const float dq = __bfloat162float(row[c]) - mq, dk = __bfloat162float(row[D + c]) - mk;
    vq += dq * dq; vk += dk * dk;
  }
  for (int o = 16; o > 0; o >>= 1) { vq += __shfl_xor_sync(~0u, vq, o); vk += __shfl_xor_sync(~0u, vk, o); }
  const float rsq = rsqrtf(vq / D + eps), rsk = rsqrtf(vk / D + eps);
  if (lane == 0) { if (rstdQ) rstdQ[r] = rsq; if (rstdK) rstdK[r] = rsk; }
  for (int c = lane; c < D; c += 32) {
    const float cq = __bfloat162float(row[c]) - mq, ck = __bfloat162float(row[D + c]) - mk;
    if (xbQ) xbQ[r * D + c] = __float2bfloat16(cq);
    if (xbK) xbK[r * D + c] = __float2bfloat16(ck);
    qOut[r * D + c] = __float2bfloat16(cq * rsq * gq[c] + bq[c]);
    kOut[r * D + c] = __float2bfloat16(ck * rsk * gk[c] + bk[c]);
    const float gv = __bfloat162float(row[3 * D + c]);
    row[3 * D + c] = __float2bfloat16(1.f / (1.f + expf(-gv)));
  }
}
__global__ void aeGateMulBfK(bf* __restrict__ og, const bf* __restrict__ o, const bf* __restrict__ gsig,
                             int rows, int D, int ldg) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * D) return;
  const size_t r = t / D; const int c = (int)(t % D);
  og[t] = __float2bfloat16(__bfloat162float(o[t]) * __bfloat162float(gsig[r * ldg + c]));
}
__global__ void aeScaleAddOutBfK(const float* __restrict__ base, const float* __restrict__ x,
                                 const float* __restrict__ g, const float* __restrict__ mask,
                                 float* __restrict__ out, bf* __restrict__ xBf, int rows, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * D) return;
  const size_t r = t / D; const int c = (int)(t % D);
  if (mask[r] == 0.f) {
    out[t] = base[t];
    if (xBf) xBf[t] = __float2bfloat16(0.f);
    return;
  }
  const float xv = x[t];
  if (xBf) xBf[t] = __float2bfloat16(xv);
  out[t] = base[t] + xv / (1.f + expf(-g[c]));
}
// 2D coalesced non-atomic reduction + dx write for aeScaleAdd backward
__global__ void aeScaleAddBwd2DBfK(const bf* __restrict__ xBf, const float* __restrict__ g,
                                   const float* __restrict__ mask, const float* __restrict__ d,
                                   float* __restrict__ dx, bf* __restrict__ dxBf, float* __restrict__ part,
                                   int rows, int D) {
  __shared__ float sh[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
  float sg = 0.f;
  if (c < D) {
    const float s = 1.f / (1.f + expf(-g[c])), ds = s * (1.f - s);
    for (int r = (int)blockIdx.y * 8 + ty; r < rows; r += (int)gridDim.y * 8) {
      const size_t t = (size_t)r * D + c;
      // Match aeScaleAddBwdK: masked rows must not multiply zero by non-finite saves.
      if (mask[r] == 0.f) {
        if (dx) dx[t] = 0.f;
        if (dxBf) dxBf[t] = __float2bfloat16(0.f);
        continue;
      }
      const float dv = d[t];
      const float dxv = dv * s;
      if (dx) dx[t] = dxv;
      if (dxBf) dxBf[t] = __float2bfloat16(dxv);
      sg += dv * __bfloat162float(xBf[t]) * ds;
    }
  }
  sh[ty][threadIdx.x] = sg;
  __syncthreads();
  if (ty == 0 && c < D) {
    for (int y = 1; y < 8; ++y) sg += sh[y][threadIdx.x];
    part[(size_t)blockIdx.y * D + c] = sg;
  }
}
// 2D coalesced non-atomic reduction of (dg, db) for aeAda backward, plus fused plain-LN + aeAda backward into ds
__global__ void aeAdaGradPart2DBfK(const bf* __restrict__ xnBf, const float* __restrict__ g,
                                   const float* __restrict__ mask, const float* __restrict__ dada,
                                   float* __restrict__ part, int rows, int D) {
  __shared__ float shG[8][32], shB[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
  float sg = 0.f, sb = 0.f;
  if (c < D) {
    const float s = 1.f / (1.f + expf(-g[c])), ds = s * (1.f - s);
    for (int r = (int)blockIdx.y * 8 + ty; r < rows; r += (int)gridDim.y * 8) {
      if (mask[r] == 0.f) continue;
      const size_t t = (size_t)r * D + c;
      const float v = dada[t];
      sg += v * __bfloat162float(xnBf[t]) * ds;
      sb += v;
    }
  }
  shG[ty][threadIdx.x] = sg;
  shB[ty][threadIdx.x] = sb;
  __syncthreads();
  if (ty == 0 && c < D) {
    for (int y = 1; y < 8; ++y) { sg += shG[y][threadIdx.x]; sb += shB[y][threadIdx.x]; }
    part[(size_t)blockIdx.y * 2 * D + c] = sg;
    part[(size_t)blockIdx.y * 2 * D + D + c] = sb;
  }
}
__global__ void aePlainLnAdaBwdBfK(const bf* __restrict__ xnBf, const float* __restrict__ rstd,
                                   const float* __restrict__ g, const float* __restrict__ mask,
                                   const float* __restrict__ dada, float* __restrict__ ds, int rows, int D) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= (size_t)rows || mask[r] == 0.f) return;
  const bf* xnr = xnBf + r * D;
  const float* dar = dada + r * D;
  float s1 = 0.f, s2 = 0.f;
  for (int c = lane; c < D; c += 32) {
    const float dxn = dar[c] / (1.f + expf(-g[c])), xh = __bfloat162float(xnr[c]);
    s1 += dxn; s2 += dxn * xh;
  }
  for (int o = 16; o > 0; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
  s1 /= D; s2 /= D;
  const float rs = rstd[r];
  float* dsr = ds + r * D;
  for (int c = lane; c < D; c += 32) {
    const float dxn = dar[c] / (1.f + expf(-g[c])), xh = __bfloat162float(xnr[c]);
    dsr[c] += rs * (dxn - s1 - xh * s2);
  }
}
__global__ void aeGateBwdDiBfK(const bf* __restrict__ dog, const bf* __restrict__ o, const bf* __restrict__ gsig,
                               bf* __restrict__ dO, bf* __restrict__ dgOut, float* __restrict__ Di,
                               int rows, int H, int headDim, int ldg) {
  const size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (w >= (size_t)rows * H) return;
  const int r = (int)(w / H), h = (int)(w % H), D = H * headDim;
  float acc = 0.f;
  for (int d = lane; d < headDim; d += 32) {
    const int c = h * headDim + d;
    const size_t idx = (size_t)r * D + c;
    const float dgv = __bfloat162float(dog[idx]), ov = __bfloat162float(o[idx]);
    const float sv = __bfloat162float(gsig[(size_t)r * ldg + c]);
    const bf dov = __float2bfloat16(dgv * sv);
    dO[idx] = dov;
    dgOut[(size_t)r * ldg + c] = __float2bfloat16(dgv * ov * sv * (1.f - sv));
    acc += __bfloat162float(dov) * ov;
  }
  for (int o2 = 16; o2 > 0; o2 >>= 1) acc += __shfl_xor_sync(~0u, acc, o2);
  if (lane == 0) Di[(size_t)h * rows + r] = acc;
}
__global__ void aeJoin2ColsBfK(const float* __restrict__ dqr, const float* __restrict__ dkr,
                               bf* __restrict__ dqkvg, int rows, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * 2 * D) return;
  const size_t r = t / (2 * D); const int c = (int)(t % (2 * D));
  dqkvg[r * 4 * D + c] = __float2bfloat16(c < D ? dqr[r * D + c] : dkr[r * D + c - D]);
}
__global__ void aePackQkvgFwdBfK(const float* __restrict__ qkv, const float* __restrict__ g, bf* __restrict__ qkvg,
                                 int rows, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * 4 * D) return;
  const size_t r = t / (4 * D); const int c = (int)(t % (4 * D));
  qkvg[t] = __float2bfloat16(c < 3 * D ? qkv[r * 3 * D + c] : g[r * D + c - 3 * D]);
}
__global__ void aeSliceColsBfK(const bf* __restrict__ src, bf* __restrict__ dst, int rows, int C, int ldSrc, int colOff) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  const size_t r = t / C; const int c = (int)(t % C);
  dst[t] = src[r * ldSrc + colOff + c];
}
inline bool aeLayerBfOk(const AeLayer& l, int n) {
  return BF16 && n > 0 && l.D > 0 && l.C > 0 && l.H > 0 && l.D % 2 == 0 && (l.D / l.H) % 2 == 0;
}
inline AeCond aeCondForwardBf(AeLayer& l) {
  AeCond c{};
  bf *nABf = toBf(l.ncA.b.w, l.C), *nTBf = toBf(l.ncT.b.w, l.C);
  c.nABf = nABf; c.nTBf = nTBf;
  c.gA = ARENA.get(l.D); linFwdPadBf(l.gA, nullptr, nABf, c.gA, 1);
  c.bA = ARENA.get(l.D); linFwdPadBf(l.bA, nullptr, nABf, c.bA, 1);
  c.gT = ARENA.get(l.D); linFwdPadBf(l.gT, nullptr, nTBf, c.gT, 1);
  c.bT = ARENA.get(l.D); linFwdPadBf(l.bT, nullptr, nTBf, c.bT, 1);
  c.sA = l.sA.b.w; c.sT = l.sT.b.w;
  return c;
}
inline void aeCondBackwardBf(AeLayer& l, const AeCond& c, const AeCondGrad& d) {
  Scratch scratch;
  real *dnA = ARENA.zeros(l.C), *dnT = ARENA.zeros(l.C);
  linBwdPadBf(l.gA, nullptr, static_cast<const bf*>(c.nABf), d.gA, nullptr, dnA, 1, false);
  linBwdPadBf(l.bA, nullptr, static_cast<const bf*>(c.nABf), d.bA, nullptr, dnA, 1, true);
  linBwdPadBf(l.gT, nullptr, static_cast<const bf*>(c.nTBf), d.gT, nullptr, dnT, 1, false);
  linBwdPadBf(l.bT, nullptr, static_cast<const bf*>(c.nTBf), d.bT, nullptr, dnT, 1, true);
  if (l.ncA.b.g) add(l.ncA.b.g, dnA, l.C);
  if (l.ncT.b.g) add(l.ncT.b.g, dnT, l.C);
  if (l.sA.b.g) add(l.sA.b.g, d.sA, l.D);
  if (l.sT.b.g) add(l.sT.b.g, d.sT, l.D);
}
inline AeSave aeForwardBf(AeLayer& l, const real* s, const real* mask, real* sOut, int n, bool save) {
  AeSave v{}; v.bf = true;
  const int D = l.D; const size_t nD = (size_t)n * D;
  const Sdpa sd = aeSdpa(l, mask, n);
  v.c = aeCondForwardBf(l);
  bf *xn1Bf = save ? bfGet(nD) : nullptr, *nodesBf = bfGet(nD), *qkvgBf = bfGet(nD * 4);
  bf *qBf = bfGet(nD), *kBf = bfGet(nD), *oBf = bfGet(nD), *ogBf = bfGet(nD);
  bf *attnBf = save ? bfGet(nD) : nullptr, *xn2Bf = save ? bfGet(nD) : nullptr;
  bf *ada2Bf = bfGet(nD), *sgHBf = save ? bfGet((size_t)n * 2 * l.sg.I) : nullptr, *trBf = save ? bfGet(nD) : nullptr;
  v.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
  v.ln = {nullptr, ARENA.get(n), ARENA.get(n), save ? bfGet(nD) : nullptr};
  if (save) {
    v.rstd1 = ARENA.get(n); v.rstd2 = ARENA.get(n);
    v.xn1Bf = xn1Bf; v.nodesBf = nodesBf; v.qkvgBf = qkvgBf;
    v.qBf = qBf; v.kBf = kBf; v.oBf = oBf; v.ogBf = ogBf;
    v.attnBf = attnBf; v.xn2Bf = xn2Bf; v.ada2Bf = ada2Bf; v.sgHBf = sgHBf; v.trBf = trBf;
    v.lq = {nullptr, nullptr, ARENA.get(n), bfGet(nD)};
    v.lk = {nullptr, nullptr, ARENA.get(n), bfGet(nD)};
  }
  {
    Scratch sc;
    real* ada1 = ARENA.get(nD);
    aePlainLnAdaFwdBfK<real><<<blocks(n, 8), 256, 0, STREAM>>>(s, v.c.gA, v.c.bA, mask, ada1, xn1Bf, v.rstd1, n, D, 1e-5f);
    lnFwdK<bf, bf><<<blocks(n, 8), 256, 0, STREAM>>>(
        ada1, l.node.g.w, l.node.b.w, nodesBf, v.ln.mean, v.ln.rstd, n, D, l.node.eps,
        static_cast<bf*>(const_cast<void*>(v.ln.xb)));
  }
  if (D % 8 == 0) {
    Scratch sc;
    const Linear* roles[2] = {&l.qkv, &l.g};
    bf* bias = nullptr;
    bf* Wqg = packLinears(roles, 2, &bias);
    ltLinear(nodesBf, Wqg, false, bias, false, qkvgBf, n, D, 4 * D, 0.f);
  } else {
    Scratch sc;
    real *qkvF = ARENA.get(nD * 3), *gF = ARENA.get(nD);
    linFwdPadBf(l.qkv, nullptr, nodesBf, qkvF, n);
    linFwdPadBf(l.g, nullptr, nodesBf, gF, n);
    aePackQkvgFwdBfK<<<blocks(nD * 4), 256, 0, STREAM>>>(qkvF, gF, qkvgBf, n, D);
  }
  aeQkLnSigFwdBfK<<<blocks(n, 8), 256, 0, STREAM>>>(
      qkvgBf, l.qn.g.w, l.qn.b.w, l.kn.g.w, l.kn.b.w, qBf, kBf,
      v.lq.rstd, v.lk.rstd, static_cast<bf*>(const_cast<void*>(v.lq.xb)),
      static_cast<bf*>(const_cast<void*>(v.lk.xb)), n, D, l.qn.eps);
  sdpaForwardBf(sd, qBf, D, kBf, D, qkvgBf + 2 * D, 4 * D, oBf, D, v.lse);
  aeGateMulBfK<<<blocks(nD), 256, 0, STREAM>>>(ogBf, oBf, qkvgBf + 3 * D, n, D, 4 * D);
  {
    Scratch sc;
    real *s1 = ARENA.get(nD), *tmp = ARENA.get(nD);
    linFwdPadBf(l.out, nullptr, ogBf, tmp, n);
    aeScaleAddOutBfK<<<blocks(nD), 256, 0, STREAM>>>(s, tmp, v.c.sA, mask, s1, attnBf, n, D);
    aePlainLnAdaFwdBfK<bf><<<blocks(n, 8), 256, 0, STREAM>>>(s1, v.c.gT, v.c.bT, mask, ada2Bf, xn2Bf, v.rstd2, n, D, 1e-5f);
    swiGluFwdBf(l.sg, ada2Bf, mask, tmp, n, save, sgHBf);
    aeScaleAddOutBfK<<<blocks(nD), 256, 0, STREAM>>>(s1, tmp, v.c.sT, mask, sOut, trBf, n, D);
  }
  return v;
}
inline void aeBackwardBf(AeLayer& l, const AeSave& v, const real* mask, const real* dsOut, real* ds, int n) {
  Scratch scratch;
  const int D = l.D; const size_t nD = (size_t)n * D;
  const unsigned gy = (unsigned)std::min<size_t>(64, std::max<size_t>(1, (n + 7) / 8));
  const dim3 grD((unsigned)((D + 31) / 32), gy), bl8(32, 8);
  AeCondGrad cg{ARENA.zeros(D), ARENA.zeros(D), ARENA.zeros(D), ARENA.zeros(D), ARENA.zeros(D), ARENA.zeros(D)};
  real* ds1 = cloneR(dsOut, nD);
  real* dtr = ARENA.get(nD);
  {
    Scratch sc;
    real* part = ARENA.get((size_t)gy * D);
    aeScaleAddBwd2DBfK<<<grD, bl8, 0, STREAM>>>(static_cast<const bf*>(v.trBf), v.c.sT, mask, dsOut, dtr, nullptr, part, n, D);
    sumColsK<<<blocks(D, 32), 256, 0, STREAM>>>(cg.sT, part, (int)gy, D);
  }
  real* dada2 = ARENA.zeros(nD);
  swiGluBwdBf(l.sg, Rfd4SgBfSave{static_cast<const bf*>(v.ada2Bf), static_cast<bf*>(v.sgHBf), (size_t)n}, mask, dtr, dada2);
  {
    Scratch sc;
    real *gb = ARENA.zeros(2 * D), *part = ARENA.get((size_t)gy * 2 * D);
    aeAdaGradPart2DBfK<<<grD, bl8, 0, STREAM>>>(static_cast<const bf*>(v.xn2Bf), v.c.gT, mask, dada2, part, n, D);
    sumColsK<<<blocks(2 * D, 32), 256, 0, STREAM>>>(gb, part, (int)gy, 2 * D);
    GK(cudaMemcpyAsync(cg.gT, gb, D * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    GK(cudaMemcpyAsync(cg.bT, gb + D, D * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  aePlainLnAdaBwdBfK<<<blocks(n, 8), 256, 0, STREAM>>>(static_cast<const bf*>(v.xn2Bf), v.rstd2, v.c.gT, mask, dada2, ds1, n, D);
  bf* dattnBf = bfGet(nD);
  {
    Scratch sc;
    real* part = ARENA.get((size_t)gy * D);
    aeScaleAddBwd2DBfK<<<grD, bl8, 0, STREAM>>>(static_cast<const bf*>(v.attnBf), v.c.sA, mask, ds1, nullptr, dattnBf, part, n, D);
    sumColsK<<<blocks(D, 32), 256, 0, STREAM>>>(cg.sA, part, (int)gy, D);
  }
  bf* dogBf = bfGet(nD);
  linBwdPadBf(l.out, nullptr, static_cast<const bf*>(v.ogBf), nullptr, dattnBf, dogBf, n, false);
  const bf *qkvgBf = static_cast<const bf*>(v.qkvgBf), *oBf = static_cast<const bf*>(v.oBf);
  bf *dOBf = bfGet(nD), *dqkvgBf = bfZeros(nD * 4);
  real* Di = ARENA.get((size_t)n * l.H);
  aeGateBwdDiBfK<<<blocks((size_t)n * l.H * 32), 256, 0, STREAM>>>(
      dogBf, oBf, qkvgBf + 3 * D, dOBf, dqkvgBf + 3 * D, Di, n, l.H, D / l.H, 4 * D);
  real* dqF = ARENA.get(nD);
  bf *dqBf = bfGet(nD), *dkBf = bfGet(nD);
  sdpaBackwardBf(aeSdpa(l, mask, n), static_cast<const bf*>(v.qBf), D, static_cast<const bf*>(v.kBf), D,
                 qkvgBf + 2 * D, 4 * D, (const bf*)dOBf, D, dqF, D, dkBf, D, dqkvgBf + 2 * D, 4 * D,
                 oBf, D, v.lse, Di, dqBf, D);
  real *dqrF = ARENA.get(nD), *dkrF = ARENA.get(nD);
  rfd4LnBwd(l.qn, v.lq, (const bf*)dqBf, dqrF, n, false);
  rfd4LnBwd(l.kn, v.lk, (const bf*)dkBf, dkrF, n, false);
  aeJoin2ColsBfK<<<blocks(nD * 2), 256, 0, STREAM>>>(dqrF, dkrF, dqkvgBf, n, D);
  real* dnodes = ARENA.get(nD);
  const bf* nodesBf = static_cast<const bf*>(v.nodesBf);
  if (D % 8 == 0) {
    Scratch sc;
    const Linear* roles[2] = {&l.qkv, &l.g};
    colSumBf(l.qkv.b.g, dqkvgBf, n, 3 * D, 4 * D);
    colSumBf(l.g.b.g, dqkvgBf + 3 * D, n, D, 4 * D);
    if (l.qkv.w.g || l.g.w.g) {
      real* dW = ARENA.get((size_t)D * 4 * D);
      mmATBf(nodesBf, dqkvgBf, dW, n, D, 4 * D, 0.f);
      rfd4UnpackLinSafe(roles, 2, dW);
    }
    bf* dummyBias = nullptr;
    bf* Wqg = packLinears(roles, 2, &dummyBias);
    mmBTBf(dqkvgBf, Wqg, dnodes, n, D, 4 * D);
  } else {
    Scratch sc;
    bf *dqkvOnly = bfGet(nD * 3), *dgOnly = bfGet(nD);
    aeSliceColsBfK<<<blocks(nD * 3), 256, 0, STREAM>>>(dqkvgBf, dqkvOnly, n, 3 * D, 4 * D, 0);
    aeSliceColsBfK<<<blocks(nD), 256, 0, STREAM>>>(dqkvgBf, dgOnly, n, D, 4 * D, 3 * D);
    linBwdPadBf(l.qkv, nullptr, nodesBf, nullptr, dqkvOnly, dnodes, n, false);
    linBwdPadBf(l.g, nullptr, nodesBf, nullptr, dgOnly, dnodes, n, true);
  }
  real* dada1 = ARENA.get(nD);
  rfd4LnBwd(l.node, v.ln, (const real*)dnodes, dada1, n, false);
  {
    Scratch sc;
    real *gb = ARENA.zeros(2 * D), *part = ARENA.get((size_t)gy * 2 * D);
    aeAdaGradPart2DBfK<<<grD, bl8, 0, STREAM>>>(static_cast<const bf*>(v.xn1Bf), v.c.gA, mask, dada1, part, n, D);
    sumColsK<<<blocks(2 * D, 32), 256, 0, STREAM>>>(gb, part, (int)gy, 2 * D);
    GK(cudaMemcpyAsync(cg.gA, gb, D * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    GK(cudaMemcpyAsync(cg.bA, gb + D, D * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  aePlainLnAdaBwdBfK<<<blocks(n, 8), 256, 0, STREAM>>>(static_cast<const bf*>(v.xn1Bf), v.rstd1, v.c.gA, mask, dada1, ds1, n, D);
  GK(cudaMemcpyAsync(ds, ds1, nD * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  aeCondBackwardBf(l, v.c, cg);
}
#endif
inline AeSave aeForward(AeLayer& l, const real* s, const real* mask, real* sOut, int n) {
#ifndef GRAD_F64
  if (aeLayerBfOk(l, n)) return aeForwardBf(l, s, mask, sOut, n, true);
  l.node.saveBf = l.qn.saveBf = l.kn.saveBf = false;
#endif
  AeSave v{};
  const int D = l.D; const size_t nD = (size_t)n * D;
  LayerNorm plain; plain.C = D;
  v.c = aeCondForward(l);
  v.xn1 = ARENA.get(nD); v.l1 = lnForward(plain, s, v.xn1, n);
  v.ada1 = ARENA.get(nD); aeAdaK<<<blocks(nD), 256, 0, STREAM>>>(v.xn1, v.c.gA, v.c.bA, mask, v.ada1, n, D);
  v.nodes = ARENA.get(nD); v.ln = lnForward(l.node, v.ada1, v.nodes, n);
  v.qkv = ARENA.get(nD * 3); l.qkv.forward(v.nodes, v.qkv, n);
  v.gpre = ARENA.get(nD); l.g.forward(v.nodes, v.gpre, n);
  // q and k LayerNormed over the whole D (not per head)
  real *qr = ARENA.get(nD), *kr = ARENA.get(nD);
  splitColsK<<<blocks(nD * 3), 256, 0, STREAM>>>(v.qkv, qr, kr, nullptr, n, D);
  v.q = ARENA.get(nD); v.lq = lnForward(l.qn, qr, v.q, n);
  v.k = ARENA.get(nD); v.lk = lnForward(l.kn, kr, v.k, n);
  v.o = ARENA.get(nD);
  { const Sdpa sd_ = aeSdpa(l, mask, n); v.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q); sdpaForward(sd_, v.q, D, v.k, D, v.qkv + 2 * D, 3 * D, v.o, D, v.lse); }
  v.og = ARENA.get(nD); gateSigK<<<blocks(nD), 256, 0, STREAM>>>(v.o, v.gpre, v.og, nD);
  v.attn = ARENA.get(nD); l.out.forward(v.og, v.attn, n);
  v.s1 = cloneR(s, nD); aeScaleAddK<<<blocks(nD), 256, 0, STREAM>>>(v.attn, v.c.sA, mask, v.s1, n, D);
  v.xn2 = ARENA.get(nD); v.l2 = lnForward(plain, v.s1, v.xn2, n);
  v.ada2 = ARENA.get(nD); aeAdaK<<<blocks(nD), 256, 0, STREAM>>>(v.xn2, v.c.gT, v.c.bT, mask, v.ada2, n, D);
  v.tr = ARENA.get(nD); v.sg = sgForward(l.sg, v.ada2, mask, v.tr, n);
  GK(cudaMemcpyAsync(sOut, v.s1, nD * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  aeScaleAddK<<<blocks(nD), 256, 0, STREAM>>>(v.tr, v.c.sT, mask, sOut, n, D);
  return v;
}
// dsOut -> ds (written)
inline void aeBackward(AeLayer& l, const AeSave& v, const real* mask, const real* dsOut, real* ds, int n) {
#ifndef GRAD_F64
  if (v.bf) { aeBackwardBf(l, v, mask, dsOut, ds, n); return; }
#endif
  Scratch scratch;
  const int D = l.D; const size_t nD = (size_t)n * D;
  LayerNorm plain; plain.C = D;
  AeCondGrad cg{ARENA.get(D), ARENA.get(D), ARENA.get(D), ARENA.get(D), ARENA.get(D), ARENA.get(D)};
  real* ds1 = cloneR(dsOut, nD);
  real* dtr = ARENA.get(nD);
  aeScaleAddBwdK<<<blocks(D, 64), 64, 0, STREAM>>>(v.tr, v.c.sT, mask, dsOut, dtr, cg.sT, n, D);
  real* dada2 = ARENA.zeros(nD); sgBackward(l.sg, v.sg, mask, dtr, dada2);
  real* dxn2 = ARENA.get(nD);
  aeAdaBwdK<<<blocks(D, 64), 64, 0, STREAM>>>(v.xn2, v.c.gT, mask, dada2, dxn2, cg.gT, cg.bT, n, D);
  lnBackward(plain, v.l2, dxn2, ds1, n, true);
  // s1 = s + scale_a attn
  real* dattn = ARENA.get(nD);
  aeScaleAddBwdK<<<blocks(D, 64), 64, 0, STREAM>>>(v.attn, v.c.sA, mask, ds1, dattn, cg.sA, n, D);
  real* dog = ARENA.get(nD); l.out.backward(v.og, dattn, dog, n);
  real *dO = ARENA.get(nD), *dg = ARENA.get(nD);
  gateSigBwdK<<<blocks(nD), 256, 0, STREAM>>>(v.o, v.gpre, dog, dO, dg, nD);
  real *dq = ARENA.get(nD), *dk = ARENA.get(nD), *dqkv = ARENA.zeros(nD * 3);
  sdpaBackward(aeSdpa(l, mask, n), v.q, D, v.k, D, v.qkv + 2 * D, 3 * D, dO, D, dq, D, dk, D, dqkv + 2 * D, 3 * D, false, false, false, v.o, D, v.lse);
  real *dqr = ARENA.get(nD), *dkr = ARENA.get(nD);
  lnBackward(l.qn, v.lq, dq, dqr, n, false); lnBackward(l.kn, v.lk, dk, dkr, n, false);
  joinColsK<<<blocks(nD * 3), 256, 0, STREAM>>>(dqr, dkr, dqkv, n, D);
  real* dnodes = ARENA.get(nD); l.qkv.backward(v.nodes, dqkv, dnodes, n); l.g.backward(v.nodes, dg, dnodes, n, true);
  real* dada1 = ARENA.get(nD); lnBackward(l.node, v.ln, dnodes, dada1, n, false);
  real* dxn1 = ARENA.get(nD);
  aeAdaBwdK<<<blocks(D, 64), 64, 0, STREAM>>>(v.xn1, v.c.gA, mask, dada1, dxn1, cg.gA, cg.bA, n, D);
  lnBackward(plain, v.l1, dxn1, ds1, n, true);
  GK(cudaMemcpyAsync(ds, ds1, nD * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  aeCondBackward(l, v.c, cg);
}

// ---------------------------------------------------------------- a stack with its input projection and heads
struct AeHead { LayerNorm ln; Linear w; };
struct AeStack {
  int D = 0, C = 0, H = 0, nlayers = 0, fdim = 0;
  Linear in;
  std::vector<AeLayer> layers;
  std::vector<AeHead> heads;
};
inline void aeStackParams(AeStack& a, const std::string& root, const std::vector<std::pair<std::string, int>>& heads, const ParamFn& f) {
  a.in.K = a.fdim; a.in.N = a.D; a.in.trans = true; a.in.hasBias = false;
  f("w/" + root + ".init_repr_factory.linear_out.weight", a.in.w, (size_t)a.fdim * a.D);
  a.layers.assign(a.nlayers, AeLayer{});
  for (int i = 0; i < a.nlayers; ++i) aeLayerParams(a.layers[i], "w/" + root + ".transformer_layers." + std::to_string(i), a.D, a.C, a.H, f);
  a.heads.assign(heads.size(), AeHead{});
  for (size_t k = 0; k < heads.size(); ++k) {
    const std::string h = "w/" + root + "." + heads[k].first;
    AeHead& x = a.heads[k];
    x.ln.C = a.D; f(h + ".0.weight", x.ln.g, a.D); f(h + ".0.bias", x.ln.b, a.D);
    x.w.K = a.D; x.w.N = heads[k].second; x.w.trans = true; x.w.hasBias = false; f(h + ".1.weight", x.w.w, (size_t)a.D * heads[k].second);
  }
}
struct AeRun {
  std::vector<real*> s;
  std::vector<LnSave> hl;
  std::vector<real*> hn, out;
  std::vector<void*> sBf, hnBf;
  bool bf = false;
};
inline AeRun aeStackForward(AeStack& a, const real* feats, const real* mask, int n) {
  AeRun r;
  const size_t nD = (size_t)n * a.D;
#ifndef GRAD_F64
  if (BF16 && n > 0 && a.D > 0 && (a.nlayers == 0 || aeLayerBfOk(a.layers[0], n))) {
    r.bf = true;
    r.s.assign(a.nlayers + 1, nullptr);
    r.sBf.assign(a.nlayers, nullptr);
    for (int i = 0; i < a.nlayers; ++i) r.sBf[i] = bfGet(nD);
    real* sLast = ARENA.get(nD);
    r.s[a.nlayers] = sLast;
    {
      Scratch runSc;
      real *buf0 = a.nlayers > 0 ? ARENA.get(nD) : sLast;
      real *buf1 = a.nlayers > 1 ? ARENA.get(nD) : nullptr;
      real *sCur = buf0, *sNext = buf1;
      linFwdPadBf(a.in, feats, nullptr, sCur, n);
      maskRowsK<<<blocks(nD), 256, 0, STREAM>>>(sCur, mask, n, a.D);
      for (int i = 0; i < a.nlayers; ++i) {
        rfd4ToBf(sCur, static_cast<bf*>(r.sBf[i]), nD);
        real* dst = (i + 1 == a.nlayers) ? sLast : sNext;
        { Scratch sc; aeForwardBf(a.layers[i], sCur, mask, dst, n, false); }
        std::swap(sCur, sNext);
      }
    }
    for (auto& h : a.heads) {
      bf* hnB = bfGet(nD);
      r.hl.push_back(lnForward(h.ln, sLast, hnB, n, false));
      r.hnBf.push_back(hnB);
      real* o = ARENA.get((size_t)n * h.w.N);
      linFwdPadBf(h.w, nullptr, hnB, o, n);
      r.out.push_back(o);
    }
    return r;
  }
  for (auto& h : a.heads) h.ln.saveBf = false;
#endif
  r.s.assign(a.nlayers + 1, nullptr);
  for (auto& p : r.s) p = ARENA.get(nD);
  a.in.forward(feats, r.s[0], n);
  maskRowsK<<<blocks(nD), 256, 0, STREAM>>>(r.s[0], mask, n, a.D);
  for (int i = 0; i < a.nlayers; ++i) { Scratch sc; aeForward(a.layers[i], r.s[i], mask, r.s[i + 1], n); }
  for (auto& h : a.heads) {
    real* hn = ARENA.get(nD); r.hl.push_back(lnForward(h.ln, r.s.back(), hn, n)); r.hn.push_back(hn);
    real* o = ARENA.get((size_t)n * h.w.N); h.w.forward(hn, o, n); r.out.push_back(o);
  }
  return r;
}
// the heads' cotangents (any null) -> every parameter; dfeats (written)
inline void aeStackBackward(AeStack& a, const AeRun& r, const real* feats, const real* mask, int n,
                            const std::vector<const real*>& dheads, real* dfeats) {
  Scratch scratch;
  const size_t nD = (size_t)n * a.D;
#ifndef GRAD_F64
  if (r.bf) {
    real* ds = ARENA.zeros(nD);
    for (size_t k = 0; k < a.heads.size(); ++k) {
      if (!dheads[k]) continue;
      Scratch sc;
      real* dn = ARENA.get(nD);
      linBwdPadBf(a.heads[k].w, nullptr, static_cast<const bf*>(r.hnBf[k]), dheads[k], nullptr, dn, n, false);
      lnBackward(a.heads[k].ln, r.hl[k], dn, ds, n, true);
    }
    for (int i = a.nlayers; i-- > 0;) {
      Scratch sc;
      real *si = rfd4Widen(static_cast<const bf*>(r.sBf[i]), nD), *o = ARENA.get(nD), *dIn = ARENA.get(nD);
      AeSave v = aeForwardBf(a.layers[i], si, mask, o, n, true);
      aeBackwardBf(a.layers[i], v, mask, ds, dIn, n);
      GK(cudaMemcpyAsync(ds, dIn, nD * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    maskRowsK<<<blocks(nD), 256, 0, STREAM>>>(ds, mask, n, a.D);
    linBwdPadBf(a.in, feats, nullptr, ds, nullptr, dfeats, n, false);
    return;
  }
#endif
  real* ds = ARENA.zeros(nD);
  for (size_t k = 0; k < a.heads.size(); ++k) {
    if (!dheads[k]) continue;
    real* dn = ARENA.get(nD); a.heads[k].w.backward(r.hn[k], dheads[k], dn, n);
    lnBackward(a.heads[k].ln, r.hl[k], dn, ds, n, true);
  }
  for (int i = a.nlayers; i-- > 0;) {
    Scratch sc;
    real* o = ARENA.get(nD);
    AeSave v = aeForward(a.layers[i], r.s[i], mask, o, n);
    real* dIn = ARENA.get(nD);
    aeBackward(a.layers[i], v, mask, ds, dIn, n);
    GK(cudaMemcpyAsync(ds, dIn, nD * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  maskRowsK<<<blocks(nD), 256, 0, STREAM>>>(ds, mask, n, a.D);
  a.in.backward(feats, ds, dfeats, n);
}

// ---------------------------------------------------------------- the decoder's features
// [CA (3) | latent | the token type's embedding (32) | the residue type's (nTypes, 0 for <M>)], zero on padding
__global__ void decFeatsK(const real* ca, const real* z, const int* tt, const int* seq, const real* typeEmb, const real* seqEmb,
                          const real* pad, real* f, int n, int latent, int nTypes, int fdim) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * fdim) return;
  int i = t / fdim, c = t % fdim;
  real v = 0;
  if (pad[i] != 0) {
    if (c < 3) v = ca[i * 3 + c];
    else if (c < 3 + latent) v = z[(size_t)i * latent + c - 3];
    else if (c < 3 + latent + 32) v = typeEmb[(size_t)tt[i] * 32 + c - 3 - latent];
    else if (seq[i] != 0) v = seqEmb[(size_t)seq[i] * nTypes + c - 3 - latent - 32];
  }
  f[t] = v;
}
__global__ void decFeatsBwdK(const real* d, const int* tt, const int* seq, const real* pad, real* dz, real* dType, real* dSeq,
                             int n, int latent, int nTypes, int fdim) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * fdim) return;
  int i = t / fdim, c = t % fdim;
  if (pad[i] == 0) return;
  if (c < 3) return;
  if (c < 3 + latent) { if (dz) dz[(size_t)i * latent + c - 3] += d[t]; }
  else if (c < 3 + latent + 32) { if (dType) addFxT(&dType[(size_t)tt[i] * 32 + c - 3 - latent], d[t]); }
  else if (seq[i] != 0) { if (dSeq) addFxT(&dSeq[(size_t)seq[i] * nTypes + c - 3 - latent - 32], d[t]); }
}
inline void decFeatsBackward(const real* d, const int* tt, const int* seq, const real* pad, real* dz, Param& typeEmb,
                             Param& seqEmb, int n, int latent, int nTypes, int fdim) {
  Scratch sc;
  FxScope fx({{typeEmb.g, typeEmb.n}, {seqEmb.g, seqEmb.n}});
  decFeatsBwdK<<<blocks((size_t)n * fdim), 256, 0, STREAM>>>(d, tt, seq, pad, dz, typeEmb.g, seqEmb.g, n, latent, nTypes, fdim);
}

// ---------------------------------------------------------------- the encoder's features
// encoder.cuh's encoderFeatsK, a thread a (token, column): the token type's embedding, the 37 slots' positions and mask
// (absolute, and relative to a present CA), the chain index, the bond counts, an element-plus-charge embedding a slot -
// every slot gated on its atom being there
struct EncLayout { int ttDim, chargeDim, offAbs, offRel, offChain, offBonds, offElCh; };
__device__ inline real encFeatOf(const real* coors, const real* am, const int* tt, const real* chain, const real* bonds,
                                 const int* el, const int* ch, const real* ttE, const real* elE, const real* chE,
                                 const EncLayout& L, int i, int c, int* table, int* row, int* col) {
  *table = -1;
  if (c < L.ttDim) { *table = 0; *row = tt[i]; *col = c; return ttE[(size_t)tt[i] * L.ttDim + c]; }
  const bool caLive = am[(size_t)i * 37 + 1] != 0;
  auto block = [&](int off, int width) { return off >= 0 && c >= off && c < off + width; };
  if (block(L.offAbs, 148) || block(L.offRel, 148)) {
    const bool rel = block(L.offRel, 148);
    int k = c - (rel ? L.offRel : L.offAbs);
    if (k >= 111) return am[(size_t)i * 37 + k - 111] != 0 ? (real)1 : 0;
    int a = k / 3, x = k % 3;
    if (am[(size_t)i * 37 + a] == 0) return 0;
    real v = coors[((size_t)i * 37 + a) * 3 + x];
    if (rel && caLive) v -= coors[((size_t)i * 37 + 1) * 3 + x];
    return v;
  }
  if (L.offChain >= 0 && c == L.offChain) return chain[i];
  if (block(L.offBonds, 370)) {
    int k = c - L.offBonds, a = k / 10;
    return am[(size_t)i * 37 + a] != 0 ? bonds[((size_t)i * 37 + a) * 10 + k % 10] : (real)0;
  }
  const int sd = 8 + L.chargeDim;
  if (block(L.offElCh, 37 * sd)) {
    int k = c - L.offElCh, a = k / sd, q = k % sd;
    size_t slot = (size_t)i * 37 + a;
    if (am[slot] == 0) return 0;
    if (q < 8) { *table = 1; *row = el[slot]; *col = q; return elE[(size_t)el[slot] * 8 + q]; }
    int cc = min(10, max(0, ch[slot] + 4));
    *table = 2; *row = cc; *col = q - 8; return chE[(size_t)cc * L.chargeDim + q - 8];
  }
  return 0;
}
__global__ void encFeatsK(const real* coors, const real* am, const int* tt, const real* chain, const real* bonds, const int* el,
                          const int* ch, const real* pad, const real* ttE, const real* elE, const real* chE, EncLayout L, real* f, int n, int fdim) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * fdim) return;
  int i = t / fdim, c = t % fdim, tb, r, cl;
  f[t] = pad[i] == 0 ? (real)0 : encFeatOf(coors, am, tt, chain, bonds, el, ch, ttE, elE, chE, L, i, c, &tb, &r, &cl);
}
__global__ void encFeatsBwdK(const real* d, const real* coors, const real* am, const int* tt, const real* chain, const real* bonds,
                             const int* el, const int* ch, const real* pad, const real* ttE, const real* elE, const real* chE, EncLayout L,
                             real* gTt, real* gEl, real* gCh, int n, int fdim) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * fdim) return;
  int i = t / fdim, c = t % fdim, tb, r, cl;
  const int sd = 8 + L.chargeDim;
  if (c >= L.ttDim && (L.offElCh < 0 || c < L.offElCh || c >= L.offElCh + 37 * sd)) return;
  if (pad[i] == 0) return;
  encFeatOf(coors, am, tt, chain, bonds, el, ch, ttE, elE, chE, L, i, c, &tb, &r, &cl);
  if (tb == 0) { if (gTt) addFxT(&gTt[(size_t)r * L.ttDim + cl], d[t]); }
  else if (tb == 1) { if (gEl) addFxT(&gEl[(size_t)r * 8 + cl], d[t]); }
  else if (tb == 2) { if (gCh) addFxT(&gCh[(size_t)r * L.chargeDim + cl], d[t]); }
}
inline void encFeatsBackward(const real* d, const real* coors, const real* am, const int* tt, const real* chain,
                             const real* bonds, const int* el, const int* ch, const real* pad, Param& ttE, Param& elE,
                             Param& chE, const EncLayout& L, int n, int fdim) {
  Scratch sc;
  FxScope fx({{ttE.g, ttE.n}, {elE.g, elE.n}, {chE.g, chE.n}});
  encFeatsBwdK<<<blocks((size_t)n * fdim), 256, 0, STREAM>>>(d, coors, am, tt, chain, bonds, el, ch, pad, ttE.w, elE.w,
                                                             chE.w, L, ttE.g, elE.g, chE.g, n, fdim);
}

}  // namespace rfd4p
}  // namespace grad
