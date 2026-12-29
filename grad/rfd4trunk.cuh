// RFD4-Proteina's whole trunk for training, one cycle: the conditioning (cond_factory and its two SwiGLU transitions),
// s_init, z_init (the pair factory's RMS-normed projection adaLN-conditioned on the pair condition), the token layers and
// pair updates (rfd4p.cuh), and the four heads - the CA coordinates, the local latents, the sequence logits and the
// insertion head's q k^T / sqrt(D). rfd4p/src/trunk.cuh's forward() is what it is held to.
//
// One cycle: what a flow-matching step trains. (A recycled state is the previous cycle's stopped output, and on the
// first cycle the recycled terms are a zero row's projection - zero - so this is the first cycle exactly.)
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

struct Trunk {
  int D = 0, P = 0, C = 0, PC = 0, TRI = 0, H = 0, Hd = 0, nlayers = 0, everyN = 2;
  int seqF = 0, condF = 0, pairF = 0, pairCondF = 0, classes = 0, latent = 0;
  bool updatePair = true, insertion = true;
  Linear condIn, seqIn, pairIn, pairCondIn, ca, lat, seq, insQ, insK;
  SwiGluR c1, c2;
  Rms pairInN, pairCondN, caN, latN, seqN;
  AdaLnR pairAda;
  std::vector<TokenLayer> layers;
  std::vector<PairUpdate> updates;           // [nlayers], only those with an update allocated
  bool hasUpdate(int i) const { return updatePair && i < nlayers - 1 && i % everyN == 0; }
};
inline void forEachParam(Trunk& t, const ParamFn& f) {
  auto lin = [&](const std::string& n, Linear& x, int K, int N, bool bias = false) {
    x.K = K; x.N = N; x.trans = true; x.hasBias = bias; f(n + ".weight", x.w, (size_t)K * N); if (bias) f(n + ".bias", x.b, N);
  };
  auto rms = [&](const std::string& n, Rms& r, int C_) { r.C = C_; f(n + ".weight", r.w, C_); };
  auto sw = [&](const std::string& n, SwiGluR& s, int D_) {
    s.D = D_; s.I = 2 * D_; lin(n + ".swish_linear.0", s.w1, D_, 4 * D_); lin(n + ".linear_out", s.out, 2 * D_, D_);
  };
  const std::string N = "w/nn.";
  lin(N + "cond_factory.linear_out", t.condIn, t.condF, t.C);
  sw(N + "transition_c_1", t.c1, t.C); sw(N + "transition_c_2", t.c2, t.C);
  lin(N + "init_repr_factory.linear_out", t.seqIn, t.seqF, t.D);
  lin(N + "pair_repr_builder.init_repr_factory.linear_out", t.pairIn, t.pairF, t.P);
  rms(N + "pair_repr_builder.init_repr_factory.ln_out", t.pairInN, t.P);
  lin(N + "pair_repr_builder.cond_factory.linear_out", t.pairCondIn, t.pairCondF, t.PC);
  rms(N + "pair_repr_builder.cond_factory.ln_out", t.pairCondN, t.PC);
  t.pairAda.D = t.P; t.pairAda.xn.C = t.P; t.pairAda.xn.hasW = false;
  rms(N + "pair_repr_builder.adaln.norm_cond", t.pairAda.cn, t.PC);
  lin(N + "pair_repr_builder.adaln.to_gamma.0", t.pairAda.gamma, t.PC, t.P, true);
  lin(N + "pair_repr_builder.adaln.to_beta", t.pairAda.beta, t.PC, t.P);
  t.layers.assign(t.nlayers, TokenLayer{});
  t.updates.assign(t.nlayers, PairUpdate{});
  for (int i = 0; i < t.nlayers; ++i) {
    tokenParams(t.layers[i], N + "transformer_layers." + std::to_string(i), t.D, t.C, t.P, t.H, f);
    if (t.hasUpdate(i)) pairParams(t.updates[i], N + "pair_update_layers." + std::to_string(i), t.D, t.P, t.TRI, t.Hd, f);
  }
  rms(N + "ca_linear.0", t.caN, t.D); lin(N + "ca_linear.1", t.ca, t.D, 3);
  rms(N + "local_latents_linear.0", t.latN, t.D); lin(N + "local_latents_linear.1", t.lat, t.D, t.latent);
  rms(N + "sequence_readout.0", t.seqN, t.D); lin(N + "sequence_readout.1", t.seq, t.D, t.classes);
  if (t.insertion) { lin(N + "insertion_q_proj", t.insQ, t.D, t.D); lin(N + "insertion_k_proj", t.insK, t.D, t.D); }
}
__global__ void repRowK(const real* row, real* out, size_t rows, int C) {     // out[r] = row
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) out[t] = row[t % C];
}
struct TrunkSave {
  real *c0, *t1, *c, *sInit, *zr, *zn, *zc0, *zc, *zcRep, *zInit, *headN[3], *q, *k;
  RmsSave szn, szc, sh[3];
  SgSave sg1, sg2;
  AdaRSave ada;
  std::vector<real*> s, z;                   // every layer's input (and the last one's output)
  std::vector<void*> sBf, zBf;
  void *c0Bf = nullptr, *t1Bf = nullptr, *sg1HBf = nullptr, *sg2HBf = nullptr;
  void *zrBf = nullptr, *znBf = nullptr, *sfBf = nullptr, *headNBf[3] = {nullptr, nullptr, nullptr};
  void *qBf = nullptr, *kBf = nullptr;
  real *invIn = nullptr, *invAda = nullptr, *cn1 = nullptr, *g1 = nullptr, *headInv[3] = {nullptr, nullptr, nullptr};
  RmsSave scn1;
  int n;
  bool bf = false;
};
struct TrunkOut { real *ca, *latents, *logits, *insertion; };
#ifndef GRAD_F64
// Fused z_init RMSNorm(pairInN) + mask + RMSNorm(pairAda.xn) + broadcast adaLN(g1, b1) in one pass over [n^2, P]
__global__ void zinitNormAdaFwdBfK(const float* __restrict__ zr, const float* __restrict__ wIn,
                                   const float* __restrict__ g1, const float* __restrict__ b1,
                                   const float* __restrict__ pm, bf* __restrict__ zrBf, bf* __restrict__ znBf,
                                   float* __restrict__ invIn, float* __restrict__ invAda,
                                   float* __restrict__ zOut, bf* __restrict__ zInitBf, size_t rows, int P) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* zrr = zr + r * P;
  float v1 = 0.f;
  for (int c = lane; c < P; c += 32) {
    const float x = zrr[c];
    zrBf[r * P + c] = __float2bfloat16(x);
    v1 += x * x;
  }
  for (int o = 16; o > 0; o >>= 1) v1 += __shfl_xor_sync(~0u, v1, o);
  const float iv1 = rsqrtf(v1 / P + 1e-5f);
  if (lane == 0) invIn[r] = iv1;
  if (pm[r] == 0.f) {
    if (lane == 0) invAda[r] = 0.f;
    for (int c = lane; c < P; c += 32) {
      znBf[r * P + c] = __float2bfloat16(0.f);
      zOut[r * P + c] = 0.f;
      zInitBf[r * P + c] = __float2bfloat16(0.f);
    }
    return;
  }
  float v2 = 0.f;
  for (int c = lane; c < P; c += 32) {
    const float zn = zrr[c] * iv1 * wIn[c];
    znBf[r * P + c] = __float2bfloat16(zn);
    v2 += zn * zn;
  }
  for (int o = 16; o > 0; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
  const float iv2 = rsqrtf(v2 / P + 1e-5f);
  if (lane == 0) invAda[r] = iv2;
  for (int c = lane; c < P; c += 32) {
    const float zn = zrr[c] * iv1 * wIn[c];
    const float z = (zn * iv2) / (1.f + expf(-g1[c])) + b1[c];
    zOut[r * P + c] = z;
    zInitBf[r * P + c] = __float2bfloat16(z);
  }
}
// 2D coalesced non-atomic reduction of broadcast pairAda (dg1, db1) [1, P]
__global__ void zinitAdaGradPart2DBfK(const bf* __restrict__ znBf, const float* __restrict__ invAda,
                                      const float* __restrict__ g1, const float* __restrict__ pm,
                                      const float* __restrict__ dz, float* __restrict__ part, size_t rows, int P) {
  __shared__ float shG[8][32], shB[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
  float sg = 0.f, sb = 0.f;
  if (c < P) {
    const float s = 1.f / (1.f + expf(-g1[c])), ds = s * (1.f - s);
    for (size_t r = (size_t)blockIdx.y * 8 + ty; r < rows; r += (size_t)gridDim.y * 8) {
      if (pm[r] == 0.f) continue;
      const float dv = dz[r * P + c];
      const float xh = __bfloat162float(znBf[r * P + c]) * invAda[r];
      sg += dv * xh * ds;
      sb += dv;
    }
  }
  shG[ty][threadIdx.x] = sg;
  shB[ty][threadIdx.x] = sb;
  __syncthreads();
  if (ty == 0 && c < P) {
    for (int y = 1; y < 8; ++y) { sg += shG[y][threadIdx.x]; sb += shB[y][threadIdx.x]; }
    part[(size_t)blockIdx.y * 2 * P + c] = sg;
    part[(size_t)blockIdx.y * 2 * P + P + c] = sb;
  }
}
// Fused backward through pairAda.xn RMSNorm + mask + pairInN RMSNorm into bf* dzrBf, with FixedSum on pairInN.w.g
__global__ void zinitTwoRmsBwdBfK(const bf* __restrict__ zrBf, const bf* __restrict__ znBf,
                                  const float* __restrict__ invIn, const float* __restrict__ invAda,
                                  const float* __restrict__ wIn, const float* __restrict__ g1,
                                  const float* __restrict__ pm, const float* __restrict__ dz,
                                  bf* __restrict__ dzrBf, float* __restrict__ dwIn,
                                  unsigned long long* __restrict__ fwIn, size_t rows, int P, bool perWarp) {
  extern __shared__ float sh[];
  const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int shLen = (perWarp ? warps : 1) * P;
  if (dwIn) {
    for (int i = threadIdx.x; i < shLen; i += blockDim.x) sh[i] = 0.f;
    __syncthreads();
  }
  for (size_t r = (size_t)blockIdx.x * warps + warp; r < rows; r += (size_t)gridDim.x * warps) {
    if (pm[r] == 0.f) {
      for (int c = lane; c < P; c += 32) dzrBf[r * P + c] = __float2bfloat16(0.f);
      continue;
    }
    const float iv1 = invIn[r], iv2 = invAda[r];
    float s2 = 0.f;
    for (int c = lane; c < P; c += 32) {
      const float dxn = dz[r * P + c] / (1.f + expf(-g1[c]));
      s2 += dxn * __bfloat162float(znBf[r * P + c]);
    }
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
    s2 /= P;
    float s1 = 0.f;
    for (int c = lane; c < P; c += 32) {
      const float dxn = dz[r * P + c] / (1.f + expf(-g1[c]));
      const float zn = __bfloat162float(znBf[r * P + c]);
      const float dzn = iv2 * (dxn - zn * iv2 * iv2 * s2);
      const float zr = __bfloat162float(zrBf[r * P + c]), wc = wIn[c];
      if (dwIn) {
        if (perWarp) sh[warp * P + c] += dzn * zr * iv1;
        else atomicAdd(&sh[c], dzn * zr * iv1);
      }
      s1 += (dzn * wc) * zr;
    }
    for (int o = 16; o > 0; o >>= 1) s1 += __shfl_xor_sync(~0u, s1, o);
    s1 /= P;
    for (int c = lane; c < P; c += 32) {
      const float dxn = dz[r * P + c] / (1.f + expf(-g1[c]));
      const float zn = __bfloat162float(znBf[r * P + c]);
      const float dzn = iv2 * (dxn - zn * iv2 * iv2 * s2);
      const float zr = __bfloat162float(zrBf[r * P + c]), wc = wIn[c];
      dzrBf[r * P + c] = __float2bfloat16(iv1 * (dzn * wc - zr * iv1 * iv1 * s1));
    }
  }
  if (dwIn) {
    __syncthreads();
    for (int c = threadIdx.x; c < P; c += blockDim.x) {
      float a = sh[c];
      if (perWarp) for (int w = 1; w < warps; ++w) a += sh[w * P + c];
      addFx(&dwIn[c], fwIn ? fwIn + c : nullptr, a);
    }
  }
}
__global__ void rfd4RmsFwdToBfK(const float* __restrict__ x, const float* __restrict__ w, bf* __restrict__ y,
                                float* __restrict__ inv, size_t rows, int C) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* xr = x + r * C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) v += xr[c] * xr[c];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float iv = rsqrtf(v / C + 1e-5f);
  if (lane == 0) inv[r] = iv;
  for (int c = lane; c < C; c += 32) y[r * C + c] = __float2bfloat16(xr[c] * iv * (w ? w[c] : 1.f));
}
__global__ void rfd4RmsBwdFromBfK(const bf* __restrict__ xBf, const float* __restrict__ w,
                                  const float* __restrict__ inv, const bf* __restrict__ dyBf,
                                  float* __restrict__ dx, float* __restrict__ dw,
                                  unsigned long long* __restrict__ fw, size_t rows, int C,
                                  bool accumulate, bool perWarp) {
  extern __shared__ float sh[];
  const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int shLen = (perWarp ? warps : 1) * C;
  if (dw) {
    for (int i = threadIdx.x; i < shLen; i += blockDim.x) sh[i] = 0.f;
    __syncthreads();
  }
  for (size_t r = (size_t)blockIdx.x * warps + warp; r < rows; r += (size_t)gridDim.x * warps) {
    const float iv = inv[r];
    float s = 0.f;
    for (int c = lane; c < C; c += 32) {
      const float xr = __bfloat162float(xBf[r * C + c]), dr = __bfloat162float(dyBf[r * C + c]);
      const float wc = w ? w[c] : 1.f;
      s += (dr * wc) * xr;
      if (dw) {
        if (perWarp) sh[warp * C + c] += dr * xr * iv;
        else atomicAdd(&sh[c], dr * xr * iv);
      }
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    s /= C;
    for (int c = lane; c < C; c += 32) {
      const float xr = __bfloat162float(xBf[r * C + c]), dr = __bfloat162float(dyBf[r * C + c]);
      const float wc = w ? w[c] : 1.f;
      const float v = iv * (dr * wc - xr * iv * iv * s);
      if (accumulate) dx[r * C + c] += v;
      else dx[r * C + c] = v;
    }
  }
  if (dw) {
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
      float a = sh[c];
      if (perWarp) for (int w2 = 1; w2 < warps; ++w2) a += sh[w2 * C + c];
      addFx(&dw[c], fw ? fw + c : nullptr, a);
    }
  }
}
__global__ void rfd4Split2BfK(const bf* __restrict__ qk, bf* __restrict__ q, bf* __restrict__ k, size_t rows, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * D) return;
  const size_t r = t / D; const int c = (int)(t % D);
  q[t] = qk[r * 2 * D + c];
  k[t] = qk[r * 2 * D + D + c];
}
__global__ void rfd4Pack2BfK(const bf* __restrict__ dq, const float* __restrict__ dkF, bf* __restrict__ dqk,
                             size_t rows, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 2 * D) return;
  const size_t r = t / (2 * D); const int c = (int)(t % (2 * D));
  dqk[t] = c < D ? dq[r * D + c] : __float2bfloat16(dkF[r * D + c - D]);
}
__global__ void rfd4ScaleFInPlaceK(float* __restrict__ x, float s, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] *= s;
}
__global__ void rfd4ScaleToBfK(const float* __restrict__ x, bf* __restrict__ y, float s, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2bfloat16(x[t] * s);
}
#endif
// seq [n, seqF], cond0 [n, condF], pairF [n*n, pairF], pairCondF [pairCondF], mask [n], pairMask [n*n]
inline TrunkSave trunkForward(Trunk& t, const real* seq, const real* cond0, const real* pairF, const real* pairCondF,
                              const real* mask, const real* pm, int n, TrunkOut& o) {
  TrunkSave s{}; s.n = n;
  const size_t nn = (size_t)n * n;
#ifndef GRAD_F64
  if (BF16 && n > 0 && t.D > 0 && t.P > 0 && t.C > 0 && t.PC > 0) {
    s.bf = true;
    // Allocate all persistent saves and output buffers outside Scratch scopes
    bf *c0Bf = bfGet((size_t)n * t.C), *t1Bf = bfGet((size_t)n * t.C);
    bf *sg1HBf = bfGet((size_t)n * 2 * t.c1.I), *sg2HBf = bfGet((size_t)n * 2 * t.c2.I);
    s.c0Bf = c0Bf; s.t1Bf = t1Bf; s.sg1HBf = sg1HBf; s.sg2HBf = sg2HBf;
    s.c = ARENA.get((size_t)n * t.C);
    bf *zrBf = bfGet(nn * t.P), *znBf = bfGet(nn * t.P);
    s.zrBf = zrBf; s.znBf = znBf;
    s.invIn = ARENA.get(nn); s.invAda = ARENA.get(nn);
    s.zc0 = ARENA.get(t.PC); s.zc = ARENA.get(t.PC);
    s.cn1 = ARENA.get(t.PC); s.g1 = ARENA.get(t.P);
    s.szc = {s.zc0, t.PC, ARENA.get(1), 1};
    s.scn1 = {s.zc, t.PC, ARENA.get(1), 1};

    int nZ = 1;
    for (int i = 0; i < t.nlayers; ++i) nZ += t.hasUpdate(i);
    s.s.assign(t.nlayers + 1, nullptr);
    s.sBf.assign(t.nlayers, nullptr);
    s.zBf.assign(std::max(1, t.nlayers), nullptr);
    bf* zInitBf = bfGet(nn * t.P);
    s.zBf[0] = zInitBf;
    for (int i = 0; i < t.nlayers; ++i) {
      s.sBf[i] = bfGet((size_t)n * t.D);
      if (i + 1 < t.nlayers) s.zBf[i + 1] = t.hasUpdate(i) ? bfGet(nn * t.P) : s.zBf[i];
    }
    real* sf = ARENA.get((size_t)n * t.D);
    s.s[t.nlayers] = sf;
    bf* sfBf = bfGet((size_t)n * t.D);
    s.sfBf = sfBf;
    Rms* norms[3] = {&t.caN, &t.latN, &t.seqN};
    Linear* heads[3] = {&t.ca, &t.lat, &t.seq};
    real** outs[3] = {&o.ca, &o.latents, &o.logits};
    for (int k = 0; k < 3; ++k) {
      s.headNBf[k] = bfGet((size_t)n * t.D);
      s.headInv[k] = ARENA.get(n);
      *outs[k] = ARENA.get((size_t)n * heads[k]->N);
    }
    o.insertion = nullptr;
    if (t.insertion) {
      s.qBf = bfGet((size_t)n * t.D);
      s.kBf = bfGet((size_t)n * t.D);
      o.insertion = ARENA.get(nn);
    }

    // Conditioning + s_init + O(1)-row broadcast z_init + layer loop inside Scratch
    {
      Scratch runSc;
      {
        Scratch sc;
        real *c0F = ARENA.get((size_t)n * t.C), *t1F = ARENA.get((size_t)n * t.C);
        linFwdPadBf(t.condIn, cond0, nullptr, c0F, n);
        rfd4ToBf(c0F, c0Bf, (size_t)n * t.C);
        swiGluFwdBf(t.c1, c0Bf, mask, t1F, n, true, sg1HBf);
        rfd4ToBf(t1F, t1Bf, (size_t)n * t.C);
        swiGluFwdBf(t.c2, t1Bf, mask, s.c, n, true, sg2HBf);
      }
      linFwdPadBf(t.pairCondIn, pairCondF, nullptr, s.zc0, 1);
      rmsFwdK<<<1, 32, 0, STREAM>>>(s.zc0, t.PC, t.pairCondN.w.w, s.zc, t.PC, s.szc.inv, 1, t.PC, 1e-5f);
      rmsFwdK<<<1, 32, 0, STREAM>>>(s.zc, t.PC, t.pairAda.cn.w.w, s.cn1, t.PC, s.scn1.inv, 1, t.PC, 1e-5f);
      linFwdPadBf(t.pairAda.gamma, s.cn1, nullptr, s.g1, 1);
      real* b1 = ARENA.get(t.P);
      linFwdPadBf(t.pairAda.beta, s.cn1, nullptr, b1, 1);

      real *zCur = ARENA.get(nn * t.P), *zNext = nZ > 1 ? ARENA.get(nn * t.P) : nullptr;
      {
        Scratch sc;
        real* zr = ARENA.get(nn * t.P);
        linFwdPadBf(t.pairIn, pairF, nullptr, zr, nn);
        zinitNormAdaFwdBfK<<<blocks(nn, 8), 256, 0, STREAM>>>(
            zr, t.pairInN.w.w, s.g1, b1, pm, zrBf, znBf, s.invIn, s.invAda, zCur, zInitBf, nn, t.P);
      }

      const bool triBfOk = (n % 8 == 0 && t.P % 8 == 0 && t.TRI % 8 == 0);
      real *sBuf0 = t.nlayers > 0 ? ARENA.get((size_t)n * t.D) : sf;
      real *sBuf1 = t.nlayers > 1 ? ARENA.get((size_t)n * t.D) : nullptr;
      real *sCur = sBuf0, *sNext = sBuf1;
      linFwdPadBf(t.seqIn, seq, nullptr, sCur, n);
      maskRowsK<<<blocks((size_t)n * t.D), 256, 0, STREAM>>>(sCur, mask, n, t.D);
      for (int i = 0; i < t.nlayers; ++i) {
        rfd4ToBf(sCur, static_cast<bf*>(s.sBf[i]), (size_t)n * t.D);
        real* sDst = (i + 1 == t.nlayers) ? sf : sNext;
        {
          Scratch sc;
          tokenForward(t.layers[i], sCur, zCur, s.c, mask, sDst, n);
          if (t.hasUpdate(i)) {
            const bool prevBf = BF16;
            if (!triBfOk) BF16 = false;
            puForward(t.updates[i], sDst, zCur, mask, pm, zNext, n);
            BF16 = prevBf;
          }
        }
        std::swap(sCur, sNext);
        if (t.hasUpdate(i)) {
          std::swap(zCur, zNext);
          if (i + 1 < t.nlayers) rfd4ToBf(zCur, static_cast<bf*>(s.zBf[i + 1]), nn * t.P);
        }
      }
    }

    // Readout heads
    rfd4ToBf(sf, sfBf, (size_t)n * t.D);
    for (int k = 0; k < 3; ++k) {
      bf* hnBf = static_cast<bf*>(s.headNBf[k]);
      rfd4RmsFwdToBfK<<<blocks(n, 8), 256, 0, STREAM>>>(sf, norms[k]->w.w, hnBf, s.headInv[k], n, t.D);
      linFwdPadBf(*heads[k], nullptr, hnBf, *outs[k], n);
    }
    if (t.insertion) {
      Scratch sc;
      bf *qBf = static_cast<bf*>(s.qBf), *kBf = static_cast<bf*>(s.kBf);
      if (n % 8 == 0 && t.D % 8 == 0) {
        const Linear* roles[2] = {&t.insQ, &t.insK};
        bf* dummyBias = nullptr;
        bf* Wqk = packLinears(roles, 2, &dummyBias);
        bf* qkBf = bfGet((size_t)n * 2 * t.D);
        mmBf(sfBf, Wqk, qkBf, n, t.D, 2 * t.D);
        rfd4Split2BfK<<<blocks((size_t)n * t.D), 256, 0, STREAM>>>(qkBf, qBf, kBf, n, t.D);
        mmBTBf(qBf, kBf, o.insertion, n, n, t.D);
        rfd4ScaleFInPlaceK<<<blocks(nn), 256, 0, STREAM>>>(o.insertion, 1.f / sqrtf((float)t.D), nn);
      } else {
        real *qF = ARENA.get((size_t)n * t.D), *kF = ARENA.get((size_t)n * t.D);
        linFwdPadBf(t.insQ, nullptr, sfBf, qF, n);
        linFwdPadBf(t.insK, nullptr, sfBf, kF, n);
        rfd4ToBf(qF, qBf, (size_t)n * t.D);
        rfd4ToBf(kF, kBf, (size_t)n * t.D);
        mmBT(qF, kF, o.insertion, n, n, t.D, 0.f, 1.f / sqrtf((float)t.D));
      }
    }
    return s;
  }
#endif
  s.c0 = ARENA.get((size_t)n * t.C); t.condIn.forward(cond0, s.c0, n);
  s.t1 = ARENA.get((size_t)n * t.C); s.sg1 = sgForward(t.c1, s.c0, mask, s.t1, n);
  s.c = ARENA.get((size_t)n * t.C); s.sg2 = sgForward(t.c2, s.t1, mask, s.c, n);
  s.sInit = ARENA.get((size_t)n * t.D); t.seqIn.forward(seq, s.sInit, n);
  maskRowsK<<<blocks((size_t)n * t.D), 256, 0, STREAM>>>(s.sInit, mask, n, t.D);
  s.zr = ARENA.get(nn * t.P); t.pairIn.forward(pairF, s.zr, nn);
  s.zn = ARENA.get(nn * t.P); s.szn = rmsForward(t.pairInN, s.zr, t.P, s.zn, t.P, nn);
  maskRowsK<<<blocks(nn * t.P), 256, 0, STREAM>>>(s.zn, pm, nn, t.P);
  s.zc0 = ARENA.get(t.PC); t.pairCondIn.forward(pairCondF, s.zc0, 1);
  s.zc = ARENA.get(t.PC); s.szc = rmsForward(t.pairCondN, s.zc0, t.PC, s.zc, t.PC, 1);
  s.zcRep = ARENA.get(nn * t.PC); repRowK<<<blocks(nn * t.PC), 256, 0, STREAM>>>(s.zc, s.zcRep, nn, t.PC);
  s.zInit = ARENA.get(nn * t.P); s.ada = adaRForward(t.pairAda, s.zn, s.zcRep, pm, s.zInit, nn);
  s.s.assign(t.nlayers + 1, nullptr); s.z.assign(t.nlayers + 1, nullptr);
  s.s[0] = s.sInit; s.z[0] = s.zInit;
  for (int i = 0; i < t.nlayers; ++i) {
    s.s[i + 1] = ARENA.get((size_t)n * t.D);
    s.z[i + 1] = t.hasUpdate(i) ? ARENA.get(nn * t.P) : s.z[i];     // (both outside the layer's scratch scope)
    Scratch sc;
    tokenForward(t.layers[i], s.s[i], s.z[i], s.c, mask, s.s[i + 1], n);
    if (t.hasUpdate(i)) puForward(t.updates[i], s.s[i + 1], s.z[i], mask, pm, s.z[i + 1], n);
  }
  const real* sf = s.s.back();
  Rms* norms[3] = {&t.caN, &t.latN, &t.seqN};
  Linear* heads[3] = {&t.ca, &t.lat, &t.seq};
  real** outs[3] = {&o.ca, &o.latents, &o.logits};
  for (int k = 0; k < 3; ++k) {
    s.headN[k] = ARENA.get((size_t)n * t.D); s.sh[k] = rmsForward(*norms[k], sf, t.D, s.headN[k], t.D, n);
    *outs[k] = ARENA.get((size_t)n * heads[k]->N); heads[k]->forward(s.headN[k], *outs[k], n);
  }
  o.insertion = nullptr;
  if (t.insertion) {
    s.q = ARENA.get((size_t)n * t.D); t.insQ.forward(sf, s.q, n);
    s.k = ARENA.get((size_t)n * t.D); t.insK.forward(sf, s.k, n);
    o.insertion = ARENA.get(nn); mmBT(s.q, s.k, o.insertion, n, n, t.D, 0, 1 / sqrt((real)t.D));
  }
  return s;
}
// the heads' cotangents (any null) -> every parameter (the inputs are data)
inline void trunkBackward(Trunk& t, const TrunkSave& s, const real* seq, const real* cond0, const real* pairF,
                          const real* pairCondF, const real* mask, const real* pm, const TrunkOut& d) {
  Scratch scratch;
  const int n = s.n; const size_t nn = (size_t)n * n;
#ifndef GRAD_F64
  if (s.bf) {
    const bf* sfBf = static_cast<const bf*>(s.sfBf);
    real* ds = ARENA.zeros((size_t)n * t.D);
    Rms* norms[3] = {&t.caN, &t.latN, &t.seqN};
    Linear* heads[3] = {&t.ca, &t.lat, &t.seq};
    const real* douts[3] = {d.ca, d.latents, d.logits};
    const bool pwD = t.D <= 1536;
    const unsigned grN = (unsigned)std::min<size_t>(blocks(n, 8), 1024);
    const size_t shD = (pwD ? 8 : 1) * (size_t)t.D * sizeof(float);
    for (int k = 0; k < 3; ++k) {
      if (!douts[k]) continue;
      Scratch sc;
      bf* dnBf = bfGet((size_t)n * t.D);
      linBwdPadBf(*heads[k], nullptr, static_cast<const bf*>(s.headNBf[k]), douts[k], nullptr, dnBf, n, false);
      const FixedSum fw(norms[k]->w.g, t.D);
      rfd4RmsBwdFromBfK<<<grN, 256, norms[k]->w.g ? shD : 0, STREAM>>>(
          sfBf, norms[k]->w.w, s.headInv[k], dnBf, ds, norms[k]->w.g, fw.fx(), n, t.D, true, pwD);
      fw.finish();
    }
    if (t.insertion && d.insertion) {
      Scratch sc;
      const float scF = 1.f / sqrtf((float)t.D);
      const bf *qBf = static_cast<const bf*>(s.qBf), *kBf = static_cast<const bf*>(s.kBf);
      if (n % 8 == 0 && t.D % 8 == 0) {
        bf* dinsBf = bfGet(nn);
        rfd4ScaleToBfK<<<blocks(nn), 256, 0, STREAM>>>(d.insertion, dinsBf, scF, nn);
        bf* dqBf = bfGet((size_t)n * t.D);
        mmBf(dinsBf, kBf, dqBf, n, n, t.D);
        real* dkF = ARENA.get((size_t)n * t.D);
        mmATBf(dinsBf, qBf, dkF, n, n, t.D, 0.f);
        bf* dqkBf = bfGet((size_t)n * 2 * t.D);
        rfd4Pack2BfK<<<blocks((size_t)n * 2 * t.D), 256, 0, STREAM>>>(dqBf, dkF, dqkBf, n, t.D);
        const Linear* roles[2] = {&t.insQ, &t.insK};
        if (t.insQ.w.g || t.insK.w.g) {
          real* dW = ARENA.get((size_t)t.D * 2 * t.D);
          mmATBf(sfBf, dqkBf, dW, n, t.D, 2 * t.D, 0.f);
          rfd4UnpackLinSafe(roles, 2, dW);
        }
        bf* dummyBias = nullptr;
        bf* Wqk = packLinears(roles, 2, &dummyBias);
        mmBTBf(dqkBf, Wqk, ds, n, t.D, 2 * t.D, 1.f);
      } else {
        real *qF = rfd4Widen(qBf, (size_t)n * t.D), *kF = rfd4Widen(kBf, (size_t)n * t.D);
        real *dqF = ARENA.get((size_t)n * t.D), *dkF = ARENA.get((size_t)n * t.D);
        mm(d.insertion, kF, dqF, n, n, t.D, 0.f, scF);
        mmAT(d.insertion, qF, dkF, n, n, t.D, 0.f, scF);
        linBwdPadBf(t.insQ, nullptr, sfBf, dqF, nullptr, ds, n, true);
        linBwdPadBf(t.insK, nullptr, sfBf, dkF, nullptr, ds, n, true);
      }
    }
    const bool triBfOk = (n % 8 == 0 && t.P % 8 == 0 && t.TRI % 8 == 0);
    real* dz = ARENA.zeros(nn * t.P);
    real* dc = ARENA.zeros((size_t)n * t.C);
    for (int i = t.nlayers; i-- > 0;) {
      Scratch sc;
      real* si = rfd4Widen(static_cast<const bf*>(s.sBf[i]), (size_t)n * t.D);
      real* zi = rfd4Widen(static_cast<const bf*>(s.zBf[i]), nn * t.P);
      real* so = ARENA.get((size_t)n * t.D);
      TokenSave ts = tokenForward(t.layers[i], si, zi, s.c, mask, so, n);
      if (t.hasUpdate(i)) {
        const bool prevBf = BF16;
        if (!triBfOk) BF16 = false;
        real* zo = ARENA.get(nn * t.P);
        PuSave us = puForward(t.updates[i], so, zi, mask, pm, zo, n);
        real* dzIn = ARENA.get(nn * t.P);
        puBackward(t.updates[i], us, mask, pm, dz, dzIn, ds);
        BF16 = prevBf;
        GK(cudaMemcpyAsync(dz, dzIn, nn * t.P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      }
      real *dsIn = ARENA.get((size_t)n * t.D), *dzt = ARENA.zeros(nn * t.P);
      tokenBackward(t.layers[i], ts, mask, ds, dsIn, dzt, dc, n);
      add(dz, dzt, nn * t.P);
      GK(cudaMemcpyAsync(ds, dsIn, (size_t)n * t.D * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    // O(1)-row broadcast z_init backward + fused pairAda.xn & pairInN RMSNorm backward
    {
      Scratch sc;
      const unsigned gy = (unsigned)std::min<size_t>(64, std::max<size_t>(1, (nn + 7) / 8));
      real *gb = ARENA.zeros(2 * t.P), *part = ARENA.get((size_t)gy * 2 * t.P);
      zinitAdaGradPart2DBfK<<<dim3((unsigned)((t.P + 31) / 32), gy), dim3(32, 8), 0, STREAM>>>(
          static_cast<const bf*>(s.znBf), s.invAda, s.g1, pm, dz, part, nn, t.P);
      sumColsK<<<blocks(2 * t.P, 32), 256, 0, STREAM>>>(gb, part, (int)gy, 2 * t.P);
      real* dcn1 = ARENA.zeros(t.PC);
      linBwdPadBf(t.pairAda.gamma, s.cn1, nullptr, gb, nullptr, dcn1, 1, false);
      linBwdPadBf(t.pairAda.beta, s.cn1, nullptr, gb + t.P, nullptr, dcn1, 1, true);
      real* dzc = ARENA.zeros(t.PC);
      rmsBackward(t.pairAda.cn, s.scn1, dcn1, t.PC, dzc, t.PC, false);
      real* dzc0 = ARENA.get(t.PC);
      rmsBackward(t.pairCondN, s.szc, dzc, t.PC, dzc0, t.PC, false);
      linBwdPadBf(t.pairCondIn, pairCondF, nullptr, dzc0, nullptr, (real*)nullptr, 1, false);

      bf* dzrBf = bfGet(nn * t.P);
      const bool pwP = t.P <= 1536;
      const unsigned grP = (unsigned)std::min<size_t>(blocks(nn, 8), 1024);
      const size_t shP = (pwP ? 8 : 1) * (size_t)t.P * sizeof(float);
      const FixedSum fw(t.pairInN.w.g, t.P);
      zinitTwoRmsBwdBfK<<<grP, 256, t.pairInN.w.g ? shP : 0, STREAM>>>(
          static_cast<const bf*>(s.zrBf), static_cast<const bf*>(s.znBf), s.invIn, s.invAda,
          t.pairInN.w.w, s.g1, pm, dz, dzrBf, t.pairInN.w.g, fw.fx(), nn, t.P, pwP);
      fw.finish();
      linBwdPadBf(t.pairIn, pairF, nullptr, nullptr, dzrBf, (real*)nullptr, nn, false);
    }
    // s_init
    {
      Scratch sc;
      bf* dsBf = bfGet((size_t)n * t.D);
      maskRowsToBfK<<<blocks((size_t)n * t.D), 256, 0, STREAM>>>(ds, mask, dsBf, n, t.D);
      linBwdPadBf(t.seqIn, seq, nullptr, nullptr, dsBf, (real*)nullptr, n, false);
    }
    // c
    {
      Scratch sc;
      real *dt1 = ARENA.zeros((size_t)n * t.C), *dc0 = ARENA.zeros((size_t)n * t.C);
      swiGluBwdBf(t.c2, Rfd4SgBfSave{static_cast<const bf*>(s.t1Bf), static_cast<bf*>(s.sg2HBf), (size_t)n}, mask, dc, dt1, false);
      swiGluBwdBf(t.c1, Rfd4SgBfSave{static_cast<const bf*>(s.c0Bf), static_cast<bf*>(s.sg1HBf), (size_t)n}, mask, dt1, dc0, false);
      linBwdPadBf(t.condIn, cond0, nullptr, dc0, nullptr, (real*)nullptr, n, false);
    }
    return;
  }
#endif
  const real* sf = s.s.back();
  real* ds = ARENA.zeros((size_t)n * t.D);
  Rms* norms[3] = {&t.caN, &t.latN, &t.seqN};
  Linear* heads[3] = {&t.ca, &t.lat, &t.seq};
  const real* douts[3] = {d.ca, d.latents, d.logits};
  for (int k = 0; k < 3; ++k) {
    if (!douts[k]) continue;
    real* dn = ARENA.get((size_t)n * t.D); heads[k]->backward(s.headN[k], douts[k], dn, n);
    rmsBackward(*norms[k], s.sh[k], dn, t.D, ds, t.D, true);
  }
  if (t.insertion && d.insertion) {
    // ins = q k^T / sqrt(D): dq = dins k, dk = dins^T q
    const real sc = 1 / sqrt((real)t.D);
    real *dq = ARENA.get((size_t)n * t.D), *dk = ARENA.get((size_t)n * t.D);
    mm(d.insertion, s.k, dq, n, n, t.D, 0, sc);
    mmAT(d.insertion, s.q, dk, n, n, t.D, 0, sc);
    t.insQ.backward(sf, dq, ds, n, true); t.insK.backward(sf, dk, ds, n, true);
  }
  real* dz = ARENA.zeros(nn * t.P);
  real* dc = ARENA.zeros((size_t)n * t.C);
  for (int i = t.nlayers; i-- > 0;) {
    Scratch sc;
    real* so = ARENA.get((size_t)n * t.D);
    TokenSave ts = tokenForward(t.layers[i], s.s[i], s.z[i], s.c, mask, so, n);
    if (t.hasUpdate(i)) {
      real* zo = ARENA.get(nn * t.P);
      PuSave us = puForward(t.updates[i], so, s.z[i], mask, pm, zo, n);
      real* dzIn = ARENA.get(nn * t.P);
      puBackward(t.updates[i], us, mask, pm, dz, dzIn, ds);     // ds += the update's route into the layer's output
      GK(cudaMemcpyAsync(dz, dzIn, nn * t.P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    real *dsIn = ARENA.get((size_t)n * t.D), *dzt = ARENA.zeros(nn * t.P);
    tokenBackward(t.layers[i], ts, mask, ds, dsIn, dzt, dc, n);
    add(dz, dzt, nn * t.P);
    GK(cudaMemcpyAsync(ds, dsIn, (size_t)n * t.D * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  // z_init
  real *dzn = ARENA.zeros(nn * t.P), *dzcRep = ARENA.zeros(nn * t.PC);
  adaRBackward(t.pairAda, s.ada, pm, dz, dzn, dzcRep);
  real* dzc = ARENA.zeros(t.PC); colSum(dzc, dzcRep, nn, t.PC);
  real* dzc0 = ARENA.get(t.PC); rmsBackward(t.pairCondN, s.szc, dzc, t.PC, dzc0, t.PC, false);
  t.pairCondIn.backward(pairCondF, dzc0, nullptr, 1);
  maskRowsK<<<blocks(nn * t.P), 256, 0, STREAM>>>(dzn, pm, nn, t.P);
  real* dzr = ARENA.get(nn * t.P); rmsBackward(t.pairInN, s.szn, dzn, t.P, dzr, t.P, false);
  t.pairIn.backward(pairF, dzr, nullptr, nn);
  // s_init
  maskRowsK<<<blocks((size_t)n * t.D), 256, 0, STREAM>>>(ds, mask, n, t.D);
  t.seqIn.backward(seq, ds, nullptr, n);
  // c
  real* dt1 = ARENA.zeros((size_t)n * t.C); sgBackward(t.c2, s.sg2, mask, dc, dt1);
  real* dc0 = ARENA.zeros((size_t)n * t.C); sgBackward(t.c1, s.sg1, mask, dt1, dc0);
  t.condIn.backward(cond0, dc0, nullptr, n);
}

}  // namespace rfd4p
}  // namespace grad
