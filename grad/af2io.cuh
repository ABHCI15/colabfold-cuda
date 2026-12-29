// AlphaFold 2's input embedder and output heads for training, around the Evoformer (af2.cuh) and the structure module
// (af2sm.cuh). af2/src/evoformer.cuh's embed() and af2.cu's heads are what the forward is held to - and, through
// af2/oracle.py's dumps, af3-any-model's JAX itself.
//
//   embedder  msa   = msa_feat W + b + target_feat W1d + b1d   (row 0: + LN(prev msa first row))
//             pair  = left[aa_i] + right[aa_j] + prev_pos_linear(dgram of prev pseudo-beta) + LN(prev pair) + relpos
//             extra = extra_msa_activations([one-hot(23) | has_deletion | deletion_value])
//   heads     single = single_activations(msa row 0); pLDDT (LN structure act, two ReLU layers, 50 bins); PAE (pair, 64);
//             distogram (pair half_logits, symmetrised); masked MSA (msa, 22); experimentally resolved (single, 37)
//
// The recycled inputs (prev msa row, pair, positions) are stop_gradient in AlphaFold 2: their LayerNorms' parameters
// train, the inputs take no gradient. The residue type clipped to 0..20 and the relative encoding's cross-chain rows as
// the port has them (monomer: the 65 offset rows alone; multimer: + same-entity and symmetry rows).
#pragma once
#include "ops.cuh"

namespace grad {
namespace af2 {

#ifndef GRAD_F64
template <class SRC>
__global__ void af2IoPad2DBfK(const SRC* __restrict__ src, bf* __restrict__ dst, size_t rows, int C, int Cp, size_t maxRows) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Cp) return;
  const int c = (int)(t % Cp);
  const size_t r = t / Cp;
  dst[t] = (r < maxRows && c < C) ? __float2bfloat16(ldr(src + r * C + c)) : __float2bfloat16(0.f);
}
__global__ void af2IoUnpadBiasK(float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ b,
                                size_t rows, int C, int Cp, float beta) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const int c = (int)(t % C);
  const size_t r = t / C;
  const float v = src[r * Cp + c] + (b ? b[c] : 0.f);
  dst[t] = beta == 0.f ? v : beta * dst[t] + v;
}
__global__ void af2IoUnpadAdd2DK(float* __restrict__ dst, const float* __restrict__ src, int R, int C, int Cp) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)R * C) return;
  const int c = (int)(t % C), r = (int)(t / C);
  dst[t] += src[(size_t)r * Cp + c];
}
inline void af2IoToBf(const float* x, bf* y, size_t n) {
  if (!n) return;
  if (!((uintptr_t)x & 7) && !((uintptr_t)y & 3)) toBf(x, y, n);
  else af2IoPad2DBfK<<<blocks(n), 256, 0, STREAM>>>(x, y, 1, (int)n, (int)n, 1);
}
inline bf* af2IoToBf(const float* x, size_t n) {
  bf* y = bfGet(n);
  af2IoToBf(x, y, n);
  return y;
}
inline void af2IoLinFwdBf(const Linear& l, const float* xF, const bf* xBf, float* y, size_t rows, float beta = 0.f,
                          bool applyBias = true) {
  if (!rows) return;
  const int K = l.K, N = l.N;
  const bool doBias = applyBias && l.hasBias;
  if (K % 8 == 0 && N % 8 == 0) {
    Scratch sc;
    const bf* xb = xBf ? xBf : af2IoToBf(xF, rows * K);
    const bf* wb = af2IoToBf(l.w.w, (size_t)K * N);
    if (l.trans) mmBTBf(xb, wb, y, (int)rows, N, K, beta);
    else mmBf(xb, wb, y, (int)rows, K, N, beta);
    if (doBias) biasAddK<<<blocks(rows * N), 256, 0, STREAM>>>(y, l.b.w, rows, N);
    return;
  }
  Scratch sc;
  const int Kp = (K + 7) & ~7, Np = (N + 7) & ~7;
  const bf* xp = nullptr;
  if (Kp == K) xp = xBf ? xBf : af2IoToBf(xF, rows * K);
  else {
    bf* buf = bfGet(rows * Kp);
    if (xBf) af2IoPad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xBf, buf, rows, K, Kp, rows);
    else af2IoPad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xF, buf, rows, K, Kp, rows);
    xp = buf;
  }
  bf* wp = bfGet((size_t)Np * Kp);
  if (l.trans) af2IoPad2DBfK<<<blocks((size_t)Np * Kp), 256, 0, STREAM>>>(l.w.w, wp, Np, K, Kp, (size_t)N);
  else af2IoPad2DBfK<<<blocks((size_t)Kp * Np), 256, 0, STREAM>>>(l.w.w, wp, Kp, N, Np, (size_t)K);
  if (Np == N) {
    if (l.trans) mmBTBf(xp, wp, y, (int)rows, N, Kp, beta);
    else mmBf(xp, wp, y, (int)rows, Kp, N, beta);
    if (doBias) biasAddK<<<blocks(rows * N), 256, 0, STREAM>>>(y, l.b.w, rows, N);
  } else {
    float* yp = ARENA.get(rows * Np);
    if (l.trans) mmBTBf(xp, wp, yp, (int)rows, Np, Kp, 0.f);
    else mmBf(xp, wp, yp, (int)rows, Kp, Np, 0.f);
    af2IoUnpadBiasK<<<blocks(rows * N), 256, 0, STREAM>>>(y, yp, doBias ? l.b.w : nullptr, rows, N, Np, beta);
  }
}
template <class DX>
inline void af2IoLinBwdBf(Linear& l, const float* xF, const bf* xBf, const float* dyF, const bf* dyBf, DX* dx,
                          size_t rows, bool accumulate = false) {
  if (!rows) return;
  const int K = l.K, N = l.N;
  if (K % 8 == 0 && N % 8 == 0) {
    Scratch sc;
    linearBwdBf(l, xBf ? xBf : af2IoToBf(xF, rows * K), dyBf ? dyBf : af2IoToBf(dyF, rows * N), dx, rows, accumulate);
    return;
  }
  Scratch sc;
  const int Kp = (K + 7) & ~7, Np = (N + 7) & ~7;
  const bf* dyp = nullptr;
  if (Np == N) dyp = dyBf ? dyBf : af2IoToBf(dyF, rows * N);
  else {
    bf* buf = bfGet(rows * Np);
    if (dyBf) af2IoPad2DBfK<<<blocks(rows * Np), 256, 0, STREAM>>>(dyBf, buf, rows, N, Np, rows);
    else af2IoPad2DBfK<<<blocks(rows * Np), 256, 0, STREAM>>>(dyF, buf, rows, N, Np, rows);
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
    if (Kp == K) xp = xBf ? xBf : af2IoToBf(xF, rows * K);
    else {
      bf* buf = bfGet(rows * Kp);
      if (xBf) af2IoPad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xBf, buf, rows, K, Kp, rows);
      else af2IoPad2DBfK<<<blocks(rows * Kp), 256, 0, STREAM>>>(xF, buf, rows, K, Kp, rows);
      xp = buf;
    }
    if (Kp == K && Np == N) {
      if (l.trans) mmATBf(dyp, xp, l.w.g, (int)rows, N, K);
      else mmATBf(xp, dyp, l.w.g, (int)rows, K, N);
    } else {
      float* dWp = ARENA.get((size_t)Np * Kp);
      if (l.trans) {
        mmATBf(dyp, xp, dWp, (int)rows, Np, Kp, 0.f);
        af2IoUnpadAdd2DK<<<blocks((size_t)N * K), 256, 0, STREAM>>>(l.w.g, dWp, N, K, Kp);
      } else {
        mmATBf(xp, dyp, dWp, (int)rows, Kp, Np, 0.f);
        af2IoUnpadAdd2DK<<<blocks((size_t)K * N), 256, 0, STREAM>>>(l.w.g, dWp, K, N, Np);
      }
    }
  }
  if (!dx) return;
  bf* wp = bfGet((size_t)Np * Kp);
  if (l.trans) af2IoPad2DBfK<<<blocks((size_t)Np * Kp), 256, 0, STREAM>>>(l.w.w, wp, Np, K, Kp, (size_t)N);
  else af2IoPad2DBfK<<<blocks((size_t)Kp * Np), 256, 0, STREAM>>>(l.w.w, wp, Kp, N, Np, (size_t)K);
  if (Kp == K) {
    if (l.trans) mmBf(dyp, wp, dx, (int)rows, Np, K, accumulate ? 1.f : 0.f);
    else mmBTBf(dyp, wp, dx, (int)rows, K, Np, accumulate ? 1.f : 0.f);
  } else {
    float* dxp = ARENA.get(rows * Kp);
    if (l.trans) mmBf(dyp, wp, dxp, (int)rows, Np, Kp, 0.f);
    else mmBTBf(dyp, wp, dxp, (int)rows, Kp, Np, 0.f);
    if constexpr (sizeof(DX) == 4) {
      af2IoUnpadBiasK<<<blocks(rows * K), 256, 0, STREAM>>>(reinterpret_cast<float*>(dx), dxp, nullptr, rows, K, Kp,
                                                            accumulate ? 1.f : 0.f);
    } else {
      float* dxf = ARENA.get(rows * K);
      if (accumulate) bfToFK<<<blocks(rows * K), 256, 0, STREAM>>>(reinterpret_cast<const bf*>(dx), dxf, rows * K);
      af2IoUnpadBiasK<<<blocks(rows * K), 256, 0, STREAM>>>(dxf, dxp, nullptr, rows, K, Kp, accumulate ? 1.f : 0.f);
      af2IoToBf(dxf, reinterpret_cast<bf*>(dx), rows * K);
    }
  }
}
__global__ void af2IoReluToBfK(const float* __restrict__ h, bf* __restrict__ r, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) r[t] = __float2bfloat16(h[t] > 0.f ? h[t] : 0.f);
}
__global__ void af2IoReluBwdBfK(bf* __restrict__ d, const bf* __restrict__ r, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n && __bfloat162float(r[t]) <= 0.f) d[t] = __float2bfloat16(0.f);
}
template <class DY>
__global__ void af2IoLnBwdFromBfK(const bf* __restrict__ xb, const DY* __restrict__ dy, const float* __restrict__ g,
                                  const float* __restrict__ rstd, float* __restrict__ dx, float* __restrict__ dg,
                                  float* __restrict__ db, unsigned long long* __restrict__ fg,
                                  unsigned long long* __restrict__ fb, size_t rows, int C, bool accumulate) {
  extern __shared__ float sh[];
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
      s1 += dv * (g ? g[c] : 1.f);
      s2 += dv * (g ? g[c] : 1.f) * xh;
      if (needParam) {
        sh[warp * 2 * C + c] += dv * xh;
        sh[warp * 2 * C + C + c] += dv;
      }
    }
    for (int o = 16; o > 0; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
    s1 /= C; s2 /= C;
    if (dx) {
      for (int c = lane; c < C; c += 32) {
        const float xh = __bfloat162float(xb[r * C + c]) * rs;
        const float dv = ldr(dy + r * C + c);
        const float v = rs * (dv * (g ? g[c] : 1.f) - s1 - xh * s2);
        if (accumulate) dx[r * C + c] += v;
        else dx[r * C + c] = v;
      }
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
inline void af2IoLnBwd(LayerNorm& ln, const LnSave& s, const DY* dy, float* dx, size_t rows, bool accumulate) {
  if (dx && s.xb && lnBackwardBf(ln, s, dy, dx, rows, accumulate)) return;
  if (s.xb && ln.C <= 768) {
    const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 8), 1024);
    const bool needParam = (ln.g.g != nullptr) || (ln.b.g != nullptr);
    const size_t sh = needParam ? 8 * 2 * (size_t)ln.C * sizeof(float) : 0;
    const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C);
    af2IoLnBwdFromBfK<DY><<<gr, 256, sh, STREAM>>>(static_cast<const bf*>(s.xb), dy, ln.g.w, s.rstd, dx, ln.g.g, ln.b.g,
                                                   fg.fx(), fb.fx(), rows, ln.C, accumulate);
    fg.finish(); fb.finish();
    return;
  }
  Scratch sc;
  float* dxOut = dx ? dx : ARENA.get(rows * ln.C);
  if (s.xb && !s.x) {
    LnSave f = s; f.xb = nullptr;
    float* xf = ARENA.get(rows * ln.C);
    bfToFK<<<blocks(rows * ln.C), 256, 0, STREAM>>>(static_cast<const bf*>(s.xb), xf, rows * ln.C);
    f.x = xf; f.mean = ARENA.zeros(rows);
    lnBackward(ln, f, dy, dxOut, rows, dx ? accumulate : false);
    return;
  }
  lnBackward(ln, s, dy, dxOut, rows, dx ? accumulate : false);
}
#endif

// Parameter-only LayerNorm backward for stop_gradient recycled inputs (no dx allocation or write)
__global__ void af2LnParamOnlyBwdK(const real* __restrict__ x, const real* __restrict__ dy,
                                   const real* __restrict__ mean, const real* __restrict__ rstd,
                                   real* __restrict__ dg, real* __restrict__ db,
                                   unsigned long long* __restrict__ fg, unsigned long long* __restrict__ fb,
                                   size_t rows, int C, bool perWarp) {
  extern __shared__ real sh[];
  const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int stride = 2 * C, shLen = (perWarp ? warps : 1) * stride;
  for (int i = threadIdx.x; i < shLen; i += blockDim.x) sh[i] = 0;
  __syncthreads();
  for (size_t r = (size_t)blockIdx.x * warps + warp; r < rows; r += (size_t)gridDim.x * warps) {
    const real mu = mean[r], rs = rstd[r];
    for (int c = lane; c < C; c += 32) {
      const real dv = dy[r * C + c];
      const real xh = (x[r * C + c] - mu) * rs;
      if (perWarp) {
        sh[warp * stride + c] += dv * xh;
        sh[warp * stride + C + c] += dv;
      } else {
        atomicAdd(&sh[c], dv * xh);
        atomicAdd(&sh[C + c], dv);
      }
    }
  }
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    real ag = sh[c], ab = sh[C + c];
    if (perWarp) {
      for (int w = 1; w < warps; ++w) {
        ag += sh[w * stride + c];
        ab += sh[w * stride + C + c];
      }
    }
    if (dg) addFx(&dg[c], fg ? fg + c : nullptr, ag);
    if (db) addFx(&db[c], fb ? fb + c : nullptr, ab);
  }
}
inline void af2LnParamOnlyBwd(LayerNorm& ln, const LnSave& s, const real* dy, size_t rows) {
  if (!rows || (!ln.g.g && !ln.b.g)) return;
  const bool perWarp = (8 * 2 * (size_t)ln.C * sizeof(real) <= 47 * 1024);
  if (!perWarp && DETERMINISTIC) {
    Scratch sc;
    real* t = ARENA.get(rows * ln.C);
    lnBackward(ln, s, dy, t, rows, false);
    return;
  }
  const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 8), 1024);
  const size_t sh = (perWarp ? 8 : 1) * 2 * (size_t)ln.C * sizeof(real);
  const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C);
  af2LnParamOnlyBwdK<<<gr, 256, sh, STREAM>>>(s.x, dy, s.mean, s.rstd, ln.g.g, ln.b.g, fg.fx(), fb.fx(), rows, ln.C, perWarp);
  fg.finish(); fb.finish();
}

// ---------------------------------------------------------------- the embedder
struct Embedder {
  int C = 256, Cz = 128, Ce = 64, F = 49, rel = 73;
  bool multimer = false;
  Linear msa, oneD, extra;                // msa_feat [F] -> C; target one-hot [21] -> C (as a gather); extra [25] -> Ce
  Param left, leftB, right, rightB, dg, dgB, relW, relB;   // [21, Cz], [15, Cz], [rel, Cz]
  LayerNorm prevRow, prevPair;
};
inline void forEachParam(Embedder& e, const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string E = "evoformer/";
  auto lin = [&](const std::string& n, Linear& l, int K, int N) {
    l.K = K; l.N = N; l.hasBias = true; f(E + n + "/weights", l.w, (size_t)K * N); f(E + n + "/bias", l.b, N);
  };
  lin("preprocess_msa", e.msa, e.F, e.C);
  lin("preprocess_1d", e.oneD, 21, e.C);
  lin("extra_msa_activations", e.extra, 25, e.Ce);
  f(E + "left_single/weights", e.left, (size_t)21 * e.Cz); f(E + "left_single/bias", e.leftB, e.Cz);
  f(E + "right_single/weights", e.right, (size_t)21 * e.Cz); f(E + "right_single/bias", e.rightB, e.Cz);
  f(E + "prev_pos_linear/weights", e.dg, (size_t)15 * e.Cz); f(E + "prev_pos_linear/bias", e.dgB, e.Cz);
  f(E + "~_relative_encoding/position_activations/weights", e.relW, (size_t)e.rel * e.Cz);
  f(E + "~_relative_encoding/position_activations/bias", e.relB, e.Cz);
  e.prevRow.C = e.C; f(E + "prev_msa_first_row_norm/scale", e.prevRow.g, e.C); f(E + "prev_msa_first_row_norm/offset", e.prevRow.b, e.C);
  e.prevPair.C = e.Cz; f(E + "prev_pair_norm/scale", e.prevPair.g, e.Cz); f(E + "prev_pair_norm/offset", e.prevPair.b, e.Cz);
}
struct EmbedInputs {
  const real* msaFeat;  const int* aatype;     // [N, L, F], [L]
  const int *ri, *asym, *entity, *sym;         // [L]
  const int* extraMsa; const real *hasDel, *delVal;   // [E, L]
  const real *prevRow, *prevPair, *prevPos;    // [L, C], [L, L, Cz], [L, 37, 3]
  int L, N, E;
};
__device__ __forceinline__ int clipAa(int a) { return a < 0 ? 0 : a > 20 ? 20 : a; }
// O(1) exact distogram bin (verified bit-identical across all 2.14B IEEE-754 float32s & float64 boundaries)
__device__ inline void pairRows(const EmbedInputs& in, int i, int j, bool multimer, int& bin, int& r0, int& r1, int& r2) {
  auto pb = [&](int r, int k) { int a = in.aatype[r] == 7 ? 1 : 3; return in.prevPos[((size_t)r * 37 + a) * 3 + k]; };
  real d2 = 0;
  for (int k = 0; k < 3; ++k) { real d = pb(i, k) - pb(j, k); d2 += d * d; }
  bin = -1;
  if (d2 > (real)(3.25f * 3.25f) && d2 < (real)1e8f) {
    int b = min(14, max(0, (int)((sqrt(d2) - (real)3.25f) * (real)0.8f)));
    real lo1 = (real)(3.25f + 1.25f * (b + 1));
    if (b < 14 && d2 >= lo1 * lo1) ++b;
    real lo = (real)(3.25f + 1.25f * b);
    if (b > 0 && d2 <= lo * lo) { --b; lo = (real)(3.25f + 1.25f * b); }
    real hi = (real)(3.25f + 1.25f * (b + 1));
    real upper = b < 14 ? hi * hi : (real)1e8;
    if (d2 > lo * lo && d2 < upper) bin = b;
  }
  int off = in.ri[i] - in.ri[j], clipped = min(max(off + 32, 0), 64);
  r0 = in.asym[i] == in.asym[j] ? clipped : multimer ? 65 : in.asym[i] > in.asym[j] ? 64 : 0;
  r1 = r2 = -1;
  if (multimer) {
    bool same = in.entity[i] == in.entity[j];
    if (same) r1 = 66;
    r2 = 67 + (same ? min(max(in.sym[i] - in.sym[j] + 2, 0), 4) : 5);
  }
}

// Fused prevPair LayerNorm + pair table gather (1 warp per pair; lane 0 computes pairRows once and broadcasts;
// writes only s.lp.mean/rstd, saving 72 MiB of persistent prevPairLn and 144 MiB of DRAM traffic at L=384)
__global__ void embedPairLnFwdK(EmbedInputs in, const real* __restrict__ left, const real* __restrict__ leftB,
                                const real* __restrict__ right, const real* __restrict__ rightB,
                                const real* __restrict__ dg, const real* __restrict__ dgB,
                                const real* __restrict__ relW, const real* __restrict__ relB,
                                const real* __restrict__ prevG, const real* __restrict__ prevB, real prevEps,
                                real* __restrict__ meanOut, real* __restrict__ rstdOut,
                                real* __restrict__ pair, int Cz, bool multimer, bool useSmem) {
  extern __shared__ real sm[];
  if (useSmem) {
    for (int c = threadIdx.x; c < Cz; c += blockDim.x) {
      sm[c] = leftB[c];
      sm[Cz + c] = rightB[c];
      sm[2 * Cz + c] = dgB[c];
      sm[3 * Cz + c] = relB[c];
      sm[4 * Cz + c] = prevG ? prevG[c] : (real)1;
      sm[5 * Cz + c] = prevB ? prevB[c] : (real)0;
    }
    __syncthreads();
  }
  const int L = in.L;
  const size_t pairs = (size_t)L * L;
  const size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (ij >= pairs) return;

  int ai = 0, aj = 0, bin = -1, r0 = 0, r1 = -1, r2 = -1;
  if (lane == 0) {
    const int i = (int)(ij / L), j = (int)(ij % L);
    pairRows(in, i, j, multimer, bin, r0, r1, r2);
    ai = clipAa(in.aatype[i]);
    aj = clipAa(in.aatype[j]);
  }
  ai = __shfl_sync(~0u, ai, 0);
  aj = __shfl_sync(~0u, aj, 0);
  bin = __shfl_sync(~0u, bin, 0);
  r0 = __shfl_sync(~0u, r0, 0);
  r1 = __shfl_sync(~0u, r1, 0);
  r2 = __shfl_sync(~0u, r2, 0);

  const real* px = in.prevPair + ij * Cz;
  real s = 0;
  for (int c = lane; c < Cz; c += 32) s += px[c];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / Cz;
  real vv = 0;
  for (int c = lane; c < Cz; c += 32) { const real d = px[c] - mu; vv += d * d; }
  for (int o = 16; o > 0; o >>= 1) vv += __shfl_xor_sync(~0u, vv, o);
  const real rs = rsqrt(vv / Cz + prevEps);
  if (lane == 0) { meanOut[ij] = mu; rstdOut[ij] = rs; }

  const real *lb = useSmem ? sm : leftB, *rb = useSmem ? sm + Cz : rightB;
  const real *db = useSmem ? sm + 2 * Cz : dgB, *pb = useSmem ? sm + 3 * Cz : relB;
  const real *pg = useSmem ? sm + 4 * Cz : prevG, *po = useSmem ? sm + 5 * Cz : prevB;
  real* out = pair + ij * Cz;
  for (int c = lane; c < Cz; c += 32) {
    const real pln = (px[c] - mu) * rs * (pg ? pg[c] : (real)1) + (po ? po[c] : (real)0);
    real v = left[ai * Cz + c] + lb[c] + right[aj * Cz + c] + rb[c];
    v += (bin >= 0 ? dg[bin * Cz + c] : (real)0) + db[c];
    v += pln;
    v += relW[r0 * Cz + c] + (r1 >= 0 ? relW[r1 * Cz + c] : (real)0) + (r2 >= 0 ? relW[r2 * Cz + c] : (real)0) + pb[c];
    out[c] = v;
  }
}

#ifndef GRAD_F64
// Fast float4 path for standard Cz == 128: preloads left [21,128], right [21,128], dg [15,128], bSum [128] and prevG [128]
// (29.5 KiB total) into shared memory so every pair reads only in.prevPair + relW in 128-bit float4 transactions
__global__ void embedPairLn128Fwd4K(EmbedInputs in, const float4* __restrict__ left, const float* __restrict__ leftB,
                                    const float4* __restrict__ right, const float* __restrict__ rightB,
                                    const float4* __restrict__ dg, const float* __restrict__ dgB,
                                    const float4* __restrict__ relW, const float* __restrict__ relB,
                                    const float* __restrict__ prevG, const float* __restrict__ prevB, float prevEps,
                                    float* __restrict__ meanOut, float* __restrict__ rstdOut,
                                    float4* __restrict__ pair, bool multimer) {
  __shared__ float4 sLeft[21 * 32], sRight[21 * 32], sDg[15 * 32], sBSum[32], sPrevG[32];
  for (int i = threadIdx.x; i < 21 * 32; i += blockDim.x) { sLeft[i] = left[i]; sRight[i] = right[i]; }
  for (int i = threadIdx.x; i < 15 * 32; i += blockDim.x) sDg[i] = dg[i];
  if (threadIdx.x < 32) {
    const int c = threadIdx.x * 4;
    sBSum[threadIdx.x] = make_float4(
        leftB[c + 0] + rightB[c + 0] + dgB[c + 0] + relB[c + 0] + (prevB ? prevB[c + 0] : 0.f),
        leftB[c + 1] + rightB[c + 1] + dgB[c + 1] + relB[c + 1] + (prevB ? prevB[c + 1] : 0.f),
        leftB[c + 2] + rightB[c + 2] + dgB[c + 2] + relB[c + 2] + (prevB ? prevB[c + 2] : 0.f),
        leftB[c + 3] + rightB[c + 3] + dgB[c + 3] + relB[c + 3] + (prevB ? prevB[c + 3] : 0.f));
    sPrevG[threadIdx.x] = prevG ? reinterpret_cast<const float4*>(prevG)[threadIdx.x] : make_float4(1.f, 1.f, 1.f, 1.f);
  }
  __syncthreads();

  const int L = in.L;
  const size_t pairs = (size_t)L * L;
  const size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (ij >= pairs) return;

  int ai = 0, aj = 0, bin = -1, r0 = 0, r1 = -1, r2 = -1;
  if (lane == 0) {
    const int i = (int)(ij / L), j = (int)(ij % L);
    pairRows(in, i, j, multimer, bin, r0, r1, r2);
    ai = clipAa(in.aatype[i]);
    aj = clipAa(in.aatype[j]);
  }
  ai = __shfl_sync(~0u, ai, 0);
  aj = __shfl_sync(~0u, aj, 0);
  bin = __shfl_sync(~0u, bin, 0);
  r0 = __shfl_sync(~0u, r0, 0);
  r1 = __shfl_sync(~0u, r1, 0);
  r2 = __shfl_sync(~0u, r2, 0);

  const float4 px = reinterpret_cast<const float4*>(in.prevPair)[ij * 32 + lane];
  float s = (px.x + px.y) + (px.z + px.w);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mu = s * (1.f / 128.f);
  const float dx0 = px.x - mu, dx1 = px.y - mu, dx2 = px.z - mu, dx3 = px.w - mu;
  float vv = (dx0 * dx0 + dx1 * dx1) + (dx2 * dx2 + dx3 * dx3);
  for (int o = 16; o > 0; o >>= 1) vv += __shfl_xor_sync(~0u, vv, o);
  const float rs = rsqrtf(vv * (1.f / 128.f) + prevEps);
  if (lane == 0) { meanOut[ij] = mu; rstdOut[ij] = rs; }

  const float4 lf = sLeft[ai * 32 + lane], rf = sRight[aj * 32 + lane];
  const float4 df = bin >= 0 ? sDg[bin * 32 + lane] : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 rw = relW[r0 * 32 + lane];
  if (r1 >= 0) { const float4 t = relW[r1 * 32 + lane]; rw.x += t.x; rw.y += t.y; rw.z += t.z; rw.w += t.w; }
  if (r2 >= 0) { const float4 t = relW[r2 * 32 + lane]; rw.x += t.x; rw.y += t.y; rw.z += t.z; rw.w += t.w; }
  const float4 bs = sBSum[lane], pg = sPrevG[lane];
  pair[ij * 32 + lane] = make_float4(
      lf.x + rf.x + df.x + rw.x + bs.x + dx0 * rs * pg.x,
      lf.y + rf.y + df.y + rw.y + bs.y + dx1 * rs * pg.y,
      lf.z + rf.z + df.z + rw.z + bs.z + dx2 * rs * pg.z,
      lf.w + rf.w + df.w + rw.w + bs.w + dx3 * rs * pg.w);
}
#endif

// Multi-CTA shared-memory slab reduction for pair embedder + prevPair LayerNorm parameter gradients
// (replaces single-CTA embedPairBwdK<<<1, 128>>> + 72 MiB dead-dx lnBackward(e.prevPair))
struct PairBwdOut {
  real *gLeft, *gLeftB, *gRight, *gRightB, *gDg, *gDgB, *gRel, *gRelB, *gPrevG, *gPrevB;
  unsigned long long *fLeft, *fLeftB, *fRight, *fRightB, *fDg, *fDgB, *fRel, *fRelB, *fPrevG, *fPrevB;
};
template <bool DET>
__global__ void embedPairBwdPartK(EmbedInputs in, const real* __restrict__ d, const real* __restrict__ prevMean,
                                  const real* __restrict__ prevRstd, PairBwdOut o, int Cz, bool multimer, int rel) {
  extern __shared__ __align__(8) unsigned char shRaw[];
  real* sh = reinterpret_cast<real*>(shRaw);
  unsigned long long* shF = reinterpret_cast<unsigned long long*>(shRaw);
  const int T = 57 + rel;   // [0..20]=left, [21..41]=right, [42..56]=dg, [57..56+rel]=relW
  for (int i = threadIdx.x; i < T * 32; i += blockDim.x) {
    if constexpr (DET) { shF[i] = 0ull; }
    else { sh[i] = 0; }
  }
  __syncthreads();

  const int L = in.L, lane = threadIdx.x & 31, warp = threadIdx.x / 32, warps = blockDim.x / 32;
  const int c = (int)blockIdx.y * 32 + lane;
  const bool validC = c < Cz;
  const size_t pairs = (size_t)L * L;
  const size_t perPart = (pairs + gridDim.x - 1) / gridDim.x;
  const size_t p0 = (size_t)blockIdx.x * perPart, p1 = p0 + perPart < pairs ? p0 + perPart : pairs;
  const bool needTables = (o.gLeft != nullptr) || (o.gRight != nullptr) || (o.gDg != nullptr) || (o.gRel != nullptr);
  const bool needPrevG = (o.gPrevG != nullptr);

  real sAll = 0, sPg = 0;
  for (size_t ij = p0 + warp; ij < p1; ij += warps) {
    int ai = 0, aj = 0, bin = -1, r0 = 0, r1 = -1, r2 = -1;
    if (needTables) {
      if (lane == 0) {
        const int i = (int)(ij / L), j = (int)(ij % L);
        pairRows(in, i, j, multimer, bin, r0, r1, r2);
        ai = clipAa(in.aatype[i]);
        aj = clipAa(in.aatype[j]);
      }
      ai = __shfl_sync(~0u, ai, 0);
      aj = __shfl_sync(~0u, aj, 0);
      bin = __shfl_sync(~0u, bin, 0);
      r0 = __shfl_sync(~0u, r0, 0);
      r1 = __shfl_sync(~0u, r1, 0);
      r2 = __shfl_sync(~0u, r2, 0);
    }
    if (!validC) continue;
    const real g = d[ij * Cz + c];
    if (g == 0) continue;
    sAll += g;
    if (needPrevG) sPg += g * (in.prevPair[ij * Cz + c] - prevMean[ij]) * prevRstd[ij];
    if constexpr (DET) {
      const unsigned long long gf = (unsigned long long)__double2ll_rn((double)g * FIXED_GRAD);
      if (o.gLeft) atomicAdd(&shF[ai * 32 + lane], gf);
      if (o.gRight) atomicAdd(&shF[(21 + aj) * 32 + lane], gf);
      if (o.gDg && bin >= 0) atomicAdd(&shF[(42 + bin) * 32 + lane], gf);
      if (o.gRel) {
        atomicAdd(&shF[(57 + r0) * 32 + lane], gf);
        if (r1 >= 0) atomicAdd(&shF[(57 + r1) * 32 + lane], gf);
        if (r2 >= 0) atomicAdd(&shF[(57 + r2) * 32 + lane], gf);
      }
    } else {
      if (o.gLeft) atomicAdd(&sh[ai * 32 + lane], g);
      if (o.gRight) atomicAdd(&sh[(21 + aj) * 32 + lane], g);
      if (o.gDg && bin >= 0) atomicAdd(&sh[(42 + bin) * 32 + lane], g);
      if (o.gRel) {
        atomicAdd(&sh[(57 + r0) * 32 + lane], g);
        if (r1 >= 0) atomicAdd(&sh[(57 + r1) * 32 + lane], g);
        if (r2 >= 0) atomicAdd(&sh[(57 + r2) * 32 + lane], g);
      }
    }
  }
  __syncthreads();

  if (validC) {
    for (int row = warp; row < T; row += warps) {
      const size_t idx = (size_t)(row < 21 ? row : row < 42 ? row - 21 : row < 57 ? row - 42 : row - 57) * Cz + c;
      if constexpr (DET) {
        const unsigned long long v = shF[row * 32 + lane];
        if (!v) continue;
        if (row < 21) { if (o.fLeft) atomicAdd(o.fLeft + idx, v); }
        else if (row < 42) { if (o.fRight) atomicAdd(o.fRight + idx, v); }
        else if (row < 57) { if (o.fDg) atomicAdd(o.fDg + idx, v); }
        else { if (o.fRel) atomicAdd(o.fRel + idx, v); }
      } else {
        const real v = sh[row * 32 + lane];
        if (v == 0) continue;
        if (row < 21) { if (o.gLeft) atomicAdd(o.gLeft + idx, v); }
        else if (row < 42) { if (o.gRight) atomicAdd(o.gRight + idx, v); }
        else if (row < 57) { if (o.gDg) atomicAdd(o.gDg + idx, v); }
        else { if (o.gRel) atomicAdd(o.gRel + idx, v); }
      }
    }
  }
  __syncthreads();

  // Reuse first 16 rows of shared memory to reduce per-warp sAll and sPg deterministically
  sh[warp * 32 + lane] = sAll;
  sh[(8 + warp) * 32 + lane] = sPg;
  __syncthreads();
  if (warp == 0 && validC) {
    real totAll = sh[lane], totPg = sh[8 * 32 + lane];
    for (int w = 1; w < warps; ++w) {
      totAll += sh[w * 32 + lane];
      totPg += sh[(8 + w) * 32 + lane];
    }
    if (o.gLeftB) addFx(o.gLeftB + c, o.fLeftB ? o.fLeftB + c : nullptr, totAll);
    if (o.gRightB) addFx(o.gRightB + c, o.fRightB ? o.fRightB + c : nullptr, totAll);
    if (o.gDgB) addFx(o.gDgB + c, o.fDgB ? o.fDgB + c : nullptr, totAll);
    if (o.gRelB) addFx(o.gRelB + c, o.fRelB ? o.fRelB + c : nullptr, totAll);
    if (o.gPrevB) addFx(o.gPrevB + c, o.fPrevB ? o.fPrevB + c : nullptr, totAll);
    if (o.gPrevG) addFx(o.gPrevG + c, o.fPrevG ? o.fPrevG + c : nullptr, totPg);
  }
}
// Channel-parallel fallback for oversized custom rel (> 96)
__global__ void embedPairBwdFallbackK(EmbedInputs in, const real* d, real* gLeft, real* gLeftB, real* gRight, real* gRightB,
                                      real* gDg, real* gDgB, real* gRel, real* gRelB, int Cz, bool multimer) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= Cz) return;
  const int L = in.L;
  real sAll = 0;
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j) {
      const real g = d[((size_t)i * L + j) * Cz + c];
      if (g == 0) continue;
      int bin, r0, r1, r2;
      pairRows(in, i, j, multimer, bin, r0, r1, r2);
      if (gLeft) gLeft[clipAa(in.aatype[i]) * Cz + c] += g;
      if (gRight) gRight[clipAa(in.aatype[j]) * Cz + c] += g;
      if (gDg && bin >= 0) gDg[bin * Cz + c] += g;
      if (gRel) {
        gRel[r0 * Cz + c] += g;
        if (r1 >= 0) gRel[r1 * Cz + c] += g;
        if (r2 >= 0) gRel[r2 * Cz + c] += g;
      }
      sAll += g;
    }
  if (gLeftB) gLeftB[c] += sAll;
  if (gRightB) gRightB[c] += sAll;
  if (gDgB) gDgB[c] += sAll;
  if (gRelB) gRelB[c] += sAll;
}

// msa += msaBias + oneD[aa_i] + b1d (+ LN(prev row) on row 0), fused in one pass
__global__ void msaAddBiasK(real* __restrict__ msa, const real* __restrict__ msaB, const int* __restrict__ aatype,
                            const real* __restrict__ w1d, const real* __restrict__ b1d,
                            const real* __restrict__ prevLn, size_t rows, int L, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const int c = (int)(t % C), i = (int)(t / C % L);
  const real m = msa[t] + (msaB ? msaB[c] : (real)0);
  real v = w1d[clipAa(aatype[i]) * C + c] + b1d[c];
  if (t < (size_t)L * C) v += prevLn[t];
  msa[t] = m + v;
}
#ifndef GRAD_F64
__global__ void msaAddBias4K(float4* __restrict__ msa, const float4* __restrict__ msaB, const int* __restrict__ aatype,
                             const float4* __restrict__ w1d, const float4* __restrict__ b1d,
                             const float4* __restrict__ prevLn, size_t rows, int L, int C4) {
  extern __shared__ float4 sb[];
  float4 *sMb = sb, *s1dB = sb + C4;
  for (int i = threadIdx.x; i < C4; i += blockDim.x) {
    sMb[i] = msaB ? msaB[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    s1dB[i] = b1d[i];
  }
  __syncthreads();
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= rows * C4) return;
  const int c4 = (int)(t4 % C4);
  const size_t row = t4 / C4;
  const int aa = clipAa(aatype[row % L]);
  float4 m = msa[t4];
  const float4 mb = sMb[c4], w = w1d[(size_t)aa * C4 + c4], b = s1dB[c4];
  m.x += mb.x; m.y += mb.y; m.z += mb.z; m.w += mb.w;
  float4 v = make_float4(w.x + b.x, w.y + b.y, w.z + b.z, w.w + b.w);
  if (row < (size_t)L) {
    const float4 p = prevLn[t4];
    v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
  }
  msa[t4] = make_float4(m.x + v.x, m.y + v.y, m.z + v.z, m.w + v.w);
}
#endif

// Multi-CTA coalesced shared-memory slab reduction for oneD (replaces single-CTA msaAddBwdK<<<1, 256>>>)
template <bool DET>
__global__ void msaAddBwdPartK(const int* __restrict__ aatype, const real* __restrict__ d, real* __restrict__ gW,
                               real* __restrict__ gB, unsigned long long* __restrict__ fW,
                               unsigned long long* __restrict__ fB, size_t rows, int L, int C) {
  __shared__ __align__(8) unsigned char shRaw[21 * 32 * 8];
  __shared__ unsigned char aaS[2048];
  real* sh = reinterpret_cast<real*>(shRaw);
  unsigned long long* shF = reinterpret_cast<unsigned long long*>(shRaw);
  for (int i = threadIdx.x; i < 21 * 32; i += blockDim.x) {
    if constexpr (DET) { shF[i] = 0ull; }
    else { sh[i] = 0; }
  }
  const bool cacheAa = (L <= 2048);
  if (cacheAa) {
    for (int i = threadIdx.x; i < L; i += blockDim.x) aaS[i] = (unsigned char)clipAa(aatype[i]);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, warps = blockDim.x / 32;
  const int c = (int)blockIdx.y * 32 + lane;
  const bool validC = c < C;
  const size_t perPart = (rows + gridDim.x - 1) / gridDim.x;
  const size_t r0 = (size_t)blockIdx.x * perPart, r1 = r0 + perPart < rows ? r0 + perPart : rows;

  real sB = 0;
  for (size_t r = r0 + warp; r < r1; r += warps) {
    if (!validC) continue;
    const real v = d[r * C + c];
    if (v == 0) continue;
    sB += v;
    if (gW) {
      const int i = (int)(r % (size_t)L);
      const int aa = cacheAa ? (int)aaS[i] : clipAa(aatype[i]);
      if constexpr (DET) {
        atomicAdd(&shF[aa * 32 + lane], (unsigned long long)__double2ll_rn((double)v * FIXED_GRAD));
      } else {
        atomicAdd(&sh[aa * 32 + lane], v);
      }
    }
  }
  __syncthreads();

  if (validC && gW) {
    for (int aa = warp; aa < 21; aa += warps) {
      if constexpr (DET) {
        const unsigned long long v = shF[aa * 32 + lane];
        if (v) atomicAdd(fW + (size_t)aa * C + c, v);
      } else {
        const real v = sh[aa * 32 + lane];
        if (v != 0) atomicAdd(gW + (size_t)aa * C + c, v);
      }
    }
  }
  __syncthreads();

  sh[warp * 32 + lane] = sB;
  __syncthreads();
  if (warp == 0 && validC && gB) {
    real tot = sh[lane];
    for (int w = 1; w < warps; ++w) tot += sh[w * 32 + lane];
    addFx(gB + c, fB ? fB + c : nullptr, tot);
  }
}

// Fused extra_msa_activations forward/backward without materializing [E*L, 25] s.extraFeat (-196 MiB at E=5120, L=384)
__global__ void extraEmbedFwdGenK(const int* __restrict__ codes, const real* __restrict__ hasDel,
                                  const real* __restrict__ delVal, const real* __restrict__ w,
                                  const real* __restrict__ b, real* __restrict__ out, size_t rows, int Ce, bool useSmem) {
  extern __shared__ real sm[];
  if (useSmem) {
    for (int i = threadIdx.x; i < 25 * Ce; i += blockDim.x) sm[i] = w[i];
    for (int i = threadIdx.x; i < Ce; i += blockDim.x) sm[25 * Ce + i] = b[i];
    __syncthreads();
  }
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Ce) return;
  const size_t r = t / Ce;
  const int c = (int)(t % Ce), code = codes[r];
  const real *W = useSmem ? sm : w, *B = useSmem ? sm + 25 * Ce : b;
  real v = (code >= 0 && code < 23) ? W[code * Ce + c] : (real)0;
  v += hasDel[r] * W[23 * Ce + c] + delVal[r] * W[24 * Ce + c];
  out[t] = v + B[c];
}
#ifndef GRAD_F64
__global__ void extraEmbedFwd64K(const int* __restrict__ codes, const float* __restrict__ hasDel,
                                 const float* __restrict__ delVal, const float4* __restrict__ w,
                                 const float4* __restrict__ b, float4* __restrict__ out, size_t rows) {
  __shared__ float4 sw[25][16], sb[16];
  for (int i = threadIdx.x; i < 25 * 16; i += blockDim.x) sw[i >> 4][i & 15] = w[i];
  if (threadIdx.x < 16) sb[threadIdx.x] = b[threadIdx.x];
  __syncthreads();
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= rows * 16) return;
  const size_t r = t4 >> 4;
  const int c4 = (int)(t4 & 15), code = codes[r];
  const float hd = hasDel[r], dv = delVal[r];
  float4 v = (code >= 0 && code < 23) ? sw[code][c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 w23 = sw[23][c4], w24 = sw[24][c4], bv = sb[c4];
  v.x += hd * w23.x + dv * w24.x + bv.x;
  v.y += hd * w23.y + dv * w24.y + bv.y;
  v.z += hd * w23.z + dv * w24.z + bv.z;
  v.w += hd * w23.w + dv * w24.w + bv.w;
  out[t4] = v;
}
template <bool DET>
__global__ void extraEmbedBwd64K(const int* __restrict__ codes, const float* __restrict__ hasDel,
                                 const float* __restrict__ delVal, const float4* __restrict__ dextra,
                                 float* __restrict__ gW, float* __restrict__ gB,
                                 unsigned long long* __restrict__ fW, unsigned long long* __restrict__ fB, size_t rows) {
  __shared__ __align__(8) unsigned char shRaw[23 * 64 * 8];
  float* sh = reinterpret_cast<float*>(shRaw);
  unsigned long long* shF = reinterpret_cast<unsigned long long*>(shRaw);
  for (int i = threadIdx.x; i < 23 * 64; i += blockDim.x) {
    if constexpr (DET) { shF[i] = 0ull; }
    else { sh[i] = 0.f; }
  }
  __syncthreads();

  const int tx = threadIdx.x & 15, gy = threadIdx.x >> 4;   // 16 row workers x 16 float4s
  const int c0 = tx * 4;
  const size_t perPart = (rows + gridDim.x - 1) / gridDim.x;
  const size_t r0 = (size_t)blockIdx.x * perPart, r1 = r0 + perPart < rows ? r0 + perPart : rows;

  float4 s23 = make_float4(0.f, 0.f, 0.f, 0.f), s24 = make_float4(0.f, 0.f, 0.f, 0.f), sb = make_float4(0.f, 0.f, 0.f, 0.f);
  for (size_t r = r0 + gy; r < r1; r += 16) {
    const float4 g = dextra[r * 16 + tx];
    sb.x += g.x; sb.y += g.y; sb.z += g.z; sb.w += g.w;
    if (gW) {
      const int code = codes[r];
      const float hd = hasDel[r], dv = delVal[r];
      s23.x += hd * g.x; s23.y += hd * g.y; s23.z += hd * g.z; s23.w += hd * g.w;
      s24.x += dv * g.x; s24.y += dv * g.y; s24.z += dv * g.z; s24.w += dv * g.w;
      if (code >= 0 && code < 23) {
        if constexpr (DET) {
          atomicAdd(&shF[code * 64 + c0 + 0], (unsigned long long)__double2ll_rn((double)g.x * FIXED_GRAD));
          atomicAdd(&shF[code * 64 + c0 + 1], (unsigned long long)__double2ll_rn((double)g.y * FIXED_GRAD));
          atomicAdd(&shF[code * 64 + c0 + 2], (unsigned long long)__double2ll_rn((double)g.z * FIXED_GRAD));
          atomicAdd(&shF[code * 64 + c0 + 3], (unsigned long long)__double2ll_rn((double)g.w * FIXED_GRAD));
        } else {
          atomicAdd(&sh[code * 64 + c0 + 0], g.x);
          atomicAdd(&sh[code * 64 + c0 + 1], g.y);
          atomicAdd(&sh[code * 64 + c0 + 2], g.z);
          atomicAdd(&sh[code * 64 + c0 + 3], g.w);
        }
      }
    }
  }
  __syncthreads();

  if (gW) {
    for (int i = threadIdx.x; i < 23 * 64; i += blockDim.x) {
      if constexpr (DET) {
        const unsigned long long v = shF[i];
        if (v) atomicAdd(fW + i, v);
      } else {
        const float v = sh[i];
        if (v != 0.f) atomicAdd(gW + i, v);
      }
    }
  }
  __syncthreads();

  // Reduce 16 row workers' s23, s24, sb deterministically using 3 * 16 * 64 floats (12 KiB) inside shRaw (11.5 KiB -> 3 sections)
  float4* red = reinterpret_cast<float4*>(shRaw);   // 23 * 64 * 8 = 11,776 B >= 16 * 16 * 16 = 4,096 B per pass
  if (gW) {
    red[gy * 16 + tx] = s23;
    __syncthreads();
    if (gy == 0) {
      float4 tot = red[tx];
      for (int y = 1; y < 16; ++y) { const float4 t = red[y * 16 + tx]; tot.x += t.x; tot.y += t.y; tot.z += t.z; tot.w += t.w; }
      addFx(gW + 23 * 64 + c0 + 0, fW ? fW + 23 * 64 + c0 + 0 : nullptr, tot.x);
      addFx(gW + 23 * 64 + c0 + 1, fW ? fW + 23 * 64 + c0 + 1 : nullptr, tot.y);
      addFx(gW + 23 * 64 + c0 + 2, fW ? fW + 23 * 64 + c0 + 2 : nullptr, tot.z);
      addFx(gW + 23 * 64 + c0 + 3, fW ? fW + 23 * 64 + c0 + 3 : nullptr, tot.w);
    }
    __syncthreads();
    red[gy * 16 + tx] = s24;
    __syncthreads();
    if (gy == 0) {
      float4 tot = red[tx];
      for (int y = 1; y < 16; ++y) { const float4 t = red[y * 16 + tx]; tot.x += t.x; tot.y += t.y; tot.z += t.z; tot.w += t.w; }
      addFx(gW + 24 * 64 + c0 + 0, fW ? fW + 24 * 64 + c0 + 0 : nullptr, tot.x);
      addFx(gW + 24 * 64 + c0 + 1, fW ? fW + 24 * 64 + c0 + 1 : nullptr, tot.y);
      addFx(gW + 24 * 64 + c0 + 2, fW ? fW + 24 * 64 + c0 + 2 : nullptr, tot.z);
      addFx(gW + 24 * 64 + c0 + 3, fW ? fW + 24 * 64 + c0 + 3 : nullptr, tot.w);
    }
    __syncthreads();
  }
  if (gB) {
    red[gy * 16 + tx] = sb;
    __syncthreads();
    if (gy == 0) {
      float4 tot = red[tx];
      for (int y = 1; y < 16; ++y) { const float4 t = red[y * 16 + tx]; tot.x += t.x; tot.y += t.y; tot.z += t.z; tot.w += t.w; }
      addFx(gB + c0 + 0, fB ? fB + c0 + 0 : nullptr, tot.x);
      addFx(gB + c0 + 1, fB ? fB + c0 + 1 : nullptr, tot.y);
      addFx(gB + c0 + 2, fB ? fB + c0 + 2 : nullptr, tot.z);
      addFx(gB + c0 + 3, fB ? fB + c0 + 3 : nullptr, tot.w);
    }
  }
}
#endif

template <bool DET>
__global__ void extraEmbedBwdGenK(const int* __restrict__ codes, const real* __restrict__ hasDel,
                                  const real* __restrict__ delVal, const real* __restrict__ dextra,
                                  real* __restrict__ gW, real* __restrict__ gB,
                                  unsigned long long* __restrict__ fW, unsigned long long* __restrict__ fB,
                                  size_t rows, int Ce) {
  __shared__ __align__(8) unsigned char shRaw[24 * 32 * 8];
  real* sh = reinterpret_cast<real*>(shRaw);
  unsigned long long* shF = reinterpret_cast<unsigned long long*>(shRaw);
  for (int i = threadIdx.x; i < 23 * 32; i += blockDim.x) {
    if constexpr (DET) { shF[i] = 0ull; }
    else { sh[i] = 0; }
  }
  __syncthreads();

  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, warps = blockDim.x / 32;
  const int c = (int)blockIdx.y * 32 + lane;
  const bool validC = c < Ce;
  const size_t perPart = (rows + gridDim.x - 1) / gridDim.x;
  const size_t r0 = (size_t)blockIdx.x * perPart, r1 = r0 + perPart < rows ? r0 + perPart : rows;

  real s23 = 0, s24 = 0, sb = 0;
  for (size_t r = r0 + warp; r < r1; r += warps) {
    if (!validC) continue;
    const real g = dextra[r * Ce + c];
    sb += g;
    if (gW) {
      const int code = codes[r];
      s23 += hasDel[r] * g;
      s24 += delVal[r] * g;
      if (code >= 0 && code < 23) {
        if constexpr (DET) {
          atomicAdd(&shF[code * 32 + lane], (unsigned long long)__double2ll_rn((double)g * FIXED_GRAD));
        } else {
          atomicAdd(&sh[code * 32 + lane], g);
        }
      }
    }
  }
  __syncthreads();

  if (validC && gW) {
    for (int k = warp; k < 23; k += warps) {
      if constexpr (DET) {
        const unsigned long long v = shF[k * 32 + lane];
        if (v) atomicAdd(fW + (size_t)k * Ce + c, v);
      } else {
        const real v = sh[k * 32 + lane];
        if (v != 0) atomicAdd(gW + (size_t)k * Ce + c, v);
      }
    }
  }
  __syncthreads();

  sh[warp * 32 + lane] = s23;
  sh[(8 + warp) * 32 + lane] = s24;
  sh[(16 + warp) * 32 + lane] = sb;
  __syncthreads();
  if (warp == 0 && validC) {
    real t23 = sh[lane], t24 = sh[8 * 32 + lane], tb = sh[16 * 32 + lane];
    for (int w = 1; w < warps; ++w) {
      t23 += sh[w * 32 + lane];
      t24 += sh[(8 + w) * 32 + lane];
      tb += sh[(16 + w) * 32 + lane];
    }
    if (gW) {
      addFx(gW + (size_t)23 * Ce + c, fW ? fW + (size_t)23 * Ce + c : nullptr, t23);
      addFx(gW + (size_t)24 * Ce + c, fW ? fW + (size_t)24 * Ce + c : nullptr, t24);
    }
    if (gB) addFx(gB + c, fB ? fB + c : nullptr, tb);
  }
}

struct EmbedSave {
  real *prevRowLn = nullptr, *prevPairLn = nullptr, *extraFeat = nullptr;
  LnSave lr{}, lp{};
  bool bf = false;
};
inline EmbedSave embedForward(Embedder& e, const EmbedInputs& in, real* msa, real* pair, real* extra) {
  EmbedSave s{};
  const int L = in.L;
  const size_t rows = (size_t)in.N * L, pairs = (size_t)L * L;
  s.lr = {in.prevRow, ARENA.get(L), ARENA.get(L)};
  s.lp = {in.prevPair, ARENA.get(pairs), ARENA.get(pairs)};
#ifndef GRAD_F64
  s.bf = BF16;
#endif
  if (rows > 0) {
    Scratch sc;
#ifndef GRAD_F64
    if (s.bf) {
      af2IoLinFwdBf(e.msa, in.msaFeat, nullptr, msa, rows, 0.f, false);
    } else
#endif
    {
      if (e.msa.trans) mmBT(in.msaFeat, e.msa.w.w, msa, (int)rows, e.C, e.F, 0);
      else mm(in.msaFeat, e.msa.w.w, msa, (int)rows, e.F, e.C, 0);
    }
    real* prevRowLn = ARENA.get((size_t)L * e.C);
    lnFwdK<<<blocks(L, 8), 256, 0, STREAM>>>(in.prevRow, e.prevRow.g.w, e.prevRow.b.w, prevRowLn, s.lr.mean, s.lr.rstd,
                                             L, e.C, e.prevRow.eps);
    const real* msaB = e.msa.hasBias ? e.msa.b.w : nullptr;
#ifndef GRAD_F64
    if (e.C % 4 == 0 && e.C <= 1024 &&
        !(((uintptr_t)msa | (uintptr_t)e.oneD.w.w | (uintptr_t)e.oneD.b.w | (uintptr_t)prevRowLn | (uintptr_t)msaB) & 15)) {
      const int C4 = e.C / 4;
      msaAddBias4K<<<blocks(rows * C4), 256, 2 * (size_t)e.C * sizeof(float), STREAM>>>(
          reinterpret_cast<float4*>(msa), reinterpret_cast<const float4*>(msaB), in.aatype,
          reinterpret_cast<const float4*>(e.oneD.w.w), reinterpret_cast<const float4*>(e.oneD.b.w),
          reinterpret_cast<const float4*>(prevRowLn), rows, L, C4);
    } else
#endif
    {
      msaAddBiasK<<<blocks(rows * e.C), 256, 0, STREAM>>>(msa, msaB, in.aatype, e.oneD.w.w, e.oneD.b.w, prevRowLn,
                                                          rows, L, e.C);
    }
  }
  if (pairs > 0) {
#ifndef GRAD_F64
    if (e.Cz == 128 &&
        !(((uintptr_t)in.prevPair | (uintptr_t)pair | (uintptr_t)e.left.w | (uintptr_t)e.right.w |
           (uintptr_t)e.dg.w | (uintptr_t)e.relW.w | (uintptr_t)e.prevPair.g.w) & 15)) {
      embedPairLn128Fwd4K<<<blocks(pairs, 8), 256, 0, STREAM>>>(
          in, reinterpret_cast<const float4*>(e.left.w), e.leftB.w,
          reinterpret_cast<const float4*>(e.right.w), e.rightB.w,
          reinterpret_cast<const float4*>(e.dg.w), e.dgB.w,
          reinterpret_cast<const float4*>(e.relW.w), e.relB.w,
          e.prevPair.g.w, e.prevPair.b.w, e.prevPair.eps, s.lp.mean, s.lp.rstd,
          reinterpret_cast<float4*>(pair), e.multimer);
    } else
#endif
    {
      const bool useSmem = (6 * (size_t)e.Cz * sizeof(real) <= 47 * 1024);
      const size_t sh = useSmem ? 6 * (size_t)e.Cz * sizeof(real) : 0;
      embedPairLnFwdK<<<blocks(pairs, 8), 256, sh, STREAM>>>(
          in, e.left.w, e.leftB.w, e.right.w, e.rightB.w, e.dg.w, e.dgB.w, e.relW.w, e.relB.w,
          e.prevPair.g.w, e.prevPair.b.w, e.prevPair.eps, s.lp.mean, s.lp.rstd, pair, e.Cz, e.multimer, useSmem);
    }
  }
  if (extra && in.E > 0 && L > 0) {
    const size_t er = (size_t)in.E * L;
#ifndef GRAD_F64
    if (e.Ce == 64 && !(((uintptr_t)extra | (uintptr_t)e.extra.w.w | (uintptr_t)e.extra.b.w) & 15)) {
      extraEmbedFwd64K<<<blocks(er * 16), 256, 0, STREAM>>>(
          in.extraMsa, in.hasDel, in.delVal, reinterpret_cast<const float4*>(e.extra.w.w),
          reinterpret_cast<const float4*>(e.extra.b.w), reinterpret_cast<float4*>(extra), er);
    } else
#endif
    {
      const size_t shNeed = 26 * (size_t)e.Ce * sizeof(real);
      const bool useSmem = (shNeed <= 47 * 1024);
      extraEmbedFwdGenK<<<blocks(er * e.Ce), 256, useSmem ? shNeed : 0, STREAM>>>(
          in.extraMsa, in.hasDel, in.delVal, e.extra.w.w, e.extra.b.w, extra, er, e.Ce, useSmem);
    }
  }
  return s;
}
// dmsa, dpair, dextra (any null) -> every parameter (the inputs are data or stop_gradient)
inline void embedBackward(Embedder& e, const EmbedInputs& in, const EmbedSave& s, const real* dmsa, const real* dpair,
                          const real* dextra) {
  Scratch scratch;
  const int L = in.L;
  const size_t rows = (size_t)in.N * L, pairs = (size_t)L * L;
  if (dmsa && rows > 0) {
#ifndef GRAD_F64
    if (s.bf) af2IoLinBwdBf(e.msa, in.msaFeat, nullptr, dmsa, nullptr, (real*)nullptr, rows);
    else
#endif
      e.msa.backward(in.msaFeat, dmsa, nullptr, rows);
    if (e.oneD.w.g || e.oneD.b.g) {
      const unsigned nParts = (unsigned)std::min<size_t>(256, std::max<size_t>(1, (rows + 31) / 32));
      const dim3 gr(nParts, (unsigned)((e.C + 31) / 32));
      const FixedSum fW(e.oneD.w.g, (size_t)21 * e.C), fB(e.oneD.b.g, e.C);
      if (DETERMINISTIC) {
        msaAddBwdPartK<true><<<gr, 256, 0, STREAM>>>(in.aatype, dmsa, e.oneD.w.g, e.oneD.b.g, fW.fx(), fB.fx(), rows, L, e.C);
      } else {
        msaAddBwdPartK<false><<<gr, 256, 0, STREAM>>>(in.aatype, dmsa, e.oneD.w.g, e.oneD.b.g, nullptr, nullptr, rows, L, e.C);
      }
      fW.finish(); fB.finish();
    }
    af2LnParamOnlyBwd(e.prevRow, s.lr, dmsa, L);
  }
  if (dpair && pairs > 0) {
    const bool anyPair = e.left.g || e.leftB.g || e.right.g || e.rightB.g || e.dg.g || e.dgB.g ||
                         e.relW.g || e.relB.g || e.prevPair.g.g || e.prevPair.b.g;
    if (anyPair) {
      const size_t elemSz = DETERMINISTIC ? sizeof(unsigned long long) : sizeof(real);
      const size_t sh = (size_t)(57 + e.rel) * 32 * elemSz;
      if (sh <= 64 * 1024) {
        const unsigned nParts = (unsigned)std::min<size_t>(128, std::max<size_t>(1, (pairs + 63) / 64));
        const dim3 gr(nParts, (unsigned)((e.Cz + 31) / 32));
        const FixedSum fL(e.left.g, (size_t)21 * e.Cz), fLB(e.leftB.g, e.Cz);
        const FixedSum fR(e.right.g, (size_t)21 * e.Cz), fRB(e.rightB.g, e.Cz);
        const FixedSum fD(e.dg.g, (size_t)15 * e.Cz), fDB(e.dgB.g, e.Cz);
        const FixedSum fW(e.relW.g, (size_t)e.rel * e.Cz), fWB(e.relB.g, e.Cz);
        const FixedSum fPG(e.prevPair.g.g, e.Cz), fPB(e.prevPair.b.g, e.Cz);
        PairBwdOut o{e.left.g, e.leftB.g, e.right.g, e.rightB.g, e.dg.g, e.dgB.g, e.relW.g, e.relB.g,
                     e.prevPair.g.g, e.prevPair.b.g,
                     fL.fx(), fLB.fx(), fR.fx(), fRB.fx(), fD.fx(), fDB.fx(), fW.fx(), fWB.fx(), fPG.fx(), fPB.fx()};
        if (DETERMINISTIC) {
          if (sh > 47 * 1024)
            GK(cudaFuncSetAttribute(embedPairBwdPartK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh));
          embedPairBwdPartK<true><<<gr, 256, sh, STREAM>>>(in, dpair, s.lp.mean, s.lp.rstd, o, e.Cz, e.multimer, e.rel);
        } else {
          if (sh > 47 * 1024)
            GK(cudaFuncSetAttribute(embedPairBwdPartK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh));
          embedPairBwdPartK<false><<<gr, 256, sh, STREAM>>>(in, dpair, s.lp.mean, s.lp.rstd, o, e.Cz, e.multimer, e.rel);
        }
        fL.finish(); fLB.finish(); fR.finish(); fRB.finish();
        fD.finish(); fDB.finish(); fW.finish(); fWB.finish();
        fPG.finish(); fPB.finish();
      } else {
        embedPairBwdFallbackK<<<blocks(e.Cz, 32), 32, 0, STREAM>>>(
            in, dpair, e.left.g, e.leftB.g, e.right.g, e.rightB.g, e.dg.g, e.dgB.g, e.relW.g, e.relB.g, e.Cz, e.multimer);
        af2LnParamOnlyBwd(e.prevPair, s.lp, dpair, pairs);
      }
    }
  }
  if (dextra && in.E > 0 && L > 0 && (e.extra.w.g || e.extra.b.g)) {
    const size_t er = (size_t)in.E * L;
    const FixedSum fW(e.extra.w.g, (size_t)25 * e.Ce), fB(e.extra.b.g, e.Ce);
#ifndef GRAD_F64
    if (e.Ce == 64 && !((uintptr_t)dextra & 15)) {
      const unsigned nParts = (unsigned)std::min<size_t>(256, std::max<size_t>(1, (er + 63) / 64));
      if (DETERMINISTIC) {
        extraEmbedBwd64K<true><<<nParts, 256, 0, STREAM>>>(
            in.extraMsa, in.hasDel, in.delVal, reinterpret_cast<const float4*>(dextra), e.extra.w.g, e.extra.b.g,
            fW.fx(), fB.fx(), er);
      } else {
        extraEmbedBwd64K<false><<<nParts, 256, 0, STREAM>>>(
            in.extraMsa, in.hasDel, in.delVal, reinterpret_cast<const float4*>(dextra), e.extra.w.g, e.extra.b.g,
            nullptr, nullptr, er);
      }
      fW.finish(); fB.finish();
    } else
#endif
    {
      const unsigned nParts = (unsigned)std::min<size_t>(256, std::max<size_t>(1, (er + 31) / 32));
      const dim3 gr(nParts, (unsigned)((e.Ce + 31) / 32));
      if (DETERMINISTIC) {
        extraEmbedBwdGenK<true><<<gr, 256, 0, STREAM>>>(in.extraMsa, in.hasDel, in.delVal, dextra, e.extra.w.g,
                                                        e.extra.b.g, fW.fx(), fB.fx(), er, e.Ce);
      } else {
        extraEmbedBwdGenK<false><<<gr, 256, 0, STREAM>>>(in.extraMsa, in.hasDel, in.delVal, dextra, e.extra.w.g,
                                                         e.extra.b.g, nullptr, nullptr, er, e.Ce);
      }
      fW.finish(); fB.finish();
    }
  }
}

// ---------------------------------------------------------------- the heads
struct Heads {
  int Cm = 256, Cz = 128, Cs = 384, msaClasses = 22, dgBins = 64, paeBins = 64, plddtBins = 50, plddtHidden = 128;
  Linear single, plddt0, plddt1, plddtOut, pae, dgHalf, maskedMsa, resolved;
  LayerNorm plddtLn;
  bool hasPae = true;
};
inline void forEachParam(Heads& h, const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto lin = [&](const std::string& n, Linear& l, int K, int N) {
    l.K = K; l.N = N; l.hasBias = true; f(n + "/weights", l.w, (size_t)K * N); f(n + "/bias", l.b, N);
  };
  lin("evoformer/single_activations", h.single, h.Cm, h.Cs);
  h.plddtLn.C = h.Cs; f("predicted_lddt_head/input_layer_norm/scale", h.plddtLn.g, h.Cs);
  f("predicted_lddt_head/input_layer_norm/offset", h.plddtLn.b, h.Cs);
  lin("predicted_lddt_head/act_0", h.plddt0, h.Cs, h.plddtHidden);
  lin("predicted_lddt_head/act_1", h.plddt1, h.plddtHidden, h.plddtHidden);
  lin("predicted_lddt_head/logits", h.plddtOut, h.plddtHidden, h.plddtBins);
  if (h.hasPae) lin("predicted_aligned_error_head/logits", h.pae, h.Cz, h.paeBins);
  lin("distogram_head/half_logits", h.dgHalf, h.Cz, h.dgBins);
  lin("masked_msa_head/logits", h.maskedMsa, h.Cm, h.msaClasses);
  lin("experimentally_resolved_head/logits", h.resolved, h.Cs, 37);
}

// Upper-triangle symmetrisation (reads each entry once: -50% read traffic) with optional fused half_logits bias
__global__ void symUpperBiasK(const real* __restrict__ h, const real* __restrict__ b, real* __restrict__ out, int L, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L * C) return;
  const int c = (int)(t % C);
  const size_t ij = t / C;
  const int i = (int)(ij / L), j = (int)(ij % L);
  if (i > j) return;
  const real bc = b ? b[c] : (real)0;
  const real a = h[t] + bc;
  const real v = (i == j) ? (a + a) : (a + (h[((size_t)j * L + i) * C + c] + bc));
  out[t] = v;
  if (i != j) out[((size_t)j * L + i) * C + c] = v;
}
#ifndef GRAD_F64
__global__ void symUpperBias4K(const float4* __restrict__ h, const float4* __restrict__ b, float4* __restrict__ out,
                               int L, int C4) {
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= (size_t)L * L * C4) return;
  const int c4 = (int)(t4 % C4);
  const size_t ij = t4 / C4;
  const int i = (int)(ij / L), j = (int)(ij % L);
  if (i > j) return;
  const float4 bc = b ? b[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 a = h[t4], q = (i == j) ? a : h[((size_t)j * L + i) * C4 + c4];
  const float4 v = make_float4((a.x + bc.x) + (q.x + bc.x), (a.y + bc.y) + (q.y + bc.y),
                               (a.z + bc.z) + (q.z + bc.z), (a.w + bc.w) + (q.w + bc.w));
  out[t4] = v;
  if (i != j) out[((size_t)j * L + i) * C4 + c4] = v;
}
__global__ void symUpperToBfK(const float* __restrict__ d, bf* __restrict__ out, int L, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L * C) return;
  const int c = (int)(t % C);
  const size_t ij = t / C;
  const int i = (int)(ij / L), j = (int)(ij % L);
  if (i > j) return;
  const float a = d[t];
  const bf v = __float2bfloat16(i == j ? (a + a) : (a + d[((size_t)j * L + i) * C + c]));
  out[t] = v;
  if (i != j) out[((size_t)j * L + i) * C + c] = v;
}
// Fused PAE narrow + Distogram symmetrisation into packed [pairs, paeBins + dgBins] bf16 buffer
__global__ void packPaeSymDgBfK(const float* __restrict__ dPae, const float* __restrict__ dDg, bf* __restrict__ out,
                                int L, int P, int D) {
  const int tot = P + D;
  const size_t pairs = (size_t)L * L;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * tot) return;
  const int c = (int)(t % tot);
  const size_t ij = t / tot;
  if (c < P) {
    out[t] = __float2bfloat16(dPae[ij * P + c]);
    return;
  }
  const int i = (int)(ij / L), j = (int)(ij % L), dc = c - P;
  if (i > j) return;
  const float a = dDg[ij * D + dc];
  const bf v = __float2bfloat16(i == j ? (a + a) : (a + dDg[((size_t)j * L + i) * D + dc]));
  out[t] = v;
  if (i != j) out[((size_t)j * L + i) * tot + c] = v;
}
#endif

inline void af2SymBias(const real* h, const real* b, real* out, int L, int C) {
  const size_t n = (size_t)L * L * C;
  if (!n) return;
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)h | (uintptr_t)out | (uintptr_t)b) & 15)) {
    symUpperBias4K<<<blocks(n / 4), 256, 0, STREAM>>>(
        reinterpret_cast<const float4*>(h), reinterpret_cast<const float4*>(b), reinterpret_cast<float4*>(out), L, C / 4);
    return;
  }
#endif
  symUpperBiasK<<<blocks(n), 256, 0, STREAM>>>(h, b, out, L, C);
}

struct HeadSave {
  real *singleOut = nullptr, *lnA = nullptr, *h0 = nullptr, *r0 = nullptr, *h1 = nullptr, *r1 = nullptr, *dgh = nullptr;
  LnSave ln{};
  void *lnABf = nullptr, *r0Bf = nullptr, *r1Bf = nullptr, *singleBf = nullptr;
  bool bf = false;
};
struct HeadOut { real *single, *plddt, *pae, *distogram, *maskedMsa, *resolved; };
// msa [N, L, Cm] (the evoformer's), pair [L, L, Cz], act [L, Cs] (the structure module's last) -> every head; the
// single is the structure module's input (and the resolved head's)
inline HeadSave headsForward(Heads& h, const real* msa, const real* pair, const real* act, int L, int N, HeadOut& o) {
  HeadSave s{};
  const size_t pairs = (size_t)L * L;
  o.single = ARENA.get((size_t)L * h.Cs);
  o.plddt = ARENA.get((size_t)L * h.plddtBins);
  o.pae = h.hasPae ? ARENA.get(pairs * h.paeBins) : nullptr;
  o.distogram = ARENA.get(pairs * h.dgBins);
  o.maskedMsa = ARENA.get((size_t)N * L * h.msaClasses);
  o.resolved = ARENA.get((size_t)L * 37);
  s.singleOut = o.single;

#ifndef GRAD_F64
  if (BF16 && L > 0 && N > 0) {
    s.bf = true;
    bf *lnABf = bfGet((size_t)L * h.Cs), *r0Bf = bfGet((size_t)L * h.plddtHidden);
    bf *r1Bf = bfGet((size_t)L * h.plddtHidden), *singleBf = bfGet((size_t)L * h.Cs);
    s.lnABf = lnABf; s.r0Bf = r0Bf; s.r1Bf = r1Bf; s.singleBf = singleBf;
    s.ln = {nullptr, ARENA.get(L), ARENA.get(L), bfGet((size_t)L * h.Cs)};

    Scratch sc;
    if (h.Cm % 8 == 0) {
      bf* msaBf = af2IoToBf(msa, (size_t)N * L * h.Cm);
      af2IoLinFwdBf(h.single, nullptr, msaBf, o.single, L);
      af2IoLinFwdBf(h.maskedMsa, nullptr, msaBf, o.maskedMsa, (size_t)N * L);
    } else {
      af2IoLinFwdBf(h.single, msa, nullptr, o.single, L);
      af2IoLinFwdBf(h.maskedMsa, msa, nullptr, o.maskedMsa, (size_t)N * L);
    }
    af2IoToBf(o.single, singleBf, (size_t)L * h.Cs);
    af2IoLinFwdBf(h.resolved, nullptr, singleBf, o.resolved, L);

    lnFwdK<bf, bf><<<blocks(L, 8), 256, 0, STREAM>>>(
        act, h.plddtLn.g.w, h.plddtLn.b.w, lnABf, s.ln.mean, s.ln.rstd, L, h.Cs, h.plddtLn.eps,
        static_cast<bf*>(const_cast<void*>(s.ln.xb)));
    if (h.Cs % 8 == 0 && h.plddtHidden % 8 == 0) {
      linearFwdBf(h.plddt0, lnABf, r0Bf, L, 0.f, true);
      linearFwdBf(h.plddt1, r0Bf, r1Bf, L, 0.f, true);
    } else {
      float *h0F = ARENA.get((size_t)L * h.plddtHidden), *h1F = ARENA.get((size_t)L * h.plddtHidden);
      af2IoLinFwdBf(h.plddt0, nullptr, lnABf, h0F, L);
      af2IoReluToBfK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(h0F, r0Bf, (size_t)L * h.plddtHidden);
      af2IoLinFwdBf(h.plddt1, nullptr, r0Bf, h1F, L);
      af2IoReluToBfK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(h1F, r1Bf, (size_t)L * h.plddtHidden);
    }
    af2IoLinFwdBf(h.plddtOut, nullptr, r1Bf, o.plddt, L);

    const bf* pairBf = (h.Cz % 8 == 0) ? af2IoToBf(pair, pairs * h.Cz) : nullptr;
    if (h.hasPae) af2IoLinFwdBf(h.pae, pairBf ? nullptr : pair, pairBf, o.pae, pairs);
    float* dghRaw = ARENA.get(pairs * h.dgBins);
    af2IoLinFwdBf(h.dgHalf, pairBf ? nullptr : pair, pairBf, dghRaw, pairs, 0.f, false);
    af2SymBias(dghRaw, h.dgHalf.hasBias ? h.dgHalf.b.w : nullptr, o.distogram, L, h.dgBins);
    return s;
  }
#endif

  h.single.forward(msa, o.single, L);
  s.lnA = ARENA.get((size_t)L * h.Cs); s.ln = lnForward(h.plddtLn, act, s.lnA, L);
  s.h0 = ARENA.get((size_t)L * h.plddtHidden); h.plddt0.forward(s.lnA, s.h0, L);
  s.r0 = ARENA.get((size_t)L * h.plddtHidden);
  reluK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(s.r0, s.h0, (size_t)L * h.plddtHidden);
  s.h1 = ARENA.get((size_t)L * h.plddtHidden); h.plddt1.forward(s.r0, s.h1, L);
  s.r1 = ARENA.get((size_t)L * h.plddtHidden);
  reluK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(s.r1, s.h1, (size_t)L * h.plddtHidden);
  h.plddtOut.forward(s.r1, o.plddt, L);
  if (h.hasPae) h.pae.forward(pair, o.pae, pairs);
  {
    Scratch sc;
    real* dghRaw = ARENA.get(pairs * h.dgBins);
    if (h.dgHalf.trans) mmBT(pair, h.dgHalf.w.w, dghRaw, (int)pairs, h.dgBins, h.Cz, 0);
    else mm(pair, h.dgHalf.w.w, dghRaw, (int)pairs, h.Cz, h.dgBins, 0);
    af2SymBias(dghRaw, h.dgHalf.hasBias ? h.dgHalf.b.w : nullptr, o.distogram, L, h.dgBins);
  }
  h.maskedMsa.forward(msa, o.maskedMsa, (size_t)N * L);
  h.resolved.forward(o.single, o.resolved, L);
  return s;
}
// the heads' cotangents (any null; dsingle the structure module's d single, added to the resolved head's) ->
// every parameter; dmsa, dpair, dact (added)
inline void headsBackward(Heads& h, const HeadSave& s, const real* msa, const real* pair, const real* act, int L, int N,
                          const HeadOut& d, const real* dsingleIn, real* dmsa, real* dpair, real* dact) {
  Scratch scratch;
  const size_t pairs = (size_t)L * L;
#ifndef GRAD_F64
  if (s.bf) {
    if (d.plddt) {
      Scratch sc;
      const bf *lnABf = static_cast<const bf*>(s.lnABf), *r0Bf = static_cast<const bf*>(s.r0Bf),
               *r1Bf = static_cast<const bf*>(s.r1Bf);
      bf *dr1Bf = bfGet((size_t)L * h.plddtHidden), *dr0Bf = bfGet((size_t)L * h.plddtHidden),
         *dlnBf = bfGet((size_t)L * h.Cs);
      af2IoLinBwdBf(h.plddtOut, nullptr, r1Bf, d.plddt, nullptr, dr1Bf, L, false);
      af2IoReluBwdBfK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(dr1Bf, r1Bf, (size_t)L * h.plddtHidden);
      af2IoLinBwdBf(h.plddt1, nullptr, r0Bf, nullptr, dr1Bf, dr0Bf, L, false);
      af2IoReluBwdBfK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(dr0Bf, r0Bf, (size_t)L * h.plddtHidden);
      af2IoLinBwdBf(h.plddt0, nullptr, lnABf, nullptr, dr0Bf, dlnBf, L, false);
      af2IoLnBwd(h.plddtLn, s.ln, (const bf*)dlnBf, dact, L, true);
    }
    const bool doPae = (d.pae != nullptr) && h.hasPae;
    const bool doDg = (d.distogram != nullptr);
    if (doPae && doDg && h.Cz % 8 == 0 && h.paeBins % 8 == 0 && h.dgBins % 8 == 0) {
      Scratch sc;
      const int tot = h.paeBins + h.dgBins;
      bf* pairBf = af2IoToBf(pair, pairs * h.Cz);
      bf* dBothBf = bfGet(pairs * tot);
      packPaeSymDgBfK<<<blocks(pairs * tot), 256, 0, STREAM>>>(d.pae, d.distogram, dBothBf, L, h.paeBins, h.dgBins);
      if (h.pae.hasBias && h.pae.b.g) colSumBf(h.pae.b.g, dBothBf, pairs, h.paeBins, tot);
      if (h.dgHalf.hasBias && h.dgHalf.b.g) colSumBf(h.dgHalf.b.g, dBothBf + h.paeBins, pairs, h.dgBins, tot);
      const Linear* roles[2] = {&h.pae, &h.dgHalf};
      if (h.pae.w.g || h.dgHalf.w.g) {
        float* dW = ARENA.get((size_t)h.Cz * tot);
        mmATBf(pairBf, dBothBf, dW, (int)pairs, h.Cz, tot, 0.f);
        unpackLinearGrads(roles, 2, dW);
      }
      if (dpair) {
        bf* dummyB = nullptr;
        bf* Wboth = packLinears(roles, 2, &dummyB);
        mmBTBf(dBothBf, Wboth, dpair, (int)pairs, h.Cz, tot, 1.f);
      }
    } else if (doPae || doDg) {
      Scratch sc;
      const bf* pairBf = (h.Cz % 8 == 0) ? af2IoToBf(pair, pairs * h.Cz) : nullptr;
      if (doPae) af2IoLinBwdBf(h.pae, pairBf ? nullptr : pair, pairBf, d.pae, nullptr, dpair, pairs, true);
      if (doDg) {
        if (h.dgBins % 8 == 0) {
          bf* dhBf = bfGet(pairs * h.dgBins);
          symUpperToBfK<<<blocks(pairs * h.dgBins), 256, 0, STREAM>>>(d.distogram, dhBf, L, h.dgBins);
          af2IoLinBwdBf(h.dgHalf, pairBf ? nullptr : pair, pairBf, nullptr, dhBf, dpair, pairs, true);
        } else {
          float* dh = ARENA.get(pairs * h.dgBins);
          af2SymBias(d.distogram, nullptr, dh, L, h.dgBins);
          af2IoLinBwdBf(h.dgHalf, pairBf ? nullptr : pair, pairBf, dh, nullptr, dpair, pairs, true);
        }
      }
    }
    const bool needSingle = (dsingleIn != nullptr) || (d.resolved != nullptr);
    const bf* msaBf = nullptr;
    if ((d.maskedMsa || needSingle) && h.Cm % 8 == 0) {
      msaBf = af2IoToBf(msa, (d.maskedMsa ? (size_t)N * L : (size_t)L) * h.Cm);
    }
    if (d.maskedMsa) {
      af2IoLinBwdBf(h.maskedMsa, msaBf ? nullptr : msa, msaBf, d.maskedMsa, nullptr, dmsa, (size_t)N * L, true);
    }
    if (needSingle) {
      const float* dsPtr = dsingleIn;
      if (d.resolved) {
        float* ds = dsingleIn ? cloneR(dsingleIn, (size_t)L * h.Cs) : ARENA.zeros((size_t)L * h.Cs);
        af2IoLinBwdBf(h.resolved, nullptr, static_cast<const bf*>(s.singleBf), d.resolved, nullptr, ds, L, dsingleIn != nullptr);
        dsPtr = ds;
      }
      af2IoLinBwdBf(h.single, msaBf ? nullptr : msa, msaBf, dsPtr, nullptr, dmsa, L, true);
    }
    return;
  }
#endif

  if (d.plddt) {
    real* dr1 = ARENA.get((size_t)L * h.plddtHidden); h.plddtOut.backward(s.r1, d.plddt, dr1, L);
    reluBwdK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(dr1, s.h1, (size_t)L * h.plddtHidden);
    real* dr0 = ARENA.get((size_t)L * h.plddtHidden); h.plddt1.backward(s.r0, dr1, dr0, L);
    reluBwdK<<<blocks((size_t)L * h.plddtHidden), 256, 0, STREAM>>>(dr0, s.h0, (size_t)L * h.plddtHidden);
    real* dln = ARENA.get((size_t)L * h.Cs); h.plddt0.backward(s.lnA, dr0, dln, L);
    if (dact) lnBackward(h.plddtLn, s.ln, dln, dact, L, true);
    else { real* t = ARENA.get((size_t)L * h.Cs); lnBackward(h.plddtLn, s.ln, dln, t, L, false); }
  }
  if (d.pae && h.hasPae) h.pae.backward(pair, d.pae, dpair, pairs, true);
  if (d.distogram) {
    real* dh = ARENA.get(pairs * h.dgBins);
    af2SymBias(d.distogram, nullptr, dh, L, h.dgBins);
    h.dgHalf.backward(pair, dh, dpair, pairs, true);
  }
  if (d.maskedMsa) h.maskedMsa.backward(msa, d.maskedMsa, dmsa, (size_t)N * L, true);
  if (dsingleIn || d.resolved) {
    const real* dsPtr = dsingleIn;
    if (d.resolved) {
      real* ds = dsingleIn ? cloneR(dsingleIn, (size_t)L * h.Cs) : ARENA.zeros((size_t)L * h.Cs);
      h.resolved.backward(s.singleOut, d.resolved, ds, L, dsingleIn != nullptr);
      dsPtr = ds;
    }
    h.single.backward(msa, dsPtr, dmsa, L, true);
  }
}

}  // namespace af2
}  // namespace grad
