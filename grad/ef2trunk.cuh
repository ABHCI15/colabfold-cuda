// ESMFold2's trunk glue for training (ef2/src/shim.cuh and trunk.cuh are the forward it follows):
//
//   the shim:   single = (sum_k softmax(combine)_k LN(h_k)) @ projection @ downproject + b     (the 37 states of
//               ESM-C, grad/plm.cuh's Run; a token the tower never saw takes the state of a zero row)
//               lm_z   = LN(W2 gelu(W1 [s_i * s_j | s_i - s_j] + b1) + b2)
//   z_init    = zInit1(s_inputs)[i] + zInit2(s_inputs)[j] + onehot(rel) @ relPos + bonds * tokenBonds (+ lm_z)
//   the recycle, the experimental tier:  z = 0;  loops times:  z = Linear(LN(z)) + z_init;  z = blocks(z)
//   the parcae recycle (ESMFold2, -Fast):  z = z0;  loops times:  inj = lmEncoder(dropout(lm_z)) + z_init;
//               z = decay * z + Linear(LN(inj));  z = blocks(z);   then z = coda(z @ readout)
//   distogram = (z + z^T) @ W + b
//
// The blocks are the AF3 lineage's pairformer without triangle attention or a single track (af3.cuh). Saved for the
// backward: each loop's z before the recycle and the blocks' input, two pairs a loop; a stack's block inputs are
// replayed from those, and each block's forward again before its backward. The shim's pair MLP is never kept:
// its rows are rebuilt a block at a time in the backward, as the forward makes them.
#pragma once
#include "ef2diff.cuh"
#include "af3.cuh"

namespace grad {
namespace ef2 {

// ---------------------------------------------------------------- the language-model shim
struct Shim {
  Param combine;
  LayerNorm norm, pairNorm;
  Linear proj, down, mlp1, mlp2;
  int Cm = 0, P = 0, S = 0;          // the tower's width, the pair's, the number of hidden states mixed
};
inline void forEachParam(Shim& s, int Cm, int P, int S, const std::function<void(const std::string&, Param&, size_t)>& f) {
  s.Cm = Cm; s.P = P; s.S = S;
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "/scale", l.g, C); f(n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N, bool bias) {
    l.K = K; l.N = N; l.hasBias = bias; f(n + "/weights", l.w, (size_t)K * N); if (bias) f(n + "/bias", l.b, N);
  };
  f("lm/combine", s.combine, S);
  ln("lm/norm", s.norm, Cm);
  lin("lm/projection", s.proj, Cm, P, false);
  lin("lm/downproject", s.down, P, P, true);
  lin("lm/pair_mlp_1", s.mlp1, 2 * P, P, true);
  lin("lm/pair_mlp_2", s.mlp2, P, P, true);
  ln("lm/pair_norm", s.pairNorm, P);
}
struct ShimSave {
  std::vector<const real*> states;
  std::vector<double> mix;
  real *xmix = nullptr, *acc = nullptr, *single = nullptr, *z1 = nullptr, *zero = nullptr, *s = nullptr;
  real* zeroMask = nullptr;          // [T]: 1 where the token has no tower row
  int* rowTok = nullptr;             // [R]: sole token, -1 for none, -2 for a shared row
  const int* tokenToRow = nullptr;
  int R = 0, T = 0;
  bool bf = false;
  const real** statesD = nullptr;
  real *mixD = nullptr, *meanD = nullptr, *rstdD = nullptr;
  void *xmixBf = nullptr, *accBf = nullptr, *z1Bf = nullptr, *offBf = nullptr;
};
__global__ void scatterTokensK(const real* rows, const int* tokenToRow, const real* zero, real* out, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int token = (int)(t / C), c = (int)(t % C), r = tokenToRow[token];
  out[t] = r < 0 ? zero[c] : rows[(size_t)r * C + c];
}
__global__ void gatherTokensK(const real* ds, const int* rowTok, const int* tokenToRow,
                              real* out, int R, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)R * C) return;
  int r = (int)(t / C), c = (int)(t % C), token = rowTok[r];
  if (token != -2) {
    out[t] = token < 0 ? 0 : ds[(size_t)token * C + c];
    return;
  }
  // Multiple atom tokens can share a residue. Reduce in token order only for those rows.
  real sum = 0;
  for (int i = 0; i < T; ++i)
    if (tokenToRow[i] == r) sum += ds[(size_t)i * C + c];
  out[t] = sum;
}
// [b*T, 2C] = [s_i * s_j | s_i - s_j] for rows i0..i0+b
__global__ void pairJoinK(const real* s, real* out, int T, int i0, int b, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)b * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = i0 + (int)(ij / T), j = (int)(ij % T);
  real a = s[(size_t)i * C + c], v = s[(size_t)j * C + c];
  out[ij * 2 * C + c] = a * v;
  out[ij * 2 * C + C + c] = a - v;
}
// the join's backward, without atomics: the rows' half (one thread per (i, c) over j) and the columns' (per (j, c) over i)
__global__ void joinBwdRowsK(const real* dj, const real* s, real* ds, int T, int i0, int b, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)b * C) return;
  int il = (int)(t / C), c = (int)(t % C);
  real acc = 0;
  for (int j = 0; j < T; ++j) {
    size_t ij = (size_t)il * T + j;
    acc += dj[ij * 2 * C + c] * s[(size_t)j * C + c] + dj[ij * 2 * C + C + c];
  }
  ds[(size_t)(i0 + il) * C + c] += acc;
}
__global__ void joinBwdColsK(const real* dj, const real* s, real* ds, int T, int i0, int b, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int j = (int)(t / C), c = (int)(t % C);
  real acc = 0;
  for (int il = 0; il < b; ++il) {
    size_t ij = (size_t)il * T + j;
    acc += dj[ij * 2 * C + c] * s[(size_t)(i0 + il) * C + c] - dj[ij * 2 * C + C + c];
  }
  ds[t] += acc;
}
// the pair MLP's rows a block at a time: 32 MB of join, ef2's lmPairBlock
inline int shimPairBlock(int T, int P) { return std::max(1, std::min(T, (int)(((size_t)32 << 20) / ((size_t)T * 2 * P * sizeof(real))))); }
struct ShimRows { real *join, *pre, *h, *o; LnSave ln; };
inline ShimRows shimPairRows(Shim& m, const real* s, int T, int i0, int b, real* out) {
  const int P = m.P; size_t cells = (size_t)b * T;
  ShimRows k;
  k.join = ARENA.get(cells * 2 * P);
  pairJoinK<<<blocks(cells * P), 256, 0, STREAM>>>(s, k.join, T, i0, b, P);
  k.pre = ARENA.get(cells * P); m.mlp1.forward(k.join, k.pre, cells);
  k.h = ARENA.get(cells * P); geluK<<<blocks(cells * P), 256, 0, STREAM>>>(k.h, k.pre, cells * P);
  k.o = ARENA.get(cells * P); m.mlp2.forward(k.h, k.o, cells);
  k.ln = lnForward(m.pairNorm, k.o, out, cells);
  return k;
}
#ifndef GRAD_F64
__global__ void fillIntK(int* x, int v, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = v;
}
__global__ void shimCombineFwdK(const float* c, float* mix, int S) {
  const int lane = threadIdx.x & 31;
  float mx = -INFINITY;
  for (int k = lane; k < S; k += 32) mx = fmaxf(mx, c[k]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
  for (int k = lane; k < S; k += 32) sum += expf(c[k] - mx);
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float inv = 1.f / sum;
  for (int k = lane; k < S; k += 32) mix[k] = expf(c[k] - mx) * inv;
}
__global__ void shimCombineBwdK(const float* mix, const double* dmixRow, float* g, int S, int R) {
  const int lane = threadIdx.x & 31;
  double dot_ = 0.0;
  for (int k = lane; k < S; k += 32) {
    double dm = 0.0;
    for (int r = 0; r < R; ++r) dm += dmixRow[(size_t)k * R + r];
    dot_ += (double)mix[k] * dm;
  }
  for (int o = 16; o; o >>= 1) dot_ += __shfl_xor_sync(~0u, dot_, o);
  for (int k = lane; k < S; k += 32) {
    double dm = 0.0;
    for (int r = 0; r < R; ++r) dm += dmixRow[(size_t)k * R + r];
    g[k] += (float)((double)mix[k] * (dm - dot_));
  }
}
__global__ void shimMapTokensK(const int* t2r, float* zeroMask, int* rowTok, int T, int R) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const int r = t2r[t];
  zeroMask[t] = r < 0 ? 1.f : 0.f;
  if (r < 0) return;
  if (r >= R) { __trap(); return; }
  // Only the first claimant can replace -1. All subsequent claimants leave -2.
  if (atomicCAS(rowTok + r, -1, t) != -1) atomicExch(rowTok + r, -2);
}
// per-(state, row) LayerNorm stats across all S hidden states in one launch (saved for backward)
__global__ void shimStatsK(const float* const* __restrict__ states, float* __restrict__ mean, float* __restrict__ rstd,
                           int S, int R, int C, float eps) {
  const size_t wId = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (wId >= (size_t)S * R) return;
  const int k = (int)(wId / R), r = (int)(wId % R);
  const float* xr = states[k] + (size_t)r * C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mu = s / C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = xr[c] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if (lane == 0) { mean[wId] = mu; rstd[wId] = rsqrtf(v / C + eps); }
}
// xmix[r, c] = (sum_k mix[k] * xhat_{k,r,c}) * g[c] + b[c] (since sum_k mix[k] == 1), 8 state-lanes reduced in smem
__global__ void shimMixSumBfK(const float* const* __restrict__ states, const float* __restrict__ mean,
                              const float* __restrict__ rstd, const float* __restrict__ mix,
                              const float* __restrict__ g, const float* __restrict__ b, bf* __restrict__ xmix,
                              int S, int C) {
  __shared__ float part[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, r = (int)blockIdx.y, ty = threadIdx.y;
  float acc = 0.f;
  if (c < C) {
    for (int k = ty; k < S; k += 8) {
      const size_t kr = (size_t)k * gridDim.y + r;
      acc += mix[k] * (states[k][(size_t)r * C + c] - mean[kr]) * rstd[kr];
    }
  }
  part[ty][threadIdx.x] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) acc += part[y][threadIdx.x];
    xmix[(size_t)r * C + c] = __float2bfloat16(acc * (g ? g[c] : 1.f) + (b ? b[c] : 0.f));
  }
}
// One warp per (k, r): writes dstates[k][r, :] and dmixRow[k, r] without atomics; accumulates dg via smem or FixedSum
__global__ void shimMixBwdBfK(const float* const* __restrict__ states, const float* __restrict__ mean,
                              const float* __restrict__ rstd, const float* __restrict__ mix,
                              const float* __restrict__ g, const float* __restrict__ b, const bf* __restrict__ dxmix,
                              float* const* __restrict__ dstates, double* __restrict__ dmixRow, float* __restrict__ dg,
                              unsigned long long* __restrict__ fg, int S, int R, int C, bool useSh) {
  extern __shared__ float dgSh[];
  if (useSh) {
    for (int c = threadIdx.x; c < C; c += blockDim.x) dgSh[c] = 0.f;
    __syncthreads();
  }
  const size_t wId = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (wId < (size_t)S * R) {
    const int k = (int)(wId / R), r = (int)(wId % R);
    const float* xr = states[k] + (size_t)r * C;
    const bf* dxr = dxmix + (size_t)r * C;
    const float mu = mean[wId], rs = rstd[wId], wk = mix[k];
    float s1 = 0.f, s2 = 0.f;
    double dm = 0.0;
    for (int c = lane; c < C; c += 32) {
      const float xh = (xr[c] - mu) * rs, dxm = __bfloat162float(dxr[c]);
      const float gg = g ? g[c] : 1.f, bb = b ? b[c] : 0.f;
      if (dmixRow) dm += (double)(xh * gg + bb) * (double)dxm;
      const float dy = wk * dxm, dh = dy * gg;
      s1 += dh; s2 += dh * xh;
      if (dg) {
        if (useSh) atomicAdd(&dgSh[c], dy * xh);
        else addFx(&dg[c], fg ? fg + c : nullptr, dy * xh);
      }
    }
    for (int o = 16; o; o >>= 1) {
      s1 += __shfl_xor_sync(~0u, s1, o);
      s2 += __shfl_xor_sync(~0u, s2, o);
      if (dmixRow) dm += __shfl_xor_sync(~0u, dm, o);
    }
    if (dmixRow && lane == 0) dmixRow[wId] = dm;
    float* out = dstates[k];
    if (out) {
      s1 /= C; s2 /= C;
      float* orow = out + (size_t)r * C;
      for (int c = lane; c < C; c += 32) {
        const float xh = (xr[c] - mu) * rs, gg = g ? g[c] : 1.f;
        orow[c] = rs * (wk * __bfloat162float(dxr[c]) * gg - s1 - xh * s2);
      }
    }
  }
  if (useSh) {
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) atomicAdd(&dg[c], dgSh[c]);
  }
}
__global__ void pairJoinBfK(const float* __restrict__ s, bf* __restrict__ out, int T, int i0, int b, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)b * T * C) return;
  const int c = (int)(t % C); const size_t ij = t / C;
  const int i = i0 + (int)(ij / T), j = (int)(ij % T);
  const float a = s[(size_t)i * C + c], v = s[(size_t)j * C + c];
  out[ij * 2 * C + c] = __float2bfloat16(a * v);
  out[ij * 2 * C + C + c] = __float2bfloat16(a - v);
}
__global__ void geluBfK(bf* __restrict__ y, const float* __restrict__ x, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2bfloat16(0.5f * x[t] * (1.f + erff(x[t] * 0.70710678118654752f)));
}
__global__ void geluBwdBfK(bf* __restrict__ d, const float* __restrict__ x, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const float v = x[t];
  const float gp = 0.5f * (1.f + erff(v * 0.70710678118654752f)) + v * expf(-0.5f * v * v) * 0.3989422804014327f;
  d[t] = __float2bfloat16(__bfloat162float(d[t]) * gp);
}
// Coalesced, non-atomic 2D reductions for the pair join's row and column backward
__global__ void joinBwdRowsBfK(const bf* __restrict__ dj, const float* __restrict__ s, float* __restrict__ ds,
                               int T, int i0, int C) {
  __shared__ float part[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, il = (int)blockIdx.y, ty = threadIdx.y;
  float acc = 0.f;
  if (c < C) {
    for (int j = ty; j < T; j += 8) {
      const size_t ij = (size_t)il * T + j;
      acc += __bfloat162float(dj[ij * 2 * C + c]) * s[(size_t)j * C + c] + __bfloat162float(dj[ij * 2 * C + C + c]);
    }
  }
  part[ty][threadIdx.x] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) acc += part[y][threadIdx.x];
    ds[(size_t)(i0 + il) * C + c] += acc;
  }
}
__global__ void joinBwdColsBfK(const bf* __restrict__ dj, const float* __restrict__ s, float* __restrict__ ds,
                               int T, int i0, int b, int C) {
  __shared__ float part[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, j = (int)blockIdx.y, ty = threadIdx.y;
  float acc = 0.f;
  if (c < C) {
    for (int il = ty; il < b; il += 8) {
      const size_t ij = (size_t)il * T + j;
      acc += __bfloat162float(dj[ij * 2 * C + c]) * s[(size_t)(i0 + il) * C + c] - __bfloat162float(dj[ij * 2 * C + C + c]);
    }
  }
  part[ty][threadIdx.x] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) acc += part[y][threadIdx.x];
    ds[(size_t)j * C + c] += acc;
  }
}
inline ShimSave shimForwardBf(Shim& m, const std::vector<const real*>& states, int R, const int* tokenToRow, int T,
                              real* lmZ) {
  const int Cm = m.Cm, P = m.P, S = m.S;
  ShimSave s; s.states = states; s.R = R; s.T = T; s.tokenToRow = tokenToRow; s.bf = true;
  if ((int)states.size() != S) { fprintf(stderr, "the shim mixes %d states, %zu given\n", S, states.size()); exit(1); }
  s.mixD = ARENA.get(S);
  shimCombineFwdK<<<1, 32, 0, STREAM>>>(m.combine.w, s.mixD, S);
  s.zeroMask = ARENA.get(std::max(T, 1));
  s.rowTok = reinterpret_cast<int*>(ARENA.get(std::max(R, 1)));
  fillIntK<<<blocks(std::max(R, 1)), 256, 0, STREAM>>>(s.rowTok, -1, std::max(R, 1));
  if (T > 0) shimMapTokensK<<<blocks(T), 256, 0, STREAM>>>(tokenToRow, s.zeroMask, s.rowTok, T, R);
  if (R > 0) {
    s.statesD = reinterpret_cast<const real**>(ARENA.get((S * sizeof(const real*) + sizeof(real) - 1) / sizeof(real)));
    GK(cudaMemcpyAsync(s.statesD, s.states.data(), S * sizeof(const real*), cudaMemcpyHostToDevice, STREAM));
    s.meanD = ARENA.get((size_t)S * R);
    s.rstdD = ARENA.get((size_t)S * R);
    shimStatsK<<<blocks((size_t)S * R, 8), 256, 0, STREAM>>>(s.statesD, s.meanD, s.rstdD, S, R, Cm, m.norm.eps);
    bf* xmix = bfGet((size_t)R * Cm);
    shimMixSumBfK<<<dim3((unsigned)((Cm + 31) / 32), (unsigned)R), dim3(32, 8), 0, STREAM>>>(
        s.statesD, s.meanD, s.rstdD, s.mixD, m.norm.g.w, m.norm.b.w, xmix, S, Cm);
    bf* acc = bfGet((size_t)R * P);
    linearFwdBf(m.proj, xmix, acc, R);
    s.xmixBf = xmix;
    s.accBf = acc;
  }
  bf* offBf = toBf(m.norm.b.w, Cm);
  bf* z1Bf = bfGet(P);
  linearFwdBf(m.proj, offBf, z1Bf, 1);
  s.offBf = offBf; s.z1Bf = z1Bf;
  s.s = ARENA.get((size_t)std::max(T, 1) * P);
  if (T > 0) {
    Scratch sc;
    real* single = ARENA.get((size_t)std::max(R, 1) * P);
    if (R > 0) linearFwdBf(m.down, static_cast<const bf*>(s.accBf), single, R);
    real* zero = ARENA.get(P);
    linearFwdBf(m.down, z1Bf, zero, 1);
    scatterTokensK<<<blocks((size_t)T * P), 256, 0, STREAM>>>(single, tokenToRow, zero, s.s, T, P);
  }
  if (!lmZ || T <= 0) return s;
  const int bi = shimPairBlock(T, P);
  for (int i0 = 0; i0 < T; i0 += bi) {
    Scratch sc;
    const int b = std::min(bi, T - i0);
    const size_t cells = (size_t)b * T;
    bf* join = bfGet(cells * 2 * P);
    grad::ef2::pairJoinBfK<<<blocks(cells * P), 256, 0, STREAM>>>(s.s, join, T, i0, b, P);
    real* pre = ARENA.get(cells * P);
    linearFwdBf(m.mlp1, join, pre, cells);
    bf* h = bfGet(cells * P);
    geluBfK<<<blocks(cells * P), 256, 0, STREAM>>>(h, pre, cells * P);
    real* o = ARENA.get(cells * P);
    linearFwdBf(m.mlp2, h, o, cells);
    lnForward(m.pairNorm, o, lmZ + (size_t)i0 * T * P, cells);
  }
  return s;
}
inline void shimBackwardBf(Shim& m, const ShimSave& s, const real* dlmZ, const real* dTok,
                           const std::vector<real*>& dstates) {
  Scratch scratch;
  const int Cm = m.Cm, P = m.P, S = m.S, T = s.T, R = s.R;
  real* ds = ARENA.zeros((size_t)std::max(T, 1) * P);
  if (dTok && T > 0) add(ds, dTok, (size_t)T * P);
  if (dlmZ && T > 0) {
    const int bi = shimPairBlock(T, P);
    const bool lnReg = P % 32 == 0 && (P <= 256 || P == 320 || P == 384 || P == 448);
    for (int i0 = 0; i0 < T; i0 += bi) {
      Scratch sc;
      const int b = std::min(bi, T - i0);
      const size_t cells = (size_t)b * T;
      bf* join = bfGet(cells * 2 * P);
      grad::ef2::pairJoinBfK<<<blocks(cells * P), 256, 0, STREAM>>>(s.s, join, T, i0, b, P);
      real* pre = ARENA.get(cells * P);
      linearFwdBf(m.mlp1, join, pre, cells);
      bf* h = bfGet(cells * P);
      geluBfK<<<blocks(cells * P), 256, 0, STREAM>>>(h, pre, cells * P);
      real* o = ARENA.get(cells * P);
      linearFwdBf(m.mlp2, h, o, cells);
      LnSave ln = lnForward(m.pairNorm, o, ARENA.get(cells * P), cells);
      bf* dOb = bfGet(cells * P);
      if (lnReg) lnBackward(m.pairNorm, ln, dlmZ + (size_t)i0 * T * P, dOb, cells, false);
      else {
        real* dOf = ARENA.get(cells * P);
        lnBackward(m.pairNorm, ln, dlmZ + (size_t)i0 * T * P, dOf, cells, false);
        toBf(dOf, dOb, cells * P);
      }
      bf* dhb = bfGet(cells * P);
      linearBwdBf(m.mlp2, h, dOb, dhb, cells);
      geluBwdBfK<<<blocks(cells * P), 256, 0, STREAM>>>(dhb, pre, cells * P);
      bf* djb = bfGet(cells * 2 * P);
      linearBwdBf(m.mlp1, join, dhb, djb, cells);
      joinBwdRowsBfK<<<dim3((unsigned)((P + 31) / 32), (unsigned)b), dim3(32, 8), 0, STREAM>>>(djb, s.s, ds, T, i0, P);
      joinBwdColsBfK<<<dim3((unsigned)((P + 31) / 32), (unsigned)T), dim3(32, 8), 0, STREAM>>>(djb, s.s, ds, T, i0, b, P);
    }
  }
  real* dzero = ARENA.zeros(P);
  if (T > 0) mmAT(s.zeroMask, ds, dzero, T, 1, P, 1);
  bf* dz1Bf = bfGet(P);
  linearBwdBf(m.down, static_cast<const bf*>(s.z1Bf), toBf(dzero, P), dz1Bf, 1);
  real* doff = ARENA.get(Cm);
  linearBwdBf(m.proj, static_cast<const bf*>(s.offBf), dz1Bf, m.norm.b.g ? doff : (real*)nullptr, 1);
  if (m.norm.b.g) add(m.norm.b.g, doff, Cm);
  if (R == 0) return;
  if (dstates.size() < (size_t)S) {
    fprintf(stderr, "the shim expects at least %d state gradient pointers, %zu given\n", S, dstates.size());
    exit(1);
  }
  real* dsingle = ARENA.get((size_t)R * P);
  gatherTokensK<<<blocks((size_t)R * P), 256, 0, STREAM>>>(ds, s.rowTok, s.tokenToRow, dsingle, R, T, P);
  bf* daccBf = bfGet((size_t)R * P);
  linearBwdBf(m.down, static_cast<const bf*>(s.accBf), toBf(dsingle, (size_t)R * P), daccBf, R);
  bf* dxmixBf = bfGet((size_t)R * Cm);
  linearBwdBf(m.proj, static_cast<const bf*>(s.xmixBf), daccBf, dxmixBf, R);
  if (m.norm.b.g) colSumBf(m.norm.b.g, dxmixBf, R, Cm, Cm);
  real** dstatesD = reinterpret_cast<real**>(ARENA.get((S * sizeof(real*) + sizeof(real) - 1) / sizeof(real)));
  GK(cudaMemcpyAsync(dstatesD, dstates.data(), S * sizeof(real*), cudaMemcpyHostToDevice, STREAM));
  double* dmixRow = m.combine.g ? reinterpret_cast<double*>(ARENA.get((size_t)2 * S * R)) : nullptr;
  const bool useSh = !DETERMINISTIC && m.norm.g.g && Cm <= 4096;
  const FixedSum fg(m.norm.g.g, Cm);
  shimMixBwdBfK<<<blocks((size_t)S * R, 8), 256, useSh ? (size_t)Cm * sizeof(float) : 0, STREAM>>>(
      s.statesD, s.meanD, s.rstdD, s.mixD, m.norm.g.w, m.norm.b.w, dxmixBf, dstatesD, dmixRow, m.norm.g.g, fg.fx(),
      S, R, Cm, useSh);
  fg.finish();
  if (m.combine.g) shimCombineBwdK<<<1, 32, 0, STREAM>>>(s.mixD, dmixRow, m.combine.g, S, R);
}
#endif
// states [S] of [R, Cm] (plm Run's xs[0..L-1] and out), tokenToRow [T] (device; -1: no row) -> lmZ [T, T, P] (null:
// only the token states, s.s). Keep states and tokenToRow alive and unchanged through shimBackward.
inline ShimSave shimForward(Shim& m, const std::vector<const real*>& states, int R, const int* tokenToRow, int T, real* lmZ) {
#ifndef GRAD_F64
  if (BF16 && m.S > 0 && m.Cm > 0 && (m.Cm | m.P) % 2 == 0) return shimForwardBf(m, states, R, tokenToRow, T, lmZ);
#endif
  const int Cm = m.Cm, P = m.P, S = m.S;
  ShimSave s; s.states = states; s.R = R; s.T = T; s.tokenToRow = tokenToRow;
  if ((int)states.size() != S) { fprintf(stderr, "the shim mixes %d states, %zu given\n", S, states.size()); exit(1); }
  {
    auto c = host(m.combine.w, S);
    double mx = -1e300, sum = 0; s.mix.resize(S);
    for (int k = 0; k < S; ++k) mx = std::max(mx, (double)c[k]);
    for (int k = 0; k < S; ++k) sum += s.mix[k] = std::exp((double)c[k] - mx);
    for (auto& v : s.mix) v /= sum;
  }
  std::vector<int> t2r(T); GK(cudaMemcpy(t2r.data(), tokenToRow, T * sizeof(int), cudaMemcpyDeviceToHost));
  std::vector<int> r2t(std::max(R, 1), -1); std::vector<real> zm(T, 0);
  for (int t = 0; t < T; ++t) {
    if (t2r[t] < 0) { zm[t] = 1; continue; }
    if (t2r[t] >= R) { fprintf(stderr, "token %d: row %d out of range for %d rows\n", t, t2r[t], R); exit(1); }
    int& token = r2t[t2r[t]];
    token = token == -1 ? t : -2;
  }
  s.zeroMask = ARENA.get(T); GK(cudaMemcpyAsync(s.zeroMask, zm.data(), T * sizeof(real), cudaMemcpyHostToDevice, STREAM));
  s.rowTok = (int*)ARENA.get(std::max(R, 1));
  GK(cudaMemcpyAsync(s.rowTok, r2t.data(), r2t.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  s.single = ARENA.get((size_t)std::max(R, 1) * P);
  if (R > 0) {
    s.xmix = ARENA.zeros((size_t)R * Cm);
    {
      Scratch sc;
      real* xn = ARENA.get((size_t)R * Cm);
      for (int k = 0; k < S; ++k) {
        lnForward(m.norm, states[k], xn, R);
        axpyR<<<blocks((size_t)R * Cm), 256, 0, STREAM>>>(s.xmix, xn, (real)s.mix[k], (size_t)R * Cm);
      }
    }
    s.acc = ARENA.get((size_t)R * P); m.proj.forward(s.xmix, s.acc, R);
    m.down.forward(s.acc, s.single, R);
  }
  // a row-less token's state is zero: LN(0) is the offset and the mix sums to one
  s.z1 = ARENA.get(P); m.proj.forward(m.norm.b.w, s.z1, 1);
  s.zero = ARENA.get(P); m.down.forward(s.z1, s.zero, 1);
  s.s = ARENA.get((size_t)T * P);
  scatterTokensK<<<blocks((size_t)T * P), 256, 0, STREAM>>>(s.single, tokenToRow, s.zero, s.s, T, P);
  if (!lmZ) return s;
  const int bi = shimPairBlock(T, P);
  for (int i0 = 0; i0 < T; i0 += bi) {
    Scratch sc;
    shimPairRows(m, s.s, T, i0, std::min(bi, T - i0), lmZ + (size_t)i0 * T * P);
  }
  return s;
}
// dlmZ [T, T, P] (null: none), dTok [T, P] (an extra cotangent on the token states; null: none) -> every parameter;
// dstates[k] [R, Cm] written (a null entry: that state's gradient not wanted)
inline void shimBackward(Shim& m, const ShimSave& s, const real* dlmZ, const real* dTok, const std::vector<real*>& dstates) {
#ifndef GRAD_F64
  if (s.bf) { shimBackwardBf(m, s, dlmZ, dTok, dstates); return; }
#endif
  Scratch scratch;
  const int Cm = m.Cm, P = m.P, S = m.S, T = s.T, R = s.R;
  real* ds = ARENA.zeros((size_t)T * P);
  if (dTok) add(ds, dTok, (size_t)T * P);
  if (dlmZ) {
    const int bi = shimPairBlock(T, P);
    for (int i0 = 0; i0 < T; i0 += bi) {
      Scratch sc;
      const int b = std::min(bi, T - i0); size_t cells = (size_t)b * T;
      ShimRows k = shimPairRows(m, s.s, T, i0, b, ARENA.get(cells * P));
      real* dO = ARENA.get(cells * P);
      lnBackward(m.pairNorm, k.ln, dlmZ + (size_t)i0 * T * P, dO, cells, false);
      real* dh = ARENA.get(cells * P); m.mlp2.backward(k.h, dO, dh, cells);
      geluBwdK<<<blocks(cells * P), 256, 0, STREAM>>>(dh, k.pre, cells * P);
      real* dj = ARENA.get(cells * 2 * P); m.mlp1.backward(k.join, dh, dj, cells);
      joinBwdRowsK<<<blocks((size_t)b * P), 256, 0, STREAM>>>(dj, s.s, ds, T, i0, b, P);
      joinBwdColsK<<<blocks((size_t)T * P), 256, 0, STREAM>>>(dj, s.s, ds, T, i0, b, P);
    }
  }
  // the zero row: its offset and both projections
  real* dzero = ARENA.zeros(P); mmAT(s.zeroMask, ds, dzero, T, 1, P, 1);
  real* dz1 = ARENA.get(P); m.down.backward(s.z1, dzero, dz1, 1);
  real* doff = ARENA.get(Cm); m.proj.backward(m.norm.b.w, dz1, m.norm.b.g ? doff : (real*)nullptr, 1);
  if (m.norm.b.g) add(m.norm.b.g, doff, Cm);
  if (R == 0) return;
  real* dsingle = ARENA.get((size_t)R * P);
  gatherTokensK<<<blocks((size_t)R * P), 256, 0, STREAM>>>(ds, s.rowTok, s.tokenToRow, dsingle, R, T, P);
  real* dacc = ARENA.get((size_t)R * P); m.down.backward(s.acc, dsingle, dacc, R);
  real* dxmix = ARENA.get((size_t)R * Cm); m.proj.backward(s.xmix, dacc, dxmix, R);
  std::vector<double> dmix(S);
  real *xn = ARENA.get((size_t)R * Cm), *dxn = ARENA.get((size_t)R * Cm);
  for (int k = 0; k < S; ++k) {
    Scratch sc;
    LnSave ls = lnForward(m.norm, s.states[k], xn, R);
    dmix[k] = dot(xn, dxmix, (size_t)R * Cm);
    GK(cudaMemsetAsync(dxn, 0, (size_t)R * Cm * sizeof(real), STREAM));
    axpyR<<<blocks((size_t)R * Cm), 256, 0, STREAM>>>(dxn, dxmix, (real)s.mix[k], (size_t)R * Cm);
    real* out = dstates[k];
    if (!out) out = ARENA.get((size_t)R * Cm);          // (the norm's weights still want its backward)
    lnBackward(m.norm, ls, dxn, out, R, false);
  }
  // the mix's softmax
  if (m.combine.g) {
    double dot_ = 0; for (int k = 0; k < S; ++k) dot_ += s.mix[k] * dmix[k];
    auto g = host(m.combine.g, S);
    for (int k = 0; k < S; ++k) g[k] += (real)(s.mix[k] * (dmix[k] - dot_));
    GK(cudaMemcpy(m.combine.g, g.data(), S * sizeof(real), cudaMemcpyHostToDevice));
  }
}

// ---------------------------------------------------------------- z_init
struct ZInit {
  Linear z1, z2, rel;
  Param bond;
  int Si = 0, C = 0;
};
inline void forEachParam(ZInit& z, int Si, int C, const std::function<void(const std::string&, Param&, size_t)>& f) {
  z.Si = Si; z.C = C;
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; f(n, l.w, (size_t)K * N); };
  lin("featuriser/zInit1", z.z1, Si, C);
  lin("featuriser/zInit2", z.z2, Si, C);
  lin("featuriser/relPos", z.rel, 139, C);
  f("featuriser/tokenBonds", z.bond, C);
}
struct Tokens { const int *ri, *asym, *sym, *ent, *ti; const real* bonds; int T; };   // bonds dense [T, T] (null: none)
__global__ void outerSumK(const real* rows, const real* cols, const real* bonds, const real* wb, const real* lm, real* z,
                          int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / T), j = (int)(ij % T);
  real v = rows[(size_t)i * C + c] + cols[(size_t)j * C + c];
  if (bonds) v += bonds[ij] * wb[c];
  if (lm) v += lm[t];
  z[t] = v;
}
// drows[i] = sum_j dz[i, j], dcols[j] = sum_i dz[i, j]
__global__ void pairRowSumK(const real* dz, real* out, int T, int C, bool byRow) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int a = (int)(t / C), c = (int)(t % C);
  real acc = 0;
  for (int k = 0; k < T; ++k) acc += dz[((byRow ? (size_t)a * T + k : (size_t)k * T + a)) * C + c];
  out[t] = acc;
}
inline real* relOneHot(const Tokens& t) {
  size_t P = (size_t)t.T * t.T;
  real* oh = ARENA.get(P * 139);
  relOneHotK<<<blocks(P * 139), 256, 0, STREAM>>>(t.ri, t.asym, t.sym, t.ent, t.ti, oh, t.T);
  return oh;
}
#ifndef GRAD_F64
__device__ __forceinline__ void relBinsAt(const int* ri, const int* asym, const int* sym, const int* ent, const int* ti,
                                          int i, int j, int& b0, int& b1, int& b3, bool& sameEnt) {
  constexpr int rb = 32, cb = 2, w = 2 * rb + 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  const bool sc = asym[i] == asym[j], sr = ri[i] == ri[j];
  b0 = sc ? clip(ri[i] - ri[j] + rb, 2 * rb) : 2 * rb + 1;
  b1 = w + (sc && sr ? clip(ti[i] - ti[j] + rb, 2 * rb) : 2 * rb + 1);
  b3 = 2 * w + 1 + (sc ? 2 * cb + 1 : clip(sym[i] - sym[j] + cb, 2 * cb));
  sameEnt = ent[i] == ent[j];
}
// Fused z_init from packed [rows | cols] (bf16) + direct 4-bin relPos lookup (no [T^2, 139] one-hot matrix)
__global__ void zinitFwdBfK(const bf* __restrict__ rc, const int* __restrict__ ri, const int* __restrict__ asym,
                            const int* __restrict__ sym, const int* __restrict__ ent, const int* __restrict__ ti,
                            const float* __restrict__ wRel, const float* __restrict__ bonds,
                            const float* __restrict__ wb, const float* __restrict__ lm, float* __restrict__ z,
                            int T, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  const int c = (int)(t % C); const size_t ij = t / C;
  const int i = (int)(ij / T), j = (int)(ij % T);
  int b0, b1, b3; bool se;
  relBinsAt(ri, asym, sym, ent, ti, i, j, b0, b1, b3, se);
  float v = __bfloat162float(rc[(size_t)i * 2 * C + c]) + __bfloat162float(rc[(size_t)j * 2 * C + C + c]);
  v += wRel[(size_t)b0 * C + c] + wRel[(size_t)b1 * C + c] + wRel[(size_t)b3 * C + c];
  if (se) v += wRel[(size_t)132 * C + c];
  if (bonds) v += bonds[ij] * wb[c];
  if (lm) v += lm[t];
  z[t] = v;
}
// Coalesced, non-atomic 2D row and column sums of dz [T, T, C] into packed [T, 2 C] bf16
__global__ void pairRowColSumBfK(const float* __restrict__ dz, bf* __restrict__ out, int T, int C, int ldOut, bool byRow) {
  __shared__ float part[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, a = (int)blockIdx.y, ty = threadIdx.y;
  float acc = 0.f;
  if (c < C) {
    for (int k = ty; k < T; k += 8)
      acc += dz[((byRow ? (size_t)a * T + k : (size_t)k * T + a)) * C + c];
  }
  part[ty][threadIdx.x] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) acc += part[y][threadIdx.x];
    out[(size_t)a * ldOut + c] = __float2bfloat16(acc);
  }
}
// Conflict-free shared fixed-point accumulation of dW_rel [139, C] and d_bond [C] (no [T^2, 139] matrix, deterministic)
__global__ void zinitRelBondBwdK(const float* __restrict__ dz, const int* __restrict__ ri, const int* __restrict__ asym,
                                 const int* __restrict__ sym, const int* __restrict__ ent, const int* __restrict__ ti,
                                 const float* __restrict__ bonds, float* __restrict__ part, int T, int C) {
  __shared__ unsigned long long sh[140][32];
  const int tid = threadIdx.y * 32 + threadIdx.x;
  for (int i = tid; i < 140 * 32; i += 256) sh[i / 32][i % 32] = 0ull;
  __syncthreads();
  const int tx = threadIdx.x, c = (int)blockIdx.x * 32 + tx;
  const size_t P = (size_t)T * T;
  if (c < C) {
    for (size_t ij = (size_t)blockIdx.y * 8 + threadIdx.y; ij < P; ij += (size_t)gridDim.y * 8) {
      const float g = dz[ij * C + c];
      const unsigned long long gf = (unsigned long long)__double2ll_rn((double)g * FIXED_GRAD);
      int b0, b1, b3; bool se;
      relBinsAt(ri, asym, sym, ent, ti, (int)(ij / T), (int)(ij % T), b0, b1, b3, se);
      atomicAdd(&sh[b0][tx], gf);
      atomicAdd(&sh[b1][tx], gf);
      atomicAdd(&sh[b3][tx], gf);
      if (se) atomicAdd(&sh[132][tx], gf);
      if (bonds) {
        const float bv = bonds[ij];
        if (bv != 0.f) atomicAdd(&sh[139][tx], (unsigned long long)__double2ll_rn((double)(g * bv) * FIXED_GRAD));
      }
    }
  }
  __syncthreads();
  if (c < C) {
    float* dst = part + (size_t)blockIdx.y * 140 * C + c;
    for (int r = threadIdx.y; r < 140; r += 8) dst[(size_t)r * C] = (float)((double)(long long)sh[r][tx] / FIXED_GRAD);
  }
}
__global__ void sumColsStrideK(float* dw, const float* part, int parts, int n, int ldPart) {
  __shared__ float sh[8][33];
  const int c = (int)blockIdx.x * 32 + (threadIdx.x & 31), w = threadIdx.x >> 5;
  float a = 0.f;
  if (c < n) for (int k = w; k < parts; k += 8) a += part[(size_t)k * ldPart + c];
  sh[w][threadIdx.x & 31] = a;
  __syncthreads();
  if (w == 0 && c < n) { for (int k = 1; k < 8; ++k) a += sh[k][threadIdx.x]; dw[c] += a; }
}
#endif
// sInputs [T, Si], lmZ (null: the parcae models', which inject it in the recycle) -> z [T, T, C]
inline void zinitForward(ZInit& m, const Tokens& t, const real* sIn, const real* lmZ, real* z) {
  Scratch sc;
  const int T = t.T, C = m.C; size_t P = (size_t)T * T;
#ifndef GRAD_F64
  if (BF16 && T > 0 && m.Si > 0 && (m.Si | C) % 2 == 0) {
    const Linear* roles[2] = {&m.z1, &m.z2};
    bf* Wz = bfGet((size_t)m.Si * 2 * C);
    packLinK<<<blocks((size_t)m.Si * 2 * C), 256, 0, STREAM>>>(pack4(roles, 2), Wz, nullptr, m.Si, false);
    bf* rc = bfGet((size_t)T * 2 * C);
    mmBf(toBf(sIn, (size_t)T * m.Si), Wz, rc, T, m.Si, 2 * C);
    zinitFwdBfK<<<blocks(P * C), 256, 0, STREAM>>>(rc, t.ri, t.asym, t.sym, t.ent, t.ti, m.rel.w.w, t.bonds, m.bond.w,
                                                   lmZ, z, T, C);
    return;
  }
#endif
  real *rows = ARENA.get((size_t)T * C), *cols = ARENA.get((size_t)T * C);
  m.z1.forward(sIn, rows, T); m.z2.forward(sIn, cols, T);
  outerSumK<<<blocks(P * C), 256, 0, STREAM>>>(rows, cols, t.bonds, m.bond.w, lmZ, z, T, C);
  m.rel.forward(relOneHot(t), z, P, 1);
}
// dz -> every parameter; dsIn, dlm added when not null
inline void zinitBackward(ZInit& m, const Tokens& t, const real* sIn, const real* dz, real* dsIn, real* dlm) {
  Scratch sc;
  const int T = t.T, C = m.C; size_t P = (size_t)T * T;
#ifndef GRAD_F64
  if (BF16 && T > 0 && m.Si > 0 && (m.Si | C) % 2 == 0) {
    bf* drc = bfGet((size_t)T * 2 * C);
    dim3 gr((unsigned)((C + 31) / 32), (unsigned)T), bl(32, 8);
    pairRowColSumBfK<<<gr, bl, 0, STREAM>>>(dz, drc, T, C, 2 * C, true);
    pairRowColSumBfK<<<gr, bl, 0, STREAM>>>(dz, drc + C, T, C, 2 * C, false);
    const Linear* roles[2] = {&m.z1, &m.z2};
    const bf* sb = toBf(sIn, (size_t)T * m.Si);
    if (m.z1.w.g && m.z2.w.g) {
      Scratch sc2;
      real* dW = ARENA.get((size_t)m.Si * 2 * C);
      mmATBf(sb, drc, dW, T, m.Si, 2 * C, 0.f);
      unpackLinearGrads(roles, 2, dW);
    } else {
      for (int r = 0; r < 2; ++r)
        if (roles[r]->w.g) {
          Scratch sc2;
          bf* dr = bfGet((size_t)T * C);
          GK(cudaMemcpy2DAsync(dr, C * sizeof(bf), drc + r * C, 2 * C * sizeof(bf), C * sizeof(bf), T,
                               cudaMemcpyDeviceToDevice, STREAM));
          mmATBf(sb, dr, roles[r]->w.g, T, m.Si, C);
        }
    }
    if (dsIn) {
      Scratch sc2;
      bf* Wz = bfGet((size_t)m.Si * 2 * C);
      packLinK<<<blocks((size_t)m.Si * 2 * C), 256, 0, STREAM>>>(pack4(roles, 2), Wz, nullptr, m.Si, false);
      mmBTBf(drc, Wz, dsIn, T, m.Si, 2 * C, 1.f);
    }
    if (m.rel.w.g || (t.bonds && m.bond.g)) {
      Scratch sc2;
      const unsigned gy = (unsigned)std::min<size_t>(64, std::max<size_t>(1, (P + 7) / 8));
      real* part = ARENA.get((size_t)gy * 140 * C);
      zinitRelBondBwdK<<<dim3((unsigned)((C + 31) / 32), gy), bl, 0, STREAM>>>(
          dz, t.ri, t.asym, t.sym, t.ent, t.ti, t.bonds, part, T, C);
      if (m.rel.w.g) sumColsStrideK<<<blocks((size_t)139 * C, 32), 256, 0, STREAM>>>(m.rel.w.g, part, (int)gy, 139 * C, 140 * C);
      if (t.bonds && m.bond.g) sumColsStrideK<<<blocks(C, 32), 256, 0, STREAM>>>(m.bond.g, part + (size_t)139 * C, (int)gy, C, 140 * C);
    }
    if (dlm) add(dlm, dz, P * C);
    return;
  }
#endif
  real *dr = ARENA.get((size_t)T * C), *dc = ARENA.get((size_t)T * C);
  pairRowSumK<<<blocks((size_t)T * C), 256, 0, STREAM>>>(dz, dr, T, C, true);
  pairRowSumK<<<blocks((size_t)T * C), 256, 0, STREAM>>>(dz, dc, T, C, false);
  m.z1.backward(sIn, dr, dsIn, T, true);
  m.z2.backward(sIn, dc, dsIn, T, true);
  m.rel.backward(relOneHot(t), dz, nullptr, P);
  if (t.bonds) mmAT(t.bonds, dz, m.bond.g, (int)P, 1, C, 1);
  if (dlm) add(dlm, dz, P * C);
}

// ---------------------------------------------------------------- the recycle and the trunk
struct Trunk {
  std::vector<af3::Pairformer> blocks, lmEnc, coda;
  LayerNorm recNorm;
  Linear recProj, readout;
  Param decay;
  bool parcae = false;
  int C = 0;
};
inline void forEachParam(Trunk& t, int C, int pairFactor, int nBlocks, int nLm, int nCoda, bool parcae,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  t.C = C; t.parcae = parcae;
  auto stack = [&](std::vector<af3::Pairformer>& s, const std::string& pre, int n) {
    s.resize(n);
    for (int k = 0; k < n; ++k)
      af3::forEachParam(s[k], pre + "/" + std::to_string(k), C, 0, 0, 0, 0, 0, pairFactor, 0, false, false, f, false, false, "/");
  };
  stack(t.blocks, "blocks", nBlocks);
  t.recNorm.C = C; f("recycle/norm/scale", t.recNorm.g, C); f("recycle/norm/offset", t.recNorm.b, C);
  t.recProj.K = t.recProj.N = C; t.recProj.hasBias = false; f("recycle/projection", t.recProj.w, (size_t)C * C);
  if (!parcae) return;
  stack(t.lmEnc, "lmEncoder/blocks", nLm);
  stack(t.coda, "coda/blocks", nCoda);
  f("recycle/decay", t.decay, C);
  t.readout.K = t.readout.N = C; t.readout.hasBias = false; f("readout", t.readout.w, (size_t)C * C);
}
struct TrunkRun {
  std::vector<real*> zPrev, zIn;       // [loops]: z before each loop's recycle, the blocks' input
  real *zLast = nullptr, *zRead = nullptr, *mask = nullptr;
  std::vector<void*> zPrevBf, zInBf;
  void *zLastBf = nullptr, *zReadBf = nullptr;
  int n = 0, loops = 0;
  real p = 0;
  uint64_t seed = 0;
  bool bf = false, forwardBf = false;
};
// ef2's dropout draw (trunk.cuh's uniform01), so a seed drops what the port's drops
__device__ __forceinline__ uint64_t dropMix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__device__ __forceinline__ bool dropped(uint64_t seed, uint64_t stream, uint64_t i, float p) {
  return (float)(dropMix64(seed ^ dropMix64(stream * 0x100000001B3ull + i)) >> 40) * (1.f / 16777216.f) < p;
}
// out = dropout(in) (forward), or out += dropout'(in) (backward: in is the output's gradient)
__global__ void dropoutK(const real* in, real* out, size_t n, float p, uint64_t seed, uint64_t stream, bool accumulate) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  real v = dropped(seed, stream, t, p) ? (real)0 : in[t] / (real)(1.f - p);
  if (accumulate) out[t] += v; else out[t] = v;
}
__global__ void decayK(real* z, const real* zPrev, const real* y, const real* a, size_t rows, int C) {   // z = a zPrev + y
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) z[t] = a[t % C] * zPrev[t] + y[t];
}
__global__ void fillR(real* x, real v, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = v;
}
// a stack of pair-only blocks over z in place
// The compression decision and the nested modules' arithmetic can differ for
// unsupported widths. Replay the mode from forward even across a caller's mode switch.
struct ReplayBf {
  bool prev = BF16;
  explicit ReplayBf(bool mode) { BF16 = mode; }
  ~ReplayBf() { BF16 = prev; }
};

#ifndef GRAD_F64
// Round once at each compact checkpoint. A block and its replay must see the
// same residual and the same input to LayerNorm. All compact widths are even.
__global__ void checkpointBfK(float2* __restrict__ live, __nv_bfloat162* __restrict__ save, size_t pairs) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs) return;
  const float2 x = live[i];
  const __nv_bfloat162 v = __floats2bfloat162_rn(x.x, x.y);
  if (save) save[i] = v;
  live[i] = __bfloat1622float2(v);
}
inline void checkpointBf(real* live, bf* save, size_t count) {
  if (count) checkpointBfK<<<blocks(count / 2), 256, 0, STREAM>>>(
      reinterpret_cast<float2*>(live), reinterpret_cast<__nv_bfloat162*>(save), count / 2);
}
#endif

inline void stackForward(std::vector<af3::Pairformer>& s, real* z, const real* mask, int n) {
  for (auto& b : s) {
    Scratch sc;
    af3::pairformerForward(b, {}, z, nullptr, mask, mask, nullptr, nullptr, z, nullptr, n);
#ifndef GRAD_F64
    if (BF16 && b.triOut.C % 2 == 0 && &b != &s.back())
      checkpointBf(z, nullptr, (size_t)n * n * b.triOut.C);
#endif
  }
}
// in: the stack's input; dz: its output's gradient, replaced by its input's
#ifndef GRAD_F64
inline void stackBackwardBf(std::vector<af3::Pairformer>& s, const real* inF, const bf* inBf, real* dz,
                            const real* mask, int n, int C) {
  if (s.empty()) return;
  Scratch sc;
  const size_t P = (size_t)n * n * C, nb = s.size();
  std::vector<bf*> ins(nb, nullptr);
  for (size_t k = 1; k < nb; ++k) ins[k] = bfGet(P);
  if (nb > 1) {
    Scratch fwdSc;
    real *cur = ARENA.get(P), *nxt = nb > 2 ? ARENA.get(P) : cur;
    if (inF) GK(cudaMemcpyAsync(cur, inF, P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    else bfToFK<<<blocks(P), 256, 0, STREAM>>>(inBf, cur, P);
    for (size_t k = 1; k < nb; ++k) {
      {
        Scratch b;
        af3::pairformerForward(s[k - 1], {}, cur, nullptr, mask, mask, nullptr, nullptr, nxt, nullptr, n);
      }
      if (k + 1 < nb) checkpointBf(nxt, ins[k], P);
      else toBf(nxt, ins[k], P);
      std::swap(cur, nxt);
    }
  }
  for (size_t k = nb; k-- > 0;) {
    Scratch b;
    const real* ik = inF;
    if (k > 0) ik = widen(ins[k], P);
    else if (!ik) ik = widen(inBf, P);
    real* po = ARENA.get(P);
    auto bs = af3::pairformerForward(s[k], {}, ik, nullptr, mask, mask, nullptr, nullptr, po, nullptr, n);
    af3::pairformerBackward(s[k], {}, bs, mask, mask, nullptr, dz, nullptr, dz, nullptr, nullptr);
  }
}
__global__ void prodColPartBfK(const bf* __restrict__ a, const float* __restrict__ b, float* __restrict__ part,
                               size_t rows, int C) {
  __shared__ float sh[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, ty = threadIdx.y;
  float acc = 0.f;
  if (c < C) {
    for (size_t r = (size_t)blockIdx.y * 8 + ty; r < rows; r += (size_t)gridDim.y * 8)
      acc += __bfloat162float(a[r * C + c]) * b[r * C + c];
  }
  sh[ty][threadIdx.x] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) acc += sh[y][threadIdx.x];
    part[(size_t)blockIdx.y * C + c] = acc;
  }
}
#endif
inline void stackBackward(std::vector<af3::Pairformer>& s, const real* in, real* dz, const real* mask, int n, int C) {
  if (s.empty()) return;
#ifndef GRAD_F64
  if (BF16 && C % 2 == 0) { stackBackwardBf(s, in, nullptr, dz, mask, n, C); return; }
#endif
  Scratch sc;
  size_t P = (size_t)n * n * C;
  std::vector<real*> ins(s.size());
  ins[0] = const_cast<real*>(in);
  for (size_t k = 1; k < s.size(); ++k) {
    ins[k] = ARENA.get(P);
    Scratch b;
    af3::pairformerForward(s[k - 1], {}, ins[k - 1], nullptr, mask, mask, nullptr, nullptr, ins[k], nullptr, n);
  }
  for (size_t k = s.size(); k-- > 0;) {
    Scratch b;
    real* po = ARENA.get(P);
    auto bs = af3::pairformerForward(s[k], {}, ins[k], nullptr, mask, mask, nullptr, nullptr, po, nullptr, n);
    af3::pairformerBackward(s[k], {}, bs, mask, mask, nullptr, dz, nullptr, dz, nullptr, nullptr);
  }
}
// the parcae injection: inj = lmEncoder(dropout(lmZ)) + zi, and (kept when drop is not null) its input
inline void injection(Trunk& t, const TrunkRun& r, const real* zi, const real* lmZ, int loop, real* inj, real* drop) {
  size_t P = (size_t)r.n * r.n * t.C;
  dropoutK<<<blocks(P), 256, 0, STREAM>>>(lmZ, inj, P, (float)r.p, r.seed, 1000 + loop, false);
  if (drop) GK(cudaMemcpyAsync(drop, inj, P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  stackForward(t.lmEnc, inj, r.mask, r.n);
  add(inj, zi, P);
}
// zi [n, n, C] (z_init), lmZ (the parcae models'; null for the experimental tier), z0 (the parcae models' initial
// state; null: zeros), p and seed the language model's pair dropout -> out [n, n, C], the trunk's pair
inline void trunkForward(Trunk& t, TrunkRun& r, const real* zi, const real* lmZ, const real* z0, int n, int loops,
                         real p, uint64_t seed, real* out) {
  const int C = t.C; size_t rows = (size_t)n * n, P = rows * C;
  r.n = n; r.loops = loops; r.p = p; r.seed = seed; r.bf = false; r.forwardBf = BF16;
  if (t.parcae && !lmZ) { fprintf(stderr, "the parcae recycle needs the language model's pair\n"); exit(1); }
  r.mask = ARENA.get(rows); fillR<<<blocks(rows), 256, 0, STREAM>>>(r.mask, 1, rows);
  r.zPrev.assign(loops, nullptr); r.zIn.assign(loops, nullptr);
  r.zPrevBf.clear(); r.zInBf.clear(); r.zLastBf = r.zReadBf = nullptr;
#ifndef GRAD_F64
  if (BF16 && C % 2 == 0) {
    r.bf = true;
    r.zPrevBf.assign(loops, nullptr); r.zInBf.assign(loops, nullptr);
    bf *zpAll = bfGet((size_t)loops * P), *ziAll = bfGet((size_t)loops * P);
    bf *zLastBf = t.parcae ? bfGet(P) : nullptr, *zReadBf = t.parcae ? bfGet(P) : nullptr;
    for (int l = 0; l < loops; ++l) {
      r.zPrevBf[l] = zpAll + (size_t)l * P;
      r.zInBf[l] = ziAll + (size_t)l * P;
    }
    Scratch runSc;
    real *zCur = z0 ? cloneR(z0, P) : ARENA.zeros(P), *zNext = ARENA.get(P);
    for (int l = 0; l < loops; ++l) {
      checkpointBf(zCur, zpAll + (size_t)l * P, P);
      {
        Scratch sc;
        bf* xn = bfGet(P);
        if (t.parcae) {
          real* inj = ARENA.get(P);
          injection(t, r, zi, lmZ, l, inj, nullptr);
          lnForward(t.recNorm, inj, xn, rows);
          real* y = ARENA.get(P);
          linearFwdBf(t.recProj, xn, y, rows);
          decayK<<<blocks(P), 256, 0, STREAM>>>(zNext, zCur, y, t.decay.w, rows, C);
        } else {
          lnForward(t.recNorm, zCur, xn, rows);
          GK(cudaMemcpyAsync(zNext, zi, P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
          linearFwdBf(t.recProj, xn, zNext, rows, 1.f);
        }
      }
      if (t.blocks.empty()) toBf(zNext, ziAll + (size_t)l * P, P);
      else checkpointBf(zNext, ziAll + (size_t)l * P, P);
      stackForward(t.blocks, zNext, r.mask, n);
      std::swap(zCur, zNext);
    }
    if (!t.parcae) { GK(cudaMemcpyAsync(out, zCur, P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); return; }
    toBf(zCur, zLastBf, P); r.zLastBf = zLastBf;
    linearFwdBf(t.readout, zLastBf, out, rows);
    if (t.coda.empty()) toBf(out, zReadBf, P);
    else checkpointBf(out, zReadBf, P);
    r.zReadBf = zReadBf;
    stackForward(t.coda, out, r.mask, n);
    return;
  }
#endif
  r.zPrev[0] = z0 ? cloneR(z0, P) : ARENA.zeros(P);
  for (int l = 0; l < loops; ++l) {
    r.zIn[l] = ARENA.get(P);
    {
      Scratch sc;
      real *xn = ARENA.get(P);
      if (t.parcae) {
        real* inj = ARENA.get(P);
        injection(t, r, zi, lmZ, l, inj, nullptr);
        lnForward(t.recNorm, inj, xn, (size_t)n * n);
        real* y = ARENA.get(P); t.recProj.forward(xn, y, (size_t)n * n);
        decayK<<<blocks(P), 256, 0, STREAM>>>(r.zIn[l], r.zPrev[l], y, t.decay.w, (size_t)n * n, C);
      } else {
        lnForward(t.recNorm, r.zPrev[l], xn, (size_t)n * n);
        t.recProj.forward(xn, r.zIn[l], (size_t)n * n);
        add(r.zIn[l], zi, P);
      }
    }
    real* zo = ARENA.get(P);
    GK(cudaMemcpyAsync(zo, r.zIn[l], P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    stackForward(t.blocks, zo, r.mask, n);
    if (l + 1 < loops) r.zPrev[l + 1] = zo; else r.zLast = zo;
  }
  if (!t.parcae) { GK(cudaMemcpyAsync(out, r.zLast, P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM)); return; }
  r.zRead = ARENA.get(P); t.readout.forward(r.zLast, r.zRead, (size_t)n * n);
  GK(cudaMemcpyAsync(out, r.zRead, P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  stackForward(t.coda, out, r.mask, n);
}
// sum over rows of a * b, per channel, into g
__global__ void prodColSumK(const real* a, const real* b, real* g, size_t rows, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  real acc = 0;
  for (size_t r = 0; r < rows; ++r) acc += a[r * C + c] * b[r * C + c];
  g[c] += acc;
}
__global__ void scaleRowsK(real* x, const real* a, size_t rows, int C) {   // x[r, c] *= a[c]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) x[t] *= a[t % C];
}
// dout -> every parameter; dzi added; dlmZ and dz0 added when not null
inline void trunkBackward(Trunk& t, const TrunkRun& r, const real* zi, const real* lmZ, const real* dout, real* dzi,
                          real* dlmZ, real* dz0) {
  ReplayBf mode(r.forwardBf);
  Scratch scratch;
  const int n = r.n, C = t.C; size_t rows = (size_t)n * n, P = rows * C;
  real* dz = cloneR(dout, P);
#ifndef GRAD_F64
  if (r.bf) {
    if (t.parcae) {
      stackBackwardBf(t.coda, nullptr, static_cast<const bf*>(r.zReadBf), dz, r.mask, n, C);
      Scratch sc;
      bf* dzb = toBf(dz, P);
      linearBwdBf(t.readout, static_cast<const bf*>(r.zLastBf), dzb, dz, rows);
    }
    for (int l = r.loops; l-- > 0;) {
      stackBackwardBf(t.blocks, nullptr, static_cast<const bf*>(r.zInBf[l]), dz, r.mask, n, C);
      Scratch sc;
      bf *xn = bfGet(P), *dxn = bfGet(P);
      if (t.parcae) {
        real *inj = ARENA.get(P), *drop = ARENA.get(P);
        injection(t, r, zi, lmZ, l, inj, drop);
        LnSave ls = lnForward(t.recNorm, inj, xn, rows);
        if (t.decay.g) {
          const unsigned gy = (unsigned)std::min<size_t>(64, std::max<size_t>(1, (rows + 7) / 8));
          real* part = ARENA.get((size_t)gy * C);
          prodColPartBfK<<<dim3((unsigned)((C + 31) / 32), gy), dim3(32, 8), 0, STREAM>>>(
              static_cast<const bf*>(r.zPrevBf[l]), dz, part, rows, C);
          sumColsK<<<(C + 31) / 32, 256, 0, STREAM>>>(t.decay.g, part, (int)gy, C);
        }
        linearBwdBf(t.recProj, xn, toBf(dz, P), dxn, rows);
        real* dinj = ARENA.get(P);
        lnBackward(t.recNorm, ls, dxn, dinj, rows, false);
        add(dzi, dinj, P);
        stackBackwardBf(t.lmEnc, drop, nullptr, dinj, r.mask, n, C);
        if (dlmZ) dropoutK<<<blocks(P), 256, 0, STREAM>>>(dinj, dlmZ, P, (float)r.p, r.seed, 1000 + l, true);
        scaleRowsK<<<blocks(P), 256, 0, STREAM>>>(dz, t.decay.w, rows, C);
      } else {
        add(dzi, dz, P);
        real* zp = widen(static_cast<const bf*>(r.zPrevBf[l]), P);
        LnSave ls = lnForward(t.recNorm, zp, xn, rows);
        linearBwdBf(t.recProj, xn, toBf(dz, P), dxn, rows);
        lnBackward(t.recNorm, ls, dxn, dz, rows, false);
      }
    }
    if (dz0) add(dz0, dz, P);
    return;
  }
#endif
  if (t.parcae) {
    stackBackward(t.coda, r.zRead, dz, r.mask, n, C);
    real* d = ARENA.get(P); t.readout.backward(r.zLast, dz, d, rows); dz = d;
  }
  for (int l = r.loops; l-- > 0;) {
    stackBackward(t.blocks, r.zIn[l], dz, r.mask, n, C);       // dz: the blocks' input's
    Scratch sc;
    real *xn = ARENA.get(P), *dxn = ARENA.get(P);
    if (t.parcae) {
      real *inj = ARENA.get(P), *drop = ARENA.get(P);
      injection(t, r, zi, lmZ, l, inj, drop);
      LnSave ls = lnForward(t.recNorm, inj, xn, rows);
      if (t.decay.g) prodColSumK<<<blocks(C, 128), 128, 0, STREAM>>>(r.zPrev[l], dz, t.decay.g, rows, C);
      t.recProj.backward(xn, dz, dxn, rows);
      real* dinj = ARENA.get(P);
      lnBackward(t.recNorm, ls, dxn, dinj, rows, false);
      add(dzi, dinj, P);
      stackBackward(t.lmEnc, drop, dinj, r.mask, n, C);
      if (dlmZ) dropoutK<<<blocks(P), 256, 0, STREAM>>>(dinj, dlmZ, P, (float)r.p, r.seed, 1000 + l, true);
      scaleRowsK<<<blocks(P), 256, 0, STREAM>>>(dz, t.decay.w, rows, C);
    } else {
      add(dzi, dz, P);
      LnSave ls = lnForward(t.recNorm, r.zPrev[l], xn, rows);
      t.recProj.backward(xn, dz, dxn, rows);
      lnBackward(t.recNorm, ls, dxn, dz, rows, false);
    }
  }
  if (dz0) add(dz0, dz, P);
}

// ---------------------------------------------------------------- the distogram
struct Distogram { Linear lin; int C = 0, B = 0; };
inline void forEachParam(Distogram& d, int C, int B, const std::function<void(const std::string&, Param&, size_t)>& f) {
  d.C = C; d.B = B; d.lin.K = C; d.lin.N = B; d.lin.hasBias = true;
  f("distogram/weights", d.lin.w, (size_t)C * B); f("distogram/bias", d.lin.b, B);
}
__global__ void symK(const real* z, real* out, int n, int C, bool accumulate) {    // out (+)= z + z^T
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  real v = z[t] + z[((size_t)j * n + i) * C + c];
  if (accumulate) out[t] += v; else out[t] = v;
}
#ifndef GRAD_F64
__global__ void symToBfK(const float* __restrict__ z, bf* __restrict__ out, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C;
  const int i = (int)(ij / n), j = (int)(ij % n);
  out[t] = __float2bfloat16(z[t] + z[((size_t)j * n + i) * C + c]);
}
__global__ void symAddFromBfK(const bf* __restrict__ dzs, float* __restrict__ dz, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C;
  const int i = (int)(ij / n), j = (int)(ij % n);
  dz[t] += __bfloat162float(dzs[t]) + __bfloat162float(dzs[((size_t)j * n + i) * C + c]);
}
#endif
inline void distogramForward(Distogram& d, const real* z, int n, real* logits) {
  Scratch sc;
  size_t rows = (size_t)n * n;
#ifndef GRAD_F64
  if (BF16 && (d.C | d.B) % 2 == 0) {
    bf* zs = bfGet(rows * d.C);
    symToBfK<<<blocks(rows * d.C), 256, 0, STREAM>>>(z, zs, n, d.C);
    linearFwdBf(d.lin, zs, logits, rows);
    return;
  }
#endif
  real* zs = ARENA.get(rows * d.C);
  symK<<<blocks(rows * d.C), 256, 0, STREAM>>>(z, zs, n, d.C, false);
  d.lin.forward(zs, logits, rows);
}
inline void distogramBackward(Distogram& d, const real* z, int n, const real* dlogits, real* dz) {   // dz added
  Scratch sc;
  size_t rows = (size_t)n * n;
#ifndef GRAD_F64
  if (BF16 && (d.C | d.B) % 2 == 0) {
    bf* zs = bfGet(rows * d.C);
    symToBfK<<<blocks(rows * d.C), 256, 0, STREAM>>>(z, zs, n, d.C);
    bf* dzs = bfGet(rows * d.C);
    linearBwdBf(d.lin, zs, toBf(dlogits, rows * d.B), dzs, rows);
    symAddFromBfK<<<blocks(rows * d.C), 256, 0, STREAM>>>(dzs, dz, n, d.C);
    return;
  }
#endif
  real* zs = ARENA.get(rows * d.C);
  symK<<<blocks(rows * d.C), 256, 0, STREAM>>>(z, zs, n, d.C, false);
  real* dzs = ARENA.get(rows * d.C);
  d.lin.backward(zs, dlogits, dzs, rows);
  symK<<<blocks(rows * d.C), 256, 0, STREAM>>>(dzs, dz, n, d.C, true);
}


// ---------------------------------------------------------------- the inputs embedder
// s_inputs [T, Si] = [pool(relu(stack(c0) @ toToken)) | aatype | profile | deletion mean], c0 = LN(features @ linear)
// (ef2's inputsEmbedder; the stack is ef2atom.cuh's, windowed as the port's INPUTS_HALF_WINDOW)
struct InputsEmbedder {
  Linear lin, toToken;
  LayerNorm norm;
  SwaStack stack;
  int F = 0, Ca = 0, Ct = 0, K = 0, Si = 0;
};
inline void forEachParam(InputsEmbedder& e, int F, int Ca, int hidden, int nb, int Ct, int K, int hw,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  e.F = F; e.Ca = Ca; e.Ct = Ct; e.K = K; e.Si = Ct + 2 * K + 1;
  e.lin.K = F; e.lin.N = Ca; e.lin.hasBias = false; f("atom/linear", e.lin.w, (size_t)F * Ca);
  e.norm.C = Ca; f("atom/norm/scale", e.norm.g, Ca); f("atom/norm/offset", e.norm.b, Ca);
  e.stack.C = Ca; e.stack.hidden = hidden; e.stack.hw = hw;
  forEachParam(e.stack, "atom", nb, f);
  e.toToken.K = Ca; e.toToken.N = Ct; e.toToken.hasBias = false; f("atom/toToken", e.toToken.w, (size_t)Ca * Ct);
}
struct InputsBatch {
  AtomLayout L;
  const real* feat;                     // [A, F] atom features
  const int *tokStart, *tokAtoms;       // each token's valid atoms (CSR)
  const real *aatype, *profile, *delMean;   // [T, K], [T, K] and [T] (profile null: the experimental tier's zeros)
  int T;
};
struct InputsSave { real *pre, *c0, *x, *tokPre; LnSave ln; SwaRun run; };
__global__ void inputsTailK(const real* pooled, const real* aatype, const real* profile, const real* delMean, real* out,
                            int T, int Ct, int K) {
  const int Si = Ct + 2 * K + 1;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * Si) return;
  int token = (int)(t / Si), f = (int)(t % Si);
  real v;
  if (f < Ct) v = pooled[(size_t)token * Ct + f];
  else if ((f -= Ct) < K) v = aatype[(size_t)token * K + f];
  else if (!profile) v = 0;
  else v = f < 2 * K ? profile[(size_t)token * K + f - K] : delMean[token];
  out[t] = v;
}
__global__ void colsK(const real* x, int ld, real* out, size_t rows, int C) {   // out = x[:, :C]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) out[t] = x[(t / C) * ld + t % C];
}
inline InputsSave inputsForward(InputsEmbedder& e, const InputsBatch& b, real* sIn) {
  InputsSave s{};
  const int A = b.L.A; const size_t AC = (size_t)A * e.Ca, AT = (size_t)A * e.Ct;
  s.pre = ARENA.get(AC); e.lin.forward(b.feat, s.pre, A);
  s.c0 = ARENA.get(AC); s.ln = lnForward(e.norm, s.pre, s.c0, A);
  s.x = ARENA.get(AC); swaStackForward(e.stack, b.L, s.c0, s.c0, s.x, s.run);
  s.tokPre = ARENA.get(AT); e.toToken.forward(s.x, s.tokPre, A);
  Scratch sc;
  real* tok = ARENA.get(AT); reluK<<<blocks(AT), 256, 0, STREAM>>>(tok, s.tokPre, AT);
  real* pooled = ARENA.get((size_t)b.T * e.Ct);
  poolK<<<blocks((size_t)b.T * e.Ct), 256, 0, STREAM>>>(tok, b.tokStart, b.tokAtoms, pooled, b.T, e.Ct);
  inputsTailK<<<blocks((size_t)b.T * e.Si), 256, 0, STREAM>>>(pooled, b.aatype, b.profile, b.delMean, sIn, b.T, e.Ct, e.K);
  return s;
}
// dsIn [T, Si] -> every parameter (the tail is input; the features take no gradient)
inline void inputsBackward(InputsEmbedder& e, const InputsBatch& b, const InputsSave& s, const real* dsIn) {
  Scratch sc;
  const int A = b.L.A; const size_t AC = (size_t)A * e.Ca, AT = (size_t)A * e.Ct;
  real* dp = ARENA.get((size_t)b.T * e.Ct);
  colsK<<<blocks((size_t)b.T * e.Ct), 256, 0, STREAM>>>(dsIn, e.Si, dp, b.T, e.Ct);
  real* dtok = ARENA.zeros(AT);
  poolBwdK<<<blocks((size_t)b.T * e.Ct), 256, 0, STREAM>>>(dp, b.tokStart, b.tokAtoms, dtok, b.T, e.Ct);
  reluBwdK<<<blocks(AT), 256, 0, STREAM>>>(dtok, s.tokPre, AT);
  real* dx = ARENA.get(AC); e.toToken.backward(s.x, dtok, dx, A);
  real* dc0 = ARENA.zeros(AC); real* dxIn = ARENA.get(AC);
  swaStackBackward(e.stack, b.L, s.c0, s.run, dx, dxIn, dc0);
  add(dc0, dxIn, AC);                                   // (the stack's input is c0 too)
  real* dpre = ARENA.get(AC); lnBackward(e.norm, s.ln, dc0, dpre, A, false);
  e.lin.backward(b.feat, dpre, nullptr, A);
}


// ---------------------------------------------------------------- the full ESMFold2's MSA encoder (over z_init, in place)
//   m = embed([one-hot(33) * mask | has_deletion | (pi/2) atan(d / 3)]) + projectInputs(s_inputs)[token]
//   per block:  pair += OPM(m) (Wout(outer) + b over max(count, 1));  (not the last) m += PWA(m, pair), m += T(m);
//               pair = the pair-only block (pair)
// Saved: each block's m and pair; a block's forward is replayed before its backward (ef2's msa.cuh).
struct MsaEncoder {
  struct Block { Opm opm; af3::Pwa pwa; af3::GatedTransition tr; af3::Pairformer pair; bool hasPwa = false; };
  Linear project;
  Param embed;                         // [35, Cm]
  std::vector<Block> blocks;
  int Cm = 0, C = 0;
};
inline void forEachParam(MsaEncoder& e, int Si, int Cm, int C, int H, int D, int Hh, int nb, int pairFactor, int msaFactor,
                         const std::function<void(const std::string&, Param&, size_t)>& f, const std::function<bool(const std::string&)>& has) {
  e.Cm = Cm; e.C = C;
  auto ln = [&](const std::string& n, LayerNorm& l, int Cc, const std::string& sc = "Scale", const std::string& of = "Offset") {
    l.C = Cc; f(n + sc, l.g, Cc); f(n + of, l.b, Cc);
  };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; f(n, l.w, (size_t)K * N); };
  lin("msaEncoder/projectInputs", e.project, Si, Cm);
  f("msaEncoder/embed", e.embed, (size_t)35 * Cm);
  e.blocks.resize(nb);
  for (int b = 0; b < nb; ++b) {
    MsaEncoder::Block& k = e.blocks[b];
    const std::string B = "msaEncoder/blocks/" + std::to_string(b) + "/";
    Opm& o = k.opm;
    o.C = Cm; o.O = Hh; o.Cz = C; o.fused = true; o.clampCount = true;
    ln(B + "outerProductMean/norm", o.ln, Cm);
    lin(B + "outerProductMean/projection", o.proj, Cm, 2 * Hh);
    f(B + "outerProductMean/output", o.wo, (size_t)Hh * Hh * C);
    f(B + "outerProductMean/outputBias", o.bo, C);
    k.hasPwa = has(B + "pairWeightedAveraging/value");
    if (k.hasPwa) {
      af3::Pwa& a = k.pwa;
      a.Cm = Cm; a.Cz = C; a.H = H; a.D = D; a.noKeyMask = true;
      ln(B + "pairWeightedAveraging/norm", a.ln, Cm);
      ln(B + "pairWeightedAveraging/pairNorm", a.pn, C);
      lin(B + "pairWeightedAveraging/pairLogits", a.logits, C, H);
      lin(B + "pairWeightedAveraging/value", a.v, Cm, H * D);
      lin(B + "pairWeightedAveraging/gate", a.gate, Cm, H * D);
      lin(B + "pairWeightedAveraging/output", a.out, H * D, Cm);
      k.tr.C = Cm; k.tr.F = Cm * msaFactor;
      ln(B + "msaTransition/inputLayerNorm", k.tr.ln, Cm);
      lin(B + "msaTransition/transition1", k.tr.t1, Cm, 2 * Cm * msaFactor);
      lin(B + "msaTransition/transition2", k.tr.t2, Cm * msaFactor, Cm);
    }
    af3::forEachParam(k.pair, "msaEncoder/blocks/" + std::to_string(b), C, 0, 0, 0, 0, 0, pairFactor, 0, false, false, f, false, false, "/");
  }
}
struct MsaBatch { const int* rows; const real* del; const real* mask; int S, T; };   // [S, T] each
struct MsaEncRun { std::vector<real*> ms, pairs; std::vector<void*> msBf, pairsBf; real* ones = nullptr; bool bf = false, forwardBf = false; };
#ifndef GRAD_F64
// Conflict-free shared fixed-point accumulation of dE [35, Cm] in one streaming pass over dm (deterministic)
__global__ void msaEmbedBwd2DK(const int* __restrict__ rows, const float* __restrict__ del, const float* __restrict__ mask,
                               const float* __restrict__ dm, float* __restrict__ part, size_t count, int C) {
  __shared__ unsigned long long sh[35][32];
  const int tid = threadIdx.y * 32 + threadIdx.x;
  for (int i = tid; i < 35 * 32; i += 256) sh[i / 32][i % 32] = 0ull;
  __syncthreads();
  const int tx = threadIdx.x, c = (int)blockIdx.x * 32 + tx;
  if (c < C) {
    for (size_t r = (size_t)blockIdx.y * 8 + threadIdx.y; r < count; r += (size_t)gridDim.y * 8) {
      const float d = del[r], g = dm[r * C + c];
      const unsigned long long gf = (unsigned long long)__double2ll_rn((double)g * FIXED_GRAD);
      const int k = rows[r];
      if (k >= 0 && k < 33 && mask[r] > 0.f) atomicAdd(&sh[k][tx], gf);
      if (d > 0.f) atomicAdd(&sh[33][tx], gf);
      const float a = 1.57079632679489662f * atanf(d * (1.f / 3.f)) * g;
      atomicAdd(&sh[34][tx], (unsigned long long)__double2ll_rn((double)a * FIXED_GRAD));
    }
  }
  __syncthreads();
  if (c < C) {
    float* dst = part + (size_t)blockIdx.y * 35 * C + c;
    for (int k = threadIdx.y; k < 35; k += 8) dst[(size_t)k * C] = (float)((double)(long long)sh[k][tx] / FIXED_GRAD);
  }
}
__global__ void sumRowsOverSBfK(const float* __restrict__ dm, bf* __restrict__ out, int S, int T, int C) {
  __shared__ float part[8][32];
  const int c = (int)blockIdx.x * 32 + threadIdx.x, tok = (int)blockIdx.y, ty = threadIdx.y;
  float acc = 0.f;
  if (c < C) {
    for (int s = ty; s < S; s += 8) acc += dm[((size_t)s * T + tok) * C + c];
  }
  part[ty][threadIdx.x] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) acc += part[y][threadIdx.x];
    out[(size_t)tok * C + c] = __float2bfloat16(acc);
  }
}
#endif
__global__ void msaEmbedK(const int* rows, const real* del, const real* mask, const real* E, const real* fromInputs, real* m,
                          size_t count, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % T);
  real d = del[row];
  real v = mask[row] > 0 ? E[(size_t)rows[row] * C + c] : (real)0;
  if (d > 0) v += E[(size_t)33 * C + c];
  v += (real)1.57079632679489662 * atan(d / 3) * E[(size_t)34 * C + c];
  m[t] = v + fromInputs[(size_t)token * C + c];
}
// dE [35, C] += ..., one thread per (k, c) over the rows; dfi [T, C] = sum over the alignment's rows
__global__ void msaEmbedBwdK(const int* rows, const real* del, const real* mask, const real* dm, real* dE, size_t count, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)35 * C) return;
  int k = (int)(t / C), c = (int)(t % C);
  real acc = 0;
  for (size_t r = 0; r < count; ++r) {
    real d = del[r], g = dm[r * C + c];
    if (k < 33) { if (rows[r] == k && mask[r] > 0) acc += g; }
    else if (k == 33) { if (d > 0) acc += g; }
    else acc += (real)1.57079632679489662 * atan(d / 3) * g;
  }
  dE[t] += acc;
}
__global__ void sumRowsOverSK(const real* dm, real* out, int S, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  real acc = 0;
  for (int s = 0; s < S; ++s) acc += dm[(size_t)s * T * C + t];
  out[t] = acc;
}
struct MsaBlockSave { OpmSave opm; af3::PwaSave pwa; af3::GtSave tr; af3::PairformerSave pb; real *p1, *m1; };
inline MsaBlockSave msaBlockForward(MsaEncoder::Block& k, const MsaBatch& b, const real* ones, const real* m, const real* pair,
                                    real* mOut, real* pairOut, int Cm, int C) {
  const size_t R = (size_t)b.S * b.T, P = (size_t)b.T * b.T;
  MsaBlockSave s{};
  s.p1 = cloneR(pair, P * C);
  s.opm = opmForward(k.opm, m, b.mask, s.p1, b.S, b.T);
  if (k.hasPwa) {
    s.m1 = cloneR(m, R * Cm);
    s.pwa = af3::pwaForward(k.pwa, m, b.mask, nullptr, s.p1, s.m1, b.S, b.T);
    GK(cudaMemcpyAsync(mOut, s.m1, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.tr = af3::gtForward(k.tr, s.m1, mOut, R, 1);
  } else if (mOut != m) GK(cudaMemcpyAsync(mOut, m, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.pb = af3::pairformerForward(k.pair, {}, s.p1, nullptr, ones, ones, nullptr, nullptr, pairOut, nullptr, b.T);
  return s;
}
// sIn [T, Si], z [T, T, C] (z_init) -> z replaced by the encoder's pair
inline void msaEncForward(MsaEncoder& e, const MsaBatch& b, MsaEncRun& r, const real* sIn, real* z) {
  const size_t R = (size_t)b.S * b.T, P = (size_t)b.T * b.T;
  const int Cm = e.Cm, C = e.C, nb = (int)e.blocks.size();
  r.bf = false; r.forwardBf = BF16;
  r.ones = ARENA.get(P); fillR<<<blocks(P), 256, 0, STREAM>>>(r.ones, 1, P);
  r.ms.assign(nb + 1, nullptr); r.pairs.assign(nb, nullptr);
  r.msBf.clear(); r.pairsBf.clear();
#ifndef GRAD_F64
  if (BF16 && b.T > 0 && b.S > 0 && (Cm | C | e.project.K) % 2 == 0) {
    r.bf = true;
    r.msBf.assign(nb + 1, nullptr); r.pairsBf.assign(nb, nullptr);
    int nMsaSaves = 1;
    for (int k = 0; k < nb; ++k) nMsaSaves += e.blocks[k].hasPwa;
    bf* mAll = bfGet((size_t)nMsaSaves * R * Cm);
    bf* pAll = nb > 0 ? bfGet((size_t)nb * P * C) : nullptr;
    r.msBf[0] = mAll;
    int mAt = 1;
    for (int k = 0; k < nb; ++k) {
      r.pairsBf[k] = pAll + (size_t)k * P * C;
      r.msBf[k + 1] = e.blocks[k].hasPwa ? mAll + (size_t)(mAt++) * R * Cm : r.msBf[k];
    }
    Scratch runSc;
    real *mCur = ARENA.get(R * Cm), *mNext = ARENA.get(R * Cm);
    {
      Scratch sc;
      real* fi = ARENA.get((size_t)b.T * Cm);
      linearFwdBf(e.project, toBf(sIn, (size_t)b.T * e.project.K), fi, b.T);
      msaEmbedK<<<blocks(R * Cm), 256, 0, STREAM>>>(b.rows, b.del, b.mask, e.embed.w, fi, mCur, R, b.T, Cm);
    }
    checkpointBf(mCur, static_cast<bf*>(r.msBf[0]), R * Cm);
    for (int k = 0; k < nb; ++k) {
      MsaEncoder::Block& bk = e.blocks[k];
      checkpointBf(z, static_cast<bf*>(r.pairsBf[k]), P * C);
      {
        Scratch sc;
        opmForward(bk.opm, mCur, b.mask, z, b.S, b.T);
        if (bk.hasPwa) {
          real* m1 = cloneR(mCur, R * Cm);
          af3::pwaForward(bk.pwa, mCur, b.mask, nullptr, z, m1, b.S, b.T);
          GK(cudaMemcpyAsync(mNext, m1, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
          af3::gtForward(bk.tr, m1, mNext, R, 1);
        }
        af3::pairformerForward(bk.pair, {}, z, nullptr, r.ones, r.ones, nullptr, nullptr, z, nullptr, b.T);
      }
      if (bk.hasPwa) {
        std::swap(mCur, mNext);
        checkpointBf(mCur, static_cast<bf*>(r.msBf[k + 1]), R * Cm);
      }
    }
    return;
  }
#endif
  r.ms[0] = ARENA.get(R * Cm);
  {
    Scratch sc;
    real* fi = ARENA.get((size_t)b.T * Cm); e.project.forward(sIn, fi, b.T);
    msaEmbedK<<<blocks(R * Cm), 256, 0, STREAM>>>(b.rows, b.del, b.mask, e.embed.w, fi, r.ms[0], R, b.T, Cm);
  }
  for (int k = 0; k < nb; ++k) {
    r.pairs[k] = cloneR(z, P * C);
    r.ms[k + 1] = e.blocks[k].hasPwa ? ARENA.get(R * Cm) : r.ms[k];
    Scratch sc;
    msaBlockForward(e.blocks[k], b, r.ones, r.ms[k], r.pairs[k], r.ms[k + 1], z, Cm, C);
  }
}
// dz: the encoder's pair's gradient, replaced by z_init's; dsIn added
inline void msaEncBackward(MsaEncoder& e, const MsaBatch& b, const MsaEncRun& r, const real* sIn, real* dz, real* dsIn) {
  ReplayBf mode(r.forwardBf);
  Scratch scratch;
  const size_t R = (size_t)b.S * b.T, P = (size_t)b.T * b.T;
  const int Cm = e.Cm, C = e.C, nb = (int)e.blocks.size();
  real* dm = ARENA.zeros(R * Cm);
  for (int k = nb; k-- > 0;) {
    Scratch sc;
    MsaEncoder::Block& bk = e.blocks[k];
    const real *mk = r.ms[k], *pk = r.pairs[k];
#ifndef GRAD_F64
    if (r.bf) {
      mk = widen(static_cast<const bf*>(r.msBf[k]), R * Cm);
      pk = widen(static_cast<const bf*>(r.pairsBf[k]), P * C);
    }
#endif
    real *mo = ARENA.get(R * Cm), *po = ARENA.get(P * C);
    MsaBlockSave s = msaBlockForward(bk, b, r.ones, mk, pk, mo, po, Cm, C);
    af3::pairformerBackward(bk.pair, {}, s.pb, r.ones, r.ones, nullptr, dz, nullptr, dz, nullptr, nullptr);
    if (bk.hasPwa) {
      { Scratch t; real* du = cloneR(dm, R * Cm); af3::gtBackward(bk.tr, s.tr, du, dm); }
      { Scratch t; real* du = cloneR(dm, R * Cm); af3::pwaBackward(bk.pwa, s.pwa, b.mask, du, dm, dz); }
    }
    opmBackward(bk.opm, s.opm, b.mask, dz, dm);
  }
#ifndef GRAD_F64
  if (r.bf) {
    if (e.embed.g) {
      const unsigned gy = (unsigned)std::min<size_t>(64, std::max<size_t>(1, (R + 7) / 8));
      real* part = ARENA.get((size_t)gy * 35 * Cm);
      msaEmbedBwd2DK<<<dim3((unsigned)((Cm + 31) / 32), gy), dim3(32, 8), 0, STREAM>>>(
          b.rows, b.del, b.mask, dm, part, R, Cm);
      sumColsK<<<blocks((size_t)35 * Cm, 32), 256, 0, STREAM>>>(e.embed.g, part, (int)gy, 35 * Cm);
    }
    bf* dfi = bfGet((size_t)b.T * Cm);
    sumRowsOverSBfK<<<dim3((unsigned)((Cm + 31) / 32), (unsigned)b.T), dim3(32, 8), 0, STREAM>>>(dm, dfi, b.S, b.T, Cm);
    linearBwdBf(e.project, toBf(sIn, (size_t)b.T * e.project.K), dfi, dsIn, b.T, true);
    return;
  }
#endif
  if (e.embed.g) msaEmbedBwdK<<<blocks((size_t)35 * Cm), 256, 0, STREAM>>>(b.rows, b.del, b.mask, dm, e.embed.g, R, Cm);
  real* dfi = ARENA.get((size_t)b.T * Cm);
  sumRowsOverSK<<<blocks((size_t)b.T * Cm), 256, 0, STREAM>>>(dm, dfi, b.S, b.T, Cm);
  e.project.backward(sIn, dfi, dsIn, b.T, true);
}

}  // namespace ef2
}  // namespace grad
