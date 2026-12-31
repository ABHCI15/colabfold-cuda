// AlphaFold 2's structure module for training: the eight shared-weight fold iterations (invariant point attention,
// the transition, the backbone update, the dropout) and the side chain of each (the angles of every iteration, the
// atoms and the eight group frames of the last), forward with saves and backward into every parameter, the single and
// pair representations - what FAPE, the side-chain and the torsion losses need (grad/af2loss.h).
// af2/src/structure.cuh's structureModule() is what the forward is held to (af3-any-model's folding.py:
// FoldIteration, InvariantPointAttention, MultiRigidSidechain). A rigid is 12 numbers: the rotation row-major, then
// the translation (nanometres inside the module; the outputs scale it by positionScale).
//
// Linear-size saves are contiguous for batched parameter gradients and a single
// side-chain pass. By default only one [L,H,L] attention plane is stored. Set
// SmRun::keepAttention before smForward to spend N planes and avoid replay.
// stopRotGradient: AlphaFold 2 stops the rotation's gradient between iterations (folding.py's FoldIteration stops the
// quaternion, from which the next iteration rebuilds its rotation; the traj and the side chain read the affine before
// the stop); af3-any-model's folding.py, which the port follows, does not (the stop_gradient there is commented out) -
// off by default, on to train. grad/af2sm_oracle.py holds it to DeepMind's own module.
#pragma once
#include "ops.cuh"
#include <climits>

namespace grad {
namespace af2 {

// ---------------------------------------------------------------- rigid helpers (rotation row-major, then t)
__device__ inline void rApply(const real* r, const real* p, real* o) {
  for (int a = 0; a < 3; ++a) o[a] = r[a * 3] * p[0] + r[a * 3 + 1] * p[1] + r[a * 3 + 2] * p[2] + r[9 + a];
}
__device__ inline void rCompose(const real* A, const real* B, real* C) {        // A @ B
  real R[9], t[3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) R[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
  rApply(A, B + 9, t);
  for (int k = 0; k < 9; ++k) C[k] = R[k];
  for (int k = 0; k < 3; ++k) C[9 + k] = t[k];
}
// C = A @ B: dC -> dA, dB (added)
__device__ inline void rComposeBwd(const real* A, const real* B, const real* dC, real* dA, real* dB) {
  // CR = AR BR, Ct = AR Bt + At
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      real s = 0, u = 0;
      for (int k = 0; k < 3; ++k) { s += dC[i * 3 + k] * B[j * 3 + k]; u += A[k * 3 + i] * dC[k * 3 + j]; }
      dA[i * 3 + j] += s + dC[9 + i] * B[9 + j];
      dB[i * 3 + j] += u;
    }
  for (int i = 0; i < 3; ++i) {
    dA[9 + i] += dC[9 + i];
    real u = 0; for (int k = 0; k < 3; ++k) u += A[k * 3 + i] * dC[9 + k];
    dB[9 + i] += u;
  }
}
__global__ void identityRigidK(real* r, int L) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L) return;
  for (int k = 0; k < 12; ++k) r[i * 12 + k] = (k == 0 || k == 4 || k == 8) ? 1 : 0;
}

// ---------------------------------------------------------------- tiled 2D transpose & packed IPA projections
// [R, C] -> [C, R], 1D grid so R may exceed 65535 * 32
__global__ void smTranspose2DK(const real* __restrict__ in, real* __restrict__ out, size_t R, size_t C) {
  __shared__ real tile[32][33];
  size_t ntx = (C + 31) / 32;
  size_t bx = blockIdx.x % ntx, by = blockIdx.x / ntx;
  size_t c0 = bx * 32, r0 = by * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  for (int y = ty; y < 32; y += 8) {
    size_t r = r0 + y, c = c0 + tx;
    tile[y][tx] = (r < R && c < C) ? in[r * C + c] : (real)0;
  }
  __syncthreads();
  for (int y = ty; y < 32; y += 8) {
    size_t c = c0 + y, r = r0 + tx;
    if (c < C && r < R) out[c * R + r] = tile[tx][y];
  }
}
inline void smTranspose2D(const real* in, real* out, size_t R, size_t C) {
  if (!R || !C) return;
  size_t tiles = ((R + 31) / 32) * ((C + 31) / 32);
  smTranspose2DK<<<(unsigned)tiles, dim3(32, 8), 0, STREAM>>>(in, out, R, C);
}

// six IPA input projections [qs | ks | vs | qp | kp | vp] packed side by side into [K, Wipa]
struct IpaPack6 {
  const real* w[6];
  const real* b[6];
  real* wg[6];
  real* bg[6];
  int off[7];
  bool trans[6];
};
__global__ void packIpaWeightsK(IpaPack6 p, real* __restrict__ W, real* __restrict__ B, int K) {
  int Nt = p.off[6];
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)Nt) {
    int c = (int)i, r = 0;
    while (c >= p.off[r + 1]) ++r;
    B[c] = p.b[r][c - p.off[r]];
  }
  if (i >= (size_t)K * Nt) return;
  int col = (int)(i % Nt), k = (int)(i / Nt), r = 0;
  while (col >= p.off[r + 1]) ++r;
  int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  W[i] = p.w[r][p.trans[r] ? (size_t)j * K + k : (size_t)k * N + j];
}
__global__ void unpackIpaGradsK(IpaPack6 p, const real* __restrict__ dW, const real* __restrict__ dB, int K) {
  int Nt = p.off[6];
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (dB && i < (size_t)Nt) {
    int c = (int)i, r = 0;
    while (c >= p.off[r + 1]) ++r;
    if (p.bg[r]) p.bg[r][c - p.off[r]] += dB[c];
  }
  if (!dW || i >= (size_t)K * Nt) return;
  int col = (int)(i % Nt), k = (int)(i / Nt), r = 0;
  while (col >= p.off[r + 1]) ++r;
  int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  if (p.wg[r]) p.wg[r][p.trans[r] ? (size_t)j * K + k : (size_t)k * N + j] += dW[i];
}

// ---------------------------------------------------------------- IPA kernels
// one block a residue: unpack proj [L, Wipa] + bIpa -> head-major qs, ks [H, L, Cs], qg, kg [H, L, 3Pq],
// V [H, L, Cs + 3Pv], and local bias-added points pts [L, 2 Wqp + Wvp] saved for the backward
__global__ void ipaUnpackToGlobalK(const real* __restrict__ proj, const real* __restrict__ bIpa,
                                   const real* __restrict__ rig, real* __restrict__ qs, real* __restrict__ ks,
                                   real* __restrict__ qg, real* __restrict__ kg, real* __restrict__ V,
                                   real* __restrict__ pts, int L, int H, int Cs, int Pq, int Pv) {
  __shared__ real sR[12];
  int i = blockIdx.x;
  if (i >= L) return;
  if (threadIdx.x < 12) sR[threadIdx.x] = rig[i * 12 + threadIdx.x];
  __syncthreads();
  const int Ws = H * Cs, Wqp = H * 3 * Pq, Wvp = H * 3 * Pv, Wipa = 3 * Ws + 2 * Wqp + Wvp, Wpts = 2 * Wqp + Wvp;
  const int J = Cs + 3 * Pv;
  const real qScale = sqrt((real)1 / Cs);
  const real* row = proj + (size_t)i * Wipa;
  real* prow = pts + (size_t)i * Wpts;
  for (int idx = threadIdx.x; idx < 3 * Ws; idx += blockDim.x) {
    real v = row[idx] + bIpa[idx];
    if (idx < Ws) {
      int h = idx / Cs, c = idx - h * Cs;
      qs[((size_t)h * L + i) * Cs + c] = v * qScale;
    } else if (idx < 2 * Ws) {
      int u = idx - Ws, h = u / Cs, c = u - h * Cs;
      ks[((size_t)h * L + i) * Cs + c] = v;
    } else {
      int u = idx - 2 * Ws, h = u / Cs, c = u - h * Cs;
      V[((size_t)h * L + i) * J + c] = v;
    }
  }
  const int nPts = H * (2 * Pq + Pv);
  for (int idx = threadIdx.x; idx < nPts; idx += blockDim.x) {
    if (idx < H * Pq) {
      int h = idx / Pq, p = idx - h * Pq, off = h * 3 * Pq, boff = 3 * Ws + off;
      real l[3] = {row[boff + p] + bIpa[boff + p], row[boff + Pq + p] + bIpa[boff + Pq + p],
                   row[boff + 2 * Pq + p] + bIpa[boff + 2 * Pq + p]}, g[3];
      prow[off + p] = l[0]; prow[off + Pq + p] = l[1]; prow[off + 2 * Pq + p] = l[2];
      rApply(sR, l, g);
      real* dst = qg + ((size_t)h * L + i) * (3 * Pq) + p * 3;
      dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2];
    } else if (idx < 2 * H * Pq) {
      int u = idx - H * Pq, h = u / Pq, p = u - h * Pq, off = h * 3 * Pq, boff = 3 * Ws + Wqp + off;
      real l[3] = {row[boff + p] + bIpa[boff + p], row[boff + Pq + p] + bIpa[boff + Pq + p],
                   row[boff + 2 * Pq + p] + bIpa[boff + 2 * Pq + p]}, g[3];
      prow[Wqp + off + p] = l[0]; prow[Wqp + off + Pq + p] = l[1]; prow[Wqp + off + 2 * Pq + p] = l[2];
      rApply(sR, l, g);
      real* dst = kg + ((size_t)h * L + i) * (3 * Pq) + p * 3;
      dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2];
    } else {
      int u = idx - 2 * H * Pq, h = u / Pv, p = u - h * Pv, off = h * 3 * Pv, boff = 3 * Ws + 2 * Wqp + off;
      real l[3] = {row[boff + p] + bIpa[boff + p], row[boff + Pv + p] + bIpa[boff + Pv + p],
                   row[boff + 2 * Pv + p] + bIpa[boff + 2 * Pv + p]}, g[3];
      prow[2 * Wqp + off + p] = l[0]; prow[2 * Wqp + off + Pv + p] = l[1]; prow[2 * Wqp + off + 2 * Pv + p] = l[2];
      rApply(sR, l, g);
      real* dst = V + ((size_t)h * L + i) * J + Cs + p * 3;
      dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2];
    }
  }
}

// one block (128 threads, 4 warps) a residue: dqs (already scaled), dks, dqg, dkg, dV -> dproj [L, Wipa] (written)
// and drig [L, 12] (added without atomics; zeroRot clears the rotation gradient when stopping it between iterations)
__global__ void ipaPackGradBwdK(const real* __restrict__ pts, const real* __restrict__ rig,
                                const real* __restrict__ dqs, const real* __restrict__ dks,
                                const real* __restrict__ dqg, const real* __restrict__ dkg,
                                const real* __restrict__ dV, real* __restrict__ dproj, real* __restrict__ drig,
                                int L, int H, int Cs, int Pq, int Pv, bool zeroRot) {
  __shared__ real sR[12];
  __shared__ real sDr[4][12];
  int i = blockIdx.x;
  if (i >= L) return;
  if (threadIdx.x < 12) sR[threadIdx.x] = rig[i * 12 + threadIdx.x];
  __syncthreads();
  const int Ws = H * Cs, Wqp = H * 3 * Pq, Wvp = H * 3 * Pv, Wipa = 3 * Ws + 2 * Wqp + Wvp, Wpts = 2 * Wqp + Wvp;
  const int J = Cs + 3 * Pv;
  real* drow = dproj + (size_t)i * Wipa;
  const real* prow = pts + (size_t)i * Wpts;
  for (int idx = threadIdx.x; idx < 3 * Ws; idx += 128) {
    if (idx < Ws) {
      int h = idx / Cs, c = idx - h * Cs;
      drow[idx] = dqs[((size_t)h * L + i) * Cs + c];
    } else if (idx < 2 * Ws) {
      int u = idx - Ws, h = u / Cs, c = u - h * Cs;
      drow[idx] = dks[((size_t)h * L + i) * Cs + c];
    } else {
      int u = idx - 2 * Ws, h = u / Cs, c = u - h * Cs;
      drow[idx] = dV[((size_t)h * L + i) * J + c];
    }
  }
  real dr[12] = {0};
  const int nPts = H * (2 * Pq + Pv);
  for (int idx = threadIdx.x; idx < nPts; idx += 128) {
    real l[3], d[3];
    int boff, P;
    if (idx < H * Pq) {
      int h = idx / Pq, p = idx - h * Pq, off = h * 3 * Pq;
      P = Pq; boff = 3 * Ws + off + p;
      l[0] = prow[off + p]; l[1] = prow[off + Pq + p]; l[2] = prow[off + 2 * Pq + p];
      const real* g = dqg + ((size_t)h * L + i) * (3 * Pq) + p * 3;
      d[0] = g[0]; d[1] = g[1]; d[2] = g[2];
    } else if (idx < 2 * H * Pq) {
      int u = idx - H * Pq, h = u / Pq, p = u - h * Pq, off = h * 3 * Pq;
      P = Pq; boff = 3 * Ws + Wqp + off + p;
      l[0] = prow[Wqp + off + p]; l[1] = prow[Wqp + off + Pq + p]; l[2] = prow[Wqp + off + 2 * Pq + p];
      const real* g = dkg + ((size_t)h * L + i) * (3 * Pq) + p * 3;
      d[0] = g[0]; d[1] = g[1]; d[2] = g[2];
    } else {
      int u = idx - 2 * H * Pq, h = u / Pv, p = u - h * Pv, off = h * 3 * Pv;
      P = Pv; boff = 3 * Ws + 2 * Wqp + off + p;
      l[0] = prow[2 * Wqp + off + p]; l[1] = prow[2 * Wqp + off + Pv + p]; l[2] = prow[2 * Wqp + off + 2 * Pv + p];
      const real* g = dV + ((size_t)h * L + i) * J + Cs + p * 3;
      d[0] = g[0]; d[1] = g[1]; d[2] = g[2];
    }
    for (int a = 0; a < 3; ++a) drow[boff + a * P] = sR[a] * d[0] + sR[3 + a] * d[1] + sR[6 + a] * d[2];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) dr[a * 3 + b] += d[a] * l[b];
      dr[9 + a] += d[a];
    }
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    real v = dr[m];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (lane == 0) sDr[warp][m] = v;
  }
  __syncthreads();
  if (threadIdx.x < 12) {
    int m = threadIdx.x;
    real sum = sDr[0][m] + sDr[1][m] + sDr[2][m] + sDr[3][m];
    drig[i * 12 + m] = (zeroRot && m < 9) ? (real)0 : drig[i * 12 + m] + sum;
  }
}

// SMEM-tiled IPA logits + softmax (Cs <= 16, Pq <= 4): 4 warps = 4 queries of head h share 32-key tiles in SMEM,
// b2dT [H, L, L] read unit-stride, and logits held in SMEM for L <= 512; attn written [L, H, L]
__global__ void ipaWeightsTileK(const real* __restrict__ qs, const real* __restrict__ ks,
                                const real* __restrict__ qp, const real* __restrict__ kp,
                                const real* __restrict__ b2dT, const real* __restrict__ w,
                                const real* __restrict__ mask, real* __restrict__ attn,
                                int L, int H, int Cs, int Pq) {
  __shared__ real sKs[32][17];
  __shared__ real sKp[32][13];
  __shared__ real sMask[32];
  __shared__ real sRow[4][512];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x, q = blockIdx.y * 4 + warp;
  const bool qOk = (q < L);
  real* row = qOk ? attn + ((size_t)q * H + h) * L : nullptr;
  real* sr = (L <= 512) ? sRow[warp] : row;
  const real* bRow = qOk ? b2dT + ((size_t)h * L + q) * L : nullptr;
  const real wh = w[h], invSqrt3 = sqrt((real)1 / 3);
  real qv[16], qpv[12], sq = 0;
#pragma unroll
  for (int c = 0; c < 16; ++c) qv[c] = (qOk && c < Cs) ? qs[((size_t)h * L + q) * Cs + c] : (real)0;
#pragma unroll
  for (int j = 0; j < 12; ++j) qpv[j] = (qOk && j < 3 * Pq) ? qp[((size_t)h * L + q) * (3 * Pq) + j] : (real)0;
  if (qOk) sq = mask[q];
  real mx = -INFINITY;
  for (int k0 = 0; k0 < L; k0 += 32) {
    int kt = min(32, L - k0);
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      int kk = idx >> 4, c = idx & 15;
      sKs[kk][c] = (kk < kt && c < Cs) ? ks[((size_t)h * L + (k0 + kk)) * Cs + c] : (real)0;
    }
    for (int idx = tid; idx < 32 * 12; idx += 128) {
      int kk = idx / 12, j = idx - kk * 12;
      sKp[kk][j] = (kk < kt && j < 3 * Pq) ? kp[((size_t)h * L + (k0 + kk)) * (3 * Pq) + j] : (real)0;
    }
    if (tid < 32) sMask[tid] = (tid < kt) ? mask[k0 + tid] : (real)0;
    __syncthreads();
    if (qOk && lane < kt) {
      real sc = 0, d2 = 0;
#pragma unroll
      for (int c = 0; c < 16; ++c) sc += qv[c] * sKs[lane][c];
#pragma unroll
      for (int j = 0; j < 12; ++j) { real d = qpv[j] - sKp[lane][j]; d2 += d * d; }
      real s = (sc - (real)0.5 * wh * d2 + bRow[k0 + lane] - (real)1e5 * ((real)1 - sq * sMask[lane])) * invSqrt3;
      sr[k0 + lane] = s;
      mx = fmax(mx, s);
    }
    __syncthreads();
  }
  if (!qOk) return;
  for (int o = 16; o > 0; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
  real sum = 0;
  for (int k = lane; k < L; k += 32) { real e = exp(sr[k] - mx); sr[k] = e; sum += e; }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  real inv = (real)1 / sum;
  for (int k = lane; k < L; k += 32) row[k] = sr[k] * inv;
}
// general fallback when Cs > 16 or Pq > 4: one warp a (q, h) row
__global__ void ipaWeightsGenK(const real* __restrict__ qs, const real* __restrict__ ks,
                               const real* __restrict__ qp, const real* __restrict__ kp,
                               const real* __restrict__ b2dT, const real* __restrict__ w,
                               const real* __restrict__ mask, real* __restrict__ attn,
                               int L, int H, int Cs, int Pq) {
  size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (wid >= (size_t)L * H) return;
  int h = (int)(wid % H), q = (int)(wid / H);
  real* row = attn + ((size_t)q * H + h) * L;
  const real* bRow = b2dT + ((size_t)h * L + q) * L;
  const real wh = w[h], invSqrt3 = sqrt((real)1 / 3), sq = mask[q];
  real mx = -INFINITY;
  for (int k = lane; k < L; k += 32) {
    real sc = 0, d2 = 0;
    for (int c = 0; c < Cs; ++c) sc += qs[((size_t)h * L + q) * Cs + c] * ks[((size_t)h * L + k) * Cs + c];
    for (int j = 0; j < 3 * Pq; ++j) {
      real d = qp[((size_t)h * L + q) * (3 * Pq) + j] - kp[((size_t)h * L + k) * (3 * Pq) + j];
      d2 += d * d;
    }
    real s = (sc - (real)0.5 * wh * d2 + bRow[k] - (real)1e5 * ((real)1 - sq * mask[k])) * invSqrt3;
    row[k] = s; mx = fmax(mx, s);
  }
  for (int o = 16; o > 0; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
  real sum = 0;
  for (int k = lane; k < L; k += 32) { real e = exp(row[k] - mx); row[k] = e; sum += e; }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  real inv = (real)1 / sum;
  for (int k = lane; k < L; k += 32) row[k] *= inv;
}

// fused softmax backward + db2dT update + query-side IPA logits backward (Cs + 3 Pq <= 32: one channel a lane):
// 8 warps = 8 queries of head h, writing dS [H, L, L], db2dT [H, L, L], dqs (scaled by 1/sqrt(Cs)), dqg and dw
__global__ void ipaLogitsBwdTileQK(const real* __restrict__ attn, const real* __restrict__ da,
                                   const real* __restrict__ ks, const real* __restrict__ qg,
                                   const real* __restrict__ kg, const real* __restrict__ w,
                                   real* __restrict__ dS, real* __restrict__ db2dT,
                                   real* __restrict__ dqs, real* __restrict__ dqg, real* __restrict__ dwPart,
                                   int L, int H, int Cs, int Pq, bool firstIter) {
  __shared__ real sK[32][32];
  __shared__ real sGw[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x, q = blockIdx.y * 8 + warp;
  const bool qOk = (q < L);
  const real c3 = sqrt((real)1 / 3);
  if (qOk) {
    const real* ar = attn + ((size_t)q * H + h) * L;
    const real* dar = da + ((size_t)q * H + h) * L;
    real* dsr = dS + ((size_t)h * L + q) * L;
    real* dbr = db2dT + ((size_t)h * L + q) * L;
    real dot = 0;
    for (int k = lane; k < L; k += 32) dot += ar[k] * dar[k];
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
    for (int k = lane; k < L; k += 32) {
      real s = ar[k] * (dar[k] - dot) * c3;
      dsr[k] = s;
      dbr[k] = firstIter ? s : dbr[k] + s;
    }
  }
  __syncthreads();
  const bool isS = (lane < Cs), isP = (lane >= Cs && lane < Cs + 3 * Pq);
  const real wh = w[h];
  real myQp = (qOk && isP) ? qg[((size_t)h * L + q) * (3 * Pq) + (lane - Cs)] : (real)0;
  real acc = 0, gw = 0;
  for (int k0 = 0; k0 < L; k0 += 32) {
    int kt = min(32, L - k0);
    for (int kk = warp; kk < kt; kk += 8) {
      real kv = 0;
      if (isS) kv = ks[((size_t)h * L + (k0 + kk)) * Cs + lane];
      else if (isP) kv = kg[((size_t)h * L + (k0 + kk)) * (3 * Pq) + (lane - Cs)];
      sK[kk][lane] = kv;
    }
    real myDS = (qOk && k0 + lane < L) ? dS[((size_t)h * L + q) * L + k0 + lane] : (real)0;
    __syncthreads();
    if (qOk) {
      for (int kk = 0; kk < kt; ++kk) {
        real s = __shfl_sync(~0u, myDS, kk);
        real kv = sK[kk][lane];
        if (isS) acc += s * kv;
        else if (isP) { real d = myQp - kv; acc -= s * wh * d; gw -= (real)0.5 * s * d * d; }
      }
    }
    __syncthreads();
  }
  if (qOk) {
    if (isS) dqs[((size_t)h * L + q) * Cs + lane] = acc * sqrt((real)1 / Cs);
    else if (isP) dqg[((size_t)h * L + q) * (3 * Pq) + (lane - Cs)] = acc;
  }
  for (int o = 16; o > 0; o >>= 1) gw += __shfl_xor_sync(~0u, gw, o);
  if (lane == 0) sGw[warp] = qOk ? gw : (real)0;
  __syncthreads();
  if (tid == 0) {
    real s = 0;
    for (int w0 = 0; w0 < 8; ++w0) s += sGw[w0];
    dwPart[(size_t)h * gridDim.y + blockIdx.y] = s;
  }
}

// key-side IPA logits backward (Cs + 3 Pq <= 32): 32 keys of head h a block (4 keys a warp, one channel a lane),
// coalesced 32 x 32 tiles of dS [H, L, L] and [qs | qg]
__global__ void ipaLogitsBwdTileKK(const real* __restrict__ dS, const real* __restrict__ qs,
                                   const real* __restrict__ qg, const real* __restrict__ kg,
                                   const real* __restrict__ w, real* __restrict__ dks, real* __restrict__ dkg,
                                   int L, int H, int Cs, int Pq) {
  __shared__ real sQ[32][32];
  __shared__ real sDS[32][33];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x, k0 = blockIdx.y * 32;
  const bool isS = (lane < Cs), isP = (lane >= Cs && lane < Cs + 3 * Pq);
  const real wh = w[h];
  real myKp[4], acc[4] = {0, 0, 0, 0};
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int k = k0 + warp * 4 + m;
    myKp[m] = (isP && k < L) ? kg[((size_t)h * L + k) * (3 * Pq) + (lane - Cs)] : (real)0;
  }
  for (int q0 = 0; q0 < L; q0 += 32) {
    int qt = min(32, L - q0);
    for (int qq = warp; qq < qt; qq += 8) {
      real qv = 0;
      if (isS) qv = qs[((size_t)h * L + (q0 + qq)) * Cs + lane];
      else if (isP) qv = qg[((size_t)h * L + (q0 + qq)) * (3 * Pq) + (lane - Cs)];
      sQ[qq][lane] = qv;
      sDS[qq][lane] = (k0 + lane < L) ? dS[((size_t)h * L + (q0 + qq)) * L + k0 + lane] : (real)0;
    }
    __syncthreads();
    for (int qq = 0; qq < qt; ++qq) {
      real qv = sQ[qq][lane];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        real s = sDS[qq][warp * 4 + m];
        if (isS) acc[m] += s * qv;
        else if (isP) acc[m] += s * wh * (qv - myKp[m]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int k = k0 + warp * 4 + m;
    if (k < L) {
      if (isS) dks[((size_t)h * L + k) * Cs + lane] = acc[m];
      else if (isP) dkg[((size_t)h * L + k) * (3 * Pq) + (lane - Cs)] = acc[m];
    }
  }
}

// general fallback when Cs + 3 Pq > 32 (deterministic per-block floating-point partial reduction for dw)
__global__ void ipaLogitsBwdGenQK(const real* __restrict__ attn, const real* __restrict__ da,
                                  const real* __restrict__ ks, const real* __restrict__ qg,
                                  const real* __restrict__ kg, const real* __restrict__ w,
                                  real* __restrict__ dS, real* __restrict__ db2dT,
                                  real* __restrict__ dqs, real* __restrict__ dqg, real* __restrict__ dwPart,
                                  int L, int H, int Cs, int Pq, bool firstIter) {
  __shared__ real sGw[128];
  const int tid = threadIdx.x, h = blockIdx.x, q = blockIdx.y * 128 + tid;
  real gw = 0;
  if (q < L) {
    const real c3 = sqrt((real)1 / 3), wh = w[h], qScale = sqrt((real)1 / Cs);
    const real* ar = attn + ((size_t)q * H + h) * L;
    const real* dar = da + ((size_t)q * H + h) * L;
    real dot = 0;
    for (int k = 0; k < L; ++k) dot += ar[k] * dar[k];
    real* gq = dqs + ((size_t)h * L + q) * Cs;
    real* gp = dqg + ((size_t)h * L + q) * (3 * Pq);
    for (int c = 0; c < Cs; ++c) gq[c] = 0;
    for (int j = 0; j < 3 * Pq; ++j) gp[j] = 0;
    for (int k = 0; k < L; ++k) {
      real s = ar[k] * (dar[k] - dot) * c3;
      dS[((size_t)h * L + q) * L + k] = s;
      real& db = db2dT[((size_t)h * L + q) * L + k];
      db = firstIter ? s : db + s;
      const real* kk = ks + ((size_t)h * L + k) * Cs;
      for (int c = 0; c < Cs; ++c) gq[c] += s * kk[c];
      const real* a = qg + ((size_t)h * L + q) * (3 * Pq);
      const real* b = kg + ((size_t)h * L + k) * (3 * Pq);
      real d2 = 0;
      for (int j = 0; j < 3 * Pq; ++j) { real d = a[j] - b[j]; d2 += d * d; gp[j] -= s * wh * d; }
      gw -= (real)0.5 * s * d2;
    }
    for (int c = 0; c < Cs; ++c) gq[c] *= qScale;
  }
  sGw[tid] = gw;
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (tid < off) sGw[tid] += sGw[tid + off];
    __syncthreads();
  }
  if (tid == 0) dwPart[(size_t)h * gridDim.y + blockIdx.y] = sGw[0];
}
__global__ void smReduceDwK(const real* __restrict__ part, real* __restrict__ dw, int N, int H, int qBlocks) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= H) return;
  real acc = 0;
  for (int k = 0; k < N; ++k) {
    const real* p = part + ((size_t)k * H + h) * qBlocks;
    for (int qb = 0; qb < qBlocks; ++qb) acc += p[qb];
  }
  dw[h] = acc;
}
__global__ void smColSumPartK(const real* __restrict__ d, real* __restrict__ part, size_t rows, int C, int G) {
  int c = blockIdx.x * 32 + threadIdx.x;
  if (c >= C) return;
  int g = blockIdx.y;
  size_t r0 = (rows * (size_t)g) / (size_t)G;
  size_t r1 = (rows * (size_t)(g + 1)) / (size_t)G;
  real acc = 0;
  for (size_t r = r0; r < r1; ++r) acc += d[r * C + c];
  part[(size_t)g * C + c] = acc;
}
__global__ void smReducePartsAddK(real* __restrict__ dst, const real* __restrict__ part, int G, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  real acc = 0;
  for (int g = 0; g < G; ++g) acc += part[(size_t)g * C + c];
  dst[c] += acc;
}
inline void smColSumDet(real* g, const real* d, size_t rows, int C) {
  if (!rows || !g || !C) return;
  Scratch sc;
  int G = (int)std::min<size_t>(std::max<size_t>(1, (rows + 127) / 128), 256);
  real* part = ARENA.get((size_t)G * C);
  smColSumPartK<<<dim3(blocks(C, 32), (unsigned)G), 32, 0, STREAM>>>(d, part, rows, C, G);
  smReducePartsAddK<<<blocks(C, 32), 32, 0, STREAM>>>(g, part, G, C);
}
inline void smColSum(real* g, const real* d, size_t rows, int C) {
  if (DETERMINISTIC) smColSumDet(g, d, rows, C);
  else colSum(g, d, rows, C);
}
inline void smLinearBwd(Linear& l, const real* x, const real* dy, real* dx, size_t rows, bool accumulate = false) {
  if (!DETERMINISTIC || !l.hasBias) { l.backward(x, dy, dx, rows, accumulate); return; }
  if (l.trans) mmAT(dy, x, l.w.g, (int)rows, l.N, l.K, 1.f);
  else mmAT(x, dy, l.w.g, (int)rows, l.K, l.N, 1.f);
  smColSumDet(l.b.g, dy, rows, l.N);
  if (dx) {
    if (l.trans) mm(dy, l.w.w, dx, (int)rows, l.N, l.K, accumulate ? 1.f : 0.f);
    else mmBT(dy, l.w.w, dx, (int)rows, l.K, l.N, accumulate ? 1.f : 0.f);
  }
}
__global__ void ipaLogitsBwdGenKK(const real* __restrict__ dS, const real* __restrict__ qs,
                                  const real* __restrict__ qg, const real* __restrict__ kg,
                                  const real* __restrict__ w, real* __restrict__ dks, real* __restrict__ dkg,
                                  int L, int H, int Cs, int Pq) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * H) return;
  int h = (int)(t % H), k = (int)(t / H);
  const real wh = w[h];
  real* gk = dks + ((size_t)h * L + k) * Cs;
  real* gp = dkg + ((size_t)h * L + k) * (3 * Pq);
  for (int c = 0; c < Cs; ++c) gk[c] = 0;
  for (int j = 0; j < 3 * Pq; ++j) gp[j] = 0;
  for (int q = 0; q < L; ++q) {
    real s = dS[((size_t)h * L + q) * L + k];
    const real* qq = qs + ((size_t)h * L + q) * Cs;
    for (int c = 0; c < Cs; ++c) gk[c] += s * qq[c];
    const real* a = qg + ((size_t)h * L + q) * (3 * Pq);
    const real* b = kg + ((size_t)h * L + k) * (3 * Pq);
    for (int j = 0; j < 3 * Pq; ++j) gp[j] += s * wh * (a[j] - b[j]);
  }
}

// O [H, L, J] = attn [L, H, L] @ V [H, L, J] across H heads via cuBLAS strided-batched GEMM
inline void ipaAttnVFwd(const real* attn, const real* V, real* O, int L, int H, int J) {
  const real one = 1, zero = 0;
  GB(xgemmB(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, J, L, L, &one, V, J, (long long)L * J,
            attn, H * L, (long long)L, &zero, O, J, (long long)L * J, H));
}
inline void ipaAttnVBwd(const real* attn, const real* V, const real* dO, real* dV, real* da, int L, int H, int J) {
  const real one = 1, zero = 0;
  GB(xgemmB(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, L, L, J, &one, V, J, (long long)L * J,
            dO, J, (long long)L * J, &one, da, H * L, (long long)L, H));
  GB(xgemmB(BLAS, CUBLAS_OP_N, CUBLAS_OP_T, J, L, L, &one, dO, J, (long long)L * J,
            attn, H * L, (long long)L, &zero, dV, J, (long long)L * J, H));
}

// one block a query residue: O [H, L, J] -> fin [q] = [os (H Cs) | lx (H P) | ly | lz | |l| | o2d (in place)]
__global__ void ipaFinalPtsK(const real* __restrict__ O, const real* __restrict__ rig, real* __restrict__ fin,
                             int L, int H, int Cs, int P, int C2) {
  __shared__ real sR[12];
  int q = blockIdx.x;
  if (q >= L) return;
  if (threadIdx.x < 12) sR[threadIdx.x] = rig[q * 12 + threadIdx.x];
  __syncthreads();
  const int J = Cs + 3 * P, Fw = H * Cs + 4 * H * P + H * C2;
  real* f = fin + (size_t)q * Fw;
  for (int idx = threadIdx.x; idx < H * Cs; idx += blockDim.x) {
    int h = idx / Cs, c = idx - h * Cs;
    f[idx] = O[((size_t)h * L + q) * J + c];
  }
  for (int idx = threadIdx.x; idx < H * P; idx += blockDim.x) {
    int h = idx / P, p = idx - h * P;
    const real* o = O + ((size_t)h * L + q) * J + Cs + p * 3;
    real d[3] = {o[0] - sR[9], o[1] - sR[10], o[2] - sR[11]}, l[3];
    for (int a = 0; a < 3; ++a) l[a] = sR[a] * d[0] + sR[3 + a] * d[1] + sR[6 + a] * d[2];
    const int base = H * Cs;
    f[base + idx] = l[0]; f[base + H * P + idx] = l[1]; f[base + 2 * H * P + idx] = l[2];
    f[base + 3 * H * P + idx] = sqrt(fmax(l[0] * l[0] + l[1] * l[1] + l[2] * l[2], (real)1e-16));
  }
}
// one block (128 threads, 4 warps) a query residue: dfin -> dO [H, L, J] (written), drig [L, 12] (added, no atomics)
__global__ void ipaFinalPtsBwdK(const real* __restrict__ O, const real* __restrict__ rig, const real* __restrict__ dfin,
                                real* __restrict__ dO, real* __restrict__ drig, int L, int H, int Cs, int P, int C2) {
  __shared__ real sR[12];
  __shared__ real sDr[4][12];
  int q = blockIdx.x;
  if (q >= L) return;
  if (threadIdx.x < 12) sR[threadIdx.x] = rig[q * 12 + threadIdx.x];
  __syncthreads();
  const int J = Cs + 3 * P, Fw = H * Cs + 4 * H * P + H * C2;
  const real* f = dfin + (size_t)q * Fw;
  for (int idx = threadIdx.x; idx < H * Cs; idx += 128) {
    int h = idx / Cs, c = idx - h * Cs;
    dO[((size_t)h * L + q) * J + c] = f[idx];
  }
  real dr[12] = {0};
  for (int idx = threadIdx.x; idx < H * P; idx += 128) {
    int h = idx / P, p = idx - h * P;
    const real* o = O + ((size_t)h * L + q) * J + Cs + p * 3;
    real* go = dO + ((size_t)h * L + q) * J + Cs + p * 3;
    real d[3] = {o[0] - sR[9], o[1] - sR[10], o[2] - sR[11]}, l[3];
    for (int a = 0; a < 3; ++a) l[a] = sR[a] * d[0] + sR[3 + a] * d[1] + sR[6 + a] * d[2];
    const int base = H * Cs;
    real dl[3] = {f[base + idx], f[base + H * P + idx], f[base + 2 * H * P + idx]};
    real n2 = l[0] * l[0] + l[1] * l[1] + l[2] * l[2];
    if (n2 > (real)1e-16) {
      real dn = f[base + 3 * H * P + idx] / sqrt(n2);
      for (int a = 0; a < 3; ++a) dl[a] += dn * l[a];
    }
    // l = R^T (g - t): dg = R dl, dt = -R dl, dR[b][a] += dl[a] d[b]
    for (int b = 0; b < 3; ++b) {
      real g = sR[b * 3] * dl[0] + sR[b * 3 + 1] * dl[1] + sR[b * 3 + 2] * dl[2];
      go[b] = g;
      dr[9 + b] -= g;
      for (int a = 0; a < 3; ++a) dr[b * 3 + a] += dl[a] * d[b];
    }
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int m = 0; m < 12; ++m) {
    real v = dr[m];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (lane == 0) sDr[warp][m] = v;
  }
  __syncthreads();
  if (threadIdx.x < 12) {
    int m = threadIdx.x;
    drig[q * 12 + m] += sDr[0][m] + sDr[1][m] + sDr[2][m] + sDr[3][m];
  }
}

__global__ void softplusScaleK(const real* raw, real* out, int H, real base) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h < H) {
    const real x = raw[h];
    constexpr real LIM = sizeof(real) == 8 ? (real)40 : (real)20;
    out[h] = base * (x > LIM ? x : log1p(exp(x)));
  }
}
__global__ void softplusScaleBwdK(const real* raw, const real* dw, real* draw, int H, real base) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h < H) {
    const real x = raw[h];
    const real sig = x >= (real)0 ? (real)1 / ((real)1 + exp(-x)) : exp(x) / ((real)1 + exp(x));
    draw[h] += dw[h] * base * sig;
  }
}

// ---------------------------------------------------------------- dropout, fused residual LayerNorm & transition helpers
__device__ __forceinline__ unsigned long long smMix(unsigned long long x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
__device__ __forceinline__ real smApplyDrop(real v, size_t t, float rate, unsigned long long seed) {
  if (rate <= 0.f) return v;
  const float u = (float)(smMix(seed ^ smMix(t)) >> 40) * (1.f / 16777216.f);
  return u < rate ? (real)0 : v / (1 - (real)rate);
}
__global__ void smDropK(real* x, size_t n, float rate, unsigned long long seed) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  x[t] = smApplyDrop(x[t], t, rate, seed);
}

// one warp a row: addBiasFirst ? res + (x + bias) : (res + x) + bias, dropout, then LayerNorm
__global__ void biasResidDropLnFwdK(real* __restrict__ x, const real* __restrict__ bias, const real* __restrict__ res,
                                    const real* __restrict__ g, const real* __restrict__ b, real* __restrict__ y,
                                    real* __restrict__ mean, real* __restrict__ rstd, size_t rows, int C, real eps,
                                    float dropRate, unsigned long long dropSeed, bool addBiasFirst) {
  size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  real* xr = x + r * C;
  const real* rr = res + r * C;
  real* yr = y + r * C;
  if (C == 384) {
    real xv[12], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      int c = lane + 32 * k;
      real sum = addBiasFirst ? rr[c] + (xr[c] + bias[c]) : (rr[c] + xr[c]) + bias[c];
      real val = smApplyDrop(sum, r * 384 + c, dropRate, dropSeed);
      xr[c] = val; xv[k] = val; s += val;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    real mu = s / 384;
#pragma unroll
    for (int k = 0; k < 12; ++k) { real d = xv[k] - mu; v += d * d; }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    real rs = rsqrt(v / 384 + eps);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      int c = lane + 32 * k;
      yr[c] = (xv[k] - mu) * rs * g[c] + b[c];
    }
    if (lane == 0) { mean[r] = mu; rstd[r] = rs; }
    return;
  }
  real s = 0;
  for (int c = lane; c < C; c += 32) {
    real sum = addBiasFirst ? rr[c] + (xr[c] + bias[c]) : (rr[c] + xr[c]) + bias[c];
    real val = smApplyDrop(sum, r * C + c, dropRate, dropSeed);
    xr[c] = val; s += val;
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  real mu = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { real d = xr[c] - mu; v += d * d; }
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  real rs = rsqrt(v / C + eps);
  for (int c = lane; c < C; c += 32) yr[c] = (xr[c] - mu) * rs * g[c] + b[c];
  if (lane == 0) { mean[r] = mu; rstd[r] = rs; }
}

// ReLU with 1-bit pass mask matching reluBwdK (!(pre <= 0), so NaN passes backward)
__global__ void smBiasReluMaskK(real* __restrict__ y, const real* __restrict__ b,
                                uint32_t* __restrict__ passMask, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = rows * C;
  real s = t < n ? y[t] + b[t % C] : (real)0;
  bool pass = t < n && !(s <= (real)0);
  if (t < n) y[t] = fmax(s, (real)0);
  unsigned m = __ballot_sync(~0u, pass);
  if ((threadIdx.x & 31) == 0 && (t >> 5) < ((n + 31) >> 5)) passMask[t >> 5] = m;
}
__global__ void smAddBiasBroadcastReluMaskK(real* __restrict__ sc, const real* __restrict__ b0,
                                            const real* __restrict__ projRi, const real* __restrict__ b1,
                                            real* __restrict__ sb0, uint32_t* __restrict__ passMask,
                                            int N, int L, int Csc) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)N * L * Csc;
  real s = (real)0;
  if (t < n) {
    int c = (int)(t % Csc), i = (int)((t / Csc) % L);
    s = ((sc[t] + b0[c]) + projRi[(size_t)i * Csc + c]) + b1[c];
    sc[t] = s;
    sb0[t] = fmax(s, (real)0);
  }
  bool pass = t < n && !(s <= (real)0);
  unsigned m = __ballot_sync(~0u, pass);
  if ((threadIdx.x & 31) == 0 && (t >> 5) < ((n + 31) >> 5)) passMask[t >> 5] = m;
}
__global__ void smResidBiasReluMaskK(real* __restrict__ sc, real* __restrict__ y, const real* __restrict__ b,
                                     uint32_t* __restrict__ passMask, size_t rows, int C, bool keepSc) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = rows * C;
  real s = (real)0;
  if (t < n) {
    s = (sc[t] + y[t]) + b[t % C];
    if (keepSc) sc[t] = s;
    y[t] = fmax(s, (real)0);
  }
  bool pass = t < n && !(s <= (real)0);
  unsigned m = __ballot_sync(~0u, pass);
  if ((threadIdx.x & 31) == 0 && (t >> 5) < ((n + 31) >> 5)) passMask[t >> 5] = m;
}
__global__ void smMaskReluBwdK(real* __restrict__ d, const uint32_t* __restrict__ passMask, size_t bitOff, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) {
    size_t bit = bitOff + t;
    if (!(passMask[bit >> 5] & (1u << (bit & 31)))) d[t] = (real)0;
  }
}
__global__ void smMaskReluBwdAddK(real* __restrict__ dst, const real* __restrict__ d,
                                  const uint32_t* __restrict__ passMask, size_t bitOff, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) {
    size_t bit = bitOff + t;
    if (passMask[bit >> 5] & (1u << (bit & 31))) dst[t] += d[t];
  }
}
__global__ void smSumSlicesK(const real* __restrict__ in, real* __restrict__ out, int N, size_t sliceLen) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= sliceLen) return;
  real s = 0;
  for (int k = 0; k < N; ++k) s += in[(size_t)k * sliceLen + t];
  out[t] = s;
}

// ---------------------------------------------------------------- the backbone update
// (1, x, y, z) normalised -> rotation, (tx, ty, tz); rig' = rig @ update
__device__ inline void quatRigid(const real* u, real* U, real* qn) {
  real w = 1, x = u[0], y = u[1], z = u[2];
  real inv = 1 / sqrt(fmax((real)1e-6, w * w + x * x + y * y + z * z));
  w *= inv; x *= inv; y *= inv; z *= inv;
  qn[0] = w; qn[1] = x; qn[2] = y; qn[3] = z;
  real R[12] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), u[3], u[4], u[5]};
  for (int k = 0; k < 12; ++k) U[k] = R[k];
}
__global__ void rigidUpdateTrajK(const real* __restrict__ rig, real* __restrict__ u, const real* __restrict__ bias,
                                 real* __restrict__ out, real* __restrict__ traj, real scale, int L) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L) return;
  real ui[6];
  for (int k = 0; k < 6; ++k) { ui[k] = u[i * 6 + k] + bias[k]; u[i * 6 + k] = ui[k]; }
  real U[12], qn[4], C[12];
  quatRigid(ui, U, qn);
  rCompose(rig + i * 12, U, C);
  for (int k = 0; k < 12; ++k) {
    out[i * 12 + k] = C[k];
    if (traj) traj[i * 12 + k] = C[k] * (k >= 9 ? scale : (real)1);
  }
}
// dout (+ scaled dtraj) -> drig (written), du (written)
__global__ void rigidUpdateTrajBwdK(const real* __restrict__ rig, const real* __restrict__ u,
                                    const real* __restrict__ dout, const real* __restrict__ dtraj, real scale,
                                    real* __restrict__ drig, real* __restrict__ du, int L) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L) return;
  real dc[12];
  for (int k = 0; k < 12; ++k)
    dc[k] = dout[i * 12 + k] + (dtraj ? dtraj[i * 12 + k] * (k >= 9 ? scale : (real)1) : (real)0);
  real U[12], qn[4], dU[12] = {0}, dR[12] = {0};
  quatRigid(u + i * 6, U, qn);
  rComposeBwd(rig + i * 12, U, dc, dR, dU);
  for (int k = 0; k < 12; ++k) drig[i * 12 + k] = dR[k];
  const real w = qn[0], x = qn[1], y = qn[2], z = qn[3];
  const real* G = dU;
  real dq[4];
  dq[0] = 2 * (-z * G[1] + y * G[2] + z * G[3] - x * G[5] - y * G[6] + x * G[7]);
  dq[1] = 2 * (y * G[1] + z * G[2] + y * G[3] - 2 * x * G[4] - w * G[5] + z * G[6] + w * G[7] - 2 * x * G[8]);
  dq[2] = 2 * (-2 * y * G[0] + x * G[1] + w * G[2] + x * G[3] + z * G[5] - w * G[6] + z * G[7] - 2 * y * G[8]);
  dq[3] = 2 * (-2 * z * G[0] - w * G[1] + x * G[2] + w * G[3] - 2 * z * G[4] + y * G[5] + x * G[6] + y * G[7]);
  const real* r = u + i * 6;
  real n2 = 1 + r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
  real inv = 1 / sqrt(fmax((real)1e-6, n2));
  real dot = qn[0] * dq[0] + qn[1] * dq[1] + qn[2] * dq[2] + qn[3] * dq[3];
  for (int a = 0; a < 3; ++a) du[i * 6 + a] = n2 > (real)1e-6 ? inv * (dq[a + 1] - qn[a + 1] * dot) : inv * dq[a + 1];
  for (int a = 0; a < 3; ++a) du[i * 6 + 3 + a] = dU[9 + a];
}

// ---------------------------------------------------------------- the side chain: angles -> frames -> atom14
struct ResidueTables { const real *defaultFrames, *litPos, *atom14Mask, *atom37Mask; const int *atom14Group, *atom37To14, *aatype; };
__device__ inline void groupFrameStep(const ResidueTables& T, int aa, int g, real sinG, real cosG, real* D, real* R) {
  const real* m = T.defaultFrames + ((size_t)aa * 8 + g) * 16;
  real d[12] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[3], m[7], m[11]};
  for (int k = 0; k < 12; ++k) D[k] = d[k];
  real Rx[12] = {1, 0, 0, 0, cosG, -sinG, 0, sinG, cosG, 0, 0, 0};
  rCompose(D, Rx, R);
  for (int k = 9; k < 12; ++k) R[k] = D[k];
}
__device__ inline void normAngles(const real* un, real* sinA, real* cosA, real* angles) {
  sinA[0] = 0; cosA[0] = 1;
  for (int a = 0; a < 7; ++a) {
    real s = un[a * 2], c = un[a * 2 + 1];
    real inv = 1 / sqrt(fmax(s * s + c * c, (real)1e-12));
    s *= inv; c *= inv;
    if (angles) { angles[a * 2] = s; angles[a * 2 + 1] = c; }
    sinA[a + 1] = s; cosA[a + 1] = c;
  }
}
__global__ void sidechainK(const real* __restrict__ un, const real* __restrict__ rig, real scale, ResidueTables T,
                           const real* __restrict__ seqMask, real* __restrict__ angles, real* __restrict__ pos14,
                           real* __restrict__ pos37, real* __restrict__ frames, int L) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= L) return;
  int aa = min(max(T.aatype[i], 0), 20);
  real bb[12];
  for (int k = 0; k < 12; ++k) bb[k] = rig[i * 12 + k] * (k >= 9 ? scale : (real)1);
  real sinA[8], cosA[8], cur[12];
  normAngles(un + i * 14, sinA, cosA, angles + i * 14);
  for (int g = 0; g < 8; ++g) {
    real D[12], R[12];
    groupFrameStep(T, aa, g, sinA[g], cosA[g], D, R);
    if (g >= 5) {
      real tmp[12]; rCompose(cur, R, tmp);
      for (int k = 0; k < 12; ++k) cur[k] = tmp[k];
    } else {
      for (int k = 0; k < 12; ++k) cur[k] = R[k];
    }
    real glob[12];
    rCompose(bb, cur, glob);
    if (frames) for (int k = 0; k < 12; ++k) frames[((size_t)i * 8 + g) * 12 + k] = glob[k];
    for (int a = 0; a < 14; ++a) {
      if (T.atom14Group[aa * 14 + a] != g) continue;
      real p[3];
      rApply(glob, T.litPos + ((size_t)aa * 14 + a) * 3, p);
      for (int x = 0; x < 3; ++x) pos14[((size_t)i * 14 + a) * 3 + x] = p[x] * T.atom14Mask[aa * 14 + a];
    }
  }
  for (int a = 0; a < 37; ++a) {
    int s = T.atom37To14[aa * 37 + a];
    real m = T.atom37Mask[aa * 37 + a] * seqMask[i];
    for (int x = 0; x < 3; ++x) pos37[((size_t)i * 37 + a) * 3 + x] = pos14[((size_t)i * 14 + s) * 3 + x] * m;
  }
}
// d angles (normalised), d pos14, d pos37, d frames -> dun (written), drig (added); per-thread atom14 & chi chain in SMEM
__global__ void sidechainBwdK(const real* __restrict__ un, const real* __restrict__ rig, real scale, ResidueTables T,
                              const real* __restrict__ seqMask, const real* __restrict__ dangles,
                              const real* __restrict__ dpos14, const real* __restrict__ dpos37,
                              const real* __restrict__ dframes, real* __restrict__ dun, real* __restrict__ drig, int L) {
  __shared__ real sD14[64][43];
  __shared__ real sCur[64][3][12];
  int tid = threadIdx.x, i = blockIdx.x * 64 + tid;
  if (i >= L) return;
  int aa = min(max(T.aatype[i], 0), 20);
  real bb[12];
  for (int k = 0; k < 12; ++k) bb[k] = rig[i * 12 + k] * (k >= 9 ? scale : (real)1);
  real sinA[8], cosA[8];
  normAngles(un + i * 14, sinA, cosA, nullptr);
  for (int a = 0; a < 42; ++a) sD14[tid][a] = dpos14 ? dpos14[(size_t)i * 42 + a] : (real)0;
  if (dpos37) {
    real sm = seqMask[i];
    for (int a = 0; a < 37; ++a) {
      int s = T.atom37To14[aa * 37 + a];
      real m = T.atom37Mask[aa * 37 + a] * sm;
      for (int x = 0; x < 3; ++x) sD14[tid][s * 3 + x] += dpos37[((size_t)i * 37 + a) * 3 + x] * m;
    }
  }
  auto rotAngleGrad = [](const real* D, const real* dR, real& dsin, real& dcos) {
    real c4 = 0, c8 = 0, c5 = 0, c7 = 0;
    for (int k = 0; k < 3; ++k) {
      c4 += D[k * 3 + 1] * dR[k * 3 + 1]; c8 += D[k * 3 + 2] * dR[k * 3 + 2];
      c5 += D[k * 3 + 1] * dR[k * 3 + 2]; c7 += D[k * 3 + 2] * dR[k * 3 + 1];
    }
    dcos += c4 + c8; dsin += -c5 + c7;
  };
  auto buildDglob = [&](int g, real* dglob) {
    for (int k = 0; k < 12; ++k) dglob[k] = dframes ? dframes[((size_t)i * 8 + g) * 12 + k] : (real)0;
    for (int a = 0; a < 14; ++a) {
      if (T.atom14Group[aa * 14 + a] != g) continue;
      const real* lp = T.litPos + ((size_t)aa * 14 + a) * 3;
      real mk = T.atom14Mask[aa * 14 + a];
      for (int x = 0; x < 3; ++x) {
        real dp = sD14[tid][a * 3 + x] * mk;
        for (int y = 0; y < 3; ++y) dglob[x * 3 + y] += dp * lp[y];
        dglob[9 + x] += dp;
      }
    }
  };
  real dbb[12] = {0}, dsin[8] = {0}, dcos[8] = {0};
  for (int g = 0; g < 4; ++g) {
    real D[12], R[12], dglob[12], dR[12] = {0};
    groupFrameStep(T, aa, g, sinA[g], cosA[g], D, R);
    buildDglob(g, dglob);
    rComposeBwd(bb, R, dglob, dbb, dR);
    rotAngleGrad(D, dR, dsin[g], dcos[g]);
  }
  {
    real cur[12];
    for (int g = 4; g < 7; ++g) {
      real D[12], R[12];
      groupFrameStep(T, aa, g, sinA[g], cosA[g], D, R);
      if (g == 4) { for (int k = 0; k < 12; ++k) cur[k] = R[k]; }
      else { real tmp[12]; rCompose(cur, R, tmp); for (int k = 0; k < 12; ++k) cur[k] = tmp[k]; }
      for (int k = 0; k < 12; ++k) sCur[tid][g - 4][k] = cur[k];
    }
  }
  real dchain[12] = {0};
  for (int g = 7; g >= 4; --g) {
    real D[12], R[12], curG[12], dglob[12];
    groupFrameStep(T, aa, g, sinA[g], cosA[g], D, R);
    if (g == 4) { for (int k = 0; k < 12; ++k) curG[k] = R[k]; }
    else rCompose(sCur[tid][g - 5], R, curG);
    buildDglob(g, dglob);
    rComposeBwd(bb, curG, dglob, dbb, dchain);
    real dR[12] = {0}, dprev[12] = {0};
    if (g >= 5) {
      rComposeBwd(sCur[tid][g - 5], R, dchain, dprev, dR);
      for (int k = 0; k < 12; ++k) dchain[k] = dprev[k];
    } else {
      for (int k = 0; k < 12; ++k) dR[k] = dchain[k];
    }
    rotAngleGrad(D, dR, dsin[g], dcos[g]);
  }
  for (int a = 0; a < 7; ++a) {
    real s = un[i * 14 + a * 2], c = un[i * 14 + a * 2 + 1];
    real n2 = s * s + c * c, r = sqrt(fmax(n2, (real)1e-12));
    real sn = s / r, cn = c / r;
    real ds = dsin[a + 1] + (dangles ? dangles[i * 14 + a * 2] : 0);
    real dc = dcos[a + 1] + (dangles ? dangles[i * 14 + a * 2 + 1] : 0);
    if (n2 > (real)1e-12) {
      real dot = sn * ds + cn * dc;
      dun[i * 14 + a * 2] = (ds - sn * dot) / r; dun[i * 14 + a * 2 + 1] = (dc - cn * dot) / r;
    } else { dun[i * 14 + a * 2] = ds / r; dun[i * 14 + a * 2 + 1] = dc / r; }
  }
  for (int k = 0; k < 12; ++k) drig[i * 12 + k] += dbb[k] * (k >= 9 ? scale : (real)1);
}

// an iteration's angles normalised (l2_normalize, epsilon 1e-12), and the backward of that alone
__global__ void normAnglesK(const real* un, real* angles, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  real s = un[t * 2], c = un[t * 2 + 1], inv = 1 / sqrt(fmax(s * s + c * c, (real)1e-12));
  angles[t * 2] = s * inv; angles[t * 2 + 1] = c * inv;
}
__global__ void normAnglesBwdK(const real* un, const real* dangles, real* dun, int n) {     // dun written
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  real s = un[t * 2], c = un[t * 2 + 1], n2 = s * s + c * c, r = sqrt(fmax(n2, (real)1e-12));
  real ds = dangles ? dangles[t * 2] : 0, dc = dangles ? dangles[t * 2 + 1] : 0;
  if (n2 > (real)1e-12) {
    real sn = s / r, cn = c / r, dot = sn * ds + cn * dc;
    dun[t * 2] = (ds - sn * dot) / r; dun[t * 2 + 1] = (dc - cn * dot) / r;
  } else { dun[t * 2] = ds / r; dun[t * 2 + 1] = dc / r; }
}

// ---------------------------------------------------------------- the module
struct StructureModule {
  int C = 384, C2 = 128, H = 12, Cs = 16, Pq = 4, Pv = 8, iterations = 8, Csc = 128;
  real positionScale = 10;
  bool stopRotGradient = false;
  float dropRate = 0;                  // the fold iteration's dropout (AF2's training: 0.1); 0 off
  unsigned long long dropSeed = 0;     // a step's masks (set it afresh each step)
  unsigned long long dropKey(int iter, int which) const { return dropSeed * 64 + (unsigned long long)iter * 2 + which + 1; }
  LayerNorm singleLn, pairLn, attnLn, transLn;
  Linear initial, qs, ks, vs, qp, kp, vp, b2d, out, tr0, tr1, tr2, quat;
  Param pointWeights;
  Linear scIn, scIn1, res1[2], res2[2], angles;
  int Fw() const { return H * Cs + 4 * H * Pv + H * C2; }
  int Wipa() const { return 3 * H * Cs + 2 * H * 3 * Pq + H * 3 * Pv; }
  int Wpts() const { return 2 * H * 3 * Pq + H * 3 * Pv; }
};
inline IpaPack6 ipaPack6(StructureModule& m) {
  Linear* ls[6] = {&m.qs, &m.ks, &m.vs, &m.qp, &m.kp, &m.vp};
  IpaPack6 p{};
  for (int r = 0; r < 6; ++r) {
    p.w[r] = ls[r]->w.w; p.b[r] = ls[r]->b.w; p.wg[r] = ls[r]->w.g; p.bg[r] = ls[r]->b.g;
    p.off[r + 1] = p.off[r] + ls[r]->N;
    p.trans[r] = ls[r]->trans;
  }
  return p;
}
inline void smMm(const real* x, const Linear& l, real* y, int M) {
  if (l.trans) mmBT(x, l.w.w, y, M, l.N, l.K);
  else mm(x, l.w.w, y, M, l.K, l.N);
}
inline void smMmDx(const real* dy, const Linear& l, real* dx, int M, real beta = 0) {
  if (l.trans) mm(dy, l.w.w, dx, M, l.N, l.K, beta);
  else mmBT(dy, l.w.w, dx, M, l.K, l.N, beta);
}
inline void smMmDw(const real* x, const real* dy, const Linear& l, int M) {
  if (!l.w.g) return;
  if (l.trans) mmAT(dy, x, l.w.g, M, l.N, l.K, 1);
  else mmAT(x, dy, l.w.g, M, l.K, l.N, 1);
}
inline void forEachParam(StructureModule& m, const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string S = "structure_module/", F = S + "fold_iteration/", I = F + "invariant_point_attention/",
                    R = F + "rigid_sidechain/";
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "/scale", l.g, C); f(n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) {
    l.K = K; l.N = N; l.hasBias = true; f(n + "/weights", l.w, (size_t)K * N); f(n + "/bias", l.b, N);
  };
  const int C = m.C, H = m.H;
  ln(S + "single_layer_norm", m.singleLn, C); lin(S + "initial_projection", m.initial, C, C);
  ln(S + "pair_layer_norm", m.pairLn, m.C2);
  lin(I + "q_scalar_projection", m.qs, C, H * m.Cs); lin(I + "k_scalar_projection", m.ks, C, H * m.Cs);
  lin(I + "v_scalar_projection", m.vs, C, H * m.Cs);
  lin(I + "q_point_projection/point_projection", m.qp, C, H * 3 * m.Pq);
  lin(I + "k_point_projection/point_projection", m.kp, C, H * 3 * m.Pq);
  lin(I + "v_point_projection/point_projection", m.vp, C, H * 3 * m.Pv);
  f(I + "trainable_point_weights", m.pointWeights, H);
  lin(I + "attention_2d", m.b2d, m.C2, H);
  lin(I + "output_projection", m.out, m.Fw(), C);
  ln(F + "attention_layer_norm", m.attnLn, C);
  lin(F + "transition", m.tr0, C, C); lin(F + "transition_1", m.tr1, C, C); lin(F + "transition_2", m.tr2, C, C);
  ln(F + "transition_layer_norm", m.transLn, C);
  lin(F + "quat_rigid/rigid", m.quat, C, 6);
  lin(R + "input_projection", m.scIn, C, m.Csc); lin(R + "input_projection_1", m.scIn1, C, m.Csc);
  for (int r = 0; r < 2; ++r) {
    const std::string sfx = r == 0 ? "" : "_1";
    lin(R + "resblock1" + sfx, m.res1[r], m.Csc, m.Csc); lin(R + "resblock2" + sfx, m.res2[r], m.Csc, m.Csc);
  }
  lin(R + "unnormalized_angles", m.angles, m.Csc, 14);
}

// everything a call keeps for its backward: contiguous per-iteration saves across all N iterations
struct SmRun {
  real *initial, *act0, *act2d, *b2d, *b2dT, *w, *wIpa, *bIpa;
  LnSave ls, lp;
  std::vector<real*> acts, rigs;      // [iterations + 1] each: an iteration's input (and the last one's output)
  real *traj;                          // [iterations, L, 12] the rigids with translations scaled
  real *ri;                            // relu(initial), the side chain's second input
  real *unAll, *anglesAll;             // [iterations, L, 14] every iteration's angles, unnormalised and normalised
  real *un, *angles;                   // the last iteration's (into the two above)
  real *pos14, *pos37, *frames;        // the last iteration's atoms and its eight global group frames [L, 8, 12]
  // Contiguous linear-size saves. attnAll is shared when attnStride == 0.
  real *ptsAll, *qsAll, *ksAll, *qgAll, *kgAll, *vAll, *oAll, *attnAll;
  real *finAll, *x1All, *laMean, *laRstd, *t1All, *r0All, *r1All, *x2All, *ltMean, *ltRstd, *uAll;
  real *scRa, *scSb[3], *scR1[2];
  uint32_t *r0Mask, *r1Mask, *scSbMask[3], *scR1Mask[2];
  size_t rMaskWords;
  bool keepAttention = false;
  size_t attnStride = 0;  // forward owns this decision for the paired backward
  int L = 0;
};
inline void smDrop(const StructureModule& m, real* x, size_t n, int iter, int which) {
  if (m.dropRate > 0) smDropK<<<blocks(n), 256, 0, STREAM>>>(x, n, m.dropRate, m.dropKey(iter, which));
}

// MultiRigidSidechain across all N * L iteration rows in one pass (projRi = scIn1.w(ri) broadcast across the N slices)
inline void scForwardBatched(StructureModule& m, SmRun& r, int L) {
  const int C = m.C, S = m.Csc, N = m.iterations, NL = N * L;
  const size_t mw = ((size_t)NL * S + 31) / 32;
  const real* actsOut = r.acts[1];
  r.scRa = ARENA.get((size_t)NL * C);
  r.scSb[0] = ARENA.get((size_t)NL * S);
  r.scSbMask[0] = reinterpret_cast<uint32_t*>(ARENA.get((mw * sizeof(uint32_t) + sizeof(real) - 1) / sizeof(real)));
  for (int b = 0; b < 2; ++b) {
    r.scR1[b] = ARENA.get((size_t)NL * S);
    r.scSb[b + 1] = ARENA.get((size_t)NL * S);
    r.scR1Mask[b] = reinterpret_cast<uint32_t*>(ARENA.get((mw * sizeof(uint32_t) + sizeof(real) - 1) / sizeof(real)));
    r.scSbMask[b + 1] = reinterpret_cast<uint32_t*>(ARENA.get((mw * sizeof(uint32_t) + sizeof(real) - 1) / sizeof(real)));
  }
  {
    Scratch scratch;
    reluK<<<blocks((size_t)NL * C), 256, 0, STREAM>>>(r.scRa, actsOut, (size_t)NL * C);
    real* projRi = ARENA.get((size_t)L * S);
    smMm(r.ri, m.scIn1, projRi, L);
    real* sc = ARENA.get((size_t)NL * S);
    smMm(r.scRa, m.scIn, sc, NL);
    smAddBiasBroadcastReluMaskK<<<blocks((size_t)NL * S), 256, 0, STREAM>>>(
        sc, m.scIn.b.w, projRi, m.scIn1.b.w, r.scSb[0], r.scSbMask[0], N, L, S);
    for (int b = 0; b < 2; ++b) {
      smMm(r.scSb[b], m.res1[b], r.scR1[b], NL);
      smBiasReluMaskK<<<blocks((size_t)NL * S), 256, 0, STREAM>>>(r.scR1[b], m.res1[b].b.w, r.scR1Mask[b], NL, S);
      smMm(r.scR1[b], m.res2[b], r.scSb[b + 1], NL);
      smResidBiasReluMaskK<<<blocks((size_t)NL * S), 256, 0, STREAM>>>(
          sc, r.scSb[b + 1], m.res2[b].b.w, r.scSbMask[b + 1], NL, S, b == 0);
    }
  }
  m.angles.forward(r.scSb[2], r.unAll, NL);
}
// backward of MultiRigidSidechain on rows [k0 * L .. (k0 + nSlices) * L): writes dactSc [nSlices * L, C] and dinitial [L, C]
inline void scBackwardBatched(StructureModule& m, const SmRun& r, const real* dun, int k0, int nSlices,
                              real* dactSc, real* dinitial) {
  Scratch scratch;
  const int L = r.L, C = m.C, S = m.Csc, M = nSlices * L;
  const size_t offC = (size_t)k0 * L * C, offS = (size_t)k0 * L * S;
  real *dsc = ARENA.get((size_t)M * S), *dr1 = ARENA.get((size_t)M * S), *dsb = ARENA.get((size_t)M * S);
  smLinearBwd(m.angles, r.scSb[2] + offS, dun, dsc, M);
  smMaskReluBwdK<<<blocks((size_t)M * S), 256, 0, STREAM>>>(dsc, r.scSbMask[2], offS, (size_t)M * S);
  for (int b = 1; b >= 0; --b) {
    smLinearBwd(m.res2[b], r.scR1[b] + offS, dsc, dr1, M);
    smMaskReluBwdK<<<blocks((size_t)M * S), 256, 0, STREAM>>>(dr1, r.scR1Mask[b], offS, (size_t)M * S);
    smLinearBwd(m.res1[b], r.scSb[b] + offS, dr1, dsb, M);
    smMaskReluBwdAddK<<<blocks((size_t)M * S), 256, 0, STREAM>>>(dsc, dsb, r.scSbMask[b], offS, (size_t)M * S);
  }
  smLinearBwd(m.scIn, r.scRa + offC, dsc, dactSc, M);
  reluBwdK<<<blocks((size_t)M * C), 256, 0, STREAM>>>(dactSc, r.acts[1] + offC, (size_t)M * C);
  const real* dscRi = dsc;
  if (nSlices > 1) {
    real* sum = ARENA.get((size_t)L * S);
    smSumSlicesK<<<blocks((size_t)L * S), 256, 0, STREAM>>>(dsc, sum, nSlices, (size_t)L * S);
    dscRi = sum;
  }
  smLinearBwd(m.scIn1, r.ri, dscRi, dinitial, L);
  reluBwdK<<<blocks((size_t)L * C), 256, 0, STREAM>>>(dinitial, r.initial, (size_t)L * C);
}

// Replay only the quadratic softmax matrix from already saved Q and K.
// Use the same kernel, mask, tile predicate and stream in both directions.
inline void smAttentionPlane(const SmRun& r, const real* qs, const real* ks,
                             const real* qg, const real* kg, const real* mask,
                             real* attn, int L, int H, int Cs, int Pq) {
  if (Cs <= 16 && Pq <= 4)
    ipaWeightsTileK<<<dim3((unsigned)H, (unsigned)((L + 3) / 4)), 128, 0, STREAM>>>(qs, ks, qg, kg, r.b2dT, r.w, mask, attn, L, H, Cs, Pq);
  else
    ipaWeightsGenK<<<blocks((size_t)L * H, 8), 256, 0, STREAM>>>(qs, ks, qg, kg, r.b2dT, r.w, mask, attn, L, H, Cs, Pq);
}

inline void iterForwardInto(StructureModule& m, SmRun& r, real* projTmp, const real* mask, int L, int k) {
  const int H = m.H, Cs = m.Cs, Pq = m.Pq, Pv = m.Pv, C = m.C, J = Cs + 3 * Pv;
  const int Fw = m.Fw(), Wipa = m.Wipa(), Wpts = m.Wpts(), o2dOff = H * Cs + 4 * H * Pv;
  const real *act = r.acts[k], *rig = r.rigs[k];
  real *pts = r.ptsAll + (size_t)k * L * Wpts;
  real *qs = r.qsAll + (size_t)k * H * L * Cs, *ks = r.ksAll + (size_t)k * H * L * Cs;
  real *qg = r.qgAll + (size_t)k * H * L * 3 * Pq, *kg = r.kgAll + (size_t)k * H * L * 3 * Pq;
  real *V = r.vAll + (size_t)k * H * L * J, *O = r.oAll + (size_t)k * H * L * J;
  real *attn = r.attnAll + (size_t)k * r.attnStride, *fin = r.finAll + (size_t)k * L * Fw;
  real *x1 = r.x1All + (size_t)k * L * C, *t1 = r.t1All + (size_t)k * L * C;
  real *r0 = r.r0All + (size_t)k * L * C, *r1 = r.r1All + (size_t)k * L * C;
  real *x2 = r.x2All + (size_t)k * L * C, *u = r.uAll + (size_t)k * L * 6;

  mm(act, r.wIpa, projTmp, L, C, Wipa);
  ipaUnpackToGlobalK<<<(unsigned)L, 128, 0, STREAM>>>(projTmp, r.bIpa, rig, qs, ks, qg, kg, V, pts, L, H, Cs, Pq, Pv);
  smAttentionPlane(r, qs, ks, qg, kg, mask, attn, L, H, Cs, Pq);
  ipaAttnVFwd(attn, V, O, L, H, J);
  bmm(false, false, H, m.C2, L, attn, (long long)H * L, r.act2d, (long long)L * m.C2, fin + o2dOff, (long long)Fw, L);
  ipaFinalPtsK<<<(unsigned)L, 128, 0, STREAM>>>(O, rig, fin, L, H, Cs, Pv, m.C2);

  smMm(fin, m.out, x1, L);
  biasResidDropLnFwdK<<<blocks(L, 8), 256, 0, STREAM>>>(x1, m.out.b.w, act, m.attnLn.g.w, m.attnLn.b.w, t1,
                                                        r.laMean + (size_t)k * L, r.laRstd + (size_t)k * L, L, C,
                                                        m.attnLn.eps, m.dropRate, m.dropKey(k, 0), true);
  smMm(t1, m.tr0, r0, L);
  smBiasReluMaskK<<<blocks((size_t)L * C), 256, 0, STREAM>>>(r0, m.tr0.b.w, r.r0Mask + (size_t)k * r.rMaskWords, L, C);
  smMm(r0, m.tr1, r1, L);
  smBiasReluMaskK<<<blocks((size_t)L * C), 256, 0, STREAM>>>(r1, m.tr1.b.w, r.r1Mask + (size_t)k * r.rMaskWords, L, C);
  smMm(r1, m.tr2, x2, L);
  biasResidDropLnFwdK<<<blocks(L, 8), 256, 0, STREAM>>>(x2, m.tr2.b.w, t1, m.transLn.g.w, m.transLn.b.w, r.acts[k + 1],
                                                        r.ltMean + (size_t)k * L, r.ltRstd + (size_t)k * L, L, C,
                                                        m.transLn.eps, m.dropRate, m.dropKey(k, 1), false);
  smMm(r.acts[k + 1], m.quat, u, L);
  rigidUpdateTrajK<<<blocks(L, 128), 128, 0, STREAM>>>(rig, u, m.quat.b.w, r.rigs[k + 1], r.traj + (size_t)k * L * 12,
                                                       m.positionScale, L);
}

// The whole module. single [L, C], pair [L*L, C2], seqMask [L], tables (aatype, ...). Writes run.traj, every
// iteration's angles (FoldIteration makes a side chain on each, its affine before the rotation's stop), and the last
// iteration's act, atoms and group frames.
inline void smForward(StructureModule& m, SmRun& r, const real* single, const real* pair, const real* mask,
                      const ResidueTables& T, int L) {
  const int C = m.C, N = m.iterations, H = m.H, Cs = m.Cs, Pq = m.Pq, Pv = m.Pv, J = Cs + 3 * Pv;
  r.L = L;
  if (L <= 0 || N <= 0) return;
  // N+1 saved states, N*L batched rows and L*L pair-projection rows.
  if (N == INT_MAX || N > INT_MAX / L || L > INT_MAX / L) {
    fprintf(stderr, "smForward: iteration or pair rows exceed int range (N=%d L=%d)\n", N, L);
    exit(1);
  }
  const int Fw = m.Fw(), Wipa = m.Wipa(), Wpts = m.Wpts(), NL = N * L;
  const size_t pairs = (size_t)L * L;
  r.initial = ARENA.get((size_t)L * C); r.ls = lnForward(m.singleLn, single, r.initial, L);
  real* actsBuf = ARENA.get((size_t)(N + 1) * L * C);
  real* rigsBuf = ARENA.get((size_t)(N + 1) * L * 12);
  r.acts.resize(N + 1); r.rigs.resize(N + 1);
  for (int k = 0; k <= N; ++k) { r.acts[k] = actsBuf + (size_t)k * L * C; r.rigs[k] = rigsBuf + (size_t)k * L * 12; }
  r.act0 = r.acts[0];
  m.initial.forward(r.initial, r.acts[0], L);
  r.act2d = ARENA.get(pairs * m.C2); r.lp = lnForward(m.pairLn, pair, r.act2d, pairs);
  r.b2d = ARENA.get(pairs * H); m.b2d.forward(r.act2d, r.b2d, pairs);
  r.b2dT = ARENA.get(pairs * H); smTranspose2D(r.b2d, r.b2dT, pairs, H);
  r.w = ARENA.get(H);
  softplusScaleK<<<blocks(H, 32), 32, 0, STREAM>>>(m.pointWeights.w, r.w, H, sqrt((real)1 / (Pq * (real)4.5)));
  r.ri = ARENA.get((size_t)L * C); reluK<<<blocks((size_t)L * C), 256, 0, STREAM>>>(r.ri, r.initial, (size_t)L * C);
  r.wIpa = ARENA.get((size_t)C * Wipa); r.bIpa = ARENA.get(Wipa);
  packIpaWeightsK<<<blocks(std::max((size_t)C * Wipa, (size_t)Wipa)), 256, 0, STREAM>>>(ipaPack6(m), r.wIpa, r.bIpa, C);
  identityRigidK<<<blocks(L, 128), 128, 0, STREAM>>>(r.rigs[0], L);

  r.traj = ARENA.get((size_t)NL * 12);
  r.unAll = ARENA.get((size_t)NL * 14); r.anglesAll = ARENA.get((size_t)NL * 14);
  r.ptsAll = ARENA.get((size_t)NL * Wpts);
  r.qsAll = ARENA.get((size_t)NL * H * Cs); r.ksAll = ARENA.get((size_t)NL * H * Cs);
  r.qgAll = ARENA.get((size_t)NL * H * 3 * Pq); r.kgAll = ARENA.get((size_t)NL * H * 3 * Pq);
  r.vAll = ARENA.get((size_t)NL * H * J); r.oAll = ARENA.get((size_t)NL * H * J);
  const size_t plane = pairs * H;
  r.attnStride = r.keepAttention || N == 1 ? plane : 0;
  r.attnAll = ARENA.get(r.attnStride ? plane * N : plane);
  r.finAll = ARENA.get((size_t)NL * Fw);
  r.x1All = ARENA.get((size_t)NL * C); r.laMean = ARENA.get(NL); r.laRstd = ARENA.get(NL);
  r.t1All = ARENA.get((size_t)NL * C); r.r0All = ARENA.get((size_t)NL * C); r.r1All = ARENA.get((size_t)NL * C);
  r.rMaskWords = ((size_t)L * C + 31) / 32;
  const size_t rMaskReals = ((size_t)N * r.rMaskWords * sizeof(uint32_t) + sizeof(real) - 1) / sizeof(real);
  r.r0Mask = reinterpret_cast<uint32_t*>(ARENA.get(rMaskReals));
  r.r1Mask = reinterpret_cast<uint32_t*>(ARENA.get(rMaskReals));
  r.x2All = ARENA.get((size_t)NL * C); r.ltMean = ARENA.get(NL); r.ltRstd = ARENA.get(NL);
  r.uAll = ARENA.get((size_t)NL * 6);
  {
    Scratch sc;
    real* projTmp = ARENA.get((size_t)L * Wipa);
    for (int k = 0; k < N; ++k) iterForwardInto(m, r, projTmp, mask, L, k);
  }
  scForwardBatched(m, r, L);
  if (N > 1) normAnglesK<<<blocks((size_t)(N - 1) * L * 7), 256, 0, STREAM>>>(r.unAll, r.anglesAll, (N - 1) * L * 7);
  r.un = r.unAll + (size_t)(N - 1) * L * 14; r.angles = r.anglesAll + (size_t)(N - 1) * L * 14;
  r.pos14 = ARENA.get((size_t)L * 42); r.pos37 = ARENA.get((size_t)L * 111); r.frames = ARENA.get((size_t)L * 96);
  sidechainK<<<blocks(L, 128), 128, 0, STREAM>>>(r.un, r.rigs[N], m.positionScale, T, mask, r.angles, r.pos14, r.pos37, r.frames, L);
}

// cotangents (any null): dtraj [N, L, 12], dactLast [L, C] (the last act), dunAll and danglesAll [N, L, 14] (every
// iteration's angles, unnormalised and normalised), dpos14 [L, 14, 3], dpos37 [L, 37, 3] and dframes [L, 8, 12] (the
// last iteration's) -> every parameter; dsingle, dpair (added; may be null)
inline void smBackward(StructureModule& m, SmRun& r, const real* mask, const ResidueTables& T, const real* dtraj,
                       const real* dactLast, const real* dunAll, const real* danglesAll, const real* dpos14, const real* dpos37,
                       const real* dframes, real* dsingle, real* dpair) {
  Scratch scratch;
  const int L = r.L, C = m.C, N = m.iterations, H = m.H, Cs = m.Cs, Pq = m.Pq, Pv = m.Pv, J = Cs + 3 * Pv;
  if (L <= 0 || N <= 0) return;
  const int Fw = m.Fw(), Wipa = m.Wipa(), Wpts = m.Wpts(), NL = N * L, o2dOff = H * Cs + 4 * H * Pv;
  const size_t pairs = (size_t)L * L;

  real* drig = ARENA.zeros((size_t)L * 12);
  real* dinitial = ARENA.get((size_t)L * C);
  const bool allSc = (dunAll != nullptr || danglesAll != nullptr);
  const bool anySc = allSc || dpos14 || dpos37 || dframes;
  real* dactScAll = nullptr;
  if (anySc) {
    const int k0 = allSc ? 0 : (N - 1), nSlices = allSc ? N : 1;
    dactScAll = ARENA.get((size_t)nSlices * L * C);
    Scratch sc;
    real* dun = ARENA.get((size_t)nSlices * L * 14);
    if (allSc && N > 1)
      normAnglesBwdK<<<blocks((size_t)(N - 1) * L * 7), 256, 0, STREAM>>>(r.unAll, danglesAll, dun, (N - 1) * L * 7);
    const size_t lastOff = (size_t)(N - 1) * L * 14;
    sidechainBwdK<<<blocks(L, 64), 64, 0, STREAM>>>(r.unAll + lastOff, r.rigs[N], m.positionScale, T, mask,
                                                    danglesAll ? danglesAll + lastOff : nullptr, dpos14, dpos37, dframes,
                                                    dun + (size_t)(nSlices - 1) * L * 14, drig, L);
    if (dunAll) add(dun, dunAll + (size_t)k0 * L * 14, (size_t)nSlices * L * 14);
    scBackwardBatched(m, r, dun, k0, nSlices, dactScAll, dinitial);
  }

  real* dact = dactLast ? cloneR(dactLast, (size_t)L * C) : ARENA.zeros((size_t)L * C);
  real *dactPrev = ARENA.get((size_t)L * C), *drigPrev = ARENA.get((size_t)L * 12);
  const bool tiled = (Cs + 3 * Pq <= 32);
  const int qBlocks = tiled ? (L + 7) / 8 : (L + 127) / 128;
  real *dact2d = ARENA.get(pairs * m.C2), *db2dT = ARENA.get(pairs * H), *dw = ARENA.get(H);
  real *dwPart = ARENA.get((size_t)N * H * qBlocks);
  real *duAll = ARENA.get((size_t)NL * 6), *dx2All = ARENA.get((size_t)NL * C);
  real *dr1All = ARENA.get((size_t)NL * C), *dr0All = ARENA.get((size_t)NL * C);
  real *dx1All = ARENA.get((size_t)NL * C), *dprojAll = ARENA.get((size_t)NL * Wipa);

  real *dt1 = ARENA.get((size_t)L * C), *dfin = ARENA.get((size_t)L * Fw);
  real *dO = ARENA.get((size_t)H * L * J), *dV = ARENA.get((size_t)H * L * J);
  real *da = ARENA.get((size_t)L * H * L), *dS = ARENA.get((size_t)H * L * L);
  real *dqs = ARENA.get((size_t)H * L * Cs), *dks = ARENA.get((size_t)H * L * Cs);
  real *dqg = ARENA.get((size_t)H * L * 3 * Pq), *dkg = ARENA.get((size_t)H * L * 3 * Pq);

  for (int k = N; k-- > 0;) {
    const bool firstIter = (k == N - 1);
    if (allSc) add(dact, dactScAll + (size_t)k * L * C, (size_t)L * C);
    else if (anySc && firstIter) add(dact, dactScAll, (size_t)L * C);

    real *du = duAll + (size_t)k * L * 6, *dx2 = dx2All + (size_t)k * L * C;
    real *dr1 = dr1All + (size_t)k * L * C, *dr0 = dr0All + (size_t)k * L * C;
    real *dx1 = dx1All + (size_t)k * L * C, *dproj = dprojAll + (size_t)k * L * Wipa;

    rigidUpdateTrajBwdK<<<blocks(L, 128), 128, 0, STREAM>>>(r.rigs[k], r.uAll + (size_t)k * L * 6, drig,
                                                            dtraj ? dtraj + (size_t)k * L * 12 : nullptr,
                                                            m.positionScale, drigPrev, du, L);
    smMmDx(du, m.quat, dact, L, 1);

    LnSave lt{r.x2All + (size_t)k * L * C, r.ltMean + (size_t)k * L, r.ltRstd + (size_t)k * L};
    lnBackward(m.transLn, lt, dact, dx2, L, false);
    smDrop(m, dx2, (size_t)L * C, k, 1);

    smMmDx(dx2, m.tr2, dr1, L);
    smMaskReluBwdK<<<blocks((size_t)L * C), 256, 0, STREAM>>>(dr1, r.r1Mask + (size_t)k * r.rMaskWords, 0, (size_t)L * C);
    smMmDx(dr1, m.tr1, dr0, L);
    smMaskReluBwdK<<<blocks((size_t)L * C), 256, 0, STREAM>>>(dr0, r.r0Mask + (size_t)k * r.rMaskWords, 0, (size_t)L * C);
    smMmDx(dr0, m.tr0, dt1, L);
    add(dt1, dx2, (size_t)L * C);

    LnSave la{r.x1All + (size_t)k * L * C, r.laMean + (size_t)k * L, r.laRstd + (size_t)k * L};
    lnBackward(m.attnLn, la, dt1, dx1, L, false);
    smDrop(m, dx1, (size_t)L * C, k, 0);

    smMmDx(dx1, m.out, dfin, L);
    const real* O = r.oAll + (size_t)k * H * L * J;
    const real* V = r.vAll + (size_t)k * H * L * J;
    const real *qs = r.qsAll + (size_t)k * H * L * Cs, *ks = r.ksAll + (size_t)k * H * L * Cs;
    const real *qg = r.qgAll + (size_t)k * H * L * 3 * Pq, *kg = r.kgAll + (size_t)k * H * L * 3 * Pq;
    real* attn = r.attnAll + (size_t)k * r.attnStride;
    // Rebuild every time, including the first step. A previous backward
    // may already have overwritten this plane with iteration zero.
    if (!r.attnStride) smAttentionPlane(r, qs, ks, qg, kg, mask, attn, L, H, Cs, Pq);
    ipaFinalPtsBwdK<<<(unsigned)L, 128, 0, STREAM>>>(O, r.rigs[k], dfin, dO, drigPrev, L, H, Cs, Pv, m.C2);

    bmm(false, true, H, L, m.C2, dfin + o2dOff, (long long)Fw, r.act2d, (long long)L * m.C2, da, (long long)H * L, L, 0.f);
    bmm(true, false, L, m.C2, H, attn, (long long)H * L, dfin + o2dOff, (long long)Fw, dact2d, (long long)L * m.C2, L,
        firstIter ? (real)0 : (real)1);
    ipaAttnVBwd(attn, V, dO, dV, da, L, H, J);

    real* dwPartK = dwPart + (size_t)k * H * qBlocks;
    if (tiled) {
      ipaLogitsBwdTileQK<<<dim3((unsigned)H, (unsigned)qBlocks), 256, 0, STREAM>>>(
          attn, da, ks, qg, kg, r.w, dS, db2dT, dqs, dqg, dwPartK, L, H, Cs, Pq, firstIter);
      ipaLogitsBwdTileKK<<<dim3((unsigned)H, (unsigned)((L + 31) / 32)), 256, 0, STREAM>>>(
          dS, qs, qg, kg, r.w, dks, dkg, L, H, Cs, Pq);
    } else {
      ipaLogitsBwdGenQK<<<dim3((unsigned)H, (unsigned)qBlocks), 128, 0, STREAM>>>(
          attn, da, ks, qg, kg, r.w, dS, db2dT, dqs, dqg, dwPartK, L, H, Cs, Pq, firstIter);
      ipaLogitsBwdGenKK<<<blocks((size_t)L * H, 128), 128, 0, STREAM>>>(
          dS, qs, qg, kg, r.w, dks, dkg, L, H, Cs, Pq);
    }

    ipaPackGradBwdK<<<(unsigned)L, 128, 0, STREAM>>>(r.ptsAll + (size_t)k * L * Wpts, r.rigs[k], dqs, dks, dqg, dkg,
                                                     dV, dproj, drigPrev, L, H, Cs, Pq, Pv, m.stopRotGradient && k > 0);
    mmBT(dproj, r.wIpa, dactPrev, L, C, Wipa, 0.f);
    add(dactPrev, dx1, (size_t)L * C);
    std::swap(dact, dactPrev);
    std::swap(drig, drigPrev);
  }
  smReduceDwK<<<blocks(H, 32), 32, 0, STREAM>>>(dwPart, dw, N, H, qBlocks);

  // batched parameter gradients across all N * L rows at once
  smMmDw(r.acts[1], duAll, m.quat, NL);
  if (m.quat.b.g) smColSumDet(m.quat.b.g, duAll, NL, 6);
  smMmDw(r.r1All, dx2All, m.tr2, NL);
  if (m.tr2.b.g)  smColSum(m.tr2.b.g, dx2All, NL, C);
  smMmDw(r.r0All, dr1All, m.tr1, NL);
  if (m.tr1.b.g)  smColSum(m.tr1.b.g, dr1All, NL, C);
  smMmDw(r.t1All, dr0All, m.tr0, NL);
  if (m.tr0.b.g)  smColSum(m.tr0.b.g, dr0All, NL, C);
  smMmDw(r.finAll, dx1All, m.out, NL);
  if (m.out.b.g)  smColSum(m.out.b.g, dx1All, NL, C);
  {
    IpaPack6 ip = ipaPack6(m);
    bool anyW = false, anyB = false;
    for (int i = 0; i < 6; ++i) { anyW |= (ip.wg[i] != nullptr); anyB |= (ip.bg[i] != nullptr); }
    real *dwIpa = nullptr, *dbIpa = nullptr;
    if (anyW) { dwIpa = ARENA.get((size_t)C * Wipa); mmAT(r.acts[0], dprojAll, dwIpa, NL, C, Wipa, 0.f); }
    if (anyB) { dbIpa = ARENA.zeros(Wipa); smColSum(dbIpa, dprojAll, NL, Wipa); }
    if (anyW || anyB)
      unpackIpaGradsK<<<blocks(std::max((size_t)C * Wipa, (size_t)Wipa)), 256, 0, STREAM>>>(ip, dwIpa, dbIpa, C);
  }

  if (m.pointWeights.g)
    softplusScaleBwdK<<<blocks(H, 32), 32, 0, STREAM>>>(m.pointWeights.w, dw, m.pointWeights.g, H,
                                                        sqrt((real)1 / (Pq * (real)4.5)));
  real* db2d = ARENA.get(pairs * H);
  smTranspose2D(db2dT, db2d, H, pairs);
  m.b2d.backward(r.act2d, db2d, dact2d, pairs, true);
  if (dpair) lnBackward(m.pairLn, r.lp, dact2d, dpair, pairs, true);
  else { real* t = ARENA.get(pairs * m.C2); lnBackward(m.pairLn, r.lp, dact2d, t, pairs, false); }
  m.initial.backward(r.initial, dact, dinitial, L, anySc);
  if (dsingle) lnBackward(m.singleLn, r.ls, dinitial, dsingle, L, true);
  else { real* t = ARENA.get((size_t)L * C); lnBackward(m.singleLn, r.ls, dinitial, t, L, false); }
}

}  // namespace af2
}  // namespace grad
