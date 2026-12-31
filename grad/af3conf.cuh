// The AF3 lineage's confidence head for training: the pair from the trunk's plus target_feat's left/right projections
// and the pseudo-beta distogram (the coordinates detached, as AF3 trains it), its pairformer blocks (af3.cuh), and the
// PDE, PAE and per-atom pLDDT logits - the logits being what a confidence loss reads. af3/src/confidence.cuh's
// confidenceHead() is what the forward is held to (through the expectations it returns).
//
// The generic path, with protenix2's clamped-and-normalised single and pre-symmetrised PDE (LN(z + z^T) W where AF3
// takes LN(z) W + its transpose); boltz2's re-embedded pair and single (its LayerNorms, the relative encoding, the
// s_inputs projections and their outer product, its 64-bin distance embedding, the bond and bond-order terms) and split
// intra/inter-chain heads; rf3's parameter-free global norms of every input (target_feat's over the vendor's 449
// columns, its two absent columns at their normalised value) and its CA distogram; chai-1's 16-bin unmasked distance
// embedding and its pLDDT over the 37 ATOM37 slots (the logits as they are; the gather to the dense slots is a
// loss's). Not here: OpenDDE's own head.
#pragma once
#include "af3.cuh"
#include "af3denoise.cuh"
#include <climits>
#include <mutex>

namespace grad {
namespace af3 {

// the pseudo-beta distance's bin (AF3's 39 from 3.25 to 50.75 A, squared-distance bounds) and squared distance;
// mode 1 rf3's (how many of bins - 1 even bounds the distance is past), 2 chai-1's (16, from 3.375 by 18 / 14), 3
// boltz2's re-embedding (64 over 2..22 A) - each as af3's confidenceBinK / reembedBinK takes it
enum { BIN_AF3 = 0, BIN_CA = 1, BIN_CHAI = 2, BIN_REEMBED = 3 };
__global__ void confBinK(const real* beta, int n, int bins, real dmin, real dmax, int* binOut, real* sqOut, int mode = BIN_AF3) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = ij / n, j = ij % n;
  double sq = 0;
  for (int k = 0; k < 3; ++k) { double d = (double)beta[i * 3 + k] - beta[j * 3 + k]; sq += d * d; }
  // (the port squares in float: the bin of a distance within rounding of a bound follows its float32 square)
  float sqf = 0;
  for (int k = 0; k < 3; ++k) { float d = (float)beta[i * 3 + k] - (float)beta[j * 3 + k]; sqf += d * d; }
  int bin = -1;
  if (mode == BIN_CHAI) {
    float distance = sqrtf(sqf + 1e-10f);
    bin = 0;
    for (int at = 0; at < bins - 1; ++at) bin += distance > 3.375f + at * (18.f / (bins - 2));
    binOut[ij] = bin; sqOut[ij] = (real)sq; return;
  }
  if (mode == BIN_CA || mode == BIN_REEMBED) {
    double distance, lo, step;
    if (mode == BIN_CA) { distance = sqrt((double)sqf + 1e-10); lo = dmin; step = (double)(dmax - dmin) / (bins - 1); }
    else {
      double s2 = 1e-10;
      for (int k = 0; k < 3; ++k) { double d = (double)(float)beta[i * 3 + k] - (double)(float)beta[j * 3 + k]; s2 += d * d; }
      distance = sqrt(s2); lo = 2.0; step = 20.0 / 62; bins = 64;
    }
    bin = (int)((distance - lo) / step);
    if (bin < 0) bin = 0; else if (bin > bins - 1) bin = bins - 1;
    while (bin > 0 && !(distance > lo + (bin - 1) * step)) --bin;
    while (bin < bins - 1 && distance > lo + bin * step) ++bin;
    binOut[ij] = bin; sqOut[ij] = (real)sq; return;
  }
  double dist = sqrt((double)sqf);
  int b0 = (int)((dist - dmin) * ((bins - 1) / (double)(dmax - dmin)));
  if (b0 < 0) b0 = 0; else if (b0 >= bins) b0 = bins - 1;
  for (int d = -1; d <= 1; ++d) {
    int b = b0 + d;
    if (b < 0 || b >= bins) continue;
    double lo = dmin + (double)(dmax - dmin) * b / (bins - 1), hi = dmin + (double)(dmax - dmin) * (b + 1) / (bins - 1);
    double lower = lo * lo, upper = b + 1 < bins ? hi * hi : 1e8;
    if (sqf > lower && sqf < upper) { bin = b; break; }
  }
  binOut[ij] = bin; sqOut[ij] = (real)sq;
}

// pair = (base ? base : pair) + left[j] + right[i] + Wd[bin] mask + |d| Wdist
__global__ void confPairInitK(real* pair, const real* left, const real* right, const int* bin, const real* sq, const real* pm,
                              const real* Wd, const real* Wdist, int n, int C, const real* base = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / n, j = ij % n;
  real v = left[(size_t)j * C + c] + right[(size_t)i * C + c];
  if (bin[ij] >= 0) v += Wd[(size_t)bin[ij] * C + c] * (pm ? pm[ij] : (real)1);
  if (Wdist) v += sqrt(sq[ij] + (real)1e-10) * Wdist[c];
  pair[t] = (base ? base[t] : pair[t]) + v;
}
#ifndef GRAD_F64
__global__ void confPairInit4K(float4* __restrict__ pair, const float4* __restrict__ base, const float4* __restrict__ left,
                               const float4* __restrict__ right, const int* __restrict__ bin, const float* __restrict__ sq,
                               const float* __restrict__ pm, const float4* __restrict__ Wd, const float4* __restrict__ Wdist,
                               int n, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C4) return;
  const int c = (int)(t % C4); const size_t ij = t / C4; const int i = (int)(ij / n), j = (int)(ij % n);
  const float4 l = left[(size_t)j * C4 + c], r = right[(size_t)i * C4 + c];
  float4 v = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
  const int b = bin[ij];
  if (b >= 0) {
    const float m = pm ? pm[ij] : 1.f;
    const float4 wd = Wd[(size_t)b * C4 + c];
    v.x += wd.x * m; v.y += wd.y * m; v.z += wd.z * m; v.w += wd.w * m;
  }
  if (Wdist) {
    const float dist = sqrtf(sq[ij] + 1e-10f);
    const float4 wdi = Wdist[c];
    v.x += dist * wdi.x; v.y += dist * wdi.y; v.z += dist * wdi.z; v.w += dist * wdi.w;
  }
  const float4 p = base ? base[t] : pair[t];
  pair[t] = make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w);
}
#endif
inline void confPairInit(real* pair, const real* base, const real* left, const real* right, const int* bin, const real* sq,
                         const real* pm, const real* Wd, const real* Wdist, int n, int C) {
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)pair | (uintptr_t)base | (uintptr_t)left | (uintptr_t)right | (uintptr_t)Wd | (uintptr_t)Wdist) & 15)) {
    const int C4 = C / 4;
    confPairInit4K<<<blocks((size_t)n * n * C4), 256, 0, STREAM>>>(
        reinterpret_cast<float4*>(pair), reinterpret_cast<const float4*>(base), reinterpret_cast<const float4*>(left),
        reinterpret_cast<const float4*>(right), bin, sq, pm, reinterpret_cast<const float4*>(Wd),
        reinterpret_cast<const float4*>(Wdist), n, C4);
    return;
  }
#endif
  confPairInitK<<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(pair, left, right, bin, sq, pm, Wd, Wdist, n, C, base);
}

// by (token, channel): dleft (from column j = token), dright (row i = token) - kept for ef2conf.cuh
__global__ void confPairInitBwdLRK(const real* d, real* dl, real* dr, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int c = t % C, k = t / C;
  real sl = 0, sr = 0;
  for (int o = 0; o < n; ++o) { sl += d[((size_t)o * n + k) * C + c]; sr += d[((size_t)k * n + o) * C + c]; }
  dl[t] = sl; dr[t] = sr;
}

// 2D-tiled coalesced pair row/column reduction: reads d[n, n, C] ONCE, accumulating row sums (over j) in registers
// and column sums (over i) across 8 warps in shared memory; slab partials reduced deterministically without atomics.
template <bool W>
__global__ void pairRowColBwdK(const real* __restrict__ d, const real* __restrict__ a, const real* __restrict__ b,
                               real* __restrict__ partRow, real* __restrict__ partCol, int n, int C) {
  __shared__ real sm[4][8][32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int bi = blockIdx.x, bj = blockIdx.y, c = blockIdx.z * 32 + tx;
  const bool validC = c < C;
  const int i0 = bi * 16, j0 = bj * 16, iA = i0 + ty, iB = i0 + ty + 8;
  real aA = 0, aB = 0, r0 = 0, r1 = 0;
  if constexpr (W) {
    if (validC && iA < n) aA = a[(size_t)iA * C + c];
    if (validC && iB < n) aB = a[(size_t)iB * C + c];
  }
  for (int jb = 0; jb < 16; jb += 4) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = j0 + jb + q;
      real col = 0;
      if (validC && j < n) {
        real bjV = 0;
        if constexpr (W) { bjV = b[(size_t)j * C + c]; }
        if (iA < n) {
          const real v = d[((size_t)iA * n + j) * C + c];
          if constexpr (W) { r0 += v * bjV; col = v * aA; } else { r0 += v; col = v; }
        }
        if (iB < n) {
          const real v = d[((size_t)iB * n + j) * C + c];
          if constexpr (W) { r1 += v * bjV; col += v * aB; } else { r1 += v; col += v; }
        }
      }
      sm[q][ty][tx] = col;
    }
    __syncthreads();
    if (ty < 4 && validC && j0 + jb + ty < n) {
      real s = sm[ty][0][tx];
#pragma unroll
      for (int w = 1; w < 8; ++w) s += sm[ty][w][tx];
      partCol[((size_t)bi * n + j0 + jb + ty) * C + c] = s;
    }
    __syncthreads();
  }
  if (validC) {
    if (iA < n) partRow[((size_t)bj * n + iA) * C + c] = r0;
    if (iB < n) partRow[((size_t)bj * n + iB) * C + c] = r1;
  }
}
__global__ void sumPairPartialsK(const real* __restrict__ partRow, const real* __restrict__ partCol,
                                 real* __restrict__ rowOut, real* __restrict__ colOut, int parts, size_t nC) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nC) return;
  const real* p = blockIdx.y ? partCol : partRow;
  real s = 0;
  for (int k = 0; k < parts; ++k) s += p[(size_t)k * nC + i];
  (blockIdx.y ? colOut : rowOut)[i] = s;
}
#ifndef GRAD_F64
__device__ __forceinline__ float4 ldPair4(const float4* p, size_t idx) { return p[idx]; }
__device__ __forceinline__ float4 ldPair4(const uint2* p, size_t idx) {
  const uint2 u = p[idx];
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
template <bool W, class D>
__global__ void pairRowColBwd4K(const D* __restrict__ d, const float4* __restrict__ a, const float4* __restrict__ b,
                                float4* __restrict__ partRow, float4* __restrict__ partCol, int n, int C4) {
  __shared__ float4 sm[4][8][32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int bi = blockIdx.x, bj = blockIdx.y, c4 = blockIdx.z * 32 + tx;
  const bool validC = c4 < C4;
  const int i0 = bi * 16, j0 = bj * 16, iA = i0 + ty, iB = i0 + ty + 8;
  float4 aA = make_float4(0.f, 0.f, 0.f, 0.f), aB = aA, r0 = aA, r1 = aA;
  if constexpr (W) {
    if (validC && iA < n) aA = a[(size_t)iA * C4 + c4];
    if (validC && iB < n) aB = a[(size_t)iB * C4 + c4];
  }
  for (int jb = 0; jb < 16; jb += 4) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = j0 + jb + q;
      float4 col = make_float4(0.f, 0.f, 0.f, 0.f);
      if (validC && j < n) {
        float4 bj4 = col;
        if constexpr (W) { bj4 = b[(size_t)j * C4 + c4]; }
        if (iA < n) {
          const float4 v = ldPair4(d, ((size_t)iA * n + j) * C4 + c4);
          if constexpr (W) {
            r0.x += v.x * bj4.x; r0.y += v.y * bj4.y; r0.z += v.z * bj4.z; r0.w += v.w * bj4.w;
            col = make_float4(v.x * aA.x, v.y * aA.y, v.z * aA.z, v.w * aA.w);
          } else {
            r0.x += v.x; r0.y += v.y; r0.z += v.z; r0.w += v.w;
            col = v;
          }
        }
        if (iB < n) {
          const float4 v = ldPair4(d, ((size_t)iB * n + j) * C4 + c4);
          if constexpr (W) {
            r1.x += v.x * bj4.x; r1.y += v.y * bj4.y; r1.z += v.z * bj4.z; r1.w += v.w * bj4.w;
            col.x += v.x * aB.x; col.y += v.y * aB.y; col.z += v.z * aB.z; col.w += v.w * aB.w;
          } else {
            r1.x += v.x; r1.y += v.y; r1.z += v.z; r1.w += v.w;
            col.x += v.x; col.y += v.y; col.z += v.z; col.w += v.w;
          }
        }
      }
      sm[q][ty][tx] = col;
    }
    __syncthreads();
    if (ty < 4 && validC && j0 + jb + ty < n) {
      float4 s = sm[ty][0][tx];
#pragma unroll
      for (int w = 1; w < 8; ++w) { const float4 v = sm[ty][w][tx]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
      partCol[((size_t)bi * n + j0 + jb + ty) * C4 + c4] = s;
    }
    __syncthreads();
  }
  if (validC) {
    if (iA < n) partRow[((size_t)bj * n + iA) * C4 + c4] = r0;
    if (iB < n) partRow[((size_t)bj * n + iB) * C4 + c4] = r1;
  }
}
__global__ void sumPairPartials4K(const float4* __restrict__ partRow, const float4* __restrict__ partCol,
                                  float4* __restrict__ rowOut, float4* __restrict__ colOut, int parts, size_t nC4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nC4) return;
  const float4* p = blockIdx.y ? partCol : partRow;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < parts; ++k) { const float4 v = p[(size_t)k * nC4 + i]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
  (blockIdx.y ? colOut : rowOut)[i] = s;
}
#endif
inline void confPairInitBwdLR(const real* d, real* dl, real* dr, int n, int C) {
  if (!n || !C) return;
  const int G = (n + 15) / 16;
  Scratch sc;
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)d | (uintptr_t)dl | (uintptr_t)dr) & 15)) {
    const int C4 = C / 4;
    float4 *pR = G == 1 ? reinterpret_cast<float4*>(dr) : reinterpret_cast<float4*>(ARENA.get((size_t)G * n * C)),
           *pC = G == 1 ? reinterpret_cast<float4*>(dl) : reinterpret_cast<float4*>(ARENA.get((size_t)G * n * C));
    pairRowColBwd4K<false><<<dim3(G, G, (C4 + 31) / 32), dim3(32, 8), 0, STREAM>>>(
        reinterpret_cast<const float4*>(d), nullptr, nullptr, pR, pC, n, C4);
    if (G > 1) sumPairPartials4K<<<dim3(blocks((size_t)n * C4), 2), 256, 0, STREAM>>>(
        pR, pC, reinterpret_cast<float4*>(dr), reinterpret_cast<float4*>(dl), G, (size_t)n * C4);
    return;
  }
#endif
  real *pR = G == 1 ? dr : ARENA.get((size_t)G * n * C), *pC = G == 1 ? dl : ARENA.get((size_t)G * n * C);
  pairRowColBwdK<false><<<dim3(G, G, (C + 31) / 32), dim3(32, 8), 0, STREAM>>>(d, nullptr, nullptr, pR, pC, n, C);
  if (G > 1) sumPairPartialsK<<<dim3(blocks((size_t)n * C), 2), 256, 0, STREAM>>>(pR, pC, dr, dl, G, (size_t)n * C);
}

// by channel: the distogram's rows and the distance weight - a block a slab of pairs and of 128 channels, each bin's sum
// in shared memory, added in once a block (one thread a channel over all n^2 pairs was 129 ms at 512 tokens: 2 blocks)
__global__ void confPairInitBwdWK(const real* d, const int* bin, const real* sq, const real* pm, real* dWd, real* dWdist, int n,
                                  int C, int bins) {
  extern __shared__ __align__(16) unsigned char cpiSm[];
  real* acc = reinterpret_cast<real*>(cpiSm);   // [bins][128]
  const int tc = threadIdx.x, c = blockIdx.y * 128 + tc;
  for (int i = tc; i < bins * 128; i += 128) acc[i] = 0;
  __syncthreads();
  const size_t nn = (size_t)n * n, per = (nn + gridDim.x - 1) / gridDim.x, i0 = blockIdx.x * per, i1 = i0 + per < nn ? i0 + per : nn;
  real sd = 0;
  if (c < C)
    for (size_t ij = i0; ij < i1; ++ij) {
      const int b = dWd ? bin[ij] : -1;
      const real m = (b >= 0 && pm) ? pm[ij] : (real)1;
      if ((b < 0 || m == 0) && !dWdist) continue;
      const real g = d[ij * C + c];
      if (b >= 0 && m != 0) acc[b * 128 + tc] += g * m;
      if (dWdist) sd += g * sqrt(sq[ij] + (real)1e-10);
    }
  if (c >= C) return;
  for (int b = 0; b < bins; ++b) if (dWd && acc[b * 128 + tc] != 0) addFxT(&dWd[(size_t)b * C + c], acc[b * 128 + tc]);
  if (dWdist) addFxT(&dWdist[c], sd);
}
// Dynamic memory limits are properties of the kernel on the current device.
// Read the runtime value under the same lock as the increase. A smaller
// concurrent call must never lower a limit between setup and launch.
template <class Kernel>
inline void confOptInShared(Kernel kernel, size_t bytes) {
  if (bytes <= 48 * 1024) return;
  if (bytes > INT_MAX) {
    fprintf(stderr, "confidence: shared memory request too large (%zu bytes)\n", bytes);
    exit(1);
  }
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  cudaFuncAttributes attr{};
  GK(cudaFuncGetAttributes(&attr, kernel));
  if (attr.maxDynamicSharedSizeBytes < (int)bytes)
    GK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

inline void confPairInitBwdW(const real* d, const int* bin, const real* sq, const real* pm, real* dWd, real* dWdist, int n, int C, int bins) {
  if (!dWd && !dWdist) return;
  const size_t smem = (size_t)bins * 128 * sizeof(real);
  confOptInShared(confPairInitBwdWK, smem);
  { FxScope fxs({{dWd, (size_t)bins * C}, {dWdist, (size_t)C}}); confPairInitBwdWK<<<dim3(432, (C + 127) / 128), 128, smem, STREAM>>>(d, bin, sq, pm, dWd, dWdist, n, C, bins); }
}

__global__ void clampFwdK(const real* x, real* y, real lim, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = clampNan(x[t], -lim, lim);
}
__global__ void clampBwdK(const real* x, real* d, real lim, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n && (x[t] > lim || x[t] < -lim)) d[t] = 0;
}

// out (+)= x + x^T (by pair), upper-triangle vectorized so each pair {ij, ji} is read once
__global__ void pairSymK(const real* x, real* out, int n, int C, bool accumulate = false) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / n, j = ij % n;
  real v = x[t] + x[((size_t)j * n + i) * C + c];
  if (accumulate) out[t] += v; else out[t] = v;
}
#ifndef GRAD_F64
__device__ __forceinline__ void stSym4(float4* p, size_t idx, float4 s, bool acc) {
  if (acc) { const float4 o = p[idx]; p[idx] = make_float4(o.x + s.x, o.y + s.y, o.z + s.z, o.w + s.w); }
  else p[idx] = s;
}
__device__ __forceinline__ void stSym4(uint2* p, size_t idx, float4 s, bool) {
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(s.x, s.y), r1 = __floats2bfloat162_rn(s.z, s.w);
  p[idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1));
}
template <class Out, bool ACC, bool C16>
__global__ void pairSymUpper4K(const float4* __restrict__ x, Out* __restrict__ out, int n, int C4) {
  const int b = (int)blockIdx.x;
  int bj = (int)((sqrtf(8.f * (float)b + 1.f) - 1.f) * 0.5f);
  while ((bj + 1) * (bj + 2) / 2 <= b) ++bj;
  while (bj * (bj + 1) / 2 > b) --bj;
  const int bi = b - bj * (bj + 1) / 2;
  const int i0 = bi * 8, j0 = bj * 8;
  const int c4 = C16 ? (threadIdx.x & 15) : ((int)blockIdx.y * 32 + (threadIdx.x & 31));
  const int pg = C16 ? (threadIdx.x >> 4) : (threadIdx.x >> 5);
  constexpr int STEP = C16 ? 16 : 8, ITERS = C16 ? 4 : 8;
  if (c4 >= C4) return;
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int p = it * STEP + pg, i = i0 + (p >> 3), j = j0 + (p & 7);
    if (i < n && j < n && i <= j) {
      const size_t ij = ((size_t)i * n + j) * C4 + c4;
      if (i == j) {
        const float4 a = x[ij];
        stSym4(out, ij, make_float4(a.x + a.x, a.y + a.y, a.z + a.z, a.w + a.w), ACC);
      } else {
        const size_t ji = ((size_t)j * n + i) * C4 + c4;
        const float4 a = x[ij], t = x[ji];
        const float4 s = make_float4(a.x + t.x, a.y + t.y, a.z + t.z, a.w + t.w);
        stSym4(out, ij, s, ACC);
        stSym4(out, ji, s, ACC);
      }
    }
  }
}
__global__ void pairSymToBfK(const float* x, bf* out, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n);
  out[t] = __float2bfloat16(x[t] + x[((size_t)j * n + i) * C + c]);
}
inline void pairSymToBf(const float* x, bf* out, int n, int C) {
  if (!n || !C) return;
  if (C % 4 == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)out & 7) == 0) {
    const int C4 = C / 4, NT = (n + 7) / 8, tri = NT * (NT + 1) / 2;
    if (C4 == 16) pairSymUpper4K<uint2, false, true><<<tri, 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(out), n, 16);
    else pairSymUpper4K<uint2, false, false><<<dim3(tri, (C4 + 31) / 32), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(out), n, C4);
    return;
  }
  pairSymToBfK<<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(x, out, n, C);
}
#endif
inline void pairSym(const real* x, real* out, int n, int C, bool accumulate = false) {
  if (!n || !C) return;
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)x | (uintptr_t)out) & 15)) {
    const int C4 = C / 4, NT = (n + 7) / 8, tri = NT * (NT + 1) / 2;
    if (C4 == 16) {
      if (accumulate) pairSymUpper4K<float4, true, true><<<tri, 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n, 16);
      else pairSymUpper4K<float4, false, true><<<tri, 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n, 16);
    } else {
      const dim3 gr(tri, (C4 + 31) / 32);
      if (accumulate) pairSymUpper4K<float4, true, false><<<gr, 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n, C4);
      else pairSymUpper4K<float4, false, false><<<gr, 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n, C4);
    }
    return;
  }
#endif
  pairSymK<<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(x, out, n, C, accumulate);
}

// boltz2's re-embedded pair terms: bonds * wb + wbt[order] + unspecified, and back
__global__ void reembedTermsK(real* pair, const real* bonds, const real* orders, const real* wb, const real* wbt,
                              const real* un, size_t pairs, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * C) return;
  int c = t % C; size_t ij = t / C;
  int o = orders ? bondTypeRow((int)orders[ij]) : 0;
  pair[t] += (bonds ? bonds[ij] * wb[c] : 0) + wbt[(size_t)o * C + c] + un[c];
}
__global__ void reembedTermsBwdK(const real* d, const real* bonds, const real* orders, real* dwb, real* dwbt, real* dun,
                                 size_t pairs, int C) {
  __shared__ real acc[7][128];
  const int tc = threadIdx.x, c = blockIdx.y * 128 + tc;
  for (int o = 0; o < 7; ++o) acc[o][tc] = 0;
  const size_t per = (pairs + gridDim.x - 1) / gridDim.x, i0 = blockIdx.x * per, i1 = i0 + per < pairs ? i0 + per : pairs;
  if (c >= C) return;
  real sb = 0, su = 0;
  for (size_t ij = i0; ij < i1; ++ij) {
    real g = d[ij * C + c];
    int o = orders ? bondTypeRow((int)orders[ij]) : 0;
    acc[o][tc] += g;
    if (bonds) sb += bonds[ij] * g;
    su += g;
  }
  for (int o = 0; o < 7; ++o) if (dwbt && acc[o][tc] != 0) addFxT(&dwbt[(size_t)o * C + c], acc[o][tc]);
  if (bonds && dwb) addFxT(&dwb[c], sb);
  if (dun) addFxT(&dun[c], su);
}

// what the re-embedding and the split heads read (null where a head has neither)
struct ConfidenceBatch {
  const int *ri, *ti, *asym, *ent, *sym; const real *bonds, *orders;
  // (a recipe's own term on the re-embedded pair, and its backward: Boltz-2's contact conditioning)
  std::function<void(real*)> pairTerm = {};
  std::function<void(const real*)> pairTermBackward = {};
};

// Sparse 4-hot relative encoding indices (matching af3denoise.cuh's relposK: 139 columns, at most 4 active per pair)
// fused with Boltz-2's pair init and bond/contact terms so neither the 139-wide one-hot nor 3 extra pair passes run.
__device__ __forceinline__ void relposCols(const int* ri, const int* ti, const int* asym, const int* ent, const int* sym,
                                           int i, int j, int& c0, int& c1, bool& sameEnt, int& c3) {
  auto clp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  const bool sameChain = asym[i] == asym[j];
  sameEnt = ent[i] == ent[j];
  c0 = sameChain ? clp(ri[i] - ri[j] + 32, 64) : 65;
  c1 = 66 + (sameChain && ri[i] == ri[j] ? clp(ti[i] - ti[j] + 32, 64) : 65);
  c3 = 133 + (sameEnt ? clp(sym[i] - sym[j] + 2, 4) : 5);
}
__global__ void reembedPairInitK(real* pair, const real* left, const real* right, const int* bin, const real* pm,
                                 const real* Wd, const real* bonds, const real* orders, const real* wb, const real* wbt,
                                 const real* un, const real* Wrel, const int* ri, const int* ti, const int* asym,
                                 const int* ent, const int* sym, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n);
  real p = pair[t];
  if (Wrel) {
    int c0, c1, c3; bool se;
    relposCols(ri, ti, asym, ent, sym, i, j, c0, c1, se, c3);
    p += Wrel[(size_t)c0 * C + c] + Wrel[(size_t)c1 * C + c] + (se ? Wrel[(size_t)132 * C + c] : (real)0) + Wrel[(size_t)c3 * C + c];
  }
  real v = left[(size_t)j * C + c] + right[(size_t)i * C + c];
  if (bin[ij] >= 0) v += Wd[(size_t)bin[ij] * C + c] * (pm ? pm[ij] : (real)1);
  p += v;
  const int o = orders ? bondTypeRow((int)orders[ij]) : 0;
  p += (bonds ? bonds[ij] * wb[c] : (real)0) + wbt[(size_t)o * C + c] + un[c];
  pair[t] = p;
}
#ifndef GRAD_F64
__global__ void reembedPairInit4K(float4* __restrict__ pair, const float4* __restrict__ left, const float4* __restrict__ right,
                                  const int* __restrict__ bin, const float* __restrict__ pm, const float4* __restrict__ Wd,
                                  const float* __restrict__ bonds, const float* __restrict__ orders, const float4* __restrict__ wb,
                                  const float4* __restrict__ wbt, const float4* __restrict__ un, const float4* __restrict__ Wrel,
                                  const int* __restrict__ ri, const int* __restrict__ ti, const int* __restrict__ asym,
                                  const int* __restrict__ ent, const int* __restrict__ sym, int n, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C4) return;
  const int c = (int)(t % C4); const size_t ij = t / C4; const int i = (int)(ij / n), j = (int)(ij % n);
  float4 p = pair[t];
  if (Wrel) {
    int c0, c1, c3; bool se;
    relposCols(ri, ti, asym, ent, sym, i, j, c0, c1, se, c3);
    const float4 r0 = Wrel[(size_t)c0 * C4 + c], r1 = Wrel[(size_t)c1 * C4 + c], r3 = Wrel[(size_t)c3 * C4 + c];
    float4 rv = make_float4(r0.x + r1.x + r3.x, r0.y + r1.y + r3.y, r0.z + r1.z + r3.z, r0.w + r1.w + r3.w);
    if (se) { const float4 r2 = Wrel[(size_t)132 * C4 + c]; rv.x += r2.x; rv.y += r2.y; rv.z += r2.z; rv.w += r2.w; }
    p.x += rv.x; p.y += rv.y; p.z += rv.z; p.w += rv.w;
  }
  const float4 l = left[(size_t)j * C4 + c], r = right[(size_t)i * C4 + c];
  float4 v = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
  const int b = bin[ij];
  if (b >= 0) {
    const float m = pm ? pm[ij] : 1.f;
    const float4 wd = Wd[(size_t)b * C4 + c];
    v.x += wd.x * m; v.y += wd.y * m; v.z += wd.z * m; v.w += wd.w * m;
  }
  p.x += v.x; p.y += v.y; p.z += v.z; p.w += v.w;
  const int o = orders ? bondTypeRow((int)orders[ij]) : 0;
  const float4 bt = wbt[(size_t)o * C4 + c], u = un[c];
  float4 tv = make_float4(bt.x + u.x, bt.y + u.y, bt.z + u.z, bt.w + u.w);
  if (bonds) {
    const float bnd = bonds[ij]; const float4 bw = wb[c];
    tv.x += bnd * bw.x; tv.y += bnd * bw.y; tv.z += bnd * bw.z; tv.w += bnd * bw.w;
  }
  pair[t] = make_float4(p.x + tv.x, p.y + tv.y, p.z + tv.z, p.w + tv.w);
}
#endif
inline void reembedPairInit(real* pair, const real* left, const real* right, const int* bin, const real* pm, const real* Wd,
                            const real* bonds, const real* orders, const real* wb, const real* wbt, const real* un,
                            const real* Wrel, const ConfidenceBatch& cb, int n, int C) {
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)pair | (uintptr_t)left | (uintptr_t)right | (uintptr_t)Wd | (uintptr_t)wb |
                       (uintptr_t)wbt | (uintptr_t)un | (uintptr_t)Wrel) & 15)) {
    const int C4 = C / 4;
    reembedPairInit4K<<<blocks((size_t)n * n * C4), 256, 0, STREAM>>>(
        reinterpret_cast<float4*>(pair), reinterpret_cast<const float4*>(left), reinterpret_cast<const float4*>(right),
        bin, pm, reinterpret_cast<const float4*>(Wd), bonds, orders, reinterpret_cast<const float4*>(wb),
        reinterpret_cast<const float4*>(wbt), reinterpret_cast<const float4*>(un), reinterpret_cast<const float4*>(Wrel),
        cb.ri, cb.ti, cb.asym, cb.ent, cb.sym, n, C4);
    return;
  }
#endif
  reembedPairInitK<<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(
      pair, left, right, bin, pm, Wd, bonds, orders, wb, wbt, un, Wrel, cb.ri, cb.ti, cb.asym, cb.ent, cb.sym, n, C);
}
// Fused backward for distW [bins, C], bondW [C], bondType [7, C], unspecified [C] and relPos [139, C] in one pass over dz.
template <int BW>
__global__ void reembedPairInitBwdK(const real* __restrict__ d, const int* __restrict__ bin, const real* __restrict__ pm,
                                    const real* __restrict__ bonds, const real* __restrict__ orders,
                                    const int* __restrict__ ri, const int* __restrict__ ti, const int* __restrict__ asym,
                                    const int* __restrict__ ent, const int* __restrict__ sym,
                                    real* dWd, real* dwb, real* dwbt, real* dun, real* dWrel, int n, int C, int bins) {
  extern __shared__ __align__(16) unsigned char rpiSm[];
  real* acc = reinterpret_cast<real*>(rpiSm);   // [bins + 7 + 139][BW]
  const int tc = threadIdx.x, c = blockIdx.y * BW + tc;
  if (c >= C) return;
  const int rows = bins + 146;
  for (int r = 0; r < rows; ++r) acc[r * BW + tc] = 0;
  real* accBt = acc + bins * BW;
  real* accRel = acc + (bins + 7) * BW;
  const size_t nn = (size_t)n * n, per = (nn + gridDim.x - 1) / gridDim.x, i0 = blockIdx.x * per, i1 = i0 + per < nn ? i0 + per : nn;
  real sb = 0, su = 0;
  for (size_t ij = i0; ij < i1; ++ij) {
    const real g = d[ij * C + c];
    if (dWd) { const int b = bin[ij]; if (b >= 0) acc[b * BW + tc] += g * (pm ? pm[ij] : (real)1); }
    if (dwbt) { const int o = orders ? bondTypeRow((int)orders[ij]) : 0; accBt[o * BW + tc] += g; }
    if (bonds && dwb) sb += bonds[ij] * g;
    if (dun) su += g;
    if (dWrel) {
      int c0, c1, c3; bool se;
      relposCols(ri, ti, asym, ent, sym, (int)(ij / n), (int)(ij % n), c0, c1, se, c3);
      accRel[c0 * BW + tc] += g; accRel[c1 * BW + tc] += g;
      if (se) accRel[132 * BW + tc] += g;
      accRel[c3 * BW + tc] += g;
    }
  }
  if (dWd) for (int b = 0; b < bins; ++b) if (acc[b * BW + tc] != 0) addFxT(&dWd[(size_t)b * C + c], acc[b * BW + tc]);
  if (dwbt) for (int o = 0; o < 7; ++o) if (accBt[o * BW + tc] != 0) addFxT(&dwbt[(size_t)o * C + c], accBt[o * BW + tc]);
  if (bonds && dwb && sb != 0) addFxT(&dwb[c], sb);
  if (dun && su != 0) addFxT(&dun[c], su);
  if (dWrel) for (int r = 0; r < 139; ++r) if (accRel[r * BW + tc] != 0) addFxT(&dWrel[(size_t)r * C + c], accRel[r * BW + tc]);
}
inline void reembedPairInitBwd(const real* d, const int* bin, const real* pm, const ConfidenceBatch& cb,
                               real* dWd, real* dwb, real* dwbt, real* dun, real* dWrel, int n, int C, int bins) {
  if (!dWd && !(cb.bonds && dwb) && !dwbt && !dun && !dWrel) return;
  constexpr int BW = sizeof(real) == 4 ? 64 : 32;
  const size_t smem = ((size_t)bins + 146u) * BW * sizeof(real);
  confOptInShared(reembedPairInitBwdK<BW>, smem);
  FxScope fxs({{dWd, (size_t)bins * C}, {dwb, (size_t)C}, {dwbt, (size_t)7 * C}, {dun, (size_t)C}, {dWrel, (size_t)139 * C}});
  reembedPairInitBwdK<BW><<<dim3(432, (C + BW - 1) / BW), BW, smem, STREAM>>>(
      d, bin, pm, cb.bonds, cb.orders, cb.ri, cb.ti, cb.asym, cb.ent, cb.sym, dWd, dwb, dwbt, dun, dWrel, n, C, bins);
}

// pair[i, j] += a[i] * b[j] (by channel), and back - scalar kernels kept for ef2conf.cuh
__global__ void outerRowsK(const real* a, const real* b, real* out, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / n, j = ij % n;
  out[t] = a[(size_t)i * C + c] * b[(size_t)j * C + c];
}
__global__ void outerRowsBwdK(const real* d, const real* a, const real* b, real* da, real* db, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int c = t % C, k = t / C;
  real sa = 0, sb = 0;
  for (int o = 0; o < n; ++o) { sa += d[((size_t)k * n + o) * C + c] * b[(size_t)o * C + c]; sb += d[((size_t)o * n + k) * C + c] * a[(size_t)o * C + c]; }
  da[t] = sa; db[t] = sb;
}
#ifndef GRAD_F64
__global__ void outerRows4K(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ out, int n, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C4) return;
  const int c = (int)(t % C4); const size_t ij = t / C4; const int i = (int)(ij / n), j = (int)(ij % n);
  const float4 u = a[(size_t)i * C4 + c], v = b[(size_t)j * C4 + c];
  out[t] = make_float4(u.x * v.x, u.y * v.y, u.z * v.z, u.w * v.w);
}
__global__ void outerRowsBf4K(const float4* __restrict__ a, const float4* __restrict__ b, uint2* __restrict__ out, int n, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C4) return;
  const int c = (int)(t % C4); const size_t ij = t / C4; const int i = (int)(ij / n), j = (int)(ij % n);
  const float4 u = a[(size_t)i * C4 + c], v = b[(size_t)j * C4 + c];
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(u.x * v.x, u.y * v.y), r1 = __floats2bfloat162_rn(u.z * v.z, u.w * v.w);
  out[t] = make_uint2(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1));
}
__global__ void outerRowsBfK(const float* a, const float* b, bf* out, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n);
  out[t] = __float2bfloat16(a[(size_t)i * C + c] * b[(size_t)j * C + c]);
}
inline void outerRowsBf(const float* a, const float* b, bf* out, int n, int C) {
  if (C % 4 == 0 && !(((uintptr_t)a | (uintptr_t)b) & 15) && !((uintptr_t)out & 7)) {
    const int C4 = C / 4;
    outerRowsBf4K<<<blocks((size_t)n * n * C4), 256, 0, STREAM>>>(
        reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), reinterpret_cast<uint2*>(out), n, C4);
    return;
  }
  outerRowsBfK<<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(a, b, out, n, C);
}
inline void outerRowsBwdBf(const bf* d, const float* a, const float* b, float* da, float* db, int n, int C) {
  if (!n || !C) return;
  const int G = (n + 15) / 16, C4 = C / 4;
  Scratch sc;
  float4 *pR = G == 1 ? reinterpret_cast<float4*>(da) : reinterpret_cast<float4*>(ARENA.get((size_t)G * n * C)),
         *pC = G == 1 ? reinterpret_cast<float4*>(db) : reinterpret_cast<float4*>(ARENA.get((size_t)G * n * C));
  pairRowColBwd4K<true><<<dim3(G, G, (C4 + 31) / 32), dim3(32, 8), 0, STREAM>>>(
      reinterpret_cast<const uint2*>(d), reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), pR, pC, n, C4);
  if (G > 1) sumPairPartials4K<<<dim3(blocks((size_t)n * C4), 2), 256, 0, STREAM>>>(
      pR, pC, reinterpret_cast<float4*>(da), reinterpret_cast<float4*>(db), G, (size_t)n * C4);
}
#endif
inline void outerRows(const real* a, const real* b, real* out, int n, int C) {
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15)) {
    const int C4 = C / 4;
    outerRows4K<<<blocks((size_t)n * n * C4), 256, 0, STREAM>>>(
        reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), reinterpret_cast<float4*>(out), n, C4);
    return;
  }
#endif
  outerRowsK<<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(a, b, out, n, C);
}
inline void outerRowsBwd(const real* d, const real* a, const real* b, real* da, real* db, int n, int C) {
  if (!n || !C) return;
  const int G = (n + 15) / 16;
  Scratch sc;
#ifndef GRAD_F64
  if (C % 4 == 0 && !(((uintptr_t)d | (uintptr_t)a | (uintptr_t)b | (uintptr_t)da | (uintptr_t)db) & 15)) {
    const int C4 = C / 4;
    float4 *pR = G == 1 ? reinterpret_cast<float4*>(da) : reinterpret_cast<float4*>(ARENA.get((size_t)G * n * C)),
           *pC = G == 1 ? reinterpret_cast<float4*>(db) : reinterpret_cast<float4*>(ARENA.get((size_t)G * n * C));
    pairRowColBwd4K<true><<<dim3(G, G, (C4 + 31) / 32), dim3(32, 8), 0, STREAM>>>(
        reinterpret_cast<const float4*>(d), reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), pR, pC, n, C4);
    if (G > 1) sumPairPartials4K<<<dim3(blocks((size_t)n * C4), 2), 256, 0, STREAM>>>(
        pR, pC, reinterpret_cast<float4*>(da), reinterpret_cast<float4*>(db), G, (size_t)n * C4);
    return;
  }
#endif
  real *pR = G == 1 ? da : ARENA.get((size_t)G * n * C), *pC = G == 1 ? db : ARENA.get((size_t)G * n * C);
  pairRowColBwdK<true><<<dim3(G, G, (C + 31) / 32), dim3(32, 8), 0, STREAM>>>(d, a, b, pR, pC, n, C);
  if (G > 1) sumPairPartialsK<<<dim3(blocks((size_t)n * C), 2), 256, 0, STREAM>>>(pR, pC, da, db, G, (size_t)n * C);
}

// the split heads: where the two tokens' chains differ the inter-chain logits, else the intra; and back
__global__ void interMergeK(real* logits, const real* inter, const int* asym, int n, int bins) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * bins) return;
  size_t ij = t / bins;
  if (asym[ij / n] != asym[ij % n]) logits[t] = inter[t];
}
__global__ void interSplitK(const real* d, real* dIntra, real* dInter, const int* asym, int n, int bins) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * bins) return;
  size_t ij = t / bins;
  bool inter = asym[ij / n] != asym[ij % n];
  dIntra[t] = inter ? 0 : d[t]; dInter[t] = inter ? d[t] : 0;
}

#ifndef GRAD_F64
// Packed multi-Linear helpers (up to 5 bias-free non-transposed Linears sharing one [M, K] input):
// pads odd K up to Kp = (K + 7) & ~7 in BF16 mode so cuBLASLt Tensor Cores run at 16-byte leading dimensions.
struct ConfPack {
  const float* w[5]; float* g[5];
  float* out[5]; const float* dy[5];
  float beta[5];
  int off[6];
  int n = 0;
};
template <class WOut>
__global__ void confPackWK(ConfPack p, WOut* W, const float* dW, int K, int Kp, bool back) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)Kp * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt);
  if (k >= K) { if (!back) W[i] = (WOut)0.f; return; }
  int r = 0;
  while (col >= p.off[r + 1]) ++r;
  const int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  const size_t at = (size_t)k * N + j;
  if (back) { if (p.g[r]) p.g[r][at] += dW[i]; }
  else W[i] = (WOut)p.w[r][at];
}
__global__ void confPadToBfK(const float* __restrict__ x, bf* __restrict__ xb, int M, int K, int Kp) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * Kp) return;
  const int m = (int)(i / Kp), k = (int)(i % Kp);
  xb[i] = __float2bfloat16(k < K ? x[(size_t)m * K + k] : 0.f);
}
__global__ void confUnpadRowsK(const float* __restrict__ dxp, float* __restrict__ dx, int M, int K, int Kp, bool acc) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * K) return;
  const int m = (int)(i / K), k = (int)(i % K);
  const float v = dxp[(size_t)m * Kp + k];
  if (acc) dx[i] += v; else dx[i] = v;
}
__global__ void confScatterColsK(const float* __restrict__ y, ConfPack p, int M) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * Nt) return;
  const int m = (int)(i / Nt), col = (int)(i % Nt);
  int r = 0;
  while (col >= p.off[r + 1]) ++r;
  const int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  float& dst = p.out[r][(size_t)m * N + j];
  dst = p.beta[r] != 0.f ? dst + y[i] : y[i];
}
template <class DYOut>
__global__ void confGatherColsK(ConfPack p, DYOut* __restrict__ dy, int M) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * Nt) return;
  const int m = (int)(i / Nt), col = (int)(i % Nt);
  int r = 0;
  while (col >= p.off[r + 1]) ++r;
  const int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  dy[i] = (DYOut)p.dy[r][(size_t)m * N + j];
}
inline ConfPack makeConfPack(std::initializer_list<const Linear*> ls, std::initializer_list<float*> outs = {},
                             std::initializer_list<float> betas = {}, std::initializer_list<const float*> dys = {}) {
  ConfPack p{};
  int r = 0;
  for (const Linear* l : ls) { p.w[r] = l->w.w; p.g[r] = l->w.g; p.off[r + 1] = p.off[r] + l->N; ++r; }
  p.n = r;
  r = 0; for (float* o : outs) p.out[r++] = o;
  r = 0; for (float b : betas) p.beta[r++] = b;
  r = 0; for (const float* d : dys) p.dy[r++] = d;
  return p;
}
inline bool confCanPack(std::initializer_list<const Linear*> ls, bool wantBf) {
  int K = -1;
  for (const Linear* l : ls) {
    if (l->hasBias || l->trans) return false;
    if (K < 0) K = l->K; else if (l->K != K) return false;
    if (wantBf && (l->N % 8 != 0)) return false;
  }
  return K > 0;
}
inline void confGroupFwd(std::initializer_list<const Linear*> ls, const float* x, const bf* xbSaved,
                         std::initializer_list<float*> outs, std::initializer_list<float> betas, int M) {
  const int K = (*ls.begin())->K;
  if (BF16 && xbSaved && confCanPack(ls, true)) {
    Scratch sc;
    const ConfPack p = makeConfPack(ls, outs, betas);
    const int Kp = (K + 7) & ~7, Nt = p.off[p.n];
    bf* W = bfGet((size_t)Kp * Nt);
    confPackWK<<<blocks((size_t)Kp * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, Kp, false);
    float* y = ARENA.get((size_t)M * Nt);
    mmBf(xbSaved, W, y, M, Kp, Nt, 0.f);
    confScatterColsK<<<blocks((size_t)M * Nt), 256, 0, STREAM>>>(y, p, M);
    return;
  }
  if (!BF16 && confCanPack(ls, false)) {
    Scratch sc;
    const ConfPack p = makeConfPack(ls, outs, betas);
    const int Nt = p.off[p.n];
    float* W = ARENA.get((size_t)K * Nt);
    confPackWK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, K, false);
    float* y = ARENA.get((size_t)M * Nt);
    mm(x, W, y, M, K, Nt, 0.f);
    confScatterColsK<<<blocks((size_t)M * Nt), 256, 0, STREAM>>>(y, p, M);
    return;
  }
  auto oi = outs.begin(); auto bi = betas.begin();
  for (const Linear* l : ls) { l->forward(x, *oi++, M, *bi++); }
}
inline void confGroupBwd(std::initializer_list<Linear*> ls, const float* x, const bf* xbSaved,
                         std::initializer_list<const float*> dys, float* dx, int M, bool accumulate) {
  const int K = (*ls.begin())->K;
  bool anyG = false, ok = true, okBf = true;
  ConfPack p{};
  int r = 0;
  auto di = dys.begin();
  for (Linear* l : ls) {
    if (l->hasBias || l->trans || l->K != K) ok = false;
    if (l->N % 8 != 0) okBf = false;
    anyG |= (l->w.g != nullptr);
    p.w[r] = l->w.w; p.g[r] = l->w.g; p.dy[r] = *di++; p.off[r + 1] = p.off[r] + l->N; ++r;
  }
  p.n = r;
  const int Nt = p.off[p.n];
  if (xbSaved && ok && okBf) {
    if (!anyG && !dx) return;
    Scratch sc;
    const int Kp = (K + 7) & ~7;
    bf* dyb = bfGet((size_t)M * Nt);
    confGatherColsK<<<blocks((size_t)M * Nt), 256, 0, STREAM>>>(p, dyb, M);
    if (anyG) {
      float* dW = ARENA.get((size_t)Kp * Nt);
      mmATBf(xbSaved, dyb, dW, M, Kp, Nt, 0.f);
      confPackWK<<<blocks((size_t)Kp * Nt), 256, 0, STREAM>>>(p, (bf*)nullptr, dW, K, Kp, true);
    }
    if (dx) {
      bf* W = bfGet((size_t)Kp * Nt);
      confPackWK<<<blocks((size_t)Kp * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, Kp, false);
      if (K == Kp) mmBTBf(dyb, W, dx, M, K, Nt, accumulate ? 1.f : 0.f);
      else {
        float* dxp = ARENA.get((size_t)M * Kp);
        mmBTBf(dyb, W, dxp, M, Kp, Nt, 0.f);
        confUnpadRowsK<<<blocks((size_t)M * K), 256, 0, STREAM>>>(dxp, dx, M, K, Kp, accumulate);
      }
    }
    return;
  }
  if (!BF16 && ok) {
    if (!anyG && !dx) return;
    Scratch sc;
    float* dy = ARENA.get((size_t)M * Nt);
    confGatherColsK<<<blocks((size_t)M * Nt), 256, 0, STREAM>>>(p, dy, M);
    if (anyG) {
      float* dW = ARENA.get((size_t)K * Nt);
      mmAT(x, dy, dW, M, K, Nt, 0.f);
      confPackWK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, (float*)nullptr, dW, K, K, true);
    }
    if (dx) {
      float* W = ARENA.get((size_t)K * Nt);
      confPackWK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, K, false);
      mmBT(dy, W, dx, M, K, Nt, accumulate ? 1.f : 0.f);
    }
    return;
  }
  di = dys.begin();
  bool acc = accumulate;
  for (Linear* l : ls) { l->backward(x, *di++, dx, M, acc); acc = true; }
}

// Split intra/inter-chain head select and pack (Boltz-2's 64-bin pair heads: [nn, 2*NB] <-> [nn, NB])
__global__ void interSelect4K(const float4* __restrict__ both, float4* __restrict__ out, const int* __restrict__ asym, int n, int B4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * B4) return;
  const int b = (int)(t % B4); const size_t ij = t / B4;
  const int off = asym[ij / n] != asym[ij % n] ? B4 : 0;
  out[t] = both[ij * (2 * B4) + off + b];
}
__global__ void interSelectK(const float* __restrict__ both, float* __restrict__ out, const int* __restrict__ asym, int n, int bins) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * bins) return;
  const int b = (int)(t % bins); const size_t ij = t / bins;
  const int off = asym[ij / n] != asym[ij % n] ? bins : 0;
  out[t] = both[ij * (2 * bins) + off + b];
}
__global__ void interSplitPack4K(const float4* __restrict__ dl, float4* __restrict__ dae, const int* __restrict__ asym, int n, int B4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * B4) return;
  const int b = (int)(t % B4); const size_t ij = t / B4;
  const bool inter = asym[ij / n] != asym[ij % n];
  const float4 v = dl[t], z = make_float4(0.f, 0.f, 0.f, 0.f);
  dae[ij * (2 * B4) + b] = inter ? z : v;
  dae[ij * (2 * B4) + B4 + b] = inter ? v : z;
}
__global__ void interSplitPackBf4K(const float4* __restrict__ dl, uint2* __restrict__ dae, const int* __restrict__ asym, int n, int B4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * B4) return;
  const int b = (int)(t % B4); const size_t ij = t / B4;
  const bool inter = asym[ij / n] != asym[ij % n];
  const float4 f = dl[t];
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(f.x, f.y), r1 = __floats2bfloat162_rn(f.z, f.w);
  const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1)), z = make_uint2(0u, 0u);
  dae[ij * (2 * B4) + b] = inter ? z : v;
  dae[ij * (2 * B4) + B4 + b] = inter ? v : z;
}
__global__ void interSplitPackBfK(const float* __restrict__ dl, bf* __restrict__ dae, const int* __restrict__ asym, int n, int bins) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * bins) return;
  const int b = (int)(t % bins); const size_t ij = t / bins;
  const bool inter = asym[ij / n] != asym[ij % n];
  const bf v = __float2bfloat16(dl[t]), z = __float2bfloat16(0.f);
  dae[ij * (2 * bins) + b] = inter ? z : v;
  dae[ij * (2 * bins) + bins + b] = inter ? v : z;
}
__global__ void interSplitPackK(const float* __restrict__ dl, float* __restrict__ dae, const int* __restrict__ asym, int n, int bins) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * bins) return;
  const int b = (int)(t % bins); const size_t ij = t / bins;
  const bool inter = asym[ij / n] != asym[ij % n];
  const float v = dl[t];
  dae[ij * (2 * bins) + b] = inter ? 0.f : v;
  dae[ij * (2 * bins) + bins + b] = inter ? v : 0.f;
}
inline void splitHeadFwd(const Linear& intra, const Linear& inter, const float* x, const bf* xb, float* out,
                         const int* asym, int n, int bins) {
  const size_t nn = (size_t)n * n;
  Scratch sc;
  if (xb && !intra.hasBias && !inter.hasBias && !intra.trans && !inter.trans) {
    const Linear* L[2] = {&intra, &inter};
    bf* W = packLinears(L, 2, nullptr);
    float* both = ARENA.get(nn * 2 * bins);
    mmBf(xb, W, both, (int)nn, intra.K, 2 * bins, 0.f);
    if (bins % 4 == 0 && !(((uintptr_t)both | (uintptr_t)out) & 15))
      interSelect4K<<<blocks(nn * (bins / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(both), reinterpret_cast<float4*>(out), asym, n, bins / 4);
    else interSelectK<<<blocks(nn * bins), 256, 0, STREAM>>>(both, out, asym, n, bins);
    return;
  }
  if (!BF16 && !intra.hasBias && !inter.hasBias && !intra.trans && !inter.trans) {
    const ConfPack p = makeConfPack({&intra, &inter});
    float* W = ARENA.get((size_t)intra.K * 2 * bins);
    confPackWK<<<blocks((size_t)intra.K * 2 * bins), 256, 0, STREAM>>>(p, W, nullptr, intra.K, intra.K, false);
    float* both = ARENA.get(nn * 2 * bins);
    mm(x, W, both, (int)nn, intra.K, 2 * bins, 0.f);
    if (bins % 4 == 0 && !(((uintptr_t)both | (uintptr_t)out) & 15))
      interSelect4K<<<blocks(nn * (bins / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(both), reinterpret_cast<float4*>(out), asym, n, bins / 4);
    else interSelectK<<<blocks(nn * bins), 256, 0, STREAM>>>(both, out, asym, n, bins);
    return;
  }
  float* ie = ARENA.get(nn * bins);
  intra.forward(x, out, nn);
  inter.forward(x, ie, nn);
  interMergeK<<<blocks(nn * bins), 256, 0, STREAM>>>(out, ie, asym, n, bins);
}
template <class DX>
inline void splitHeadBwd(Linear& intra, Linear& inter, const float* x, const bf* xb, const float* dl, DX* dx,
                         const int* asym, int n, int bins, bool accumulate = false) {
  const size_t nn = (size_t)n * n;
  Scratch sc;
  if constexpr (sizeof(DX) == 2) {
    const Linear* L[2] = {&intra, &inter};
    bf* dae = bfGet(nn * 2 * bins);
    if (bins % 4 == 0 && !((uintptr_t)dl & 15))
      interSplitPackBf4K<<<blocks(nn * (bins / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(dl), reinterpret_cast<uint2*>(dae), asym, n, bins / 4);
    else interSplitPackBfK<<<blocks(nn * bins), 256, 0, STREAM>>>(dl, dae, asym, n, bins);
    if (intra.w.g || inter.w.g) {
      float* dW = ARENA.get((size_t)intra.K * 2 * bins);
      mmATBf(xb, dae, dW, (int)nn, intra.K, 2 * bins, 0.f);
      unpackLinearGrads(L, 2, dW);
    }
    if (dx) {
      bf* W = packLinears(L, 2, nullptr);
      mmBTBf(dae, W, dx, (int)nn, intra.K, 2 * bins, accumulate ? 1.f : 0.f);
    }
    return;
  } else {
    if (xb && !intra.hasBias && !inter.hasBias && !intra.trans && !inter.trans && (bins % 8 == 0)) {
      const Linear* L[2] = {&intra, &inter};
      bf* dae = bfGet(nn * 2 * bins);
      if (!((uintptr_t)dl & 15))
        interSplitPackBf4K<<<blocks(nn * (bins / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(dl), reinterpret_cast<uint2*>(dae), asym, n, bins / 4);
      else interSplitPackBfK<<<blocks(nn * bins), 256, 0, STREAM>>>(dl, dae, asym, n, bins);
      if (intra.w.g || inter.w.g) {
        float* dW = ARENA.get((size_t)intra.K * 2 * bins);
        mmATBf(xb, dae, dW, (int)nn, intra.K, 2 * bins, 0.f);
        unpackLinearGrads(L, 2, dW);
      }
      if (dx) {
        bf* W = packLinears(L, 2, nullptr);
        mmBTBf(dae, W, dx, (int)nn, intra.K, 2 * bins, accumulate ? 1.f : 0.f);
      }
      return;
    }
    if (!BF16 && !intra.hasBias && !inter.hasBias && !intra.trans && !inter.trans) {
      float* dae = ARENA.get(nn * 2 * bins);
      if (bins % 4 == 0 && !(((uintptr_t)dl | (uintptr_t)dae) & 15))
        interSplitPack4K<<<blocks(nn * (bins / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(dl), reinterpret_cast<float4*>(dae), asym, n, bins / 4);
      else interSplitPackK<<<blocks(nn * bins), 256, 0, STREAM>>>(dl, dae, asym, n, bins);
      const ConfPack p = makeConfPack({&intra, &inter});
      if (intra.w.g || inter.w.g) {
        float* dW = ARENA.get((size_t)intra.K * 2 * bins);
        mmAT(x, dae, dW, (int)nn, intra.K, 2 * bins, 0.f);
        confPackWK<<<blocks((size_t)intra.K * 2 * bins), 256, 0, STREAM>>>(p, (float*)nullptr, dW, intra.K, intra.K, true);
      }
      if (dx) {
        float* W = ARENA.get((size_t)intra.K * 2 * bins);
        confPackWK<<<blocks((size_t)intra.K * 2 * bins), 256, 0, STREAM>>>(p, W, nullptr, intra.K, intra.K, false);
        mmBT(dae, W, dx, (int)nn, intra.K, 2 * bins, accumulate ? 1.f : 0.f);
      }
      return;
    }
    float *da = ARENA.get(nn * bins), *de = ARENA.get(nn * bins);
    interSplitK<<<blocks(nn * bins), 256, 0, STREAM>>>(dl, da, de, asym, n, bins);
    intra.backward(x, da, dx, nn, accumulate);
    inter.backward(x, de, dx, nn, true);
  }
}
#endif

// ---------------------------------------------------------------- rf3's parameter-free global LayerNorm
// y = (x - mean) / sqrt(var + 1e-5) for every element; the statistics over the live rows' `width` columns, the ones past
// C zero (each adding mean^2 to the variance). Computed asynchronously on the device (live + sum in pass 1, var in
// pass 2, apply in pass 3; zero host stalls in backward).
struct GlobalNorm { double mean = 0, istd = 1, count = 1; int C = 0, width = 0; };
__global__ void gnSumsK(const real* x, const real* mask, size_t rows, int C, double mean, int which, double* partial) {
  __shared__ double red[256];
  double acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * C; i += (size_t)gridDim.x * blockDim.x) {
    real m = mask[i / C];
    if (which == 2) { if (i % C == 0 && m > 0) acc += 1; continue; }
    if (!(m > 0)) continue;
    double v = x[i];
    acc += which == 0 ? v : (v - mean) * (v - mean);
  }
  red[threadIdx.x] = acc; __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) { if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w]; __syncthreads(); }
  if (threadIdx.x == 0) partial[blockIdx.x] = red[0];
}
inline double gnSum(const real* x, const real* mask, size_t rows, int C, double mean, int which) {
  Scratch sc;
  const int parts = 256;
  double* p = (double*)ARENA.get(parts * sizeof(double) / sizeof(real) + 1);
  gnSumsK<<<parts, 256, 0, STREAM>>>(x, mask, rows, C, mean, which, p);
  std::vector<double> h(parts); GK(cudaMemcpy(h.data(), p, parts * sizeof(double), cudaMemcpyDeviceToHost));
  double s = 0; for (double v : h) s += v;
  return s;
}
__global__ void gnMeanLiveK(const real* __restrict__ x, const real* __restrict__ mask, size_t rows, int C, double* partial) {
  __shared__ double rSum[256], rLive[256];
  double s = 0, lv = 0;
  for (size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += (size_t)gridDim.x * blockDim.x)
    if (mask[r] > 0) lv += 1;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * C; i += (size_t)gridDim.x * blockDim.x)
    if (mask[i / C] > 0) s += (double)x[i];
  rSum[threadIdx.x] = s; rLive[threadIdx.x] = lv; __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) {
    if (threadIdx.x < w) { rSum[threadIdx.x] += rSum[threadIdx.x + w]; rLive[threadIdx.x] += rLive[threadIdx.x + w]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { partial[2 * blockIdx.x] = rSum[0]; partial[2 * blockIdx.x + 1] = rLive[0]; }
}
__global__ void gnVarDevK(const real* __restrict__ x, const real* __restrict__ mask, size_t rows, int C,
                          const double* __restrict__ stat, double* partial) {
  __shared__ double red[256];
  const double mean = stat[0];
  double s = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * C; i += (size_t)gridDim.x * blockDim.x)
    if (mask[i / C] > 0) { const double d = (double)x[i] - mean; s += d * d; }
  red[threadIdx.x] = s; __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) { if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w]; __syncthreads(); }
  if (threadIdx.x == 0) partial[blockIdx.x] = red[0];
}
// stat layout: [0] = mean, [1] = istd, [2] = count, [3] = live
__global__ void gnStatK(const double* partial, int parts, int C, int width, double* stat, int stage) {
  if (threadIdx.x || blockIdx.x) return;
  if (stage == 0) {
    double s = 0, lv = 0;
    for (int k = 0; k < parts; ++k) { s += partial[2 * k]; lv += partial[2 * k + 1]; }
    const double cnt = fmax(lv * width, 1.0);
    stat[0] = s / cnt; stat[2] = cnt; stat[3] = lv;
  } else {
    double v = 0;
    for (int k = 0; k < parts; ++k) v += partial[k];
    v += (double)(width - C) * stat[3] * stat[0] * stat[0];
    stat[1] = 1.0 / sqrt(v / stat[2] + 1e-5);
  }
}
__global__ void gnApplyK(const real* x, real* y, double mean, double istd, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = (real)((x[t] - mean) * istd);
}
__global__ void gnApplyDevK(const real* __restrict__ x, real* __restrict__ y, const double* __restrict__ stat, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = (real)(((double)x[t] - stat[0]) * stat[1]);
}
inline GlobalNorm gnForward(const real* x, const real* mask, size_t rows, int C, int width, real* y) {
  Scratch sc;
  const int parts = 256;
  double* p = reinterpret_cast<double*>(ARENA.get(2 * parts * sizeof(double) / sizeof(real) + 2));
  double* stat = reinterpret_cast<double*>(ARENA.get(4 * sizeof(double) / sizeof(real) + 2));
  gnMeanLiveK<<<parts, 256, 0, STREAM>>>(x, mask, rows, C, p);
  gnStatK<<<1, 1, 0, STREAM>>>(p, parts, C, width, stat, 0);
  gnVarDevK<<<parts, 256, 0, STREAM>>>(x, mask, rows, C, stat, p);
  gnStatK<<<1, 1, 0, STREAM>>>(p, parts, C, width, stat, 1);
  gnApplyDevK<<<blocks(rows * C), 256, 0, STREAM>>>(x, y, stat, rows * C);
  double h[3];
  GK(cudaMemcpyAsync(h, stat, 3 * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
  GK(cudaStreamSynchronize(STREAM));
  GlobalNorm g; g.mean = h[0]; g.istd = h[1]; g.count = h[2]; g.C = C; g.width = width;
  return g;
}
__global__ void gnDotsK(const real* dy, const real* x, double mean, size_t n, double* partial) {
  __shared__ double r0[256], r1[256];
  double a = 0, b = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    a += dy[i]; b += dy[i] * (x[i] - mean);
  }
  r0[threadIdx.x] = a; r1[threadIdx.x] = b; __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) {
    if (threadIdx.x < w) { r0[threadIdx.x] += r0[threadIdx.x + w]; r1[threadIdx.x] += r1[threadIdx.x + w]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { partial[2 * blockIdx.x] = r0[0]; partial[2 * blockIdx.x + 1] = r1[0]; }
}
__global__ void gnBwdStatK(const double* partial, int parts, double istd, double count, double extraMean, double extraIstd,
                           const double* extraDev, double* ab) {
  if (threadIdx.x || blockIdx.x) return;
  double sdy = 0, sdyx = 0;
  for (int k = 0; k < parts; ++k) { sdy += partial[2 * k]; sdyx += partial[2 * k + 1]; }
  const double em = extraDev ? extraDev[0] : extraMean, ei = extraDev ? extraDev[1] : extraIstd;
  const double dmean = -istd * sdy + em;
  const double dvar = -0.5 * istd * istd * istd * (sdyx + ei);
  ab[0] = dmean / count;
  ab[1] = 2.0 * dvar / count;
}
__global__ void gnBackK(const real* dy, const real* x, const real* mask, real* dx, double istd, double a, double b,
                        double mean, size_t rows, int C, bool accumulate) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  double v = dy[t] * istd;
  if (mask[t / C] > 0) v += a + b * (x[t] - mean);
  if (accumulate) dx[t] += (real)v; else dx[t] = (real)v;
}
__global__ void gnBackDevK(const real* __restrict__ dy, const real* __restrict__ x, const real* __restrict__ mask,
                           real* __restrict__ dx, double istd, double mean, const double* __restrict__ ab,
                           size_t rows, int C, bool accumulate) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  double v = (double)dy[t] * istd;
  if (mask[t / C] > 0) v += ab[0] + ab[1] * ((double)x[t] - mean);
  if (accumulate) dx[t] += (real)v; else dx[t] = (real)v;
}
// dy -> dx; extraMean, extraIstd (or device extraDev[2]): further cotangents on the statistics themselves (rf3's absent columns)
inline void gnBackward(const GlobalNorm& g, const real* x, const real* mask, size_t rows, const real* dy, real* dx,
                       bool accumulate, double extraMean = 0, double extraIstd = 0, const double* extraDev = nullptr) {
  Scratch sc;
  const int parts = 256;
  double* p = reinterpret_cast<double*>(ARENA.get(2 * parts * sizeof(double) / sizeof(real) + 2));
  double* ab = reinterpret_cast<double*>(ARENA.get(2 * sizeof(double) / sizeof(real) + 2));
  gnDotsK<<<parts, 256, 0, STREAM>>>(dy, x, g.mean, rows * g.C, p);
  gnBwdStatK<<<1, 1, 0, STREAM>>>(p, parts, g.istd, g.count, extraMean, extraIstd, extraDev, ab);
  gnBackDevK<<<blocks(rows * g.C), 256, 0, STREAM>>>(dy, x, mask, dx, g.istd, g.mean, ab, rows, g.C, accumulate);
}
// rf3's absent columns: left[t, c] += v (w[c] + w[C + c]), v = -mean istd of target_feat's norm
__global__ void absentK(real* out, const real* w, real v, size_t n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n * C) out[t] += v * (w[t % C] + w[C + t % C]);
}
// Backward for absentL / absentR without host syncs or BF16 GEMM rounding: column sums over n, param grads, and dv -> extraDev[2].
__global__ void absentBwdK(const real* __restrict__ dl, const real* __restrict__ dr, const real* __restrict__ wl,
                           const real* __restrict__ wr, real* gl, real* gr, double mean, double istd, int n, int C,
                           double* extraDev) {
  __shared__ double red[256];
  const real v = (real)(-mean * istd);
  double dv = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    double sl = 0, sr = 0;
    for (int t = 0; t < n; ++t) { sl += (double)dl[(size_t)t * C + c]; sr += (double)dr[(size_t)t * C + c]; }
    if (gl) { const real g = v * (real)sl; gl[c] += g; gl[C + c] += g; }
    if (gr) { const real g = v * (real)sr; gr[c] += g; gr[C + c] += g; }
    if (extraDev) dv += sl * ((double)wl[c] + (double)wl[C + c]) + sr * ((double)wr[c] + (double)wr[C + c]);
  }
  if (!extraDev) return;
  red[threadIdx.x] = dv; __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) { if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w]; __syncthreads(); }
  if (threadIdx.x == 0) { extraDev[0] = -red[0] * istd; extraDev[1] = -red[0] * mean; }
}

struct ConfidenceHead {
  int C = 0, Cs = 0, F = 0, bins = 39, dense = 24, NB = 64, PB = 50;
  bool preSym = false, singleNorm = false, hasDist = false, hasLogitsLn = false, hasPaeLn = false, hasPlddtLn = false;
  bool hasResolved = false, hasResolvedLn = false;   // the experimentally-resolved head (2 logits a dense slot), where a bundle has it
  int binMode = BIN_AF3;
  bool unmasked = false;            // chai-1: the distance embedding over every pair
  bool reembed = false, globalNorm = false, split = false, absent = false;
  Linear leftTf, rightTf, pde, pae, plddt, pdeInter, paeInter, resolved;
  Param distW, distF;
  LayerNorm logitsLn, paeLn, plddtLn, inSingleLn, resolvedLn;
  // boltz2's re-embedding
  LayerNorm sInLn, sLn, zLn;
  Linear sInToS, relPos, prodIn1, prodIn2, prodOut;
  Param bondW, bondType, unspecified;
  // rf3's absent target_feat rows [2, C]
  Param absL, absR;
  // chai-1's grid attentions' transposed output twins: the projection applied is outputProjection + its twin
  struct Dual { int block, attn; Param twin; };
  std::vector<Dual> duals;
  std::vector<Pairformer> blocks;
  Dialect d;
};
// nb blocks with the pairformer dims (as test_af3.cu reads them from the bundle); h.reembed, h.globalNorm, h.binMode and
// h.unmasked set by the caller from the dialect
inline void forEachParam(ConfidenceHead& h, int nb, int Hp, int Dp, int Hs, int Ds, int pf, int sf, bool gridBiases, bool hasGrid,
                         bool parallel, const std::function<bool(const std::string&)>& has,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string P = "confidence.";
  auto ln = [&](const std::string& n, LayerNorm& l, int C) {
    l.C = C; f(n + "Scale", l.g, C); if (has(n + "Offset")) f(n + "Offset", l.b, C);
  };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; l.w.fanIn = K; f(n, l.w, (size_t)K * N); };
  if (h.reembed) {
    const std::string R = P + "reembed.";
    ln(R + "sInputsNorm", h.sInLn, h.F); ln(R + "sNorm", h.sLn, h.Cs); ln(R + "zNorm", h.zLn, h.C);
    lin(R + "sInputToS", h.sInToS, h.F, h.Cs);
    lin(R + "relPosProject", h.relPos, 139, h.C);
    lin(R + "leftTargetFeatProject", h.leftTf, h.F, h.C); lin(R + "rightTargetFeatProject", h.rightTf, h.F, h.C);
    lin(R + "sToZProdIn1", h.prodIn1, h.F, h.C); lin(R + "sToZProdIn2", h.prodIn2, h.F, h.C);
    lin(R + "sToZProdOut", h.prodOut, h.C, h.C);
    h.bins = 64; f(R + "distogramFeatProject", h.distW, (size_t)64 * h.C);
    f(R + "tokenBondsProject", h.bondW, h.C); f(R + "tokenBondsTypeEmbed", h.bondType, (size_t)7 * h.C);
    f(R + "contactEncodingUnspecified", h.unspecified, h.C);
  } else {
    lin(P + "leftTargetFeatProject", h.leftTf, h.F, h.C); lin(P + "rightTargetFeatProject", h.rightTf, h.F, h.C);
    f(P + "distogramFeatProject", h.distW, (size_t)h.bins * h.C);
    h.hasDist = has(P + "distanceFeatProject") && h.binMode != BIN_CA;
    if (h.hasDist) f(P + "distanceFeatProject", h.distF, h.C);
    h.singleNorm = has(P + "inputSingleNormScale"); if (h.singleNorm) ln(P + "inputSingleNorm", h.inSingleLn, h.Cs);
    h.absent = h.globalNorm && has(P + "leftTargetFeatProjectAbsent");
    if (h.absent) { f(P + "leftTargetFeatProjectAbsent", h.absL, (size_t)2 * h.C); f(P + "rightTargetFeatProjectAbsent", h.absR, (size_t)2 * h.C); }
  }
  h.blocks.assign(nb, Pairformer{});
  for (int k = 0; k < nb; ++k)
    forEachParam(h.blocks[k], P + "blocks." + std::to_string(k), h.C, h.Cs, Hp, Dp, Hs, Ds, pf, sf, gridBiases, true, f, hasGrid, parallel);
  h.duals.clear();
  for (int k = 0; k < nb; ++k) for (int a = 1; a <= 2; ++a) {
    const std::string G = P + "blocks." + std::to_string(k) + ".pairAttention" + std::to_string(a) + ".outputProjectionTransposed";
    if (has(G)) h.duals.push_back({k, a, Param{}});
  }
  for (auto& d : h.duals) {
    Linear& o = d.attn == 1 ? h.blocks[d.block].grid1.out : h.blocks[d.block].grid2.out;
    f(P + "blocks." + std::to_string(d.block) + ".pairAttention" + std::to_string(d.attn) + ".outputProjectionTransposed", d.twin,
      (size_t)o.K * o.N);
  }
  h.hasLogitsLn = has(P + "logitsLnScale"); if (h.hasLogitsLn) ln(P + "logitsLn", h.logitsLn, h.C);
  lin(P + "leftHalfDistanceLogits", h.pde, h.C, h.NB);
  h.hasPaeLn = has(P + "paeLogitsLnScale"); if (h.hasPaeLn) ln(P + "paeLogitsLn", h.paeLn, h.C);
  lin(P + "paeLogits", h.pae, h.C, h.NB);
  h.split = has(P + "interHalfDistanceLogits");
  if (h.split) { lin(P + "interHalfDistanceLogits", h.pdeInter, h.C, h.NB); lin(P + "paeInterLogits", h.paeInter, h.C, h.NB); }
  h.hasPlddtLn = has(P + "plddtLnScale"); if (h.hasPlddtLn) ln(P + "plddtLn", h.plddtLn, h.Cs);
  lin(P + "plddtLogits", h.plddt, h.Cs, h.dense * h.PB);
  h.hasResolved = has(P + "experimentallyResolvedLogits");
  if (h.hasResolved) {
    h.hasResolvedLn = has(P + "resolvedLnScale"); if (h.hasResolvedLn) ln(P + "resolvedLn", h.resolvedLn, h.Cs);
    lin(P + "experimentallyResolvedLogits", h.resolved, h.Cs, h.dense * 2);
  }
}
__global__ void sumIntoK(real* y, const real* a, const real* b, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = a[t] + b[t];
}
// for the blocks' duration, each dual projection's weight W + W^T-twin (and, in backward when either half is trainable,
// a gradient of its own from ARENA, added into every non-frozen half on the way out)
struct DualScope {
  ConfidenceHead& h;
  std::vector<std::pair<real*, real*>> saved;
  std::vector<real*> grads;
  explicit DualScope(ConfidenceHead& h_, bool bwd = true) : h(h_) {
    for (auto& d : h.duals) {
      Param& w = (d.attn == 1 ? h.blocks[d.block].grid1.out : h.blocks[d.block].grid2.out).w;
      saved.push_back({w.w, w.g});
      real* sw = ARENA.get(w.n);
      sumIntoK<<<blocks(w.n), 256, 0, STREAM>>>(sw, w.w, d.twin.w, w.n);
      real* sg = (bwd && (w.g || d.twin.g)) ? ARENA.zeros(w.n) : nullptr;
      w.w = sw; w.g = sg; grads.push_back(sg);
    }
  }
  ~DualScope() {
    for (size_t k = 0; k < h.duals.size(); ++k) {
      auto& d = h.duals[k];
      Param& w = (d.attn == 1 ? h.blocks[d.block].grid1.out : h.blocks[d.block].grid2.out).w;
      if (grads[k]) {
        if (saved[k].second) add(saved[k].second, grads[k], w.n);
        if (d.twin.g) add(d.twin.g, grads[k], w.n);
      }
      w.w = saved[k].first; w.g = saved[k].second;
    }
  }
};
struct ConfidenceSave {
  real *l, *r, *sq, *pair0, *single0, *clamped, *sym, *xn, *pn, *sn;
  int* bin;
  std::vector<real*> pairs, singles;     // each block's input (and the last one's output)
  LnSave lin_, lx, lp, ls, lr;
  real* rn = nullptr;            // the resolved head's normalised single
  // the re-embedding's
  real *sIn, *p1, *p2, *zn;
  LnSave lsIn, lsS, lz;
  // rf3's normalised inputs
  real *tfn;
  GlobalNorm gz, gs, gt;
  int n;
  // BF16 saved activations (allocated at top level, never inside Scratch)
  void *xnBf = nullptr, *pnBf = nullptr, *snBf = nullptr, *rnBf = nullptr, *tfBf = nullptr;
  bool bfPair = false, bfPlddt = false, bfRes = false, bfProd = false;
};
struct ConfidenceLogits { real *pde, *pae, *plddt, *resolved = nullptr; };    // [pairs, 64] (symmetrised), [pairs, 64], [n, dense * 50], [n, dense * 2]

inline ConfidenceSave confidenceForward(ConfidenceHead& h, const real* trunkPair, const real* trunkSingle, const real* tf,
                                        const real* beta, const real* seqMask, const real* pairMask, const real* maskT, int n,
                                        ConfidenceLogits& o, const ConfidenceBatch& cb = {}) {
  ConfidenceSave s{}; s.n = n;
  const size_t nn = (size_t)n * n;
  s.bin = (int*)ARENA.get(nn); s.sq = ARENA.get(nn);
  confBinK<<<blocks(nn), 256, 0, STREAM>>>(beta, n, h.bins, (real)3.25, (real)50.75, s.bin, s.sq, h.reembed ? BIN_REEMBED : h.binMode);
  s.pairs.assign(h.blocks.size() + 1, nullptr); s.singles.assign(h.blocks.size() + 1, nullptr);
  if (h.reembed) {
    s.sIn = ARENA.get((size_t)n * h.F); s.lsIn = lnForward(h.sInLn, tf, s.sIn, n);
    s.singles[0] = ARENA.get((size_t)n * h.Cs); s.lsS = lnForward(h.sLn, trunkSingle, s.singles[0], n);
    s.l = ARENA.get((size_t)n * h.C); s.r = ARENA.get((size_t)n * h.C);
    s.p1 = ARENA.get((size_t)n * h.C); s.p2 = ARENA.get((size_t)n * h.C);
#ifndef GRAD_F64
    if (BF16 && confCanPack({&h.leftTf, &h.rightTf, &h.prodIn1, &h.prodIn2, &h.sInToS}, true)) {
      const int Kp = (h.F + 7) & ~7;
      bf* xb = bfGet((size_t)n * Kp);
      confPadToBfK<<<blocks((size_t)n * Kp), 256, 0, STREAM>>>(s.sIn, xb, n, h.F, Kp);
      s.tfBf = xb;
    }
    confGroupFwd({&h.leftTf, &h.rightTf, &h.prodIn1, &h.prodIn2, &h.sInToS}, s.sIn, static_cast<const bf*>(s.tfBf),
                 {s.l, s.r, s.p1, s.p2, s.singles[0]}, {0.f, 0.f, 0.f, 0.f, 1.f}, n);
#else
    h.sInToS.forward(s.sIn, s.singles[0], n, 1);
    h.leftTf.forward(s.sIn, s.l, n);
    h.rightTf.forward(s.sIn, s.r, n);
    h.prodIn1.forward(s.sIn, s.p1, n);
    h.prodIn2.forward(s.sIn, s.p2, n);
#endif
    s.pairs[0] = ARENA.get(nn * h.C); s.lz = lnForward(h.zLn, trunkPair, s.pairs[0], nn);
    const bool sparseRel = !h.relPos.hasBias && !h.relPos.trans && h.relPos.K == 139 && h.relPos.N == h.C;
    if (!sparseRel) {
      Scratch sc;
      real* oh = ARENA.get(nn * 139);
      relposK<<<blocks(nn * 139), 256, 0, STREAM>>>(cb.ri, cb.ti, cb.asym, cb.ent, cb.sym, oh, n);
      h.relPos.forward(oh, s.pairs[0], nn, 1);
    }
    reembedPairInit(s.pairs[0], s.l, s.r, s.bin, pairMask, h.distW.w, cb.bonds, cb.orders, h.bondW.w, h.bondType.w,
                    h.unspecified.w, sparseRel ? h.relPos.w.w : nullptr, cb, n, h.C);
    if (cb.pairTerm) cb.pairTerm(s.pairs[0]);
#ifndef GRAD_F64
    s.bfProd = BF16 && (h.C % 8 == 0) && !h.prodOut.hasBias;
    if (s.bfProd) {
      Scratch sc;
      bf* prod = bfGet(nn * h.C);
      outerRowsBf(s.p1, s.p2, prod, n, h.C);
      linearFwdBf(h.prodOut, prod, s.pairs[0], nn, 1.f);
    } else
#endif
    {
      Scratch sc;
      real* prod = ARENA.get(nn * h.C);
      outerRows(s.p1, s.p2, prod, n, h.C);
      h.prodOut.forward(prod, s.pairs[0], nn, 1);
    }
  } else {
    const real* tfIn = tf;
    s.pairs[0] = ARENA.get(nn * h.C);
    const real* basePair = trunkPair;
    if (h.globalNorm) {
      s.gz = gnForward(trunkPair, pairMask, nn, h.C, h.C, s.pairs[0]);
      basePair = nullptr;
      s.tfn = ARENA.get((size_t)n * h.F); s.gt = gnForward(tf, seqMask, n, h.F, 449, s.tfn); tfIn = s.tfn;
    }
    s.l = ARENA.get((size_t)n * h.C); s.r = ARENA.get((size_t)n * h.C);
#ifndef GRAD_F64
    if (BF16 && confCanPack({&h.leftTf, &h.rightTf}, true)) {
      const int Kp = (h.F + 7) & ~7;
      bf* xb = bfGet((size_t)n * Kp);
      confPadToBfK<<<blocks((size_t)n * Kp), 256, 0, STREAM>>>(tfIn, xb, n, h.F, Kp);
      s.tfBf = xb;
    }
    confGroupFwd({&h.leftTf, &h.rightTf}, tfIn, static_cast<const bf*>(s.tfBf), {s.l, s.r}, {0.f, 0.f}, n);
#else
    h.leftTf.forward(tfIn, s.l, n);
    h.rightTf.forward(tfIn, s.r, n);
#endif
    if (h.absent) {
      const real v = (real)(-s.gt.mean * s.gt.istd);
      absentK<<<blocks((size_t)n * h.C), 256, 0, STREAM>>>(s.l, h.absL.w, v, n, h.C);
      absentK<<<blocks((size_t)n * h.C), 256, 0, STREAM>>>(s.r, h.absR.w, v, n, h.C);
    }
    confPairInit(s.pairs[0], basePair, s.l, s.r, s.bin, s.sq, h.unmasked ? nullptr : pairMask, h.distW.w,
                 h.hasDist ? h.distF.w : nullptr, n, h.C);
    if (h.globalNorm) { s.singles[0] = ARENA.get((size_t)n * h.Cs); s.gs = gnForward(trunkSingle, seqMask, n, h.Cs, h.Cs, s.singles[0]); }
    else if (h.singleNorm) {
      s.clamped = ARENA.get((size_t)n * h.Cs);
      clampFwdK<<<blocks((size_t)n * h.Cs), 256, 0, STREAM>>>(trunkSingle, s.clamped, (real)512, (size_t)n * h.Cs);
      s.singles[0] = ARENA.get((size_t)n * h.Cs); s.lin_ = lnForward(h.inSingleLn, s.clamped, s.singles[0], n);
    } else s.singles[0] = const_cast<real*>(trunkSingle);
  }
  {
    DualScope duals(h, false);
    for (size_t k = 0; k < h.blocks.size(); ++k) {
      s.pairs[k + 1] = ARENA.get(nn * h.C); s.singles[k + 1] = ARENA.get((size_t)n * h.Cs);
      Scratch sc;
      pairformerForward(h.blocks[k], h.d, s.pairs[k], s.singles[k], pairMask, maskT, seqMask, nullptr, s.pairs[k + 1],
                        s.singles[k + 1], n);
    }
  }
  const real* z = s.pairs.back(); const real* sg = s.singles.back();
  // PDE: AF3 LN(z) W, symmetrised after; protenix2 and boltz2 LN(z + z^T) W (boltz2's split by chain)
  const real* src = z;
  if (h.preSym) { s.sym = ARENA.get(nn * h.C); pairSym(z, s.sym, n, h.C); src = s.sym; }
#ifndef GRAD_F64
  const bool splitPlain = !h.split ||
      ((!h.preSym || (!h.pde.hasBias && !h.pdeInter.hasBias && !h.pde.trans && !h.pdeInter.trans)) &&
       !h.pae.hasBias && !h.paeInter.hasBias && !h.pae.trans && !h.paeInter.trans);
  s.bfPair = BF16 && (h.C % 8 == 0) && (h.NB % 8 == 0) && splitPlain;
  if (s.bfPair) {
    bf* xnBf = bfGet(nn * h.C);
    if (h.hasLogitsLn) s.lx = lnForward(h.logitsLn, src, xnBf, nn);
    else toBf(src, xnBf, nn * h.C);
    s.xnBf = xnBf;
    o.pde = ARENA.get(nn * h.NB);
    if (h.preSym) {
      if (h.split) splitHeadFwd(h.pde, h.pdeInter, nullptr, xnBf, o.pde, cb.asym, n, h.NB);
      else linearFwdBf(h.pde, xnBf, o.pde, nn);
    } else {
      Scratch sc;
      real* half = ARENA.get(nn * h.NB);
      linearFwdBf(h.pde, xnBf, half, nn);
      pairSym(half, o.pde, n, h.NB);
    }
    if (h.hasPaeLn) {
      bf* pnBf = bfGet(nn * h.C);
      s.lp = lnForward(h.paeLn, z, pnBf, nn);
      s.pnBf = pnBf;
    } else if (!h.preSym && !h.hasLogitsLn) {
      s.pnBf = xnBf;
    } else {
      bf* pnBf = bfGet(nn * h.C);
      toBf(z, pnBf, nn * h.C);
      s.pnBf = pnBf;
    }
    o.pae = ARENA.get(nn * h.NB);
    if (h.split) splitHeadFwd(h.pae, h.paeInter, nullptr, static_cast<const bf*>(s.pnBf), o.pae, cb.asym, n, h.NB);
    else linearFwdBf(h.pae, static_cast<const bf*>(s.pnBf), o.pae, nn);
  } else
#endif
  {
    s.xn = const_cast<real*>(src);
    if (h.hasLogitsLn) { s.xn = ARENA.get(nn * h.C); s.lx = lnForward(h.logitsLn, src, s.xn, nn); }
    o.pde = ARENA.get(nn * h.NB);
    if (h.preSym) {
#ifndef GRAD_F64
      if (h.split) splitHeadFwd(h.pde, h.pdeInter, s.xn, nullptr, o.pde, cb.asym, n, h.NB);
      else
#endif
      if (h.split) {
        Scratch sc; real* inter = ARENA.get(nn * h.NB);
        h.pde.forward(s.xn, o.pde, nn); h.pdeInter.forward(s.xn, inter, nn);
        interMergeK<<<blocks(nn * h.NB), 256, 0, STREAM>>>(o.pde, inter, cb.asym, n, h.NB);
      } else h.pde.forward(s.xn, o.pde, nn);
    } else {
      Scratch sc;
      real* half = ARENA.get(nn * h.NB);
      h.pde.forward(s.xn, half, nn);
      pairSym(half, o.pde, n, h.NB);
    }
    s.pn = const_cast<real*>(z);
    if (h.hasPaeLn) { s.pn = ARENA.get(nn * h.C); s.lp = lnForward(h.paeLn, z, s.pn, nn); }
    o.pae = ARENA.get(nn * h.NB);
#ifndef GRAD_F64
    if (h.split) splitHeadFwd(h.pae, h.paeInter, s.pn, nullptr, o.pae, cb.asym, n, h.NB);
    else
#endif
    if (h.split) {
      Scratch sc; real* inter = ARENA.get(nn * h.NB);
      h.pae.forward(s.pn, o.pae, nn); h.paeInter.forward(s.pn, inter, nn);
      interMergeK<<<blocks(nn * h.NB), 256, 0, STREAM>>>(o.pae, inter, cb.asym, n, h.NB);
    } else h.pae.forward(s.pn, o.pae, nn);
  }
#ifndef GRAD_F64
  s.bfPlddt = BF16 && (h.Cs % 8 == 0) && ((h.dense * h.PB) % 8 == 0);
  if (s.bfPlddt) {
    bf* snBf = bfGet((size_t)n * h.Cs);
    if (h.hasPlddtLn) s.ls = lnForward(h.plddtLn, sg, snBf, n);
    else toBf(sg, snBf, (size_t)n * h.Cs);
    s.snBf = snBf;
    o.plddt = ARENA.get((size_t)n * h.dense * h.PB);
    linearFwdBf(h.plddt, snBf, o.plddt, n);
  } else
#endif
  {
    s.sn = const_cast<real*>(sg);
    if (h.hasPlddtLn) { s.sn = ARENA.get((size_t)n * h.Cs); s.ls = lnForward(h.plddtLn, sg, s.sn, n); }
    o.plddt = ARENA.get((size_t)n * h.dense * h.PB); h.plddt.forward(s.sn, o.plddt, n);
  }
  if (h.hasResolved) {
#ifndef GRAD_F64
    s.bfRes = BF16 && (h.Cs % 8 == 0) && ((h.dense * 2) % 8 == 0);
    if (s.bfRes) {
      if (h.hasResolvedLn) {
        bf* rnBf = bfGet((size_t)n * h.Cs);
        s.lr = lnForward(h.resolvedLn, sg, rnBf, n);
        s.rnBf = rnBf;
      } else if (s.bfPlddt && !h.hasPlddtLn) {
        s.rnBf = s.snBf;
      } else {
        bf* rnBf = bfGet((size_t)n * h.Cs);
        toBf(sg, rnBf, (size_t)n * h.Cs);
        s.rnBf = rnBf;
      }
      o.resolved = ARENA.get((size_t)n * h.dense * 2);
      linearFwdBf(h.resolved, static_cast<const bf*>(s.rnBf), o.resolved, n);
    } else
#endif
    {
      s.rn = const_cast<real*>(sg);
      if (h.hasResolvedLn) { s.rn = ARENA.get((size_t)n * h.Cs); s.lr = lnForward(h.resolvedLn, sg, s.rn, n); }
      o.resolved = ARENA.get((size_t)n * h.dense * 2); h.resolved.forward(s.rn, o.resolved, n);
    }
  }
  return s;
}

// the logits' cotangents (any null) -> every parameter; dtrunkPair, dtrunkSingle, dtf (added; any may be null)
inline void confidenceBackward(ConfidenceHead& h, const ConfidenceSave& s, const real* trunkPair, const real* trunkSingle,
                               const real* tf, const real* seqMask, const real* pairMask, const real* maskT,
                               const ConfidenceLogits& d, real* dtrunkPair, real* dtrunkSingle, real* dtf,
                               const ConfidenceBatch& cb = {}) {
  Scratch scratch;
  const int n = s.n; const size_t nn = (size_t)n * n;
  real* dz = ARENA.get(nn * h.C);
  real* dsg = ARENA.get((size_t)n * h.Cs);
  bool dzInit = false, dsgInit = false;
  auto head = [&](Linear& intra, Linear& inter, const real* x, const real* dl, real* dx, bool acc = false) {
    if (!h.split) { intra.backward(x, dl, dx, nn, acc); return; }
#ifndef GRAD_F64
    splitHeadBwd(intra, inter, x, nullptr, dl, dx, cb.asym, n, h.NB, acc);
#else
    Scratch sc;
    real *da = ARENA.get(nn * h.NB), *de = ARENA.get(nn * h.NB);
    interSplitK<<<blocks(nn * h.NB), 256, 0, STREAM>>>(dl, da, de, cb.asym, n, h.NB);
    intra.backward(x, da, dx, nn, acc);
    inter.backward(x, de, dx, nn, true);
#endif
  };
  if (d.plddt) {
    Scratch sc;
#ifndef GRAD_F64
    if (s.bfPlddt) {
      const bf* dlBf = toBf(d.plddt, (size_t)n * h.dense * h.PB);
      if (h.hasPlddtLn) {
        bf* dsn = bfGet((size_t)n * h.Cs);
        linearBwdBf(h.plddt, static_cast<const bf*>(s.snBf), dlBf, dsn, n);
        lnBackward(h.plddtLn, s.ls, dsn, dsg, n, dsgInit);
      } else linearBwdBf(h.plddt, static_cast<const bf*>(s.snBf), dlBf, dsg, n, dsgInit);
    } else
#endif
    if (h.hasPlddtLn) {
      real* dsn = ARENA.get((size_t)n * h.Cs); h.plddt.backward(s.sn, d.plddt, dsn, n);
      lnBackward(h.plddtLn, s.ls, dsn, dsg, n, dsgInit);
    } else h.plddt.backward(s.sn, d.plddt, dsg, n, dsgInit);
    dsgInit = true;
  }
  if (d.resolved && h.hasResolved) {
    Scratch sc;
#ifndef GRAD_F64
    if (s.bfRes) {
      const bf* drBf = toBf(d.resolved, (size_t)n * h.dense * 2);
      if (h.hasResolvedLn) {
        bf* drn = bfGet((size_t)n * h.Cs);
        linearBwdBf(h.resolved, static_cast<const bf*>(s.rnBf), drBf, drn, n);
        lnBackward(h.resolvedLn, s.lr, drn, dsg, n, dsgInit);
      } else linearBwdBf(h.resolved, static_cast<const bf*>(s.rnBf), drBf, dsg, n, dsgInit);
    } else
#endif
    if (h.hasResolvedLn) {
      real* drn = ARENA.get((size_t)n * h.Cs); h.resolved.backward(s.rn, d.resolved, drn, n);
      lnBackward(h.resolvedLn, s.lr, drn, dsg, n, dsgInit);
    } else h.resolved.backward(s.rn, d.resolved, dsg, n, dsgInit);
    dsgInit = true;
  }
  if (d.pae) {
    Scratch sc;
#ifndef GRAD_F64
    if (s.bfPair) {
      const bf* pnBf = static_cast<const bf*>(s.pnBf);
      if (h.hasPaeLn) {
        bf* dpn = bfGet(nn * h.C);
        if (h.split) splitHeadBwd(h.pae, h.paeInter, nullptr, pnBf, d.pae, dpn, cb.asym, n, h.NB);
        else linearBwdBf(h.pae, pnBf, toBf(d.pae, nn * h.NB), dpn, nn);
        lnBackward(h.paeLn, s.lp, dpn, dz, nn, dzInit);
      } else {
        if (h.split) splitHeadBwd(h.pae, h.paeInter, nullptr, pnBf, d.pae, dz, cb.asym, n, h.NB, dzInit);
        else linearBwdBf(h.pae, pnBf, toBf(d.pae, nn * h.NB), dz, nn, dzInit);
      }
    } else
#endif
    if (h.hasPaeLn) {
      real* dpn = ARENA.get(nn * h.C); head(h.pae, h.paeInter, s.pn, d.pae, dpn);
      lnBackward(h.paeLn, s.lp, dpn, dz, nn, dzInit);
    } else head(h.pae, h.paeInter, s.pn, d.pae, dz, dzInit);
    dzInit = true;
  }
  if (d.pde) {
    Scratch sc;
#ifndef GRAD_F64
    if (s.bfPair) {
      const bf* xnBf = static_cast<const bf*>(s.xnBf);
      if (!h.preSym && !h.hasLogitsLn) {
        bf* dh = bfGet(nn * h.NB);
        pairSymToBf(d.pde, dh, n, h.NB);
        linearBwdBf(h.pde, xnBf, dh, dz, nn, dzInit);
      } else {
        bf* dxn = bfGet(nn * h.C);
        if (h.preSym) {
          if (h.split) splitHeadBwd(h.pde, h.pdeInter, nullptr, xnBf, d.pde, dxn, cb.asym, n, h.NB);
          else linearBwdBf(h.pde, xnBf, toBf(d.pde, nn * h.NB), dxn, nn);
        } else {
          bf* dh = bfGet(nn * h.NB);
          pairSymToBf(d.pde, dh, n, h.NB);
          linearBwdBf(h.pde, xnBf, dh, dxn, nn);
        }
        if (!h.preSym) {
          lnBackward(h.logitsLn, s.lx, dxn, dz, nn, dzInit);
        } else {
          real* dsrc = ARENA.get(nn * h.C);
          if (h.hasLogitsLn) lnBackward(h.logitsLn, s.lx, dxn, dsrc, nn, false);
          else bfToFK<<<blocks(nn * h.C), 256, 0, STREAM>>>(dxn, dsrc, nn * h.C);
          pairSym(dsrc, dz, n, h.C, dzInit);
        }
      }
    } else
#endif
    if (!h.preSym && !h.hasLogitsLn) {
      real* dh = ARENA.get(nn * h.NB); pairSym(d.pde, dh, n, h.NB);
      h.pde.backward(s.xn, dh, dz, nn, dzInit);
    } else {
      real* dxn = ARENA.get(nn * h.C);
      if (h.preSym) head(h.pde, h.pdeInter, s.xn, d.pde, dxn);
      else { real* dh = ARENA.get(nn * h.NB); pairSym(d.pde, dh, n, h.NB); h.pde.backward(s.xn, dh, dxn, nn); }
      if (!h.preSym) {
        lnBackward(h.logitsLn, s.lx, dxn, dz, nn, dzInit);
      } else {
        real* dsrc = dxn;
        if (h.hasLogitsLn) { dsrc = ARENA.get(nn * h.C); lnBackward(h.logitsLn, s.lx, dxn, dsrc, nn, false); }
        pairSym(dsrc, dz, n, h.C, dzInit);
      }
    }
    dzInit = true;
  }
  if (!dzInit) GK(cudaMemsetAsync(dz, 0, nn * h.C * sizeof(real), STREAM));
  if (!dsgInit) GK(cudaMemsetAsync(dsg, 0, (size_t)n * h.Cs * sizeof(real), STREAM));
  {
    DualScope duals(h, true);
    for (size_t k = h.blocks.size(); k-- > 0;) {
      Scratch sc;
      real *po = ARENA.get(nn * h.C), *so = ARENA.get((size_t)n * h.Cs);
      auto bs = pairformerForward(h.blocks[k], h.d, s.pairs[k], s.singles[k], pairMask, maskT, seqMask, nullptr, po, so, n);
      pairformerBackward(h.blocks[k], h.d, bs, pairMask, maskT, seqMask, dz, dsg, dz, dsg, nullptr);
    }
  }
  real *dl = ARENA.get((size_t)n * h.C), *dr = ARENA.get((size_t)n * h.C);
  confPairInitBwdLR(dz, dl, dr, n, h.C);
  if (h.reembed) {
    const bool sparseRel = !h.relPos.hasBias && !h.relPos.trans && h.relPos.K == 139 && h.relPos.N == h.C;
    reembedPairInitBwd(dz, s.bin, pairMask, cb, h.distW.g, h.bondW.g, h.bondType.g, h.unspecified.g,
                       sparseRel ? h.relPos.w.g : nullptr, n, h.C, h.bins);
    if (!sparseRel && (h.relPos.w.g || (h.relPos.hasBias && h.relPos.b.g))) {
      Scratch sc;
      real* oh = ARENA.get(nn * 139);
      relposK<<<blocks(nn * 139), 256, 0, STREAM>>>(cb.ri, cb.ti, cb.asym, cb.ent, cb.sym, oh, n);
      h.relPos.backward(oh, dz, nullptr, nn);
    }
    if (cb.pairTermBackward) cb.pairTermBackward(dz);
    {
      Scratch sc;
      real *dp1 = ARENA.get((size_t)n * h.C), *dp2 = ARENA.get((size_t)n * h.C);
#ifndef GRAD_F64
      if (s.bfProd) {
        bf* prod = bfGet(nn * h.C);
        outerRowsBf(s.p1, s.p2, prod, n, h.C);
        bf* dprod = bfGet(nn * h.C);
        linearBwdBf(h.prodOut, prod, toBf(dz, nn * h.C), dprod, nn);
        outerRowsBwdBf(dprod, s.p1, s.p2, dp1, dp2, n, h.C);
      } else
#endif
      {
        real* prod = ARENA.get(nn * h.C);
        outerRows(s.p1, s.p2, prod, n, h.C);
        real* dprod = ARENA.get(nn * h.C); h.prodOut.backward(prod, dz, dprod, nn);
        outerRowsBwd(dprod, s.p1, s.p2, dp1, dp2, n, h.C);
      }
      const bool needDsIn = dtf || h.sInLn.g.g || h.sInLn.b.g;
      real* dsIn = needDsIn ? ARENA.get((size_t)n * h.F) : nullptr;
#ifndef GRAD_F64
      confGroupBwd({&h.leftTf, &h.rightTf, &h.prodIn1, &h.prodIn2, &h.sInToS}, s.sIn, static_cast<const bf*>(s.tfBf),
                   {dl, dr, dp1, dp2, dsg}, dsIn, n, false);
#else
      h.leftTf.backward(s.sIn, dl, dsIn, n);
      h.rightTf.backward(s.sIn, dr, dsIn, n, true);
      h.prodIn1.backward(s.sIn, dp1, dsIn, n, true);
      h.prodIn2.backward(s.sIn, dp2, dsIn, n, true);
      h.sInToS.backward(s.sIn, dsg, dsIn, n, true);
#endif
      if (dtf) lnBackward(h.sInLn, s.lsIn, dsIn, dtf, n, true);
      else if (needDsIn) { real* t = ARENA.get((size_t)n * h.F); lnBackward(h.sInLn, s.lsIn, dsIn, t, n, false); }
    }
    if (dtrunkSingle) lnBackward(h.sLn, s.lsS, dsg, dtrunkSingle, n, true);
    else if (h.sLn.g.g || h.sLn.b.g) { Scratch sc; real* t = ARENA.get((size_t)n * h.Cs); lnBackward(h.sLn, s.lsS, dsg, t, n, false); }
    if (dtrunkPair) lnBackward(h.zLn, s.lz, dz, dtrunkPair, nn, true);
    else if (h.zLn.g.g || h.zLn.b.g) { Scratch sc; real* t = ARENA.get(nn * h.C); lnBackward(h.zLn, s.lz, dz, t, nn, false); }
    return;
  }
  confPairInitBwdW(dz, s.bin, s.sq, h.unmasked ? nullptr : pairMask, h.distW.g, h.hasDist ? h.distF.g : nullptr, n, h.C, h.bins);
  // the single's input
  if (h.globalNorm) { if (dtrunkSingle) gnBackward(s.gs, trunkSingle, seqMask, n, dsg, dtrunkSingle, true); }
  else if (h.singleNorm) {
    if (dtrunkSingle || h.inSingleLn.g.g || h.inSingleLn.b.g) {
      Scratch sc;
      real* dc = ARENA.get((size_t)n * h.Cs); lnBackward(h.inSingleLn, s.lin_, dsg, dc, n, false);
      if (dtrunkSingle) {
        clampBwdK<<<blocks((size_t)n * h.Cs), 256, 0, STREAM>>>(trunkSingle, dc, (real)512, (size_t)n * h.Cs);
        add(dtrunkSingle, dc, (size_t)n * h.Cs);
      }
    }
  } else if (dtrunkSingle) add(dtrunkSingle, dsg, (size_t)n * h.Cs);
  // the pair's: the trunk's, the projections, the distogram
  if (dtrunkPair) { if (h.globalNorm) gnBackward(s.gz, trunkPair, pairMask, nn, dz, dtrunkPair, true); else add(dtrunkPair, dz, nn * h.C); }
  const real* tfIn = h.globalNorm ? s.tfn : tf;
  real* dtfn = (h.globalNorm && dtf) ? ARENA.get((size_t)n * h.F) : dtf;
#ifndef GRAD_F64
  confGroupBwd({&h.leftTf, &h.rightTf}, tfIn, static_cast<const bf*>(s.tfBf), {dl, dr}, dtfn, n, !h.globalNorm);
#else
  if (dtfn) {
    h.leftTf.backward(tfIn, dl, dtfn, n, !h.globalNorm);
    h.rightTf.backward(tfIn, dr, dtfn, n, true);
  } else { h.leftTf.backward(tfIn, dl, nullptr, n); h.rightTf.backward(tfIn, dr, nullptr, n); }
#endif
  if (!h.globalNorm) return;
  double* extraDev = nullptr;
  if (h.absent && (h.absL.g || h.absR.g || dtf)) {
    if (dtf) extraDev = reinterpret_cast<double*>(ARENA.get(2 * sizeof(double) / sizeof(real) + 2));
    absentBwdK<<<1, 256, 0, STREAM>>>(dl, dr, h.absL.w, h.absR.w, h.absL.g, h.absR.g, s.gt.mean, s.gt.istd, n, h.C, extraDev);
  }
  if (dtf) gnBackward(s.gt, tf, seqMask, n, dtfn, dtf, true, 0, 0, extraDev);
}

}  // namespace af3
}  // namespace grad
