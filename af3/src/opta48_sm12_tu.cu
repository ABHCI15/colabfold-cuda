// opta48_sm12_tu.cu - Blackwell (sm_120a / sm_121a) Diffusion Token Attention Option A (BN=48, BQ_sel=64)
// Guarded strictly by #if LF_DIFF_OPTA12 (empty TU when 0). Pure mma.sync + cp.async + ldmatrix (0 TMA, 0 spills).
#include "opta48_sm12.h"
#if LF_DIFF_OPTA12
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace opta48_sm12 {
static_assert(SMEM <= 49152 && (size_t)MINB * (SMEM + 1024) <= 101376, "2 CTAs/SM in 100 KB SMEM");
static_assert((size_t)WARPS * 16 * 96 <= 2 * STAGE, "swizzled epilogue fits stages");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define OPTA48_DEV 1
#else
#define OPTA48_DEV 0
#endif

#if OPTA48_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm2(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
__device__ __forceinline__ uint2 e4m3Pack8(const uint4 h) {
  return make_uint2(e4m3x2(h.x) | (e4m3x2(h.y) << 16), e4m3x2(h.z) | (e4m3x2(h.w) << 16));
}
__device__ __forceinline__ uint32_t kv48ByteOff(int row, int c8) {
  return (uint32_t)(row * 96 + ((c8 ^ ((row >> 2) & 1)) << 4));
}
__device__ __forceinline__ bool testBit128(uint64_t lo, uint64_t hi, int b) {
  return b < 64 ? (((lo >> b) & 1ull) != 0ull) : (((hi >> (b - 64)) & 1ull) != 0ull);
}
__device__ __forceinline__ void setBit128(uint64_t& lo, uint64_t& hi, int b) {
  if (b < 64) lo |= (1ull << b);
  else hi |= (1ull << (b - 64));
}
__device__ __forceinline__ void clearBit128(uint64_t& lo, uint64_t& hi, int b) {
  if (b < 64) lo &= ~(1ull << b);
  else hi &= ~(1ull << (b - 64));
}
#endif

// =================================================================================================
// Fold-Static Prepare Kernel 1: Per-(row q, head h) exact base-2 LSE_2(B(q, I_m)) and
// e_row[h, q, m] = 2 * p_bias(q, m) * d_TV(q, m) with strict j < N tail mask (KITE #8125947554).
// Grid: (N, H), Block: 128 threads (each thread handles blocks m = tid, tid+128; since M <= 128, 1 block/thread!).
// =================================================================================================
__global__ void __launch_bounds__(128)
prepRowStatsK(const half* biasHalf, int biasStride, int n, int M,
              float* eRowOut, float* lse2Out, uint8_t* rowBadOut) {
#if OPTA48_DEV
  const int q = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  if (q >= n || h >= H) return;
  const half* rowB = biasHalf + ((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride;

  __shared__ float sLse[MAX_M];
  __shared__ uint32_t sWarpBad[4];

  float lseM = -INFINITY;
  float dtvM = 0.f;
  bool blkBad = false;
  if (tid < M) {
    const int j0 = tid * BN;
    const int cnt = (j0 + BN <= n) ? BN : (n - j0);
    float mx = -INFINITY;
    for (int k = 0; k < cnt; ++k) {
      const float v = __half2float(rowB[j0 + k]);
      // Flag NaN or +Inf while preserving intentional -Inf masks (KITE #8131749343)
      if (isnan(v) || (isinf(v) && v > 0.f)) blkBad = true;
      if (v > mx) mx = v;
    }
    float s = 0.f;
    if (isfinite(mx)) {
      for (int k = 0; k < cnt; ++k) s += exp2f(__half2float(rowB[j0 + k]) - mx);
    }
    lseM = (s > 0.f) ? (mx + log2f(s)) : -INFINITY;
    const float unif = 1.f / (float)cnt;
    float tv = 0.f;
    for (int k = 0; k < cnt; ++k) {
      const float w = (s > 0.f) ? exp2f(__half2float(rowB[j0 + k]) - lseM) : unif;
      tv += fabsf(w - unif);
    }
    dtvM = 0.5f * tv;
  }
  sLse[tid] = lseM;
  const uint32_t wBad = __any_sync(0xFFFFFFFFu, blkBad) ? 1u : 0u;
  if ((tid & 31) == 0) sWarpBad[tid >> 5] = wBad;
  __syncthreads();

  // Compute exact row LSE_2 across all M blocks in thread 0 (fixed order -> 100% deterministic)
  __shared__ float sRowLse;
  if (tid == 0) {
    rowBadOut[(size_t)h * (size_t)n + (size_t)q] =
        (sWarpBad[0] | sWarpBad[1] | sWarpBad[2] | sWarpBad[3]) ? 1u : 0u;
    float rmx = -INFINITY;
    for (int m = 0; m < M; ++m) if (sLse[m] > rmx) rmx = sLse[m];
    float rs = 0.f;
    for (int m = 0; m < M; ++m) if (isfinite(sLse[m])) rs += exp2f(sLse[m] - rmx);
    sRowLse = (rs > 0.f) ? (rmx + log2f(rs)) : -INFINITY;
  }
  __syncthreads();

  if (tid < M) {
    const float rowLse = sRowLse;
    const float pBias = (isfinite(lseM) && isfinite(rowLse)) ? exp2f(lseM - rowLse) : 0.f;
    const size_t idx = ((size_t)h * (size_t)n + (size_t)q) * (size_t)M + (size_t)tid;
    eRowOut[idx] = 2.f * pBias * dtvM;
    lse2Out[idx] = lseM;
  }
#else
  (void)biasHalf; (void)biasStride; (void)n; (void)M; (void)eRowOut; (void)lse2Out; (void)rowBadOut;
#endif
}

// =================================================================================================
// Fold-Static Prepare Kernel 2: Per-(qt64, head h) greedy adaptive F_tile <= F_MAX ranked by
// R_tile(b) = max_{q in qt64} [p_bias * d_TV] + KITE #8126250176 necessary-intersection 1-swap rescue,
// then emits biasC[h, q, 0..M_pad-1] (LSE_2 on coarse blocks, -1e4f on fine/OOB), fineMaskLo/Hi, denseTile.
// Grid: (NQ64, H), Block: 64 threads (1 thread per query row in the BQ_SEL=64 tile!).
// =================================================================================================
__global__ void __launch_bounds__(64)
prepSelectTilesK(const float* eRow, const float* lse2Tmp, const uint8_t* rowBad,
                 int n, int M, int M_pad, int nq64,
                 half* biasC, uint64_t* fineMaskLo, uint64_t* fineMaskHi, uint8_t* denseTile) {
#if OPTA48_DEV
  const int qt = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;                                  // 0..63
  const int q0 = qt * BQ_SEL;
  const int q1 = (q0 + BQ_SEL < n) ? (q0 + BQ_SEL) : n;
  const int q = q0 + tid;
  const bool live = (q < n);

  // Fail-closed nonfinite bias guard (KITE #8131749343): any NaN/+Inf row in this tile forces dense!
  __shared__ uint32_t sTileBad[2];
  const bool myBad = live && (rowBad[(size_t)h * (size_t)n + (size_t)q] != 0u);
  const uint32_t wBad = __any_sync(0xFFFFFFFFu, myBad) ? 1u : 0u;
  if ((tid & 31) == 0) sTileBad[tid >> 5] = wBad;
  __syncthreads();
  if ((sTileBad[0] | sTileBad[1]) != 0u) {
    if (tid == 0) {
      fineMaskLo[h * nq64 + qt] = 0ull;
      fineMaskHi[h * nq64 + qt] = 0ull;
      denseTile[h * nq64 + qt] = 1u;
    }
    if (live) {
      half* dst = biasC + ((size_t)h * (size_t)n + (size_t)q) * (size_t)M_pad;
      const half negBig = __float2half_rn(-1e4f);
      for (int m = 0; m < M_pad; ++m) dst[m] = negBig;
    }
    return;
  }

  const float* myE = live ? (eRow + ((size_t)h * (size_t)n + (size_t)q) * (size_t)M) : nullptr;
  const float* myLse = live ? (lse2Tmp + ((size_t)h * (size_t)n + (size_t)q) * (size_t)M) : nullptr;

  __shared__ float sRtile[MAX_M];
  __shared__ float sBuf[64];
  __shared__ int sIdxBuf[64];
  __shared__ uint64_t sMaskLo, sMaskHi;
  __shared__ float sMaxE;
  __shared__ int sArgMaxQ;

  // Helper: 64-thread deterministic max reduction (tie-break smallest tid)
  auto reduceMax = [&](float val) -> float {
    sBuf[tid] = val;
    __syncthreads();
    if (tid < 32) { if (sBuf[tid + 32] > sBuf[tid]) sBuf[tid] = sBuf[tid + 32]; } __syncthreads();
    if (tid < 16) { if (sBuf[tid + 16] > sBuf[tid]) sBuf[tid] = sBuf[tid + 16]; } __syncthreads();
    if (tid < 8)  { if (sBuf[tid + 8]  > sBuf[tid]) sBuf[tid] = sBuf[tid + 8];  } __syncthreads();
    if (tid < 4)  { if (sBuf[tid + 4]  > sBuf[tid]) sBuf[tid] = sBuf[tid + 4];  } __syncthreads();
    if (tid < 2)  { if (sBuf[tid + 2]  > sBuf[tid]) sBuf[tid] = sBuf[tid + 2];  } __syncthreads();
    if (tid == 0) sMaxE = (sBuf[1] > sBuf[0]) ? sBuf[1] : sBuf[0];
    __syncthreads();
    return sMaxE;
  };
  auto reduceArgMax = [&](float val) -> int {
    sBuf[tid] = val; sIdxBuf[tid] = tid;
    __syncthreads();
    for (int off = 32; off >= 1; off >>= 1) {
      if (tid < off) {
        if (sBuf[tid + off] > sBuf[tid]) { sBuf[tid] = sBuf[tid + off]; sIdxBuf[tid] = sIdxBuf[tid + off]; }
      }
      __syncthreads();
    }
    if (tid == 0) sArgMaxQ = sIdxBuf[0];
    __syncthreads();
    return sArgMaxQ;
  };

  // 1. Mandatory +/-1 diagonal blocks overlapping [q0, q1)
  const int bLo = (q0 / BN > 0) ? (q0 / BN - 1) : 0;
  const int bHi = (((q1 - 1) / BN + 1) < M) ? ((q1 - 1) / BN + 1) : (M - 1);
  uint64_t diagLo = 0ull, diagHi = 0ull;
  for (int b = bLo; b <= bHi; ++b) setBit128(diagLo, diagHi, b);
  uint64_t aLo = diagLo, aHi = diagHi;

  // 2. Initial coarse residual sq per query row
  float sq = 0.f;
  if (live) {
    for (int m = 0; m < M; ++m) {
      if (!testBit128(aLo, aHi, m)) sq += myE[m];
    }
  }
  float aE = reduceMax(live ? sq : 0.f);

  // 3. Greedy add highest-R_tile(b) until aE <= TAU_V or popcount == min(F_MAX, M)
  // Compute sRtile lazily (1 thread per column m) only when a greedy step is needed (PLUMB #8132435515).
  const int fLim = (F_MAX < M) ? F_MAX : M;
  int fCnt = __popcll(aLo) + __popcll(aHi);
  if (aE > TAU_V && fCnt < fLim) {
    const int rowsTile = q1 - q0;
    const float* tileE = eRow + ((size_t)h * (size_t)n + (size_t)q0) * (size_t)M;
    for (int m = tid; m < M; m += 64) {
      float mx = -1.f;
      for (int r = 0; r < rowsTile; ++r) {
        const float v = 0.5f * tileE[(size_t)r * (size_t)M + (size_t)m];
        if (v > mx) mx = v;
      }
      sRtile[m] = mx;
    }
    __syncthreads();
    while (aE > TAU_V && fCnt < fLim) {
      int bestM = -1;
      float bestR = -1.f;
      for (int m = 0; m < M; ++m) {
        if (!testBit128(aLo, aHi, m) && sRtile[m] > bestR) {
          bestR = sRtile[m];
          bestM = m;
        }
      }
      if (bestM < 0) break;
      setBit128(aLo, aHi, bestM);
      ++fCnt;
      if (live) sq -= myE[bestM];
      aE = reduceMax(live ? sq : 0.f);
    }
  }

  // 5. KITE #8126250176 + WARP #8126224039 exact 1-swap rescue if aE > TAU_V
  if (aE > TAU_V) {
    // 5a. WARP single-q* argmax candidate j_warp
    const int qStarRel = reduceArgMax(live ? sq : -1.f);
    const float* eStar = eRow + ((size_t)h * (size_t)n + (size_t)(q0 + qStarRel)) * (size_t)M;
    int jWarp = -1;
    float jWarpVal = -1.f;
    for (int m = 0; m < M; ++m) {
      if (!testBit128(aLo, aHi, m) && eStar[m] > jWarpVal) {
        jWarpVal = eStar[m];
        jWarp = m;
      }
    }
    int bestI = -1, bestJ = -1;
    float bestE = aE;
    if (jWarp >= 0) {
      const float ejW = live ? myE[jWarp] : 0.f;
      for (int iCand = 0; iCand < M; ++iCand) {
        if (!testBit128(aLo, aHi, iCand) || testBit128(diagLo, diagHi, iCand)) continue;
        float cE = reduceMax(live ? (sq + myE[iCand] - ejW) : 0.f);
        if (cE < bestE - 1e-7f) { bestE = cE; bestI = iCand; bestJ = jWarp; }
      }
    }
    // 5b. KITE exact necessary candidate set C = {j coarse : e[q, j] >= sq - TAU_V for ALL failing rows q}
    const bool failing = live && (sq > TAU_V);
    const float need = sq - TAU_V;
    for (int jCand = 0; jCand < M; ++jCand) {
      if (testBit128(aLo, aHi, jCand)) continue;
      const bool ok = (!failing) || (myE[jCand] + 1e-7f >= need);
      // All 64 threads must take the same branch before the next block reduction.
      if (!__syncthreads_and(ok)) continue;
      const float ej = live ? myE[jCand] : 0.f;
      for (int iCand = 0; iCand < M; ++iCand) {
        if (!testBit128(aLo, aHi, iCand) || testBit128(diagLo, diagHi, iCand)) continue;
        float cE = reduceMax(live ? (sq + myE[iCand] - ej) : 0.f);
        if (cE < bestE - 1e-7f) { bestE = cE; bestI = iCand; bestJ = jCand; }
      }
    }
    if (bestI >= 0 && bestJ >= 0) {
      clearBit128(aLo, aHi, bestI);
      setBit128(aLo, aHi, bestJ);
      aE = bestE;
    }
  }

  if (tid == 0) {
    sMaskLo = aLo; sMaskHi = aHi;
    fineMaskLo[h * nq64 + qt] = aLo;
    fineMaskHi[h * nq64 + qt] = aHi;
    denseTile[h * nq64 + qt] = !(aE <= TAU_V) ? 1u : 0u;             // fail-closed on NaN/Inf
  }
  __syncthreads();

  // 6. Write biasC[h, q, 0..M_pad-1]: LSE_2 on coarse blocks, -1e4f on fine/OOB blocks (0 double-count!)
  if (live) {
    const uint64_t fLo = sMaskLo, fHi = sMaskHi;
    half* dst = biasC + ((size_t)h * (size_t)n + (size_t)q) * (size_t)M_pad;
    const half negBig = __float2half_rn(-1e4f);
    for (int m = 0; m < M_pad; ++m) {
      if (m < M && !testBit128(fLo, fHi, m)) dst[m] = __float2half_rn(myLse[m]);
      else dst[m] = negBig;
    }
  }
#else
  (void)eRow; (void)lse2Tmp; (void)rowBad; (void)n; (void)M; (void)M_pad; (void)nq64;
  (void)biasC; (void)fineMaskLo; (void)fineMaskHi; (void)denseTile;
#endif
}

__global__ void __launch_bounds__(32)
prepHeadSparseK(const uint64_t* fineMaskLo, const uint64_t* fineMaskHi,
                const uint8_t* denseTile, int M, int nq64, uint8_t* headHasSparse) {
#if OPTA48_DEV
  const int h = (int)threadIdx.x;
  if (h >= H) return;
  const uint8_t* dt = denseTile + h * nq64;
  const uint64_t* fLo = fineMaskLo + h * nq64;
  const uint64_t* fHi = fineMaskHi + h * nq64;
  const uint64_t allLo = (M >= 64) ? ~0ull : ((1ull << M) - 1ull);
  const uint64_t allHi = (M > 64) ? ((M >= 128) ? ~0ull : ((1ull << (M - 64)) - 1ull)) : 0ull;
  const int nCoarse = (M + BK - 1) / BK;
  const int nq128 = (nq64 + 1) / 2;
  int effTiles = 0;
  for (int qt128 = 0; qt128 < nq128; ++qt128) {
    const int q0 = qt128 * 2, q1 = q0 + 1;
    const bool live1 = (q1 < nq64);
    const bool d0 = (dt[q0] != 0u);
    const bool d1 = (!live1) || (dt[q1] != 0u);
    if (d0 && (!live1 || d1)) {
      effTiles += M;
    } else {
      const uint64_t mLo0 = d0 ? allLo : fLo[q0];
      const uint64_t mHi0 = d0 ? allHi : fHi[q0];
      const uint64_t mLo1 = (!live1) ? 0ull : (d1 ? allLo : fLo[q1]);
      const uint64_t mHi1 = (!live1) ? 0ull : (d1 ? allHi : fHi[q1]);
      effTiles += __popcll(mLo0 | mLo1) + __popcll(mHi0 | mHi1) + nCoarse;
    }
  }
  const int denseTiles = nq128 * M;
  const float savedFrac = (denseTiles > 0) ? (1.f - (float)effTiles / (float)denseTiles) : 0.f;
  // WARP #8129557468: fold-static per-head minimum saved-tile floor (default >= 15%)
  headHasSparse[h] = (savedFrac >= MIN_SAVE_FRAC) ? 1u : 0u;
#else
  (void)fineMaskLo; (void)fineMaskHi; (void)denseTile; (void)M; (void)nq64; (void)headHasSparse;
#endif
}

// =================================================================================================
// Per-Step-Fresh Kernel 1: Coalesced 16-head (K_c, V_c) pooling (1 CTA / (sample, block), 96 threads,
// skips heads with headHasSparse[h]==0, 0 B SMEM, 0 atomics, strict j < N tail guard, S=1 == S=5!).
// =================================================================================================
__global__ void __launch_bounds__(96, 4)
poolOptA48K(const half* qkvg, const uint8_t* headHasSparse, half* kcOut, half* vcOut, int n, int M, int M_pad) {
#if OPTA48_DEV
  const int m = (int)blockIdx.x;                                     // 0..M_pad-1
  const size_t s = (size_t)blockIdx.y;                               // 0..NS-1
  const int tid = (int)threadIdx.x;                                  // 0..95 -> 8 halves each = 768 = H*D
  const int h = (tid * 8) / D;
  if (!headHasSparse[h]) return;
  const int d0 = (tid * 8) % D;
  constexpr size_t Wd = (size_t)H * D;
  constexpr size_t W4 = 4 * Wd;

  half* dstK = kcOut + ((s * H + h) * (size_t)M_pad + (size_t)m) * D + d0;
  half* dstV = vcOut + ((s * H + h) * (size_t)M_pad + (size_t)m) * D + d0;

  if (m >= M) {
    *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  const int j0 = m * BN;
  const int cnt = (j0 + BN <= n) ? BN : (n - j0);
  const float invCnt = 1.f / (float)cnt;
  const half* rowBase = qkvg + (s * (size_t)n + (size_t)j0) * W4 + tid * 8;

  float sk[8] = {}, sv[8] = {};
  for (int k = 0; k < cnt; ++k) {
    const uint4 vk = *reinterpret_cast<const uint4*>(rowBase + (size_t)k * W4 + Wd);
    const uint4 vv = *reinterpret_cast<const uint4*>(rowBase + (size_t)k * W4 + 2 * Wd);
    const uint32_t* pk = reinterpret_cast<const uint32_t*>(&vk);
    const uint32_t* pv = reinterpret_cast<const uint32_t*>(&vv);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float2 fk = __half22float2(asH2(pk[r]));
      float2 fv = __half22float2(asH2(pv[r]));
      sk[2 * r] += fk.x; sk[2 * r + 1] += fk.y;
      sv[2 * r] += fv.x; sv[2 * r + 1] += fv.y;
    }
  }
  uint4 outK, outV;
  uint32_t* ok = reinterpret_cast<uint32_t*>(&outK);
  uint32_t* ov = reinterpret_cast<uint32_t*>(&outV);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    ok[r] = pack2(sk[2 * r] * invCnt, sk[2 * r + 1] * invCnt);
    ov[r] = pack2(sv[2 * r] * invCnt, sv[2 * r + 1] * invCnt);
  }
  *reinterpret_cast<uint4*>(dstK) = outK;
  *reinterpret_cast<uint4*>(dstV) = outV;
#else
  (void)qkvg; (void)headHasSparse; (void)kcOut; (void)vcOut; (void)n; (void)M; (void)M_pad;
#endif
}

// =================================================================================================
// Per-Step-Fresh Kernel 2a/2b: Deterministic 4-Way Split-K Tensor Core (mma.sync.m16n8k16) Exact
// WARP Gram Frobenius Bypass: ms_exact = <Q^T Q, dK^T dK>_F / (N*N*D) gated strictly among
// headHasSparse[h] == 1 heads. Fail-closed on NaN/Inf via !(msExact <= tauMs).
// 6-tile upper-triangle symmetry: 6 warps (192 thr), CHUNK=64, 14 KB SMEM.
// Grid 2a: (H, NS, GRAM_SPLIT_K=4) -> 4x SM occupancy on 170-SM RTX 5090, 0 atomics, 0 B spills!
// Grid 2b: (H, NS), 128 thr -> fixed-order sum sk=0..3 of G and H separately before <G, H>_F!
// =================================================================================================
__global__ void __launch_bounds__(192, 4)
gramMsSplitK(const half* qkvg, const float* qBias, const half* kc, const uint8_t* headHasSparse,
             int n, int M_pad, float tauMs, float* partGH, bool forceCompute = false) {
#if OPTA48_DEV
  const int h = (int)blockIdx.x;
  const size_t s = (size_t)blockIdx.y;
  const int sk = (int)blockIdx.z;                                    // 0..GRAM_SPLIT_K-1
  const int tid = (int)threadIdx.x;
  if (!headHasSparse[h] || (tauMs <= 0.f && !forceCompute)) return;

  constexpr int CHUNK = 64;
  constexpr int LD = CHUNK + 8;                                      // 72 halves = 144 B/row (bank-conflict free)
  constexpr size_t Wd = (size_t)H * D;
  constexpr size_t W4 = 4 * Wd;

  __shared__ __align__(16) half sQ[D][LD];                           // 48 * 72 * 2 = 6,912 B
  __shared__ __align__(16) half sDK[D][LD];                          // 48 * 72 * 2 = 6,912 B
  __shared__ float sQb[D];

  if (tid < D) sQb[tid] = qBias ? qBias[h * D + tid] : 0.f;
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const bool isH = (warp >= 3);
  const int wm = isH ? (warp - 3) : warp;                            // 0, 1, 2
  const int wn1 = (wm + 1 == 3) ? 0 : (wm + 1);                      // off-diag partner: (0,1), (1,2), (2,0)
  half (*myMat)[LD] = isH ? sDK : sQ;

  float acc[4][4] = {};                                              // 2 x (16x16) FP32 tiles (16 regs)
  const half* base = qkvg + s * (size_t)n * W4 + h * D;
  const half* kcHead = kc + (s * H + h) * (size_t)M_pad * D;

  const int rLane = tid / 6;                                         // 0..31
  const int d0 = (tid - rLane * 6) * 8;                              // 0, 8, 16, 24, 32, 40
  float qb[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) qb[i] = sQb[d0 + i];

  const int nChunks = (n + CHUNK - 1) / CHUNK;
  const int cStart = (sk * nChunks) / GRAM_SPLIT_K;
  const int cEnd = ((sk + 1) * nChunks) / GRAM_SPLIT_K;

  for (int ch = cStart; ch < cEnd; ++ch) {
    const int j0 = ch * CHUNK;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = it * 32 + rLane;
      const int j = j0 + r;
      if (j < n) {
        const int blk = j / BN;
        const uint4 qv = *reinterpret_cast<const uint4*>(base + (size_t)j * W4 + d0);
        const uint4 kv = *reinterpret_cast<const uint4*>(base + (size_t)j * W4 + Wd + d0);
        const uint4 kcv = *reinterpret_cast<const uint4*>(kcHead + (size_t)blk * D + d0);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(&qv);
        const uint32_t* kp = reinterpret_cast<const uint32_t*>(&kv);
        const uint32_t* kcp = reinterpret_cast<const uint32_t*>(&kcv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 qf = __half22float2(asH2(qp[p]));
          const float2 kf = __half22float2(asH2(kp[p]));
          const float2 kcf = __half22float2(asH2(kcp[p]));
          sQ[d0 + 2 * p][r]      = __float2half_rn(qf.x + qb[2 * p]);
          sQ[d0 + 2 * p + 1][r]  = __float2half_rn(qf.y + qb[2 * p + 1]);
          sDK[d0 + 2 * p][r]     = __float2half_rn(kf.x - kcf.x);
          sDK[d0 + 2 * p + 1][r] = __float2half_rn(kf.y - kcf.y);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sQ[d0 + i][r]  = __float2half_rn(0.f);
          sDK[d0 + i][r] = __float2half_rn(0.f);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kOff = ks * 16;
      uint32_t a[4], b0[4], b1[4];
      ldsm4(a,  su(&myMat[wm  * 16 + (lane & 15)][kOff + (lane >> 4) * 8]));
      ldsm4(b0, su(&myMat[wm  * 16 + ((lane >> 4) * 8) + (lane & 7)][kOff + ((lane >> 3) & 1) * 8]));
      ldsm4(b1, su(&myMat[wn1 * 16 + ((lane >> 4) * 8) + (lane & 7)][kOff + ((lane >> 3) & 1) * 8]));
      mma16816(acc[0], a, b0[0], b0[1]);
      mma16816(acc[1], a, b0[2], b0[3]);
      mma16816(acc[2], a, b1[0], b1[1]);
      mma16816(acc[3], a, b1[2], b1[3]);
    }
    __syncthreads();
  }

  // Write partial [3 warps x 2 tiles x 16 x 16] = 1,536 floats for G (offset 0) or H (offset 1536)
  float* dstBase = partGH + (((s * H + h) * (size_t)GRAM_SPLIT_K + (size_t)sk) * 3072u)
                          + (isH ? 1536u : 0u) + (size_t)wm * 512u;
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    float* dt = dstBase + (size_t)t * 256u;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int r0 = g, c0 = nb * 8 + tig * 2;
      *reinterpret_cast<float2*>(&dt[r0 * 16 + c0])       = make_float2(acc[t * 2 + nb][0], acc[t * 2 + nb][1]);
      *reinterpret_cast<float2*>(&dt[(r0 + 8) * 16 + c0]) = make_float2(acc[t * 2 + nb][2], acc[t * 2 + nb][3]);
    }
  }
#else
  (void)qkvg; (void)qBias; (void)kc; (void)headHasSparse; (void)n; (void)M_pad; (void)tauMs;
  (void)partGH; (void)forceCompute;
#endif
}

__global__ void __launch_bounds__(128, 4)
gramMsReduceK(const float* partGH, const uint8_t* headHasSparse, int n, float tauMs,
              uint8_t* headBypass, float* msOut = nullptr) {
#if OPTA48_DEV
  const int h = (int)blockIdx.x;
  const size_t s = (size_t)blockIdx.y;
  const int tid = (int)threadIdx.x;
  if (!headHasSparse[h]) {
    if (tid == 0) {
      headBypass[s * H + h] = 1u;
      if (msOut) msOut[s * H + h] = -1.f;
    }
    return;
  }
  if (tauMs <= 0.f && !msOut) {
    if (tid == 0) headBypass[s * H + h] = 0u;
    return;
  }

  const float* base = partGH + (s * H + h) * (size_t)GRAM_SPLIT_K * 3072u;
  double sum = 0.0;
  double absSum = 0.0;
  // 128 threads x 6 float2 elems = 1,536 upper-triangle entries (fixed index order sk=0..3, double accum!)
  for (int idx2 = tid; idx2 < 768; idx2 += 128) {
    const int idx = idx2 * 2;
    const double w = ((idx & 511) < 256) ? 1.0 : 2.0;                // t=0 diag (weight 1), t=1 off-diag (weight 2)
    double gx = 0.0, gy = 0.0, hx = 0.0, hy = 0.0;
    double gAbsX = 0.0, gAbsY = 0.0, hAbsX = 0.0, hAbsY = 0.0;
#pragma unroll
    for (int sk = 0; sk < GRAM_SPLIT_K; ++sk) {
      const float* p = base + (size_t)sk * 3072u;
      const float2 gv = *reinterpret_cast<const float2*>(&p[idx]);
      const float2 hv = *reinterpret_cast<const float2*>(&p[1536 + idx]);
      const double gdx = (double)gv.x, gdy = (double)gv.y;
      const double hdx = (double)hv.x, hdy = (double)hv.y;
      gx += gdx; gy += gdy;
      hx += hdx; hy += hdy;
      gAbsX += fabs(gdx); gAbsY += fabs(gdy);
      hAbsX += fabs(hdx); hAbsY += fabs(hdy);
    }
    sum = fma(w * gx, hx, sum);
    sum = fma(w * gy, hy, sum);
    absSum = fma(w * gAbsX, hAbsX, absSum);
    absSum = fma(w * gAbsY, hAbsY, absSum);
  }
  for (int off = 16; off >= 1; off >>= 1) {
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    absSum += __shfl_xor_sync(0xFFFFFFFFu, absSum, off);
  }
  __shared__ double sRed[4], sAbsRed[4];
  const int warp = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    sRed[warp] = sum;
    sAbsRed[warp] = absSum;
  }
  __syncthreads();
  if (tid == 0) {
    const double tot = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);
    const double totAbs = (sAbsRed[0] + sAbsRed[1]) + (sAbsRed[2] + sAbsRed[3]);
    const double denom = (double)n * (double)n * (double)D;
    const double msExact = tot / denom;
    const double msErr = (totAbs / denom) * 1e-4;
    if (msOut) msOut[s * H + h] = (float)msExact;
    // Fail-closed guard: bypass on NaN/Inf, > tauMs, or catastrophic cancellation where FP32 rounding uncertainty reaches tauMs.
    const bool pass = isfinite(msExact) && isfinite(msErr) && ((msExact + msErr) <= (double)tauMs) && (msErr <= (double)tauMs);
    headBypass[s * H + h] = (tauMs > 0.f && !pass) ? 1u : 0u;
  }
#else
  (void)partGH; (void)headHasSparse; (void)n; (void)tauMs; (void)headBypass; (void)msOut;
#endif
}

struct alignas(16) SchedMeta {
  uint16_t steps[144];                                               // up to 128 fine + 3 coarse tiles
  int totalSteps;
  uint32_t pad0;
  uint64_t mLo[2];                                                   // per-half fine masks (kept in SMEM -> 0 spills!)
  uint64_t mHi[2];
  uint8_t dense[2];
  uint8_t pad1[6];
  const half* base;
  const half* biasHead;
  const half* biasCHead;
  const half* kcHead;
  const half* vcHead;
};
static_assert(sizeof(SchedMeta) <= SCHED_BYTES, "SchedMeta fits free SMEM tail");

// =================================================================================================
// Per-Step-Fresh Kernel 3: Option A Sparse+Coarse fg2r48l2 (BQ=128, BK=48, Union-of-Halves BQ_sel=64,
// 42.5 KB SMEM, 2 CTAs/SM, 0 B spills, exact zero-overlap coarse masking, exact dense bypass).
// =================================================================================================
template <class OT, bool A16>
__global__ void __launch_bounds__(WARPS * 32, MINB)
fg2r48OptAK(const half* qkvg, const half* biasHalf, int biasStride,
            const half* biasC, const uint64_t* fineMaskLo, const uint64_t* fineMaskHi,
            const uint8_t* denseTile, const uint8_t* headBypass,
            const half* kc, const half* vc,
            OT* out, int n, int M, int M_pad, int nq64,
            float scale, const float* qBias, size_t rowsTotal, unsigned* pvOvf) {
#if OPTA48_DEV
  constexpr int NT = WARPS * 32;
  constexpr bool OUT8 = std::is_same_v<OT, uint8_t>;
  constexpr int KV_CHUNKS = BK * 6;
  constexpr int B_CHUNKS = BQ * 6;
  constexpr int KV_PER = (KV_CHUNKS + NT - 1) / NT;                  // 3
  constexpr int B_PER = B_CHUNKS / NT;                               // 6 (warp-partitioned: warps 0..1 -> rows 0..63, 2..3 -> 64..127)
  static_assert(B_CHUNKS % NT == 0, "exact 6 bias chunks/thread");

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  SchedMeta* meta = reinterpret_cast<SchedMeta*>(smem + 2 * STAGE);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int halfId = warp >> 1;                                      // 0 for warps 0..1, 1 for warps 2..3

  const unsigned b = blockIdx.y, qt = blockIdx.x;
  const int h = (int)(b / (unsigned)rowsTotal);
  const size_t rl = (size_t)(b % (unsigned)rowsTotal);
  const int q0 = (int)qt * BQ;
  const size_t Wd = (size_t)H * D, W4 = 4 * Wd;

  // Build uniform tile schedule & store head pointers/masks in SMEM (eliminates spills on A16=false!)
  if (tid == 0) {
    const int qt64_0 = (int)qt * 2;
    const int qt64_1 = qt64_0 + 1;
    const bool byp = (headBypass[rl * (size_t)H + (size_t)h] != 0u);
    const bool d0 = byp || (denseTile[h * nq64 + qt64_0] != 0u);
    const bool live1 = (qt64_1 < nq64);
    const bool d1 = byp || (!live1) || (denseTile[h * nq64 + qt64_1] != 0u);

    const uint64_t allLo = (M >= 64) ? ~0ull : ((1ull << M) - 1ull);
    const uint64_t allHi = (M > 64) ? ((M >= 128) ? ~0ull : ((1ull << (M - 64)) - 1ull)) : 0ull;

    const uint64_t mLo0 = d0 ? allLo : fineMaskLo[h * nq64 + qt64_0];
    const uint64_t mHi0 = d0 ? allHi : fineMaskHi[h * nq64 + qt64_0];
    const uint64_t mLo1 = (!live1) ? 0ull : (d1 ? allLo : fineMaskLo[h * nq64 + qt64_1]);
    const uint64_t mHi1 = (!live1) ? 0ull : (d1 ? allHi : fineMaskHi[h * nq64 + qt64_1]);

    meta->mLo[0] = mLo0; meta->mHi[0] = mHi0; meta->dense[0] = d0 ? 1u : 0u;
    meta->mLo[1] = mLo1; meta->mHi[1] = mHi1; meta->dense[1] = d1 ? 1u : 0u;
    meta->base = qkvg + rl * (size_t)n * W4 + (size_t)h * D;
    meta->biasHead = biasHalf + (size_t)h * (size_t)n * (size_t)biasStride;
    meta->biasCHead = biasC + (size_t)h * (size_t)n * (size_t)M_pad;
    meta->kcHead = kc + (rl * (size_t)H + (size_t)h) * (size_t)M_pad * D;
    meta->vcHead = vc + (rl * (size_t)H + (size_t)h) * (size_t)M_pad * D;

    const uint64_t uLo = mLo0 | mLo1;
    const uint64_t uHi = mHi0 | mHi1;
    int cnt = 0;
    for (int m = 0; m < M; ++m) {
      if (testBit128(uLo, uHi, m)) meta->steps[cnt++] = (uint16_t)m;
    }
    if (!d0 || (live1 && !d1)) {
      const int nCoarse = (M + BK - 1) / BK;
      for (int c = 0; c < nCoarse; ++c) meta->steps[cnt++] = (uint16_t)(0x8000u | (unsigned)c);
    }
    meta->totalSteps = cnt;
  }
  __syncthreads();
  const int totalSteps = meta->totalSteps;

  // Compute tile offsets inline inside issueStep & read head pointers from SMEM -> 0 B spills on A16=true & false!
  auto issueStep = [&](int step, int st) {
    const uint16_t ent = meta->steps[step];
    const bool isCoarse = (ent & 0x8000u) != 0u;
    const int idx = (int)(ent & 0x7FFFu);
    const int j0 = idx * BK;
    const uint32_t K = sb + (uint32_t)(st * (int)STAGE);
    const uint32_t V = K + (uint32_t)KV_BYTES;
    const uint32_t B = V + (uint32_t)KV_BYTES;
    if (!isCoarse) {
      const bool fullTile = (j0 + BK <= n);
      const half* basePtr = meta->base;
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        const int u = k * NT + tid;
        if (u >= KV_CHUNKS) continue;
        const int jj = u / 6, c8 = u - jj * 6;
        const bool ok = fullTile || (j0 + jj < n);
        const half* kp = basePtr + (size_t)(ok ? (j0 + jj) : 0) * W4 + Wd + c8 * 8;
        const uint32_t ko = kv48ByteOff(jj, c8);
        cpAsync16(K + ko, kp, ok);
        cpAsync16(V + ko, kp + Wd, ok);
      }
      const bool myAct = testBit128(meta->mLo[halfId], meta->mHi[halfId], idx);
      if (myAct) {
        const half* bPtr = meta->biasHead;
#pragma unroll
        for (int k = 0; k < B_PER; ++k) {
          const int u = warp * 192 + k * 32 + lane;
          const int qi = u / 6, c8 = u - qi * 6, i = q0 + qi;
          const bool ok = (i < n) && (fullTile || (j0 + c8 * 8 < n));
          cpAsync16(B + kv48ByteOff(qi, c8),
                    ok ? (bPtr + (size_t)i * (size_t)biasStride + j0 + c8 * 8) : bPtr, ok);
        }
      }
    } else {
      const bool fullC = (j0 + BK <= M);
      const half* kcPtr = meta->kcHead;
      const half* vcPtr = meta->vcHead;
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        const int u = k * NT + tid;
        if (u >= KV_CHUNKS) continue;
        const int jj = u / 6, c8 = u - jj * 6;
        const bool ok = fullC || (j0 + jj < M);
        const size_t off = (size_t)(ok ? (j0 + jj) : 0) * D + c8 * 8;
        const uint32_t ko = kv48ByteOff(jj, c8);
        cpAsync16(K + ko, kcPtr + off, ok);
        cpAsync16(V + ko, vcPtr + off, ok);
      }
      if (!meta->dense[halfId]) {
        const half* bcPtr = meta->biasCHead;
#pragma unroll
        for (int k = 0; k < B_PER; ++k) {
          const int u = warp * 192 + k * 32 + lane;
          const int qi = u / 6, c8 = u - qi * 6, i = q0 + qi;
          const bool ok = (i < n) && (j0 + c8 * 8 < M_pad);
          cpAsync16(B + kv48ByteOff(qi, c8),
                    ok ? (bcPtr + (size_t)i * (size_t)M_pad + j0 + c8 * 8) : bcPtr, ok);
        }
      }
    }
    cpCommit();
  };

  if (totalSteps > 0) issueStep(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][3][4];
  {
    const half* qBase = meta->base;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(qBase + (size_t)i * W4 + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  using OA = std::conditional_t<A16, uint32_t, float>;
  OA o[MT][6][A16 ? 2 : 4] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  uint32_t bad = 0u;
  bool firstTile = true;

  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7), bCAdd = lane >> 4;
  const int kLane7 = lane & 7, kLaneC = lane >> 3, kLaneC2 = (lane >> 3) & 1;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7), vCAdd = lane >> 4;

  for (int step = 0; step < totalSteps; ++step) {
    const int st = step & 1;
    cpWait<0>(); __syncthreads();
    if (step + 1 < totalSteps) issueStep(step + 1, st ^ 1);

    const uint16_t ent = meta->steps[step];
    const bool isCoarse = (ent & 0x8000u) != 0u;
    const int idx = (int)(ent & 0x7FFFu);
    const bool myAct = isCoarse ? (!meta->dense[halfId]) : testBit128(meta->mLo[halfId], meta->mHi[halfId], idx);

    if (warpLive && myAct) {
      const uint32_t K = sb + (uint32_t)(st * (int)STAGE);
      const uint32_t V = K + (uint32_t)KV_BYTES;
      const uint32_t B = V + (uint32_t)KV_BYTES;
      uint32_t sh[MT][6][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int qr = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
        for (int nt = 0; nt < 6; nt += 2) {
          uint32_t r4[4];
          ldsm4(r4, B + kv48ByteOff(qr, nt + bCAdd));
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
          sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
      if (!isCoarse) {
        if (idx == M - 1) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
              const int jg = idx * BK + nt * 8 + tig * 2;
              if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
            }
        }
      } else {
        // Exact Option A zero-overlap coarse mask: mask out OOB (>= M) and any fine block of this half!
        const uint64_t myLo = meta->mLo[halfId], myHi = meta->mHi[halfId];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            const int jg = idx * BK + nt * 8 + tig * 2;
            if (jg >= M || testBit128(myLo, myHi, jg)) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
            }
            if (jg + 1 >= M || testBit128(myLo, myHi, jg + 1)) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
            }
          }
      }

      if constexpr (A16) {
        uint32_t kb4[2][4];
        ldsm4(kb4[0], K + kv48ByteOff(kLane7, kLaneC));
#pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
          const int cur = nt & 1;
          uint32_t kb2[2];
          ldsm2(kb2, K + kv48ByteOff(nt * 8 + kLane7, 4 + kLaneC2));
          if (nt + 1 < 6) ldsm4(kb4[cur ^ 1], K + kv48ByteOff((nt + 1) * 8 + kLane7, kLaneC));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(sh[mt][nt], qa[mt][0], kb4[cur][0], kb4[cur][1]);
            mma16816h(sh[mt][nt], qa[mt][1], kb4[cur][2], kb4[cur][3]);
            mma16816h(sh[mt][nt], qa[mt][2], kb2[0], kb2[1]);
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 6; ++nt) {
          uint32_t kb4[4], kb2[2];
          ldsm4(kb4, K + kv48ByteOff(nt * 8 + kLane7, kLaneC));
          ldsm2(kb2, K + kv48ByteOff(nt * 8 + kLane7, 4 + kLaneC2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(sh[mt][nt], qa[mt][0], kb4[0], kb4[1]);
            mma16816h(sh[mt][nt], qa[mt][1], kb4[2], kb4[3]);
            mma16816h(sh[mt][nt], qa[mt][2], kb2[0], kb2[1]);
          }
        }
      }

      constexpr float SPEC_RISE = A16 ? 4.f : 8.f;
      [[maybe_unused]] constexpr float P_BIAS = A16 ? 8.f : 0.f;
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 6; ++nt) {
          x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
          x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
        }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (!firstTile) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= (t0_[mt] > mx[mt][0] + SPEC_RISE) || (t1_[mt] > mx[mt][1] + SPEC_RISE);
        full = __any_sync(0xFFFFFFFFu, over);
      }
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 2));
          if ((i0 < n && !isfinite(t0) && t0 != -INFINITY) || (i1 < n && !isfinite(t1) && t1 != -INFINITY)) bad = 1u;
          if (firstTile) {
            mx[mt][0] = fmaxf(t0, -65504.f);
            mx[mt][1] = fmaxf(t1, -65504.f);
          } else {
            const float n0 = fmaxf(mx[mt][0], t0), n1 = fmaxf(mx[mt][1], t1);
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            if constexpr (A16) {
              const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
              for (int et = 0; et < 6; ++et) {
                o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
                o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
              }
            } else {
#pragma unroll
              for (int et = 0; et < 6; ++et) {
                o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1;
              }
            }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
          }
        }
      }
      firstTile = false;

      __half2 hi0[MT], hi1[MT];
      [[maybe_unused]] __half2 lo0[MT], lo1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if constexpr (A16) {
          const float m0 = mx[mt][0] + P_BIAS, m1 = mx[mt][1] + P_BIAS;
          const __half h0 = __float2half_rn(fminf(fmaxf(m0, -65504.f), 65504.f));
          const __half h1 = __float2half_rn(fminf(fmaxf(m1, -65504.f), 65504.f));
          hi0[mt] = __half2half2(h0); hi1[mt] = __half2half2(h1);
          lo0[mt] = __float2half2_rn(m0 - __half2float(h0));
          lo1[mt] = __float2half2_rn(m1 - __half2float(h1));
        } else {
          hi0[mt] = __float2half2_rn(mx[mt][0]);
          hi1[mt] = __float2half2_rn(mx[mt][1]);
        }
      }

      if constexpr (A16) {
        uint32_t vb[2][4];
        ldsm4t(vb[0], V + kv48ByteOff(vRowL, vCAdd));
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          uint32_t pa[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]), hi0[mt]), lo0[mt])));
            pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]), hi1[mt]), lo1[mt])));
            pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hi0[mt]), lo0[mt])));
            pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hi1[mt]), lo1[mt])));
            mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
          }
#pragma unroll
          for (int et = 0; et < 6; et += 2) {
            const int cur = (t * 3 + (et >> 1)) & 1;
            if (et + 2 < 6) ldsm4t(vb[cur ^ 1], V + kv48ByteOff(t * 16 + vRowL, et + 2 + vCAdd));
            else if (t + 1 < 3) ldsm4t(vb[cur ^ 1], V + kv48ByteOff((t + 1) * 16 + vRowL, vCAdd));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
              mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
            }
          }
        }
      } else {
        // Low-register single-buffered PV for FP32-accum fallback (0 B stack/spills on CUDA 13.0 & 13.2!)
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          uint32_t pa[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hi0[mt])));
            pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hi1[mt])));
            pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hi0[mt])));
            pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hi1[mt])));
            mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
          }
#pragma unroll
          for (int et = 0; et < 6; et += 2) {
            uint32_t vb0[4];
            ldsm4t(vb0, V + kv48ByteOff(t * 16 + vRowL, et + vCAdd));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma16816(o[mt][et], pa[mt], vb0[0], vb0[1]);
              mma16816(o[mt][et + 1], pa[mt], vb0[2], vb0[3]);
            }
          }
        }
      }

      if constexpr (A16) {
        if (step + 1 < totalSteps) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t om0 = o[mt][0][0] & 0x7FFF7FFFu, om1 = o[mt][0][1] & 0x7FFF7FFFu;
#pragma unroll
            for (int et = 1; et < 6; ++et) {
              om0 = asU32(__hmax2(asH2(om0), asH2(o[mt][et][0] & 0x7FFF7FFFu)));
              om1 = asU32(__hmax2(asH2(om1), asH2(o[mt][et][1] & 0x7FFF7FFFu)));
            }
            const bool hiO0 = ((om0 & 0x7FFFu) > 0x7000u) | ((om0 >> 16) > 0x7000u);
            const bool hiO1 = ((om1 & 0x7FFFu) > 0x7000u) | ((om1 >> 16) > 0x7000u);
            if (__any_sync(0xFFFFFFFFu, hiO0 || hiO1)) {
              uint32_t f0 = hiO0 ? 1u : 0u, f1 = hiO1 ? 1u : 0u;
              f0 |= __shfl_xor_sync(0xFFFFFFFFu, f0, 1); f0 |= __shfl_xor_sync(0xFFFFFFFFu, f0, 2);
              f1 |= __shfl_xor_sync(0xFFFFFFFFu, f1, 1); f1 |= __shfl_xor_sync(0xFFFFFFFFu, f1, 2);
              if (f0) {
                mx[mt][0] += 2.f; lsum0[mt] *= 0.25f;
                const __half2 q = __float2half2_rn(0.25f);
#pragma unroll
                for (int et = 0; et < 6; ++et) o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), q));
              }
              if (f1) {
                mx[mt][1] += 2.f; lsum2[mt] *= 0.25f;
                const __half2 q = __float2half2_rn(0.25f);
#pragma unroll
                for (int et = 0; et < 6; ++et) o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), q));
              }
            }
          }
        }
      }
    }
  }

  __syncthreads();
  if (!warpLive) return;
  const half* gateBase = meta->base;
  uint8_t* Os = smem + (size_t)warp * (16 * 96);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum0[mt]), lu1 = __float_as_uint(lsum2[mt]);
    if (i0 < n) bad |= ((lu0 & 0x7F800000u) == 0x7F800000u) | ((lu0 & 0x7FFFFFFFu) == 0u);
    if (i1 < n) bad |= ((lu1 & 0x7F800000u) == 0x7F800000u) | ((lu1 & 0x7FFFFFFFu) == 0u);
    const float inv0 = (OUT8 ? 2.f : 1.f) / lsum0[mt], inv1 = (OUT8 ? 2.f : 1.f) / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      float o0, o1, o2, o3;
      if constexpr (A16) {
        const uint32_t u0 = o[mt][et][0], u1 = o[mt][et][1];
        if (i0 < n) bad |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u);
        if (i1 < n) bad |= ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
        const float2 f0 = __half22float2(asH2(u0)), f1 = __half22float2(asH2(u1));
        o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
      } else {
        o0 = o[mt][et][0]; o1 = o[mt][et][1]; o2 = o[mt][et][2]; o3 = o[mt][et][3];
        if (i0 < n && (!isfinite(o0) || !isfinite(o1))) bad = 1u;
        if (i1 < n && (!isfinite(o2) || !isfinite(o3))) bad = 1u;
      }
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(gateBase + (size_t)i0 * W4 + 3 * Wd + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(gateBase + (size_t)i1 * W4 + 3 * Wd + e) : half2{};
      const float2 a = __half22float2(ga), b2 = __half22float2(gb);
      const half2 h0 = __floats2half2_rn(o0 * inv0 * sigm(a.x), o1 * inv0 * sigm(a.y));
      const half2 h1 = __floats2half2_rn(o2 * inv1 * sigm(b2.x), o3 * inv1 * sigm(b2.y));
      const uint32_t hu0 = asU32(h0), hu1 = asU32(h1);
      if constexpr (OUT8) {
        if (i0 < n) bad |= ((hu0 & 0x7FFFu) > 0x7C00u) | (((hu0 >> 16) & 0x7FFFu) > 0x7C00u);
        if (i1 < n) bad |= ((hu1 & 0x7FFFu) > 0x7C00u) | (((hu1 >> 16) & 0x7FFFu) > 0x7C00u);
      } else {
        if (i0 < n) bad |= ((hu0 & 0x7C00u) == 0x7C00u) | ((hu0 & 0x7C000000u) == 0x7C000000u);
        if (i1 < n) bad |= ((hu1 & 0x7C00u) == 0x7C00u) | ((hu1 & 0x7C000000u) == 0x7C000000u);
      }
      *reinterpret_cast<half2*>(Os + kv48ByteOff(g, et) + tig * 4) = h0;
      *reinterpret_cast<half2*>(Os + kv48ByteOff(g + 8, et) + tig * 4) = h1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 6; u += 32) {
      const int r = u / 6, c8 = u - r * 6, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      OT* to = out + (rl * (size_t)n + (size_t)i) * Wd + (size_t)h * D + c8 * 8;
      const uint4 y = *reinterpret_cast<const uint4*>(Os + kv48ByteOff(r, c8));
      if constexpr (OUT8) *reinterpret_cast<uint2*>(to) = e4m3Pack8(y);
      else *reinterpret_cast<uint4*>(to) = y;
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)biasHalf; (void)biasStride; (void)biasC; (void)fineMaskLo; (void)fineMaskHi;
  (void)denseTile; (void)headBypass; (void)kc; (void)vc; (void)out; (void)n; (void)M; (void)M_pad;
  (void)nq64; (void)scale; (void)qBias; (void)rowsTotal; (void)pvOvf;
#endif
}

// Pointer slicing helpers matching blockPersistBytes / prepTmpBytes / stepTmpBytes
struct PersistView {
  half* biasC;
  uint64_t* fineMaskLo;
  uint64_t* fineMaskHi;
  uint8_t* denseTile;
  uint8_t* headHasSparse;
};

static inline PersistView slicePersist(uint8_t* base, int n) {
  const size_t mPad = (size_t)numKeyBlocksPad(n);
  const size_t nq64 = (size_t)numQTiles64(n);
  PersistView v{};
  size_t off = 0;
  v.biasC = reinterpret_cast<half*>(base + off); off += align256((size_t)H * (size_t)n * mPad * sizeof(half));
  v.fineMaskLo = reinterpret_cast<uint64_t*>(base + off); off += align256((size_t)H * nq64 * sizeof(uint64_t));
  v.fineMaskHi = reinterpret_cast<uint64_t*>(base + off); off += align256((size_t)H * nq64 * sizeof(uint64_t));
  v.denseTile = base + off; off += align256((size_t)H * nq64 * sizeof(uint8_t));
  v.headHasSparse = base + off;
  return v;
}

bool ready(int cc) {
  if (cc != 120 && cc != 121) return false;
  cudaFuncAttributes a{}, b{}, c{}, d{};
  auto okAttr = [](const cudaFuncAttributes& attr) {
    return attr.binaryVersion >= 120 && attr.ptxVersion >= 120;
  };
  if (cudaFuncGetAttributes(&a, fg2r48OptAK<uint8_t, false>) != cudaSuccess || !okAttr(a) ||
      cudaFuncGetAttributes(&b, fg2r48OptAK<uint8_t, true>) != cudaSuccess || !okAttr(b) ||
      cudaFuncGetAttributes(&c, fg2r48OptAK<half, false>) != cudaSuccess || !okAttr(c) ||
      cudaFuncGetAttributes(&d, fg2r48OptAK<half, true>) != cudaSuccess || !okAttr(d)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fg2r48OptAK<uint8_t, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r48OptAK<uint8_t, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r48OptAK<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r48OptAK<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void prepareBlock(const half* biasHalf, int biasStride, int n, uint8_t* blockPersist, uint8_t* prepTmp,
                  cudaStream_t stream) {
  const int M = numKeyBlocks(n);
  const int M_pad = numKeyBlocksPad(n);
  const int nq64 = numQTiles64(n);
  PersistView pv = slicePersist(blockPersist, n);
  const size_t emBytes = align256((size_t)H * (size_t)n * (size_t)M * sizeof(float));
  float* eRow = reinterpret_cast<float*>(prepTmp);
  float* lse2Tmp = reinterpret_cast<float*>(prepTmp + emBytes);
  uint8_t* rowBad = prepTmp + 2 * emBytes;

  prepRowStatsK<<<dim3((unsigned)n, (unsigned)H), 128, 0, stream>>>(biasHalf, biasStride, n, M, eRow, lse2Tmp, rowBad);
  prepSelectTilesK<<<dim3((unsigned)nq64, (unsigned)H), 64, 0, stream>>>(
      eRow, lse2Tmp, rowBad, n, M, M_pad, nq64, pv.biasC, pv.fineMaskLo, pv.fineMaskHi, pv.denseTile);
  prepHeadSparseK<<<1, 32, 0, stream>>>(pv.fineMaskLo, pv.fineMaskHi, pv.denseTile, M, nq64, pv.headHasSparse);
}

template <class OT>
static void launchImpl(bool useA16, const half* qkvg, const half* biasHalf, int biasStride,
                       const uint8_t* blockPersist, uint8_t* stepTmp, OT* out,
                       int n, float scale, const float* qBias, size_t rows,
                       unsigned* pvOvf, cudaStream_t stream) {
  if (n <= 0 || rows == 0) return;
  const int M = numKeyBlocks(n);
  const int M_pad = numKeyBlocksPad(n);
  const int nq64 = numQTiles64(n);
  PersistView pv = slicePersist(const_cast<uint8_t*>(blockPersist), n);

  size_t off = 0;
  half* kc = reinterpret_cast<half*>(stepTmp + off);
  off += align256(rows * (size_t)H * (size_t)M_pad * (size_t)D * sizeof(half));
  half* vc = reinterpret_cast<half*>(stepTmp + off);
  off += align256(rows * (size_t)H * (size_t)M_pad * (size_t)D * sizeof(half));
  float* partGH = reinterpret_cast<float*>(stepTmp + off);
  off += align256(rows * (size_t)H * (size_t)GRAM_SPLIT_K * 3072u * sizeof(float));
  uint8_t* headBypass = stepTmp + off;

  // 1. Per-step-fresh coalesced (K_c, V_c) pooling (skips static-dense heads, 0 atomics, S=1 == S=5)
  poolOptA48K<<<dim3((unsigned)M_pad, (unsigned)rows), 96, 0, stream>>>(qkvg, pv.headHasSparse, kc, vc, n, M, M_pad);

  // 2. Per-step-fresh deterministic 4-way split-K Tensor Core exact WARP Gram Frobenius ms_exact bypass
  gramMsSplitK<<<dim3((unsigned)H, (unsigned)rows, (unsigned)GRAM_SPLIT_K), 192, 0, stream>>>(
      qkvg, qBias, kc, pv.headHasSparse, n, M_pad, TAU_MS, partGH);
  gramMsReduceK<<<dim3((unsigned)H, (unsigned)rows), 128, 0, stream>>>(
      partGH, pv.headHasSparse, n, TAU_MS, headBypass);

  // 3. Sparse+Coarse fg2r48l2 attention (exact dense fallback for bypassed heads/tiles)
  const size_t Wd = (size_t)H * D;
  const size_t rowStride = (size_t)n * 4 * Wd;
  const size_t outRowStride = (size_t)n * Wd;
  const size_t per = std::max<size_t>(1, (size_t)(65535 / H));
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(r * (size_t)H));
    if (useA16) {
      fg2r48OptAK<OT, true><<<grid, 32 * WARPS, SMEM, stream>>>(
          qkvg + at * rowStride, biasHalf, biasStride,
          pv.biasC, pv.fineMaskLo, pv.fineMaskHi, pv.denseTile,
          headBypass + at * (size_t)H,
          kc + at * (size_t)H * (size_t)M_pad * D,
          vc + at * (size_t)H * (size_t)M_pad * D,
          out + at * outRowStride, n, M, M_pad, nq64, scale, qBias, r, pvOvf);
    } else {
      fg2r48OptAK<OT, false><<<grid, 32 * WARPS, SMEM, stream>>>(
          qkvg + at * rowStride, biasHalf, biasStride,
          pv.biasC, pv.fineMaskLo, pv.fineMaskHi, pv.denseTile,
          headBypass + at * (size_t)H,
          kc + at * (size_t)H * (size_t)M_pad * D,
          vc + at * (size_t)H * (size_t)M_pad * D,
          out + at * outRowStride, n, M, M_pad, nq64, scale, qBias, r, pvOvf);
    }
  }
}

void launchOut8(bool useA16, const half* qkvg, const half* biasHalf, int biasStride,
                const uint8_t* blockPersist, uint8_t* stepTmp, uint8_t* out,
                int n, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<uint8_t>(useA16, qkvg, biasHalf, biasStride, blockPersist, stepTmp, out, n, scale, qBias, rows, pvOvf, stream);
}

void launchHalf(bool useA16, const half* qkvg, const half* biasHalf, int biasStride,
                const uint8_t* blockPersist, uint8_t* stepTmp, half* out,
                int n, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<half>(useA16, qkvg, biasHalf, biasStride, blockPersist, stepTmp, out, n, scale, qBias, rows, pvOvf, stream);
}
}  // namespace opta48_sm12
#endif
