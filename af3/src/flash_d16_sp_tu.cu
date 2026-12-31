// flash_d16_sp_tu.cu - Separate translation unit for N6j: Ampere (sm_80/sm_86/sm_87),
// Ada (sm_89), and GeForce Blackwell (sm_120/sm_121) D=16 Mode-2 MSA & Template
// sparse attention (--approx=2 --spatt).
// Compiles to an empty TU (0 preprocessed bytes) when LF_FLASH_D16_SP == 0.
#define LF_FLASH_D16_SP_TU_ONLY 1
#include "flash_d16_sp.h"

#if LF_FLASH_D16_SP != 0

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <type_traits>

namespace flash_d16_sp {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define LF_FLASH_D16_SP_DEV 1
#define LF_FLASH_D16_SP_MINB 4
#else
#define LF_FLASH_D16_SP_DEV 0
#define LF_FLASH_D16_SP_MINB 1
#endif

namespace {

constexpr float LOG2E_F = 1.4426950408889634f;
constexpr int MAX_DEVS = 32;

#if LF_FLASH_D16_SP_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) {
  __half2 h;
  asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u));
  return h;
}
__device__ __forceinline__ uint32_t asU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmH(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Bank-conflict-free 2-chunk XOR swizzle for D=16 K/V/Os tiles (32 B/row, 0 padding)
__device__ __forceinline__ uint32_t kv16Off(int row, int c8) {
  return (uint32_t)((row << 5) | ((c8 ^ ((row >> 2) & 1)) << 4));
}
// Bank-conflict-free 4-chunk XOR swizzle for BK=32 Bias tiles (64 B/row, 0 padding)
__device__ __forceinline__ uint32_t b32Off(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
// IEEE-754 binary16 non-finite (NaN / +Inf / -Inf) check for a packed half2 word.
__device__ __forceinline__ bool hasNonFiniteH2(uint32_t u) {
  return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
}
#endif

// =========================================================================
// 1) Mode-2 Selector (biasMaxTile64K + spSelectMask64D16K)
//    - Preserves -Inf bias masks; fails closed to dense on NaN / +Inf
//    - Full-row non-finite visibility: checks EVERY (h, q, k) of bias and
//      EVERY (row, h, j, d) of Q, K, V, and qBias across all [0, n)
//    - Single-vector D=16 uint4 half8 loads, optional qBias, 2-sample bimodal Q
// =========================================================================
__global__ void __launch_bounds__(128)
biasMaxTile64K(const half* __restrict__ bias, int n, int stride, float* __restrict__ bMax) {
#if LF_FLASH_D16_SP_DEV
  const int qt = blockIdx.x, kt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qStart = qt * TILE_K, kStart = kt * TILE_K;
  float mx = -INFINITY;
  bool bad = false;
  for (int idx = tid; idx < TILE_K * (TILE_K / 2); idx += 128) {
    const int dq = idx >> 5, dk2 = idx & 31;
    const int q = qStart + dq, k = kStart + 2 * dk2;
    if (q < n) {
      const half* rowPtr = bias + ((size_t)h * (size_t)n + (size_t)q) * (size_t)stride + (size_t)k;
      if (k + 1 < n) {
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(rowPtr));
        if (isnan(f2.x) || (isinf(f2.x) && f2.x > 0.f) ||
            isnan(f2.y) || (isinf(f2.y) && f2.y > 0.f)) {
          bad = true;
        } else {
          mx = fmaxf(mx, fmaxf(f2.x, f2.y));
        }
      } else if (k < n) {
        const float v = __half2float(*rowPtr);
        if (isnan(v) || (isinf(v) && v > 0.f)) {
          bad = true;
        } else {
          mx = fmaxf(mx, v);
        }
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    bad |= __shfl_xor_sync(0xffffffffu, (int)bad, o) != 0;
  }
  __shared__ float sMax[4];
  __shared__ int sBad[4];
  if (lane == 0) {
    sMax[warp] = mx;
    sBad[warp] = bad ? 1 : 0;
  }
  __syncthreads();
  if (tid == 0) {
    float finalMax = sMax[0];
    int anyBad = sBad[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      finalMax = fmaxf(finalMax, sMax[w]);
      anyBad |= sBad[w];
    }
    bMax[((size_t)h * (size_t)MAX_TILES + (size_t)qt) * (size_t)MAX_TILES + (size_t)kt] =
        anyBad ? NAN : finalMax;
  }
#else
  (void)bias; (void)n; (void)stride; (void)bMax;
#endif
}

template <int JSTRIDE_CONST>
__global__ void __launch_bounds__(256, 4)
spSelectMask64D16K(const half* __restrict__ qkvg,
                   const float* __restrict__ qBias,
                   const float* __restrict__ bMax,
                   int n, int rows, int row0, int tiles, int heads,
                   int massPct, int minK, uint32_t spDiag, uint64_t chainFloor,
                   float qScale, int jStrideRt,
                   uint32_t* __restrict__ spBuf) {
#if LF_FLASH_D16_SP_DEV
  const int row = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // D=16: two half8 (uint4) chunks per token across 16 parallel token lanes per warp.
  const int c8 = lane & 1, sub = lane >> 1;
  const int jStride = (JSTRIDE_CONST > 0) ? JSTRIDE_CONST : max(1, jStrideRt);
  const size_t W = (size_t)heads * (size_t)D;
  const size_t tokStride = 4u * W;
  const size_t rowBase = (size_t)row * (size_t)n * tokStride + (size_t)h * (size_t)D + (size_t)(8 * c8);

  __shared__ __align__(16) half sQ0[MAX_TILES][D + 8];
  __shared__ __align__(16) half sQ1[MAX_TILES][D + 8];
  __shared__ __align__(16) half sK[MAX_TILES][D + 8];

  bool badInput = false;
  float qb[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float v = qBias ? qBias[(size_t)h * (size_t)D + (size_t)(8 * c8 + e)] : 0.f;
    if (!isfinite(v)) badInput = true;
    qb[e] = v;
  }

  for (int t = warp; t < tiles; t += 8) {
    const int jStart = t * TILE_K, jEnd = min(n, jStart + TILE_K);
    float sq0[8] = {}, sq1[8] = {}, sk[8] = {};
    int cnt0 = 0, cnt1 = 0, cntK = 0;
    for (int j = jStart + sub; j < jEnd; j += 16) {
      const size_t off = rowBase + (size_t)j * tokStride;
      const uint4 q4 = *reinterpret_cast<const uint4*>(qkvg + off);
      const uint4 k4 = *reinterpret_cast<const uint4*>(qkvg + off + W);
      const uint4 v4 = *reinterpret_cast<const uint4*>(qkvg + off + 2u * W);
      // Full-row non-finite visibility across EVERY token j in [0, n) (including V, before jStride).
      if (hasNonFiniteH2(v4.x) || hasNonFiniteH2(v4.y) ||
          hasNonFiniteH2(v4.z) || hasNonFiniteH2(v4.w)) {
        badInput = true;
      }
      const half2* qh2 = reinterpret_cast<const half2*>(&q4);
      const half2* kh2 = reinterpret_cast<const half2*>(&k4);
      float qv[8], kv[8];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fq = __half22float2(qh2[p]);
        const float2 fk = __half22float2(kh2[p]);
        qv[2 * p] = fq.x; qv[2 * p + 1] = fq.y;
        kv[2 * p] = fk.x; kv[2 * p + 1] = fk.y;
        if (!isfinite(fq.x) || !isfinite(fq.y) || !isfinite(fk.x) || !isfinite(fk.y)) {
          badInput = true;
        }
      }
      if ((j - jStart) % jStride == 0) {
        const bool hiHalf = (j - jStart) >= 32;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sk[e] += kv[e];
          if (hiHalf) sq1[e] += (qv[e] + qb[e]);
          else        sq0[e] += (qv[e] + qb[e]);
        }
        ++cntK;
        if (hiHalf) ++cnt1;
        else        ++cnt0;
      }
    }
#pragma unroll
    for (int offSub = 2; offSub <= 16; offSub <<= 1) {
      cnt0 += __shfl_xor_sync(0xffffffffu, cnt0, offSub);
      cnt1 += __shfl_xor_sync(0xffffffffu, cnt1, offSub);
      cntK += __shfl_xor_sync(0xffffffffu, cntK, offSub);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sq0[e] += __shfl_xor_sync(0xffffffffu, sq0[e], offSub);
        sq1[e] += __shfl_xor_sync(0xffffffffu, sq1[e], offSub);
        sk[e]  += __shfl_xor_sync(0xffffffffu, sk[e],  offSub);
      }
    }
    if (sub == 0) {
      const float inv0 = (cnt0 > 0) ? (1.f / (float)cnt0) : 0.f;
      const float inv1 = (cnt1 > 0) ? (1.f / (float)cnt1) : inv0;
      const float invK = (cntK > 0) ? (1.f / (float)cntK) : 0.f;
      uint4 outQ0, outQ1, outK;
      uint32_t* wQ0 = reinterpret_cast<uint32_t*>(&outQ0);
      uint32_t* wQ1 = reinterpret_cast<uint32_t*>(&outQ1);
      uint32_t* wK  = reinterpret_cast<uint32_t*>(&outK);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float q0x = sq0[2 * p] * (inv0 * qScale), q0y = sq0[2 * p + 1] * (inv0 * qScale);
        const float q1x = (cnt1 > 0 ? sq1[2 * p] : sq0[2 * p]) * (inv1 * qScale);
        const float q1y = (cnt1 > 0 ? sq1[2 * p + 1] : sq0[2 * p + 1]) * (inv1 * qScale);
        const float kx = sk[2 * p] * invK, ky = sk[2 * p + 1] * invK;
        if (!isfinite(q0x) || !isfinite(q0y) || !isfinite(q1x) || !isfinite(q1y) || !isfinite(kx) || !isfinite(ky)) {
          badInput = true;
        }
        const half2 hq0 = __floats2half2_rn(q0x, q0y);
        const half2 hq1 = __floats2half2_rn(q1x, q1y);
        const half2 hk  = __floats2half2_rn(kx, ky);
        wQ0[p] = *reinterpret_cast<const uint32_t*>(&hq0);
        wQ1[p] = *reinterpret_cast<const uint32_t*>(&hq1);
        wK[p]  = *reinterpret_cast<const uint32_t*>(&hk);
      }
      *reinterpret_cast<uint4*>(&sQ0[t][8 * c8]) = outQ0;
      *reinterpret_cast<uint4*>(&sQ1[t][8 * c8]) = outQ1;
      *reinterpret_cast<uint4*>(&sK[t][8 * c8])  = outK;
    }
  }

  const bool denseRow = (__syncthreads_or(badInput ? 1 : 0) != 0) || (massPct >= 100);
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + HEADER_U32);
  const size_t maskBase = ((size_t)row * (size_t)heads + (size_t)h) * (size_t)MAX_TILES;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int minReq = min(max(minK, 3), tiles);
  const float massFloor = 0.01f * (float)massPct;
  const bool forceLast = (n & (TILE_K - 1)) != 0;

  auto scoreTile2 = [&](int qt, int kt, float& sc0, float& sc1) __attribute__((always_inline)) -> bool {
    if (kt >= tiles) {
      sc0 = -INFINITY;
      sc1 = -INFINITY;
      return false;
    }
    const float bm = bMax[((size_t)h * (size_t)MAX_TILES + (size_t)qt) * (size_t)MAX_TILES + (size_t)kt];
    if (isnan(bm) || (isinf(bm) && bm > 0.f)) return true;
    if (isinf(bm) && bm < 0.f) {
      sc0 = -INFINITY;
      sc1 = -INFINITY;
      return false;
    }
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const uint4 vq0 = *reinterpret_cast<const uint4*>(&sQ0[qt][8 * c]);
      const uint4 vq1 = *reinterpret_cast<const uint4*>(&sQ1[qt][8 * c]);
      const uint4 vk  = *reinterpret_cast<const uint4*>(&sK[kt][8 * c]);
      const half2* hq0 = reinterpret_cast<const half2*>(&vq0);
      const half2* hq1 = reinterpret_cast<const half2*>(&vq1);
      const half2* hk  = reinterpret_cast<const half2*>(&vk);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fq0 = __half22float2(hq0[p]);
        const float2 fq1 = __half22float2(hq1[p]);
        const float2 fk  = __half22float2(hk[p]);
        d0 = fmaf(fq0.x, fk.x, d0);
        d0 = fmaf(fq0.y, fk.y, d0);
        d1 = fmaf(fq1.x, fk.x, d1);
        d1 = fmaf(fq1.y, fk.y, d1);
      }
    }
    if (!isfinite(d0) || !isfinite(d1)) return true;
    sc0 = d0 + bm;
    sc1 = d1 + bm;
    if (isnan(sc0) || (isinf(sc0) && sc0 > 0.f) || isnan(sc1) || (isinf(sc1) && sc1 > 0.f)) return true;
    return false;
  };

  auto wmax32 = [](float v) __attribute__((always_inline)) -> float {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
  };
  auto wsum32 = [](float v) __attribute__((always_inline)) -> float {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
  };

  for (int qt = warp; qt < tiles; qt += 8) {
    uint64_t m = 0ull;
    if (denseRow || minReq >= tiles) {
      m = fullM;
    } else {
      float sc0_lo = -INFINITY, sc1_lo = -INFINITY, sc0_hi = -INFINITY, sc1_hi = -INFINITY;
      const bool badLo = scoreTile2(qt, lane, sc0_lo, sc1_lo);
      const bool badHi = scoreTile2(qt, lane + 32, sc0_hi, sc1_hi);
      if (__any_sync(0xffffffffu, badLo || badHi)) {
        m = fullM;
      } else {
        const float rmax0 = wmax32(fmaxf(sc0_lo, sc0_hi));
        const float rmax1 = wmax32(fmaxf(sc1_lo, sc1_hi));
        if (!isfinite(rmax0) || !isfinite(rmax1)) {
          m = fullM;
        } else {
          const float w0_lo = (lane < tiles && isfinite(sc0_lo)) ? exp2f(sc0_lo - rmax0) : 0.f;
          const float w0_hi = (lane + 32 < tiles && isfinite(sc0_hi)) ? exp2f(sc0_hi - rmax0) : 0.f;
          const float w1_lo = (lane < tiles && isfinite(sc1_lo)) ? exp2f(sc1_lo - rmax1) : 0.f;
          const float w1_hi = (lane + 32 < tiles && isfinite(sc1_hi)) ? exp2f(sc1_hi - rmax1) : 0.f;
          const float z0 = wsum32(w0_lo + w0_hi);
          const float z1 = wsum32(w1_lo + w1_hi);
          if (!(z0 > 0.f) || !isfinite(z0) || !(z1 > 0.f) || !isfinite(z1)) {
            m = fullM;
          } else {
            const float pLo = (lane < tiles) ? 0.5f * (w0_lo / z0 + w1_lo / z1) : 0.f;
            const float pHi = (lane + 32 < tiles) ? 0.5f * (w0_hi / z0 + w1_hi / z1) : 0.f;

            m = chainFloor;
            if (spDiag & 1u) {
              m |= (1ull << qt);
              if (spDiag & 4u) {
                if (qt > 0) m |= (1ull << (qt - 1));
                if (qt + 1 < tiles) m |= (1ull << (qt + 1));
              }
            }
            if (spDiag & 2u) {
              const int rt = (row0 + row) >> 6;
              if (rt < tiles) {
                m |= (1ull << rt);
                if (spDiag & 8u) {
                  if (rt > 0) m |= (1ull << (rt - 1));
                  if (rt + 1 < tiles) m |= (1ull << (rt + 1));
                }
              }
            }
            if (forceLast) m |= (1ull << (tiles - 1));
            m &= fullM;

            float kept = wsum32(
                ((lane < tiles && (((m >> lane) & 1ull) != 0ull)) ? pLo : 0.f) +
                ((lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) != 0ull)) ? pHi : 0.f));

            while ((kept < massFloor || __popcll(m) < minReq) && m != fullM) {
              const bool av0 = (lane < tiles) && (((m >> lane) & 1ull) == 0ull);
              const bool av1 = (lane + 32 < tiles) && (((m >> (lane + 32)) & 1ull) == 0ull);
              float bestV = -1.f;
              int bestI = 64;
              if (av0 && av1) {
                if (pLo >= pHi) { bestV = pLo; bestI = lane; }
                else            { bestV = pHi; bestI = lane + 32; }
              } else if (av0) {
                bestV = pLo; bestI = lane;
              } else if (av1) {
                bestV = pHi; bestI = lane + 32;
              }
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
                if (ov > bestV || (ov == bestV && oi < bestI)) {
                  bestV = ov;
                  bestI = oi;
                }
              }
              if (bestI >= 64) break;
              m |= (1ull << bestI);
              kept += fmaxf(bestV, 0.f);
            }
            while (__popcll(m) < minReq && m != fullM) {
              const int b = __ffsll((long long)(~m)) - 1;
              m |= (1ull << b);
            }
          }
        }
      }
    }
    if (lane == 0) {
      itemMask[maskBase + (size_t)qt] = m;
    }
  }

  if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
    spBuf[0] = SP_MAGIC;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = (uint32_t)row0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < (int)HEADER_U32; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)qBias; (void)bMax; (void)n; (void)rows; (void)row0;
  (void)tiles; (void)heads; (void)massPct; (void)minK; (void)spDiag; (void)chainFloor;
  (void)qScale; (void)jStrideRt; (void)spBuf;
#endif
}

// =========================================================================
// 2) Sparse D=16 Consumer Kernel: flashGridD16SpK<OT>
//    - BQ=64, BK=32, RR=2, WARPS=2, MT=2 (128 threads, 16 KB SMEM -> 4+ CTAs/SM)
//    - Exact FP32 PV accumulation, zero-pad XOR-swizzled K/V/Bias/Os
//    - Unions spMasks across {rg0, min(rg0+1, rgCount-1)} per BQ=64 CTA
//    - Expands each 64-token tile into 2x BK=32 sub-tiles, skipping sub-tile 1 when j0 + 32 >= n
// =========================================================================
template <class OT>
__global__ void __launch_bounds__(WARPS * RR * 32, LF_FLASH_D16_SP_MINB)
flashGridD16SpK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, const uint64_t* __restrict__ spMasks) {
#if LF_FLASH_D16_SP_DEV
  constexpr int BK = SUB_BK;                          // 32
  constexpr int NTR = WARPS * 32;                     // 64 threads per row group
  constexpr int NT = WARPS * RR * 32;                 // 128 threads per CTA
  constexpr size_t STAGE = STAGE_BYTES;               // 8,192 B -> 2 stages = 16 KB
  constexpr int B_PER = (BQ * 4) / NT;                // 2
  static_assert(SMEM_BYTES == 16384, "2-stage SMEM is exact 16 KB");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "Q and Gate fit in idle stage");
  static_assert((size_t)WARPS * RR * 16 * D * 2 <= STAGE, "Epilogue output staging fits in idle stage");
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * perHead + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  const int rg0 = (int)((b % perHead) * RR);
  size_t rl = (size_t)rg0 + (size_t)rg;
  const bool live = (rl < rowsTotal);
  if (!live) rl = rowsTotal - 1;

  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  // KV_CHUNKS = 32 * (16 / 8) = 64 == NTR -> KV_PER = 1 chunk per thread in row group rg
  const int kvJ = tr >> 1, kvC8 = tr & 1;
  const uint32_t kvSm = (uint32_t)(rg * 2 * KV_BYTES) + kv16Off(kvJ, kvC8);
  const size_t kvBase = (size_t)kvJ * posStride + Wd + kvC8 * 8;

  const uint32_t bStOff = (uint32_t)(2 * RR * KV_BYTES);
  const uint32_t bSm0 = bStOff + b32Off(tid >> 2, tid & 3);
  const size_t bBase0 = (size_t)(q0 + (tid >> 2)) * biasStride + (tid & 3) * 8;
  const size_t bSliceStep = (size_t)32 * biasStride;
  uint32_t bRowMask = 0u;
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    if (q0 + (tid >> 2) + k * 32 < n) bRowMask |= (1u << k);
  }

  auto issueFastAt = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const half* src = base + kvBase + (size_t)j0 * posStride;
    cp16u(stBase + kvSm, src, true);
    cp16u(stBase + kvSm + (uint32_t)KV_BYTES, src + Wd, true);
    const size_t bAt = bBase0 + (size_t)j0;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((bRowMask >> k) & 1u) != 0u;
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bAt + (size_t)k * bSliceStep : 0), ok);
    }
    cpCommit();
  };

  auto issueLastAt = [&](int j0, int st) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const bool kvOk = (j0 + kvJ < n);
    const half* src = base + (kvOk ? kvBase + (size_t)j0 * posStride : 0);
    cp16u(stBase + kvSm, src, kvOk);
    cp16u(stBase + kvSm + (uint32_t)KV_BYTES, src + Wd, kvOk);
    const int bc = (tid & 3) * 8;
    const size_t bAt = bBase0 + (size_t)j0;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (((bRowMask >> k) & 1u) != 0u) && (j0 + bc < n);
      cp16u(stBase + bSm0 + (uint32_t)(k * 2048), biasHead + (ok ? bAt + (size_t)k * bSliceStep : 0), ok);
    }
    cpCommit();
  };

  auto issueGate = [&](int st) {
    const uint32_t gBase = sb + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int u = k * NTR + tr, qr = u >> 1, c8 = u & 1, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * D + c8 * 8) * 2),
            (i < n) ? (base + (size_t)i * posStride + 3 * Wd + c8 * 8) : base, i < n);
    }
    cpCommit();
  };

  const int nk32 = (n + BK - 1) / BK;
  const int nk64 = (n + TILE_K - 1) / TILE_K;
  uint64_t remMask = unionQt64Mask(spMasks, (int)rowsTotal, heads, nk64, rg0, h, (int)qt);
  int curSubTile = (__ffsll((long long)remMask) - 1) * 2;
  remMask &= (remMask - 1ull);
  {
    const int initJ0 = curSubTile * BK;
    if (initJ0 + BK <= n) { issueFastAt(initJ0, 0); }
    else { issueLastAt(initJ0, 0); }
  }

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][1][4];
  if (!qBias) {
    uint8_t* Qs = smem + STAGE + (size_t)(rg * BQ * D * 2);
    const uint32_t qsBase = sb + (uint32_t)STAGE + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int u = k * NTR + tr, qr = u >> 1, c8 = u & 1, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + kv16Off(qr, c8)) =
          (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + c8 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E_F);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
      ldsm4u(qa[mt][0], qsBase + kv16Off(qr, lane >> 4));
#pragma unroll
      for (int e = 0; e < 4; ++e) qa[mt][0][e] = asU32(__hmul2(asH2(qa[mt][0][e]), hsc));
    }
  } else {
    const float qs = scale * LOG2E_F;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * qs, f.y * qs);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
      const int e = tig * 2;
      qa[mt][0][0] = q2(i0, e);     qa[mt][0][1] = q2(i0 + 8, e);
      qa[mt][0][2] = q2(i0, e + 8); qa[mt][0][3] = q2(i0 + 8, e + 8);
    }
  }

  float o[MT][2][4] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
  const __half2 hNegMax = asH2(0xFBFFFBFFu);  // -65504.f running-max floor
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = hNegMax;
  const uint32_t bOff0 = b32Off(warp * 16 * MT + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);
  const uint32_t kOff0 = kv16Off((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1);
  const uint32_t vOff0 = kv16Off(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = sb + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * KV_BYTES);
    const uint32_t V = K + (uint32_t)KV_BYTES;
    const uint32_t B = stBase + bStOff;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + ((bOff0 ^ (uint32_t)(nt << 4)) + (uint32_t)(mt * 1024)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + kOff0);
    ldsm4u(kb[1], K + kOff0 + 512u);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][0], qa[mt][0], kb[0][0], kb[0][1]);
      mma16816h(sh[mt][1], qa[mt][0], kb[0][2], kb[0][3]);
      mma16816h(sh[mt][2], qa[mt][0], kb[1][0], kb[1][1]);
      mma16816h(sh[mt][3], qa[mt][0], kb[1][2], kb[1][3]);
    }
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + vOff0);
    ldsm4tu(vb[1], V + vOff0 + 512u);
    uint32_t bm[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][0]), asH2(sh[mt][1][0])),
                               __hmax2_nan(asH2(sh[mt][2][0]), asH2(sh[mt][3][0])));
      __half2 x1 = __hmax2_nan(__hmax2_nan(asH2(sh[mt][0][1]), asH2(sh[mt][1][1])),
                               __hmax2_nan(asH2(sh[mt][2][1]), asH2(sh[mt][3][1])));
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t m = bm[mt];
      m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
      m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
      const __half2 nmRaw = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
      const __half2 nm = __hmax2_nan(nmRaw, hNegMax);
      if (!isFirst) {
        const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
        const float2 cf = __half22float2(asH2(sc2));
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          o[mt][et][0] *= cf.x; o[mt][et][1] *= cf.x;
          o[mt][et][2] *= cf.y; o[mt][et][3] *= cf.y;
        }
        lsum0[mt] *= cf.x;
        lsum2[mt] *= cf.y;
      }
      mxh[mt] = nm;
    }
    uint32_t lsh[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t pa[4];
        const uint32_t nmu = asU32(mxh[mt]);
        const __half2 hm0 = asH2(__byte_perm(nmu, nmu, 0x1010u));
        const __half2 hm1 = asH2(__byte_perm(nmu, nmu, 0x3232u));
        pa[0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]),     hm0)));
        pa[1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]),     hm1)));
        pa[2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm0)));
        pa[3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm1)));
        mma16816f(o[mt][0], pa, vb[t][0], vb[t][1]);
        mma16816f(o[mt][1], pa, vb[t][2], vb[t][3]);
        lsh[mt][0] = asU32(__hadd2(asH2(lsh[mt][0]), __hadd2(asH2(pa[0]), asH2(pa[2]))));
        lsh[mt][1] = asU32(__hadd2(asH2(lsh[mt][1]), __hadd2(asH2(pa[1]), asH2(pa[3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(lsh[mt][0]));
      const float2 f1 = __half22float2(asH2(lsh[mt][1]));
      lsum0[mt] += f0.x + f0.y;
      lsum2[mt] += f1.x + f1.y;
    }
  };

  int totalSteps = 1;
  for (int step = 0; ; ++step) {
    const int st = step & 1;
    const int j0 = curSubTile * BK;
    int nextSubTile = -1;
    bool hasNext = false;
    if ((curSubTile & 1) == 0 && curSubTile + 1 < nk32) {
      nextSubTile = curSubTile + 1;
      hasNext = true;
    } else if (remMask != 0ull) {
      const int nextT64 = __ffsll((long long)remMask) - 1;
      remMask &= (remMask - 1ull);
      nextSubTile = nextT64 * 2;
      hasNext = true;
    }
    cpWait<0>();
    __syncthreads();
    if (hasNext) {
      const int nextJ0 = nextSubTile * BK;
      if (nextJ0 + BK <= n) { issueFastAt(nextJ0, st ^ 1); }
      else { issueLastAt(nextJ0, st ^ 1); }
    } else {
      issueGate(st ^ 1);
    }
    curSubTile = nextSubTile;
    if (warpLive) { computeTile(st, step == 0, j0 + BK > n, j0); }
    if (!hasNext) {
      totalSteps = step + 1;
      break;
    }
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(totalSteps & 1) * STAGE) + (size_t)(rg * BQ * D);
  uint8_t* Os = smem + (size_t)((totalSteps - 1) & 1) * STAGE + (size_t)(rg * WARPS + warp) * (16 * 32);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
    else { return __floats2bfloat162_rn(x, y); }
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 2; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      *reinterpret_cast<OT2*>(Os + kv16Off(g, et) + tig * 4) =
          cv(o[mt][et][0] * inv0 * sigmH(a.x), o[mt][et][1] * inv0 * sigmH(a.y));
      *reinterpret_cast<OT2*>(Os + kv16Off(g + 8, et) + tig * 4) =
          cv(o[mt][et][2] * inv1 * sigmH(b2.x), o[mt][et][3] * inv1 * sigmH(b2.y));
    }
    __syncwarp();
    {
      const int r = lane >> 1, c8 = lane & 1, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c8 * 8) =
            *reinterpret_cast<const uint4*>(Os + kv16Off(r, c8));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
  (void)spMasks;
#endif
}

static std::atomic<int> s_ready[MAX_DEVS] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};
static std::mutex s_attrMu;

static void clearProbeError(cudaError_t e) {
  if (e == cudaErrorInvalidDeviceFunction || e == cudaErrorInvalidValue || e == cudaErrorNotSupported) {
    (void)cudaGetLastError();
  }
}

template <class Fn>
static bool checkSelectorKernel(Fn fn) {
  cudaFuncAttributes a{};
  const cudaError_t e = cudaFuncGetAttributes(&a, fn);
  if (e != cudaSuccess) {
    clearProbeError(e);
    return false;
  }
  return a.numRegs > 4 && a.ptxVersion >= 80;
}

template <class Fn>
static bool checkConsumerKernel(Fn fn, int maxOpt) {
  cudaFuncAttributes a{};
  cudaError_t e = cudaFuncGetAttributes(&a, fn);
  if (e != cudaSuccess) {
    clearProbeError(e);
    return false;
  }
  if (a.numRegs <= 4 || a.ptxVersion < 80) return false;
  if (a.sharedSizeBytes + SMEM_BYTES > (size_t)maxOpt) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(s_attrMu);
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    if (e != cudaSuccess) {
      clearProbeError(e);
      return false;
    }
  }
  int active = 0;
  e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, WARPS * RR * 32, SMEM_BYTES);
  if (e != cudaSuccess) {
    clearProbeError(e);
    return false;
  }
  return active >= 1;
}

static int probeArch(int dev) {
  int maj = 0, min = 0, perSm = 0, maxOpt = 0;
  cudaError_t e = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  if (e != cudaSuccess) { clearProbeError(e); return 0; }
  e = cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
  if (e != cudaSuccess) { clearProbeError(e); return 0; }
  e = cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  if (e != cudaSuccess) { clearProbeError(e); return 0; }
  e = cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (e != cudaSuccess) { clearProbeError(e); return 0; }
  const int cc = maj * 10 + min;
  if (!archSupported(cc) || perSm < (int)SMEM_BYTES || maxOpt < (int)SMEM_BYTES) return 0;
  const bool ok = checkSelectorKernel(biasMaxTile64K) &&
                  checkSelectorKernel(spSelectMask64D16K<1>) &&
                  checkSelectorKernel(spSelectMask64D16K<2>) &&
                  checkSelectorKernel(spSelectMask64D16K<4>) &&
                  checkSelectorKernel(spSelectMask64D16K<0>) &&
                  checkConsumerKernel(flashGridD16SpK<half>, maxOpt) &&
                  checkConsumerKernel(flashGridD16SpK<__nv_bfloat16>, maxOpt);
  return ok ? 1 : 0;
}

template <class OT>
cudaError_t launchSpImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                         int n, int heads, float scale, const float* qBias, size_t rows,
                         size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                         int sw, const uint64_t* spMasks, cudaStream_t stream) {
  if (n <= 0 || heads <= 0 || heads > MAX_HEADS || rows == 0 || !qkvg || !bias || !out || !spMasks) {
    return cudaErrorInvalidValue;
  }
  const size_t per = (65535u / (unsigned)heads) * (size_t)RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * (size_t)heads));
    const uint64_t* mPtr = spMasks + at * (size_t)heads * (size_t)MAX_TILES;
    flashGridD16SpK<OT><<<grid, WARPS * RR * 32, SMEM_BYTES, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
        n, heads, scale, qBias, r, rowStride, posStride, outRowStride, outPosStride, sw, mPtr);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

}  // namespace

bool ready(bool capturing) {
  // Never swallow or permanently cache a pre-existing unrelated CUDA error.
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    return false;
  }
  const int cur = s_ready[dev].load(std::memory_order_acquire);
  if (cur >= 0) return cur != 0;
  if (capturing) return false;
  const int res = probeArch(dev);
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  s_ready[dev].store(res, std::memory_order_release);
  return res != 0;
}

void warm() { (void)ready(false); }

cudaError_t launchBiasMax(const half* bias, int stride, int n, int heads, float* bMax, cudaStream_t stream) {
  const int tiles = tilesFor(n);
  if (tiles < 4 || tiles > MAX_TILES || heads < 1 || heads > MAX_HEADS || !bias || !bMax) {
    return cudaErrorInvalidValue;
  }
  biasMaxTile64K<<<dim3((unsigned)tiles, (unsigned)tiles, (unsigned)heads), 128, 0, stream>>>(
      bias, n, stride, bMax);
  return cudaGetLastError();
}

cudaError_t launchSelectMasks(const half* qkvg, const float* bMax, int n, int heads, int rows,
                              int row0, float scale, const float* qBias, uint64_t chainFloor,
                              int massPct, int minK, uint32_t spDiag, int jStride,
                              uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = tilesFor(n);
  if (tiles < 4 || tiles > MAX_TILES || heads < 1 || heads > MAX_HEADS || rows < 1 ||
      rows > MAX_SLICE_ROWS || !qkvg || !bMax || !spBuf) {
    return cudaErrorInvalidValue;
  }
  const float qScale = scale * LOG2E_F;
  const dim3 grid((unsigned)rows, (unsigned)heads);
  if (jStride == 1) {
    spSelectMask64D16K<1><<<grid, 256, 0, stream>>>(
        qkvg, qBias, bMax, n, rows, row0, tiles, heads, massPct, minK, spDiag, chainFloor, qScale, 1, spBuf);
  } else if (jStride == 2) {
    spSelectMask64D16K<2><<<grid, 256, 0, stream>>>(
        qkvg, qBias, bMax, n, rows, row0, tiles, heads, massPct, minK, spDiag, chainFloor, qScale, 2, spBuf);
  } else if (jStride == 4) {
    spSelectMask64D16K<4><<<grid, 256, 0, stream>>>(
        qkvg, qBias, bMax, n, rows, row0, tiles, heads, massPct, minK, spDiag, chainFloor, qScale, 4, spBuf);
  } else {
    spSelectMask64D16K<0><<<grid, 256, 0, stream>>>(
        qkvg, qBias, bMax, n, rows, row0, tiles, heads, massPct, minK, spDiag, chainFloor, qScale, jStride, spBuf);
  }
  return cudaGetLastError();
}

cudaError_t launchSelector(const half* qkvg, const half* bias, int stride, int n, int heads, int rows,
                           int row0, float scale, const float* qBias, uint64_t chainFloor,
                           int massPct, int minK, uint32_t spDiag, int jStride,
                           float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const cudaError_t err = launchBiasMax(bias, stride, n, heads, bMax, stream);
  if (err != cudaSuccess) return err;
  return launchSelectMasks(qkvg, bMax, n, heads, rows, row0, scale, qBias, chainFloor,
                           massPct, minK, spDiag, jStride, spBuf, stream);
}

cudaError_t launchHalfSp(const half* qkvg, const half* bias, int biasStride, half* out,
                         int n, int heads, float scale, const float* qBias, size_t rows,
                         size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                         int sw, const uint64_t* spMasks, cudaStream_t stream) {
  return launchSpImpl<half>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, spMasks, stream);
}

cudaError_t launchBf16Sp(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                         int n, int heads, float scale, const float* qBias, size_t rows,
                         size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                         int sw, const uint64_t* spMasks, cudaStream_t stream) {
  return launchSpImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                                     rowStride, posStride, outRowStride, outPosStride, sw, spMasks, stream);
}

}  // namespace flash_d16_sp

#endif  // LF_FLASH_D16_SP != 0
