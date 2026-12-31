// sparsegrid80_long_tu.cu - Standalone TU for Ampere sm_80 BK=16 Sparse Grid Attention (N = 4097..8192).
//
// Gated strictly behind LF_SPARSE_GRID80_LONG (default 0 -> completely empty TU, 0-byte diff).
// Device bodies guarded strictly by __CUDA_ARCH__ == 800 (SG80_LONG_DEV) so multi-arch builds
// including sm_75, sm_86, sm_89, sm_90a, sm_100a, sm_120a compile cleanly with zero warnings.
//
// Extends sparsegrid80's zero-PairBias_sel pure-16-bit Tensor Core WIDE path from N <= 4096 (BK=8)
// to N = 4097..8192 using BK=16 (MAX_NK_BLK = 512, 512 * 16 = 8192):
//   - Keeps the exact 512-entry SMEM budget (s_lse_t[512], s_ord[4][512], s_scores[512])
//   - Keeps the exact 40 KB 2-stage attention SMEM + 0 B static SMEM (LF_SPARSE_GRID80_SBLK_REG=1)
//     -> 4 CTAs/SM = 16 warps/SM on 164 KiB A100 (sm_80), ZERO SMEM growth, ZERO occupancy loss
//   - Leaves N <= 4096 and non-sm_80 / non-spatt paths 100% untouched
//   - Zero std::getenv calls when LF_SPARSE_GRID80_LONG_ENV == 0
#include "sparsegrid80.h"

#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_LONG

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#if LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_ADAPTIVE && LF_SPARSE_GRID80_ADAPT_HIST
#include <cstdio>
#include <cstdlib>
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
#define SG80_LONG_DEV 1
#else
#define SG80_LONG_DEV 0
#endif

namespace sparsegrid80 {

#if LF_SPARSE_GRID80_WIDE_SM80
namespace {

constexpr float LONG_INV_LOG2E = 0.6931471805599453f;
constexpr float LONG_C_ENV     = 0.45f;
constexpr float LONG_W_LSE     = 1.0f;
constexpr float LONG_W_PM      = 3.0f;
constexpr float LONG_W_BM      = 0.35f;
constexpr float LONG_INV_T_PM  = 1.0f / 1.25f;
constexpr int   LONG_HYB_EXP   = LF_SPARSE_GRID80_WIDE_HYB_EXP;

inline bool wideLongImage(const cudaFuncAttributes& a) {
  const int ver = a.binaryVersion > 0 ? a.binaryVersion : a.ptxVersion;
  return a.ptxVersion == 80 && ver == 80 && a.numRegs > 4;
}

#if SG80_LONG_DEV
__device__ __forceinline__ size_t long_k_mean_offset(int gh, int NK_BLK, int kb, int d) {
  return (((size_t)gh * 8 + (d >> 2)) * NK_BLK + kb) * 4 + (d & 3);
}

__device__ __forceinline__ __half2 sgLongAsH2(uint32_t u) {
  __half2 h;
  std::memcpy(&h, &u, sizeof(h));
  return h;
}

__device__ __forceinline__ uint32_t sgLongAsU32(__half2 h) {
  uint32_t u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ int sgLongKvSwizzle(int r, int c) {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

__device__ __forceinline__ void sgLongCp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void sgLongStZero16(uint32_t dst) {
  asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(dst) : "memory");
}

__device__ __forceinline__ void sgLongCp16z(uint32_t dst, const void* src, bool ok) {
  if (ok) {
    sgLongCp16(dst, src);
  } else {
    sgLongStZero16(dst);
  }
}

__device__ __forceinline__ void sgLongCpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void sgLongCpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void sgLongLdsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void sgLongLdsm4t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void sgLongMma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sgLongMmaPairAccLsum(
    uint32_t* o2, uint32_t* o3, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t vb0, uint32_t vb1, uint32_t vb2, uint32_t vb3) {
  asm volatile(
    "{\n\t"
    ".reg .b32 t0, t1;\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%6,%7,%8,%9}, {%10,%11}, {%0,%1};\n\t"
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%2,%3}, {%6,%7,%8,%9}, {%12,%13}, {%2,%3};\n\t"
    "add.f16x2 t0, %6, %8;\n\t"
    "add.f16x2 t1, %7, %9;\n\t"
    "add.f16x2 %4, %4, t0;\n\t"
    "add.f16x2 %5, %5, t1;\n\t"
    "}"
    : "+r"(o2[0]), "+r"(o2[1]), "+r"(o3[0]), "+r"(o3[1]),
      "+r"(ls0), "+r"(ls1)
    : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]),
      "r"(vb0), "r"(vb1), "r"(vb2), "r"(vb3));
}

__device__ __forceinline__ uint32_t sgLongEx2h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}

// NaN-preserving FP16 exp2(d - 8) on HFMA2 pipe (--approx ONLY, matching sparseFlash80K).
__device__ __forceinline__ uint32_t sgLongEx2FmaM8(uint32_t d) {
  const __half2 u = __hmax2_nan(sgLongAsH2(d), sgLongAsH2(0xCB80CB80u));
  const __half2 magic = sgLongAsH2(0x640F640Fu);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(sgLongAsH2(0x13B013B0u), f, sgLongAsH2(0x198C198Cu));
  p = __hfma2(p, f, sgLongAsH2(0x1C001C00u));
  const uint32_t exp2n = (sgLongAsU32(t) & 0x001F001Fu) << 10;
  return sgLongAsU32(__hmul2(p, sgLongAsH2(exp2n)));
}

__device__ __forceinline__ float sgLongSigmH(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  return __frcp_rn(1.0f + e);
}
#endif  // SG80_LONG_DEV

// ---------------------------------------------------------------------------
// Long Kernel 1: Register-Only 4-Lane/Token Vectorized Q/K Pooler for QB=32, BK=16
//   - 1 CTA (128 threads = 4 warps) per (g, h, qb): covers 32 tokens = 2 BK=16 K-blocks.
//   - Warps (0, 1) merge into K-block kb = qb*2 + 0; warps (2, 3) merge into kb = qb*2 + 1.
//   - All 4 warps merge into Q-block qb. Total SMEM: 1,088 B (0 spills, unconditional shuffles).
//   - Writes transposed K_blk [G, H, 8, NK_BLK, 4] for coalesced float4 loads in top-K.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
wide_pool_qk_long_k(
    const half* __restrict__ qkvg,   // [B, N, 4 * heads, 32]
    float* __restrict__ q_mean_out,  // [G, H, NQ_BLK, 32]
    float* __restrict__ q_rad_out,   // [G, H, NQ_BLK]
    float* __restrict__ k_mean_out,  // [G, H, 8, NK_BLK, 4] (transposed)
    float* __restrict__ k_rad_out,   // [G, H, NK_BLK]
    int B, int N, int heads, int NQ_BLK, int NK_BLK) {
#if SG80_LONG_DEV
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int tLane = lane >> 2;  // 0..7 (token within warp's 8-token half)
  const int g4 = lane & 3;      // 0..3 (8-channel group)
  const int c0 = g4 * 8;
  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * LONG_RB;
  const int b1 = min(B, b0 + LONG_RB);
  const int nRows = (b1 - b0 + 1) >> 1;  // rows b0, b0+2, b0+4, b0+6
  const int tokBase = qb * LONG_QB + warp * 8;
  const int nTok = (tokBase < N) ? min(8, N - tokBase) : 0;
  const int nSamples = nRows * nTok;

  const size_t Wd = (size_t)heads * LONG_D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  __shared__ float sQsum[4][32];
  __shared__ float sKsum[4][32];
  __shared__ float sKwsum[4];
  __shared__ float sQrad[4];
  __shared__ float sKrad[4];
  __shared__ int sCnt[4];

  uint4 qReg[4], kReg[4];
  const bool tOk = (tLane < nTok);
  const int kPhys = tOk ? (tokBase + tLane) : 0;

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const bool ok = (r < nRows) && tOk;
    if (ok) {
      const int b = b0 + r * 2;
      const half* p = qkvg + (size_t)b * rowStride + (size_t)kPhys * posStride + (size_t)h * LONG_D_HEAD + c0;
      qReg[r] = __ldg(reinterpret_cast<const uint4*>(p));
      kReg[r] = __ldg(reinterpret_cast<const uint4*>(p + Wd));
    } else {
      qReg[r] = make_uint4(0u, 0u, 0u, 0u);
      kReg[r] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  float qAcc[8] = {}, kAcc[8] = {}, kWsum = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const bool ok = (r < nRows) && tOk;
    float kf[8];
    float n2 = 0.0f;
    if (ok) {
      const half2* qh = reinterpret_cast<const half2*>(&qReg[r]);
      const half2* kh = reinterpret_cast<const half2*>(&kReg[r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fq = __half22float2(qh[j]);
        const float2 fk = __half22float2(kh[j]);
        qAcc[2 * j] += fq.x;
        qAcc[2 * j + 1] += fq.y;
        kf[2 * j] = fk.x;
        kf[2 * j + 1] = fk.y;
        n2 += fk.x * fk.x + fk.y * fk.y;
      }
    } else {
#pragma unroll
      for (int c = 0; c < 8; ++c) kf[c] = 0.0f;
    }
    n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
    n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
    if (ok) {
      const float w = sqrtf(n2 + 1e-8f);
      kWsum += w;
#pragma unroll
      for (int c = 0; c < 8; ++c) kAcc[c] += kf[c] * w;
    }
  }

#pragma unroll
  for (int mask = 4; mask <= 16; mask <<= 1) {
    kWsum += __shfl_xor_sync(0xffffffffu, kWsum, mask);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      qAcc[c] += __shfl_xor_sync(0xffffffffu, qAcc[c], mask);
      kAcc[c] += __shfl_xor_sync(0xffffffffu, kAcc[c], mask);
    }
  }

  if (tLane == 0) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      sQsum[warp][c0 + c] = qAcc[c];
      sKsum[warp][c0 + c] = kAcc[c];
    }
  }
  if (lane == 0) {
    sKwsum[warp] = kWsum;
    sCnt[warp] = nSamples;
  }
  __syncthreads();

  // Merge warp pairs (0,1) -> kb = qb*2+0 and (2,3) -> kb = qb*2+1 for BK=16 K summaries.
  const int pairBase = warp & 2;
  const int kb = qb * 2 + (warp >> 1);
  const int kPairSamples = sCnt[pairBase] + sCnt[pairBase + 1];
  const float kPairWsum = sKwsum[pairBase] + sKwsum[pairBase + 1];
  const float invKw = !(kPairWsum <= 1e-8f) ? (1.0f / kPairWsum) : 0.0f;
  float mk[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    mk[c] = (sKsum[pairBase][c0 + c] + sKsum[pairBase + 1][c0 + c]) * invKw;
  }
  if (kb < NK_BLK && kPairSamples > 0 && (warp & 1) == 0 && tLane == 0) {
    *reinterpret_cast<float4*>(k_mean_out + long_k_mean_offset(gh, NK_BLK, kb, c0)) =
        make_float4(mk[0], mk[1], mk[2], mk[3]);
    *reinterpret_cast<float4*>(k_mean_out + long_k_mean_offset(gh, NK_BLK, kb, c0 + 4)) =
        make_float4(mk[4], mk[5], mk[6], mk[7]);
  }

  float kRad = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const bool ok = (r < nRows) && tOk;
    float d2 = 0.0f;
    if (ok) {
      const half2* kh = reinterpret_cast<const half2*>(&kReg[r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fk = __half22float2(kh[j]);
        const float dx = fk.x - mk[2 * j];
        const float dy = fk.y - mk[2 * j + 1];
        d2 += dx * dx + dy * dy;
      }
    }
    d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
    if (ok) kRad += sqrtf(d2 + 1e-12f);
  }
#pragma unroll
  for (int mask = 4; mask <= 16; mask <<= 1) kRad += __shfl_xor_sync(0xffffffffu, kRad, mask);
  if (lane == 0) sKrad[warp] = kRad;

  // Merge all 4 warps -> Q-block qb (QB=32).
  const int totalCnt = sCnt[0] + sCnt[1] + sCnt[2] + sCnt[3];
  const float invTot = (totalCnt > 0) ? (1.0f / (float)totalCnt) : 0.0f;
  float mq[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    mq[c] = (sQsum[0][c0 + c] + sQsum[1][c0 + c] + sQsum[2][c0 + c] + sQsum[3][c0 + c]) * invTot;
  }
  if (warp == 0 && tLane == 0) {
    float* qOut = q_mean_out + ((size_t)gh * NQ_BLK + qb) * LONG_D_HEAD + c0;
    *reinterpret_cast<float4*>(qOut) = make_float4(mq[0], mq[1], mq[2], mq[3]);
    *reinterpret_cast<float4*>(qOut + 4) = make_float4(mq[4], mq[5], mq[6], mq[7]);
  }

  float qRad = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const bool ok = (r < nRows) && tOk;
    float d2 = 0.0f;
    if (ok) {
      const half2* qh = reinterpret_cast<const half2*>(&qReg[r]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fq = __half22float2(qh[j]);
        const float dx = fq.x - mq[2 * j];
        const float dy = fq.y - mq[2 * j + 1];
        d2 += dx * dx + dy * dy;
      }
    }
    d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
    if (ok) qRad += sqrtf(d2 + 1e-12f);
  }
#pragma unroll
  for (int mask = 4; mask <= 16; mask <<= 1) qRad += __shfl_xor_sync(0xffffffffu, qRad, mask);
  if (lane == 0) sQrad[warp] = qRad;
  __syncthreads();

  if (threadIdx.x == 0) {
    q_rad_out[(size_t)gh * NQ_BLK + qb] = (sQrad[0] + sQrad[1] + sQrad[2] + sQrad[3]) * invTot;
  }
  if (threadIdx.x < 2) {
    const int p = (int)threadIdx.x;
    const int kbOut = qb * 2 + p;
    if (kbOut < NK_BLK) {
      const int cnt = sCnt[p * 2] + sCnt[p * 2 + 1];
      k_rad_out[(size_t)gh * NK_BLK + kbOut] =
          (cnt > 0) ? ((sKrad[p * 2] + sKrad[p * 2 + 1]) / (float)cnt) : 0.0f;
    }
  }
#else
  (void)qkvg; (void)q_mean_out; (void)q_rad_out; (void)k_mean_out; (void)k_rad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Long Kernel 2: Vectorized Dual-uint4 PairBias Block Aggregator for BK=16
//   - Keeps the exact 512-entry s_lse_t[LONG_MAX_NK_BLK] SMEM budget (2,080 B total).
//   - Reads 16 contiguous halfs (two 16-byte uint4 loads) for full BK=16 blocks.
//   - Partial final block strictly loops k in [k0, N), NEVER reading pad columns [N, stride)
//     and NEVER reading past stride when gridBiasStride(N) < nkBlk * 16 (e.g. N=4097, stride=4104).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
wide_agg_bias_long_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_lse_out,       // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_mean_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_pmass_out,     // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SG80_LONG_DEV
  const int qb = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0 = qb * LONG_QB;
  const int q1 = min(N, q0 + LONG_QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[LONG_MAX_NK_BLK];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];

  float local_max_t = -1e30f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * LONG_BK;
    const int k1 = min(N, k0 + LONG_BK);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    bool anyNanOrPosInf = false;

    if (k0 + LONG_BK <= N) {
      for (int q = q0; q < q1; ++q) {
        const half* baseRow = bHead + (size_t)q * stride + k0;
        const uint4 v4_0 = *reinterpret_cast<const uint4*>(baseRow);
        const uint4 v4_1 = *reinterpret_cast<const uint4*>(baseRow + 8);
        const half2* h2_0 = reinterpret_cast<const half2*>(&v4_0);
        const half2* h2_1 = reinterpret_cast<const half2*>(&v4_1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f0 = __half22float2(h2_0[j]);
          const float2 f1 = __half22float2(h2_1[j]);
          const float a0 = f0.x * LONG_INV_LOG2E, a1 = f0.y * LONG_INV_LOG2E;
          const float b0 = f1.x * LONG_INV_LOG2E, b1 = f1.y * LONG_INV_LOG2E;
          if (!(a0 <= 65504.f) || !(a1 <= 65504.f) || !(b0 <= 65504.f) || !(b1 <= 65504.f)) {
            anyNanOrPosInf = true;
          }
          mx = fmaxf(mx, fmaxf(fmaxf(a0, a1), fmaxf(b0, b1)));
          sum += a0 + a1 + b0 + b1;
        }
      }
      cnt = (q1 - q0) * LONG_BK;
    } else {
      for (int q = q0; q < q1; ++q) {
        const half* row = bHead + (size_t)q * stride;
        for (int k = k0; k < k1; ++k) {
          const float v = __half2float(row[k]) * LONG_INV_LOG2E;
          if (!(v <= 65504.f)) anyNanOrPosInf = true;
          mx = fmaxf(mx, v);
          sum += v;
          ++cnt;
        }
      }
    }

    float lse;
    float mean;
    if (anyNanOrPosInf) {
      lse = __int_as_float(0x7fc00000);
      mean = __int_as_float(0x7fc00000);
    } else {
      float esum = 0.0f;
      if (k0 + LONG_BK <= N) {
        for (int q = q0; q < q1; ++q) {
          const half* baseRow = bHead + (size_t)q * stride + k0;
          const uint4 v4_0 = *reinterpret_cast<const uint4*>(baseRow);
          const uint4 v4_1 = *reinterpret_cast<const uint4*>(baseRow + 8);
          const half2* h2_0 = reinterpret_cast<const half2*>(&v4_0);
          const half2* h2_1 = reinterpret_cast<const half2*>(&v4_1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h2_0[j]);
            const float2 f1 = __half22float2(h2_1[j]);
            esum += __expf(f0.x * LONG_INV_LOG2E - mx) + __expf(f0.y * LONG_INV_LOG2E - mx)
                  + __expf(f1.x * LONG_INV_LOG2E - mx) + __expf(f1.y * LONG_INV_LOG2E - mx);
          }
        }
      } else {
        for (int q = q0; q < q1; ++q) {
          const half* row = bHead + (size_t)q * stride;
          for (int k = k0; k < k1; ++k) {
            esum += __expf(__half2float(row[k]) * LONG_INV_LOG2E - mx);
          }
        }
      }
      lse = mx + logf(esum / (float)max(cnt, 1) + 1e-12f);
      mean = sum / (float)max(cnt, 1);
    }

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * LONG_INV_T_PM;
    s_lse_t[kb] = lt;
    if (isfinite(lt)) local_max_t = fmaxf(local_max_t, lt);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
  }
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max_t;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  __syncthreads();

  float local_esum = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float lt = s_lse_t[kb];
    const bool fin = isfinite(lt);
    const float e = fin ? __expf(lt - gmax) : 0.0f;
    s_lse_t[kb] = fin ? e : lt;
    local_esum += e;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_esum += __shfl_down_sync(0xffffffffu, local_esum, off);
  }
  if ((tid & 31) == 0) s_wsum[tid >> 5] = local_esum;
  __syncthreads();
  const float gsum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + 1e-12f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_pmass_out[o] = s_lse_t[kb] / gsum;
  }
#else
  (void)bias_log2; (void)b_lse_out; (void)b_mean_out; (void)b_pmass_out;
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Long Kernel 3: 4-QB-Tiled Warp-Binary-Search Top-K Selector (NK_BLK <= 512)
//   - Loads transposed K_blk ONCE per 4 query blocks (4x less K_blk HBM traffic).
//   - Exact 512-entry s_ord[4][LONG_MAX_NK_BLK] (8,720 B SMEM total, 0 spills).
//   - IEEE-754 order-preserving uint32 binary search with NaN->+Inf priority,
//     -0.0f canonicalization, and deterministic lowest-index tie breaking.
//   - Emits NK_KEEP_T strictly ascending distinct BK=16 block indices.
// ---------------------------------------------------------------------------
template <int NK_KEEP_T>
__global__ void __launch_bounds__(128, 4)
wide_topk_long_k(
    const float* __restrict__ Q_blk,
    const float* __restrict__ q_rad,
    const float* __restrict__ K_blk,
    const float* __restrict__ k_rad,
    const float* __restrict__ b_lse,
    const float* __restrict__ b_mean,
    const float* __restrict__ b_pmass,
    int32_t* __restrict__ BlkIdx,
    int heads, int NQ_BLK, int NK_BLK, float scale) {
#if SG80_LONG_DEV
  const int qb0 = (int)blockIdx.x * 4;
  const int gh = (int)blockIdx.y;
  const int h = gh % heads;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float4 s_q4[4][8];
  __shared__ float s_qr[4];
  __shared__ uint32_t s_ord[4][LONG_MAX_NK_BLK];

  if (tid < 32) {
    const int qbi = tid >> 3;
    const int d4 = tid & 7;
    const int qb = qb0 + qbi;
    s_q4[qbi][d4] = (qb < NQ_BLK)
        ? reinterpret_cast<const float4*>(Q_blk + ((size_t)gh * NQ_BLK + qb) * LONG_D_HEAD)[d4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (tid < 4) {
    const int qb = qb0 + tid;
    s_qr[tid] = (qb < NQ_BLK) ? q_rad[(size_t)gh * NQ_BLK + qb] : 0.0f;
  }
  __syncthreads();

  const float4* k_base4 = reinterpret_cast<const float4*>(K_blk + (size_t)gh * NK_BLK * LONG_D_HEAD);
  const float* kr_base = k_rad + (size_t)gh * NK_BLK;
  const float qr0 = s_qr[0], qr1 = s_qr[1], qr2 = s_qr[2], qr3 = s_qr[3];

  auto storeOrd = [&](int qbi, float dot, float qr, float kr, int kb) {
    const int qb = qb0 + qbi;
    if (qb < NQ_BLK) {
      const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
      const float bm = b_mean[b_off];
      const float bmTerm = (bm == bm) ? (bm > 0.0f ? bm : 0.0f) : bm;
      float sc = (dot + LONG_C_ENV * qr * kr) * scale
               + LONG_W_LSE * b_lse[b_off]
               + LONG_W_PM * b_pmass[b_off]
               + LONG_W_BM * bmTerm;
      if (!(sc == sc)) sc = __int_as_float(0x7f800000);
      uint32_t u = __float_as_uint(sc);
      if (u == 0x80000000u) u = 0u;
      s_ord[qbi][kb] = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
    }
  };

  for (int kb = tid; kb < NK_BLK; kb += 128) {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    const float4* kp = k_base4 + kb;
#pragma unroll 1
    for (int d = 0; d < 8; ++d) {
      const float4 k = kp[(size_t)d * NK_BLK];
      const float4 q0 = s_q4[0][d], q1 = s_q4[1][d], q2 = s_q4[2][d], q3 = s_q4[3][d];
      dot0 += q0.x * k.x + q0.y * k.y + q0.z * k.z + q0.w * k.w;
      dot1 += q1.x * k.x + q1.y * k.y + q1.z * k.z + q1.w * k.w;
      dot2 += q2.x * k.x + q2.y * k.y + q2.z * k.z + q2.w * k.w;
      dot3 += q3.x * k.x + q3.y * k.y + q3.z * k.z + q3.w * k.w;
    }
    const float kr = kr_base[kb];
    storeOrd(0, dot0, qr0, kr, kb);
    storeOrd(1, dot1, qr1, kr, kb);
    storeOrd(2, dot2, qr2, kr, kb);
    storeOrd(3, dot3, qr3, kr, kb);
  }
  __syncthreads();

  const int qb = qb0 + warp;
  if (qb >= NQ_BLK) return;
  const uint32_t* ordPtr = s_ord[warp];
  int32_t* out_idx = BlkIdx + ((size_t)gh * NQ_BLK + qb) * NK_KEEP_T;

  uint32_t hiKey = 0u, loKey = 0xFFFFFFFFu;
  for (int idx = lane; idx < NK_BLK; idx += 32) {
    const uint32_t k = ordPtr[idx];
    hiKey = max(hiKey, k);
    loKey = min(loKey, k);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    hiKey = max(hiKey, __shfl_xor_sync(0xffffffffu, hiKey, off));
    loKey = min(loKey, __shfl_xor_sync(0xffffffffu, loKey, off));
  }

  uint32_t lo = loKey, hi = hiKey, thr = lo;
  int gtCnt = -1;
  for (int it = 0; it < 32; ++it) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    int cnt = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      cnt += __popc(__ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > mid)));
    }
    if (cnt == NK_KEEP_T) {
      thr = mid;
      gtCnt = cnt;
      break;
    }
    if (cnt > NK_KEEP_T) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
    if (lo >= hi) {
      thr = lo;
      break;
    }
  }

  const unsigned bit = 1u << lane;
  if (gtCnt == NK_KEEP_T) {
    int pos = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      const unsigned m = __ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > thr));
      if (m & bit) {
        const int dst = pos + __popc(m & (bit - 1u));
        if (dst < NK_KEEP_T) out_idx[dst] = idx;
      }
      pos += __popc(m);
    }
  } else {
    int gtTot = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      gtTot += __popc(__ballot_sync(0xffffffffu, (idx < NK_BLK) && (ordPtr[idx] > thr)));
    }
    const int eqNeed = NK_KEEP_T - gtTot;
    int pos = 0, eqTaken = 0;
    for (int baseIdx = 0; baseIdx < NK_BLK; baseIdx += 32) {
      const int idx = baseIdx + lane;
      const bool ok = idx < NK_BLK;
      const uint32_t k = ok ? ordPtr[idx] : 0u;
      const bool isGt = ok && (k > thr);
      const bool isEq = ok && (k == thr);
      const unsigned mEq = __ballot_sync(0xffffffffu, isEq);
      const int eqBefore = eqTaken + __popc(mEq & (bit - 1u));
      const unsigned mTake = __ballot_sync(0xffffffffu, isGt || (isEq && eqBefore < eqNeed));
      if (mTake & bit) {
        const int dst = pos + __popc(mTake & (bit - 1u));
        if (dst < NK_KEEP_T) out_idx[dst] = idx;
      }
      pos += __popc(mTake);
      eqTaken += __popc(mEq);
    }
  }
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad;
  (void)b_lse; (void)b_mean; (void)b_pmass; (void)BlkIdx;
  (void)heads; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}

// ---------------------------------------------------------------------------
// Long Kernel 4: Pure-16-bit Tensor Core Indirect-Gather Sparse Flash Attention (BK=16, sm_80)
//   - BQ=32, RR=2, BK_SLAB=64 (4 BK=16 blocks per slab), 128 threads (4 warps).
//   - 40 KB 2-stage double-buffered dynamic SMEM + 0 B static SMEM (LF_SPARSE_GRID80_SBLK_REG=1)
//     -> exact 4 CTAs/SM = 16 warps/SM on 164 KiB A100 (sm_80).
//   - Bias cp.async gathers 8-key chunks guarded by kbOk = (physK0 < n), so sub-block 1 of a
//     partial tail block never reads past stride (e.g. N=4097, stride=4104, physK1=4104).
//   - Exact (n & 15) != 0 tail masking overwrites every key >= n with FP16 -Inf (0xFC00) BEFORE
//     MMA (including N % 16 == 8 where N % 8 == 0!), discarding poisoned pad columns cleanly.
// ---------------------------------------------------------------------------
template <class OT, int NK_KEEP_T, int HYB_EXP>
__global__ void __launch_bounds__(128, 4)
sparseFlash80LongK(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    int biasStride,
    const int32_t* __restrict__ BlkIdx,
    OT* __restrict__ out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* __restrict__ pvOvf) {
#if SG80_LONG_DEV
  static_assert((NK_KEEP_T % LONG_BLKS_PER_SLAB) == 0 && NK_KEEP_T >= LONG_BLKS_PER_SLAB && NK_KEEP_T <= 32,
                "NK_KEEP_T must be a multiple of 4 in [4, 32]");
  constexpr int D = LONG_D_HEAD, RR = 2, BQ = LONG_QB, BK_SLAB = LONG_BK_SLAB;
  constexpr int SLABS = NK_KEEP_T / LONG_BLKS_PER_SLAB;
  constexpr size_t KV_BYTES = (size_t)RR * 2 * BK_SLAB * D * 2;  // 16,384 B
  constexpr size_t B_BYTES  = (size_t)BQ * BK_SLAB * 2;          //  4,096 B
  constexpr size_t STAGE    = KV_BYTES + B_BYTES;                // 20,480 B
  static_assert(2 * STAGE == LONG_SMEM_BYTES, "exact 40 KB (4 CTAs/SM on 164 KB sm_80)");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "Q/Gate staging fits in idle stage");
  static_assert((size_t)4 * 16 * (D + 8) * 2 <= STAGE, "output staging fits in idle stage");

  extern __shared__ __align__(16) unsigned char smem[];
#if !LF_SPARSE_GRID80_SBLK_REG
  __shared__ int sBlk[NK_KEEP_T];
#endif

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6;         // 0 or 1 (row in RR=2 pair)
  const int tr = tid & 63;         // 0..63
  const int warp = tr >> 5;        // 0 or 1 (query half: 0..15 or 16..31)
  const int lane = tid & 31;
  const int g_mma = lane >> 2;     // 0..7
  const int tig = lane & 3;        // 0..3

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  const int h = (int)(blockIdx.y / perHead);
  const uint32_t bRow = (uint32_t)(blockIdx.y % perHead) * (uint32_t)RR;
  const int qb = (int)blockIdx.x;
  const int q0 = qb * BQ;
  if (q0 >= n) return;

  const int g = (int)(bRow / LONG_RB);
  const int nqBlk = (int)gridDim.x;
#if LF_SPARSE_GRID80_SBLK_REG
  const int myBlk = (lane < NK_KEEP_T)
      ? BlkIdx[(((size_t)g * heads + h) * nqBlk + qb) * NK_KEEP_T + lane]
      : 0;
  auto loadBlk = [&](int idx) -> int { return __shfl_sync(0xffffffffu, myBlk, idx); };
#else
  if (tid < NK_KEEP_T) {
    sBlk[tid] = BlkIdx[(((size_t)g * heads + h) * nqBlk + qb) * NK_KEEP_T + tid];
  }
  __syncthreads();
  auto loadBlk = [&](int idx) -> int { return sBlk[idx]; };
#endif

  uint32_t rl = bRow + (uint32_t)rg;
  if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);

  const int Wd = heads * D;
  const half* base = qkvg + (size_t)rl * rowStride + (size_t)h * D;
  const half* bHead = bias + (size_t)h * n * biasStride;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  const int kvRow0 = tr >> 2;        // 0..15 (exact offset inside one BK=16 block!)
  const int kvCol0 = (tr & 3) * 8;   // 0, 8, 16, 24
  const int bQi0 = tid >> 3;         // 0..15
  const int bKb = tid & 7;           // 0..7 (8-key sub-block within 64-key slab)
  const bool bOk0 = (q0 + bQi0) < n;
  const bool bOk1 = (q0 + bQi0 + 16) < n;
  const bool warpLive = (q0 + warp * 16) < n;

  auto issueSlab = [&](int slab, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvBase = smBase + stOff + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = kvRow0 + k * 16;
      const int phys = loadBlk(slab * 4 + k) * LONG_BK + kvRow0;
      const bool ok = phys < n;
      const half* p = ok ? (base + (size_t)phys * posStride + Wd + kvCol0) : base;
      const uint32_t dstK = kvBase + (uint32_t)(sgLongKvSwizzle(row, kvCol0) * 2);
      sgLongCp16z(dstK, p, ok);
      sgLongCp16z(dstK + (uint32_t)(BK_SLAB * D * 2), ok ? (p + Wd) : base, ok);
    }
    const int physK0 = loadBlk(slab * 4 + (bKb >> 1)) * LONG_BK + ((bKb & 1) << 3);
    const bool kbOk = physK0 < n;
    const uint32_t bSm0 = smBase + stOff + (uint32_t)KV_BYTES +
                          (uint32_t)((bQi0 * 64 + ((bKb ^ (bQi0 & 7)) << 3)) * 2);
    const half* bPtr0 = (bOk0 && kbOk) ? (bHead + (size_t)(q0 + bQi0) * biasStride + physK0) : bHead;
    const half* bPtr1 = (bOk1 && kbOk) ? (bHead + (size_t)(q0 + bQi0 + 16) * biasStride + physK0) : bHead;
    sgLongCp16z(bSm0, bPtr0, bOk0 && kbOk);
    sgLongCp16z(bSm0 + (uint32_t)(16 * 64 * 2), bPtr1, bOk1 && kbOk);
    sgLongCpCommit();
  };

  issueSlab(0, 0);

  uint32_t qa[2][4];
  {
    half* Qs = reinterpret_cast<half*>(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const int i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Qs + sgLongKvSwizzle(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * 1.4426950408889634f);
    const int qr = warp * 16 + (lane & 15);
    sgLongLdsm4(qa[0], (uint32_t)__cvta_generic_to_shared(Qs + sgLongKvSwizzle(qr, (lane >> 4) * 8)));
    sgLongLdsm4(qa[1], (uint32_t)__cvta_generic_to_shared(Qs + sgLongKvSwizzle(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qa[ks][e] = sgLongAsU32(__hmul2(sgLongAsH2(qa[ks][e]), hsc));
      }
    }
  }

  uint32_t o[4][2] = {};
  uint32_t lsH0 = 0u, lsH1 = 0u;
  __half2 mxh = sgLongAsH2(0xFC00FC00u);  // (-Inf, -Inf)
  const __half2 h8 = __float2half2_rn(8.0f);

  auto computeSlab = [&](int slab, int st, bool isFirst) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
    const uint32_t V = K + (uint32_t)(BK_SLAB * D * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;

    uint32_t sh[8][2];
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t r4[4];
      sgLongLdsm4(r4, B + (uint32_t)((brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3)) * 2));
      sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }

    const uint32_t kLaneOff = (uint32_t)(sgLongKvSwizzle(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kb[2][4];
    sgLongLdsm4(kb[0], K + kLaneOff);

    // Mask every pad key phys >= n to FP16 -Inf (0xFC00) BEFORE MMA.
    // Must check (n & 15) != 0 (NOT (n & 7) != 0!) so N % 16 == 8 also masks sub-block 1!
    if ((n & 15) != 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int phys0 = loadBlk(slab * 4 + (nt >> 1)) * LONG_BK + ((nt & 1) << 3) + tig * 2;
        if (phys0 >= n) {
          sh[nt][0] = 0xFC00FC00u;
          sh[nt][1] = 0xFC00FC00u;
        } else if (phys0 + 1 >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 8) sgLongLdsm4(kb[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
      sgLongMma16816h(sh[nt], qa[0], kb[cur][0], kb[cur][1]);
      sgLongMma16816h(sh[nt], qa[1], kb[cur][2], kb[cur][3]);
    }

    __half2 x0 = sgLongAsH2(sh[0][0]), x1 = sgLongAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
      x0 = __hmax2_nan(x0, sgLongAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, sgLongAsH2(sh[nt][1]));
    }
    uint32_t m = sgLongAsU32(__hmax2_nan(sgLongAsH2(__byte_perm(sgLongAsU32(x0), sgLongAsU32(x1), 0x5410u)),
                                         sgLongAsH2(__byte_perm(sgLongAsU32(x0), sgLongAsU32(x1), 0x7632u))));
    m = sgLongAsU32(__hmax2_nan(sgLongAsH2(m), sgLongAsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
    m = sgLongAsU32(__hmax2_nan(sgLongAsH2(m), sgLongAsH2(__shfl_xor_sync(0xffffffffu, m, 2))));

    uint32_t vb[2][4];
    sgLongLdsm4t(vb[0], V + (uint32_t)(sgLongKvSwizzle(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    const __half2 nm = isFirst ? sgLongAsH2(m) : __hmax2_nan(mxh, sgLongAsH2(m));
    const uint32_t nmRaw = sgLongAsU32(nm);
    const uint32_t nmSafeU =
        (((nmRaw & 0xFFFFu) == 0xFC00u) ? 0u : (nmRaw & 0xFFFFu)) |
        (((nmRaw & 0xFFFF0000u) == 0xFC000000u) ? 0u : (nmRaw & 0xFFFF0000u));
    if (!isFirst && __any_sync(0xffffffffu, sgLongAsU32(__hgt2(nm, mxh)) != 0u)) {
      const uint32_t sc2 = sgLongEx2h2(sgLongAsU32(__hsub2(mxh, sgLongAsH2(nmSafeU))));
      const __half2 hc0 = sgLongAsH2(__byte_perm(sc2, sc2, 0x1010u));
      const __half2 hc1 = sgLongAsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o[et][0] = sgLongAsU32(__hmul2(sgLongAsH2(o[et][0]), hc0));
        o[et][1] = sgLongAsU32(__hmul2(sgLongAsH2(o[et][1]), hc1));
      }
      lsH0 = sgLongAsU32(__hmul2(sgLongAsH2(lsH0), hc0));
      lsH1 = sgLongAsU32(__hmul2(sgLongAsH2(lsH1), hc1));
    }
    mxh = nm;

    const __half2 hm0 = sgLongAsH2(__byte_perm(nmSafeU, nmSafeU, 0x1010u));
    const __half2 hm1 = sgLongAsH2(__byte_perm(nmSafeU, nmSafeU, 0x3232u));

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[4];
      pa[0] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t][0]),     hm0), h8)));
      pa[1] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t][1]),     hm1), h8)));
      if constexpr (HYB_EXP >= 2) {
        pa[2] = sgLongEx2FmaM8(sgLongAsU32(__hsub2(sgLongAsH2(sh[2 * t + 1][0]), hm0)));
      } else {
        pa[2] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t + 1][0]), hm0), h8)));
      }
      if constexpr (HYB_EXP >= 1) {
        pa[3] = sgLongEx2FmaM8(sgLongAsU32(__hsub2(sgLongAsH2(sh[2 * t + 1][1]), hm1)));
      } else {
        pa[3] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t + 1][1]), hm1), h8)));
      }
      sgLongLdsm4t(vb[1], V + (uint32_t)(sgLongKvSwizzle(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
      sgLongMma16816h(o[0], pa, vb[0][0], vb[0][1]);
      sgLongMma16816h(o[1], pa, vb[0][2], vb[0][3]);
      if (t + 1 < 4) {
        sgLongLdsm4t(vb[0], V + (uint32_t)(sgLongKvSwizzle((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      }
      sgLongMmaPairAccLsum(o[2], o[3], lsH0, lsH1, pa, vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
    }
  };

#pragma unroll
  for (int slab = 0; slab < SLABS - 1; ++slab) {
    const int st = slab & 1;
    sgLongCpWait<0>(); __syncthreads();
    issueSlab(slab + 1, st ^ 1);
    if (warpLive) computeSlab(slab, st, slab == 0);
  }
  {
    const int last = SLABS - 1;
    const int st = last & 1;
    sgLongCpWait<0>(); __syncthreads();
    const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const bool ok = (q0 + qr) < n;
      const half* gPtr = ok ? (base + (size_t)(q0 + qr) * posStride + 3 * Wd + kvCol0) : base;
      sgLongCp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2), gPtr, ok);
    }
    sgLongCpCommit();
    if (warpLive) computeSlab(last, st, last == 0);
  }
  sgLongCpWait<0>(); __syncthreads();

  const uint32_t rl_ep = bRow + (uint32_t)rg;
  if (!warpLive || (size_t)rl_ep >= rowsTotal) return;

  const half* G = reinterpret_cast<const half*>(smem + (size_t)(SLABS & 1) * STAGE) + (size_t)rg * BQ * D;
  uint16_t* Ys = reinterpret_cast<uint16_t*>(smem + (size_t)((SLABS - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 16 * (D + 8);

  const float2 f0 = __half22float2(sgLongAsH2(lsH0));
  const float2 f1 = __half22float2(sgLongAsH2(lsH1));
  float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float inv0 = 1.0f / s0, inv1 = 1.0f / s1;
  const int r0 = warp * 16 + g_mma, r1 = r0 + 8;

#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 o0 = __half22float2(sgLongAsH2(o[et][0]));
    const float2 o1 = __half22float2(sgLongAsH2(o[et][1]));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    const float y00 = o0.x * inv0 * sgLongSigmH(a.x), y01 = o0.y * inv0 * sgLongSigmH(a.y);
    const float y10 = o1.x * inv1 * sgLongSigmH(b2.x), y11 = o1.y * inv1 * sgLongSigmH(b2.y);
    if constexpr (std::is_same_v<OT, half>) {
      *reinterpret_cast<half2*>(Ys + g_mma * (D + 8) + e) = __floats2half2_rn(y00, y01);
      *reinterpret_cast<half2*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
    } else {
      *reinterpret_cast<__nv_bfloat162*>(Ys + g_mma * (D + 8) + e) = __floats2bfloat162_rn(y00, y01);
      *reinterpret_cast<__nv_bfloat162*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
    }
  }
  __syncwarp();

  uint32_t bad = 0u;
#pragma unroll
  for (int rowOff = 0; rowOff < 16; rowOff += 8) {
    const int r = rowOff + (lane >> 2);
    const int c = (lane & 3) * 8;
    const int i = q0 + warp * 16 + r;
    if (i < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      if constexpr (std::is_same_v<OT, half>) {
        bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
               ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
               ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
               ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
      } else {
        bad |= ((v.x & 0x7F80u) == 0x7F80u) | ((v.x & 0x7F800000u) == 0x7F800000u) |
               ((v.y & 0x7F80u) == 0x7F80u) | ((v.y & 0x7F800000u) == 0x7F800000u) |
               ((v.z & 0x7F80u) == 0x7F80u) | ((v.z & 0x7F800000u) == 0x7F800000u) |
               ((v.w & 0x7F80u) == 0x7F80u) | ((v.w & 0x7F800000u) == 0x7F800000u);
      }
      auto* dst = reinterpret_cast<uint4*>(out + (size_t)rl_ep * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c);
#if LF_SPARSE_GRID80_WIDE_VEC_STORE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
      asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::
                   "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
      *dst = v;
#endif
    }
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && pvOvf) {
    atomicExch(pvOvf, 1u);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)BlkIdx; (void)out;
  (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
#endif
}

template <class OT, int NK_KEEP_T>
inline bool launchWideLongForK(const half* qkvg, const half* bias, int stride, OT* out,
                               int n, int heads, size_t rows, float scale, bool trOut,
                               void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                               const WideBiasReuse* reuse) {
  if (!bias || !metaBuf || heads != LONG_HEADS || rows == 0 || rows > (size_t)INT_MAX) return false;
  if (!longIsNInRange(n) || !longStrideOk(n, stride)) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out | (uintptr_t)metaBuf) & 15) != 0) return false;

  const int nqBlk = longNqBlk(n);
  const int nkBlk = longNkBlk(n);
  if (nkBlk > LONG_MAX_NK_BLK || NK_KEEP_T >= nkBlk) return false;

  const size_t Wd = (size_t)heads * LONG_D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)n * posStride;
  const size_t outRowStride = trOut ? Wd : (size_t)n * Wd;
  const size_t outPosStride = trOut ? rows * Wd : Wd;
  if ((rowStride & 7) != 0 || (posStride & 7) != 0 || (outRowStride & 7) != 0 || (outPosStride & 7) != 0) return false;

  const int B = (int)rows;
  const int G = (B + LONG_RB - 1) / LONG_RB;
  const bool retained = LF_SPARSE_GRID80_WIDE_REUSE_BIAS &&
                        reuse && reuse->storage == metaBuf && reuse->capacity >= rows;
  const size_t metaRows = retained ? reuse->capacity : rows;
  const MetaLayout m = layoutWideLongFor(n, metaRows, heads, NK_KEEP_T);
  char* base = static_cast<char*>(metaBuf);
  float* Q_blk = reinterpret_cast<float*>(base + m.offQblk);
  float* q_rad = reinterpret_cast<float*>(base + m.offQrad);
  float* K_blk = reinterpret_cast<float*>(base + m.offKblk);
  float* k_rad = reinterpret_cast<float*>(base + m.offKrad);
  float* b_lse = reinterpret_cast<float*>(base + m.offBlse);
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  float* b_pm = reinterpret_cast<float*>(base + m.offBpm);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

  wide_pool_qk_long_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      qkvg, Q_blk, q_rad, K_blk, k_rad, B, n, heads, nqBlk, nkBlk);
  if (!retained || !reuse->ready) {
    wide_agg_bias_long_k<<<dim3((unsigned)nqBlk, (unsigned)heads), 128, 0, stream>>>(
        bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk);
  }
  wide_topk_long_k<NK_KEEP_T><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * heads)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, BlkIdx, heads, nqBlk, nkBlk, scale);

  size_t per = (size_t)(65535 / heads) * 2;
  per &= ~(size_t)(LONG_RB - 1);
  if (per == 0) per = LONG_RB;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const size_t gOff = (at / LONG_RB) * (size_t)heads * nqBlk * NK_KEEP_T;
    const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
    if constexpr (std::is_same_v<OT, half>) {
      sparseFlash80LongK<half, NK_KEEP_T, LONG_HYB_EXP><<<grid, 128, LONG_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOff, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    } else {
      sparseFlash80LongK<__nv_bfloat16, NK_KEEP_T, LONG_HYB_EXP><<<grid, 128, LONG_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOff, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    }
  }
  return true;
}

#if LF_SPARSE_GRID80_ADAPTIVE
// ---------------------------------------------------------------------------
// Adaptive-K Long Kernel 1: All-Row Anisotropic Shifted-Moments Pooler (QB=32, BK=16)
//   - Warps (0,1) merge into kb = qb*2 + 0; warps (2,3) merge into kb = qb*2 + 1;
//     all 4 warps merge into qb. Exact Chan's parallel variance merge + Q/K/V finiteness checks.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
wide_adapt_pool_qk_long_k(
    const half* __restrict__ qkvg,     // [B, N, 4 * heads, 32]
    half* __restrict__ q_env_out,      // [G*H, NQ_BLK, 64] ([mean[32], std[32]])
    uint8_t* __restrict__ q_bad_out,   // [G*H, NQ_BLK]
    half* __restrict__ k_env_out,      // [G*H, 8, NK_BLK, 8] (transposed 4 mean + 4 std)
    uint8_t* __restrict__ k_bad_out,   // [G*H, NK_BLK]
    int B, int N, int heads, int NQ_BLK, int NK_BLK) {
#if SG80_LONG_DEV
  const int warp = (int)(threadIdx.x >> 5);
  const int d = (int)(threadIdx.x & 31);
  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * LONG_RB;
  const int b1 = min(B, b0 + LONG_RB);
  const int nRows = b1 - b0;
  const int tokBase = qb * LONG_QB + warp * 8;
  const int nTok = (tokBase < N) ? min(8, N - tokBase) : 0;
  const int nSamples = nRows * nTok;

  const size_t Wd = (size_t)heads * LONG_D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  __shared__ float sQmu[4][32];
  __shared__ float sQm2[4][32];
  __shared__ float sKmu[4][32];
  __shared__ float sKm2[4][32];
  __shared__ int sCnt[4];
  __shared__ int sQbad[4];
  __shared__ int sKbad[4];

  float q0 = 0.0f, qS1 = 0.0f, qS2 = 0.0f;
  float k0v = 0.0f, kS1 = 0.0f, kS2 = 0.0f;
  bool qBad = false, kBad = false;
  bool first = true;

  if (nSamples > 0) {
    for (int b = b0; b < b1; ++b) {
      const half* rowQ = qkvg + (size_t)b * rowStride + (size_t)tokBase * posStride + (size_t)h * LONG_D_HEAD + d;
      for (int t = 0; t < nTok; ++t) {
        const float qv = __half2float(rowQ[(size_t)t * posStride]);
        const float kv = __half2float(rowQ[(size_t)t * posStride + Wd]);
        const uint16_t vu = *reinterpret_cast<const uint16_t*>(rowQ + (size_t)t * posStride + 2 * Wd);
        if (!isfinite(qv)) qBad = true;
        if (!isfinite(kv) || (vu & 0x7C00u) == 0x7C00u) kBad = true;
        if (first) {
          q0 = qv;
          k0v = kv;
          first = false;
        } else {
          const float dq = qv - q0;
          qS1 += dq;
          qS2 = fmaf(dq, dq, qS2);
          const float dk = kv - k0v;
          kS1 += dk;
          kS2 = fmaf(dk, dk, kS2);
        }
      }
    }
    const float inv = 1.0f / (float)nSamples;
    const float qOff = qS1 * inv;
    sQmu[warp][d] = q0 + qOff;
    sQm2[warp][d] = fmaxf(0.0f, qS2 - qS1 * qOff);
    const float kOff = kS1 * inv;
    sKmu[warp][d] = k0v + kOff;
    sKm2[warp][d] = fmaxf(0.0f, kS2 - kS1 * kOff);
  } else {
    sQmu[warp][d] = 0.0f;
    sQm2[warp][d] = 0.0f;
    sKmu[warp][d] = 0.0f;
    sKm2[warp][d] = 0.0f;
  }

  const bool anyQBadW = __any_sync(0xffffffffu, qBad);
  const bool anyKBadW = __any_sync(0xffffffffu, kBad);
  if (d == 0) {
    sCnt[warp] = nSamples;
    sQbad[warp] = anyQBadW ? 1 : 0;
    sKbad[warp] = anyKBadW ? 1 : 0;
  }
  __syncthreads();

  if (warp == 0) {
    const int totCnt = sCnt[0] + sCnt[1] + sCnt[2] + sCnt[3];
    float qMu = 0.0f, qStd = 0.0f;
    if (totCnt > 0) {
      float wSum = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (sCnt[w] > 0) wSum += (float)sCnt[w] * sQmu[w][d];
      }
      qMu = wSum / (float)totCnt;
      float m2 = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (sCnt[w] > 0) {
          const float delta = sQmu[w][d] - qMu;
          m2 += sQm2[w][d] + (float)sCnt[w] * delta * delta;
        }
      }
      qStd = sqrtf(fmaxf(0.0f, m2 / (float)totCnt));
    }
    const bool badMoment = __any_sync(0xffffffffu, !isfinite(qMu) || !isfinite(qStd));
    const bool anyQBad = badMoment || (sQbad[0] | sQbad[1] | sQbad[2] | sQbad[3]);
    half* qDst = q_env_out + ((size_t)gh * NQ_BLK + qb) * 64;
    qDst[d] = __float2half_rn(qMu);
    qDst[32 + d] = __float2half_rn(qStd);
    if (d == 0) q_bad_out[(size_t)gh * NQ_BLK + qb] = (uint8_t)anyQBad;
  }

  if (warp < 2) {
    const int kb = qb * 2 + warp;
    if (kb < NK_BLK) {
      const int w0 = warp * 2;
      const int w1 = w0 + 1;
      const int c0 = sCnt[w0], c1 = sCnt[w1];
      const int totK = c0 + c1;
      float kMu = 0.0f, kStd = 0.0f;
      if (totK > 0) {
        float wSum = 0.0f;
        if (c0 > 0) wSum += (float)c0 * sKmu[w0][d];
        if (c1 > 0) wSum += (float)c1 * sKmu[w1][d];
        kMu = wSum / (float)totK;
        float m2 = 0.0f;
        if (c0 > 0) {
          const float delta = sKmu[w0][d] - kMu;
          m2 += sKm2[w0][d] + (float)c0 * delta * delta;
        }
        if (c1 > 0) {
          const float delta = sKmu[w1][d] - kMu;
          m2 += sKm2[w1][d] + (float)c1 * delta * delta;
        }
        kStd = sqrtf(fmaxf(0.0f, m2 / (float)totK));
      }
      const bool badMoment = __any_sync(0xffffffffu, !isfinite(kMu) || !isfinite(kStd));
      const bool anyKBad = badMoment || (sKbad[w0] | sKbad[w1]);
      half* kDst = k_env_out + (((size_t)gh * 8 + (d >> 2)) * NK_BLK + kb) * 8;
      kDst[d & 3] = __float2half_rn(kMu);
      kDst[4 + (d & 3)] = __float2half_rn(kStd);
      if (d == 0) k_bad_out[(size_t)gh * NK_BLK + kb] = (uint8_t)anyKBad;
    }
  }
#else
  (void)qkvg; (void)q_env_out; (void)q_bad_out; (void)k_env_out; (void)k_bad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Adaptive-K Long Kernel 2: Exact Per-Query-Normalized Bias Log-Mass Aggregator (BK=16)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
wide_adapt_agg_bias_long_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_qavg_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_qmax_out,      // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SG80_LONG_DEV
  const int qb = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0 = qb * LONG_QB;
  const int q1 = min(N, q0 + LONG_QB);
  const int qCnt = q1 - q0;
  if (qCnt <= 0) return;
  const half* bHead = bias_log2 + (size_t)h * N * stride;
  const size_t outBase = ((size_t)h * NQ_BLK + qb) * NK_BLK;

  __shared__ float s_row_lse[32];
  __shared__ int s_any_bad;
  if (tid == 0) s_any_bad = 0;
  __syncthreads();

  {
    const int qIdx = tid >> 2;
    const int sub = tid & 3;
    const bool liveQ = (qIdx < qCnt);
    const half* qRow = bHead + (size_t)(liveQ ? (q0 + qIdx) : 0) * stride;
    const float ninf = __int_as_float(0xff800000);
    float mx = ninf;
    int bad = 0;
    if (liveQ) {
      for (int kb = sub; kb < NK_BLK; kb += 4) {
        const int k0 = kb * LONG_BK;
        if (k0 + LONG_BK <= N) {
          const uint4 v4_0 = *reinterpret_cast<const uint4*>(qRow + k0);
          const uint4 v4_1 = *reinterpret_cast<const uint4*>(qRow + k0 + 8);
          const half2* h2_0 = reinterpret_cast<const half2*>(&v4_0);
          const half2* h2_1 = reinterpret_cast<const half2*>(&v4_1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h2_0[j]);
            const float2 f1 = __half22float2(h2_1[j]);
            const float a0 = f0.x * LONG_INV_LOG2E, a1 = f0.y * LONG_INV_LOG2E;
            const float b0 = f1.x * LONG_INV_LOG2E, b1 = f1.y * LONG_INV_LOG2E;
            if (!isfinite(a0) || !isfinite(a1) || !isfinite(b0) || !isfinite(b1)) {
              bad = 1;
            } else {
              mx = fmaxf(mx, fmaxf(fmaxf(a0, a1), fmaxf(b0, b1)));
            }
          }
        } else {
          for (int k = k0; k < N; ++k) {
            const float v = __half2float(qRow[k]) * LONG_INV_LOG2E;
            if (!isfinite(v)) bad = 1;
            else mx = fmaxf(mx, v);
          }
        }
      }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    bad |= __shfl_xor_sync(0xffffffffu, bad, 1);
    bad |= __shfl_xor_sync(0xffffffffu, bad, 2);
    if (liveQ && !isfinite(mx)) bad = 1;

    float esum = 0.0f;
    if (liveQ && !bad) {
      for (int kb = sub; kb < NK_BLK; kb += 4) {
        const int k0 = kb * LONG_BK;
        if (k0 + LONG_BK <= N) {
          const uint4 v4_0 = *reinterpret_cast<const uint4*>(qRow + k0);
          const uint4 v4_1 = *reinterpret_cast<const uint4*>(qRow + k0 + 8);
          const half2* h2_0 = reinterpret_cast<const half2*>(&v4_0);
          const half2* h2_1 = reinterpret_cast<const half2*>(&v4_1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h2_0[j]);
            const float2 f1 = __half22float2(h2_1[j]);
            esum += __expf(f0.x * LONG_INV_LOG2E - mx) + __expf(f0.y * LONG_INV_LOG2E - mx)
                  + __expf(f1.x * LONG_INV_LOG2E - mx) + __expf(f1.y * LONG_INV_LOG2E - mx);
          }
        } else {
          for (int k = k0; k < N; ++k) {
            esum += __expf(__half2float(qRow[k]) * LONG_INV_LOG2E - mx);
          }
        }
      }
    }
    esum += __shfl_xor_sync(0xffffffffu, esum, 1);
    esum += __shfl_xor_sync(0xffffffffu, esum, 2);

    if (sub == 0) {
      s_row_lse[qIdx] = (liveQ && !bad) ? (mx + logf(fmaxf(esum, 1.0f))) : 0.0f;
      if (liveQ && bad) atomicOr(&s_any_bad, 1);
    }
  }
  __syncthreads();

  if (s_any_bad != 0) {
    const float qnan = __int_as_float(0x7fc00000);
    for (int kb = tid; kb < NK_BLK; kb += 128) {
      b_qavg_out[outBase + kb] = qnan;
      b_qmax_out[outBase + kb] = qnan;
    }
    return;
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool liveLane = (lane < qCnt);
  const float rlse = liveLane ? s_row_lse[lane] : 0.0f;
  const half* qRow = bHead + (size_t)(liveLane ? (q0 + lane) : 0) * stride;
  const float invQ = 1.0f / (float)qCnt;
  const float ninf = __int_as_float(0xff800000);

  for (int kb = warp; kb < NK_BLK; kb += 4) {
    float lp = ninf;
    if (liveLane) {
      const int k0 = kb * LONG_BK;
      float bmx = ninf;
      float bsum = 0.0f;
      if (k0 + LONG_BK <= N) {
        const uint4 v4_0 = *reinterpret_cast<const uint4*>(qRow + k0);
        const uint4 v4_1 = *reinterpret_cast<const uint4*>(qRow + k0 + 8);
        const half2* h2_0 = reinterpret_cast<const half2*>(&v4_0);
        const half2* h2_1 = reinterpret_cast<const half2*>(&v4_1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f0 = __half22float2(h2_0[j]);
          const float2 f1 = __half22float2(h2_1[j]);
          bmx = fmaxf(bmx, fmaxf(fmaxf(f0.x * LONG_INV_LOG2E, f0.y * LONG_INV_LOG2E),
                                 fmaxf(f1.x * LONG_INV_LOG2E, f1.y * LONG_INV_LOG2E)));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f0 = __half22float2(h2_0[j]);
          const float2 f1 = __half22float2(h2_1[j]);
          bsum += __expf(f0.x * LONG_INV_LOG2E - bmx) + __expf(f0.y * LONG_INV_LOG2E - bmx)
                + __expf(f1.x * LONG_INV_LOG2E - bmx) + __expf(f1.y * LONG_INV_LOG2E - bmx);
        }
      } else {
        for (int k = k0; k < N; ++k) {
          bmx = fmaxf(bmx, __half2float(qRow[k]) * LONG_INV_LOG2E);
        }
        for (int k = k0; k < N; ++k) {
          bsum += __expf(__half2float(qRow[k]) * LONG_INV_LOG2E - bmx);
        }
      }
      lp = (bmx + logf(fmaxf(bsum, 1.0f))) - rlse;
    }
    float m_lp = lp;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m_lp = fmaxf(m_lp, __shfl_xor_sync(0xffffffffu, m_lp, off));
    }
    float sumE = liveLane ? __expf(lp - m_lp) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sumE += __shfl_down_sync(0xffffffffu, sumE, off);
    }
    if (lane == 0) {
      b_qavg_out[outBase + kb] = m_lp + logf(sumE * invQ);
      b_qmax_out[outBase + kb] = m_lp;
    }
  }
#else
  (void)bias_log2; (void)b_qavg_out; (void)b_qmax_out; (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

#if LF_SPARSE_GRID80_ADAPT_HIST
__device__ unsigned long long d_adapt_long_hist[4];

inline void reportAdaptLongHist() {
  static std::atomic<bool> done{false};
  bool exp = false;
  if (!done.compare_exchange_strong(exp, true)) return;
  unsigned long long h[4] = {0, 0, 0, 0};
  if (cudaMemcpyFromSymbol(h, d_adapt_long_hist, sizeof(h)) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  const unsigned long long tot = h[0] + h[1] + h[2] + h[3];
  if (tot == 0) return;
  const double inv = 100.0 / (double)tot;
  fprintf(stderr,
          "sparsegrid80-long-adapt hist: total=%llu | K256=%llu (%.1f%%) | K384=%llu (%.1f%%) | K512=%llu (%.1f%%) | DENSE=%llu (%.1f%%)\n",
          tot, h[0], h[0] * inv, h[1], h[1] * inv, h[2], h[2] * inv, h[3], h[3] * inv);
}

inline void armAdaptLongHist() {
  static std::atomic<bool> once{false};
  bool exp = false;
  if (once.compare_exchange_strong(exp, true)) std::atexit(reportAdaptLongHist);
}
#endif

// ---------------------------------------------------------------------------
// Adaptive-K Long Kernel 3: Uninflated Coverage + Anisotropic Selector (BK=16, NK_BLK <= 512)
//   - Tiers: BlkCnt in {16 (K=256), 24 (K=384), 32 (K=512), 0 (DENSE)}.
//   - Exact 512-entry s_Lcov[512] + s_scores[512] SMEM (0 SMEM growth vs N <= 4096).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
wide_adapt_topk_long_k(
    const half* __restrict__ Q_env,
    const uint8_t* __restrict__ q_bad,
    const half* __restrict__ K_env,
    const uint8_t* __restrict__ k_bad,
    const float* __restrict__ b_qavg,
    const float* __restrict__ b_qmax,
    int32_t* __restrict__ BlkIdx,
    uint8_t* __restrict__ BlkCnt,
    int heads, int NQ_BLK, int NK_BLK, float scale) {
#if SG80_LONG_DEV
  constexpr float TAU128 = (float)LF_SPARSE_GRID80_ADAPT_TAU128 * 0.001f;
  constexpr float TAU192 = (float)LF_SPARSE_GRID80_ADAPT_TAU192 * 0.001f;
  constexpr float TAU_DENSE = (float)LF_SPARSE_GRID80_ADAPT_TAU_DENSE * 0.001f;
  constexpr float LOG_PEAK_GAP = (LF_SPARSE_GRID80_ADAPT_PEAK_GAP >= 1000) ? 1e30f : -1.0498221f;

  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int h = gh % heads;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t ghq = (size_t)gh * NQ_BLK + qb;

  if (NK_BLK <= LONG_ADAPT_MIN_NK) {
    if (tid == 0) {
      BlkCnt[ghq] = 0u;
#if LF_SPARSE_GRID80_ADAPT_HIST
      atomicAdd(&d_adapt_long_hist[3], 1ull);
#endif
    }
    return;
  }

  __shared__ float s_Lcov[LONG_MAX_NK_BLK];
  __shared__ float s_scores[LONG_MAX_NK_BLK];
  __shared__ float s_qm[32];
  __shared__ float s_qs[32];
  __shared__ float s_wred[7][4];
  __shared__ unsigned s_wins[16];
  __shared__ int s_force_dense;
  __shared__ int s_chosen;

  const half* q_ptr = Q_env + ghq * 64;
  const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK;
  if (tid < 32) {
    const float qm = __half2float(q_ptr[tid]);
    const float qs = __half2float(q_ptr[32 + tid]);
    s_qm[tid] = qm;
    s_qs[tid] = qs;
    const bool qBad = __any_sync(0xffffffffu, !isfinite(qm) || !isfinite(qs));
    if (tid == 0) {
      s_force_dense = (qBad || q_bad[ghq] || !isfinite(b_qavg[b_off])) ? 1 : 0;
    }
  }
  __syncthreads();

  if (s_force_dense != 0) {
    if (tid == 0) {
      BlkCnt[ghq] = 0u;
#if LF_SPARSE_GRID80_ADAPT_HIST
      atomicAdd(&d_adapt_long_hist[3], 1ull);
#endif
    }
    return;
  }
  __syncthreads();

  const uint4* k_base4 = reinterpret_cast<const uint4*>(K_env + (size_t)gh * NK_BLK * 64);
  const uint8_t* k_bad_base = k_bad + (size_t)gh * NK_BLK;

  const float ninf = __int_as_float(0xff800000);
  float locMaxC = ninf;
  int locBad = 0;

  for (int kb = tid; kb < NK_BLK; kb += 128) {
    float dot_c = 0.0f;
    float var_qk = 0.0f;
#pragma unroll
    for (int g4 = 0; g4 < 8; ++g4) {
      const uint4 kv = k_base4[(size_t)g4 * NK_BLK + kb];
      const half2* h2 = reinterpret_cast<const half2*>(&kv);
      const float2 km01 = __half22float2(h2[0]);
      const float2 km23 = __half22float2(h2[1]);
      const float2 ks01 = __half22float2(h2[2]);
      const float2 ks23 = __half22float2(h2[3]);
      const int d0 = g4 * 4;
      const float qm0 = s_qm[d0], qm1 = s_qm[d0 + 1], qm2 = s_qm[d0 + 2], qm3 = s_qm[d0 + 3];
      const float qs0 = s_qs[d0], qs1 = s_qs[d0 + 1], qs2 = s_qs[d0 + 2], qs3 = s_qs[d0 + 3];
      dot_c += qm0 * km01.x + qm1 * km01.y + qm2 * km23.x + qm3 * km23.y;
      const float a0 = qm0 * ks01.x, b0 = qs0 * km01.x, c0 = qs0 * ks01.x;
      const float a1 = qm1 * ks01.y, b1 = qs1 * km01.y, c1 = qs1 * ks01.y;
      const float a2 = qm2 * ks23.x, b2 = qs2 * km23.x, c2 = qs2 * ks23.x;
      const float a3 = qm3 * ks23.y, b3 = qs3 * km23.y, c3 = qs3 * ks23.y;
      var_qk += a0 * a0 + b0 * b0 + c0 * c0 + a1 * a1 + b1 * b1 + c1 * c1 +
                a2 * a2 + b2 * b2 + c2 * c2 + a3 * a3 + b3 * b3 + c3 * c3;
    }
    const float sig = sqrtf(fmaxf(var_qk, 0.0f)) * scale;
    const float ba = b_qavg[b_off + kb];
    const float bp = b_qmax[b_off + kb];
    const float lc = dot_c * scale + ba;
    const float lr = dot_c * scale + 0.65f * sig + fmaxf(ba, bp - 1.5f);
    if (!isfinite(lc) || !isfinite(lr) || k_bad_base[kb] || !isfinite(bp)) {
      locBad = 1;
    } else {
      s_Lcov[kb] = lc;
      s_scores[kb] = lr;
      locMaxC = fmaxf(locMaxC, lc);
    }
  }
  if (__any_sync(0xffffffffu, locBad != 0) && lane == 0) atomicOr(&s_force_dense, 1);

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    locMaxC = fmaxf(locMaxC, __shfl_down_sync(0xffffffffu, locMaxC, off));
  }
  if (lane == 0) s_wred[1][warp] = locMaxC;
  __syncthreads();

  if (s_force_dense != 0) {
    if (tid == 0) {
      BlkCnt[ghq] = 0u;
#if LF_SPARSE_GRID80_ADAPT_HIST
      atomicAdd(&d_adapt_long_hist[3], 1ull);
#endif
    }
    return;
  }

  const float maxC = fmaxf(fmaxf(s_wred[1][0], s_wred[1][1]), fmaxf(s_wred[1][2], s_wred[1][3]));

  float locZC = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += 128) {
    const float wc = __expf(s_Lcov[kb] - maxC);
    s_Lcov[kb] = wc;
    locZC += wc;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    locZC += __shfl_down_sync(0xffffffffu, locZC, off);
  }
  if (lane == 0) s_wred[0][warp] = locZC;
  __syncthreads();

  const float ZC = s_wred[0][0] + s_wred[0][1] + s_wred[0][2] + s_wred[0][3];
  if (!(ZC > 0.0f) || !isfinite(ZC)) {
    if (tid == 0) {
      BlkCnt[ghq] = 0u;
#if LF_SPARSE_GRID80_ADAPT_HIST
      atomicAdd(&d_adapt_long_hist[3], 1ull);
#endif
    }
    return;
  }
  const float invZC = 1.0f / ZC;

  int rk[4] = { 9999, 9999, 9999, 9999 };
  {
    const int i0 = tid, i1 = tid + 128, i2 = tid + 256, i3 = tid + 384;
    const float s0 = (i0 < NK_BLK) ? s_scores[i0] : ninf;
    const float s1 = (i1 < NK_BLK) ? s_scores[i1] : ninf;
    const float s2 = (i2 < NK_BLK) ? s_scores[i2] : ninf;
    const float s3 = (i3 < NK_BLK) ? s_scores[i3] : ninf;
    int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll 8
    for (int j = 0; j < NK_BLK; ++j) {
      const float v = s_scores[j];
      r0 += (v > s0) || (v == s0 && j < i0);
      r1 += (v > s1) || (v == s1 && j < i1);
      r2 += (v > s2) || (v == s2 && j < i2);
      r3 += (v > s3) || (v == s3 && j < i3);
    }
    if (i0 < NK_BLK) rk[0] = r0;
    if (i1 < NK_BLK) rk[1] = r1;
    if (i2 < NK_BLK) rk[2] = r2;
    if (i3 < NK_BLK) rk[3] = r3;
  }

  float g16 = 0.0f, g24 = 0.0f, g32 = 0.0f;
  float maxU16 = ninf, maxU24 = ninf, maxU32 = ninf;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int idx = tid + c * 128;
    const int r = rk[c];
    if (idx < NK_BLK) {
      if (r < 32) {
        const float wc = s_Lcov[idx];
        g32 += wc;
        if (r < 24) g24 += wc;
        if (r < 16) g16 += wc;
      }
      if (r >= 16) {
        const float bp = b_qmax[b_off + idx];
        maxU16 = fmaxf(maxU16, bp);
        if (r >= 24) maxU24 = fmaxf(maxU24, bp);
        if (r >= 32) maxU32 = fmaxf(maxU32, bp);
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    g16 += __shfl_down_sync(0xffffffffu, g16, off);
    g24 += __shfl_down_sync(0xffffffffu, g24, off);
    g32 += __shfl_down_sync(0xffffffffu, g32, off);
    maxU16 = fmaxf(maxU16, __shfl_down_sync(0xffffffffu, maxU16, off));
    maxU24 = fmaxf(maxU24, __shfl_down_sync(0xffffffffu, maxU24, off));
    maxU32 = fmaxf(maxU32, __shfl_down_sync(0xffffffffu, maxU32, off));
  }
  if (lane == 0) {
    s_wred[1][warp] = g16;
    s_wred[2][warp] = g24;
    s_wred[3][warp] = g32;
    s_wred[4][warp] = maxU16;
    s_wred[5][warp] = maxU24;
    s_wred[6][warp] = maxU32;
  }
  __syncthreads();

  if (tid == 0) {
    const float cov16 = (s_wred[1][0] + s_wred[1][1] + s_wred[1][2] + s_wred[1][3]) * invZC;
    const float cov24 = (s_wred[2][0] + s_wred[2][1] + s_wred[2][2] + s_wred[2][3]) * invZC;
    const float cov32 = (s_wred[3][0] + s_wred[3][1] + s_wred[3][2] + s_wred[3][3]) * invZC;
    const float u16 = fmaxf(fmaxf(s_wred[4][0], s_wred[4][1]), fmaxf(s_wred[4][2], s_wred[4][3]));
    const float u24 = fmaxf(fmaxf(s_wred[5][0], s_wred[5][1]), fmaxf(s_wred[5][2], s_wred[5][3]));
    const float u32 = fmaxf(fmaxf(s_wred[6][0], s_wred[6][1]), fmaxf(s_wred[6][2], s_wred[6][3]));
    const float logGap = (LF_SPARSE_GRID80_ADAPT_PEAK_GAP == 350)
        ? LOG_PEAK_GAP
        : ((LF_SPARSE_GRID80_ADAPT_PEAK_GAP >= 1000) ? 1e30f : logf((float)LF_SPARSE_GRID80_ADAPT_PEAK_GAP * 0.001f));
    int chosen = 0;
    if (cov16 >= TAU128 && u16 <= logGap) {
      chosen = LONG_ADAPT_MIN_NK;
    } else if (LONG_ADAPT_MID_NK < NK_BLK && cov24 >= TAU192 && u24 <= logGap) {
      chosen = LONG_ADAPT_MID_NK;
    } else if (LONG_ADAPT_MAX_NK < NK_BLK && cov32 >= TAU_DENSE && u32 <= logGap) {
      chosen = LONG_ADAPT_MAX_NK;
    }
    s_chosen = chosen;
    BlkCnt[ghq] = (uint8_t)chosen;
#if LF_SPARSE_GRID80_ADAPT_HIST
    const int bin = (chosen == LONG_ADAPT_MIN_NK) ? 0
                  : (chosen == LONG_ADAPT_MID_NK) ? 1
                  : (chosen == LONG_ADAPT_MAX_NK) ? 2 : 3;
    atomicAdd(&d_adapt_long_hist[bin], 1ull);
#endif
  }
  __syncthreads();

  const int chosen = s_chosen;
  if (chosen == 0) return;

  const unsigned w0 = __ballot_sync(0xffffffffu, rk[0] < chosen);
  const unsigned w1 = __ballot_sync(0xffffffffu, rk[1] < chosen);
  const unsigned w2 = __ballot_sync(0xffffffffu, rk[2] < chosen);
  const unsigned w3 = __ballot_sync(0xffffffffu, rk[3] < chosen);
  if (lane == 0) {
    s_wins[warp] = w0;
    s_wins[warp + 4] = w1;
    s_wins[warp + 8] = w2;
    s_wins[warp + 12] = w3;
  }
  __syncthreads();

  int b0 = 0, b1 = 0, b2 = 0, b3 = 0, cnt = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (warp == i) b0 = cnt;
    if (warp + 4 == i) b1 = cnt;
    if (warp + 8 == i) b2 = cnt;
    if (warp + 12 == i) b3 = cnt;
    cnt += __popc(s_wins[i]);
  }
  int32_t* out_idx = BlkIdx + ghq * LONG_ADAPT_MAX_NK;
  const unsigned bit = 1u << lane;
  if (w0 & bit) out_idx[b0 + __popc(w0 & (bit - 1u))] = tid;
  if (w1 & bit) out_idx[b1 + __popc(w1 & (bit - 1u))] = tid + 128;
  if (w2 & bit) out_idx[b2 + __popc(w2 & (bit - 1u))] = tid + 256;
  if (w3 & bit) out_idx[b3 + __popc(w3 & (bit - 1u))] = tid + 384;
#else
  (void)Q_env; (void)q_bad; (void)K_env; (void)k_bad; (void)b_qavg; (void)b_qmax;
  (void)BlkIdx; (void)BlkCnt; (void)heads; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}

// ---------------------------------------------------------------------------
// Adaptive-K Long Kernel 4: Dynamic-Slab Pure-16-bit Tensor Core Attention (BK=16, sm_80)
//   - BlkCnt in {16 (4 slabs), 24 (6 slabs), 32 (8 slabs), 0 (DENSE)}.
//   - 40 KB dynamic SMEM + 0 B static SMEM (LF_SPARSE_GRID80_SBLK_REG=1) -> 4 CTAs/SM on sm_80.
// ---------------------------------------------------------------------------
template <class OT, int HYB_EXP>
__global__ void __launch_bounds__(128, 4)
sparseFlash80AdaptLongK(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    int biasStride,
    const int32_t* __restrict__ BlkIdx,
    const uint8_t* __restrict__ BlkCnt,
    OT* __restrict__ out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* __restrict__ pvOvf) {
#if SG80_LONG_DEV
  constexpr int D = LONG_D_HEAD, RR = 2, BQ = LONG_QB, BK_SLAB = LONG_BK_SLAB;
  constexpr size_t KV_BYTES = (size_t)RR * 2 * BK_SLAB * D * 2;
  constexpr size_t B_BYTES  = (size_t)BQ * BK_SLAB * 2;
  constexpr size_t STAGE    = KV_BYTES + B_BYTES;
  static_assert(2 * STAGE == LONG_SMEM_BYTES, "exact 40 KB dynamic SMEM on sm_80");

  extern __shared__ __align__(16) unsigned char smem[];
#if !LF_SPARSE_GRID80_SBLK_REG
  __shared__ int sBlk[LONG_ADAPT_MAX_NK];
#endif

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6;
  const int tr = tid & 63;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g_mma = lane >> 2;
  const int tig = lane & 3;

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  const int h = (int)(blockIdx.y / perHead);
  const uint32_t pairIdx = (uint32_t)(perHead - 1u - (blockIdx.y % perHead));
  const uint32_t bRow = pairIdx * (uint32_t)RR;
  const int qb = (int)blockIdx.x;
  const int q0 = qb * BQ;
  if (q0 >= n) return;

  const int g = (int)(bRow / LONG_RB);
  const int nqBlk = (int)gridDim.x;
  const size_t ghq = ((size_t)g * heads + h) * nqBlk + qb;
  const int nBlk = (int)BlkCnt[ghq];
  const bool isDense = (nBlk == 0);
  const int nSlabs = isDense ? ((n + 63) >> 6) : (nBlk >> 2);

#if LF_SPARSE_GRID80_SBLK_REG
  static_assert(LONG_ADAPT_MAX_NK <= 32, "register block table requires <= 32 blocks");
  const int myBlk = (!isDense && lane < nBlk) ? BlkIdx[ghq * LONG_ADAPT_MAX_NK + lane] : 0;
  auto loadBlk = [&](int idx) -> int { return __shfl_sync(0xffffffffu, myBlk, idx); };
#else
  if (!isDense && tid < nBlk) sBlk[tid] = BlkIdx[ghq * LONG_ADAPT_MAX_NK + tid];
  __syncthreads();
  auto loadBlk = [&](int idx) -> int { return sBlk[idx]; };
#endif

  uint32_t rl = bRow + (uint32_t)rg;
  if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);

  const int Wd = heads * D;
  const half* base = qkvg + (size_t)rl * rowStride + (size_t)h * D;
  const half* bHead = bias + (size_t)h * n * biasStride;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  const int kvRow0 = tr >> 2;
  const int kvCol0 = (tr & 3) * 8;
  const int bQi0 = tid >> 3;
  const int bKb = tid & 7;
  const bool bOk0 = (q0 + bQi0) < n;
  const bool bOk1 = (q0 + bQi0 + 16) < n;
  const bool warpLive = (q0 + warp * 16) < n;

  auto issueSlab = [&](int slab, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvBase = smBase + stOff + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = kvRow0 + k * 16;
      const int phys = isDense ? (slab * 64 + row) : (loadBlk(slab * 4 + k) * LONG_BK + kvRow0);
      const bool ok = phys < n;
      const half* p = ok ? (base + (size_t)phys * posStride + Wd + kvCol0) : base;
      const uint32_t dstK = kvBase + (uint32_t)(sgLongKvSwizzle(row, kvCol0) * 2);
      sgLongCp16z(dstK, p, ok);
      sgLongCp16z(dstK + (uint32_t)(BK_SLAB * D * 2), ok ? (p + Wd) : base, ok);
    }
    const int physK0 = isDense
        ? (slab * 64 + (bKb << 3))
        : (loadBlk(slab * 4 + (bKb >> 1)) * LONG_BK + ((bKb & 1) << 3));
    const bool kbOk = physK0 < n;
    const uint32_t bSm0 = smBase + stOff + (uint32_t)KV_BYTES +
                          (uint32_t)((bQi0 * 64 + ((bKb ^ (bQi0 & 7)) << 3)) * 2);
    const half* bPtr0 = (bOk0 && kbOk) ? (bHead + (size_t)(q0 + bQi0) * biasStride + physK0) : bHead;
    const half* bPtr1 = (bOk1 && kbOk) ? (bHead + (size_t)(q0 + bQi0 + 16) * biasStride + physK0) : bHead;
    sgLongCp16z(bSm0, bPtr0, bOk0 && kbOk);
    sgLongCp16z(bSm0 + (uint32_t)(16 * 64 * 2), bPtr1, bOk1 && kbOk);
    sgLongCpCommit();
  };

  issueSlab(0, 0);

  uint32_t qa[2][4];
  {
    half* Qs = reinterpret_cast<half*>(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const int i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Qs + sgLongKvSwizzle(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * 1.4426950408889634f);
    const int qr = warp * 16 + (lane & 15);
    sgLongLdsm4(qa[0], (uint32_t)__cvta_generic_to_shared(Qs + sgLongKvSwizzle(qr, (lane >> 4) * 8)));
    sgLongLdsm4(qa[1], (uint32_t)__cvta_generic_to_shared(Qs + sgLongKvSwizzle(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qa[ks][e] = sgLongAsU32(__hmul2(sgLongAsH2(qa[ks][e]), hsc));
      }
    }
  }

  uint32_t o[4][2] = {};
  uint32_t lsH0 = 0u, lsH1 = 0u;
  __half2 mxh = sgLongAsH2(0xFC00FC00u);
  const __half2 h8 = __float2half2_rn(8.0f);

  auto computeSlab = [&](int slab, int st, bool isFirst) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
    const uint32_t V = K + (uint32_t)(BK_SLAB * D * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;

    uint32_t sh[8][2];
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t r4[4];
      sgLongLdsm4(r4, B + (uint32_t)((brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3)) * 2));
      sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }

    const uint32_t kLaneOff = (uint32_t)(sgLongKvSwizzle(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kbReg[2][4];
    sgLongLdsm4(kbReg[0], K + kLaneOff);

    if (((n & 15) != 0) || (isDense && (slab == nSlabs - 1) && ((n & 63) != 0))) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int phys0 = (isDense
            ? (slab * 64 + (nt << 3))
            : (loadBlk(slab * 4 + (nt >> 1)) * LONG_BK + ((nt & 1) << 3))) + tig * 2;
        if (phys0 >= n) {
          sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
        } else if (phys0 + 1 >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 8) sgLongLdsm4(kbReg[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
      sgLongMma16816h(sh[nt], qa[0], kbReg[cur][0], kbReg[cur][1]);
      sgLongMma16816h(sh[nt], qa[1], kbReg[cur][2], kbReg[cur][3]);
    }

    __half2 x0 = sgLongAsH2(sh[0][0]), x1 = sgLongAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
      x0 = __hmax2_nan(x0, sgLongAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, sgLongAsH2(sh[nt][1]));
    }
    uint32_t m = sgLongAsU32(__hmax2_nan(sgLongAsH2(__byte_perm(sgLongAsU32(x0), sgLongAsU32(x1), 0x5410u)),
                                         sgLongAsH2(__byte_perm(sgLongAsU32(x0), sgLongAsU32(x1), 0x7632u))));
    m = sgLongAsU32(__hmax2_nan(sgLongAsH2(m), sgLongAsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
    m = sgLongAsU32(__hmax2_nan(sgLongAsH2(m), sgLongAsH2(__shfl_xor_sync(0xffffffffu, m, 2))));

    uint32_t vb[2][4];
    sgLongLdsm4t(vb[0], V + (uint32_t)(sgLongKvSwizzle(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    const __half2 nm = __hmax2_nan(mxh, sgLongAsH2(m));
    const uint32_t nmRaw = sgLongAsU32(nm);
    const uint32_t nmSafeU =
        (((nmRaw & 0xFFFFu) == 0xFC00u) ? 0u : (nmRaw & 0xFFFFu)) |
        (((nmRaw & 0xFFFF0000u) == 0xFC000000u) ? 0u : (nmRaw & 0xFFFF0000u));
    if (!isFirst && __any_sync(0xffffffffu, sgLongAsU32(__hgt2(nm, mxh)) != 0u)) {
      const uint32_t sc2 = sgLongEx2h2(sgLongAsU32(__hsub2(mxh, sgLongAsH2(nmSafeU))));
      const __half2 hc0 = sgLongAsH2(__byte_perm(sc2, sc2, 0x1010u));
      const __half2 hc1 = sgLongAsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o[et][0] = sgLongAsU32(__hmul2(sgLongAsH2(o[et][0]), hc0));
        o[et][1] = sgLongAsU32(__hmul2(sgLongAsH2(o[et][1]), hc1));
      }
      lsH0 = sgLongAsU32(__hmul2(sgLongAsH2(lsH0), hc0));
      lsH1 = sgLongAsU32(__hmul2(sgLongAsH2(lsH1), hc1));
    }
    mxh = nm;

    const __half2 hm0 = sgLongAsH2(__byte_perm(nmSafeU, nmSafeU, 0x1010u));
    const __half2 hm1 = sgLongAsH2(__byte_perm(nmSafeU, nmSafeU, 0x3232u));

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[4];
      pa[0] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t][0]),     hm0), h8)));
      pa[1] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t][1]),     hm1), h8)));
      if constexpr (HYB_EXP >= 2) {
        pa[2] = sgLongEx2FmaM8(sgLongAsU32(__hsub2(sgLongAsH2(sh[2 * t + 1][0]), hm0)));
      } else {
        pa[2] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t + 1][0]), hm0), h8)));
      }
      if constexpr (HYB_EXP >= 1) {
        pa[3] = sgLongEx2FmaM8(sgLongAsU32(__hsub2(sgLongAsH2(sh[2 * t + 1][1]), hm1)));
      } else {
        pa[3] = sgLongEx2h2(sgLongAsU32(__hsub2(__hsub2(sgLongAsH2(sh[2 * t + 1][1]), hm1), h8)));
      }
      sgLongLdsm4t(vb[1], V + (uint32_t)(sgLongKvSwizzle(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
      sgLongMma16816h(o[0], pa, vb[0][0], vb[0][1]);
      sgLongMma16816h(o[1], pa, vb[0][2], vb[0][3]);
      if (t + 1 < 4) {
        sgLongLdsm4t(vb[0], V + (uint32_t)(sgLongKvSwizzle((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      }
      sgLongMmaPairAccLsum(o[2], o[3], lsH0, lsH1, pa, vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
    }
  };

  for (int slab = 0; slab < nSlabs; ++slab) {
    const int st = slab & 1;
    sgLongCpWait<0>(); __syncthreads();
    if (slab + 1 < nSlabs) {
      issueSlab(slab + 1, st ^ 1);
    } else {
      const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int qr = kvRow0 + k * 16;
        const bool ok = (q0 + qr) < n;
        const half* gPtr = ok ? (base + (size_t)(q0 + qr) * posStride + 3 * Wd + kvCol0) : base;
        sgLongCp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2), gPtr, ok);
      }
      sgLongCpCommit();
    }
    if (warpLive) computeSlab(slab, st, slab == 0);
  }
  sgLongCpWait<0>(); __syncthreads();

  const uint32_t rl_ep = bRow + (uint32_t)rg;
  if (!warpLive || (size_t)rl_ep >= rowsTotal) return;

  const half* G = reinterpret_cast<const half*>(smem + (size_t)(nSlabs & 1) * STAGE) + (size_t)rg * BQ * D;
  uint16_t* Ys = reinterpret_cast<uint16_t*>(smem + (size_t)((nSlabs - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 16 * (D + 8);

  const float2 f0 = __half22float2(sgLongAsH2(lsH0));
  const float2 f1 = __half22float2(sgLongAsH2(lsH1));
  float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float inv0 = 1.0f / s0, inv1 = 1.0f / s1;
  const int r0 = warp * 16 + g_mma, r1 = r0 + 8;

#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 o0 = __half22float2(sgLongAsH2(o[et][0]));
    const float2 o1 = __half22float2(sgLongAsH2(o[et][1]));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    const float y00 = o0.x * inv0 * sgLongSigmH(a.x), y01 = o0.y * inv0 * sgLongSigmH(a.y);
    const float y10 = o1.x * inv1 * sgLongSigmH(b2.x), y11 = o1.y * inv1 * sgLongSigmH(b2.y);
    if constexpr (std::is_same_v<OT, half>) {
      *reinterpret_cast<half2*>(Ys + g_mma * (D + 8) + e) = __floats2half2_rn(y00, y01);
      *reinterpret_cast<half2*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
    } else {
      *reinterpret_cast<__nv_bfloat162*>(Ys + g_mma * (D + 8) + e) = __floats2bfloat162_rn(y00, y01);
      *reinterpret_cast<__nv_bfloat162*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
    }
  }
  __syncwarp();

  uint32_t bad = 0u;
#pragma unroll
  for (int rowOff = 0; rowOff < 16; rowOff += 8) {
    const int r = rowOff + (lane >> 2);
    const int c = (lane & 3) * 8;
    const int i = q0 + warp * 16 + r;
    if (i < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      if constexpr (std::is_same_v<OT, half>) {
        bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
               ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
               ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
               ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
      } else {
        bad |= ((v.x & 0x7F80u) == 0x7F80u) | ((v.x & 0x7F800000u) == 0x7F800000u) |
               ((v.y & 0x7F80u) == 0x7F80u) | ((v.y & 0x7F800000u) == 0x7F800000u) |
               ((v.z & 0x7F80u) == 0x7F80u) | ((v.z & 0x7F800000u) == 0x7F800000u) |
               ((v.w & 0x7F80u) == 0x7F80u) | ((v.w & 0x7F800000u) == 0x7F800000u);
      }
      *reinterpret_cast<uint4*>(out + (size_t)rl_ep * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c) = v;
    }
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && pvOvf) {
    atomicExch(pvOvf, 1u);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)BlkIdx; (void)BlkCnt; (void)out;
  (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
#endif
}

template <class OT>
inline bool launchWideAdaptLongImpl(const half* qkvg, const half* bias, int stride, OT* out,
                                    int n, int heads, size_t rows, float scale, bool trOut,
                                    void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                                    const WideBiasReuse* reuse) {
  if (!bias || !metaBuf || heads != LONG_HEADS || rows == 0 || rows > (size_t)INT_MAX) return false;
  if (!longIsNInRange(n) || !longStrideOk(n, stride)) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out | (uintptr_t)metaBuf) & 15) != 0) return false;

  const int nqBlk = longNqBlk(n);
  const int nkBlk = longNkBlk(n);
  if (nkBlk > LONG_MAX_NK_BLK) return false;

  const size_t Wd = (size_t)heads * LONG_D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)n * posStride;
  const size_t outRowStride = trOut ? Wd : (size_t)n * Wd;
  const size_t outPosStride = trOut ? rows * Wd : Wd;
  if ((rowStride & 7) != 0 || (posStride & 7) != 0 || (outRowStride & 7) != 0 || (outPosStride & 7) != 0) return false;

  const int B = (int)rows;
  const int G = (B + LONG_RB - 1) / LONG_RB;
  const bool retained = LF_SPARSE_GRID80_WIDE_REUSE_BIAS &&
                        reuse && reuse->storage == metaBuf && reuse->capacity >= rows;
  const size_t metaRows = retained ? reuse->capacity : rows;
  const MetaLayout m = layoutWideAdaptLong(n, metaRows, heads);
  char* base = static_cast<char*>(metaBuf);
  half* Q_env = reinterpret_cast<half*>(base + m.offQblk);
  uint8_t* q_bad = reinterpret_cast<uint8_t*>(base + m.offQrad);
  half* K_env = reinterpret_cast<half*>(base + m.offKblk);
  uint8_t* k_bad = reinterpret_cast<uint8_t*>(base + m.offKrad);
  float* b_qavg = reinterpret_cast<float*>(base + m.offBlse);
  float* b_qmax = reinterpret_cast<float*>(base + m.offBmean);
  uint8_t* BlkCnt = reinterpret_cast<uint8_t*>(base + m.offBpm);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

  wide_adapt_pool_qk_long_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      qkvg, Q_env, q_bad, K_env, k_bad, B, n, heads, nqBlk, nkBlk);
  if (!retained || !reuse->ready) {
    wide_adapt_agg_bias_long_k<<<dim3((unsigned)nqBlk, (unsigned)heads), 128, 0, stream>>>(
        bias, b_qavg, b_qmax, n, stride, nqBlk, nkBlk);
  }
  wide_adapt_topk_long_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      Q_env, q_bad, K_env, k_bad, b_qavg, b_qmax, BlkIdx, BlkCnt, heads, nqBlk, nkBlk, scale);
#if LF_SPARSE_GRID80_ADAPT_HIST
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
    armAdaptLongHist();
  }
#endif

  size_t per = (size_t)(65535 / heads) * 2;
  per &= ~(size_t)(LONG_RB - 1);
  if (per == 0) per = LONG_RB;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const size_t gOffCnt = (at / LONG_RB) * (size_t)heads * nqBlk;
    const size_t gOffIdx = gOffCnt * LONG_ADAPT_MAX_NK;
    const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
    if constexpr (std::is_same_v<OT, half>) {
      sparseFlash80AdaptLongK<half, LONG_HYB_EXP><<<grid, 128, LONG_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOffIdx, BlkCnt + gOffCnt, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    } else {
      sparseFlash80AdaptLongK<__nv_bfloat16, LONG_HYB_EXP><<<grid, 128, LONG_SMEM_BYTES, stream>>>(
          qkvg + at * rowStride, bias, stride, BlkIdx + gOffIdx, BlkCnt + gOffCnt, out + at * outRowStride,
          n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
    }
  }
  return true;
}
#endif  // LF_SPARSE_GRID80_ADAPTIVE

template <class OT>
inline bool launchWideLongImpl(const half* qkvg, const half* bias, int stride, OT* out,
                               int n, int heads, size_t rows, float scale, bool trOut,
                               void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                               const WideBiasReuse* reuse) {
#if LF_SPARSE_GRID80_ADAPTIVE
  if (WIDE_LONG_ADAPT_ON) {
    return launchWideAdaptLongImpl<OT>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
  }
#endif
  return launchWideLongForK<OT, LONG_NK_KEEP>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
}

}  // namespace
#endif  // LF_SPARSE_GRID80_WIDE_SM80

bool wideLongReady() {
#if LF_SPARSE_GRID80_WIDE_SM80
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> devState[64];
  static std::once_flag initFlag;
  std::call_once(initFlag, [] {
    for (int i = 0; i < 64; ++i) devState[i].store(-1, std::memory_order_relaxed);
  });
  if (dev < 64) {
    const int cached = devState[dev].load(std::memory_order_acquire);
    if (cached >= 0) return cached != 0;
  }
  int major = -1, minor = -1, maxSmemOptIn = 0, perSm = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  const int cc = major * 10 + minor;
  if (cc != 80 || (size_t)maxSmemOptIn < LONG_SMEM_BYTES || (size_t)perSm < 2 * LONG_SMEM_BYTES) {
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes aH{}, aB{}, aP{}, aA{}, aT{};
  const bool ok =
      cudaFuncGetAttributes(&aH, sparseFlash80LongK<half, LONG_NK_KEEP, LONG_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aB, sparseFlash80LongK<__nv_bfloat16, LONG_NK_KEEP, LONG_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aP, wide_pool_qk_long_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aA, wide_agg_bias_long_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aT, wide_topk_long_k<LONG_NK_KEEP>) == cudaSuccess &&
      wideLongImage(aH) && wideLongImage(aB) && wideLongImage(aP) && wideLongImage(aA) && wideLongImage(aT);
  if (!ok) {
    (void)cudaGetLastError();
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  const bool setOk =
      cudaFuncSetAttribute(sparseFlash80LongK<half, LONG_NK_KEEP, LONG_HYB_EXP>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LONG_SMEM_BYTES) == cudaSuccess &&
      cudaFuncSetAttribute(sparseFlash80LongK<__nv_bfloat16, LONG_NK_KEEP, LONG_HYB_EXP>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LONG_SMEM_BYTES) == cudaSuccess;
  if (!setOk) {
    (void)cudaGetLastError();
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  if (dev < 64) devState[dev].store(1, std::memory_order_release);
  return true;
#else
  return false;
#endif
}

bool wideAdaptLongReady() {
#if LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_ADAPTIVE
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static std::atomic<int> devState[64];
  static std::once_flag initFlag;
  std::call_once(initFlag, [] {
    for (int i = 0; i < 64; ++i) devState[i].store(-1, std::memory_order_relaxed);
  });
  if (dev < 64) {
    const int cached = devState[dev].load(std::memory_order_acquire);
    if (cached >= 0) return cached != 0;
  }
  int major = -1, minor = -1, maxSmemOptIn = 0, perSm = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  const int cc = major * 10 + minor;
  if (cc != 80 || (size_t)maxSmemOptIn < LONG_SMEM_BYTES || (size_t)perSm < 2 * LONG_SMEM_BYTES) {
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes aH{}, aB{}, aP{}, aA{}, aT{};
  const bool ok =
      cudaFuncGetAttributes(&aH, sparseFlash80AdaptLongK<half, LONG_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aB, sparseFlash80AdaptLongK<__nv_bfloat16, LONG_HYB_EXP>) == cudaSuccess &&
      cudaFuncGetAttributes(&aP, wide_adapt_pool_qk_long_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aA, wide_adapt_agg_bias_long_k) == cudaSuccess &&
      cudaFuncGetAttributes(&aT, wide_adapt_topk_long_k) == cudaSuccess &&
      wideLongImage(aH) && wideLongImage(aB) && wideLongImage(aP) && wideLongImage(aA) && wideLongImage(aT);
  if (!ok) {
    (void)cudaGetLastError();
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
  const bool setOk =
      cudaFuncSetAttribute(sparseFlash80AdaptLongK<half, LONG_HYB_EXP>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LONG_SMEM_BYTES) == cudaSuccess &&
      cudaFuncSetAttribute(sparseFlash80AdaptLongK<__nv_bfloat16, LONG_HYB_EXP>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LONG_SMEM_BYTES) == cudaSuccess;
  if (!setOk) {
    (void)cudaGetLastError();
    if (dev < 64) devState[dev].store(0, std::memory_order_release);
    return false;
  }
#if LF_SPARSE_GRID80_ADAPT_HIST
  armAdaptLongHist();
#endif
  if (dev < 64) devState[dev].store(1, std::memory_order_release);
  return true;
#else
  return false;
#endif
}

bool launchWideLongF16(const half* qkvg, const half* bias, int stride, half* out,
                       int n, int heads, size_t rows, float scale, bool trOut,
                       void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse) {
#if LF_SPARSE_GRID80_WIDE_SM80
  return launchWideLongImpl<half>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
#else
  (void)qkvg; (void)bias; (void)stride; (void)out; (void)n; (void)heads; (void)rows;
  (void)scale; (void)trOut; (void)metaBuf; (void)pvOvf; (void)stream; (void)reuse;
  return false;
#endif
}

bool launchWideLongBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                        int n, int heads, size_t rows, float scale, bool trOut,
                        void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse) {
#if LF_SPARSE_GRID80_WIDE_SM80
  return launchWideLongImpl<__nv_bfloat16>(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
#else
  (void)qkvg; (void)bias; (void)stride; (void)out; (void)n; (void)heads; (void)rows;
  (void)scale; (void)trOut; (void)metaBuf; (void)pvOvf; (void)stream; (void)reuse;
  return false;
#endif
}

}  // namespace sparsegrid80

#endif  // LF_SPARSE_GRID80 && LF_SPARSE_GRID80_LONG
