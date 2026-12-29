// sparsegrid80_s32_tu.cu - Standalone TU for CuBeans-evolved sm_86 4-CTA/SM Wide Sparse Grid Attention
// and register-only 4-lane Q/K pooler + 4-QB-tiled warp-bsearch Top-K selector.
//
// Gated strictly behind LF_SPARSE_GRID80_WIDE_S32 (default 0: compiles to empty stubs when off).
// Bean v0.5.3 spec: af3/src/bean/sg80_wide_s32.bean

#include "sparsegrid80.h"
#include "sparsegrid80_s32.h"
#include <atomic>
#include <cstring>
#include <mutex>
#include <type_traits>

#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_S32

namespace sparsegrid80_s32 {
namespace {

using sparsegrid80::BK;
using sparsegrid80::D_HEAD;
using sparsegrid80::MAX_NK_BLK;
using sparsegrid80::WIDE_QB;
using sparsegrid80::WIDE_RB;

constexpr float C_ENV = 0.45f;
constexpr float W_LSE = 1.0f;
constexpr float W_PM  = 3.0f;
constexpr float W_BM  = 0.35f;

constexpr size_t WIDE_S32_KV_BYTES = (size_t)2 * 2 * 32 * D_HEAD * 2;  //  8,192 B (RR=2, K+V, BK_SLAB=32, D=32)
constexpr size_t WIDE_S32_B_BYTES  = (size_t)WIDE_QB * 32 * 2;         //  2,048 B (BQ=32, BK_SLAB=32)
constexpr size_t WIDE_S32_STAGE    = WIDE_S32_KV_BYTES + WIDE_S32_B_BYTES;  // 10,240 B
constexpr size_t WIDE_S32_SMEM     = 2 * WIDE_S32_STAGE;               // 20,480 B -> 4 CTAs/SM on 100 KB sm_86

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 890)
#define SG80_S32_DEV 1
#else
#define SG80_S32_DEV 0
#endif

#if SG80_S32_DEV
__device__ __forceinline__ size_t k_mean_offset(int gh, int NK_BLK, int kb, int d) {
  return (((size_t)gh * 8 + (d >> 2)) * NK_BLK + kb) * 4 + (d & 3);
}

__device__ __forceinline__ __half2 sgAsH2(uint32_t u) {
  __half2 h;
  std::memcpy(&h, &u, sizeof(h));
  return h;
}

__device__ __forceinline__ uint32_t sgAsU32(__half2 h) {
  uint32_t u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ int sgKvSwizzle(int r, int c) {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

__device__ __forceinline__ void sgCp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void sgStZero16(uint32_t dst) {
  asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};" :: "r"(dst) : "memory");
}

__device__ __forceinline__ void sgCp16z(uint32_t dst, const void* src, bool ok) {
  if (ok) {
    sgCp16(dst, src);
  } else {
    sgStZero16(dst);
  }
}

__device__ __forceinline__ void sgCpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void sgCpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void sgLdsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void sgLdsm4t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void sgMma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sgMmaPairAccLsum(
    uint32_t* o0, uint32_t* o1, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  sgMma16816h(o0, pa, b0, b1);
  sgMma16816h(o1, pa, b2, b3);
  ls0 = sgAsU32(__hadd2(sgAsH2(ls0), __hadd2(sgAsH2(pa[0]), sgAsH2(pa[2]))));
  ls1 = sgAsU32(__hadd2(sgAsH2(ls1), __hadd2(sgAsH2(pa[1]), sgAsH2(pa[3]))));
}

__device__ __forceinline__ uint32_t sgEx2h2(uint32_t d) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(d));
  return r;
}

__device__ __forceinline__ uint32_t sgEx2FmaM8(uint32_t d) {
  const __half2 u = __hmax2_nan(sgAsH2(d), sgAsH2(0xCB80CB80u));
  const __half2 magic = sgAsH2(0x640F640Fu);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(sgAsH2(0x13B013B0u), f, sgAsH2(0x198C198Cu));
  p = __hfma2(p, f, sgAsH2(0x1C001C00u));
  const uint32_t exp2n = (sgAsU32(t) & 0x001F001Fu) << 10;
  return sgAsU32(__hmul2(p, sgAsH2(exp2n)));
}

__device__ __forceinline__ float sgSigmH(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  return __frcp_rn(1.0f + e);
}
#endif

// ---------------------------------------------------------------------------
// Kernel 1: Register-Only 4-Lane/Token Vectorized Q/K Pooler (4.54x vs wide_pool_qk_k)
//   - 4 lanes/token x 8 channels/lane via 128-bit uint4 __ldg loads (full MLP, 544 B SMEM).
//   - Unconditional full-warp shuffles (100% partial-tail safe for any N, B, heads in [4..16]).
//   - Preserves exact NaN/Inf propagation to q_mean/q_rad/k_mean/k_rad.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
wide_pool_qk_s32_k(
    const half* __restrict__ qkvg,
    float* __restrict__ q_mean_out,
    float* __restrict__ q_rad_out,
    float* __restrict__ k_mean_out,
    float* __restrict__ k_rad_out,
    int B, int N, int heads, int NQ_BLK, int NK_BLK) {
#if SG80_S32_DEV
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int tLane = lane >> 2;  // 0..7 (token in BK=8)
  const int g4 = lane & 3;      // 0..3 (8-channel group)
  const int c0 = g4 * 8;
  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * WIDE_RB;
  const int b1 = min(B, b0 + WIDE_RB);
  const int kb = qb * 4 + warp;
  const int k0 = kb * BK;
  const int k1 = min(N, k0 + BK);
  const int nTok = (k0 < N) ? (k1 - k0) : 0;
  const int nRows = (b1 - b0 + 1) >> 1;
  const int nSamples = nRows * nTok;

  const size_t Wd = (size_t)heads * D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)N * posStride;

  __shared__ float sQsum[4][32];
  __shared__ float sQrad[4];
  __shared__ int sQcnt[4];

  uint4 qReg[4], kReg[4];
  const bool tOk = (tLane < nTok);
  const int kPhys = tOk ? (k0 + tLane) : 0;

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const bool ok = (r < nRows) && tOk;
    if (ok) {
      const int b = b0 + r * 2;
      const half* p = qkvg + (size_t)b * rowStride + (size_t)kPhys * posStride + (size_t)h * D_HEAD + c0;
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

  float mk[8];
  const float invKw = !(kWsum <= 1e-8f) ? (1.0f / kWsum) : 0.0f;
#pragma unroll
  for (int c = 0; c < 8; ++c) mk[c] = kAcc[c] * invKw;

  if (nSamples > 0 && tLane == 0) {
    *reinterpret_cast<float4*>(k_mean_out + k_mean_offset(gh, NK_BLK, kb, c0)) =
        make_float4(mk[0], mk[1], mk[2], mk[3]);
    *reinterpret_cast<float4*>(k_mean_out + k_mean_offset(gh, NK_BLK, kb, c0 + 4)) =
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
  if (nSamples > 0 && lane == 0) k_rad_out[(size_t)gh * NK_BLK + kb] = kRad / (float)nSamples;

  if (tLane == 0) {
#pragma unroll
    for (int c = 0; c < 8; ++c) sQsum[warp][c0 + c] = qAcc[c];
  }
  if (lane == 0) sQcnt[warp] = nSamples;
  __syncthreads();

  const int totalCnt = sQcnt[0] + sQcnt[1] + sQcnt[2] + sQcnt[3];
  const float invTot = (totalCnt > 0) ? (1.0f / (float)totalCnt) : 0.0f;
  float mq[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    mq[c] = (sQsum[0][c0 + c] + sQsum[1][c0 + c] + sQsum[2][c0 + c] + sQsum[3][c0 + c]) * invTot;
  }
  if (warp == 0 && tLane == 0) {
    float* qOut = q_mean_out + ((size_t)gh * NQ_BLK + qb) * D_HEAD + c0;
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
#else
  (void)qkvg; (void)q_mean_out; (void)q_rad_out; (void)k_mean_out; (void)k_rad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: 4-QB-Tiled Warp-Binary-Search Top-K Selector (3.35x vs wide_topk_k)
//   - Loads K_blk ONCE per 4 query blocks (4x less K_blk HBM traffic).
//   - Scalar dot0..dot3 + unroll-1 over d=0..7 -> 0 B stack frame, 0 B spills, 68 regs.
//   - Exact IEEE-754 order-preserving uint32 binary search with NaN->+Inf priority,
//     -0.0f canonicalization, and lowest-index tie breaking for all NK_BLK <= 512.
// ---------------------------------------------------------------------------
template <int NK_KEEP_T>
__global__ void __launch_bounds__(128, 4)
wide_topk_s32_k(
    const float* __restrict__ Q_blk,
    const float* __restrict__ q_rad,
    const float* __restrict__ K_blk,
    const float* __restrict__ k_rad,
    const float* __restrict__ b_lse,
    const float* __restrict__ b_mean,
    const float* __restrict__ b_pmass,
    int32_t* __restrict__ BlkIdx,
    int heads, int NQ_BLK, int NK_BLK, float scale) {
#if SG80_S32_DEV
  const int qb0 = (int)blockIdx.x * 4;
  const int gh = (int)blockIdx.y;
  const int h = gh % heads;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float4 s_q4[4][8];
  __shared__ float s_qr[4];
  __shared__ uint32_t s_ord[4][MAX_NK_BLK];

  if (tid < 32) {
    const int qbi = tid >> 3;
    const int d4 = tid & 7;
    const int qb = qb0 + qbi;
    s_q4[qbi][d4] = (qb < NQ_BLK)
        ? reinterpret_cast<const float4*>(Q_blk + ((size_t)gh * NQ_BLK + qb) * D_HEAD)[d4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if (tid < 4) {
    const int qb = qb0 + tid;
    s_qr[tid] = (qb < NQ_BLK) ? q_rad[(size_t)gh * NQ_BLK + qb] : 0.0f;
  }
  __syncthreads();

  const float4* k_base4 = reinterpret_cast<const float4*>(K_blk + (size_t)gh * NK_BLK * D_HEAD);
  const float* kr_base = k_rad + (size_t)gh * NK_BLK;
  const float qr0 = s_qr[0], qr1 = s_qr[1], qr2 = s_qr[2], qr3 = s_qr[3];

  auto storeOrd = [&](int qbi, float dot, float qr, float kr, int kb) {
    const int qb = qb0 + qbi;
    if (qb < NQ_BLK) {
      const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
      const float bm = b_mean[b_off];
      float sc = (dot + C_ENV * qr * kr) * scale
               + W_LSE * b_lse[b_off]
               + W_PM * b_pmass[b_off]
               + W_BM * (bm > 0.0f ? bm : 0.0f);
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
// Kernel 3: CuBeans-Evolved sm_86 4-CTA/SM Indirect-Gather Sparse Flash Attention (1.30x on sm_86)
//   - BK_SLAB=32, RR=2, BQ=32, 2-stage cp.async.cg -> 20,480 B SMEM -> 4 CTAs/SM = 16 warps/SM on 100 KB sm_86.
//   - Zero PairBias_sel HBM materialization, exact partial-tail masking, bitwise FP16/BF16 non-finite pvOvf.
//   - 86 regs/thread, 0 B stack frame, 0 B spills.
// ---------------------------------------------------------------------------
template <class OT, int NK_KEEP_T, int HYB_EXP>
__global__ void __launch_bounds__(128, 4)
sparseFlash80S32K(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    int biasStride,
    const int32_t* __restrict__ BlkIdx,
    OT* __restrict__ out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* __restrict__ pvOvf) {
#if SG80_S32_DEV
  static_assert((NK_KEEP_T % 4) == 0 && NK_KEEP_T >= 8 && NK_KEEP_T <= 32,
                "NK_KEEP_T must be a multiple of 4 in [8, 32]");
  constexpr int D = 32, RR = 2, BQ = WIDE_QB, BK_SLAB = 32, SLABS = NK_KEEP_T / 4;
  constexpr size_t KV_BYTES = WIDE_S32_KV_BYTES;
  constexpr size_t STAGE = WIDE_S32_STAGE;
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "Q/Gate staging fits in idle stage");
  static_assert((size_t)4 * 16 * (D + 8) * 2 <= STAGE, "output staging fits in idle stage");

  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int sBlk[NK_KEEP_T];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6;
  const int tr = tid & 63;
  const int warp = tr >> 5;
  const int lane = tid & 31;
  const int g_mma = lane >> 2;
  const int tig = lane & 3;

  const unsigned perHead = (unsigned)((rowsTotal + RR - 1) / RR);
  const int h = (int)(blockIdx.y / perHead);
  const uint32_t bRow = (uint32_t)(blockIdx.y % perHead) * (uint32_t)RR;
  const int qb = (int)blockIdx.x;
  const int q0 = qb * BQ;
  if (q0 >= n) return;

  const int g = (int)(bRow / WIDE_RB);
  const int nqBlk = (int)gridDim.x;
  if (tid < NK_KEEP_T) {
    sBlk[tid] = BlkIdx[(((size_t)g * heads + h) * nqBlk + qb) * NK_KEEP_T + tid];
  }
  __syncthreads();

  uint32_t rl = bRow + (uint32_t)rg;
  if ((size_t)rl >= rowsTotal) rl = (uint32_t)(rowsTotal - 1);

  const int Wd = heads * D;
  const half* base = qkvg + (size_t)rl * rowStride + (size_t)h * D;
  const half* bHead = bias + (size_t)h * n * biasStride;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  const int kvRow0 = tr >> 2;        // 0..15
  const int kvCol0 = (tr & 3) * 8;   // 0, 8, 16, 24
  const int bQi = tid >> 2;          // 0..31
  const int bKb = tid & 3;           // 0..3
  const bool bOk = (q0 + bQi) < n;
  const bool warpLive = (q0 + warp * 16) < n;

  auto issueSlab = [&](int slab, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const uint32_t kvBase = smBase + stOff + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int row = kvRow0 + k * 16;
      const int phys = sBlk[slab * 4 + (row >> 3)] * 8 + (row & 7);
      const bool ok = phys < n;
      const half* p = ok ? (base + (size_t)phys * posStride + Wd + kvCol0) : base;
      const uint32_t dstK = kvBase + (uint32_t)(sgKvSwizzle(row, kvCol0) * 2);
      sgCp16z(dstK, p, ok);
      sgCp16z(dstK + (uint32_t)(BK_SLAB * D * 2), ok ? (p + Wd) : base, ok);
    }
    const int physK0 = sBlk[slab * 4 + bKb] * 8;
    const uint32_t bSm = smBase + stOff + (uint32_t)KV_BYTES + (uint32_t)((bQi * 32 + ((bKb ^ (bQi & 3)) << 3)) * 2);
    const half* bPtr = bOk ? (bHead + (size_t)(q0 + bQi) * biasStride + physK0) : bHead;
    sgCp16z(bSm, bPtr, bOk);
    sgCpCommit();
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
      *reinterpret_cast<uint4*>(Qs + sgKvSwizzle(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * 1.4426950408889634f);
    const int qr = warp * 16 + (lane & 15);
    sgLdsm4(qa[0], (uint32_t)__cvta_generic_to_shared(Qs + sgKvSwizzle(qr, (lane >> 4) * 8)));
    sgLdsm4(qa[1], (uint32_t)__cvta_generic_to_shared(Qs + sgKvSwizzle(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qa[ks][e] = sgAsU32(__hmul2(sgAsH2(qa[ks][e]), hsc));
      }
    }
  }

  uint32_t o[4][2] = {};
  uint32_t lsH0 = 0u, lsH1 = 0u;
  __half2 mxh = sgAsH2(0xFBFFFBFFu);
  const __half2 h8 = __float2half2_rn(8.0f);

  auto computeSlab = [&](int slab, int st, bool isFirst) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK_SLAB * D * 2);
    const uint32_t V = K + (uint32_t)(BK_SLAB * D * 2);
    const uint32_t B = stBase + (uint32_t)KV_BYTES;

    uint32_t sh[4][2];
    const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int nt = 0; nt < 4; nt += 2) {
      uint32_t r4[4];
      sgLdsm4(r4, B + (uint32_t)((brow * 32 + (((nt + (lane >> 4)) ^ (brow & 3)) << 3)) * 2));
      sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }

    const uint32_t kLaneOff = (uint32_t)(sgKvSwizzle(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kb[2][4];
    sgLdsm4(kb[0], K + kLaneOff);

    if ((n & 7) != 0) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int phys0 = sBlk[slab * 4 + nt] * 8 + tig * 2;
        if (phys0 >= n) {
          sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u;
        } else if (phys0 + 1 >= n) {
          sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
          sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
        }
      }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) sgLdsm4(kb[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
      sgMma16816h(sh[nt], qa[0], kb[cur][0], kb[cur][1]);
      sgMma16816h(sh[nt], qa[1], kb[cur][2], kb[cur][3]);
    }

    __half2 x0 = sgAsH2(sh[0][0]), x1 = sgAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 4; ++nt) {
      x0 = __hmax2_nan(x0, sgAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, sgAsH2(sh[nt][1]));
    }
    uint32_t m = sgAsU32(__hmax2_nan(sgAsH2(__byte_perm(sgAsU32(x0), sgAsU32(x1), 0x5410u)),
                                     sgAsH2(__byte_perm(sgAsU32(x0), sgAsU32(x1), 0x7632u))));
    m = sgAsU32(__hmax2_nan(sgAsH2(m), sgAsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
    m = sgAsU32(__hmax2_nan(sgAsH2(m), sgAsH2(__shfl_xor_sync(0xffffffffu, m, 2))));

    uint32_t vb[2][4];
    sgLdsm4t(vb[0], V + (uint32_t)(sgKvSwizzle(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    const __half2 nm = isFirst ? sgAsH2(m) : __hmax2_nan(mxh, sgAsH2(m));
    if (!isFirst && __any_sync(0xffffffffu, sgAsU32(__hgt2(nm, mxh)) != 0u)) {
      const uint32_t sc2 = sgEx2h2(sgAsU32(__hsub2(mxh, nm)));
      const __half2 hc0 = sgAsH2(__byte_perm(sc2, sc2, 0x1010u));
      const __half2 hc1 = sgAsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o[et][0] = sgAsU32(__hmul2(sgAsH2(o[et][0]), hc0));
        o[et][1] = sgAsU32(__hmul2(sgAsH2(o[et][1]), hc1));
      }
      lsH0 = sgAsU32(__hmul2(sgAsH2(lsH0), hc0));
      lsH1 = sgAsU32(__hmul2(sgAsH2(lsH1), hc1));
    }
    mxh = nm;

    const uint32_t nmU = sgAsU32(mxh);
    const __half2 hm0 = sgAsH2(__byte_perm(nmU, nmU, 0x1010u));
    const __half2 hm1 = sgAsH2(__byte_perm(nmU, nmU, 0x3232u));

#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[4];
      pa[0] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t][0]), hm0), h8)));
      pa[1] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t][1]), hm1), h8)));
      if constexpr (HYB_EXP >= 2) {
        pa[2] = sgEx2FmaM8(sgAsU32(__hsub2(sgAsH2(sh[2 * t + 1][0]), hm0)));
      } else {
        pa[2] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t + 1][0]), hm0), h8)));
      }
      if constexpr (HYB_EXP >= 1) {
        pa[3] = sgEx2FmaM8(sgAsU32(__hsub2(sgAsH2(sh[2 * t + 1][1]), hm1)));
      } else {
        pa[3] = sgEx2h2(sgAsU32(__hsub2(__hsub2(sgAsH2(sh[2 * t + 1][1]), hm1), h8)));
      }
      sgLdsm4t(vb[1], V + (uint32_t)(sgKvSwizzle(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
      sgMma16816h(o[0], pa, vb[0][0], vb[0][1]);
      sgMma16816h(o[1], pa, vb[0][2], vb[0][3]);
      if (t + 1 < 2) {
        sgLdsm4t(vb[0], V + (uint32_t)(sgKvSwizzle((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      }
      sgMmaPairAccLsum(o[2], o[3], lsH0, lsH1, pa, vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
    }
  };

#pragma unroll
  for (int slab = 0; slab < SLABS - 1; ++slab) {
    const int st = slab & 1;
    sgCpWait<0>(); __syncthreads();
    issueSlab(slab + 1, st ^ 1);
    if (warpLive) computeSlab(slab, st, slab == 0);
  }
  {
    const int last = SLABS - 1;
    const int st = last & 1;
    sgCpWait<0>(); __syncthreads();
    const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const bool ok = (q0 + qr) < n;
      const half* gPtr = ok ? (base + (size_t)(q0 + qr) * posStride + 3 * Wd + kvCol0) : base;
      sgCp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2), gPtr, ok);
    }
    sgCpCommit();
    if (warpLive) computeSlab(last, st, last == 0);
  }
  sgCpWait<0>(); __syncthreads();

  const uint32_t rl_ep = bRow + (uint32_t)rg;
  if (!warpLive || (size_t)rl_ep >= rowsTotal) return;

  const half* G = reinterpret_cast<const half*>(smem + (size_t)(SLABS & 1) * STAGE) + (size_t)rg * BQ * D;
  uint16_t* Ys = reinterpret_cast<uint16_t*>(smem + (size_t)((SLABS - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 16 * (D + 8);

  const float2 f0 = __half22float2(sgAsH2(lsH0));
  const float2 f1 = __half22float2(sgAsH2(lsH1));
  float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float inv0 = 1.0f / s0, inv1 = 1.0f / s1;
  const int r0 = warp * 16 + g_mma, r1 = r0 + 8;

#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 o0 = __half22float2(sgAsH2(o[et][0]));
    const float2 o1 = __half22float2(sgAsH2(o[et][1]));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    const float y00 = o0.x * inv0 * sgSigmH(a.x), y01 = o0.y * inv0 * sgSigmH(a.y);
    const float y10 = o1.x * inv1 * sgSigmH(b2.x), y11 = o1.y * inv1 * sgSigmH(b2.y);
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
  (void)qkvg; (void)bias; (void)biasStride; (void)BlkIdx; (void)out;
  (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)pvOvf;
#endif
}

using sparsegrid80::WIDE_NK_KEEP;
using sparsegrid80::WIDE_NK_LONG;
constexpr int WIDE_HYB_EXP = LF_SPARSE_GRID80_WIDE_HYB_EXP;

struct S32TlsState {
  int dev = -1;
  int cc = 0;
  int ok = -1;
};

static thread_local S32TlsState gTls;
// Per-device mode shared across threads for --multi/--serve: -1=uninit, 0=off, 1=sm_80, 2=sm_86.
static std::atomic<int> gDevMode[64];
static std::once_flag gDevInitOnce;

static void initDevModes() {
  std::call_once(gDevInitOnce, [] {
    for (int i = 0; i < 64; ++i) gDevMode[i].store(-1, std::memory_order_relaxed);
  });
}

static bool archAttrOk(const cudaFuncAttributes& a) {
  if (a.ptxVersion < 80 || a.numRegs <= 4) return false;
  if (a.binaryVersion > 0) return a.binaryVersion >= 80 && a.binaryVersion < 89;
  return a.ptxVersion < 89;
}

template <int NK_T>
bool checkTopkAttr() {
  cudaFuncAttributes a{};
  return cudaFuncGetAttributes(&a, wide_topk_s32_k<NK_T>) == cudaSuccess &&
         archAttrOk(a);
}

template <int NK_T>
bool checkAndSetFlashAttr() {
  cudaFuncAttributes aH{}, aB{};
  if (cudaFuncGetAttributes(&aH, sparseFlash80S32K<half, NK_T, WIDE_HYB_EXP>) != cudaSuccess ||
      cudaFuncGetAttributes(&aB, sparseFlash80S32K<__nv_bfloat16, NK_T, WIDE_HYB_EXP>) != cudaSuccess ||
      !archAttrOk(aH) || !archAttrOk(aB)) {
    return false;
  }
  return cudaFuncSetAttribute(sparseFlash80S32K<half, NK_T, WIDE_HYB_EXP>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_S32_SMEM) == cudaSuccess &&
         cudaFuncSetAttribute(sparseFlash80S32K<__nv_bfloat16, NK_T, WIDE_HYB_EXP>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WIDE_S32_SMEM) == cudaSuccess;
}

template <class OT, int NK_T>
void launchFlashInst(
    const half* qkvg, const half* bias, int biasStride,
    const int32_t* BlkIdx, OT* out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* pvOvf, cudaStream_t stream) {
  const int nqBlk = (n + WIDE_QB - 1) / WIDE_QB;
  size_t per = (size_t)(65535 / heads) * 2;
  per &= ~(size_t)(WIDE_RB - 1);
  if (per == 0) per = WIDE_RB;
  for (size_t at = 0; at < rowsTotal; at += per) {
    const size_t r = (rowsTotal - at < per) ? (rowsTotal - at) : per;
    const size_t gOff = (at / WIDE_RB) * (size_t)heads * nqBlk * NK_T;
    const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
    sparseFlash80S32K<OT, NK_T, WIDE_HYB_EXP><<<grid, 128, WIDE_S32_SMEM, stream>>>(
        qkvg + at * rowStride, bias, biasStride, BlkIdx + gOff, out + at * outRowStride,
        n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
  }
}

}  // namespace

bool ready(int cc, int nkKeep, int nkLong, int hybExp) {
  (void)nkKeep; (void)nkLong; (void)hybExp;
  initDevModes();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    gTls = { -1, 0, 0 };
    return false;
  }
  if (dev < 0 || dev >= 64) {
    gTls = { -1, 0, 0 };
    return false;
  }
  if (gTls.dev == dev && gTls.ok >= 0) return gTls.ok != 0;
  const int cached = gDevMode[dev].load(std::memory_order_acquire);
  if (cached >= 0) {
    gTls = { dev, (cached == 2) ? 86 : ((cached == 1) ? 80 : 0), cached > 0 ? 1 : 0 };
    return cached > 0;
  }

  const bool ccOk = LF_SPARSE_GRID80_WIDE_SM86 ? (cc >= 80 && cc < 89) : (cc == 80 || cc == 86);
  if (!ccOk) {
    gDevMode[dev].store(0, std::memory_order_release);
    gTls = { dev, cc, 0 };
    return false;
  }

  int maxSmemOptIn = 0, perSm = 0;
  if (cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    gDevMode[dev].store(0, std::memory_order_release);
    gTls = { dev, cc, 0 };
    return false;
  }

  bool ok = checkTopkAttr<WIDE_NK_KEEP>();
  if constexpr (LF_SPARSE_GRID80_WIDE_S32 != 2) {
    cudaFuncAttributes aP{};
    ok = ok && cudaFuncGetAttributes(&aP, wide_pool_qk_s32_k) == cudaSuccess && archAttrOk(aP);
  }
  if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
    ok = ok && checkTopkAttr<WIDE_NK_LONG>();
  }

  if (ok && cc == 86 && LF_SPARSE_GRID80_WIDE_S32 == 1) {
    ok = (size_t)maxSmemOptIn >= WIDE_S32_SMEM &&
         (size_t)perSm >= 2 * WIDE_S32_SMEM &&
         checkAndSetFlashAttr<WIDE_NK_KEEP>();
    if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
      ok = ok && checkAndSetFlashAttr<WIDE_NK_LONG>();
    }
  }
  if (!ok) {
    (void)cudaGetLastError();
    gDevMode[dev].store(0, std::memory_order_release);
    gTls = { dev, cc, 0 };
    return false;
  }
  gDevMode[dev].store((cc == 86) ? 2 : 1, std::memory_order_release);
  gTls = { dev, cc, 1 };
  return true;
}

bool useS32Flash() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  if (gTls.dev == dev && gTls.ok >= 0) return gTls.ok == 1 && gTls.cc == 86;
  initDevModes();
  const int mode = gDevMode[dev].load(std::memory_order_acquire);
  if (mode >= 0) {
    gTls = { dev, (mode == 2) ? 86 : ((mode == 1) ? 80 : 0), mode > 0 ? 1 : 0 };
    return mode == 2;
  }
  return false;
}

void launchPoolQk(
    const half* qkvg,
    float* q_mean_out, float* q_rad_out,
    float* k_mean_out, float* k_rad_out,
    int B, int N, int heads, int nqBlk, int nkBlk, int G,
    cudaStream_t stream) {
  wide_pool_qk_s32_k<<<dim3((unsigned)nqBlk, (unsigned)(G * heads)), 128, 0, stream>>>(
      qkvg, q_mean_out, q_rad_out, k_mean_out, k_rad_out, B, N, heads, nqBlk, nkBlk);
}

bool launchTopK(
    const float* Q_blk, const float* q_rad,
    const float* K_blk, const float* k_rad,
    const float* b_lse, const float* b_mean, const float* b_pmass,
    int32_t* BlkIdx,
    int heads, int nqBlk, int nkBlk, int G, int nkKeep, float scale,
    cudaStream_t stream) {
  const dim3 grid((unsigned)((nqBlk + 3) / 4), (unsigned)(G * heads));
  if (nkKeep == WIDE_NK_KEEP) {
    wide_topk_s32_k<WIDE_NK_KEEP><<<grid, 128, 0, stream>>>(
        Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pmass, BlkIdx, heads, nqBlk, nkBlk, scale);
    return true;
  } else {
    if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
      if (nkKeep == WIDE_NK_LONG) {
        wide_topk_s32_k<WIDE_NK_LONG><<<grid, 128, 0, stream>>>(
            Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pmass, BlkIdx, heads, nqBlk, nkBlk, scale);
        return true;
      }
    }
  }
  return false;
}

bool launchFlashHalf(
    const half* qkvg, const half* bias, int biasStride,
    const int32_t* BlkIdx, half* out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    int nkKeep, int hybExp, unsigned* pvOvf, cudaStream_t stream) {
  (void)hybExp;
  if (nkKeep == WIDE_NK_KEEP) {
    launchFlashInst<half, WIDE_NK_KEEP>(
        qkvg, bias, biasStride, BlkIdx, out, n, heads, scale,
        rowsTotal, rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
    return true;
  } else {
    if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
      if (nkKeep == WIDE_NK_LONG) {
        launchFlashInst<half, WIDE_NK_LONG>(
            qkvg, bias, biasStride, BlkIdx, out, n, heads, scale,
            rowsTotal, rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
        return true;
      }
    }
  }
  return false;
}

bool launchFlashBf16(
    const half* qkvg, const half* bias, int biasStride,
    const int32_t* BlkIdx, __nv_bfloat16* out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    int nkKeep, int hybExp, unsigned* pvOvf, cudaStream_t stream) {
  (void)hybExp;
  if (nkKeep == WIDE_NK_KEEP) {
    launchFlashInst<__nv_bfloat16, WIDE_NK_KEEP>(
        qkvg, bias, biasStride, BlkIdx, out, n, heads, scale,
        rowsTotal, rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
    return true;
  } else {
    if constexpr (WIDE_NK_LONG != WIDE_NK_KEEP) {
      if (nkKeep == WIDE_NK_LONG) {
        launchFlashInst<__nv_bfloat16, WIDE_NK_LONG>(
            qkvg, bias, biasStride, BlkIdx, out, n, heads, scale,
            rowsTotal, rowStride, posStride, outRowStride, outPosStride, pvOvf, stream);
        return true;
      }
    }
  }
  return false;
}

}  // namespace sparsegrid80_s32

#else

namespace sparsegrid80_s32 {
bool ready(int, int, int, int) { return false; }
bool useS32Flash() { return false; }
void launchPoolQk(const half*, float*, float*, float*, float*, int, int, int, int, int, int, cudaStream_t) {}
bool launchTopK(const float*, const float*, const float*, const float*, const float*, const float*, const float*, int32_t*, int, int, int, int, int, float, cudaStream_t) { return false; }
bool launchFlashHalf(const half*, const half*, int, const int32_t*, half*, int, int, float, size_t, size_t, size_t, size_t, size_t, int, int, unsigned*, cudaStream_t) { return false; }
bool launchFlashBf16(const half*, const half*, int, const int32_t*, __nv_bfloat16*, int, int, float, size_t, size_t, size_t, size_t, size_t, int, int, unsigned*, cudaStream_t) { return false; }
}  // namespace sparsegrid80_s32

#endif
