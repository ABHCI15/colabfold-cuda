// af2_sp80_tu.cu - Standalone TU for strictly sm_80 (A100/A30) block-sparse Evoformer
// (TriAttn + MSA RowAttn) in cf-af2.
//
// Default-OFF (#54): compiles to an empty TU when LF_AF2_SP80=0.
// Empty device bodies outside sm_80..sm_88 so Hopper sm_90a, Ada sm_89, Blackwell sm_100/120,
// and Turing sm_75 SASS are completely untouched.
//
// Built on Ampere sparsegrid80 / sparsegrid80_s32 foundations (CuBeans / Hilbert Lam,
// Yo Akiyama, Arthur Zalevsky).
#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#include "af2_sp80.h"

#if LF_AF2_SP80
#include <atomic>
#if LF_AF2_SP80_ENV
#include <cstdlib>
#endif
#include <cstring>
#include <mutex>
#include <type_traits>

namespace af2sp80 {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
#define AF2_SP80_DEV 1
#if __CUDA_ARCH__ == 800
#define AF2_SP80_MIN_BLKS 4
#else
#define AF2_SP80_MIN_BLKS 2
#endif
#else
#define AF2_SP80_DEV 0
#define AF2_SP80_MIN_BLKS 1
#endif

constexpr size_t KV_BYTES_STAGE = (size_t)2 * 2 * 64 * D_HEAD * 2;  // 16,384 B
constexpr size_t B_BYTES_STAGE  = (size_t)QB * 64 * 2;              //  4,096 B
constexpr size_t STAGE_BYTES    = KV_BYTES_STAGE + B_BYTES_STAGE;   // 20,480 B
static_assert(2 * STAGE_BYTES == SMEM_BYTES, "exact 40 KB (4 CTAs/SM on 164 KB sm_80)");

#if LF_AF2_SP80_ENV
struct EnvConfig {
  bool on = true;
  bool tri = (LF_AF2_SP80_TRI != 0);
  bool msa = (LF_AF2_SP80_MSA != 0);
  int minN = LF_AF2_SP80_MIN_N;
  int maxN = LF_AF2_SP80_MAX_N;
  int skipB = LF_AF2_SP80_SKIP_B;
  bool extra = (LF_AF2_SP80_EXTRA != 0);
  bool denseLast = (LF_AF2_SP80_DENSE_LAST != 0);
  bool forceChunk = (LF_AF2_SP80_FORCE_CHUNK != 0);
  int triK = LF_AF2_SP80_K;
  int triKLong = LF_AF2_SP80_K_LONG;
  int msaK = LF_AF2_SP80_MSA_K;
  int msaKLong = LF_AF2_SP80_MSA_K_LONG;
};

static int parseEnvInt(const char* name, int defVal) {
  const char* s = std::getenv(name);
  if (!s || !*s) return defVal;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0') return defVal;
  return (int)v;
}

static int sanitizeK(int k, int defVal) {
  return (k == 64 || k == 128 || k == 192 || k == 256) ? k : defVal;
}

static const EnvConfig& envCfg() {
  static const EnvConfig cfg = [] {
    EnvConfig c;
    c.on         = parseEnvInt("AF2_SP80_ENABLE", 1) != 0;
    c.tri        = parseEnvInt("AF2_SP80_TRI", c.tri ? 1 : 0) != 0;
    c.msa        = parseEnvInt("AF2_SP80_MSA", c.msa ? 1 : 0) != 0;
    const int mn = parseEnvInt("AF2_SP80_MIN_N", c.minN);
    if (mn >= 128 && mn <= c.maxN) c.minN = mn;
    const int sb = parseEnvInt("AF2_SP80_SKIP_B", c.skipB);
    if (sb >= 0) c.skipB = sb;
    c.extra      = parseEnvInt("AF2_SP80_EXTRA", c.extra ? 1 : 0) != 0;
    c.denseLast  = parseEnvInt("AF2_SP80_DENSE_LAST", c.denseLast ? 1 : 0) != 0;
    c.forceChunk = parseEnvInt("AF2_SP80_FORCE_CHUNK", c.forceChunk ? 1 : 0) != 0;
    c.triK       = sanitizeK(parseEnvInt("AF2_SP80_K", c.triK), c.triK);
    c.triKLong   = sanitizeK(parseEnvInt("AF2_SP80_K_LONG", c.triKLong), c.triKLong);
    c.msaK       = sanitizeK(parseEnvInt("AF2_SP80_MSA_K", c.msaK), c.msaK);
    c.msaKLong   = sanitizeK(parseEnvInt("AF2_SP80_MSA_K_LONG", c.msaKLong), c.msaKLong);
    return c;
  }();
  return cfg;
}
#endif

#if AF2_SP80_DEV
constexpr float INV_LOG2E = 0.6931471805599453f;
constexpr float LOG2E_F   = 1.4426950408889634f;
constexpr float INV_T_PM  = 0.8f;  // 1 / 1.25
constexpr float C_ENV     = 0.45f;
constexpr float W_LSE     = 1.0f;
constexpr float W_PM      = 3.0f;
constexpr float W_BM      = 0.35f;

__device__ __forceinline__ size_t kMeanOffset(int gh, int NK_BLK, int kb, int d) {
  return (((size_t)gh * 8 + (d >> 2)) * NK_BLK + kb) * 4 + (d & 3);
}

__device__ __forceinline__ uint32_t spHalfNonFin4(uint4 v) {
  return ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
         ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
         ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
         ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
}

__device__ __forceinline__ __half2 spAsH2(uint32_t u) {
  __half2 h;
  std::memcpy(&h, &u, sizeof(h));
  return h;
}

__device__ __forceinline__ uint32_t spAsU32(__half2 h) {
  uint32_t u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ int spKvSwizzle(int r, int c) {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

__device__ __forceinline__ void spCp16z(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void spCpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void spCpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void spLdsm4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void spLdsm4t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void spMma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void spMmaPairAccLsum(
    uint32_t* o0, uint32_t* o1, uint32_t& ls0, uint32_t& ls1,
    const uint32_t* pa, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  spMma16816h(o0, pa, b0, b1);
  spMma16816h(o1, pa, b2, b3);
  ls0 = spAsU32(__hadd2(spAsH2(ls0), __hadd2(spAsH2(pa[0]), spAsH2(pa[2]))));
  ls1 = spAsU32(__hadd2(spAsH2(ls1), __hadd2(spAsH2(pa[1]), spAsH2(pa[3]))));
}

__device__ __forceinline__ uint32_t spEx2h2(uint32_t d) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(d));
  return r;
}

__device__ __forceinline__ uint32_t spEx2FmaM8(uint32_t d) {
  const __half2 u = __hmax2_nan(spAsH2(d), spAsH2(0xCB80CB80u));
  const __half2 magic = spAsH2(0x640F640Fu);
  const __half2 t = __hadd2(u, magic);
  const __half2 f = __hsub2(u, __hsub2(t, magic));
  __half2 p = __hfma2(spAsH2(0x13B013B0u), f, spAsH2(0x198C198Cu));
  p = __hfma2(p, f, spAsH2(0x1C001C00u));
  const uint32_t exp2n = (spAsU32(t) & 0x001F001Fu) << 10;
  return spAsU32(__hmul2(p, spAsH2(exp2n)));
}

__device__ __forceinline__ float spSigmH(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * LOG2E_F));
  return __frcp_rn(1.0f + e);
}
#endif

// ---------------------------------------------------------------------------
// Kernel 1: Vectorized 4-lane/token uint4 __ldg Q/K Moment Pooler
//   - Pools moments on even rows of each RB=8 group, and scans BOTH even and
//     odd rows of Q and K for any non-finite FP16 value (NaN / +Inf / -Inf):
//     any non-finite poisons q_rad/k_rad to NaN (forcing top-K promotion) and
//     immediately raises pvOvf (fail-closed retry in dense f32 accumulators).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 6)
sp80_pool_qk_k(
    const half* __restrict__ qkvg,
    float* __restrict__ q_mean_out,
    float* __restrict__ q_rad_out,
    float* __restrict__ k_mean_out,
    float* __restrict__ k_rad_out,
    int B, int N, int heads, int NQ_BLK, int NK_BLK,
    unsigned* __restrict__ pvOvf) {
#if AF2_SP80_DEV
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int tLane = lane >> 2;  // 0..7
  const int g4 = lane & 3;      // 0..3
  const int c0 = g4 * 8;
  const int qb = (int)blockIdx.x;
  const int gh = (int)blockIdx.y;
  const int g = gh / heads;
  const int h = gh % heads;

  const int b0 = g * RB;
  const int b1 = min(B, b0 + RB);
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
  __shared__ int sQbad[4];

  uint4 qReg[4], kReg[4];
  uint32_t qNonFin = 0u, kNonFin = 0u;
  const bool tOk = (tLane < nTok);
  const int kPhys = tOk ? (k0 + tLane) : 0;

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int bEven = b0 + r * 2;
    const bool ok = (r < nRows) && tOk;
    if (ok) {
      const half* p = qkvg + (size_t)bEven * rowStride + (size_t)kPhys * posStride + (size_t)h * D_HEAD + c0;
      qReg[r] = __ldg(reinterpret_cast<const uint4*>(p));
      kReg[r] = __ldg(reinterpret_cast<const uint4*>(p + Wd));
      qNonFin |= spHalfNonFin4(qReg[r]);
      kNonFin |= spHalfNonFin4(kReg[r]);
    } else {
      qReg[r] = make_uint4(0u, 0u, 0u, 0u);
      kReg[r] = make_uint4(0u, 0u, 0u, 0u);
    }
    const int bOdd = bEven + 1;
    if (bOdd < b1 && tOk) {
      const half* pOdd = qkvg + (size_t)bOdd * rowStride + (size_t)kPhys * posStride + (size_t)h * D_HEAD + c0;
      qNonFin |= spHalfNonFin4(__ldg(reinterpret_cast<const uint4*>(pOdd)));
      kNonFin |= spHalfNonFin4(__ldg(reinterpret_cast<const uint4*>(pOdd + Wd)));
    }
  }

  const bool kWarpBad = __any_sync(0xffffffffu, kNonFin != 0u);
  const bool qWarpBad = __any_sync(0xffffffffu, qNonFin != 0u);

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
    *reinterpret_cast<float4*>(k_mean_out + kMeanOffset(gh, NK_BLK, kb, c0)) =
        make_float4(mk[0], mk[1], mk[2], mk[3]);
    *reinterpret_cast<float4*>(k_mean_out + kMeanOffset(gh, NK_BLK, kb, c0 + 4)) =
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
  if (nSamples > 0 && lane == 0) {
    k_rad_out[(size_t)gh * NK_BLK + kb] = kWarpBad ? __int_as_float(0x7fc00000) : (kRad / (float)nSamples);
  }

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
    *reinterpret_cast<float4*>(qOut)     = make_float4(mq[0], mq[1], mq[2], mq[3]);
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
  if (lane == 0) {
    sQrad[warp] = qRad;
    sQbad[warp] = qWarpBad ? 1 : 0;
    if ((kWarpBad || qWarpBad) && pvOvf) atomicExch(pvOvf, 1u);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const bool anyQbad = (sQbad[0] | sQbad[1] | sQbad[2] | sQbad[3]) != 0;
    q_rad_out[(size_t)gh * NQ_BLK + qb] = anyQbad ? __int_as_float(0x7fc00000)
                                                  : ((sQrad[0] + sQrad[1] + sQrad[2] + sQrad[3]) * invTot);
  }
#else
  (void)qkvg; (void)q_mean_out; (void)q_rad_out; (void)k_mean_out; (void)k_rad_out;
  (void)B; (void)N; (void)heads; (void)NQ_BLK; (void)NK_BLK; (void)pvOvf;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Shared Bias Block Aggregator [H, N, stride] -> [H, NQ_BLK, NK_BLK]
//   - Any non-finite bias entry poisons that block's lse to NaN (top-K promotion)
//     and immediately raises pvOvf (fail-closed).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
sp80_agg_bias_k(
    const half* __restrict__ bias_log2,
    float* __restrict__ b_lse_out,
    float* __restrict__ b_mean_out,
    float* __restrict__ b_pmass_out,
    int N, int stride, int NQ_BLK, int NK_BLK,
    unsigned* __restrict__ pvOvf) {
#if AF2_SP80_DEV
  const int qb = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[MAX_NK_BLK];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];

  float local_max_t = -1e30f;
  bool anyNonFin = false;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * BK;
    const int k1 = min(N, k0 + BK);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    bool hasNonFin = false;
    if (k0 + BK <= N) {
      for (int q = q0; q < q1; ++q) {
        const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(bHead + (size_t)q * stride + k0));
        const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(h2[j]);
          const float v0 = f.x * INV_LOG2E, v1 = f.y * INV_LOG2E;
          if (!isfinite(v0) || !isfinite(v1)) hasNonFin = true;
          mx = fmaxf(mx, fmaxf(v0, v1));
          sum += v0 + v1;
        }
      }
      cnt = (q1 - q0) * BK;
    } else {
      for (int q = q0; q < q1; ++q) {
        const half* row = bHead + (size_t)q * stride;
        for (int k = k0; k < k1; ++k) {
          const float v = __half2float(__ldg(row + k)) * INV_LOG2E;
          if (!isfinite(v)) hasNonFin = true;
          mx = fmaxf(mx, v);
          sum += v;
          ++cnt;
        }
      }
    }
    float esum = 0.0f;
    if (!hasNonFin) {
      if (k0 + BK <= N) {
        for (int q = q0; q < q1; ++q) {
          const uint4 v4 = __ldg(reinterpret_cast<const uint4*>(bHead + (size_t)q * stride + k0));
          const half2* h2 = reinterpret_cast<const half2*>(&v4);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            esum += __expf(f.x * INV_LOG2E - mx) + __expf(f.y * INV_LOG2E - mx);
          }
        }
      } else {
        for (int q = q0; q < q1; ++q) {
          const half* row = bHead + (size_t)q * stride;
          for (int k = k0; k < k1; ++k) {
            esum += __expf(__half2float(__ldg(row + k)) * INV_LOG2E - mx);
          }
        }
      }
    } else {
      anyNonFin = true;
    }
    const float lse = hasNonFin ? __int_as_float(0x7fc00000) : (mx + logf(esum / (float)max(cnt, 1) + 1e-12f));
    const float mean = hasNonFin ? __int_as_float(0x7fc00000) : (sum / (float)max(cnt, 1));

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * INV_T_PM;
    s_lse_t[kb] = lt;
    if (isfinite(lt)) local_max_t = fmaxf(local_max_t, lt);
  }
  if (__any_sync(0xffffffffu, anyNonFin) && (tid & 31) == 0 && pvOvf) {
    atomicExch(pvOvf, 1u);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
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
  for (int off = 16; off > 0; off >>= 1) local_esum += __shfl_down_sync(0xffffffffu, local_esum, off);
  if ((tid & 31) == 0) s_wsum[tid >> 5] = local_esum;
  __syncthreads();
  const float gsum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + 1e-12f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_pmass_out[o] = s_lse_t[kb] / gsum;
  }
#else
  (void)bias_log2; (void)b_lse_out; (void)b_mean_out; (void)b_pmass_out;
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK; (void)pvOvf;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: 4-QB-Tiled Warp-Binary-Search Top-K Selector
// ---------------------------------------------------------------------------
template <int NK_KEEP_T>
__global__ void __launch_bounds__(128, 4)
sp80_topk_k(
    const float* __restrict__ Q_blk,
    const float* __restrict__ q_rad,
    const float* __restrict__ K_blk,
    const float* __restrict__ k_rad,
    const float* __restrict__ b_lse,
    const float* __restrict__ b_mean,
    const float* __restrict__ b_pmass,
    int32_t* __restrict__ BlkIdx,
    int heads, int NQ_BLK, int NK_BLK, float scale) {
#if AF2_SP80_DEV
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
        ? __ldg(reinterpret_cast<const float4*>(Q_blk + ((size_t)gh * NQ_BLK + qb) * D_HEAD) + d4)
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
      if (isnan(sc) || isnan(qr) || isnan(kr)) sc = __int_as_float(0x7f800000);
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
      const float4 k = __ldg(kp + (size_t)d * NK_BLK);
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
// Kernel 4: sm_80 4-CTA/SM 40 KB Indirect-Gather Sparse Flash Attention
// ---------------------------------------------------------------------------
template <class OT, int NK_KEEP_T, int HYB_EXP>
__global__ void __launch_bounds__(128, AF2_SP80_MIN_BLKS)
sp80_flash_k(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    int biasStride,
    const int32_t* __restrict__ BlkIdx,
    OT* __restrict__ out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    unsigned* __restrict__ pvOvf) {
#if AF2_SP80_DEV
  static_assert((NK_KEEP_T % 8) == 0 && NK_KEEP_T >= 8 && NK_KEEP_T <= 32,
                "NK_KEEP_T must be 8, 16, 24, or 32");
  constexpr int D = 32, RR = 2, BQ = QB, BK_SLAB = 64, SLABS = NK_KEEP_T / 8;
  constexpr size_t KV_BYTES = KV_BYTES_STAGE;
  constexpr size_t STAGE = STAGE_BYTES;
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

  const int g = (int)(bRow / RB);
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
      const int phys = sBlk[slab * 8 + (row >> 3)] * 8 + (row & 7);
      const bool ok = phys < n;
      const half* p = base + (size_t)(ok ? phys : 0) * posStride + Wd + kvCol0;
      const uint32_t dstK = kvBase + (uint32_t)(spKvSwizzle(row, kvCol0) * 2);
      spCp16z(dstK, p, ok);
      spCp16z(dstK + (uint32_t)(BK_SLAB * D * 2), p + Wd, ok);
    }
    const int physK0 = sBlk[slab * 8 + bKb] * 8;
    const uint32_t bSm0 = smBase + stOff + (uint32_t)KV_BYTES + (uint32_t)((bQi0 * 64 + ((bKb ^ (bQi0 & 7)) << 3)) * 2);
    spCp16z(bSm0, bHead + (size_t)(bOk0 ? (q0 + bQi0) : 0) * biasStride + physK0, bOk0);
    spCp16z(bSm0 + (uint32_t)(16 * 64 * 2), bHead + (size_t)(bOk1 ? (q0 + bQi0 + 16) : 0) * biasStride + physK0, bOk1);
    spCpCommit();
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
      *reinterpret_cast<uint4*>(Qs + spKvSwizzle(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E_F);
    const int qr = warp * 16 + (lane & 15);
    spLdsm4(qa[0], (uint32_t)__cvta_generic_to_shared(Qs + spKvSwizzle(qr, (lane >> 4) * 8)));
    spLdsm4(qa[1], (uint32_t)__cvta_generic_to_shared(Qs + spKvSwizzle(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qa[ks][e] = spAsU32(__hmul2(spAsH2(qa[ks][e]), hsc));
      }
    }
  }

  uint32_t o[4][2] = {};
  uint32_t lsH0 = 0u, lsH1 = 0u;
  __half2 mxh = spAsH2(0xFBFFFBFFu);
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
      spLdsm4(r4, B + (uint32_t)((brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3)) * 2));
      sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
    }

    const uint32_t kLaneOff = (uint32_t)(spKvSwizzle(lane & 7, (lane >> 3) * 8) * 2);
    uint32_t kb[2][4];
    spLdsm4(kb[0], K + kLaneOff);

    if ((n & 7) != 0) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int phys0 = sBlk[slab * 8 + nt] * 8 + tig * 2;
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
      if (nt + 1 < 8) spLdsm4(kb[cur ^ 1], K + (uint32_t)((nt + 1) * 8 * 32 * 2) + kLaneOff);
      spMma16816h(sh[nt], qa[0], kb[cur][0], kb[cur][1]);
      spMma16816h(sh[nt], qa[1], kb[cur][2], kb[cur][3]);
    }

    __half2 x0 = spAsH2(sh[0][0]), x1 = spAsH2(sh[0][1]);
#pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
      x0 = __hmax2_nan(x0, spAsH2(sh[nt][0]));
      x1 = __hmax2_nan(x1, spAsH2(sh[nt][1]));
    }
    uint32_t m = spAsU32(__hmax2_nan(spAsH2(__byte_perm(spAsU32(x0), spAsU32(x1), 0x5410u)),
                                     spAsH2(__byte_perm(spAsU32(x0), spAsU32(x1), 0x7632u))));
    m = spAsU32(__hmax2_nan(spAsH2(m), spAsH2(__shfl_xor_sync(0xffffffffu, m, 1))));
    m = spAsU32(__hmax2_nan(spAsH2(m), spAsH2(__shfl_xor_sync(0xffffffffu, m, 2))));

    uint32_t vb[2][4];
    spLdsm4t(vb[0], V + (uint32_t)(spKvSwizzle(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    const __half2 nm = isFirst ? spAsH2(m) : __hmax2_nan(mxh, spAsH2(m));
    if (!isFirst && __any_sync(0xffffffffu, spAsU32(__hgt2(nm, mxh)) != 0u)) {
      const uint32_t sc2 = spEx2h2(spAsU32(__hsub2(mxh, nm)));
      const __half2 hc0 = spAsH2(__byte_perm(sc2, sc2, 0x1010u));
      const __half2 hc1 = spAsH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o[et][0] = spAsU32(__hmul2(spAsH2(o[et][0]), hc0));
        o[et][1] = spAsU32(__hmul2(spAsH2(o[et][1]), hc1));
      }
      lsH0 = spAsU32(__hmul2(spAsH2(lsH0), hc0));
      lsH1 = spAsU32(__hmul2(spAsH2(lsH1), hc1));
    }
    mxh = nm;

    const uint32_t nmU = spAsU32(mxh);
    const __half2 hm0 = spAsH2(__byte_perm(nmU, nmU, 0x1010u));
    const __half2 hm1 = spAsH2(__byte_perm(nmU, nmU, 0x3232u));

#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[4];
      pa[0] = spEx2h2(spAsU32(__hsub2(__hsub2(spAsH2(sh[2 * t][0]), hm0), h8)));
      pa[1] = spEx2h2(spAsU32(__hsub2(__hsub2(spAsH2(sh[2 * t][1]), hm1), h8)));
      if constexpr (HYB_EXP >= 2) {
        pa[2] = spEx2FmaM8(spAsU32(__hsub2(spAsH2(sh[2 * t + 1][0]), hm0)));
      } else {
        pa[2] = spEx2h2(spAsU32(__hsub2(__hsub2(spAsH2(sh[2 * t + 1][0]), hm0), h8)));
      }
      if constexpr (HYB_EXP >= 1) {
        pa[3] = spEx2FmaM8(spAsU32(__hsub2(spAsH2(sh[2 * t + 1][1]), hm1)));
      } else {
        pa[3] = spEx2h2(spAsU32(__hsub2(__hsub2(spAsH2(sh[2 * t + 1][1]), hm1), h8)));
      }
      spLdsm4t(vb[1], V + (uint32_t)(spKvSwizzle(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8) * 2));
      spMma16816h(o[0], pa, vb[0][0], vb[0][1]);
      spMma16816h(o[1], pa, vb[0][2], vb[0][3]);
      if (t + 1 < 4) {
        spLdsm4t(vb[0], V + (uint32_t)(spKvSwizzle((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      }
      spMmaPairAccLsum(o[2], o[3], lsH0, lsH1, pa, vb[1][0], vb[1][1], vb[1][2], vb[1][3]);
    }
  };

#pragma unroll
  for (int slab = 0; slab < SLABS - 1; ++slab) {
    const int st = slab & 1;
    spCpWait<0>(); __syncthreads();
    issueSlab(slab + 1, st ^ 1);
    if (warpLive) computeSlab(slab, st, slab == 0);
  }
  {
    const int last = SLABS - 1;
    const int st = last & 1;
    spCpWait<0>(); __syncthreads();
    const uint32_t gBase = smBase + ((st ^ 1) ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int qr = kvRow0 + k * 16;
      const bool ok = (q0 + qr) < n;
      spCp16z(gBase + (uint32_t)((qr * D + kvCol0) * 2),
              base + (size_t)(ok ? (q0 + qr) : 0) * posStride + 3 * Wd + kvCol0, ok);
    }
    spCpCommit();
    if (warpLive) computeSlab(last, st, last == 0);
  }
  spCpWait<0>(); __syncthreads();

  const uint32_t rl_ep = bRow + (uint32_t)rg;
  if (!warpLive || (size_t)rl_ep >= rowsTotal) return;

  const half* G = reinterpret_cast<const half*>(smem + (size_t)(SLABS & 1) * STAGE) + (size_t)rg * BQ * D;
  uint16_t* Ys = reinterpret_cast<uint16_t*>(smem + (size_t)((SLABS - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 16 * (D + 8);

  const float2 f0 = __half22float2(spAsH2(lsH0));
  const float2 f1 = __half22float2(spAsH2(lsH1));
  float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  const float inv0 = 1.0f / s0, inv1 = 1.0f / s1;
  const int r0 = warp * 16 + g_mma, r1 = r0 + 8;

#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 o0 = __half22float2(spAsH2(o[et][0]));
    const float2 o1 = __half22float2(spAsH2(o[et][1]));
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
    const float y00 = o0.x * inv0 * spSigmH(a.x), y01 = o0.y * inv0 * spSigmH(a.y);
    const float y10 = o1.x * inv1 * spSigmH(b2.x), y11 = o1.y * inv1 * spSigmH(b2.y);
    if constexpr (std::is_same_v<OT, half>) {
      *reinterpret_cast<half2*>(Ys + g_mma * (D + 8) + e)       = __floats2half2_rn(y00, y01);
      *reinterpret_cast<half2*>(Ys + (g_mma + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
    } else {
      *reinterpret_cast<__nv_bfloat162*>(Ys + g_mma * (D + 8) + e)       = __floats2bfloat162_rn(y00, y01);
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
        bad |= spHalfNonFin4(v);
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

// ---------------------------------------------------------------------------
// Per-Device [16] & Per-Thread TLS State (--multi safe)
// ---------------------------------------------------------------------------
struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
  }
  ~RelaxedCaptureGuard() {
    if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
};

static std::atomic<int> gDevReady[MAX_DEVS];
static std::once_flag gDevInitOnce;
static std::mutex gDevMu;

struct TlsState {
  int ready[MAX_DEVS];
  bool foldActive = false;
  bool passDense = false;
  TlsState() {
    for (int i = 0; i < MAX_DEVS; ++i) ready[i] = -1;
  }
};
static LF_TLS TlsState tState;

static void initDevTable() {
  std::call_once(gDevInitOnce, [] {
    for (int i = 0; i < MAX_DEVS; ++i) gDevReady[i].store(-1, std::memory_order_relaxed);
  });
}

static bool probeOk(cudaError_t err) {
  if (err == cudaSuccess) return true;
  if ((err == cudaErrorInvalidDeviceFunction || err == cudaErrorNoKernelImageForDevice ||
       err == cudaErrorInvalidValue || err == cudaErrorNotSupported) && cudaPeekAtLastError() == err) {
    (void)cudaGetLastError();
  }
  return false;
}

static bool validSm80Attr(const cudaFuncAttributes& a) {
  const int sm = a.binaryVersion > 0 ? a.binaryVersion : a.ptxVersion;
  return a.ptxVersion >= 80 && a.numRegs > 4 && sm >= 80 && sm < 89;
}

template <int NK_T>
static bool checkAndSetForNk() {
  cudaFuncAttributes aT{}, aH{}, aB{};
  if (!probeOk(cudaFuncGetAttributes(&aT, sp80_topk_k<NK_T>)) ||
      !probeOk(cudaFuncGetAttributes(&aH, sp80_flash_k<half, NK_T, LF_AF2_SP80_HYB_EXP>)) ||
      !probeOk(cudaFuncGetAttributes(&aB, sp80_flash_k<__nv_bfloat16, NK_T, LF_AF2_SP80_HYB_EXP>))) {
    return false;
  }
  if (!validSm80Attr(aT) || !validSm80Attr(aH) || !validSm80Attr(aB)) return false;
  return probeOk(cudaFuncSetAttribute(sp80_flash_k<half, NK_T, LF_AF2_SP80_HYB_EXP>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES)) &&
         probeOk(cudaFuncSetAttribute(sp80_flash_k<__nv_bfloat16, NK_T, LF_AF2_SP80_HYB_EXP>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES));
}

static void dispatchAggBias(
    const half* bias, float* b_lse, float* b_mean, float* b_pm,
    int n, int stride, int nqBlk, int nkBlk, int heads, unsigned* pvOvf, cudaStream_t stream) {
#ifdef __CUDACC__
  sp80_agg_bias_k<<<dim3((unsigned)nqBlk, (unsigned)heads), 128, 0, stream>>>(
      bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk, pvOvf);
#elif defined(LF_AF2_SP80_HOST_HOOKS)
  af2sp80_host_hooks::aggBias(bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk, heads, pvOvf, stream);
#else
  (void)bias; (void)b_lse; (void)b_mean; (void)b_pm;
  (void)n; (void)stride; (void)nqBlk; (void)nkBlk; (void)heads; (void)pvOvf; (void)stream;
#endif
}

static void dispatchPoolQk(
    const half* qkvgSlice, float* Q_blk, float* q_rad, float* K_blk, float* k_rad,
    int Bslice, int n, int heads, int nqBlk, int nkBlk, int Gslice, unsigned* pvOvf, cudaStream_t stream) {
#ifdef __CUDACC__
  sp80_pool_qk_k<<<dim3((unsigned)nqBlk, (unsigned)(Gslice * heads)), 128, 0, stream>>>(
      qkvgSlice, Q_blk, q_rad, K_blk, k_rad, Bslice, n, heads, nqBlk, nkBlk, pvOvf);
#elif defined(LF_AF2_SP80_HOST_HOOKS)
  af2sp80_host_hooks::poolQk(qkvgSlice, Q_blk, q_rad, K_blk, k_rad, Bslice, n, heads, nqBlk, nkBlk, Gslice, pvOvf, stream);
#else
  (void)qkvgSlice; (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad;
  (void)Bslice; (void)n; (void)heads; (void)nqBlk; (void)nkBlk; (void)Gslice; (void)pvOvf; (void)stream;
#endif
}

template <int NK_T>
static void dispatchTopk(
    const float* Q_blk, const float* q_rad, const float* K_blk, const float* k_rad,
    const float* b_lse, const float* b_mean, const float* b_pm, int32_t* BlkIdx,
    int heads, int nqBlk, int nkBlk, int Gslice, float scale, cudaStream_t stream) {
#ifdef __CUDACC__
  sp80_topk_k<NK_T><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(Gslice * heads)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, BlkIdx, heads, nqBlk, nkBlk, scale);
#elif defined(LF_AF2_SP80_HOST_HOOKS)
  af2sp80_host_hooks::topk(NK_T, Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, BlkIdx,
                           heads, nqBlk, nkBlk, Gslice, scale, stream);
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad;
  (void)b_lse; (void)b_mean; (void)b_pm; (void)BlkIdx;
  (void)heads; (void)nqBlk; (void)nkBlk; (void)Gslice; (void)scale; (void)stream;
#endif
}

template <class OT, int NK_T>
static void dispatchFlash(
    const half* qkvgSlice, const half* bias, int stride, const int32_t* BlkIdx, OT* outSlice,
    int n, int heads, float scale, size_t r, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride, int nqBlk, unsigned* pvOvf, cudaStream_t stream) {
#ifdef __CUDACC__
  const dim3 grid((unsigned)nqBlk, (unsigned)(heads * ((r + 1) / 2)));
  sp80_flash_k<OT, NK_T, LF_AF2_SP80_HYB_EXP><<<grid, 128, SMEM_BYTES, stream>>>(
      qkvgSlice, bias, stride, BlkIdx, outSlice,
      n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, pvOvf);
#elif defined(LF_AF2_SP80_HOST_HOOKS)
  af2sp80_host_hooks::flash<OT>(NK_T, qkvgSlice, bias, stride, BlkIdx, outSlice,
                                n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, nqBlk, pvOvf, stream);
#else
  (void)qkvgSlice; (void)bias; (void)stride; (void)BlkIdx; (void)outSlice;
  (void)n; (void)heads; (void)scale; (void)r; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)nqBlk; (void)pvOvf; (void)stream;
#endif
}

template <class OT, int NK_T>
static bool launchInst(
    const half* qkvg, const half* bias, int stride, OT* out,
    int n, int heads, size_t rows, float scale,
    void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias) {
  if (!bias || !qkvg || !out || !metaBuf || !pvOvf || heads < 4 || heads > 16 || rows == 0 || (stride & 7) != 0) {
    return false;
  }
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out | (uintptr_t)metaBuf) & 15u) != 0) {
    return false;
  }
  const int nqBlk = (n + QB - 1) / QB;
  const int nkBlk = (n + BK - 1) / BK;
  if (n <= 0 || n > maxN() || stride < nkBlk * BK || nkBlk > MAX_NK_BLK || NK_T >= nkBlk) {
    return false;
  }
  const size_t Wd = (size_t)heads * D_HEAD;
  const size_t posStride = 4 * Wd;
  const size_t rowStride = (size_t)n * posStride;
  const size_t outPosStride = Wd;
  const size_t outRowStride = (size_t)n * Wd;
  if ((rowStride & 7) != 0 || (posStride & 7) != 0 || (outRowStride & 7) != 0 || (outPosStride & 7) != 0) {
    return false;
  }

  const MetaLayout m = layout(n, rows, heads, NK_T);
  char* base = static_cast<char*>(metaBuf);
  float* b_lse  = reinterpret_cast<float*>(base + m.offBlse);
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  float* b_pm   = reinterpret_cast<float*>(base + m.offBpm);
  float* Q_blk  = reinterpret_cast<float*>(base + m.offQblk);
  float* q_rad  = reinterpret_cast<float*>(base + m.offQrad);
  float* K_blk  = reinterpret_cast<float*>(base + m.offKblk);
  float* k_rad  = reinterpret_cast<float*>(base + m.offKrad);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

  // Compute shared bias statistics [H, NQ_BLK, NK_BLK] once per bias tensor.
  if (!reuseBias) {
    dispatchAggBias(bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk, heads, pvOvf, stream);
  }

  // Deterministic row-group-aligned slices of at most SLICE_ROWS (256 = 32 * RB).
  // Same-stream execution serializes each slice's flash reader before the next slice reuses
  // Q_blk/q_rad/K_blk/k_rad/BlkIdx, while shared b_lse/b_mean/b_pm remain untouched.
  for (size_t row0 = 0; row0 < rows; row0 += SLICE_ROWS) {
    const size_t r = (rows - row0 < SLICE_ROWS) ? (rows - row0) : SLICE_ROWS;
    const int Bslice = (int)r;
    const int Gslice = (Bslice + RB - 1) / RB;
    const half* qkvgSlice = qkvg + row0 * rowStride;
    OT* outSlice = out + row0 * outRowStride;
    dispatchPoolQk(qkvgSlice, Q_blk, q_rad, K_blk, k_rad, Bslice, n, heads, nqBlk, nkBlk, Gslice, pvOvf, stream);
    dispatchTopk<NK_T>(Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, BlkIdx, heads, nqBlk, nkBlk, Gslice, scale, stream);
    dispatchFlash<OT, NK_T>(qkvgSlice, bias, stride, BlkIdx, outSlice,
                            n, heads, scale, r, rowStride, posStride, outRowStride, outPosStride, nqBlk, pvOvf, stream);
  }
  return true;
}

template <class OT>
static bool launchTyped(
    const half* qkvg, const half* bias, int stride, OT* out,
    int n, int heads, size_t rows, float scale, int nkKeep,
    void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias) {
  if (!ready()) return false;
  switch (nkKeep) {
    case 8:  return launchInst<OT, 8>(qkvg, bias, stride, out, n, heads, rows, scale, metaBuf, pvOvf, stream, reuseBias);
    case 16: return launchInst<OT, 16>(qkvg, bias, stride, out, n, heads, rows, scale, metaBuf, pvOvf, stream, reuseBias);
    case 24: return launchInst<OT, 24>(qkvg, bias, stride, out, n, heads, rows, scale, metaBuf, pvOvf, stream, reuseBias);
    case 32: return launchInst<OT, 32>(qkvg, bias, stride, out, n, heads, rows, scale, metaBuf, pvOvf, stream, reuseBias);
    default: return false;
  }
}

static bool isMainEvoformer(const char* prefix) {
  return prefix && std::strstr(prefix, "evoformer_iteration/") != nullptr;
}
static bool isExtraEvoformer(const char* prefix) {
  return prefix && std::strstr(prefix, "extra_msa_stack/") != nullptr;
}

}  // namespace

bool enabled() {
#if LF_AF2_SP80_ENV
  return envCfg().on;
#else
  return true;
#endif
}
bool triEnabled() {
#if LF_AF2_SP80_ENV
  return envCfg().tri;
#else
  return LF_AF2_SP80_TRI != 0;
#endif
}
bool msaEnabled() {
#if LF_AF2_SP80_ENV
  return envCfg().msa;
#else
  return LF_AF2_SP80_MSA != 0;
#endif
}
int minN() {
#if LF_AF2_SP80_ENV
  return envCfg().minN;
#else
  return LF_AF2_SP80_MIN_N;
#endif
}
int maxN() {
  return LF_AF2_SP80_MAX_N;
}
int skipB() {
#if LF_AF2_SP80_ENV
  return envCfg().skipB;
#else
  return LF_AF2_SP80_SKIP_B;
#endif
}
bool extraOn() {
#if LF_AF2_SP80_ENV
  return envCfg().extra;
#else
  return LF_AF2_SP80_EXTRA != 0;
#endif
}
bool denseLast() {
#if LF_AF2_SP80_ENV
  return envCfg().denseLast;
#else
  return LF_AF2_SP80_DENSE_LAST != 0;
#endif
}
bool forceChunk() {
#if LF_AF2_SP80_ENV
  return envCfg().forceChunk;
#else
  return LF_AF2_SP80_FORCE_CHUNK != 0;
#endif
}
int triNkKeep(int n) {
#if LF_AF2_SP80_ENV
  const auto& c = envCfg();
  return ((n >= LONG_MIN_N) ? c.triKLong : c.triK) / BK;
#else
  return ((n >= LONG_MIN_N) ? LF_AF2_SP80_K_LONG : LF_AF2_SP80_K) / BK;
#endif
}
int msaNkKeep(int n) {
#if LF_AF2_SP80_ENV
  const auto& c = envCfg();
  return ((n >= LONG_MIN_N) ? c.msaKLong : c.msaK) / BK;
#else
  return ((n >= LONG_MIN_N) ? LF_AF2_SP80_MSA_K_LONG : LF_AF2_SP80_MSA_K) / BK;
#endif
}

bool ready() {
  if (!enabled()) return false;
  // Never swallow a pre-existing unrelated CUDA error or permanently cache gDevReady[dev] = 0 on one.
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  initDevTable();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    return false;
  }
  if (tState.ready[dev] >= 0) return tState.ready[dev] != 0;
  const int cached = gDevReady[dev].load(std::memory_order_acquire);
  if (cached >= 0) {
    tState.ready[dev] = cached;
    return cached != 0;
  }

  std::lock_guard<std::mutex> lk(gDevMu);
  const int lockedCached = gDevReady[dev].load(std::memory_order_acquire);
  if (lockedCached >= 0) {
    tState.ready[dev] = lockedCached;
    return lockedCached != 0;
  }
  if (cudaPeekAtLastError() != cudaSuccess) return false;

  int maj = 0, min = 0, maxSmemOptIn = 0, perSm = 0;
  if (!probeOk(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&maxSmemOptIn, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev))) {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    gDevReady[dev].store(0, std::memory_order_release);
    tState.ready[dev] = 0;
    return false;
  }

  const int cc = maj * 10 + min;
  if (cc != 80 || (size_t)maxSmemOptIn < SMEM_BYTES || (size_t)perSm < 2 * SMEM_BYTES) {
    gDevReady[dev].store(0, std::memory_order_release);
    tState.ready[dev] = 0;
    return false;
  }

  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes aP{}, aA{};
  const bool ok = cudaPeekAtLastError() == cudaSuccess &&
                  probeOk(cudaFuncGetAttributes(&aP, sp80_pool_qk_k)) &&
                  probeOk(cudaFuncGetAttributes(&aA, sp80_agg_bias_k)) &&
                  validSm80Attr(aP) && validSm80Attr(aA) &&
                  checkAndSetForNk<8>() && checkAndSetForNk<16>() &&
                  checkAndSetForNk<24>() && checkAndSetForNk<32>();
  if (!ok) {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    gDevReady[dev].store(0, std::memory_order_release);
    tState.ready[dev] = 0;
    return false;
  }

  gDevReady[dev].store(1, std::memory_order_release);
  tState.ready[dev] = 1;
  return true;
}

void foldReset() {
  tState.foldActive = false;
  tState.passDense = false;
}

void releaseDeviceTls() {
  for (int i = 0; i < MAX_DEVS; ++i) tState.ready[i] = -1;
  foldReset();
}

bool foldBegin(const FoldPolicy& p) {
  foldReset();
  if (!enabled() || !foldPolicyAllowed(p)) return false;
  if (p.L < minN() || p.L > maxN()) return false;
  if (!ready()) return false;
  tState.foldActive = true;
  tState.passDense = false;
  return true;
}

void setPassDense(bool dense) {
  tState.passDense = dense;
}

bool isFoldActive() {
  return tState.foldActive;
}

bool isPassActive() {
  return tState.foldActive && !tState.passDense;
}

bool triEligible(const char* prefix, int blk, int n, int stride, int heads, int d, int c, bool masked) {
  if (!isPassActive() || !triEnabled() || masked) return false;
  if (c != 128 || d != D_HEAD || heads != 4) return false;
  if (n < minN() || n > maxN()) return false;
  const int nkKeep = triNkKeep(n);
  const int nkBlk = (n + BK - 1) / BK;
  if ((stride & 7) != 0 || stride < nkBlk * BK) return false;
  if (nkBlk > MAX_NK_BLK || nkKeep <= 0 || nkKeep >= nkBlk) return false;
  if (blk < skipB()) return false;
  if (isMainEvoformer(prefix)) return true;
  if (extraOn() && isExtraEvoformer(prefix)) return true;
  return false;
}

bool msaEligible(const char* prefix, int blk, int n, int stride, int heads, int d, int c, bool masked, float vScale) {
  if (!isPassActive() || !msaEnabled() || masked || vScale != 1.f) return false;
  if (c != 256 || d != D_HEAD || heads != 8) return false;
  if (n < minN() || n > maxN()) return false;
  const int nkKeep = msaNkKeep(n);
  const int nkBlk = (n + BK - 1) / BK;
  if ((stride & 7) != 0 || stride < nkBlk * BK) return false;
  if (nkBlk > MAX_NK_BLK || nkKeep <= 0 || nkKeep >= nkBlk) return false;
  if (blk < skipB()) return false;
  if (isMainEvoformer(prefix)) return true;
  if (extraOn() && isExtraEvoformer(prefix)) return true;
  return false;
}

bool launchF16(const half* qkvg, const half* bias, int stride, half* out,
               int n, int heads, size_t rows, float scale, int nkKeep,
               void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias) {
  return launchTyped<half>(qkvg, bias, stride, out, n, heads, rows, scale, nkKeep, metaBuf, pvOvf, stream, reuseBias);
}

bool launchBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                int n, int heads, size_t rows, float scale, int nkKeep,
                void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias) {
  return launchTyped<__nv_bfloat16>(qkvg, bias, stride, out, n, heads, rows, scale, nkKeep, metaBuf, pvOvf, stream, reuseBias);
}

}  // namespace af2sp80
#endif
