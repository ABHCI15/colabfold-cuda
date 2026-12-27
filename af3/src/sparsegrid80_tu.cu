// sparsegrid80_tu.cu - Separate translation unit for evolved O(N^2 K) block-sparse triangle attention.
// Guarded strictly by #if LF_SPARSE_GRID80 (empty TU when 0) and device bodies guarded by __CUDA_ARCH__ >= 800
// so multi-arch builds including sm_75 compile cleanly with zero warnings.
//
// Embedded Tensor Core kernel `bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8` is emitted verbatim from
// `af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean` via bean-lang==0.5.3 (128 regs, 0 B spills, 8192 B smem on sm_86).
#include "sparsegrid80.h"
#if LF_SPARSE_GRID80
#include <cmath>
#include <cstdint>

#ifndef LF_SPARSE_GRID80_FAST_SELECTOR
#define LF_SPARSE_GRID80_FAST_SELECTOR 1
#endif

#ifndef LF_SPARSE_GRID80_TRANSPOSE
#define LF_SPARSE_GRID80_TRANSPOSE 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define SPARSEGRID80_DEV 1
#else
#define SPARSEGRID80_DEV 0
#endif

namespace sparsegrid80 {
namespace {

#if SPARSEGRID80_DEV
constexpr float INV_LOG2E = 0.6931471805599453f;
constexpr float W_BM = 0.35f;
constexpr float W_LSE = 1.0f;
#if !LF_SPARSE_GRID80_ANISO
constexpr float C_ENV = 0.45f;
constexpr float W_PM = 3.0f;
constexpr float INV_T_PM = 1.0f / 1.25f;

// K is written once and read by every query block. Group four channels
// together across keys so adjacent selector lanes read consecutive float4s.
__device__ __forceinline__ size_t k_mean_offset(int gh, int nb, int blk, int d) {
  return (((size_t)gh * (D_HEAD / 4) + d / 4) * nb + blk) * 4 + d % 4;
}
#endif
#endif
}  // namespace

#if !LF_SPARSE_GRID80_ANISO
namespace {

// ---------------------------------------------------------------------------
// Kernel 1: Direct-QKVg Warp-Per-Block Pooler (1 warp = 32 threads = D=32)
//   - Q_blk: mean Q over (sampled rows in group g) x (QB tokens) + mean L2 radius
//   - K_blk: norm-weighted mean K + mean L2 radius
// Reads gridIn128's QKVg[B, N, 16, 32] directly (zero unpack).
// ---------------------------------------------------------------------------
template <int BLK, bool NORM_WEIGHTED>
__global__ void pool_direct_qkvg_k(
    const half* __restrict__ qkvg,  // [B, N, 16, 32]
    float* __restrict__ mean_out,   // [G,H,NB,32] or transposed K [G,H,8,NB,4]
    float* __restrict__ rad_out,    // [G, H, NB]
    int B, int N, int G, int NB, int slot_offset) {
#if SPARSEGRID80_DEV
  (void)G;
  const int warp_id = threadIdx.x >> 5;
  const int d = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp_id;
  if (blk >= NB) return;

  const int gh = blockIdx.y;
  const int g = gh / HEADS;
  const int h = gh % HEADS;
  const int fh = slot_offset + h;  // 0..3 for Q, 4..7 for K

  const int b0 = g * RB;
  const int b1 = min(B, b0 + RB);
  const int t0 = blk * BLK;
  const int t1 = min(N, t0 + BLK);
  const int b_step = (RB >= 8) ? 2 : 1;

  float acc = 0.0f;
  float wsum = 0.0f;
  int count = 0;

  // On complete blocks the sample count is a constant. Keep K in registers
  // between the weighted mean and radius passes. Re-read the larger Q tile.
  if (LF_SPARSE_GRID80_FAST_SELECTOR && RB == 8 && b1 - b0 == RB && t1 - t0 == BLK) {
    constexpr int samples = RB / 2 * BLK;
    float cached[NORM_WEIGHTED ? samples : 1];
    const half* start = qkvg + (((size_t)b0 * N + t0) * 16 + fh) * 32 + d;
    auto read = [&](int j) { return __half2float(start[((size_t)(j / BLK) * 2 * N + j % BLK) * (16 * D_HEAD)]); };
#pragma unroll
    for (int j = 0; j < samples; ++j) {
      const float x = read(j);
      if constexpr (NORM_WEIGHTED) {
        cached[j] = x;
        float n2 = x * x;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) n2 += __shfl_xor_sync(~0u, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        acc += x * w;
        wsum += w;
      } else acc += x;
    }
    const float m = NORM_WEIGHTED ? (wsum > 1e-8f ? acc / wsum : 0.f) : acc / (float)samples;
    const size_t pos = (size_t)gh * NB + blk;
    if constexpr (LF_SPARSE_GRID80_TRANSPOSE && NORM_WEIGHTED)
      mean_out[k_mean_offset(gh, NB, blk, d)] = m;
    else
      mean_out[pos * 32 + d] = m;
    float rad = 0.f;
#pragma unroll
    for (int j = 0; j < samples; ++j) {
      float x;
      if constexpr (NORM_WEIGHTED) x = cached[j]; else x = read(j);
      const float diff = x - m;
      float d2 = diff * diff;
#pragma unroll
      for (int mask = 16; mask; mask >>= 1) d2 += __shfl_xor_sync(~0u, d2, mask);
      rad += sqrtf(d2 + 1e-12f);
    }
    if (!d) rad_out[pos] = rad / (float)samples;
    return;
  }
  for (int b = b0; b < b1; b += b_step) {
    const size_t b_base = (size_t)b * N;
    for (int t = t0; t < t1; ++t) {
      const size_t off = ((b_base + t) * 16 + fh) * 32 + d;
      const float v = __half2float(qkvg[off]);
      if constexpr (NORM_WEIGHTED) {
        float n2 = v * v;
        for (int mask = 16; mask > 0; mask >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        acc += v * w;
        wsum += w;
      } else {
        acc += v;
      }
      ++count;
    }
  }

  float m;
  if constexpr (NORM_WEIGHTED) {
    m = (wsum > 1e-8f) ? (acc / wsum) : 0.0f;
  } else {
    m = (count > 0) ? (acc / (float)count) : 0.0f;
  }
  if constexpr (LF_SPARSE_GRID80_TRANSPOSE && NORM_WEIGHTED)
    mean_out[k_mean_offset(gh, NB, blk, d)] = m;
  else
    mean_out[(((size_t)g * HEADS + h) * NB + blk) * 32 + d] = m;

  float rad_sum = 0.0f;
  for (int b = b0; b < b1; b += b_step) {
    const size_t b_base = (size_t)b * N;
    for (int t = t0; t < t1; ++t) {
      const size_t off = ((b_base + t) * 16 + fh) * 32 + d;
      const float diff = __half2float(qkvg[off]) - m;
      float d2 = diff * diff;
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      rad_sum += sqrtf(d2 + 1e-12f);
    }
  }
  if (d == 0) {
    rad_out[((size_t)g * HEADS + h) * NB + blk] = (count > 0) ? (rad_sum / (float)count) : 0.0f;
  }
#else
  (void)qkvg; (void)mean_out; (void)rad_out; (void)B; (void)N; (void)G; (void)NB; (void)slot_offset;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Evolved PairBias Block Aggregator (L2-resident)
// Computes per (h, qb, kb):
//   - b_lse[h, qb, kb]   = log-mean-exp over (QB x BK) in natural units
//   - b_mean[h, qb, kb]  = mean over (QB x BK) in natural units
//   - b_pmass[h, qb, kb] = softmax(b_lse / T=1.25) across kb
// One block (128 threads) per (h, qb). Supports NK_BLK <= 512.
// ---------------------------------------------------------------------------
template <int BK_T>
__global__ void agg_bias_evolved_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_lse_out,       // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_mean_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_pmass_out,     // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[MAX_NK_BLK];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];

  float local_max_t = -1e30f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * BK_T;
    const int k1 = min(N, k0 + BK_T);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    for (int q = q0; q < q1; ++q) {
      const half* row = bHead + (size_t)q * stride;
      for (int k = k0; k < k1; ++k) {
        const float v = __half2float(row[k]) * INV_LOG2E;
        if (v > mx) mx = v;
        sum += v;
        ++cnt;
      }
    }
    float esum = 0.0f;
    for (int q = q0; q < q1; ++q) {
      const half* row = bHead + (size_t)q * stride;
      for (int k = k0; k < k1; ++k) {
        const float v = __half2float(row[k]) * INV_LOG2E;
        esum += __expf(v - mx);
      }
    }
    const float lse = mx + logf(esum / (float)max(cnt, 1) + 1e-12f);
    const float mean = sum / (float)max(cnt, 1);

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * INV_T_PM;
    s_lse_t[kb] = lt;
    if (lt > local_max_t) local_max_t = lt;
  }

  for (int off = 16; off > 0; off >>= 1) local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max_t;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  __syncthreads();

  float local_esum = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float e = __expf(s_lse_t[kb] - gmax);
    s_lse_t[kb] = e;
    local_esum += e;
  }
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
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused Evolved Score + Exact Top-K + Ascending Sort + PairBias Gather
// One block (128 threads) per (g, h, qb).
// ---------------------------------------------------------------------------
template <int BK_T>
__global__ void evolved_topk_gather_bias_k(
    const float* __restrict__ Q_blk,     // [G, H, NQ_BLK, 32]
    const float* __restrict__ q_rad,     // [G, H, NQ_BLK]
    const float* __restrict__ K_blk,     // [G,H,NK_BLK,32] or [G,H,8,NK_BLK,4]
    const float* __restrict__ k_rad,     // [G, H, NK_BLK]
    const float* __restrict__ b_lse,     // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_mean,    // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_pmass,   // [H, NQ_BLK, NK_BLK]
    const half* __restrict__ bias_log2,  // [H, N, stride]
    int32_t* __restrict__ BlkIdx,        // [G, H, NQ_BLK, NK_KEEP]
    half* __restrict__ PairBias_sel,     // [G, H, N, K_KEEP]
    int N, int stride, int NQ_BLK, int NK_BLK, float scale) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x;
  const int gh = blockIdx.y;
  const int g = gh / HEADS;
  const int h = gh % HEADS;
  const int tid = threadIdx.x;

  __shared__ float s_scores[MAX_NK_BLK];
  __shared__ int s_sel[128];
  __shared__ float s_q[32];
  __shared__ float s_val[4];
  __shared__ int s_idx[4];

  const float* q_ptr = Q_blk + (((size_t)g * HEADS + h) * NQ_BLK + qb) * 32;
  if (tid < 32) s_q[tid] = q_ptr[tid];
  const float qr = q_rad[((size_t)g * HEADS + h) * NQ_BLK + qb];
  __syncthreads();

  const float* k_base = K_blk + (((size_t)g * HEADS + h) * NK_BLK) * 32;
  const float* kr_base = k_rad + ((size_t)g * HEADS + h) * NK_BLK;
  const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    float dot = 0.0f;
#if LF_SPARSE_GRID80_TRANSPOSE
    const float4* kp = reinterpret_cast<const float4*>(k_base) + kb;
#pragma unroll
    for (int d = 0; d < D_HEAD; d += 4) {
      const float4 k = kp[(d / 4) * NK_BLK];
      dot += s_q[d] * k.x;
      dot += s_q[d + 1] * k.y;
      dot += s_q[d + 2] * k.z;
      dot += s_q[d + 3] * k.w;
    }
#else
    const float* kp = k_base + (size_t)kb * 32;
#pragma unroll
    for (int d = 0; d < 32; ++d) dot += s_q[d] * kp[d];
#endif
    const float bm = b_mean[b_off + kb];
    s_scores[kb] = (dot + C_ENV * qr * kr_base[kb]) * scale
                 + W_LSE * b_lse[b_off + kb]
                 + W_PM * b_pmass[b_off + kb]
                 + W_BM * (bm > 0.0f ? bm : 0.0f);
  }
  __syncthreads();

  // Up to two keys per thread. Count strictly larger scores in parallel.
  // Compact in key order, the order Bean consumes. A tie across the cutoff
  // gives too many winners, so keep the original tie break in that case.
  bool compacted = false;
  if (LF_SPARSE_GRID80_FAST_SELECTOR && NK_KEEP == 16 && NK_BLK <= 256) {
    const float a = tid < NK_BLK ? s_scores[tid] : -1.e30f;
    const float b = tid + 128 < NK_BLK ? s_scores[tid + 128] : -1.e30f;
    int ra = 0, rb = 0;
#pragma unroll 8
    for (int j = 0; j < NK_BLK; ++j) {
      const float v = s_scores[j];
      ra += v > a;
      rb += v > b;
    }
    const unsigned lo = __ballot_sync(~0u, a > -1.e30f && ra < NK_KEEP);
    const unsigned hi = __ballot_sync(~0u, b > -1.e30f && rb < NK_KEEP);
    __shared__ unsigned wins[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (!lane) { wins[warp] = lo; wins[warp + 4] = hi; }
    __syncthreads();
    int count = 0, beforeLo = 0, beforeHi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (warp == i) beforeLo = count;
      if (warp + 4 == i) beforeHi = count;
      count += __popc(wins[i]);
    }
    compacted = count == NK_KEEP;
    if (compacted) {
      const unsigned bit = 1u << lane;
      if (lo & bit) s_sel[beforeLo + __popc(lo & (bit - 1))] = tid;
      if (hi & bit) s_sel[beforeHi + __popc(hi & (bit - 1))] = tid + 128;
    }
  }
  if (!compacted) {
    for (int r = 0; r < NK_KEEP; ++r) {
      float best_v = -1e30f;
      int best_i = 0;
      for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
        const float v = s_scores[kb];
        if (v > best_v) { best_v = v; best_i = kb; }
      }
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
      }
      if ((tid & 31) == 0) { s_val[tid >> 5] = best_v; s_idx[tid >> 5] = best_i; }
      __syncthreads();
      if (tid == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 4; ++w) {
          if (s_val[w] > fv) { fv = s_val[w]; fi = s_idx[w]; }
        }
        s_sel[r] = fi;
        s_scores[fi] = -1e30f;
      }
      __syncthreads();
    }

    if (tid == 0) {
      for (int i = 1; i < NK_KEEP; ++i) {
        const int key = s_sel[i];
        int j = i - 1;
        while (j >= 0 && s_sel[j] > key) { s_sel[j + 1] = s_sel[j]; --j; }
        s_sel[j + 1] = key;
      }
    }
  }
  __syncthreads();

  int32_t* out_idx = BlkIdx + (((size_t)g * HEADS + h) * NQ_BLK + qb) * NK_KEEP;
  for (int r = tid; r < NK_KEEP; r += blockDim.x) out_idx[r] = s_sel[r];

  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const int nq_local = q1 - q0;
  const half* bHead = bias_log2 + (size_t)h * N * stride;
  half* dst_base = PairBias_sel + (((size_t)g * HEADS + h) * N) * K_KEEP;
  const half neg_inf = __float2half(-65504.f);          // (the least half: a padding key repeats the last one)

  const int total_blks = nq_local * NK_KEEP;
  for (int u = tid; u < total_blks; u += blockDim.x) {
    const int rq = u / NK_KEEP;
    const int r = u % NK_KEEP;
    const int q = q0 + rq;
    const int phys_k0 = s_sel[r] * BK_T;
    half* dst = dst_base + (size_t)q * K_KEEP + r * BK_T;
    const half* src = bHead + (size_t)q * stride + phys_k0;
    if (phys_k0 + BK_T <= N) {
      if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      } else {
#pragma unroll
        for (int j = 0; j < BK_T; ++j) dst[j] = src[j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < BK_T; ++j) {
        dst[j] = (phys_k0 + j < N) ? src[j] : neg_inf;
      }
    }
  }
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad; (void)b_lse; (void)b_mean; (void)b_pmass;
  (void)bias_log2; (void)BlkIdx; (void)PairBias_sel; (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 4: Bean v0.5.3 Zero-Spill Direct-QKVg Tensor Core Sparse Attention
// Emitted from af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean (sha256: 070b1d8ab1917179)
// ---------------------------------------------------------------------------
#pragma nv_diag_suppress 177
namespace bean_emitted {
// Auto-generated by Bean Generic KernelIR->CUDA Backend (zero-header NVRTC)
// Program: pf_tri_dqkvg_cbias_rb8_bk8 | KernelIR fingerprint: 48c5fb1496082d17
typedef unsigned long long u64;

__device__ __forceinline__ void bean_lse_combine(float &m1, float &l1, float m2, float l2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; return; }
  float mn = fmaxf(m1, m2);
  l1 = l1 * expf(m1 - mn) + l2 * expf(m2 - mn);
  m1 = mn;
}
__device__ __forceinline__ void bean_lse_combine_fast(float &m1, float &l1, float m2, float l2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; return; }
  float mn = fmaxf(m1, m2);
  l1 = l1 * __expf(m1 - mn) + l2 * __expf(m2 - mn);
  m1 = mn;
}
__device__ __forceinline__ int bean_clamp_idx(int i, int bound) {
  if (bound <= 0) return 0;
  return (i < 0) ? 0 : ((i < bound) ? i : (bound - 1));
}
__device__ __forceinline__ int bean_wrap_idx(int i, int bound) {
  if (bound <= 0) return 0;
  int r = i % bound;
  return (r < 0) ? (r + bound) : r;
}
__device__ __forceinline__ float bean_qnan_f32() {
  return __uint_as_float(0x7FC00000u);
}
__device__ __forceinline__ float bean_fault_or(float val, const bool &fault) {
  return fault ? bean_qnan_f32() : val;
}
__device__ __forceinline__ float bean_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
  float e = expf(x); return e / (1.0f + e);
}
__device__ __forceinline__ float bean_softplus(float x) {
  return (x >= 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}
__device__ __forceinline__ float bean_logsigmoid(float x) {
  return (x >= 0.0f) ? (-log1pf(expf(-x))) : (x - log1pf(expf(x)));
}
__device__ __forceinline__ float bean_quant_i8(float x, float s) {
  if (!(s > 0.0f) || !isfinite(s) || !isfinite(x)) return __uint_as_float(0x7FC00000u);
  float q = roundf(x / s);
  q = (q < -127.0f) ? -127.0f : ((q > 127.0f) ? 127.0f : q);
  return q * s;
}
__device__ __forceinline__ void bean_welford_combine(float &c1, float &m1, float &q1, float c2, float m2, float q2) {
  if (c2 == 0.0f) return;
  if (c1 == 0.0f) { c1 = c2; m1 = m2; q1 = q2; return; }
  float c = c1 + c2; float d = m2 - m1;
  m1 = m1 + d * (c2 / c);
  q1 = q1 + q2 + d * d * (c1 * c2 / c);
  c1 = c;
}
__device__ __forceinline__ void bean_argmin_combine(float &v1, int &i1, float v2, int i2) {
  if (i2 < 0) return;
  if (i1 < 0 || v2 < v1 || (v2 == v1 && i2 < i1)) { v1 = v2; i1 = i2; }
}
__device__ __forceinline__ void bean_argmax_combine(float &v1, int &i1, float v2, int i2) {
  if (i2 < 0) return;
  if (i1 < 0 || v2 > v1 || (v2 == v1 && i2 < i1)) { v1 = v2; i1 = i2; }
}
__device__ __forceinline__ void bean_entropy_combine(float &m1, float &l1, float &s1, float m2, float l2, float s2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; s1 = s2; return; }
  float mn = fmaxf(m1, m2);
  float a1 = expf(m1 - mn), a2 = expf(m2 - mn);
  l1 = l1 * a1 + l2 * a2; s1 = s1 * a1 + s2 * a2; m1 = mn;
}
__device__ __forceinline__ int bean_floordiv(int a, int b, bool &fault) {
  if (b == 0 || (a == (-2147483647 - 1) && b == -1)) { fault = true; return 0; }
  int q = a / b, r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}
__device__ __forceinline__ int bean_mod(int a, int b, bool &fault) {
  if (b == 0 || (a == (-2147483647 - 1) && b == -1)) { fault = true; return 0; }
  int r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}
__device__ __forceinline__ float bean_bf16_to_f32(unsigned short h) {
  return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ unsigned short bean_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned short h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
#else
  unsigned int u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}
__device__ __forceinline__ float bean_f16_to_f32(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ unsigned short bean_f32_to_f16(float x) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
}
__device__ __forceinline__ unsigned int bean_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (unsigned int)bean_f32_to_bf16(a) | (((unsigned int)bean_f32_to_bf16(b)) << 16);
#endif
}
__device__ __forceinline__ uint2 bean_pack_bf16x4(float a, float b, float c, float d) {
  return make_uint2(bean_pack_bf16x2(a, b), bean_pack_bf16x2(c, d));
}
__device__ __forceinline__ uint4 bean_pack_bf16x8(float a, float b, float c, float d, float e, float f, float g, float h) {
  return make_uint4(bean_pack_bf16x2(a, b), bean_pack_bf16x2(c, d), bean_pack_bf16x2(e, f), bean_pack_bf16x2(g, h));
}
__device__ __forceinline__ float bean_exp2_approx_ftz(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}
__device__ __forceinline__ unsigned int bean_pack_f16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (unsigned int)bean_f32_to_f16(a) | (((unsigned int)bean_f32_to_f16(b)) << 16);
#endif
}
__device__ __forceinline__ uint2 bean_pack_f16x4(float a, float b, float c, float d) {
  return make_uint2(bean_pack_f16x2(a, b), bean_pack_f16x2(c, d));
}
__device__ __forceinline__ uint4 bean_pack_f16x8(float a, float b, float c, float d, float e, float f, float g, float h) {
  return make_uint4(bean_pack_f16x2(a, b), bean_pack_f16x2(c, d), bean_pack_f16x2(e, f), bean_pack_f16x2(g, h));
}
__device__ __forceinline__ void bean_atomic_add_bf16(unsigned short* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned short old = *addr, assumed;
  do {
    assumed = old;
    unsigned short nxt = bean_f32_to_bf16(bean_bf16_to_f32(assumed) + val);
    old = atomicCAS(addr, assumed, nxt);
  } while (old != assumed);
#else
  unsigned long long a_ull = (unsigned long long)addr;
  unsigned int* base = (unsigned int*)(a_ull & ~3ULL);
  unsigned int shift = (unsigned int)((a_ull & 2ULL) << 3);
  unsigned int mask = 0xFFFFu << shift;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    float cur = bean_bf16_to_f32((unsigned short)((assumed >> shift) & 0xFFFFu));
    unsigned int nxt = (assumed & ~mask) | ((unsigned int)bean_f32_to_bf16(cur + val) << shift);
    old = atomicCAS(base, assumed, nxt);
  } while (old != assumed);
#endif
}
__device__ __forceinline__ void bean_atomic_add_f16(unsigned short* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned short old = *addr, assumed;
  do {
    assumed = old;
    unsigned short nxt = bean_f32_to_f16(bean_f16_to_f32(assumed) + val);
    old = atomicCAS(addr, assumed, nxt);
  } while (old != assumed);
#else
  unsigned long long a_ull = (unsigned long long)addr;
  unsigned int* base = (unsigned int*)(a_ull & ~3ULL);
  unsigned int shift = (unsigned int)((a_ull & 2ULL) << 3);
  unsigned int mask = 0xFFFFu << shift;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    float cur = bean_f16_to_f32((unsigned short)((assumed >> shift) & 0xFFFFu));
    unsigned int nxt = (assumed & ~mask) | ((unsigned int)bean_f32_to_f16(cur + val) << shift);
    old = atomicCAS(base, assumed, nxt);
  } while (old != assumed);
#endif
}

__device__ __forceinline__ int bean_popc_u32(unsigned int x) { return (int)__popc(x); }
__device__ __forceinline__ unsigned int bean_bfe_u32(unsigned int x, int pos, int width) {
  unsigned int p = (unsigned int)(pos & 31);
  unsigned int w = (unsigned int)(width < 0 ? 0 : (width > 32 ? 32 : width));
  unsigned int out;
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(p), "r"(w));
  return out;
}
__device__ __forceinline__ unsigned int bean_bfi_u32(unsigned int dst, unsigned int src, int pos, int width) {
  unsigned int p = (unsigned int)(pos & 31);
  unsigned int w = (unsigned int)(width < 0 ? 0 : (width > 32 ? 32 : width));
  unsigned int out;
  asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(src), "r"(dst), "r"(p), "r"(w));
  return out;
}
__device__ __forceinline__ unsigned int bean_fshl_u32(unsigned int hi, unsigned int lo, int shift) {
  return __funnelshift_l(lo, hi, (unsigned int)(shift & 31));
}
__device__ __forceinline__ unsigned int bean_fshr_u32(unsigned int hi, unsigned int lo, int shift) {
  return __funnelshift_r(lo, hi, (unsigned int)(shift & 31));
}
__device__ __forceinline__ float bean_warp_lut_f32(float val, int lane) {
  unsigned int __mask = __activemask();
  int __src = lane & 31;
  unsigned int __self;
  asm("mov.u32 %0, %%laneid;" : "=r"(__self));
  int __valid = (int)((__mask >> __src) & 1u);
  float __res = __shfl_sync(__mask, val, __valid ? __src : (int)__self);
  return __valid ? __res : val;
}
__device__ __forceinline__ unsigned int bean_warp_lut_u32(unsigned int val, int lane) {
  unsigned int __mask = __activemask();
  int __src = lane & 31;
  unsigned int __self;
  asm("mov.u32 %0, %%laneid;" : "=r"(__self));
  int __valid = (int)((__mask >> __src) & 1u);
  unsigned int __res = __shfl_sync(__mask, val, __valid ? __src : (int)__self);
  return __valid ? __res : val;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ unsigned int bean_smem_u32_ptr(const void* p) {
  unsigned int addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }" : "=r"(addr) : "l"(p));
  return addr;
}
__device__ __forceinline__ void bean_cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
  unsigned int dst = bean_smem_u32_ptr(smem_dst);
  int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void bean_cp_async_cg_16_unpred(void* smem_dst, const void* gmem_src) {
  unsigned int dst = bean_smem_u32_ptr(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}
__device__ __forceinline__ void bean_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}
template <int N> __device__ __forceinline__ void bean_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void bean_ldmatrix_x4(unsigned int d[4], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x4_trans(unsigned int d[4], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x2(unsigned int d[2], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x2_trans(unsigned int d[2], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x1(unsigned int &d0, const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
      : "=r"(d0) : "r"(addr));
}
#endif

__global__ void __launch_bounds__(64)
pf_tri_dqkvg_cbias_rb8_bk8(
    const unsigned short* __restrict__ QKVg,
    const unsigned short* __restrict__ PairBias,
    const int* __restrict__ BlkIdx,
    float eff_scale,
    unsigned short* __restrict__ O,
    int B,
    int N,
    int FH,
    int D,
    int G,
    int H,
    int KB,
    int NQ_BLK,
    int NK_BLK)
{
#if SPARSEGRID80_DEV
  extern __shared__ __align__(16) unsigned char __bean_dyn_smem_raw[];
  int _flat_by = blockIdx.y;
  int _total_by = ((H) * (B));
  if (((_flat_by) >= (_total_by))) return;
  int _rem_by = _flat_by;
  int b = ((_rem_by) % (B));
  _rem_by = ((_rem_by) / (B));
  int h = _rem_by;
  int tid = threadIdx.x;
  int wid = ((tid) >> (5));
  int lane = ((tid) & (31));
  int mg = ((lane) >> (2));
  int mt = ((lane) & (3));
  int g = bean_clamp_idx((int)(((b) / (8.0f))), (int)(G));
  int hq = bean_clamp_idx((int)(h), (int)(FH));
  int hk = bean_clamp_idx((int)(((4) + (h))), (int)(FH));
  int hv = bean_clamp_idx((int)(((8) + (h))), (int)(FH));
  int hg = bean_clamp_idx((int)(((12) + (h))), (int)(FH));
  unsigned short* sK_c0 = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 0);
  unsigned short* sV = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 4096);
  bool al_q = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  bool al_k = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  bool al_v = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  float _neg_inf = __uint_as_float(0xFF800000u);
  float _s_mult = 1.0f;
  __shared__ int sBlk_k[64];
  const unsigned short* __restrict__ _Qh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(hq)) * (u64)(D)) + 0ULL);
  int _q_rstride = ((FH) * (D));
  const unsigned short* __restrict__ _Kh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(bean_clamp_idx((int)(((4) + (h))), (int)(FH)))) * (u64)(D)) + 0ULL);
  int _k_rstride = ((FH) * (D));
  const unsigned short* __restrict__ _Vh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(bean_clamp_idx((int)(((8) + (h))), (int)(FH)))) * (u64)(D)) + 0ULL);
  int _v_rstride = ((FH) * (D));
  int q_base = ((blockIdx.x) * (32));
  if (((q_base) >= (N))) return;
  int qblk = bean_clamp_idx((int)(((q_base) / (32.0f))), (int)(NQ_BLK));
  unsigned int _q_frag[2][4];
  {
    int _qr0 = ((q_base) + (((((wid) * (16))) + (mg))));
    int _qr1 = ((_qr0) + (8));
    int _q_off0 = ((_qr0) * (_q_rstride));
    int _q_off1 = ((_qr1) * (_q_rstride));
    if (al_q) {
      _q_frag[0][0] = ((((((_qr0) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((0) + (((mt) * (2)))))))]))) : (0));
      _q_frag[0][1] = ((((((_qr1) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((0) + (((mt) * (2)))))))]))) : (0));
      _q_frag[0][2] = ((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[0][3] = ((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[1][0] = ((((((_qr0) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((16) + (((mt) * (2)))))))]))) : (0));
      _q_frag[1][1] = ((((((_qr1) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((16) + (((mt) * (2)))))))]))) : (0));
      _q_frag[1][2] = ((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[1][3] = ((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (8)))))]))) : (0));
    } else {
      _q_frag[0][0] = ((((((((_qr0) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((0) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][1] = ((((((((_qr1) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((0) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][2] = ((((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((((0) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((((0) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][3] = ((((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((((0) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((((0) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][0] = ((((((((_qr0) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((16) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][1] = ((((((((_qr1) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((16) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][2] = ((((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((((16) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((((16) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][3] = ((((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((((16) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((((16) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
    }
  }
  for (int d0 = 0; d0 < D; d0 += 32) {
    float O_acc[1][4][4];
    #pragma unroll
    for (int __i = 0; __i < 1; ++__i)
      #pragma unroll
      for (int __j = 0; __j < 4; ++__j)
        #pragma unroll
        for (int __k = 0; __k < 4; ++__k) O_acc[__i][__j][__k] = 0.0f;
    float m_acc[2];
    #pragma unroll
    for (int __i = 0; __i < 2; ++__i) m_acc[__i] = _neg_inf;
    float l_acc[2];
    #pragma unroll
    for (int __i = 0; __i < 2; ++__i) l_acc[__i] = 0.0f;
    if (((0) < (KB))) {
      int _k_slot = 0;
      for (int c0 = 0; c0 < KB; c0 += 64) {
        float S_acc_c0[1][8][4];
        int c_len = ((((((c0) + (64))) < (KB))) ? (64) : (((KB) - (c0))));
        for (int _g_ri_bk = tid; _g_ri_bk < 64; _g_ri_bk += 64) {
          int _g_rm_bk = ((c0) + (_g_ri_bk));
          int _g_bk_bk = ((((((_g_rm_bk) >> (3))) < (0))) ? (0) : (((((((_g_rm_bk) >> (3))) >= (NK_BLK))) ? (((NK_BLK) - (1))) : (((_g_rm_bk) >> (3))))));
          int _g_raw_bk = ((((_g_rm_bk) < (KB))) ? (BlkIdx[(((((((u64)(bean_clamp_idx((int)(((b) / (8.0f))), (int)(G))) * (u64)(H)) + (u64)(h)) * (u64)(NQ_BLK)) + (u64)(bean_clamp_idx((int)(((q_base) / (32.0f))), (int)(NQ_BLK)))) * (u64)(NK_BLK)) + (u64)(_g_bk_bk))]) : (0));
          int _g_pr_bk = ((((_g_raw_bk) * (8))) + (((_g_rm_bk) & (7))));
          int _g_cl_bk = ((((_g_pr_bk) < (0))) ? (0) : (((((_g_pr_bk) >= (N))) ? (((N) - (1))) : (_g_pr_bk))));
          sBlk_k[_g_ri_bk] = _g_cl_bk;
        }
        __syncthreads();
        if (((al_k) && (((((((c0) + (64))) <= (KB))) && (((((0) + (32))) <= (D))))))) {
          #pragma unroll 4
          for (int idx = tid; idx < 256; idx += 64) {
            int c_i = ((idx) >> (2));
            int k8_i = ((idx) & (3));
            int _gkv = sBlk_k[c_i];
            int _gk = ((k8_i) << (3));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            bean_cp_async_cg_16_unpred(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)], _Kh + (unsigned int)(((((_gkv) * (_k_rstride))) + (_gk))));
            #else
            *reinterpret_cast<uint4*>(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)]) = *reinterpret_cast<const uint4*>(_Kh + (unsigned int)(((((_gkv) * (_k_rstride))) + (_gk))));
            #endif
          }
        } else {
          for (int idx = tid; idx < 256; idx += 64) {
            int c_i = ((idx) >> (2));
            int k8_i = ((idx) & (3));
            int _gkv = ((c0) + (c_i));
            int _pkv = sBlk_k[c_i];
            int _gk = ((k8_i) << (3));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if ((al_k) && ((_gk) + 8 <= (D))) {
              bean_cp_async_cg_16(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)], _Kh + (unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))), (((_gkv) < (KB))));
            } else {
              bool __rv = (((_gkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3) + __e] = (__rv && ((_gk) + __e < (D))) ? _Kh[(unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))) + __e] : 0u;
              }
            }
            #else
            {
              bool __rv = (((_gkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3) + __e] = (__rv && ((_gk) + __e < (D))) ? _Kh[(unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))) + __e] : 0u;
              }
            }
            #endif
          }
        }
        if (((al_v) && (((((((c0) + (64))) <= (KB))) && (((((d0) + (32))) <= (D))))))) {
          #pragma unroll 4
          for (int idx = tid; idx < 256; idx += 64) {
            int _vj = ((idx) >> (2));
            int _vd8 = ((idx) & (3));
            int _vkv = sBlk_k[_vj];
            int _vd = ((d0) + (((_vd8) << (3))));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            bean_cp_async_cg_16_unpred(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)], _Vh + (unsigned int)(((((_vkv) * (_v_rstride))) + (_vd))));
            #else
            *reinterpret_cast<uint4*>(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)]) = *reinterpret_cast<const uint4*>(_Vh + (unsigned int)(((((_vkv) * (_v_rstride))) + (_vd))));
            #endif
          }
        } else {
          for (int idx = tid; idx < 256; idx += 64) {
            int _vj = ((idx) >> (2));
            int _vd8 = ((idx) & (3));
            int _vkv = ((c0) + (_vj));
            int _pvkv = sBlk_k[_vj];
            int _vd = ((d0) + (((_vd8) << (3))));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if ((al_v) && ((_vd) + 8 <= (D))) {
              bean_cp_async_cg_16(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)], _Vh + (unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))), (((_vkv) < (KB))));
            } else {
              bool __rv = (((_vkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3) + __e] = (__rv && ((_vd) + __e < (D))) ? _Vh[(unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))) + __e] : 0u;
              }
            }
            #else
            {
              bool __rv = (((_vkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3) + __e] = (__rv && ((_vd) + __e < (D))) ? _Vh[(unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))) + __e] : 0u;
              }
            }
            #endif
          }
        }
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        bean_cp_async_commit();
        #endif
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        bean_cp_async_wait<0>();
        #endif
        __syncthreads();
        S_acc_c0[0][0][0] = 0.0f;
        S_acc_c0[0][0][1] = 0.0f;
        S_acc_c0[0][0][2] = 0.0f;
        S_acc_c0[0][0][3] = 0.0f;
        S_acc_c0[0][1][0] = 0.0f;
        S_acc_c0[0][1][1] = 0.0f;
        S_acc_c0[0][1][2] = 0.0f;
        S_acc_c0[0][1][3] = 0.0f;
        S_acc_c0[0][2][0] = 0.0f;
        S_acc_c0[0][2][1] = 0.0f;
        S_acc_c0[0][2][2] = 0.0f;
        S_acc_c0[0][2][3] = 0.0f;
        S_acc_c0[0][3][0] = 0.0f;
        S_acc_c0[0][3][1] = 0.0f;
        S_acc_c0[0][3][2] = 0.0f;
        S_acc_c0[0][3][3] = 0.0f;
        S_acc_c0[0][4][0] = 0.0f;
        S_acc_c0[0][4][1] = 0.0f;
        S_acc_c0[0][4][2] = 0.0f;
        S_acc_c0[0][4][3] = 0.0f;
        S_acc_c0[0][5][0] = 0.0f;
        S_acc_c0[0][5][1] = 0.0f;
        S_acc_c0[0][5][2] = 0.0f;
        S_acc_c0[0][5][3] = 0.0f;
        S_acc_c0[0][6][0] = 0.0f;
        S_acc_c0[0][6][1] = 0.0f;
        S_acc_c0[0][6][2] = 0.0f;
        S_acc_c0[0][6][3] = 0.0f;
        S_acc_c0[0][7][0] = 0.0f;
        S_acc_c0[0][7][1] = 0.0f;
        S_acc_c0[0][7][2] = 0.0f;
        S_acc_c0[0][7][3] = 0.0f;
        #pragma unroll 2
        for (int __ks = 0; __ks < 32; __ks += 16) {
          int __mo = (((wid) * (16))), __no = (0);
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          unsigned int __fA[1][4];
          int __kt = (__ks >> 4);
          __fA[0][0] = _q_frag[__kt][0];
          __fA[0][1] = _q_frag[__kt][1];
          __fA[0][2] = _q_frag[__kt][2];
          __fA[0][3] = _q_frag[__kt][3];
          unsigned int __kv[2][4];
          {
            int __rB = __no + (0) * 16 + ((lane >> 4) * 8) + (lane & 7);
            int __k8B = (__ks >> 3) + ((lane >> 3) & 1);
            bean_ldmatrix_x4(__kv[0], &sK_c0[(_k_slot) * 2048 + __rB * 32 + ((__k8B ^ (__rB & 3)) << 3)]);
          }
          #pragma unroll
          for (int __tp = 0; __tp < 4; ++__tp) {
            if (__tp + 1 < 4) {
              {
                int __rB = __no + (__tp + 1) * 16 + ((lane >> 4) * 8) + (lane & 7);
                int __k8B = (__ks >> 3) + ((lane >> 3) & 1);
                bean_ldmatrix_x4(__kv[(__tp + 1) & 1], &sK_c0[(_k_slot) * 2048 + __rB * 32 + ((__k8B ^ (__rB & 3)) << 3)]);
              }
            }
            int __cur = __tp & 1;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(S_acc_c0[0][2 * __tp][0]), "+f"(S_acc_c0[0][2 * __tp][1]), "+f"(S_acc_c0[0][2 * __tp][2]), "+f"(S_acc_c0[0][2 * __tp][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][0]), "r"(__kv[__cur][1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(S_acc_c0[0][2 * __tp + 1][0]), "+f"(S_acc_c0[0][2 * __tp + 1][1]), "+f"(S_acc_c0[0][2 * __tp + 1][2]), "+f"(S_acc_c0[0][2 * __tp + 1][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][2]), "r"(__kv[__cur][3]));
          }
        #else
          #pragma unroll
          for (int __kk = 0; __kk < 16; ++__kk) {
            int __k_cur = __ks + __kk;
            float __va0[1], __va1[1], __vb0[8], __vb1[8];
            int __kt = (__ks >> 4);
            int __src_ln = (mg << 2) | ((__kk & 7) >> 1);
            unsigned int __uA0 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? _q_frag[__kt][0] : _q_frag[__kt][2]), __src_ln);
            unsigned int __uA1 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? _q_frag[__kt][1] : _q_frag[__kt][3]), __src_ln);
            __va0[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA0 >> 16) : (__uA0 & 0xFFFFu)));
            __va1[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA1 >> 16) : (__uA1 & 0xFFFFu)));
            #pragma unroll
            for (int __tn = 0; __tn < 8; ++__tn) {
              int __c0 = __no + __tn * 8 + 2 * mt, __c1 = __c0 + 1;
              __vb0[__tn] = bean_f16_to_f32(sK_c0[(_k_slot) * 2048 + (__c0) * 32 + ((((__k_cur) >> 3) ^ ((__c0) & 3)) << 3) + ((__k_cur) & 7)]);
              __vb1[__tn] = bean_f16_to_f32(sK_c0[(_k_slot) * 2048 + (__c1) * 32 + ((((__k_cur) >> 3) ^ ((__c1) & 3)) << 3) + ((__k_cur) & 7)]);
            }
            #pragma unroll
            for (int __tm = 0; __tm < 1; ++__tm) {
              #pragma unroll
              for (int __tn = 0; __tn < 8; ++__tn) {
                S_acc_c0[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], S_acc_c0[__tm][__tn][0]);
                S_acc_c0[__tm][__tn][1] = fmaf(__va0[__tm], __vb1[__tn], S_acc_c0[__tm][__tn][1]);
                S_acc_c0[__tm][__tn][2] = fmaf(__va1[__tm], __vb0[__tn], S_acc_c0[__tm][__tn][2]);
                S_acc_c0[__tm][__tn][3] = fmaf(__va1[__tm], __vb1[__tn], S_acc_c0[__tm][__tn][3]);
              }
            }
          }
        #endif
        }
        if (((D) > (32))) {
          int _xqr0 = ((q_base) + (((((wid) * (16))) + (mg))));
          int _xqr1 = ((((q_base) + (((((wid) * (16))) + (mg))))) + (8));
          bool _xq0_ok = ((_xqr0) < (N));
          bool _xq1_ok = ((_xqr1) < (N));
          int _xq0_b = ((_xqr0) * (_q_rstride));
          int _xq1_b = ((_xqr1) * (_q_rstride));
          int _xk_c0 = ((((((c0) + (((mt) * (2))))) * (_k_rstride))) + (0));
          #pragma unroll 1
          for (int _kb = 32; _kb < D; _kb += 1) {
            float _xq0 = ((_xq0_ok) ? (bean_f16_to_f32(_Qh[(unsigned int)(((_xq0_b) + (_kb)))])) : (0.0f));
            float _xq1 = ((_xq1_ok) ? (bean_f16_to_f32(_Qh[(unsigned int)(((_xq1_b) + (_kb)))])) : (0.0f));
            float _xk0 = 0.0f;
            float _xk1 = 0.0f;
            _xk0 = ((((((0) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((0) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((0) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((0) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][0][0] = fmaf(_xq0, _xk0, S_acc_c0[0][0][0]);
            S_acc_c0[0][0][1] = fmaf(_xq0, _xk1, S_acc_c0[0][0][1]);
            S_acc_c0[0][0][2] = fmaf(_xq1, _xk0, S_acc_c0[0][0][2]);
            S_acc_c0[0][0][3] = fmaf(_xq1, _xk1, S_acc_c0[0][0][3]);
            _xk0 = ((((((8) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((8) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((8) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((8) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][1][0] = fmaf(_xq0, _xk0, S_acc_c0[0][1][0]);
            S_acc_c0[0][1][1] = fmaf(_xq0, _xk1, S_acc_c0[0][1][1]);
            S_acc_c0[0][1][2] = fmaf(_xq1, _xk0, S_acc_c0[0][1][2]);
            S_acc_c0[0][1][3] = fmaf(_xq1, _xk1, S_acc_c0[0][1][3]);
            _xk0 = ((((((16) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((16) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((16) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((16) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][2][0] = fmaf(_xq0, _xk0, S_acc_c0[0][2][0]);
            S_acc_c0[0][2][1] = fmaf(_xq0, _xk1, S_acc_c0[0][2][1]);
            S_acc_c0[0][2][2] = fmaf(_xq1, _xk0, S_acc_c0[0][2][2]);
            S_acc_c0[0][2][3] = fmaf(_xq1, _xk1, S_acc_c0[0][2][3]);
            _xk0 = ((((((24) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((24) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((24) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((24) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][3][0] = fmaf(_xq0, _xk0, S_acc_c0[0][3][0]);
            S_acc_c0[0][3][1] = fmaf(_xq0, _xk1, S_acc_c0[0][3][1]);
            S_acc_c0[0][3][2] = fmaf(_xq1, _xk0, S_acc_c0[0][3][2]);
            S_acc_c0[0][3][3] = fmaf(_xq1, _xk1, S_acc_c0[0][3][3]);
            _xk0 = ((((((32) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((32) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((32) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((32) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][4][0] = fmaf(_xq0, _xk0, S_acc_c0[0][4][0]);
            S_acc_c0[0][4][1] = fmaf(_xq0, _xk1, S_acc_c0[0][4][1]);
            S_acc_c0[0][4][2] = fmaf(_xq1, _xk0, S_acc_c0[0][4][2]);
            S_acc_c0[0][4][3] = fmaf(_xq1, _xk1, S_acc_c0[0][4][3]);
            _xk0 = ((((((40) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((40) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((40) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((40) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][5][0] = fmaf(_xq0, _xk0, S_acc_c0[0][5][0]);
            S_acc_c0[0][5][1] = fmaf(_xq0, _xk1, S_acc_c0[0][5][1]);
            S_acc_c0[0][5][2] = fmaf(_xq1, _xk0, S_acc_c0[0][5][2]);
            S_acc_c0[0][5][3] = fmaf(_xq1, _xk1, S_acc_c0[0][5][3]);
            _xk0 = ((((((48) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((48) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((48) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((48) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][6][0] = fmaf(_xq0, _xk0, S_acc_c0[0][6][0]);
            S_acc_c0[0][6][1] = fmaf(_xq0, _xk1, S_acc_c0[0][6][1]);
            S_acc_c0[0][6][2] = fmaf(_xq1, _xk0, S_acc_c0[0][6][2]);
            S_acc_c0[0][6][3] = fmaf(_xq1, _xk1, S_acc_c0[0][6][3]);
            _xk0 = ((((((56) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((56) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((56) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((56) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][7][0] = fmaf(_xq0, _xk0, S_acc_c0[0][7][0]);
            S_acc_c0[0][7][1] = fmaf(_xq0, _xk1, S_acc_c0[0][7][1]);
            S_acc_c0[0][7][2] = fmaf(_xq1, _xk0, S_acc_c0[0][7][2]);
            S_acc_c0[0][7][3] = fmaf(_xq1, _xk1, S_acc_c0[0][7][3]);
          }
        }
        {
          int _gq_h = ((q_base) + (((((wid) * (16))) + (((mg) + (0))))));
          if (((((_gq_h) < (N))) && (((((0) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (0ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][0] = sc;
          } else {
            S_acc_c0[0][0][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((1) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (1ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][1] = sc;
          } else {
            S_acc_c0[0][0][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((8) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (8ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][0] = sc;
          } else {
            S_acc_c0[0][1][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((9) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (9ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][1] = sc;
          } else {
            S_acc_c0[0][1][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((16) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (16ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][0] = sc;
          } else {
            S_acc_c0[0][2][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((17) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (17ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][1] = sc;
          } else {
            S_acc_c0[0][2][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((24) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (24ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][0] = sc;
          } else {
            S_acc_c0[0][3][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((25) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (25ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][1] = sc;
          } else {
            S_acc_c0[0][3][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((32) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (32ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][0] = sc;
          } else {
            S_acc_c0[0][4][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((33) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (33ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][1] = sc;
          } else {
            S_acc_c0[0][4][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((40) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (40ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][0] = sc;
          } else {
            S_acc_c0[0][5][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((41) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (41ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][1] = sc;
          } else {
            S_acc_c0[0][5][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((48) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (48ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][0] = sc;
          } else {
            S_acc_c0[0][6][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((49) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (49ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][1] = sc;
          } else {
            S_acc_c0[0][6][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((56) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (56ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][0] = sc;
          } else {
            S_acc_c0[0][7][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((57) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (57ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][1] = sc;
          } else {
            S_acc_c0[0][7][1] = _neg_inf;
          }
          float _m_loc = S_acc_c0[0][0][0];
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][0][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][1]);
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _m_loc = fmaxf(_m_loc, __shfl_xor_sync(0xffffffffu, _m_loc, __off));
          }
          float _m_old = m_acc[0];
          float _m_new = fmaxf(_m_old, _m_loc);
          float _m_sub = ((((_m_new) > (-1e+38f))) ? (_m_new) : (0.0f));
          float _neg_m_sc = (((-(_m_sub))) * (_s_mult));
          if (((_m_new) > (_m_old))) {
            float _l_old = l_acc[0];
            if (((_l_old) > (0.0f))) {
              float _alpha = expf(((((_m_old) - (_m_sub))) * (_s_mult)));
              l_acc[0] = ((_l_old) * (_alpha));
              O_acc[0][0][0] = ((O_acc[0][0][0]) * (_alpha));
              O_acc[0][0][1] = ((O_acc[0][0][1]) * (_alpha));
              O_acc[0][1][0] = ((O_acc[0][1][0]) * (_alpha));
              O_acc[0][1][1] = ((O_acc[0][1][1]) * (_alpha));
              O_acc[0][2][0] = ((O_acc[0][2][0]) * (_alpha));
              O_acc[0][2][1] = ((O_acc[0][2][1]) * (_alpha));
              O_acc[0][3][0] = ((O_acc[0][3][0]) * (_alpha));
              O_acc[0][3][1] = ((O_acc[0][3][1]) * (_alpha));
            }
            m_acc[0] = _m_new;
          }
          float _l_blk = 0.0f;
          float _p0 = 0.0f;
          float _p1 = 0.0f;
          _p0 = expf(((((S_acc_c0[0][0][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][0][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][0][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][1][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][1][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][1][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][2][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][2][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][2][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][3][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][3][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][3][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][4][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][4][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][4][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][5][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][5][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][5][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][6][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][6][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][6][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][7][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][7][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][7][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _l_blk += __shfl_xor_sync(0xffffffffu, _l_blk, __off);
          }
          l_acc[0] = ((l_acc[0]) + (_l_blk));
        }
        {
          int _gq_h = ((q_base) + (((((wid) * (16))) + (((mg) + (8))))));
          if (((((_gq_h) < (N))) && (((((0) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (0ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][2] = sc;
          } else {
            S_acc_c0[0][0][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((1) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (1ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][3] = sc;
          } else {
            S_acc_c0[0][0][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((8) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (8ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][2] = sc;
          } else {
            S_acc_c0[0][1][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((9) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (9ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][3] = sc;
          } else {
            S_acc_c0[0][1][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((16) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (16ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][2] = sc;
          } else {
            S_acc_c0[0][2][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((17) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (17ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][3] = sc;
          } else {
            S_acc_c0[0][2][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((24) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (24ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][2] = sc;
          } else {
            S_acc_c0[0][3][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((25) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (25ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][3] = sc;
          } else {
            S_acc_c0[0][3][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((32) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (32ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][2] = sc;
          } else {
            S_acc_c0[0][4][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((33) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (33ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][3] = sc;
          } else {
            S_acc_c0[0][4][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((40) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (40ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][2] = sc;
          } else {
            S_acc_c0[0][5][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((41) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (41ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][3] = sc;
          } else {
            S_acc_c0[0][5][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((48) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (48ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][2] = sc;
          } else {
            S_acc_c0[0][6][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((49) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (49ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][3] = sc;
          } else {
            S_acc_c0[0][6][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((56) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (56ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][2] = sc;
          } else {
            S_acc_c0[0][7][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((57) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (57ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][3] = sc;
          } else {
            S_acc_c0[0][7][3] = _neg_inf;
          }
          float _m_loc = S_acc_c0[0][0][2];
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][0][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][3]);
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _m_loc = fmaxf(_m_loc, __shfl_xor_sync(0xffffffffu, _m_loc, __off));
          }
          float _m_old = m_acc[1];
          float _m_new = fmaxf(_m_old, _m_loc);
          float _m_sub = ((((_m_new) > (-1e+38f))) ? (_m_new) : (0.0f));
          float _neg_m_sc = (((-(_m_sub))) * (_s_mult));
          if (((_m_new) > (_m_old))) {
            float _l_old = l_acc[1];
            if (((_l_old) > (0.0f))) {
              float _alpha = expf(((((_m_old) - (_m_sub))) * (_s_mult)));
              l_acc[1] = ((_l_old) * (_alpha));
              O_acc[0][0][2] = ((O_acc[0][0][2]) * (_alpha));
              O_acc[0][0][3] = ((O_acc[0][0][3]) * (_alpha));
              O_acc[0][1][2] = ((O_acc[0][1][2]) * (_alpha));
              O_acc[0][1][3] = ((O_acc[0][1][3]) * (_alpha));
              O_acc[0][2][2] = ((O_acc[0][2][2]) * (_alpha));
              O_acc[0][2][3] = ((O_acc[0][2][3]) * (_alpha));
              O_acc[0][3][2] = ((O_acc[0][3][2]) * (_alpha));
              O_acc[0][3][3] = ((O_acc[0][3][3]) * (_alpha));
            }
            m_acc[1] = _m_new;
          }
          float _l_blk = 0.0f;
          float _p0 = 0.0f;
          float _p1 = 0.0f;
          _p0 = expf(((((S_acc_c0[0][0][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][0][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][0][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][1][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][1][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][1][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][2][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][2][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][2][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][3][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][3][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][3][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][4][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][4][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][4][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][5][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][5][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][5][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][6][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][6][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][6][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][7][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][7][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][7][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _l_blk += __shfl_xor_sync(0xffffffffu, _l_blk, __off);
          }
          l_acc[1] = ((l_acc[1]) + (_l_blk));
        }
        #pragma unroll 4
        for (int __ks = 0; __ks < 64; __ks += 16) {
          int __mo = (((wid) * (16))), __no = (0);
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          unsigned int __fA[1][4];
          int __kt = (__ks >> 4);
          __fA[0][0] = __float_as_uint(S_acc_c0[0][2 * __kt][0]);
          __fA[0][1] = __float_as_uint(S_acc_c0[0][2 * __kt][2]);
          __fA[0][2] = __float_as_uint(S_acc_c0[0][2 * __kt + 1][0]);
          __fA[0][3] = __float_as_uint(S_acc_c0[0][2 * __kt + 1][2]);
          unsigned int __kv[2][4];
          {
            int __rB = __ks + (lane & 15);
            int __n8B = (__no >> 3) + (0) * 2 + ((lane >> 4) & 1);
            bean_ldmatrix_x4_trans(__kv[0], &sV[__rB * 32 + ((__n8B ^ (__rB & 3)) << 3)]);
          }
          #pragma unroll
          for (int __tp = 0; __tp < 2; ++__tp) {
            if (__tp + 1 < 2) {
              {
                int __rB = __ks + (lane & 15);
                int __n8B = (__no >> 3) + (__tp + 1) * 2 + ((lane >> 4) & 1);
                bean_ldmatrix_x4_trans(__kv[(__tp + 1) & 1], &sV[__rB * 32 + ((__n8B ^ (__rB & 3)) << 3)]);
              }
            }
            int __cur = __tp & 1;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(O_acc[0][2 * __tp][0]), "+f"(O_acc[0][2 * __tp][1]), "+f"(O_acc[0][2 * __tp][2]), "+f"(O_acc[0][2 * __tp][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][0]), "r"(__kv[__cur][1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(O_acc[0][2 * __tp + 1][0]), "+f"(O_acc[0][2 * __tp + 1][1]), "+f"(O_acc[0][2 * __tp + 1][2]), "+f"(O_acc[0][2 * __tp + 1][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][2]), "r"(__kv[__cur][3]));
          }
        #else
          #pragma unroll
          for (int __kk = 0; __kk < 16; ++__kk) {
            int __k_cur = __ks + __kk;
            float __va0[1], __va1[1], __vb0[4], __vb1[4];
            int __kt = (__ks >> 4);
            int __src_ln = (mg << 2) | ((__kk & 7) >> 1);
            unsigned int __uA0 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? __float_as_uint(S_acc_c0[0][2 * __kt][0]) : __float_as_uint(S_acc_c0[0][2 * __kt + 1][0])), __src_ln);
            unsigned int __uA1 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? __float_as_uint(S_acc_c0[0][2 * __kt][2]) : __float_as_uint(S_acc_c0[0][2 * __kt + 1][2])), __src_ln);
            __va0[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA0 >> 16) : (__uA0 & 0xFFFFu)));
            __va1[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA1 >> 16) : (__uA1 & 0xFFFFu)));
            #pragma unroll
            for (int __tn = 0; __tn < 4; ++__tn) {
              int __c0 = __no + __tn * 8 + 2 * mt, __c1 = __c0 + 1;
              __vb0[__tn] = bean_f16_to_f32(sV[(__k_cur) * 32 + ((((__c0) >> 3) ^ ((__k_cur) & 3)) << 3) + ((__c0) & 7)]);
              __vb1[__tn] = bean_f16_to_f32(sV[(__k_cur) * 32 + ((((__c1) >> 3) ^ ((__k_cur) & 3)) << 3) + ((__c1) & 7)]);
            }
            #pragma unroll
            for (int __tm = 0; __tm < 1; ++__tm) {
              #pragma unroll
              for (int __tn = 0; __tn < 4; ++__tn) {
                O_acc[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], O_acc[__tm][__tn][0]);
                O_acc[__tm][__tn][1] = fmaf(__va0[__tm], __vb1[__tn], O_acc[__tm][__tn][1]);
                O_acc[__tm][__tn][2] = fmaf(__va1[__tm], __vb0[__tn], O_acc[__tm][__tn][2]);
                O_acc[__tm][__tn][3] = fmaf(__va1[__tm], __vb1[__tn], O_acc[__tm][__tn][3]);
              }
            }
          }
        #endif
        }
        __syncthreads();
      }
    }
    {
      int _gq_out = ((q_base) + (((((wid) * (16))) + (((mg) + (0))))));
      if (((_gq_out) < (N))) {
        if (((((d0) + (((0) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][0][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((1) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][0][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((8) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][1][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((9) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][1][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((16) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][2][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((17) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][2][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((24) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][3][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((25) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][3][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
      }
    }
    {
      int _gq_out = ((q_base) + (((((wid) * (16))) + (((mg) + (8))))));
      if (((_gq_out) < (N))) {
        if (((((d0) + (((0) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][0][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((1) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][0][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((8) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][1][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((9) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][1][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((16) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][2][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((17) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][2][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((24) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][3][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((25) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][3][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
      }
    }
  }
#else
  (void)QKVg; (void)PairBias; (void)BlkIdx; (void)eff_scale; (void)O;
  (void)B; (void)N; (void)FH; (void)D; (void)G; (void)H; (void)KB; (void)NQ_BLK; (void)NK_BLK;
#endif
}
}  // namespace bean_emitted
#pragma nv_diag_default 177

#ifndef LF_SPARSE_GRID80_FIXED
#define LF_SPARSE_GRID80_FIXED 0
#endif
#if LF_SPARSE_GRID80_FIXED && LF_SPARSE_GRID80_K == 128
namespace {
thread_local bool fixed80 = false;

#if SPARSEGRID80_DEV
__device__ __forceinline__ void sparseMma(float* x, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

// Two warps compute the two halves of one 32-query block. The same 64-key
// slabs, FP32 reductions and half probability fragments as the emitted kernel.
__global__ void __launch_bounds__(64, 8)
sparseFixed128K(const half* __restrict__ qkvg, const half* __restrict__ selected,
                const int* __restrict__ indices, half* __restrict__ out, int n, float scale) {
#if SPARSEGRID80_DEV
  using namespace bean_emitted;
  static_assert(HEADS == 4 && D_HEAD == 32 && QB == 32 && BK == 8 && RB == 8);
  const int b = blockIdx.y >> 2, h = blockIdx.y & 3;
  const int gh = (b >> 3) * 4 + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = blockIdx.x * 32 + warp * 16 + (lane >> 2);
  const int pair = (lane & 3) * 2;
  const half* base = qkvg + (size_t)b * n * 512 + h * 32;
  const int* ids = indices + ((size_t)gh * gridDim.x + blockIdx.x) * 16;
  extern __shared__ __align__(16) half sm[];
  // Each warp fetches a single block index per 8x32 strip. Stage both
  // slabs before the first wait, with K and V sharing the gather address.
#pragma unroll
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int row = 16 * i + (tid >> 2);
      int phys = min(ids[8 * s + 2 * i + warp] * 8 + (row & 7), n - 1);
      const half* k = base + phys * 512 + 128 + (tid & 3) * 8;
      half* dst = sm + s * 4096 + row * 32 + (((tid & 3) ^ (row & 3)) * 8);
      bean_cp_async_cg_16_unpred(dst, k);
      bean_cp_async_cg_16_unpred(dst + 2048, k + 128);
    }
    bean_cp_async_commit();
  }

  unsigned q[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    // Padded queries use a live row for the shared MMA and never store.
    int pos = min(q0 + 8 * j, n - 1);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      q[k >> 1][2 * (k & 1) + j] = *reinterpret_cast<const unsigned*>(base + pos * 512 + k * 8 + pair);
  }
  float acc[4][4] = {}, mx[2] = {-INFINITY, -INFINITY}, denom[2] = {};
  // Keep just one slab of scores and bias live at a time.
#pragma unroll 1
  for (int s = 0; s < 2; ++s) {
    const half* k = sm + s * 4096;
    const half* v = k + 2048;
    half2 bias[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int pos = min(q0 + j * 8, n - 1);
      const half* ptr = selected + ((size_t)gh * n + pos) * 128 + s * 64 + pair;
#pragma unroll
      for (int t = 0; t < 8; ++t) bias[j][t] = *reinterpret_cast<const half2*>(ptr + t * 8);
    }
    if (s == 0) bean_cp_async_wait<1>();
    else bean_cp_async_wait<0>();
    __syncthreads();
    float score[8][4] = {};
#pragma unroll
    for (int d = 0; d < 2; ++d) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        unsigned frag[4];
        int r = t * 16 + (lane >> 4) * 8 + (lane & 7);
        int c = 2 * d + ((lane >> 3) & 1);
        bean_ldmatrix_x4(frag, k + r * 32 + (c ^ (r & 3)) * 8);
        sparseMma(score[2 * t], q[d], frag);
        sparseMma(score[2 * t + 1], q[d], frag + 2);
      }
    }

    unsigned prob[8][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float peak = -INFINITY;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float2 y = __half22float2(bias[j][t]);
        float* x = &score[t][2 * j];
        x[0] = fmaf(x[0], scale, y.x * 0.69314718f);
        x[1] = fmaf(x[1], scale, y.y * 0.69314718f);
        peak = fmaxf(fmaxf(peak, x[0]), x[1]);
      }
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
      float next = fmaxf(mx[j], peak);
      float ref = next > -1e38f ? next : 0.f;
      if (s && next > mx[j] && denom[j] > 0.f) {
        float rescale = expf(mx[j] - ref);
        denom[j] *= rescale;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          acc[d][2 * j] *= rescale;
          acc[d][2 * j + 1] *= rescale;
        }
      }
      mx[j] = next;
      float sum = 0.f;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float p0 = expf(score[t][2 * j] - ref);
        float p1 = expf(score[t][2 * j + 1] - ref);
        sum += p0 + p1;
        prob[t][j] = bean_pack_f16x2(p0, p1);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      denom[j] += sum;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      unsigned p[4] = {prob[2*t][0], prob[2*t][1], prob[2*t+1][0], prob[2*t+1][1]};
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        unsigned frag[4];
        int r = t * 16 + (lane & 15), c = 2 * d + (lane >> 4);
        bean_ldmatrix_x4_trans(frag, v + r * 32 + (c ^ (r & 3)) * 8);
        sparseMma(acc[2 * d], p, frag);
        sparseMma(acc[2 * d + 1], p, frag + 2);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    int pos = q0 + j * 8;
    if (pos >= n) continue;
    const half* gate = base + pos * 512 + 384 + pair;
    half* dst = out + ((size_t)b * n + pos) * 128 + h * 32 + pair;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gate + 8*d));
      float x = 1.f / (1.f + expf(-gv.x)), y = 1.f / (1.f + expf(-gv.y));
      *reinterpret_cast<half2*>(dst + 8*d) = __floats2half2_rn(
          denom[j] > 0.f ? (acc[d][2*j] / denom[j]) * x : 0.f,
          denom[j] > 0.f ? (acc[d][2*j+1] / denom[j]) * y : 0.f);
    }
  }
#else
  (void)qkvg; (void)selected; (void)indices; (void)out; (void)n; (void)scale;
#endif
}
}  // namespace
#endif
#endif  // !LF_SPARSE_GRID80_ANISO

#if LF_SPARSE_GRID80_ANISO
namespace aniso {

static_assert((K_KEEP % 32) == 0 && K_KEEP >= 32 && NK_KEEP <= 32,
              "LF_SPARSE_GRID80_ANISO requires K_KEEP multiple of 32 in [32, 256]");
static_assert(LF_SPARSE_GRID80_ANISO_STRIDE == 1 || LF_SPARSE_GRID80_ANISO_STRIDE == 2 ||
              LF_SPARSE_GRID80_ANISO_STRIDE == 4 || LF_SPARSE_GRID80_ANISO_STRIDE == 8,
              "LF_SPARSE_GRID80_ANISO_STRIDE must divide RB=8");

constexpr float LOG2E = 1.4426950408889634f;
constexpr int ANISO_STRIDE = LF_SPARSE_GRID80_ANISO_STRIDE;

#if SPARSEGRID80_DEV
constexpr float ALPHA = 1.5f;  // evolved weight of the channels' std product, applied in FP32 (a std times sqrt(1.5) can pass 65504: KITE)
constexpr int ANISO_SLABS = K_KEEP / 32;

__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  uint32_t a = smem_ptr(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void ldmx4(unsigned d[4], const void* p) {
  uint32_t a = smem_ptr(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void ldmx4t(unsigned d[4], const void* p) {
  uint32_t a = smem_ptr(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float c[4], const unsigned a[4], const unsigned b[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned pack_h2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&h);
}
#endif

// Kernel 1 (Aniso): Single-Pass Per-Channel (mean, std) Envelope Pooler.
//   ZERO second pass over QKVg, ZERO warp shuffles inside loop, ZERO sqrtf inside loop, ZERO SMEM, 0 B spills!
//   Warps 0..3 pool Q[h=0..3], warps 4..7 pool K[h=0..3] (4 BK=8 sub-blocks) reading contiguous 512B/token.
template <int ROW_STRIDE>
__global__ void __launch_bounds__(256)
pool_aniso64_k(
    const half* __restrict__ qkvg,
    half* __restrict__ q64,  // [G*4, nqBlk, 64]
    half* __restrict__ k64,  // [G*4, nkBlk, 64]
    int B, int N, int nqBlk, int nkBlk) {
#if SPARSEGRID80_DEV
  const int qb  = (int)blockIdx.x;
  const int g   = (int)blockIdx.y;
  const int wid = (int)threadIdx.x >> 5;
  const int d   = (int)threadIdx.x & 31;
  const int isK = wid >> 2;
  const int h   = wid & 3;
  const int gh  = g * HEADS + h;
  const int b0  = g * RB;
  const int b1  = min(B, b0 + RB);

  if (!isK) {
    const int t0 = qb * QB;
    const int t1 = min(N, t0 + QB);
    const int tcnt = t1 - t0;
    float s1 = 0.f, s2 = 0.f;
    int cnt = 0;
    for (int b = b0; b < b1; b += ROW_STRIDE) {
      const half* row = qkvg + ((size_t)b * N + t0) * 512 + h * 32 + d;
      for (int t = 0; t < tcnt; ++t) {
        float x = __half2float(row[(size_t)t * 512]);
        s1 += x;
        s2 = fmaf(x, x, s2);
        ++cnt;
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float mu  = s1 * inv;
    const float var = fmaxf(s2 * inv - mu * mu, 0.f);
    half* dst = q64 + ((size_t)gh * nqBlk + qb) * 64;
    dst[d]      = __float2half(mu);
    dst[d + 32] = __float2half(sqrtf(var));
  } else {
    const int kb0 = qb * 4;
    for (int sub = 0; sub < 4; ++sub) {
      const int kb = kb0 + sub;
      if (kb >= nkBlk) break;
      const int kt0 = kb * BK;
      const int kt1 = min(N, kt0 + BK);
      const int kcnt = kt1 - kt0;
      float s1 = 0.f, s2 = 0.f;
      int cnt = 0;
      for (int b = b0; b < b1; b += ROW_STRIDE) {
        const half* row = qkvg + ((size_t)b * N + kt0) * 512 + (4 + h) * 32 + d;
        for (int t = 0; t < kcnt; ++t) {
          float x = __half2float(row[(size_t)t * 512]);
          s1 += x;
          s2 = fmaf(x, x, s2);
          ++cnt;
        }
      }
      const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
      const float mu  = s1 * inv;
      const float var = fmaxf(s2 * inv - mu * mu, 0.f);
      half* dst = k64 + ((size_t)gh * nkBlk + kb) * 64;
      dst[d]      = __float2half(mu);
      dst[d + 32] = __float2half(sqrtf(var));
    }
  }
#else
  (void)qkvg; (void)q64; (void)k64; (void)B; (void)N; (void)nqBlk; (void)nkBlk;
#endif
}

// Kernel 2 (Aniso): Fast Bias Aggregator (b_pm softmax eliminated -> b_lse + b_mean only, NaN-safe, 0 B spills).
__global__ void __launch_bounds__(128)
agg_bias_aniso_k(
    const half* __restrict__ bias,
    float* __restrict__ b_lse,
    float* __restrict__ b_mean,
    int N, int stride, int nqBlk, int nkBlk) {
#if SPARSEGRID80_DEV
  const int qb  = (int)blockIdx.x;
  const int h   = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int q0  = qb * QB;
  const int q1  = min(N, q0 + QB);
  const int qcnt = q1 - q0;
  const half* biasH = bias + (size_t)h * N * stride;
  const size_t outBase = ((size_t)h * nqBlk + qb) * nkBlk;

  for (int kb = tid; kb < nkBlk; kb += 128) {
    const int k0 = kb * BK;
    const int k1 = min(N, k0 + BK);
    const int kcnt = k1 - k0;
    float mx = -1e30f, bsum = 0.f;
    bool has_nan = false;
    for (int q = q0; q < q1; ++q) {
      const half* row = biasH + (size_t)q * stride + k0;
      for (int k = 0; k < kcnt; ++k) {
        float v = __half2float(row[k]) * INV_LOG2E;
        if (!isfinite(v)) has_nan = true;
        else { mx = fmaxf(mx, v); bsum += v; }
      }
    }
    float esum = 0.f;
    if (!has_nan) {
      for (int q = q0; q < q1; ++q) {
        const half* row = biasH + (size_t)q * stride + k0;
        for (int k = 0; k < kcnt; ++k) {
          float v = __half2float(row[k]) * INV_LOG2E;
          esum += __expf(v - mx);
        }
      }
    }
    const float cnt = (float)max(qcnt * kcnt, 1);
    b_lse[outBase + kb]  = has_nan ? -1e30f : (mx + logf(fmaxf(esum, 1e-30f)) - logf(cnt));
    b_mean[outBase + kb] = has_nan ? 0.f : (bsum / cnt);
  }
#else
  (void)bias; (void)b_lse; (void)b_mean; (void)N; (void)stride; (void)nqBlk; (void)nkBlk;
#endif
}

// Kernel 3 (Aniso): Zero-Gather 4-QB-Per-CTA FP16-Packed 64-dim Anisotropic Dot + Warp Top-K + Bitonic Sort.
template <int NK_SEL>
__global__ void __launch_bounds__(128, 2)
select_topk_aniso_k(
    const half* __restrict__ q64,    // [G*4, nqBlk, 64]
    const half* __restrict__ k64,    // [G*4, nkBlk, 64]
    const float* __restrict__ b_lse,
    const float* __restrict__ b_mean,
    int32_t* __restrict__ blkIdx,
    int nqBlk, int nkBlk, float scale) {
#if SPARSEGRID80_DEV
  const int qb0  = (int)blockIdx.x * 4;
  const int gh   = (int)blockIdx.y;
  const int h    = gh & 3;
  const int tid  = (int)threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ half2 sm_q[4][32];  // 4 query blocks x 64 halves = 512 B!
  __shared__ float sm_sc[4][MAX_NK_BLK];

  if ((qb0 + wid) < nqBlk) {
    const half2* qp = reinterpret_cast<const half2*>(q64 + ((size_t)gh * nqBlk + (qb0 + wid)) * 64);
    sm_q[wid][lane] = qp[lane];
  }
  __syncthreads();

  const half* kBase = k64 + (size_t)gh * nkBlk * 64;
  const int nqValid = min(4, nqBlk - qb0);

  for (int kb = tid; kb < nkBlk; kb += 128) {
    const uint4* kp = reinterpret_cast<const uint4*>(kBase + (size_t)kb * 64);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    for (int u = 0; u < 8; ++u) {
      uint4 kv = kp[u];
      const half2* kh = reinterpret_cast<const half2*>(&kv);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 kf = __half22float2(kh[p]);
        int idx = u * 4 + p;
        if (idx >= 16) { kf.x *= ALPHA; kf.y *= ALPHA; }  // (halves 32..63: the stds)
        float2 q0f = __half22float2(sm_q[0][idx]);
        d0 = fmaf(q0f.x, kf.x, fmaf(q0f.y, kf.y, d0));
        if (nqValid > 1) { float2 q1f = __half22float2(sm_q[1][idx]); d1 = fmaf(q1f.x, kf.x, fmaf(q1f.y, kf.y, d1)); }
        if (nqValid > 2) { float2 q2f = __half22float2(sm_q[2][idx]); d2 = fmaf(q2f.x, kf.x, fmaf(q2f.y, kf.y, d2)); }
        if (nqValid > 3) { float2 q3f = __half22float2(sm_q[3][idx]); d3 = fmaf(q3f.x, kf.x, fmaf(q3f.y, kf.y, d3)); }
      }
    }
    const float dots[4] = {d0, d1, d2, d3};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (q < nqValid) {
        size_t bo = ((size_t)h * nqBlk + (qb0 + q)) * nkBlk + kb;
        float sc = dots[q] * scale + W_LSE * b_lse[bo] + W_BM * fmaxf(b_mean[bo], 0.f);
        sm_sc[q][kb] = isfinite(sc) ? sc : -1e30f;
      }
    }
  }
  __syncthreads();

  if (wid >= nqValid) return;
  const int qb = qb0 + wid;
  float* my_sc = sm_sc[wid];

  int sel_i = 0x7fffffff;
  for (int k = 0; k < NK_SEL; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int kb = lane; kb < nkBlk; kb += 32) {
      float v = my_sc[kb];
      if (v > bv || (v == bv && kb < bi)) { bv = v; bi = kb; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == k) sel_i = bi;
    if (bi < nkBlk && (bi & 31) == lane) my_sc[bi] = -INFINITY;  // (by the lane that reads it: CODEX)
    __syncwarp();
  }
  for (int sz = 2; sz <= 32; sz <<= 1) {
    bool asc = ((lane & sz) == 0);
    for (int st = sz >> 1; st > 0; st >>= 1) {
      int peer = __shfl_xor_sync(0xffffffffu, sel_i, st);
      bool up = ((lane & st) == 0);
      if ((up == asc) ? (sel_i > peer) : (sel_i < peer)) sel_i = peer;
    }
  }
  if (lane < NK_SEL) {
    blkIdx[((size_t)gh * nqBlk + qb) * NK_SEL + lane] = sel_i;
  }
#else
  (void)q64; (void)k64; (void)b_lse; (void)b_mean; (void)blkIdx; (void)nqBlk; (void)nkBlk; (void)scale;
#endif
}

// Kernel 4 (Aniso): Zero-Gather Direct-Bias Tensor Core Attention (70 regs, 8 KB SMEM, 0 B spills, exp2f, exact tail).
__global__ void __launch_bounds__(64)
direct_bias_exp2_aniso_k(
    const half* __restrict__ qkvg,
    const half* __restrict__ pairBias,
    const int32_t* __restrict__ blkIdx,
    half* __restrict__ out,
    int B, int N, int stride, int NQ, float scaleLog2) {
#if SPARSEGRID80_DEV
  extern __shared__ half sm[];
  const int qb = (int)blockIdx.x;
  const int by = (int)blockIdx.y;
  const int b  = by >> 2;
  const int h  = by & 3;
  const int g  = b / RB;
  const int gh = g * HEADS + h;

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mg   = lane >> 2;
  const int mt   = lane & 3;
  const int pair = mt * 2;
  const int q0   = qb * QB + warp * 16 + mg;

  const int32_t* bIdx = blkIdx + ((size_t)gh * NQ + qb) * NK_KEEP;
  const half* base    = qkvg + (size_t)b * N * 512 + h * 32;
  const half* biasH   = pairBias + (size_t)h * N * stride;

  auto load_slab = [&](int slab, int stage) {
    half* ks = sm + stage * 2048;
    half* vs = ks + 1024;
    #pragma unroll
    for (int idx = tid; idx < 128; idx += 64) {
      int r = idx >> 2, c8 = idx & 3;
      int bk_id = bIdx[slab * 4 + (r >> 3)];
      int kpos = min(bk_id * 8 + (r & 7), N - 1);
      int sc = c8 ^ (r & 3);
      cp16(ks + r * 32 + sc * 8, base + (size_t)kpos * 512 + 128 + c8 * 8);
      cp16(vs + r * 32 + sc * 8, base + (size_t)kpos * 512 + 256 + c8 * 8);
    }
    cp_commit();
  };

  load_slab(0, 0);

  unsigned q[2][4];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int pos = min(q0 + 8 * j, N - 1);
    #pragma unroll
    for (int k = 0; k < 4; ++k)
      q[k >> 1][2 * (k & 1) + j] = *reinterpret_cast<const unsigned*>(base + (size_t)pos * 512 + k * 8 + pair);
  }

  float acc[4][4] = {};
  float mx[2] = {-1e30f, -1e30f};
  float denom[2] = {0.f, 0.f};

  #pragma unroll 1
  for (int s = 0; s < ANISO_SLABS; ++s) {
    if (s + 1 < ANISO_SLABS) load_slab(s + 1, (s + 1) & 1);
    int b0 = bIdx[s * 4 + 0] * 8, b1 = bIdx[s * 4 + 1] * 8;
    int b2 = bIdx[s * 4 + 2] * 8, b3 = bIdx[s * 4 + 3] * 8;
    half2 bias[2][4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int pos = min(q0 + 8 * j, N - 1);
      const half* br = biasH + (size_t)pos * stride;
      bias[j][0] = *reinterpret_cast<const half2*>(br + min(b0 + pair, stride - 2));
      bias[j][1] = *reinterpret_cast<const half2*>(br + min(b1 + pair, stride - 2));
      bias[j][2] = *reinterpret_cast<const half2*>(br + min(b2 + pair, stride - 2));
      bias[j][3] = *reinterpret_cast<const half2*>(br + min(b3 + pair, stride - 2));
    }
    if (s + 1 < ANISO_SLABS) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();

    const half* ks = sm + (s & 1) * 2048;
    const half* vs = ks + 1024;
    float score[4][4] = {};
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
      #pragma unroll
      for (int t = 0; t < 2; ++t) {
        unsigned frag[4];
        int r = t * 16 + (lane >> 4) * 8 + (lane & 7);
        int c = 2 * d + ((lane >> 3) & 1);
        ldmx4(frag, ks + r * 32 + (c ^ (r & 3)) * 8);
        mma16816(score[2 * t],     q[d], frag);
        mma16816(score[2 * t + 1], q[d], frag + 2);
      }
    }

    int bk_base[4] = {b0, b1, b2, b3};
    unsigned prob[4][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      float peak = -1e30f;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        float2 y = __half22float2(bias[j][t]);
        float* x = &score[t][2 * j];
        int k0 = bk_base[t] + pair;
        x[0] = (k0 < N)     ? fmaf(x[0], scaleLog2, y.x) : -1e30f;
        x[1] = (k0 + 1 < N) ? fmaf(x[1], scaleLog2, y.y) : -1e30f;
        peak = fmaxf(fmaxf(peak, x[0]), x[1]);
      }
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
      float next = fmaxf(mx[j], peak);
      float ref = next > -1e29f ? next : 0.f;
      if (s > 0 && next > mx[j] && denom[j] > 0.f) {
        float rescale = exp2f(mx[j] - ref);
        denom[j] *= rescale;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          acc[d][2 * j]     *= rescale;
          acc[d][2 * j + 1] *= rescale;
        }
      }
      mx[j] = next;
      float sum = 0.f;
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        // (the sum takes the weights as the product does, rounded to half, so an average of V stays within V's range: CODEX)
        const half2 ph = __floats2half2_rn(exp2f(score[t][2 * j] - ref), exp2f(score[t][2 * j + 1] - ref));
        const float2 pf = __half22float2(ph);
        sum += pf.x + pf.y;
        prob[t][j] = *reinterpret_cast<const unsigned*>(&ph);
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      denom[j] += sum;
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
      unsigned p[4] = {prob[2 * t][0], prob[2 * t][1], prob[2 * t + 1][0], prob[2 * t + 1][1]};
      #pragma unroll
      for (int d = 0; d < 2; ++d) {
        unsigned frag[4];
        int r = t * 16 + (lane & 15), c = 2 * d + (lane >> 4);
        ldmx4t(frag, vs + r * 32 + (c ^ (r & 3)) * 8);
        mma16816(acc[2 * d],     p, frag);
        mma16816(acc[2 * d + 1], p, frag + 2);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int pos = q0 + 8 * j;
    if (pos >= N) continue;
    const half* gate = base + (size_t)pos * 512 + 384 + pair;
    half* dst = out + ((size_t)b * N + pos) * 128 + h * 32 + pair;
    float invd = (denom[j] == 0.f) ? 0.f : (1.f / denom[j]);
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
      float2 gv = __half22float2(*reinterpret_cast<const half2*>(gate + 8 * d));
      float sx = 1.f / (1.f + __expf(-gv.x));
      float sy = 1.f / (1.f + __expf(-gv.y));
      *reinterpret_cast<half2*>(dst + 8 * d) = __floats2half2_rn(
          acc[d][2 * j] * invd * sx, acc[d][2 * j + 1] * invd * sy);
    }
  }
#else
  (void)qkvg; (void)pairBias; (void)blkIdx; (void)out;
  (void)B; (void)N; (void)stride; (void)NQ; (void)scaleLog2;
#endif
}

}  // namespace aniso
#endif

bool ready() {
  cudaFuncAttributes a{};
#if LF_SPARSE_GRID80_ANISO
  if (cudaFuncGetAttributes(&a, aniso::direct_bias_exp2_aniso_k) != cudaSuccess ||
      (a.ptxVersion < 80 && a.binaryVersion < 80)) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#else
  if (cudaFuncGetAttributes(&a, bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8) != cudaSuccess || a.ptxVersion < 80) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_SPARSE_GRID80_FIXED && LF_SPARSE_GRID80_K == 128
  // A later Ampere device can load an SM80 cubin. Only select this tile
  // on the device family it was measured on. ready() runs before capture.
  int dev = -1, major = -1, minor = -1;
  fixed80 = a.binaryVersion == 80 && a.ptxVersion == 80 &&
            cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            major == 8 && minor == 0;
#endif
  return true;
#endif
}

void launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t rows, float scale, void* metaBuf, half* biasSelBuf, cudaStream_t stream) {
  const int B = (int)rows;
  const int G = (B + RB - 1) / RB;
  const int nqBlk = (n + QB - 1) / QB;
  const int nkBlk = (n + BK - 1) / BK;

  const MetaLayout m = layout(n, rows);
  char* base = static_cast<char*>(metaBuf);
  float* b_lse = reinterpret_cast<float*>(base + m.offBlse);
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

#if LF_SPARSE_GRID80_ANISO
  (void)biasSelBuf;
  half* Q64 = reinterpret_cast<half*>(base + m.offQblk);
  half* K64 = reinterpret_cast<half*>(base + m.offKblk);
  aniso::pool_aniso64_k<aniso::ANISO_STRIDE><<<dim3((unsigned)nqBlk, (unsigned)G), 256, 0, stream>>>(
      qkvg, Q64, K64, B, n, nqBlk, nkBlk);
  aniso::agg_bias_aniso_k<<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, 0, stream>>>(
      bias, b_lse, b_mean, n, stride, nqBlk, nkBlk);
  aniso::select_topk_aniso_k<NK_KEEP><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      Q64, K64, b_lse, b_mean, BlkIdx, nqBlk, nkBlk, scale);
  const dim3 attGrid((unsigned)nqBlk, (unsigned)(HEADS * B), 1u);
  aniso::direct_bias_exp2_aniso_k<<<attGrid, 64, SMEM_BYTES, stream>>>(
      qkvg, bias, BlkIdx, out, B, n, stride, nqBlk, scale * aniso::LOG2E);
#else
  float* Q_blk = reinterpret_cast<float*>(base + m.offQblk);
  float* q_rad = reinterpret_cast<float*>(base + m.offQrad);
  float* K_blk = reinterpret_cast<float*>(base + m.offKblk);
  float* k_rad = reinterpret_cast<float*>(base + m.offKrad);
  float* b_pm = reinterpret_cast<float*>(base + m.offBpm);

  pool_direct_qkvg_k<QB, false><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      qkvg, Q_blk, q_rad, B, n, G, nqBlk, 0);
  pool_direct_qkvg_k<BK, true><<<dim3((unsigned)((nkBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      qkvg, K_blk, k_rad, B, n, G, nkBlk, 4);
  agg_bias_evolved_k<BK><<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, 0, stream>>>(
      bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk);
  evolved_topk_gather_bias_k<BK><<<dim3((unsigned)nqBlk, (unsigned)(G * HEADS)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, bias, BlkIdx, biasSelBuf,
      n, stride, nqBlk, nkBlk, scale);

  const dim3 beanGrid((unsigned)((n + 31) / 32), (unsigned)(HEADS * B), 1u);
#if LF_SPARSE_GRID80_FIXED && LF_SPARSE_GRID80_K == 128
  if (fixed80 && !(((uintptr_t)qkvg | (uintptr_t)out | (uintptr_t)biasSelBuf) & 15)) {
    sparseFixed128K<<<beanGrid, 64, 16384, stream>>>(qkvg, biasSelBuf, BlkIdx, out, n, scale);
    return;
  }
#endif
  bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8<<<beanGrid, 64, SMEM_BYTES, stream>>>(
      reinterpret_cast<const unsigned short*>(qkvg),
      reinterpret_cast<const unsigned short*>(biasSelBuf),
      BlkIdx,
      scale,
      reinterpret_cast<unsigned short*>(out),
      B, n, 16, D_HEAD, G, HEADS, K_KEEP, nqBlk, NK_KEEP);
#endif
}

}  // namespace sparsegrid80
#endif
