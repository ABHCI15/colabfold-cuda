// f8l128_seer_tu.cu - Dedicated sm_120a TU for damped anisotropic box (dot + 0.5*lin + 0.25*box) Top-K
// BK=64 block-sparse FP8 (e4m3) RR4=4 D=32 grid attention (stacks on Wide F8L128).
#include "f8l128_seer.h"
#if LF_F8L128_SEER
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <cuda_fp8.h>

namespace f8l128_seer {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define F8S_DEV 1
#else
#define F8S_DEV 0
#endif

#if F8S_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float e4ToF32(uint8_t b) {
  __nv_fp8_e4m3 v;
  *reinterpret_cast<uint8_t*>(&v) = b;
  return float(v);
}
__device__ __forceinline__ bool badE4(uint8_t b) { return (b & 0x7Fu) == 0x7Fu; }
__device__ __forceinline__ bool badH(half h) { return (__half_as_ushort(h) & 0x7C00u) == 0x7C00u; }
__device__ __forceinline__ bool badF(float f) { return (__float_as_uint(f) & 0x7F800000u) == 0x7F800000u; }

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t a) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a));
  return d;
}
#endif

__global__ void __launch_bounds__(32) f8SeerProbeK(int* out) {
#if F8S_DEV
  __shared__ volatile int s[512];
  s[threadIdx.x] = (int)threadIdx.x;
  __syncthreads();
  if (out) out[threadIdx.x] = s[(threadIdx.x + 1) & 31];
#else
  (void)out;
#endif
}

// Kernel 1: Coalesced e4m3 Q8/K8 stats + COALESCED Vt8 log2-RMS.
// Fixes the 32x stride-NK cache-line amplification on Vt8 by having threads load contiguous j.
// Grid: (Tq, rows, heads), Block: 32.
__global__ void __launch_bounds__(32, 16) f8SeerStatsQKVK(
    const uint8_t* __restrict__ Q8, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
    int n, int NK, int rows, int heads, int Tq, int Tk, int strideStep,
    half* __restrict__ qMean, half* __restrict__ qHw,
    half* __restrict__ kMean, half* __restrict__ kHw,
    half* __restrict__ logV) {
#if F8S_DEV
  const int qt = (int)blockIdx.x;
  const int row = (int)blockIdx.y;
  const int h = (int)blockIdx.z;
  const int lane = (int)threadIdx.x;
  const int Wd = heads * D;
  const size_t qkBase = ((size_t)row * (size_t)n) * (size_t)Wd + (size_t)(h * D + lane);
  const size_t vHeadBase = ((size_t)row * (size_t)heads + (size_t)h) * (size_t)D * (size_t)NK;

  float qSum = 0.f, qMin = 1e30f, qMax = -1e30f;
  int qCnt = 0;
  bool badQ = false;

  for (int s = 0; s < 2; ++s) {
    const int kt = qt * 2 + s;
    if (kt >= Tk) break;
    const int j0 = kt * BK;
    const int j1 = min(n, j0 + BK);
    float kSum = 0.f, kMin = 1e30f, kMax = -1e30f;
    bool badK = false;
    int kCnt = 0;
    for (int j = j0; j < j1; j += strideStep) {
      const size_t off = qkBase + (size_t)j * (size_t)Wd;
      const uint8_t qb = Q8[off];
      const uint8_t kb = K8[off];
      badQ |= badE4(qb);
      badK |= badE4(kb);
      const float qf = e4ToF32(qb);
      const float kf = e4ToF32(kb);
      qSum += qf; qMin = fminf(qMin, qf); qMax = fmaxf(qMax, qf);
      kSum += kf; kMin = fminf(kMin, kf); kMax = fmaxf(kMax, kf);
      ++kCnt;
    }
    qCnt += kCnt;
    const float invK = 1.f / fmaxf((float)kCnt, 1.f);
    const size_t kOutOff = ((size_t)row * (size_t)Tk + (size_t)kt) * (size_t)Wd + (size_t)(h * D + lane);
    if (badK) {
      const half qn = __ushort_as_half(0x7E00u);
      kMean[kOutOff] = qn;
      kHw[kOutOff]   = qn;
    } else {
      kMean[kOutOff] = __float2half_rn(kSum * invK);
      kHw[kOutOff]   = __float2half_rn(0.5f * (kMax - kMin));
    }

    // Coalesced Vt8 read: lanes read consecutive 16-key sub-block indices (0..63) along j!
    // Sample every strideStep-th 16-key sub-block? Better: when strideStep >= 4, sample
    // 16 contiguous keys (1 single 16B uint4 sector per d-row -> 1/4 the bytes, 100% coalesced!).
    // Note: Vt8 is permuted bijectively inside each 16-key half, so sampling a full 16-key half
    // is exact (no partial-key bias) and handles tail n % 16 cleanly.
    const int j1_16 = min(NK, (j1 + 15) & ~15);
    const int nSub = max(1, (j1_16 - j0) >> 4); // 1..4 sub-blocks of 16 keys
    float vSq = 0.f;
    bool badV = false;
    if (strideStep >= 4) {
      // Sample 1 full 16-key sub-block (j0..j0+16, exact bijection!) with lanes 0..15 -> d=lane&15.. wait:
      // Use 2 lanes/d? No, warp loads 2 uint4s (d, d+1) -> even simpler: 16 lanes = 16 keys, 2 groups = 2 d-rows per iter!
      const int kOff = lane & 15;
      const int dGrp = lane >> 4; // 0 or 1
      for (int d0 = 0; d0 < D; d0 += 2) {
        const uint8_t vb = Vt8[vHeadBase + (size_t)(d0 + dGrp) * (size_t)NK + (size_t)(j0 + kOff)];
        badV |= badE4(vb);
        const float vf = e4ToF32(vb);
        vSq = fmaf(vf, vf, vSq);
      }
    } else if (strideStep == 2) {
      // Sample 2 full 16-key sub-blocks (first & last) = 32 contiguous bytes per d-row (1 L2 sector)!
      const int kOff = lane & 15;
      const int sOff = (lane >> 4) * ((nSub > 1) ? ((nSub - 1) * 16) : 0);
      const int jj = j0 + sOff + kOff;
      const bool okJ = (jj < j1_16);
      for (int d = 0; d < D; ++d) {
        const uint8_t vb = okJ ? Vt8[vHeadBase + (size_t)d * (size_t)NK + (size_t)jj] : 0u;
        badV |= (okJ && badE4(vb));
        const float vf = e4ToF32(vb);
        vSq = fmaf(vf, vf, vSq);
      }
    } else {
      for (int d = 0; d < D; ++d) {
        const size_t vdBase = vHeadBase + (size_t)d * (size_t)NK + (size_t)j0;
        for (int off = lane; off < (j1_16 - j0); off += 32) {
          const uint8_t vb = Vt8[vdBase + (size_t)off];
          badV |= badE4(vb);
          const float vf = e4ToF32(vb);
          vSq = fmaf(vf, vf, vSq);
        }
      }
    }
    const bool anyBadV = __any_sync(0xffffffffu, badV);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) vSq += __shfl_xor_sync(0xffffffffu, vSq, o);
    if (lane == 0) {
      const size_t vOutOff = ((size_t)row * (size_t)Tk + (size_t)kt) * (size_t)heads + (size_t)h;
      if (anyBadV || badF(vSq)) {
        logV[vOutOff] = __ushort_as_half(0x7E00u);
      } else {
        const float denom = (float)((strideStep >= 4) ? min(16, max(j1 - j0, 1)) :
                                    ((strideStep == 2) ? ((nSub > 1) ? 32 : (2 * max(j1 - j0, 1))) : max(j1 - j0, 1)));
        logV[vOutOff] = __float2half_rn(0.5f * LOG2E * logf(fmaxf(vSq / denom, 1e-12f)));
      }
    }
  }

  const float invQ = 1.f / fmaxf((float)qCnt, 1.f);
  const size_t qOutOff = ((size_t)row * (size_t)Tq + (size_t)qt) * (size_t)Wd + (size_t)(h * D + lane);
  if (badQ) {
    const half qn = __ushort_as_half(0x7E00u);
    qMean[qOutOff] = qn;
    qHw[qOutOff]   = qn;
  } else {
    qMean[qOutOff] = __float2half_rn(qSum * invQ);
    qHw[qOutOff]   = __float2half_rn(0.5f * (qMax - qMin));
  }
#else
  (void)Q8; (void)K8; (void)Vt8; (void)n; (void)NK; (void)rows; (void)heads; (void)Tq; (void)Tk;
  (void)qMean; (void)qHw; (void)kMean; (void)kHw; (void)logV;
#endif
}

// Kernel 2: Base-2 tile bias summary of pre-scaled (LOG2E) pair bias[h, q0..q0+128, k0..k0+64].
// bMode 0: tile mean log-sum-exp; bMode 1: max_q log2 sum_k exp2(b[q,k]); bMode 2: tile max.
// Grid: (Tq, Tk, heads), Block: 128.
__global__ void __launch_bounds__(128, 4) f8SeerBiasLseK(
    const half* __restrict__ bias, int n, int stride, int Tq, int Tk, int bMode, float* __restrict__ bLse) {
#if F8S_DEV
  const int qt = (int)blockIdx.x;
  const int kt = (int)blockIdx.y;
  const int h = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * BQ, k0 = kt * BK;
  const int qCnt = min(BQ, n - q0), kCnt = min(BK, n - k0);
  const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;

  float mx = -1e30f;
  float bestRowLse = -1e30f;
  bool bad = false;
  for (int ql = warp; ql < qCnt; ql += 4) {
    const half* r = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
    float rm = -1e30f;
    float v0 = -1e30f, v1 = -1e30f;
    if (lane < kCnt) { const half v = r[lane]; if (badH(v)) bad = true; else { v0 = __half2float(v); rm = fmaxf(rm, v0); } }
    if (lane + 32 < kCnt) { const half v = r[lane + 32]; if (badH(v)) bad = true; else { v1 = __half2float(v); rm = fmaxf(rm, v1); } }
    mx = fmaxf(mx, rm);
    if (bMode == 1) {
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, o));
      float rs = (lane < kCnt ? exp2f(v0 - rm) : 0.f) + (lane + 32 < kCnt ? exp2f(v1 - rm) : 0.f);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rs += __shfl_xor_sync(0xffffffffu, rs, o);
      if (lane == 0) bestRowLse = fmaxf(bestRowLse, rm + log2f(fmaxf(rs, 1e-30f)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const int wBad = __any_sync(0xffffffffu, bad) ? 1 : 0;
  __shared__ float sMx[4];
  __shared__ int sBad[4];
  if (lane == 0) { sMx[warp] = (bMode == 1) ? bestRowLse : mx; sBad[warp] = wBad; }
  __syncthreads();
  if (sBad[0] | sBad[1] | sBad[2] | sBad[3]) {
    if (tid == 0) bLse[((size_t)h * (size_t)Tq + (size_t)qt) * (size_t)Tk + (size_t)kt] = __int_as_float(0x7FC00000);
    return;
  }
  const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
  if (bMode == 1 || bMode == 2) {
    if (tid == 0) bLse[((size_t)h * (size_t)Tq + (size_t)qt) * (size_t)Tk + (size_t)kt] = mAll;
    return;
  }
  float sum = 0.f;
  for (int ql = warp; ql < qCnt; ql += 4) {
    const half* r = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
    if (lane < kCnt) sum += exp2f(__half2float(r[lane]) - mAll);
    if (lane + 32 < kCnt) sum += exp2f(__half2float(r[lane + 32]) - mAll);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  __shared__ float sSum[4];
  if (lane == 0) sSum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    const float tot = sSum[0] + sSum[1] + sSum[2] + sSum[3];
    const float invArea = 1.f / fmaxf((float)(qCnt * kCnt), 1.f);
    bLse[((size_t)h * (size_t)Tq + (size_t)qt) * (size_t)Tk + (size_t)kt] =
        mAll + log2f(fmaxf(tot * invArea, 1e-30f));
  }
#else
  (void)bias; (void)n; (void)stride; (void)Tq; (void)Tk; (void)bMode; (void)bLse;
#endif
}

// Kernel 3: Per-(rg4, head) Anisotropic Box-Chernoff + Bias-LSE + log2||V||_rms Top-K selector.
// Peak-normalizes per row r in [r0, r0+4) and takes max_r so no row in the RR4 group is starved.
// Pins query-own diagonal tiles (2*qt, 2*qt+1) and fails closed to full mask on any NaN/Inf.
// Grid: (rg4, heads), Block: 64.
__global__ void __launch_bounds__(64, 4) f8SeerMaskK(
    int rows, int rowBase, int Tq, int Tk, int heads, int topK, uint64_t chainFloorMask,
    const half* __restrict__ qMean, const half* __restrict__ qHw,
    const half* __restrict__ kMean, const half* __restrict__ kHw,
    const half* __restrict__ logV, const float* __restrict__ bLse,
    uint64_t* __restrict__ groupMask) {
#if F8S_DEV
  const int g = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int Wd = heads * D;
  const int hOff = h * D;
  const uint64_t fullM = (Tk >= 64) ? ~0ull : ((1ull << Tk) - 1ull);
  const uint64_t pinBase = chainFloorMask & fullM;
  const int kWant = min(max(topK, 2), Tk);
  if (pinBase == fullM || kWant >= Tk) {
    const size_t maskBase = ((size_t)g * (size_t)heads + (size_t)h) * (size_t)Tq;
    for (int qt = tid; qt < Tq; qt += 64) groupMask[maskBase + (size_t)qt] = fullM;
    return;
  }
  const size_t bHeadBase = (size_t)h * (size_t)Tq * (size_t)Tk;
  const size_t maskBase = ((size_t)g * (size_t)heads + (size_t)h) * (size_t)Tq;

  __shared__ __align__(4) half sQm[32][34];
  __shared__ __align__(4) half sQh[32][34];
  __shared__ __align__(4) half sKm[64][34];
  __shared__ __align__(4) half sKh[64][34];
  __shared__ float sLv[64];
  __shared__ float sBest[32][64];
  __shared__ float sRowU[32][64];

  for (int idx = tid; idx < Tq * 64; idx += 64) sBest[idx >> 6][idx & 63] = -1e30f;
  __syncthreads();

  bool anyBad = false;
  const int rStart = g * RR4;
  const int rEnd = min(rows, rStart + RR4);
  for (int r = rStart; r < rEnd; ++r) {
    bool badLocal = false;
    const size_t qRowBase = (size_t)r * (size_t)Tq * (size_t)Wd + (size_t)hOff;
    for (int idx = tid; idx < Tq * 32; idx += 64) {
      const int qt = idx >> 5, d = idx & 31;
      const half vm = qMean[qRowBase + (size_t)qt * (size_t)Wd + (size_t)d];
      const half vh = qHw[qRowBase + (size_t)qt * (size_t)Wd + (size_t)d];
      if (badH(vm) || badH(vh)) badLocal = true;
      sQm[qt][d] = vm; sQh[qt][d] = vh;
    }
    const size_t kRowBase = (size_t)r * (size_t)Tk * (size_t)Wd + (size_t)hOff;
    for (int idx = tid; idx < Tk * 32; idx += 64) {
      const int kt = idx >> 5, d = idx & 31;
      const half vm = kMean[kRowBase + (size_t)kt * (size_t)Wd + (size_t)d];
      const half vh = kHw[kRowBase + (size_t)kt * (size_t)Wd + (size_t)d];
      if (badH(vm) || badH(vh)) badLocal = true;
      sKm[kt][d] = vm; sKh[kt][d] = vh;
    }
    if (tid < Tk) {
      const half lv = logV[((size_t)r * (size_t)Tk + (size_t)tid) * (size_t)heads + (size_t)h];
      if (badH(lv)) badLocal = true;
      sLv[tid] = __half2float(lv);
    }
    if (__syncthreads_or(badLocal)) { anyBad = true; break; }

    for (int qt = 0; qt < Tq; ++qt) {
      float u = -1e30f;
      if (tid < Tk) {
        const half2* qM2 = reinterpret_cast<const half2*>(&sQm[qt][0]);
        const half2* qH2 = reinterpret_cast<const half2*>(&sQh[qt][0]);
        const half2* kM2 = reinterpret_cast<const half2*>(&sKm[tid][0]);
        const half2* kH2 = reinterpret_cast<const half2*>(&sKh[tid][0]);
        float dot = 0.f, lin = 0.f, box = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          const float2 qm = __half22float2(qM2[d]);
          const float2 qh = __half22float2(qH2[d]);
          const float2 km = __half22float2(kM2[d]);
          const float2 kh = __half22float2(kH2[d]);
          dot = fmaf(qm.x, km.x, fmaf(qm.y, km.y, dot));
          lin = fmaf(fabsf(qm.x), kh.x, fmaf(qh.x, fabsf(km.x), lin));
          lin = fmaf(fabsf(qm.y), kh.y, fmaf(qh.y, fabsf(km.y), lin));
          box = fmaf(qh.x, kh.x, fmaf(qh.y, kh.y, box));
        }
        const float bl = bLse[bHeadBase + (size_t)qt * (size_t)Tk + (size_t)tid];
        u = fmaf(0.5f, lin, fmaf(0.25f, box, dot)) + bl + sLv[tid];
        if (badF(u)) badLocal = true;
      }
      if (__syncthreads_or(badLocal)) { anyBad = true; break; }
      float mx = u;
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      __shared__ float sWMx[2];
      if ((tid & 31) == 0) sWMx[tid >> 5] = mx;
      __syncthreads();
      const float rMx = fmaxf(sWMx[0], sWMx[1]);
      if (tid < Tk) sRowU[qt][tid] = u - rMx;
      __syncthreads();
    }
    if (anyBad) break;
    for (int idx = tid; idx < Tq * 64; idx += 64) {
      const int qt = idx >> 6, kt = idx & 63;
      if (kt < Tk) sBest[qt][kt] = fmaxf(sBest[qt][kt], sRowU[qt][kt]);
    }
    __syncthreads();
  }

  if (anyBad || kWant >= Tk) {
    for (int qt = tid; qt < Tq; qt += 64) groupMask[maskBase + (size_t)qt] = fullM;
    return;
  }

  // One thread per qt selects Top-K tiles with chain-floor, row-own, and query-own tiles pinned first.
  uint64_t rowOwn = 0ull;
  for (int r = rStart; r < rEnd; ++r) {
    const int rt = (rowBase + r) / BK;
    if (rt >= 0 && rt < Tk) rowOwn |= (1ull << rt);
  }
  const uint64_t grpPin = pinBase | rowOwn;
  for (int qt = tid; qt < Tq; qt += 64) {
    uint64_t mask = grpPin;
    const int d0 = qt * 2, d1 = d0 + 1;
    if (d0 < Tk) mask |= (1ull << d0);
    if (d1 < Tk) mask |= (1ull << d1);
    int cnt = __popcll(mask);
    while (cnt < kWant) {
      float bv = -1e30f;
      int bi = -1;
      for (int kt = 0; kt < Tk; ++kt) {
        if ((mask >> kt) & 1ull) continue;
        const float v = sBest[qt][kt];
        if (v > bv) { bv = v; bi = kt; }
      }
      if (bi < 0) break;
      mask |= (1ull << bi);
      ++cnt;
    }
    groupMask[maskBase + (size_t)qt] = mask ? mask : fullM;
  }
#else
  (void)rows; (void)rowBase; (void)Tq; (void)Tk; (void)heads; (void)topK; (void)chainFloorMask;
  (void)qMean; (void)qHw; (void)kMean; (void)kHw; (void)logV; (void)bLse; (void)groupMask;
#endif
}

// Kernel 4: Masked version of flash8L128Bf16G16K (exact same SMEM/swizzle/MMA/epilogue,
// double-buffered cp.async strictly over the set bits of groupMask).
__global__ void __launch_bounds__(WARPS * RR4 * 32, 1)
flash8L128Bf16G16MaskedK(const half* __restrict__ g16, const uint8_t* __restrict__ Q8,
                         const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                         const half* __restrict__ bias, int biasStride, __nv_bfloat16* __restrict__ out,
                         const uint64_t* __restrict__ groupMask, int Tq,
                         int n, int NK, int heads, size_t rows, int sw, size_t ors, size_t ops,
                         unsigned* __restrict__ pvOvf) {
#if F8S_DEV
  constexpr int BK8 = 64;
  constexpr int KT8 = BK8 * D, VT8 = D * BK8;
  static_assert(F8_STAGE == 32768u && 2 * F8_STAGE == 65536u, "f8l128_seer stage bytes");
  auto asH2_8 = [](uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; };
  auto asU32_8 = [](__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; };
  auto cp16_8 = [](uint32_t dst, const void* src, bool ok) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory"); };
  auto cp16A_8 = [](uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory"); };
  auto cpCommit = []() { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
  auto cpWait0 = []() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); };
  auto ldsm4u = [](uint32_t* r, uint32_t a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory"); };
  auto mma8h = [](uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) { asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); };
  auto mma8f = [](float* c, const uint32_t* a, uint32_t b0, uint32_t b1) { asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); };
  auto mma8f_lsum = [](float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) { float d1, d3; asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};" : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); asm volatile("" :: "f"(d1), "f"(d3)); };
  auto e4m3x2 = [](uint32_t h) { unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return (uint32_t)d; };
  auto e4m3x4 = [](uint32_t lo, uint32_t hi) { uint32_t r; asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}" : "=r"(r) : "r"(lo), "r"(hi)); return r; };
  auto kOff = [](int r, int c) { return r * D + ((c ^ ((r >> 2) & 1)) << 4); };
  auto vOff = [](int r, int c) { return r * BK8 + ((c ^ ((r >> 1) & 3)) << 4); };
  auto bSwz64 = [](int r, int c8) { return r * LDB8 + ((c8 ^ (r & 7)) * 8); };

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, int& grpOut, size_t& rlOut, bool& liveOut, int& qtOut, int& q0Out) {
    const size_t perHead = (rows + RR4 - 1) / RR4;
    unsigned b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
    unsigned qt = blockIdx.x;
    if (sw > 0) {
      const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
      const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
      const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
      b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
    }
    hOut = (int)(b / (unsigned)perHead);
    grpOut = (int)(b % (unsigned)perHead);
    rlOut = (size_t)grpOut * RR4 + rg;
    liveOut = rlOut < rows;
    if (!liveOut) rlOut = rows - 1;
    qtOut = (int)qt;
    q0Out = qtOut * BQ;
  };

  int hBlk, grpBlk, qtBlk, q0Blk; size_t rlBlk; bool liveBlk;
  decodeBlock(hBlk, grpBlk, rlBlk, liveBlk, qtBlk, q0Blk);

  const int W = heads * D;
  const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
  const int hQi = tid >> 3, hC8 = tid & 7, hBc = hC8 * 8;
  const size_t kBase0 = (rlBlk * (size_t)n + (size_t)hKr) * (size_t)W + (size_t)(hBlk * D + hKc * 16);
  const size_t vBase0 = ((rlBlk * heads + hBlk) * (size_t)D + (size_t)hVr) * (size_t)NK + (size_t)(hVc * 16);
  const size_t bBase0 = ((size_t)hBlk * (size_t)n + (size_t)(q0Blk + hQi)) * (size_t)biasStride + (size_t)hBc;
  const int bLive = n - (q0Blk + hQi);
  const uint32_t flags = (uint32_t)(0 < bLive) | ((uint32_t)(64 < bLive) << 1) | ((uint32_t)((q0Blk + warp * 32) < n) << 2);

  uint32_t qa[MT][4];
  {
    const uint8_t* qb = Q8 + (rlBlk * (size_t)n) * (size_t)W + (size_t)(hBlk * D);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0Blk + warp * 32 + mt * 16 + g, i1 = i0 + 8;
      qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * (size_t)W + 4 * tig) : 0u;
      qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * (size_t)W + 4 * tig) : 0u;
      qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * (size_t)W + 16 + 4 * tig) : 0u;
      qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * (size_t)W + 16 + 4 * tig) : 0u;
    }
  }

  const int tiles = (n + BK8 - 1) / BK8;
  uint64_t rem = groupMask[((size_t)grpBlk * (size_t)heads + (size_t)hBlk) * (size_t)Tq + (size_t)qtBlk];
  const uint64_t validBits = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  rem &= validBits;
  if (!rem) rem = validBits;

  auto issueTile = [&](int tile, uint32_t soff) {
    const size_t kGOff = kBase0 + (size_t)tile * (size_t)BK8 * (size_t)W;
    const size_t vGOff = vBase0 + (size_t)tile * (size_t)BK8;
    const size_t bGOff = bBase0 + (size_t)tile * (size_t)BK8;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR4 * (KT8 + VT8) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep64 = (size_t)64 * (size_t)biasStride;
    if (tile < tiles - 1) {
      const bool ok0 = (flags & 1u) != 0u, ok1 = (flags & 2u) != 0u;
      cp16A_8(kDst, K8 + kGOff);
      cp16A_8(vDst, Vt8 + vGOff);
      cp16_8(bDst, ok0 ? (bias + bGOff) : bias, ok0);
      cp16_8(bDst + (uint32_t)(64 * LDB8 * 2), ok1 ? (bias + bGOff + bStep64) : bias, ok1);
    } else {
      const int j0 = tile * BK8;
      const bool kOk = (j0 + hKr) < n, bOk = (j0 + hBc) < n;
      const bool ok0 = bOk && ((flags & 1u) != 0u), ok1 = bOk && ((flags & 2u) != 0u);
      cp16_8(kDst, kOk ? (K8 + kGOff) : K8, kOk);
      cp16A_8(vDst, Vt8 + vGOff);
      cp16_8(bDst, ok0 ? (bias + bGOff) : bias, ok0);
      cp16_8(bDst + (uint32_t)(64 * LDB8 * 2), ok1 ? (bias + bGOff + bStep64) : bias, ok1);
    }
    cpCommit();
  };

  int curTile = __ffsll((long long)rem) - 1;
  rem &= (rem - 1ull);
  issueTile(curTile, 0u);

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT] = {0xFC00FC00u, 0xFC00FC00u};
  constexpr uint32_t S0 = 0u, S1 = (uint32_t)F8_STAGE;
  int step = 0;

  while (true) {
    const uint32_t soff = (step & 1) ? S1 : S0;
    const uint32_t nxtSoff = (step & 1) ? S0 : S1;
    const bool hasNext = (rem != 0ull);
    int nxtTile = -1;
    if (hasNext) {
      nxtTile = __ffsll((long long)rem) - 1;
      rem &= (rem - 1ull);
    }
    cpWait0();
    __syncthreads();
    if (hasNext) issueTile(nxtTile, nxtSoff);

    if ((flags & 4u) != 0u) {
      const int qm = lane >> 3, l7 = lane & 7;
      const int bRowL = l7 + ((lane >> 3) & 1) * 8, bCAdd = lane >> 4;
      const uint32_t bRowBase = sb + soff + (uint32_t)((size_t)RR4 * (KT8 + VT8) + (size_t)((warp * 32 + bRowL) * LDB8) * 2);
      const uint32_t kLdBase  = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + kOff((qm >> 1) * 8 + l7, qm & 1));
      uint32_t sh[MT][8][2];
      const bool isLast = (curTile == tiles - 1);
      if (!isLast) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB8 * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
            mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      } else {
        const int liveK = n - curTile * BK8;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB8 * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            if (nt * 8 >= liveK) { sh[mt][nt][0] = sh[mt][nt][1] = sh[mt][nt + 1][0] = sh[mt][nt + 1][1] = 0xFC00FC00u; continue; }
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          if (nt * 8 >= liveK) continue;
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]);
            if ((nt + 1) * 8 < liveK) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2_8(sh[mt][0][0]), x1 = asH2_8(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2_8(sh[mt][nt][0])); x1 = __hmax2(x1, asH2_8(sh[mt][nt][1])); }
        uint32_t bm = asU32_8(__hmax2(asH2_8(__byte_perm(asU32_8(x0), asU32_8(x1), 0x5410u)),
                                      asH2_8(__byte_perm(asU32_8(x0), asU32_8(x1), 0x7632u))));
        const bool over = (step == 0) || (asU32_8(__hgt2(asH2_8(bm), asH2_8(mxH[mt]))) != 0u);
        if (__any_sync(~0u, over)) {
          bm = asU32_8(__hmax2(asH2_8(bm), asH2_8(__shfl_xor_sync(~0u, bm, 1))));
          bm = asU32_8(__hmax2(asH2_8(bm), asH2_8(__shfl_xor_sync(~0u, bm, 2))));
          const uint32_t nm = asU32_8(__hmax2(asH2_8(mxH[mt]), asH2_8(bm)));
          const float2 mf = __half22float2(asH2_8(mxH[mt])), nf = __half22float2(asH2_8(nm));
          const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
          mxH[mt] = nm;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;
        }
      }
      const uint32_t vLdBase0 = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff((qm >> 1) * 8 + l7, qm & 1));
      const uint32_t vLdBase1 = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff((qm >> 1) * 8 + l7, 2 + (qm & 1)));
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (isLast && (t * 32 >= (n - curTile * BK8))) continue;
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t hnPair = asU32_8(__hsub2(asH2_8(mxH[mt]), asH2_8(0x48004800u)));
          const __half2 hn0 = asH2_8(__byte_perm(hnPair, hnPair, 0x1010u));
          const __half2 hn1 = asH2_8(__byte_perm(hnPair, hnPair, 0x3232u));
          if (!isLast) {
            auto ex = [&](int nt, int hr) -> uint32_t { return ex2h2(asU32_8(__hsub2(asH2_8(sh[mt][nt][hr]), hr ? hn1 : hn0))); };
            pa[mt][0] = e4m3x4(ex(4 * t, 0),     ex(4 * t + 1, 0));
            pa[mt][1] = e4m3x4(ex(4 * t, 1),     ex(4 * t + 1, 1));
            pa[mt][2] = e4m3x4(ex(4 * t + 2, 0), ex(4 * t + 3, 0));
            pa[mt][3] = e4m3x4(ex(4 * t + 2, 1), ex(4 * t + 3, 1));
          } else {
            const int liveK = n - curTile * BK8;
            auto e = [&](int nt, int hr) -> uint32_t {
              if (nt * 8 >= liveK) return 0u;
              return e4m3x2(ex2h2(asU32_8(__hsub2(asH2_8(sh[mt][nt][hr]), hr ? hn1 : hn0))));
            };
            pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
            pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
            pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
            pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
          }
        }
        const uint32_t Vbase = (t == 0 ? vLdBase0 : vLdBase1);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t v1[4];
          ldsm4u(v1, Vbase + (uint32_t)(et * 8 * BK8));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8f(o[mt][et],     pa[mt], v1[0], v1[1]);
            mma8f(o[mt][et + 1], pa[mt], v1[2], v1[3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
    }
    if (!hasNext) break;
    curTile = nxtTile;
    ++step;
  }

  __syncthreads();
  if (((flags & 4u) == 0u) || !liveBlk) return;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  uint8_t* Es = smem + (size_t)(tid >> 5) * EW;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0Blk + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][1]);
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][1];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] * inv0, o[mt][et][1] * inv0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] * inv1, o[mt][et][3] * inv1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u / 4, e = (u % 4) * 8, i = q0Blk + warp * 32 + mt * 16 + r;
      if (i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      const uint4 gt = *reinterpret_cast<const uint4*>(g16 + (rlBlk * (size_t)n + (size_t)i) * (size_t)W + (size_t)(hBlk * D + e));
      auto gated = [&](float x, float y, uint32_t f) -> uint32_t {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
        __nv_bfloat162 z = __floats2bfloat162_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
        const uint32_t zu = *reinterpret_cast<uint32_t*>(&z);
        bad |= ((zu & 0x7F80u) == 0x7F80u) | ((zu & 0x7F800000u) == 0x7F800000u);
        return zu;
      };
      *reinterpret_cast<uint4*>(out + rlBlk * ors + (size_t)i * ops + (size_t)(hBlk * D + e)) =
        make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)g16; (void)Q8; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)groupMask; (void)Tq; (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)ors; (void)ops; (void)pvOvf;
#endif
}

}  // namespace

bool ready(cudaStream_t stream) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  static std::atomic<int8_t> sCache[64]{};
  const int8_t c = sCache[dev].load(std::memory_order_acquire);
  if (c != 0) return c > 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
  int maj = 0, min = 0, maxSm = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || min != 0 || maxSm < (int)SMEM) {
    sCache[dev].store(-1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes ap{}, aStats{}, aBias{}, aMask{}, a{};
  auto okAttr = [](const cudaFuncAttributes& attr) -> bool {
    return attr.binaryVersion == 120 && attr.ptxVersion >= 120 && attr.numRegs > 4;
  };
  if (cudaFuncGetAttributes(&ap, f8SeerProbeK) != cudaSuccess ||
      !okAttr(ap) || ap.sharedSizeBytes < 2048 ||
      cudaFuncGetAttributes(&aStats, f8SeerStatsQKVK) != cudaSuccess || !okAttr(aStats) ||
      cudaFuncGetAttributes(&aBias, f8SeerBiasLseK) != cudaSuccess || !okAttr(aBias) ||
      cudaFuncGetAttributes(&aMask, f8SeerMaskK) != cudaSuccess || !okAttr(aMask) ||
      cudaFuncGetAttributes(&a, flash8L128Bf16G16MaskedK) != cudaSuccess || !okAttr(a) ||
      (size_t)a.sharedSizeBytes + SMEM > (size_t)maxSm) {
    (void)cudaGetLastError();
    sCache[dev].store(-1, std::memory_order_release);
    return false;
  }
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(flash8L128Bf16G16MaskedK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, flash8L128Bf16G16MaskedK, WARPS * RR4 * 32, SMEM) != cudaSuccess ||
      blocks < 1) {
    (void)cudaGetLastError();
    return false;
  }
  sCache[dev].store(1, std::memory_order_release);
  return true;
#else
  (void)stream;
  return false;
#endif
}

bool launch(const half* g16, const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, __nv_bfloat16* out,
            int n, int NK, int heads, size_t rows, int sw,
            size_t outRowStride, size_t outPosStride,
            int topK, uint8_t* work, size_t wBytes,
            unsigned* pvOvf, cudaStream_t stream, int strideStep, int bMode,
            int rowBase, uint64_t chainFloorMask) {
  if (strideStep != 1 && strideStep != 2 && strideStep != 4 && strideStep != 8) return false;
  if (bMode < 0 || bMode > 2 || topK < 2 || topK > 64) return false;
  if (!eligible(n, heads, rows, biasStride, NK) || !g16 || !Q8 || !K8 || !Vt8 || !bias || !out || !work)
    return false;
  if (rowBase < 0 || rowBase > n - (int)rows) return false;
  if ((outRowStride & 7u) != 0 || (outPosStride & 7u) != 0) return false;
  const size_t need = workspaceBytes(n, (int)rows, heads);
  if (!need || wBytes < need || (((uintptr_t)work) & 255u) != 0) return false;
  if (((uintptr_t)g16 | (uintptr_t)Q8 | (uintptr_t)K8 | (uintptr_t)Vt8 | (uintptr_t)bias | (uintptr_t)out) & 15u)
    return false;
  const int Wd = heads * D;
  if (rows > SIZE_MAX / (size_t)n || rows * (size_t)n > SIZE_MAX / ((size_t)Wd * sizeof(half))) return false;
  if (rows > SIZE_MAX / (size_t)Wd || rows * (size_t)Wd > SIZE_MAX / (size_t)NK) return false;
  if ((size_t)heads > SIZE_MAX / (size_t)n || (size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  auto mulAddSpanBytes = [](size_t r, size_t pos, size_t rs, size_t ps, size_t wd, size_t elemSz, size_t& outB) -> bool {
    if (r == 0 || pos == 0 || wd == 0) return false;
    if (r > 1 && (rs == 0 || r - 1 > SIZE_MAX / rs)) return false;
    const size_t rSpan = (r - 1) * rs;
    if (pos > 1 && (ps == 0 || pos - 1 > SIZE_MAX / ps)) return false;
    const size_t pSpan = (pos - 1) * ps;
    if (rSpan > SIZE_MAX - pSpan) return false;
    const size_t rp = rSpan + pSpan;
    if (rp > SIZE_MAX - wd) return false;
    const size_t tot = rp + wd;
    if (tot > SIZE_MAX / elemSz) return false;
    outB = tot * elemSz;
    return true;
  };
  const size_t qkvBytes = rows * (size_t)n * (size_t)Wd;
  const size_t vtBytes = rows * (size_t)Wd * (size_t)NK;
  const size_t bInBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  size_t outBytes = 0;
  if (!mulAddSpanBytes(rows, (size_t)n, outRowStride, outPosStride, (size_t)Wd, sizeof(__nv_bfloat16), outBytes))
    return false;
  auto ovl = [](const void* a, size_t na, const void* b, size_t nb) -> bool {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    if (pa > UINTPTR_MAX - na || pb > UINTPTR_MAX - nb) return true;
    return pa < pb + nb && pb < pa + na;
  };
  if (ovl(work, need, g16, qkvBytes * 2u) || ovl(work, need, Q8, qkvBytes) ||
      ovl(work, need, K8, qkvBytes) || ovl(work, need, Vt8, vtBytes) ||
      ovl(work, need, bias, bInBytes) || ovl(work, need, out, outBytes) ||
      ovl(out, outBytes, g16, qkvBytes * 2u) || ovl(out, outBytes, Q8, qkvBytes) ||
      ovl(out, outBytes, K8, qkvBytes) || ovl(out, outBytes, Vt8, vtBytes) ||
      ovl(out, outBytes, bias, bInBytes) ||
      (pvOvf && (ovl(work, need, pvOvf, sizeof(unsigned)) || ovl(out, outBytes, pvOvf, sizeof(unsigned)))))
    return false;
  if (!ready(stream)) return false;

  const int Tq = (n + BQ - 1) / BQ;
  const int Tk = (n + BK - 1) / BK;
  if (Tq > 32 || Tk > 64) return false;
  const int rg4 = ((int)rows + RR4 - 1) / RR4;
  const size_t qBytes = align256((size_t)rows * (size_t)Tq * (size_t)Wd * sizeof(half));
  const size_t kBytes = align256((size_t)rows * (size_t)Tk * (size_t)Wd * sizeof(half));
  const size_t vBytes = align256((size_t)rows * (size_t)Tk * (size_t)heads * sizeof(half));
  const size_t bBytes = align256((size_t)heads * (size_t)Tq * (size_t)Tk * sizeof(float));

  half* qMean = reinterpret_cast<half*>(work);
  half* qHw   = reinterpret_cast<half*>(work + qBytes);
  half* kMean = reinterpret_cast<half*>(work + 2u * qBytes);
  half* kHw   = reinterpret_cast<half*>(work + 2u * qBytes + kBytes);
  half* logV  = reinterpret_cast<half*>(work + 2u * qBytes + 2u * kBytes);
  float* bLse = reinterpret_cast<float*>(work + 2u * qBytes + 2u * kBytes + vBytes);
  uint64_t* groupMask = reinterpret_cast<uint64_t*>(work + 2u * qBytes + 2u * kBytes + vBytes + bBytes);

  (void)cudaGetLastError();
  f8SeerStatsQKVK<<<dim3((unsigned)Tq, (unsigned)rows, (unsigned)heads), 32, 0, stream>>>(
      Q8, K8, Vt8, n, NK, (int)rows, heads, Tq, Tk, strideStep, qMean, qHw, kMean, kHw, logV);
  if (cudaGetLastError() != cudaSuccess) return false;
  f8SeerBiasLseK<<<dim3((unsigned)Tq, (unsigned)Tk, (unsigned)heads), 128, 0, stream>>>(
      bias, n, biasStride, Tq, Tk, bMode, bLse);
  if (cudaGetLastError() != cudaSuccess) return false;
  f8SeerMaskK<<<dim3((unsigned)rg4, (unsigned)heads), 64, 0, stream>>>(
      (int)rows, rowBase, Tq, Tk, heads, topK, chainFloorMask, qMean, qHw, kMean, kHw, logV, bLse, groupMask);
  if (cudaGetLastError() != cudaSuccess) return false;
  flash8L128Bf16G16MaskedK<<<dim3((unsigned)Tq, (unsigned)(rg4 * heads)), WARPS * RR4 * 32, SMEM, stream>>>(
      g16, Q8, K8, Vt8, bias, biasStride, out, groupMask, Tq, n, NK, heads, rows, sw,
      outRowStride, outPosStride, pvOvf);
  if (cudaGetLastError() != cudaSuccess) return false;
  return true;
}

}  // namespace f8l128_seer
#endif
