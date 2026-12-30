// nv4diff12_tu.cu - Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB NVFP4 + H16 Diffusion Suite.
// Uses native mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
// with block-16 Walsh-Hadamard (H16) rotation on weights and activations.
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// so multi-arch builds (sm_75..121a + compute_100) compile with 0 warnings and 0 B spills.
// Zero -lcuda dependency (runtime cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion).
#include "nv4diff12.h"
#if LF_DIFF_NVFP4_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace nv4df12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define NV4DF12_DEV 1
static __global__ void __launch_bounds__(32) nv4df12ProbeK() {}
#else
#define NV4DF12_DEV 0
static __global__ void nv4df12ProbeK() {}
#endif

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool swapped = false;
  RelaxedCaptureGuard() {
    swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
    if (!swapped) (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (swapped) {
      if (cudaThreadExchangeStreamCaptureMode(&prev) != cudaSuccess) (void)cudaGetLastError();
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
                                 CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess && p) return reinterpret_cast<TmaEncodeFn>(p);
    (void)cudaGetLastError();
    return nullptr;
  }();
  return fn;
}

static int deviceSmCount() {
  static std::atomic<int> cache[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev >= 0 && dev < 64) {
    const int cached = cache[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev >= 0 && dev < 64 && sms > 0) cache[dev].store(sms, std::memory_order_relaxed);
  return sms;
}

__device__ __forceinline__ bool isFiniteBit(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  return (u & 0x7F800000u) != 0x7F800000u;
}

#if NV4DF12_DEV
// ============================================================================
// Blackwell sm_120a / sm_121a NVFP4 & H16 Device Primitives
// ============================================================================

// Encode positive scale s = amax_16 / 6.0f into exact UE4M3 byte [0x00..0x7E] (never 0x7F NaN)
// and return the exact dequantized FP32 scale `sDeq` that the Tensor Core applies.
// Zero block (s <= 0) -> byte 0x00, sDeq = 0.0f.
// Tiny non-zero block -> clamped to min positive subnormal 0x01 (2^-9) so it never vanishes.
__device__ __forceinline__ uint32_t cvtUe4m3Scale(float s, float& sDeq) {
  if (!(s > 0.f)) {
    sDeq = 0.f;
    return 0u;
  }
  uint16_t q;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q) : "f"(s), "f"(0.f));
  uint32_t b = (uint32_t)(q & 0x7Fu);
  if (b == 0u) b = 1u;
  if (b == 0x7Fu) b = 0x7Eu;
  const uint16_t q2 = (uint16_t)b;
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(q2));
  sDeq = __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
  return b;
}

// Convert 2 floats -> 1 byte of packed e2m1x2 (low nibble = a, high nibble = b).
__device__ __forceinline__ uint32_t cvtE2m1x2Byte(float a, float b) {
  uint32_t out;
  asm("{ .reg .b8 q;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n"
      "  cvt.u32.u8 %0, q; }\n"
      : "=r"(out) : "f"(a), "f"(b));
  return out;
}

// Convert 4 floats -> 16-bit packed e2m1x4 (2 bytes).
__device__ __forceinline__ uint16_t cvtE2m1x4U16(float a, float b, float c, float d) {
  uint32_t b0, b1;
  asm("{ .reg .b8 q0, q1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q0, %3, %2;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q1, %5, %4;\n"
      "  cvt.u32.u8 %0, q0;\n"
      "  cvt.u32.u8 %1, q1; }\n"
      : "=r"(b0), "=r"(b1)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return (uint16_t)(b0 | (b1 << 8));
}

// Convert 8 floats -> 32-bit packed e2m1x8 (4 bytes).
__device__ __forceinline__ uint32_t cvtE2m1x8U32(float v0, float v1, float v2, float v3,
                                                 float v4, float v5, float v6, float v7) {
  uint32_t b0, b1, b2, b3;
  asm("{ .reg .b8 q0, q1, q2, q3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q0, %5, %4;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q1, %7, %6;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q2, %9, %8;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q3, %11, %10;\n"
      "  cvt.u32.u8 %0, q0; cvt.u32.u8 %1, q1;\n"
      "  cvt.u32.u8 %2, q2; cvt.u32.u8 %3, q3; }\n"
      : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
        "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void fwht2(float& a, float& b) {
  const float s = a + b, d = a - b;
  a = s; b = d;
}

__device__ __forceinline__ void fwht4(float v[4]) {
  fwht2(v[0], v[1]); fwht2(v[2], v[3]);
  fwht2(v[0], v[2]); fwht2(v[1], v[3]);
}

__device__ __forceinline__ void fwht8(float v[8]) {
  fwht4(v); fwht4(v + 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) fwht2(v[i], v[i + 4]);
}

__device__ __forceinline__ void fwht16Norm(float v[16]) {
  fwht8(v); fwht8(v + 8);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = v[i], b = v[i + 8];
    v[i]     = (a + b) * 0.25f;
    v[i + 8] = (a - b) * 0.25f;
  }
}

__device__ __forceinline__ float shflButterfly(float a, int lane, int mask) {
  const float b = __shfl_xor_sync(~0u, a, mask);
  return (lane & mask) ? (b - a) : (a + b);
}

__device__ __forceinline__ float siluT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_%=;\n bra L_%=;\n D_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void nv4(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                    uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Quantize one 16-element H16-rotated weight sub-block (already pre-scaled by WEIGHT_PRESCALE)
// into 8 packed e2m1 bytes and 1 ue4m3 scale byte.
__device__ __forceinline__ uint32_t packWeightSub16(float v[16], uint8_t* dst8) {
  fwht16Norm(v);
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
  float sDeq = 0.f;
  const uint32_t sb = cvtUe4m3Scale(am * (1.f / 6.f), sDeq);
  const float inv = (sDeq > 0.f) ? (1.f / sDeq) : 0.f;
  const uint32_t w0 = cvtE2m1x8U32(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                   v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
  const uint32_t w1 = cvtE2m1x8U32(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                                   v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
  *reinterpret_cast<uint2*>(dst8) = make_uint2(w0, w1);
  return sb;
}
#endif

// ============================================================================
// 1. ONLINE ACTIVATION H16 + NVFP4 QUANTIZERS (KITE-safe pre-FMNMX checks)
// ============================================================================
// Base quantizer for any K >= 128 && K % 128 == 0 (e.g., K = 384):
//   1 warp = 128 elements (4 lanes x 4 elems = one 16-elem H16 block).
static __global__ void __launch_bounds__(256)
quantF16H16BaseK(const half* __restrict__ src, uint8_t* __restrict__ q4, uint2* __restrict__ sf,
                 int rows, int rows_pad, int K, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  const int nk128 = K >> 7;
  const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (w >= rows_pad * nk128) return;
  const int r = w / nk128, kb = w - r * nk128;
  if (r >= rows) {
    if (lane == 0) sf[(size_t)kb * rows_pad + r] = make_uint2(0u, 0u);
    return;
  }
  const uint2 h4 = *reinterpret_cast<const uint2*>(src + (size_t)r * K + kb * 128 + lane * 4);
  const bool bad = (__vcmpeq2(h4.x & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h4.y & 0x7C007C00u, 0x7C007C00u) != 0);
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
  float v[4] = {f0.x, f0.y, f1.x, f1.y};
  fwht4(v);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = shflButterfly(v[i], lane, 1);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = shflButterfly(v[i], lane, 2) * 0.25f;

  float m16 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  m16 = fmaxf(m16, __shfl_xor_sync(~0u, m16, 1));
  m16 = fmaxf(m16, __shfl_xor_sync(~0u, m16, 2));
  float sDeq = 0.f;
  const uint32_t sb = cvtUe4m3Scale(m16 * (1.f / 6.f), sDeq);
  const float inv = (sDeq > 0.f) ? (1.f / sDeq) : 0.f;
  const uint16_t packed = cvtE2m1x4U16(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
  *reinterpret_cast<uint16_t*>(q4 + (size_t)r * (K >> 1) + kb * 64 + lane * 2) = packed;

  const uint32_t c0 = __shfl_sync(~0u, sb, 0),  c1 = __shfl_sync(~0u, sb, 4);
  const uint32_t c2 = __shfl_sync(~0u, sb, 8),  c3 = __shfl_sync(~0u, sb, 12);
  const uint32_t c4 = __shfl_sync(~0u, sb, 16), c5 = __shfl_sync(~0u, sb, 20);
  const uint32_t c6 = __shfl_sync(~0u, sb, 24), c7 = __shfl_sync(~0u, sb, 28);
  if (lane == 0) {
    sf[(size_t)kb * rows_pad + r] = make_uint2(
        c0 | (c1 << 8) | (c2 << 16) | (c3 << 24),
        c4 | (c5 << 8) | (c6 << 16) | (c7 << 24));
  }
#else
  (void)src; (void)q4; (void)sf; (void)rows; (void)rows_pad; (void)K; (void)ovf;
#endif
}

// Vectorized 128-bit load / 32-bit store H16 + NVFP4 quantizer for K % 256 == 0 (768, 1024, 1536, 2048):
//   1 warp = 256 elements = 2 kb128 words; 2 adjacent lanes x 8 elems = one 16-elem H16 block (1 shuffle!).
static __global__ void __launch_bounds__(256)
quantF16H16VecK(const half* __restrict__ src, uint8_t* __restrict__ q4, uint2* __restrict__ sf,
                int rows, int rows_pad, int K, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  const int nk256 = K >> 8;
  const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (w >= rows_pad * nk256) return;
  const int r = w / nk256, kb2 = w - r * nk256;
  const int kbBase = kb2 << 1;
  if (r >= rows) {
    if (lane < 2) sf[(size_t)(kbBase + lane) * rows_pad + r] = make_uint2(0u, 0u);
    return;
  }
  const uint4 h8 = *reinterpret_cast<const uint4*>(src + (size_t)r * K + kb2 * 256 + lane * 8);
  const bool bad = (__vcmpeq2(h8.x & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h8.y & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h8.z & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(h8.w & 0x7C007C00u, 0x7C007C00u) != 0);
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h8.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h8.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h8.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h8.w));
  float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
  fwht8(v);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = shflButterfly(v[i], lane, 1) * 0.25f;

  float m16 = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  m16 = fmaxf(m16, __shfl_xor_sync(~0u, m16, 1));
  float sDeq = 0.f;
  const uint32_t sb = cvtUe4m3Scale(m16 * (1.f / 6.f), sDeq);
  const float inv = (sDeq > 0.f) ? (1.f / sDeq) : 0.f;
  const uint32_t packed = cvtE2m1x8U32(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                       v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
  *reinterpret_cast<uint32_t*>(q4 + (size_t)r * (K >> 1) + kb2 * 128 + lane * 4) = packed;

  const int baseLane = lane & 16;
  const uint32_t c0 = __shfl_sync(~0u, sb, baseLane + 0),  c1 = __shfl_sync(~0u, sb, baseLane + 2);
  const uint32_t c2 = __shfl_sync(~0u, sb, baseLane + 4),  c3 = __shfl_sync(~0u, sb, baseLane + 6);
  const uint32_t c4 = __shfl_sync(~0u, sb, baseLane + 8),  c5 = __shfl_sync(~0u, sb, baseLane + 10);
  const uint32_t c6 = __shfl_sync(~0u, sb, baseLane + 12), c7 = __shfl_sync(~0u, sb, baseLane + 14);
  if ((lane & 15) == 0) {
    sf[(size_t)(kbBase + (lane >> 4)) * rows_pad + r] = make_uint2(
        c0 | (c1 << 8) | (c2 << 16) | (c3 << 24),
        c4 | (c5 << 8) | (c6 << 16) | (c7 << 24));
  }
#else
  (void)src; (void)q4; (void)sf; (void)rows; (void)rows_pad; (void)K; (void)ovf;
#endif
}

// ============================================================================
// 2. ONE-TIME KITE-SAFE H16 + NVFP4 WEIGHT PACKERS (pre-scaled by 16.0f)
// ============================================================================
static __global__ void __launch_bounds__(256)
quantWeightH16K(const half* __restrict__ wInOut, uint8_t* __restrict__ w4, uint2* __restrict__ sfW,
                int inK, int outN, int Np, int ldw, int colOff, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128, kb = idx - n * nk128;
  if (n >= outN) {
    sfW[(size_t)kb * Np + n] = make_uint2(0u, 0u);
    return;
  }
  uint32_t wLo = 0u, wHi = 0u;
  bool bad = false;
  for (int sub = 0; sub < 8; ++sub) {
    const int k0 = kb * 128 + sub * 16;
    float buf[16];
    bool subBad = false;
    for (int i = 0; i < 16; ++i) {
      const half h = wInOut[(size_t)(k0 + i) * ldw + colOff + n];
      unsigned short hu;
      memcpy(&hu, &h, 2);
      if ((hu & 0x7C00u) == 0x7C00u) subBad = true;
      buf[i] = __half2float(h) * WEIGHT_PRESCALE;
    }
    bad |= subBad;
    uint8_t* dst8 = w4 + (size_t)n * (inK >> 1) + (k0 >> 1);
    uint32_t sb = 0x7Fu;  // E4M3 NaN propagates cleanly on non-finite weight
    if (subBad) {
      *reinterpret_cast<uint2*>(dst8) = make_uint2(0u, 0u);
    } else {
      sb = packWeightSub16(buf, dst8);
    }
    if (sub < 4) wLo |= sb << (8 * sub);
    else         wHi |= sb << (8 * (sub - 4));
  }
  if (bad && ovf) atomicExch(ovf, 1u);
  sfW[(size_t)kb * Np + n] = make_uint2(wLo, wHi);
#else
  (void)wInOut; (void)w4; (void)sfW; (void)inK; (void)outN; (void)Np; (void)ldw; (void)colOff; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
quantUpSwiglu2WH16K(const half* __restrict__ w1, uint8_t* __restrict__ w4, uint2* __restrict__ sfW,
                    int inK, int I, int Np, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  const int outN = 2 * I;
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128, kb = idx - n * nk128;
  if (n >= outN) {
    sfW[(size_t)kb * Np + n] = make_uint2(0u, 0u);
    return;
  }
  const int ob = n >> 6, isB = (n >> 5) & 1, r32 = n & 31;
  const int srcCol = isB * I + ob * 32 + r32;
  uint32_t wLo = 0u, wHi = 0u;
  bool bad = false;
  for (int sub = 0; sub < 8; ++sub) {
    const int k0 = kb * 128 + sub * 16;
    float buf[16];
    bool subBad = false;
    for (int i = 0; i < 16; ++i) {
      const half h = w1[(size_t)(k0 + i) * outN + srcCol];
      unsigned short hu;
      memcpy(&hu, &h, 2);
      if ((hu & 0x7C00u) == 0x7C00u) subBad = true;
      buf[i] = __half2float(h) * WEIGHT_PRESCALE;
    }
    bad |= subBad;
    uint8_t* dst8 = w4 + (size_t)n * (inK >> 1) + (k0 >> 1);
    uint32_t sb = 0x7Fu;
    if (subBad) {
      *reinterpret_cast<uint2*>(dst8) = make_uint2(0u, 0u);
    } else {
      sb = packWeightSub16(buf, dst8);
    }
    if (sub < 4) wLo |= sb << (8 * sub);
    else         wHi |= sb << (8 * (sub - 4));
  }
  if (bad && ovf) atomicExch(ovf, 1u);
  sfW[(size_t)kb * Np + n] = make_uint2(wLo, wHi);
#else
  (void)w1; (void)w4; (void)sfW; (void)inK; (void)I; (void)Np; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
quantUpSwiglu3WH16K(const half* __restrict__ w1, uint8_t* __restrict__ w4, uint2* __restrict__ sfW,
                    int inK, int I, int Np, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  const int outN = 3 * I;
  const int nk128 = inK >> 7;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int r = idx / nk128, kb = idx - r * nk128;
  if (r >= outN) {
    sfW[(size_t)kb * Np + r] = make_uint2(0u, 0u);
    return;
  }
  const int blk = r / 192;
  const int rem192 = r - blk * 192;
  const int wn = rem192 / 96;
  const int rem96 = rem192 - wn * 96;
  const int part = rem96 >> 5;  // 0=a, 1=b, 2=u
  const int h = blk * 64 + wn * 32 + (rem96 & 31);
  const int srcCol = part * I + h;
  uint32_t wLo = 0u, wHi = 0u;
  bool bad = false;
  for (int sub = 0; sub < 8; ++sub) {
    const int k0 = kb * 128 + sub * 16;
    float buf[16];
    bool subBad = false;
    for (int i = 0; i < 16; ++i) {
      const half hv = w1[(size_t)(k0 + i) * outN + srcCol];
      unsigned short hu;
      memcpy(&hu, &hv, 2);
      if ((hu & 0x7C00u) == 0x7C00u) subBad = true;
      buf[i] = __half2float(hv) * WEIGHT_PRESCALE;
    }
    bad |= subBad;
    uint8_t* dst8 = w4 + (size_t)r * (inK >> 1) + (k0 >> 1);
    uint32_t sb = 0x7Fu;
    if (subBad) {
      *reinterpret_cast<uint2*>(dst8) = make_uint2(0u, 0u);
    } else {
      sb = packWeightSub16(buf, dst8);
    }
    if (sub < 4) wLo |= sb << (8 * sub);
    else         wHi |= sb << (8 * (sub - 4));
  }
  if (bad && ovf) atomicExch(ovf, 1u);
  sfW[(size_t)kb * Np + r] = make_uint2(wLo, wHi);
#else
  (void)w1; (void)w4; (void)sfW; (void)inK; (void)I; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// 3. MULTI-CTA <= 49.7 KB NVFP4 GEMM (BK=128 elems = 64 B/row SWIZZLE_64B)
// ============================================================================
template <int BM, int BN, int BK_BYTES, int ST>
__host__ __device__ constexpr size_t nv4Smem() {
  return (size_t)(8 * BK_BYTES) + (size_t)ST * (BM + BN) * BK_BYTES + 2 * ST * 8;
}

template <int BM, int BN, int WM_W, int WN_W, int ST, int MINB, int GRP>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
nv4DiffGemmK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
             const uint2* __restrict__ sfA, const uint2* __restrict__ sfB,
             half* __restrict__ Y, int M, int N, int K, int Mp, int Np, int ldy,
             float effAlpha, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  constexpr int BK_BYTES = 64;  // 128 NVFP4 elements per TMA stage!
  constexpr int NW = WM_W * WN_W, WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK_BYTES, B_BYTES = BN * BK_BYTES, STG = A_BYTES + B_BYTES;
  constexpr int PITCH = WN * 2 + 16;
  constexpr uint32_t ALIGN = 512u;
  static_assert(NT % 2 == 0 && WM % 16 == 0 && NW * WM * PITCH <= ST * STG, "tile/epilogue layout");
  static_assert(nv4Smem<BM, BN, BK_BYTES, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk128 = K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)STG);
    tma2(st, &tmA, fb, kb << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kb << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) {
      if (kb < nk128) issue(kb);
    }
  }

  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

#pragma unroll 1
  for (int kb = 0; kb < nk128; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < nk128) {
      const int prev = kb - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();

    // Load 64-bit scale pairs for both k64 halves (kk=0 -> .x, kk=1 -> .y) while waiting on TMA.
    uint2 sA[MT], sB[NT];
    const uint2* pA = sfA + (size_t)kb * Mp;
    const uint2* pB = sfB + (size_t)kb * Np;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = rA_base + mt * 16;
      sA[mt] = (row < Mp) ? __ldg(pA + row) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = rB_base + nt * 8;
      sB[nt] = (col < Np) ? __ldg(pB + col) : make_uint2(0u, 0u);
    }

    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    // Slice kk = 0 (elements 0..63, bytes 0..31)
    uint32_t bReg[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 0));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 0));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) nv4(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1], sA[mt].x, sB[nt].x);
    }

    // Slice kk = 1 (elements 64..127, bytes 32..63)
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 1));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 1));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) nv4(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1], sA[mt].y, sB[nt].y);
    }

    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  uint32_t pk[MT][NT][2];
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c0 = n0 + wn * WN + nt * 8;
      const bool ok0 = (r0 < M && c0 < N), ok1 = (r1 < M && c0 < N);
      const __half2 h0 = __floats2half2_rn(af[mt][nt][0] * effAlpha, af[mt][nt][1] * effAlpha);
      const __half2 h1 = __floats2half2_rn(af[mt][nt][2] * effAlpha, af[mt][nt][3] * effAlpha);
      uint32_t u0, u1;
      memcpy(&u0, &h0, 4);
      memcpy(&u1, &h1, 4);
      if (ok0) bad |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
      if (ok1) bad |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
      pk[mt][nt][0] = u0;
      pk[mt][nt][1] = u1;
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

  const uint32_t sw = sbase + (uint32_t)(warp * WM * PITCH);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      const int mi = lane >> 3;
      const int row = mt * 16 + (mi & 1) * 8 + (lane & 7);
      const int cb = (np * 8 + (mi >> 1) * 8) * 2;
      stsm4(sw + (uint32_t)(row * PITCH + cb), pk[mt][np][0], pk[mt][np][1], pk[mt][np + 1][0], pk[mt][np + 1][1]);
    }
  }
  __syncwarp();

  constexpr int CPR = WN / 8;
  for (int i = lane; i < WM * CPR; i += 32) {
    const int r = i / CPR, c = i % CPR;
    const int m = m0 + wm * WM + r, n = n0 + wn * WN + c * 8;
    if (m < M && n < N) {
      const uint4 v = *reinterpret_cast<const uint4*>(sg + warp * WM * PITCH + r * PITCH + c * 16);
      *reinterpret_cast<uint4*>(Y + (size_t)m * ldy + n) = v;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)Y;
  (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ldy; (void)effAlpha; (void)ovf;
#endif
}

// ============================================================================
// 4. FUSED H16 + NVFP4 EPILOGUE HELPER (for 2-way and 3-way Up+SwiGLU)
//    4 lanes (t = lane & 3) hold 32 elements of one row at physical cols c = 8*k + 2*t + p.
//    Applies exact H16 independently to cols [0..15] and [16..31], computes 2 ue4m3 bytes,
//    quantizes to e2m1 nibbles, transposes 4x4 bytes in 2 shuffles -> 1 aligned uint32_t/lane.
// ============================================================================
#if NV4DF12_DEV
__device__ __forceinline__ uint16_t quantMmaRow32H16Nv4(
    float p0x, float p0y, float p1x, float p1y,
    float p2x, float p2y, float p3x, float p3y,
    int lane, bool liveRow, uint8_t* ewRow) {
  const int t = lane & 3;
  float v[8] = {p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y};

  // Exact H16 butterflies on bits [0..3] of physical col c = 8*k + 2*t + p:
  //   bit 0: p0 <-> p1
  //   bit 1: t & 1 (shfl xor 1)
  //   bit 2: t & 2 (shfl xor 2)
  //   bit 3: k & 1 (k=0 <-> k=1 for cols 0..15; k=2 <-> k=3 for cols 16..31)
  fwht2(v[0], v[1]); fwht2(v[2], v[3]); fwht2(v[4], v[5]); fwht2(v[6], v[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = shflButterfly(v[i], lane, 1);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = shflButterfly(v[i], lane, 2);
  fwht2(v[0], v[2]); fwht2(v[1], v[3]);
  fwht2(v[4], v[6]); fwht2(v[5], v[7]);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= 0.25f;

  float mlo = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  float mhi = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
  mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
  mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
  mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
  mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));

  float sLo = 0.f, sHi = 0.f;
  const uint32_t clo = liveRow ? cvtUe4m3Scale(mlo * (1.f / 6.f), sLo) : 0u;
  const uint32_t chi = liveRow ? cvtUe4m3Scale(mhi * (1.f / 6.f), sHi) : 0u;
  const float invLo = (sLo > 0.f) ? (1.f / sLo) : 0.f;
  const float invHi = (sHi > 0.f) ? (1.f / sHi) : 0.f;

  const uint32_t b0 = cvtE2m1x2Byte(v[0] * invLo, v[1] * invLo);
  const uint32_t b1 = cvtE2m1x2Byte(v[2] * invLo, v[3] * invLo);
  const uint32_t b2 = cvtE2m1x2Byte(v[4] * invHi, v[5] * invHi);
  const uint32_t b3 = cvtE2m1x2Byte(v[6] * invHi, v[7] * invHi);

  // 4x4 byte transpose across t = 0..3 -> lane t holds contiguous 4 bytes for cols [8*t .. 8*t+7].
  const uint32_t p0 = __shfl_xor_sync(~0u, (t & 1) ? b0 : b1, 1);
  const uint32_t p2 = __shfl_xor_sync(~0u, (t & 1) ? b2 : b3, 1);
  const uint32_t u0 = (t & 1) ? (p0 | (b1 << 8)) : (b0 | (p0 << 8));
  const uint32_t u2 = (t & 1) ? (p2 | (b3 << 8)) : (b2 | (p2 << 8));
  const uint32_t r  = __shfl_xor_sync(~0u, (t & 2) ? u0 : u2, 2);
  const uint32_t word = (t & 2) ? (r | (u2 << 16)) : (u0 | (r << 16));
  *reinterpret_cast<uint32_t*>(ewRow + t * 4) = word;

  return (uint16_t)(clo | (chi << 8));
}
#endif

// ============================================================================
// 5. FUSED 2-WAY Up + SwiGLU + H16 + NVFP4 QUANT (BM in {96, 128, 160}, BN=128)
// ============================================================================
template <int BM, int ST, int MINB, int GRP>
static __global__ void __launch_bounds__(128, MINB)
nv4UpSwiglu2BMK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                const uint2* __restrict__ sfA, const uint2* __restrict__ sfB,
                uint8_t* __restrict__ G4, uint2* __restrict__ sfG,
                int M, int I, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  constexpr int BN = 128, BK_BYTES = 64, NW = 4, WM = BM / 2, WN = 64, MT = WM / 16, NT = 8;
  constexpr int A_BYTES = BM * BK_BYTES, B_BYTES = BN * BK_BYTES, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 16;  // 16 bytes data + 8 bytes padding (4-byte & 8-byte aligned, bank-conflict free)
  constexpr uint32_t ALIGN = 512u;
  static_assert(BM % 32 == 0, "BM must be multiple of 32");
  static_assert(nv4Smem<BM, BN, BK_BYTES, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  static_assert(NW * WM * EPITCH + BM * 4 <= ST * STG, "epilogue fits in SMEM");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = (M + BM - 1) / BM, gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk128 = K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)STG);
    tma2(st, &tmA, fb, kb << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kb << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) {
      if (kb < nk128) issue(kb);
    }
  }

  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

#pragma unroll 1
  for (int kb = 0; kb < nk128; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < nk128) {
      const int prev = kb - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();

    uint2 sA[MT], sB[NT];
    const uint2* pA = sfA + (size_t)kb * Mp;
    const uint2* pB = sfB + (size_t)kb * Np;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = rA_base + mt * 16;
      sA[mt] = (row < Mp) ? __ldg(pA + row) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = rB_base + nt * 8;
      sB[nt] = (col < Np) ? __ldg(pB + col) : make_uint2(0u, 0u);
    }

    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint32_t bReg[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 0));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 0));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) nv4(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1], sA[mt].x, sB[nt].x);
    }

#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 1));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 1));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) nv4(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1], sA[mt].y, sB[nt].y);
    }

    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint16_t* sScale = reinterpret_cast<uint16_t*>(sg + NW * WM * EPITCH);
  bool bad = false;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0] * WEIGHT_INV_PRESCALE) * (af[mt][k + 4][0] * WEIGHT_INV_PRESCALE);
      const float v1 = siluT(af[mt][k][1] * WEIGHT_INV_PRESCALE) * (af[mt][k + 4][1] * WEIGHT_INV_PRESCALE);
      const float v2 = siluT(af[mt][k][2] * WEIGHT_INV_PRESCALE) * (af[mt][k + 4][2] * WEIGHT_INV_PRESCALE);
      const float v3 = siluT(af[mt][k][3] * WEIGHT_INV_PRESCALE) * (af[mt][k + 4][3] * WEIGHT_INV_PRESCALE);
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isFiniteBit(v0) && isFiniteBit(v1));
      nfHi |= !(isFiniteBit(v2) && isFiniteBit(v3));
    }
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    if (gr0 < M) bad |= nfLo;
    if (gr1 < M) bad |= nfHi;
    const uint16_t sc0 = quantMmaRow32H16Nv4(
        af[mt][0][0], af[mt][0][1], af[mt][1][0], af[mt][1][1],
        af[mt][2][0], af[mt][2][1], af[mt][3][0], af[mt][3][1],
        lane, gr0 < M, ew + rl0 * EPITCH);
    const uint16_t sc1 = quantMmaRow32H16Nv4(
        af[mt][0][2], af[mt][0][3], af[mt][1][2], af[mt][1][3],
        af[mt][2][2], af[mt][2][3], af[mt][3][2], af[mt][3][3],
        lane, gr1 < M, ew + rl1 * EPITCH);
    if (t == 0) {
      sScale[(wm * WM + rl0) * 2 + wn] = sc0;
      sScale[(wm * WM + rl1) * 2 + wn] = sc1;
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();

  const int outByte0 = bn * 32 + wn * 16;
  for (int r = lane; r < WM; r += 32) {
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH);
      *reinterpret_cast<uint4*>(G4 + (size_t)m * (I >> 1) + outByte0) = v;
    }
  }
  __syncthreads();

  uint32_t* sfG32 = reinterpret_cast<uint32_t*>(sfG + (size_t)(bn >> 1) * Mp);
  for (int r = tid; r < BM; r += NW * 32) {
    if (m0 + r < Mp) {
      const uint32_t word = (uint32_t)sScale[r * 2] | ((uint32_t)sScale[r * 2 + 1] << 16);
      sfG32[(size_t)(m0 + r) * 2 + (bn & 1)] = word;
    }
  }
  // Zero tail padding rows [gridM * BM .. Mp) in the final M-tile so sfG has zero uninitialized entries.
  if (bm == gridM - 1) {
    for (int r = m0 + BM + tid; r < Mp; r += NW * 32) {
      sfG32[(size_t)r * 2 + (bn & 1)] = 0u;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G4; (void)sfG;
  (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// 6. FUSED 3-WAY Up + SwiGLU + H16 + NVFP4 QUANT (Boltz-2: BM=64, BN=192, ST=3)
// ============================================================================
template <int GRP>
static __global__ void __launch_bounds__(128, 2)
nv4UpSwiglu3K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
              const uint2* __restrict__ sfA, const uint2* __restrict__ sfB,
              uint8_t* __restrict__ G4, uint2* __restrict__ sfG,
              int M, int I, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if NV4DF12_DEV
  constexpr int BM = 64, BN = 192, BK_BYTES = 64, ST = 3, NW = 4, WM = 32, WN = 96, MT = 2, NT = 12;
  constexpr int A_BYTES = BM * BK_BYTES, B_BYTES = BN * BK_BYTES, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 16;
  constexpr uint32_t ALIGN = 512u;
  static_assert(nv4Smem<BM, BN, BK_BYTES, ST>() <= 50176u, "2-CTA sm_120/121 SMEM budget");
  static_assert(NW * WM * EPITCH + BM * 4 <= ST * STG, "epilogue fits in SMEM");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (ALIGN - (s0 & (ALIGN - 1u))) & (ALIGN - 1u);
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = (M + BM - 1) / BM, gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk128 = K >> 7;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)STG);
    tma2(st, &tmA, fb, kb << 6, m0);
    tma2(st + A_BYTES, &tmB, fb, kb << 6, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) {
      if (kb < nk128) issue(kb);
    }
  }

  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

#pragma unroll 1
  for (int kb = 0; kb < nk128; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < nk128) {
      const int prev = kb - 1;
      mb_wait(bars + 8 * (ST + prev % ST), (uint32_t)((prev / ST) & 1));
      issue(prev + ST);
    }
    __syncwarp();

    uint2 sA[MT], sB[NT];
    const uint2* pA = sfA + (size_t)kb * Mp;
    const uint2* pB = sfB + (size_t)kb * Np;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = rA_base + mt * 16;
      sA[mt] = (row < Mp) ? __ldg(pA + row) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = rB_base + nt * 8;
      sB[nt] = (col < Np) ? __ldg(pB + col) : make_uint2(0u, 0u);
    }

    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint32_t bReg[NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 0));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 0));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) nv4(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1], sA[mt].x, sB[nt].x);
    }

#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4];
      ldsm4(r, bT + offB(np, 1));
      bReg[np][0] = r[0]; bReg[np][1] = r[1];
      bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t aReg[4];
      ldsm4(aReg, aT + offA(mt, 1));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) nv4(af[mt][nt], aReg, bReg[nt][0], bReg[nt][1], sA[mt].y, sB[nt].y);
    }

    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint16_t* sScale = reinterpret_cast<uint16_t*>(sg + NW * WM * EPITCH);
  bool bad = false;

  auto roundF16Pair = [](float x, float y, bool& nf) -> float2 {
    const __half2 h = __floats2half2_rn(x, y);
    uint32_t u;
    memcpy(&u, &h, 4);
    nf |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
    return __half22float2(h);
  };

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 a0 = roundF16Pair(af[mt][k][0] * WEIGHT_INV_PRESCALE,     af[mt][k][1] * WEIGHT_INV_PRESCALE,     nfLo);
      const float2 b0 = roundF16Pair(af[mt][k + 4][0] * WEIGHT_INV_PRESCALE, af[mt][k + 4][1] * WEIGHT_INV_PRESCALE, nfLo);
      const float2 u0 = roundF16Pair(af[mt][k + 8][0] * WEIGHT_INV_PRESCALE, af[mt][k + 8][1] * WEIGHT_INV_PRESCALE, nfLo);
      const float2 g0 = roundF16Pair((a0.x * sigmH(a0.x) * b0.x) * u0.x,
                                     (a0.y * sigmH(a0.y) * b0.y) * u0.y, nfLo);
      const float2 a1 = roundF16Pair(af[mt][k][2] * WEIGHT_INV_PRESCALE,     af[mt][k][3] * WEIGHT_INV_PRESCALE,     nfHi);
      const float2 b1 = roundF16Pair(af[mt][k + 4][2] * WEIGHT_INV_PRESCALE, af[mt][k + 4][3] * WEIGHT_INV_PRESCALE, nfHi);
      const float2 u1 = roundF16Pair(af[mt][k + 8][2] * WEIGHT_INV_PRESCALE, af[mt][k + 8][3] * WEIGHT_INV_PRESCALE, nfHi);
      const float2 g1 = roundF16Pair((a1.x * sigmH(a1.x) * b1.x) * u1.x,
                                     (a1.y * sigmH(a1.y) * b1.y) * u1.y, nfHi);
      af[mt][k][0] = g0.x; af[mt][k][1] = g0.y; af[mt][k][2] = g1.x; af[mt][k][3] = g1.y;
    }
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    if (gr0 < M) bad |= nfLo;
    if (gr1 < M) bad |= nfHi;
    const uint16_t sc0 = quantMmaRow32H16Nv4(
        af[mt][0][0], af[mt][0][1], af[mt][1][0], af[mt][1][1],
        af[mt][2][0], af[mt][2][1], af[mt][3][0], af[mt][3][1],
        lane, gr0 < M, ew + rl0 * EPITCH);
    const uint16_t sc1 = quantMmaRow32H16Nv4(
        af[mt][0][2], af[mt][0][3], af[mt][1][2], af[mt][1][3],
        af[mt][2][2], af[mt][2][3], af[mt][3][2], af[mt][3][3],
        lane, gr1 < M, ew + rl1 * EPITCH);
    if (t == 0) {
      sScale[(wm * WM + rl0) * 2 + wn] = sc0;
      sScale[(wm * WM + rl1) * 2 + wn] = sc1;
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();

  const int outByte0 = bn * 32 + wn * 16;
  for (int r = lane; r < WM; r += 32) {
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH);
      *reinterpret_cast<uint4*>(G4 + (size_t)m * (I >> 1) + outByte0) = v;
    }
  }
  __syncthreads();

  uint32_t* sfG32 = reinterpret_cast<uint32_t*>(sfG + (size_t)(bn >> 1) * Mp);
  for (int r = tid; r < BM; r += NW * 32) {
    if (m0 + r < Mp) {
      const uint32_t word = (uint32_t)sScale[r * 2] | ((uint32_t)sScale[r * 2 + 1] << 16);
      sfG32[(size_t)(m0 + r) * 2 + (bn & 1)] = word;
    }
  }
  if (bm == gridM - 1) {
    for (int r = m0 + BM + tid; r < Mp; r += NW * 32) {
      sfG32[(size_t)r * 2 + (bn & 1)] = 0u;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G4; (void)sfG;
  (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// 7. HOST LAUNCH ENTRY POINTS
// ============================================================================
static constexpr size_t SM_128x128    = nv4Smem<128, 128, 64, 3>();  // 49,712 B (2 CTAs/SM)
static constexpr size_t SM_64x128     = nv4Smem<64,  128, 64, 3>();  // 37,424 B (2 CTAs/SM)
static constexpr size_t SM_64x128_ST2 = nv4Smem<64,  128, 64, 2>();  // 25,120 B (3 CTAs/SM)
static constexpr size_t SM_64x96      = nv4Smem<64,  96,  64, 3>();  // 31,280 B (3 CTAs/SM)
static constexpr size_t SM_96x96      = nv4Smem<96,  96,  64, 3>();  // 37,424 B (2 CTAs/SM)
static constexpr size_t SM_128x96     = nv4Smem<128, 96,  64, 3>();  // 43,568 B (2 CTAs/SM)
static constexpr size_t SM_96x128_ST2 = nv4Smem<96,  128, 64, 2>();  // 29,216 B (3 CTAs/SM)
static constexpr size_t SM_160x128    = nv4Smem<160, 128, 64, 2>();  // 37,408 B (2 CTAs/SM)
static constexpr size_t SM_64x192     = nv4Smem<64,  192, 64, 3>();  // 49,712 B (2 CTAs/SM)
static_assert(SM_128x128 <= 50176u && SM_64x192 <= 50176u, "2-CTA sm_120/121 SMEM budget");
static_assert(SM_64x128_ST2 <= 33792u && SM_96x128_ST2 <= 33792u, "3-CTA sm_120/121 SMEM budget");

static bool encode2D(CUtensorMap* m, const void* p, int rowBytes, int rows, uint32_t boxB, uint32_t boxR,
                     CUtensorMapL2promotion l2p) {
  auto fn = resolveTmaEncoder();
  if (!fn || !p || (((uintptr_t)p) & 15u) != 0 || rowBytes <= 0 || (rowBytes & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dim[2] = {(cuuint64_t)rowBytes, (cuuint64_t)rows}, st[1] = {(cuuint64_t)rowBytes};
  const cuuint32_t box[2] = {boxB, boxR}, es[2] = {1u, 1u};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool ready() {
  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, nv4df12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32 ||
      (p.ptxVersion != 120 && p.ptxVersion != 121)) {
    (void)cudaGetLastError();
    return false;
  }
  if (!resolveTmaEncoder()) return false;
  auto prep = [&](auto* k, size_t sm) {
    return cudaFuncGetAttributes(&a, k) == cudaSuccess &&
           cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess;
  };
  if (!prep(nv4DiffGemmK<128, 128, 2, 2, 3, 2, 4>, SM_128x128) ||
      !prep(nv4DiffGemmK<64,  128, 2, 2, 3, 2, 4>, SM_64x128) ||
      !prep(nv4DiffGemmK<64,  128, 2, 2, 2, 3, 4>, SM_64x128_ST2) ||
      !prep(nv4DiffGemmK<96,  96,  2, 2, 3, 2, 4>, SM_96x96) ||
      !prep(nv4DiffGemmK<128, 96,  2, 2, 3, 2, 4>, SM_128x96) ||
      !prep(nv4DiffGemmK<64,  96,  2, 2, 3, 2, 4>, SM_64x96) ||
      !prep(nv4UpSwiglu2BMK<128, 3, 2, 4>, SM_128x128) ||
      !prep(nv4UpSwiglu2BMK<96,  2, 3, 4>, SM_96x128_ST2) ||
      !prep(nv4UpSwiglu2BMK<160, 2, 2, 4>, SM_160x128) ||
      !prep(nv4UpSwiglu3K<4>, SM_64x192)) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void quantF16H16(const half* src, uint8_t* q4, uint2* sf, int rows, int rows_pad, int K,
                 unsigned* ovf, cudaStream_t stream) {
  if (!src || !q4 || !sf || rows_pad <= 0 || K < 128 || (K & 127) != 0) return;
  const bool vecOk = ((K & 255) == 0) && ((((uintptr_t)src) & 15u) == 0) && ((((uintptr_t)q4) & 3u) == 0);
  if (vecOk) {
    const int totalW = rows_pad * (K >> 8);
    if (totalW > 0) quantF16H16VecK<<<(unsigned)((totalW + 7) / 8), 256, 0, stream>>>(src, q4, sf, rows, rows_pad, K, ovf);
  } else {
    const int totalW = rows_pad * (K >> 7);
    if (totalW > 0) quantF16H16BaseK<<<(unsigned)((totalW + 7) / 8), 256, 0, stream>>>(src, q4, sf, rows, rows_pad, K, ovf);
  }
}

void quantWeightH16(const half* wInOut, uint8_t* w4, uint2* sfW, int inK, int outN, int Np,
                    int ldw, int colOff, unsigned* ovf, cudaStream_t stream) {
  if (!wInOut || !w4 || !sfW || inK < 128 || (inK & 127) != 0 || outN <= 0 || Np < outN) return;
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantWeightH16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(wInOut, w4, sfW, inK, outN, Np, ldw, colOff, ovf);
}

void quantUpSwiglu2WH16(const half* w1, uint8_t* w4, uint2* sfW, int inK, int I, int Np,
                        unsigned* ovf, cudaStream_t stream) {
  if (!w1 || !w4 || !sfW || inK < 128 || (inK & 127) != 0 || I <= 0 || Np < 2 * I) return;
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantUpSwiglu2WH16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(w1, w4, sfW, inK, I, Np, ovf);
}

void quantUpSwiglu3WH16(const half* w1, uint8_t* w4, uint2* sfW, int inK, int I, int Np,
                        unsigned* ovf, cudaStream_t stream) {
  if (!w1 || !w4 || !sfW || inK < 128 || (inK & 127) != 0 || I <= 0 || (I & 63) != 0 || Np < 3 * I) return;
  const int total = Np * (inK >> 7);
  if (total <= 0) return;
  quantUpSwiglu3WH16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(w1, w4, sfW, inK, I, Np, ovf);
}

bool launchGemm(const uint8_t* x4, const uint2* sfX, const uint8_t* w4, const uint2* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha,
                unsigned* ovf, cudaStream_t stream, bool side) {
  if (!x4 || !sfX || !w4 || !sfW || !Y || M <= 0 || N <= 0 || K < 128 ||
      (K & 127) != 0 || (N & 15) != 0 || (ldy & 7) != 0 || ldy < N ||
      (((uintptr_t)Y) & 15u) != 0 || Mp < ((M + 127) & ~127) || Np < ((N + 127) & ~127))
    return false;
  const int rowBytes = K >> 1;
  const float effAlpha = alpha * WEIGHT_INV_PRESCALE;
  const int sms = deviceSmCount();
  const int tiles128 = ((M + 127) / 128) * ((N + 127) / 128);
  const bool use64 = (sms > 0) && (tiles128 < sms);
  CUtensorMap tmA, tmB;

  // High-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs) wave-tail tile selector.
  if (sms >= 170 && ((N % 96) == 0)) {
    auto wc2 = [&](int tiles, int w1, int w2) -> int {
      const int slots = sms * 2, full = tiles / slots, rem = tiles - full * slots;
      return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
    };
    auto wc3 = [&](int tiles, int w1, int w2, int w3) -> int {
      const int slots = sms * 3, full = tiles / slots, rem = tiles - full * slots;
      return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
    };
    const int t64x128 = ((M + 63) / 64) * ((N + 127) / 128);
    const int t96x96  = ((M + 95) / 96) * (N / 96);
    const int t128x96 = ((M + 127) / 128) * (N / 96);
    const int t64x96  = ((M + 63) / 64) * (N / 96);
    const int c128x128 = wc2(tiles128, 100, 150);
    const int c96x96   = wc2(t96x96,    72, 105);
    const int c128x96  = wc2(t128x96,   86, 128);
    const int c64x96   = wc2(t64x96,    62,  95);
    const int c64x128  = wc3(t64x128,   65,  96, 138);
    int best = 1, bestC = c128x128;
    if (c96x96 < bestC)  { bestC = c96x96;  best = 2; }
    if (c128x96 < bestC) { bestC = c128x96; best = 3; }
    if (!side) {
      if (c64x128 < bestC) { bestC = c64x128; best = 0; }
      if (c64x96 < bestC)  { bestC = c64x96;  best = 4; }
    }
    if (best == 0) {
      if (!encode2D(&tmA, x4, rowBytes, M, 64u, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w4, rowBytes, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      nv4DiffGemmK<64, 128, 2, 2, 2, 3, 4><<<(unsigned)t64x128, 128, SM_64x128_ST2, stream>>>(
          tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, effAlpha, ovf);
      return true;
    }
    if (best >= 2) {
      const int bm = (best == 4) ? 64 : (best == 2 ? 96 : 128);
      if (!encode2D(&tmA, x4, rowBytes, M, 64u, (uint32_t)bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w4, rowBytes, N, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      const unsigned tiles96 = (unsigned)(((M + bm - 1) / bm) * (N / 96));
      if (best == 4) {
        nv4DiffGemmK<64, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_64x96, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, effAlpha, ovf);
      } else if (best == 2) {
        nv4DiffGemmK<96, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_96x96, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, effAlpha, ovf);
      } else {
        nv4DiffGemmK<128, 96, 2, 2, 3, 2, 4><<<tiles96, 128, SM_128x96, stream>>>(
            tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, effAlpha, ovf);
      }
      return true;
    }
  }

  const uint32_t boxM = use64 ? 64u : 128u;
  if (!encode2D(&tmA, x4, rowBytes, M, 64u, boxM, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w4, rowBytes, N, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  if (use64) {
    const unsigned tiles64 = (unsigned)(((M + 63) / 64) * ((N + 127) / 128));
    nv4DiffGemmK<64, 128, 2, 2, 3, 2, 4><<<tiles64, 128, SM_64x128, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, effAlpha, ovf);
  } else {
    nv4DiffGemmK<128, 128, 2, 2, 3, 2, 4><<<(unsigned)tiles128, 128, SM_128x128, stream>>>(
        tmA, tmB, sfX, sfW, Y, M, N, K, Mp, Np, ldy, effAlpha, ovf);
  }
  return true;
}

bool launchUpSwiglu2(const uint8_t* x4, const uint2* sfX, const uint8_t* w4, const uint2* sfW,
                     uint8_t* G4, uint2* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream) {
  if (!x4 || !sfX || !w4 || !sfW || !G4 || !sfG || M <= 0 || I < 128 || K < 128 ||
      (K & 127) != 0 || (I & 127) != 0 || (Mp & 127) != 0 ||
      (((uintptr_t)G4) & 15u) != 0 || Mp < ((M + 127) & ~127) || Np < ((2 * I + 127) & ~127))
    return false;
  const int rowBytes = K >> 1;
  const int gridN = I / 64;
  const int tiles128 = ((M + 127) / 128) * gridN;
  const int sms = deviceSmCount();
  CUtensorMap tmA, tmB;

  if (sms >= 170) {
    auto wc2 = [&](int t, int w1, int w2) -> int {
      const int slots = sms * 2, full = t / slots, rem = t - full * slots;
      return full * w2 + (rem == 0 ? 0 : (rem <= sms ? w1 : w2));
    };
    auto wc3 = [&](int t, int w1, int w2, int w3) -> int {
      const int slots = sms * 3, full = t / slots, rem = t - full * slots;
      return full * w3 + (rem == 0 ? 0 : (rem <= sms ? w1 : (rem <= 2 * sms ? w2 : w3)));
    };
    const int tiles96  = ((M + 95) / 96) * gridN;
    const int tiles160 = ((M + 159) / 160) * gridN;
    const int c128 = wc2(tiles128, 100, 138);
    const int c160 = wc2(tiles160, 108, 164);
    const int c96  = wc3(tiles96,   78, 112, 162);
    if (c96 < c128 && c96 < c160) {
      if (!encode2D(&tmA, x4, rowBytes, M, 64u, 96u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w4, rowBytes, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      nv4UpSwiglu2BMK<96, 2, 3, 4><<<(unsigned)tiles96, 128, SM_96x128_ST2, stream>>>(
          tmA, tmB, sfX, sfW, G4, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
    if (c160 < c128) {
      if (!encode2D(&tmA, x4, rowBytes, M, 64u, 160u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
          !encode2D(&tmB, w4, rowBytes, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
        return false;
      nv4UpSwiglu2BMK<160, 2, 2, 4><<<(unsigned)tiles160, 128, SM_160x128, stream>>>(
          tmA, tmB, sfX, sfW, G4, sfG, M, I, K, Mp, Np, ovf);
      return true;
    }
  }

  if (!encode2D(&tmA, x4, rowBytes, M, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w4, rowBytes, 2 * I, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  nv4UpSwiglu2BMK<128, 3, 2, 4><<<(unsigned)tiles128, 128, SM_128x128, stream>>>(
      tmA, tmB, sfX, sfW, G4, sfG, M, I, K, Mp, Np, ovf);
  return true;
}

bool launchUpSwiglu3(const uint8_t* x4, const uint2* sfX, const uint8_t* w4, const uint2* sfW,
                     uint8_t* G4, uint2* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream) {
  if (!x4 || !sfX || !w4 || !sfW || !G4 || !sfG || M <= 0 || I < 128 || K < 128 ||
      (K & 127) != 0 || (I & 127) != 0 || (Mp & 127) != 0 ||
      (((uintptr_t)G4) & 15u) != 0 || Mp < ((M + 127) & ~127) || Np < ((3 * I + 127) & ~127))
    return false;
  const int rowBytes = K >> 1;
  const int gridN = I / 64;
  const unsigned ctas = (unsigned)(((M + 63) / 64) * gridN);
  CUtensorMap tmA, tmB;
  if (!encode2D(&tmA, x4, rowBytes, M, 64u, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
      !encode2D(&tmB, w4, rowBytes, 3 * I, 64u, 192u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B))
    return false;
  nv4UpSwiglu3K<4><<<ctas, 128, SM_64x192, stream>>>(
      tmA, tmB, sfX, sfW, G4, sfG, M, I, K, Mp, Np, ovf);
  return true;
}

bool wantQkvFork(int M, int N, int K) {
  const int sms = deviceSmCount();
  if (sms < 170 || K != 768 || N != 1536 || M < 256) return false;
  const int tQK = ((M + 63) / 64) * ((N + 127) / 128);
  const int tVG = ((M + 127) / 128) * ((N + 127) / 128);
  const int sQ = 3 * sms, sV = 2 * sms;
  const int remQ = (tQK % sQ == 0) ? sQ : (tQK % sQ);
  const int remV = (tVG % sV == 0) ? sV : (tVG % sV);
  return remQ <= (sQ * 4) / 5 && remV <= (sV * 4) / 5;
}

}  // namespace nv4df12
#endif
