// triattn128_sm12_tu.cu - Blackwell (sm_120a / sm_121a) C=128 Fused TMA + MXFP8 Pair Attention (H=4, D=32):
//   kvBias128Mx8K + fusedTriAttn128TmaK (BQ=64, RR=3, 416t) / fusedTriAttn128Tma128K (BQ=128, RR=2, 512t)
//
// Strictly STACK=0, LOCAL=0, KITE-clean bounds (integer offsets; pointers formed only inside valid branches),
// all if-constexpr bodies braced (check_if_constexpr.py clean), guarded by sm_120a/sm_121a feature macros
// and #if LF_TRIATTN128_SM12 so non-Blackwell arches (sm_80, sm_89, sm_90a) and =0 builds stay 100% clean.
//
// Attribution (Beer-Ware Rev. 42):
// - colabfold-cuda (Sergey Ovchinnikov, Milot Mirdita, Martin Steinegger et al.)
// - triattn256_tma.cuh warp-specialized TMA architecture (Milot Mirdita)
// - mx8trans12_tu.cu / mx8grid12_tu.cu Blackwell MXFP8 & KITE/CZ safety conventions (Ramith Hettiarachchi)
#include "triattn128_sm12.h"
#if LF_TRIATTN128_SM12
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Compile-time sub-mode switches scoped to this TU:
//   LF_TRIATTN128_SM12_APPROX_ONLY: 1 = default (--fp8 --approx only; plain --fp8 stays 0-ULP bit-exact on f8l128),
//                                   0 = opt-in also for MXFP8_MODEL in plain --fp8
#ifndef LF_TRIATTN128_SM12_APPROX_ONLY
#define LF_TRIATTN128_SM12_APPROX_ONLY 1
#endif
#ifndef LF_TA128_BQ128_MIN
#define LF_TA128_BQ128_MIN 512
#endif
#ifndef LF_TA128_BQ128_MAX
#define LF_TA128_BQ128_MAX 1152
#endif

namespace triattn128sm12 {

using bf16 = __nv_bfloat16;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define TA128_MX8_DEV 1
static __global__ void __launch_bounds__(32) ta128Mx8ProbeK() {}
#else
#define TA128_MX8_DEV 0
static __global__ void ta128Mx8ProbeK() {}
#endif

#define TA128_DEVI static __device__ __forceinline__

#if TA128_MX8_DEV
constexpr float LOG2E = 1.4426950408889634f;

TA128_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TA128_DEVI uint32_t h2u(__half2 x) { uint32_t u; memcpy(&u, &x, 4); return u; }
TA128_DEVI __half2 u2h2(uint32_t u) { __half2 x; memcpy(&x, &u, 4); return x; }
TA128_DEVI void ldmatrix_x4a(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
TA128_DEVI uint32_t ex2_h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
TA128_DEVI uint32_t pack_e4m3x2_h2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
TA128_DEVI void mma_e4m3h_k32(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TA128_DEVI void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)) : "memory");
}
// Standard FP32-accumulating E4M3 MMA (NOT unit-scale kind::mxf8f6f4, which regresses +10-14% on RTX PRO 6000!)
TA128_DEVI void mma_e4m3f_k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TA128_DEVI void mma_lsum_e4m3_k32(float& l0, float& l2, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  float d1, d3;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, 0f00000000, %2, 0f00000000};"
      : "+f"(l0), "=f"(d1), "+f"(l2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(0x38383838u), "r"(0x38383838u));
  asm volatile("" :: "f"(d1), "f"(d3));
}
TA128_DEVI int sw128(int r, int c) { return r * 128 + (((c >> 4) ^ (r & 7)) << 4) + (c & 15); }
TA128_DEVI int swz128B(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) << 3); }
TA128_DEVI float sigm_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return r;
}
TA128_DEVI uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
TA128_DEVI float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}
TA128_DEVI uint16_t pack_e4m3x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
TA128_DEVI uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
TA128_DEVI void barInit(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(count) : "memory");
}
TA128_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TA128_DEVI void barArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(su(b)) : "memory");
}
TA128_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
  }
}
TA128_DEVI void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
TA128_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su(dst)), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TA128_DEVI void cp_async_cg_16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
template <int BID>
TA128_DEVI void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
TA128_DEVI void cSync384() { asm volatile("barrier.cta.sync 1, 384;\n" ::: "memory"); }
#endif

// ============================================================================
// PART 1: Fused 2-Kernel TMA + MXFP8 TriAttn (C=128, H=4, D=32)
// ============================================================================

static __global__ void __launch_bounds__(128)
packWo128Mx8K(const half* __restrict__ wo, uint8_t* __restrict__ img, unsigned* __restrict__ ovf) {
#if TA128_MX8_DEV
  constexpr int STG = 32 * 128 + 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 128) return;
  const int slab = idx >> 5, nl = idx & 31, col = idx;
  uint8_t* S = img + (size_t)slab * STG;
  uint32_t* scOut = reinterpret_cast<uint32_t*>(S + 32 * 128);
  uint32_t word = 0;
  bool bad = false;
  for (int kb = 0; kb < 4; ++kb) {
    float am = 0.f;
    const int kBase = kb * 32;
    for (int k = 0; k < 32; ++k) {
      const float v = __half2float(wo[(size_t)(kBase + k) * 128 + col]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    const uint32_t code = ue8m0Of(am);
    const float inv = ue8m0Inv(code);
    for (int k = 0; k < 32; ++k) {
      S[sw128(nl, kBase + k)] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(wo[(size_t)(kBase + k) * 128 + col]) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * kb);
  }
  scOut[(nl & 7) * 4 + (nl >> 3)] = word;
  if (bad && ovf) atomicExch(ovf, 1u);
#else
  (void)wo; (void)img; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
packQg128Mx8K(const half* __restrict__ wq, const half* __restrict__ wg, uint8_t* __restrict__ img, unsigned* __restrict__ ovf) {
#if TA128_MX8_DEV
  constexpr int STG = 32 * 128 + 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 8 * 32) return;
  const int slab = idx >> 5, nl = idx & 31;
  uint8_t* S = img + (size_t)slab * STG;
  uint32_t* scOut = reinterpret_cast<uint32_t*>(S + 32 * 128);
  const half* rowPtr = (slab < 4)
      ? (wq + (size_t)(slab * 32 + nl) * 128)
      : (wg + (size_t)((slab - 4) * 32 + nl) * 128);
  uint32_t word = 0;
  bool bad = false;
  for (int kb = 0; kb < 4; ++kb) {
    float am = 0.f;
    const int kBase = kb * 32;
    for (int k = 0; k < 32; ++k) {
      const float v = __half2float(rowPtr[kBase + k]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    const uint32_t code = ue8m0Of(am);
    const float inv = ue8m0Inv(code);
    for (int k = 0; k < 32; ++k) {
      S[sw128(nl, kBase + k)] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(rowPtr[kBase + k]) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * kb);
  }
  scOut[(nl & 7) * 4 + (nl >> 3)] = word;
  if (bad && ovf) atomicExch(ovf, 1u);
#else
  (void)wq; (void)wg; (void)img; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
packKvBias128Mx8K(
    const half* __restrict__ wk, const half* __restrict__ wv, const half* __restrict__ wb,
    uint8_t* __restrict__ img, unsigned* __restrict__ ovf) {
#if TA128_MX8_DEV
  constexpr int STG = 32 * 128 + 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 9 * 32) return;
  const int slab = idx >> 5, nl = idx & 31;
  uint8_t* S = img + (size_t)slab * STG;
  uint32_t* scOut = reinterpret_cast<uint32_t*>(S + 32 * 128);
  auto elem = [&](int k) -> float {
    if (slab < 4)      return __half2float(wk[(size_t)(slab * 32 + nl) * 128 + k]);
    else if (slab < 8) return __half2float(wv[(size_t)k * 128 + (slab - 4) * 32 + nl]);
    else               return nl < 4 ? __half2float(wb[(size_t)k * 4 + nl]) : 0.f;
  };
  uint32_t word = 0;
  bool bad = false;
  for (int kb = 0; kb < 4; ++kb) {
    float am = 0.f;
    const int kBase = kb * 32;
    for (int k = 0; k < 32; ++k) {
      const float v = elem(kBase + k);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    const uint32_t code = ue8m0Of(am);
    const float inv = ue8m0Inv(code);
    for (int k = 0; k < 32; ++k) {
      S[sw128(nl, kBase + k)] =
          (uint8_t)__nv_cvt_float_to_fp8(elem(kBase + k) * inv, __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * kb);
  }
  scOut[(nl & 7) * 4 + (nl >> 3)] = word;
  if (bad && ovf) atomicExch(ovf, 1u);
#else
  (void)wk; (void)wv; (void)wb; (void)img; (void)ovf;
#endif
}

// Pass 1: Row-aligned 16-key warp tiles (8 warps = 128 keys/CTA, 17,408 B SMEM, 2 blk/SM, STACK=0).
// Writes coalesced uint4 K_out[n][4][n_pad][32] and inline warp-shuffle transposed uint4
// V_out[n][4][32][n_pad] (fp8VtK permuted order for zero-PRMT TMA SWIZZLE_64B loads) + f16 bias_out.
static __global__ void __launch_bounds__(256, 2) kvBias128Mx8K(
    const bf16* __restrict__ pair, const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const uint8_t* __restrict__ kvbImg, const unsigned* __restrict__ packOvf,
    uint8_t* __restrict__ K_out, uint8_t* __restrict__ V_out, half* __restrict__ bias_out,
    int n, int n_pad, int stride, bool tr, bool swapBias, unsigned* __restrict__ ovf) {
#if TA128_MX8_DEV
  constexpr int R = 128, NTH = 256, STG = 32 * 128 + 128, STG_STRIDE = (STG + 127) & ~127;
  constexpr int YS_OFF = 2 * STG_STRIDE;
  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t sb = su(smem);
  uint32_t* Xs8 = reinterpret_cast<uint32_t*>(smem);
  uint32_t* sX  = reinterpret_cast<uint32_t*>(smem + R * 128);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  if (blockIdx.x == 0 && tid == 0 && ovf && *packOvf) atomicExch(ovf, 1u);
  const unsigned per = ((unsigned)n + 15u) >> 4;
  const unsigned totalTiles = per * (unsigned)n;
  const unsigned tileId = blockIdx.x * 8u + (unsigned)warp;
  const bool live = tileId < totalTiles;
  const unsigned gr = live ? (tileId / per) : 0u;
  const unsigned p0 = live ? ((tileId - gr * per) << 4) : 0u;
  const int len = !live ? 0 : (p0 + 16u > (unsigned)n ? (n - (int)p0) : 16);

  {
    const float4 s4 = *reinterpret_cast<const float4*>(ln_s + lane * 4);
    const float4 o4 = *reinterpret_cast<const float4*>(ln_o + lane * 4);
    bool badLn = false;
    for (int i = 0; i < 16; ++i) {
      const int r = warp * 16 + i;
      float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
      if (i < len) {
        const size_t idx = tr ? ((size_t)(p0 + (unsigned)i) * (size_t)n + gr)
                              : ((size_t)gr * (size_t)n + p0 + (unsigned)i);
        const uint2 w = *reinterpret_cast<const uint2*>(pair + idx * 128 + lane * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
      }
      float sum = (f0 + f1) + (f2 + f3);
#pragma unroll
      for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
      const float mean = sum * (1.f / 128.f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      float var = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
#pragma unroll
      for (int off = 16; off; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
      // Check rawVar before rsqrtf so NaN/Inf variance sets badLn (GENIE, PR #1611#issuecomment-8225416818).
      const float rawVar = var * (1.f / 128.f);
      const float rstd = rsqrtf(rawVar + 1e-5f);
      badLn |= !isfinite(mean) | !isfinite(rawVar) | !isfinite(rstd);
      const float y0 = f0 * rstd * s4.x + o4.x;
      const float y1 = f1 * rstd * s4.y + o4.y;
      const float y2 = f2 * rstd * s4.z + o4.z;
      const float y3 = f3 * rstd * s4.w + o4.w;
      float m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      const uint32_t code = ue8m0Of(m);
      const float inv = ue8m0Inv(code);
      Xs8[r * 32 + (lane ^ ((r & 7) << 2))] = e4x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
      const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
      if (lane == 0) sX[r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
    if (__any_sync(0xffffffffu, badLn) && lane == 0 && ovf) atomicExch(ovf, 1u);
  }
  __syncwarp();

  uint32_t xa[4][4];
  const uint32_t sA = sX[warp * 16 + g + ((lane & 1) << 3)];
  const int xRow = warp * 16 + (lane & 15), xHalf = (lane >> 4) * 16;
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    ldmatrix_x4a(xa[kb], sb + (uint32_t)sw128(xRow, kb * 32 + xHalf));
  }
  __syncthreads();

  auto issueSlab = [&](int slab, int st) {
    const uint32_t d = sb + (uint32_t)(st * STG_STRIDE);
    const uint8_t* src = kvbImg + (size_t)slab * STG;
    for (int p = tid; p < STG / 16; p += NTH) cp_async_cg_16(d + 16u * (uint32_t)p, src + 16 * p);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  issueSlab(0, 0);

  uint8_t* const Ys = smem + YS_OFF + warp * 512;
  const int wN0 = (lane & 7) + ((lane >> 4) << 3), wK0 = ((lane >> 3) & 1) * 16;

#pragma unroll 1
  for (int slab = 0; slab < 8; ++slab) {
    const int st = slab & 1;
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    issueSlab(slab + 1, st ^ 1);

    const uint32_t Wcur = sb + (uint32_t)(st * STG_STRIDE);
    const uint32_t* sWc = reinterpret_cast<const uint32_t*>(smem + st * STG_STRIDE + 32 * 128) + g * 4;
    float acc[4][4] = {};
#pragma unroll
    for (int nt2 = 0; nt2 < 2; ++nt2) {
      const uint32_t sb0 = sWc[nt2 * 2 + 0], sb1 = sWc[nt2 * 2 + 1];
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t fb[4];
        ldmatrix_x4a(fb, Wcur + (uint32_t)sw128(nt2 * 16 + wN0, kb * 32 + wK0));
        if (kb == 0) { mx8<0>(acc[nt2 * 2], xa[0], fb[0], fb[1], sA, sb0); mx8<0>(acc[nt2 * 2 + 1], xa[0], fb[2], fb[3], sA, sb1); }
        if (kb == 1) { mx8<1>(acc[nt2 * 2], xa[1], fb[0], fb[1], sA, sb0); mx8<1>(acc[nt2 * 2 + 1], xa[1], fb[2], fb[3], sA, sb1); }
        if (kb == 2) { mx8<2>(acc[nt2 * 2], xa[2], fb[0], fb[1], sA, sb0); mx8<2>(acc[nt2 * 2 + 1], xa[2], fb[2], fb[3], sA, sb1); }
        if (kb == 3) { mx8<3>(acc[nt2 * 2], xa[3], fb[0], fb[1], sA, sb0); mx8<3>(acc[nt2 * 2 + 1], xa[3], fb[2], fb[3], sA, sb1); }
      }
    }

    const int h = slab & 3;
    if (slab < 4) {
      // K: stage in Q's matching D-permutation and store coalesced uint4 [n][4][n_pad][32]
      *reinterpret_cast<uint32_t*>(Ys + g * 32 + t * 4) =
          (uint32_t)pack_e4m3x2(acc[0][0], acc[0][1]) | ((uint32_t)pack_e4m3x2(acc[1][0], acc[1][1]) << 16);
      *reinterpret_cast<uint32_t*>(Ys + g * 32 + 16 + t * 4) =
          (uint32_t)pack_e4m3x2(acc[2][0], acc[2][1]) | ((uint32_t)pack_e4m3x2(acc[3][0], acc[3][1]) << 16);
      *reinterpret_cast<uint32_t*>(Ys + (g + 8) * 32 + t * 4) =
          (uint32_t)pack_e4m3x2(acc[0][2], acc[0][3]) | ((uint32_t)pack_e4m3x2(acc[1][2], acc[1][3]) << 16);
      *reinterpret_cast<uint32_t*>(Ys + (g + 8) * 32 + 16 + t * 4) =
          (uint32_t)pack_e4m3x2(acc[2][2], acc[2][3]) | ((uint32_t)pack_e4m3x2(acc[3][2], acc[3][3]) << 16);
      __syncwarp();
      const int kr = lane >> 1, kc16 = lane & 1;
      if (kr < len) {
        const size_t kOff = (((size_t)gr * 4 + (size_t)h) * (size_t)n_pad + p0 + (unsigned)kr) * 32u + (unsigned)(kc16 * 16);
        *reinterpret_cast<uint4*>(K_out + kOff) = *reinterpret_cast<const uint4*>(Ys + kr * 32 + kc16 * 16);
      }
      __syncwarp();
    } else {
      // V: inline warp-shuffle transpose into fp8VtK permuted [dim=32][16] and store coalesced uint4 [n][4][32][n_pad]
      const bool odd = (g & 1) != 0, aOk = g < len, bOk = (g + 8) < len;
      uint32_t m[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t x = aOk ? (uint32_t)pack_e4m3x2(acc[nt][0], acc[nt][1]) : 0u;
        const uint32_t y = bOk ? (uint32_t)pack_e4m3x2(acc[nt][2], acc[nt][3]) : 0u;
        m[nt] = (x & 0xFFu) | ((y & 0xFFu) << 8) | ((x & 0xFF00u) << 8) | ((y & 0xFF00u) << 16);
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        const uint32_t give = odd ? ((m[nt] & 0xFFFFu) | (m[nt + 1] << 16))
                                  : ((m[nt] >> 16) | (m[nt + 1] & 0xFFFF0000u));
        const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint32_t mine = odd ? (m[nt + e] >> 16) : (m[nt + e] & 0xFFFFu);
          const uint32_t his  = e ? (got >> 16) : (got & 0xFFFFu);
          const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
          const uint32_t wd = (lo & 0xFFu) | ((hi & 0xFFu) << 8) | ((lo & 0xFF00u) << 8) | ((hi & 0xFF00u) << 16);
          *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + t * 2 + (int)odd) * 16 + (g >> 1) * 4) = wd;
        }
      }
      __syncwarp();
      if (live) {
        const size_t vBase = (((size_t)gr * 4 + (size_t)h) * 32u + (size_t)lane) * (size_t)n_pad;
        *reinterpret_cast<uint4*>(V_out + vBase + p0) = *reinterpret_cast<const uint4*>(Ys + lane * 16);
        if (p0 + 16u >= (unsigned)n) {
          for (unsigned q = p0 + 16u; q < (unsigned)n_pad; q += 16u) {
            *reinterpret_cast<uint4*>(V_out + vBase + q) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      __syncwarp();
    }
  }

  // Bias slab (slab == 8, in stage 0)
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
  float fb[4] = {};
  {
    const uint32_t* sW = reinterpret_cast<const uint32_t*>(smem + 32 * 128);
    const uint32_t sb0 = sW[g * 4];
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t f0[4];
      ldmatrix_x4a(f0, sb + (uint32_t)sw128(wN0, kb * 32 + wK0));
      if (kb == 0) mx8<0>(fb, xa[0], f0[0], f0[1], sA, sb0);
      if (kb == 1) mx8<1>(fb, xa[1], f0[0], f0[1], sA, sb0);
      if (kb == 2) mx8<2>(fb, xa[2], f0[0], f0[1], sA, sb0);
      if (kb == 3) mx8<3>(fb, xa[3], f0[0], f0[1], sA, sb0);
    }
  }
  if (swapBias == tr) {
    half* Bs = reinterpret_cast<half*>(Ys);
    if (t < 2) {
      Bs[(t * 2) * 16 + g]         = __float2half(fb[0] * LOG2E);
      Bs[(t * 2 + 1) * 16 + g]     = __float2half(fb[1] * LOG2E);
      Bs[(t * 2) * 16 + g + 8]     = __float2half(fb[2] * LOG2E);
      Bs[(t * 2 + 1) * 16 + g + 8] = __float2half(fb[3] * LOG2E);
    }
    __syncwarp();
    if (live) {
      const int bh = lane >> 3, be = (lane & 7) * 2;
      const size_t bOff = ((size_t)bh * (size_t)n + gr) * (size_t)stride + p0 + (unsigned)be;
      if (be + 1 < len) {
        *reinterpret_cast<uint32_t*>(bias_out + bOff) = *reinterpret_cast<const uint32_t*>(Bs + bh * 16 + be);
      } else if (be < len) {
        bias_out[bOff] = Bs[bh * 16 + be];
      }
    }
  } else {
    if (t < 2) {
      const int h0 = t * 2, h1 = t * 2 + 1;
      const size_t hStride = (size_t)n * (size_t)stride;
      if (g < len) {
        const size_t bOff = (size_t)(p0 + (unsigned)g) * (size_t)stride + gr;
        bias_out[(size_t)h0 * hStride + bOff] = __float2half(fb[0] * LOG2E);
        bias_out[(size_t)h1 * hStride + bOff] = __float2half(fb[1] * LOG2E);
      }
      if (g + 8 < len) {
        const size_t bOff = (size_t)(p0 + (unsigned)(g + 8)) * (size_t)stride + gr;
        bias_out[(size_t)h0 * hStride + bOff] = __float2half(fb[2] * LOG2E);
        bias_out[(size_t)h1 * hStride + bOff] = __float2half(fb[3] * LOG2E);
      }
    }
  }
#else
  (void)pair; (void)ln_s; (void)ln_o; (void)kvbImg; (void)packOvf;
  (void)K_out; (void)V_out; (void)bias_out; (void)n; (void)n_pad; (void)stride; (void)tr; (void)swapBias; (void)ovf;
#endif
}

struct TmaParams {
  CUtensorMap mk;
  CUtensorMap mv;
  CUtensorMap mb;
};

// Pass 2A (n < 512): BQ=64, RR=3, 416t (12 compute + 1 TMA warp), 2-stage TMA, standard FP32-PV.
// Warp-private Osc layout inside each warp's own sg_src slice (zero cross-warp aliasing, 100% deterministic).
static __global__ void __launch_bounds__(416, 1) fusedTriAttn128TmaK(
    const bf16* pair_in, bf16* pair_out,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const uint8_t* __restrict__ qgImg, const float* __restrict__ gb,
    const uint8_t* __restrict__ woImg, const float* __restrict__ ob,
    const __grid_constant__ TmaParams tma,
    int n, bool tr, bool outTr, unsigned* __restrict__ ovf) {
#if TA128_MX8_DEV
  constexpr int BQ = 64, BK = 64, RR = 3;
  constexpr int NCOMP = 384;
  constexpr int TMA_WARP = 12;
  constexpr int NST = 2;
  constexpr int HEAD_BYTES = RR * 4096;                    // 12,288 B
  constexpr int Q_HALF = RR * 2048;                        //  6,144 B
  constexpr int QSG_BYTES = H * HEAD_BYTES;                // 49,152 B
  constexpr int STAGE_BYTES = 8192 + 2 * RR * 2048;        // 20,480 B
  constexpr int BAR_OFF = QSG_BYTES + NST * STAGE_BYTES;   // 90,112 B
  constexpr int STG_QG = 32 * 128 + 128;                   //  4,224 B
  constexpr int STG_QG_STRIDE = (STG_QG + 127) & ~127;     //  4,224 B
  constexpr int STG_WO = 32 * 128 + 128;                   //  4,224 B

  extern __shared__ __align__(1024) char smem_raw[];
  uint64_t* bars     = reinterpret_cast<uint64_t*>(smem_raw + BAR_OFF);
  uint64_t* produced = bars + 0;
  uint64_t* consumed = bars + NST;
  uint64_t* q_done   = bars + 2 * NST;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

  constexpr int GRP = 12;
  const int nbg = (n + RR - 1) / RR;
  const int g_id = (int)blockIdx.y;
  const int bg0 = g_id * GRP;
  const int grp_sz = min(GRP, nbg - bg0);
  const int q_blk = (int)blockIdx.x / grp_sz;
  const int bg = bg0 + ((int)blockIdx.x % grp_sz);
  const int q0 = q_blk * BQ;
  const int b0 = bg * RR;
  if (q0 >= n || b0 >= n) return;
  const int b1 = (b0 + 1 < n) ? (b0 + 1) : b0;
  const int b2 = (b0 + 2 < n) ? (b0 + 2) : b1;
  const int nk = (n + BK - 1) / BK;

  if (tid == 0) {
    barInit(&produced[0], 1);
    barInit(&produced[1], 1);
    barInit(&consumed[0], NCOMP);
    barInit(&consumed[1], NCOMP);
    barInit(q_done, NCOMP);
  }
  __syncthreads();

  if (warp == TMA_WARP) {
    if (lane == 0) {
      barWait(q_done, 0);
      fence_async_smem();
      uint32_t cp0 = 0, cp1 = 0;
      int step = 0, st = 0;
      for (int h = 0; h < H; ++h) {
        const int bh0 = b0 * H + h, bh1 = b1 * H + h, bh2 = b2 * H + h;
        for (int kb = 0; kb < nk; ++kb) {
          if (step >= NST) {
            if (st == 0) { barWait(&consumed[0], cp0); cp0 ^= 1; }
            else         { barWait(&consumed[1], cp1); cp1 ^= 1; }
            fence_async_smem();
          }
          char* st_ptr = smem_raw + QSG_BYTES + st * STAGE_BYTES;
          const int k0 = kb * BK;
          barExpect(&produced[st], STAGE_BYTES);
          tma3(st_ptr + 0,                        &tma.mb, &produced[st], k0, q0, h);
          tma3(st_ptr + 8192 + 0 * 2048,          &tma.mk, &produced[st], 0,  k0, bh0);
          tma3(st_ptr + 8192 + 1 * 2048,          &tma.mk, &produced[st], 0,  k0, bh1);
          tma3(st_ptr + 8192 + 2 * 2048,          &tma.mk, &produced[st], 0,  k0, bh2);
          tma3(st_ptr + 8192 + Q_HALF + 0 * 2048, &tma.mv, &produced[st], k0, 0,  bh0);
          tma3(st_ptr + 8192 + Q_HALF + 1 * 2048, &tma.mv, &produced[st], k0, 0,  bh1);
          tma3(st_ptr + 8192 + Q_HALF + 2 * 2048, &tma.mv, &produced[st], k0, 0,  bh2);
          ++step;
          st ^= 1;
        }
      }
    }
    return;
  }

  const int slot = warp >> 2;
  const int w_in = warp & 3;
  const int my_row0 = w_in * 16;
  const int b_my = b0 + slot;

  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int qm   = lane >> 3;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t sbRaw = su(smem_raw);
  bool badOut = false;

  // ==================== Phase 1 (MXFP8): LN -> xa[4][4] + sA -> Wq/Wg direct to [0..QSG_BYTES) ====================
  {
    constexpr int SLOT_X = 64 * 128;
    constexpr int SY_OFF = RR * SLOT_X;
    uint32_t* Xs8 = reinterpret_cast<uint32_t*>(smem_raw + slot * SLOT_X);
    uint32_t* sY  = reinterpret_cast<uint32_t*>(smem_raw + SY_OFF + slot * 64 * 4);
    const float4 s4 = *reinterpret_cast<const float4*>(ln_s + lane * 4);
    const float4 o4 = *reinterpret_cast<const float4*>(ln_o + lane * 4);
    bool badLn = false;
    for (int i = 0; i < 16; ++i) {
      const int r = my_row0 + i, qr = q0 + r;
      float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
      if (qr < n && b_my < n) {
        const size_t idx = tr ? ((size_t)qr * (size_t)n + (size_t)b_my) : ((size_t)b_my * (size_t)n + (size_t)qr);
        const uint2 w = *reinterpret_cast<const uint2*>(pair_in + idx * 128 + lane * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
      }
      float sum = (f0 + f1) + (f2 + f3);
#pragma unroll
      for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
      const float mean = sum * (1.f / 128.f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      float var = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
#pragma unroll
      for (int off = 16; off; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
      const float rawVar = var * (1.f / 128.f);
      const float rstd = rsqrtf(rawVar + 1e-5f);
      badLn |= !isfinite(mean) | !isfinite(rawVar) | !isfinite(rstd);
      const float y0 = f0 * rstd * s4.x + o4.x;
      const float y1 = f1 * rstd * s4.y + o4.y;
      const float y2 = f2 * rstd * s4.z + o4.z;
      const float y3 = f3 * rstd * s4.w + o4.w;
      float m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      const uint32_t code = ue8m0Of(m);
      const float inv = ue8m0Inv(code);
      Xs8[r * 32 + (lane ^ ((r & 7) << 2))] = e4x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
      const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
      if (lane == 0) sY[r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
    badOut |= badLn;
    __syncwarp();

    uint32_t xa[4][4];
    const uint32_t sA = sY[my_row0 + g + ((lane & 1) << 3)];
    const int xRow = my_row0 + ld_r, xHalf = ld_k * 16;
    const uint32_t xBase = sbRaw + (uint32_t)(slot * SLOT_X);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      ldmatrix_x4a(xa[kb], xBase + (uint32_t)sw128(xRow, kb * 32 + xHalf));
    }
    cSync384();

    auto issueQg = [&](int slab, int st) {
      const uint32_t d = sbRaw + (uint32_t)(QSG_BYTES + st * STG_QG_STRIDE);
      const uint8_t* src = qgImg + (size_t)slab * STG_QG;
      for (int p = tid; p < STG_QG / 16; p += NCOMP) cp_async_cg_16(d + 16u * (uint32_t)p, src + 16 * p);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    issueQg(0, 0);

    constexpr float Q_SCALE_L2E = 0.25503486600153495f;
    auto pack_u8x4 = [](float a, float b, float c, float d) -> uint32_t {
      return ((uint32_t)__float2uint_rn(a * 255.0f)) |
             ((uint32_t)__float2uint_rn(b * 255.0f) << 8) |
             ((uint32_t)__float2uint_rn(c * 255.0f) << 16) |
             ((uint32_t)__float2uint_rn(d * 255.0f) << 24);
    };
    const int wN0 = wb_r + (ld_k << 3), wK0 = wb_k * 16;

#pragma unroll 1
    for (int slab = 0; slab < 8; ++slab) {
      const int st = slab & 1;
      if (slab < 7) issueQg(slab + 1, st ^ 1);
      if (slab < 7) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      else          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      cSync384();

      const uint32_t Wcur = sbRaw + (uint32_t)(QSG_BYTES + st * STG_QG_STRIDE);
      const uint32_t* sWc = reinterpret_cast<const uint32_t*>(smem_raw + QSG_BYTES + st * STG_QG_STRIDE + 32 * 128) + g * 4;
      float acc[4][4] = {};
#pragma unroll
      for (int nt2 = 0; nt2 < 2; ++nt2) {
        const uint32_t sb0 = sWc[nt2 * 2 + 0], sb1 = sWc[nt2 * 2 + 1];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t fb[4];
          ldmatrix_x4a(fb, Wcur + (uint32_t)sw128(nt2 * 16 + wN0, kb * 32 + wK0));
          if (kb == 0) { mx8<0>(acc[nt2 * 2], xa[0], fb[0], fb[1], sA, sb0); mx8<0>(acc[nt2 * 2 + 1], xa[0], fb[2], fb[3], sA, sb1); }
          if (kb == 1) { mx8<1>(acc[nt2 * 2], xa[1], fb[0], fb[1], sA, sb0); mx8<1>(acc[nt2 * 2 + 1], xa[1], fb[2], fb[3], sA, sb1); }
          if (kb == 2) { mx8<2>(acc[nt2 * 2], xa[2], fb[0], fb[1], sA, sb0); mx8<2>(acc[nt2 * 2 + 1], xa[2], fb[2], fb[3], sA, sb1); }
          if (kb == 3) { mx8<3>(acc[nt2 * 2], xa[3], fb[0], fb[1], sA, sb0); mx8<3>(acc[nt2 * 2 + 1], xa[3], fb[2], fb[3], sA, sb1); }
        }
      }

      const int h = slab & 3;
      if (slab < 4) {
        uint8_t* q_dst = reinterpret_cast<uint8_t*>(smem_raw + h * HEAD_BYTES + slot * 2048);
        *reinterpret_cast<uint32_t*>(q_dst + (my_row0 + g)     * 32 +      t * 4) =
            (uint32_t)pack_e4m3x2(acc[0][0] * Q_SCALE_L2E, acc[0][1] * Q_SCALE_L2E) |
            ((uint32_t)pack_e4m3x2(acc[1][0] * Q_SCALE_L2E, acc[1][1] * Q_SCALE_L2E) << 16);
        *reinterpret_cast<uint32_t*>(q_dst + (my_row0 + g)     * 32 + 16 + t * 4) =
            (uint32_t)pack_e4m3x2(acc[2][0] * Q_SCALE_L2E, acc[2][1] * Q_SCALE_L2E) |
            ((uint32_t)pack_e4m3x2(acc[3][0] * Q_SCALE_L2E, acc[3][1] * Q_SCALE_L2E) << 16);
        *reinterpret_cast<uint32_t*>(q_dst + (my_row0 + g + 8) * 32 +      t * 4) =
            (uint32_t)pack_e4m3x2(acc[0][2] * Q_SCALE_L2E, acc[0][3] * Q_SCALE_L2E) |
            ((uint32_t)pack_e4m3x2(acc[1][2] * Q_SCALE_L2E, acc[1][3] * Q_SCALE_L2E) << 16);
        *reinterpret_cast<uint32_t*>(q_dst + (my_row0 + g + 8) * 32 + 16 + t * 4) =
            (uint32_t)pack_e4m3x2(acc[2][2] * Q_SCALE_L2E, acc[2][3] * Q_SCALE_L2E) |
            ((uint32_t)pack_e4m3x2(acc[3][2] * Q_SCALE_L2E, acc[3][3] * Q_SCALE_L2E) << 16);
      } else {
        uint8_t* sg_dst = reinterpret_cast<uint8_t*>(smem_raw + h * HEAD_BYTES + Q_HALF + slot * 2048);
        const int gc = h * 32;
        const float gb0 = gb ? gb[gc +      t * 2] : 0.f, gb1 = gb ? gb[gc +      t * 2 + 1] : 0.f;
        const float gb2 = gb ? gb[gc +  8 + t * 2] : 0.f, gb3 = gb ? gb[gc +  8 + t * 2 + 1] : 0.f;
        const float gb4 = gb ? gb[gc + 16 + t * 2] : 0.f, gb5 = gb ? gb[gc + 16 + t * 2 + 1] : 0.f;
        const float gb6 = gb ? gb[gc + 24 + t * 2] : 0.f, gb7 = gb ? gb[gc + 24 + t * 2 + 1] : 0.f;
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g)     * 32 +      t * 4) =
            pack_u8x4(sigm_fast(acc[0][0] + gb0), sigm_fast(acc[0][1] + gb1),
                      sigm_fast(acc[1][0] + gb2), sigm_fast(acc[1][1] + gb3));
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g)     * 32 + 16 + t * 4) =
            pack_u8x4(sigm_fast(acc[2][0] + gb4), sigm_fast(acc[2][1] + gb5),
                      sigm_fast(acc[3][0] + gb6), sigm_fast(acc[3][1] + gb7));
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g + 8) * 32 +      t * 4) =
            pack_u8x4(sigm_fast(acc[0][2] + gb0), sigm_fast(acc[0][3] + gb1),
                      sigm_fast(acc[1][2] + gb2), sigm_fast(acc[1][3] + gb3));
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g + 8) * 32 + 16 + t * 4) =
            pack_u8x4(sigm_fast(acc[2][2] + gb4), sigm_fast(acc[2][3] + gb5),
                      sigm_fast(acc[3][2] + gb6), sigm_fast(acc[3][3] + gb7));
      }
      cSync384();
    }
  }
  barArrive(q_done);

  // ==================== Phase 2+3: TMA warp-specialized Attention (zero-PRMT SWIZZLE_64B V) ====================
  const int b_row = my_row0 + (qm & 1) * 8 + wb_r;
  const int b_c   = qm >> 1;
  uint32_t pp0 = 0, pp1 = 0;
  int cur_st = 0;

  for (int h = 0; h < H; ++h) {
    const uint8_t* q_src = reinterpret_cast<const uint8_t*>(smem_raw + h * HEAD_BYTES + slot * 2048);
    uint32_t qa0 = *reinterpret_cast<const uint32_t*>(q_src + (my_row0 + g)     * 32 +      t * 4);
    uint32_t qa1 = *reinterpret_cast<const uint32_t*>(q_src + (my_row0 + g + 8) * 32 +      t * 4);
    uint32_t qa2 = *reinterpret_cast<const uint32_t*>(q_src + (my_row0 + g)     * 32 + 16 + t * 4);
    uint32_t qa3 = *reinterpret_cast<const uint32_t*>(q_src + (my_row0 + g + 8) * 32 + 16 + t * 4);

    float o_acc[4][4];
    // The lowest finite half keeps an all-masked first tile at zero mass.
    float m_lo = -65504.f, m_hi = -65504.f;
    float l_lo = 0.0f, l_hi = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;
    }

    auto runTile = [&](int kb, auto lastTag) {
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (cur_st == 0) { barWait(&produced[0], pp0); pp0 ^= 1; }
      else             { barWait(&produced[1], pp1); pp1 ^= 1; }

      const char* st_ptr = smem_raw + QSG_BYTES + cur_st * STAGE_BYTES;
      const half* B_s  = reinterpret_cast<const half*>(st_ptr + 0);
      const uint8_t* K_my = reinterpret_cast<const uint8_t*>(st_ptr + 8192 + slot * 2048);
      const uint8_t* V_my = reinterpret_cast<const uint8_t*>(st_ptr + 8192 + Q_HALF + slot * 2048);

      const int k0 = kb * BK;
      const int liveK = n - k0;

      uint32_t sh[8][2];
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        if (IS_LAST && j * 8 >= liveK) {
          sh[j][0] = sh[j][1] = sh[j + 1][0] = sh[j + 1][1] = 0xFC00FC00u;
          continue;
        }
        uint32_t kb0, kb1, kb2, kb3;
        const int key = j * 8 + (qm >> 1) * 8 + wb_r;
        const int c16 = (qm & 1) ^ ((key >> 2) & 1);
        ldmatrix_x4(sh[j][0], sh[j][1], sh[j + 1][0], sh[j + 1][1], B_s + swz128B(b_row, j + b_c));
        ldmatrix_x4(kb0, kb1, kb2, kb3, K_my + key * 32 + c16 * 16);
        mma_e4m3h_k32(sh[j][0], sh[j][1], qa0, qa1, qa2, qa3, kb0, kb1);
        if (!(IS_LAST && (j + 1) * 8 >= liveK)) {
          mma_e4m3h_k32(sh[j + 1][0], sh[j + 1][1], qa0, qa1, qa2, qa3, kb2, kb3);
        }
      }

      if constexpr (IS_LAST) { if (liveK < BK) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = j * 8 + t * 2;
          if (col >= liveK) {
            sh[j][0] = 0xFC00FC00u;
            sh[j][1] = 0xFC00FC00u;
          } else if (col + 1 >= liveK) {
            sh[j][0] = (sh[j][0] & 0xFFFFu) | 0xFC000000u;
            sh[j][1] = (sh[j][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      } }

      {
        __half2 mx0 = u2h2(sh[0][0]), mx1 = u2h2(sh[0][1]);
#pragma unroll
        for (int j = 1; j < 8; ++j) {
          mx0 = __hmax2(mx0, u2h2(sh[j][0]));
          mx1 = __hmax2(mx1, u2h2(sh[j][1]));
        }
        float t0 = fmaxf(__low2float(mx0), __high2float(mx0));
        float t1 = fmaxf(__low2float(mx1), __high2float(mx1));

        __half2 hn0, hn1;
        const bool full = (kb == 0) || __any_sync(0xffffffffu, (t0 > m_lo + 0.5f) || (t1 > m_hi + 0.5f));
        if (!full) {
          hn0 = __float2half2_rn(m_lo - 8.0f);
          hn1 = __float2half2_rn(m_hi - 8.0f);
        } else {
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1));
          const float n0 = __half2float(__float2half(fmaxf(m_lo, t0)));
          const float n1 = __half2float(__float2half(fmaxf(m_hi, t1)));
          if (kb > 0) {
            const float c0 = exp2f(m_lo - n0), c1 = exp2f(m_hi - n1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              o_acc[j][0] *= c0; o_acc[j][1] *= c0;
              o_acc[j][2] *= c1; o_acc[j][3] *= c1;
            }
            l_lo *= c0; l_hi *= c1;
          }
          m_lo = n0; m_hi = n1;
          hn0 = __float2half2_rn(n0 - 8.0f);
          hn1 = __float2half2_rn(n1 - 8.0f);
        }

#pragma unroll
        for (int tk = 0; tk < 2; ++tk) {
          if (IS_LAST && tk * 32 >= liveK) continue;
          auto e = [&](int nt, int hr) -> uint32_t {
            if (IS_LAST && nt * 8 >= liveK) return 0u;
            return pack_e4m3x2_h2(ex2_h2(h2u(__hsub2(u2h2(sh[nt][hr]), hr ? hn1 : hn0))));
          };
          const uint32_t pa0 = e(4 * tk + 0, 0) | (e(4 * tk + 1, 0) << 16);
          const uint32_t pa1 = e(4 * tk + 0, 1) | (e(4 * tk + 1, 1) << 16);
          const uint32_t pa2 = e(4 * tk + 2, 0) | (e(4 * tk + 3, 0) << 16);
          const uint32_t pa3 = e(4 * tk + 2, 1) | (e(4 * tk + 3, 1) << 16);
          mma_lsum_e4m3_k32(l_lo, l_hi, pa0, pa1, pa2, pa3);
#pragma unroll
          for (int et = 0; et < 4; et += 2) {
            const int dim = et * 8 + (qm >> 1) * 8 + wb_r;
            const int ch  = tk * 2 + (qm & 1);
            uint32_t vb[4];
            ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], V_my + dim * 64 + ((ch ^ ((dim >> 1) & 3)) << 4));
            mma_e4m3f_k32(o_acc[et][0],     o_acc[et][1],     o_acc[et][2],     o_acc[et][3],     pa0, pa1, pa2, pa3, vb[0], vb[1]);
            mma_e4m3f_k32(o_acc[et + 1][0], o_acc[et + 1][1], o_acc[et + 1][2], o_acc[et + 1][3], pa0, pa1, pa2, pa3, vb[2], vb[3]);
          }
        }
      }

      barArrive(&consumed[cur_st]);
      cur_st ^= 1;
    };

    for (int kb = 0; kb < nk - 1; ++kb) runTile(kb, std::false_type{});
    runTile(nk - 1, std::true_type{});

    const uint8_t* sg_src = reinterpret_cast<const uint8_t*>(smem_raw + h * HEAD_BYTES + Q_HALF + slot * 2048);
    const uint32_t g_lo0 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g)     * 32 +      t * 4);
    const uint32_t g_lo1 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g)     * 32 + 16 + t * 4);
    const uint32_t g_hi0 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g + 8) * 32 +      t * 4);
    const uint32_t g_hi1 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g + 8) * 32 + 16 + t * 4);
    __syncwarp();

    if (b_my < n) {
      const int row = q0 + my_row0 + g;
      badOut |= (row < n && (!(l_lo > 0.f) || !isfinite(l_lo))) ||
                (row + 8 < n && (!(l_hi > 0.f) || !isfinite(l_hi)));
    }
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / (l_lo * 255.0f)) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / (l_hi * 255.0f)) : 0.0f;

    const uint32_t gl[2] = { g_lo0, g_lo1 }, gh[2] = { g_hi0, g_hi1 };
    float vlo[8], vhi[8];
    float aml = 0.f, amh = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t wl = gl[j >> 1] >> ((j & 1) * 16);
      const uint32_t wh = gh[j >> 1] >> ((j & 1) * 16);
      const float s0l = (float)(wl & 255u) * inv_l_lo, s1l = (float)((wl >> 8) & 255u) * inv_l_lo;
      const float s0h = (float)(wh & 255u) * inv_l_hi, s1h = (float)((wh >> 8) & 255u) * inv_l_hi;
      vlo[2 * j]     = o_acc[j][0] * s0l;
      vlo[2 * j + 1] = o_acc[j][1] * s1l;
      vhi[2 * j]     = o_acc[j][2] * s0h;
      vhi[2 * j + 1] = o_acc[j][3] * s1h;
      aml = fmaxf(aml, fmaxf(fabsf(vlo[2 * j]), fabsf(vlo[2 * j + 1])));
      amh = fmaxf(amh, fmaxf(fabsf(vhi[2 * j]), fabsf(vhi[2 * j + 1])));
    }
    aml = fmaxf(aml, __shfl_xor_sync(0xffffffffu, aml, 2));
    aml = fmaxf(aml, __shfl_xor_sync(0xffffffffu, aml, 1));
    amh = fmaxf(amh, __shfl_xor_sync(0xffffffffu, amh, 2));
    amh = fmaxf(amh, __shfl_xor_sync(0xffffffffu, amh, 1));
    const uint32_t scl = ue8m0Of(aml), sch = ue8m0Of(amh);
    const float il = ue8m0Inv(scl), ih = ue8m0Inv(sch);
    uint8_t* O8 = reinterpret_cast<uint8_t*>(smem_raw + h * HEAD_BYTES + slot * 2048);
    const int rlo = my_row0 + g, rhi = my_row0 + g + 8;
    const int swl = (rlo >> 2) & 1, swh = (rhi >> 2) & 1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c16l = (j >> 1) ^ swl, c16h = (j >> 1) ^ swh;
      const int off = (j & 1) * 8 + t * 2;
      *reinterpret_cast<uint16_t*>(O8 + rlo * 32 + c16l * 16 + off) = pack_e4m3x2(vlo[2 * j] * il, vlo[2 * j + 1] * il);
      *reinterpret_cast<uint16_t*>(O8 + rhi * 32 + c16h * 16 + off) = pack_e4m3x2(vhi[2 * j] * ih, vhi[2 * j + 1] * ih);
    }
    // Warp-private Osc slice inside this warp's already-consumed sg_src [w_in*512 .. w_in*512+511] (zero cross-warp race!)
    uint8_t* Osc = reinterpret_cast<uint8_t*>(smem_raw + h * HEAD_BYTES + Q_HALF + slot * 2048 + w_in * 512);
    if (t == 0) { Osc[g] = (uint8_t)scl; Osc[g + 8] = (uint8_t)sch; }
  }

  // ==================== Phase 4 (MXFP8): Wo -> exact FP32 residual add into pair_out ====================
  cSync384();
  uint32_t sfaO = 0u;
  {
    const int r_sc_in = g + ((lane & 1) << 3);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      sfaO |= (uint32_t)(*reinterpret_cast<const uint8_t*>(
                  smem_raw + h * HEAD_BYTES + Q_HALF + slot * 2048 + w_in * 512 + r_sc_in)) << (8 * h);
    }
  }
  uint32_t faO[4][4];
  {
    const int r_ld4 = my_row0 + ld_r;
    const int c16_ld4 = ld_k ^ ((r_ld4 >> 2) & 1);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const uint8_t* O8_h = reinterpret_cast<const uint8_t*>(smem_raw + h * HEAD_BYTES + slot * 2048);
      ldmatrix_x4(faO[h][0], faO[h][1], faO[h][2], faO[h][3], O8_h + r_ld4 * 32 + c16_ld4 * 16);
    }
  }
  constexpr int WO_BATCH_BYTES = 4 * STG_WO;                          // 16,896 B

  for (int p = tid; p < WO_BATCH_BYTES / 16; p += NCOMP) {
    cp_async_cg_16(sbRaw + (uint32_t)QSG_BYTES + 16u * (uint32_t)p, woImg + 16 * p);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  cSync384();

  // Reuse dead [0..24,576) region for exact FP32 output staging (3 slots * 64 rows * 32 floats = 24,576 B)
  float* out_stg = reinterpret_cast<float*>(smem_raw + slot * (64 * 32 * 4));
  const int r_sub = lane >> 1, c8_sub = lane & 1;
  const int wN0_4 = wb_r + (ld_k << 3), wK0_4 = wb_k * 16;

#pragma unroll
  for (int slab = 0; slab < 4; ++slab) {
    const uint32_t Wcur = sbRaw + (uint32_t)(QSG_BYTES + slab * STG_WO);
    const uint32_t* sWc = reinterpret_cast<const uint32_t*>(smem_raw + QSG_BYTES + slab * STG_WO + 32 * 128) + g * 4;
    const uint32_t sb0 = sWc[0], sb1 = sWc[1], sb2 = sWc[2], sb3 = sWc[3];
    float fo[4][4] = {};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t fb0[4], fb1[4];
      ldmatrix_x4a(fb0, Wcur + (uint32_t)sw128(     wN0_4, kb * 32 + wK0_4));
      ldmatrix_x4a(fb1, Wcur + (uint32_t)sw128(16 + wN0_4, kb * 32 + wK0_4));
      if (kb == 0) { mx8<0>(fo[0], faO[0], fb0[0], fb0[1], sfaO, sb0); mx8<0>(fo[1], faO[0], fb0[2], fb0[3], sfaO, sb1); mx8<0>(fo[2], faO[0], fb1[0], fb1[1], sfaO, sb2); mx8<0>(fo[3], faO[0], fb1[2], fb1[3], sfaO, sb3); }
      if (kb == 1) { mx8<1>(fo[0], faO[1], fb0[0], fb0[1], sfaO, sb0); mx8<1>(fo[1], faO[1], fb0[2], fb0[3], sfaO, sb1); mx8<1>(fo[2], faO[1], fb1[0], fb1[1], sfaO, sb2); mx8<1>(fo[3], faO[1], fb1[2], fb1[3], sfaO, sb3); }
      if (kb == 2) { mx8<2>(fo[0], faO[2], fb0[0], fb0[1], sfaO, sb0); mx8<2>(fo[1], faO[2], fb0[2], fb0[3], sfaO, sb1); mx8<2>(fo[2], faO[2], fb1[0], fb1[1], sfaO, sb2); mx8<2>(fo[3], faO[2], fb1[2], fb1[3], sfaO, sb3); }
      if (kb == 3) { mx8<3>(fo[0], faO[3], fb0[0], fb0[1], sfaO, sb0); mx8<3>(fo[1], faO[3], fb0[2], fb0[3], sfaO, sb1); mx8<3>(fo[2], faO[3], fb1[0], fb1[1], sfaO, sb2); mx8<3>(fo[3], faO[3], fb1[2], fb1[3], sfaO, sb3); }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = slab * 32 + j * 8 + t * 2;
      const float ob0 = ob ? ob[col]     : 0.0f;
      const float ob1 = ob ? ob[col + 1] : 0.0f;
      const float v0 = fo[j][0] + ob0, v1 = fo[j][1] + ob1;
      const float v2 = fo[j][2] + ob0, v3 = fo[j][3] + ob1;
      *reinterpret_cast<float2*>(out_stg + (my_row0 + g)     * 32 + j * 8 + t * 2) = make_float2(v0, v1);
      *reinterpret_cast<float2*>(out_stg + (my_row0 + g + 8) * 32 + j * 8 + t * 2) = make_float2(v2, v3);
    }
    __syncwarp();
    if (b_my < n) {
      const int r = my_row0 + r_sub, qr = q0 + r;
      if (qr < n) {
        const size_t idx = outTr ? ((size_t)qr * (size_t)n + (size_t)b_my) : ((size_t)b_my * (size_t)n + (size_t)qr);
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int colOff = h16 * 16 + c8_sub * 8;
          const float4 o0 = *reinterpret_cast<const float4*>(out_stg + r * 32 + colOff);
          const float4 o1 = *reinterpret_cast<const float4*>(out_stg + r * 32 + colOff + 4);
          bf16* dst = pair_out + idx * 128 + slab * 32 + colOff;
          const uint4 dv = *reinterpret_cast<const uint4*>(dst);
          const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
          const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
          const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
          const float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));
          const float s0 = d0.x + o0.x, s1 = d0.y + o0.y, s2 = d1.x + o0.z, s3 = d1.y + o0.w;
          const float s4 = d2.x + o1.x, s5 = d2.y + o1.y, s6 = d3.x + o1.z, s7 = d3.y + o1.w;
          badOut |= !isfinite(s0) | !isfinite(s1) | !isfinite(s2) | !isfinite(s3) |
                    !isfinite(s4) | !isfinite(s5) | !isfinite(s6) | !isfinite(s7);
          const __nv_bfloat162 p0 = __floats2bfloat162_rn(s0, s1);
          const __nv_bfloat162 p1 = __floats2bfloat162_rn(s2, s3);
          const __nv_bfloat162 p2 = __floats2bfloat162_rn(s4, s5);
          const __nv_bfloat162 p3 = __floats2bfloat162_rn(s6, s7);
          uint4 res;
          memcpy(&res.x, &p0, 4); memcpy(&res.y, &p1, 4); memcpy(&res.z, &p2, 4); memcpy(&res.w, &p3, 4);
          *reinterpret_cast<uint4*>(dst) = res;
        }
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xffffffffu, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair_in; (void)pair_out; (void)ln_s; (void)ln_o; (void)qgImg; (void)gb; (void)woImg; (void)ob;
  (void)tma; (void)n; (void)tr; (void)outTr; (void)ovf;
#endif
}

// ============================================================================
// Pass 2B (n >= LF_TA128_BQ128_MIN): BQ=128, RR=2, 512t (16 warps = 128 regs/thread max!), 2-stage TMA, FP32-PV.
// Halves K/V TMA traffic vs BQ=64, keeps Q[4][4] directly in registers (0 SMEM Q traffic),
// dedicated Osc region (zero cross-warp aliasing, 100% deterministic), 84,096 B SMEM, STACK=0.
static __global__ void __launch_bounds__(512, 1) fusedTriAttn128Tma128K(
    const bf16* pair_in, bf16* pair_out,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const uint8_t* __restrict__ qgImg, const float* __restrict__ gb,
    const uint8_t* __restrict__ woImg, const float* __restrict__ ob,
    const __grid_constant__ TmaParams tma,
    int n, bool tr, bool outTr, unsigned* __restrict__ ovf) {
#if TA128_MX8_DEV
  constexpr int BQ = 128, BK = 64, RR = 2;
  constexpr int NCOMP = 512;
  constexpr int NST = 2;
  constexpr int SLOT_SG = BQ * D;                            //  4,096 B (128x32)
  constexpr int HEAD_SG = RR * SLOT_SG;                      //  8,192 B
  constexpr int SG_BYTES = H * HEAD_SG;                      // 32,768 B ([0..32768))
  constexpr int OSC_OFF = SG_BYTES;                          // 32,768 B ([32768..33792), 1,024 B)
  constexpr int STAGE0_OFF = 34816;                          // 34 * 1024 (1024B aligned for SWIZZLE_128B)
  constexpr int STAGE_BYTES = 16384 + 2 * RR * 2048;         // 24,576 B (2*B + 2*K + 2*V; 24 * 1024)
  constexpr int BAR_OFF = STAGE0_OFF + NST * STAGE_BYTES;    // 83,968 B
  constexpr int STG_QG = 32 * 128 + 128;                     //  4,224 B
  constexpr int STG_QG_STRIDE = (STG_QG + 127) & ~127;       //  4,224 B
  constexpr int STG_WO = 32 * 128 + 128;                     //  4,224 B
  static_assert(BAR_OFF + 128 == SMEM_ATTN128, "smem layout");

  extern __shared__ __align__(1024) char smem_raw[];
  uint64_t* bars     = reinterpret_cast<uint64_t*>(smem_raw + BAR_OFF);
  uint64_t* produced = bars + 0;
  uint64_t* consumed = bars + NST;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

  constexpr int GRP = 24;
  const int nbg = (n + RR - 1) / RR;
  const int g_id = (int)blockIdx.y;
  const int bg0 = g_id * GRP;
  const int grp_sz = min(GRP, nbg - bg0);
  const int q_blk = (int)blockIdx.x / grp_sz;
  const int bg = bg0 + ((int)blockIdx.x % grp_sz);
  const int q0 = q_blk * BQ;
  const int b0 = bg * RR;
  if (q0 >= n || b0 >= n) return;
  const int b1 = (b0 + 1 < n) ? (b0 + 1) : b0;
  const int nk = (n + BK - 1) / BK;

  if (tid == 0) {
    barInit(&produced[0], 1);
    barInit(&produced[1], 1);
    barInit(&consumed[0], NCOMP);
    barInit(&consumed[1], NCOMP);
  }
  __syncthreads();

  const int slot = warp >> 3;           // 0..1
  const int w_in = warp & 7;            // 0..7
  const int my_row0 = w_in * 16;        // 0..112
  const int b_my = b0 + slot;

  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int qm   = lane >> 3;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t sbRaw = su(smem_raw);
  bool badOut = false;

  // ==================== Phase 1 (MXFP8): LN -> xa[4][4] -> Q in registers qa0..3 + Gate in SMEM ====================
  uint32_t qa0_0 = 0, qa0_1 = 0, qa0_2 = 0, qa0_3 = 0;
  uint32_t qa1_0 = 0, qa1_1 = 0, qa1_2 = 0, qa1_3 = 0;
  uint32_t qa2_0 = 0, qa2_1 = 0, qa2_2 = 0, qa2_3 = 0;
  uint32_t qa3_0 = 0, qa3_1 = 0, qa3_2 = 0, qa3_3 = 0;
  {
    constexpr int SLOT_X = BQ * 128;    // 16,384 B (2 slots = 32,768 B = [0..32768))
    constexpr int SY_OFF = RR * SLOT_X; // 32,768 B (2*128*4 = 1,024 B = [32768..33792))
    uint32_t* Xs8 = reinterpret_cast<uint32_t*>(smem_raw + slot * SLOT_X);
    uint32_t* sY  = reinterpret_cast<uint32_t*>(smem_raw + SY_OFF + slot * BQ * 4);
    const float4 s4 = *reinterpret_cast<const float4*>(ln_s + lane * 4);
    const float4 o4 = *reinterpret_cast<const float4*>(ln_o + lane * 4);
    bool badLn = false;
    for (int i = 0; i < 16; ++i) {
      const int r = my_row0 + i, qr = q0 + r;
      float f0 = 0.f, f1 = 0.f, f2 = 0.f, f3 = 0.f;
      if (qr < n && b_my < n) {
        const size_t idx = tr ? ((size_t)qr * (size_t)n + (size_t)b_my) : ((size_t)b_my * (size_t)n + (size_t)qr);
        const uint2 w = *reinterpret_cast<const uint2*>(pair_in + idx * 128 + lane * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
      }
      float sum = (f0 + f1) + (f2 + f3);
#pragma unroll
      for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
      const float mean = sum * (1.f / 128.f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      float var = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
#pragma unroll
      for (int off = 16; off; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
      const float rawVar = var * (1.f / 128.f);
      const float rstd = rsqrtf(rawVar + 1e-5f);
      badLn |= !isfinite(mean) | !isfinite(rawVar) | !isfinite(rstd);
      const float y0 = f0 * rstd * s4.x + o4.x;
      const float y1 = f1 * rstd * s4.y + o4.y;
      const float y2 = f2 * rstd * s4.z + o4.z;
      const float y3 = f3 * rstd * s4.w + o4.w;
      float m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      const uint32_t code = ue8m0Of(m);
      const float inv = ue8m0Inv(code);
      Xs8[r * 32 + (lane ^ ((r & 7) << 2))] = e4x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
      const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
      if (lane == 0) sY[r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
    badOut |= badLn;
    __syncwarp();

    uint32_t xa[4][4];
    const uint32_t sA = sY[my_row0 + g + ((lane & 1) << 3)];
    const int xRow = my_row0 + ld_r, xHalf = ld_k * 16;
    const uint32_t xBase = sbRaw + (uint32_t)(slot * SLOT_X);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      ldmatrix_x4a(xa[kb], xBase + (uint32_t)sw128(xRow, kb * 32 + xHalf));
    }
    __syncthreads();

    auto issueQg = [&](int slab, int st) {
      const uint32_t d = sbRaw + (uint32_t)(STAGE0_OFF + st * STG_QG_STRIDE);
      const uint8_t* src = qgImg + (size_t)slab * STG_QG;
      for (int p = tid; p < STG_QG / 16; p += NCOMP) cp_async_cg_16(d + 16u * (uint32_t)p, src + 16 * p);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    issueQg(0, 0);

    constexpr float Q_SCALE_L2E = 0.25503486600153495f;
    auto pack_u8x4 = [](float a, float b, float c, float d) -> uint32_t {
      return ((uint32_t)__float2uint_rn(a * 255.0f)) |
             ((uint32_t)__float2uint_rn(b * 255.0f) << 8) |
             ((uint32_t)__float2uint_rn(c * 255.0f) << 16) |
             ((uint32_t)__float2uint_rn(d * 255.0f) << 24);
    };
    const int wN0 = wb_r + (ld_k << 3), wK0 = wb_k * 16;

#pragma unroll 1
    for (int slab = 0; slab < 8; ++slab) {
      const int st = slab & 1;
      if (slab < 7) issueQg(slab + 1, st ^ 1);
      if (slab < 7) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      else          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();

      const uint32_t Wcur = sbRaw + (uint32_t)(STAGE0_OFF + st * STG_QG_STRIDE);
      const uint32_t* sWc = reinterpret_cast<const uint32_t*>(smem_raw + STAGE0_OFF + st * STG_QG_STRIDE + 32 * 128) + g * 4;
      float acc[4][4] = {};
#pragma unroll
      for (int nt2 = 0; nt2 < 2; ++nt2) {
        const uint32_t sb0 = sWc[nt2 * 2 + 0], sb1 = sWc[nt2 * 2 + 1];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t fb[4];
          ldmatrix_x4a(fb, Wcur + (uint32_t)sw128(nt2 * 16 + wN0, kb * 32 + wK0));
          if (kb == 0) { mx8<0>(acc[nt2 * 2], xa[0], fb[0], fb[1], sA, sb0); mx8<0>(acc[nt2 * 2 + 1], xa[0], fb[2], fb[3], sA, sb1); }
          if (kb == 1) { mx8<1>(acc[nt2 * 2], xa[1], fb[0], fb[1], sA, sb0); mx8<1>(acc[nt2 * 2 + 1], xa[1], fb[2], fb[3], sA, sb1); }
          if (kb == 2) { mx8<2>(acc[nt2 * 2], xa[2], fb[0], fb[1], sA, sb0); mx8<2>(acc[nt2 * 2 + 1], xa[2], fb[2], fb[3], sA, sb1); }
          if (kb == 3) { mx8<3>(acc[nt2 * 2], xa[3], fb[0], fb[1], sA, sb0); mx8<3>(acc[nt2 * 2 + 1], xa[3], fb[2], fb[3], sA, sb1); }
        }
      }

      const int h = slab & 3;
      if (slab < 4) {
        const uint32_t q0v = (uint32_t)pack_e4m3x2(acc[0][0] * Q_SCALE_L2E, acc[0][1] * Q_SCALE_L2E) |
                             ((uint32_t)pack_e4m3x2(acc[1][0] * Q_SCALE_L2E, acc[1][1] * Q_SCALE_L2E) << 16);
        const uint32_t q1v = (uint32_t)pack_e4m3x2(acc[0][2] * Q_SCALE_L2E, acc[0][3] * Q_SCALE_L2E) |
                             ((uint32_t)pack_e4m3x2(acc[1][2] * Q_SCALE_L2E, acc[1][3] * Q_SCALE_L2E) << 16);
        const uint32_t q2v = (uint32_t)pack_e4m3x2(acc[2][0] * Q_SCALE_L2E, acc[2][1] * Q_SCALE_L2E) |
                             ((uint32_t)pack_e4m3x2(acc[3][0] * Q_SCALE_L2E, acc[3][1] * Q_SCALE_L2E) << 16);
        const uint32_t q3v = (uint32_t)pack_e4m3x2(acc[2][2] * Q_SCALE_L2E, acc[2][3] * Q_SCALE_L2E) |
                             ((uint32_t)pack_e4m3x2(acc[3][2] * Q_SCALE_L2E, acc[3][3] * Q_SCALE_L2E) << 16);
        if (h == 0) { qa0_0 = q0v; qa0_1 = q1v; qa0_2 = q2v; qa0_3 = q3v; }
        if (h == 1) { qa1_0 = q0v; qa1_1 = q1v; qa1_2 = q2v; qa1_3 = q3v; }
        if (h == 2) { qa2_0 = q0v; qa2_1 = q1v; qa2_2 = q2v; qa2_3 = q3v; }
        if (h == 3) { qa3_0 = q0v; qa3_1 = q1v; qa3_2 = q2v; qa3_3 = q3v; }
      } else {
        uint8_t* sg_dst = reinterpret_cast<uint8_t*>(smem_raw + h * HEAD_SG + slot * SLOT_SG);
        const int gc = h * 32;
        const float gb0 = gb ? gb[gc +      t * 2] : 0.f, gb1 = gb ? gb[gc +      t * 2 + 1] : 0.f;
        const float gb2 = gb ? gb[gc +  8 + t * 2] : 0.f, gb3 = gb ? gb[gc +  8 + t * 2 + 1] : 0.f;
        const float gb4 = gb ? gb[gc + 16 + t * 2] : 0.f, gb5 = gb ? gb[gc + 16 + t * 2 + 1] : 0.f;
        const float gb6 = gb ? gb[gc + 24 + t * 2] : 0.f, gb7 = gb ? gb[gc + 24 + t * 2 + 1] : 0.f;
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g)     * 32 +      t * 4) =
            pack_u8x4(sigm_fast(acc[0][0] + gb0), sigm_fast(acc[0][1] + gb1),
                      sigm_fast(acc[1][0] + gb2), sigm_fast(acc[1][1] + gb3));
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g)     * 32 + 16 + t * 4) =
            pack_u8x4(sigm_fast(acc[2][0] + gb4), sigm_fast(acc[2][1] + gb5),
                      sigm_fast(acc[3][0] + gb6), sigm_fast(acc[3][1] + gb7));
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g + 8) * 32 +      t * 4) =
            pack_u8x4(sigm_fast(acc[0][2] + gb0), sigm_fast(acc[0][3] + gb1),
                      sigm_fast(acc[1][2] + gb2), sigm_fast(acc[1][3] + gb3));
        *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g + 8) * 32 + 16 + t * 4) =
            pack_u8x4(sigm_fast(acc[2][2] + gb4), sigm_fast(acc[2][3] + gb5),
                      sigm_fast(acc[3][2] + gb6), sigm_fast(acc[3][3] + gb7));
      }
      __syncthreads();
    }
  }

  // ==================== Phase 2+3: 2-stage Double-Buffered TMA Attention (BQ=128, RR=2, 512t, FP32-PV) ====================
  auto issueTma = [&](int hh, int kkb, int st) {
    if (tid == 0) {
      fence_async_smem();
      char* st_ptr = smem_raw + STAGE0_OFF + st * STAGE_BYTES;
      const int k0 = kkb * BK;
      const int bh0 = b0 * H + hh, bh1 = b1 * H + hh;
      barExpect(&produced[st], STAGE_BYTES);
      tma3(st_ptr + 0,                 &tma.mb, &produced[st], k0, q0,      hh);
      tma3(st_ptr + 8192,              &tma.mb, &produced[st], k0, q0 + 64, hh);
      tma3(st_ptr + 16384 + 0 * 2048,  &tma.mk, &produced[st], 0,  k0, bh0);
      tma3(st_ptr + 16384 + 1 * 2048,  &tma.mk, &produced[st], 0,  k0, bh1);
      tma3(st_ptr + 20480 + 0 * 2048,  &tma.mv, &produced[st], k0, 0,  bh0);
      tma3(st_ptr + 20480 + 1 * 2048,  &tma.mv, &produced[st], k0, 0,  bh1);
    }
  };
  issueTma(0, 0, 0);

  const int b_half_off = (w_in >> 2) * 8192;
  const int b_row = (w_in & 3) * 16 + (qm & 1) * 8 + wb_r;
  const int b_c   = qm >> 1;
  uint32_t pp0 = 0, pp1 = 0, cp0 = 0, cp1 = 0;
  int cur_st = 0, step = 0;

#pragma unroll 1
  for (int h = 0; h < H; ++h) {
    const uint32_t qa0 = (h == 0) ? qa0_0 : (h == 1) ? qa1_0 : (h == 2) ? qa2_0 : qa3_0;
    const uint32_t qa1 = (h == 0) ? qa0_1 : (h == 1) ? qa1_1 : (h == 2) ? qa2_1 : qa3_1;
    const uint32_t qa2 = (h == 0) ? qa0_2 : (h == 1) ? qa1_2 : (h == 2) ? qa2_2 : qa3_2;
    const uint32_t qa3 = (h == 0) ? qa0_3 : (h == 1) ? qa1_3 : (h == 2) ? qa2_3 : qa3_3;

    float o_acc[4][4];
    // The lowest finite half keeps an all-masked first tile at zero mass.
    float m_lo = -65504.f, m_hi = -65504.f;
    float l_lo = 0.0f, l_hi = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;
    }

    auto runTile = [&](int kb, auto lastTag) {
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (cur_st == 0) { barWait(&produced[0], pp0); pp0 ^= 1; }
      else             { barWait(&produced[1], pp1); pp1 ^= 1; }
      const int nxt_st = cur_st ^ 1;
      if (tid == 0) {
        if constexpr (!IS_LAST) {
          if (step >= 1) {
            if (nxt_st == 0) { barWait(&consumed[0], cp0); cp0 ^= 1; }
            else             { barWait(&consumed[1], cp1); cp1 ^= 1; }
          }
          issueTma(h, kb + 1, nxt_st);
        } else if (h + 1 < H) {
          if (step >= 1) {
            if (nxt_st == 0) { barWait(&consumed[0], cp0); cp0 ^= 1; }
            else             { barWait(&consumed[1], cp1); cp1 ^= 1; }
          }
          issueTma(h + 1, 0, nxt_st);
        }
      }

      const char* st_ptr = smem_raw + STAGE0_OFF + cur_st * STAGE_BYTES;
      const half* B_s  = reinterpret_cast<const half*>(st_ptr + b_half_off);
      const uint8_t* K_my = reinterpret_cast<const uint8_t*>(st_ptr + 16384 + slot * 2048);
      const uint8_t* V_my = reinterpret_cast<const uint8_t*>(st_ptr + 20480 + slot * 2048);

      const int k0 = kb * BK;
      const int liveK = n - k0;

      uint32_t sh[8][2];
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        if (IS_LAST && j * 8 >= liveK) {
          sh[j][0] = sh[j][1] = sh[j + 1][0] = sh[j + 1][1] = 0xFC00FC00u;
          continue;
        }
        uint32_t kb0, kb1, kb2, kb3;
        const int key = j * 8 + (qm >> 1) * 8 + wb_r;
        const int c16 = (qm & 1) ^ ((key >> 2) & 1);
        ldmatrix_x4(sh[j][0], sh[j][1], sh[j + 1][0], sh[j + 1][1], B_s + swz128B(b_row, j + b_c));
        ldmatrix_x4(kb0, kb1, kb2, kb3, K_my + key * 32 + c16 * 16);
        mma_e4m3h_k32(sh[j][0], sh[j][1], qa0, qa1, qa2, qa3, kb0, kb1);
        if (!(IS_LAST && (j + 1) * 8 >= liveK)) {
          mma_e4m3h_k32(sh[j + 1][0], sh[j + 1][1], qa0, qa1, qa2, qa3, kb2, kb3);
        }
      }

      if constexpr (IS_LAST) { if (liveK < BK) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = j * 8 + t * 2;
          if (col >= liveK) {
            sh[j][0] = 0xFC00FC00u;
            sh[j][1] = 0xFC00FC00u;
          } else if (col + 1 >= liveK) {
            sh[j][0] = (sh[j][0] & 0xFFFFu) | 0xFC000000u;
            sh[j][1] = (sh[j][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      } }

      __half2 mx0 = u2h2(sh[0][0]), mx1 = u2h2(sh[0][1]);
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        mx0 = __hmax2(mx0, u2h2(sh[j][0]));
        mx1 = __hmax2(mx1, u2h2(sh[j][1]));
      }
      float t0 = fmaxf(__low2float(mx0), __high2float(mx0));
      float t1 = fmaxf(__low2float(mx1), __high2float(mx1));

      __half2 hn0, hn1;
      const bool full = (kb == 0) || __any_sync(0xffffffffu, (t0 > m_lo + 0.5f) || (t1 > m_hi + 0.5f));
      if (!full) {
        hn0 = __float2half2_rn(m_lo - 8.0f);
        hn1 = __float2half2_rn(m_hi - 8.0f);
      } else {
        t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
        t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1));
        const float n0 = __half2float(__float2half(fmaxf(m_lo, t0)));
        const float n1 = __half2float(__float2half(fmaxf(m_hi, t1)));
        if (kb > 0) {
          const float c0 = exp2f(m_lo - n0), c1 = exp2f(m_hi - n1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            o_acc[j][0] *= c0; o_acc[j][1] *= c0;
            o_acc[j][2] *= c1; o_acc[j][3] *= c1;
          }
          l_lo *= c0; l_hi *= c1;
        }
        m_lo = n0; m_hi = n1;
        hn0 = __float2half2_rn(n0 - 8.0f);
        hn1 = __float2half2_rn(n1 - 8.0f);
      }

#pragma unroll
      for (int tk = 0; tk < 2; ++tk) {
        if (IS_LAST && tk * 32 >= liveK) continue;
        auto e = [&](int nt, int hr) -> uint32_t {
          if (IS_LAST && nt * 8 >= liveK) return 0u;
          return pack_e4m3x2_h2(ex2_h2(h2u(__hsub2(u2h2(sh[nt][hr]), hr ? hn1 : hn0))));
        };
        const uint32_t pa0 = e(4 * tk + 0, 0) | (e(4 * tk + 1, 0) << 16);
        const uint32_t pa1 = e(4 * tk + 0, 1) | (e(4 * tk + 1, 1) << 16);
        const uint32_t pa2 = e(4 * tk + 2, 0) | (e(4 * tk + 3, 0) << 16);
        const uint32_t pa3 = e(4 * tk + 2, 1) | (e(4 * tk + 3, 1) << 16);
        mma_lsum_e4m3_k32(l_lo, l_hi, pa0, pa1, pa2, pa3);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int dim = et * 8 + (qm >> 1) * 8 + wb_r;
          const int ch  = tk * 2 + (qm & 1);
          uint32_t vb[4];
          ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], V_my + dim * 64 + ((ch ^ ((dim >> 1) & 3)) << 4));
          mma_e4m3f_k32(o_acc[et][0],     o_acc[et][1],     o_acc[et][2],     o_acc[et][3],     pa0, pa1, pa2, pa3, vb[0], vb[1]);
          mma_e4m3f_k32(o_acc[et + 1][0], o_acc[et + 1][1], o_acc[et + 1][2], o_acc[et + 1][3], pa0, pa1, pa2, pa3, vb[2], vb[3]);
        }
      }

      barArrive(&consumed[cur_st]);
      cur_st ^= 1;
      ++step;
    };

    for (int kb = 0; kb < nk - 1; ++kb) runTile(kb, std::false_type{});
    runTile(nk - 1, std::true_type{});

    uint8_t* sg_buf = reinterpret_cast<uint8_t*>(smem_raw + h * HEAD_SG + slot * SLOT_SG);
    const uint32_t g_lo0 = *reinterpret_cast<const uint32_t*>(sg_buf + (my_row0 + g)     * 32 +      t * 4);
    const uint32_t g_lo1 = *reinterpret_cast<const uint32_t*>(sg_buf + (my_row0 + g)     * 32 + 16 + t * 4);
    const uint32_t g_hi0 = *reinterpret_cast<const uint32_t*>(sg_buf + (my_row0 + g + 8) * 32 +      t * 4);
    const uint32_t g_hi1 = *reinterpret_cast<const uint32_t*>(sg_buf + (my_row0 + g + 8) * 32 + 16 + t * 4);
    __syncwarp();

    if (b_my < n) {
      const int row = q0 + my_row0 + g;
      badOut |= (row < n && (!(l_lo > 0.f) || !isfinite(l_lo))) ||
                (row + 8 < n && (!(l_hi > 0.f) || !isfinite(l_hi)));
    }
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / (l_lo * 255.0f)) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / (l_hi * 255.0f)) : 0.0f;
    const uint32_t gl[2] = { g_lo0, g_lo1 }, gh[2] = { g_hi0, g_hi1 };
    float vlo[8], vhi[8];
    float aml = 0.f, amh = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t wl = gl[j >> 1] >> ((j & 1) * 16);
      const uint32_t wh = gh[j >> 1] >> ((j & 1) * 16);
      const float s0l = (float)(wl & 255u) * inv_l_lo, s1l = (float)((wl >> 8) & 255u) * inv_l_lo;
      const float s0h = (float)(wh & 255u) * inv_l_hi, s1h = (float)((wh >> 8) & 255u) * inv_l_hi;
      vlo[2 * j]     = o_acc[j][0] * s0l;
      vlo[2 * j + 1] = o_acc[j][1] * s1l;
      vhi[2 * j]     = o_acc[j][2] * s0h;
      vhi[2 * j + 1] = o_acc[j][3] * s1h;
      aml = fmaxf(aml, fmaxf(fabsf(vlo[2 * j]), fabsf(vlo[2 * j + 1])));
      amh = fmaxf(amh, fmaxf(fabsf(vhi[2 * j]), fabsf(vhi[2 * j + 1])));
    }
    aml = fmaxf(aml, __shfl_xor_sync(0xffffffffu, aml, 2));
    aml = fmaxf(aml, __shfl_xor_sync(0xffffffffu, aml, 1));
    amh = fmaxf(amh, __shfl_xor_sync(0xffffffffu, amh, 2));
    amh = fmaxf(amh, __shfl_xor_sync(0xffffffffu, amh, 1));
    const uint32_t scl = ue8m0Of(aml), sch = ue8m0Of(amh);
    const float il = ue8m0Inv(scl), ih = ue8m0Inv(sch);
    const int rlo = my_row0 + g, rhi = my_row0 + g + 8;
    const int swl = (rlo >> 2) & 1, swh = (rhi >> 2) & 1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c16l = (j >> 1) ^ swl, c16h = (j >> 1) ^ swh;
      const int off = (j & 1) * 8 + t * 2;
      *reinterpret_cast<uint16_t*>(sg_buf + rlo * 32 + c16l * 16 + off) = pack_e4m3x2(vlo[2 * j] * il, vlo[2 * j + 1] * il);
      *reinterpret_cast<uint16_t*>(sg_buf + rhi * 32 + c16h * 16 + off) = pack_e4m3x2(vhi[2 * j] * ih, vhi[2 * j + 1] * ih);
    }
    uint8_t* Osc = reinterpret_cast<uint8_t*>(smem_raw + OSC_OFF + (h * RR + slot) * BQ);
    if (t == 0) { Osc[rlo] = (uint8_t)scl; Osc[rhi] = (uint8_t)sch; }
  }

  // ==================== Phase 4 (MXFP8): Wo -> exact FP32 residual add into pair_out ====================
  __syncthreads();
  uint32_t sfaO = 0u;
  {
    const int r_sc = my_row0 + g + ((lane & 1) << 3);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      sfaO |= (uint32_t)(*reinterpret_cast<const uint8_t*>(smem_raw + OSC_OFF + (h * RR + slot) * BQ + r_sc)) << (8 * h);
    }
  }
  uint32_t faO[4][4];
  {
    const int r_ld4 = my_row0 + ld_r;
    const int c16_ld4 = ld_k ^ ((r_ld4 >> 2) & 1);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const uint8_t* O8_h = reinterpret_cast<const uint8_t*>(smem_raw + h * HEAD_SG + slot * SLOT_SG);
      ldmatrix_x4(faO[h][0], faO[h][1], faO[h][2], faO[h][3], O8_h + r_ld4 * 32 + c16_ld4 * 16);
    }
  }
  constexpr int WO_BATCH_BYTES = 4 * STG_WO; // 16,896 B
  for (int p = tid; p < WO_BATCH_BYTES / 16; p += NCOMP) {
    cp_async_cg_16(sbRaw + (uint32_t)STAGE0_OFF + 16u * (uint32_t)p, woImg + 16 * p);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();

  // Reuse dead [0..32,768) region for exact FP32 output staging (2 slots * 128 rows * 32 floats = 32,768 B)
  float* out_stg = reinterpret_cast<float*>(smem_raw + slot * (BQ * 32 * 4));
  const int r_sub = lane >> 1, c8_sub = lane & 1;
  const int wN0_4 = wb_r + (ld_k << 3), wK0_4 = wb_k * 16;

#pragma unroll
  for (int slab = 0; slab < 4; ++slab) {
    const uint32_t Wcur = sbRaw + (uint32_t)(STAGE0_OFF + slab * STG_WO);
    const uint32_t* sWc = reinterpret_cast<const uint32_t*>(smem_raw + STAGE0_OFF + slab * STG_WO + 32 * 128) + g * 4;
    const uint32_t sb0 = sWc[0], sb1 = sWc[1], sb2 = sWc[2], sb3 = sWc[3];
    float fo[4][4] = {};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t fb0[4], fb1[4];
      ldmatrix_x4a(fb0, Wcur + (uint32_t)sw128(     wN0_4, kb * 32 + wK0_4));
      ldmatrix_x4a(fb1, Wcur + (uint32_t)sw128(16 + wN0_4, kb * 32 + wK0_4));
      if (kb == 0) { mx8<0>(fo[0], faO[0], fb0[0], fb0[1], sfaO, sb0); mx8<0>(fo[1], faO[0], fb0[2], fb0[3], sfaO, sb1); mx8<0>(fo[2], faO[0], fb1[0], fb1[1], sfaO, sb2); mx8<0>(fo[3], faO[0], fb1[2], fb1[3], sfaO, sb3); }
      if (kb == 1) { mx8<1>(fo[0], faO[1], fb0[0], fb0[1], sfaO, sb0); mx8<1>(fo[1], faO[1], fb0[2], fb0[3], sfaO, sb1); mx8<1>(fo[2], faO[1], fb1[0], fb1[1], sfaO, sb2); mx8<1>(fo[3], faO[1], fb1[2], fb1[3], sfaO, sb3); }
      if (kb == 2) { mx8<2>(fo[0], faO[2], fb0[0], fb0[1], sfaO, sb0); mx8<2>(fo[1], faO[2], fb0[2], fb0[3], sfaO, sb1); mx8<2>(fo[2], faO[2], fb1[0], fb1[1], sfaO, sb2); mx8<2>(fo[3], faO[2], fb1[2], fb1[3], sfaO, sb3); }
      if (kb == 3) { mx8<3>(fo[0], faO[3], fb0[0], fb0[1], sfaO, sb0); mx8<3>(fo[1], faO[3], fb0[2], fb0[3], sfaO, sb1); mx8<3>(fo[2], faO[3], fb1[0], fb1[1], sfaO, sb2); mx8<3>(fo[3], faO[3], fb1[2], fb1[3], sfaO, sb3); }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = slab * 32 + j * 8 + t * 2;
      const float ob0 = ob ? ob[col]     : 0.0f;
      const float ob1 = ob ? ob[col + 1] : 0.0f;
      const float v0 = fo[j][0] + ob0, v1 = fo[j][1] + ob1;
      const float v2 = fo[j][2] + ob0, v3 = fo[j][3] + ob1;
      *reinterpret_cast<float2*>(out_stg + (my_row0 + g)     * 32 + j * 8 + t * 2) = make_float2(v0, v1);
      *reinterpret_cast<float2*>(out_stg + (my_row0 + g + 8) * 32 + j * 8 + t * 2) = make_float2(v2, v3);
    }
    __syncwarp();
    if (b_my < n) {
      const int r = my_row0 + r_sub, qr = q0 + r;
      if (qr < n) {
        const size_t idx = outTr ? ((size_t)qr * (size_t)n + (size_t)b_my) : ((size_t)b_my * (size_t)n + (size_t)qr);
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int colOff = h16 * 16 + c8_sub * 8;
          const float4 o0 = *reinterpret_cast<const float4*>(out_stg + r * 32 + colOff);
          const float4 o1 = *reinterpret_cast<const float4*>(out_stg + r * 32 + colOff + 4);
          bf16* dst = pair_out + idx * 128 + slab * 32 + colOff;
          const uint4 dv = *reinterpret_cast<const uint4*>(dst);
          const float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
          const float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
          const float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.z));
          const float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.w));
          const float s0 = d0.x + o0.x, s1 = d0.y + o0.y, s2 = d1.x + o0.z, s3 = d1.y + o0.w;
          const float s4 = d2.x + o1.x, s5 = d2.y + o1.y, s6 = d3.x + o1.z, s7 = d3.y + o1.w;
          badOut |= !isfinite(s0) | !isfinite(s1) | !isfinite(s2) | !isfinite(s3) |
                    !isfinite(s4) | !isfinite(s5) | !isfinite(s6) | !isfinite(s7);
          const __nv_bfloat162 p0 = __floats2bfloat162_rn(s0, s1);
          const __nv_bfloat162 p1 = __floats2bfloat162_rn(s2, s3);
          const __nv_bfloat162 p2 = __floats2bfloat162_rn(s4, s5);
          const __nv_bfloat162 p3 = __floats2bfloat162_rn(s6, s7);
          uint4 res;
          memcpy(&res.x, &p0, 4); memcpy(&res.y, &p1, 4); memcpy(&res.z, &p2, 4); memcpy(&res.w, &p3, 4);
          *reinterpret_cast<uint4*>(dst) = res;
        }
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xffffffffu, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair_in; (void)pair_out; (void)ln_s; (void)ln_o; (void)qgImg; (void)gb; (void)woImg; (void)ob;
  (void)tma; (void)n; (void)tr; (void)outTr; (void)ovf;
#endif
}

// ============================================================================
// Host Launchers & Readiness Probes
// ============================================================================

using EncodeTiledFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeTiledFn getEncodeTiled() {
  static EncodeTiledFn fn = []() -> EncodeTiledFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult res{};
#if CUDART_VERSION >= 12050
    const auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &res);
#else
    const auto e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &res);
#endif
    if (e != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
    return res == cudaDriverEntryPointSuccess ? reinterpret_cast<EncodeTiledFn>(p) : nullptr;
  }();
  return fn;
}

static bool makeMap3(CUtensorMap& out, CUtensorMapDataType dt, const void* ptr,
                     uint64_t d0, uint64_t d1, uint64_t d2,
                     uint64_t s0, uint64_t s1,
                     uint32_t b0, uint32_t b1, uint32_t b2, CUtensorMapSwizzle swz) {
  auto fn = getEncodeTiled();
  if (!fn) return false;
  const cuuint64_t dims[3]    = { d0, d1, d2 };
  const cuuint64_t strides[2] = { s0, s1 };
  const cuuint32_t box[3]     = { b0, b1, b2 };
  const cuuint32_t elem[3]    = { 1, 1, 1 };
  return fn(&out, dt, 3, const_cast<void*>(ptr), dims, strides, box, elem,
            CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool fusedAllowed(bool isApprox, bool isMxfp8Model) {
  return isMxfp8Model && (isApprox || !LF_TRIATTN128_SM12_APPROX_ONLY);
}

bool readyFused() {
  if (!getEncodeTiled()) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, ta128Mx8ProbeK) != cudaSuccess || a.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  const bool ok =
      cudaFuncSetAttribute(fusedTriAttn128TmaK,    cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ATTN)    == cudaSuccess &&
      cudaFuncSetAttribute(fusedTriAttn128Tma128K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_ATTN128) == cudaSuccess;
  if (!ok) (void)cudaGetLastError();
  return ok;
}

void packWoMx8(const half* wo, uint8_t* img, unsigned* ovf, cudaStream_t stream) {
  packWo128Mx8K<<<1, 128, 0, stream>>>(wo, img, ovf);
}
void packQgMx8(const half* wq, const half* wg, uint8_t* img, unsigned* ovf, cudaStream_t stream) {
  packQg128Mx8K<<<1, 256, 0, stream>>>(wq, wg, img, ovf);
}
void packKvBiasMx8(const half* wk, const half* wv, const half* wb, uint8_t* img, unsigned* ovf, cudaStream_t stream) {
  packKvBias128Mx8K<<<2, 256, 0, stream>>>(wk, wv, wb, img, ovf);
}

bool launchFusedAttn(
    const void* pair_in, void* pair_out,
    const float* ln_s, const float* ln_o,
    const uint8_t* qgImg, const float* gb,
    const uint8_t* woImg, const float* ob,
    const uint8_t* kvbImg, const unsigned* packOvf,
    uint8_t* K_buf, uint8_t* V_buf, half* B_buf,
    int n, int n_pad, int stride, bool tr, bool outTr, bool swapBias,
    unsigned* ovf, cudaStream_t stream) {
  TmaParams tp{};
  if (!makeMap3(tp.mk, CU_TENSOR_MAP_DATA_TYPE_UINT8, K_buf, 32, (uint64_t)n, (uint64_t)(n * 4),
                32, (uint64_t)n_pad * 32, 32, 64, 1, CU_TENSOR_MAP_SWIZZLE_32B)) return false;
  if (!makeMap3(tp.mv, CU_TENSOR_MAP_DATA_TYPE_UINT8, V_buf, (uint64_t)n_pad, 32, (uint64_t)(n * 4),
                (uint64_t)n_pad, (uint64_t)n_pad * 32, 64, 32, 1, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
  if (!makeMap3(tp.mb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, B_buf, (uint64_t)n, (uint64_t)n, 4,
                (uint64_t)stride * 2, (uint64_t)n * stride * 2, 64, 64, 1, CU_TENSOR_MAP_SWIZZLE_128B)) return false;

  // A failed descriptor must leave the ordinary route's overflow flag alone.
  const unsigned per = ((unsigned)n + 15u) >> 4;
  const unsigned nb = (per * (unsigned)n + 7u) >> 3;
  kvBias128Mx8K<<<nb, 256, 17408, stream>>>(
      reinterpret_cast<const bf16*>(pair_in), ln_s, ln_o, kvbImg, packOvf, K_buf, V_buf, B_buf,
      n, n_pad, stride, tr, swapBias, ovf);

  if (n >= LF_TA128_BQ128_MIN && n < LF_TA128_BQ128_MAX) {
    constexpr int RR = 2, GRP = 24;
    const int nq = (n + 127) / 128;
    const int nbg = (n + RR - 1) / RR;
    const int n_grp = (nbg + GRP - 1) / GRP;
    dim3 grid((unsigned)(nq * GRP), (unsigned)n_grp);
    fusedTriAttn128Tma128K<<<grid, 512, SMEM_ATTN128, stream>>>(
        reinterpret_cast<const bf16*>(pair_in), reinterpret_cast<bf16*>(pair_out),
        ln_s, ln_o, qgImg, gb, woImg, ob, tp, n, tr, outTr, ovf);
  } else {
    constexpr int RR = 3, GRP = 12;
    const int nq = (n + 63) / 64;
    const int nbg = (n + RR - 1) / RR;
    const int n_grp = (nbg + GRP - 1) / GRP;
    dim3 grid((unsigned)(nq * GRP), (unsigned)n_grp);
    fusedTriAttn128TmaK<<<grid, 416, SMEM_ATTN, stream>>>(
        reinterpret_cast<const bf16*>(pair_in), reinterpret_cast<bf16*>(pair_out),
        ln_s, ln_o, qgImg, gb, woImg, ob, tp, n, tr, outTr, ovf);
  }
  return true;
}

#undef TA128_DEVI
}  // namespace triattn128sm12
#endif
