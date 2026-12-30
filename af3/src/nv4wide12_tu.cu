// nv4wide12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) real NVFP4+H16 wide-model pair transitions
// (C in {256, 320, 384, 448, 512}, I > 0 && I % 64 == 0: Protenix-2, Mol-1, OpenDDE, OpenDDE-v2, IntelliFold-2, Chai-1).
//
// Native Blackwell NVFP4 ISA:
//   mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
//   cvt.rn.satfinite.e2m1x2.f32, cvt.rn.satfinite.e4m3x2.f32, cvt.rn.f16x2.e4m3x2
//
// Two engines sharing ONE pre-quantized H16+NVFP4 weight layout:
//   1. L2-chunked 2-pass (`lnH16Quant4K<C>` + `nv4WideUpSwiglu12K<4>` + `nv4WideDownRes12K<128, 4>`):
//      - 128x128x128 (64x64/warp, 4 warps, ST=3, 49,712 B -> 2 CTAs/SM, 4.00 MMAs/ldsm4, 0 B spills).
//      - Covers all C in {256, 320, 384, 448, 512} and all I > 0 && I % 64 == 0; K padded to 128 (64 B/row SWIZZLE_64B),
//        with tail 64-elem half-tile zeroed and skipped for zero wasted FLOPs on C=320/448.
//   2. Single-pass zero-scratch (`nv4Wide1Pass256K`):
//      - C=256, I % 128 == 0, BM=128, 8w (4x2, MT=2), NST=3, 52,784 B (1 CTA/SM, 0 scratch VRAM, 0 B spills).
//
// Strictly guarded by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds
// stay 100% clean. Zero register spills and KITE pre-fmaxf !isfinite traps across all kernels and packers.
#include "nv4wide12.h"
#if LF_WIDE_NVFP4_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <climits>
#include <cmath>
#include <cstring>
#include <algorithm>
#include "pair16.h"
#include "tu_common.cuh"

namespace nv4w12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define NV4W12_DEV 1
static __global__ void __launch_bounds__(32) nv4w12ProbeK() {}
#else
#define NV4W12_DEV 0
static __global__ void nv4w12ProbeK() {}
#endif

#if NV4W12_DEV

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float2 ldP16x2(const void* p) { return p2f(*reinterpret_cast<const P162*>(p)); }
__device__ __forceinline__ bool packedP162Bad(uint32_t u) {
#if LF_PAIR_FP16
  return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
#else
  return ((u & 0x7F80u) == 0x7F80u) || ((u & 0x7F800000u) == 0x7F800000u);
#endif
}
__device__ __forceinline__ float siluT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}

// Decode positive unsigned E4M3 (ue4m3, 0x00..0x7E) to exact FP32 via native FP16 conversion.
__device__ __forceinline__ float decode_ue4m3(uint32_t code) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(code & 0x7Fu)));
  return __low2float(*reinterpret_cast<const __half2*>(&h2));
}

// Compute NVFP4 ue4m3 scale byte and exact reciprocal from block-16 max_abs.
// Safe for amax <= 0 or NaN (returns code=0, invOut=0 -> zero NaNs), tiny nonzero amax (clamps to 0x01 = 2^-9),
// and guards against 0x7F (E4M3 NaN) by clamping to 0x7E (448.0).
__device__ __forceinline__ uint32_t quant_ue4m3_scale(float amax, float& invOut) {
  if (!(amax > 0.0f)) {
    invOut = 0.0f;
    return 0u;
  }
  uint16_t h;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(h) : "f"(amax * (1.0f / 6.0f)), "f"(0.0f));
  uint32_t code = (uint32_t)(h & 0x7Fu);
  if (code == 0u) code = 1u;
  if (code == 0x7Fu) code = 0x7Eu;
  const float sc = decode_ue4m3(code);
  invOut = __frcp_rn(sc);
  return code;
}

// Pack 2 FP32 values into 1 byte (low nibble = v0, high nibble = v1) via native e2m1x2 PTX.
__device__ __forceinline__ uint32_t pack_e2m1x2(float v0, float v1) {
  uint32_t b;
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }\n"
      : "=r"(b) : "f"(v0), "f"(v1));
  return b;
}

// Pack 8 FP32 values into 1 uint32_t (byte i has low nibble v[2i], high nibble v[2i+1]).
__device__ __forceinline__ uint32_t pack_e2m1x8(float v0, float v1, float v2, float v3,
                                                float v4, float v5, float v6, float v7) {
  uint32_t b0, b1, b2, b3;
  asm("{ .reg .b8 t0, t1, t2, t3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 t0, %5, %4;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 t1, %7, %6;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 t2, %9, %8;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 t3, %11, %10;\n"
      "  cvt.u32.u8 %0, t0; cvt.u32.u8 %1, t1;\n"
      "  cvt.u32.u8 %2, t2; cvt.u32.u8 %3, t3; }\n"
      : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
        "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Local 8-point unnormalized Walsh-Hadamard transform (stages 1, 2, 3: strides 1, 2, 4).
__device__ __forceinline__ void fwht8_inplace(float (&v)[8]) {
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
  v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
}

// Full 16-point normalized Walsh-Hadamard transform in a single thread (for weight packers).
__device__ __forceinline__ void h16_local(float (&v)[16]) {
  float lo[8], hi[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { lo[i] = v[i]; hi[i] = v[i + 8]; }
  fwht8_inplace(lo);
  fwht8_inplace(hi);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i]     = 0.25f * (lo[i] + hi[i]);
    v[i + 8] = 0.25f * (lo[i] - hi[i]);
  }
}

// 16-point normalized H16 + NVFP4 quantization in MMA C-fragment layout across 4 lanes (t = 0..3):
//   u0 = col(2*t), u1 = col(2*t+1), u2 = col(8+2*t), u3 = col(8+2*t+1).
// Outputs: ue4m3 scale byte in codeOut, low pair byte in b01Out, high pair byte in b23Out.
__device__ __forceinline__ void h16QuantMma16(
    float u0, float u1, float u2, float u3, int t, bool liveRow,
    uint32_t& codeOut, uint32_t& b01Out, uint32_t& b23Out) {
  const float a0 = u0 + u1, a1 = u0 - u1;
  const float a2 = u2 + u3, a3 = u2 - u3;
  const float b0 = a0 + a2, b2 = a0 - a2;
  const float b1 = a1 + a3, b3 = a1 - a3;
  const float p0 = __shfl_xor_sync(~0u, b0, 1);
  const float p1 = __shfl_xor_sync(~0u, b1, 1);
  const float p2 = __shfl_xor_sync(~0u, b2, 1);
  const float p3 = __shfl_xor_sync(~0u, b3, 1);
  const float c0 = (t & 1) ? (p0 - b0) : (b0 + p0);
  const float c1 = (t & 1) ? (p1 - b1) : (b1 + p1);
  const float c2 = (t & 1) ? (p2 - b2) : (b2 + p2);
  const float c3 = (t & 1) ? (p3 - b3) : (b3 + p3);
  const float q0 = __shfl_xor_sync(~0u, c0, 2);
  const float q1 = __shfl_xor_sync(~0u, c1, 2);
  const float q2 = __shfl_xor_sync(~0u, c2, 2);
  const float q3 = __shfl_xor_sync(~0u, c3, 2);
  const float d0 = 0.25f * ((t & 2) ? (q0 - c0) : (c0 + q0));
  const float d1 = 0.25f * ((t & 2) ? (q1 - c1) : (c1 + q1));
  const float d2 = 0.25f * ((t & 2) ? (q2 - c2) : (c2 + q2));
  const float d3 = 0.25f * ((t & 2) ? (q3 - c3) : (c3 + q3));
  float m = fmaxf(fmaxf(fabsf(d0), fabsf(d1)), fmaxf(fabsf(d2), fabsf(d3)));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  float inv = 0.0f;
  codeOut = liveRow ? quant_ue4m3_scale(m, inv) : 0u;
  b01Out  = liveRow ? pack_e2m1x2(d0 * inv, d1 * inv) : 0u;
  b23Out  = liveRow ? pack_e2m1x2(d2 * inv, d3 * inv) : 0u;
}

// Transpose 4x4 bytes across lanes (baseLane .. baseLane+3) so thread t holds 4 contiguous bytes [4t .. 4t+3].
__device__ __forceinline__ uint32_t transpose4x4Bytes(uint32_t byteA, uint32_t byteB,
                                                      uint32_t byteC, uint32_t byteD,
                                                      int lane, int t) {
  const uint32_t my4 = (byteA & 0xFFu) | ((byteB & 0xFFu) << 8) |
                       ((byteC & 0xFFu) << 16) | ((byteD & 0xFFu) << 24);
  const int baseLane = lane & ~3;
  const uint32_t r0 = __shfl_sync(~0u, my4, baseLane + 0);
  const uint32_t r1 = __shfl_sync(~0u, my4, baseLane + 1);
  const uint32_t r2 = __shfl_sync(~0u, my4, baseLane + 2);
  const uint32_t r3 = __shfl_sync(~0u, my4, baseLane + 3);
  const int sh = t * 8;
  return ((r0 >> sh) & 0xFFu)
       | (((r1 >> sh) & 0xFFu) << 8)
       | (((r2 >> sh) & 0xFFu) << 16)
       | (((r3 >> sh) & 0xFFu) << 24);
}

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
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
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

// Silicon-verified Blackwell NVFP4 m16n8k64 (scale_vec::4X, e2m1 x e2m1, ue4m3, FP32 accum).
__device__ __forceinline__ void mma_nvfp4(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                          uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(sfa), "r"(sfb));
}

#endif  // NV4W12_DEV

// ============================================================================
// ONE-TIME WEIGHT PACKERS (H16 + NVFP4 e2m1 + ue4m3/16, KITE !isfinite traps)
// Shared by both 1P and 2P engines!
// ============================================================================
static __global__ void __launch_bounds__(256)
packW1_NV4K(const half* __restrict__ W1, uint8_t* __restrict__ w4, uint2* __restrict__ sfW,
            int C, int Cp, int I, unsigned* __restrict__ ovf) {
#if NV4W12_DEV
  const int outN = 2 * I;
  const int nk128 = Cp / 128;
  const int rowBytes = Cp / 2;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= outN * nk128) return;
  const int n = idx / nk128;
  const int kb = idx - n * nk128;
  const int ob = n >> 6, isB = (n >> 5) & 1, r32 = n & 31;
  const int srcCol = isB * I + ob * 32 + r32;

  uint32_t sLo = 0u, sHi = 0u;
  uint8_t* dstRow = w4 + (size_t)n * rowBytes + (size_t)kb * 64;
  for (int blk = 0; blk < 8; ++blk) {
    const int k0 = kb * 128 + blk * 16;
    if (k0 >= C) {
      *reinterpret_cast<uint2*>(dstRow + blk * 8) = make_uint2(0u, 0u);
      continue;
    }
    float v[16];
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const float x = __half2float(W1[(size_t)(k0 + i) * outN + srcCol]);
      v[i] = x;
      nf |= !isfinite(x);
    }
    uint32_t code = 0u;
    if (nf) {
      if (ovf) atomicExch(ovf, 1u);
      *reinterpret_cast<uint2*>(dstRow + blk * 8) = make_uint2(0u, 0u);
      code = 0x7Fu;
    } else {
      h16_local(v);
      float am = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
      float inv = 0.0f;
      code = quant_ue4m3_scale(am, inv);
      const uint32_t q0 = pack_e2m1x8(v[0]*inv, v[1]*inv, v[2]*inv, v[3]*inv,
                                      v[4]*inv, v[5]*inv, v[6]*inv, v[7]*inv);
      const uint32_t q1 = pack_e2m1x8(v[8]*inv, v[9]*inv, v[10]*inv, v[11]*inv,
                                      v[12]*inv, v[13]*inv, v[14]*inv, v[15]*inv);
      *reinterpret_cast<uint2*>(dstRow + blk * 8) = make_uint2(q0, q1);
    }
    if (blk < 4) sLo |= (code << (8 * blk));
    else         sHi |= (code << (8 * (blk - 4)));
  }
  sfW[(size_t)kb * outN + n] = make_uint2(sLo, sHi);
#else
  (void)W1; (void)w4; (void)sfW; (void)C; (void)Cp; (void)I; (void)ovf;
#endif
}

static __global__ void __launch_bounds__(256)
packW2_NV4K(const half* __restrict__ W2, uint8_t* __restrict__ w4, uint2* __restrict__ sfW,
            int I, int Ip, int C, int Np, unsigned* __restrict__ ovf) {
#if NV4W12_DEV
  const int nk128 = Ip / 128;
  const int rowBytes = Ip / 2;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk128) return;
  const int n = idx / nk128;
  const int kb = idx - n * nk128;
  if (n >= C) {
    sfW[(size_t)kb * Np + n] = make_uint2(0u, 0u);
    return;
  }

  uint32_t sLo = 0u, sHi = 0u;
  uint8_t* dstRow = w4 + (size_t)n * rowBytes + (size_t)kb * 64;
  for (int blk = 0; blk < 8; ++blk) {
    const int k0 = kb * 128 + blk * 16;
    if (k0 >= I) {
      *reinterpret_cast<uint2*>(dstRow + blk * 8) = make_uint2(0u, 0u);
      continue;
    }
    float v[16];
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const float x = __half2float(W2[(size_t)(k0 + i) * C + n]);
      v[i] = x;
      nf |= !isfinite(x);
    }
    uint32_t code = 0u;
    if (nf) {
      if (ovf) atomicExch(ovf, 1u);
      *reinterpret_cast<uint2*>(dstRow + blk * 8) = make_uint2(0u, 0u);
      code = 0x7Fu;
    } else {
      h16_local(v);
      float am = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[i]));
      float inv = 0.0f;
      code = quant_ue4m3_scale(am, inv);
      const uint32_t q0 = pack_e2m1x8(v[0]*inv, v[1]*inv, v[2]*inv, v[3]*inv,
                                      v[4]*inv, v[5]*inv, v[6]*inv, v[7]*inv);
      const uint32_t q1 = pack_e2m1x8(v[8]*inv, v[9]*inv, v[10]*inv, v[11]*inv,
                                      v[12]*inv, v[13]*inv, v[14]*inv, v[15]*inv);
      *reinterpret_cast<uint2*>(dstRow + blk * 8) = make_uint2(q0, q1);
    }
    if (blk < 4) sLo |= (code << (8 * blk));
    else         sHi |= (code << (8 * (blk - 4)));
  }
  sfW[(size_t)kb * Np + n] = make_uint2(sLo, sHi);
#else
  (void)W2; (void)w4; (void)sfW; (void)I; (void)Ip; (void)C; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// FAMILY 1: L2-CHUNKED 2-PASS FUSED WIDE NVFP4+H16 (C in {256, 320, 384, 448, 512})
//   - Pass 0: lnH16Quant4K<C>      : x -> X4[r, Cp/2] + sfX[Cp/128, Mp] (uint2)
//   - Pass 1: nv4WideUpSwiglu12K<4>: 128x128x128 (64x64/w, 49,712 B, 2 CTAs/SM) -> G4[r, Ip/2] + sfG[Ip/128, Mp]
//   - Pass 2: nv4WideDownRes12K<128,4>: 128x128x128 (64x64/w, 49,712 B, 2 CTAs/SM) -> dst += G4 @ W2
// ============================================================================
template <int C>
static __global__ void __launch_bounds__(256, 4)
lnH16Quant4K(const P16* __restrict__ x, uint8_t* __restrict__ X4, uint2* __restrict__ sfX,
             const float* __restrict__ sc, const float* __restrict__ of,
             int rows, int Mp, unsigned* __restrict__ ovf) {
#if NV4W12_DEV
  static_assert((C % 64) == 0 && C >= 256 && C <= 512, "C multiple of 64 in [256..512]");
  constexpr int Cp = (C + 127) & ~127;
  constexpr int N8 = C / 8;
  constexpr int N8p = Cp / 8;
  constexpr int KC128 = Cp / 128;
  constexpr int ROW_BYTES = Cp / 2;

  const int r = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (r >= Mp) return;
  if (r >= rows) {
    if (lane < KC128) sfX[(size_t)lane * Mp + r] = make_uint2(0u, 0u);
    return;
  }

  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * C);
  float v0[8], v1[8];
  float s = 0.0f;
  auto unpack8 = [](uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ldP16x2(&w[i]);
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  s += unpack8(xr[lane], v0);
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) s += unpack8(xr[lane + 32], v1);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.0f / (float)C);

  float qd = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  const float inv = (qd == 0.0f && isfinite(mean)) ? 0.0f : rsqrtf(qd * (1.0f / (float)C) + 1e-5f);

  auto quantH16_8 = [&](int idx8, const float (&v)[8], bool activeCol) {
    float y[8];
    bool nf = !isfinite(qd);
    if (activeCol) {
      const int c = idx8 * 8;
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
      y[0] = fmaf((v[0] - mean) * inv, s0.x, o0.x); y[1] = fmaf((v[1] - mean) * inv, s0.y, o0.y);
      y[2] = fmaf((v[2] - mean) * inv, s0.z, o0.z); y[3] = fmaf((v[3] - mean) * inv, s0.w, o0.w);
      y[4] = fmaf((v[4] - mean) * inv, s1.x, o1.x); y[5] = fmaf((v[5] - mean) * inv, s1.y, o1.y);
      y[6] = fmaf((v[6] - mean) * inv, s1.z, o1.z); y[7] = fmaf((v[7] - mean) * inv, s1.w, o1.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) nf |= !isfinite(y[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = 0.0f;
    }
    if (__any_sync(~0u, nf) && lane == 0 && ovf) atomicExch(ovf, 1u);

    // Local 8-point FWHT + 1-shuffle stage-4 across lane ^ 1 -> exact normalized H16!
    fwht8_inplace(y);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float peer = __shfl_xor_sync(~0u, y[i], 1);
      y[i] = 0.25f * ((lane & 1) ? (peer - y[i]) : (y[i] + peer));
    }

    float m = 0.0f;
    if (activeCol) {
#pragma unroll
      for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
    }
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    float scInv = 0.0f;
    const uint32_t code = activeCol ? quant_ue4m3_scale(m, scInv) : 0u;
    const uint32_t q4 = activeCol
        ? pack_e2m1x8(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv,
                      y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv)
        : 0u;
    if (idx8 < N8p) {
      *reinterpret_cast<uint32_t*>(X4 + (size_t)r * ROW_BYTES + idx8 * 4) = q4;
    }
    // Gather 8 ue4m3 scale bytes per 128-element block into lane with (idx8 & 15) == 0.
    const uint32_t c1 = __shfl_xor_sync(~0u, code, 2);
    const uint32_t c01 = code | (c1 << 8);
    const uint32_t c23 = __shfl_xor_sync(~0u, c01, 4);
    const uint32_t lo32 = c01 | (c23 << 16);
    const uint32_t hi32 = __shfl_xor_sync(~0u, lo32, 8);
    if ((idx8 & 15) == 0 && idx8 < N8p) {
      sfX[(size_t)(idx8 >> 4) * Mp + r] = make_uint2(lo32, hi32);
    }
  };
  quantH16_8(lane, v0, true);
  if constexpr (N8p > 32) {
    quantH16_8(lane + 32, v1, lane + 32 < N8);
  }
#else
  (void)x; (void)X4; (void)sfX; (void)sc; (void)of; (void)rows; (void)Mp; (void)ovf;
#endif
}

template <int GRP = 4>
static __global__ void __launch_bounds__(128, 2)
nv4WideUpSwiglu12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                   const uint2* __restrict__ sfA, const uint2* __restrict__ sfB,
                   uint8_t* __restrict__ G4, uint2* __restrict__ sfG,
                   int M, int I, int Ip, int K, int Kp, int Mp, int Np, unsigned* __restrict__ ovf) {
#if NV4W12_DEV
  constexpr int BM = 128, BN = 128, BK = 128, BK_BYTES = 64, NW = 4, ST = 3;
  constexpr int WM = 64, WN = 64, MT = 4, NT = 8;
  constexpr int A_BYTES = BM * BK_BYTES, B_BYTES = BN * BK_BYTES, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 16;  // 16B-aligned (0 bank conflicts for both u32 store and uint4 load)
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * WM * EPITCH + BM * 4 <= ST * STG, "epilogue fits");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = Mp / BM, gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = Kp / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK_BYTES, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK_BYTES, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.0f;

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
  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint2 sA[MT], sB[NT];
    {
      const uint2* pA = sfA + (size_t)kt * Mp + rA_base;
      const uint2* pB = sfB + (size_t)kt * Np + rB_base;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = __ldg(pA + mt * 16);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = __ldg(pB + nt * 8);
    }

    const bool doKk1 = (kt * BK + 64) < K;
    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));

    if (doKk1) {
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
        bReg[1][np][0] = r[0]; bReg[1][np][1] = r[1]; bReg[1][np + 1][0] = r[2]; bReg[1][np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[1][mt], aT + offA(mt, 1));
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        mma_nvfp4(af[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt].x, sB[nt].x);
      }

    if (doKk1) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          mma_nvfp4(af[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt].y, sB[nt].y);
        }
    }

    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  // ---- Epilogue: Fused SwiGLU -> H16 -> NVFP4 (e2m1 + ue4m3/16) -> G4 + sfG ----
  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint8_t* sScale = sg + NW * WM * EPITCH;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      const float v1 = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      const float v2 = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      const float v3 = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isfinite(v0) && isfinite(v1));
      nfHi |= !(isfinite(v2) && isfinite(v3));
    }
    const bool rowBad = ((gr0 < M) && nfLo) || ((gr1 < M) && nfHi);
    if (__any_sync(~0u, rowBad) && lane == 0 && ovf) atomicExch(ovf, 1u);

    auto quantStoreRow = [&](int rl, int sub, bool liveRow) {
      uint32_t c0, b01_0, b23_0, c1, b01_1, b23_1;
      h16QuantMma16(af[mt][0][sub], af[mt][0][sub + 1], af[mt][1][sub], af[mt][1][sub + 1],
                    t, liveRow, c0, b01_0, b23_0);
      h16QuantMma16(af[mt][2][sub], af[mt][2][sub + 1], af[mt][3][sub], af[mt][3][sub + 1],
                    t, liveRow, c1, b01_1, b23_1);
      if (t == 0) {
        const int rBlk = wm * WM + rl;
        sScale[rBlk * 4 + wn * 2 + 0] = (uint8_t)c0;
        sScale[rBlk * 4 + wn * 2 + 1] = (uint8_t)c1;
      }
      const uint32_t word32 = transpose4x4Bytes(b01_0, b23_0, b01_1, b23_1, lane, t);
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + t * 4) = word32;
    };
    quantStoreRow(rl0, 0, gr0 < M);
    quantStoreRow(rl1, 2, gr1 < M);
  }
  __syncwarp();

  const int gRowBytes = Ip / 2;
  const int outByte0 = bn * 32 + wn * 16;
  const bool padTail = (bn == gridN - 1) && (Ip > I);
  for (int r = lane; r < WM; r += 32) {
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH);
      *reinterpret_cast<uint4*>(G4 + (size_t)m * gRowBytes + outByte0) = v;
      if (padTail) {
        *reinterpret_cast<uint4*>(G4 + (size_t)m * gRowBytes + outByte0 + 32) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  const int kbOut = bn >> 1;
  const int halfSel = bn & 1;
  for (int r = tid; r < BM; r += NW * 32) {
    const uint32_t s32 = *reinterpret_cast<const uint32_t*>(sScale + r * 4);
    if (padTail) {
      sfG[(size_t)kbOut * Mp + m0 + r] = make_uint2(s32, 0u);
    } else {
      reinterpret_cast<uint32_t*>(sfG + (size_t)kbOut * Mp + m0 + r)[halfSel] = s32;
    }
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G4; (void)sfG;
  (void)M; (void)I; (void)Ip; (void)K; (void)Kp; (void)Mp; (void)Np; (void)ovf;
#endif
}

template <int BN = 128, int GRP = 4>
static __global__ void __launch_bounds__(128, 2)
nv4WideDownRes12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                  const uint2* __restrict__ sfA, const uint2* __restrict__ sfB,
                  P16* __restrict__ dst, int M, int N, int K, int Kp, int Mp, int Np, unsigned* __restrict__ ovf) {
#if NV4W12_DEV
  constexpr int BM = 128, BK = 128, BK_BYTES = 64, WM_W = 2, WN_W = 2, NW = 4, ST = 3;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK_BYTES, B_BYTES = BN * BK_BYTES, STG = A_BYTES + B_BYTES;
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * 16 * 32 * 4 <= ST * STG, "epilogue fits");

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = Kp / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK_BYTES, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK_BYTES, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.0f;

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
  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint2 sA[MT], sB[NT];
    {
      const uint2* pA = sfA + (size_t)kt * Mp + rA_base;
      const uint2* pB = sfB + (size_t)kt * Np + rB_base;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = __ldg(pA + mt * 16);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = __ldg(pB + nt * 8);
    }

    const bool doKk1 = (kt * BK + 64) < K;
    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));

    if (doKk1) {
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
        bReg[1][np][0] = r[0]; bReg[1][np][1] = r[1]; bReg[1][np + 1][0] = r[2]; bReg[1][np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[1][mt], aT + offA(mt, 1));
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        mma_nvfp4(af[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt].x, sB[nt].x);
      }

    if (doKk1) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          mma_nvfp4(af[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt].y, sB[nt].y);
        }
    }

    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
  }

  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  bool bad = false;
  constexpr int Q32 = WN / 32;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int q = 0; q < Q32; ++q) {
      const int colBase = n0 + wn * WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(af[mt][q * 4 + e8][0], af[mt][q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(af[mt][q * 4 + e8][2], af[mt][q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const int m = m0 + wm * WM + mt * 16 + rl;
        if (m < M && colBase + cl < N) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + (size_t)m * N + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x);
          const float2 f1 = ldP16x2(&cur.y);
          const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
          const P162 o0 = f2p(v0, v1);
          const P162 o1 = f2p(v2, v3);
          uint2 out2;
          memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
          bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
          *dp = out2;
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)dst;
  (void)M; (void)N; (void)K; (void)Kp; (void)Mp; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// FAMILY 2: SINGLE-PASS ZERO-SCRATCH C=256 NVFP4+H16 (BM=128, 8w, NST=3, 1 CTA/SM)
// Shares the exact same packed weights as Family 1! Zero X4/G4 HBM/L2 scratch traffic!
// ============================================================================
struct Cfg1P256 {
  static constexpr int C = 256, BM = 128, WM_W = 4, WN_W = 2, NW = 8, NST = 3;
  static constexpr int KC128 = 2, RM = 32, MT = 2, W2_NTILES = 2, NT_W2 = 16;
  static constexpr int W_STG = 128 * 64;   // 8,192 B (SWIZZLE_64B)
  static constexpr int TILES_PER_CH = 2 * KC128 + W2_NTILES;  // 4 W1 tiles + 2 W2 tiles = 6
  static constexpr size_t OFF_W   = 0;
  static constexpr size_t OFF_SX  = (size_t)NST * W_STG;                 // 24,576
  static constexpr size_t OFF_SH  = OFF_SX + (size_t)KC128 * BM * 64;    // 40,960
  static constexpr size_t OFF_SFX = OFF_SH + (size_t)BM * 64;            // 49,152
  static constexpr size_t OFF_SFH = OFF_SFX + (size_t)KC128 * BM * 8;    // 51,200
  static constexpr size_t OFF_BAR = (OFF_SFH + (size_t)BM * 8 + 15u) & ~size_t(15);  // 52,224
  static constexpr size_t BODY    = OFF_BAR + (size_t)(2 * NST) * 8u;    // 52,272
  static constexpr size_t SMEM    = BODY + 512u;                         // 52,784
  static_assert((OFF_W & 511u) == 0 && (W_STG & 511u) == 0 && (OFF_SX & 511u) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_SX, "Ys epilogue fits in dead sW");
  static_assert(SMEM == SMEM_1P_256, "SMEM_1P_256 mismatch");
};

static __global__ void __launch_bounds__(256, 1)
nv4Wide1Pass256K(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                 const uint2* __restrict__ sfW1, const uint2* __restrict__ sfW2,
                 const P16* x, P16* dst,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 size_t rows, int I, unsigned* __restrict__ ovf) {
#if NV4W12_DEV
  using G = Cfg1P256;
  constexpr int C = G::C, BM = G::BM, KC128 = G::KC128, NW = G::NW, RM = G::RM, MT = G::MT, NST = G::NST;
  constexpr int W2_NTILES = G::W2_NTILES, NT_W2 = G::NT_W2, W_STG = G::W_STG, TILES_PER_CH = G::TILES_PER_CH;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t sbase = su(smraw) + ((512u - (su(smraw) & 511u)) & 511u);

  const int nch = I >> 7;
  const int totalTiles = nch * TILES_PER_CH;

  if (threadIdx.x == 0) {
    const uint32_t bars = sbase + (uint32_t)G::OFF_BAR;
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int tileIdx, int s) {
    const int j = tileIdx / TILES_PER_CH;
    const int sub = tileIdx - j * TILES_PER_CH;
    const uint32_t d = sbase + (uint32_t)(s * W_STG);
    const uint32_t fb = sbase + (uint32_t)G::OFF_BAR + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    if (sub < 2 * KC128) {
      tma2(d, &tmW1, fb, (sub & 1) * 64, (2 * j + (sub >> 1)) * 128);
    } else {
      tma2(d, &tmW2, fb, j * 64, (sub - 2 * KC128) * 128);
    }
  };
  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) issueTile(s, s);
    }
  }

  // ---- Prologue: Fused FP32 LayerNorm -> H16 -> NVFP4 -> sX (isolated scope so LN regs die before acc) ----
  {
    uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
    uint8_t* sX_p = sg + G::OFF_SX;
    uint2* sSfX = reinterpret_cast<uint2*>(sg + G::OFF_SFX);
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const size_t row0 = (size_t)blockIdx.x * BM;
    constexpr int RPW = BM / NW;  // 16 rows/warp
    float sc0[8], of0[8];
    {
      const int c = lane * 8;
      const float4 a = __ldg(reinterpret_cast<const float4*>(lnScale + c));
      const float4 b = __ldg(reinterpret_cast<const float4*>(lnScale + c + 4));
      sc0[0]=a.x; sc0[1]=a.y; sc0[2]=a.z; sc0[3]=a.w; sc0[4]=b.x; sc0[5]=b.y; sc0[6]=b.z; sc0[7]=b.w;
      const float4 c0 = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
      const float4 c1 = __ldg(reinterpret_cast<const float4*>(lnOffset + c + 4));
      of0[0]=c0.x; of0[1]=c0.y; of0[2]=c0.z; of0[3]=c0.w; of0[4]=c1.x; of0[5]=c1.y; of0[6]=c1.z; of0[7]=c1.w;
    }
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v[8], sum = 0.0f;
      if (liveRow) {
        const uint4 u = reinterpret_cast<const uint4*>(x + gr * (size_t)C)[lane];
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = ldP16x2(&w[i]);
          v[2 * i] = f.x; v[2 * i + 1] = f.y;
          sum += f.x + f.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.0f / (float)C);
      float qd = 0.0f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float d = v[i] - mean; qd += d * d; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (qd == 0.0f && isfinite(mean)) ? 0.0f : rsqrtf(qd * (1.0f / (float)C) + 1e-5f);

      float y[8];
      bool nf = liveRow && !isfinite(qd);
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          y[i] = fmaf((v[i] - mean) * inv, sc0[i], of0[i]);
          nf |= !isfinite(y[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = 0.0f;
      }
      if (__any_sync(~0u, nf) && lane == 0 && ovf) atomicExch(ovf, 1u);

      fwht8_inplace(y);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float peer = __shfl_xor_sync(~0u, y[i], 1);
        y[i] = 0.25f * ((lane & 1) ? (peer - y[i]) : (y[i] + peer));
      }
      float m = 0.0f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
      }
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      float scInv = 0.0f;
      const uint32_t code = liveRow ? quant_ue4m3_scale(m, scInv) : 0u;
      const uint32_t q4 = liveRow
          ? pack_e2m1x8(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv,
                        y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv)
          : 0u;
      const int kc = lane >> 4;
      const int sub4 = lane & 15;
      const int ch16 = sub4 >> 2;
      const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub4 & 3) << 2);
      *reinterpret_cast<uint32_t*>(sX_p + (size_t)kc * BM * 64 + rl * 64 + sw) = q4;

      const uint32_t c1 = __shfl_xor_sync(~0u, code, 2);
      const uint32_t c01 = code | (c1 << 8);
      const uint32_t c23 = __shfl_xor_sync(~0u, c01, 4);
      const uint32_t lo32 = c01 | (c23 << 16);
      const uint32_t hi32 = __shfl_xor_sync(~0u, lo32, 8);
      if ((lane & 15) == 0) {
        sSfX[kc * BM + rl] = make_uint2(lo32, hi32);
      }
    }
  }
  __syncthreads();

  float acc[MT][NT_W2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT_W2; ++nt)
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  int tileIdx = 0;
  auto stepWaitPrefetch = [&](int& sOut) {
    const uint32_t bars = sbase + (uint32_t)G::OFF_BAR;
    if (threadIdx.x == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
      const int ps = (tileIdx - 1) % NST;
      mb_wait(bars + 8 * (NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
      issueTile(tileIdx - 1 + NST, ps);
    }
    __syncwarp();
    sOut = tileIdx % NST;
    mb_wait(bars + 8 * sOut, (uint32_t)((tileIdx / NST) & 1));
  };
  auto stepRelease = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if ((threadIdx.x & 31) == 0) mb_arrive(sbase + (uint32_t)G::OFF_BAR + 8 * (NST + s));
    ++tileIdx;
  };

#pragma unroll 1
  for (int j = 0; j < nch; ++j) {
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
    auto offA = [&](int mt, int kk) -> uint32_t {
      const int row = wm * RM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      const int ch = kk * 2 + (lane >> 4);
      return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
    };
    auto offB = [&](int rowBase, int kk) -> uint32_t {
      const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
      const int ch = kk * 2 + ((lane >> 3) & 1);
      return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
    };
    const int rA_sf = wm * RM + g + ((lane & 1) << 3);

    // Two 64-hidden-channel sub-halves -> fill sH (128 cols = 64 B/row, SWIZZLE_64B)
#pragma unroll 1
    for (int subJ = 0; subJ < 2; ++subJ) {
      const int j64 = 2 * j + subJ;
      float ha[MT][4][4], hb[MT][4][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          ha[mt][k][0] = ha[mt][k][1] = ha[mt][k][2] = ha[mt][k][3] = 0.0f;
          hb[mt][k][0] = hb[mt][k][1] = hb[mt][k][2] = hb[mt][k][3] = 0.0f;
        }

#pragma unroll 1
      for (int kc = 0; kc < KC128; ++kc) {
        int s;
        stepWaitPrefetch(s);
        const uint32_t wT = sbase + (uint32_t)(s * W_STG);
        const uint32_t xT = sbase + (uint32_t)G::OFF_SX + (uint32_t)(kc * BM * 64);
        const uint32_t sfXBase = sbase + (uint32_t)G::OFF_SFX + (uint32_t)(kc * BM * 8);
        const uint2* sf1Base = sfW1 + (size_t)kc * (2 * I) + (size_t)j64 * 128 + wn * 64 + g;
#pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[MT][4], sA[MT];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            ldsm4(aReg[mt], xT + offA(mt, kk));
            const uint32_t saAddr = sfXBase + (uint32_t)((rA_sf + mt * 16) * 8 + kk * 4);
            asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sA[mt]) : "r"(saAddr) : "memory");
          }
          const uint32_t* sf1K = reinterpret_cast<const uint32_t*>(sf1Base) + kk;
          uint32_t b[4];
          {
            const uint32_t sb0 = __ldg(sf1K + 0), sb1 = __ldg(sf1K + 16);
            ldsm4(b, wT + offB(wn * 64 + 0, kk));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_nvfp4(ha[mt][0], aReg[mt], b[0], b[1], sA[mt], sb0);
              mma_nvfp4(ha[mt][1], aReg[mt], b[2], b[3], sA[mt], sb1);
            }
          }
          {
            const uint32_t sb2 = __ldg(sf1K + 32), sb3 = __ldg(sf1K + 48);
            ldsm4(b, wT + offB(wn * 64 + 16, kk));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_nvfp4(ha[mt][2], aReg[mt], b[0], b[1], sA[mt], sb2);
              mma_nvfp4(ha[mt][3], aReg[mt], b[2], b[3], sA[mt], sb3);
            }
          }
          {
            const uint32_t sb4 = __ldg(sf1K + 64), sb5 = __ldg(sf1K + 80);
            ldsm4(b, wT + offB(wn * 64 + 32, kk));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_nvfp4(hb[mt][0], aReg[mt], b[0], b[1], sA[mt], sb4);
              mma_nvfp4(hb[mt][1], aReg[mt], b[2], b[3], sA[mt], sb5);
            }
          }
          {
            const uint32_t sb6 = __ldg(sf1K + 96), sb7 = __ldg(sf1K + 112);
            ldsm4(b, wT + offB(wn * 64 + 48, kk));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_nvfp4(hb[mt][2], aReg[mt], b[0], b[1], sA[mt], sb6);
              mma_nvfp4(hb[mt][3], aReg[mt], b[2], b[3], sA[mt], sb7);
            }
          }
        }
        stepRelease(s);
      }

      // SwiGLU -> H16 -> NVFP4 directly into SWIZZLE_64B sH chunk ch = subJ * 2 + wn
      // Two separate mt passes so hb[MT][4][4] (32 regs) dies completely BEFORE h16QuantMma16!
      {
        const size_t row0 = (size_t)blockIdx.x * BM;
        bool anyBad = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int rl0 = wm * RM + mt * 16 + g, rl1 = rl0 + 8;
          const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
          bool nfLo = false, nfHi = false;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v0 = siluT(ha[mt][k][0]) * hb[mt][k][0];
            const float v1 = siluT(ha[mt][k][1]) * hb[mt][k][1];
            const float v2 = siluT(ha[mt][k][2]) * hb[mt][k][2];
            const float v3 = siluT(ha[mt][k][3]) * hb[mt][k][3];
            ha[mt][k][0] = v0; ha[mt][k][1] = v1; ha[mt][k][2] = v2; ha[mt][k][3] = v3;
            nfLo |= !(isfinite(v0) && isfinite(v1));
            nfHi |= !(isfinite(v2) && isfinite(v3));
          }
          anyBad |= ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi);
        }
        if (__any_sync(~0u, anyBad) && lane == 0 && ovf) atomicExch(ovf, 1u);

        uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
        uint8_t* sH_p = sg + G::OFF_SH;
        uint16_t* sSfH16 = reinterpret_cast<uint16_t*>(sg + G::OFF_SFH);
        const int ch = subJ * 2 + wn;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int rl0 = wm * RM + mt * 16 + g, rl1 = rl0 + 8;
          const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
          auto storeHRow = [&](int rl, int sub, bool liveRow) {
            uint32_t c0, b01_0, b23_0, c1, b01_1, b23_1;
            h16QuantMma16(ha[mt][0][sub], ha[mt][0][sub + 1], ha[mt][1][sub], ha[mt][1][sub + 1],
                          t, liveRow, c0, b01_0, b23_0);
            h16QuantMma16(ha[mt][2][sub], ha[mt][2][sub + 1], ha[mt][3][sub], ha[mt][3][sub + 1],
                          t, liveRow, c1, b01_1, b23_1);
            if (t == 0) {
              sSfH16[rl * 4 + ch] = (uint16_t)(c0 | (c1 << 8));
            }
            const uint32_t word32 = transpose4x4Bytes(b01_0, b23_0, b01_1, b23_1, lane, t);
            const int sw = ((ch ^ ((rl >> 1) & 3)) << 4) + (t << 2);
            *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw) = word32;
          };
          storeHRow(rl0, 0, gr0 < rows);
          storeHRow(rl1, 2, gr1 < rows);
        }
      }
    }

    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    };
    pairBar();

    uint32_t hReg[2][MT][4];
    uint2 sH_sf[MT];
    {
      const uint32_t sH_u = sbase + (uint32_t)G::OFF_SH;
      const uint32_t sfHBase = sbase + (uint32_t)G::OFF_SFH;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t addr = sfHBase + (uint32_t)((rA_sf + mt * 16) * 8);
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sH_sf[mt].x), "=r"(sH_sf[mt].y) : "r"(addr) : "memory");
        ldsm4(hReg[0][mt], sH_u + offA(mt, 0));
        ldsm4(hReg[1][mt], sH_u + offA(mt, 1));
      }
    }
    pairBar();

#pragma unroll
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      int s;
      stepWaitPrefetch(s);
      const uint32_t wT = sbase + (uint32_t)(s * W_STG);
      const uint2* sf2Base = sfW2 + (size_t)j * C + wt * 128 + wn * 64 + g;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint2 sf2_0 = __ldg(sf2Base + (2 * p + 0) * 8);
        const uint2 sf2_1 = __ldg(sf2Base + (2 * p + 1) * 8);
        const int nt0 = wt * 8 + 2 * p;
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(wn * 64 + p * 16, 0));
        ldsm4(b1, wT + offB(wn * 64 + p * 16, 1));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_nvfp4(acc[mt][nt0],     hReg[0][mt], b0[0], b0[1], sH_sf[mt].x, sf2_0.x);
          mma_nvfp4(acc[mt][nt0 + 1], hReg[0][mt], b0[2], b0[3], sH_sf[mt].x, sf2_1.x);
          mma_nvfp4(acc[mt][nt0],     hReg[1][mt], b1[0], b1[1], sH_sf[mt].y, sf2_0.y);
          mma_nvfp4(acc[mt][nt0 + 1], hReg[1][mt], b1[2], b1[3], sH_sf[mt].y, sf2_1.y);
        }
      }
      stepRelease(s);
    }
  }

  // ---- Residual Epilogue (Ys in dead sW [0..16,384)) ----
  __syncthreads();
  {
    uint8_t* sg = smraw + ((512u - (su(smraw) & 511u)) & 511u);
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const size_t row0 = (size_t)blockIdx.x * BM;
    float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
    bool bad = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int ntBase = wt * 8 + q * 4;
          const int colBase = wt * 128 + wn * 64 + q * 32;
#pragma unroll
          for (int e8 = 0; e8 < 4; ++e8) {
            const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
            *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[mt][ntBase + e8][0], acc[mt][ntBase + e8][1]);
            *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[mt][ntBase + e8][2], acc[mt][ntBase + e8][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
            const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
            const size_t row = row0 + (size_t)(wm * RM + mt * 16 + rl);
            if (row < rows) {
              const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
              uint2* dp = reinterpret_cast<uint2*>(dst + row * (size_t)C + colBase + cl);
              const uint2 cur = *dp;
              const float2 f0 = ldP16x2(&cur.x);
              const float2 f1 = ldP16x2(&cur.y);
              const P162 o0 = f2p(f0.x + a4.x, f0.y + a4.y);
              const P162 o1 = f2p(f1.x + a4.z, f1.y + a4.w);
              uint2 out2;
              memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
              bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
              *dp = out2;
            }
          }
          __syncwarp();
        }
      }
    }
    if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  }
#else
  (void)tmW1; (void)tmW2; (void)sfW1; (void)sfW2; (void)x; (void)dst;
  (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}

// ============================================================================
// HOST ENTRY POINTS
// ============================================================================
struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    active = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
  }
  ~RelaxedCaptureGuard() {
    if (active) (void)cudaThreadExchangeStreamCaptureMode(&prev);
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

static lf_tu::TmaEncodeFn tryTmaEncoder() {
  static const lf_tu::TmaEncodeFn fn = []() -> lf_tu::TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<lf_tu::TmaEncodeFn>(p);
  }();
  return fn;
}

static bool encode2D_sw64(CUtensorMap* m, const void* p, int rowBytes, int rows, uint32_t boxB, uint32_t boxR) {
  if (!m || !p || (((uintptr_t)p) & 15u) != 0 || rowBytes <= 0 || (rowBytes & 15) != 0 || rows <= 0) {
    return false;
  }
  auto fn = tryTmaEncoder();
  if (!fn) return false;
  const cuuint64_t dim[2] = {(uint64_t)rowBytes, (uint64_t)rows}, st[1] = {(uint64_t)rowBytes};
  const cuuint32_t box[2] = {boxB, boxR}, es[2] = {1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

int readyMask() {
  RelaxedCaptureGuard capGuard;
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, nv4w12ProbeK) != cudaSuccess ||
      p.maxThreadsPerBlock != 32 ||
      (p.ptxVersion != 120 && p.ptxVersion != 121)) {
    (void)cudaGetLastError();
    return 0;
  }
  if (!tryTmaEncoder()) return 0;
  auto prep = [](auto k, size_t bytes) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) == cudaSuccess &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess) {
      return true;
    }
    (void)cudaGetLastError();
    return false;
  };
  int mask = 0;
  if (prep(nv4WideUpSwiglu12K<4>, SMEM_2P) && prep(nv4WideDownRes12K<128, 4>, SMEM_2P)) {
    mask |= TWO_PASS_BIT;
  }
  if (prep(nv4Wide1Pass256K, SMEM_1P_256)) {
    mask |= ONE_PASS_256_BIT;
  }
  return mask;
}

bool ready() {
  return readyMask() == (TWO_PASS_BIT | ONE_PASS_256_BIT);
}

void packWeights(const half* W1, const half* W2,
                 uint8_t* w1_4, uint2* sf1, uint8_t* w2_4, uint2* sf2,
                 int C, int I, unsigned* ovf, cudaStream_t stream) {
  if (!supportedC(C) || I <= 0 || (I % 64) != 0) return;
  const int Cp = padK128(C);
  const int Ip = padK128(I);
  const int Np2 = Cp;
  const size_t n1 = (size_t)(2 * I) * (size_t)(Cp / 128);
  const size_t n2 = (size_t)Np2 * (size_t)(Ip / 128);
  packW1_NV4K<<<(unsigned)((n1 + 255) / 256), 256, 0, stream>>>(W1, w1_4, sf1, C, Cp, I, ovf);
  packW2_NV4K<<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_4, sf2, I, Ip, C, Np2, ovf);
}

static bool overlapCheck(const float* x, float* dst, size_t rows, int C) {
  if (x == dst) return true;
  if (rows > SIZE_MAX / ((size_t)C * sizeof(P16))) return false;
  const size_t bytes = rows * (size_t)C * sizeof(P16);
  const uintptr_t x0 = reinterpret_cast<uintptr_t>(x), x1 = x0 + bytes;
  const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst), d1 = d0 + bytes;
  return !(x1 < x0 || d1 < d0 || (x0 < d1 && d0 < x1));
}

bool launch1P256(const float* x, float* dst, const float* lnScale, const float* lnOffset,
                 const uint8_t* w1_4, const uint2* sf1, const uint8_t* w2_4, const uint2* sf2,
                 size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  if (rows == 0 || rows > SIZE_MAX - 127u || I <= 0 || (I % 128) != 0 || I > INT_MAX / 2) return false;
  if (!x || !dst || !lnScale || !lnOffset || !w1_4 || !sf1 || !w2_4 || !sf2) return false;
  if ((((uintptr_t)x | (uintptr_t)dst | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;
  if (!overlapCheck(x, dst, rows, 256)) return false;
  const size_t blocks = (rows + 127u) / 128u;
  if (blocks > (size_t)UINT32_MAX) return false;
  CUtensorMap tmW1, tmW2;
  if (!encode2D_sw64(&tmW1, w1_4, 128, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_4, I / 2, 256, 64u, 128u)) {
    return false;
  }
  const P16* xp = reinterpret_cast<const P16*>(x);
  P16* dp = reinterpret_cast<P16*>(dst);
  nv4Wide1Pass256K<<<(unsigned)blocks, 256, SMEM_1P_256, stream>>>(
      tmW1, tmW2, sf1, sf2, xp, dp, lnScale, lnOffset, rows, I, ovf);
  return true;
}

bool launch2P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_4, const uint2* sf1, const uint8_t* w2_4, const uint2* sf2,
              uint8_t* X4, uint2* sfX, uint8_t* G4, uint2* sfG,
              size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  if (rows == 0 || chunkRows == 0 || !supportedC(C) || I <= 0 || (I % 64) != 0 || I > (INT_MAX - 127) / 2) {
    return false;
  }
  if (!x || !dst || !lnScale || !lnOffset || !w1_4 || !sf1 || !w2_4 || !sf2 || !X4 || !sfX || !G4 || !sfG) {
    return false;
  }
  if ((((uintptr_t)x | (uintptr_t)dst | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;
  if (!overlapCheck(x, dst, rows, C)) return false;

  const size_t fullR = std::min(rows, chunkRows);
  const size_t tailR = rows % chunkRows;
  if (fullR > (size_t)(INT_MAX - 127)) return false;

  const int Cp = padK128(C);
  const int Ip = padK128(I);
  const int Np1 = 2 * I;
  const int Np2 = Cp;
  const int gridNUp = I / 64;
  const int gridNDn = Cp / 128;
  const size_t maxTilesM = (fullR + 127u) / 128u;
  if (maxTilesM > (size_t)UINT32_MAX / (size_t)std::max(gridNUp, gridNDn)) return false;

  CUtensorMap tmW1, tmW2;
  if (!encode2D_sw64(&tmW1, w1_4, Cp / 2, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_4, Ip / 2, C, 64u, 128u)) {
    return false;
  }

  CUtensorMap tmXFull{}, tmGFull{}, tmXTail{}, tmGTail{};
  if (!encode2D_sw64(&tmXFull, X4, Cp / 2, (int)fullR, 64u, 128u) ||
      !encode2D_sw64(&tmGFull, G4, Ip / 2, (int)fullR, 64u, 128u)) {
    return false;
  }
  if (tailR > 0 && tailR != fullR) {
    if (!encode2D_sw64(&tmXTail, X4, Cp / 2, (int)tailR, 64u, 128u) ||
        !encode2D_sw64(&tmGTail, G4, Ip / 2, (int)tailR, 64u, 128u)) {
      return false;
    }
  }

  const P16* xBase = reinterpret_cast<const P16*>(x);
  P16* dBase = reinterpret_cast<P16*>(dst);

  for (size_t r0 = 0; r0 < rows; r0 += chunkRows) {
    const int r = (int)std::min(chunkRows, rows - r0);
    const int rp = (r + 127) & ~127;
    const CUtensorMap& tmX = ((size_t)r == fullR) ? tmXFull : tmXTail;
    const CUtensorMap& tmG = ((size_t)r == fullR) ? tmGFull : tmGTail;
    const P16* xr = xBase + r0 * (size_t)C;
    P16* dr = dBase + r0 * (size_t)C;

    const unsigned lnGrid = (unsigned)((rp + 7) / 8);
    if (C == 256)      lnH16Quant4K<256><<<lnGrid, 256, 0, stream>>>(xr, X4, sfX, lnScale, lnOffset, r, rp, ovf);
    else if (C == 320) lnH16Quant4K<320><<<lnGrid, 256, 0, stream>>>(xr, X4, sfX, lnScale, lnOffset, r, rp, ovf);
    else if (C == 384) lnH16Quant4K<384><<<lnGrid, 256, 0, stream>>>(xr, X4, sfX, lnScale, lnOffset, r, rp, ovf);
    else if (C == 448) lnH16Quant4K<448><<<lnGrid, 256, 0, stream>>>(xr, X4, sfX, lnScale, lnOffset, r, rp, ovf);
    else               lnH16Quant4K<512><<<lnGrid, 256, 0, stream>>>(xr, X4, sfX, lnScale, lnOffset, r, rp, ovf);

    const unsigned gridUp = (unsigned)((rp / 128) * gridNUp);
    nv4WideUpSwiglu12K<4><<<gridUp, 128, SMEM_2P, stream>>>(
        tmX, tmW1, sfX, sf1, G4, sfG, r, I, Ip, C, Cp, rp, Np1, ovf);

    const unsigned gridDn = (unsigned)((rp / 128) * gridNDn);
    nv4WideDownRes12K<128, 4><<<gridDn, 128, SMEM_2P, stream>>>(
        tmG, tmW2, sfG, sf2, dr, r, C, I, Ip, rp, Np2, ovf);
  }
  return true;
}

}  // namespace nv4w12
#endif
