// The four pieces of RFD4-Proteina that cuda/ does not already have: RMSNorm, its adaptive LayerNorm,
// its output scale, and a SwiGLU whose two halves are the other way round.
//
// Everything else is reused - `gemm`/`linear` (ef2/src/ops.cuh, af3/src/common.cuh),
// `layerNorm` for the pair track's LayerNorms, `flashGrid` for the attention.
#pragma once
#include "../../af3/src/kshard.h"
#include <set>
#include <cuda_fp8.h>
#include "../../ef2/src/ops.cuh"

#ifndef LF_RFD4P_FUSE_RECYCLE_INIT
#define LF_RFD4P_FUSE_RECYCLE_INIT 1
#endif

#ifndef LF_RFD4P_PAIR_BIAS_TILE
#define LF_RFD4P_PAIR_BIAS_TILE 1
#endif

// Optional pair-bias tile targets by compute capability. Bits 1, 2, 4 and 8 select
// 8.0/8.6/8.7, 8.9, 10.0 and 12.0/12.1 respectively. With the master switch
// enabled, 9.0 always uses the tile, including the plain compute_90 PTX pass.
#ifndef LF_RFD4P_PAIR_BIAS_TILE_EXT
#define LF_RFD4P_PAIR_BIAS_TILE_EXT 0
#endif

// Only a single listed token expands to a comma followed by 1.
#define LF_RFD4P_PBT_0_OK , 1
#define LF_RFD4P_PBT_1_OK , 1
#define LF_RFD4P_PBT_2_OK , 1
#define LF_RFD4P_PBT_3_OK , 1
#define LF_RFD4P_PBT_4_OK , 1
#define LF_RFD4P_PBT_5_OK , 1
#define LF_RFD4P_PBT_6_OK , 1
#define LF_RFD4P_PBT_7_OK , 1
#define LF_RFD4P_PBT_8_OK , 1
#define LF_RFD4P_PBT_9_OK , 1
#define LF_RFD4P_PBT_10_OK , 1
#define LF_RFD4P_PBT_11_OK , 1
#define LF_RFD4P_PBT_12_OK , 1
#define LF_RFD4P_PBT_13_OK , 1
#define LF_RFD4P_PBT_14_OK , 1
#define LF_RFD4P_PBT_15_OK , 1
#define LF_RFD4P_PBT_SECOND(a, b, ...) b
#define LF_RFD4P_PBT_CHECK(...) LF_RFD4P_PBT_SECOND(__VA_ARGS__, 0, 0)
#define LF_RFD4P_PBT_VALID_(n) LF_RFD4P_PBT_CHECK(LF_RFD4P_PBT_##n##_OK)
#define LF_RFD4P_PBT_VALID(n) LF_RFD4P_PBT_VALID_(n)
#if !LF_RFD4P_PBT_VALID(LF_RFD4P_PAIR_BIAS_TILE_EXT)
#error "LF_RFD4P_PAIR_BIAS_TILE_EXT must be a single decimal value from 0 to 15"
#endif
#undef LF_RFD4P_PBT_VALID
#undef LF_RFD4P_PBT_VALID_
#undef LF_RFD4P_PBT_CHECK
#undef LF_RFD4P_PBT_SECOND
#undef LF_RFD4P_PBT_0_OK
#undef LF_RFD4P_PBT_1_OK
#undef LF_RFD4P_PBT_2_OK
#undef LF_RFD4P_PBT_3_OK
#undef LF_RFD4P_PBT_4_OK
#undef LF_RFD4P_PBT_5_OK
#undef LF_RFD4P_PBT_6_OK
#undef LF_RFD4P_PBT_7_OK
#undef LF_RFD4P_PBT_8_OK
#undef LF_RFD4P_PBT_9_OK
#undef LF_RFD4P_PBT_10_OK
#undef LF_RFD4P_PBT_11_OK
#undef LF_RFD4P_PBT_12_OK
#undef LF_RFD4P_PBT_13_OK
#undef LF_RFD4P_PBT_14_OK
#undef LF_RFD4P_PBT_15_OK

#ifndef LF_RFD4P_GRAPH80
#define LF_RFD4P_GRAPH80 1
#endif

namespace rfd4p {

// The compute type for the two GEMMs this port issues directly (the triangle's contraction and the
// insertion head). `linear()` reads `F32_TF32` itself; these have to ask.
//
// 🔴 TF32 IS NOT f32 AND THE ORACLE BOUND MOVES WITH IT. Ten mantissa bits against twenty-three, so a
// trunk that reads 6e-7 under --f32 reads ~1e-3 on the default path. That is the reason --f32 stays for
// the parity gate's exact reference arm, while the default fast path is held to a looser bar.
// Four consecutive values, loaded and stored at their natural width.
__device__ __forceinline__ float4 quad4(const float* p) { return *(const float4*)p; }
__device__ __forceinline__ float4 quad4(const __half* p) {
  const __half2* h = (const __half2*)p;
  const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(float* p, float4 v) { *(float4*)p = v; }
__device__ __forceinline__ void store4(__half* p, float4 v) {
  __half2* h = (__half2*)p;
  h[0] = __floats2half2_rn(v.x, v.y);
  h[1] = __floats2half2_rn(v.z, v.w);
}
// (four e4m3 in one 32-bit store: the FP8 pair transition's LayerNorm - fp8.cuh)
__device__ __forceinline__ void store4(__nv_fp8_e4m3* p, float4 v) {
  const __nv_fp8x2_e4m3 lo(make_float2(v.x, v.y)), hi(make_float2(v.z, v.w));
  *(uint32_t*)p = (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}

// Four values a thread from either an f32 or a half source.
__device__ __forceinline__ float4 quad(const float4* p, size_t i) { return p[i]; }
__device__ __forceinline__ float4 quad(const __half2* p, size_t i) {
  const float2 a = __half22float2(p[2 * i]), b = __half22float2(p[2 * i + 1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

inline cublasComputeType_t computeType() {
  return F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
}

// ---------------------------------------------------------------- RMSNorm
//
// 🔴 NOT LayerNorm WITH THE MEAN LEFT IN. `rmsnorm_torch` divides by sqrt(mean(x^2) + eps) and never
// centres, so it is `ops.cuh`'s `layerNormRegK` with the mean reduction deleted - the register staging
// and the C/32 unroll are that kernel's. `scale` may be null (the adaptive LN normalises without one).
template <int MAX_K, bool EXACT, class TY = float>
__global__ void __launch_bounds__(256, (MAX_K <= 16 && EXACT) ? 4 : 2)
rmsNormRegK(const float* __restrict__ x, TY* __restrict__ y, size_t rows, int C,
            const float* __restrict__ scale, float eps, int ldx, int ldy)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * ldx;
  TY* yr = y + row * ldy;
  float xv[MAX_K];
  float v = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    float val = (EXACT || c < C) ? __ldg(xr + c) : 0.f;
    xv[k] = val;
    v += val * val;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / (float)C + eps);
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    if (EXACT || c < C) {
      float r = xv[k] * inv;
      if (scale) r *= __ldg(scale + c);
      if constexpr (std::is_same_v<TY, half>) yr[c] = __float2half(r);
      else yr[c] = r;
    }
  }
}
#else
;
#endif

// 🔴 ef2's `layerNorm` AND THIS FILE'S `rmsNorm` BOTH TAKE A float INPUT, which is the one thing
// standing between the pair tensor and half. These are the same register kernels with the input type
// templated: the reduction and the arithmetic stay f32, only the loads narrow.
template <int MAX_K, class TI, class TO>
__global__ void __launch_bounds__(256, 2)
layerNormInK(const TI* __restrict__ x, TO* __restrict__ y, size_t rows, int C,
             const float* __restrict__ scale, const float* __restrict__ offset, float eps)
#if LF_OWN(3)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const TI* xr = x + row * C;
  float xv[MAX_K], s = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    xv[k] = (float)xr[k * 32 + lane];
    s += xv[k];
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s / (float)C;
  float v = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) { const float d = xv[k] - mean; v += d * d; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  TO* yr = y + row * C;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const int c = k * 32 + lane;
    float r = (xv[k] - mean) * inv;
    if (scale) r *= __ldg(scale + c);
    if (offset) r += __ldg(offset + c);
    yr[c] = (TO)r;
  }
}
#else
;
#endif

template <int MAX_K, class TI, class TO>
__global__ void __launch_bounds__(256, 2)
rmsNormInK(const TI* __restrict__ x, TO* __restrict__ y, size_t rows, int C,
           const float* __restrict__ scale, float eps)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const TI* xr = x + row * C;
  float xv[MAX_K], v = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    xv[k] = (float)xr[k * 32 + lane];
    v += xv[k] * xv[k];
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  TO* yr = y + row * C;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const int c = k * 32 + lane;
    float r = xv[k] * inv;
    if (scale) r *= __ldg(scale + c);
    yr[c] = (TO)r;
  }
}
#else
;
#endif

template <class TI, class TO>
__global__ void layerNormInGenericK(const TI* __restrict__ x, TO* __restrict__ y, size_t rows, int C,
                                    const float* __restrict__ scale, const float* __restrict__ offset,
                                    float eps)
#if LF_OWN(0)
{
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const TI* xr = x + row * C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += (float)xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s / (float)C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float d = (float)xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  TO* yr = y + row * C;
  for (int c = lane; c < C; c += 32) {
    float r = ((float)xr[c] - mean) * inv;
    if (scale) r *= __ldg(scale + c);
    if (offset) r += __ldg(offset + c);
    yr[c] = (TO)r;
  }
}
#else
;
#endif

template <class TI, class TO>
__global__ void rmsNormInGenericK(const TI* __restrict__ x, TO* __restrict__ y, size_t rows, int C,
                                  const float* __restrict__ scale, float eps)
#if LF_OWN(0)
{
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const TI* xr = x + row * C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { const float xv = (float)xr[c]; v += xv * xv; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  TO* yr = y + row * C;
  for (int c = lane; c < C; c += 32) {
    float r = (float)xr[c] * inv;
    if (scale) r *= __ldg(scale + c);
    yr[c] = (TO)r;
  }
}
#else
;
#endif

// Dispatch on the width; fast register kernels for common widths and a generic warp fallback for any C.
#if LF_RFD4P_GRAPH80
// 16 lanes/row (half-warp), 16 rows/CTA: 3x uint4 LDG.128 (half) -> 6x float4 STG.128 (float) for C=384.
__global__ void __launch_bounds__(256, 4)
rmsNormIn80K(const __half* __restrict__ x, float* __restrict__ y, size_t rows,
             const float* __restrict__ scale, float eps)
#if LF_OWN(0)
{
  constexpr int C = 384;
  const int sw = threadIdx.x >> 4;
  const int lane = threadIdx.x & 15;
  const unsigned halfMask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;
  const size_t row = (size_t)blockIdx.x * 16 + sw;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * C);
  float4* yr = reinterpret_cast<float4*>(y + row * C);
  uint4 xv[3];
  float v = 0.f;
  #pragma unroll
  for (int q = 0; q < 3; ++q) {
    const uint4 u = __ldg(xr + q * 16 + lane);
    xv[q] = u;
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    v += (f0.x * f0.x + f0.y * f0.y) + (f1.x * f1.x + f1.y * f1.y) +
         (f2.x * f2.x + f2.y * f2.y) + (f3.x * f3.x + f3.y * f3.y);
  }
  #pragma unroll
  for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(halfMask, v, o);
  const float inv = rsqrtf(v * (1.f / 384.f) + eps);
  #pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int idxF4 = (q * 16 + lane) * 2;
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv[q].x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv[q].y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv[q].z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv[q].w));
    float4 o0 = make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    float4 o1 = make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
    if (scale) {
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(scale) + idxF4);
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(scale) + idxF4 + 1);
      o0.x *= s0.x; o0.y *= s0.y; o0.z *= s0.z; o0.w *= s0.w;
      o1.x *= s1.x; o1.y *= s1.y; o1.z *= s1.z; o1.w *= s1.w;
    }
    yr[idxF4] = o0;
    yr[idxF4 + 1] = o1;
  }
}
#else
;
#endif
#endif

#define RFD4P_NORM_IN(NAME, KERNEL, GENERIC, ARGS)                                               \
  template <class TI, class TO>                                                                  \
  inline void NAME(const TI* x, TO* y, size_t rows, int C, const float* scale,                   \
                   const float* offset, float eps = 1e-5f) {                                     \
    const unsigned b = blocks(rows * 32, 256);                                                   \
    (void)offset;                                                                                \
    switch (C) {                                                                                 \
      case 768: KERNEL<24, TI, TO><<<b, 256, 0, STREAM>>> ARGS; return;                          \
      case 384: KERNEL<12, TI, TO><<<b, 256, 0, STREAM>>> ARGS; return;                          \
      case 256: KERNEL<8, TI, TO><<<b, 256, 0, STREAM>>> ARGS; return;                           \
      default: GENERIC<TI, TO><<<b, 256, 0, STREAM>>> ARGS; return;                              \
    }                                                                                            \
  }
RFD4P_NORM_IN(layerNormIn, layerNormInK, layerNormInGenericK, (x, y, rows, C, scale, offset, eps))
#if LF_RFD4P_GRAPH80
template <class TI, class TO>
inline void rmsNormIn(const TI* x, TO* y, size_t rows, int C, const float* scale,
                      const float* offset, float eps = 1e-5f) {
  (void)offset;
  if constexpr (std::is_same_v<TI, __half> && std::is_same_v<TO, float>) {
    if (C == 384 && rows > 0 && ((((uintptr_t)x | (uintptr_t)y | (uintptr_t)scale) & 15) == 0)) {
      rmsNormIn80K<<<blocks(rows, 16), 256, 0, STREAM>>>(x, y, rows, scale, eps);
      return;
    }
  }
  const unsigned b = blocks(rows * 32, 256);
  switch (C) {
    case 768: rmsNormInK<24, TI, TO><<<b, 256, 0, STREAM>>>(x, y, rows, C, scale, eps); return;
    case 384: rmsNormInK<12, TI, TO><<<b, 256, 0, STREAM>>>(x, y, rows, C, scale, eps); return;
    case 256: rmsNormInK<8, TI, TO><<<b, 256, 0, STREAM>>>(x, y, rows, C, scale, eps); return;
    default: rmsNormInGenericK<TI, TO><<<b, 256, 0, STREAM>>>(x, y, rows, C, scale, eps); return;
  }
}
#else
RFD4P_NORM_IN(rmsNormIn, rmsNormInK, rmsNormInGenericK, (x, y, rows, C, scale, eps))
#endif
#undef RFD4P_NORM_IN

// The generic form, a warp a row, for a width the register kernel does not cover.
template <class TY = float>
__global__ void rmsNormK(const float* x, TY* y, size_t rows, int C, const float* scale, float eps,
                         int ldx, int ldy)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * ldx;
  float v = 0;
  for (int c = lane; c < C; c += 32) v += xr[c] * xr[c];
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / (float)C + eps);
  for (int c = lane; c < C; c += 32) {
    float r = xr[c] * inv;
    if (scale) r *= scale[c];
    if constexpr (std::is_same_v<TY, half>) y[row * ldy + c] = __float2half(r);
    else y[row * ldy + c] = r;
  }
}
#else
;
#endif

#if LF_RFD4P_GRAPH80
// Vectorized C=768 RMSNorm: 6x float4 LDG.128 + 6x uint2/float4 STG.
// Uses 1 warp/CTA (32 thr) for small row counts (N=128..512 -> 128..512 CTAs instead of 16..64)
// and 8 warps/CTA (256 thr) for larger grids.
template <class TY, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 1 ? 8 : 2)
rmsNormReg80K(const float* __restrict__ x, TY* __restrict__ y, size_t rows,
              const float* __restrict__ scale, float eps, int ldx, int ldy)
#if LF_OWN(0)
{
  const size_t row = (size_t)blockIdx.x * WARPS + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float4* xr = reinterpret_cast<const float4*>(x + row * ldx);
  float4 xv[6];
  float v = 0.f;
  #pragma unroll
  for (int q = 0; q < 6; ++q) {
    const float4 val = __ldg(xr + q * 32 + lane);
    xv[q] = val;
    v += (val.x * val.x + val.y * val.y) + (val.z * val.z + val.w * val.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v * (1.f / 768.f) + eps);
  #pragma unroll
  for (int q = 0; q < 6; ++q) {
    const int idx = q * 32 + lane;
    float4 r = make_float4(xv[q].x * inv, xv[q].y * inv, xv[q].z * inv, xv[q].w * inv);
    if (scale) {
      const float4 sc = __ldg(reinterpret_cast<const float4*>(scale) + idx);
      r.x *= sc.x; r.y *= sc.y; r.z *= sc.z; r.w *= sc.w;
    }
    if constexpr (std::is_same_v<TY, __half>) {
      const __half2 h0 = __floats2half2_rn(r.x, r.y);
      const __half2 h1 = __floats2half2_rn(r.z, r.w);
      uint2 out;
      out.x = *reinterpret_cast<const uint32_t*>(&h0);
      out.y = *reinterpret_cast<const uint32_t*>(&h1);
      reinterpret_cast<uint2*>(y + row * ldy)[idx] = out;
    } else {
      reinterpret_cast<float4*>(y + row * ldy)[idx] = r;
    }
  }
}
#else
;
#endif
#endif

template <class TY = float>
inline void rmsNorm(const float* x, TY* y, size_t rows, int C, const float* scale, float eps = 1e-5f,
                    int ldx = 0, int ldy = 0) {
  if (!ldx) ldx = C;
  if (!ldy) ldy = C;
#if LF_RFD4P_GRAPH80
  if (C == 768 && rows > 0 && (ldx & 3) == 0 && (ldy & 3) == 0 &&
      ((((uintptr_t)x | (uintptr_t)scale) & 15) == 0) &&
      (((uintptr_t)y & (std::is_same_v<TY, __half> ? 7 : 15)) == 0)) {
    if (rows <= 512) {
      rmsNormReg80K<TY, 1><<<(unsigned)rows, 32, 0, STREAM>>>(x, y, rows, scale, eps, ldx, ldy);
    } else {
      rmsNormReg80K<TY, 8><<<blocks(rows * 32, 256), 256, 0, STREAM>>>(x, y, rows, scale, eps, ldx, ldy);
    }
    return;
  }
#endif
  unsigned b = blocks(rows * 32, 256);
  // 768, 384, 256 and 32 are every width this model norms over, and all divide by 32.
  #define RFD4P_RMS(K) \
    if (C == (K) * 32) { rmsNormRegK<(K), true, TY><<<b, 256, 0, STREAM>>>(x, y, rows, C, scale, eps, ldx, ldy); return; }
  RFD4P_RMS(24)   // 768
  RFD4P_RMS(12)   // 384
  RFD4P_RMS(8)    // 256
  RFD4P_RMS(1)    // 32
  #undef RFD4P_RMS
  rmsNormK<TY><<<b, 256, 0, STREAM>>>(x, y, rows, C, scale, eps, ldx, ldy);
}

// ---------------------------------------------------------------- adaptive LayerNorm
//
// `out[r][d] = RMSNorm(x)[r][d] * sigmoid(gamma[cr][d]) + beta[cr][d]`, where gamma and beta are two
// linears of `RMSNorm(cond; norm_cond.weight)` and `cr` is `r` when the conditioning is per token and 0
// when one row is broadcast over every pair. A masked-off row is left at zero.
//
// 🔴 THIS IS NOT AF3's adaLN AND NOT DiT's SIX-WAY SPLIT. AF3 (af3/src/atom.cuh) packs the scale
// and shift under one `SingleCond*` family and chai-1 uses `(scale + 1) * LN(x)`; ESMFold2
// (ef2/src/atoms.cuh) takes one `(C, 6C)` matrix off `silu(c)`. RFD4-Proteina has two separate
// matrices, a sigmoid on the scale, no `+1`, and no silu - `rfproteina/nn/modules/adaptive_ln_scale.py`.
__global__ void adaLnApplyK(const float* __restrict__ normedX, const float* __restrict__ gamma,
                            const float* __restrict__ gammaBias, const float* __restrict__ beta,
                            const float* __restrict__ mask, float* __restrict__ out, size_t rows,
                            int C, bool broadcastCond)
#if LF_OWN(0)
{
  const size_t total = rows * (size_t)C;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
#if LF_RFD4P_GRAPH80
  size_t r; int c;
  if (C == 768 && total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u / 768u;
    c = (int)(u - (unsigned)r * 768u);
  } else if (total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u / (unsigned)C;
    c = (int)(u - (unsigned)r * (unsigned)C);
  } else {
    r = i / (size_t)C;
    c = (int)(i - r * (size_t)C);
  }
  if (mask && __ldg(mask + r) == 0.f) { out[i] = 0.f; return; }
  const size_t ci = (broadcastCond ? 0 : r) * (size_t)C + c;
  const float g = 1.f / (1.f + __expf(-(__ldg(gamma + ci) + (gammaBias ? __ldg(gammaBias + c) : 0.f))));
  const float nx = __ldg(normedX + i);
  out[i] = beta ? fmaf(nx, g, __ldg(beta + ci)) : nx * g;
#else
  size_t r = i / C;
  int c = (int)(i - r * C);
  if (mask && mask[r] == 0.f) { out[i] = 0.f; return; }
  size_t ci = (broadcastCond ? 0 : r) * (size_t)C + c;
  float g = 1.f / (1.f + __expf(-(gamma[ci] + (gammaBias ? gammaBias[c] : 0.f))));
  // (written as the fused operation: with the choice of beta beside it the compiler rounds the product on its own)
  out[i] = beta ? fmaf(normedX[i], g, beta[ci]) : normedX[i] * g;
#endif
}
#else
;
#endif

// `residual += x * sigmoid(gamma + bias)` - AdaptiveOutputScale AND the residual add it always feeds,
// in one pass. Keeping them apart cost two launches over [n, 768] per half-layer and a round trip
// through memory for a tensor nothing else reads.
__global__ void adaScaleAddK(const float* __restrict__ x, const float* __restrict__ gamma,
                             const float* __restrict__ bias, const float* __restrict__ mask,
                             float* __restrict__ residual, size_t rows, int C)
#if LF_OWN(0)
{
  const size_t total = rows * (size_t)C;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
#if LF_RFD4P_GRAPH80
  size_t r; int c;
  if (C == 768 && total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u / 768u;
    c = (int)(u - (unsigned)r * 768u);
  } else if (total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u / (unsigned)C;
    c = (int)(u - (unsigned)r * (unsigned)C);
  } else {
    r = i / (size_t)C;
    c = (int)(i - r * (size_t)C);
  }
  if (mask && __ldg(mask + r) == 0.f) return;
  const float g = __ldg(gamma + i) + (bias ? __ldg(bias + c) : 0.f);
  residual[i] += __ldg(x + i) * (1.f / (1.f + __expf(-g)));
#else
  if (mask && mask[i / C] == 0.f) return;
  const float g = gamma[i] + (bias ? bias[i % C] : 0.f);
  residual[i] += x[i] * (1.f / (1.f + __expf(-g)));
#endif
}
#else
;
#endif

// ---------------------------------------------------------------- SwiGLU
//
// The same, with one broadcast gamma row - the decoder's conditioning is constant across tokens.
__global__ void adaScaleAddBroadcastK(const float* __restrict__ x, const float* __restrict__ gamma,
                                      const float* __restrict__ mask, float* __restrict__ residual,
                                      size_t rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C) return;
  size_t r = i / C;
  if (mask && mask[r] == 0.f) return;
  residual[i] += x[i] * (1.f / (1.f + __expf(-gamma[i - r * C])));
}
#else
;
#endif

// 🔴 THE HALVES ARE THE OTHER WAY ROUND FROM `ops.cuh`'s `swigluK`, WHICH IS `silu(a) * b`. RFD4's
// `swish_linear.0.weight` is `[2 * inner, dim]` chunked into `(xPart, gates)`, and the product is
// `silu(gates) * xPart` - the silu is on the SECOND half (`seq_transition_af3.py`). Reusing the other
// kernel returns a tensor of the right shape and magnitude and the wrong answer.
template <class T>
__global__ void swiGluSecondK(const T* __restrict__ wide, T* __restrict__ gated, size_t rows, int F)
#if LF_OWN(0)
{
  const size_t total = rows * (size_t)F;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
#if LF_RFD4P_GRAPH80
  size_t r; int c;
  if (F == 3072 && total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u / 3072u;
    c = (int)(u - (unsigned)r * 3072u);
  } else if (F == 512 && total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u >> 9;
    c = (int)(u & 511u);
  } else if (total <= UINT32_MAX) {
    const unsigned u = (unsigned)i;
    r = u / (unsigned)F;
    c = (int)(u - (unsigned)r * (unsigned)F);
  } else {
    r = i / (size_t)F;
    c = (int)(i - r * (size_t)F);
  }
  const T* w = wide + r * 2 * (size_t)F;
  const float xPart = (float)__ldg(w + c), gate = (float)__ldg(w + F + c);
  gated[i] = (T)((gate / (1.f + __expf(-gate))) * xPart);
#else
  size_t r = i / F;
  int c = (int)(i - r * F);
  const T* w = wide + r * 2 * (size_t)F;
  const float xPart = (float)w[c], gate = (float)w[F + c];
  gated[i] = (T)((gate / (1.f + __expf(-gate))) * xPart);
#endif
}
#else
;
#endif

// float -> T, for narrowing a token-track activation on its way into an f16 GEMM.
template <class T>
__global__ void narrowK(const float* __restrict__ x, T* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (T)x[i];
}
#else
;
#endif

// ---------------------------------------------------------------- an update and the norm after it
//
// 🔴 EVERY PAIR UPDATE WRITES z AND THEN IMMEDIATELY READS IT BACK TO NORM IT, three times: the
// hadamard write feeds the first triangle's `layer_norm_in`, each triangle's gated add feeds the
// next norm, and the last feeds the pair transition's. Fused, the row is already in registers when
// the reduction wants it and z is read once instead of twice - three fewer passes over the largest
// tensor in the port, an update.
//
// A warp a row, the row in registers, mean and variance in two butterflies - the shape of
// `layerNormInK`, with the update folded in front of it.
// 🔴 FOUR CONSECUTIVE CHANNELS A LANE, NOT ONE STRIDED BY 32. The first version of this gave each
// lane `c = k * 32 + lane`, which is what `layerNormInK` does and is fine for a norm - but the
// UPDATE in front of it then reads z, pij and the gate one element at a time, losing the
// vectorisation those kernels had on their own. Fused that way it was 40.6 -> 41.4 ms: the saved
// read of z did not cover the lost access width.
template <class TZ, class TO, int K, class FUpdate>
__device__ __forceinline__ void updateThenLn(TZ* __restrict__ z, TO* __restrict__ out,
                                             const float* __restrict__ lnW,
                                             const float* __restrict__ lnB, size_t row, int C,
                                             bool live, FUpdate update, float2* __restrict__ statsOut = nullptr) {
  const int lane = threadIdx.x & 31;
  float v[K];
  float sum = 0.f;
  #pragma unroll
  for (int q = 0; q < K / 4; ++q) {
    const int c0 = q * 128 + lane * 4;
    float4 x = quad4(z + row * C + c0);
    if (live) {
      if constexpr (std::is_same_v<decltype(update(c0)), float4>) {
        const float4 u = update(c0);
        x.x += u.x; x.y += u.y; x.z += u.z; x.w += u.w;
      } else {
        x.x += update(c0);
        x.y += update(c0 + 1);
        x.z += update(c0 + 2);
        x.w += update(c0 + 3);
      }
      store4(z + row * C + c0, x);
      // RAW triIn reads the rounded z. Only its statistics need the store's half rounding.
      if constexpr (std::is_same_v<TZ, __half>) {
        if (statsOut) {
          const float2 lo = __half22float2(__floats2half2_rn(x.x, x.y));
          const float2 hi = __half22float2(__floats2half2_rn(x.z, x.w));
          x = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
      }
    }
    v[q * 4] = x.x; v[q * 4 + 1] = x.y; v[q * 4 + 2] = x.z; v[q * 4 + 3] = x.w;
    sum += x.x + x.y + x.z + x.w;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum / (float)C;
  float var = 0.f;
  #pragma unroll
  for (int k = 0; k < K; ++k) { const float d = v[k] - mean; var += d * d; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  const float inv = rsqrtf(var / (float)C + 1e-5f);
  // (`statsOut`: the next stage folds this norm into its own GEMM - triin.cuh - and wants the two scalars, not the row)
  if (statsOut && lane == 0) statsOut[row] = make_float2(mean, inv);
  if (out == nullptr) return;
  #pragma unroll
  for (int q = 0; q < K / 4; ++q) {
    const int c0 = q * 128 + lane * 4;
    float4 r;
    r.x = (v[q * 4] - mean) * inv;
    r.y = (v[q * 4 + 1] - mean) * inv;
    r.z = (v[q * 4 + 2] - mean) * inv;
    r.w = (v[q * 4 + 3] - mean) * inv;
    const float4 w = lnW ? *(const float4*)(lnW + c0) : make_float4(1, 1, 1, 1);
    const float4 b = lnB ? *(const float4*)(lnB + c0) : make_float4(0, 0, 0, 0);
    r.x = r.x * w.x + b.x; r.y = r.y * w.y + b.y; r.z = r.z * w.z + b.z; r.w = r.w * w.w + b.w;
    store4(out + row * C + c0, r);
  }
}

#ifndef RFD4P_HADAMARD_VEC4
#define RFD4P_HADAMARD_VEC4 1
#endif

// `z += pij[j] * pij[i + P]` (or `pij[j] + pij[i + P]` when SUM=true), then the norm the next stage wants.
template <class TZ, class TO, int K, bool SUM = false>
__global__ void __launch_bounds__(256)
hadamardThenLnK(const float* __restrict__ pij, const float* __restrict__ pairMask,
                TZ* __restrict__ z, TO* __restrict__ out, const float* __restrict__ lnW,
                const float* __restrict__ lnB, int n, int C, float2* __restrict__ statsOut)
#if LF_OWN(5)
{
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= (size_t)n * n) return;
  const int i = (int)(row / n), j = (int)(row % n);
  const bool live = !pairMask || pairMask[row] != 0.f;
#if RFD4P_HADAMARD_VEC4
  if ((((uintptr_t)pij) & 15) == 0 && (C & 3) == 0) {
    const float* pj = pij + (size_t)j * 2 * C;
    const float* pi = pij + (size_t)i * 2 * C + C;
    updateThenLn<TZ, TO, K>(z, out, lnW, lnB, row, C, live, [&](int c0) -> float4 {
      const float4 a = __ldg(reinterpret_cast<const float4*>(pj + c0));
      const float4 b = __ldg(reinterpret_cast<const float4*>(pi + c0));
      if constexpr (SUM) return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      else return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
    }, statsOut);
    return;
  }
#endif
  updateThenLn<TZ, TO, K>(z, out, lnW, lnB, row, C, live, [&](int c) {
    const float a = pij[(size_t)j * 2 * C + c], b = pij[(size_t)i * 2 * C + C + c];
    if constexpr (SUM) { return a + b; }
    else { return a * b; }
  }, statsOut);
}
#else
;
#endif

// Generic-width pair write (`z += pij[j] * pij[i + C]` or `+` when SUM=true) for fallback widths.
template <class TZ, bool SUM = false>
__global__ void pairWriteGenericK(const float* __restrict__ pij, const float* __restrict__ pairMask,
                                  TZ* __restrict__ z, int n, int C)
#if LF_OWN(0)
{
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)n * n * C) return;
  const size_t row = idx / C;
  if (pairMask && pairMask[row] == 0.f) return;
  const int c = (int)(idx - row * C);
  const int i = (int)(row / n), j = (int)(row % n);
  const float a = pij[(size_t)j * 2 * C + c], b = pij[(size_t)i * 2 * C + C + c];
  const float d = SUM ? (a + b) : (a * b);
  z[idx] = (TZ)((float)z[idx] + d);
}
#else
;
#endif

// `z += a * gate_act(gate)` (`sigmoid` when SILU=false, `silu` when SILU=true), then the norm the next stage wants.
// `PLANE` reads the gate channel-major, which is how the short form's fused projection leaves it.
template <class TA, class TG, class TZ, class TO, int K, bool PLANE, bool SILU = false>
__global__ void __launch_bounds__(256)
gateAddThenLnK(const TA* __restrict__ a, const TG* __restrict__ gate,
               const float* __restrict__ pairMask, TZ* __restrict__ z, TO* __restrict__ out,
               const float* __restrict__ lnW, const float* __restrict__ lnB, size_t rows, int C)
#if LF_OWN(2)
{
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const bool live = !pairMask || pairMask[row] != 0.f;
  updateThenLn<TZ, TO, K>(z, out, lnW, lnB, row, C, live, [&](int c) {
    const float g = PLANE ? (float)gate[(size_t)c * rows + row] : (float)gate[row * C + c];
    const float s = 1.f / (1.f + __expf(-g));
    const float act = SILU ? (g * s) : s;
    return (float)a[row * C + c] * act;
  });
}
#else
;
#endif

template <class TA, class TG, class TZ, bool PLANE, bool SILU = false>
__global__ void gateAddGenericK(const TA* __restrict__ a, const TG* __restrict__ gate,
                                const float* __restrict__ pairMask, TZ* __restrict__ z,
                                size_t rows, int C)
#if LF_OWN(0)
{
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * (size_t)C) return;
  const size_t row = idx / C;
  if (pairMask && pairMask[row] == 0.f) return;
  const int c = (int)(idx - row * C);
  const float g = PLANE ? (float)gate[(size_t)c * rows + row] : (float)gate[idx];
  const float s = 1.f / (1.f + __expf(-g));
  const float act = SILU ? (g * s) : s;
  z[idx] = (TZ)((float)z[idx] + (float)a[idx] * act);
}
#else
;
#endif

#if LF_RFD4P_GRAPH80
__device__ __forceinline__ uint4 ldcsU4(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void stcsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// 2D SMEM-tiled hadamard/sum write + exact 2-pass LayerNorm stats (C=384, half z, out==nullptr).
// Caches TILE rows of pi and TILE rows of pj in SMEM (TILE=16 -> 48 KB, TILE=8 -> 24 KB) and
// streams z via 128-bit ld.global.cs / st.global.cs so z never evicts pij from L2.
template <int TILE, bool SUM = false>
__global__ void __launch_bounds__(256, TILE == 16 ? 3 : 4)
hadamardThenStatsTile80K(const float* __restrict__ pij, const float* __restrict__ pairMask,
                         __half* __restrict__ z, int n, float2* __restrict__ statsOut)
#if LF_OWN(0)
{
  constexpr int C = 384;
  constexpr int C4 = C / 4;
  __shared__ float4 sPi[TILE][C4];
  __shared__ float4 sPj[TILE][C4];
  const int tid = threadIdx.x;
  const int i0 = (int)blockIdx.y * TILE;
  const int j0 = (int)blockIdx.x * TILE;

  for (int idx = tid; idx < TILE * C4; idx += 256) {
    const int r = idx / C4;
    const int c4 = idx - r * C4;
    const int gi = i0 + r, gj = j0 + r;
    if (gi < n) sPi[r][c4] = __ldg(reinterpret_cast<const float4*>(pij + ((size_t)gi * 2 + 1) * C) + c4);
    if (gj < n) sPj[r][c4] = __ldg(reinterpret_cast<const float4*>(pij + (size_t)gj * (2 * C)) + c4);
  }
  __syncthreads();

  const int sw = tid >> 4;
  const int lane = tid & 15;
  const unsigned halfMask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;
  constexpr int SW_ROWS = (TILE < 16) ? (16 / TILE) : 1;
  const int dj = (TILE < 16) ? (sw & (TILE - 1)) : sw;
  const int diGroup = (TILE < 16) ? (sw / TILE) : 0;
  const int j = j0 + dj;
  if (j >= n) return;
  constexpr int I_STEPS = TILE / SW_ROWS;

  #pragma unroll 1
  for (int s = 0; s < I_STEPS; ++s) {
    const int di = diGroup * I_STEPS + s;
    const int i = i0 + di;
    if (i >= n) break;
    const size_t row = (size_t)i * n + j;
    const bool live = !pairMask || __ldg(pairMask + row) != 0.f;
    uint4* zRow = reinterpret_cast<uint4*>(z + row * C);
    uint4 zr[3];
    float sum = 0.f;
    #pragma unroll
    for (int q = 0; q < 3; ++q) {
      const int idx16 = q * 16 + lane;
      const int idxF4 = idx16 * 2;
      uint4 zv = ldcsU4(zRow + idx16);
      if (live) {
        const float4 a0 = sPj[dj][idxF4], a1 = sPj[dj][idxF4 + 1];
        const float4 b0 = sPi[di][idxF4], b1 = sPi[di][idxF4 + 1];
        float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&zv.x));
        float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&zv.y));
        float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&zv.z));
        float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&zv.w));
        if constexpr (SUM) {
          h0.x += a0.x + b0.x; h0.y += a0.y + b0.y;
          h1.x += a0.z + b0.z; h1.y += a0.w + b0.w;
          h2.x += a1.x + b1.x; h2.y += a1.y + b1.y;
          h3.x += a1.z + b1.z; h3.y += a1.w + b1.w;
        } else {
          h0.x += a0.x * b0.x; h0.y += a0.y * b0.y;
          h1.x += a0.z * b0.z; h1.y += a0.w * b0.w;
          h2.x += a1.x * b1.x; h2.y += a1.y * b1.y;
          h3.x += a1.z * b1.z; h3.y += a1.w * b1.w;
        }
        const __half2 r0 = __floats2half2_rn(h0.x, h0.y);
        const __half2 r1 = __floats2half2_rn(h1.x, h1.y);
        const __half2 r2 = __floats2half2_rn(h2.x, h2.y);
        const __half2 r3 = __floats2half2_rn(h3.x, h3.y);
        zv.x = *reinterpret_cast<const uint32_t*>(&r0);
        zv.y = *reinterpret_cast<const uint32_t*>(&r1);
        zv.z = *reinterpret_cast<const uint32_t*>(&r2);
        zv.w = *reinterpret_cast<const uint32_t*>(&r3);
        stcsU4(zRow + idx16, zv);
      }
      zr[q] = zv;
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&zv.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&zv.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&zv.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&zv.w));
      sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
    }
    #pragma unroll
    for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(halfMask, sum, o);
    const float mean = sum * (1.f / 384.f);
    float var = 0.f;
    #pragma unroll
    for (int q = 0; q < 3; ++q) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].w));
      const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
      const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
      var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3) + (d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7);
    }
    #pragma unroll
    for (int o = 8; o; o >>= 1) var += __shfl_xor_sync(halfMask, var, o);
    if (lane == 0) statsOut[row] = make_float2(mean, rsqrtf(var * (1.f / 384.f) + 1e-5f));
  }
}
#else
;
#endif

// Short-chain (n < 192) L2-friendly 1x16 SMEM-pi kernel: keeps z warm in L2 for triInK while
// eliminating integer division and widening z loads/stores to 128-bit uint4.
template <bool SUM = false>
__global__ void __launch_bounds__(256, 4)
hadamardThenStatsRow80K(const float* __restrict__ pij, const float* __restrict__ pairMask,
                        __half* __restrict__ z, int n, float2* __restrict__ statsOut)
#if LF_OWN(0)
{
  constexpr int C = 384;
  __shared__ float4 sPi[C / 4];
  const int i = (int)blockIdx.y;
  const int tid = threadIdx.x;
  if (tid < C / 4) sPi[tid] = __ldg(reinterpret_cast<const float4*>(pij + ((size_t)i * 2 + 1) * C) + tid);
  __syncthreads();
  const int sw = tid >> 4;
  const int lane = tid & 15;
  const unsigned halfMask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;
  const int j = (int)blockIdx.x * 16 + sw;
  if (j >= n) return;
  const size_t row = (size_t)i * n + j;
  const bool live = !pairMask || __ldg(pairMask + row) != 0.f;
  const float4* pj4 = reinterpret_cast<const float4*>(pij + (size_t)j * (2 * C));
  uint4* zRow = reinterpret_cast<uint4*>(z + row * C);
  uint4 zr[3];
  float sum = 0.f;
  #pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int idx16 = q * 16 + lane;
    const int idxF4 = idx16 * 2;
    uint4 zv = zRow[idx16];
    if (live) {
      const float4 a0 = __ldg(pj4 + idxF4), a1 = __ldg(pj4 + idxF4 + 1);
      const float4 b0 = sPi[idxF4], b1 = sPi[idxF4 + 1];
      float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&zv.x));
      float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&zv.y));
      float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&zv.z));
      float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&zv.w));
      if constexpr (SUM) {
        h0.x += a0.x + b0.x; h0.y += a0.y + b0.y;
        h1.x += a0.z + b0.z; h1.y += a0.w + b0.w;
        h2.x += a1.x + b1.x; h2.y += a1.y + b1.y;
        h3.x += a1.z + b1.z; h3.y += a1.w + b1.w;
      } else {
        h0.x += a0.x * b0.x; h0.y += a0.y * b0.y;
        h1.x += a0.z * b0.z; h1.y += a0.w * b0.w;
        h2.x += a1.x * b1.x; h2.y += a1.y * b1.y;
        h3.x += a1.z * b1.z; h3.y += a1.w * b1.w;
      }
      const __half2 r0 = __floats2half2_rn(h0.x, h0.y);
      const __half2 r1 = __floats2half2_rn(h1.x, h1.y);
      const __half2 r2 = __floats2half2_rn(h2.x, h2.y);
      const __half2 r3 = __floats2half2_rn(h3.x, h3.y);
      zv.x = *reinterpret_cast<const uint32_t*>(&r0);
      zv.y = *reinterpret_cast<const uint32_t*>(&r1);
      zv.z = *reinterpret_cast<const uint32_t*>(&r2);
      zv.w = *reinterpret_cast<const uint32_t*>(&r3);
      zRow[idx16] = zv;
    }
    zr[q] = zv;
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&zv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&zv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&zv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&zv.w));
    sum += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
  }
  #pragma unroll
  for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(halfMask, sum, o);
  const float mean = sum * (1.f / 384.f);
  float var = 0.f;
  #pragma unroll
  for (int q = 0; q < 3; ++q) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&zr[q].w));
    const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3) + (d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7);
  }
  #pragma unroll
  for (int o = 8; o; o >>= 1) var += __shfl_xor_sync(halfMask, var, o);
  if (lane == 0) statsOut[row] = make_float2(mean, rsqrtf(var * (1.f / 384.f) + 1e-5f));
}
#else
;
#endif
#endif

template <class TZ, class TO, bool SUM = false>
inline void hadamardThenLn(const float* pij, const float* pairMask, TZ* z, TO* out,
                           const float* lnW, const float* lnB, int n, int C, float2* statsOut = nullptr) {
#if LF_RFD4P_GRAPH80
  if constexpr (std::is_same_v<TZ, __half>) {
    if (C == 384 && out == nullptr && statsOut != nullptr && n > 0 &&
        ((((uintptr_t)pij | (uintptr_t)z) & 15) == 0)) {
      if (n >= 384) {
        dim3 g((unsigned)((n + 15) / 16), (unsigned)((n + 15) / 16));
        hadamardThenStatsTile80K<16, SUM><<<g, 256, 0, STREAM>>>(pij, pairMask, z, n, statsOut);
      } else if (n >= 192) {
        dim3 g((unsigned)((n + 7) / 8), (unsigned)((n + 7) / 8));
        hadamardThenStatsTile80K<8, SUM><<<g, 256, 0, STREAM>>>(pij, pairMask, z, n, statsOut);
      } else {
        dim3 g((unsigned)((n + 15) / 16), (unsigned)n);
        hadamardThenStatsRow80K<SUM><<<g, 256, 0, STREAM>>>(pij, pairMask, z, n, statsOut);
      }
      return;
    }
  }
#endif
  const unsigned g = blocks((size_t)n * n * 32, 256);
  if (C == 384) hadamardThenLnK<TZ, TO, 12, SUM><<<g, 256, 0, STREAM>>>(pij, pairMask, z, out, lnW, lnB, n, C, statsOut);
  else if (C == 256) hadamardThenLnK<TZ, TO, 8, SUM><<<g, 256, 0, STREAM>>>(pij, pairMask, z, out, lnW, lnB, n, C, statsOut);
  else {
    pairWriteGenericK<TZ, SUM><<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(pij, pairMask, z, n, C);
    if (out != nullptr) layerNormIn<TZ, TO>(z, out, (size_t)n * n, C, lnW, lnB);
  }
}

template <class TA, class TG, class TZ, class TO, bool PLANE, bool SILU = false>
inline void gateAddThenLn(const TA* a, const TG* gate, const float* pairMask, TZ* z, TO* out,
                          const float* lnW, const float* lnB, size_t rows, int C) {
  const unsigned g = blocks(rows * 32, 256);
  if (C == 384) gateAddThenLnK<TA, TG, TZ, TO, 12, PLANE, SILU><<<g, 256, 0, STREAM>>>(a, gate, pairMask, z, out, lnW, lnB, rows, C);
  else if (C == 256) gateAddThenLnK<TA, TG, TZ, TO, 8, PLANE, SILU><<<g, 256, 0, STREAM>>>(a, gate, pairMask, z, out, lnW, lnB, rows, C);
  else {
    gateAddGenericK<TA, TG, TZ, PLANE, SILU><<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(a, gate, pairMask, z, rows, C);
    if (out != nullptr) layerNormIn<TZ, TO>(z, out, rows, C, lnW, lnB);
  }
}

// ---------------------------------------------------------------- the attention's pair bias
// The tail policy and both producer loops must agree with the CTA barrier and drain.
#if LF_RFD4P_PAIR_BIAS_TILE && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ == 900 || \
     ((LF_RFD4P_PAIR_BIAS_TILE_EXT & 1) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870)) || \
     ((LF_RFD4P_PAIR_BIAS_TILE_EXT & 2) && __CUDA_ARCH__ == 890) || \
     ((LF_RFD4P_PAIR_BIAS_TILE_EXT & 4) && __CUDA_ARCH__ == 1000) || \
     ((LF_RFD4P_PAIR_BIAS_TILE_EXT & 8) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)))
#define LF_RFD4P_PAIR_BIAS_TILE_ON 1
#else
#define LF_RFD4P_PAIR_BIAS_TILE_ON 0
#endif

// RMSNorm the pair row, project it to `heads` numbers, and write them in flash's bias layout - one
// kernel, eight lanes a pair (four pairs a warp), where it used to be a norm over [pairs, 384], a GEMM whose output is
// twelve columns wide, and a layout pass. The normed pair tensor was materialised (15 MB written and
// read back a layer, 84 layers a pass) for the sake of 12 numbers a row, and the GEMM that consumed
// it ran at 3.2 TFLOP/s because its N is 12.
//
// Each lane holds its slice of channels in registers, so the row is read once: the sum of squares and all
// `heads` dot products come off the same registers.
// 🔴 EIGHT LANES A PAIR, NOT THIRTY-TWO, BECAUSE THE COST IS THE REDUCTIONS AND NOT THE LOADS.
// A warp reduction is five dependent shuffles; twelve heads over a full warp is sixty of them a
// pair, and this kernel sat 4.2x off its own bandwidth with them. At eight lanes a pair the
// butterfly is three rounds, one warp carries FOUR pairs, and the same `__shfl_xor` instruction
// serves all four groups at once - twelve heads x three rounds a warp is nine shuffles a pair.
//
// Each lane holds C/8 channels, read four at a time, so a group's load is still one 128-byte line.
template <class TZ, class T, int C, int HEADS, int LANES = 8>
__global__ void __launch_bounds__(256)
pairBiasK(const TZ* __restrict__ z, const float* __restrict__ normW,
          const float* __restrict__ biasW, const float* __restrict__ pairMask, T* __restrict__ bias,
          int n, int stride, float scale)
#if LF_OWN(2)
{
  constexpr int Q = C / LANES / 4;            // float4s a lane
  const int lane = threadIdx.x & 31;
  const int group = lane / LANES, gl = lane % LANES;
  constexpr unsigned laneMask = LANES == 32 ? ~0u : ((1u << (LANES & 31)) - 1u);
  const unsigned groupMask = laneMask << (group * LANES);
#if LF_RFD4P_PAIR_BIAS_TILE_ON
  static_assert(LANES == 8, "pair bias tile uses eight lanes per pair");
  // Keep the entire CTA (and every shuffle lane) alive through the tile barrier.
  // Tail groups read pair zero; their results are never written to global memory.
  const size_t rawPair =
      (size_t)blockIdx.x * (blockDim.x / LANES) + (threadIdx.x / 32) * (32 / LANES) + group;
  const size_t pair = rawPair < (size_t)n * n ? rawPair : 0;
  // Each warp writes four pairs x eight heads: 4*head + group is bank-conflict-free.
  // The drain reads 32 consecutive pairs per head. FP32 staging is a pure bit copy.
  __shared__ float tile[HEADS][32 + 4];
#else
  const size_t pair =
      (size_t)blockIdx.x * (blockDim.x / LANES) + (threadIdx.x / 32) * (32 / LANES) + group;
  if (pair >= (size_t)n * n) return;
  const int i = (int)(pair / n), j = (int)(pair % n);
#endif

  float4 v4[Q];
  float sq = 0.f;
  const TZ* zr = z + pair * C;
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const int c0 = gl * 4 + q * LANES * 4;
    if constexpr (std::is_same_v<TZ, float>) {
      v4[q] = __ldg((const float4*)(zr + c0));
    } else {
      const __half2* h = (const __half2*)(zr + c0);
      const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
      v4[q] = make_float4(a.x, a.y, b.x, b.y);
    }
    sq += v4[q].x * v4[q].x + v4[q].y * v4[q].y + v4[q].z * v4[q].z + v4[q].w * v4[q].w;
  }
  #pragma unroll
  for (int o = LANES / 2; o; o >>= 1) sq += __shfl_xor_sync(groupMask, sq, o);
  const float inv = rsqrtf(sq / (float)C + 1e-5f);
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 w = __ldg((const float4*)(normW + gl * 4 + q * LANES * 4));
    v4[q].x *= inv * w.x; v4[q].y *= inv * w.y; v4[q].z *= inv * w.z; v4[q].w *= inv * w.w;
  }

  const bool dead = pairMask && pairMask[pair] == 0.f;
  float dot[HEADS];
  #pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    dot[h] = 0.f;
    const float* bw = biasW + h * C;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const float4 b = __ldg((const float4*)(bw + gl * 4 + q * LANES * 4));
      dot[h] += v4[q].x * b.x + v4[q].y * b.y + v4[q].z * b.z + v4[q].w * b.w;
    }
  }
  #pragma unroll
  for (int o = LANES / 2; o; o >>= 1) {
    #pragma unroll
    for (int h = 0; h < HEADS; ++h) dot[h] += __shfl_xor_sync(groupMask, dot[h], o);
  }
#ifndef LF_RFD4P_PAIR_BIAS_REG
#define LF_RFD4P_PAIR_BIAS_REG 1
#endif
  // Every lane of the group now holds every head's sum; the group's lanes share out the writes.
#if LF_RFD4P_PAIR_BIAS_REG
  #pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    if (h % LANES != gl) continue;
    const float out = dead ? -1e4f : dot[h] * scale;
#if LF_RFD4P_PAIR_BIAS_TILE_ON
    tile[h][threadIdx.x / LANES] = out;
#else
    bias[(size_t)h * n * stride + (size_t)i * stride + j] =
        std::is_same_v<T, half> ? (T)fmaxf(out, -6e4f) : (T)out;
#endif
  }
#else
  #pragma unroll
  for (int h = gl; h < HEADS; h += LANES) {
    const float out = dead ? -1e4f : dot[h] * scale;
#if LF_RFD4P_PAIR_BIAS_TILE_ON
    tile[h][threadIdx.x / LANES] = out;
#else
    bias[(size_t)h * n * stride + (size_t)i * stride + j] =
        std::is_same_v<T, half> ? (T)fmaxf(out, -6e4f) : (T)out;
#endif
  }
#endif
#if LF_RFD4P_PAIR_BIAS_TILE_ON
  __syncthreads();
  const size_t dstPair = (size_t)blockIdx.x * (blockDim.x / LANES) + lane;
  if (lane < blockDim.x / LANES && dstPair < (size_t)n * n) {
    const size_t at = (dstPair / n) * stride + dstPair % n;
    for (int h = threadIdx.x / 32; h < HEADS; h += blockDim.x / 32) {
      const float out = tile[h][lane];
      bias[(size_t)h * n * stride + at] =
          std::is_same_v<T, half> ? (T)fmaxf(out, -6e4f) : (T)out;
    }
  }
#endif
}
#else
;
#endif
#undef LF_RFD4P_PAIR_BIAS_TILE_ON

// Zero the padding columns flash reads past the chain's end whenever stride > n.
template <class T>
__global__ void biasPadK(T* __restrict__ bias, int n, int stride, int heads)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int pad = stride - n;
  if (pad <= 0 || i >= (size_t)heads * n * pad) return;
  const int h = (int)(i / ((size_t)n * pad));
  const size_t within = i - (size_t)h * n * pad;
  const int row = (int)(within / pad), col = n + (int)(within % pad);
  bias[(size_t)h * n * stride + (size_t)row * stride + col] = (T)0.f;
}
#else
;
#endif

// Generic fallback for any (C, heads), optional LayerNorm (`useLn`), optional norm bias, optional projection bias.
template <class TZ, class T>
__global__ void pairBiasGenericK(const TZ* __restrict__ z, const float* __restrict__ normW,
                                 const float* __restrict__ normB, const float* __restrict__ biasW,
                                 const float* __restrict__ biasB, const float* __restrict__ pairMask,
                                 T* __restrict__ bias, int n, int stride, int heads, int C,
                                 float scale, bool useLn)
#if LF_OWN(0)
{
  const size_t pair = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (pair >= (size_t)n * n) return;
  const int i = (int)(pair / n), j = (int)(pair % n);
  const TZ* zr = z + pair * C;
  float mean = 0.f;
  if (useLn) {
    float s = 0.f;
    for (int c = lane; c < C; c += 32) s += (float)zr[c];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    mean = s / (float)C;
  }
  float sq = 0.f;
  for (int c = lane; c < C; c += 32) {
    const float d = (float)zr[c] - mean;
    sq += d * d;
  }
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
  const float inv = rsqrtf(sq / (float)C + 1e-5f);
  const bool dead = pairMask && pairMask[pair] == 0.f;
  for (int h = 0; h < heads; ++h) {
    float dot = 0.f;
    const float* bw = biasW + (size_t)h * C;
    for (int c = lane; c < C; c += 32) {
      float nv = ((float)zr[c] - mean) * inv;
      if (normW) nv *= __ldg(normW + c);
      if (normB) nv += __ldg(normB + c);
      dot += nv * __ldg(bw + c);
    }
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
    if (lane == 0) {
      if (biasB) dot += biasB[h];
      const float out = dead ? -1e4f : dot * scale;
      bias[(size_t)h * n * stride + (size_t)i * stride + j] =
          std::is_same_v<T, half> ? (T)fmaxf(out, -6e4f) : (T)out;
    }
  }
}
#else
;
#endif

template <class TZ, class T>
inline void pairBias(const TZ* z, const std::string& normW, const std::string& biasW,
                     const float* pairMask, T* bias, int n, int stride, int heads, int C,
                     float scale, int normType = 0, const float* normB = nullptr,
                     const float* biasB = nullptr) {
  const size_t pairs = (size_t)n * n;
  const bool fastOk = (normType == 0 && normB == nullptr && biasB == nullptr);
  if (fastOk && C == 384 && heads == 12) {
    const unsigned grid = (unsigned)((pairs + 31) / 32);   // 256 threads / 8 lanes = 32 pairs a block
    pairBiasK<TZ, T, 384, 12><<<grid, 256, 0, STREAM>>>(z, W(normW), W(biasW), pairMask, bias, n,
                                                        stride, scale);
  } else if (fastOk && C == 256 && heads == 12) {
    const unsigned grid = (unsigned)((pairs + 31) / 32);
    pairBiasK<TZ, T, 256, 12><<<grid, 256, 0, STREAM>>>(z, W(normW), W(biasW), pairMask, bias, n,
                                                        stride, scale);
  } else {
    const unsigned grid = blocks(pairs * 32, 256);
    pairBiasGenericK<TZ, T><<<grid, 256, 0, STREAM>>>(
        z, hasW(normW) ? W(normW) : nullptr, normB, W(biasW), biasB, pairMask, bias, n, stride,
        heads, C, scale, normType == 1);
  }
  if (stride > n) {
    biasPadK<T><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias, n, stride, heads);
  }
}

// ---------------------------------------------------------------- small helpers
__global__ void addIntoK(float* __restrict__ y, const float* __restrict__ x, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}
#else
;
#endif
template <class T>
__global__ void addIntoTK(T* __restrict__ y, const float* __restrict__ x, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (T)((float)y[i] + x[i]);
}
#else
;
#endif

#if LF_RFD4P_FUSE_RECYCLE_INIT
// Replace addOptBias(delta), copy(init -> z), addIntoTK(z, delta). The bias addition
// used to round through an f32 store: preserve BOTH additions and their order.
// No bias means no first addition (even adding +0 would change some signed zeros).
template <class T>
__global__ void recycleInitK(const T* __restrict__ init, const float* __restrict__ delta,
                             const float* __restrict__ bias, T* __restrict__ z, size_t n, int C)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float d = delta[i];
  if (bias) {
    const size_t c = n <= UINT32_MAX ? (unsigned)i % (unsigned)C : i % (size_t)C;
    d = __fadd_rn(d, bias[c]);
  }
  const float v = __fadd_rn((float)init[i], d);
  if constexpr (std::is_same_v<T, half>) z[i] = __float2half_rn(v);
  else z[i] = v;
}
#else
;
#endif

// Same f32 operations, four independent lanes. quad4/store4 use float4 or two
// half2 accesses; store4(half*) rounds each lane once with __floats2half2_rn.
template <class T>
__global__ void recycleInit4K(const T* __restrict__ init, const float* __restrict__ delta,
                              const float* __restrict__ bias, T* __restrict__ z,
                              size_t n4, int C4)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 a = quad4(init + 4 * i);
  float4 d = quad4(delta + 4 * i);
  if (bias) {
    const size_t c = n4 <= UINT32_MAX ? (unsigned)i % (unsigned)C4 : i % (size_t)C4;
    const float4 b = quad4(bias + 4 * c);
    d.x = __fadd_rn(d.x, b.x); d.y = __fadd_rn(d.y, b.y);
    d.z = __fadd_rn(d.z, b.z); d.w = __fadd_rn(d.w, b.w);
  }
  d.x = __fadd_rn(a.x, d.x); d.y = __fadd_rn(a.y, d.y);
  d.z = __fadd_rn(a.z, d.z); d.w = __fadd_rn(a.w, d.w);
  store4(z + 4 * i, d);
}
#else
;
#endif

#if LF_RFD4P_GRAPH80
// 8 halves/thread: uint4 LDG.128 (init) + 2x float4 LDG.128 (delta) + uint4 STG.128 (z),
// preserving exact __fadd_rn rounding order and compile-time C=384 (C8=48) fast modulo.
__global__ void __launch_bounds__(256, 4)
recycleInit80K(const __half* __restrict__ init, const float* __restrict__ delta,
               const float* __restrict__ bias, __half* __restrict__ z, size_t n8, int C8)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const uint4 a = reinterpret_cast<const uint4*>(init)[i];
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
  float4 d0 = reinterpret_cast<const float4*>(delta)[2 * i];
  float4 d1 = reinterpret_cast<const float4*>(delta)[2 * i + 1];
  if (bias) {
    unsigned c8;
    if (C8 == 48 && n8 <= UINT32_MAX) c8 = (unsigned)i % 48u;
    else c8 = (unsigned)(n8 <= UINT32_MAX ? (unsigned)i % (unsigned)C8 : i % (size_t)C8);
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias) + 2 * c8);
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(bias) + 2 * c8 + 1);
    d0.x = __fadd_rn(d0.x, b0.x); d0.y = __fadd_rn(d0.y, b0.y);
    d0.z = __fadd_rn(d0.z, b0.z); d0.w = __fadd_rn(d0.w, b0.w);
    d1.x = __fadd_rn(d1.x, b1.x); d1.y = __fadd_rn(d1.y, b1.y);
    d1.z = __fadd_rn(d1.z, b1.z); d1.w = __fadd_rn(d1.w, b1.w);
  }
  const __half2 r0 = __floats2half2_rn(__fadd_rn(a0.x, d0.x), __fadd_rn(a0.y, d0.y));
  const __half2 r1 = __floats2half2_rn(__fadd_rn(a1.x, d0.z), __fadd_rn(a1.y, d0.w));
  const __half2 r2 = __floats2half2_rn(__fadd_rn(a2.x, d1.x), __fadd_rn(a2.y, d1.y));
  const __half2 r3 = __floats2half2_rn(__fadd_rn(a3.x, d1.z), __fadd_rn(a3.y, d1.w));
  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&r0);
  out.y = *reinterpret_cast<const uint32_t*>(&r1);
  out.z = *reinterpret_cast<const uint32_t*>(&r2);
  out.w = *reinterpret_cast<const uint32_t*>(&r3);
  reinterpret_cast<uint4*>(z)[i] = out;
}
#else
;
#endif
#endif

// init, delta, bias and z are disjoint live buffers; C > 0 when bias is present.
// n counts elements, not rows. No padding or vector alignment is required by the
// caller: partial quads, odd C and naturally aligned offset views use the scalar path.
template <class T>
inline void recycleInit(const T* init, const float* delta, const float* bias,
                        T* z, size_t n, int C) {
  static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>);
  if (n == 0) return;
#if LF_RFD4P_GRAPH80
  if constexpr (std::is_same_v<T, __half>) {
    if ((n & 7) == 0 && ((((uintptr_t)init | (uintptr_t)z | (uintptr_t)delta) & 15) == 0) &&
        (!bias || ((C & 7) == 0 && ((uintptr_t)bias & 15) == 0))) {
      recycleInit80K<<<blocks(n >> 3), 256, 0, STREAM>>>(init, delta, bias, z, n >> 3, C >> 3);
      return;
    }
  }
#endif
  constexpr uintptr_t align = std::is_same_v<T, float> ? 15 : 7;
  if ((n & 3) == 0 && (((uintptr_t)init | (uintptr_t)z) & align) == 0 &&
      ((uintptr_t)delta & 15) == 0 &&
      (!bias || ((C & 3) == 0 && ((uintptr_t)bias & 15) == 0))) {
    recycleInit4K<T><<<blocks(n >> 2), 256, 0, STREAM>>>(init, delta, bias, z, n >> 2, C >> 2);
  } else {
    recycleInitK<T><<<blocks(n), 256, 0, STREAM>>>(init, delta, bias, z, n, C);
  }
}
#endif

template <class T>
__global__ void widenK(const T* __restrict__ x, float* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (float)x[i];
}
#else
;
#endif
// As above, with the gate read CHANNEL-MAJOR: it comes out of the triangle's fused projection in
// plane layout, and an index is cheaper than the GEMM that producing it separately would cost.
template <class TA, class T, class TZ, bool SILU = false>
__global__ void mulSigmoidAddPlaneGateK(const TA* __restrict__ a, const T* __restrict__ gPlanes,
                                        const float* __restrict__ pairMask, TZ* __restrict__ z,
                                        size_t rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C) return;
  size_t p = i / C;
  if (pairMask && pairMask[p] == 0.f) return;
  const float g = (float)gPlanes[(size_t)(i - p * C) * rows + p];
  const float s = 1.f / (1.f + __expf(-g));
  z[i] = (TZ)((float)z[i] + (float)a[i] * (SILU ? g * s : s));
}
#else
;
#endif

// The same for the gated add. The gate stays a strided read - that is the layout the fused
// projection produces and the short form keeps - but x, z and the sigmoid go four at a time.
template <class TA4, class T>
__global__ void mulSigmoidAddPlaneGate4HK(const TA4* __restrict__ a, const T* __restrict__ gPlanes,
                                          const float* __restrict__ pairMask,
                                          __half2* __restrict__ z, size_t rows, int C4)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C4) return;
  const size_t p = i / C4;
  if (pairMask && pairMask[p] == 0.f) return;
  const int c0 = (int)(i - p * C4) * 4;
  const float4 aa = quad(a, i);
  float g[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) g[k] = (float)gPlanes[(size_t)(c0 + k) * rows + p];
  float2 lo = __half22float2(z[2 * i]), hi = __half22float2(z[2 * i + 1]);
  lo.x += aa.x / (1.f + __expf(-g[0]));
  lo.y += aa.y / (1.f + __expf(-g[1]));
  hi.x += aa.z / (1.f + __expf(-g[2]));
  hi.y += aa.w / (1.f + __expf(-g[3]));
  z[2 * i] = __floats2half2_rn(lo.x, lo.y);
  z[2 * i + 1] = __floats2half2_rn(hi.x, hi.y);
}
#else
;
#endif

template <class TA, class T, class TZ, bool SILU = false>
inline void mulSigmoidAddPlaneGate(const TA* a, const T* gPlanes, const float* pairMask, TZ* z,
                                   size_t rows, int C) {
  constexpr size_t align = std::is_same_v<TA, float> ? 15 : 7;
  if constexpr (!SILU && std::is_same_v<TZ, half>) {
    if ((C & 3) == 0 && ((uintptr_t)a & align) == 0 && ((uintptr_t)z & 7) == 0) {
      if constexpr (std::is_same_v<TA, float>) {
        mulSigmoidAddPlaneGate4HK<float4, T><<<blocks(rows * (size_t)(C >> 2)), 256, 0, STREAM>>>(
            (const float4*)a, gPlanes, pairMask, (__half2*)z, rows, C >> 2);
      } else {
        mulSigmoidAddPlaneGate4HK<__half2, T><<<blocks(rows * (size_t)(C >> 2)), 256, 0, STREAM>>>(
            (const __half2*)a, gPlanes, pairMask, (__half2*)z, rows, C >> 2);
      }
      return;
    }
  }
  mulSigmoidAddPlaneGateK<TA, T, TZ, SILU><<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(
      a, gPlanes, pairMask, z, rows, C);
}

// `x = relu(x + bias)` - the pair transition's up projection, whose bias was its own launch.
template <class T>
__global__ void biasReluK(T* __restrict__ x, const float* __restrict__ bias, size_t rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C) return;
  const float v = (float)x[i] + (bias ? bias[i % C] : 0.f);
  x[i] = (T)(v < 0.f ? 0.f : v);
}
#else
;
#endif

// 🔴 A SCALAR half KERNEL MOVES HALF THE BYTES IT COULD. One `half` a thread is a 2-byte access, and
// these tensors are tens of megabytes: `biasReluK` on [pairs, 768] measured 2.1x off its own
// bandwidth for no reason but the access width. A `half2` a thread fixes it, and the tail is handled
// by only taking this path when the row length is even.
__global__ void biasRelu2K(__half2* __restrict__ x, const float* __restrict__ bias, size_t pairs,
                           int C2)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs * (size_t)C2) return;
  const int c = (int)(i % C2);
  const float2 b = bias ? make_float2(bias[2 * c], bias[2 * c + 1]) : make_float2(0.f, 0.f);
  float2 v = __half22float2(x[i]);
  v.x += b.x;
  v.y += b.y;
  x[i] = __floats2half2_rn(v.x < 0.f ? 0.f : v.x, v.y < 0.f ? 0.f : v.y);
}
#else
;
#endif

template <class T>
inline void biasRelu(T* x, const float* bias, size_t rows, int C) {
  if constexpr (std::is_same_v<T, half>) {
    if ((C & 1) == 0 && ((uintptr_t)x & 3) == 0) {
      const size_t n2 = rows * (size_t)(C >> 1);
      biasRelu2K<<<blocks(n2), 256, 0, STREAM>>>((__half2*)x, bias, rows, C >> 1);
      return;
    }
  }
  biasReluK<T><<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(x, bias, rows, C);
}
// `z += x + bias` on the live pairs - the pair transition's down projection and its residual.
template <class TZ>
__global__ void biasAddK(const float* __restrict__ x, const float* __restrict__ bias,
                         const float* __restrict__ pairMask, TZ* __restrict__ z, size_t rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C) return;
  if (pairMask && pairMask[i / C] == 0.f) return;
  z[i] = (TZ)((float)z[i] + x[i] + (bias ? bias[i % C] : 0.f));
}
#else
;
#endif
// Four at a time. The row length divides by four everywhere this runs, so a quad never straddles
// two pairs and the mask is still one lookup a thread.
__global__ void biasAdd4K(const float4* __restrict__ x, const float* __restrict__ bias,
                          const float* __restrict__ pairMask, float4* __restrict__ z, size_t rows,
                          int C4)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C4) return;
  if (pairMask && pairMask[i / C4] == 0.f) return;
  const float4 bb = ((const float4*)bias)[i % C4], xx = x[i];
  float4 zz = z[i];
  zz.x += xx.x + bb.x; zz.y += xx.y + bb.y; zz.z += xx.z + bb.z; zz.w += xx.w + bb.w;
  z[i] = zz;
}
#else
;
#endif
// 🔴 A half z COST THE VECTORISED PATHS THAT A float z HAD, which is most of why narrowing the
// pair tensor paid 2-3% instead of the 8% its byte count promised: `biasAdd`, the hadamard write
// and the gated add all fell back to one element a thread. Four halves is one 8-byte access, the
// same shape as the float4 path beside it.
__global__ void biasAdd4HK(const float4* __restrict__ x, const float* __restrict__ bias,
                           const float* __restrict__ pairMask, __half2* __restrict__ z, size_t rows,
                           int C4)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C4) return;
  if (pairMask && pairMask[i / C4] == 0.f) return;
  const float4 bb = ((const float4*)bias)[i % C4], xx = x[i];
  float2 lo = __half22float2(z[2 * i]), hi = __half22float2(z[2 * i + 1]);
  lo.x += xx.x + bb.x; lo.y += xx.y + bb.y; hi.x += xx.z + bb.z; hi.y += xx.w + bb.w;
  z[2 * i] = __floats2half2_rn(lo.x, lo.y);
  z[2 * i + 1] = __floats2half2_rn(hi.x, hi.y);
}
#else
;
#endif

template <class TZ>
inline void biasAdd(const float* x, const float* bias, const float* pairMask, TZ* z, size_t rows,
                    int C) {
  if (bias) {
    if constexpr (std::is_same_v<TZ, half>) {
      if ((C & 3) == 0 && ((((uintptr_t)x | (uintptr_t)bias) & 15) == 0) && ((uintptr_t)z & 7) == 0) {
        biasAdd4HK<<<blocks(rows * (size_t)(C >> 2)), 256, 0, STREAM>>>(
            (const float4*)x, bias, pairMask, (__half2*)z, rows, C >> 2);
        return;
      }
    }
    if constexpr (std::is_same_v<TZ, float>) {
      if ((C & 3) == 0 && ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)bias) & 15) == 0)) {
        biasAdd4K<<<blocks(rows * (size_t)(C >> 2)), 256, 0, STREAM>>>(
            (const float4*)x, bias, pairMask, (float4*)z, rows, C >> 2);
        return;
      }
    }
  }
  biasAddK<TZ><<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(x, bias, pairMask, z, rows, C);
}
// Zero every row the mask clears; the reference zeroes a padded token's whole row at several seams.
__global__ void maskRowsK(float* __restrict__ x, const float* __restrict__ mask, size_t rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * (size_t)C && mask[i / C] == 0.f) x[i] = 0.f;
}
#else
;
#endif
// The outer product of the token mask, `pairMask[i][j] = mask[i] * mask[j]`.
__global__ void pairMaskK(const float* __restrict__ mask, float* __restrict__ out, int n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)n * n) out[i] = mask[i / n] * mask[i % n];
}
#else
;
#endif

// `Y[out][rows] = X[rows][in] * W[out][in]^T` - the projection written CHANNEL-MAJOR, which is the
// layout the triangle's contraction wants. Same arithmetic as `linear`, transposed on the way out, so
// the transpose costs nothing instead of a kernel over the whole pair tensor.
template <class T>
inline void linearPlanes(const T* X, T* Y, size_t rows, int in, int out, const std::string& w, size_t ld = 0) {
  if (lenW(w) != (size_t)in * out) {
    fprintf(stderr, "%s has %zu elements, not %d x %d\n", w.c_str(), lenW(w), in, out);
    lfExit(1);
  }
  const float one = 1.f, zero = 0.f;
  constexpr cudaDataType_t TY = std::is_same_v<T, half> ? CUDA_R_16F : CUDA_R_32F;
  const void* Wp = std::is_same_v<T, half> ? (const void*)Wh(w) : (const void*)W(w);
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)rows, out, in, &one, X, TY, in, Wp, TY, in,
                  &zero, Y, TY, (int)(ld ? ld : rows),
                  std::is_same_v<T, half> ? CUBLAS_COMPUTE_32F : computeType(),
                  CUBLAS_GEMM_DEFAULT));
}

// Add channel-major bias `b[c]` onto `planes[c * stride + p]` for `p < rows, c < C`.
template <class T>
__global__ void addPlaneBiasK(T* __restrict__ planes, const float* __restrict__ b, size_t rows,
                              size_t stride, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C) return;
  const int c = (int)(i / rows);
  const size_t p = i - (size_t)c * rows;
  const size_t idx = (size_t)c * stride + p;
  planes[idx] = (T)((float)planes[idx] + __ldg(b + c));
}
#else
;
#endif
template <class T>
inline void addPlaneBias(T* planes, const float* b, size_t rows, size_t stride, int C) {
  addPlaneBiasK<T><<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(planes, b, rows, stride, C);
}
template <class T>
__global__ void addBiasTK(T* __restrict__ y, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C) return;
  y[i] = (T)((float)y[i] + __ldg(b + (i % (size_t)C)));
}
#else
;
#endif
template <class T>
inline void addBiasT(T* y, const float* b, size_t rows, int C) {
  if constexpr (std::is_same_v<T, float>) addBias(y, b, rows, C);
  else addBiasTK<T><<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(y, b, rows, C);
}

// ---------------------------------------------------------------- channel planes

// The triangle's gating, in plane layout and in one launch: `a = aP * sigmoid(aG) * mask` and
// `b = bP * sigmoid(bG) * mask`, reading the four quarters of one fused projection and writing over
// the first and third. Replaces two sigmoid-multiplies, two mask passes and two transposes.
// The same, for the triangle's gating: two adjacent PAIRS of one channel a thread.
// (`stride2`: half the plane stride, which is past the pair count where the planes are padded - trunk.cuh)
__global__ void gatePlanes2K(__half2* __restrict__ p, const float* __restrict__ pairMask,
                             size_t pairs, int cH, size_t stride2)
#if LF_OWN(0)
{
  const size_t pairs2 = (pairs + 1) >> 1;      // (an odd pair count's last thread also gates one pad element)
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs2 * (size_t)cH) return;
  const size_t within = i % pairs2;
  i = (i / pairs2) * stride2 + within;
  float2 m = {1.f, 1.f};
  if (pairMask) {
    m.x = pairMask[2 * within];
    m.y = 2 * within + 1 < pairs ? pairMask[2 * within + 1] : 0.f;
  }
  __half2* aP = p;
  const __half2* aG = p + stride2 * (size_t)cH;
  __half2* bP = p + 2 * stride2 * (size_t)cH;
  const __half2* bG = p + 3 * stride2 * (size_t)cH;
  const float2 ap = __half22float2(aP[i]), ag = __half22float2(aG[i]);
  const float2 bp = __half22float2(bP[i]), bg = __half22float2(bG[i]);
  aP[i] = __floats2half2_rn(m.x * ap.x / (1.f + __expf(-ag.x)), m.y * ap.y / (1.f + __expf(-ag.y)));
  bP[i] = __floats2half2_rn(m.x * bp.x / (1.f + __expf(-bg.x)), m.y * bp.y / (1.f + __expf(-bg.y)));
}
#else
;
#endif

template <class T, bool SILU = false>
__global__ void gatePlanesK(T* __restrict__ p, const float* __restrict__ pairMask, size_t pairs,
                            int cH, size_t stride)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs * (size_t)cH) return;
  const float m = pairMask ? pairMask[i % pairs] : 1.f;
  i = (i / pairs) * stride + i % pairs;
  T* aP = p;
  const T* aG = p + stride * (size_t)cH;
  T* bP = p + 2 * stride * (size_t)cH;
  const T* bG = p + 3 * stride * (size_t)cH;
  const float ag = (float)aG[i], bg = (float)bG[i];
  // (the sigmoid divides rather than multiplying by a reciprocal: the published model's bytes)
  float a = m * (float)aP[i] / (1.f + __expf(-ag)), b = m * (float)bP[i] / (1.f + __expf(-bg));
  if (SILU) { a *= ag; b *= bg; }
  aP[i] = (T)a;
  bP[i] = (T)b;
}
#else
;
#endif

template <class T, bool SILU = false>
inline void gatePlanes(T* p, const float* pairMask, size_t pairs, int cH, size_t stride = 0) {
  if (stride == 0) stride = pairs;
  if constexpr (!SILU && std::is_same_v<T, half>) {
    // Two adjacent pairs share a thread, so the plane STRIDE must be even (and reach past an odd pair count) and
    // the planes aligned.
    if ((stride & 1) == 0 && stride >= ((pairs + 1) & ~(size_t)1) && ((uintptr_t)p & 3) == 0) {
      const size_t pairs2 = (pairs + 1) >> 1;
      gatePlanes2K<<<blocks(pairs2 * (size_t)cH), 256, 0, STREAM>>>((__half2*)p, pairMask, pairs, cH, stride >> 1);
      return;
    }
  }
  gatePlanesK<T, SILU><<<blocks(pairs * (size_t)cH), 256, 0, STREAM>>>(p, pairMask, pairs, cH, stride);
}

// 🔴 AND FUSING THAT TRANSPOSE INTO THE LayerNorm THAT FOLLOWS IT WAS MEASURED AND IS WORSE: 66.5 ->
// 73.4 ms. One thread a pair loops the channels, which is 10,000 threads and ~39 blocks at n = 100 -
// every load coalesced and the card two thirds idle, against `layerNormRegK`'s warp a row with the
// whole row in registers. The coalescing argument was right and the occupancy one decides it.
//
// A 32x32 tiled transpose instead, which is the part that was actually slow: the naive form reads
// `in[c * pairs + p]` with consecutive threads `pairs` apart, so its loads are one word a
// transaction. Staging a tile through shared memory makes both sides coalesced.
// The staging tile is the SOURCE's type, not float: a half tensor staged through a float tile moves
// twice the shared-memory bytes and converts every element twice for nothing.
template <class TI, class TO, int TILE = 32>
__global__ void __launch_bounds__(TILE * 8)
fromPlanesTiledK(const TI* __restrict__ in, TO* __restrict__ out, size_t pairs, int C)
#if LF_OWN(0)
{
  __shared__ TI tile[TILE][TILE + 1];
  const size_t p0 = (size_t)blockIdx.x * TILE;
  const int c0 = blockIdx.y * TILE;
  for (int r = threadIdx.y; r < TILE; r += blockDim.y) {
    const int c = c0 + r;
    const size_t p = p0 + threadIdx.x;
    tile[r][threadIdx.x] = (c < C && p < pairs) ? in[(size_t)c * pairs + p] : (TI)0.f;
  }
  __syncthreads();
  for (int r = threadIdx.y; r < TILE; r += blockDim.y) {
    const size_t p = p0 + r;
    const int c = c0 + threadIdx.x;
    if (c < C && p < pairs) out[p * C + c] = (TO)(float)tile[threadIdx.x][r];
  }
}
#else
;
#endif
template <class TI, class TO>
inline void fromPlanes(const TI* in, TO* out, size_t pairs, int C) {
  dim3 grid((unsigned)((pairs + 31) / 32), (unsigned)((C + 31) / 32));
  fromPlanesTiledK<TI, TO, 32><<<grid, dim3(32, 8), 0, STREAM>>>(in, out, pairs, C);
}

// ---------------------------------------------------------------- attention packing
//
// flash reads one `[position][q | k | v | gate]` row of `4W`. q and k are written there already, normed
// straight out of the `to_qkv` projection by two strided `rmsNorm`s; this puts v (still in that
// projection, at its third `W`) and the gate beside them.
// `src` is the fused [q | k | v | g] projection, one row of `4 * W` a token; q and k are either
// already normed into `qkvg` or copied by `packQKK`. Both `packQKK` and `packVGK` hardcode the `4 * W`
// fused stride (it used to be 3W when q/k/v and the gate were separate GEMMs - a mismatch reads the wrong
// token's v and still produces a full, finite attention).
// Copy Q and K without QK-norm when a checkpoint omits q_layer_norm / k_layer_norm.
template <class T>
__global__ void packQKK(const float* __restrict__ src, T* __restrict__ qkvg, size_t n, int W)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * (size_t)W) return;
  size_t pos = i / W;
  int c = (int)(i - pos * W);
  const float qq = src[pos * 4 * W + c], kk = src[pos * 4 * W + W + c];
  if constexpr (std::is_same_v<T, half>) {
    qkvg[pos * 4 * W + c] = __float2half(qq);
    qkvg[pos * 4 * W + W + c] = __float2half(kk);
  } else {
    qkvg[pos * 4 * W + c] = qq;
    qkvg[pos * 4 * W + W + c] = kk;
  }
}
#else
;
#endif

template <class T>
__global__ void packVGK(const float* __restrict__ src, T* __restrict__ qkvg, size_t n, int W)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * (size_t)W) return;
  size_t pos = i / W;
  int c = (int)(i - pos * W);
  const float vv = src[pos * 4 * W + 2 * W + c], gg = src[pos * 4 * W + 3 * W + c];
  if constexpr (std::is_same_v<T, half>) {
    qkvg[pos * 4 * W + 2 * W + c] = __float2half(vv);
    qkvg[pos * 4 * W + 3 * W + c] = __float2half(gg);
  } else {
    qkvg[pos * 4 * W + 2 * W + c] = vv;
    qkvg[pos * 4 * W + 3 * W + c] = gg;
  }
}
#else
;
#endif

// `raw [i * n + j][heads]` -> `bias [head][i][j]`, `n` rows a head at a padded row stride.
//
// 🔴 THE PLANE IS `n * stride`, NOT `stride * stride`. flash reads
// `bias + (h * n + i) * biasStride` (`flash.cuh`'s `flashGridF32`/`biasHead`), so padding the ROW count as well as the column
// count sends every head after the first to the wrong place - and quietly, since it stays inside the
// allocation and returns plausible numbers.
//
// 🔴 A PAIR OUTSIDE THE MASK IS NOT ZERO-BIASED, IT IS LARGELY NEGATIVE. The reference REPLACES the
// score with -1e4 for an invalid pair rather than adding to it, which an additive bias cannot express
// exactly; `-1e4` added to a dot product leaves the same ~0 softmax weight, so the two agree to the
// width of a float and not to the bit. Nothing here is padded yet (every gated case is one full
// chain), and a padded case wants this checked before it is believed.
// 🔴 AND THE f16 KERNELS WORK IN THE LOG2 DOMAIN, SO THE BIAS MUST ARRIVE PRE-MULTIPLIED BY LOG2E.
// They fold `scale * LOG2E` into q and leave the bias alone (`flash.cuh`'s half kernels), where the f32 reference
// kernel is in the natural domain and wants `scale` 1. Handing the half path an unscaled bias is a
// softmax at the wrong temperature - every logit still finite, every weight wrong.
template <class T>
__global__ void biasLayoutK(const float* __restrict__ raw, T* __restrict__ bias,
                            const float* __restrict__ pairMask, int n, int stride, int heads,
                            float scale)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)heads * n * stride) return;
  int h = (int)(i / ((size_t)n * stride));
  size_t within = i - (size_t)h * n * stride;
  int row = (int)(within / stride), col = (int)(within % stride);
  float v = 0.f;
  if (col < n) {
    size_t pair = (size_t)row * n + col;
    v = (pairMask && pairMask[pair] == 0.f) ? -1e4f : raw[pair * heads + h] * scale;
  }
  if constexpr (std::is_same_v<T, half>) bias[i] = __float2half(fmaxf(v, -6e4f));
  else bias[i] = v;
}
#else
;
#endif

}  // namespace rfd4p
