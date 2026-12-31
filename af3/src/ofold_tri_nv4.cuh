// ofold_tri_nv4.cuh - Default-OFF Blackwell (sm_120a) cuBLASLt NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3, ws=0)
// with in-register WHT-32 rotation and 2-row half-SMEM fused triGatePerm for OpenFold triMultFused80Mx8.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdint>
#include <map>
#include <tuple>

namespace ofo {
namespace trinv4 {

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900

#ifndef OFOLD_TRINV4_PTX_OK
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
#define OFOLD_TRINV4_PTX_OK 1
#else
#define OFOLD_TRINV4_PTX_OK 0
#endif
#endif

__device__ __forceinline__ uint32_t absBitsF32(float x) {
  return __float_as_uint(x) & 0x7fffffffu;
}

__device__ __forceinline__ float sigmFast(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}

__device__ __forceinline__ uint8_t cvtE2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_TRINV4_PTX_OK
  uint32_t out;
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\n"
               : "=r"(out) : "f"(hi), "f"(lo));
  return (uint8_t)out;
#else
  (void)lo; (void)hi; __trap(); return 0u;
#endif
}

// Branchless paired UE4M3 scale-up using native sm_120a e4m3x2/f16x2 conversion (0x7f NaN/Inf sentinel, 0x00 zero/pad).
__device__ __forceinline__ void ue4PairFast(uint32_t mL, uint32_t mR, uint8_t& sL, uint8_t& sR, float& iL, float& iR) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_TRINV4_PTX_OK
  const float tL = fminf(__uint_as_float(mL) * (1.f / 6.f), 448.f);
  const float tR = fminf(__uint_as_float(mR) * (1.f / 6.f), 448.f);
  uint32_t p16, hv;
  asm("{ .reg .b16 r; cvt.rn.satfinite.e4m3x2.f32 r, %2, %1; cvt.u32.u16 %0, r; }\n" : "=r"(p16) : "f"(tL), "f"(tR));
  asm("{ .reg .b16 q; cvt.u16.u32 q, %1; cvt.rn.f16x2.e4m3x2 %0, q; }\n" : "=r"(hv) : "r"(p16));
  const float2 qf = __half22float2(*reinterpret_cast<const half2*>(&hv));
  float rL = 0.f, rR = 0.f;
  if (qf.x > 0.f) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rL) : "f"(qf.x));
  if (qf.y > 0.f) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rR) : "f"(qf.y));
  const bool bL = (mL >= 0x7f800000u), bR = (mR >= 0x7f800000u);
  iL = bL ? 0.f : rL; iR = bR ? 0.f : rR;
  sL = bL ? 0x7fu : (uint8_t)(p16 & 0xffu);
  sR = bR ? 0x7fu : (uint8_t)((p16 >> 8) & 0xffu);
#else
  (void)mL; (void)mR; sL = sR = 0u; iL = iR = 0.f; __trap();
#endif
}

static constexpr uint32_t WHT32_SIGN = 0x963C5AF0u;

// Orthogonal signed Walsh-Hadamard transform of length 32 across 16 lanes holding pairs (2*l16, 2*l16+1).
__device__ __forceinline__ float2 wht32Pair(float a, float b, int l16) {
  if ((WHT32_SIGN >> (2 * l16)) & 1u) a = -a;
  if ((WHT32_SIGN >> (2 * l16 + 1)) & 1u) b = -b;
  float x = a + b, y = a - b;
#pragma unroll
  for (int s = 1; s < 16; s <<= 1) {
    const float px = __shfl_xor_sync(0xffffffffu, x, s);
    const float py = __shfl_xor_sync(0xffffffffu, y, s);
    x = (l16 & s) ? (px - x) : (x + px);
    y = (l16 & s) ? (py - y) : (y + py);
  }
  return make_float2(x * 0.1767766952966369f, y * 0.1767766952966369f);
}

__device__ __forceinline__ size_t sfOff128x4(int row, int kb, int nKb) {
  const int kTile = kb >> 2, rTile = row >> 7, rIn = row & 127, kIn = kb & 3;
  const int tilesPerRow = (nKb + 3) >> 2;
  return (size_t)(rTile * tilesPerRow + kTile) * 512u
       + (size_t)(rIn & 31) * 16u + (size_t)(rIn >> 5) * 4u + (size_t)kIn;
}

inline size_t sfSize(int rows, int kp) {
  const int kb = kp >> 4;
  return ((size_t)(rows + 127) / 128 * 128) * ((size_t)(kb + 3) / 4 * 4);
}

// Repack 128x4 UE8M0 scale rows starting at arbitrary rowOff into a fresh row-0-aligned 128x4 slice.
__global__ void __launch_bounds__(256)
repackSf128x4RowOffK(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                      size_t rowOff, int nRows, int nKb)
#if LF_OFOLD_OWN(8)
{
  const int row = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int kTile = (int)blockIdx.y;
  const int kBase = kTile * 4;
  const int tilesPerRow = (nKb + 3) >> 2;
  const int rPad = (nRows + 127) & ~127;
  if (row >= rPad || kTile >= tilesPerRow) return;
  const int dRowIn = row & 127;
  const int dOff = ((row >> 7) * tilesPerRow + kTile) * 512 + (dRowIn & 31) * 16 + (dRowIn >> 5) * 4;
  if (lane < 4) {
    uint8_t v = 0u;
    if (row < nRows && kBase + lane < nKb) {
      const size_t sRow = rowOff + (size_t)row;
      const size_t sRowIn = sRow & 127u;
      const size_t sOff = ((sRow >> 7) * (size_t)tilesPerRow + (size_t)kTile) * 512u
                        + (sRowIn & 31u) * 16u + (sRowIn >> 5) * 4u + (size_t)lane;
      v = src[sOff];
    }
    dst[dOff + lane] = v;
  }
}
#else
;
#endif

// Fused triGatePerm + WHT-32 + NVFP4 E2M1 + 128x4 UE4M3 (outgoing: aQ/bQ [Hm, Tp, Tp/2]).
__global__ void __launch_bounds__(256)
triGatePermNv4OutWht32K(uint8_t* __restrict__ aQ, uint8_t* __restrict__ aSc,
                        uint8_t* __restrict__ bQ, uint8_t* __restrict__ bSc,
                        const half* __restrict__ lr4, const float* __restrict__ mask2,
                        int r0, int nr, int T, int Tp, int Hm, size_t sOne)
#if LF_OFOLD_OWN(8)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_TRINV4_PTX_OK
  __shared__ __align__(4) uint16_t smL[32][34];
  __shared__ __align__(4) uint16_t smR[32][34];
  __shared__ float mTile[32];
  const int kbTile = (int)blockIdx.x, c0 = kbTile * 32, dr = (int)blockIdx.y, r = r0 + dr;
  const int h0 = (int)blockIdx.z * 32, nKb = Tp >> 4, hTp = Tp >> 1;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t qMat = (size_t)Tp * (size_t)hTp;
  if (r >= T) {
    for (int dh = warp; dh < 32; dh += 8) {
      const int h = h0 + dh;
      if ((lane & 15) == 0) {
        const int kb = kbTile * 2 + (lane >> 4);
        const size_t qOff = (size_t)h * qMat + (size_t)r * (size_t)hTp + (size_t)(kb << 3);
        *reinterpret_cast<uint2*>(aQ + qOff) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(bQ + qOff) = make_uint2(0u, 0u);
        const size_t sOff = (size_t)h * sOne + sfOff128x4(r, kb, nKb);
        aSc[sOff] = 0u; bSc[sOff] = 0u;
      }
    }
    return;
  }
  if (tid < 32) {
    const int c = c0 + tid;
    mTile[tid] = (c < T) ? (mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f) : 0.f;
  }
  __syncthreads();
  const int dc = tid >> 3, h4 = (tid & 7) << 2, c = c0 + dc, hIn = h0 + h4;
  float lv[4] = {0.f, 0.f, 0.f, 0.f}, rv[4] = {0.f, 0.f, 0.f, 0.f};
  if (dr < nr && c < T && hIn + 4 <= Hm) {
    const size_t base = ((size_t)dr * (size_t)T + (size_t)c) * (size_t)(4 * Hm) + (size_t)hIn;
    const float m = mask2 ? mTile[dc] : 1.f;
    const uint2 uL  = *reinterpret_cast<const uint2*>(lr4 + base);
    const uint2 uLg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)Hm);
    const uint2 uR  = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(2 * Hm));
    const uint2 uRg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(3 * Hm));
    const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&uL.x));
    const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&uL.y));
    const float2 lg0 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.x));
    const float2 lg1 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.y));
    lv[0] = l0.x * sigmFast(lg0.x) * m; lv[1] = l0.y * sigmFast(lg0.y) * m;
    lv[2] = l1.x * sigmFast(lg1.x) * m; lv[3] = l1.y * sigmFast(lg1.y) * m;
    const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
    const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
    const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
    const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
    rv[0] = r0f.x * sigmFast(rg0.x) * m; rv[1] = r0f.y * sigmFast(rg0.y) * m;
    rv[2] = r1f.x * sigmFast(rg1.x) * m; rv[3] = r1f.y * sigmFast(rg1.y) * m;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half hl = __float2half_rn(lv[i]), hr = __float2half_rn(rv[i]);
    smL[h4 + i][dc] = *reinterpret_cast<const uint16_t*>(&hl);
    smR[h4 + i][dc] = *reinterpret_cast<const uint16_t*>(&hr);
  }
  __syncthreads();
  const int l16 = lane & 15, kOff = l16 * 2;
  for (int baseDh = warp * 2; baseDh < 32; baseDh += 16) {
    const int dh = baseDh + (lane >> 4), h = h0 + dh;
    const uint32_t uL = *reinterpret_cast<const uint32_t*>(&smL[dh][kOff]);
    const uint32_t uR = *reinterpret_cast<const uint32_t*>(&smR[dh][kOff]);
    float2 fL = __half22float2(*reinterpret_cast<const __half2*>(&uL));
    float2 fR = __half22float2(*reinterpret_cast<const __half2*>(&uR));
    fL = wht32Pair(fL.x, fL.y, l16);
    fR = wht32Pair(fR.x, fR.y, l16);
    uint32_t mL = max(absBitsF32(fL.x), absBitsF32(fL.y));
    uint32_t mR = max(absBitsF32(fR.x), absBitsF32(fR.y));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      mL = max(mL, __shfl_xor_sync(0xffffffffu, mL, o));
      mR = max(mR, __shfl_xor_sync(0xffffffffu, mR, o));
    }
    float iL = 0.f, iR = 0.f; uint8_t sL = 0u, sR = 0u;
    ue4PairFast(mL, mR, sL, sR, iL, iR);
    const uint32_t bL = (sL != 0x7fu) ? (uint32_t)cvtE2m1x2(fL.x * iL, fL.y * iL) : 0x77u;
    const uint32_t bR = (sR != 0x7fu) ? (uint32_t)cvtE2m1x2(fR.x * iR, fR.y * iR) : 0x77u;
    const uint32_t w0L = bL | (__shfl_down_sync(0xffffffffu, bL, 1) << 8)
                            | (__shfl_down_sync(0xffffffffu, bL, 2) << 16)
                            | (__shfl_down_sync(0xffffffffu, bL, 3) << 24);
    const uint32_t w0R = bR | (__shfl_down_sync(0xffffffffu, bR, 1) << 8)
                            | (__shfl_down_sync(0xffffffffu, bR, 2) << 16)
                            | (__shfl_down_sync(0xffffffffu, bR, 3) << 24);
    const uint32_t w1L = __shfl_down_sync(0xffffffffu, w0L, 4);
    const uint32_t w1R = __shfl_down_sync(0xffffffffu, w0R, 4);
    if ((lane & 7) == 0) {
      const int kb = kbTile * 2 + ((lane >> 3) & 1);
      const size_t qOff = (size_t)h * qMat + (size_t)r * (size_t)hTp + (size_t)(kb << 3);
      *reinterpret_cast<uint2*>(aQ + qOff) = make_uint2(w0L, w1L);
      *reinterpret_cast<uint2*>(bQ + qOff) = make_uint2(w0R, w1R);
      const size_t sOff = (size_t)h * sOne + sfOff128x4(r, kb, nKb);
      aSc[sOff] = sL; bSc[sOff] = sR;
    }
  }
#else
  (void)aQ; (void)aSc; (void)bQ; (void)bSc; (void)lr4; (void)mask2; (void)r0; (void)nr; (void)T; (void)Tp; (void)Hm; (void)sOne; __trap();
#endif
}
#else
;
#endif

// Fused triGatePerm + WHT-32 + NVFP4 E2M1 + 128x4 UE4M3 (incoming: requires r0 % 32 == 0).
__global__ void __launch_bounds__(256)
triGatePermNv4InWht32K(uint8_t* __restrict__ aQ, uint8_t* __restrict__ aSc,
                       uint8_t* __restrict__ bQ, uint8_t* __restrict__ bSc,
                       const half* __restrict__ lr4, const float* __restrict__ mask2,
                       int r0, int nr, int T, int Tp, int Hm, size_t sOne)
#if LF_OFOLD_OWN(8)
{
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && OFOLD_TRINV4_PTX_OK
  __shared__ __align__(4) uint16_t smL[4][32][34];
  __shared__ __align__(4) uint16_t smR[4][32][34];
  const int c0 = (int)blockIdx.x * 4, kbTile = (r0 >> 5) + (int)blockIdx.y, rb0 = kbTile * 32;
  const int h0 = (int)blockIdx.z * 32, nKb = Tp >> 4, hTp = Tp >> 1;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int dc = lane >> 3, h4 = (lane & 7) << 2, c = c0 + dc, hIn = h0 + h4;
  const size_t qMat = (size_t)Tp * (size_t)hTp;
#pragma unroll
  for (int ir = 0; ir < 4; ++ir) {
    const int drBlock = warp + ir * 8, r = rb0 + drBlock, drPage = r - r0;
    float lv[4] = {0.f, 0.f, 0.f, 0.f}, rv[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < T && drPage < nr && c < T && hIn + 4 <= Hm) {
      const float m = mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f;
      const size_t base = ((size_t)drPage * (size_t)T + (size_t)c) * (size_t)(4 * Hm) + (size_t)hIn;
      const uint2 uL  = *reinterpret_cast<const uint2*>(lr4 + base);
      const uint2 uLg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)Hm);
      const uint2 uR  = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(2 * Hm));
      const uint2 uRg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(3 * Hm));
      const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&uL.x));
      const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&uL.y));
      const float2 lg0 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.x));
      const float2 lg1 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.y));
      lv[0] = l0.x * sigmFast(lg0.x) * m; lv[1] = l0.y * sigmFast(lg0.y) * m;
      lv[2] = l1.x * sigmFast(lg1.x) * m; lv[3] = l1.y * sigmFast(lg1.y) * m;
      const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
      const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
      const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
      const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
      rv[0] = r0f.x * sigmFast(rg0.x) * m; rv[1] = r0f.y * sigmFast(rg0.y) * m;
      rv[2] = r1f.x * sigmFast(rg1.x) * m; rv[3] = r1f.y * sigmFast(rg1.y) * m;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half hl = __float2half_rn(lv[i]), hr = __float2half_rn(rv[i]);
      smL[dc][h4 + i][drBlock] = *reinterpret_cast<const uint16_t*>(&hl);
      smR[dc][h4 + i][drBlock] = *reinterpret_cast<const uint16_t*>(&hr);
    }
  }
  __syncthreads();
  const int l16 = lane & 15, kOff = l16 * 2;
  for (int baseIdx = warp * 2; baseIdx < 128; baseIdx += 16) {
    const int idx = baseIdx + (lane >> 4), odc = idx >> 5, odh = idx & 31, oc = c0 + odc, h = h0 + odh;
    const uint32_t uL = *reinterpret_cast<const uint32_t*>(&smL[odc][odh][kOff]);
    const uint32_t uR = *reinterpret_cast<const uint32_t*>(&smR[odc][odh][kOff]);
    float2 fL = __half22float2(*reinterpret_cast<const __half2*>(&uL));
    float2 fR = __half22float2(*reinterpret_cast<const __half2*>(&uR));
    fL = wht32Pair(fL.x, fL.y, l16);
    fR = wht32Pair(fR.x, fR.y, l16);
    uint32_t mL = max(absBitsF32(fL.x), absBitsF32(fL.y));
    uint32_t mR = max(absBitsF32(fR.x), absBitsF32(fR.y));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      mL = max(mL, __shfl_xor_sync(0xffffffffu, mL, o));
      mR = max(mR, __shfl_xor_sync(0xffffffffu, mR, o));
    }
    float iL = 0.f, iR = 0.f; uint8_t sL = 0u, sR = 0u;
    ue4PairFast(mL, mR, sL, sR, iL, iR);
    const uint32_t bL = (sL != 0x7fu) ? (uint32_t)cvtE2m1x2(fL.x * iL, fL.y * iL) : 0x77u;
    const uint32_t bR = (sR != 0x7fu) ? (uint32_t)cvtE2m1x2(fR.x * iR, fR.y * iR) : 0x77u;
    const uint32_t w0L = bL | (__shfl_down_sync(0xffffffffu, bL, 1) << 8)
                            | (__shfl_down_sync(0xffffffffu, bL, 2) << 16)
                            | (__shfl_down_sync(0xffffffffu, bL, 3) << 24);
    const uint32_t w0R = bR | (__shfl_down_sync(0xffffffffu, bR, 1) << 8)
                            | (__shfl_down_sync(0xffffffffu, bR, 2) << 16)
                            | (__shfl_down_sync(0xffffffffu, bR, 3) << 24);
    const uint32_t w1L = __shfl_down_sync(0xffffffffu, w0L, 4);
    const uint32_t w1R = __shfl_down_sync(0xffffffffu, w0R, 4);
    if ((lane & 7) == 0) {
      const int kb = kbTile * 2 + ((lane >> 3) & 1);
      const size_t qOff = (size_t)h * qMat + (size_t)oc * (size_t)hTp + (size_t)(kb << 3);
      if (oc < T) {
        *reinterpret_cast<uint2*>(aQ + qOff) = make_uint2(w0L, w1L);
        *reinterpret_cast<uint2*>(bQ + qOff) = make_uint2(w0R, w1R);
      } else {
        *reinterpret_cast<uint2*>(aQ + qOff) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(bQ + qOff) = make_uint2(0u, 0u);
        sL = 0u; sR = 0u;
      }
      const size_t sOff = (size_t)h * sOne + sfOff128x4(oc, kb, nKb);
      aSc[sOff] = sL; bSc[sOff] = sR;
    }
  }
#else
  (void)aQ; (void)aSc; (void)bQ; (void)bSc; (void)lr4; (void)mask2; (void)r0; (void)nr; (void)T; (void)Tp; (void)Hm; (void)sOne; __trap();
#endif
}
#else
;
#endif

inline void launchTriGatePermWht32(uint8_t* aQ, uint8_t* aSc, uint8_t* bQ, uint8_t* bSc,
                                   const half* lr4, const float* mask2,
                                   int r0, int nr, int T, int Tp, int Hm, size_t sOne, bool outgoing) {
  const int nrGrid = (r0 + nr == T) ? (Tp - r0) : nr;
  if (outgoing) {
    triGatePermNv4OutWht32K<<<dim3(Tp / 32, nrGrid, Hm / 32), 256, 0, STREAM>>>(
        aQ, aSc, bQ, bSc, lr4, mask2, r0, nr, T, Tp, Hm, sOne);
  } else {
    triGatePermNv4InWht32K<<<dim3(Tp / 4, nrGrid / 32, Hm / 32), 256, 0, STREAM>>>(
        aQ, aSc, bQ, bSc, lr4, mask2, r0, nr, T, Tp, Hm, sOne);
  }
}

struct State {
  cublasLtHandle_t lt = nullptr;
  int devOk = 0;
  int boundDev = -1;
  struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    void destroy() {
      if (la) { cublasLtMatrixLayoutDestroy(la); la = nullptr; }
      if (lb) { cublasLtMatrixLayoutDestroy(lb); lb = nullptr; }
      if (lc) { cublasLtMatrixLayoutDestroy(lc); lc = nullptr; }
      if (op) { cublasLtMatmulDescDestroy(op); op = nullptr; }
      ok = false;
    }
  };
  std::map<std::tuple<int, int, int, int, int>, Plan> plans;
  uint8_t* dummySc = nullptr;
  bool hookReg = false;
  void forget() {
    for (auto& kv : plans) kv.second.destroy();
    plans.clear();
    if (dummySc) { CK(lfFree(dummySc)); dummySc = nullptr; }
    if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    devOk = 0;
    boundDev = -1;
  }
  bool ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
    if (devOk != 0 && boundDev == dev) return devOk > 0;
    if (capturingNow()) return false;
    if (boundDev != -1 && boundDev != dev) forget();
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
      (void)cudaGetLastError(); boundDev = dev; devOk = -1; return false;
    }
    if (prop.major != 12 || prop.minor != 0) { boundDev = dev; devOk = -1; return false; }
    cudaFuncAttributes attrOut{}, attrIn{};
    if (cudaFuncGetAttributes(&attrOut, (const void*)triGatePermNv4OutWht32K) != cudaSuccess ||
        cudaFuncGetAttributes(&attrIn, (const void*)triGatePermNv4InWht32K) != cudaSuccess ||
        attrOut.numRegs <= 4 || attrOut.sharedSizeBytes == 0u ||
        attrIn.numRegs <= 4 || attrIn.sharedSizeBytes == 0u) {
      (void)cudaGetLastError(); boundDev = dev; devOk = -1; return false;
    }
    if (keptMalloc(&dummySc, 16) != cudaSuccess) { (void)cudaGetLastError(); dummySc = nullptr; return false; }
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
      CK(lfFree(dummySc)); dummySc = nullptr; lt = nullptr; boundDev = dev; devOk = -1; return false;
    }
    if (!hookReg) { FORGET_HOOKS.push_back([this] { this->forget(); }); hookReg = true; }
    boundDev = dev;
    devOk = 1;
    return true;
  }
  Plan* ensurePlan(int m, int n, int kp, int batch, cudaDataType dt) {
    if (!ready() || !dummySc || (kp & 63) != 0 || (m & 15) != 0 || n <= 0) return nullptr;
    auto key = std::make_tuple(m, n, kp, batch, (int)dt);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow()) return nullptr;
    Plan pl{};
    const cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    const int sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    const void* dummy = dummySc;
    if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_4F_E2M1, kp, m, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_4F_E2M1, kp, n, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lc, dt, m, n, m) == CUBLAS_STATUS_SUCCESS) {
      bool bOk = true;
      if (batch > 1) {
        // CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET is in logical elements (not packed bytes).
        const int64_t sA = (int64_t)m * (int64_t)kp;
        const int64_t sB = (int64_t)n * (int64_t)kp;
        const int64_t sC = (int64_t)m * (int64_t)n;
        bOk = cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC)) == CUBLAS_STATUS_SUCCESS;
      }
      if (bOk) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
          const size_t maxWs = 0;
          cublasLtMatmulHeuristicResult_t hr{};
          int got = 0;
          if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWs, sizeof(maxWs)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &hr, &got) == CUBLAS_STATUS_SUCCESS &&
              got > 0 && hr.state == CUBLAS_STATUS_SUCCESS && hr.workspaceSize <= maxWs) {
            pl.algo = hr.algo;
            pl.ok = true;
          }
          cublasLtMatmulPreferenceDestroy(pref);
        }
      }
    }
    if (!pl.ok) pl.destroy();
    it = plans.emplace(key, pl).first;
    return it->second.ok ? &it->second : nullptr;
  }
};

inline State& st() {
  static LF_TLS State s;
  return s;
}

inline cublasStatus_t runGemmStatus(int m, int n, int kp, int batch,
                                    const uint8_t* A, const uint8_t* aSc,
                                    const uint8_t* B, const uint8_t* bSc,
                                    void* C, cudaDataType dt,
                                    float beta = 0.f, float alpha = 1.f) {
  State& s = st();
  State::Plan* pl = s.ensurePlan(m, n, kp, batch, dt);
  if (!pl) return CUBLAS_STATUS_NOT_SUPPORTED;
  const void* pA = aSc;
  const void* pB = bSc;
  cublasStatus_t stA = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pA, sizeof(pA));
  if (stA != CUBLAS_STATUS_SUCCESS) return stA;
  cublasStatus_t stB = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pB, sizeof(pB));
  if (stB != CUBLAS_STATUS_SUCCESS) return stB;
  return cublasLtMatmul(s.lt, pl->op, &alpha, A, pl->la, B, pl->lb, &beta, C, pl->lc, C, pl->lc,
                        &pl->algo, nullptr, 0, STREAM);
}

#endif  // CUBLAS_VERSION >= 120900

}  // namespace trinv4
}  // namespace ofo
