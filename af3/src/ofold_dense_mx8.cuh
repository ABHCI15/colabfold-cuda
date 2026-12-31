// ofold_dense_mx8.cuh - Default-OFF Blackwell (sm_120) cuBLASLt MXFP8 (VEC32_UE8M0, ws=0)
// for dense OFold half-in GEMMs (gemmHalfOutRaw, lin half->float) and non-I8 triMultFused80.
// Zero edits to #1533 (ofold_mx8_lt.cuh) or ofold_moe.cuh; zero getenv().
#pragma once
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>

#ifndef LF_OFOLD_DENSE_MX8
#define LF_OFOLD_DENSE_MX8 0
#endif
#if LF_OFOLD_DENSE_MX8 < 0 || LF_OFOLD_DENSE_MX8 > 1
#error "LF_OFOLD_DENSE_MX8 must be 0 or 1"
#endif
#ifndef LF_OFOLD_DENSE_MX8_TRI
#define LF_OFOLD_DENSE_MX8_TRI LF_OFOLD_DENSE_MX8
#endif
#if LF_OFOLD_DENSE_MX8_TRI < 0 || LF_OFOLD_DENSE_MX8_TRI > 1
#error "LF_OFOLD_DENSE_MX8_TRI must be 0 or 1"
#endif
#ifndef LF_OFOLD_DENSE_MX8_DIFF_MODE
#define LF_OFOLD_DENSE_MX8_DIFF_MODE 0
#endif
#if LF_OFOLD_DENSE_MX8_DIFF_MODE < 0 || LF_OFOLD_DENSE_MX8_DIFF_MODE > 2
#error "LF_OFOLD_DENSE_MX8_DIFF_MODE must be 0, 1, or 2"
#endif
#ifndef LF_OFOLD_SWIGLU_MX8_FUSE
#define LF_OFOLD_SWIGLU_MX8_FUSE 0
#endif
#if LF_OFOLD_SWIGLU_MX8_FUSE < 0 || LF_OFOLD_SWIGLU_MX8_FUSE > 1
#error "LF_OFOLD_SWIGLU_MX8_FUSE must be 0 or 1"
#elif LF_OFOLD_SWIGLU_MX8_FUSE == 1 && !(LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800)
#warning "LF_OFOLD_SWIGLU_MX8_FUSE requires LF_OFOLD_DENSE_MX8=1 and CUDA >= 12.8"
#endif

#ifndef LF_OFOLD_LININTO_BF16
#define LF_OFOLD_LININTO_BF16 0
#endif
#if LF_OFOLD_LININTO_BF16 < 0 || LF_OFOLD_LININTO_BF16 > 1
#error "LF_OFOLD_LININTO_BF16 must be 0 or 1"
#elif LF_OFOLD_LININTO_BF16 == 1 && !(LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800)
#warning "LF_OFOLD_LININTO_BF16 requires LF_OFOLD_DENSE_MX8=1 and CUDA >= 12.8"
#endif

namespace ofo {
namespace dmx8 {

#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800

inline bool& userNoFp8() { static bool v = false; return v; }
inline bool& skip() { static LF_TLS bool v = false; return v; }
struct SkipGuard {
  bool prev;
  explicit SkipGuard(bool on) : prev(skip()) { skip() = on; }
  ~SkipGuard() { skip() = prev; }
};
inline int selectHeuristicAlgo(const cublasLtMatmulHeuristicResult_t* res, int got, size_t maxWs) {
  if (!res || got <= 0) return -1;
  const int n = std::min(got, 4);
  for (int i = 0; i < n; ++i) {
    if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= maxWs) return i;
  }
  return -1;
}

template <class T>
struct TmpGuard {
  T* p = nullptr;
  explicit TmpGuard(size_t n = 0, bool allowFail = true) : p(n ? tmp<T>(n, allowFail) : nullptr) {}
  TmpGuard(const TmpGuard&) = delete;
  TmpGuard& operator=(const TmpGuard&) = delete;
  TmpGuard(TmpGuard&& o) noexcept : p(o.p) { o.p = nullptr; }
  TmpGuard& operator=(TmpGuard&& o) noexcept {
    if (this != &o) { reset(); p = o.p; o.p = nullptr; }
    return *this;
  }
  void reset(size_t n = 0, bool allowFail = true) {
    if (p) { fr(p); p = nullptr; }
    if (n) p = tmp<T>(n, allowFail);
  }
  ~TmpGuard() { reset(); }
  T* get() const { return p; }
  explicit operator bool() const { return p != nullptr; }
};

__device__ __forceinline__ float sigmFastDmx(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  const uint32_t u = __float_as_uint(amax);
  if ((u & 0x7fffffffu) >= 0x7f800000u) return 0xFFu;
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : (code > 253 ? 253 : code));
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  return (code >= 1u && code <= 253u) ? __uint_as_float((254u - code) << 23) : 0.f;
}
__device__ __forceinline__ size_t sfOff128x4(int row, int kb, int nKb) {
  const int kTile = kb >> 2, rTile = row >> 7, rIn = row & 127, kIn = kb & 3;
  const int tilesPerRow = (nKb + 3) >> 2;
  return (size_t)(rTile * tilesPerRow + kTile) * 512u
       + (size_t)(rIn & 31) * 16u + (size_t)(rIn >> 5) * 4u + (size_t)kIn;
}

inline size_t sfSize(int rows, int kp) {
  const int kb = kp >> 5;
  return ((size_t)(rows + 127) / 128 * 128) * ((size_t)(kb + 3) / 4 * 4);
}

inline size_t sfRowOff(size_t row0, int kp) {
  const size_t nKb = (size_t)(kp >> 5);
  return (row0 >> 7) * ((nKb + 3u) >> 2) * 512u;
}

// Fast vectorized row-major half [M, K] (K%32==0, 16B aligned) -> [M, K] E4M3 + 128x4 ue8m0 (no cudaMemsetAsync).
__global__ void __launch_bounds__(256)
quantRowHalfVec8ToMx8K(const half* __restrict__ X, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                       int M, int K, int nKb) 
#if LF_OFOLD_OWN(0)
{
  const int row = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int mPad = (M + 127) & ~127;
  const int kPad = (nKb + 3) & ~3;
  if (row >= M) {
    if (row < mPad) {
      for (int kb = lane; kb < kPad; kb += 32) Sc[sfOff128x4(row, kb, nKb)] = 0u;
    }
    return;
  }
  const int g = lane >> 2;
  const int sub = lane & 3;
  const uint4* xRow = reinterpret_cast<const uint4*>(X + (size_t)row * (size_t)K);
  uint2* qRow = reinterpret_cast<uint2*>(Q + (size_t)row * (size_t)K);
  for (int kb0 = 0; kb0 < nKb; kb0 += 8) {
    const int kb = kb0 + g;
    if (kb < nKb) {
      const int idx = kb * 4 + sub;
      const uint4 raw = xRow[idx];
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
      float m = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
      if (!isfinite(f0.x + f0.y + f1.x + f1.y + f2.x + f2.y + f3.x + f3.y)) m = __int_as_float(0x7f800000);
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      const uint32_t code = ue8m0Of(m);
      const float inv = ue8m0Inv(code);
      uint2 qo;
      if (code >= 1u && code <= 253u) {
        __nv_fp8x2_e4m3 p0(make_float2(f0.x * inv, f0.y * inv));
        __nv_fp8x2_e4m3 p1(make_float2(f1.x * inv, f1.y * inv));
        __nv_fp8x2_e4m3 p2(make_float2(f2.x * inv, f2.y * inv));
        __nv_fp8x2_e4m3 p3(make_float2(f3.x * inv, f3.y * inv));
        qo.x = (uint32_t)(*reinterpret_cast<uint16_t*>(&p0)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&p1)) << 16);
        qo.y = (uint32_t)(*reinterpret_cast<uint16_t*>(&p2)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&p3)) << 16);
      } else {
        qo.x = qo.y = (code == 0xFFu) ? 0x7f7f7f7fu : 0u;
      }
      qRow[idx] = qo;
      if (sub == 0) Sc[sfOff128x4(row, kb, nKb)] = (uint8_t)code;
    } else if (sub == 0 && kb < kPad) {
      Sc[sfOff128x4(row, kb, nKb)] = 0u;
    }
  }
}
#else
;
#endif

inline void launchQuantRowHalf(const half* X, uint8_t* Q, uint8_t* Sc, size_t rows, int K) {
  if (!rows || K <= 0) return;
  const int n = (int)rows;
  quantRowHalfVec8ToMx8K<<<((n + 127) & ~127) / 8, 256, 0, STREAM>>>(X, Q, Sc, n, K, K >> 5);
}

#if LF_OFOLD_SWIGLU_MX8_FUSE && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
// Fuse swigluHalfSplitVec4K with quantRowHalfVec8ToMx8K. Keep the
// division order of lin80::siluF and round to half before quantization.
// GV layout: [rows, 2*K] half (g = [0..K), v = [K..2K)). K must be multiple of 32.
__global__ void __launch_bounds__(256)
swigluHalfSplitToMx8K(const half* __restrict__ GV, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                      int n, int K, int nKb) 
#if LF_OFOLD_OWN(0)
{
  const int tid = (int)threadIdx.x;
  const int row = (int)blockIdx.x * 8 + (tid >> 5);
  const int lane = tid & 31;
  const int kPad = (nKb + 3) & ~3;
  if (row >= n) {
    if ((lane & 3) == 0) {
      const int g = lane >> 2;
      for (int kb0 = 0; kb0 < kPad; kb0 += 8) {
        const int kb = kb0 + g;
        if (kb < kPad) Sc[sfOff128x4(row, kb, nKb)] = 0u;
      }
    }
    return;
  }
  const int g = lane >> 2;
  const int sub = lane & 3;
  const uint4* gRow = reinterpret_cast<const uint4*>(GV + (size_t)row * (size_t)(2 * K));
  const uint4* vRow = gRow + (size_t)(K >> 3);
  uint2* qRow = reinterpret_cast<uint2*>(Q + (size_t)row * (size_t)K);
  for (int kb0 = 0; kb0 < nKb; kb0 += 8) {
    const int kb = kb0 + g;
    if (kb < nKb) {
      const int idx = kb * 4 + sub;
      const uint4 gRaw = gRow[idx];
      const uint4 vRaw = vRow[idx];
      const __half2* gp = reinterpret_cast<const __half2*>(&gRaw);
      const __half2* vp = reinterpret_cast<const __half2*>(&vRaw);
      float2 ff[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 gf = __half22float2(gp[q]);
        const float2 vf = __half22float2(vp[q]);
        const float r0 = (gf.x / (1.f + expf(-gf.x))) * vf.x;
        const float r1 = (gf.y / (1.f + expf(-gf.y))) * vf.y;
        const half2 h2 = __float22half2_rn(make_float2(r0, r1));
        ff[q] = __half22float2(h2);
      }
      float m = fmaxf(fmaxf(fmaxf(fabsf(ff[0].x), fabsf(ff[0].y)), fmaxf(fabsf(ff[1].x), fabsf(ff[1].y))),
                      fmaxf(fmaxf(fabsf(ff[2].x), fabsf(ff[2].y)), fmaxf(fabsf(ff[3].x), fabsf(ff[3].y))));
      if (!isfinite(ff[0].x + ff[0].y + ff[1].x + ff[1].y + ff[2].x + ff[2].y + ff[3].x + ff[3].y)) {
        m = __int_as_float(0x7f800000);
      }
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      const uint32_t code = ue8m0Of(m);
      const float inv = ue8m0Inv(code);
      uint2 qo;
      if (code >= 1u && code <= 253u) {
        __nv_fp8x2_e4m3 p0(make_float2(ff[0].x * inv, ff[0].y * inv));
        __nv_fp8x2_e4m3 p1(make_float2(ff[1].x * inv, ff[1].y * inv));
        __nv_fp8x2_e4m3 p2(make_float2(ff[2].x * inv, ff[2].y * inv));
        __nv_fp8x2_e4m3 p3(make_float2(ff[3].x * inv, ff[3].y * inv));
        qo.x = (uint32_t)(*reinterpret_cast<uint16_t*>(&p0)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&p1)) << 16);
        qo.y = (uint32_t)(*reinterpret_cast<uint16_t*>(&p2)) | ((uint32_t)(*reinterpret_cast<uint16_t*>(&p3)) << 16);
      } else {
        qo.x = qo.y = (code == 0xFFu) ? 0x7f7f7f7fu : 0u;
      }
      qRow[idx] = qo;
      if (sub == 0) Sc[sfOff128x4(row, kb, nKb)] = (uint8_t)code;
    } else if (sub == 0 && kb < kPad) {
      Sc[sfOff128x4(row, kb, nKb)] = 0u;
    }
  }
}
#else
;
#endif

inline void launchSwigluHalfSplitToMx8(const half* gvH, uint8_t* Q, uint8_t* Sc, size_t rows, int K) {
  if (!rows || K <= 0) return;
  const int n = (int)rows;
  swigluHalfSplitToMx8K<<<((n + 127) & ~127) / 8, 256, 0, STREAM>>>(gvH, Q, Sc, n, K, K >> 5);
}
#endif

// Fused triGatePerm + MXFP8 E4M3 + 128x4 ue8m0 (self-contained so LF_OFOLD_DENSE_MX8 works w/ or w/o #1533).
__global__ void __launch_bounds__(256)
triGatePermDmx8OutK(uint8_t* __restrict__ aQ, uint8_t* __restrict__ aSc,
                    uint8_t* __restrict__ bQ, uint8_t* __restrict__ bSc,
                    const half* __restrict__ lr4, const float* __restrict__ mask2,
                    int r0, int nr, int T, int Tp, int Hm, size_t sOne) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smL[32][33];
  __shared__ float smR[32][33];
  __shared__ float mTile[32];
  const int kb = (int)blockIdx.x, c0 = kb * 32, dr = (int)blockIdx.y, r = r0 + dr;
  const int h0 = (int)blockIdx.z * 32, nKb = Tp >> 5;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t qMat = (size_t)Tp * (size_t)Tp;
  if (r >= T) {
    for (int dh = warp; dh < 32; dh += 8) {
      const int h = h0 + dh;
      aQ[(size_t)h * qMat + (size_t)r * (size_t)Tp + (size_t)(c0 + lane)] = 0u;
      bQ[(size_t)h * qMat + (size_t)r * (size_t)Tp + (size_t)(c0 + lane)] = 0u;
      if (lane == 0) {
        aSc[(size_t)h * sOne + sfOff128x4(r, kb, nKb)] = 0u;
        bSc[(size_t)h * sOne + sfOff128x4(r, kb, nKb)] = 0u;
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
    lv[0] = l0.x * sigmFastDmx(lg0.x) * m; lv[1] = l0.y * sigmFastDmx(lg0.y) * m;
    lv[2] = l1.x * sigmFastDmx(lg1.x) * m; lv[3] = l1.y * sigmFastDmx(lg1.y) * m;
    const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
    const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
    const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
    const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
    rv[0] = r0f.x * sigmFastDmx(rg0.x) * m; rv[1] = r0f.y * sigmFastDmx(rg0.y) * m;
    rv[2] = r1f.x * sigmFastDmx(rg1.x) * m; rv[3] = r1f.y * sigmFastDmx(rg1.y) * m;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) { smL[dc][h4 + i] = lv[i]; smR[dc][h4 + i] = rv[i]; }
  __syncthreads();
  for (int dh = warp; dh < 32; dh += 8) {
    const int h = h0 + dh;
    const float vl = smL[lane][dh], vr = smR[lane][dh];
    float ml = isfinite(vl) ? fabsf(vl) : __int_as_float(0x7f800000);
    float mr = isfinite(vr) ? fabsf(vr) : __int_as_float(0x7f800000);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, o));
      mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, o));
    }
    const uint32_t cl = ue8m0Of(ml), cr = ue8m0Of(mr);
    uint8_t ql = 0u, qr = 0u;
    if (cl >= 1u && cl <= 253u) { __nv_fp8_e4m3 q(vl * ue8m0Inv(cl)); ql = *reinterpret_cast<const uint8_t*>(&q); }
    else if (cl == 0xFFu) ql = 0x7fu;
    if (cr >= 1u && cr <= 253u) { __nv_fp8_e4m3 q(vr * ue8m0Inv(cr)); qr = *reinterpret_cast<const uint8_t*>(&q); }
    else if (cr == 0xFFu) qr = 0x7fu;
    const size_t dst = (size_t)h * qMat + (size_t)r * (size_t)Tp + (size_t)(c0 + lane);
    aQ[dst] = ql; bQ[dst] = qr;
    if (lane == 0) {
      const size_t off = (size_t)h * sOne + sfOff128x4(r, kb, nKb);
      aSc[off] = (uint8_t)cl; bSc[off] = (uint8_t)cr;
    }
  }
}
#else
;
#endif

__global__ void __launch_bounds__(256)
triGatePermDmx8InK(uint8_t* __restrict__ aQ, uint8_t* __restrict__ aSc,
                   uint8_t* __restrict__ bQ, uint8_t* __restrict__ bSc,
                   const half* __restrict__ lr4, const float* __restrict__ mask2,
                   int r0, int nr, int T, int Tp, int Hm, size_t sOne) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smL[4][32][33];
  __shared__ float smR[4][32][33];
  const int c0 = (int)blockIdx.x * 4, kb = (r0 >> 5) + (int)blockIdx.y, rb0 = kb * 32;
  const int h0 = (int)blockIdx.z * 32, nKb = Tp >> 5;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int dc = lane >> 3, h4 = (lane & 7) << 2, c = c0 + dc, hIn = h0 + h4;
  const size_t qMat = (size_t)Tp * (size_t)Tp;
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
      lv[0] = l0.x * sigmFastDmx(lg0.x) * m; lv[1] = l0.y * sigmFastDmx(lg0.y) * m;
      lv[2] = l1.x * sigmFastDmx(lg1.x) * m; lv[3] = l1.y * sigmFastDmx(lg1.y) * m;
      const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
      const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
      const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
      const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
      rv[0] = r0f.x * sigmFastDmx(rg0.x) * m; rv[1] = r0f.y * sigmFastDmx(rg0.y) * m;
      rv[2] = r1f.x * sigmFastDmx(rg1.x) * m; rv[3] = r1f.y * sigmFastDmx(rg1.y) * m;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { smL[dc][h4 + i][drBlock] = lv[i]; smR[dc][h4 + i][drBlock] = rv[i]; }
  }
  __syncthreads();
  for (int idx = warp; idx < 128; idx += 8) {
    const int odc = idx >> 5, odh = idx & 31, oc = c0 + odc, h = h0 + odh;
    const float vl = smL[odc][odh][lane], vr = smR[odc][odh][lane];
    float ml = isfinite(vl) ? fabsf(vl) : __int_as_float(0x7f800000);
    float mr = isfinite(vr) ? fabsf(vr) : __int_as_float(0x7f800000);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, o));
      mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, o));
    }
    const uint32_t cl = (oc < T) ? ue8m0Of(ml) : 0u;
    const uint32_t cr = (oc < T) ? ue8m0Of(mr) : 0u;
    uint8_t ql = 0u, qr = 0u;
    if (oc < T) {
      if (cl >= 1u && cl <= 253u) { __nv_fp8_e4m3 q(vl * ue8m0Inv(cl)); ql = *reinterpret_cast<const uint8_t*>(&q); }
      else if (cl == 0xFFu) ql = 0x7fu;
      if (cr >= 1u && cr <= 253u) { __nv_fp8_e4m3 q(vr * ue8m0Inv(cr)); qr = *reinterpret_cast<const uint8_t*>(&q); }
      else if (cr == 0xFFu) qr = 0x7fu;
    }
    const size_t dst = (size_t)h * qMat + (size_t)oc * (size_t)Tp + (size_t)(rb0 + lane);
    aQ[dst] = ql; bQ[dst] = qr;
    if (lane == 0) {
      const size_t off = (size_t)h * sOne + sfOff128x4(oc, kb, nKb);
      aSc[off] = (uint8_t)cl; bSc[off] = (uint8_t)cr;
    }
  }
}
#else
;
#endif

inline void launchTriGatePermDmx8(uint8_t* aQ, uint8_t* aSc, uint8_t* bQ, uint8_t* bSc,
                                  const half* lr4, const float* mask2,
                                  int r0, int nr, int T, int Tp, int Hm, size_t sOne, bool outgoing) {
  const int nrGrid = (r0 + nr == T) ? (Tp - r0) : nr;
  if (outgoing) {
    triGatePermDmx8OutK<<<dim3(Tp / 32, nrGrid, Hm / 32), 256, 0, STREAM>>>(
        aQ, aSc, bQ, bSc, lr4, mask2, r0, nr, T, Tp, Hm, sOne);
  } else {
    triGatePermDmx8InK<<<dim3(Tp / 4, nrGrid / 32, Hm / 32), 256, 0, STREAM>>>(
        aQ, aSc, bQ, bSc, lr4, mask2, r0, nr, T, Tp, Hm, sOne);
  }
}

__global__ void __launch_bounds__(256, 2)
triTransposeLnBf16ToHalf128K(const __nv_bfloat16* __restrict__ ag, half* __restrict__ outH,
                             int T, int Tp, const float* __restrict__ nw,
                             const float* __restrict__ nb, float eps = 1e-5f) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smem[32][129];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = (int)blockIdx.x * 32, i = (int)blockIdx.y;
  const size_t P_pad = (size_t)Tp * (size_t)Tp;
  const int j = j0 + lane;
  if (j < T) {
    const size_t base = (size_t)i * (size_t)Tp + (size_t)j;
#pragma unroll 4
    for (int h = warp; h < 128; h += 8) smem[lane][h] = __bfloat162float(ag[(size_t)h * P_pad + base]);
  }
  __syncthreads();
  float wk[4], bk[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = lane + 32 * k;
    wk[k] = nw ? nw[c] : 1.f;
    bk[k] = nb ? nb[c] : 0.f;
  }
  const float invH = 1.f / 128.f;
  for (int r = 0; r < 4; ++r) {
    const int jl = warp * 4 + r, jj = j0 + jl;
    if (jj >= T) continue;
    float v[4], s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[k] = smem[jl][lane + 32 * k]; s += v[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mu = s * invH;
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float d = v[k] - mu; var += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float inv = rsqrtf(var * invH + eps);
    const size_t rowIdx = (size_t)i * (size_t)T + (size_t)jj;
    half* dst = outH + rowIdx * 128u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float t = (v[k] - mu) * inv;
      if (nw) t *= wk[k];
      if (nb) t += bk[k];
      dst[lane + 32 * k] = __float2half_rn(t);
    }
  }
}
#else
;
#endif

struct State {
  cublasLtHandle_t lt = nullptr;
  struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool ok = false;
    void destroy() {
      if (la) cublasLtMatrixLayoutDestroy(la);
      if (lb) cublasLtMatrixLayoutDestroy(lb);
      if (lc) cublasLtMatrixLayoutDestroy(lc);
      if (op) cublasLtMatmulDescDestroy(op);
      la = lb = lc = nullptr; op = nullptr; ok = false;
    }
  };
  struct WPack { uint8_t* q = nullptr; uint8_t* sc = nullptr; int kp = 0; size_t sBytes = 0; bool ok = false; };
  std::map<std::tuple<int, int, int, int, int>, Plan> plans;
  std::map<std::tuple<const half*, int, int>, WPack> wCache;
  int boundDev = -1;
  int devOk = 0;
  bool hooked = false;
  void clear() {
    for (auto& kv : plans) kv.second.destroy();
    plans.clear();
    for (auto& kv : wCache) {
      if (kv.second.q) CK(lfFree(kv.second.q));
      if (kv.second.sc) CK(lfFree(kv.second.sc));
    }
    wCache.clear();
    if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    devOk = 0;
    boundDev = -1;
  }
  bool ready() {
    if (userNoFp8()) return false;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (dev != boundDev) {
      if (capturingNow()) return false;
      clear();
      boundDev = dev;
    }
    if (devOk != 0) return devOk > 0;
    if (capturingNow()) return false;
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, dev));
    if (!(pr.major == 12 && pr.minor == 0)) { devOk = -1; return false; }
    if (!hooked) {
      FORGET_HOOKS.push_back([this] { this->clear(); });
      hooked = true;
    }
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { lt = nullptr; devOk = -1; return false; }
    devOk = 1;
    return true;
  }
  bool ensurePlan(int m, int n, int kp, int batch, cudaDataType dt) {
    auto key = std::make_tuple(m, n, kp, batch, (int)dt);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok;
    if (capturingNow() || !lt) return false;
    TmpGuard<uint8_t> pA(256), pB(256);
    if (!pA || !pB) return false;
    return getPlan(m, n, kp, batch, dt, pA.get(), pB.get()) != nullptr;
  }
  Plan* getPlan(int m, int n, int kp, int batch, cudaDataType dt, const uint8_t* sA, const uint8_t* sB) {
    auto key = std::make_tuple(m, n, kp, batch, (int)dt);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow() || !sA || !sB || !lt) return nullptr;
    Plan pl{};
    cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    const int sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, kp, m, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, kp, n, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lc, dt, m, n, m) == CUBLAS_STATUS_SUCCESS) {
      bool bOk = true;
      if (batch > 1) {
        const int64_t oA = (int64_t)kp * m, oB = (int64_t)kp * n, oC = (int64_t)m * n;
        bOk = cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oA, 8) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oB, 8) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oC, 8) == CUBLAS_STATUS_SUCCESS;
      }
      if (bOk) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
          const size_t ws = 0;  // ws=0 matches ws=32MB in F0a, is CUDA Graph safe, and excludes split-K so the beta-agnostic plan cache stays safe for in-place beta!=0 (recheck or key beta!=0 if raising ws).
          cublasLtMatmulHeuristicResult_t res[4]; int got = 0;
          if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 4, res, &got) == CUBLAS_STATUS_SUCCESS) {
            const int pick = selectHeuristicAlgo(res, got, ws);
            if (pick >= 0) {
              pl.algo = res[pick].algo;
              pl.ok = true;
            }
          }
          cublasLtMatmulPreferenceDestroy(pref);
        }
      }
    }
    if (!pl.ok) pl.destroy();
    it = plans.emplace(key, pl).first;
    return it->second.ok ? &it->second : nullptr;
  }
  const WPack* getWeight(const half* wH, int N, int K) {
    auto key = std::make_tuple(wH, N, K);
    auto it = wCache.find(key);
    if (it != wCache.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow() || !wH || !ready() || (K & 31) != 0 || (((uintptr_t)wH & 15u) != 0)) return nullptr;
    WPack wp{};
    wp.kp = K;
    wp.sBytes = sfSize(N, K);
    if (keptMalloc(&wp.q, (size_t)N * (size_t)K) != cudaSuccess ||
        keptMalloc(&wp.sc, wp.sBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      if (wp.q) CK(lfFree(wp.q));
      if (wp.sc) CK(lfFree(wp.sc));
      return nullptr;
    }
    quantRowHalfVec8ToMx8K<<<((N + 127) & ~127) / 8, 256, 0, STREAM>>>(wH, wp.q, wp.sc, N, K, K >> 5);
    wp.ok = true;
    it = wCache.emplace(key, wp).first;
    return &it->second;
  }
};
inline State& st() { static LF_TLS State s; return s; }

// When beta != 0.f, C is read in-place and must be initialized prior to launch.
inline cublasStatus_t runGemmStatus(int m, int n, int kp, int batch, const uint8_t* A, const uint8_t* sA,
                                    const uint8_t* B, const uint8_t* sB, void* C, cudaDataType dt, float beta = 0.f) {
  auto& s = st();
  if (!s.ready() || !sA || !sB) return CUBLAS_STATUS_NOT_SUPPORTED;
  State::Plan* pl = s.getPlan(m, n, kp, batch, dt, sA, sB);
  if (!pl) return CUBLAS_STATUS_NOT_SUPPORTED;
  const float one = 1.f;
  cublasStatus_t stA = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
  if (stA != CUBLAS_STATUS_SUCCESS) return stA;
  cublasStatus_t stB = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
  if (stB != CUBLAS_STATUS_SUCCESS) return stB;
  return cublasLtMatmul(s.lt, pl->op, &one, A, pl->la, B, pl->lb, &beta, C, pl->lc, C, pl->lc,
                        &pl->algo, nullptr, 0, STREAM);
}

inline bool runGemm(int m, int n, int kp, int batch, const uint8_t* A, const uint8_t* sA,
                    const uint8_t* B, const uint8_t* sB, void* C, cudaDataType dt, float beta = 0.f) {
  return runGemmStatus(m, n, kp, batch, A, sA, B, sB, C, dt, beta) == CUBLAS_STATUS_SUCCESS;
}

// When beta != 0.f, Y is read in-place and must be initialized prior to launch.
inline bool gemmPreQuantX(const uint8_t* xQ, const uint8_t* xSc, const half* wH, void* Y,
                          size_t rows, int in, int out, cudaDataType dtOut, float beta = 0.f) {
  if (EXACT || skip() || rows < 256 || rows > (size_t)INT_MAX || (in & 31) != 0 || (out & 15) != 0) return false;
  if ((((uintptr_t)wH | (uintptr_t)Y) & 15u) != 0 || !xQ || !xSc) return false;
  if ((double)out * (double)rows * (double)in < 1.0e9) return false;
  const int n = (int)rows;
  if (!st().ready() || !st().ensurePlan(out, n, in, 1, dtOut)) return false;
  const State::WPack* wp = st().getWeight(wH, out, in);
  if (!wp) return false;
  return runGemm(out, n, in, 1, wp->q, wp->sc, xQ, xSc, Y, dtOut, beta);
}

#if (LF_OFOLD_SWIGLU_MX8_FUSE || LF_OFOLD_LININTO_BF16) && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
inline const State::WPack* preparePreQuantX(const half* wH, void* Y, size_t rows, int in, int out, cudaDataType dtOut) {
  if (EXACT || skip() || rows < 256 || rows > (size_t)INT_MAX || (in & 31) != 0 || (out & 15) != 0) return nullptr;
  if ((((uintptr_t)wH | (uintptr_t)Y) & 15u) != 0 || !wH || !Y) return nullptr;
  if ((double)out * (double)rows * (double)in < 1.0e9) return nullptr;
  const int n = (int)rows;
  if (!st().ready() || !st().ensurePlan(out, n, in, 1, dtOut)) return nullptr;
  return st().getWeight(wH, out, in);
}

inline cublasStatus_t gemmPreQuantXStatus(const uint8_t* xQ, const uint8_t* xSc, const State::WPack* wp, void* Y,
                                          size_t rows, int in, int out, cudaDataType dtOut, float beta = 0.f) {
  if (!xQ || !xSc || !wp || !Y) return CUBLAS_STATUS_NOT_SUPPORTED;
  return runGemmStatus(out, (int)rows, in, 1, wp->q, wp->sc, xQ, xSc, Y, dtOut, beta);
}
#endif

inline bool gemmHalf(const half* X, const half* wH, void* Y, size_t rows, int in, int out,
                     cudaDataType dtOut, float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0) {
  if (EXACT || skip() || beta != 0.f || rows < 256 || rows > (size_t)INT_MAX) return false;
  ldx = ldx ? ldx : in; ldy = ldy ? ldy : out; ldw = ldw ? ldw : in;
  if (ldx != in || ldy != out || ldw != in) return false;
  if ((in & 31) != 0 || (out & 15) != 0) return false;
  if ((double)out * (double)rows * (double)in < 1.0e9) return false;
  if ((((uintptr_t)X | (uintptr_t)wH | (uintptr_t)Y) & 15u) != 0) return false;
  if (!st().ready()) return false;
  const int n = (int)rows;
  if (!st().ensurePlan(out, n, in, 1, dtOut)) return false;
  const State::WPack* wp = st().getWeight(wH, out, in);
  if (!wp) return false;
  TmpGuard<uint8_t> xQ((size_t)n * (size_t)in);
  TmpGuard<uint8_t> xSc(sfSize(n, in));
  if (!xQ || !xSc) return false;
  launchQuantRowHalf(X, xQ.get(), xSc.get(), rows, in);
  return runGemm(out, n, in, 1, wp->q, wp->sc, xQ.get(), xSc.get(), Y, dtOut);
}

#if LF_OFOLD_LININTO_BF16 && LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
// Beta-aware hardened MXFP8 GEMM from half activations (allows in-place beta=1.0f into initialized BF16 Y).
inline cublasStatus_t gemmHalfBetaStatus(const half* X, const State::WPack* wp, void* Y,
                                         size_t rows, int in, int out, cudaDataType dtOut, float beta) {
  if (!X || !wp || !Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
  const int n = (int)rows;
  TmpGuard<uint8_t> xQ((size_t)n * (size_t)in);
  TmpGuard<uint8_t> xSc(sfSize(n, in));
  if (!xQ || !xSc) return CUBLAS_STATUS_NOT_SUPPORTED;
  launchQuantRowHalf(X, xQ.get(), xSc.get(), rows, in);
  return gemmPreQuantXStatus(xQ.get(), xSc.get(), wp, Y, rows, in, out, dtOut, beta);
}
#endif

inline bool gemmHalfOut(const half* X, const half* wH, half* Y, size_t rows, int in, int out,
                        int ldx = 0, int ldy = 0, int ldw = 0) {
  return gemmHalf(X, wH, Y, rows, in, out, CUDA_R_16F, 0.f, ldx, ldy, ldw);
}

inline bool gemmHalfToFloat(const half* X, const half* wH, float* Y, size_t rows, int in, int out,
                            float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0) {
  return gemmHalf(X, wH, Y, rows, in, out, CUDA_R_32F, beta, ldx, ldy, ldw);
}

#else
inline bool ready() { return false; }
#endif
}  // namespace dmx8
}  // namespace ofo
