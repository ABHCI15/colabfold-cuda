// Gen-2/Gen-3 Per-rg4 SeerAttention Producer Metadata & Selector Contract
// Compile-time switches:
//   - LF_FL_SP_SEER         : 1 = enabled on OpenBind-0 --fp8 --approx (1,153..2,048 tok); 0 = 100% compiled out.
//   - LF_FL_SP_SEER_V3      : 0 (default) = shipped Gen-2 (#956, qMean x kBox, gapMid12, 0 diffs vs stock);
//                             1 = opt-in Gen-3 Seer v3 (exact E4M3 qBox x kBox, uncentered kMid + FP32 sKCenter L2 spread W2,
//                                 tile bLse ranking, W2-boosted per-tile promotion, cumulative D/(D+R) fallback;
//                                 0 B extra VRAM vs v2, 0 atomics, 0 cudaMemset, 33,280 B user SMEM, 0 extra barriers).
//   - LF_FL_SP_SEER_W2_X100 : v3 L2 box-spread weight in hundredths (default 40 => 0.40; V3!=0 only).
//   - LF_FL_SP_SEER_PROM_X100 : v3 per-tile promotion ratio in hundredths (default 22 => 0.22; V3!=0 only).
//   - LF_FL_SP_SEER_DR_X100 : v3 cumulative omitted-mass D/(D+R) dense-fallback percent (default 15 => 15%; V3!=0 only).
#pragma once

#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#ifndef LF_FL16_SP_SEER
#define LF_FL16_SP_SEER 0
#endif
#ifndef LF_FL_SP_SEER_V3
#define LF_FL_SP_SEER_V3 0
#endif

#if LF_FL_SP_SEER != 0
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cstdio>
#include <cstdlib>

#ifndef LF_FL_SP_SEER_K
#define LF_FL_SP_SEER_K 8
#endif
#if LF_FL_SP_SEER_V3 != 0
#ifdef LF_FL_SP_SEER_FB_TAU
#error "LF_FL_SP_SEER_FB_TAU is unused when LF_FL_SP_SEER_V3 != 0; use LF_FL_SP_SEER_{W2,PROM,DR}_X100"
#endif
#ifndef LF_FL_SP_SEER_W2_X100
#define LF_FL_SP_SEER_W2_X100 40
#endif
#ifndef LF_FL_SP_SEER_PROM_X100
#define LF_FL_SP_SEER_PROM_X100 22
#endif
#ifndef LF_FL_SP_SEER_DR_X100
#define LF_FL_SP_SEER_DR_X100 15
#endif
#else
#if defined(LF_FL_SP_SEER_W2_X100) || defined(LF_FL_SP_SEER_PROM_X100) || defined(LF_FL_SP_SEER_DR_X100)
#error "LF_FL_SP_SEER_{W2,PROM,DR}_X100 are unused when LF_FL_SP_SEER_V3 == 0; set LF_FL_SP_SEER_V3=1 or use LF_FL_SP_SEER_FB_TAU"
#endif
#ifndef LF_FL_SP_SEER_FB_TAU
#define LF_FL_SP_SEER_FB_TAU 12
#endif
#endif
#ifndef LF_QK_BALANCE
#define LF_QK_BALANCE 0
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

namespace seer {

static constexpr int MAX_N     = 2048;
static constexpr int MAX_TILES = 32;
static constexpr int MAX_RG4   = 512;
static constexpr int MAX_H     = 16;
// The metadata selector only launches with four heads. Other paths share SP_BUF_BYTES.
static constexpr int SELECTOR_HEADS = 4;
static constexpr size_t SP_BUF_BYTES = (16u + (size_t)MAX_RG4 * MAX_H * MAX_TILES) * sizeof(uint32_t); // 1,048,640 B
#if LF_FL16_SP_SEER != 0
static constexpr int MAX_N16     = 4096;
static constexpr int MAX_TILES16 = 64;
static constexpr int MAX_RG4_16  = 1024;
static constexpr size_t SP_BUF64_BYTES = 16u * sizeof(uint32_t) + (size_t)MAX_RG4_16 * SELECTOR_HEADS * MAX_TILES16 * sizeof(uint64_t); // 2,097,216 B
#endif

// Q/K E4M3 scale contract matching tout90.cuh & goutggin90.cuh (#949 LF_QK_BALANCE):
//   LF_QK_BALANCE==0: Q scaled by 0.25*qs, K scaled by 4.0 -> product 1.0*qs.
//   LF_QK_BALANCE==1: Q scaled by 2.0*qs,  K scaled by 0.5 -> product 1.0*qs (product-invariant).
// Centralized here so any non-reciprocal Q/K scale change updates Seer in one place.
static constexpr float Q_SCALE_FACTOR = LF_QK_BALANCE ? 2.0f : 0.25f;
static constexpr float K_SCALE_FACTOR = LF_QK_BALANCE ? 0.5f : 4.0f;
static constexpr float QK_LOGIT_CORR  = 1.0f / (Q_SCALE_FACTOR * K_SCALE_FACTOR);

#if LF_FL_SP_SEER_V3 != 0
using SeerQ = uint16_t;
#else
using SeerQ = half;
#endif

__device__ __forceinline__ float e4m3ToF(uint8_t b) {
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = b;
  return (float)x;
}

#if LF_FL_SP_SEER_V3 != 0
// Fused producer helper 1 (v3): FP8 Ys (pkQ=true: SW32 [4h][64][32B]; pkQ=false: SW128 [64][128B]) -> 256B exact {qMin, qMax} E4M3.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, SIMD sign-magnitude bijection + __vminu4/__vmaxu4).
__device__ __forceinline__ void emitQ8(const uint8_t* Ys, uint16_t* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  uint32_t mn = 0xffffffffu, mx = 0x00000000u;
  if (pkQ) {
    const uint8_t* base = Ys + (h << 11);
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      const uint32_t s = w & 0x80808080u;
      const uint32_t m = s - (s >> 7);
      const uint32_t ord = w ^ (m | 0x80808080u);
      mn = __vminu4(mn, ord);
      mx = __vmaxu4(mx, ord);
    }
  } else {
    const int c4 = (h << 5) + d4;
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      const int r = ((i >> 1) << 3) + (rGrp << 1) + (i & 1);
      if (r < tLen) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(Ys + (r << 7) + (c4 ^ ((r & 7) << 4)));
        const uint32_t s = w & 0x80808080u;
        const uint32_t m = s - (s >> 7);
        const uint32_t ord = w ^ (m | 0x80808080u);
        mn = __vminu4(mn, ord);
        mx = __vmaxu4(mx, ord);
      }
    }
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  auto invOrd4 = [](uint32_t ord) __attribute__((always_inline)) -> uint32_t {
    const uint32_t neg = (~ord) & 0x80808080u;
    const uint32_t m = neg - (neg >> 7);
    return ord ^ (m | 0x80808080u);
  };
  const uint32_t bMn4 = invOrd4(mn), bMx4 = invOrd4(mx);
  const uint32_t sh = (uint32_t)(rGrp << 3);
  const uint8_t bMn = (uint8_t)((bMn4 >> sh) & 0xffu);
  const uint8_t bMx = (uint8_t)((bMx4 >> sh) & 0xffu);
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      (uint16_t)bMn | ((uint16_t)bMx << 8);
}
#else
__device__ __forceinline__ void unpackE4m3x4ToF(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"((uint16_t)(w & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h23) : "h"((uint16_t)(w >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h01));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h23));
  f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
#else
  f0 = e4m3ToF((uint8_t)(w & 0xffu));
  f1 = e4m3ToF((uint8_t)((w >> 8) & 0xffu));
  f2 = e4m3ToF((uint8_t)((w >> 16) & 0xffu));
  f3 = e4m3ToF((uint8_t)(w >> 24));
#endif
}

// Fused producer helper 1 (v2): FP8 Ys (pkQ=true: SW32 [4h][64][32B]; pkQ=false: SW128 [64][128B]) -> 256B coalesced FP16 qMean.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, hardware cvt.rn.f16x2.e4m3x2, FP32 accumulation).
__device__ __forceinline__ void emitQ8(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pkQ = true) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  if (pkQ) {
    const uint8_t* base = Ys + (h << 11);
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
      float f0, f1, f2, f3;
      unpackE4m3x4ToF(w, f0, f1, f2, f3);
      s0 += f0; s1 += f1; s2 += f2; s3 += f3;
    }
  } else {
    const int c4 = (h << 5) + d4;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 4) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(Ys + (r << 7) + (c4 ^ ((r & 7) << 4)));
      float f0, f1, f2, f3;
      unpackE4m3x4ToF(w, f0, f1, f2, f3);
      s0 += f0; s1 += f1; s2 += f2; s3 += f3;
    }
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    s3 += __shfl_xor_sync(0xffffffffu, s3, o);
  }
  const float sv = (rGrp < 2) ? ((rGrp == 0) ? s0 : s1) : ((rGrp == 2) ? s2 : s3);
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      __float2half_rn(sv / fmaxf((float)tLen, 1.f));
}
#endif

#ifndef LF_FL16_SEER_MIN_N
#define LF_FL16_SEER_MIN_N 961      // (OpenBind-0, H100: the trunk +1.5% at 900 tokens, -5% at 961, -4% at 1,000, -9% at 1,400)
#endif
#ifndef LF_FL16_SEER_K
#define LF_FL16_SEER_K 6
#endif

#if LF_FL16_SP_SEER != 0
// 16-bit Fused producer helper 1: FP16 Ys (pack16=true: SW64 [4h][64][64B]; pack16=false: SW128 2x[64][128B]) -> 256B FP16 qMean.
__device__ __forceinline__ void emitQ16(const uint8_t* Ys, half* seerQ, int row, int j0, int n, int T, int c, bool pack16, float qMul) {
  const int h = c >> 5, lane = c & 31;
  const int d2 = (lane & 15) << 1, rGrp = lane >> 4;
  const int tLen = min(64, n - j0);
  float s0 = 0.f, s1 = 0.f;
  const int chunk = d2 >> 3, sub = (d2 & 7) << 1;
  if (pack16) {
    const uint8_t* base = Ys + (h << 12) + sub;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 2) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 6) + ((chunk ^ ((r >> 1) & 3)) << 4));
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
      s0 += f.x; s1 += f.y;
    }
  } else {
    const uint8_t* base = Ys + ((h >> 1) << 13) + sub;
    const int ch = ((h & 1) << 2) + chunk;
#pragma unroll 4
    for (int r = rGrp; r < tLen; r += 2) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 7) + ((ch ^ (r & 7)) << 4));
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w));
      s0 += f.x; s1 += f.y;
    }
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
  const float sv = (rGrp == 0) ? s0 : s1;
  seerQ[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d2 + rGrp)] =
      __float2half_rn(sv * (qMul / fmaxf((float)tLen, 1.f)));
}
// 16-bit Fused producer helper 2: FP16 Ys -> 256B coalesced FP16 tile-mean k_mean (stored in seerK buffer).
__device__ __forceinline__ void emitK16(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c, bool pack16) {
  emitQ16(Ys, reinterpret_cast<half*>(seerK), row, j0, n, T, c, pack16, 1.f);
}
#endif
// Fused producer helper 2: FP8 SW32 Ys [4h][64][32B] -> 256B coalesced exact {kMin, kMax} E4M3.
// 4-way row split + uint32 LDS.32 (16 steps vs 64, 0 SMEM bank conflicts, SIMD sign-magnitude bijection + __vminu4/__vmaxu4).
__device__ __forceinline__ void emitK8(const uint8_t* Ys, uint16_t* seerK, int row, int j0, int n, int T, int c) {
  const int h = c >> 5, lane = c & 31;
  const int d4 = (lane & 7) << 2, rGrp = lane >> 3;
  const int tLen = min(64, n - j0);
  const uint8_t* base = Ys + (h << 11);
  uint32_t mn = 0xffffffffu, mx = 0x00000000u;
#pragma unroll 4
  for (int r = rGrp; r < tLen; r += 4) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (r << 5) + (d4 ^ (((r >> 2) & 1) << 4)));
    const uint32_t s = w & 0x80808080u;
    const uint32_t m = s - (s >> 7);
    const uint32_t ord = w ^ (m | 0x80808080u);
    mn = __vminu4(mn, ord);
    mx = __vmaxu4(mx, ord);
  }
#pragma unroll
  for (int o = 8; o <= 16; o <<= 1) {
    mn = __vminu4(mn, __shfl_xor_sync(0xffffffffu, mn, o));
    mx = __vmaxu4(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  auto invOrd4 = [](uint32_t ord) __attribute__((always_inline)) -> uint32_t {
    const uint32_t neg = (~ord) & 0x80808080u;
    const uint32_t m = neg - (neg >> 7);
    return ord ^ (m | 0x80808080u);
  };
  const uint32_t bMn4 = invOrd4(mn), bMx4 = invOrd4(mx);
  const uint32_t sh = (uint32_t)(rGrp << 3);
  const uint8_t bMn = (uint8_t)((bMn4 >> sh) & 0xffu);
  const uint8_t bMx = (uint8_t)((bMx4 >> sh) & 0xffu);
  seerK[((size_t)row * (size_t)T + (size_t)(j0 >> 6)) * 128u + (size_t)((h << 5) + d4 + rGrp)] =
      (uint16_t)bMn | ((uint16_t)bMx << 8);
}

#if !defined(LF_TOUT90_TU) && !defined(LF_GOUT90_TU)
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      SeerQ* qMeta, uint16_t* kBox, float* rowLse, float* bTile, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream);
#if LF_FL16_SP_SEER != 0
inline LF_TLS uint64_t FL16_CHAIN_FLOOR_MASK = 0ull;
void launchMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads, int topK, uint64_t chainFloor,
                          half* qMean, const half* kMean, float* bMax,
                          uint32_t* spBuf, cudaStream_t stream);
#endif

inline void ckCuda(cudaError_t e) {
  if (e != cudaSuccess) {
    fprintf(stderr, "seer_meta: %s\n", cudaGetErrorString(e));
    exit(1);
  }
}

struct MetaBuf {
#if LF_FL_SP_SEER_V3 != 0
  uint16_t* qBox    = nullptr; // [MAX_N][MAX_TILES][128] u16 E4M3 {qMin, qMax} (16 MiB)
#else
  half*     qMean   = nullptr; // [MAX_N][MAX_TILES][128] FP16 (16 MiB)
#endif
  uint16_t* kBox    = nullptr; // [MAX_N][MAX_TILES][128] u16 E4M3 {kMin, kMax} (16 MiB)
  float*    rowLse  = nullptr; // [SELECTOR_HEADS][MAX_N][MAX_TILES] FP32 (1 MiB)
#if LF_FL_SP_SEER_V3 != 0
  float*    bLse    = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] FP32 (16 KiB)
#else
  float*    bMax    = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] FP32 (16 KiB)
#endif
  uint8_t*  tileBad = nullptr; // [SELECTOR_HEADS][MAX_TILES][MAX_TILES] (4 KiB)
  uint32_t* mask886 = nullptr; // [SELECTOR_HEADS][MAX_TILES] (512 B)
};

inline MetaBuf& metaDev() {
#if LF_FL_SP_SEER_V3 != 0
  static LF_TLS MetaBuf m[16]{};
  int dev = 0;
  ckCuda(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 16) {
    fprintf(stderr, "seer_meta: device %d out of range [0, 16)\n", dev);
    exit(1);
  }
  MetaBuf& mb = m[dev];
  if (!mb.qBox) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
    ckCuda(cudaMalloc(&mb.qBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&mb.kBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&mb.rowLse,  (size_t)SELECTOR_HEADS * MAX_N * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&mb.bLse,    (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&mb.tileBad, (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    ckCuda(cudaMalloc(&mb.mask886, (size_t)SELECTOR_HEADS * MAX_TILES * sizeof(uint32_t)));
  }
  return mb;
#else
  static LF_TLS MetaBuf m{};
  if (!m.qMean) {
    const size_t elems = (size_t)MAX_N * MAX_TILES * 128u;
    ckCuda(cudaMalloc(&m.qMean,   elems * sizeof(half)));
    ckCuda(cudaMalloc(&m.kBox,    elems * sizeof(uint16_t)));
    ckCuda(cudaMalloc(&m.rowLse,  (size_t)SELECTOR_HEADS * MAX_N * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.bMax,    (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(float)));
    ckCuda(cudaMalloc(&m.tileBad, (size_t)SELECTOR_HEADS * MAX_TILES * MAX_TILES * sizeof(uint8_t)));
    ckCuda(cudaMalloc(&m.mask886, (size_t)SELECTOR_HEADS * MAX_TILES * sizeof(uint32_t)));
  }
  return m;
#endif
}

inline void launchSelector(const half* bias, bool biasT, int n, int stride, int heads,
                           uint32_t* spBuf, cudaStream_t stream) {
  auto& m = metaDev();
#if LF_FL_SP_SEER_V3 != 0
  launchSelectorTU(bias, biasT, n, stride, heads,
                   m.qBox, m.kBox, m.rowLse, m.bLse, m.tileBad, m.mask886, spBuf, stream);
#else
  launchSelectorTU(bias, biasT, n, stride, heads,
                   m.qMean, m.kBox, m.rowLse, m.bMax, m.tileBad, m.mask886, spBuf, stream);
#endif
}
#if LF_FL16_SP_SEER != 0
struct MetaBuf16 {
  half*     qMean   = nullptr; // [MAX_N16][MAX_TILES16][128] FP16 (64 MiB)
  half*     kMean   = nullptr; // [MAX_N16][MAX_TILES16][128] FP16 (64 MiB)
  float*    bMax    = nullptr; // [4][MAX_TILES16][MAX_TILES16] FP32 (64 KiB)
  uint32_t* spBuf64 = nullptr; // 16 u32 header + [MAX_RG4_16][4][64] u64 (2.1 MiB)
};
inline MetaBuf16& metaDev16() {
  static LF_TLS MetaBuf16 m{};
  return m;
}
inline bool launchMeanSelector(const half* bias, bool biasT, int n, int stride, int heads, cudaStream_t stream) {
  auto& m = metaDev16();
  if (!m.spBuf64 || !bias || heads != SELECTOR_HEADS || n < LF_FL16_SEER_MIN_N || n > MAX_N16 ||
      stride < n || (n + 63) / 64 < 4) return false;
  launchMeanSelectorTU(bias, biasT, n, stride, heads, LF_FL16_SEER_K, FL16_CHAIN_FLOOR_MASK,
                       m.qMean, m.kMean, m.bMax, m.spBuf64, stream);
  return true;
}
#endif
#endif

}  // namespace seer
#endif
