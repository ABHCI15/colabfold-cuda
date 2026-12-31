// rowfp8_90.h - Hopper (sm_90a) FP32-accum E4M3 MSA Row Attention front/back kernels for cf-af2 --fp8 (LF_AF2_ROW_FP8):
//   1. rowQkvgE8F32K:  W-resident FP32-accum E4M3 xn8 * W8^T -> Q8 / K8 / V16 (16-bit half) / G8 for fl90::runGated8<32>.
//   2. outLn90E8F32K:  W-resident double-buffered FP32-accum E4M3 O8 * W8^T + bias + BF16 msa residual -> exact 2-pass LN -> xn8.
// Strictly finer than --approx's msa90 path: FP32 accum throughout QKVG and OutLn, 16-bit V16 (never byte V),
// reusing existing fl90::runGated8<32> (same approxExpAllowed() as baseline cf-af2 msaFlash; FP32 PV accum for L<449 or PV_HACC_OFF).
// On since its score (81 complexes, two seeds: the same share acceptable, DockQ -0.0016 [-0.0048, +0.0014]); --define=LF_AF2_ROW_FP8=0 takes it
// out. Under --fp8 without --approx only.
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

#ifndef LF_AF2_ROW_FP8
#define LF_AF2_ROW_FP8 1
#endif
#ifndef LF_AF2_COL_FP8
#define LF_AF2_COL_FP8 1
#endif
#ifndef LF_AF2_EXACT_HALVELAST
#define LF_AF2_EXACT_HALVELAST 0
#endif

namespace rowfp8_90 {

constexpr float OUT_E8_SCALE = 16.f;

struct QkvgParams {
  CUtensorMap mx;        // xn8 [rows, 256] e4m3, box {128, 128, 1}, SW128B
  CUtensorMap mw;        // W8  [1024, 256] e4m3, box {128, 256, 1}, SW128B
  const float* gb;       // [256] gate bias (colGrp == 3)
  uint8_t* y;            // [rows, 2048] bytes: Q8(+0), K8(+512), V16(+1024), G8(+1536)
  int rows, tiles, ctasPerGrp;
#if LF_AF2_EXACT_HALVELAST
  int half0;
#endif
  float sQ, sK, sV, sG, gbScale;
};

struct OutLnParams {
  CUtensorMap tm_o;      // O8 [rows, 256] e4m3, box {128, 128, 1}, SW128B
  CUtensorMap tm_w;      // W8 [256, 256] e4m3, box {128, 256, 1}, SW128B
  const float* bias;
  __nv_bfloat16* msa;
  const float* lnS;
  const float* lnO;
  uint8_t* xn;           // F8_COL_LN [rows, 256] e4m3 at 16.f
  float outScale;        // wo8.inv / OUT_E8_SCALE
  long long rows;
  int tiles;
#if LF_AF2_EXACT_HALVELAST
  int half0;
#endif
  int N, L;              // used when transMode == 1 ([N, L] -> [L, N])
  int transMode;         // 0 = row-major, 1 = [N, L] -> [L, N]
};

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline bool tu_ready(cudaStream_t stream) { return false; }
inline bool tu_outLnReady(cudaStream_t stream) { return false; }
inline void tu_launchRowQkvgE8F32(const QkvgParams* p, int grid, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchOutLn90E8F32(const OutLnParams* p, int grid, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
bool tu_ready(cudaStream_t stream);
bool tu_outLnReady(cudaStream_t stream);
void tu_launchRowQkvgE8F32(const QkvgParams* p, int grid, cudaStream_t stream);
void tu_launchOutLn90E8F32(const OutLnParams* p, int grid, cudaStream_t stream);
#endif

#if !defined(LF_ROWFP8_90_TU)

inline bool on() {
  static const bool hw = (LF_AF2_ROW_FP8 != 0) && hopperKernels() && !LF_FP8_EMULATE;
  return hw && !lfmath::allowApprox();
}

inline int smCount() {
  static const int sms = [] {
    int dev, s;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s;
  }();
  return sms;
}

inline bool canRun(const void* xn8, const void* wq8, const void* wo8,
                   const void* qkvg8, const void* o8, const void* outBias,
                   const void* msa, const void* xn2,
                   const float* lnS, const float* lnO, size_t rows) {
  if (!on() || !xn8 || !wq8 || !wo8 || !qkvg8 || !o8 || !outBias || !msa || !xn2 || !lnS || !lnO) return false;
  if (rows <= 2048 || rows > (size_t)0x7fffffff) return false;
  if ((((uintptr_t)xn8 | (uintptr_t)wq8 | (uintptr_t)wo8 | (uintptr_t)qkvg8 | (uintptr_t)o8 |
        (uintptr_t)msa | (uintptr_t)xn2 | (uintptr_t)lnS | (uintptr_t)lnO) & 15u) != 0)
    return false;
  return smCount() >= 4 && tu_ready(STREAM);
}

inline void runQkvg(const f8m::F8* xn8, const f8m::W& wq8, const float* gateBias,
                    uint8_t* qkvg8, size_t rows, float attnScale, float vScale) {
  const int sms = smCount();
  constexpr float kLog2E = 1.44269504088896340736f;
  QkvgParams p{};
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, xn8,
                    { 256ull, (uint64_t)rows, 1ull }, { 256ull, (uint64_t)rows * 256ull },
                    { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wq8.wt,
                    { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                    { 128u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gb = gateBias;
  p.y = qkvg8;
  p.rows = (int)rows;
#if LF_AF2_EXACT_HALVELAST
  {
    const int orig = (int)((rows + 127) / 128);
    const int cap = sms / 4;
    const int full = (cap > 0) ? (orig / cap) * cap : 0;
    const int rest = orig - full;
    if (full > 0 && rest > 0 && 2 * rest <= cap) {
      p.half0 = full;
      p.tiles = full + 2 * rest;
    } else {
      p.half0 = 0;
      p.tiles = orig;
    }
    p.ctasPerGrp = std::min(p.tiles, cap);
  }
#else
  p.tiles = (int)((rows + 127) / 128);
  p.ctasPerGrp = std::min(p.tiles, sms / 4);
#endif
  const float base = wq8.inv / f8m::XN_SCALE;
  p.sQ = base * (attnScale * kLog2E * 0.25f);
  p.sK = base * 4.f;
  p.sV = base * vScale;
  p.sG = base * 16.f;
  p.gbScale = 16.f;
  tu_launchRowQkvgE8F32(&p, 4 * p.ctasPerGrp, STREAM);
  CK(cudaGetLastError());
}

inline void runOutLn(const uint8_t* O8, const f8m::W& wo8, const float* bias,
                     __nv_bfloat16* msa, const float* lnS, const float* lnO,
                     f8m::F8* xn8, size_t rows, int transMode = 0, int transN = 0, int transL = 0) {
  OutLnParams p{};
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, O8,
                      { 256ull, (uint64_t)rows, 1ull }, { 256ull, (uint64_t)rows * 256ull },
                      { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.wt,
                      { 256ull, 256ull, 1ull }, { 256ull, 256ull * 256ull },
                      { 128u, 256u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bias = bias; p.msa = msa; p.lnS = lnS; p.lnO = lnO;
  p.xn = reinterpret_cast<uint8_t*>(xn8);
  p.outScale = wo8.inv / OUT_E8_SCALE;
  p.rows = (long long)rows;
#if LF_AF2_EXACT_HALVELAST
  {
    const int orig = (int)((rows + 127) / 128);
    const int cap = smCount();
    const int full = (cap > 0) ? (orig / cap) * cap : 0;
    const int rest = orig - full;
    if (full > 0 && rest > 0 && 2 * rest <= cap) {
      p.half0 = full;
      p.tiles = full + 2 * rest;
    } else {
      p.half0 = 0;
      p.tiles = orig;
    }
  }
#else
  p.tiles = (int)((rows + 127) / 128);
#endif
  p.N = transN;
  p.L = transL;
  p.transMode = transMode;
  tu_launchOutLn90E8F32(&p, std::min(p.tiles, smCount()), STREAM);
  CK(cudaGetLastError());
}

#endif  // !LF_ROWFP8_90_TU
}  // namespace rowfp8_90
