// colfp8_90.h - Hopper (sm_90a) FP32-accum E4M3 packed contiguous MSA Column Attention for cf-af2 --fp8 (LF_AF2_COL_FP8):
//   1. colQkvgE8F32PackK:   2-WG double-buffered FP32-accum E4M3 (m64n128k32.f32.e4m3.e4m3) reusing standard f8m::W
//                           from transposed [L, N, 256] xn8 -> contiguous per-(col, h) item [Q8_sw32 | K8_sw32 | V16_sw64 | G8_lin]
//                           (16-bit half V16, never byte V; 80 KB/item at N<=512).
//   2. colFlash90E8PackK:   4-WG 2-slot single-TMA 1D bulk load of entire (col, h) item, speculative/exact online
//                           softmax (APPROX slack +2/+7; exact when !APPROX), E4M3 Q8*K8 + 16-bit V16 (FP32 PV for N<449 or
//                           PV_HACC_OFF or PV_HACC_HOLD, otherwise pvOvf-guarded FP16 PV for 449<=N<=512),
//                           SMEM G8 -> 3D TMA bulk store O8 into [N, L, 256].
//   3. Output + residual + LN reuses rowfp8_90::outLn90E8F32K<0> (FP32-accum E4M3 -> exact 2-pass LN -> F8_TR_LN).
// Default 1 (opt-out via --define=LF_AF2_COL_FP8=0); composable with LF_AF2_ROW_FP8=0 or 1; --fp8 (non-approx) only.
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include "rowfp8_90.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

#ifndef LF_AF2_COL_FP8
#define LF_AF2_COL_FP8 1
#endif

namespace colfp8_90 {

constexpr int MIN_ROWS = 64;
constexpr int MAX_ROWS = 512;
constexpr int PV_HACC_MIN_ROWS = 449;
constexpr float OUT_E8_SCALE = rowfp8_90::OUT_E8_SCALE;

struct ColQkvgE8F32Params {
  CUtensorMap tm_x;        // xn8 [L, N, 256] e4m3 -> {256, N, L} SW128B, box {128, 64, 1}
  CUtensorMap tm_w;        // W8  [1024, 256] e4m3 -> {256, 1024, 1} SW128B, box {128, 128, 1}
  const float* gb;         // [256] gate bias
  uint8_t* colPack;        // [L * 8, itemBytes]
  float sQ, sK, sV, sG, gbScale;
  int L, N, KT, totalKT, totalPairs;
  int secBytes;            // KT * 2048
  int vSecBytes;           // KT * 4096
  int itemBytes;           // 3 * secBytes + vSecBytes (= KT * 10240)
};

struct ColFlashE8Params {
  CUtensorMap mo;          // out8 [N, L, 256] e4m3 -> {256, L, N} SWIZZLE_NONE, box {32, 1, 64}
  const uint8_t* colPack;  // [L * 8, itemBytes]
  unsigned* pvOvf;         // non-null when HACC=true
  float outScale;          // OUT_E8_SCALE (= 16.f)
  float onesVal;           // vs (= 1/32 for HACC=true, 1.f for HACC=false)
  int L, N, KT, items;
  int secBytes;            // KT * 2048
  int vSecBytes;           // KT * 4096
  int itemBytes;           // 3 * secBytes + vSecBytes
};

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline bool tu_ready(cudaStream_t stream) { return false; }
inline void tu_launchColQkvgE8F32(const ColQkvgE8F32Params* p, int grid, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchColFlashE8(bool hacc, bool approx, const ColFlashE8Params* p, int grid, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
bool tu_ready(cudaStream_t stream);
void tu_launchColQkvgE8F32(const ColQkvgE8F32Params* p, int grid, cudaStream_t stream);
void tu_launchColFlashE8(bool hacc, bool approx, const ColFlashE8Params* p, int grid, cudaStream_t stream);
#endif

#if !defined(LF_COLFP8_90_TU)

inline bool on() {
  static const bool hw = (LF_AF2_COL_FP8 != 0) && hopperKernels() && !LF_FP8_EMULATE;
  return hw && !lfmath::allowApprox();
}

inline int smCount() {
  return rowfp8_90::smCount();
}

inline size_t colPackBytes(int L, int N) {
  const int KT = (N + 63) / 64;
  return (size_t)L * 8u * (size_t)(KT * 10240);
}

inline bool wantTrans(int rowsN, size_t rows, size_t msaLive) {
  return on() && rowsN >= MIN_ROWS && rowsN <= MAX_ROWS && rows > 2048 && (!msaLive || msaLive >= rows) &&
         tu_ready(STREAM) && rowfp8_90::tu_outLnReady(STREAM);
}

inline bool canRun(const void* xn8, const void* wq8, const void* wo8,
                   const void* colPack, const void* o8, const void* outBias,
                   const void* msa, const void* xt, const float* lnS, const float* lnO,
                   int L, int N, size_t rows, bool allowNullXt = false) {
  if (!on() || !xn8 || !wq8 || !wo8 || !colPack || !o8 || !outBias || !msa || (!xt && !allowNullXt) || !lnS || !lnO) return false;
  if (L < 1 || N < MIN_ROWS || N > MAX_ROWS || rows <= 2048 || rows > (size_t)0x7fffffff) return false;
  if ((((uintptr_t)xn8 | (uintptr_t)wq8 | (uintptr_t)wo8 | (uintptr_t)colPack | (uintptr_t)o8 |
        (uintptr_t)msa | (uintptr_t)xt | (uintptr_t)lnS | (uintptr_t)lnO) & 15u) != 0)
    return false;
  return tu_ready(STREAM) && rowfp8_90::tu_outLnReady(STREAM);
}

inline void runColAttn(const f8m::F8* xn8, const f8m::W& wq8, const float* gateBias,
                       uint8_t* colPack, uint8_t* out8, int L, int N, float scale) {
  constexpr float kLog2E = 1.44269504088896340736f;
  const int KT = (N + 63) / 64;
  const int totalKT = L * KT;
  const int totalPairs = (totalKT + 1) / 2;
  const int secBytes = KT * 2048;
  const int vSecBytes = KT * 4096;
  const int itemBytes = 3 * secBytes + vSecBytes;
  const bool usePvHacc = (!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && N >= PV_HACC_MIN_ROWS);
  const float vs = usePvHacc ? ldexpf(1.f, -5) : 1.f;
  const int sms = smCount();

  ColQkvgE8F32Params qp{};
  qp.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, xn8,
                       { 256ull, (uint64_t)N, (uint64_t)L },
                       { 256ull, (uint64_t)N * 256ull },
                       { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wq8.wt,
                       { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                       { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.gb = gateBias;
  qp.colPack = colPack;
  const float base = wq8.inv / f8m::XN_SCALE;
  qp.sQ = base * (scale * kLog2E * 0.25f);
  qp.sK = base * 4.f;
  qp.sV = base * vs;
  qp.sG = base * 16.f;
  qp.gbScale = 16.f;
  qp.L = L; qp.N = N; qp.KT = KT; qp.totalKT = totalKT; qp.totalPairs = totalPairs;
  qp.secBytes = secBytes; qp.vSecBytes = vSecBytes; qp.itemBytes = itemBytes;
  tu_launchColQkvgE8F32(&qp, std::min(totalPairs, sms), STREAM);
  CK(cudaGetLastError());

  ColFlashE8Params fp{};
  fp.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out8,
                     { 256ull, (uint64_t)L, (uint64_t)N },
                     { 256ull, (uint64_t)L * 256ull },
                     { 32u, 1u, 64u }, CU_TENSOR_MAP_SWIZZLE_NONE);
  fp.colPack = colPack;
  fp.pvOvf = usePvHacc ? fl90::pvOvfDev() : nullptr;
  if (usePvHacc) fl90::PV_HACC_USED = true;
  fp.outScale = OUT_E8_SCALE;
  fp.onesVal = vs;
  fp.L = L; fp.N = N; fp.KT = KT; fp.items = L * 8;
  fp.secBytes = secBytes; fp.vSecBytes = vSecBytes; fp.itemBytes = itemBytes;
  tu_launchColFlashE8(usePvHacc, fl90::approxExpAllowed(), &fp, std::min(fp.items, sms), STREAM);
  CK(cudaGetLastError());
}

#endif  // !LF_COLFP8_90_TU
}  // namespace colfp8_90
