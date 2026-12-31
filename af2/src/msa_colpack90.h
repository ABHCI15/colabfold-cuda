// msa_colpack90.h - Track A9-1 Hopper (sm_90a) Pre-Packed Contiguous MSA Column Attention:
//   1. msaColQkvgE8PackK:   4-WG BM=256 (1 col x 4 kt) double-buffered Ys0/Ys1 E4M3 QKVG ->
//                           contiguous [col, h] 68 KB (at N<=512) item: [Q_sw32 | K_sw32 | VT+Ones_sw64 | G_lin].
//   2. msaColFlash90E8PackK: 3-slot 1D single-TMA bulk load (68 KB/item), ZERO barWait in kt loop,
//                           ZERO V transpose, pv8Code + prmt6420 + mmaOL_H8 (1979 TFLOP/s),
//                           full Q0*K(kt+1)/P1*V(kt) overlap, SMEM G, 3D TMA store O!
//   3. msaColQkvgF16PackK:  4-WG BM=256 F16 QKVG -> contiguous [col, h]
//                           [Q16_sw64 | K16_sw64 | V16_sw64] (96 KB) + [G8_lin] (16 KB; or 32 KB G16).
//   4. msaColFlash90F16PackK: 2-slot 1D single-TMA bulk load (96 KB/item), ZERO barWait in kt loop,
//                           ex2h2Fold192s + mmaOL_H16 (989 TFLOP/s), full Q0*K(kt+1)/P1*V(kt) overlap!
// All .f16 accumulators guarded by HMNMX2.NAN pvOvf with automatic FP32 fallback.
// Opt-out: -DLF_AF2_COLPACK90=0.
//
// ----------------------------------------------------------------------------
// "THE BEER-WARE LICENSE" (Revision 42):
// Adapted from af3/src/{flash90_4x4_8_tu.cu, flash90_4x4_16_tu.cu, flash90_kern.cuh} & af2/src/msa_attn90_tu.cu
// in localfold/colabfold-challenge. As long as you retain this notice you can do
// whatever you want with this stuff. If we meet some day, and you think this
// stuff is worth it, you can buy the original authors a beer in return.
// ----------------------------------------------------------------------------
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
#include <array>

#ifndef LF_AF2_LASTROUND
#define LF_AF2_LASTROUND 1     // (the partly filled last round of the MSA kernels shared out, same bytes)
#endif
#ifndef LF_AF2_COLPACK90
#define LF_AF2_COLPACK90 1      // (--approx arithmetic; scored on 81 complexes, four seeds: FASTER.md)
#endif
// The column attention's next scores under way while a softmax runs (449 to 512 rows; same bytes)
#ifndef LF_AF2_COLATT_AHEAD
#define LF_AF2_COLATT_AHEAD 1
#endif
#ifndef LF_AF2_COLPACK_G8
#define LF_AF2_COLPACK_G8 1
#endif

namespace colpack90 {

constexpr float E8_OUT_SCALE = 16.f;

struct ColQkvgE8PackParams {
  CUtensorMap tm_x;        // xn8 [L, N, 256] -> {256, N, L} SW128B, box {128, 64, 1}
  CUtensorMap tm_w;        // W K-major e4m3 [1024 n][256 k]: box {128, 128, 1}, SW128B
  const float* gb;         // [256] gate bias
  uint8_t* colPack;        // [L * 8, itemBytes]
  unsigned* pvOvf;
  float sQ, sK, sV, sG, gbScale;
  int L, N, KT, kGroups, totalTiles;
  int full, parts;         // tiles in whole rounds; blocks a tile of the last round is split over (set by the launcher)
  int secBytes;            // KT * 2048
  int vtSecBytes;          // KT * 2560
  int itemBytes;           // 3 * secBytes + vtSecBytes
};

struct ColFlashE8PackParams {
  CUtensorMap mo;          // out8 [N, L, 256] -> {256, L, N} SWIZZLE_NONE, box {32, 1, 64}
  const uint8_t* colPack;  // [L * 8, itemBytes]
  unsigned* pvOvf;
  float outScale;          // E8_OUT_SCALE (= 16.f)
  float invSG;             // 1.f / 255.f (G8) or 1.f / 16.f (E4M3 when LF_AF2_COLPACK_G8=0)
  int L, N, KT, items;
  int secBytes;            // KT * 2048
  int vtSecBytes;          // KT * 2560
  int itemBytes;           // 3 * secBytes + vtSecBytes
};

struct ColQkvgF16PackParams {
  CUtensorMap tm_x;        // xn16 [L, N, 256] half -> {256, N, L} SW128B, box {64, 64, 1}
  CUtensorMap tm_w;        // W K-major half [1024 n][256 k]: box {64, 128, 1}, SW128B
  const float* gb;         // [256] gate bias
  uint8_t* qkvPack;        // [L * 8, 3 * KT * 4096]
  uint8_t* gPack;          // [L * 8, gSecBytes]
  unsigned* pvOvf;
  float sQ, sV;            // sQ = scale * LOG2E, sV = 2^-5
  int L, N, KT, kGroups, totalTiles;
  int full, parts;         // tiles in whole rounds; blocks a tile of the last round is split over (set by the launcher)
  int secBytes;            // KT * 4096
  int gSecBytes;           // KT * 2048 (G8) or KT * 4096 (F16)
  int itemBytes;           // 3 * secBytes
};

struct ColFlashF16PackParams {
  CUtensorMap mo;          // out [N, L, 256] half or bf16 -> {256, L, N} SWIZZLE_NONE, box {32, 1, 64}
  const uint8_t* qkvPack;  // [L * 8, 3 * KT * 4096]
  const uint8_t* gPack;    // [L * 8, gSecBytes]
  void* out;               // [N, L, 256] bf16 or half (when outHalf=true)
  unsigned* pvOvf;
  float outScale;          // 1.f / sV (= 32.f)
  int L, N, KT, items;
  int secBytes;            // KT * 4096
  int gSecBytes;           // KT * 2048 (G8) or KT * 4096 (F16)
  int itemBytes;           // 3 * secBytes
  bool outHalf;
};

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_launchColQkvgE8Pack(const ColQkvgE8PackParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchColFlashE8Pack(bool approx, const ColFlashE8PackParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchColQkvgF16Pack(const ColQkvgF16PackParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_launchColFlashF16Pack(bool approx, const ColFlashF16PackParams* p, int sms, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void tu_launchColQkvgE8Pack(const ColQkvgE8PackParams* p, int sms, cudaStream_t stream);
void tu_launchColFlashE8Pack(bool approx, const ColFlashE8PackParams* p, int sms, cudaStream_t stream);
void tu_launchColQkvgF16Pack(const ColQkvgF16PackParams* p, int sms, cudaStream_t stream);
void tu_launchColFlashF16Pack(bool approx, const ColFlashF16PackParams* p, int sms, cudaStream_t stream);
#endif

#if !defined(LF_COLPACK90_TU)

// (the f16 form, H100: +0.7 to +12% of the fold at 70 to 400 rows, -0.7 to -1.1% at 508)
constexpr int MIN_ROWS16 = 480;
inline bool on() {
  static const bool hw = (LF_AF2_COLPACK90 != 0) && hopperKernels();
  return hw && lfmath::allowApprox();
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

inline size_t colPackE8Bytes(int L, int N) {
  const int KT = (N + 63) / 64;
  return (size_t)L * 8u * (size_t)(3 * KT * 2048 + KT * 2560);
}

inline bool runColE8Packed(const f8m::F8* xn8, const msa90::W8Hacc& w8, const float* gateBias,
                           uint8_t* colPack, uint8_t* out8, int L, int N, float scale) {
  if (!on() || !msa90::haccOk() || !xn8 || !colPack || !out8 || N < 64 || N > 512 || L < 1) return false;
  constexpr float kLog2E = 1.44269504088896340736f;
  const int KT = (N + 63) / 64;
  const int kGroups = (KT + 3) / 4;
  const int secBytes = KT * 2048;
  const int vtSecBytes = KT * 2560;
  const int itemBytes = 3 * secBytes + vtSecBytes;

  ColQkvgE8PackParams qp{};
  qp.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, xn8,
                       { 256ull, (uint64_t)N, (uint64_t)L },
                       { 256ull, (uint64_t)N * 256ull },
                       { 128u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.wt,
                       { 256ull, 1024ull, 1ull }, { 256ull, 1024ull * 256ull },
                       { 128u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.gb = gateBias;
  qp.colPack = colPack;
  qp.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  const float base = w8.inv / f8m::XN_SCALE;
  qp.sQ = base * 0.25f * scale * kLog2E;
  qp.sK = base * 4.f;
  qp.sV = base * 0.0625f;
#if LF_AF2_COLPACK_G8
  qp.sG = base * 0.5f;
  qp.gbScale = 0.5f;
#else
  qp.sG = base * 16.f;
  qp.gbScale = 16.f;
#endif
  qp.L = L; qp.N = N; qp.KT = KT; qp.kGroups = kGroups; qp.totalTiles = L * kGroups;
  qp.secBytes = secBytes; qp.vtSecBytes = vtSecBytes; qp.itemBytes = itemBytes;
  tu_launchColQkvgE8Pack(&qp, smCount(), STREAM);
  CK(cudaGetLastError());

  ColFlashE8PackParams fp{};
  fp.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out8,
                     { 256ull, (uint64_t)L, (uint64_t)N },
                     { 256ull, (uint64_t)L * 256ull },
                     { 32u, 1u, 64u }, CU_TENSOR_MAP_SWIZZLE_NONE);
  fp.colPack = colPack;
  fp.pvOvf = fl90::pvOvfDev();
  fp.outScale = E8_OUT_SCALE;
  fp.invSG = (LF_AF2_COLPACK_G8 != 0) ? (1.f / 255.f) : (1.f / 16.f);
  fp.L = L; fp.N = N; fp.KT = KT; fp.items = L * 8;
  fp.secBytes = secBytes; fp.vtSecBytes = vtSecBytes; fp.itemBytes = itemBytes;
  tu_launchColFlashE8Pack(fl90::approxExpAllowed(), &fp, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

inline size_t colPackF16Bytes(int L, int N) {
  const int KT = (N + 63) / 64;
  const int gTileB = (LF_AF2_COLPACK_G8 != 0) ? 2048 : 4096;
  return (size_t)L * 8u * (size_t)(3 * KT * 4096 + KT * gTileB);
}

inline bool runColF16Packed(const half* xn16, const half* wQkvg, const float* gateBias,
                            uint8_t* buf, void* out, int L, int N, float scale, bool outHalf = false) {
  if (!on() || !msa90::haccOk() || !xn16 || !wQkvg || !buf || !out || N < 64 || N > 512 || L < 1) return false;
  constexpr float kLog2E = 1.44269504088896340736f;
  const int KT = (N + 63) / 64;
  const int kGroups = (KT + 3) / 4;
  const int secBytes = KT * 4096;
  const int gSecBytes = KT * ((LF_AF2_COLPACK_G8 != 0) ? 2048 : 4096);
  const int itemBytes = 3 * secBytes;
  const size_t qkvBytes = (size_t)L * 8u * (size_t)itemBytes;
  uint8_t* qkvPack = buf;
  uint8_t* gPack = buf + qkvBytes;
  const float vs = ldexpf(1.f, -5);

  const half* wk = ptc::kMajor(wQkvg, 256, 1024);
  ColQkvgF16PackParams qp{};
  qp.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, xn16,
                       { 256ull, (uint64_t)N, (uint64_t)L },
                       { 256ull * 2ull, (uint64_t)N * 256ull * 2ull },
                       { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wk,
                       { 256ull, 1024ull, 1ull }, { 256ull * 2ull, 1024ull * 256ull * 2ull },
                       { 64u, 128u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B);
  qp.gb = gateBias;
  qp.qkvPack = qkvPack;
  qp.gPack = gPack;
  qp.pvOvf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  qp.sQ = scale * kLog2E;
  qp.sV = vs;
  qp.L = L; qp.N = N; qp.KT = KT; qp.kGroups = kGroups; qp.totalTiles = L * kGroups;
  qp.secBytes = secBytes; qp.gSecBytes = gSecBytes; qp.itemBytes = itemBytes;
  tu_launchColQkvgF16Pack(&qp, smCount(), STREAM);
  CK(cudaGetLastError());

  ColFlashF16PackParams fp{};
  fp.mo = tc5a::map3(outHalf ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, out,
                     { 256ull, (uint64_t)L, (uint64_t)N },
                     { 256ull * 2ull, (uint64_t)L * 256ull * 2ull },
                     { 32u, 1u, 64u }, CU_TENSOR_MAP_SWIZZLE_NONE);
  fp.qkvPack = qkvPack;
  fp.gPack = gPack;
  fp.out = out;
  fp.pvOvf = fl90::pvOvfDev();
  fp.outScale = 1.f / vs;
  fp.L = L; fp.N = N; fp.KT = KT; fp.items = L * 8;
  fp.secBytes = secBytes; fp.gSecBytes = gSecBytes; fp.itemBytes = itemBytes;
  fp.outHalf = outHalf;
  tu_launchColFlashF16Pack(fl90::approxExpAllowed(), &fp, smCount(), STREAM);
  CK(cudaGetLastError());
  return true;
}

#endif  // !defined(LF_COLPACK90_TU)

}  // namespace colpack90
