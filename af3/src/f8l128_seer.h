// f8l128_seer.h - Opt-in damped anisotropic box (dot + 0.5*lin + 0.25*box) + max_q Row-LSE Bias
// + Log-Value-RMS Top-K BK=64 block-sparse FP8 (e4m3) RR4=4 D=32 grid attention for sm_120 (Blackwell).
// Separate TU (f8l128_seer_tu.cu); dormant and zero-symbol when LF_F8L128_SEER == 0.
// Non-finite sampling disclosure: when STRIDE > 1, f8SeerStatsQKVK samples every STRIDE-th
// key in Q8/K8 and 1-2 full 16-key sub-blocks in Vt8; unsampled NaN/Inf tiles are caught
// by f8SeerBiasLseK (full bias scan) and flash8L128Bf16G16MaskedK's output pvOvf trap.
#pragma once
#ifndef LF_F8L128_SEER
#define LF_F8L128_SEER 0
#endif
#if LF_F8L128_SEER != 0 && LF_F8L128_SEER != 1
#error "LF_F8L128_SEER must be 0 or 1"
#endif
#ifndef LF_F8L128_SEER_ENV
#define LF_F8L128_SEER_ENV 0
#endif
#ifndef LF_F8L128_SEER_K
#define LF_F8L128_SEER_K 8
#endif
#ifndef LF_F8L128_SEER_STRIDE
#define LF_F8L128_SEER_STRIDE 4
#endif
#ifndef LF_F8L128_SEER_BMODE
#define LF_F8L128_SEER_BMODE 1
#endif
#ifndef LF_F8L128_SEER_MIN_N
#define LF_F8L128_SEER_MIN_N 512
#endif
#ifndef LF_F8L128_SEER_MAX_N
#define LF_F8L128_SEER_MAX_N 4096
#endif

#if LF_F8L128_SEER
#if LF_F8L128_SEER_ENV != 0 && LF_F8L128_SEER_ENV != 1
#error "LF_F8L128_SEER_ENV must be 0 or 1"
#endif
#if LF_F8L128_SEER_K < 2 || LF_F8L128_SEER_K > 64
#error "LF_F8L128_SEER_K must be in [2, 64]"
#endif
#if LF_F8L128_SEER_STRIDE != 1 && LF_F8L128_SEER_STRIDE != 2 && LF_F8L128_SEER_STRIDE != 4 && LF_F8L128_SEER_STRIDE != 8
#error "LF_F8L128_SEER_STRIDE must be 1, 2, 4, or 8"
#endif
#if LF_F8L128_SEER_BMODE < 0 || LF_F8L128_SEER_BMODE > 2
#error "LF_F8L128_SEER_BMODE must be 0, 1, or 2"
#endif
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TLS
#define LF_TLS
#endif

namespace f8l128_seer {

inline LF_TLS bool SPARSE_PASS = false;
inline LF_TLS uint64_t CHAIN_FLOOR_MASK = 0ull;

constexpr int BQ = 128;
constexpr int BK = 64;
constexpr int RR4 = 4;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int D = 32;
constexpr int LDB8 = 64;
constexpr size_t F8_STAGE = (size_t)RR4 * (BK * D + D * BK) + (size_t)BQ * LDB8 * 2;  // 32,768 B
constexpr size_t SMEM = 2 * F8_STAGE;                                                 // 65,536 B

inline bool runtimeEnabled() {
#if LF_F8L128_SEER_ENV
  const char* s = std::getenv("LF_F8L128_SEER");
  if (!s || !*s || std::strcmp(s, "1") == 0) return true;
  return false;
#else
  return true;
#endif
}

inline int runtimeTopK() {
#if LF_F8L128_SEER_ENV
  const char* s = std::getenv("LF_F8L128_SEER_K");
  if (!s) return LF_F8L128_SEER_K;
  if (!*s || s[0] < '0' || s[0] > '9') return 0;
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < 2 || v > 64) return 0;
  return (int)v;
#else
  return LF_F8L128_SEER_K;
#endif
}

inline int runtimeStride() {
#if LF_F8L128_SEER_ENV
  const char* s = std::getenv("LF_F8L128_SEER_S");
  if (!s) return LF_F8L128_SEER_STRIDE;
  if (std::strcmp(s, "1") == 0) return 1;
  if (std::strcmp(s, "2") == 0) return 2;
  if (std::strcmp(s, "4") == 0) return 4;
  if (std::strcmp(s, "8") == 0) return 8;
  return 0;
#else
  return LF_F8L128_SEER_STRIDE;
#endif
}

inline int runtimeBMode() {
#if LF_F8L128_SEER_ENV
  const char* s = std::getenv("LF_F8L128_SEER_BMODE");
  if (!s) return LF_F8L128_SEER_BMODE;
  if (std::strcmp(s, "0") == 0) return 0;
  if (std::strcmp(s, "1") == 0) return 1;
  if (std::strcmp(s, "2") == 0) return 2;
  return -1;
#else
  return LF_F8L128_SEER_BMODE;
#endif
}

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

inline size_t workspaceBytes(int n, int rows, int heads) {
  if (n <= 0 || rows <= 0 || heads <= 0) return 0;
  const int Tq = (n + BQ - 1) / BQ;
  const int Tk = (n + BK - 1) / BK;
  const int Wd = heads * D;
  const int rg4 = (rows + RR4 - 1) / RR4;
  const size_t qBytes = align256((size_t)rows * (size_t)Tq * (size_t)Wd * sizeof(half));
  const size_t kBytes = align256((size_t)rows * (size_t)Tk * (size_t)Wd * sizeof(half));
  const size_t vBytes = align256((size_t)rows * (size_t)Tk * (size_t)heads * sizeof(half));
  const size_t bBytes = align256((size_t)heads * (size_t)Tq * (size_t)Tk * sizeof(float));
  const size_t mBytes = align256((size_t)rg4 * (size_t)heads * (size_t)Tq * sizeof(uint64_t));
  return 2u * qBytes + 2u * kBytes + vBytes + bBytes + mBytes;
}

inline bool eligible(int n, int heads, size_t rows, int stride, int NK) {
  return n >= LF_F8L128_SEER_MIN_N && n <= LF_F8L128_SEER_MAX_N &&
         heads > 0 && heads <= 65535 && rows > 0 && rows <= 65535 &&
         stride >= n && (stride & 7) == 0 && NK >= n && (NK & 63) == 0;
}

#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool ready(cudaStream_t) { return false; }

inline bool launch(const half*, const uint8_t*, const uint8_t*, const uint8_t*,
                   const half*, int, __nv_bfloat16*,
                   int, int, int, size_t, int,
                   size_t, size_t,
                   int, uint8_t*, size_t,
                   unsigned*, cudaStream_t,
                   int = LF_F8L128_SEER_STRIDE, int = LF_F8L128_SEER_BMODE,
                   int = 0, uint64_t = 0ull) {
  return false;
}
#else
bool ready(cudaStream_t stream);

bool launch(const half* g16, const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, __nv_bfloat16* out,
            int n, int NK, int heads, size_t rows, int sw,
            size_t outRowStride, size_t outPosStride,
            int topK, uint8_t* work, size_t workBytes,
            unsigned* pvOvf, cudaStream_t stream,
            int strideStep = LF_F8L128_SEER_STRIDE, int bMode = LF_F8L128_SEER_BMODE,
            int rowBase = 0, uint64_t chainFloorMask = 0ull);
#endif

}  // namespace f8l128_seer
#endif
