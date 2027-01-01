// trilse16.h - Bitter-Lesson-evolved Zero-Sort 4-Warp LSE Key-Box Exact-Key Triangle Attention
// for Volta sm_70 (Decoupled Bitmask Volta m8n8k4 RR=2, BG=0 pure-exact keys).
//
// Formal spec: af3/src/bean/trilse16.bean
//
// Default OFF (LF_TRILSE16=0 -> 0-byte diff). Opt-in only with --approx=2 --spatt.
// The selector stays off on overflow retries
// (!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD), with clean non-fatal fallback to stock
// flashGrid<half> on OOM, unaligned pointers, unsupported arch/shape, or non-finite inputs
// (row-isolated dense fallback).
// Separate translation unit (trilse16_tu.cu); zero getenv(), zero raw exit(), zero dynamic libcuda.
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE):
//   LF_TRILSE16             : 1 enables under --approx on sm_70, 0 compiled out (default 0)
//   LF_TRILSE16_MIN_N       : minimum sequence length N to activate (default 769)
//   LF_TRILSE16_SKIP_BLOCKS : leading blocks per stack kept dense (default 2)
//   LF_TRILSE16_SKIP_CONF   : leading confidence.blocks.* kept dense (-1=inherit SKIP_BLOCKS, 0=none)
//   LF_TRILSE16_DELTA_MILLI : LSE log2 margin delta x1000 (default 8600 -> 8.6; 7500=turbo, 9000=hq)
//   LF_TRILSE16_TAU_MILLI   : LSE temperature tau x1000 (default 1400 -> 1.4)
//   LF_TRILSE16_ALPHA_MILLI : key-box half-width weight alpha x1000 (default 350 -> 0.35)
//   LF_TRILSE16_ALL_MODELS  : 1 also permits non-allowlisted D=32 models (default 0)
#pragma once

#ifndef LF_TRILSE16
#define LF_TRILSE16 0
#endif
#ifndef LF_TRILSE16_MIN_N
#define LF_TRILSE16_MIN_N 769
#endif
#ifndef LF_TRILSE16_SKIP_BLOCKS
#define LF_TRILSE16_SKIP_BLOCKS 2
#endif
#ifndef LF_TRILSE16_SKIP_CONF
#define LF_TRILSE16_SKIP_CONF -1
#endif
#if LF_TRILSE16_SKIP_CONF < -1
#error "LF_TRILSE16_SKIP_CONF must be >= -1"
#endif
// TriCent16-Cap (opt-in 3-tier exact / capped centroid / drop with |Q_max|*K_half + Blse2).
// Discovered by 2.19M-eval unshackled PTEMCSurrogateOptimizer (EVO_cent16_cap@0.207 no_dist cap=4.0).
// Default OFF (LF_TRICENT16_CAP=0 -> 0-byte exact parity with TriCent16 #1803).
#ifndef LF_TRICENT16
#define LF_TRICENT16 0
#endif
#ifndef LF_TRICENT16_CAP
#define LF_TRICENT16_CAP 0
#endif
#if LF_TRICENT16_CAP != 0 && LF_TRICENT16_CAP != 1
#error "LF_TRICENT16_CAP must be 0 or 1"
#endif
#if LF_TRICENT16_CAP && !LF_TRICENT16
#error "LF_TRICENT16_CAP=1 requires LF_TRICENT16=1"
#endif
#if LF_TRICENT16_CAP
#ifndef LF_TRILSE16_DELTA_MILLI
#define LF_TRILSE16_DELTA_MILLI 16000
#endif
#ifndef LF_TRILSE16_TAU_MILLI
#define LF_TRILSE16_TAU_MILLI 2406
#endif
#ifndef LF_TRILSE16_ALPHA_MILLI
#define LF_TRILSE16_ALPHA_MILLI 128
#endif
#ifndef LF_TRILSE16_BLSE_MILLI
#define LF_TRILSE16_BLSE_MILLI 1967
#endif
#ifndef LF_TRILSE16_BLSE2_MILLI
#define LF_TRILSE16_BLSE2_MILLI -185
#endif
#ifndef LF_TRILSE16_BMEAN_MILLI
#define LF_TRILSE16_BMEAN_MILLI 1196
#endif
#ifndef LF_TRILSE16_BSTD_MILLI
#define LF_TRILSE16_BSTD_MILLI 326
#endif
#ifndef LF_TRILSE16_BQMAX_MILLI
#define LF_TRILSE16_BQMAX_MILLI -691
#endif
#ifndef LF_TRILSE16_BKMAX_MILLI
#define LF_TRILSE16_BKMAX_MILLI -536
#endif
#ifndef LF_TRILSE16_CENT_MILLI
#define LF_TRILSE16_CENT_MILLI -423
#endif
#ifndef LF_TRICENT16_CAPGAP_MILLI
#define LF_TRICENT16_CAPGAP_MILLI 4000
#endif
#ifndef LF_TRICENT16_KM_SEL_MILLI
#define LF_TRICENT16_KM_SEL_MILLI 1064
#endif
#ifndef LF_TRICENT16_KMID_SEL_MILLI
#define LF_TRICENT16_KMID_SEL_MILLI 370
#endif
#ifndef LF_TRICENT16_QMAXH_MILLI
#define LF_TRICENT16_QMAXH_MILLI 379
#endif
#ifndef LF_TRICENT16_CKM_MILLI
#define LF_TRICENT16_CKM_MILLI 831
#endif
#ifndef LF_TRICENT16_CKMID_MILLI
#define LF_TRICENT16_CKMID_MILLI 684
#endif
#ifndef LF_TRICENT16_CBLSE_MILLI
#define LF_TRICENT16_CBLSE_MILLI 726
#endif
#ifndef LF_TRICENT16_CBMEAN_MILLI
#define LF_TRICENT16_CBMEAN_MILLI 685
#endif
#ifndef LF_TRICENT16_CBSTD_MILLI
#define LF_TRICENT16_CBSTD_MILLI 0
#endif
#ifndef LF_TRICENT16_CBMAX_MILLI
#define LF_TRICENT16_CBMAX_MILLI 0
#endif
#ifndef LF_TRICENT16_CLOGK_MILLI
#define LF_TRICENT16_CLOGK_MILLI 0
#endif
#ifndef LF_TRICENT16_CBIAS_MILLI
#define LF_TRICENT16_CBIAS_MILLI 5154
#endif
#ifndef LF_TRICENT16_CTAU_MILLI
#define LF_TRICENT16_CTAU_MILLI 1453
#endif
#endif

#ifndef LF_TRILSE16_DELTA_MILLI
#define LF_TRILSE16_DELTA_MILLI 8600
#endif
#ifndef LF_TRILSE16_TAU_MILLI
#define LF_TRILSE16_TAU_MILLI 1400
#endif
#ifndef LF_TRILSE16_ALPHA_MILLI
#define LF_TRILSE16_ALPHA_MILLI 350
#endif
#ifndef LF_TRILSE16_BLSE_MILLI
#define LF_TRILSE16_BLSE_MILLI 1000
#endif
#ifndef LF_TRILSE16_BMEAN_MILLI
#define LF_TRILSE16_BMEAN_MILLI 0
#endif
#ifndef LF_TRILSE16_BSTD_MILLI
#define LF_TRILSE16_BSTD_MILLI 0
#endif
#ifndef LF_TRILSE16_QKM_MILLI
#define LF_TRILSE16_QKM_MILLI 1000
#endif
#ifndef LF_TRILSE16_CENT_MILLI
#define LF_TRILSE16_CENT_MILLI 0
#endif
#ifndef LF_TRILSE16_ALL_MODELS
#define LF_TRILSE16_ALL_MODELS 0
#endif
// Keep separate masks for four 16-query strips in each row of a pair.
// The centroid variant keeps its original mask.
#ifndef LF_TRILSE16_SUB
#define LF_TRILSE16_SUB 0
#endif
#if LF_TRILSE16_SUB != 0 && LF_TRILSE16_SUB != 1
#error "LF_TRILSE16_SUB must be 0 or 1"
#endif
#if LF_TRICENT16_CAP && LF_TRILSE16_SUB
#error "LF_TRICENT16_CAP and LF_TRILSE16_SUB are mutually exclusive"
#endif

// TriCent16 (opt-in exact-token + true-Q tile-centroid hybrid softmax inside TriLSE16).
// Default OFF (LF_TRICENT16=0 -> 0-byte exact parity with TriLSE16 #1591/#1707).
// Evolved defaults when LF_TRICENT16=1 are pure-linear ID=53 (M1/Q64).
#ifndef LF_TRICENT16_CKM_MILLI
#define LF_TRICENT16_CKM_MILLI 306
#endif
#ifndef LF_TRICENT16_CKMID_MILLI
#define LF_TRICENT16_CKMID_MILLI 972
#endif
#ifndef LF_TRICENT16_CBLSE_MILLI
#define LF_TRICENT16_CBLSE_MILLI 1061
#endif
#ifndef LF_TRICENT16_CBMEAN_MILLI
#define LF_TRICENT16_CBMEAN_MILLI 257
#endif
#ifndef LF_TRICENT16_CBSTD_MILLI
#define LF_TRICENT16_CBSTD_MILLI -91
#endif
#ifndef LF_TRICENT16_CBMAX_MILLI
#define LF_TRICENT16_CBMAX_MILLI 63
#endif
#ifndef LF_TRICENT16_CLOGK_MILLI
#define LF_TRICENT16_CLOGK_MILLI 775
#endif
#ifndef LF_TRICENT16_CBIAS_MILLI
#define LF_TRICENT16_CBIAS_MILLI 600
#endif
#ifndef LF_TRICENT16_CTAU_MILLI
#define LF_TRICENT16_CTAU_MILLI 1356
#endif

#if LF_TRILSE16

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if LF_TRILSE16_SKIP_CONF >= 0
#include "sp_conf.h"
#endif

namespace trilse16 {

static constexpr int D_HEAD = 32;
static constexpr int QB = 64;
static constexpr int QW = 32;
static constexpr int BK = 16;
static constexpr int RR = 2;
static constexpr int MASK_WORDS = 4;          // 256 bits x BK=16 -> supports up to N = 4096
static constexpr int MAX_NK16 = MASK_WORDS * 64;
static constexpr int MAX_N = MAX_NK16 * BK;   // 4096

inline constexpr size_t align16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }

// Keep the leading blocks of each stack dense. A nonnegative SKIP_CONF
// overrides SKIP_BLOCKS only for the confidence stack. Both attention
// directions use this same predicate for scratch sizing and dispatch.
inline bool isEarlyBlock(const char* pre) {
  if (!pre) return false;
#if LF_TRILSE16_SKIP_CONF >= 0
  int confBlk = -1;
  if (sp_conf::isConfidenceBlockPrefix(pre, &confBlk)) {
    return confBlk < LF_TRILSE16_SKIP_CONF;
  }
#endif
  if constexpr (LF_TRILSE16_SKIP_BLOCKS <= 0) {
    return false;
  }
  const char* p = std::strstr(pre, "locks.");
  if (!p) return false;
  p += 6;
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  return *p == '.' && idx < LF_TRILSE16_SKIP_BLOCKS;
}

// Per-fold model/device gate and small-chain tile floor (256-bit mask of BK=16 tiles).
// Thread-local for multi-thread/multi-GPU safety; set outside CUDA graph capture in af3.cu.
inline thread_local bool ON = false;
inline thread_local uint64_t CHAIN_FLOOR[MASK_WORDS] = {0ull, 0ull, 0ull, 0ull};

inline void clearChainFloor() {
  for (int i = 0; i < MASK_WORDS; ++i) CHAIN_FLOOR[i] = 0ull;
}

#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool ready() { return false; }
#else
// Per-device TLS check: confirms cc == 70, native sm_70 cubin (including multi-arch fatbins)
// with real static SMEM allocated (rejecting lower-PTX empty stubs). Capture-safe.
bool ready();
#endif

inline bool eligible(int cc, int n, int heads, int d, size_t rows, const char* pre) {
  if (!ON || cc != 70 || heads <= 0 || heads > 16 || d != D_HEAD || rows == 0) return false;
  if (n < LF_TRILSE16_MIN_N || n > MAX_N) return false;
  if (isEarlyBlock(pre)) return false;
  return true;
}

struct WorkLayout {
  size_t offBLse;
  size_t offQMean;
  size_t offKMid;
  size_t offKHalf;
  size_t offRowBad;
  size_t offMask;
#if LF_TRICENT16
  size_t offBCent;
  size_t offKCent;
  size_t offVMean;
#endif
#if LF_TRICENT16_CAP
  size_t offQAbs;
  size_t offCentMask;
#endif
  size_t totalBytes;
};

inline size_t maskPairBytes(int n, int heads) {
  const size_t nq64 = (size_t)(n + QB - 1) / QB;
  constexpr size_t masks = LF_TRILSE16_SUB && !LF_TRICENT16 ? 8u : 1u;
  return (size_t)heads * nq64 * masks * MASK_WORDS * sizeof(uint64_t);
}

inline size_t maskBytes(int n, int heads, size_t rows) {
  return ((rows + 1u) / 2u) * maskPairBytes(n, heads);
}

inline WorkLayout layout(int n, int heads, size_t rows) {
  const size_t nk16 = (size_t)(n + BK - 1) / BK;
  const size_t qkBytes = rows * (size_t)heads * nk16 * (size_t)D_HEAD * sizeof(half);
  WorkLayout w{};
  size_t cur = 0;
  w.offBLse   = cur; cur = align16(cur + (size_t)heads * nk16 * nk16 * sizeof(float));
  w.offQMean  = cur; cur = align16(cur + qkBytes);
  w.offKMid   = cur; cur = align16(cur + qkBytes);
  w.offKHalf  = cur; cur = align16(cur + qkBytes);
  w.offRowBad = cur; cur = align16(cur + rows * sizeof(unsigned));
  w.offMask   = cur; cur = align16(cur + maskBytes(n, heads, rows));
#if LF_TRICENT16
  w.offBCent  = cur; cur = align16(cur + (size_t)heads * nk16 * nk16 * sizeof(half));
  w.offKCent  = cur; cur = align16(cur + qkBytes);
  w.offVMean  = cur; cur = align16(cur + qkBytes);
#endif
#if LF_TRICENT16_CAP
  w.offQAbs     = cur; cur = align16(cur + qkBytes);
  w.offCentMask = cur; cur = align16(cur + maskBytes(n, heads, rows));
#endif
  w.totalBytes = cur;
  return w;
}

inline size_t workspaceBytes(int n, int heads, size_t rows) {
  return layout(n, heads, rows).totalBytes;
}

inline size_t fixedBytes(int n, int heads) {
  const size_t nk16 = (size_t)(n + BK - 1) / BK;
  size_t b = align16((size_t)heads * nk16 * nk16 * sizeof(float));
#if LF_TRICENT16
  b += align16((size_t)heads * nk16 * nk16 * sizeof(half));
#endif
#if LF_TRILSE16_SUB && !LF_TRICENT16
  // One extra half pair covers an odd final row. Each pair uses a multiple
  // of 32 bytes, so the split cannot lose any alignment bytes.
  b += maskPairBytes(n, heads) / 2;
#endif
  return b;
}

inline size_t bytesPerRow(int n, int heads) {
  const size_t nk16 = (size_t)(n + BK - 1) / BK;
  size_t mask = maskPairBytes(n, heads);
#if LF_TRILSE16_SUB && !LF_TRICENT16
  mask /= 2;
#endif
#if LF_TRICENT16_CAP
  const size_t qkMult = 6u;
  mask *= 2u;
#elif LF_TRICENT16
  const size_t qkMult = 5u;
#else
  const size_t qkMult = 3u;
#endif
  return qkMult * (size_t)heads * nk16 * (size_t)D_HEAD * sizeof(half) + mask + 64u;
}

#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool launch(const half*, const half*, int, half*,
                   int, int, size_t, size_t, float,
                   const float*, const uint64_t*,
                   void*, cudaStream_t, cudaError_t* = nullptr) { return false; }
#else
// Launch 4-stage TriLSE16 exact-key sparse attention on contiguous [rows, n, 4*heads*32] qkvg
// and [heads, n, stride] log2-scaled bias -> [rows, n, heads*32] out.
// Returns false without launching on null/unaligned buffers or unsupported args (caller falls back).
bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t r0, size_t rows, float scale,
            const float* qBias, const uint64_t* chainFloor4,
            void* work, cudaStream_t stream, cudaError_t* outErr = nullptr);
#endif

}  // namespace trilse16

#endif  // LF_TRILSE16
