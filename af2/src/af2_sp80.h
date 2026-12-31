// af2_sp80.h - Opt-in sm_80 (A100/A30) block-sparse Evoformer (TriAttn + MSA RowAttn) for cf-af2.
//
// Default-OFF (#54 policy): LF_AF2_SP80=0 compiles out completely with zero preprocessed diff vs baseline.
// Even with LF_AF2_SP80=1, LF_AF2_SP80_ENV=0 (default) makes 0 std::getenv() calls and activates ONLY
// on sm_80 (cc == 80) under --approx=2 --spatt, FAST, AF2_P16, !AF2_TIGHT, !dropout, TOLERANCE <= 0,
// passes >= 2, L in [896, 4096], skipping blocks < 2, Extra MSA off, dense final pass (DENSE_LAST=1),
// and strictly fresh per-call Q/K/bias selection (zero cross-pass carry).
//
// Bounded row-group-aligned slicing (SLICE_ROWS = 256 = 32 * RB) keeps scratch <= 14.8 MiB for TriAttn
// (<= 29.6 MiB for MSA RowAttn) even at L = 4096 while preserving bit-exact equivalence between one-pass
// and outer-chunked (R aligned to RB = 8) execution.
//
// Keeps Hopper M2 (sm_90a), af3 #1392 (Ampere WIDE bias reuse), and #1302 (sm_86) completely separate.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#ifndef LF_AF2_SP80_NO_CUDA_HEADERS
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#ifndef LF_AF2_SP80
#define LF_AF2_SP80 0
#endif

#ifndef LF_AF2_SP80_ENV
#define LF_AF2_SP80_ENV 0
#endif

#ifndef LF_AF2_SP80_FORCE_CHUNK
#define LF_AF2_SP80_FORCE_CHUNK 0
#endif

#ifndef LF_AF2_SP80_TRI
#define LF_AF2_SP80_TRI 1
#endif

#ifndef LF_AF2_SP80_MSA
#define LF_AF2_SP80_MSA 1
#endif

#ifndef LF_AF2_SP80_MIN_N
#define LF_AF2_SP80_MIN_N 896
#endif

#ifndef LF_AF2_SP80_MAX_N
#define LF_AF2_SP80_MAX_N 4096
#endif

#ifndef LF_AF2_SP80_SKIP_B
#define LF_AF2_SP80_SKIP_B 2
#endif

#ifndef LF_AF2_SP80_EXTRA
#define LF_AF2_SP80_EXTRA 0
#endif

#ifndef LF_AF2_SP80_DENSE_LAST
#define LF_AF2_SP80_DENSE_LAST 1
#endif

#ifndef LF_AF2_SP80_K
#define LF_AF2_SP80_K 128
#endif

#ifndef LF_AF2_SP80_K_LONG
#define LF_AF2_SP80_K_LONG 192
#endif

#ifndef LF_AF2_SP80_MSA_K
#define LF_AF2_SP80_MSA_K 128
#endif

#ifndef LF_AF2_SP80_MSA_K_LONG
#define LF_AF2_SP80_MSA_K_LONG 192
#endif

#ifndef LF_AF2_SP80_HYB_EXP
#define LF_AF2_SP80_HYB_EXP 2
#endif

namespace af2sp80 {

constexpr int QB = 32;
constexpr int BK = 8;
constexpr int RB = 8;
constexpr int D_HEAD = 32;
constexpr int MAX_N = 4096;
constexpr int MAX_NK_BLK = MAX_N / BK;  // 512 blocks of BK=8 -> supports L <= 4096
constexpr int LONG_MIN_N = 1537;
constexpr size_t SLICE_ROWS = 256;      // 32 * RB: bounded <= 14.8 MiB (TriAttn H=4) at L=4096, K=192
constexpr size_t SMEM_BYTES = 40960;    // 2 x (16 KB K/V + 4 KB Bias) -> 4 CTAs/SM on 164 KB sm_80
constexpr int MAX_DEVS = 16;

static_assert(SLICE_ROWS >= (size_t)RB && (SLICE_ROWS % (size_t)RB) == 0,
              "SLICE_ROWS must be a positive multiple of RB");

inline constexpr size_t align16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }

inline constexpr size_t alignChunkRows(size_t rows) {
  return (rows >= (size_t)RB) ? (rows & ~size_t(RB - 1)) : rows;
}

struct FoldPolicy {
  int cc = 0;
  int L = 0;
  bool fast = false;
  bool pair16 = false;
  bool tight = false;
  bool warm = false;
  bool hasOracle = false;
  bool writeFrames = false;
  bool saveEmbeddings = false;
  bool dropout = false;
  double tolerance = 0.0;
  int passes = 0;
  bool pvHaccOff = false;
  bool pvHaccHold = false;
  bool sparseApprox2 = false;
};

inline constexpr bool foldPolicyAllowed(const FoldPolicy& p) {
  return p.cc == 80 && p.fast && p.pair16 && !p.tight && !p.warm &&
         !p.hasOracle && !p.writeFrames && !p.saveEmbeddings && !p.dropout &&
         p.tolerance <= 0.0 && p.passes >= 2 &&
         !p.pvHaccOff && !p.pvHaccHold && p.sparseApprox2;
}

struct MetaLayout {
  size_t sliceRows;
  size_t offBlse, offBmean, offBpm;
  size_t offQblk, offQrad, offKblk, offKrad, offBidx;
  size_t totalBytes;
};

// Shared bias stats [H, NQ_BLK, NK_BLK] live at the front of the buffer (offsets depend only on n, heads)
// so both internal row slices (SLICE_ROWS = 256) and outer triangleAttentionGrid chunks reuse them intact.
inline MetaLayout layout(int n, size_t rows, int heads, int nkKeep) {
  MetaLayout m{};
  if (n <= 0 || rows == 0 || heads <= 0 || nkKeep <= 0) return m;
  const size_t sr = (rows < SLICE_ROWS) ? rows : SLICE_ROWS;
  const size_t G = (sr + RB - 1) / RB;
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)(n + QB - 1) / QB;
  const size_t nkBlk = (size_t)(n + BK - 1) / BK;
  m.sliceRows = sr;
  size_t cur = 0;
  m.offBlse  = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBpm   = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offQblk  = cur; cur = align16(cur + G * H * nqBlk * D_HEAD * sizeof(float));
  m.offQrad  = cur; cur = align16(cur + G * H * nqBlk * sizeof(float));
  m.offKblk  = cur; cur = align16(cur + G * H * nkBlk * D_HEAD * sizeof(float));
  m.offKrad  = cur; cur = align16(cur + G * H * nkBlk * sizeof(float));
  m.offBidx  = cur; cur = align16(cur + G * H * nqBlk * (size_t)nkKeep * sizeof(int32_t));
  m.totalBytes = cur;
  return m;
}

inline size_t metaBytes(int n, size_t rows, int heads, int nkKeep) {
  return layout(n, rows, heads, nkKeep).totalBytes;
}

#if LF_AF2_SP80
static_assert(LF_AF2_SP80_MIN_N >= 128 && LF_AF2_SP80_MIN_N <= MAX_N,
              "LF_AF2_SP80_MIN_N must be in [128, 4096]");
static_assert(LF_AF2_SP80_MAX_N >= LF_AF2_SP80_MIN_N && LF_AF2_SP80_MAX_N <= MAX_N,
              "LF_AF2_SP80_MAX_N must be in [MIN_N, 4096]");
static_assert(LF_AF2_SP80_SKIP_B >= 0, "LF_AF2_SP80_SKIP_B must be >= 0");
static_assert(LF_AF2_SP80_K >= 64 && LF_AF2_SP80_K <= 256 && (LF_AF2_SP80_K % 64) == 0,
              "LF_AF2_SP80_K must be 64, 128, 192, or 256");
static_assert(LF_AF2_SP80_K_LONG >= 64 && LF_AF2_SP80_K_LONG <= 256 && (LF_AF2_SP80_K_LONG % 64) == 0,
              "LF_AF2_SP80_K_LONG must be 64, 128, 192, or 256");
static_assert(LF_AF2_SP80_MSA_K >= 64 && LF_AF2_SP80_MSA_K <= 256 && (LF_AF2_SP80_MSA_K % 64) == 0,
              "LF_AF2_SP80_MSA_K must be 64, 128, 192, or 256");
static_assert(LF_AF2_SP80_MSA_K_LONG >= 64 && LF_AF2_SP80_MSA_K_LONG <= 256 && (LF_AF2_SP80_MSA_K_LONG % 64) == 0,
              "LF_AF2_SP80_MSA_K_LONG must be 64, 128, 192, or 256");
static_assert(LF_AF2_SP80_HYB_EXP >= 0 && LF_AF2_SP80_HYB_EXP <= 2,
              "LF_AF2_SP80_HYB_EXP must be in [0, 2]");

bool enabled();
bool triEnabled();
bool msaEnabled();
int minN();
int maxN();
int skipB();
bool extraOn();
bool denseLast();
bool forceChunk();
int triNkKeep(int n);
int msaNkKeep(int n);

bool ready();
bool foldBegin(const FoldPolicy& policy);
void foldReset();
void releaseDeviceTls();
void setPassDense(bool dense);
bool isFoldActive();
bool isPassActive();

bool triEligible(const char* prefix, int blk, int n, int stride, int heads, int d, int c, bool masked);
bool msaEligible(const char* prefix, int blk, int n, int stride, int heads, int d, int c, bool masked, float vScale);

bool launchF16(const half* qkvg, const half* bias, int stride, half* out,
               int n, int heads, size_t rows, float scale, int nkKeep,
               void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias = false);
bool launchBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                int n, int heads, size_t rows, float scale, int nkKeep,
                void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias = false);

template <class OT>
inline bool launch(const half* qkvg, const half* bias, int stride, OT* out,
                   int n, int heads, size_t rows, float scale, int nkKeep,
                   void* metaBuf, unsigned* pvOvf, cudaStream_t stream, bool reuseBias = false) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>,
                "OT must be half or __nv_bfloat16");
  if constexpr (std::is_same_v<OT, half>) {
    return launchF16(qkvg, bias, stride, out, n, heads, rows, scale, nkKeep, metaBuf, pvOvf, stream, reuseBias);
  } else {
    return launchBf16(qkvg, bias, stride, out, n, heads, rows, scale, nkKeep, metaBuf, pvOvf, stream, reuseBias);
  }
}
#else
inline bool enabled() { return false; }
inline bool triEnabled() { return false; }
inline bool msaEnabled() { return false; }
inline int minN() { return LF_AF2_SP80_MIN_N; }
inline int maxN() { return LF_AF2_SP80_MAX_N; }
inline int skipB() { return LF_AF2_SP80_SKIP_B; }
inline bool extraOn() { return false; }
inline bool denseLast() { return true; }
inline bool forceChunk() { return false; }
inline int triNkKeep(int) { return LF_AF2_SP80_K / BK; }
inline int msaNkKeep(int) { return LF_AF2_SP80_MSA_K / BK; }
inline bool ready() { return false; }
inline bool foldBegin(const FoldPolicy&) { return false; }
inline void foldReset() {}
inline void releaseDeviceTls() {}
inline void setPassDense(bool) {}
inline bool isFoldActive() { return false; }
inline bool isPassActive() { return false; }
inline bool triEligible(const char*, int, int, int, int, int, int, bool) { return false; }
inline bool msaEligible(const char*, int, int, int, int, int, int, bool, float) { return false; }
inline bool launchF16(const half*, const half*, int, half*, int, int, size_t, float, int, void*, unsigned*,
                      cudaStream_t, bool = false) {
  return false;
}
inline bool launchBf16(const half*, const half*, int, __nv_bfloat16*, int, int, size_t, float, int, void*, unsigned*,
                       cudaStream_t, bool = false) {
  return false;
}
template <class OT>
inline bool launch(const half*, const half*, int, OT*, int, int, size_t, float, int, void*, unsigned*, cudaStream_t,
                   bool = false) {
  return false;
}
#endif

}  // namespace af2sp80
