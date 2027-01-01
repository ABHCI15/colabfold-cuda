// sparsegrid80_long_common.h - Pure C++17 constants, gating, workspace sizing, and BK=16 helpers
// for Ampere sm_80 sparsegrid80 long-sequence extension (N = 4097..8192).
//
// Zero CUDA headers required: shared by sparsegrid80.h, sparsegrid80_long_tu.cu, and host tests.
// Opt-in strictly behind LF_SPARSE_GRID80_LONG (default 0 -> compiled out, 0-byte diff).
// Runtime env override strictly behind LF_SPARSE_GRID80_LONG_ENV (default 0 -> 0 std::getenv calls).
#pragma once

#ifndef LF_SPARSE_GRID80_LONG
#define LF_SPARSE_GRID80_LONG 0
#endif
#ifndef LF_SPARSE_GRID80_LONG_ENV
#define LF_SPARSE_GRID80_LONG_ENV 0
#endif
#ifndef LF_SPARSE_GRID80_LONG_K
#define LF_SPARSE_GRID80_LONG_K 256
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if LF_SPARSE_GRID80_LONG && LF_SPARSE_GRID80_LONG_ENV
#include <cstdlib>
#endif

namespace sparsegrid80 {

struct MetaLayout {
  size_t offQblk, offQrad, offKblk, offKrad;
  size_t offBlse, offBmean, offBpm, offBidx;
  size_t totalBytes;
};

constexpr int LONG_QB = 32;
constexpr int LONG_BK = 16;
constexpr int LONG_RB = 8;
constexpr int LONG_HEADS = 4;
constexpr int LONG_D_HEAD = 32;
constexpr int LONG_MAX_NK_BLK = 512;
constexpr int LONG_SHORT_MAX_N = 4096;                     // 512 * 8 (existing BK=8 ceiling)
constexpr int LONG_MIN_N = LONG_SHORT_MAX_N + 1;           // 4097
constexpr int LONG_MAX_N = LONG_MAX_NK_BLK * LONG_BK;      // 8192
constexpr int LONG_K_KEEP = LF_SPARSE_GRID80_LONG_K;
constexpr int LONG_NK_KEEP = LONG_K_KEEP / LONG_BK;        // 16 blocks for K=256 (4 slabs of 64)
constexpr int LONG_BK_SLAB = 64;
constexpr int LONG_BLKS_PER_SLAB = LONG_BK_SLAB / LONG_BK; // 4 BK=16 blocks per 64-key slab
constexpr int LONG_ADAPT_MIN_NK = 16;                      // K=256 (4 slabs)
constexpr int LONG_ADAPT_MID_NK = 24;                      // K=384 (6 slabs)
constexpr int LONG_ADAPT_MAX_NK = 32;                      // K=512 (8 slabs; 0 = dense)
constexpr size_t LONG_SMEM_BYTES = 40960;                  // exact same 40 KB 2-stage SMEM (4 CTAs/SM on 164 KB sm_80)

static_assert(LONG_K_KEEP >= 64 && LONG_K_KEEP <= 512 && (LONG_K_KEEP % 64) == 0,
              "LF_SPARSE_GRID80_LONG_K must be a multiple of 64 in [64, 512]");
static_assert(LONG_NK_KEEP >= LONG_BLKS_PER_SLAB && LONG_NK_KEEP <= 32 &&
              (LONG_NK_KEEP % LONG_BLKS_PER_SLAB) == 0,
              "LONG_NK_KEEP must be a multiple of 4 in [4, 32]");

inline constexpr size_t longAlign16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }
inline constexpr int longNqBlk(int n) {
  return n <= 0 ? 0 : (int)(((int64_t)n + LONG_QB - 1) / LONG_QB);
}
inline constexpr int longNkBlk(int n) {
  return n <= 0 ? 0 : (int)(((int64_t)n + LONG_BK - 1) / LONG_BK);
}
// gridBiasStride(n) on non-Hopper aligns to 8 halfs (16 B). Every live 8-key sub-block with
// sub_k0 = kb * 16 + sub8 * 8 < n satisfies sub_k0 + 8 <= longMinBiasStride(n) <= stride.
inline constexpr int64_t longMinBiasStride64(int n) {
  return n <= 0 ? 0 : (((int64_t)n + 7) / 8) * 8;
}
inline constexpr int longMinBiasStride(int n) {
  const int64_t s = longMinBiasStride64(n);
  return s > (int64_t)std::numeric_limits<int>::max() ? std::numeric_limits<int>::max() : (int)s;
}
inline constexpr bool longStrideOk(int n, int stride) {
  return n > 0 && stride > 0 && (stride & 7) == 0 && (int64_t)stride >= longMinBiasStride64(n);
}
inline constexpr bool longIsNInRange(int n) { return n >= LONG_MIN_N && n <= LONG_MAX_N; }
inline constexpr bool longIsKeyLive(int kb, int localK, int n) {
  return kb >= 0 && localK >= 0 && n > 0 &&
         (int64_t)kb * (int64_t)LONG_BK + (int64_t)localK < (int64_t)n;
}
inline constexpr int longBlockLiveKeys(int kb, int n) {
  if (kb < 0 || n <= 0) return 0;
  const int64_t rem = (int64_t)n - (int64_t)kb * (int64_t)LONG_BK;
  return rem <= 0 ? 0 : (rem < (int64_t)LONG_BK ? (int)rem : LONG_BK);
}
inline constexpr int longSlabKeyPhys(int kb, int sub8, int offsetIn8) {
  if (kb < 0 || sub8 < 0 || offsetIn8 < 0) return -1;
  const int64_t phys = (int64_t)kb * (int64_t)LONG_BK + (int64_t)sub8 * 8 + (int64_t)offsetIn8;
  constexpr int64_t kMax = (int64_t)std::numeric_limits<int>::max();
  return phys > kMax ? std::numeric_limits<int>::max() : (int)phys;
}

// Compute the 32-bit packed half2 mask for a key pair (phys0, phys0 + 1) inside computeSlab:
// returns (keepMask, minusInfOrMask) where out = (in & keepMask) | minusInfOrMask.
// Ensures any key < 0 (invalid slab sentinel) or >= n is overwritten with FP16 -Inf (0xFC00) before MMA, discarding NaN pad columns.
inline constexpr uint32_t longMaskHalf2Pair(uint32_t packedHalf2, int phys0, int n) {
  if (phys0 < 0 || phys0 >= n) return 0xFC00FC00u;
  if (phys0 + 1 >= n) return (packedHalf2 & 0x0000FFFFu) | 0xFC000000u;
  return packedHalf2;
}

// Runtime env gate: strictly 0 std::getenv calls when LF_SPARSE_GRID80_LONG_ENV == 0.
inline bool wideLongEnvEnabled() {
#if LF_SPARSE_GRID80_LONG && LF_SPARSE_GRID80_LONG_ENV
  static const bool enabled = [] {
    const char* v = std::getenv("LF_SPARSE_GRID80_LONG");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0;
  }();
  return enabled;
#elif LF_SPARSE_GRID80_LONG
  return true;
#else
  return false;
#endif
}

inline bool isLongEarlyBlock(const char* pre, int skipBlocks) {
  if (skipBlocks <= 0 || !pre) return false;
  const char* p = std::strstr(pre, "locks.");
  if (!p) return false;
  p += 6;
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  constexpr int kMax = std::numeric_limits<int>::max();
  while (*p >= '0' && *p <= '9') {
    const int digit = *p - '0';
    idx = (idx > (kMax - digit) / 10) ? kMax : (idx * 10 + digit);
    ++p;
  }
  return *p == '.' && idx < skipBlocks;
}

inline bool eligibleWideLongState(bool longOn, bool adaptOn, bool skipConf, int skipBlocks,
                                  int cc, int n, int heads, int d, size_t rows, const char* pre) {
#if LF_SPARSE_GRID80_LONG
  if (!longOn || cc != 80 || heads != LONG_HEADS || d != LONG_D_HEAD || rows == 0) return false;
  if (!longIsNInRange(n)) return false;
  if (skipConf && adaptOn && pre &&
      (std::strncmp(pre, "confidence.", sizeof("confidence.") - 1) == 0 ||
       std::strncmp(pre, "ddeConfidence.", sizeof("ddeConfidence.") - 1) == 0)) {
    return false;
  }
  const int nkBlk = longNkBlk(n);
  const int nkKeep = adaptOn ? LONG_ADAPT_MIN_NK : LONG_NK_KEEP;
  if (nkBlk > LONG_MAX_NK_BLK || nkKeep >= nkBlk) return false;
  if (isLongEarlyBlock(pre, skipBlocks)) return false;
  return true;
#else
  (void)longOn; (void)adaptOn; (void)skipConf; (void)skipBlocks;
  (void)cc; (void)n; (void)heads; (void)d; (void)rows; (void)pre;
  return false;
#endif
}

inline bool longAddAlignedBytes(size_t& cur, size_t a, size_t b, size_t c, size_t elemBytes) {
  constexpr size_t kMax = std::numeric_limits<size_t>::max() - 15u;
  if (a == 0 || b == 0 || c == 0 || elemBytes == 0) return true;
  if (a > kMax / b) return false;
  size_t n = a * b;
  if (n > kMax / c) return false;
  n *= c;
  if (n > kMax / elemBytes) return false;
  const size_t bytes = n * elemBytes;
  if (bytes > kMax - cur) return false;
  cur = longAlign16(cur + bytes);
  return true;
}

inline MetaLayout layoutWideLongFor(int n, size_t rows, int heads, int nkKeep) {
  MetaLayout m{};
  if (n <= 0 || heads <= 0 || nkKeep < 0) return m;
  const size_t G = rows == 0 ? 0 : ((rows - 1) / (size_t)LONG_RB + 1);
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)longNqBlk(n);
  const size_t nkBlk = (size_t)longNkBlk(n);
  size_t cur = 0;
  m.offQblk = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, (size_t)LONG_D_HEAD * sizeof(float))) return MetaLayout{};
  m.offQrad = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, sizeof(float))) return MetaLayout{};
  m.offKblk = cur;
  if (!longAddAlignedBytes(cur, G, H, nkBlk, (size_t)LONG_D_HEAD * sizeof(float))) return MetaLayout{};
  m.offKrad = cur;
  if (!longAddAlignedBytes(cur, G, H, nkBlk, sizeof(float))) return MetaLayout{};
  m.offBlse = cur;
  if (!longAddAlignedBytes(cur, H, nqBlk, nkBlk, sizeof(float))) return MetaLayout{};
  m.offBmean = cur;
  if (!longAddAlignedBytes(cur, H, nqBlk, nkBlk, sizeof(float))) return MetaLayout{};
  m.offBpm = cur;
  if (!longAddAlignedBytes(cur, H, nqBlk, nkBlk, sizeof(float))) return MetaLayout{};
  m.offBidx = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, (size_t)nkKeep * sizeof(int32_t))) return MetaLayout{};
  m.totalBytes = cur;
  return m;
}

inline MetaLayout layoutWideAdaptLong(int n, size_t rows, int heads) {
  MetaLayout m{};
  if (n <= 0 || heads <= 0) return m;
  const size_t G = rows == 0 ? 0 : ((rows - 1) / (size_t)LONG_RB + 1);
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)longNqBlk(n);
  const size_t nkBlk = (size_t)longNkBlk(n);
  size_t cur = 0;
  // 32 half means + 32 half stds = 64 halfs (sizeof(uint16_t) == sizeof(half) == 2).
  m.offQblk = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, (size_t)(2 * LONG_D_HEAD) * sizeof(uint16_t))) return MetaLayout{};
  m.offQrad = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, sizeof(uint8_t))) return MetaLayout{};
  m.offKblk = cur;
  if (!longAddAlignedBytes(cur, G, H, nkBlk, (size_t)(2 * LONG_D_HEAD) * sizeof(uint16_t))) return MetaLayout{};
  m.offKrad = cur;
  if (!longAddAlignedBytes(cur, G, H, nkBlk, sizeof(uint8_t))) return MetaLayout{};
  m.offBlse = cur;
  if (!longAddAlignedBytes(cur, H, nqBlk, nkBlk, sizeof(float))) return MetaLayout{};
  m.offBmean = cur;
  if (!longAddAlignedBytes(cur, H, nqBlk, nkBlk, sizeof(float))) return MetaLayout{};
  m.offBpm = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, sizeof(uint8_t))) return MetaLayout{};
  m.offBidx = cur;
  if (!longAddAlignedBytes(cur, G, H, nqBlk, (size_t)LONG_ADAPT_MAX_NK * sizeof(int32_t))) return MetaLayout{};
  m.totalBytes = cur;
  return m;
}

inline size_t metaBytesWideLong(int n, size_t rows, int heads, int nkKeep = LONG_NK_KEEP, bool adapt = false) {
  return adapt ? layoutWideAdaptLong(n, rows, heads).totalBytes
               : layoutWideLongFor(n, rows, heads, nkKeep).totalBytes;
}

inline size_t groupBytesWideLong(int n, int heads, int nkKeep = LONG_NK_KEEP, bool adapt = false) {
  const size_t lo = metaBytesWideLong(n, 0, heads, nkKeep, adapt);
  const size_t hi = metaBytesWideLong(n, LONG_RB, heads, nkKeep, adapt);
  if (hi == 0 || hi < lo) return 0;
  return hi - lo;
}

inline size_t bytesPerRowWideLong(int n, int heads, int nkKeep = LONG_NK_KEEP, bool adapt = false) {
  const size_t grp = groupBytesWideLong(n, heads, nkKeep, adapt);
  return grp == 0 ? 0 : (grp - 1u) / (size_t)LONG_RB + 1u;
}

inline size_t fixedBytesWideLong(int n, int heads, int nkKeep = LONG_NK_KEEP, bool adapt = false) {
  const size_t lo = metaBytesWideLong(n, 0, heads, nkKeep, adapt);
  const size_t hi = metaBytesWideLong(n, LONG_RB, heads, nkKeep, adapt);
  if (hi == 0 || hi < lo) return 0;
  return hi;
}

// Pure-C++ IEEE-754 order-preserving key conversion matching wide_topk_long_k exactly:
// NaN -> +Inf (highest priority so non-finite blocks are always visited and flag pvOvf),
// -0.0f -> +0.0f canonicalization.
inline uint32_t longScoreToOrderedU32(float sc) {
  uint32_t u = 0u;
  if (!(sc == sc)) {
    u = 0x7F800000u;  // +Inf
  } else {
    std::memcpy(&u, &sc, sizeof(u));
    if (u == 0x80000000u) u = 0u;
  }
  return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// Exact score formula shared with wide_topk_long_k (preserves NaN in b_mean too).
inline float longComputeScore(float dot, float qr, float kr, float scale,
                              float bLse, float bMean, float bPmass) {
  constexpr float C_ENV = 0.45f;
  constexpr float W_LSE = 1.0f;
  constexpr float W_PM  = 3.0f;
  constexpr float W_BM  = 0.35f;
  const float bmTerm = (bMean == bMean) ? (bMean > 0.0f ? bMean : 0.0f) : bMean;
  return (dot + C_ENV * qr * kr) * scale + W_LSE * bLse + W_PM * bPmass + W_BM * bmTerm;
}

// Exact adaptive-K tier decision shared with wide_adapt_topk_long_k:
// returns BlkCnt in {16 (K=256), 24 (K=384), 32 (K=512), 0 (DENSE)}.
inline int longAdaptChooseTier(int nkBlk, float cov16, float cov24, float cov32,
                               float maxUnselected16, float maxUnselected24, float maxUnselected32,
                               float tau128, float tau192, float tauDense, float logPeakGap) {
  if (nkBlk <= LONG_ADAPT_MIN_NK) return 0;
  if (cov16 >= tau128 && maxUnselected16 <= logPeakGap) return LONG_ADAPT_MIN_NK;
  if (LONG_ADAPT_MID_NK < nkBlk && cov24 >= tau192 && maxUnselected24 <= logPeakGap) return LONG_ADAPT_MID_NK;
  if (LONG_ADAPT_MAX_NK < nkBlk && cov32 >= tauDense && maxUnselected32 <= logPeakGap) return LONG_ADAPT_MAX_NK;
  return 0;
}

}  // namespace sparsegrid80
