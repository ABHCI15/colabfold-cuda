// Hopper sm_90a 128-Tile (N = 4097..8192, tiles = 65..128) Mode-2 WGMMA Soft Sparse TriAttn Extension.
// Compile-time opt-in: LF_FL_SP_128TILE=0 default (compiled out -> 0-line preprocessed diff vs origin/faster).
// Policy (#54):
//   - LF_FL_SP_128TILE_ENV=0 (default): zero std::getenv() calls; LF_FL_SP_128TILE=1 activates strictly under
//     sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() (--approx=2 --spatt) and N in [4097..8192].
//   - LF_FL_SP_128TILE_ENV=1: AF3_FL_SP_128TILE* runtime overrides enabled.
//   - Strictly fresh-per-call selection (SEL=0, POOL=0; zero cross-pass carry).
//   - Disjoint from all <= 4096 tracks (M1, N1, M2, M3, N3, #1338, #1366): N <= 4096 is 100% untouched.
//   - Respects shortPair / chunked rows < n (buf[4] = chunkRow0 aligned to 4 rows, buf[5] = rows) without
//     ever raising caller-budgeted R < 64.
#pragma once

#ifndef LF_FL_SP_128TILE
#define LF_FL_SP_128TILE 0
#endif

#if LF_FL_SP_128TILE != 0

#ifndef LF_FL_SP_128TILE_ENV
#define LF_FL_SP_128TILE_ENV 0
#endif
#ifndef LF_FL_SP_128TILE_ALL1
#define LF_FL_SP_128TILE_ALL1 0
#endif
#ifndef LF_FL_SP_128TILE_SEL
#define LF_FL_SP_128TILE_SEL 0u
#endif
#ifndef LF_FL_SP_128TILE_MIN_N
#define LF_FL_SP_128TILE_MIN_N 4097
#endif
#ifndef LF_FL_SP_128TILE_MAX_N
#define LF_FL_SP_128TILE_MAX_N 8192
#endif
#ifndef LF_FL_SP_128TILE_SHORT
#define LF_FL_SP_128TILE_SHORT 128
#endif
#ifndef LF_FL_SP_128TILE_DIAG
#define LF_FL_SP_128TILE_DIAG 0
#endif
#ifndef LF_FL_SP_128TILE_MIN_K
#define LF_FL_SP_128TILE_MIN_K 3
#endif
#ifndef LF_FL_SP_128TILE_POOL
#define LF_FL_SP_128TILE_POOL 0
#endif
#ifndef LF_FL_SP_128TILE_T
#define LF_FL_SP_128TILE_T 75
#endif
#ifndef LF_FL_SP_128TILE_F
#define LF_FL_SP_128TILE_F 70
#endif
#ifndef LF_FL_SP_128TILE_PASSES
#define LF_FL_SP_128TILE_PASSES -1
#endif
#ifndef LF_FL_SP_128TILE_JSTRIDE
#define LF_FL_SP_128TILE_JSTRIDE 4
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#if LF_FL_SP_128TILE_ENV != 0
#include <cstdlib>
#endif
#if defined(__CUDACC__) || !defined(LF_SP128_HOST_TEST_ONLY)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#ifdef __CUDACC__
#define LF_SP128_HD __host__ __device__ inline
#else
#define LF_SP128_HD inline
#endif

namespace fl90 {
namespace sp128 {

static constexpr int MIN_N      = 4097;
static constexpr int MAX_N      = 8192;
static constexpr int MIN_TILES  = 65;
static constexpr int MAX_TILES  = 128;
static constexpr int MIN_H      = 4;
static constexpr int MAX_H      = 16;
static constexpr int MIN_HEADS  = MIN_H;
static constexpr int MAX_HEADS  = MAX_H;
static constexpr int D_HEAD     = 32;
static constexpr int HEADER_U32 = 16;
static constexpr unsigned TAG   = 4u;
static constexpr unsigned BUF_TAG = TAG;

static constexpr int IN_F16       = 0;
static constexpr int IN_Q8_F16    = 1;
static constexpr int IN_K8Q8      = 2;
static constexpr int IN_K8Q8_PACK = 3;
static constexpr float QK_LOGIT_CORR = 1.0f;

struct Mask128 {
  uint64_t lo = 0ull;
  uint64_t hi = 0ull;
};
using Floor128 = Mask128;

#if LF_FL_SP_128TILE_ENV != 0
inline bool sp128Enabled() {
  static const int on = [] {
    const char* s = std::getenv("AF3_FL_SP_128TILE");
    return s ? std::atoi(s) : (LF_FL_SP_128TILE >= 1 ? 1 : 0);
  }();
  return on > 0;
}
inline bool sp128All1() {
  static const int on = std::getenv("AF3_FL_SP_128TILE_ALL1") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_ALL1")) : LF_FL_SP_128TILE_ALL1;
  return on > 0;
}
inline int sp128MinN() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_MIN_N") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_MIN_N")) : LF_FL_SP_128TILE_MIN_N;
  return v >= MIN_N ? v : MIN_N;
}
inline int sp128ShortLen() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_SHORT") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_SHORT")) : LF_FL_SP_128TILE_SHORT;
  return v;
}
inline int sp128Diag() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_DIAG") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_DIAG")) : LF_FL_SP_128TILE_DIAG;
  return v;
}
inline int sp128MinKeep() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_MIN_K") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_MIN_K")) : LF_FL_SP_128TILE_MIN_K;
  return v > 3 ? v : 3;
}
inline int sp128PoolPct() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_POOL") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_POOL")) : LF_FL_SP_128TILE_POOL;
  return v;
}
inline int sp128ThrPct() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_THR") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_THR")) : LF_FL_SP_128TILE_T;
  return v;
}
inline int sp128FloorPct() {
  static const int v = std::getenv("AF3_FL_SP_128TILE_FLOOR") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_FLOOR")) : LF_FL_SP_128TILE_F;
  return v;
}
inline int sp128PassLimit(int lastPass) {
  static const int p = std::getenv("AF3_FL_SP_128TILE_PASSES") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_PASSES")) : LF_FL_SP_128TILE_PASSES;
  return (p < 0) ? lastPass : (p < lastPass ? p : lastPass);
}
inline int sp128JStride() {
  static const int j = std::getenv("AF3_FL_SP_128TILE_JSTRIDE") ? std::atoi(std::getenv("AF3_FL_SP_128TILE_JSTRIDE")) : LF_FL_SP_128TILE_JSTRIDE;
  return (j == 1 || j == 2 || j == 4 || j == 8) ? j : 4;
}
#else
inline constexpr bool sp128Enabled()  { return true; }
inline constexpr bool sp128All1()     { return LF_FL_SP_128TILE_ALL1 != 0; }
inline constexpr int sp128MinN()      { return (LF_FL_SP_128TILE_MIN_N >= MIN_N) ? LF_FL_SP_128TILE_MIN_N : MIN_N; }
inline constexpr int sp128ShortLen()  { return LF_FL_SP_128TILE_SHORT; }
inline constexpr int sp128Diag()      { return LF_FL_SP_128TILE_DIAG; }
inline constexpr int sp128MinKeep()   { return (LF_FL_SP_128TILE_MIN_K > 3) ? LF_FL_SP_128TILE_MIN_K : 3; }
inline constexpr int sp128PoolPct()   { return LF_FL_SP_128TILE_POOL; }
inline constexpr int sp128ThrPct()    { return LF_FL_SP_128TILE_T; }
inline constexpr int sp128FloorPct()  { return LF_FL_SP_128TILE_F; }
inline constexpr int sp128PassLimit(int lastPass) {
  return (LF_FL_SP_128TILE_PASSES < 0) ? lastPass
       : ((LF_FL_SP_128TILE_PASSES < lastPass) ? LF_FL_SP_128TILE_PASSES : lastPass);
}
inline constexpr int sp128JStride()   {
  return (LF_FL_SP_128TILE_JSTRIDE == 1 || LF_FL_SP_128TILE_JSTRIDE == 2 ||
          LF_FL_SP_128TILE_JSTRIDE == 4 || LF_FL_SP_128TILE_JSTRIDE == 8)
       ? LF_FL_SP_128TILE_JSTRIDE : 4;
}
#endif

// Header: 16 x uint32_t = 64 B:
//   buf[0] = 4u (128-tile tag; disjoint from Wide16Groups::TAG==4 via tiles in [65..128])
//   buf[1] = spDiag
//   buf[2] = tiles (65..128)
//   buf[3] = heads (4..16)
//   buf[4] = chunkRow0 (4-row aligned)
//   buf[5] = rows
// Payload (buf + 16): uint64_t mask[2] per (rg4, h, qt), stride MAX_TILES * 2 = 256 u64 per (rg4, h).
LF_SP128_HD constexpr size_t spBufBytes(int maxRows, int heads) {
  if (maxRows < 0 || heads <= 0) return 0u;
  constexpr size_t kMaxSize = ~size_t(0);
  constexpr size_t kHeaderBytes = (size_t)HEADER_U32 * sizeof(uint32_t);
  constexpr size_t kBytesPerGroupHead = (size_t)MAX_TILES * 2u * sizeof(uint64_t);
  const size_t rg4 = (maxRows > 0) ? (((size_t)maxRows - 1u) / 4u + 1u) : 0u;
  if (rg4 == 0u) return kHeaderBytes;
  const size_t h = (size_t)heads;
  if (rg4 > (kMaxSize - kHeaderBytes) / kBytesPerGroupHead / h) return 0u;
  return kHeaderBytes + rg4 * h * kBytesPerGroupHead;
}
LF_SP128_HD constexpr size_t spBuf128Bytes(int maxRows, int heads) {
  return spBufBytes(maxRows, heads);
}

LF_SP128_HD constexpr size_t scratchAllocBytes(int n, int maxH) {
  if (n <= 0 || maxH <= 0) return 0u;
  constexpr size_t kMaxSize = ~size_t(0);
  constexpr size_t kScoreBytesPerHead = (size_t)MAX_TILES * (size_t)MAX_TILES * 2u * sizeof(float);
  const size_t h = (size_t)maxH;
  if (h > kMaxSize / kScoreBytesPerHead) return 0u;
  const size_t scoreBytes = h * kScoreBytesPerHead;
  if (h > kMaxSize - 3u) return 0u;
  const size_t badWords = (h + 3u) & ~size_t(3);
  if (badWords > kMaxSize / sizeof(uint32_t)) return 0u;
  const size_t badBytes = badWords * sizeof(uint32_t);
  const size_t spBytes = spBufBytes(n, maxH);
  if (spBytes == 0u) return 0u;
  if (scoreBytes > kMaxSize - badBytes) return 0u;
  const size_t prefixBytes = scoreBytes + badBytes;
  if (prefixBytes > kMaxSize - spBytes) return 0u;
  return prefixBytes + spBytes;
}

LF_SP128_HD constexpr size_t mask128Index(int g, int h, int qt, int heads) {
  return ((((size_t)g * (size_t)heads + (size_t)h) << 7) + (size_t)qt) * 2u;
}

LF_SP128_HD constexpr bool isEligible128N(int n) {
  if (n < MIN_N || n > MAX_N) return false;
  const int tiles = (n + 63) / 64;
  return tiles >= MIN_TILES && tiles <= MAX_TILES;
}

LF_SP128_HD constexpr bool sp128ShapeOk(int n, int rows, int chunkRow0, int heads, int dHead) {
  return dHead == D_HEAD &&
         isEligible128N(n) &&
         heads >= MIN_H && heads <= MAX_H &&
         rows >= 1 && chunkRow0 >= 0 && (chunkRow0 & 3) == 0 &&
         chunkRow0 <= n && rows <= n - chunkRow0;
}

// Keep 4-row selector groups aligned across chunk boundaries without ever raising the caller's
// memory-budgeted row cap R or needlessly dropping GATE_OUT on a <64-row tail chunk.
// If R < 64 (including R < 4), leaves R untouched; caller skips sp128 cleanly on low-VRAM chunks.
LF_SP128_HD constexpr size_t alignChunkRows4(int n, size_t R) {
  if (n <= 0 || R >= (size_t)n || R < 64u) return R;
  size_t r4 = R & ~(size_t)3;
  const size_t tail4 = (size_t)n % r4;
  if (tail4 != 0u && tail4 < 64u) {
    const size_t chunks = (size_t)n / r4 + 1u;
    const size_t re = (((size_t)n + chunks - 1u) / chunks + 3u) & ~(size_t)3;
    if (re >= 64u && re <= r4 && (chunks - 1u) * re + 64u <= (size_t)n) r4 = re;
  }
  return r4;
}

// Block-level chunk alignment: never raises R above the caller's memory budget.
// Returns true iff the entire gridAttention block can safely use sp128 (all chunks 4-row aligned);
// returns false leaving R strictly untouched when chunked with R < 64 (including R < 4) or unaligned glo.
LF_SP128_HD constexpr bool alignChunkRows4OrSkip(int n, size_t& R, int glo = 0) {
  if (n <= 0 || glo < 0 || (glo & 3) != 0) return false;
  if (R >= (size_t)n) return true;
  if (R < 64u) return false;
  R = alignChunkRows4(n, R);
  return true;
}

// Keep the selector, its V scaling and scratch allocation on the same length range.
// A configured cap may narrow the two-word mask domain, never extend it.
inline bool configuredN(int n) {
  return n >= sp128MinN() && n <= LF_FL_SP_128TILE_MAX_N && isEligible128N(n);
}

inline bool eligibleJob(int n, int heads, int dHead, bool fastP16, bool hopper,
                        bool sparseOk, bool approx2, bool allowApprox, bool spPassesOn,
                        bool notSharded, bool noRecycleTol, bool pvOk) {
  return sp128Enabled() &&
         fastP16 && hopper && sparseOk && approx2 && allowApprox &&
         spPassesOn && notSharded && noRecycleTol && pvOk &&
         dHead == D_HEAD &&
         heads >= MIN_H && heads <= MAX_H &&
         configuredN(n);
}

LF_SP128_HD constexpr uint64_t fullMaskLo(int tiles) {
  return (tiles >= 64) ? ~0ull : ((tiles > 0) ? ((1ull << tiles) - 1ull) : 0ull);
}
LF_SP128_HD constexpr uint64_t fullMaskHi(int tiles) {
  return (tiles <= 64) ? 0ull : ((tiles >= 128) ? ~0ull : ((1ull << (tiles - 64)) - 1ull));
}
LF_SP128_HD constexpr uint64_t fullMask128Lo(int tiles) { return fullMaskLo(tiles); }
LF_SP128_HD constexpr uint64_t fullMask128Hi(int tiles) { return fullMaskHi(tiles); }

LF_SP128_HD constexpr void setTileBit(Mask128& m, int t) {
  if (t >= 0 && t < 64) m.lo |= (1ull << t);
  else if (t >= 64 && t < 128) m.hi |= (1ull << (t - 64));
}

LF_SP128_HD constexpr bool hasTileBit(uint64_t lo, uint64_t hi, int t) {
  return (t >= 0 && t < 64) ? (((lo >> t) & 1ull) != 0ull)
       : ((t >= 64 && t < 128) ? (((hi >> (t - 64)) & 1ull) != 0ull) : false);
}
LF_SP128_HD constexpr bool testTile(const Mask128& m, int t) {
  return hasTileBit(m.lo, m.hi, t);
}

LF_SP128_HD void chunkRowTileBounds(int chunkRow0, int rows, int row0, int nRowsItem, int tiles, int& rtFirst, int& rtLast) {
  const int64_t r0 = (int64_t)chunkRow0 + (int64_t)row0;
  const int64_t rowEnd = (int64_t)row0 + (int64_t)nRowsItem;
  const int64_t localEnd = (rowEnd < (int64_t)rows) ? rowEnd : (int64_t)rows;
  const int64_t r1 = (int64_t)chunkRow0 + localEnd - 1;
  int64_t first = (r0 >= 0) ? (r0 / 64) : ((r0 - 63) / 64);
  int64_t last  = (r1 >= 0) ? (r1 / 64) : ((r1 - 63) / 64);
  if (first < 0) first = 0;
  if (last >= (int64_t)tiles) last = (int64_t)tiles - 1;
  rtFirst = (int)first;
  rtLast  = (int)last;
}

LF_SP128_HD void applyDiag128(Mask128& m, int qt, int chunkRow0, int row0, int nRowsItem, int rows, int tiles, uint32_t spDiag) {
  if (spDiag & 1u) {
    setTileBit(m, qt);
    if (spDiag & 4u) {
      if (qt > 0) setTileBit(m, qt - 1);
      if (qt + 1 < tiles) setTileBit(m, qt + 1);
    }
  }
  if (spDiag & 2u) {
    int rt0 = 0, rt1 = 0;
    chunkRowTileBounds(chunkRow0, rows, row0, nRowsItem, tiles, rt0, rt1);
    for (int rt = rt0; rt <= rt1; ++rt) setTileBit(m, rt);
    if (spDiag & 8u) {
      if (rt0 > 0) setTileBit(m, rt0 - 1);
      if (rt1 + 1 < tiles) setTileBit(m, rt1 + 1);
    }
  }
}

LF_SP128_HD Mask128 readConsumerMask(
    const uint32_t* buf, int n, int rows, int heads, int tiles,
    int qt0, int qt1, int nq, int row0, int h, bool isPair) {
  const uint64_t fLo = fullMaskLo(tiles);
  const uint64_t fHi = fullMaskHi(tiles);
  if (!buf || n < MIN_N || n > MAX_N || rows <= 0 || rows > n || nq <= 0 ||
      tiles < MIN_TILES || tiles > MAX_TILES || heads < MIN_H || heads > MAX_H ||
      (unsigned)row0 >= (unsigned)rows || (unsigned)h >= (unsigned)heads ||
      (unsigned)qt0 >= (unsigned)tiles || qt1 <= qt0 ||
      buf[0] != TAG || buf[2] != (uint32_t)tiles || buf[3] != (uint32_t)heads ||
      (buf[4] & 3u) != 0u || (uint64_t)buf[4] + (uint64_t)rows > (uint64_t)n ||
      (buf[5] == 0u ? (rows != n) : (buf[5] != (uint32_t)rows))) {
    return Mask128{fLo, fHi};
  }
  const uint32_t spDiag = buf[1];
  const int chunkRow0 = (int)buf[4];
  const uint64_t* m128 = reinterpret_cast<const uint64_t*>(buf + HEADER_U32);
  const int g = row0 >> 2;
  const int qtEnd = (qt1 < tiles) ? qt1 : tiles;
  Mask128 m{};
  for (int i = 0; i < nq && qt0 + i < qtEnd; ++i) {
    const size_t idx = mask128Index(g, h, qt0 + i, heads);
    m.lo |= m128[idx];
    m.hi |= m128[idx + 1u];
  }
  if (isPair && row0 + 4 < rows) {
    for (int i = 0; i < nq && qt0 + i < qtEnd; ++i) {
      const size_t idx2 = mask128Index(g + 1, h, qt0 + i, heads);
      m.lo |= m128[idx2];
      m.hi |= m128[idx2 + 1u];
    }
  }
  if (spDiag & 2u) {
    int rt0 = 0, rt1 = 0;
    chunkRowTileBounds(chunkRow0, rows, row0, isPair ? 8 : 4, tiles, rt0, rt1);
    for (int rt = rt0; rt <= rt1; ++rt) setTileBit(m, rt);
    if (spDiag & 8u) {
      if (rt0 > 0) setTileBit(m, rt0 - 1);
      if (rt1 + 1 < tiles) setTileBit(m, rt1 + 1);
    }
  }
  m.lo &= fLo;
  m.hi &= fHi;
#ifdef __CUDA_ARCH__
  const int pc = __popcll((unsigned long long)m.lo) + __popcll((unsigned long long)m.hi);
#else
  const int pc = __builtin_popcountll(m.lo) + __builtin_popcountll(m.hi);
#endif
  if (pc < 3) {
    m.lo = (m.lo | 7ull) & fLo;
  }
  return m;
}

inline Mask128 buildChainFloor128(const int* asymId, int n, int shortLen) {
  Mask128 fl{};
  if (!asymId || n <= 0 || n > MAX_N) return fl;
  struct ChainInfo {
    int len = 0;
    bool full = false;
    Mask128 mask{};
  };
  std::map<int, ChainInfo> chains;
  for (int j0 = 0; j0 < n; j0 += 64) {
    const int j1 = (j0 + 64 < n) ? (j0 + 64) : n;
    const int t = j0 >> 6;
    bool same = (j1 == j0 + 64);
    for (int j = j0; j < j1; ++j) {
      auto& c = chains[asymId[j]];
      ++c.len;
      setTileBit(c.mask, t);
      if (asymId[j] != asymId[j0]) same = false;
    }
    if (same) chains[asymId[j0]].full = true;
  }
  for (const auto& kv : chains) {
    if ((shortLen > 0 && kv.second.len < shortLen) || !kv.second.full) {
      fl.lo |= kv.second.mask.lo;
      fl.hi |= kv.second.mask.hi;
    }
  }
  return fl;
}

struct Sp128Meta {
  float* bMax = nullptr;        // [maxH][MAX_TILES][MAX_TILES]
  float* bMean = nullptr;       // [maxH][MAX_TILES][MAX_TILES] (allocation base pointer)
  uint32_t* dBadHead = nullptr; // [MAX_H]
  uint32_t* spBuf = nullptr;    // [16 u32 header][rg4 * maxH * MAX_TILES * 2 u64]
  int maxRg4 = 0;
  int maxH = 0;
  int pendingN = 0;
  int pendingH = 0;
  const void* biasPtr = nullptr;
  int biasN = 0;
  int biasStride = 0;
  int biasHeads = 0;
  bool biasT = false;
  bool biasReady = false;
  bool used = false;
  bool blockOk = true;
  bool passActive = false;
  Mask128 chainFloor{};

  void resetBias() noexcept {
    biasPtr = nullptr;
    biasN = 0;
    biasStride = 0;
    biasHeads = 0;
    biasT = false;
    biasReady = false;
  }
  void resetJobFlags() noexcept {
    passActive = false;
    pendingN = 0;
    pendingH = 0;
    resetBias();
    used = false;
    blockOk = true;
    chainFloor = {};
  }
  void clearBufPtrs() noexcept {
    bMax = nullptr;
    bMean = nullptr;
    dBadHead = nullptr;
    spBuf = nullptr;
    maxRg4 = 0;
    maxH = 0;
  }
};

inline Sp128Meta& meta() {
  static thread_local Sp128Meta m{};
  return m;
}

// Unwinding-safe RAII job guard: strictly noexcept and never calls cudaDeviceSynchronize() or CK().
// Resets TLS job/pass flags on stack unwinding; trunkGraph is destroyed noexcept by trunkGraphGuard
// in af3.cu and device buffers are released after sync (normal exit, --serve error cleanup, or FORGET_HOOKS).
struct Sp128JobGuard {
  bool active = false;
  Sp128Meta* metaPtr = nullptr;
  bool* allowedFlag = nullptr;
  bool* sparsePassFlag = nullptr;

  Sp128JobGuard() noexcept = default;
  Sp128JobGuard(bool active_, Sp128Meta& metaRef, bool& allowedRef, bool& sparsePassRef) noexcept
      : active(active_), metaPtr(&metaRef), allowedFlag(&allowedRef), sparsePassFlag(&sparsePassRef) {}
  ~Sp128JobGuard() noexcept {
    if (!active) return;
    if (metaPtr) metaPtr->resetJobFlags();
    if (allowedFlag) *allowedFlag = false;
    if (sparsePassFlag) *sparsePassFlag = false;
  }
  Sp128JobGuard(const Sp128JobGuard&) = delete;
  Sp128JobGuard& operator=(const Sp128JobGuard&) = delete;
};

// Unwinding-safe per-gridAttention block scope for blockOk (e.g. clean block-level skip when R < 64).
struct BlockScope {
  Sp128Meta* metaPtr = nullptr;
  bool prevBlockOk = true;

  explicit BlockScope(bool ok = true, Sp128Meta& metaRef = meta()) noexcept
      : metaPtr(&metaRef), prevBlockOk(metaRef.blockOk) {
    metaPtr->blockOk = ok;
  }
  ~BlockScope() noexcept {
    if (metaPtr) metaPtr->blockOk = prevBlockOk;
  }
  BlockScope(const BlockScope&) = delete;
  BlockScope& operator=(const BlockScope&) = delete;
};

// Deterministic --serve-safe pre-capture allocation helper shared by flash90.cuh and host unit tests.
// On OOM or any allocation failure, clears the matching sticky error, nulls all buffer pointers, and
// reports per-job failure via failOomFn / failErrFn (lfFailJob) without silently flipping sparse <-> dense.
template <class ErrT, class AllocFn, class FreeFn, class ClearErrFn, class FailOomFn, class FailErrFn>
inline bool prepareSp128Impl(Sp128Meta& m, int n, int maxH, bool capturing,
                             ErrT okVal, ErrT oomVal,
                             AllocFn&& allocFn, FreeFn&& freeFn, ClearErrFn&& clearErrFn,
                             FailOomFn&& failOomFn, FailErrFn&& failErrFn) {
  if (capturing) {
    failErrFn(okVal, "flash90 sp128: cannot prepare selector buffers during CUDA graph capture");
    return false;
  }
  if (n < MIN_N || n > MAX_N || maxH < MIN_H || maxH > MAX_H) {
    failErrFn(okVal, "flash90 sp128: invalid selector buffer shape");
    return false;
  }
  if (m.bMean != nullptr) {
    float* old = m.bMean;
    m.clearBufPtrs();
    const ErrT fe = freeFn(old);
    if (fe != okVal) clearErrFn(fe);
  }
  const int maxRg4 = (n + 3) / 4;
  const size_t scores = (size_t)maxH * (size_t)MAX_TILES * (size_t)MAX_TILES;
  const size_t badWords = ((size_t)maxH + 3u) & ~size_t(3);
  const size_t bytes = scratchAllocBytes(n, maxH);
  float* b = nullptr;
  ErrT err = allocFn(&b, bytes);
  if (err != okVal || b == nullptr) {
    if (err == okVal) err = oomVal;
    clearErrFn(err);
    m.clearBufPtrs();
    m.resetBias();
    m.used = false;
    if (err == oomVal) {
      failOomFn(bytes);
    } else {
      failErrFn(err, "flash90 sp128: selector buffer allocation failed");
    }
    return false;
  }
  m.bMean = b;
  m.bMax = b + scores;
  m.dBadHead = reinterpret_cast<uint32_t*>(b + 2u * scores);
  m.spBuf = m.dBadHead + badWords;
  m.maxRg4 = maxRg4;
  m.maxH = maxH;
  m.resetBias();
  m.used = false;
  return true;
}

// Staged selector driver shared by flash90.cuh and offline host unit tests.
// - Returns false without launching or failing when the call is cleanly ineligible
//   (sp128 disabled, blockOk==false from low-VRAM R<64, buffers unprepared, or shape/alignment mismatch).
// - Otherwise invokes launchFn(runBias, &failedStage): propagates any non-okVal error via failFn
//   (which fails the job via lfFailJob and stops before launching the consumer), resetting biasReady
//   and leaving m.used untouched.
template <class ErrT, class LaunchFn, class FailFn>
inline bool runSelectorStage(
    Sp128Meta& m,
    const void* qkvg, const void* kvPack,
    const void* bias, bool biasT,
    int n, int rows, int chunkRow0, int stride, int heads, int layout,
    ErrT okVal, LaunchFn&& launchFn, FailFn&& failFn) {
  if (!m.passActive || m.pendingN != n || heads > m.pendingH ||
      !sp128Enabled() || !m.blockOk || !qkvg || !bias || stride < n ||
      layout < IN_F16 || layout > IN_K8Q8_PACK ||
      !sp128ShapeOk(n, rows, chunkRow0, heads, D_HEAD)) {
    return false;
  }
  if (layout == IN_K8Q8_PACK && !kvPack) return false;
  const int rg4 = (rows + 3) / 4;
  // Selector buffers must be prepared eagerly before pass 0 / graph capture (never lazily during capture).
  if (!m.spBuf || !m.bMax || !m.bMean || !m.dBadHead || rg4 > m.maxRg4 || heads > m.maxH) return false;
  const bool runBias = (chunkRow0 == 0) || !m.biasReady ||
                       m.biasPtr != bias || m.biasT != biasT ||
                       m.biasN != n || m.biasStride != stride || m.biasHeads != heads;
  const char* failedStage = nullptr;
  const ErrT err = launchFn(runBias, &failedStage);
  if (err != okVal) {
    m.resetBias();
    failFn(err, failedStage ? failedStage : "launchSelectorTU");
    return false;
  }
  if (runBias) {
    m.biasReady = true;
    m.biasPtr = bias;
    m.biasT = biasT;
    m.biasN = n;
    m.biasStride = stride;
    m.biasHeads = heads;
  }
  m.used = true;
  return true;
}

struct Roi128Estimate {
  double denseTriMs;
  double sparseTriMs;
  double selectorMs;
  double triSpeedup;
  double estFoldSpeedup;
  double extraVramMiB;
  double dollarSavedPer1k;
};

// Analytical Hopper H100 (132 SMs, ~650 eff. TFLOP/s, $2.50/GPU-hr, 10 passes = 9 sparse + 1 dense)
// latency / VRAM / cost-ROI model for pairformer TriAttn (row+col across 48 blocks).
inline Roi128Estimate estimate128TileModel(int n, int heads, int chunkRows, double keepRatio,
                                           int nBlocks = 48, int nPasses = 10, double triShareOfFold = 0.62) {
  if (n <= 0 || heads <= 0 || chunkRows <= 0 || nBlocks <= 0 || nPasses <= 0 ||
      !std::isfinite(keepRatio) || keepRatio <= 0.0 || keepRatio > 1.0 ||
      !std::isfinite(triShareOfFold) || triShareOfFold <= 0.0 || triShareOfFold > 1.0) {
    return Roi128Estimate{};
  }
  const int64_t tiles = ((int64_t)n + 63) / 64;
  const int64_t chunks = ((int64_t)n + (int64_t)chunkRows - 1) / (int64_t)chunkRows;
  const double flopsPerPass = 2.0 * (double)nBlocks * 2.0 * (double)n * (double)n * (double)n * (double)heads * 32.0;
  const double effTflops = 650.0e12;
  const double densePassMs = (flopsPerPass / effTflops) * 1e3;
  const double selPassMs = densePassMs * (0.012 + 0.00015 * (double)tiles / 64.0) + 0.08 * (double)chunks;
  const double sparsePassMs = densePassMs * keepRatio + selPassMs;
  const int spPasses = (nPasses > 1) ? (nPasses - 1) : 0;
  const double denseTotalMs = densePassMs * (double)nPasses;
  const double sparseTotalMs = sparsePassMs * (double)spPasses + densePassMs;
  const double triSpeedup = denseTotalMs / sparseTotalMs;
  const double foldBaseMs = denseTotalMs / triShareOfFold;
  const double foldSparseMs = foldBaseMs - (denseTotalMs - sparseTotalMs);
  const double foldSpeedup = foldBaseMs / foldSparseMs;
  const size_t maskBytes = spBufBytes(n, heads);
  const size_t selBytes = (size_t)heads * (size_t)MAX_TILES * (size_t)MAX_TILES * sizeof(float) * 2u + (size_t)MAX_H * sizeof(uint32_t);
  const double extraMiB = (double)(maskBytes + selBytes) / (1024.0 * 1024.0);
  const double gpuDollarPerSec = 2.50 / 3600.0;
  const double savedSecPerFold = (foldBaseMs - foldSparseMs) * 1e-3;
  const double savedPer1k = savedSecPerFold * gpuDollarPerSec * 1000.0;
  return { denseTotalMs, sparseTotalMs, selPassMs * (double)spPasses, triSpeedup, foldSpeedup, extraMiB, savedPer1k };
}

#if defined(__CUDACC__) || !defined(LF_SP128_HOST_TEST_ONLY)
bool readyTU(bool capturing = false);

cudaError_t launchSelectorTU(
    const half* qkvg, const uint8_t* kvPack,
    const half* bias, bool biasT,
    int n, int rows, int chunkRow0, int stride, int heads, int layout,
    bool all1, uint32_t spDiag, int minKeep,
    Mask128 shKey, Mask128 shAll,
    int poolPct, int thrPct, float massFloor,
    float qScale, bool runBias,
    float* bMean, float* bMax, uint32_t* dBadHead, uint32_t* spBuf,
    cudaStream_t stream,
    const char** failedStage = nullptr);

template <class FailFn>
inline bool launchSelector(
    const half* qkvg, const uint8_t* kvPack,
    const half* bias, bool biasT,
    int n, int rows, int chunkRow0, int stride, int heads, int layout,
    int topK, float qScale, cudaStream_t stream, FailFn&& failFn) {
  (void)topK;
  auto& m = meta();
  return runSelectorStage<cudaError_t>(
      m, static_cast<const void*>(qkvg), static_cast<const void*>(kvPack),
      static_cast<const void*>(bias), biasT,
      n, rows, chunkRow0, stride, heads, layout, cudaSuccess,
      [&](bool runBias, const char** failedStage) -> cudaError_t {
        return launchSelectorTU(
            qkvg, kvPack, bias, biasT, n, rows, chunkRow0, stride, heads, layout,
            sp128All1(), (uint32_t)sp128Diag(), sp128MinKeep(),
            m.chainFloor, m.chainFloor,
            sp128PoolPct(), sp128ThrPct(), (float)sp128FloorPct() * 0.01f,
            qScale, runBias,
            m.bMean, m.bMax, m.dBadHead, m.spBuf, stream, failedStage);
      },
      std::forward<FailFn>(failFn));
}
#endif

}  // namespace sp128
}  // namespace fl90
#endif
