// af2_msa16_sp.h - Opt-in Hopper (sm_90a) 16-bit (--no-fp8) AlphaFold2 Main MSA Row Attention
// block-sparse SeerAttention helper.
//
// Default-OFF: LF_AF2_MSA16_SP=0 compiles out completely (0-byte preprocessed diff in callers,
// 0 SASS diff). Even when LF_AF2_MSA16_SP=1, LF_AF2_MSA16_SP_ENV=0 makes 0 std::getenv() calls.
//
// Reuses the Hopper wide 16-bit SeerAttention selector (biasMaxTile16K + seerGated16JointMaskK /
// seerGated16MeanMaskK in flash90_4x4_8_hot_tu.cu) and consumer (streamRows16_4x4K<GATED=true,
// SPARSE=true> in flash90_4x4_16*_tu.cu) with rectangular row-safe sizing (rows = S_msa != n = L,
// zero qMean/kMean HBM, spDiag=0 in Joint mode so MSA sequence indices are never pinned as residue
// tiles), strictly pre-allocated outside CUDA graph capture, and dense final recycle pass.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#if defined(LF_AF2_MSA16_SP_ENV) && LF_AF2_MSA16_SP_ENV
#include <cerrno>
#include <cstdlib>
#endif

#ifndef LF_TLS
#define LF_TLS thread_local
#endif

#ifndef LF_AF2_MSA16_SP
#define LF_AF2_MSA16_SP 0
#endif

#ifndef LF_AF2_MSA16_SP_ENV
#define LF_AF2_MSA16_SP_ENV 0
#endif

#ifndef LF_AF2_MSA16_SP_TRACE
#define LF_AF2_MSA16_SP_TRACE 0
#endif

#ifndef LF_AF2_MSA16_SP_MIN_N
#define LF_AF2_MSA16_SP_MIN_N 900
#endif

#ifndef LF_AF2_MSA16_SP_MAX_N
#define LF_AF2_MSA16_SP_MAX_N 4096
#endif

#ifndef LF_AF2_MSA16_SP_MIN_ROWS
#define LF_AF2_MSA16_SP_MIN_ROWS 128
#endif

#ifndef LF_AF2_MSA16_SP_SKIP_BLOCKS
#define LF_AF2_MSA16_SP_SKIP_BLOCKS 2
#endif

namespace af2msa16sp {

constexpr int HEADS = 8;
constexpr int D_HEAD = 32;
constexpr int C_MSA = 256;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr int MAX_TILES = 64;
constexpr int MAX_RG4 = 1024;
constexpr int MAX_N = 4096;
constexpr int MAX_ROWS = MAX_RG4 * 4;
constexpr int MAX_HEADS = 16;
constexpr size_t SP_HEADER_U32 = 16u;
constexpr size_t SP_HEADER_BYTES = SP_HEADER_U32 * sizeof(uint32_t);
constexpr size_t SP_BUF_ALIGN = 64u;
constexpr unsigned JOINT_TAG = 5u;
constexpr int JOINT_TRIP = 16;
constexpr int JOINT_PAIR = JOINT_TRIP + 10;

static_assert(LF_AF2_MSA16_SP_MIN_N >= 256 && LF_AF2_MSA16_SP_MIN_N <= MAX_N,
              "LF_AF2_MSA16_SP_MIN_N must be in [256, 4096]");
static_assert(LF_AF2_MSA16_SP_MAX_N >= LF_AF2_MSA16_SP_MIN_N && LF_AF2_MSA16_SP_MAX_N <= MAX_N,
              "LF_AF2_MSA16_SP_MAX_N must be in [MIN_N, 4096]");
static_assert(LF_AF2_MSA16_SP_MIN_ROWS >= 64 && LF_AF2_MSA16_SP_MIN_ROWS <= MAX_ROWS,
              "LF_AF2_MSA16_SP_MIN_ROWS must be in [64, 4096]");
static_assert(LF_AF2_MSA16_SP_SKIP_BLOCKS >= 0,
              "LF_AF2_MSA16_SP_SKIP_BLOCKS must be >= 0");

inline constexpr int minN() { return LF_AF2_MSA16_SP_MIN_N; }
inline constexpr int maxN() { return LF_AF2_MSA16_SP_MAX_N; }
inline constexpr int minRows() { return LF_AF2_MSA16_SP_MIN_ROWS; }
inline constexpr int skipBlocks() { return LF_AF2_MSA16_SP_SKIP_BLOCKS; }

// Overflow-safe ceiling division for positive 32-bit counts.
inline constexpr int tileCount(int n) {
  if (n <= 0) return 0;
  return static_cast<int>((static_cast<uint64_t>(n) - 1u) / static_cast<uint64_t>(BK) + 1u);
}

inline constexpr int rowGroupCount(int rows) {
  if (rows <= 0) return 0;
  return static_cast<int>((static_cast<uint64_t>(rows) - 1u) / 4u + 1u);
}

// Checked 64-bit unsigned arithmetic and power-of-two alignment helpers.
inline constexpr bool checkedMulSize(size_t a, size_t b, size_t& out) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

inline constexpr bool checkedAddSize(size_t a, size_t b, size_t& out) {
  if (b > std::numeric_limits<size_t>::max() - a) return false;
  out = a + b;
  return true;
}

inline constexpr bool checkedAlignUp(size_t val, size_t align, size_t& out) {
  if (align == 0u || (align & (align - 1u)) != 0u) return false;
  const size_t mask = align - 1u;
  if (val > std::numeric_limits<size_t>::max() - mask) return false;
  out = (val + mask) & ~mask;
  return true;
}

// Rectangular wide-16 SeerAttention buffer layout (bMax + spBuf64; zero qMean/kMean HBM).
// Sized from actual MSA rows (rg4 = ceil(rows / 4)) and heads, never assuming rows == n.
struct WideBufLayout {
  bool ok = false;
  int rg4 = 0;
  int heads = 0;
  size_t bMaxElems = 0;
  size_t bMaxBytes = 0;
  size_t spBufOffset = 0;
  size_t spBufBytes = 0;
  size_t totalBytes = 0;
};

inline constexpr WideBufLayout wideBufLayoutFromDims(size_t rg4, size_t heads,
                                                     size_t maxTiles = static_cast<size_t>(MAX_TILES)) {
  if (rg4 == 0u || heads == 0u || maxTiles == 0u) return {};
  if (rg4 > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      heads > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return {};
  }
  size_t tileArea = 0;
  size_t bMaxElems = 0;
  size_t bMaxBytes = 0;
  size_t spBufOffset = 0;
  size_t rgHeads = 0;
  size_t spMasks = 0;
  size_t spMaskBytes = 0;
  size_t spBufBytes = 0;
  size_t totalBytes = 0;
  if (!checkedMulSize(maxTiles, maxTiles, tileArea) ||
      !checkedMulSize(heads, tileArea, bMaxElems) ||
      !checkedMulSize(bMaxElems, sizeof(float), bMaxBytes) ||
      !checkedAlignUp(bMaxBytes, SP_BUF_ALIGN, spBufOffset) ||
      !checkedMulSize(rg4, heads, rgHeads) ||
      !checkedMulSize(rgHeads, maxTiles, spMasks) ||
      !checkedMulSize(spMasks, sizeof(uint64_t), spMaskBytes) ||
      !checkedAddSize(SP_HEADER_BYTES, spMaskBytes, spBufBytes) ||
      !checkedAddSize(spBufOffset, spBufBytes, totalBytes)) {
    return {};
  }
  return WideBufLayout{true, static_cast<int>(rg4), static_cast<int>(heads),
                       bMaxElems, bMaxBytes, spBufOffset, spBufBytes, totalBytes};
}

inline constexpr WideBufLayout wideBufLayout(int rows, int heads) {
  if (rows < 1 || rows > MAX_ROWS || heads <= 4 || heads > MAX_HEADS) return {};
  const int rg4 = rowGroupCount(rows);
  if (rg4 < 1 || rg4 > MAX_RG4) return {};
  return wideBufLayoutFromDims(static_cast<size_t>(rg4), static_cast<size_t>(heads),
                               static_cast<size_t>(MAX_TILES));
}

// Matches seerGated16JointMaskK / streamRows16_4x4K::getItemMask indexing for rectangular rows != n.
inline constexpr bool maskSlotOffsetChecked(int rg, int rg4, int h, int heads, int slotIdx, size_t& out) {
  if (rg < 0 || rg4 < 1 || rg4 > MAX_RG4 || rg >= rg4 ||
      h < 0 || heads < 1 || heads > MAX_HEADS || h >= heads ||
      slotIdx < 0 || slotIdx >= MAX_TILES) {
    return false;
  }
  size_t rgH = 0;
  size_t base = 0;
  size_t shifted = 0;
  if (!checkedMulSize(static_cast<size_t>(rg), static_cast<size_t>(heads), rgH) ||
      !checkedAddSize(rgH, static_cast<size_t>(h), base) ||
      !checkedMulSize(base, static_cast<size_t>(MAX_TILES), shifted) ||
      !checkedAddSize(shifted, static_cast<size_t>(slotIdx), out)) {
    return false;
  }
  return true;
}

inline constexpr size_t maskSlotOffset(int rg, int h, int heads, int slotIdx) {
  size_t off = 0u;
  return maskSlotOffsetChecked(rg, MAX_RG4, h, heads, slotIdx, off) ? off : 0u;
}

// Matches fl90::JointGroups::index(tiles, qt0, isTrip, isPair).
inline constexpr int jointSlotIndex(int tiles, int qt0, bool isTrip, bool isPair) {
  if (tiles < 4 || tiles > MAX_TILES || qt0 < 0 || qt0 >= tiles) return -1;
  if (isPair) return JOINT_PAIR;
  if (isTrip) {
    const int idx = JOINT_TRIP + (tiles - 3) - qt0;
    return (idx >= JOINT_TRIP && idx < MAX_TILES) ? idx : -1;
  }
  const int idx = qt0 >> 2;
  return (idx >= 0 && idx < JOINT_TRIP) ? idx : -1;
}

// Matches jointNeedPair(tiles, rg4, noPair) in flash90_4x4_8_tu.cu.
inline constexpr bool jointNeedsPair(int tiles, int rg4, bool noPair) {
  if (tiles < 4 || tiles > MAX_TILES || rg4 < 1 || rg4 > MAX_RG4) return false;
  const int rem4 = tiles & 3;
  return !noPair && ((rem4 == 2 && tiles >= 10) || (rem4 == 1 && tiles >= 9)) &&
         (rg4 >= 2) && ((rg4 & 1) == 0);
}

// Rectangular MSA row axis is sequence index (not residue index): never pin row0 >> 6 (bit 1 = 2u).
inline constexpr uint32_t rectSpDiag(bool jointMode) { return jointMode ? 0u : 1u; }

// Pin every 64-residue tile touched by a chain that lacks a whole unmixed 64-residue tile.
inline uint64_t computeChainFloorMask(const int* asymId, int L) {
  if (!asymId || L <= 0 || L > MAX_N) return 0ull;
  struct ChainTiles { uint64_t mask = 0; bool full = false; };
  std::map<int, ChainTiles> chains;
  for (int j0 = 0; j0 < L; j0 += BK) {
    const int j1 = std::min(L, j0 + BK);
    const int tile = j0 / BK;
    bool same = (j1 == j0 + BK);
    for (int j = j0; j < j1; ++j) {
      chains[asymId[j]].mask |= (1ull << tile);
      if (asymId[j] != asymId[j0]) same = false;
    }
    if (same) chains[asymId[j0]].full = true;
  }
  uint64_t floorMask = 0ull;
  for (const auto& c : chains) {
    if (!c.second.full) floorMask |= c.second.mask;
  }
  return floorMask;
}

struct FoldPolicy {
  int cc = 0;
  bool hopperReady = false;
  int L = 0;
  int rows = 0;
  bool fast = false;
  bool pair16 = false;
  bool msa16Bf16 = false;
  bool fp8Msa = false;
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
  bool hasAsymId = false;
  bool vScaleActive = false;
};

inline constexpr bool foldPolicyAllowed(const FoldPolicy& p,
                                        int loN = LF_AF2_MSA16_SP_MIN_N,
                                        int hiN = LF_AF2_MSA16_SP_MAX_N,
                                        int loRows = LF_AF2_MSA16_SP_MIN_ROWS) {
  if (loN < 1 || hiN < loN || hiN > MAX_N || loRows < 1 || loRows > MAX_ROWS) return false;
  if (p.L < loN || p.L > hiN || p.rows < loRows || p.rows > MAX_ROWS) return false;
  const int tiles = tileCount(p.L);
  const int rg4 = rowGroupCount(p.rows);
  return p.cc == 90 && p.hopperReady && p.fast && p.pair16 && p.msa16Bf16 && !p.fp8Msa &&
         !p.tight && !p.warm && !p.hasOracle && !p.writeFrames && !p.saveEmbeddings &&
         !p.dropout && p.tolerance <= 0.0 && p.passes >= 2 &&
         !p.pvHaccOff && !p.pvHaccHold && p.sparseApprox2 && p.hasAsymId && p.vScaleActive &&
         tiles >= 4 && tiles <= MAX_TILES && rg4 >= 1 && rg4 <= MAX_RG4;
}

inline constexpr int sparsePassLimit(int passes, int spPassesMacro) {
  if (passes < 2 || spPassesMacro == 0) return 0;
  const int lastPass = passes - 1;
  if (spPassesMacro < 0) return lastPass;
  return (spPassesMacro < lastPass) ? spPassesMacro : lastPass;
}

inline constexpr bool passEligible(int pass, int passes, int spPassesMacro,
                                   bool pvHaccOff, bool pvHaccHold) {
  return !pvHaccOff && !pvHaccHold && pass >= 0 && pass < sparsePassLimit(passes, spPassesMacro);
}

inline bool isMainMsaRowPrefix(const char* prefix) {
  if (!prefix) return false;
  static constexpr char kPref[] = "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias";
  return std::strncmp(prefix, kPref, sizeof(kPref) - 1) == 0;
}

inline bool callShapeEligible(const char* prefix, int blk, int n, int stride, int heads, int d,
                              int c, int rows, bool masked, bool hasDropout,
                              int skipB = LF_AF2_MSA16_SP_SKIP_BLOCKS,
                              int loN = LF_AF2_MSA16_SP_MIN_N,
                              int hiN = LF_AF2_MSA16_SP_MAX_N,
                              int loRows = LF_AF2_MSA16_SP_MIN_ROWS) {
  if (skipB < 0 || loN < 1 || hiN < loN || hiN > MAX_N || loRows < 1 || loRows > MAX_ROWS) return false;
  if (blk < skipB || n < loN || n > hiN || rows < loRows || rows > MAX_ROWS) return false;
  if (stride < n || (stride % 8) != 0) return false;
  const int tiles = tileCount(n);
  const int rg4 = rowGroupCount(rows);
  return isMainMsaRowPrefix(prefix) &&
         heads == HEADS && d == D_HEAD && c == C_MSA &&
         !masked && !hasDropout &&
         tiles >= 4 && tiles <= MAX_TILES &&
         rg4 >= 1 && rg4 <= MAX_RG4;
}

// Host-side precondition check for pre-allocation (strictly refuses capture).
inline constexpr bool allocPreconditionOk(bool capturing, int curDev, bool alreadyAllocated,
                                          int rows, int heads, bool hasRoom) {
  const auto lay = wideBufLayout(rows, heads);
  return !capturing && curDev >= 0 && !alreadyAllocated && hasRoom &&
         lay.ok && lay.totalBytes > 0u;
}

// Overflow-safe validation mirror for seer::launchWide16MeanSelector.
inline constexpr bool wideSelectorArgsValid(bool hasPtrs, bool rect, int n, int rows, int chunkRow0,
                                            int stride, int heads, int effMinN, int maxRg4, int maxH) {
  if (!hasPtrs || heads <= 4 || heads > MAX_HEADS ||
      n < 1 || n < effMinN || n > MAX_N || stride < n ||
      rows < 1 || rows > MAX_ROWS) {
    return false;
  }
  const bool badRows = rect ? (chunkRow0 != 0)
                            : (rows > n || chunkRow0 < 0 || chunkRow0 > n - rows);
  if (badRows) return false;
  const int tiles = tileCount(n);
  const int rg4 = rowGroupCount(rows);
  if (tiles < 4 || tiles > MAX_TILES || rg4 < 1 || rg4 > MAX_RG4) return false;
  if (maxRg4 < 1 || maxRg4 > MAX_RG4 || rg4 > maxRg4) return false;
  if (maxH <= 4 || maxH > MAX_HEADS || heads > maxH) return false;
  return true;
}

#if LF_AF2_MSA16_SP
#if LF_AF2_MSA16_SP_ENV
inline int parseEnvInt(const char* name, int defVal) {
  const char* s = std::getenv(name);
  if (!s || !*s) return defVal;
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' ||
      v < static_cast<long>(std::numeric_limits<int>::min()) ||
      v > static_cast<long>(std::numeric_limits<int>::max())) {
    return defVal;
  }
  return static_cast<int>(v);
}
inline bool envEnabled() { return parseEnvInt("AF2_MSA16_SP", 1) != 0; }
inline bool envTraceEnabled() { return parseEnvInt("AF2_MSA16_SP_TRACE", LF_AF2_MSA16_SP_TRACE) != 0; }
#else
inline constexpr bool envEnabled() { return true; }
inline constexpr bool envTraceEnabled() { return LF_AF2_MSA16_SP_TRACE != 0; }
#endif

struct State {
  bool foldActive = false;
  bool passActive = false;
  int allocDev = -1;
  int maxRg4 = 0;
  int maxH = 0;
  bool ownsWideBuf = false;
  bool ownsChainFloor = false;
  uint64_t executedCalls = 0;
  uint64_t capturingCalls = 0;
  uint64_t capturedCallsPerReplay = 0;
};

inline State& state() {
  static LF_TLS State s{};
  return s;
}

inline void foldReset() {
  state() = State{};
}

inline bool foldBegin(const FoldPolicy& policy, bool hasPreallocBuf, int dev,
                      int maxRg4, int maxH, bool ownsBuf, bool ownsFloor) {
  foldReset();
  if (!envEnabled() || !foldPolicyAllowed(policy) || !hasPreallocBuf || dev < 0) return false;
  const int needRg4 = rowGroupCount(policy.rows);
  if (needRg4 < 1 || maxRg4 < needRg4 || maxRg4 > MAX_RG4 || maxH < HEADS || maxH > MAX_HEADS) return false;
  auto& st = state();
  st.foldActive = true;
  st.passActive = false;
  st.allocDev = dev;
  st.maxRg4 = maxRg4;
  st.maxH = maxH;
  st.ownsWideBuf = ownsBuf;
  st.ownsChainFloor = ownsFloor;
  return true;
}

inline void setPassActive(bool active) {
  auto& st = state();
  st.passActive = st.foldActive && active;
}

inline bool isFoldActive() { return state().foldActive; }
inline bool isPassActive() { return state().foldActive && state().passActive; }

inline bool canArmCall(int curDev, int n, int rows, int heads, bool hasBuf) {
  const auto& st = state();
  if (!st.foldActive || !st.passActive || !hasBuf) return false;
  if (curDev < 0 || curDev != st.allocDev) return false;
  if (heads != HEADS || heads > st.maxH || st.maxH > MAX_HEADS) return false;
  if (n < minN() || n > maxN() || n > MAX_N || rows < minRows() || rows > MAX_ROWS) return false;
  const int tiles = tileCount(n);
  const int rg4 = rowGroupCount(rows);
  return tiles >= 4 && tiles <= MAX_TILES && rg4 >= 1 && rg4 <= st.maxRg4 && rg4 <= MAX_RG4;
}

inline void beginCapture() {
  state().capturingCalls = 0;
}

inline void recordLaunch(bool used, bool capturing) {
  if (!used) return;
  auto& st = state();
  if (capturing) {
    ++st.capturingCalls;
  } else {
    ++st.executedCalls;
  }
}

inline void endCapture(bool succeeded) {
  auto& st = state();
  st.capturedCallsPerReplay = succeeded ? st.capturingCalls : 0;
  st.capturingCalls = 0;
}

inline void recordReplay() {
  auto& st = state();
  if (st.foldActive && st.passActive) {
    st.executedCalls += st.capturedCallsPerReplay;
  }
}

inline void clearCaptured() {
  auto& st = state();
  st.capturedCallsPerReplay = 0;
  st.capturingCalls = 0;
}

inline void resetCallsOnRetry() {
  auto& st = state();
  st.passActive = false;
  st.executedCalls = 0;
  st.capturingCalls = 0;
  st.capturedCallsPerReplay = 0;
}

inline uint64_t executedCalls() { return state().executedCalls; }
#else
inline constexpr bool envEnabled() { return false; }
inline constexpr bool envTraceEnabled() { return false; }
inline void foldReset() {}
inline bool foldBegin(const FoldPolicy&, bool, int, int, int, bool, bool) { return false; }
inline void setPassActive(bool) {}
inline bool isFoldActive() { return false; }
inline bool isPassActive() { return false; }
inline bool canArmCall(int, int, int, int, bool) { return false; }
inline void beginCapture() {}
inline void recordLaunch(bool, bool) {}
inline void endCapture(bool) {}
inline void recordReplay() {}
inline void clearCaptured() {}
inline void resetCallsOnRetry() {}
inline uint64_t executedCalls() { return 0; }
#endif

}  // namespace af2msa16sp
