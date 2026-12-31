// sp_conf.h - Opt-in fresh-mask block-sparse TriAttn for confidence.blocks.*
// on Hopper (sm_90a SeerAttention, 8b & 16b) and Ampere (sm_80 sparsegrid80).
//
// Compile-time switches (default OFF):
//   LF_FL_SP_CONF     : 0 = compiled out (0-line preprocessed diff vs stock), 1 = enabled under --approx=2 --spatt
//   LF_FL_SP_CONF_ENV : 0 = zero std::getenv() calls (default), 1 = also allow AF3_FL_SP_CONF=0 runtime opt-out
//
// Pure C++17 header (zero CUDA header dependency) so host unit tests exercise the exact
// same prefix parser, gating predicates, Seer16 layout math, chain-floor computation,
// and noexcept RAII guard state machine as af3.cu / pairtrack.cuh.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <type_traits>

#ifndef LF_FL_SP_CONF
#define LF_FL_SP_CONF 0
#endif
#ifndef LF_FL_SP_CONF_ENV
#define LF_FL_SP_CONF_ENV 0
#endif
#if LF_FL_SP_CONF < 0 || LF_FL_SP_CONF > 1
#error "LF_FL_SP_CONF must be 0 or 1"
#endif
#if LF_FL_SP_CONF_ENV < 0 || LF_FL_SP_CONF_ENV > 1
#error "LF_FL_SP_CONF_ENV must be 0 or 1"
#endif
#if LF_FL_SP_CONF_ENV != 0
#include <cstdlib>
#endif

#ifndef LF_TLS
#define LF_TLS
#endif

namespace sp_conf {

// Parse an optional AF3_FL_SP_CONF string with atoi-equivalent non-zero semantics (no overflow UB).
// Unset (nullptr) defaults to enabled when LF_FL_SP_CONF == 1.
inline bool parseEnvFlag(const char* e) noexcept {
  if (!e) return true;
  while (*e == ' ' || *e == '\t') ++e;
  if (*e == '+' || *e == '-') ++e;
  if (*e < '0' || *e > '9') return false;
  while (*e == '0') ++e;
  return (*e >= '1' && *e <= '9');
}

inline bool enabled() {
#if LF_FL_SP_CONF == 0
  return false;
#elif LF_FL_SP_CONF_ENV != 0
  static const bool on = parseEnvFlag(std::getenv("AF3_FL_SP_CONF"));
  return on;
#else
  return true;
#endif
}

// Strictly matches confidence Pairformer block prefixes used by pairUpdates / gridAttention:
//   "confidence.blocks.<k>"
//   "confidence.blocks.<k>.pairAttention1"
//   "confidence.blocks.<k>.pairAttention2"
// where <k> is a canonical non-negative decimal integer ("0", "1", ..., "10", ...).
// Rejects nullptr, empty, negative, non-canonical leading zeros, overflow, trunk.*,
// ddeConfidence.*, confidence.decoder.*, and non-TriAttn submodules.
inline bool isConfidenceBlockPrefix(const char* pre, int* blkOut = nullptr) noexcept {
  if (blkOut) *blkOut = -1;
  if (!pre) return false;
  constexpr char kPref[] = "confidence.blocks.";
  constexpr size_t kPrefLen = sizeof(kPref) - 1;
  if (std::strncmp(pre, kPref, kPrefLen) != 0) return false;
  const char* p = pre + kPrefLen;
  if (*p < '0' || *p > '9') return false;
  if (p[0] == '0' && p[1] >= '0' && p[1] <= '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    if (idx > 100000) return false;
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  const bool suffixOk = (*p == '\0') ||
                        (std::strcmp(p, ".pairAttention1") == 0) ||
                        (std::strcmp(p, ".pairAttention2") == 0);
  if (!suffixOk) return false;
  if (blkOut) *blkOut = idx;
  return true;
}

struct CommonGate {
  bool enabled = false;
  bool sparseAllowed = false;       // --approx=2 --spatt
  bool approx2 = false;             // approxAllowed(2)
  bool allowApprox = false;         // lfmath::allowApprox()
  bool fast = false;
  bool confHalf = false;            // CONF_HALF
  bool trunkPair16 = false;         // TRUNK_PAIR16
  bool structural = false;          // OpenDDE uses ddeConfidence.blocks.*
  bool sharded = false;             // !sharded(t)
  int world = 1;                    // mg::WORLD == 1
  bool hasShardedConf = false;      // shardedConf.empty()
  bool hf3 = false;                 // HelixFold3 confidence head
  bool parallelPairformer = false;  // Chai-1 parallel pair updates
  bool bf16TriAttBias = false;      // blocks fused 128-ch pair attention
  bool maskAllOnes = false;         // MASK_ALL_ONES
  bool pairMaskNull = false;        // !t.pairMask
  bool pvHaccOff = false;           // fl90::PV_HACC_OFF
  bool pvHaccHold = false;          // fl90::PV_HACC_HOLD
  int confC = 0;                    // confidence.pairChannels (must be 128)
  int confHeads = 0;                // verified 4 across all blocks
  int confDim = 0;                  // verified 32 across all blocks
  int confBlocks = 0;               // > 0
  bool allBlockDimsMatch = false;   // all confidence.blocks.0..confBlocks-1 match H=4, D=32 on pairAttention{1,2}
  int n = 0;
};

inline bool commonEligible(const CommonGate& g) noexcept {
  return g.enabled && g.sparseAllowed && g.approx2 && g.allowApprox &&
         g.fast && g.confHalf && g.trunkPair16 &&
         !g.structural && !g.sharded && g.world == 1 && !g.hasShardedConf &&
         !g.hf3 && !g.parallelPairformer && !g.bf16TriAttBias &&
         !g.pvHaccOff && !g.pvHaccHold &&
         g.confC == 128 && g.confHeads == 4 && g.confDim == 32 &&
         g.confBlocks > 0 && g.allBlockDimsMatch && g.n > 0;
}

struct HopperGate {
  CommonGate common{};
  bool hopperKernels = false;
  bool seerCompiled = false;        // LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
  bool fp8Asked = false;            // fp8Asked90()
  bool fp8PhaseMatches = false;     // fp8TriHopper() == fp8Asked90()
  bool shortPair128 = false;        // shortPair(n*n, 128)
  bool hasAsymId = false;           // M.has("batch.asymId") && M.len == n
  bool seer8Compiled = false;       // LF_FL8_SP_SEER_4K != 0
  bool seer16Compiled = false;      // LF_FL16_SP_SEER != 0
  bool pv8tRefused = false;         // fl90::PV8T_REFUSED
  bool pv8tWillConsume = false;     // fl90::pv8tWillConsume(n, 4, 32)
  bool kv16PackWillConsume = false; // fl90::kv16PackWillConsume(n, 4, 32)
  int minN8 = 900;                  // LF_FL8_SEER_4K_MIN_N
  bool short8Allowed = false;       // LF_FL8_SEER_SHORT && seer8ShortModel && SEER_JOINT_MODEL && short8Band(n)
  int minN16 = 961;                 // LF_FL16_SEER_MIN_N
  int maxN = 4096;                  // seer::MAX_N16
};

inline bool hopperEligible(const HopperGate& g) noexcept {
  if (!commonEligible(g.common)) return false;
  if (!g.common.maskAllOnes) return false;
  if (!g.hopperKernels || !g.seerCompiled || !g.fp8PhaseMatches || g.shortPair128 || !g.hasAsymId) return false;
  const int n = g.common.n;
  if (n > g.maxN || ((n + 63) / 64) < 4) return false;
  if (g.fp8Asked) {
    return g.seer8Compiled && !g.pv8tRefused && g.pv8tWillConsume &&
           (n >= g.minN8 || g.short8Allowed);
  }
  return g.seer16Compiled && g.kv16PackWillConsume && n >= g.minN16;
}

struct AmpereGate {
  CommonGate common{};
  bool sparseGrid80Compiled = false; // LF_SPARSE_GRID80 != 0
  bool hopperKernels = false;        // Hopper uses Seer, not Ampere sparsegrid80
  bool wideOn = false;               // sparsegrid80::WIDE_ON
  bool wideDeviceOk = false;         // sparsegrid80::wideFixedDevice(cc)
  bool wideAdaptSkipConf = false;    // LF_SPARSE_GRID80_ADAPT_SKIP_CONF && sparsegrid80::wideAdaptActive()
  int wideMinN = 600;                // cc==89 ? LF_SPARSE_GRID80_WIDE_MIN_SM89 : LF_SPARSE_GRID80_WIDE_MIN_N
  int wideKKeep = 128;               // wideAdaptActive() ? WIDE_ADAPT_K_MIN : wideKKeep(n)
  bool beanOn = false;               // sparsegrid80::ON
  bool beanArchOk = false;           // sparsegrid80::eligible archOk
  int beanMinN = 600;                // sparsegrid80::minTokens(cc)
  int beanKKeep = 128;               // sparsegrid80::K_KEEP
  int bk = 8;                        // sparsegrid80::BK
  int maxNkBlk = 512;                // sparsegrid80::MAX_NK_BLK
};

inline bool ampereEligible(const AmpereGate& g) noexcept {
  if (!commonEligible(g.common)) return false;
  if (!(g.common.maskAllOnes || g.common.pairMaskNull)) return false;
  if (!g.sparseGrid80Compiled || g.hopperKernels) return false;
  if (g.bk <= 0 || g.maxNkBlk <= 0) return false;
  const int n = g.common.n;
  const int nkBlk = (n + g.bk - 1) / g.bk;
  if (nkBlk <= 0 || nkBlk > g.maxNkBlk) return false;
  const bool wideOk = g.wideOn && g.wideDeviceOk && !g.wideAdaptSkipConf &&
                      g.wideKKeep > 0 && n >= g.wideMinN && n > g.wideKKeep + 64 &&
                      (g.wideKKeep / g.bk) < nkBlk;
  const bool beanOk = g.beanOn && g.beanArchOk &&
                      g.beanKKeep > 0 && n >= g.beanMinN && n > g.beanKKeep + 64 &&
                      (g.beanKKeep / g.bk) < nkBlk;
  return wideOk || beanOk;
}

// Exact Seer16 mean-buffer layout matching flash90.cuh::prepareSeer16().
inline constexpr size_t seer16Elems(int n) noexcept {
  return (n > 0) ? (size_t)n * (size_t)((n + 63) / 64) * 128u : 0u;
}

inline constexpr size_t seer16Bytes(int n, size_t selectorHeads, size_t maxTiles16, size_t spBuf64Bytes) noexcept {
  const size_t elems = seer16Elems(n);
  const size_t scores = selectorHeads * maxTiles16 * maxTiles16;
  return 2u * elems * 2u + scores * sizeof(float) + spBuf64Bytes;
}

// Pin every 64-token tile touched by a chain that lacks a whole unmixed 64-token tile
// (ligands, ions, short peptides, modified residues), matching af3.cu trunk Seer policy.
inline uint64_t computeChainFloorMask(const int* asym, int n) {
  if (!asym || n <= 0) return 0ull;
  const int lim = (n <= 4096) ? n : 4096;
  struct ChainTiles { uint64_t mask = 0ull, full = 0ull; };
  std::map<int, ChainTiles> chains;
  for (int j0 = 0; j0 < lim; j0 += 64) {
    const int j1 = (j0 + 64 < lim) ? (j0 + 64) : lim;
    bool same = (j1 == j0 + 64);
    const uint64_t bit = 1ull << (unsigned)(j0 / 64);
    for (int j = j0; j < j1; ++j) {
      chains[asym[j]].mask |= bit;
      if (asym[j] != asym[j0]) same = false;
    }
    if (same) chains[asym[j0]].full |= bit;
  }
  uint64_t floorMask = 0ull;
  for (const auto& kv : chains) {
    if (!kv.second.full) floorMask |= kv.second.mask;
  }
  return floorMask;
}

struct State {
  bool hopperArmed = false;
  bool ampereArmed = false;
  void* pendingSeerFree = nullptr;
};
inline LF_TLS State STATE{};

inline bool hopperBlockEligible(const char* pre) noexcept {
  return STATE.hopperArmed && isConfidenceBlockPrefix(pre);
}

// When Ampere confidence sparse is armed for a validated C=128 H=4 D=32 confidence head,
// bypass sparsegrid80::isEarlyBlock() on confidence.blocks.{0..1} by returning nullptr
// (preserving all arch/length/budget/ADAPT_SKIP_CONF checks in sparsegrid80::eligible*).
inline const char* amperePre(const char* pre, int C, int heads, int D) noexcept {
  if (STATE.ampereArmed && C == 128 && heads == 4 && D == 32 && isConfidenceBlockPrefix(pre)) {
    return nullptr;
  }
  return pre;
}

struct HostBindings {
  bool* sparsePass = nullptr;
  bool* seerReady = nullptr;
  uint64_t* chainFloorMask = nullptr;
  bool* bytes16Model = nullptr;
  void (*clearSeerMeta)() noexcept = nullptr;
};

// Strictly noexcept-destructible RAII guard for confidence block-sparse execution.
// - Normal exit: call finish(syncAndFree) after confidence GPU work completes to disarm
//   flags, sync STREAM, and immediately release the Seer16 buffer.
// - Unwinding exit (~Guard() noexcept): ZERO CUDA calls (never cudaDeviceSynchronize,
//   never CK()). Disarms all flags, clears Seer16 pointers, and transfers any still-owned
//   device buffer to STATE.pendingSeerFree for safe release after --serve's device sync,
//   at next job start, or in FORGET_HOOKS.
struct Guard {
  bool active = false;
  bool hopper = false;
  bool ampere = false;
  bool restoreBytes16 = false;
  bool savedBytes16 = false;
  void* ownedSeerBuf = nullptr;
  HostBindings bind{};

  Guard() noexcept = default;
  Guard(const Guard&) = delete;
  Guard& operator=(const Guard&) = delete;

  void armAmpere() noexcept {
    active = true;
    ampere = true;
    STATE.ampereArmed = true;
  }

  void armHopper(void* seerBuf, uint64_t chainFloor, bool disableBytes16, HostBindings b) noexcept {
    active = true;
    hopper = true;
    ownedSeerBuf = seerBuf;
    bind = b;
    STATE.hopperArmed = true;
    if (bind.chainFloorMask) *bind.chainFloorMask = chainFloor;
    if (bind.seerReady) *bind.seerReady = false;
    if (bind.sparsePass) *bind.sparsePass = true;
    if (disableBytes16 && bind.bytes16Model) {
      savedBytes16 = *bind.bytes16Model;
      restoreBytes16 = true;
      *bind.bytes16Model = false;
    }
  }

  void* disarmFlagsNoexcept() noexcept {
    if (!active) return nullptr;
    if (hopper) {
      STATE.hopperArmed = false;
      if (bind.sparsePass) *bind.sparsePass = false;
      if (bind.seerReady) *bind.seerReady = false;
      if (bind.chainFloorMask) *bind.chainFloorMask = 0ull;
      if (restoreBytes16 && bind.bytes16Model) *bind.bytes16Model = savedBytes16;
      if (bind.clearSeerMeta) bind.clearSeerMeta();
    }
    if (ampere) {
      STATE.ampereArmed = false;
    }
    void* ptr = ownedSeerBuf;
    ownedSeerBuf = nullptr;
    active = false;
    hopper = false;
    ampere = false;
    restoreBytes16 = false;
    return ptr;
  }

  template <class SyncAndFreeFn>
  void finish(SyncAndFreeFn&& syncAndFree) {
    void* ptr = disarmFlagsNoexcept();
    if (ptr) syncAndFree(ptr);
  }

  ~Guard() noexcept {
    void* ptr = disarmFlagsNoexcept();
    if (ptr) {
      STATE.pendingSeerFree = ptr;
    }
  }
};
static_assert(std::is_nothrow_destructible_v<Guard>, "sp_conf::Guard must be nothrow destructible");

// Helper for --serve error cleanup (after cudaDeviceSynchronize) and job-start reset.
template <class FreeFn>
inline void drainPending(FreeFn&& freeFn) {
  STATE.hopperArmed = false;
  STATE.ampereArmed = false;
  if (STATE.pendingSeerFree) {
    void* p = STATE.pendingSeerFree;
    STATE.pendingSeerFree = nullptr;
    freeFn(p);
  }
}

}  // namespace sp_conf
