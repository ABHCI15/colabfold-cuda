// triin16_reg80_host.cuh - Load-time weight preparation and host dispatch for triin16_reg80_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU).
//
// PLUMB-5 hygiene invariants:
//   - Rule #2 (free-VRAM-independent): dispatch decided purely by (model/C/shape, cc); never
//     queries free memory to silently alter kernel selection between cold and --serve jobs.
//   - Rule #3 (--serve safe): allocation failure calls scratchReportOOM() + lfFailJob() (never lfExit/abort).
//   - Rule #4 (capture & peak-VRAM safe): single contiguous heldPool() slab via wide_ada_slab
//     (tracked in MODEL_SLAB_HELD_BYTES, evicted BEFORE replacement, RAII HeldSlabGuard,
//     cleared in FORGET_HOOKS); zero allocations during CUDA graph capture.
//   - Rule #5 (loaded-code portability): probes ready(C, ccOf()) checking ptxVersion/binaryVersion/numRegs.
#pragma once
#include "triin16_reg80.h"
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace triin16_reg80 {

inline int hostWidthIdx(int C) {
  return (C == 384) ? 0 : (C == 448) ? 1 : (C == 512) ? 2 : -1;
}

struct State {
  wide_ada_slab::HeldSlab slab{};
  size_t slabBytes = 0;
  size_t indexSize = 0;
  bool prepared = false;
  bool hooked = false;
  bool hasWidth[3] = {false, false, false};
  bool anySkippedWidth[3] = {false, false, false};
  std::map<std::tuple<const half*, const half*, const half*, int>, const half*> entries;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache(bool trimAfter = false) {
  State& s = state();
  s.prepared = false;
  s.slabBytes = 0;
  s.indexSize = 0;
  for (int i = 0; i < 3; ++i) { s.hasWidth[i] = false; s.anySkippedWidth[i] = false; }
  s.entries.clear();
  if (s.slab.ptr || trimAfter) wide_ada_slab::freeHeldSlabOne(s.slab, trimAfter);
}

inline bool eligibleCard() {
  const int cc = ccOf();
  return cc >= 80 && cc < 89 && bf16Kernels() && !int8Asked() && !proc().f32;
}

inline bool eligibleWidth(int C) {
#if defined(LF_WIDEGEMM80) && !LF_WIDEGEMM80
  if (C == 448) return false;  // No lnPlaneRectK baseline with this switch.
#endif
  if (!supportedC(C) || !fitsSmem(smemBytes(C)) || !smHolds(2, smemBytes(C))) return false;
  bool available = false;
  CK(ready(C, ccOf(), STREAM, available));
  return available;
}

inline const half* lookupPacked(const std::string& pre, int C) {
  const State& s = state();
  if (!s.prepared || !s.slab.ptr) return nullptr;
  auto itP = WH.find(pre + ".projection");
  auto itG = WH.find(pre + ".gate");
  auto itL = WH.find(pre + ".gatingLinear");
  if (itP == WH.end() || itG == WH.end() || itL == WH.end() ||
      !itP->second || !itG->second || !itL->second)
    return nullptr;
  auto cit = s.entries.find(std::make_tuple(itP->second, itG->second, itL->second, C));
  return (cit != s.entries.end()) ? cit->second : nullptr;
}

inline bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  if (!a || !b || aBytes == 0 || bBytes == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  const uintptr_t a1 = (a0 <= UINTPTR_MAX - aBytes) ? (a0 + aBytes) : UINTPTR_MAX;
  const uintptr_t b1 = (b0 <= UINTPTR_MAX - bBytes) ? (b0 + bBytes) : UINTPTR_MAX;
  return a0 < b1 && b0 < a1;
}

// Pre-packs all eligible wide C in {384, 448, 512} triangle blocks into one contiguous heldPool() slab
// outside CUDA graph capture. Called at load time in af3.cu, after FORGET_HOOKS, and per input.
inline void prepareModel(bool forceRescan = false) {
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  const size_t curIndexSize = M.index.size();
  if (s.prepared && !forceRescan && s.indexSize == curIndexSize) return;
  if (capturingNow()) return;
  if (!eligibleCard()) return;

  struct BlockSpec {
    const half* Wp = nullptr;
    const half* Wg = nullptr;
    const half* Wgl = nullptr;
    int C = 0;
    const half** slot = nullptr;
  };
  std::vector<BlockSpec> specs;
  decltype(s.entries) nextEntries;
  bool nextHas[3] = {false, false, false};
  bool nextSkipped[3] = {false, false, false};
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kProj = ".projection";

  for (const auto& kv : M.index) {
    const std::string& projName = kv.first;
    if (projName.size() <= kProj.size() ||
        projName.compare(projName.size() - kProj.size(), kProj.size(), kProj) != 0)
      continue;
    const std::string pre = projName.substr(0, projName.size() - kProj.size());
    if (msaFree && pre.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    if (isDeadTriangle(pre)) continue;
    const std::string gateName = pre + ".gate";
    const std::string glName   = pre + ".gatingLinear";
    if (!hasW(gateName) || !hasW(glName)) continue;
    const size_t glLen = lenW(glName);
    int C = 0;
    for (int cand : {384, 448, 512}) {
      if (glLen == (size_t)cand * (size_t)cand) { C = cand; break; }
    }
    if (!C) continue;
    const int wi = hostWidthIdx(C);
    const auto itGate = M.index.find(gateName);
    const auto itGl   = M.index.find(glName);
    const bool onDevice = weightOnDevice(projName, kv.second) &&
                          (itGate == M.index.end() || weightOnDevice(gateName, itGate->second)) &&
                          (itGl   == M.index.end() || weightOnDevice(glName, itGl->second));
    if (!onDevice || !eligibleWidth(C) || hasW(pre + ".projectionBias") ||
        lenW(projName) != (size_t)2 * (size_t)C * (size_t)C ||
        lenW(gateName) != (size_t)2 * (size_t)C * (size_t)C) {
      if (wi >= 0) nextSkipped[wi] = true;
      continue;
    }
    const half* Wp  = Wh(projName);
    const half* Wg  = Wh(gateName);
    const half* Wgl = Wh(glName);
    if (!Wp || !Wg || !Wgl)
      lfFailJob("triin16_reg80: failed to resolve half weights for " + pre);
    auto key = std::make_tuple(Wp, Wg, Wgl, C);
    auto [it, inserted] = nextEntries.emplace(key, nullptr);
    if (inserted) specs.push_back({Wp, Wg, Wgl, C, &it->second});
    if (wi >= 0) nextHas[wi] = true;
  }

  if (specs.empty()) {
    clearCache();
    for (int i = 0; i < 3; ++i) s.anySkippedWidth[i] = nextSkipped[i];
    s.indexSize = curIndexSize;
    s.prepared = true;
    return;
  }

  size_t totalBytes = 0;
  for (const auto& sp : specs) totalBytes += wide_ada_slab::alignUp256(packedBytes(sp.C));

  bool reuse = (s.slab.ptr != nullptr && s.slabBytes == totalBytes && s.entries.size() == specs.size());
  if (reuse) {
    for (const auto& sp : specs) {
      if (!s.entries.count(std::make_tuple(sp.Wp, sp.Wg, sp.Wgl, sp.C))) { reuse = false; break; }
    }
  }
  if (reuse) {
    for (int i = 0; i < 3; ++i) { s.hasWidth[i] = nextHas[i]; s.anySkippedWidth[i] = nextSkipped[i]; }
    s.indexSize = curIndexSize;
    s.prepared = true;
    return;
  }

  // Evict prior slab BEFORE allocating replacement (PLUMB Rule #4: zero old+new slab overlap).
  // Publish only after every pack launch succeeds; HeldSlabGuard frees on any throw.
  clearCache();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    scratchReportOOM("triin16_reg80.W", totalBytes);
    lfFailJob("triin16_reg80: out of device memory");
  }

  size_t off = 0;
  for (const auto& sp : specs) {
    half* dst = reinterpret_cast<half*>(guard.slab.ptr + off);
    off += wide_ada_slab::alignUp256(packedBytes(sp.C));
    pack(sp.C, sp.Wp, sp.Wg, sp.Wgl, dst, STREAM);
    CK(cudaGetLastError());
    *sp.slot = dst;
  }
  pdlMarkPack();
  s.entries.swap(nextEntries);
  s.slab = guard.release();
  s.slabBytes = totalBytes;
  s.indexSize = curIndexSize;
  for (int i = 0; i < 3; ++i) { s.hasWidth[i] = nextHas[i]; s.anySkippedWidth[i] = nextSkipped[i]; }
  s.prepared = true;
}

// Pure zero-allocation predicate for triangleWhole(): true iff run<C>() will handle this triangle
// without allocating tri.lnplane (eliminating the ~0.6..0.9 GB standalone LayerNorm plane).
inline bool willRun(const std::string& pre, int C, int n, int np) {
  if (!PAIR16 || !eligibleCard() || !eligibleWidth(C)) return false;
  if (n <= 0 || np <= 0 || n > np || (np & 7) != 0) return false;
  const size_t pp = (size_t)np * (size_t)np;
  if (pp == 0 || pp > (size_t)UINT32_MAX) return false;
  const State& s = state();
  if (!s.prepared || !s.slab.ptr) return false;
  if (!pre.empty()) return lookupPacked(pre, C) != nullptr;
  const int wi = hostWidthIdx(C);
  return wi >= 0 && s.hasWidth[wi] && !s.anySkippedWidth[wi];
}

template <int C>
inline bool run(const float* pair, const float* mask, const float* sc, const float* of,
                const std::string& pre, __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                int n, int np, size_t cs, int products) {
  static_assert(supportedC(C), "C in {384, 448, 512}");
  if (!PAIR16 || !eligibleCard() || !eligibleWidth(C)) return false;
  const size_t pp = (size_t)np * (size_t)np;
  if (!pair || !sc || !of || !a || !b || !t2) return false;
  if (n <= 0 || np <= 0 || n > np || (np & 7) != 0 || cs != pp || pp == 0 || pp > (size_t)UINT32_MAX) return false;
  if (products <= 0 || products > C) return false;
  if ((((uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0)
    return false;

  const half* pw = lookupPacked(pre, C);
  if (!pw && !capturingNow()) {
    prepareModel(/*forceRescan=*/true);
    pw = lookupPacked(pre, C);
  }
  if (!pw) return false;

  // srcOf addresses the unpadded input. Only a, b and t2 have the np pitch.
  const size_t inputRows = (size_t)n * n;
  const size_t pairBytes = inputRows * C * sizeof(half);
  const size_t maskBytes = mask ? inputRows * sizeof(float) : 0;
  const size_t normBytes = (size_t)C * sizeof(float);
  const size_t abBytes   = (size_t)products * cs * sizeof(__nv_bfloat16);
  const size_t t2Bytes   = pp * (size_t)C * sizeof(half);
  const size_t pwBytes   = packedBytes(C);
  const void* outs[3]    = {a, b, t2};
  const size_t outSz[3]  = {abBytes, abBytes, t2Bytes};
  const void* ins[5]     = {pair, mask, sc, of, pw};
  const size_t inSz[5]   = {pairBytes, maskBytes, normBytes, normBytes, pwBytes};
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j)
      if (rangesOverlap(outs[i], outSz[i], outs[j], outSz[j])) return false;
    for (int j = 0; j < 5; ++j)
      if (rangesOverlap(outs[i], outSz[i], ins[j], inSz[j])) return false;
  }

  launch(C, pair, mask, sc, of, pw, a, b, t2, n, np, cs, products, STREAM);
  CK(cudaGetLastError());
  return true;
}

}  // namespace triin16_reg80
#endif
