// trans_wide_ada_host.cuh - Load-time weight preparation & host dispatcher for trans_wide_ada_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU).
//
// Load-time-only invariant (lone == --serve == capture == replay == eager):
//   - prepareModel() probes ready(), resolves fl90::pvOvfDev(), and pre-packs ALL eligible wide non-confidence
//     pairTransition (W1 + W2) weights ONCE at model load (outside capture), and repeats automatically before
//     a fold if FORGET_HOOKS clears the cache.
//   - run() NEVER calls capturingNow(), roomFor(), keptMalloc(), or lazy weight packers.
#pragma once
#include "trans_wide_ada.h"
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include <map>
#include <set>
#include <string>
#include <vector>

namespace trans_wide_ada {

struct Packed {
  uint8_t* w1_8 = nullptr;
  float*   w1Inv = nullptr;
  uint8_t* w2_8 = nullptr;
  float*   w2Inv = nullptr;
  const half* w1 = nullptr;
  const half* w2 = nullptr;
  int C = 0, I = 0;
};

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool prepared = false;  // true iff all eligible wide pairTransition weights are pre-packed
  unsigned* ovf = nullptr;
  bool hooked = false;
  std::map<std::string, Packed> cache;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache() {
  State& s = state();
  CaptureRelaxed scope;
  for (auto& kv : s.cache) {
    if (kv.second.w1_8)  CK(lfFree(kv.second.w1_8));
    if (kv.second.w1Inv) CK(lfFree(kv.second.w1Inv));
    if (kv.second.w2_8)  CK(lfFree(kv.second.w2_8));
    if (kv.second.w2Inv) CK(lfFree(kv.second.w2Inv));
  }
  s.cache.clear();
  s.prepared = false;
}

// Probe readiness & pre-pack ALL eligible wide non-confidence pairTransition (W1 + W2) weights once at load
// (and again after any FORGET_HOOKS clear). Must be called outside CUDA graph capture.
inline void prepareModel() {
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared) return;
  if (capturingNow()) return;
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return;
  if (s.readySt < 0) {
    s.readySt = ready() ? 1 : 0;
    if (s.readySt && !s.ovf) {
      s.ovf = fl90::pvOvfDev();
      if (!s.ovf) s.readySt = 0;
    }
  }
  if (s.readySt != 1 || !s.ovf) return;

  struct Target {
    std::string pre;
    int C, I;
  };
  std::vector<Target> targets;
  const std::string t1Suffix = ".pairTransition.transition1";
  const size_t cutSuffix = sizeof(".transition1") - 1;
  for (const auto& [name, e] : M.index) {
    if (e.kind != 't' || e.devOffset == Model::DROPPED) continue;
    if (name.size() <= t1Suffix.size() ||
        name.compare(name.size() - t1Suffix.size(), t1Suffix.size(), t1Suffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - cutSuffix);
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) continue;
    if (!hasW(pre + ".transition2") || !hasW(pre + ".inputLayerNormScale")) continue;
    const int C = (int)lenW(pre + ".inputLayerNormScale");
    if (!supportedC(C) || !fitsSmem(smemFor(C))) continue;
    const size_t w1Len = lenW(pre + ".transition1");
    if (w1Len == 0 || (w1Len % (2 * (size_t)C)) != 0) continue;
    const int I = (int)(w1Len / (2 * (size_t)C));
    if (I <= 0 || (I & 31) != 0 || lenW(pre + ".transition2") != (size_t)I * (size_t)C) continue;
    targets.push_back({pre, C, I});
  }

  // Upfront memory preflight: total packed E4M3 + scale bytes PLUS any cold file-backed (segment, halfGroup)
  // mirror (matching segmentHalf() in common.cuh: all kind-'t' entries with 8-half padding + convertTable temp,
  // plus segment device upload if cold) or cold non-file FP16 weights, before calling Wh() or keptMalloc().
  size_t needBytes = 0;
  size_t maxMirrorTempBytes = 0;
  std::set<std::pair<int, std::string>> seenColdGroups;
  std::set<int> seenColdSegs;
  std::set<std::string> seenColdFp16;
  auto addColdFp16 = [&](const std::string& wname) {
    if (WH.count(wname)) return;
    auto mit = M.index.find(wname);
    if (mit != M.index.end()) {
      const int seg = mit->second.seg;
      const auto& segObj = M.segs[seg];
      const bool fileBacked = !WF.count(wname) || (segObj.device && WF[wname] == segObj.device + mit->second.devOffset);
      if (fileBacked) {
        const std::string grp = halfGroup(wname);
        auto hmit = segObj.halfMirrors.find(grp);
        if (hmit != segObj.halfMirrors.end() && hmit->second != nullptr) return;
        if (seenColdGroups.insert({seg, grp}).second) {
          if (!segObj.device && seenColdSegs.insert(seg).second)
            needBytes += segObj.deviceBytes;
          constexpr size_t CONV_CHUNK = 65536;
          size_t totalElems = 0, chunks = 0;
          for (const auto& [name, e] : M.index) {
            if (e.seg != seg || e.kind != 't' || halfGroup(name) != grp) continue;
            totalElems += (e.length + 7) / 8 * 8;
            chunks += (e.length + CONV_CHUNK - 1) / CONV_CHUNK;
          }
          needBytes += std::max<size_t>(totalElems, 1) * sizeof(half);
          maxMirrorTempBytes = std::max(maxMirrorTempBytes, chunks * 3u * sizeof(size_t));
        }
        return;
      }
    }
    if (!WH_AT.count(wname) && seenColdFp16.insert(wname).second)
      needBytes += lenW(wname) * sizeof(half);
  };
  for (const Target& t : targets) {
    if (s.cache.find(t.pre + ".twa32") == s.cache.end()) {
      needBytes += w1Bytes(t.C, t.I) + w1InvCount(t.I) * sizeof(float)
                 + w2Bytes(t.C, t.I) + w2InvCount(t.C, t.I) * sizeof(float);
      addColdFp16(t.pre + ".transition1");
      addColdFp16(t.pre + ".transition2");
    }
  }
  const size_t totalCheckBytes = needBytes + maxMirrorTempBytes;
  if (totalCheckBytes > 0 && !roomFor(totalCheckBytes)) return;

  bool packedAny = false;
  for (const Target& t : targets) {
    const half* W1 = Wh(t.pre + ".transition1");
    const half* W2 = Wh(t.pre + ".transition2");
    if (!W1 || !W2) { clearCache(); return; }
    const std::string key = t.pre + ".twa32";
    auto it = s.cache.find(key);
    if (it != s.cache.end() && it->second.w1 == W1 && it->second.w2 == W2 &&
        it->second.C == t.C && it->second.I == t.I)
      continue;
    if (it != s.cache.end()) {
      if (it->second.w1_8)  CK(lfFree(it->second.w1_8));
      if (it->second.w1Inv) CK(lfFree(it->second.w1Inv));
      if (it->second.w2_8)  CK(lfFree(it->second.w2_8));
      if (it->second.w2Inv) CK(lfFree(it->second.w2Inv));
      s.cache.erase(it);
    }
    Packed e{};
    e.w1 = W1; e.w2 = W2; e.C = t.C; e.I = t.I;
    if (keptMalloc(&e.w1_8, w1Bytes(t.C, t.I)) != cudaSuccess) {
      cudaGetLastError(); clearCache(); return;
    }
    if (keptMalloc(&e.w1Inv, w1InvCount(t.I) * sizeof(float)) != cudaSuccess) {
      cudaGetLastError(); CK(lfFree(e.w1_8)); clearCache(); return;
    }
    if (keptMalloc(&e.w2_8, w2Bytes(t.C, t.I)) != cudaSuccess) {
      cudaGetLastError(); CK(lfFree(e.w1_8)); CK(lfFree(e.w1Inv)); clearCache(); return;
    }
    if (keptMalloc(&e.w2Inv, w2InvCount(t.C, t.I) * sizeof(float)) != cudaSuccess) {
      cudaGetLastError(); CK(lfFree(e.w1_8)); CK(lfFree(e.w1Inv)); CK(lfFree(e.w2_8)); clearCache(); return;
    }
    // Pass nullptr for ovf at load time: nonfinite weights still poison w1Inv/w2Inv=NaN & w1_8/w2_8=0x7F
    // so any fold actually reading that block trips ovf, without poisoning unrelated jobs at load.
    packWeights(W1, W2, e.w1_8, e.w1Inv, e.w2_8, e.w2Inv, t.C, t.I, nullptr, STREAM);
    s.cache[key] = e;
    packedAny = true;
  }
  if (packedAny) pdlMarkPack();
  s.prepared = true;
}

// Pure host eligibility check (unit-testable without GPU allocations).
inline bool eligible(bool pair16, int cc, bool fp8Ok, bool approx,
                     bool pvOff, bool pvHold, const std::string& pre,
                     int C, int I, size_t rows, size_t minRows,
                     const void* x, const void* dst, bool smemOk) {
  if (!pair16 || cc != 89 || !fp8Ok || !approx) return false;
  if (pvOff || pvHold) return false;
  // Keep confidence heads exact 16-bit.
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (!supportedC(C) || I <= 0 || (I & 31) != 0) return false;
  if (rows < minRows || !x || !dst) return false;
  if ((((uintptr_t)x | (uintptr_t)dst) & 15u) != 0) return false;
  return smemOk;
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  // Pure deterministic load/job constants: NEVER consults capturingNow() or roomFor(), NEVER lazily packs weights.
  const size_t minRows = (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS;
  if (!eligible(PAIR16, ccOf(), fp8Tensor(), lfmath::allowApprox(),
                fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, pre, C, I, rows, minRows, x, dst,
                fitsSmem(smemFor(C))))
    return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C)
    return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;

  const half* W1 = Wh(pre + ".transition1");
  const half* W2 = Wh(pre + ".transition2");
  auto it = s.cache.find(pre + ".twa32");
  if (it == s.cache.end() || it->second.w1 != W1 || it->second.w2 != W2 ||
      it->second.C != C || it->second.I != I)
    return false;
  const Packed* p = &it->second;

  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  fl90::PV_HACC_USED = true;
  return launch(x, dst, sc, of, p->w1_8, p->w1Inv, p->w2_8, p->w2Inv, rows, C, I, s.ovf, STREAM);
}

}  // namespace trans_wide_ada
#endif
