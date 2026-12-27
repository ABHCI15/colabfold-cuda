// triwide_ada_host.cuh - Load-time weight preparation, host dispatch, and Conf16Scope for triwide_ada_tu.cu.
// Included inside fused256.cuh ONLY when LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU).
//
// Load-time-only invariant (lone == --serve == capture == replay == eager):
//   - prepareModel() probes ready(), resolves fl90::pvOvfDev(), and pre-packs ALL eligible wide non-confidence
//     triangle input & output weights ONCE at model load (outside capture), and repeats automatically before
//     a fold if FORGET_HOOKS clears the cache.
//   - runIn() and runOut() NEVER call capturingNow(), roomFor(), keptMalloc(), or lazy weight packers.
#pragma once
#include "triwide_ada.h"
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace triwa {

inline LF_TLS bool IN_CONF_HEAD = false;

struct Conf16Scope {
  bool prev;
  Conf16Scope() : prev(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = prev; }
  Conf16Scope(const Conf16Scope&) = delete;
  Conf16Scope& operator=(const Conf16Scope&) = delete;
};

struct PackedIn {
  uint8_t* w8 = nullptr;
  float* colInv = nullptr;
  const half *wp = nullptr, *wgate = nullptr, *wgl = nullptr;
  int C = 0;
};

struct PackedOut {
  uint8_t* w8 = nullptr;
  float* colInv = nullptr;
};

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool prepared = false;  // true iff all eligible model triangle weights are pre-packed
  unsigned* ovf = nullptr;
  bool hooked = false;
  std::map<std::string, PackedIn> inCache;
  std::map<std::pair<const half*, int>, PackedOut> outCache;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache() {
  State& s = state();
  CaptureRelaxed scope;
  for (auto& [k, v] : s.inCache) {
    if (v.w8) CK(lfFree(v.w8));
    if (v.colInv) CK(lfFree(v.colInv));
  }
  s.inCache.clear();
  for (auto& [k, v] : s.outCache) {
    if (v.w8) CK(lfFree(v.w8));
    if (v.colInv) CK(lfFree(v.colInv));
  }
  s.outCache.clear();
  s.prepared = false;
}

inline bool isWideC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

// Probe readiness & pre-pack ALL eligible wide non-confidence triangle input & output weights once at load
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
    int C;
  };
  std::vector<Target> targets;
  const std::string projSuffix = ".projection";
  for (const auto& [name, e] : M.index) {
    if (e.kind != 't' || e.devOffset == Model::DROPPED) continue;
    if (name.size() <= projSuffix.size() ||
        name.compare(name.size() - projSuffix.size(), projSuffix.size(), projSuffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - projSuffix.size());
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) continue;
    if (!hasW(pre + ".gate") || !hasW(pre + ".gatingLinear") || !hasW(pre + ".outputProjection")) continue;
    const size_t glLen = lenW(pre + ".gatingLinear");
    int C = 0;
    for (int cand : {256, 320, 384, 448, 512}) {
      if (glLen == (size_t)cand * (size_t)cand) { C = cand; break; }
    }
    if (!C) continue;
    if (lenW(pre + ".projection") != (size_t)2 * C * C ||
        lenW(pre + ".gate") != (size_t)2 * C * C ||
        lenW(pre + ".outputProjection") != (size_t)C * C)
      continue;
    targets.push_back({pre, C});
  }

  const bool smemInOk = fitsSmem(TRIIN_SMEM);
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
    const int C = t.C;
    if (smemInOk && s.inCache.find(t.pre + ".triwa") == s.inCache.end()) {
      const int ntot = (C >> 5) + ((C + 127) >> 7);
      needBytes += (size_t)ntot * 128u * (size_t)C + (size_t)ntot * 128u * sizeof(float);
      addColdFp16(t.pre + ".projection");
      addColdFp16(t.pre + ".gate");
      addColdFp16(t.pre + ".gatingLinear");
    }
    if (fitsSmem(triOutSmem(C))) {
      needBytes += (size_t)C * (size_t)C + (size_t)C * sizeof(float);
      addColdFp16(t.pre + ".outputProjection");
    }
  }
  const size_t totalCheckBytes = needBytes + maxMirrorTempBytes;
  if (totalCheckBytes > 0 && !roomFor(totalCheckBytes)) return;

  bool packedAny = false;
  for (const Target& t : targets) {
    const int C = t.C;
    if (smemInOk) {
      const half* Wp = Wh(t.pre + ".projection");
      const half* Wgate = Wh(t.pre + ".gate");
      const half* Wgl = Wh(t.pre + ".gatingLinear");
      if (!Wp || !Wgate || !Wgl) { clearCache(); return; }
      const std::string key = t.pre + ".triwa";
      auto it = s.inCache.find(key);
      if (it == s.inCache.end() || it->second.wp != Wp || it->second.wgate != Wgate ||
          it->second.wgl != Wgl || it->second.C != C) {
        if (it != s.inCache.end()) {
          if (it->second.w8) CK(lfFree(it->second.w8));
          if (it->second.colInv) CK(lfFree(it->second.colInv));
          s.inCache.erase(it);
        }
        const int ntot = (C >> 5) + ((C + 127) >> 7);
        PackedIn p{};
        p.wp = Wp; p.wgate = Wgate; p.wgl = Wgl; p.C = C;
        if (keptMalloc(&p.w8, (size_t)ntot * 128u * (size_t)C) != cudaSuccess) {
          cudaGetLastError(); clearCache(); return;
        }
        if (keptMalloc(&p.colInv, (size_t)ntot * 128u * sizeof(float)) != cudaSuccess) {
          cudaGetLastError(); CK(lfFree(p.w8)); clearCache(); return;
        }
        // Pass nullptr for ovf at load time: nonfinite weights still poison colInv=NaN & w8=0x7F
        // so any fold actually reading that block trips ovf, without poisoning unrelated jobs at load.
        packTriIn(Wp, Wgate, Wgl, p.w8, p.colInv, C, nullptr, STREAM);
        s.inCache[key] = p;
        packedAny = true;
      }
    }
    if (fitsSmem(triOutSmem(C))) {
      const half* Wout = Wh(t.pre + ".outputProjection");
      if (!Wout) { clearCache(); return; }
      const std::pair<const half*, int> outKey{Wout, C};
      if (s.outCache.find(outKey) == s.outCache.end()) {
        PackedOut p{};
        if (keptMalloc(&p.w8, (size_t)C * (size_t)C) != cudaSuccess) {
          cudaGetLastError(); clearCache(); return;
        }
        if (keptMalloc(&p.colInv, (size_t)C * sizeof(float)) != cudaSuccess) {
          cudaGetLastError(); CK(lfFree(p.w8)); clearCache(); return;
        }
        packTriOut(Wout, p.w8, p.colInv, C, nullptr, STREAM);
        s.outCache[outKey] = p;
        packedAny = true;
      }
    }
  }
  if (packedAny) pdlMarkPack();
  s.prepared = true;
}

inline bool runIn(const std::string& pre, const float* pair, const float* mask,
                  const float* lnScale, const float* lnOffset,
                  const half* Wp, const half* Wgate, const half* Wgl,
                  __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
                  int n, int np, size_t cs, int C, int K, bool tr) {
  // Pure deterministic load/job constants: NEVER consults capturingNow() or roomFor(), NEVER lazily packs weights.
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (!isWideC(C)) return false;
  if (!pair || !lnScale || !lnOffset || !Wp || !Wgate || !Wgl || !a8 || !b8 || !t2) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 15) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (K <= 0 || K > C) return false;
  if (!fitsSmem(TRIIN_SMEM)) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15) != 0)
    return false;
  if (lenW(pre + ".projection") != (size_t)2 * C * C ||
      lenW(pre + ".gate") != (size_t)2 * C * C ||
      lenW(pre + ".gatingLinear") != (size_t)C * C)
    return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;
  auto it = s.inCache.find(pre + ".triwa");
  if (it == s.inCache.end() || it->second.wp != Wp || it->second.wgate != Wgate ||
      it->second.wgl != Wgl || it->second.C != C)
    return false;
  const PackedIn* p = &it->second;

  const int rChunk = std::max(128, (int)((CHUNK_X8_BYTES / (size_t)C) / 128 * 128));
  const int allocRows = (int)std::min<size_t>((size_t)rChunk, cs);
  const int allocPad = (allocRows + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("tri.adax", (size_t)allocPad * (size_t)C);
  float* rowInv = scratch<float>("tri.adari", (size_t)allocPad);
  if ((((uintptr_t)x8) & 15) != 0) return false;

  const int liveAb = (K + 31) / 32;
  fl90::PV_HACC_USED = true;
  return launchTriIn(PAIR16, tr, C, pair, mask, lnScale, lnOffset,
                     p->w8, p->colInv, x8, rowInv, rChunk,
                     a8, b8, reinterpret_cast<__nv_fp8_e4m3*>(t2), n, np, cs, liveAb, s.ovf, STREAM);
}

template <int C, class T2>
inline bool runOut(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                   const half* Wout, const T2* t2, float* pair,
                   int L, int Lp, RectMap rm, int K) {
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide C");
  static_assert(std::is_same_v<T2, half> || std::is_same_v<T2, __nv_fp8_e4m3>, "half or e4m3 gate");
  // Pure deterministic load/job constants: NEVER consults capturingNow() or roomFor(), NEVER lazily packs weights.
  if (!PAIR16 || ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!prod || !cnScale || !cnOffset || !Wout || !t2 || !pair) return false;
  if (L <= 0 || Lp <= 0 || K <= 0 || K > C || (K & 63) != 0) return false;
  if (rm.T || rm.J < 0 || rm.i0 < 0 || rm.j0 < 0) return false;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  if (plane == 0 || plane > 0xFFFFFFFFull || (plane & 7u) != 0 || (stride & 7u) != 0) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair) & 15u) != 0) return false;
  if ((((uintptr_t)cnScale | (uintptr_t)cnOffset) & 7u) != 0) return false;
  if (!fitsSmem(triOutSmem(C))) return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;
  auto it = s.outCache.find({Wout, C});
  if (it == s.outCache.end()) return false;
  const PackedOut* p = &it->second;

  const RectDesc rd{rm.i0, rm.J, rm.j0, rm.size, rm.stride};
  fl90::PV_HACC_USED = true;
  return launchTriOut(std::is_same_v<T2, __nv_fp8_e4m3>, C,
                      p->w8, p->colInv, prod, cnScale, cnOffset, t2, pair, L, Lp, rd, K, s.ovf, STREAM);
}

}  // namespace triwa
#endif
