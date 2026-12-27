// triwide_ada_host.cuh - Host dispatch, capture-safe weight caches, and Conf16Scope for triwide_ada_tu.cu.
// Included inside fused256.cuh ONLY when LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU).
#pragma once
#include "triwide_ada.h"
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <map>
#include <string>
#include <utility>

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

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const PackedIn* packedInWeights(const std::string& key,
                                       const half* Wp, const half* Wgate, const half* Wgl,
                                       int C, unsigned* ovf) {
  static LF_TLS std::map<std::string, PackedIn> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      CaptureRelaxed scope;
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFree(v.w8));
        if (v.colInv) CK(cudaFree(v.colInv));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wp == Wp && it->second.wgate == Wgate &&
      it->second.wgl == Wgl && it->second.C == C)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.w8) CK(cudaFree(it->second.w8));
    if (it->second.colInv) CK(cudaFree(it->second.colInv));
    cache.erase(it);
  }
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  PackedIn p{};
  p.wp = Wp; p.wgate = Wgate; p.wgl = Wgl; p.C = C;
  CK(keptMalloc(&p.w8, (size_t)ntot * 128u * (size_t)C));
  CK(keptMalloc(&p.colInv, (size_t)ntot * 128u * sizeof(float)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packTriIn(Wp, Wgate, Wgl, p.w8, p.colInv, C, ovf, STREAM);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packTriIn(Wp, Wgate, Wgl, p.w8, p.colInv, C, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline const PackedOut* packedOutWeights(const half* Wout, int C, unsigned* ovf) {
  static LF_TLS std::map<std::pair<const half*, int>, PackedOut> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      CaptureRelaxed scope;
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFree(v.w8));
        if (v.colInv) CK(cudaFree(v.colInv));
      }
      cache.clear();
    });
    hooked = true;
  }
  const std::pair<const half*, int> key{Wout, C};
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;

  PackedOut p{};
  CK(keptMalloc(&p.w8, (size_t)C * (size_t)C));
  CK(keptMalloc(&p.colInv, (size_t)C * sizeof(float)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packTriOut(Wout, p.w8, p.colInv, C, ovf, STREAM);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packTriOut(Wout, p.w8, p.colInv, C, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline bool runIn(const std::string& pre, const float* pair, const float* mask,
                  const float* lnScale, const float* lnOffset,
                  const half* Wp, const half* Wgate, const half* Wgl,
                  __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
                  int n, int np, size_t cs, int C, int K, bool tr) {
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (C != 256 && C != 320 && C != 384 && C != 448 && C != 512) return false;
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

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const PackedIn* p = packedInWeights(pre + ".triwa", Wp, Wgate, Wgl, C, ovf);
  if (!p) return false;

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
                     a8, b8, reinterpret_cast<__nv_fp8_e4m3*>(t2), n, np, cs, liveAb, ovf, STREAM);
}

template <int C, class T2>
inline bool runOut(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                   const half* Wout, const T2* t2, float* pair,
                   int L, int Lp, RectMap rm, int K) {
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide C");
  static_assert(std::is_same_v<T2, half> || std::is_same_v<T2, __nv_fp8_e4m3>, "half or e4m3 gate");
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

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const PackedOut* p = packedOutWeights(Wout, C, ovf);
  if (!p) return false;

  const RectDesc rd{rm.i0, rm.J, rm.j0, rm.size, rm.stride};
  fl90::PV_HACC_USED = true;
  return launchTriOut(std::is_same_v<T2, __nv_fp8_e4m3>, C,
                      p->w8, p->colInv, prod, cnScale, cnOffset, t2, pair, L, Lp, rd, K, ovf, STREAM);
}

}  // namespace triwa
#endif
