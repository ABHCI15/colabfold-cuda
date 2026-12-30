// mx8gout12host.cuh - host dispatcher and capture-safe per-weight cache for mx8gout12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_GOUT_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
#include <map>
#include <string>

namespace mx8go12 {

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
  bool active = false;
  RelaxedCaptureGuard() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
      prev = mode;
      active = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      cudaStreamCaptureMode restore = prev;
      (void)cudaThreadExchangeStreamCaptureMode(&restore);
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
  const float* wSrc = nullptr;
  int K = 0;
  int N = 0;
};

inline bool supportedK(int K) {
  return K == 256 || K == 320 || K == 384 || K == 448 || K == 512;
}

inline bool isExcludedPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 ||
         pre.compare(0, 14, "ddeConfidence.") == 0 ||
         pre.compare(0, 9,  "affinity.") == 0;
}

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    RelaxedCaptureGuard guard;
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

inline const Packed* packedWeights(const std::string& key, const float* Wsrc, int K, int N, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8)  CK(lfFree(kv.second.w8));
        if (kv.second.sfW) CK(lfFree(kv.second.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == Wsrc && it->second.K == K && it->second.N == N)
    return &it->second;
  // Never allocate/free or launch cold weight packing during CUDA Graph capture.
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.w8)  CK(lfFree(it->second.w8));
    if (it->second.sfW) CK(lfFree(it->second.sfW));
    cache.erase(it);
  }
  const size_t w8Bytes = (size_t)N * (size_t)K;
  const size_t sfBytes = (size_t)(N >> 6) * (size_t)(K >> 6) * 64u * sizeof(uint16_t);
  Packed p{};
  p.wSrc = Wsrc; p.K = K; p.N = N;
  CK(keptMalloc(&p.w8, w8Bytes));
  CK(keptMalloc(&p.sfW, sfBytes));
  if (!encodeWeightMap(&p.tmW, p.w8, K, N)) {
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
  packWeightsF32(Wsrc, p.w8, p.sfW, K, N, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = p);
}

#if LF_GOUT_IF2_SM12
struct RowColInArm {
  bool want = false, done = false;
  const void* pair = nullptr;
  int n = 0, nPad = 0, rChunk = 0, allocPad = 0, biasStride = 0;
  bool biasSwap = false;
  float biasScale = 1.f;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const half* wbT = nullptr;
  half* preBias = nullptr;
  uint8_t* preX8 = nullptr;
  uint16_t* preSfX8 = nullptr;
  uint32_t* preSfX4 = nullptr;
  float* preInvAX = nullptr;
};
inline LF_TLS RowColInArm ROW_COL_IN{};

inline bool allocRowColInBufs(int n, int nPad, int rChunk, int allocPad, int biasStride,
                              bool wantPreX4,
                              uint8_t*& x8, uint16_t*& sf8, half*& bias,
                              uint32_t** sf4Out = nullptr, float** inv4Out = nullptr) {
  struct Pool { uint8_t* x8=nullptr; uint16_t* sf8=nullptr; half* bias=nullptr; uint32_t* sf4=nullptr; float* inv4=nullptr; size_t cX=0, cS=0, cB=0, cS4=0, cA4=0; };
  static LF_TLS std::map<int, Pool> pools;
  static LF_TLS bool hk = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (!hk) {
    FORGET_HOOKS.push_back([] {
      int curDev = 0;
      if (cudaGetDevice(&curDev) != cudaSuccess) { (void)cudaGetLastError(); return; }
      auto it = pools.find(curDev);
      if (it == pools.end()) return;
      auto& pl = it->second;
      if (pl.x8) CK(lfFree(pl.x8)); if (pl.sf8) CK(lfFree(pl.sf8)); if (pl.bias) CK(lfFree(pl.bias));
      if (pl.sf4) CK(lfFree(pl.sf4)); if (pl.inv4) CK(lfFree(pl.inv4));
      pools.erase(it);
    });
    hk = true;
  }
  Pool& pl = pools[dev];
  const size_t prsPad = (size_t)n * (size_t)nPad;
  const size_t nCh = (prsPad + (size_t)rChunk - 1u) / (size_t)rChunk;
  const size_t needX = prsPad * 512u;
  const size_t needS = nCh * 8u * (size_t)allocPad;
  const size_t needB = 8u * (size_t)n * (size_t)biasStride;
  const bool want4 = (sf4Out && inv4Out && wantPreX4);
  if (pl.cX < needX || pl.cS < needS || pl.cB < needB || (want4 && (pl.cS4 < needS || pl.cA4 < prsPad))) {
    if (capturingNow()) return false;
    if (pl.x8) CK(lfFree(pl.x8)); if (pl.sf8) CK(lfFree(pl.sf8)); if (pl.bias) CK(lfFree(pl.bias));
    if (pl.sf4) CK(lfFree(pl.sf4)); if (pl.inv4) CK(lfFree(pl.inv4));
    pl = {};
    CK(keptMalloc(&pl.x8, needX));
    CK(keptMalloc(&pl.sf8, needS * sizeof(uint16_t)));
    CK(keptMalloc(&pl.bias, needB * sizeof(half)));
    pl.cX = needX; pl.cS = needS; pl.cB = needB;
    if (want4) {
      CK(keptMalloc(&pl.sf4, needS * sizeof(uint32_t)));
      CK(keptMalloc(&pl.inv4, prsPad * sizeof(float)));
      pl.cS4 = needS; pl.cA4 = prsPad;
    }
  }
  x8 = pl.x8; sf8 = pl.sf8; bias = pl.bias;
  if (sf4Out) *sf4Out = want4 ? pl.sf4 : nullptr;
  if (inv4Out) *inv4Out = want4 ? pl.inv4 : nullptr;
  return true;
}
#endif

inline bool runContig(const std::string& pre, const P16* g16,
                      P16* pairDst, size_t prs, int Wd, int C
#if LF_GOUT_IF2_SM12
                      , const uint8_t* sfG8 = nullptr
#endif
                      ) {
  if (!PAIR16 || !MXFP8_GOUT_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_GOUT_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isExcludedPrefix(pre)) return false;
  if (C < LF_MXFP8_GOUT_MIN_C || C <= 0 || (C % 64) != 0 || !supportedK(Wd)) return false;
  if (!g16 || !pairDst || prs < 16384 || prs > (size_t)UINT32_MAX) return false;
  const std::string wkey = pre + ".outputProjection";
  if (lenW(wkey) != (size_t)Wd * (size_t)C) return false;
  if ((((uintptr_t)g16 | (uintptr_t)pairDst) & 15u) != 0) return false;
  if (!fitsSmem(smemBytes(Wd))) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const float* WoutF32 = W(wkey);
  if (!WoutF32) return false;
  const Packed* p = packedWeights(pre + ".mx8go12", WoutF32, Wd, C, ovf);
  if (!p) return false;

#if LF_GOUT_IF2_SM12
  bool ok = false;
  if (ROW_COL_IN.want && !ROW_COL_IN.done && Wd == 512 && C == 512 &&
      prs == (size_t)ROW_COL_IN.n * (size_t)ROW_COL_IN.n &&
      (const void*)pairDst == ROW_COL_IN.pair && !isExcludedPrefix(pre)) {
    ok = launchContigRowColIn(&p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                              g16, pairDst, ROW_COL_IN.n, ROW_COL_IN.nPad, ROW_COL_IN.rChunk, ROW_COL_IN.allocPad,
                              ovf, ROW_COL_IN.lnScale, ROW_COL_IN.lnOffset,
                              ROW_COL_IN.wbT, ROW_COL_IN.preBias, ROW_COL_IN.biasStride,
                              ROW_COL_IN.biasSwap, ROW_COL_IN.biasScale,
                              ROW_COL_IN.preX8, ROW_COL_IN.preSfX8, STREAM,
                              ROW_COL_IN.preSfX4, ROW_COL_IN.preInvAX, sfG8);
    if (ok) ROW_COL_IN.done = true;
  } else {
    ok = launchContig(Wd, &p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                      g16, pairDst, prs, C, ovf, STREAM, sfG8);
  }
#else
  const bool ok = launchContig(Wd, &p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                               g16, pairDst, prs, C, ovf, STREAM);
#endif
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

}  // namespace mx8go12
#endif
