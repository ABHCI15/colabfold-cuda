// pairh16_sm86_host.cuh - Host weight caches & capture-safe dispatchers for pairh16_sm86_tu.cu.
// Included inside pairfuse80.cuh only when LF_PAIRH16_SM86 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "pairh16_sm86.h"
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)

namespace pairh16_sm86_host {

struct TriInPack {
  half* wtSc = nullptr;
  float* colUnsc = nullptr;
  const half *wp = nullptr, *wgate = nullptr, *wg = nullptr;
  const float *lnS = nullptr, *lnO = nullptr;
};

struct WoutPack {
  half* woutSc = nullptr;
  float* colUnsc = nullptr;
  const half* wout = nullptr;
  const float *cnS = nullptr, *cnO = nullptr;
};

struct WqPack {
  half* wqSc = nullptr;
  float* colUnsc = nullptr;
  const half* wq = nullptr;
  const float *lnS = nullptr, *lnO = nullptr;
};

struct Cache {
  std::map<const half*, TriInPack> triIn;
  std::map<const half*, WoutPack> wout;
  std::map<const half*, WqPack> wq;
  bool hooked = false;

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] {
      for (auto& [k, p] : triIn) {
        if (p.wtSc) CK(cudaFreeAsync(p.wtSc, STREAM));
        if (p.colUnsc) CK(cudaFreeAsync(p.colUnsc, STREAM));
      }
      triIn.clear();
      for (auto& [k, p] : wout) {
        if (p.woutSc) CK(cudaFreeAsync(p.woutSc, STREAM));
        if (p.colUnsc) CK(cudaFreeAsync(p.colUnsc, STREAM));
      }
      wout.clear();
      for (auto& [k, p] : wq) {
        if (p.wqSc) CK(cudaFreeAsync(p.wqSc, STREAM));
        if (p.colUnsc) CK(cudaFreeAsync(p.colUnsc, STREAM));
      }
      wq.clear();
    });
    hooked = true;
  }
};

inline LF_TLS Cache CACHE;

inline void warm() {
  if (capturingNow()) return;
  const int cc = ccOf();
  if (pairh16_sm86::ready(cc, false)) {
    (void)fl90::pvOvfDev();
  }
}

inline unsigned* acquire(bool needGoutGin = false) {
  if (!lfmath::allowApprox() || !haccAllowed()) return nullptr;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  const int cc = ccOf();
  const bool ok = needGoutGin
      ? pairh16_sm86::readyGoutGin(cc, capturingNow())
      : pairh16_sm86::ready(cc, capturingNow());
  if (!ok) return nullptr;
  unsigned* ovf = fl90::pvOvfDev();
  return ovf;
}

inline const TriInPack* getTriIn(const half* Wp, const half* Wgate, const half* Wg,
                                 const float* lnS, const float* lnO) {
  if (!Wp || !Wgate || !Wg || !lnS || !lnO) return nullptr;
  CACHE.ensureHook();
  auto it = CACHE.triIn.find(Wp);
  if (it != CACHE.triIn.end() && it->second.wp == Wp && it->second.wgate == Wgate &&
      it->second.wg == Wg && it->second.lnS == lnS && it->second.lnO == lnO) {
    return &it->second;
  }
  if (capturingNow()) return nullptr;
  if (it != CACHE.triIn.end()) {
    if (it->second.wtSc) CK(cudaFreeAsync(it->second.wtSc, STREAM));
    if (it->second.colUnsc) CK(cudaFreeAsync(it->second.colUnsc, STREAM));
    CACHE.triIn.erase(it);
  }
  half* wtSc = poolAllocT<half>(pairh16_sm86::TRIIN_WT_ELEMS);
  float* colUnsc = poolAllocT<float>(pairh16_sm86::TRIIN_SC_ELEMS);
  pairh16_sm86::packTriIn(Wp, Wgate, Wg, lnS, lnO, wtSc, colUnsc, STREAM);
  pdlMarkPack();
  TriInPack p{ wtSc, colUnsc, Wp, Wgate, Wg, lnS, lnO };
  return &(CACHE.triIn[Wp] = p);
}

inline const WoutPack* getWout(const half* Wout, const float* cnS, const float* cnO) {
  if (!Wout || !cnS || !cnO) return nullptr;
  CACHE.ensureHook();
  auto it = CACHE.wout.find(Wout);
  if (it != CACHE.wout.end() && it->second.wout == Wout &&
      it->second.cnS == cnS && it->second.cnO == cnO) {
    return &it->second;
  }
  if (capturingNow()) return nullptr;
  if (it != CACHE.wout.end()) {
    if (it->second.woutSc) CK(cudaFreeAsync(it->second.woutSc, STREAM));
    if (it->second.colUnsc) CK(cudaFreeAsync(it->second.colUnsc, STREAM));
    CACHE.wout.erase(it);
  }
  half* woutSc = poolAllocT<half>(pairh16_sm86::WOUT_WT_ELEMS);
  float* colUnsc = poolAllocT<float>(pairh16_sm86::WOUT_SC_ELEMS);
  pairh16_sm86::packWout(Wout, cnS, cnO, woutSc, colUnsc, STREAM);
  pdlMarkPack();
  WoutPack p{ woutSc, colUnsc, Wout, cnS, cnO };
  return &(CACHE.wout[Wout] = p);
}

inline const WqPack* getWq(const half* Wq, const float* lnS, const float* lnO) {
  if (!Wq || !lnS || !lnO) return nullptr;
  CACHE.ensureHook();
  auto it = CACHE.wq.find(Wq);
  if (it != CACHE.wq.end() && it->second.wq == Wq &&
      it->second.lnS == lnS && it->second.lnO == lnO) {
    return &it->second;
  }
  if (capturingNow()) return nullptr;
  if (it != CACHE.wq.end()) {
    if (it->second.wqSc) CK(cudaFreeAsync(it->second.wqSc, STREAM));
    if (it->second.colUnsc) CK(cudaFreeAsync(it->second.colUnsc, STREAM));
    CACHE.wq.erase(it);
  }
  half* wqSc = poolAllocT<half>(pairh16_sm86::WQ_WT_ELEMS);
  float* colUnsc = poolAllocT<float>(pairh16_sm86::WQ_SC_ELEMS);
  pairh16_sm86::packWq(Wq, lnS, lnO, wqSc, colUnsc, STREAM);
  pdlMarkPack();
  WqPack p{ wqSc, colUnsc, Wq, lnS, lnO };
  return &(CACHE.wq[Wq] = p);
}

inline bool tryRunTriIn(const float* pair, const float* mask,
                        const float* lnS, const float* lnO,
                        const half* Wp, const half* Wgate, const half* Wg,
                        __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                        int n, int np, size_t cs, int products) {
  if (!pair || !a || !b || !t2) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (products <= 0 || products > 128 || (products & 7) != 0) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15) != 0) return false;
  unsigned* ovf = acquire(false);
  if (!ovf) return false;
  const TriInPack* p = getTriIn(Wp, Wgate, Wg, lnS, lnO);
  if (!p) return false;
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchTriInBf16(PAIR16, pair, mask, lnS, lnO, p->wtSc, p->colUnsc,
                                a, b, t2, n, np, cs, products / 8, ovf, STREAM);
  return true;
}

inline bool tryRunToutTin(const __nv_bfloat16* prod, const float* cnS, const float* cnO,
                          const half* Wout, half* t2, float* pair, const float* mask,
                          const float* inLnS, const float* inLnO,
                          const half* WpIn, const half* WgateIn, const half* WgIn,
                          __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                          int n, int np, size_t cs, int abLim, int Kout) {
  if (!PAIR16 || !prod || !t2 || !pair || !aIn || !bIn) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (abLim <= 0 || abLim > 16 || Kout <= 0 || Kout > 128) return false;
  unsigned* ovf = acquire(false);
  if (!ovf) return false;
  const WoutPack* wo = getWout(Wout, cnS, cnO);
  const TriInPack* ti = getTriIn(WpIn, WgateIn, WgIn, inLnS, inLnO);
  if (!wo || !ti) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchToutTin(prod, cnS, cnO, wo->woutSc, wo->colUnsc, t2, pair, mask,
                              inLnS, inLnO, ti->wtSc, ti->colUnsc, aIn, bIn,
                              n, np, cs, abLim, ovf, STREAM);
  return true;
}

inline bool tryRunToutGin(const __nv_bfloat16* prod, const float* cnS, const float* cnO,
                          const half* Wout, const half* t2In, float* pair,
                          const float* gLnS, const float* gLnO,
                          const half* Wq, const half* Wb, const float* qb,
                          half* qkvgOut, half* biasOut,
                          int n, int np, size_t cs, int heads, int biasStride, int Kout) {
  if (!PAIR16 || !prod || !t2In || !pair || !Wb || !qkvgOut || !biasOut) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (heads <= 0 || heads > 16 || biasStride < n || Kout <= 0 || Kout > 128) return false;
  unsigned* ovf = acquire(false);
  if (!ovf) return false;
  const WoutPack* wo = getWout(Wout, cnS, cnO);
  const WqPack* wq = getWq(Wq, gLnS, gLnO);
  if (!wo || !wq) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchToutGin(prod, cnS, cnO, wo->woutSc, wo->colUnsc, t2In, pair,
                              gLnS, gLnO, wq->wqSc, wq->colUnsc, Wb, qb,
                              qkvgOut, biasOut, n, np, cs, heads, biasStride, ovf, STREAM);
  return true;
}

inline bool tryRunGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                          float* pair,
                          const float* gLnS, const float* gLnO,
                          const half* WqCol, const half* WbCol, const float* qbCol,
                          half* qkvgCol, half* biasCol,
                          int n, int heads, int biasStride, bool swapBias) {
  if (!PAIR16 || !gatheredRow || !WoutRow || !pair || !WbCol || !qkvgCol || !biasCol) return false;
  if (n <= 0 || heads <= 0 || heads > 16 || biasStride < n) return false;
  unsigned* ovf = acquire(true);
  if (!ovf) return false;
  const WqPack* wq = getWq(WqCol, gLnS, gLnO);
  if (!wq) return false;
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchGoutGin(gatheredRow, WoutRow, obRow, pair,
                              gLnS, gLnO, wq->wqSc, wq->colUnsc, WbCol, qbCol,
                              qkvgCol, biasCol, n, heads, biasStride, swapBias, ovf, STREAM);
  return true;
}

}  // namespace pairh16_sm86_host
#endif
