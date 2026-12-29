// mx8touttin12host.cuh - host dispatcher for 0-ULP bit-exact fused MXFP8 wide Triangle Outgoing Output + Incoming Input.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12
// && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8touttin12.h"
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8tt12 {

struct FuseState {
  bool want = false;
  bool done = false;
  int C = 0;
  int n = 0;
  int np = 0;
  size_t cs = 0;
  int Kout = 0;
  int Kin = 0;
  const float* mask = nullptr;
  const float* lnScaleIn = nullptr;
  const float* lnOffsetIn = nullptr;
  const mx8to12::Packed* pOut = nullptr;
  const mx8ti12::Packed* pIn = nullptr;
  const void* pair = nullptr;
  __nv_fp8_e4m3* a8 = nullptr;
  __nv_fp8_e4m3* b8 = nullptr;
  half* t2 = nullptr;
};
inline LF_TLS FuseState FUSE;

inline bool readyDev(int C, unsigned*& ovfOut) {
  static LF_TLS int devCached = -1;
  static LF_TLS int maskCached = 0;
  static LF_TLS unsigned* ovfCached = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { FUSE = {}; });
    hooked = true;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    maskCached = readyMask();
    ovfCached = maskCached ? fl90::pvOvfDev() : nullptr;
    if (!ovfCached) maskCached = 0;
    devCached = dev;
  }
  if (!(maskCached & widthBit(C)) || !ovfCached) return false;
  ovfOut = ovfCached;
  return true;
}

inline int minTokens(int C) {
  return C == 448 ? LF_MXFP8_TOUT_TIN_SM12_MIN_448 : LF_MXFP8_TOUT_TIN_SM12_MIN;
}

inline bool arm(const std::string& outPre, const std::string& inPre,
                const float* pair, const float* mask,
                const half* Wout,
                const float* lnScaleIn, const float* lnOffsetIn,
                const half* WpIn, const half* WgateIn, const half* WglIn,
                int n, int np, int C, int Kout, int Kin) {
  FUSE = {};
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_TRIOUT_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if (mx8to12::IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (inPre.compare(0, 11, "confidence.") == 0 || inPre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (outPre.compare(0, 11, "confidence.") == 0 || outPre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (C != 320 && C != 448) return false;
  if (n < minTokens(C) || np < n || np > 65535 || (np & 15) != 0) return false;
  const size_t cs = (size_t)np * (size_t)np;
  if (cs == 0 || cs > (size_t)UINT32_MAX || (cs & 7u) != 0) return false;
  if (Kout <= 0 || Kout > C || (Kout & 63) != 0 || Kin <= 0 || Kin > C) return false;
  if (!pair || !Wout || !lnScaleIn || !lnOffsetIn || !WpIn || !WgateIn || !WglIn) return false;
  if ((((uintptr_t)pair | (uintptr_t)Wout) & 15u) != 0) return false;
  if ((((uintptr_t)lnScaleIn | (uintptr_t)lnOffsetIn) & 7u) != 0) return false;
  if (!fitsSmem(smemBytes(C))) return false;
  if (lenW(inPre + ".projection") != (size_t)2 * C * C ||
      lenW(inPre + ".gate") != (size_t)2 * C * C ||
      lenW(inPre + ".gatingLinear") != (size_t)C * C)
    return false;

  unsigned* ovf = nullptr;
  if (!readyDev(C, ovf)) return false;
  const mx8to12::Packed* pOut = mx8to12::packedWeights(Wout, C, ovf);
  if (!pOut) return false;
  const mx8ti12::Packed* pIn = mx8ti12::packedWeights(inPre + ".mx8ti12", WpIn, WgateIn, WglIn, C, ovf);
  if (!pIn) return false;

  FUSE = { true, false, C, n, np, cs, Kout, Kin, mask, lnScaleIn, lnOffsetIn, pOut, pIn, pair, nullptr, nullptr, nullptr };
  return true;
}

inline bool canRun(const void* pair, const __nv_bfloat16* prodT,
                   const float* cnScale, const float* cnOffset,
                   const half* t2, const __nv_fp8_e4m3* a8, const __nv_fp8_e4m3* b8,
                   int n, int np, size_t cs, int C, int Kout, size_t abElems) {
  if (!FUSE.want || FUSE.done) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || mx8to12::IN_CONF_HEAD) return false;
  if (pair != FUSE.pair || n != FUSE.n || np != FUSE.np || cs != FUSE.cs || C != FUSE.C || Kout != FUSE.Kout)
    return false;
  if (abElems < cs * (size_t)C) return false;
  if (!prodT || !cnScale || !cnOffset || !t2 || !a8 || !b8 || !FUSE.pOut || !FUSE.pIn) return false;
  if ((((uintptr_t)prodT | (uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)a8 | (uintptr_t)b8) & 15u) != 0)
    return false;
  if ((((uintptr_t)cnScale | (uintptr_t)cnOffset) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  return readyDev(C, ovf);
}

inline bool run(const __nv_bfloat16* prodT, const float* cnScale, const float* cnOffset,
                half* t2, void* pair, __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8,
                int n, int np, size_t cs, int C, int Kout, size_t abElems) {
  if (!canRun(pair, prodT, cnScale, cnOffset, t2, a8, b8, n, np, cs, C, Kout, abElems)) return false;
  unsigned* ovf = nullptr;
  if (!readyDev(C, ovf)) return false;
  CK(cudaGetLastError());
  const int liveAbIn = (FUSE.Kin + 31) / 32;
  fl90::PV_HACC_USED = true;
  if (!launch(C, &FUSE.pOut->tmW, &FUSE.pIn->tmW, FUSE.pOut->sfW, prodT,
              cnScale, cnOffset, pair, FUSE.mask, FUSE.lnScaleIn, FUSE.lnOffsetIn,
              FUSE.pIn->sfW, a8, b8, t2, n, np, cs, Kout, liveAbIn, ovf, STREAM))
    return false;
  CK(cudaGetLastError());
  FUSE.a8 = a8;
  FUSE.b8 = b8;
  FUSE.t2 = t2;
  FUSE.done = true;
  return true;
}

inline bool consume(const void* pair, const __nv_fp8_e4m3* a8, const __nv_fp8_e4m3* b8, const half* t2,
                    int n, int np, size_t cs, int C, int Kin) {
  const bool ok = FUSE.done && FUSE.pair == pair && FUSE.a8 == a8 && FUSE.b8 == b8 && FUSE.t2 == t2 &&
                  FUSE.n == n && FUSE.np == np && FUSE.cs == cs && FUSE.C == C && FUSE.Kin == Kin &&
                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  FUSE = {};
  return ok;
}

}  // namespace mx8tt12
#endif
