// goutgin8h12host.cuh - host dispatcher for 0-ULP C=128 fused GridRow Out (go12::gridOutGK) +
// GridCol In (gin8h12::gridIn8hSm12K) + optional 64-token Seer Q/K mean writer on sm_120 --fp8 --approx=2.
// Included inside pairtrack.cuh ONLY when LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 &&
// LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "goutgin8h12.h"
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
namespace goutgin8h12 {

struct FuseState {
  bool want = false;
  bool done = false;
  bool swap = false;
  bool wantSeer = false;
  bool seerDone = false;
  const float* lnScaleCol = nullptr;
  const float* lnOffsetCol = nullptr;
  const uint8_t* W8Col = nullptr;
  float invCol[3] = {1.f, 1.f, 1.f};
  const half* WbCol = nullptr;
  unsigned* pvOvf = nullptr;
  half* out = nullptr;
  uint8_t* kv8 = nullptr;
  uint8_t* vt8 = nullptr;
  half* bias = nullptr;
  int n = 0;
  int heads = 0;
  int stride = 0;
  float seerQs = 0.f;
};
inline LF_TLS FuseState FUSE;

inline bool readyDev() {
  static LF_TLS int devCached = -1;
  static LF_TLS bool ok = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    ok = ready() && gin8h12::ready(ccOf());
    devCached = dev;
  }
  return ok;
}

inline unsigned* pvOvfDevCached() {
  static LF_TLS int devCached = -1;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
  if (dev != devCached || !ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
    if (ovf) devCached = dev;
  }
  return ovf;
}

inline bool disjointRanges(const void* const ptrs[6], const size_t sizes[6]) {
  for (int i = 0; i < 6; ++i) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(ptrs[i]);
    if (a0 > UINTPTR_MAX - sizes[i]) return false;
    const uintptr_t a1 = a0 + sizes[i];
    for (int j = i + 1; j < 6; ++j) {
      const uintptr_t b0 = reinterpret_cast<uintptr_t>(ptrs[j]);
      if (b0 > UINTPTR_MAX - sizes[j]) return false;
      const uintptr_t b1 = b0 + sizes[j];
      if (a0 < b1 && b0 < a1) return false;
    }
  }
  return true;
}

inline bool canArm(int n, int C, int heads, int D, int stride, bool f8, bool pair16,
                   bool approx, bool maskOk, bool split,
                   bool resInto, bool resUntrans, bool tightStack, bool shortP,
                   bool gridFused, bool rawBias, bool go12On) {
  if (!pair16 || !f8 || !approx || !haccAllowed() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD ||
      !maskOk || split || resInto || resUntrans || tightStack || shortP || !gridFused || rawBias || !go12On)
    return false;
  if (C != 128 || heads != 4 || D != 32 || (stride & 7) != 0) return false;
  const int cc = ccOf();
  const bool cardOk = (cc == 120 && gemm16Sms() >= LF_GOUT_GIN8H_SM12_SMS && n >= LF_GOUT_GIN8H_SM12_MIN) ||
                      (LF_GOUT_GIN8H_SM121 && cc == 121);
  if (!cardOk || n < 240 || ((unsigned)n + 3u) / 4u > 65535u)
    return false;
  if (!fitsSmem(SMEM)) return false;
  return readyDev();
}

inline bool tryRun(const half* gathered, const half* Wout, const half* WqRow,
                   const float* lnScaleRow, const float* lnOffsetRow,
                   const float* qbRow, const float* obRow,
                   void* pair, half* outBuf, uint8_t* kv8Buf, uint8_t* vt8Buf, half* biasBuf,
                   int n, int heads, int stride) {
  if (!FUSE.want || FUSE.done) return false;
  if (n != FUSE.n || heads != FUSE.heads || stride != FUSE.stride || n < 64 || ((unsigned)n + 3u) / 4u > 65535u) return false;
  if (!gathered || !Wout || !WqRow || !lnScaleRow || !lnOffsetRow || !pair ||
      !FUSE.lnScaleCol || !FUSE.lnOffsetCol || !FUSE.W8Col || !FUSE.WbCol || !FUSE.pvOvf ||
      !outBuf || !kv8Buf || !vt8Buf || !biasBuf)
    return false;
  const size_t pairs = (size_t)n * (size_t)n;
  const size_t nk = ((size_t)n + 63u) & ~(size_t)63u;
  const void* ptrs[6] = {pair, gathered, outBuf, kv8Buf, vt8Buf, biasBuf};
  const size_t sizes[6] = {
      pairs * 128u * 2u,
      pairs * 128u * sizeof(half),
      pairs * 512u * sizeof(half),
      pairs * 128u,
      (size_t)n * 128u * nk,
      (size_t)heads * (size_t)n * (size_t)stride * sizeof(half),
  };
  if (!disjointRanges(ptrs, sizes)) return false;
  if ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)WqRow | (uintptr_t)lnScaleRow |
        (uintptr_t)lnOffsetRow | (uintptr_t)pair | (uintptr_t)FUSE.lnScaleCol | (uintptr_t)FUSE.lnOffsetCol |
        (uintptr_t)FUSE.W8Col | (uintptr_t)FUSE.WbCol | (uintptr_t)outBuf | (uintptr_t)vt8Buf |
        (uintptr_t)biasBuf) & 15u) != 0 || ((uintptr_t)kv8Buf & 7u) != 0)
    return false;
  if ((qbRow && (((uintptr_t)qbRow & 7u) != 0)) || (obRow && (((uintptr_t)obRow & 7u) != 0)))
    return false;
  if (!readyDev()) return false;

  half* seerQ = nullptr;
  half* seerK = nullptr;
  bool seerDone = false;
#if defined(LF_GIN8H_SEER_SM12) && LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
  if (FUSE.wantSeer && BW_SELECTOR.n == n && BW_SELECTOR.quantum == 4) {
    if (!BW_SELECTOR.tried && !capturingNow()) {
      BW_SELECTOR.tried = true;
      BW_SELECTOR.used = fl90::prepareSeer16(n);
    }
    auto& sm = seer::metaDev16();
    if (BW_SELECTOR.used && sm.qMean && sm.kMean) {
      seerQ = sm.qMean;
      seerK = sm.kMean;
      seerDone = true;
    }
  }
#endif

  CK(cudaGetLastError());
  if (n < stride)
    CK(cudaMemsetAsync(biasBuf, 0, (size_t)heads * (size_t)n * (size_t)stride * sizeof(half), STREAM));
  if (!launch(gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow, pair,
              FUSE.lnScaleCol, FUSE.lnOffsetCol, FUSE.W8Col, FUSE.invCol, FUSE.WbCol,
              outBuf, kv8Buf, vt8Buf, biasBuf,
              n, heads, stride, FUSE.swap, FUSE.pvOvf,
              seerQ, seerK, FUSE.seerQs, STREAM))
    return false;
  CK(cudaGetLastError());
  fl90::PV_HACC_USED = true;
  FUSE.out = outBuf;
  FUSE.kv8 = kv8Buf;
  FUSE.vt8 = vt8Buf;
  FUSE.bias = biasBuf;
  FUSE.seerDone = seerDone;
  FUSE.done = true;
  return true;
}

}  // namespace goutgin8h12
#endif
