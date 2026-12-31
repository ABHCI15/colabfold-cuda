// goutgin12host.cuh - host dispatcher for 0-ULP C=128 fused GridRow Out + GridCol In on sm_120 plain --fp8.
// Included inside pairtrack.cuh ONLY when LF_GOUT_GIN_SM12 && LF_GRID_LINES && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "goutgin12.h"
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
namespace goutgin12 {

struct FuseState {
  bool want = false;
  bool done = false;
  bool swap = false;
  const float* lnScaleCol = nullptr;
  const float* lnOffsetCol = nullptr;
  const half* WqCol = nullptr;
  const half* WbCol = nullptr;
  half* out = nullptr;
  uint8_t* kv8 = nullptr;
  uint8_t* vt8 = nullptr;
  half* bias = nullptr;
  int n = 0;
  int heads = 0;
  int stride = 0;
  float q8s = 0.f;
};
inline LF_TLS FuseState FUSE;

inline bool readyDev() {
  static LF_TLS int devCached = -1;
  static LF_TLS bool ok = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    ok = ready();
    devCached = dev;
  }
  return ok;
}

inline bool canArm(int n, int C, int heads, int D, int stride, bool f8, bool pair16,
                   bool approx, bool maskOk, bool split,
                   bool resInto, bool resUntrans, bool tightStack, bool shortP,
                   bool gridFused, bool rawBias, bool go12On, bool q8Built, bool linesReady) {
  if (!pair16 || !f8 || approx || !maskOk || split || resInto || resUntrans || tightStack ||
      shortP || !gridFused || rawBias || !go12On || !q8Built || !linesReady)
    return false;
  if (C != 128 || heads != 4 || D != 32 || (stride & 7) != 0) return false;
  if (ccOf() != 120 || gemm16Sms() < LF_GOUT_GIN_SM12_SMS || n < LF_GOUT_GIN_SM12_MIN) return false;
  if (n < gp12::minTokens(n) || !fitsSmem(SMEM)) return false;
  return readyDev();
}

inline bool tryRun(const half* gathered, const half* Wout, const half* WqRow,
                   const float* lnScaleRow, const float* lnOffsetRow,
                   const float* qbRow, const float* obRow,
                   void* pair, half* outBuf, uint8_t* kv8Buf, uint8_t* vt8Buf, half* biasBuf,
                   int n, int heads, int stride) {
  if (!FUSE.want || FUSE.done) return false;
  if (n != FUSE.n || heads != FUSE.heads || stride != FUSE.stride || n < 64) return false;
  if (!gathered || !Wout || !WqRow || !lnScaleRow || !lnOffsetRow || !pair ||
      !outBuf || !kv8Buf || !vt8Buf || !biasBuf)
    return false;
  // Require distinct live output buffers (pairAttention1's dead Q/K/VT/bias reused for pairAttention2; never alias gathered).
  if ((const void*)outBuf == (const void*)gathered || (const void*)kv8Buf == (const void*)gathered ||
      (const void*)vt8Buf == (const void*)gathered || (const void*)biasBuf == (const void*)gathered)
    return false;
  if ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)WqRow | (uintptr_t)lnScaleRow |
        (uintptr_t)lnOffsetRow | (uintptr_t)pair | (uintptr_t)FUSE.lnScaleCol | (uintptr_t)FUSE.lnOffsetCol |
        (uintptr_t)FUSE.WqCol | (uintptr_t)FUSE.WbCol | (uintptr_t)outBuf | (uintptr_t)kv8Buf |
        (uintptr_t)vt8Buf | (uintptr_t)biasBuf) & 15u) != 0)
    return false;
  if ((qbRow && (((uintptr_t)qbRow & 7u) != 0)) || (obRow && (((uintptr_t)obRow & 7u) != 0)))
    return false;
  if (!readyDev()) return false;
  CK(cudaGetLastError());
  // When n < stride, match stock's zeroed bias tail columns [n..stride-1] on reused grid.bias (covers both swap modes).
  if (n < stride)
    CK(cudaMemsetAsync(biasBuf, 0, (size_t)heads * (size_t)n * (size_t)stride * sizeof(half), STREAM));
  if (!launch(gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow, pair,
              FUSE.lnScaleCol, FUSE.lnOffsetCol, FUSE.WqCol, FUSE.WbCol,
              reinterpret_cast<uint8_t*>(outBuf), kv8Buf, vt8Buf, biasBuf,
              n, heads, stride, FUSE.swap, FUSE.q8s, STREAM))
    return false;
  CK(cudaGetLastError());
  FUSE.out = outBuf;
  FUSE.kv8 = kv8Buf;
  FUSE.vt8 = vt8Buf;
  FUSE.bias = biasBuf;
  FUSE.done = true;
  return true;
}


#if LF_GRID_STRIP12_HOST
struct GridStripPlan {
  bool active = false;
  bool fuseBias2 = false;
  bool bias2Done = false;
  bool bias2Zeroed = false;
  bool swap = false;
  int n = 0;
  int heads = 0;
  int stride = 0;
  size_t R = 0;
  size_t offQ8 = 0, offK8 = 0, offVt8 = 0, offGath = 0, arenaBytes = 0;
  uint8_t* arena = nullptr;
  half* bias2 = nullptr;
  size_t stripDoneRows = 0;
  const float* lnScaleCol = nullptr;
  const float* lnOffsetCol = nullptr;
  const half* WbCol = nullptr;
};

inline bool readyStripDev() {
  static LF_TLS int devCached = -1;
  static LF_TLS bool ok = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    ok = readyStrip();
    devCached = dev;
  }
  return ok;
}

inline bool canArmStrip(int n, int C, int heads, int D, int stride, bool f8, bool pair16,
                        bool approx, bool maskOk, bool split,
                        bool resInto, bool resUntrans, bool tightStack, bool scratchNs,
                        bool gridFused, bool rawBias, bool go12On, bool q8Built, bool linesReady,
                        bool f8l128Ready) {
  if (!pair16 || !f8 || approx || !maskOk || split || resInto || resUntrans || tightStack ||
      scratchNs || !gridFused || rawBias || !go12On || !q8Built || !linesReady || !f8l128Ready)
    return false;
  if (C != 128 || heads != 4 || D != 32 || (stride & 7) != 0) return false;
  if (ccOf() != 120 || gemm16Sms() < LF_GOUT_GIN_SM12_SMS || n < 2049) return false;
  const size_t per = ((size_t)n + 15u) / 16u;
  if (stride < n || per > 65535u || n < gp12::minTokens(n) || !fitsSmem(SMEM)) return false;
  if (!readyStripDev()) return false;
  // Non-lean rows need bias before the first strip. Prepare outside capture,
  // before a successful memory decision commits us to the compact layout.
  return shortPair((size_t)n * n, C) || (per * n <= 0xffffffffu && gp12::biasRowsReady());
}

inline bool tryRunStrip(const GridStripPlan& plan, const half* gathered, const half* Wout, const half* WqRow,
                        const float* lnScaleRow, const float* lnOffsetRow,
                        const float* qbRow, const float* obRow,
                        void* pair, const half* rowBias,
                        int n, int row0, int rows, int heads, int stride, bool* bias2Zeroed) {
  if (!plan.active || !plan.fuseBias2 || !plan.bias2 || plan.bias2 == rowBias) return false;
  if (n != plan.n || heads != plan.heads || stride != plan.stride) return false;
  if (row0 < 0 || rows <= 0 || row0 + rows > n || (row0 & 15) != 0 ||
      (row0 + rows != n && (rows & 15) != 0))
    return false;
  if (!gathered || !Wout || !WqRow || !lnScaleRow || !lnOffsetRow || !pair ||
      !plan.lnScaleCol || !plan.lnOffsetCol || !plan.WbCol)
    return false;
  if ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)WqRow | (uintptr_t)lnScaleRow |
        (uintptr_t)lnOffsetRow | (uintptr_t)pair | (uintptr_t)plan.lnScaleCol | (uintptr_t)plan.lnOffsetCol |
        (uintptr_t)plan.WbCol | (uintptr_t)plan.bias2) & 15u) != 0)
    return false;
  if ((qbRow && (((uintptr_t)qbRow & 7u) != 0)) || (obRow && (((uintptr_t)obRow & 7u) != 0)))
    return false;
  if (!readyStripDev()) return false;
  CK(cudaGetLastError());
  if (n < stride && bias2Zeroed && !*bias2Zeroed) {
    CK(cudaMemsetAsync(plan.bias2, 0, (size_t)heads * (size_t)n * (size_t)stride * sizeof(half), STREAM));
    *bias2Zeroed = true;
  }
  if (!launchStrip(gathered, Wout, WqRow, lnScaleRow, lnOffsetRow, qbRow, obRow, pair,
                   plan.lnScaleCol, plan.lnOffsetCol, plan.WbCol, plan.bias2,
                   n, row0, rows, heads, stride, plan.swap, STREAM))
    return false;
  CK(cudaGetLastError());
  return true;
}
#endif

}  // namespace goutgin12
#endif
