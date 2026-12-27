// trans_wide_ada_host.cuh - Host dispatcher and packed-weight cache for trans_wide_ada_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU).
#pragma once
#include "trans_wide_ada.h"
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include <map>
#include <string>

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

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state && !ovf) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed* getWeights(const std::string& key,
                                const half* W1, const half* W2, int C, int I, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w1_8)  CK(cudaFree(kv.second.w1_8));
        if (kv.second.w1Inv) CK(cudaFree(kv.second.w1Inv));
        if (kv.second.w2_8)  CK(cudaFree(kv.second.w2_8));
        if (kv.second.w2Inv) CK(cudaFree(kv.second.w2Inv));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 &&
      it->second.C == C && it->second.I == I)
    return &it->second;

  CaptureRelaxed scope;
  if (it != cache.end()) {
    if (it->second.w1_8)  CK(cudaFree(it->second.w1_8));
    if (it->second.w1Inv) CK(cudaFree(it->second.w1Inv));
    if (it->second.w2_8)  CK(cudaFree(it->second.w2_8));
    if (it->second.w2Inv) CK(cudaFree(it->second.w2Inv));
    cache.erase(it);
  }
  Packed e;
  e.w1 = W1; e.w2 = W2; e.C = C; e.I = I;
  CK(keptMalloc(&e.w1_8,  w1Bytes(C, I)));
  CK(keptMalloc(&e.w1Inv, w1InvCount(I) * sizeof(float)));
  CK(keptMalloc(&e.w2_8,  w2Bytes(C, I)));
  CK(keptMalloc(&e.w2Inv, w2InvCount(C, I) * sizeof(float)));

  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWeights(W1, W2, e.w1_8, e.w1Inv, e.w2_8, e.w2Inv, C, I, ovf, STREAM);
    pdlMarkPack();
  } else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(W1, W2, e.w1_8, e.w1Inv, e.w2_8, e.w2Inv, C, I, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = e);
}

// Pure host eligibility check (unit-testable without GPU allocations).
inline bool eligible(bool pair16, int cc, bool fp8Ok, bool approx,
                     bool pvOff, bool pvHold, const std::string& pre,
                     int C, int I, size_t rows, size_t minRows,
                     const void* x, const void* dst, bool smemOk) {
  if (!pair16 || cc != 89 || !fp8Ok || !approx) return false;
  if (pvOff || pvHold) return false;
  // Keep confidence heads exact 16-bit (PLUMB #8074969811).
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (!supportedC(C) || I <= 0 || (I & 31) != 0) return false;
  if (rows < minRows || !x || !dst) return false;
  if ((((uintptr_t)x | (uintptr_t)dst) & 15u) != 0) return false;
  return smemOk;
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  const size_t minRows = (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS;
  if (!eligible(PAIR16, ccOf(), fp8Tensor(), lfmath::allowApprox(),
                fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, pre, C, I, rows, minRows, x, dst,
                fitsSmem(smemFor(C))))
    return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C)
    return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const half* W1 = Wh(pre + ".transition1");
  const half* W2 = Wh(pre + ".transition2");
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  const Packed* p = getWeights(pre + ".twa32", W1, W2, C, I, ovf);
  if (!p) return false;

  fl90::PV_HACC_USED = true;
  return launch(x, dst, sc, of, p->w1_8, p->w1Inv, p->w2_8, p->w2Inv, rows, C, I, ovf, STREAM);
}

}  // namespace trans_wide_ada
#endif
