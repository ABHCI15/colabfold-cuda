// af2flash16_12host.cuh - Host dispatcher for Blackwell cf-af2 D=32 FP16-accum attention.
// Included inside af2/src/evoformer.cuh when LF_AF2_FLASH16_12 is enabled.
#pragma once
#include "af2flash16_12.h"
#if LF_AF2_FLASH16_12

namespace af2flash16 {

inline bool ensureReady() {
  static LF_TLS int st = -1;
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
  }
  return st == 1;
}

template <bool NB, class OT>
inline bool runMsa(const half* qkvg, const half* bias, int stride, OT* out,
                   int n, int heads, size_t rows, float scale,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride) {
  if constexpr (!LF_ACC16) return false;
  if constexpr (!std::is_same_v<OT, __nv_bfloat16> && !std::is_same_v<OT, half>) return false;
  else {
    const int cc = ccOf();
    if (cc != 120 && cc != 121) return false;
    if constexpr (!NB) {
      if (flash2RWideKeysFor(n)) return false;
    }
    if (n <= 0 || heads <= 0 || heads > 65535 || rows < 8) return false;
    if (!qkvg || !out) return false;
    if constexpr (!NB) {
      if (!bias || stride < n || (stride & 7) != 0) return false;
      if (((uintptr_t)bias & 15) != 0) return false;
    }
    const size_t W = (size_t)heads * D;
    if (!posStride) {
      rowStride = (size_t)n * 4 * W;
      posStride = 4 * W;
      outRowStride = (size_t)n * W;
      outPosStride = W;
    }
    if (((rowStride | posStride | outRowStride | outPosStride) & 7) != 0) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)out) & 15) != 0) return false;
    if (!fitsSmem(NB ? SMEM_NOBIAS : SMEM_BIAS) || !ensureReady()) return false;
    const int sw = n >= 3500 ? 4 : FA2_SW_SMALL;
    if constexpr (NB) {
      if constexpr (std::is_same_v<OT, __nv_bfloat16>)
        launchNoBiasBf16(qkvg, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
      else
        launchNoBiasHalf(qkvg, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
    } else {
      if constexpr (std::is_same_v<OT, __nv_bfloat16>)
        launchBiasBf16(qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
      else
        launchBiasHalf(false, qkvg, bias, stride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, STREAM);
    }
    return true;
  }
}

inline bool runPair(const half* qkvg, const half* bias, int stride, const float* mask,
                    half* out, int n, int heads, int dp, size_t rows, float scale) {
  if constexpr (!LF_ACC16) return false;
  if (dp != D || mask || FLASH_QHI || fl90::GATE_OUT.in || flashRegStaged()) return false;
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  if (flash2RWideKeysFor(n)) return false;
  if (n <= 0 || heads <= 0 || heads > 65535 || rows < 8) return false;
  if (!qkvg || !bias || !out || stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (!fitsSmem(SMEM_BIAS) || !ensureReady()) return false;
  const size_t W = (size_t)heads * D;
  const size_t rs = (size_t)n * 4 * W, ps = 4 * W, ors = (size_t)n * W, ops = W;
  const int sw = n >= 3500 ? 4 : FA2_SW_SMALL;
  bool nogate = false;
#if LF_GATE_OUT_SM12
  if (go12::GATE_OUT12.in) nogate = true;
#endif
  launchBiasHalf(nogate, qkvg, bias, stride, out, n, heads, scale, rows, rs, ps, ors, ops, sw, STREAM);
#if LF_GATE_OUT_SM12
  if (nogate) go12::GATE_OUT12.att = true;
#endif
  return true;
}

}  // namespace af2flash16
#endif
