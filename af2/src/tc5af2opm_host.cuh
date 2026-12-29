// Host dispatch for native sm_100a deep OPM. Included by evoformer.cuh.
#pragma once
#include "tc5af2opm.h"
#if LF_TC5_AF2_OPM && defined(LF_FLASH90_LINKED)

namespace tc5af2opm {
// Only prepareModel can opt in to large shared memory. A device change without
// preparation must take the original path, including during graph capture.
inline bool ready(bool prepare) {
  static LF_TLS int preparedDevice = -1;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (prepare && dev != preparedDevice) preparedDevice = configure(dev) ? dev : -1;
  return dev == preparedDevice;
}

inline void prepareModel() {
  if (FAST && !LF_FP8_EMULATE && !capturingNow() && fp8Tensor()) (void)ready(true);
}

inline bool runHost(const half* a, const half* b, const half* w, const float* bias,
                    const float* norm, float* pair, int L, int S, int O) {
  // outerProductMean always projects to 128 pair channels (independent of MSA width).
  if (!FAST || !PAIR16 || LF_PAIR_FP16 || LF_FP8_EMULATE || proc().noFp8 || proc().f32 || !fp8Tensor() ||
      O != 32 || L < 512 || L > 8 * 65535 || S <= OPM_SHALLOW || S > 1024 || !ready(false)) return false;
  if (!a || !b || !w || !bias || !pair ||
      (((uintptr_t)a | (uintptr_t)b | (uintptr_t)w | (uintptr_t)bias | (uintptr_t)norm | (uintptr_t)pair) & 15))
    return false;
  const int Sp = (S + 31) & ~31, LO = L * O;
  auto* l8 = scratch<__nv_fp8_e4m3>("fopm.l8", (size_t)LO * Sp);
  auto* r8 = scratch<__nv_fp8_e4m3>("fopm.r8", (size_t)LO * Sp);
  if (!l8 || !r8 || (((uintptr_t)l8 | (uintptr_t)r8) & 15)) return false;
  const dim3 grid(L, Sp / 32), block(32, 8);
  opmToF8K<<<grid, block, 0, STREAM>>>(a, l8, S, Sp, LO);
  opmToF8K<<<grid, block, 0, STREAM>>>(b, r8, S, Sp, LO);
  launch(l8, r8, w, bias, norm, pair, L, S, Sp, STREAM);
  return true;
}
}  // namespace tc5af2opm
#endif
