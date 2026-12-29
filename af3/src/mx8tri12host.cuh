// mx8tri12host.cuh — Thin host glue for tricontract.cuh (0 LOC changes to fp8kern.cuh).
#pragma once
#include "mx8tri12.h"
#if LF_MX8TRI12 && defined(LF_AF3_MAIN_TU)
namespace mx8tri12 {
inline void warm() {
  if (capturingNow()) return;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return; }
  static LF_TLS int8_t done[64] = {};
  if (!done[dev]) { done[dev] = 1; (void)initMask(); }
}
}  // namespace mx8tri12
#endif
