// af2fp8gemm12host.cuh - Host dispatcher for Blackwell cf-af2 FP8-F32 GEMMs
// (batched triangle contraction and outer product mean).
// Included inside af2/src/evoformer.cuh when LF_AF2_FP8GEMM12 is enabled.
#pragma once
#include "af2fp8gemm12.h"
#if LF_AF2_FP8GEMM12

namespace af2fp8gemm12 {

inline int readyMask() {
  static LF_TLS int mask = -1;
  if (mask < 0) {
    const int cc = ccOf();
    if (cc != 120 && cc != 121) {
      mask = 0;
    } else {
      if (capturingNow()) return 0;
      mask = initMask();
    }
  }
  return mask;
}

inline bool runTriBf16(int np, size_t cs, int C, float alpha,
                       const void* a, const void* b, __nv_bfloat16* p) {
  if (np < 128 || C <= 0 || C > 65535) return false;
  if ((np & 15) != 0 || (cs & 15) != 0 || cs < (size_t)np * (size_t)np) return false;
  if (!a || !b || !p) return false;
  if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) != 0) return false;
  const int mask = readyMask();
  const bool wide = (np > 640) && ((mask & READY_72K) != 0);
  if (!wide && ((mask & READY_48K) == 0)) return false;
  launchTriBf16(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), p,
                np, np, np, np, np, np, cs, cs, cs, C, alpha, wide, STREAM);
  CK(cudaGetLastError());
  return true;
}

inline bool runOpmF16(int M, int N, int K, float alpha,
                      const void* A, const void* B, half* C) {
  if (M < 128 || N < 128 || K < 128) return false;
  if ((N & 7) != 0 || (K & 15) != 0) return false;
  if (!A || !B || !C) return false;
  if ((((uintptr_t)A | (uintptr_t)B | (uintptr_t)C) & 15) != 0) return false;
  if ((readyMask() & READY_48K) == 0) return false;
  launchOpmF16(static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(B), C,
               M, N, K, K, K, N, alpha, STREAM);
  CK(cudaGetLastError());
  return true;
}

}  // namespace af2fp8gemm12
#endif
