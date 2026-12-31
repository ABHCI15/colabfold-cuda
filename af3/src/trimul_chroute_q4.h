// trimul_chroute_q4.h - CuBeans-Evolved Dynamic Channel-Routed Mixed-Precision
// BF16 + Micro-Scaled BK=128 Rademacher-Had64 INT4 Triangle Multiplication (sm_80/86/89).
//
// LF_TRI_CHROUTE_Q4=0 off, 1 OpenBind-0, 2 all models for tests. Under --approx
// only, on BF16 products in the trunk pairformer except its final block.
// Separate small translation unit (af3/src/trimul_chroute_q4_tu.cu) for fast rebuilds.
// Formal Bean spec: af3/src/bean/trimul_chroute_q4.bean.
#pragma once

#include <cstddef>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#ifndef LF_TRI_CHROUTE_Q4
#define LF_TRI_CHROUTE_Q4 0
#endif

namespace trimul_chroute_q4 {

#if defined(LF_BUILD_NO_SM8X) && LF_BUILD_NO_SM8X
inline bool ready() { return false; }
inline bool eligible(int, int, int, size_t, int, size_t, int) { return false; }
inline size_t scratchBytes(int np, int C) {
#ifdef LF_TRI_CHROUTE_Q4_EXACT_NUM
  const int num = LF_TRI_CHROUTE_Q4_EXACT_NUM;
#else
  const int num = 4;
#endif
  const int cEx = (num <= 0) ? 0 : (num >= 16) ? (C - 1) : ((C * num) / 16 < 1 ? 1 : ((C * num) / 16 >= C ? C - 1 : (C * num) / 16));
  const int cQ4 = C - cEx;
  const int KB128 = (np + 127) / 128;
  auto a256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
  const size_t qBytes     = a256((size_t)cQ4 * (size_t)np * (size_t)KB128 * 64u);
  const size_t sBytes     = a256((size_t)cQ4 * (size_t)np * (size_t)KB128 * sizeof(float));
  const size_t partFBytes = a256((size_t)C * 16u * sizeof(float));
  const size_t partIBytes = a256((size_t)C * 16u * sizeof(int));
  const size_t ptrBytes   = a256((size_t)3 * (size_t)C * sizeof(void*));
  const size_t idxBytes   = a256((size_t)C * sizeof(int));
  return 2u * qBytes + 2u * sBytes + 2u * partFBytes + partIBytes + ptrBytes + idxBytes;
}
inline cublasStatus_t run(cublasHandle_t, cudaStream_t, bool, int, int, size_t, int, size_t, int, float,
                          const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*,
                          unsigned char*, unsigned*) {
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
#else
bool ready();
bool eligible(int cc, int np, int ldA, size_t csA, int ldC, size_t csC, int C);
size_t scratchBytes(int np, int C);

cublasStatus_t run(cublasHandle_t H, cudaStream_t stream,
                   bool outgoing, int np, int ldA, size_t csA,
                   int ldC, size_t csC, int C, float alpha,
                   const __nv_bfloat16* a, const __nv_bfloat16* b,
                   __nv_bfloat16* p, unsigned char* work, unsigned* overflow);
#endif

}  // namespace trimul_chroute_q4
