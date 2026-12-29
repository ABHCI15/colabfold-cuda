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

bool ready();
bool eligible(int cc, int np, int ldA, size_t csA, int ldC, size_t csC, int C);
size_t scratchBytes(int np, int C);

cublasStatus_t run(cublasHandle_t H, cudaStream_t stream,
                   bool outgoing, int np, int ldA, size_t csA,
                   int ldC, size_t csC, int C, float alpha,
                   const __nv_bfloat16* a, const __nv_bfloat16* b,
                   __nv_bfloat16* p, unsigned char* work, unsigned* overflow);

}  // namespace trimul_chroute_q4
