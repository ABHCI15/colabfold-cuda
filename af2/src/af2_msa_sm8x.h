// af2_msa_sm8x.h - Main MSA (N=508, C=256, H=8, D=32) Attention Projections & Zero-Cost Transpose:
//   1. outLnColTK (sm_80 & sm_89, LF_AF2_MSA_SM8X, default ON via LF_AF2_SM8X):
//      BF16 outLn with zero-cost warp-coalesced [N,L]<->[L,N] transpose so MSA Column Attention runs
//      100% CONTIGUOUS (eliminates 2 MB-strided HBM reads & 512 KB writes on A100 and L40S fallback).
//   2. msaQkvg8K & outLn8K (sm_89 --approx only, strictly gated behind LF_AF2_ATTN89, default OFF=0):
//      exact FP32-accum mma8f fused LN + QKVG emitting Q8, K8, coalesced uint4 Vt8, compact uint8_t G8,
//      and outLn8K reading O8 + residual + LN + [N,L]<->[L,N] transpose.
// Compile-time switches:
//   - LF_AF2_SM8X=0     : disables all default-mode sm_80/sm_89 AF2 paths
//   - LF_AF2_MSA_SM8X=0 : disables outLnColTK alone
//   - LF_AF2_ATTN89=0   : disables msaQkvg8K & outLn8K (default OFF)
// Adapted from af2/src/outln.cuh and af2/src/fp8msa.cuh (THE BEER-WARE LICENSE, Revision 42).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>

#ifndef LF_AF2_SM8X
#define LF_AF2_SM8X 1
#endif
#ifndef LF_AF2_MSA_SM8X
#define LF_AF2_MSA_SM8X LF_AF2_SM8X
#endif
#ifndef LF_AF2_ATTN89
#define LF_AF2_ATTN89 0
#endif

namespace msa8x {

#if LF_AF2_MSA_SM8X
bool tu_ready(bool fp8Out = false);

void tu_outLnColT16(int transMode, bool toHalf,
                    const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias,
                    __nv_bfloat16* msa, const float* lnS, const float* lnO,
                    void* xn, int N, int L, size_t live, cudaStream_t stream);

void tu_outLnColT16F8(int transMode,
                      const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias,
                      __nv_bfloat16* msa, const float* lnS, const float* lnO,
                      __nv_fp8_e4m3* xn8, float xnScale, int N, int L, size_t live, cudaStream_t stream);
#endif

#if LF_AF2_ATTN89
bool tu_ready8();

void tu_outLn8(int transMode,
               const uint8_t* O8, const __nv_fp8_e4m3* Wout8, float alpha,
               const float* bias, __nv_bfloat16* msa,
               const float* lnS, const float* lnO, __nv_fp8_e4m3* xn8, float xnScale,
               int N, int L, size_t live, cudaStream_t stream);

void tu_msaQkvg8(bool fuseLn,
                 const __nv_bfloat16* msa, const __nv_fp8_e4m3* xn8,
                 const float* lnS, const float* lnO, float xnScale,
                 const __nv_fp8_e4m3* W8, const float* qkvgBias,
                 float alphaQ, float alphaK, float alphaV, float alphaG,
                 uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                 int batch, int n, int NK, cudaStream_t stream);
#endif

#if !defined(LF_MSA8X_TU)
inline bool on(bool fp8Out = false) {
#if LF_AF2_MSA_SM8X
  // FP8 output is a distinct device specialization, even with LF_AF2_ATTN89 off.
  static LF_TLS int ready[2] = {-1, -1};
  int& st = ready[fp8Out];
  if (st < 0) {
    const int cc = ccOf();
    st = ((cc == 89 || (!fp8Out && cc == 80)) && tu_ready(fp8Out)) ? 1 : 0;
  }
  return st == 1;
#else
  return false;
#endif
}

inline bool on8() {
#if LF_AF2_ATTN89
  static LF_TLS int st = -1;
  if (st < 0) st = (ccOf() == 89 && tu_ready8()) ? 1 : 0;
  return st == 1 && lfmath::allowApprox();
#else
  return false;
#endif
}
#endif

}  // namespace msa8x
