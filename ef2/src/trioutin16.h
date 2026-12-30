// 16-bit bit-exact fused outgoing triangle output + incoming triangle input on Hopper (sm_90a).
// Built in ef2/src/trioutin16_tu.cu, guarded by LF_EF2_OUTIN16 (default 1) and LF_EF2_MAIN_TU.
// --define=LF_EF2_OUTIN16=0 reverts to standalone triOutG90K<0> + incoming triIn90K.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifndef LF_EF2_OUTIN16
#define LF_EF2_OUTIN16 1
#endif
#ifndef LF_EF2_OUTIN16_MINL
#define LF_EF2_OUTIN16_MINL 350
#endif
#ifndef LF_TRANS256_HACC
#define LF_TRANS256_HACC 0
#endif

namespace tri90 {
#if LF_EF2_OUTIN16 && defined(LF_EF2_MAIN_TU)
void tu_triOutIn16Launch(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                         const half* wOut, const half* wIn,
                         const float* gi, const float* bi, const float* go, const float* bo,
                         const float* gin, const float* bin,
                         int L, int Lp, int sms, cudaStream_t s);
#endif
#if LF_TRANS256_HACC
void tu_packTrans256W1H16(const half* w1, half* out, int TI, cudaStream_t s);
void tu_launchTrans256Hacc(int TI, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                           const CUtensorMap& tm_o, const void* x, const float* gamma,
                           const float* beta, long long P, int sms, cudaStream_t s);
#endif
}  // namespace tri90
