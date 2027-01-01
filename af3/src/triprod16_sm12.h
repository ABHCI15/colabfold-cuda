// triprod16_sm12.h - Blackwell (sm_120a / sm_121a: RTX PRO 6000, RTX 5090, DGX Spark GB10)
// 0-ULP bit-exact 3D TMA BF16 batched triangle contraction (both TN outgoing and NT incoming).
//
// Dedicated translation unit (triprod16_sm12_tu.cu) so non-Blackwell builds and
// --define=LF_TRIPROD16_SM12=0 emit 0 symbols and leave af3.o SASS untouched.
// Strictly arch-guarded by __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL
// with a portable cudaFuncGetAttributes runtime probe and dynamic cuTensorMapEncodeTiled lookup
// (LDD_LIBCUDA=0, clean fallback on plain sm_120 and all non-Blackwell architectures).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_TRIPROD16_SM12
#define LF_TRIPROD16_SM12 1
#endif
#if LF_TRIPROD16_SM12 != 0 && LF_TRIPROD16_SM12 != 1
#error "LF_TRIPROD16_SM12 must be 0 or 1"
#endif
#ifndef LF_TRIPROD16_SM12_MIN_SMS
#define LF_TRIPROD16_SM12_MIN_SMS 150
#endif
#if LF_TRIPROD16_SM12_MIN_SMS < 0
#error "LF_TRIPROD16_SM12_MIN_SMS must be >= 0"
#endif

namespace triprod16sm12 {

#if LF_TRIPROD16_SM12 && !defined(LF_BUILD_NO_SM120)
// Probes linked sm_120a/sm_121a device code and sets dynamic SMEM attributes on the current device.
// Safe to call repeatedly; no-op inside CUDA Graph capture.
void warm();

// Returns true iff the current device is initialized and ready for launch.
bool ready();

// Outgoing (TN): row-major P[b][np, np] = alpha * A[b][np, np] @ B[b][np, np]^T (BF16, FP32 accum).
// Matches col-major bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, ldA, csA, a, ldA, csA, p, ldC, csC, C).
bool launchTN(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
              const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, cudaStream_t stream);

// Incoming (NT): row-major P[b][np, np] = alpha * B[b][np, np]^T @ A[b][np, np] (BF16, FP32 accum).
// Matches col-major bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, ldA, csA, b, ldA, csA, p, ldC, csC, C).
bool launchNT(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
              const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, cudaStream_t stream);
#else
inline void warm() {}
inline bool ready() { return false; }
inline bool launchTN(int, int, size_t, int, size_t, int, float,
                     const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t) { return false; }
inline bool launchNT(int, int, size_t, int, size_t, int, float,
                     const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t) { return false; }
#endif

}  // namespace triprod16sm12
