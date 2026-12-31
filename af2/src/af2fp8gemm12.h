// af2fp8gemm12.h - Native Blackwell (sm_120a/sm_121a) FP8-F32 GEMM kernels for AlphaFold 2
// using full-rate kind::mxf8f6f4 (unity ue8m0 scale 0x7F7Fu) exact FP32 accumulation.
// Replaces 0.5x-throttled sm89_xmma cuBLASLt FP8 GEMMs in triContractTN and outerProductMean.
// Off: --define=LF_AF2_FP8GEMM12=0
#pragma once
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_AF2_FP8GEMM12
#define LF_AF2_FP8GEMM12 1
#endif

namespace af2fp8gemm12 {

constexpr int READY_48K = 1 << 0;
constexpr int READY_72K = 1 << 1;

// Probes linked sm_120a/sm_121a device code and configures dynamic shared memory attributes.
// Must be called outside CUDA graph capture; returns bitmask of READY_* tiers.
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline int initMask() { return 0; }
inline void launchTriBf16(const uint8_t* A, const uint8_t* B, __nv_bfloat16* C,
                   int M, int N, int K, int ldA, int ldB, int ldC,
                   size_t strideA, size_t strideB, size_t strideC,
                   int batch, float alpha, bool wideTile, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
inline void launchOpmF16(const uint8_t* A, const uint8_t* B, half* C,
                  int M, int N, int K, int ldA, int ldB, int ldC,
                  float alpha, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
#else
int initMask();

// Row-major C[b][M,N] = alpha * A[b][M,K] @ B[b][N,K]^T (BF16 output, batched triangle contraction).
// Equivalent to col-major fp8GemmTN(N, M, K, alpha, B, ldB, strideB, A, ldA, strideA, C, ldC, strideC, batch).
void launchTriBf16(const uint8_t* A, const uint8_t* B, __nv_bfloat16* C,
                   int M, int N, int K, int ldA, int ldB, int ldC,
                   size_t strideA, size_t strideB, size_t strideC,
                   int batch, float alpha, bool wideTile, cudaStream_t stream);

// Row-major C[M,N] = alpha * A[M,K] @ B[N,K]^T (FP16 output, outer product mean).
void launchOpmF16(const uint8_t* A, const uint8_t* B, half* C,
                  int M, int N, int K, int ldA, int ldB, int ldC,
                  float alpha, cudaStream_t stream);
#endif

}  // namespace af2fp8gemm12
