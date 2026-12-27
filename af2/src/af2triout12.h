// af2triout12.h - Blackwell (sm_120 / sm_121) 4-CTA/SM NC=32 VST register-exchanged triangleOut for AlphaFold 2 (cf-af2).
// Separate translation unit (af2triout12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_TRIOUT12=0 restores stock SASS bit-exact.
//   - Register-exchanged 32-column epilogue (half the weight stages, 16-byte coalesced BF16 pair read/write, AF2 output bias).
//   - Supports both E4M3 (--fp8) and FP16 (--no-fp8) gates; conflict-free 8-lane FP32 LayerNorm with cold 0x1p-72f overflow guard.
//   - 0-ULP bit-exact to stock triangleOutK<128, 4, ..., BIAS=true> across normal finite inputs; extreme-magnitude rows recover FP64 oracle via cold 0x1p-72f rescaling.
// Set -DLF_AF2_TRIOUT12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_AF2_TRIOUT12
#define LF_AF2_TRIOUT12 1
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace af2triout12 {
constexpr int C_WIDTH = 128;
constexpr int NC      = 32;
constexpr size_t SMEM = (size_t)128 * 72 * 2 + (size_t)2 * 64 * 4 + (size_t)2 * 128 * 4;  // 19,968 B (4 CTAs/SM in 100 KB)

#if LF_AF2_TRIOUT12
bool ready();
void launchF8(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
              const half* Wout32, const __nv_fp8_e4m3* t2, __nv_bfloat16* pair,
              int L, int Lp, const float* ob, cudaStream_t stream);
void launchF16(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
               const half* Wout32, const half* t2, __nv_bfloat16* pair,
               int L, int Lp, const float* ob, cudaStream_t stream);
#endif
}  // namespace af2triout12
