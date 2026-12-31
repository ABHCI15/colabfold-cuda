// af2pairtr12.h - Blackwell (sm_120 / sm_121) register-direct TMA C=128 ReLU+bias pair transition for AlphaFold 2 (cf-af2).
// Separate translation unit (af2pairtr12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_PAIRTR12=0 restores stock SASS bit-exact.
//   - Register-direct E4M3 intermediate (packPA: 2 warp shuffles, zero Hs SMEM, zero sub-CTA barriers).
//   - SWIZZLE_128B (W1 [I][128]) + SWIZZLE_32B (W2 [128][I]) TMA pipelines; 128 regs, 0 B spills/stack, 0 B extra VRAM.
//   - 0-ULP bit-exact to f8k::pairTransition8K wherever its LayerNorm stays finite. Where the sum of squares overflows FP32 (inputs from about 2^63; that
//     kernel then writes the offset alone) a warp-uniform 0x1p-72f pass gives the normalised row instead (KITE's reading). NaN preserved.
// Set -DLF_AF2_PAIRTR12=0 for 0-diff opt-out.
#pragma once
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
#include <cstdio>
#include <cstdlib>
#endif
#ifndef LF_AF2_PAIRTR12
#define LF_AF2_PAIRTR12 1
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace af2pairtr12 {
constexpr int C_WIDTH = 128;
constexpr int NC      = 32;
constexpr size_t SMEM = 3 * 8192 + 128 + 1024;  // 25,728 B (8 warps, 3-stage TMA ring, 2 CTAs/SM)

#if LF_AF2_PAIRTR12
struct Maps {
  CUtensorMap w1;
  CUtensorMap w2;
};

#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool ready() { return false; }
inline bool encodeMaps(const uint8_t* w1t, const uint8_t* w2t, int I, Maps& out) { return false; }
inline void launch(const Maps& m, __nv_bfloat16* x,
            const float* lnScale, const float* lnOffset,
            const float* b1, const float* b2,
            float s1, float s2, size_t rows, int I, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
#else
bool ready();
bool encodeMaps(const uint8_t* w1t, const uint8_t* w2t, int I, Maps& out);
void launch(const Maps& m, __nv_bfloat16* x,
            const float* lnScale, const float* lnOffset,
            const float* b1, const float* b2,
            float s1, float s2, size_t rows, int I, cudaStream_t stream);
#endif
#endif
}  // namespace af2pairtr12
