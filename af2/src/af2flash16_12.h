// af2flash16_12.h - Blackwell (sm_120 / sm_121) D=32 FP16-accum attention for cf-af2.
// Isolated translation unit (af2flash16_12_tu.cu) so af2.cu's SASS is untouched when
// compiled with -DLF_AF2_FLASH16_12=0. Matches stock flashGrid2R<32, 2, 48, 2, 2, ..., true, true>
// bit-for-bit (0-ULP) using BK=48, BQ=128 with zero-padding XOR-swizzled bias (LDB=48) and
// 16 warps/SM (2 CTAs/SM for biased RR=2, 4 CTAs/SM for bias-free MSA column RR=1).
#pragma once
#ifndef LF_AF2_FLASH16_12
#define LF_AF2_FLASH16_12 1
#endif

#if LF_AF2_FLASH16_12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace af2flash16 {

constexpr int D = 32;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int BK = 48;
constexpr int BQ = 16 * MT * WARPS;  // 128 queries/CTA

// Biased path (NB=false): RR=2 rows/CTA, swizzled LDB=48 bias, 2 CTAs/SM (16 warps/SM).
constexpr int RR_BIAS = 2;
constexpr size_t STAGE_BIAS = (size_t)RR_BIAS * 2 * BK * D * 2 + (size_t)BQ * BK * 2;
constexpr size_t SMEM_BIAS = 2 * STAGE_BIAS;  // 49,152 B

// Bias-free MSA column path (NB=true): RR=1 row/CTA, 4 CTAs/SM (16 warps/SM).
constexpr int RR_NOBIAS = 1;
constexpr size_t STAGE_NOBIAS = (size_t)RR_NOBIAS * 2 * BK * D * 2;
constexpr size_t SMEM_NOBIAS = 2 * STAGE_NOBIAS;  // 12,288 B

// Returns true iff native sm_120/sm_121 code is present (ptxVersion == 120 || 121) and
// dynamic shared memory attributes are configured for all kernel instantiations.
// Must be called outside CUDA stream capture.
bool ready();

void launchBiasHalf(bool nogate, const half* qkvg, const half* bias, int biasStride,
                    half* out, int n, int heads, float scale, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream);

void launchBiasBf16(const half* qkvg, const half* bias, int biasStride,
                    __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream);

void launchNoBiasBf16(const half* qkvg, __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, cudaStream_t stream);

void launchNoBiasHalf(const half* qkvg, half* out, int n, int heads, float scale, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, cudaStream_t stream);

}  // namespace af2flash16
#endif
