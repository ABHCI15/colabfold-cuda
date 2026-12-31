// fg2r86.h - Ampere sm_86 (100 KB SMEM: RTX A4000, A10G, A40, RTX 3090, RTX A6000) 4-CTA/SM
// zero-spill pure-16-bit D=32 FP16-accum grid attention (64x2, BK=32, 24 KB SMEM, 16 warps/SM).
//
// Separate translation unit (fg2r86_tu.cu) so af3.o SASS is untouched across all architectures
// and --define=LF_FG2R_SM86=0 compiles out completely (0 symbols emitted).
//
// Why this accelerates default 16-bit D=32 grid attention across all AF3-family models on sm_86:
//   - On sm_86 (GA10x), FP16-accum mma.sync.m16n8k16.f16 has 2x peak throughput over FP32-accum
//     mma.sync.m16n8k16.f32, yet 100 KB sm_86 was excluded from flash2RA16() and fell back to
//     FP32-accum flashGrid2R<32,2,48> (38 KB, 2 CTAs/SM = 8 warps/SM, padded LDB=56 bias).
//   - fg2r86 seats 4 CTAs/SM = 16 warps/SM on 100 KB sm_86 (4 x (24,576 + 1,024) = 102,400 B),
//     <= 128 regs, 0 B stack/spills, 1 barrier, bank-conflict-free XOR-swizzled bias (LDB=32),
//     coalesced uint4 Q prologue (when !qBias), overlapped cp.async gate prefetch, peeled last
//     tile with post-QK -Inf key masking, KITE-safe 2-step (score - hm) - 8.0h with __hmax2_nan
//     and unordered __hgtu2 NaN propagation, pure hardware ex2.approx.f16x2 (exact default mode,
//     no --approx shortcuts), and zero-Tensor-Core HADD2 per-tile lsum accumulated in FP32 across
//     tiles.
//
// Compile-time opt-out: --define=LF_FG2R_SM86=0 (or --define=LF_FA2_A16=0).
#pragma once
#ifndef LF_FG2R_SM86
#define LF_FG2R_SM86 1
#endif

#ifndef LF_FG2R_PVSKIP
#define LF_FG2R_PVSKIP 0
#endif
#if LF_FG2R_PVSKIP != 0 && LF_FG2R_PVSKIP != 1
#error "LF_FG2R_PVSKIP must be 0 or 1"
#endif

#if LF_FG2R_SM86
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "h90_api.h"

namespace fg2r86 {
constexpr int WARPS = 2;
constexpr int MT = 2;
constexpr int BK = 32;
constexpr int RR = 2;
constexpr int BQ = 16 * MT * WARPS;                                  // 64 queries/CTA
constexpr size_t STAGE = (size_t)RR * 2 * BK * 32 * 2 + (size_t)BQ * BK * 2;  // 12,288 B
constexpr size_t SMEM = 2 * STAGE;                                   // 24,576 B (4 CTAs/SM on 100 KB sm_86)

// Load-time probe + dynamic SMEM attribute configuration for all 4 instantiations outside CUDA Graph
// capture. Verifies cc == 86, per-SM SMEM >= 100 KB, and device code built for sm_86 (ptxVersion == 86)
// so JIT-only or T4-only builds never launch a stub.
LF_SM86_NOOP(void warm());

// Fast cached readiness check safe inside CUDA Graph capture once warm() has run at model load time.
// If unprimed and capturing==true, returns false cleanly without issuing CUDA driver attribute calls.
LF_SM86_FALSE(bool ready(bool capturing));

#if LF_FG2R_PVSKIP
#define LF_FG2R86_PV_ARG , bool pvSkip = false
#else
#define LF_FG2R86_PV_ARG
#endif
LF_SM86_ACTION(void launchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream LF_FG2R86_PV_ARG));

LF_SM86_ACTION(void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream LF_FG2R86_PV_ARG));
#undef LF_FG2R86_PV_ARG
}  // namespace fg2r86
#endif
