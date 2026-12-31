// fg2r64_ada.h - Ada Lovelace (sm_89: L40, L40S, RTX 4090, RTX 4500 Ada, L4) 64-wide pair grid
// attention (Chai-1 C=256 H=4 D=64, IntelliFold-2 C=512 H=8 D=64, RoseTTAFold-3 D=64).
//
// Separate translation unit (fg2r64_ada_tu.cu) so af3.o SASS is untouched across every architecture
// and --define=LF_FG2R64_ADA=0 compiles out completely (0 symbols emitted, 0-line af3.o SASS diff).
// F32 and A16 use mma.sync, cp.async and ldmatrix on Ada and optionally Ampere.
//
// Precision tiers:
//   1) Exact FP32-PV (default ON via LF_FG2R64_ADA=1 across --no-fp8, --fp8, --fp8 --approx, and confidence heads):
//      - n < 768  (fg2r64Ada16K<F32>): WARPS=4, MT=1, RR=2, BQ=64, BK=32, 40 KB SMEM (launch bounds: 2 CTAs/SM)
//        (16 warps/SM, 2x stock occupancy), <= 128 regs, 0 B spills, -50% Bias reads (RR=2 vs stock RR=1),
//        zero-pad XOR-swizzled K/V/B, coalesced uint4 Q prologue (when !qBias), overlapped cp.async Gate
//        prefetch, peeled last tile, zero-TC HADD2 per-tile lsum, exact FP32 PV accumulation.
//      - n >= 768 (fg2r64AdaF32WideK): WARPS=4, MT=2, RR=1, BQ=128, BK=32, 32 KB SMEM (launch bounds: 3 CTAs/SM)
//        (12 warps/SM = 1.5x stock <4,32,2,1> occupancy), <= 168 regs, 0 B spills, same 2x K/V reuse
//        (BQ=128) as stock, zero-pad XOR-swizzled K/V/B, coalesced uint4 Q prologue, overlapped cp.async
//        Gate prefetch, peeled last tile, zero-TC HADD2 per-tile lsum, exact FP32 PV accumulation.
//   2) On-the-fly E4M3 + FP16-PV (fg2r64AdaE8hK, --fp8 --approx non-confidence trunk, n >= 577, opt-in via
//      --define=LF_FG2R64_ADA_E8=1 until FoldBench-scored):
//      WARPS=4, MT=2, RR=2, BQ=128, BK=32, 48 KB SMEM -> 2 CTAs/SM (16 warps/SM), <= 128 regs,
//      0 B spills, ZERO extra VRAM / ZERO packKv8K / ZERO fp8VtK, peeled running-pointer cp.async,
//      warp-sharded pre-saturation E4M3 range/nonfinite guard on Q/K/V (|x| <= 448), active |o| > 8192
//      exact exp2f(-dx) rescale guard + FP16 ULP loss trap, and sticky pvOvf fallback to exact FP32.
//   3) Optional pure 16-bit FP16-PV (fg2r64AdaA16K, --no-fp8 --approx, opt-in via LF_FG2R64_ADA_A16=1):
//      WARPS=2, MT=2, RR=2, BQ=64, BK=32, 40 KB SMEM -> 2 CTAs/SM, 0 B spills, KITE 2-step + pvOvf guard.
//
// Compile-time controls:
//   --define=LF_FG2R64_ADA=0     : compile out entire TU (0 symbols, 0-line af3.o SASS diff)
//   --define=LF_FG2R64_ADA_E8=1  : enable E8h tier under --fp8 --approx (n >= 577, non-confidence trunk)
//   --define=LF_FG2R64_ADA_A16=1 : enable optional FP16-PV tier under --no-fp8 --approx
#pragma once
#ifndef LF_FG2R64_ADA
#define LF_FG2R64_ADA 1
#endif
// F32 and optional A16 share this Ampere mask. E8 remains sm_89-only.
// 0 = off, 1 = sm_86/sm_87, 2 = sm_80, 3 = both groups.
#ifndef LF_FG2R64_ADA_SM8X
#define LF_FG2R64_ADA_SM8X 0
#endif
#if LF_FG2R64_ADA_SM8X < 0 || LF_FG2R64_ADA_SM8X > 3
#error "LF_FG2R64_ADA_SM8X must be in 0..3"
#endif
#ifndef LF_FG2R64_ADA_E8
#define LF_FG2R64_ADA_E8 0                                   // (on once FoldBench has scored it: Chai-1 and IntelliFold-2, --fp8 --approx)
#endif
#ifndef LF_FG2R64_ADA_E8_MIN
#define LF_FG2R64_ADA_E8_MIN 577
#endif
#ifndef LF_FG2R64_ADA_A16
#define LF_FG2R64_ADA_A16 0
#endif

#if LF_FG2R64_ADA
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "h90_api.h"

namespace fg2r64_ada {
constexpr int D = 64;
constexpr int BK = 32;
constexpr int RR = 2;
constexpr size_t KV_BYTES = (size_t)BK * D * 2;                                      // 4,096 B

// Tier 1 (Exact F32-PV): WARPS=4, MT=1, RR=2 -> BQ=64, 40 KB SMEM (2 CTAs/SM = 16 warps/SM)
constexpr int F32_WARPS = 4;
constexpr int F32_MT = 1;
constexpr int F32_BQ = 16 * F32_MT * F32_WARPS;                                      // 64
constexpr size_t F32_STAGE = (size_t)RR * 2 * KV_BYTES + (size_t)F32_BQ * BK * 2;    // 20,480 B
constexpr size_t F32_SMEM = 2 * F32_STAGE;                                           // 40,960 B (40 KB)

// Tier 2 (On-the-fly E8h): WARPS=4, MT=2, RR=2 -> BQ=128, 48 KB SMEM (2 CTAs/SM = 16 warps/SM)
constexpr int E8_WARPS = 4;
constexpr int E8_MT = 2;
constexpr int E8_BQ = 16 * E8_MT * E8_WARPS;                                         // 128
constexpr size_t E8_STAGE = (size_t)RR * 2 * KV_BYTES + (size_t)E8_BQ * BK * 2;      // 24,576 B
constexpr size_t E8_SMEM = 2 * E8_STAGE;                                             // 49,152 B (48 KB)

// Tier 3 (Optional A16-PV): WARPS=2, MT=2, RR=2 -> BQ=64, 40 KB SMEM (2 CTAs/SM = 8 warps/SM)
constexpr int A16_WARPS = 2;
constexpr int A16_MT = 2;
constexpr int A16_BQ = 16 * A16_MT * A16_WARPS;                                      // 64
constexpr size_t A16_STAGE = (size_t)RR * 2 * KV_BYTES + (size_t)A16_BQ * BK * 2;    // 20,480 B
constexpr size_t A16_SMEM = 2 * A16_STAGE;                                           // 40,960 B (40 KB)

enum Mode : int { MODE_F32 = 0, MODE_A16 = 1, MODE_E8 = 2 };

// Load-time probe + dynamic SMEM attribute configuration outside CUDA Graph capture.
// Check the device, compiled targets and shared memory limits for each tier.
LF_FG2R64_ADA_NOOP(void warm());

// Fast cached readiness mask (bit 0 = F32, bit 1 = A16, bit 2 = E8). Safe inside CUDA Graph capture
// once warm() has run at model load time; if unprimed and capturing==true, returns 0 cleanly.
LF_FG2R64_ADA_ZERO(int readyMask(bool capturing));

LF_FG2R64_ADA_ACTION(void launchHalf(Mode mode, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream));

LF_FG2R64_ADA_ACTION(void launchBf16(Mode mode, const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream));
}  // namespace fg2r64_ada
#endif
