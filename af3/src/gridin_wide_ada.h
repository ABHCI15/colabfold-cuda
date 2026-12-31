// gridin_wide_ada.h - Ada Lovelace (sm_89) wide-pair FP8 Grid-Attention Input Projection
// (C in {256, 320, 384, 448, 512}, Wd == C, --approx ONLY, confidence heads excluded).
//
// Dedicated translation unit (gridin_wide_ada_tu.cu) so af3.cu stays untouched and leaving
// LF_GRIDIN_WIDE_ADA=0 restores base SASS 100% bit-exact across every architecture.
//
// Two modes sharing ONE load-time pre-packed E4M3 weight buffer ([4*C/64][C/64][64N][64K],
// HALF the VRAM of concatenated FP16 qkvg~, zero extra persistent concat buffer):
//   1. Compact mode (C in {256, 384}, OpenDDE / Protenix-2 FP8 attention):
//      Single-kernel fused exact-FP32 LN + exact-FP32 mma16816 Bias (with inline stride zero-pad)
//      + per-row/per-col dynamic E4M3 362 TFLOPS mma.m16n8k32.f32.e4m3.e4m3 Q/K/V/G + inline
//      E4M3 K8 & K-permuted VT16 transpose (48.5 KB SMEM -> 2 CTAs/SM, 0 B stack/spills, 0 B extra scratch).
//   2. Full-FP16 QKVG mode (C in {256, 320, 384, 448, 512}, Mol-1 / Chai-1 / 16-bit attention):
//      L2-hot (<=16 MB x8) 2-kernel pipeline: fused LN + exact-FP32 mma16816 Bias -> 128x128x64 ST=2
//      362 TFLOPS mma.m16n8k32.f32.e4m3.e4m3 -> FP16 qkvgOut (eliminates 512-768 MB grid.norm scratch,
//      preserves 100% 16-bit attention precision for Mol-1 and Chai-1).
//
// Compile-time switch (default 1):
//   -DLF_GRIDIN_WIDE_ADA=0 : compiled out (empty TU, 0-instruction SASS diff)
//   -DLF_GRIDIN_WIDE_ADA=1 : on sm_89, --approx, for the widths FoldBench passed (384: OpenDDE; 320 and 448: Mol-1)
//   -DLF_GRIDIN_WIDE_ADA=2 : 256 (Protenix-2 and Chai-1 missed) and 512 (not scored) too
#pragma once
#include "pair16.h"
#ifndef LF_GRIDIN_WIDE_ADA
#define LF_GRIDIN_WIDE_ADA 1
#endif
// Opt-in (default OFF) 660-TOPS INT8 IMMA (s8 x s8 -> s32) path for Ada wide grid-in:
//   0 : OFF (default E4M3 f32.e4m3.e4m3 path, 0-instruction SASS diff)
//   1 : INT8 IMMA for default-ON wide widths (320, 384, 448: Mol-1 / OpenDDE)
//   2 : INT8 IMMA also enables Full-FP16 QKVG for 256 (Protenix-2) and 512 (IntelliFold-2)
#ifndef LF_GRIDIN_WIDE_ADA_I8
#define LF_GRIDIN_WIDE_ADA_I8 0
#endif
#if LF_GRIDIN_WIDE_ADA_I8 < 0 || LF_GRIDIN_WIDE_ADA_I8 > 2
#error "LF_GRIDIN_WIDE_ADA_I8 must be 0, 1, or 2"
#endif

#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "h90_api.h"
#include <cstddef>
#include <cstdint>

namespace gridwa {

constexpr size_t CHUNK_X8_BYTES = 52ull << 20;  // 52 MB (~51% of 100 MB L40 L2: 1 chunk at L=400, L2-hot at L=1000)

constexpr size_t compactSmem(int C) {
  const size_t p12 = 512u + (size_t)64 * (size_t)C * 2u;         // 32.5 KB (256), 48.5 KB (384)
  const size_t p3  = 512u + 3u * 4096u + 4u * 16u * 64u * 2u;    // 20.5 KB
  return p12 > p3 ? p12 : p3;
}

constexpr size_t lnBiasFullSmem(int C) {
  const size_t lw = (C <= 320) ? 4u : 2u;
  return lw * 16u * (size_t)C * 2u;                              // 32/40/24/28/32 KB (2-4 CTAs/SM!)
}

constexpr size_t fullGemmSmem() {
#if LF_GRIDIN_WIDE_ADA_I8
  return 3u * (128u * 64u + 128u * 64u);                         // 48 KB (ST=3, 8 warps, 2 CTAs/SM on 100 KB sm_89)
#else
  return 2u * (128u * 64u + 128u * 64u);                         // 32 KB (ST=2, 4 warps, 2 CTAs/SM)
#endif
}

// Runtime probe: returns true iff this binary carries native sm_89 SASS (CUDA >= 12.4,
// verified via 32-thread probe) and configures dynamic SMEM for all kernels.
LF_SM89_FALSE(bool ready());

// One-time load-time direct 4-weight packer (skips intermediate [C, 4*C] FP16 concat!):
//   Wq [C, C] (tr=1), Wk [C, C] (tr=1), Wv [C, C] (tr=0), Wg [C, C] (tr=1)
//   -> W8 [4*C/64][C/64][64 N][64 K] (E4M3) + colInv [4*C] (FP32).
// Elementwise !isfinite checked strictly before fmaxf; poisons colInv=NaN & W8=0x7F and sets *ovf if non-null.
LF_SM89_ACTION(void packQkvgDirect(int C, const half* Wq, const half* Wk, const half* Wv, const half* Wg,
                    uint8_t* W8, float* colInv, unsigned* ovf, cudaStream_t stream));

// Mode A: Single-kernel fused compact gridIn (C in {256, 384}, OpenDDE / Protenix-2 FP8 attention).
// Writes bias (with inline [n..stride) zero-pad), qgOut[pairs, 2*C], k8[pairs, C], vt8[n, C, nk].
LF_SM89_FALSE(bool launchCompact(int C,
                   const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                   const uint8_t* W8, const float* colInv, const half* Wb, const float* qb,
                   half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                   int n, int heads, int stride, bool tr, bool swap,
                   unsigned* pvOvf, cudaStream_t stream));

// Mode B: L2-hot 2-kernel full-FP16 QKVG gridIn (C in {256, 320, 384, 448, 512}, Mol-1 / Chai-1).
// When bias != nullptr (r0 == 0): emits bias for all n grid-rows (with inline [n..stride) zero-pad)
// and emits qkvgOut for grid-rows [0, rows). When bias == nullptr (r0 > 0): emits qkvgOut for [r0, r0 + rows).
LF_SM89_FALSE(bool launchFull(int C,
                const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                const uint8_t* W8, const float* colInv, const half* Wb, const float* qb,
                uint8_t* x8Scratch, float* rowInvScratch, size_t maxChunkRows,
                half* qkvgOut, half* bias,
                int n, int heads, int stride, int r0, int rows, bool tr, bool swap,
                unsigned* pvOvf, cudaStream_t stream));

}  // namespace gridwa
#endif
