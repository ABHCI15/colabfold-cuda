// af2_opm_ada.h - Ada Lovelace (sm_89) Single-Kernel Fused FP8 Deep Outer Product Mean (O=32, C=128) for cf-af2.
//
// Eliminates intermediate [L, L, 1024] Pm HBM write/read (>850 GB/fold at L=1,000) and chunked cuBLAS + opmOutK
// launches across BOTH Main MSA (S <= 512) and Extra-MSA (S up to 5,120+) deep alignments (S > 128).
//
// Separate translation unit (af2_opm_ada_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_OPM_ADA=0 restores
// stock SASS 100% bit-exact across every architecture.
//
// LF_AF2_OPM_ADA (master switch and sm_89 policy):
//   0 : compiled out (empty TU, 0-instruction SASS diff)
//   1 : active on sm_89 for deep OPM (S > 128, n >= 192, O=32, C=128) in FP8 mode (exact FP32 mma8f, CUDA 12.4+), but not with --approx (af2_msa_ada.h)
//   2 : with --approx too
#pragma once
#ifndef LF_AF2_OPM_ADA
#define LF_AF2_OPM_ADA 2
#endif

// With the master enabled, sm_120a/sm_121a have their own policy:
// 0 = off, 1 = FP8 without --approx, 2 = FP8 with or without --approx.
// MXFP8 (LF_AF2_OPM12) still has first choice in outerProductMean.
#ifndef LF_AF2_OPM_ADA_SM12
#define LF_AF2_OPM_ADA_SM12 0
#endif
#if LF_AF2_OPM_ADA_SM12 < 0 || LF_AF2_OPM_ADA_SM12 > 2
#error "LF_AF2_OPM_ADA_SM12 must be 0, 1 or 2"
#endif

#if LF_AF2_OPM_ADA
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace af2opm89 {

// Shared memory layout for af2OpmFusedAdaK (4 warps / 128 threads, 2 CTAs/SM, BI=8, BJ=4, 32 pairs/CTA):
//   [0 .. 512)       sBias[128]   (FP32 output bias)
//   [512 .. 2560)    sScW[4][128] (FP32 per-(cb, col) W_out scales)
//   [2560 .. 2688)   sScP[32]     (FP32 per-pair P scales for active cb)
//   [2816 .. 39680)  Overlay (36,864 B):
//     Phase 1: sLR (3 stages x (64x64 A + 128x64 B) = 36,864 B)
//     Phase 2: sP  (4 slabs x 32x64 = 8,192 B) + sW (3 stages x 128x64 = 24,576 B) = 32,768 B
//     Epilogue: Ys (4 warps x 32x32 FP32 = 16,384 B)
// 2 CTAs/SM = 79,360 B <= 101,376 B on sm_89 -> hides BAR.SYNC & cp.async latency completely!
inline constexpr size_t ADA_SMEM = 39680;

struct PackedW {
  uint8_t* w8 = nullptr;   // [16 slabs][128 cols][64 k] E4M3 (e-permuted via permE for zero-shuffle sP)
  float* scW = nullptr;    // [4 cb][128 cols] FP32 (NaN on non-finite weight block)
  const half* srcW = nullptr;
};

// Runtime probe: returns true iff this binary carries sm_89 SASS (verified via 32-thread launch-bound probe)
// and configures dynamic SMEM (ADA_SMEM) for both BF16 and FP32 pair instantiations.
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool ready() { return false; }
#else
bool ready();
#endif
#if LF_AF2_OPM_ADA_SM12
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool readySm12(int cc, int dev) { return false; }
#else
bool readySm12(int cc, int dev);
#endif

// Only consume a matching error from an optional probe with a clean entry.
inline bool probeOk(cudaError_t e) {
  if (e == cudaSuccess) return true;
  if ((e == cudaErrorInvalidValue || e == cudaErrorInvalidDeviceFunction ||
       e == cudaErrorNoKernelImageForDevice || e == cudaErrorNotSupported) &&
      cudaPeekAtLastError() == e) (void)cudaGetLastError();
  return false;
}
#endif

// Zero-sync async W_out [1024][128] FP16 -> slab-major E4M3 w8[16][128][64] + per-(cb, col) scW[4][128].
// Checks elementwise !isfinite strictly before fmaxf reduction; sets *ovf=1 and poisons w8=0x7F + scW=NaN
// so cached resident weights propagate NaN on every reuse even with zero activations.
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool packWOut(const half* wOut, uint8_t* w8, float* scW, PackedW& out, unsigned* ovf, cudaStream_t stream) { return false; }
inline bool run(bool pair16, const half* L, const half* R,
         uint8_t* Lt8, uint8_t* Rt8, float* scL, float* scR,
         const PackedW& pw, const float* bias, const float* norm, float* pair,
         int n, int S, unsigned* ovf, cudaStream_t stream) { return false; }
#else
bool packWOut(const half* wOut, uint8_t* w8, float* scW, PackedW& out, unsigned* ovf, cudaStream_t stream);

// Single-kernel fused FP8 OPM (split Lt8/Rt8 and scL/scR buffers so shared scratch reuses existing slots):
//   - Packs L, R [S][n][32] FP16 -> transposed per-row dynamically scaled E4M3 Lt8/Rt8 + scL/scR
//     (single-pass SMEM packer for S <= 512; 2-pass coalesced packer for S > 512)
//   - Launches af2OpmFusedAdaK<PT> (4 warps, 2 CTAs/SM, exact FP32 mma.sync.m16n8k32.f32.e4m3.e4m3.f32 on BOTH stages)
//   - Accumulates (bias + Y) / (1e-3 + norm) [or * invNorm when norm == nullptr] into pair[n, n, 128].
bool run(bool pair16, const half* L, const half* R,
         uint8_t* Lt8, uint8_t* Rt8, float* scL, float* scR,
         const PackedW& pw, const float* bias, const float* norm, float* pair,
         int n, int S, unsigned* ovf, cudaStream_t stream);
#endif

}  // namespace af2opm89
#endif
