// diff_ada_fp8.h - Ada Lovelace (sm_89) exact FP32-accum E4M3 diffusion token-transformer GEMM & fused SwiGLU engine.
//
// Opt-in compile-time flag (default 0; default builds emit an empty TU and stay 100% SASS-invariant):
//   - LF_DIFF_ADA_FP8=0 : off (default until scored on FoldBench)
//   - LF_DIFF_ADA_FP8=1 : default --fp8 mode (!allowApprox): Hybrid FP16 Q/K + exact FP32-accum E4M3 V/G, Out,
//                         and fused Up+SwiGLU (2-branch & Boltz-2 3-branch) -> block-32 E4M3 -> Down
//                         (--approx is untouched and continues using cuBLASLt fastAccum diffE8Lt)
//
// Precision & safety contract (matches FoldBench-passed Ampere #597 & Blackwell mx8df2):
//   - Q & K stay exact FP16 (CUBLAS_COMPUTE_32F); V/G, Out, Up+SwiGLU, Down use exact FP32-accum
//     mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (native on both CUDA 12.4 and CUDA 12.8).
//   - Exact FP32 per-row dynamic E4M3 activation scaling (V/G, Out, Up), exact FP32 block-32 dynamic E4M3
//     activation scaling between fused Up+SwiGLU and Down (eliminating wide[M,2I/3I], swigluK, gated[M,I] FP16,
//     and quantRow(gated)), and per-column static FP32 weight scaling.
//   - Pre-fmaxf bitwise !isfinite traps on weights/inputs/intermediates and post-pack FP16 finiteness checks
//     wired into pvOvf.
#pragma once

#ifndef LF_DIFF_ADA_FP8
#define LF_DIFF_ADA_FP8 0
#endif

#if LF_DIFF_ADA_FP8
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace diff_ada_fp8 {

// Runtime capability probe (checks sm_89 ptxVersion == 89; never call during CUDA graph capture).
bool ready();

// One-time weight packers with pre-fmaxf bitwise !isfinite traps wired to *ovf.
// packLinear:      W [K, N] -> w8 [N, K] + wSc [N]
// packLinearSlice: W [K, ldW] cols [colOff .. colOff + N) -> w8 [N, K] + wSc [N]
// packUp2:         W1 [C, 2*I] -> w8 [2*I, C] + wSc [2*I] (128-row [32a,32b,32a,32b] tiles)
// packUp3:         W1 [C, 3*I] -> w8 [3*I, C] + wSc [3*I] (96-row [32a,32b,32u] tiles for Boltz-2)
void packLinear(const half* W, uint8_t* w8, float* wSc, int K, int N, unsigned* ovf, cudaStream_t stream);
void packLinearSlice(const half* W, uint8_t* w8, float* wSc, int K, int ldW, int colOff, int N,
                     unsigned* ovf, cudaStream_t stream);
void packUp2(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream);
void packUp3(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream);

// Vectorized 1-warp/row FP16 -> per-row dynamic E4M3 quantizer with pre-fmaxf !isfinite trap.
void quantRow(const half* x, uint8_t* x8, float* xSc, int rows, int K, unsigned* ovf, cudaStream_t stream);

// Exact FP32-accum E4M3 GEMM: out [rows, N] (row stride ldy) = alpha * (a8 * aSc) @ (w8 * wSc)^T.
// block32A == false: aSc is per-row [rows].
// block32A == true : aSc is block-32 [K/32][rows] (produced directly by launchUpSwiglu2/3).
bool launchGemm(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                half* out, int rows, int K, int N, int ldy, float alpha, bool block32A,
                int sms, unsigned* ovf, cudaStream_t stream);

// Fused 2-branch SwiGLU Up: g8 [rows, I] + gSc [I/32][rows] = quant_blk32(silu(X W1a) * (X W1b)).
bool launchUpSwiglu2(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                     uint8_t* g8, float* gSc, int rows, int C, int I,
                     int sms, unsigned* ovf, cudaStream_t stream);

// Fused 3-branch SwiGLU Up (Boltz-2): g8 [rows, I] + gSc [I/32][rows] = quant_blk32(silu(X Wa) * (X Wb) * (X Wu)).
bool launchUpSwiglu3(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                     uint8_t* g8, float* gSc, int rows, int C, int I,
                     int sms, unsigned* ovf, cudaStream_t stream);

}  // namespace diff_ada_fp8
#endif
