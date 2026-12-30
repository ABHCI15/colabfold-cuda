// nv4diff12.h - Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB NVFP4 + H16 Diffusion Suite.
// Separate translation unit (nv4diff12_tu.cu) so default LF_DIFF_NVFP4_SM12=0 is 0-ULP identical to stock.
// Uses native mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
// (1,975 TF peak on RTX 5090 = 1.99x MXFP8) with block-16 Walsh-Hadamard (H16) rotation on weights & activations.
//
// Compile-time switch (-DLF_DIFF_NVFP4_SM12=<0|1>, default 0):
//   0 : compiled out (0-ULP identical to stock)
//   1 : active ONLY under --fp8 --approx=2 (approxAllowed(2) && fp8Tensor()) on sm_120 / sm_121,
//       with automatic late-step 16-bit polishing (low16 = 4.0 A when LF_DIFF_LOW16_LEVEL < 0).
#pragma once
#ifndef LF_DIFF_NVFP4_SM12
#define LF_DIFF_NVFP4_SM12 0
#endif

#if LF_DIFF_NVFP4_SM12
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace nv4df12 {

#if defined(LF_AF3_MAIN_TU)
inline LF_TLS bool MODEL_ON = false;
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
inline bool mode();
inline bool active();
#endif
#endif

inline constexpr float WEIGHT_PRESCALE = 16.0f;
inline constexpr float WEIGHT_INV_PRESCALE = 0.0625f;

// Runtime SASS/TMA/SMEM readiness probe (never call during CUDA Graph capture).
bool ready();

// Online H16 + NVFP4 (e2m1 + ue4m3/16) activation quantizer:
//   src[rows, K] (FP16) -> q4[rows, K/2] (packed e2m1 nibbles), sf[nk128 * rows_pad] (uint2, 8 ue4m3 bytes/row/kb128).
//   Requires K >= 128 && (K % 128) == 0, rows_pad = (rows + 127) & ~127.
void quantF16H16(const half* src, uint8_t* q4, uint2* sf, int rows, int rows_pad, int K,
                 unsigned* ovf, cudaStream_t stream);

// One-time H16 + NVFP4 weight packers (pre-scaled by WEIGHT_PRESCALE = 16.0f):
//   wInOut[inK, ldw] slice [colOff .. colOff + outN) -> w4[outN, inK/2], sfW[nk128 * Np].
void quantWeightH16(const half* wInOut, uint8_t* w4, uint2* sfW, int inK, int outN, int Np,
                    int ldw, int colOff, unsigned* ovf, cudaStream_t stream);

// 2-way SwiGLU Up weight packer: W1[inK, 2*I] -> interleaved 64-row blocks [32 gate, 32 val].
void quantUpSwiglu2WH16(const half* w1, uint8_t* w4, uint2* sfW, int inK, int I, int Np,
                        unsigned* ovf, cudaStream_t stream);

// 3-way SwiGLU Up weight packer (Boltz-2): W1[inK, 3*I] -> interleaved 96-row blocks [32 a, 32 b, 32 u].
void quantUpSwiglu3WH16(const half* w1, uint8_t* w4, uint2* sfW, int inK, int I, int Np,
                        unsigned* ovf, cudaStream_t stream);

// Multi-CTA <= 49.7 KB NVFP4 GEMM: Y[M, ldy] = alpha * WEIGHT_INV_PRESCALE * (x4 @ w4^T).
//   Requires K >= 128 && (K % 128) == 0, N % 16 == 0, ldy % 8 == 0.
bool launchGemm(const uint8_t* x4, const uint2* sfX, const uint8_t* w4, const uint2* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha,
                unsigned* ovf, cudaStream_t stream, bool side = false);

// Fused 2-way Up + SwiGLU + H16 + NVFP4 Quantizer:
//   x4[M, K/2] @ w4[2*I, K/2]^T -> silu(a * invW) * (b * invW) -> H16 + NVFP4 -> G4[M, I/2], sfG[(I/128) * Mp].
bool launchUpSwiglu2(const uint8_t* x4, const uint2* sfX, const uint8_t* w4, const uint2* sfW,
                     uint8_t* G4, uint2* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream);

// Fused 3-way Up + SwiGLU + H16 + NVFP4 Quantizer (Boltz-2):
//   x4[M, K/2] @ w4[3*I, K/2]^T -> ((a * sigm(a) * b) * u) -> H16 + NVFP4 -> G4[M, I/2], sfG[(I/128) * Mp].
bool launchUpSwiglu3(const uint8_t* x4, const uint2* sfX, const uint8_t* w4, const uint2* sfW,
                     uint8_t* G4, uint2* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream);

// Wave-tail heuristic for concurrent Q+K (FP16) / V+G (NVFP4) graph fork on >= 170 SMs.
bool wantQkvFork(int M, int N, int K);

}  // namespace nv4df12
#endif
