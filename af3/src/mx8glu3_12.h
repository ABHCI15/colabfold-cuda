// mx8glu3_12.h - Blackwell (sm_120a / sm_121a) 2-CTA/SM 49.7 KB 0-ULP bit-exact fused
// 3-way Up+SwiGLU+MXFP8-Quant kernel for up-gated diffusion FFNs (Boltz-2).
// Rounds intermediate (a, b, u) and gated outputs through FP16 in registers so the fused
// FFN is 0-ULP bit-exact to stock mx8df12(W1) + swigluK<half, true> + mx8df12(W2).
// Opt out at compile time with -DLF_MX8_GLU3_SM12=0 (0 SASS diff vs stock).
#pragma once
#ifndef LF_MX8_GLU3_SM12
#define LF_MX8_GLU3_SM12 1
#endif
#ifndef LF_MX8_GLU3_TILES_SM12
#define LF_MX8_GLU3_TILES_SM12 1   // 1: 2-CTA BM=96/128 ST=2 wave-reducing tiles on sms >= 170 (0: stock BM=64 ST=3)
#endif
#ifndef LF_ADA_MX2_GLU3_SM12
#define LF_ADA_MX2_GLU3_SM12 1     // 1: fuse gatedAddAdaLn -> MXFP8 quant via adamx2_12 for Boltz-2 3-way FFN (0: separate quantF16)
#endif
#if LF_MX8_GLU3_SM12
#include "h90_api.h"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mx8glu3_12 {

// Returns true iff native sm_120a/sm_121a device code is present, TMA encoding is available
// (zero -lcuda), and dynamic SMEM attribute succeeds. Call once outside CUDA graph capture.
LF_SM120_FALSE(bool ready());

// One-time KITE-safe 3-way Up weight packer: W1 [inK, 3*I] -> 96-row blocks [32 a, 32 b, 32 u].
LF_SM120_ACTION(void quantUpSwiglu3W(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np,
                     unsigned* ovf, cudaStream_t stream));

// Multi-CTA 49.7 KB Fused 3-way Up + FP16-exact SwiGLU + Per-32 UE8M0 MXFP8 Quantizer (64x192 ST3):
//   X8[M, K] + sfX -> G8[M, I] e4m3 + sfG[I/128][Mp] uint32 (I%128==0, K%128==0, Mp=(M+127)&~127).
LF_SM120_FALSE(bool launchUpSwiglu3(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                     uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream));

}  // namespace mx8glu3_12
#endif
