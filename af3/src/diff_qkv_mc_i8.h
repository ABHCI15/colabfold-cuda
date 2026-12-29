// diff_qkv_mc_i8.h - Thin interface for Evolved Mean-Centered Rademacher-Had256 INT8
// Diffusion QKVg Projection (LF_DIFF_QKV_MC_I8, default OFF, sm_80/86/89).
//
// All device kernels and tuning knobs live in the standalone translation unit
// af3/src/diff_qkv_mc_i8_tu.cu (fast incremental builds; 0 B spills across sm_75..90).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_DIFF_QKV_MC_I8
#define LF_DIFF_QKV_MC_I8 0
#endif

namespace diff_qkv_mc_i8 {

// Returns true iff compiled PTX supports sm_80+ IMMA (false on compute_75-only builds).
bool ready(int cc);

// Returns true iff this device & shape are eligible (cc in {80, 86, 89}, C == 768, N_out mult of 64).
bool eligible(int cc, int ns, int nTok, int C, int N_out, int ldW, int ldY);

// Mode selector compiled inside the TU:
//   0 = OFF (default)
//   1 = Auto-best: Q/K-only slice (2*Wd) alongside AdaLN-fused diffi8 V/G when active (Ampere Hybrid),
//       or full QKVg (4*Wd) when diffi8 QKV is inactive (e.g. Ada sm_89 or krows < 512).
//   2 = Force full QKVg (4*Wd) even when diffi8 Hybrid V/G is available.
int activeMode();

// Packed offline weight buffer sizes (in bytes) for W[C, N_out] (with row stride ldW).
size_t packedWeightBytes(int C, int N_out);
size_t packedScaleBytes(int N_out);

// Transient per-call scratch buffer size (in bytes) for (ns, nTok, C, N_out).
size_t scratchBytes(int ns, int nTok, int C, int N_out);

// One-time offline weight packing: W_half[C, ldW] (columns [0..N_out)) -> RHad256 INT8 W8 + sW.
void packWeight(const half* wHalf, int ldW, int C, int N_out,
                int8_t* w8, float* sW, cudaStream_t stream);

// CUDA-Graph safe, S=1 == S=5 exact runtime execution:
//   Y[rows, ldY] (columns [0..N_out)) = (X - mu_s) W_i8 + mu_s W_fp32.
void run(int cc, const half* X, const half* wHalf, int ldW,
         const int8_t* w8, const float* sW,
         half* Y, int ldY, int ns, int nTok, int C, int N_out,
         unsigned char* work, unsigned* ovf, cudaStream_t stream);

}  // namespace diff_qkv_mc_i8
