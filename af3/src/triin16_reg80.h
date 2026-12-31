// triin16_reg80.h - Ampere (sm_80..sm_88, 164 KB SMEM) exact 16-bit register-fused
// Triangle Multiplication Input (LN + [proj|gate] + gatingLinear -> bf16 a, b + fp16 t2)
// for wide widths C in {384, 448, 512} on the 16-bit (--no-fp8) path.
//
// Standalone translation unit (af3/src/triin16_reg80_tu.cu) so dev/check_kshard.py sees
// 0 unowned kernels, dev/fastcc caches it independently, and LF_TRIIN16_REG80=0 produces
// a 100% zero-behavior / zero-SASS diff across all architectures.
//
// Compile-time switch (default 0; opt-in via build.sh --define=LF_TRIIN16_REG80=1):
//   -DLF_TRIIN16_REG80=0 : compiled out (empty TU, zero SASS diff)
//   -DLF_TRIIN16_REG80=1 : sm_80 fused 4-warp BM=128 BN=64 BK=32 ST=4 hybrid Reg+SMEM
//                          HMMA.16816.F32 kernel (V1 dedicated 4 KB epi for C=384, 448;
//                          V3 sB-reuse epi for C=512; 68/76/80 KB SMEM -> 2 CTAs/SM),
//                          eliminating standalone tri.lnplane HBM round-trip (-0.6..0.9 GB VRAM).
#pragma once

#ifndef LF_TRIIN16_REG80
#define LF_TRIIN16_REG80 0
#endif
#if LF_TRIIN16_REG80 != 0 && LF_TRIIN16_REG80 != 1
#error "LF_TRIIN16_REG80 must be 0 or 1"
#endif

#if LF_TRIIN16_REG80
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace triin16_reg80 {

__host__ __device__ constexpr bool supportedC(int C) {
  return C == 384 || C == 448 || C == 512;
}

__host__ __device__ constexpr size_t smemBytes(int C) {
  // C=384: 64*384*2 + 4*4096 + 4096 = 69,632 B (68 KB, 2 CTAs/SM on 164 KB sm_80)
  // C=448: 64*448*2 + 4*4096 + 4096 = 77,824 B (76 KB, 2 CTAs/SM on 164 KB sm_80)
  // C=512: 64*512*2 + 4*4096 + 0    = 81,920 B (80 KB, 2 CTAs/SM on 164 KB sm_80, sB epi reuse)
  return (C == 384) ? (size_t)69632u
       : (C == 448) ? (size_t)77824u
       : (C == 512) ? (size_t)81920u
                    : (size_t)0u;
}

__host__ __device__ constexpr size_t packedElems(int C) {
  return (size_t)5 * (size_t)C * (size_t)C;
}

__host__ __device__ constexpr size_t packedBytes(int C) {
  return packedElems(C) * sizeof(half);
}

// Runtime probe + dynamic SMEM configuration (device-indexed atomic cache, warmed before capture,
// ptxVersion in [80, 89) && binaryVersion in [80, cc] && numRegs > 4 + 2-CTA/SM SMEM check).
cudaError_t ready(int C, int cc, cudaStream_t stream, bool& available);

// One-time weight packer: Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> [5*C/64][C/32][64][32] half.
void pack(int C, const half* Wp, const half* Wgate, const half* Wgl,
          half* out, cudaStream_t stream);

// Launches fused 16-bit exact Triangle Input for C in {384, 448, 512}.
// pair has compile-time P16 storage (__nv_bfloat16 when LF_PAIR_FP16=0, half when LF_PAIR_FP16=1).
// Computes live a/b planes [0, products) and all C channels of t2; zeros padding rows in a/b.
void launch(int C, const void* pair, const float* mask,
            const float* sc, const float* of, const half* packedW,
            __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
            int n, int np, size_t cs, int products, cudaStream_t stream);

}  // namespace triin16_reg80
#endif
