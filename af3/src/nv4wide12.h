// nv4wide12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) real NVFP4+H16
// (mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3)
// wide-model pair transitions (C in {256, 320, 384, 448, 512}, I > 0 && I % 64 == 0:
// Protenix-2, Mol-1, OpenDDE, OpenDDE-v2, IntelliFold-2, Chai-1).
//
// Separate translation unit (nv4wide12_tu.cu) so af3.cu's unit is untouched and the default
// -DLF_WIDE_NVFP4_SM12=0 restores base origin/faster SASS 100% bit-exact.
//
// Scope control (-DLF_WIDE_NVFP4_SM12=<0|1>):
//   0 : compiled out (default OFF)
//   1 : active ONLY when approxAllowed(2) && fp8Tensor() && (ccOf() == 120 || ccOf() == 121)
#pragma once
#ifndef LF_WIDE_NVFP4_SM12
#define LF_WIDE_NVFP4_SM12 0
#endif

#if LF_WIDE_NVFP4_SM12
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace nv4w12 {

// Dynamic shared-memory budgets (including 512 B runtime base-alignment slack for TMA SWIZZLE_64B):
//   2P_L2  (128x128x128, 4w, ST=3): 49,712 B (<= 50,176 B -> 2 CTAs/SM; all C in {256, 320, 384, 448, 512})
//   1P_256 (BM=128, 8w, NST=3):     52,784 B (1 CTA/SM, 0 scratch VRAM; C=256, I % 128 == 0)
inline constexpr size_t SMEM_2P     = 49712;
inline constexpr size_t SMEM_1P_256 = 52784;

inline constexpr bool supportedC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

// K padded up to 128 elements (64 bytes/row for SWIZZLE_64B TMA); tail 64-elem half-tile is zeroed and skipped.
inline constexpr int padK128(int K) { return (K + 127) & ~127; }

// Shared packed weight sizes (identical format for both 1P and 2P!):
//   w1_4 : [2*I, padK128(C) / 2] bytes (interleaved 32-col W1a/W1b groups, H16 + NVFP4 e2m1)
//   sfW1 : [padK128(C) / 128, 2*I] uint2 (8 ue4m3 bytes per 128 K-elements)
//   w2_4 : [C, padK128(I) / 2] bytes (H16 + NVFP4 e2m1)
//   sfW2 : [padK128(I) / 128, padK128(C)] uint2 (N padded to 128-col TMA tile boundary)
inline constexpr size_t w1Bytes(int C, int I)  { return (size_t)(2 * I) * (size_t)(padK128(C) / 2); }
inline constexpr size_t sf1Count(int C, int I) { return (size_t)(padK128(C) / 128) * (size_t)(2 * I); }
inline constexpr size_t w2Bytes(int C, int I)  { return (size_t)C * (size_t)(padK128(I) / 2); }
inline constexpr size_t sf2Count(int C, int I) { return (size_t)(padK128(I) / 128) * (size_t)padK128(C); }

// Readiness bitmask (never call during CUDA Graph capture):
//   bit 0: 2P L2-chunked engine (all C in {256, 320, 384, 448, 512})
//   bit 1: 1P zero-scratch C=256 engine (I % 128 == 0)
inline constexpr int TWO_PASS_BIT    = 1 << 0;
inline constexpr int ONE_PASS_256_BIT = 1 << 1;

int readyMask();
bool ready();

// One-time H16 + NVFP4 weight packer with KITE pre-fmaxf !isfinite traps into *ovf.
void packWeights(const half* W1, const half* W2,
                 uint8_t* w1_4, uint2* sf1, uint8_t* w2_4, uint2* sf2,
                 int C, int I, unsigned* ovf, cudaStream_t stream);

// Single-pass zero-scratch fused transition for C=256, I % 128 == 0 (supports dst == x and disjoint dst != x).
bool launch1P256(const float* x, float* dst, const float* lnScale, const float* lnOffset,
                 const uint8_t* w1_4, const uint2* sf1, const uint8_t* w2_4, const uint2* sf2,
                 size_t rows, int I, unsigned* ovf, cudaStream_t stream);

// L2-chunked 2-pass fused transition for all C in {256, 320, 384, 448, 512}, I % 64 == 0
// (supports dst == x and disjoint dst != x).
bool launch2P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_4, const uint2* sf1, const uint8_t* w2_4, const uint2* sf2,
              uint8_t* X4, uint2* sfX, uint8_t* G4, uint2* sfG,
              size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream);

}  // namespace nv4w12
#endif
