// ef2trans89pc.h - Ada Lovelace (sm_89) per-row/per-channel single-pass zero-scratch C=256 FP8 SwiGLU transition for cf-ef2.
// Opt-in switch (default 0; leaving LF_EF2_TRANS89_PC=0 compiles an empty TU with 0-instruction SASS diff).
#pragma once
#ifndef LF_EF2_TRANS89_PC
#define LF_EF2_TRANS89_PC 0
#endif
#if LF_EF2_TRANS89_PC != 0 && LF_EF2_TRANS89_PC != 1
#error "LF_EF2_TRANS89_PC must be 0 or 1"
#endif

#if LF_EF2_TRANS89_PC
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ef2tr89pc {

constexpr int C_WIDTH = 256;
constexpr int BM = 64;
// Y[4][64][64] (16384) + s0[16384] + s1[16384] = 49152 B (48 KiB -> 2 CTAs/SM on 100 KiB Ada SM).
constexpr size_t SMEM = 49152;

inline constexpr size_t w1Bytes(int I)    { return (size_t)2 * (size_t)I * (size_t)C_WIDTH; }
inline constexpr size_t w1InvCount(int I) { return (size_t)2 * (size_t)I; }
inline constexpr size_t w2Bytes(int I)    { return (size_t)I * (size_t)C_WIDTH; }
inline constexpr size_t w2InvCount()      { return (size_t)C_WIDTH; }

bool ready();
void packWeights(const half* W1, const half* W2,
                 uint8_t* w1_8, float* w1Inv, uint8_t* w2_8, float* w2Inv,
                 int I, unsigned* ovf, cudaStream_t stream);
bool launch(__nv_bfloat16* pair,
            const float* lnScale, const float* lnOffset,
            const uint8_t* w1_8, const float* w1Inv,
            const uint8_t* w2_8, const float* w2Inv,
            size_t rows, int I, unsigned* ovf, cudaStream_t stream);

}  // namespace ef2tr89pc
#endif
