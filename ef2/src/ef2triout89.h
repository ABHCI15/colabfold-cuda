// ef2triout89.h - Ada Lovelace (sm_89) zero-scratch single-pass exact FP32-accum E4M3 C=256 Triangle Output for cf-ef2.
// Opt-in switch (default 0; leaving LF_EF2_TRIOUT89=0 compiles an empty TU with 0-instruction SASS diff).
#pragma once
#if defined(LF_BUILD_NO_SM89) && LF_BUILD_NO_SM89
#include <cstdio>
#include <cstdlib>
#endif
#ifndef LF_EF2_TRIOUT89
#define LF_EF2_TRIOUT89 0
#endif
#if LF_EF2_TRIOUT89 != 0 && LF_EF2_TRIOUT89 != 1
#error "LF_EF2_TRIOUT89 must be 0 or 1"
#endif

#if LF_EF2_TRIOUT89
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ef2triout89 {

constexpr int C_WIDTH = 256;
constexpr size_t SMEM = (size_t)C_WIDTH * 64u * 2u;  // 32,768 B (Ps[256][64] BF16 -> 3 CTAs/SM on 100 KiB Ada SM)

struct RectDesc {
  int i0 = 0;
  int J = 0;
  int j0 = 0;
  size_t size = 0;
  size_t stride = 0;
};

#if defined(LF_BUILD_NO_SM89) && LF_BUILD_NO_SM89
inline bool ready() { return false; }
inline void packWout(const float*, uint8_t*, float*,
                     unsigned*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
inline bool launch(const uint8_t*, const float*,
                   const __nv_bfloat16*, const float*, const float*,
                   const __nv_fp8_e4m3*, __nv_bfloat16*,
                   int, int, RectDesc, unsigned*, cudaStream_t) { return false; }
#else
bool ready();
void packWout(const float* Wout, uint8_t* w8, float* colInv,
              unsigned* ovf, cudaStream_t stream);
bool launch(const uint8_t* w8, const float* colInv,
            const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
            const __nv_fp8_e4m3* t2, __nv_bfloat16* pair,
            int L, int Lp, RectDesc rm, unsigned* ovf, cudaStream_t stream);
#endif

}  // namespace ef2triout89
#endif
