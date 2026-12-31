// ef2trans12.h - Blackwell (sm_120 / sm_121) & Ada (sm_89) single-pass zero-scratch fused C=256 SwiGLU pair transition for cf-ef2.
// Compiles cleanly across all target archs; set -DLF_EF2_TRANS12=0 for 0-diff opt-out (or -DLF_EF2_TRANS89=0 for Ada only).
#pragma once
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
#include <cstdio>
#include <cstdlib>
#endif
#ifndef LF_EF2_TRANS12
#define LF_EF2_TRANS12 1
#endif
#ifndef LF_EF2_TRANS89
#define LF_EF2_TRANS89 1
#endif
#ifndef LF_EF2_TRANS12_H16W1
#define LF_EF2_TRANS12_H16W1 0
#endif
#ifndef LF_EF2_MMA8H_SM89
#define LF_EF2_MMA8H_SM89 0
#endif
#if LF_EF2_MMA8H_SM89 != 0 && LF_EF2_MMA8H_SM89 != 1
#error "LF_EF2_MMA8H_SM89 must be 0 or 1"
#endif
#ifndef LF_EF2_TRANS_W2H_SM89
#define LF_EF2_TRANS_W2H_SM89 0
#endif
#if LF_EF2_TRANS_W2H_SM89 != 0 && LF_EF2_TRANS_W2H_SM89 != 1
#error "LF_EF2_TRANS_W2H_SM89 must be 0 or 1"
#endif
#if LF_EF2_TRANS_W2H_SM89 && !LF_EF2_MMA8H_SM89
#warning "LF_EF2_TRANS_W2H_SM89=1 requires LF_EF2_MMA8H_SM89=1; ignoring"
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace ef2tr12 {
constexpr int C_WIDTH = 256;
constexpr int BM = 64;
constexpr size_t SMEM = 45616;     // Blackwell TMA: 3 * 8192 (W TMA) + 4 * 64 * 64 (sX) + 64 * 64 (sH) + 48 (bar) + 512 (align)
constexpr size_t SMEM_89 = 36864;  // Ada cp.async:  2 * 8192 (W cp.async) + 4 * 64 * 64 (sX) + 64 * 64 (sH)

struct PackedW {
  uint8_t* w1 = nullptr;   // [(I/64)*128][256] e4m3
  uint8_t* w2 = nullptr;   // [256][I] e4m3
  CUtensorMap tmW1{};
  CUtensorMap tmW2{};
  float invS1 = 1.f;
  float invS2 = 1.f;
  int I = 0;
  bool sm89 = false;
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
  bool w2Safe = false;
#endif
};

#if LF_EF2_TRANS12
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool ready(bool = false) { return false; }
inline bool packWeights(const half*, const half*, int,
                        uint8_t*, uint8_t*,
                        PackedW&, unsigned*, cudaStream_t,
                        uint32_t* = nullptr, bool = false,
                        bool* = nullptr
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
                        , bool = false
#endif
                        ) { return false; }
inline void launch(const PackedW&, __nv_bfloat16*,
                   const float*, const float*,
                   size_t, unsigned*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__); std::exit(1); }
#if LF_EF2_TRANS12_H16W1
inline void launchH16W1(const PackedW&, __nv_bfloat16*,
                        const float*, const float*,
                        size_t, unsigned*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__); std::exit(1); }
#endif
#if LF_EF2_MMA8H_SM89
inline void launchH16W1Sm89(const PackedW&, __nv_bfloat16*,
                            const float*, const float*,
                            size_t, unsigned*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__); std::exit(1); }
#endif
#else
bool ready(bool sm89 = false);
// Computes stock-identical per-tensor 448/amax E4M3 packing for W1 [256][2*I] and W2 [I][256] into
// caller-allocated device buffers w1Dst (size (I/64)*128*256) and w2Dst (size 256*I) on packStream.
// Encodes SWIZZLE_64B TMA maps on Blackwell (!sm89), or prepares direct cp.async pointers on Ada (sm89),
// and returns false if non-finite weights or TMA encode failure occurs.
// With w2Safe=true (LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89), a supplied dTmp3 must hold 4 uint32_t words
// (word 3 stores the max K=64 L1 norm), and W2 may use a lower power-of-2 scale than stock 448/amax (invS2 updated).
bool packWeights(const half* dW1, const half* dW2, int I,
                 uint8_t* w1Dst, uint8_t* w2Dst,
                 PackedW& out, unsigned* dOvf, cudaStream_t packStream,
                 uint32_t* dTmp3 = nullptr, bool sm89 = false,
                 bool* outNonFinite = nullptr
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
                 , bool w2Safe = false
#endif
                 );
void launch(const PackedW& pw, __nv_bfloat16* pair,
            const float* lnScale, const float* lnOffset,
            size_t rows, unsigned* dOvf, cudaStream_t stream);
#if LF_EF2_TRANS12_H16W1
void launchH16W1(const PackedW& pw, __nv_bfloat16* pair,
                 const float* lnScale, const float* lnOffset,
                 size_t rows, unsigned* dOvf, cudaStream_t stream);
#endif
#if LF_EF2_MMA8H_SM89
void launchH16W1Sm89(const PackedW& pw, __nv_bfloat16* pair,
                     const float* lnScale, const float* lnOffset,
                     size_t rows, unsigned* dOvf, cudaStream_t stream);
#endif
#endif
#endif
}  // namespace ef2tr12
