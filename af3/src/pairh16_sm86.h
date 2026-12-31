// pairh16_sm86.h - CuBeans-evolved sm_86/sm_89 Cauchy-Schwarz HMMA.16816.F16 Pairformer Bridges (C=128).
//
// Standalone translation unit (pairh16_sm86_tu.cu), gated strictly behind compile-time
// LF_PAIRH16_SM86 (default 0: compiled out, 0-byte diff when off).
// Bean v0.5.3 spec: af3/src/bean/pairh16_sm86.bean
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
#include <cstdio>
#include <cstdlib>
#endif

#ifndef LF_PAIRH16_SM86
#define LF_PAIRH16_SM86 0
#endif

#if (LF_PAIRH16_SM86) != 0 && (LF_PAIRH16_SM86) != 1
#error "LF_PAIRH16_SM86 must be 0 or 1"
#endif

// With LF_PAIRH16_SM86=1, add 1 GeForce sm_89, 2 GeForce sm_120,
// 4 sm_121, 8 other sm_89/120 devices (for controlled comparisons).
#ifndef LF_PAIRH16_SM86_EXT
#define LF_PAIRH16_SM86_EXT 0
#endif
#if (LF_PAIRH16_SM86_EXT) < 0 || (LF_PAIRH16_SM86_EXT) > 15
#error "LF_PAIRH16_SM86_EXT must be in [0, 15]"
#endif

namespace pairh16_sm86 {

constexpr int C128 = 128;
constexpr size_t TRIIN_WT_ELEMS = (size_t)5 * C128 * C128; // 81,920 halves
constexpr size_t TRIIN_SC_ELEMS = (size_t)5 * C128;        // 640 floats
constexpr size_t WOUT_WT_ELEMS  = (size_t)C128 * C128;     // 16,384 halves ([4][128][32])
constexpr size_t WOUT_SC_ELEMS  = (size_t)C128;            // 128 floats
constexpr size_t WQ_WT_ELEMS    = (size_t)C128 * 512;      // 65,536 halves ([128][512])
constexpr size_t WQ_SC_ELEMS    = (size_t)512;             // 512 floats

#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
inline bool ready(int, bool = false) { return false; }
inline bool readyGoutGin(int, bool = false) { return false; }
inline void packTriIn(const half*, const half*, const half*, const float*, const float*,
                      half*, float*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::packTriIn called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void packWout(const half*, const float*, const float*, half*, float*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::packWout called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void packWq(const half*, const float*, const float*, half*, float*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::packWq called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchTriInBf16(bool, const float*, const float*, const float*, const float*,
                            const half*, const float*, __nv_bfloat16*, __nv_bfloat16*, half*,
                            int, int, size_t, int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::launchTriInBf16 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchToutTin(const __nv_bfloat16*, const float*, const float*, const half*, const float*,
                          half*, float*, const float*, const float*, const float*,
                          const half*, const float*, __nv_bfloat16*, __nv_bfloat16*,
                          int, int, size_t, int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::launchToutTin called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#if LF_PAIRH16_SM86 && LF_PAIRH16_SM86_EXT
inline void launchToutTinWide(const __nv_bfloat16*, const float*, const float*,
                              const half*, half*, float*, const float*,
                              const float*, const float*, const half*,
                              __nv_bfloat16*, __nv_bfloat16*,
                              int, int, size_t, int, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::launchToutTinWide called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
inline void launchToutGin(const __nv_bfloat16*, const float*, const float*, const half*, const float*,
                          const half*, float*, const float*, const float*, const half*, const float*,
                          const half*, const float*, half*, half*,
                          int, int, size_t, int, int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::launchToutGin called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchGoutGin(const half*, const half*, const float*, float*,
                          const float*, const float*, const half*, const float*,
                          const half*, const float*, half*, half*,
                          int, int, int, bool, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: pairh16_sm86::launchGoutGin called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#else
// Both queries check all four bridges and their packers. On added targets
// only explicit calls use H16; AF3 keeps FP32 accumulators on the wide path.
// Readiness is cached per device ordinal; during capture, uncached devices fail closed without probing.
bool ready(int cc, bool capturing = false);
bool readyGoutGin(int cc, bool capturing = false);

// Cauchy-Schwarz weight packers (invoked once per weight set outside CUDA Graph capture).
void packTriIn(const half* Wp, const half* Wgate, const half* Wg,
               const float* lnS, const float* lnO,
               half* wtSc, float* colUnsc, cudaStream_t stream);

void packWout(const half* Wout, const float* cnScale, const float* cnOffset,
              half* woutSc, float* colUnsc, cudaStream_t stream);

void packWq(const half* Wq, const float* gLnScale, const float* gLnOffset,
            half* wqSc, float* colUnsc, cudaStream_t stream);

// 1. Standalone TriIn (C=128, CuBeans-evolved 4-warp R=64 4-CTA/SM schedule, 20 KB SMEM)
void launchTriInBf16(bool pair16, const float* pair, const float* mask,
                     const float* lnScale, const float* lnOffset,
                     const half* wtSc, const float* colUnsc,
                     __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                     int n, int np, size_t cs, int ab1,
                     unsigned* ovf, cudaStream_t stream);

// 2. Fused TriOut(out) + TriIn(in) (C=128 PAIR16, 8-warp R=128 2-CTA/SM, Phase1+Phase2 HMMA.F16)
void launchToutTin(const __nv_bfloat16* prod,
                   const float* cnScale, const float* cnOffset,
                   const half* woutSc, const float* scOut,
                   half* t2, float* pair, const float* mask,
                   const float* inLnScale, const float* inLnOffset,
                   const half* wtInSc, const float* scIn,
                   __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                   int n, int np, size_t cs, int abLim,
                   unsigned* ovf, cudaStream_t stream);

#if LF_PAIRH16_SM86 && LF_PAIRH16_SM86_EXT
// Only for ready() on an added target. Pass unscaled 32- and 16-column tiles.
void launchToutTinWide(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                       const half* wout, half* t2, float* pair, const float* mask,
                       const float* inLnScale, const float* inLnOffset, const half* wtIn,
                       __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                       int n, int np, size_t cs, int abLim, cudaStream_t stream);
#endif

// 3. Fused TriOut(in) + GridRow In (+bias) (C=128 PAIR16, 8-warp R=128 2-CTA/SM, Phase1+Phase2 Wq HMMA.F16)
void launchToutGin(const __nv_bfloat16* prod,
                   const float* cnScale, const float* cnOffset,
                   const half* woutSc, const float* scOut,
                   const half* t2In, float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* wqSc, const float* scQ,
                   const half* Wb, const float* qb,
                   half* qkvgOut, half* biasOut,
                   int n, int np, size_t cs, int heads, int biasStride,
                   unsigned* ovf, cudaStream_t stream);

// 4. Fused GridRow Out + GridCol In (+bias) (C=128 PAIR16, 8-warp 16x8 2-CTA/SM, Phase2 Wq HMMA.F16)
void launchGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                   float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* wqColSc, const float* scQCol,
                   const half* WbCol, const float* qbCol,
                   half* qkvgCol, half* biasCol,
                   int n, int heads, int biasStride, bool swapBias,
                   unsigned* ovf, cudaStream_t stream);
#endif

}  // namespace pairh16_sm86
