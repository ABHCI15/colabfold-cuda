// opm90_af2.h - Hopper (sm_90a) Outer Product Mean accelerators for AlphaFold 2 (Track A3+A4):
//   1. opm8Fused3WgP8K<FUSE_BIAS>:    3-consumer-WG (24 i x 8 j) FP8 fused OPM (m64n256k32.f16 Phase-1 +
//                                     double-buffered sP overlapped m64n128k32.f16 Phase-2 + single-pass epilogue +
//                                     optional fused msaRowAttention lnHeads H=8 pair-bias output).
//   2. opm16Fused3WgAf2K<FUSE_BIAS>:  3-consumer-WG (24 i x 8 j) FP16 fused OPM (m64n256k16.f16 Phase-1 +
//                                     double-buffered sP overlapped m64n128k16.f16 Phase-2 + single-pass epilogue +
//                                     optional fused msaRowAttention lnHeads H=8 pair-bias output).
//   3. opmInAf2K:                     Fused LN(msa) + left/right projection (+ bias + mask + prescale) + transpose
//                                     directly into Lt/Rt (used for Extra MSA C=64).
//
// Opt-out: -DLF_AF2_OPM90=0.
// Adapted from af3/src/opmfused90_tu.cu & af2/src/fast.cuh (Beer-Ware License Rev. 42).
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

#ifndef LF_AF2_OPM90
#define LF_AF2_OPM90 1      // (--approx arithmetic; scored on 81 complexes, four seeds: FASTER.md)
#endif

namespace opm90af2 {

struct OpmBiasFuse {
  bool want = false;
  bool done = false;
  const float* lnS = nullptr;   // feat_2d_norm/scale [128]
  const float* lnO = nullptr;   // feat_2d_norm/offset [128]
  const half* w16 = nullptr;    // paddedFeat2dWeight [128][16] (first 8 cols used)
  half* biasOut = nullptr;      // [8, L, stride] f16 in log2 units
  int L = 0;
  int H = 0;
  int stride = 0;
};

struct Opm3WgParams {
  CUtensorMap tmL;              // Lt [Lp/8 * 256, Sp] u8 or f16, SW128B
  CUtensorMap tmR;              // Rt [Lp * 32, Sp] u8 or f16, SW128B
  CUtensorMap tmW;              // W  [128 n, 1024 k] u8 or f16, SW128B
  __nv_bfloat16* pair;          // [n, n, 128] bf16
  const float* norm;            // [n, n] f32
  const float* bias;            // [128] f32
  unsigned* pvOvf;              // overflow sentinel
  const float* bLnS;            // optional fused msaRowAttention feat_2d_norm/scale [128]
  const float* bLnO;            // optional fused msaRowAttention feat_2d_norm/offset [128]
  const half* bW16;             // optional fused msaRowAttention paddedFeat2dWeight [128][16]
  half* biasOut;                // optional fused [8, n, biasStride] f16
  int n, Sp, nI, nJ, totalTiles, biasStride;
  float down, up;
};

// Separate TU entrypoints (af2/src/opm90_af2_tu.cu).
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_runOpm8_3WgP8(const uint8_t* Lt8, const uint8_t* Rt8, const uint8_t* w8KMajor,
                      const float* bias, const float* norm, float* pair,
                      int n, int Sp, float down, float up,
                      cudaStream_t stream, unsigned* pvOvf,
                      const float* bLnS = nullptr, const float* bLnO = nullptr,
                      const half* bW16 = nullptr, half* biasOut = nullptr, int biasStride = 0) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_runOpm16_3WgAf2(const half* Lt16, const half* Rt16, const half* wKMajor,
                        const float* bias, const float* norm, float* pair,
                        int n, int Sp, float down, float up,
                        cudaStream_t stream, unsigned* pvOvf,
                        const float* bLnS = nullptr, const float* bLnO = nullptr,
                        const half* bW16 = nullptr, half* biasOut = nullptr, int biasStride = 0) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_runOpmInBf16_256(const __nv_bfloat16* msa, const float* lnS, const float* lnO,
                         const half* wl, const half* wr, const float* bl, const float* br,
                         const float* mask, void* Lt, void* Rt,
                         int S, int Sp, int L, int Lp, bool outE8, float scL, float scR,
                         cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void tu_runOpmIn64(const void* msa, bool msaBf16, const float* lnS, const float* lnO,
                   const half* wl, const half* wr, const float* bl, const float* br,
                   const float* mask, void* Lt, void* Rt,
                   int S, int Sp, int L, int Lp, bool outE8, float scL, float scR,
                   cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void tu_runOpm8_3WgP8(const uint8_t* Lt8, const uint8_t* Rt8, const uint8_t* w8KMajor,
                      const float* bias, const float* norm, float* pair,
                      int n, int Sp, float down, float up,
                      cudaStream_t stream, unsigned* pvOvf,
                      const float* bLnS = nullptr, const float* bLnO = nullptr,
                      const half* bW16 = nullptr, half* biasOut = nullptr, int biasStride = 0);

void tu_runOpm16_3WgAf2(const half* Lt16, const half* Rt16, const half* wKMajor,
                        const float* bias, const float* norm, float* pair,
                        int n, int Sp, float down, float up,
                        cudaStream_t stream, unsigned* pvOvf,
                        const float* bLnS = nullptr, const float* bLnO = nullptr,
                        const half* bW16 = nullptr, half* biasOut = nullptr, int biasStride = 0);

void tu_runOpmInBf16_256(const __nv_bfloat16* msa, const float* lnS, const float* lnO,
                         const half* wl, const half* wr, const float* bl, const float* br,
                         const float* mask, void* Lt, void* Rt,
                         int S, int Sp, int L, int Lp, bool outE8, float scL, float scR,
                         cudaStream_t stream);

void tu_runOpmIn64(const void* msa, bool msaBf16, const float* lnS, const float* lnO,
                   const half* wl, const half* wr, const float* bl, const float* br,
                   const float* mask, void* Lt, void* Rt,
                   int S, int Sp, int L, int Lp, bool outE8, float scL, float scR,
                   cudaStream_t stream);
#endif

#if !defined(LF_OPM90AF2_TU)
inline LF_TLS OpmBiasFuse FUSE_BIAS{};

inline bool on() {
  static const bool v = (LF_AF2_OPM90 != 0) && hopperKernels();
  return v;
}
// (H100: -0.7 to -1% of the fold from 500 residues, up to +0.9% at 200 and 400)
constexpr int MIN_L = 480;
inline bool onApprox() {
  return on() && lfmath::allowApprox();
}
#endif

}  // namespace opm90af2
