// af2_pair_ada.h - Ada Lovelace (sm_89) C=128 Pairformer FP8 engine for cf-af2.
//
// Opt-in compile-time flag (default 0; default builds emit an empty TU and stay 100% SASS-invariant):
//   - LF_AF2_PAIR_ADA=0 : off (default until scored on FoldBench)
//   - LF_AF2_PAIR_ADA=1 : enables Ada sm_89 C=128 Pairformer kernels in FP8 mode:
//       1. triOutAdaK (4-CTA/SM VST triangleOut, zero weight repacking, exact FP16 Wout, F8 gate)
//       2. triOutTinAdaK (3-CTA/SM fused Outgoing triangleOut + Incoming triIn8 via swapped TN contraction)
//       3. gridInAdaK (2-CTA/SM Q8 + K8 + coalesced uint4 Vt8 + inline bias, NOGATE — eliminates fp8VtK & fatt.qkvg!)
//       4. flash8AdaK (2-CTA/SM RR=4 Q8 NOGATE exact-FP32-PV attention; faster than FP16-PV on Ada!)
//       5. gridOutGAdaK (Starting TriAttn: persistent 85 KB SMEM resident Wout + E4M3 Wg8 Gate + BF16 residual)
//       6. gridOutGTransAdaK (Ending TriAttn: 2-CTA/SM 49 KB SMEM fused Out+Gate + Pair Transition C=128, I=512)
//
// Reuses existing f8m::weight(...) and f8p::triTiles8(...) (zero new persistent weights, zero custom weight packers,
// zero roomFor()/capturingNow() fallbacks, and skips Pairformer fatt.qkvg allocation by packing Q8+K8 into fatt.kv8).
#pragma once
#if defined(LF_BUILD_NO_SM89) && LF_BUILD_NO_SM89
#include <cstdio>
#include <cstdlib>
#endif

#ifndef LF_AF2_PAIR_ADA
#define LF_AF2_PAIR_ADA 0
#endif

#if LF_AF2_PAIR_ADA
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace af2_pair_ada {

constexpr int C_WIDTH  = 128;
constexpr int HEADS    = 4;
constexpr int HEAD_DIM = 32;
constexpr int TRANS_I  = 512;

constexpr float XN_SCALE  = 16.f;   // matches f8m::XN_SCALE
constexpr float MID_SCALE = 8.f;    // matches f8m::MID_SCALE

constexpr size_t SMEM_TRIOUT         = 20480u;  // 4 CTAs/SM on Ada
constexpr size_t SMEM_TRIOUT_TIN     = 32768u;  // 3 CTAs/SM on Ada
constexpr size_t SMEM_GRID_IN        = 32768u;  // 2 CTAs/SM on Ada
constexpr size_t SMEM_FLASH          = 49152u;  // 2 CTAs/SM on Ada
constexpr size_t SMEM_GRID_OUT       = 84992u;  // 1 persistent CTA/SM on Ada
constexpr size_t SMEM_GRID_OUT_TRANS = 49152u;  // 2 CTAs/SM on Ada

struct TriOutTinParams {
  const __nv_bfloat16* prod;
  const float* cnScale;
  const float* cnOffset;
  const half* Wout;
  const float* ob;
  const __nv_fp8_e4m3* t2Out;
  __nv_bfloat16* pair;
  const float* mask;
  const float* inLnScale;
  const float* inLnOffset;
  const __nv_fp8_e4m3* Wt8In;
  const float* biasIn;
  __nv_fp8_e4m3* aIn;
  __nv_fp8_e4m3* bIn;
  __nv_fp8_e4m3* t2In;
  float alphaIn;
  int L;
  int Lp;
  unsigned* ovf;
};

struct OutTransParams {
  const half* gathered;
  const half* Wout;
  const __nv_fp8_e4m3* Wg8;
  const float* lnScale;
  const float* lnOffset;
  const float* qb;
  const float* ob;
  __nv_bfloat16* pair;
  const float* trLnScale;
  const float* trLnOffset;
  const __nv_fp8_e4m3* W1t;
  const __nv_fp8_e4m3* W2t;
  const float* b1;
  const float* b2;
  float alphaG;
  float s1;
  float s2;
  int n;
  size_t q0;
  size_t rows;
  unsigned* ovf;
};

// Runtime sm_89 capability probe + SMEM attribute setup (uses RelaxedCaptureGuard; primed outside capture).
#if defined(LF_BUILD_NO_SM89) && LF_BUILD_NO_SM89
inline bool ready() { return false; }
inline void launchTriOut(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                  const half* Wout, const __nv_fp8_e4m3* t2, __nv_bfloat16* pair,
                  int L, int Lp, const float* ob, unsigned* ovf, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
inline void launchTriOutTin(const TriOutTinParams& p, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
inline void launchGridIn(const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                  const __nv_fp8_e4m3* W8, float alpha, uint8_t* q8, uint8_t* k8, uint8_t* vt8,
                  int n, int row0, int nRows, bool tr,
                  const __nv_fp8_e4m3* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
                  float q8s, unsigned* ovf, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
inline void launchFlash(const uint8_t* q8, const uint8_t* k8, const uint8_t* vt8,
                 const half* bias, int biasStride, half* out,
                 int n, int NK, int heads, size_t rows, int sw,
                 unsigned* ovf, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
inline void launchGridOutG(const half* gathered, const half* Wout, const __nv_fp8_e4m3* Wg8, float alphaG,
                    const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                    __nv_bfloat16* pair, int n, size_t q0, size_t rows, bool tr,
                    unsigned* ovf, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
inline void launchGridOutGTrans(const OutTransParams& p, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 image\n", __func__); std::exit(1); }
#else
bool ready();

// 1) Standalone 4-CTA/SM VST triangleOut (F8 gate, exact FP16 Wout).
void launchTriOut(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                  const half* Wout, const __nv_fp8_e4m3* t2, __nv_bfloat16* pair,
                  int L, int Lp, const float* ob, unsigned* ovf, cudaStream_t stream);

// 2) Fused 3-CTA/SM Outgoing triangleOut (on swapped TN contraction prod^T) + Incoming triIn8.
void launchTriOutTin(const TriOutTinParams& p, cudaStream_t stream);

// 3) 2-CTA/SM NOGATE GridIn: contiguous Q8 [rows, 128] + K8 [rows, 128] + coalesced uint4 Vt8 + inline bias.
void launchGridIn(const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                  const __nv_fp8_e4m3* W8, float alpha, uint8_t* q8, uint8_t* k8, uint8_t* vt8,
                  int n, int row0, int nRows, bool tr,
                  const __nv_fp8_e4m3* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
                  float q8s, unsigned* ovf, cudaStream_t stream);

// 4) 2-CTA/SM RR=4 Q8 NOGATE exact-FP32-PV FlashAttention (mma8h QK on CUDA 12.8+, mma8f QK on CUDA 12.4).
void launchFlash(const uint8_t* q8, const uint8_t* k8, const uint8_t* vt8,
                 const half* bias, int biasStride, half* out,
                 int n, int NK, int heads, size_t rows, int sw,
                 unsigned* ovf, cudaStream_t stream);

// 5) Persistent 85 KB SMEM resident-Wout + E4M3-Gate GridOut (Starting TriAttn or unfused Ending).
void launchGridOutG(const half* gathered, const half* Wout, const __nv_fp8_e4m3* Wg8, float alphaG,
                    const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                    __nv_bfloat16* pair, int n, size_t q0, size_t rows, bool tr,
                    unsigned* ovf, cudaStream_t stream);

// 6) 2-CTA/SM 49 KB SMEM fused Ending GridOutG + Pair Transition (C=128, I=512, tr=true).
void launchGridOutGTrans(const OutTransParams& p, cudaStream_t stream);
#endif

}  // namespace af2_pair_ada
#endif
