// pair_mla.h - Per-block/pass zero-calibration Bilinear MLA / FlashSVD (D_QK=16, D_V=32) for C=128 PairAttn.
//
// On for OpenBind-0 with --no-fp8 --approx on Ada cards of LF_PAIR_MLA_SMS (128) SMs or more, where its FoldBench score passed and its speed was measured.
// With --fp8 --approx it missed: LF_PAIR_MLA_FP8 stays 0. --define=LF_PAIR_MLA=0 leaves it out.
// When LF_PAIR_MLA == 0, pair_mla_tu.cu compiles to an empty TU and af3.cu's SASS is 100% byte-identical to stock.
//
// Fixed deterministic rule:
//   - Treated blocks: Pairformer b24..47, recycle passes >= 1 (240 fresh solves/fold, 480 attention calls).
//   - Zero cross-pass / cross-block / cross-job carry-over: subspace solved fresh on STREAM inside the pass
//     from the current block's pre-tri.in pair activations + static Q/K weights, with Palu Eq. 5 R_16 rotation.
//   - Length gates (untouched stock D=32 with zero extra work below threshold):
//       * 16-bit (--no-fp8 --approx): L >= 800  (toutGin80MlaK + gridIn16MlaK + fg2rl2_DQK16K)
//       * 8-bit  (--approx):          L >= 1000 (gridInP16Q8MlaK + flash8hBfw_DQK16K on 140+-SM Ada)
//   - Memory hygiene: one 3.125 MiB workspace on eligible devices, outside capture.
#pragma once
#ifndef LF_PAIR_MLA
#define LF_PAIR_MLA 1
#endif
#ifndef LF_PAIR_MLA_LATE
#define LF_PAIR_MLA_LATE 1
#endif
#ifndef LF_PAIR_MLA_CONF
#define LF_PAIR_MLA_CONF 1
#endif
#ifndef LF_PAIR_MLA_FP8
#define LF_PAIR_MLA_FP8 0      // 1: with --fp8 --approx too (missed its FoldBench score)
#endif
#ifndef LF_PAIR_MLA_ALL
#define LF_PAIR_MLA_ALL 0      // 1: every model of this shape, not only the scored one
#endif
#ifndef LF_PAIR_MLA_SMS
#define LF_PAIR_MLA_SMS 128    // minimum SM count on sm_89 (140: L40/L40S only; 128: adds RTX 4090)
#endif

#if LF_PAIR_MLA
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include "vsmooth_sm89.h"
#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
#include <cstdio>
#include <cstdlib>
#endif

namespace pair_mla {

constexpr int BLOCK_START      = 24;
constexpr int BLOCK_END        = 48;   // [24, 48) -> b24..47
constexpr int PASS_MIN         = 1;    // pass >= 1 (pass 0 untouched)
constexpr int LATE_PASS_MIN    = 4;    // Zone A: converged passes >= 4 (when LF_PAIR_MLA_LATE=1)
constexpr int LATE_BLOCK_START = 8;    // Zone A: expanded blocks b8..47 (when LF_PAIR_MLA_LATE=1)
constexpr int CONF_BLOCK_START = 0;    // Zone B: confidence blocks b0..3 (when LF_PAIR_MLA_CONF=1)
constexpr int MIN_L16     = 800;  // 16-bit (--no-fp8 --approx) fixed length gate
constexpr int MIN_L8      = 1000; // 8-bit  (--approx) fixed length gate
constexpr int C_PAIR      = 128;
constexpr int N_SAMP      = 4096;
constexpr int SAMP_CTAS   = 64;   // fixed CTA count for deterministic sumU partials
constexpr int DQK         = 16;
constexpr int DV          = 32;
constexpr int NQ_MLA      = 384;  // [Q(64) | K(64) | V(128) | G(128)]

constexpr size_t SMEM_TOUT_GIN_MLA = 32768;                                      // 32 KB (same as toutGin80K)
constexpr size_t SMEM_GRIDIN_MLA   = 49152;                                      // 48 KB (2 CTAs/SM)
constexpr size_t SMEM_FG2R_DQK16   = 2u * (2u * (32 * 16 * 2 + 32 * 32 * 2) + 128 * 32 * 2); // 28,672 B (2 CTAs/SM)
constexpr size_t SMEM_FLASH8_DQK16 = 2u * (128 * 64 * 2 + 8u * (64 * 16 + 64 * 32));         // 81,920 B (80 KB, 1 CTA/SM)

struct Workspace {
  float* dU       = nullptr;  // [N_SAMP, 128]
  float* dSum     = nullptr;  // [SAMP_CTAS, 128] deterministic per-CTA partials
  float* dGraw    = nullptr;  // [128, 128]
  float* dGdir    = nullptr;  // [2, 128, 128]
  float* dW       = nullptr;  // [2, 128, 256] (row & col Q|K in float)
  float* dGW      = nullptr;  // [2, 128, 256]
  float* dGqk     = nullptr;  // [16, 32, 32]
  float* dTqk     = nullptr;  // [16, 32, 16]
  float* dWout    = nullptr;  // [2, 128, 128] (row & col Q'|K' in float)
  half*  dWmlaRow = nullptr;  // [128, 384] packed [Q'(64)|K'(64)|V(128)|G(128)]
  half*  dWmlaCol = nullptr;  // [128, 384] packed [Q'(64)|K'(64)|V(128)|G(128)]
};

#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
inline int readyMask(int) { return 0; }
inline bool solveBlock(const Workspace&, cublasHandle_t, cudaStream_t,
                       const __nv_bfloat16*, int,
                       const float*, const float*, const half*,
                       const float*, const float*, const half*) { return false; }
inline void launchToutGin80Mla(const __nv_bfloat16*, const float*, const float*,
                               const half*, const half*, float*,
                               const float*, const float*,
                               const half*, const half*, const float*,
                               half*, half*,
                               int, int, size_t, int, int, cudaStream_t) {
  std::fprintf(stderr, "Error: pair_mla::launchToutGin80Mla called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchGridIn16Mla(bool, const __nv_bfloat16*, const float*, const float*,
                              const half*, half*, int, int, int, int, bool,
                              const half*, half*, int, int, bool,
                              unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: pair_mla::launchGridIn16Mla called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchFg2r16Mla(const half*, const half*, int, half*,
                            int, int, float, size_t, int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: pair_mla::launchFg2r16Mla called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchGridInP16Q8Mla(const __nv_bfloat16*, const float*, const float*,
                                 const half*, uint8_t*, half*, uint8_t*, uint8_t*,
                                 int, int, int, int, bool,
                                 const half*, half*, int, int, bool,
                                 float, unsigned*, cudaStream_t
#if LF_VSMOOTH_SM89
                                 , const float* = nullptr
#endif
                                 ) {
  std::fprintf(stderr, "Error: pair_mla::launchGridInP16Q8Mla called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchFlash8hBfwMla(const uint8_t*, const half*, const uint8_t*, const uint8_t*,
                                const half*, int, half*,
                                int, int, int, size_t, int, unsigned*, cudaStream_t
#if LF_VSMOOTH_SM89
                                , const float* = nullptr
#endif
                                ) {
  std::fprintf(stderr, "Error: pair_mla::launchFlash8hBfwMla called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#else
// Verify native device code and configure dynamic SMEM attributes. Call outside CUDA Graph capture.
// Returns bitmask: bit 0 = 16-bit path ready, bit 1 = 8-bit sm_89 path ready.
int readyMask(int cc);

// Solve fresh per-block/pass D_QK=16 subspace (with Palu Eq. 5 R_16 rotation) for BOTH row & col directions
// from current bf16 pair [n*n, 128] and pack ws.dWmlaRow & ws.dWmlaCol ([128, 384] half) on `stream`.
// Returns true iff all cuBLAS and CUDA calls succeeded; on false, caller must NOT arm MLA.
bool solveBlock(const Workspace& ws, cublasHandle_t handle, cudaStream_t stream,
                const __nv_bfloat16* pair, int n,
                const float* gamRow, const float* betRow, const half* wqRow512,
                const float* gamCol, const float* betCol, const half* wqCol512);

// 16-bit Path: Fused TriOut(in) + GridRow QKV(384) + Bias (mirrors pairfuse80::toutGin80K, 6 chunks vs 8).
void launchToutGin80Mla(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                        const half* Woutt, const half* t2In, float* pair,
                        const float* gLnScale, const float* gLnOffset,
                        const half* Wq384, const half* Wb, const float* qb,
                        half* qkvgOut384, half* biasOut,
                        int n, int np, size_t cs, int heads, int biasStride, cudaStream_t stream);

// 16-bit Path: Standalone 2-CTA/SM GridIn QKV(384) + Bias (HACC=true under --approx, pvOvf guarded).
void launchGridIn16Mla(bool hacc,
                       const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                       const half* Wq384, half* out384,
                       int n, int row0, int rows, int wRows, bool tr,
                       const half* Wb, half* bias, int heads, int stride, bool swap,
                       unsigned* pvOvf, cudaStream_t stream);

// 16-bit Path: D_QK=16, D_V=32 L2-tiled FP16-accum Flash Attention (BK=32, 2 CTAs/SM, 28 KB SMEM, 0 spills).
// Preserves exact scale = 1/sqrt(32).
void launchFg2r16Mla(const half* qkvg384, const half* bias, int biasStride, half* out,
                     int n, int heads, float scale, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream);

// 8-bit Path (140+-SM Ada sm_89): 2-CTA/SM GridIn Q8(64B) + K8(64B) + VT8(128B) + G16(128H) + Bias (6 chunks vs 8).
void launchGridInP16Q8Mla(const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                          const half* Wq384, uint8_t* q8Out, half* g16Out,
                          uint8_t* k8Out, uint8_t* vt8Out,
                          int n, int row0, int rows, int wRows, bool tr,
                          const half* Wb, half* bias, int heads, int stride, bool swap,
                          float q8s, unsigned* pvOvf, cudaStream_t stream
#if LF_VSMOOTH_SM89
                          , const float* vCorr = nullptr
#endif
                          );

// 8-bit Path (140+-SM Ada sm_89): D_QK=16, D_V=32 Blocked-FW FP8-FP16acc Flash Attention (80 KB SMEM, 0 spills).
void launchFlash8hBfwMla(const uint8_t* q8, const half* g16, const uint8_t* k8, const uint8_t* vt8,
                         const half* bias, int biasStride, half* out,
                         int n, int NK, int heads, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream
#if LF_VSMOOTH_SM89
                         , const float* vCorr = nullptr
#endif
                         );
#endif

}  // namespace pair_mla
#endif
