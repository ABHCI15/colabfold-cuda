// gout_trans8h_ada.h - Ada (sm_89) & Blackwell (sm_120 / sm_121) 0-ULP bit-exact fused GridCol Out + PairTransition8h
// (--fp8 --approx, C=128, BF16 pair; on sm_120/sm_121 also fuses go12::GATE_OUT12 gridOutGK + TRANS_HEADS lnHeadsK).
// Dedicated translation unit (gout_trans8h_ada_tu.cu) so af3.cu's SASS is untouched when compiled off
// (--define=LF_GOUT_TRANS8H_ADA=0 / default LF_GOUT_TRANS8H_SM12=0).
//
// Geometry: 8 warps (256 threads), 16x8 2D tile = 128 pair rows/block, NC=16, 48 KB SMEM (2 blk/SM = 16 warps/SM),
// 128 registers, 0 B stack/spills. Keeps the intermediate BF16 pair tile Zmid in SMEM [0..32 KB) between GridCol Out
// and PairTransition8h, eliminating 512+ MB/call of pair HBM write+read round-trips while remaining 100% 0-ULP
// SHA-256 bit-exact to stock gridOutGK/gridOutK (col) + f8k::pairTransition8hK (+ lnHeadsK<128,16>).
#pragma once
#ifndef LF_GOUT_TRANS8H_ADA
#define LF_GOUT_TRANS8H_ADA 1
#endif
#ifndef LF_GOUT_TRANS8H_ADA_SMS
#define LF_GOUT_TRANS8H_ADA_SMS 34       // (measured on 142 SMs, RTX 4070 Ti 60 SMs, L4 58 SMs, and RTX 4060 Ti 34 SMs: 0-ULP bit-exact, trunk -6%..-8% w/ HEADS_ADA=1)
#endif
#ifndef LF_GOUT_TRANS8H_SM12
#define LF_GOUT_TRANS8H_SM12 1   // RTX PRO 6000, same bytes: OpenBind-0 trunk -1.6 to -4.9%, whole folds -1.1 to -2.2%
#endif
#ifndef LF_GOUT_TRANS8H_SM12_SMS
#define LF_GOUT_TRANS8H_SM12_SMS 0
#endif
#ifndef LF_GOUT_TRANS8H_SM12_MIN
#define LF_GOUT_TRANS8H_SM12_MIN 1
#endif
#ifndef LF_GOUT_TRANS8H_HEADS_SM12
#define LF_GOUT_TRANS8H_HEADS_SM12 1     // 1: also fuse NH=16 TRANS_HEADS (lnHeadsK<128,16>) epilogue off Z_new in SMEM
#endif
#ifndef LF_GOUT_TRANS8H_HEADS_ADA
#define LF_GOUT_TRANS8H_HEADS_ADA 1      // 1: also fuse NH=16 TRANS_HEADS (lnHeadsK<128,16>) on Ada sm_89 off Z_new in SMEM
#endif
#if LF_GOUT_TRANS8H_HEADS_ADA < 0 || LF_GOUT_TRANS8H_HEADS_ADA > 1
#error "LF_GOUT_TRANS8H_HEADS_ADA must be 0 or 1"
#endif
#if LF_GOUT_TRANS8H_ADA || LF_GOUT_TRANS8H_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "h90_api.h"

namespace gout_trans8h_ada {
constexpr size_t SMEM = 49152; // 32 KB Zmid + 2 x 8 KB stages -> 2 blk/SM on sm_89 & sm_120/sm_121 (101,376 B)

#if LF_GOUT_TRANS8H_ADA
// Verifies native sm_89 SASS (ptxVersion == 89, CUDA >= 12.8 for mma8h) and raises dynamic SMEM.
// Must be called outside CUDA graph capture.
LF_SM89_120_FALSE(bool ready());

#if defined(LF_BUILD_NO_SM89_120)
inline void launch(const half*, const half*, const float*,
                   float*, const float*, const float*,
                   const __nv_fp8_e4m3*, const half*,
                   int, size_t, size_t, int, float, unsigned*,
#if LF_GOUT_TRANS8H_HEADS_ADA
                   const float*, const float*, const half*, float*,
#endif
                   cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__);
  std::exit(1);
}
#else
void launch(const half* gathered, const half* Wout, const float* ob,
            float* pair, const float* lnScale, const float* lnOffset,
            const __nv_fp8_e4m3* W1t, const half* W2h,
            int n, size_t r0Chunk, size_t rowsChunk, int I, float s1,
            unsigned* pvOvf,
#if LF_GOUT_TRANS8H_HEADS_ADA
            const float* hScale, const float* hOffset, const half* Wh, float* hOut,
#endif
            cudaStream_t stream);
#endif
#endif

#if LF_GOUT_TRANS8H_SM12
// Verifies native sm_120 / sm_121 SASS (ptxVersion in {120, 121}, CUDA >= 12.8) and raises dynamic SMEM on all 4 forms.
// Must be called outside CUDA graph capture.
LF_SM89_120_FALSE(bool readySm12());

LF_SM89_120_ACTION(void launchSm12(bool makeGate,
                const half* gathered, const half* Wout, const float* ob,
                const half* Wq, const float* goGamma, const float* goBeta, const float* qb,
                float* pair, const float* lnScale, const float* lnOffset,
                const __nv_fp8_e4m3* W1t, const half* W2h,
                int n, size_t r0Chunk, size_t rowsChunk, int I, float s1,
                unsigned* pvOvf,
                const float* hScale, const float* hOffset, const half* Wh, float* hOut,
                cudaStream_t stream));
#endif
}  // namespace gout_trans8h_ada
#endif
