// gout_trans8h_ada.h - Ada (sm_89) 0-ULP bit-exact fused GridCol Out + PairTransition8h (--fp8 --approx, C=128, BF16 pair).
// Dedicated translation unit (gout_trans8h_ada_tu.cu) so af3.cu's SASS is untouched when compiled off
// (--define=LF_GOUT_TRANS8H_ADA=0).
//
// Geometry: 8 warps (256 threads), 16x8 2D tile = 128 pair rows/block, NC=16, 48 KB SMEM (2 blk/SM = 16 warps/SM),
// 128 registers, 0 B stack/spills. Keeps the intermediate BF16 pair tile Zmid in SMEM [0..32 KB) between GridCol Out
// and PairTransition8h, eliminating 512 MB/call of pair HBM write+read round-trips while remaining 100% 0-ULP
// SHA-256 bit-exact to stock gridOutK (col) + f8k::pairTransition8hK.
#pragma once
#ifndef LF_GOUT_TRANS8H_ADA
#define LF_GOUT_TRANS8H_ADA 1
#endif
#ifndef LF_GOUT_TRANS8H_ADA_SMS
#define LF_GOUT_TRANS8H_ADA_SMS 140      // (at every length: measured on 142 SMs)
#endif
#ifndef LF_GOUT_TRANS8H_ADA_SMS_LONG      // (from 768 tokens: DAYLIT's RTX 4070 Ti, 60 SMs, trunk -3.0 to -4.5%, same bytes; shorter not timed there)
#define LF_GOUT_TRANS8H_ADA_SMS_LONG 60
#endif
#if LF_GOUT_TRANS8H_ADA
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace gout_trans8h_ada {
constexpr size_t SMEM = 49152; // 32 KB Zmid + 2 x 8 KB stages -> 2 blk/SM on sm_89 (101,376 B)

// Verifies native sm_89 SASS (ptxVersion == 89, CUDA >= 12.8 for mma8h) and raises dynamic SMEM.
// Must be called outside CUDA graph capture.
bool ready();

void launch(const half* gathered, const half* Wout, const float* ob,
            float* pair, const float* lnScale, const float* lnOffset,
            const __nv_fp8_e4m3* W1t, const half* W2h,
            int n, size_t r0Chunk, size_t rowsChunk, int I, float s1,
            unsigned* pvOvf, cudaStream_t stream);
}  // namespace gout_trans8h_ada
#endif
