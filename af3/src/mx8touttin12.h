// mx8touttin12.h - Blackwell (sm_120a) 0-ULP bit-exact fused MXFP8 wide Triangle Outgoing Output + Incoming Input
// (C in {320, 448}, T2=half, P16 pair). Eliminates the strided pair HBM re-read between outgoing triangleOut and
// incoming triangleIn (and eliminates 2-pass x8/sfX scratch traffic on C=448) via swapped outgoing triContractTN
// and in-place t2 reuse (zero extra scratch VRAM, reuses mx8to12 and mx8ti12 packed weights).
//
// Scope control:
//   -DLF_MXFP8_TOUT_TIN_SM12=0 : compiled out (default OFF pending Linux whole-fold ABBA; pure-SASS opt-out)
//   -DLF_MXFP8_TOUT_TIN_SM12=1 : active on sm_120a plain --fp8 / --fp8 --approx for C in {320, 448}
#pragma once
#include "mx8triout12.h"
#include "mx8triin12.h"

#ifndef LF_MXFP8_TOUT_TIN_SM12
#define LF_MXFP8_TOUT_TIN_SM12 0
#endif
#if LF_MX8TRI_LIVE_SM12 && LF_MXFP8_TOUT_TIN_SM12
#error "LF_MXFP8_TOUT_TIN_SM12's joined kernel reads every product plane; LF_MX8TRI_LIVE_SM12 leaves the dead ones unwritten"
#endif
#ifndef LF_MXFP8_TOUT_TIN_SM12_MIN
#define LF_MXFP8_TOUT_TIN_SM12_MIN 600
#endif
#ifndef LF_MXFP8_TOUT_TIN_SM12_MIN_448
#define LF_MXFP8_TOUT_TIN_SM12_MIN_448 400
#endif

#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
#include "h90_api.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mx8tt12 {

constexpr int widthBit(int C) { return C == 320 ? 1 : (C == 448 ? 2 : 0); }

constexpr size_t smemBytes(int C) {
  const size_t phase2 = (size_t)3 * 128u * 64u + (size_t)(C / 64) * 128u * 64u;
  const size_t phase1 = (size_t)C * 64u * 2u;
  return 512u + (phase2 > phase1 ? phase2 : phase1) + 12u * 8u;
}

// Returns bitmask of widthBit(C) ready on the current device (sm_120a/sm_121a SASS verified via binaryVersion,
// ptxVersion >= 120, numRegs > 4, sharedSizeBytes + smem <= maxSmem, occupancy >= 1, mutex-protected SMEM attr).
LF_SM120_ZERO(int readyMask());

// Launches 0-ULP bit-exact fused outgoing-triOut + incoming-triIn (BM=128, BN2=128, ST1=3, ST2=3):
//   - C=320: 16 warps (8x2 Phase 1 -> 4x4 Phase 2), 66,144 B SMEM, 0 B stack / 0 B spills
//   - C=448:  8 warps (8x1 Phase 1 -> 4x2 Phase 2), 82,528 B SMEM, 0 B stack / 0 B spills
// prodT is the transposed outgoing product prodT[k][j * Lp + i] == prod[k][i * Lp + j] produced by swapped triContractTN.
// pair is updated in-place; t2 is read (outgoing gate) then overwritten in-place (incoming gate); a8/b8 written in-place.
LF_SM120_FALSE(bool launch(int C,
            const CUtensorMap* tmWout, const CUtensorMap* tmWin,
            const uint4* sfWout, const __nv_bfloat16* prodT,
            const float* cnScale, const float* cnOffset,
            void* pair, const float* mask,
            const float* lnScaleIn, const float* lnOffsetIn,
            const uint16_t* sfWin,
            __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
            int L, int Lp, size_t cs, int Kout, int liveAbIn,
            unsigned* ovf, cudaStream_t stream));

}  // namespace mx8tt12
#endif
