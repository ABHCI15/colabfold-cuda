// BioEmu-2 exact dense Hopper (sm_90a) token attention (H=16, D=48):
//   - Visits EVERY live key individually (zero sparsity approximation).
//   - Uses TMA {48, 64, 1} SW128 K/V + {64, 64, 1} SW128 FP16*LOG2E bias,
//     FP32-accumulating QK WGMMA (m64n64k16.f32.f16.f16), exact FP32 online
//     softmax max/rescale with post-QK masking and masked-V SMEM zeroing,
//     FP32-accumulating PV WGMMA (m64n48k16.f32.f16.f16), and fused fastSigm
//     gating in an L2-friendly grid (samples, Q_groups, heads).
//   - Two forms:
//       R1 (BQ=64,  BK=64, 160 thr, NST=4, MB=2, pipelined PV+QK)
//       R2 (BQ=128, BK=64, 384 thr, setmaxnreg 24/104, NST=3, MB=2, shared K/V)
//
// Default-OFF compile-time opt-in: --define=LF_BE2_DENSE90=1.
// Runtime opt-out when compiled in: BE2_DENSE90=0.
// Optional dispatch trace: BE2_DENSE90_TRACE=1.
#pragma once

#ifndef LF_BE2_DENSE90
#define LF_BE2_DENSE90 0
#endif
#if LF_BE2_DENSE90 != 0 && LF_BE2_DENSE90 != 1
#error "LF_BE2_DENSE90 must be 0 or 1"
#endif

#if LF_BE2_DENSE90
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include "tokattn90_policy.h"

namespace be2_tok90 {

struct TraceStats {
  uint64_t dispatches = 0;
  uint64_t r1Dispatches = 0;
  uint64_t r2Dispatches = 0;
  int lastForm = 0;
  int lastT = 0;
  int lastS = 0;
  int lastH = 0;
};

bool enabled();
bool ready(bool capturing = false);
TraceStats traceStats();
void resetTraceStats();

bool launchToken48(const half* qkvg, const float* qBias, const half* bias16, int biasStride,
                   const int* keyMask, half* out, int T, int H, int S, bool capturing,
                   cudaStream_t stream, int formOverride = 0);

}  // namespace be2_tok90
#endif
