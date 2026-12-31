// goutgin8h12.h - Opt-in 0-ULP fused C=128 GridRow Out (go12::gridOutGK) + GridCol In
// (gin8h12::gridIn8hSm12K) + optional 64-token Seer Q/K mean writer on sm_120 --fp8 --approx=2.
// Standalone TU (goutgin8h12_tu.cu); compiles to nothing when LF_GOUT_GIN8H_SM12 == 0.
#pragma once
#ifndef LF_GOUT_GIN8H_SM12
#define LF_GOUT_GIN8H_SM12 0
#endif
// Allow sm_121 when LF_GOUT_GIN8H_SM12 is built. The sm_120 SMS and MIN limits are unchanged.
#ifndef LF_GOUT_GIN8H_SM121
#define LF_GOUT_GIN8H_SM121 0
#endif
#if LF_GOUT_GIN8H_SM121 != 0 && LF_GOUT_GIN8H_SM121 != 1
#error "LF_GOUT_GIN8H_SM121 must be 0 or 1"
#endif
#ifndef LF_GOUT_GIN8H_SM12_MIN
#define LF_GOUT_GIN8H_SM12_MIN 725
#endif
#ifndef LF_GOUT_GIN8H_SM12_SMS
#define LF_GOUT_GIN8H_SM12_SMS 170
#endif
#if LF_GOUT_GIN8H_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "h90_api.h"

namespace goutgin8h12 {

inline constexpr int    C     = 128;
inline constexpr int    NC    = 64;
inline constexpr int    WARPS = 16;
inline constexpr size_t STAGE = (size_t)C * NC * 2;                     // 16,384 B
inline constexpr size_t SMEM  = 2 * STAGE + (size_t)WARPS * 16 * C * 2; // 98,304 B (1 CTA/SM)
static_assert(SMEM == 98304 && SMEM + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");

// Per-device SMEM + sm_120 SASS readiness check (call outside CUDA Graph capture).
LF_SM120_FALSE(bool ready());

// Launch fused GridRow Out (go12::gridOutGK) + GridCol In (gin8h12::gridIn8hSm12K) + optional
// 0-ULP 64-token Seer Q/K mean writer (when seerQ && seerK).
// Tile geometry: 64i x 4j = 256 pairs/CTA (16 warps). Phase 2 maps each 4-warp group to one
// complete (column G, 64-token tile t64) -> zero extra HBM reads, zero atomics, zero extra SMEM.
LF_SM120_FALSE(bool launch(const half* gathered, const half* Wout, const half* WqRow,
            const float* lnScaleRow, const float* lnOffsetRow,
            const float* qbRow, const float* obRow,
            void* pair,
            const float* lnScaleCol, const float* lnOffsetCol,
            const uint8_t* W8Col, const float invCol[3], const half* WbCol,
            half* outQ, uint8_t* k8, uint8_t* vt8, half* bias,
            int n, int heads, int stride, bool swap, unsigned* pvOvf,
            half* seerQ, half* seerK, float seerQs,
            cudaStream_t stream));

}  // namespace goutgin8h12
#endif
