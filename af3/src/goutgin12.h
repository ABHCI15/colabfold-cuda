// goutgin12.h - 0-ULP fused C=128 GridRow Out (go12::gridOutGK) + GridCol In (gp12::gridInPK, LF_GRID_LINES)
// for high-SM Blackwell (sm_120, sms >= 170) plain --fp8 (OpenBind-0, Boltz-2, RoseTTAFold3).
#pragma once
#ifndef LF_GOUT_GIN_SM12
#define LF_GOUT_GIN_SM12 1       // 1: 0-ULP 1-CTA/SM 16x16 fused GridRow Out + GridCol In on sm_120 plain --fp8
#endif
#ifndef LF_GRID_STRIP12
#define LF_GRID_STRIP12 0        // 1: bounded-VRAM 640 B/pair grid.strip12 + bias-only Row->Col fusion on n>=2049 sm_120
#endif
#if LF_GRID_STRIP12 != 0 && LF_GRID_STRIP12 != 1
#error "LF_GRID_STRIP12 must be 0 or 1"
#endif
#ifndef LF_GOUT_GIN_SM12_MIN
#define LF_GOUT_GIN_SM12_MIN 725 // matches LF_GRID_CHAIN_F8_HI_SM12_FROM (pair >= 134 MB > 128 MB L2)
#endif
#ifndef LF_GOUT_GIN_SM12_SMS
#define LF_GOUT_GIN_SM12_SMS 170 // high-SM sm_120 (RTX 5090 170 SMs, RTX PRO 6000 188 SMs)
#endif
#if LF_GOUT_GIN_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "h90_api.h"

namespace goutgin12 {

inline constexpr int    C        = 128;
inline constexpr int    NC       = 64;
inline constexpr int    WARPS    = 16;
inline constexpr size_t STAGE    = (size_t)C * NC * 2;                     // 16,384 B
inline constexpr size_t SMEM     = 2 * STAGE + (size_t)WARPS * 16 * C * 2; // 98,304 B (<= 101,376 B, 1 CTA/SM)
static_assert(SMEM == 98304 && SMEM + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");

// Per-device SMEM + sm_120 SASS readiness check (call outside CUDA Graph capture).
LF_SM120_FALSE(bool ready());

// Launch fused GridRow Out (go12::gridOutGK) + GridCol In (gp12::gridInPK, LF_GRID_LINES).
// Bit-exact 0-ULP to go12::gridOutGK followed by gp12::gridInPK (tr=true, LF_GRID_LINES=1, BF16 pair).
LF_SM120_FALSE(bool launch(const half* gathered, const half* Wout, const half* WqRow,
            const float* lnScaleRow, const float* lnOffsetRow,
            const float* qbRow, const float* obRow,
            void* pair,
            const float* lnScaleCol, const float* lnOffsetCol,
            const half* WqCol, const half* WbCol,
            uint8_t* outQ8, uint8_t* k8, uint8_t* vt8, half* bias,
            int n, int heads, int stride, bool swap, float q8s,
            cudaStream_t stream));

#if LF_GRID_STRIP12
LF_SM120_FALSE(bool readyStrip());

LF_SM120_FALSE(bool launchStrip(const half* gathered, const half* Wout, const half* WqRow,
                 const float* lnScaleRow, const float* lnOffsetRow,
                 const float* qbRow, const float* obRow,
                 void* pair,
                 const float* lnScaleCol, const float* lnOffsetCol,
                 const half* WbCol, half* bias2,
                 int n, int row0, int rows, int heads, int stride, bool swap,
                 cudaStream_t stream));
#endif

}  // namespace goutgin12
#endif
