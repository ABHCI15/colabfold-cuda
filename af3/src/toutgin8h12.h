// toutgin8h12.h - Opt-in 0-ULP C=128 fused Incoming triOutG8K (direct=true) + Row GridIn
// (gin8h12::gridIn8hSm12K, noGate=true, tr=false, swap=false) + optional 64-token Seer Q/K mean
// writer on sm_120 --fp8 --approx=2.
// Standalone TU (toutgin8h12_tu.cu); compiles to nothing when LF_TOUT_GIN8H_SM12 == 0.
#pragma once
#ifndef LF_TOUT_GIN8H_SM12
#define LF_TOUT_GIN8H_SM12 0
#endif
// On sm_121 this also needs LF_TOUT_GIN8H_SM12 and LF_TRIOUT_G8_SM121 for incoming triOutG8.
#ifndef LF_TOUT_GIN8H_SM121
#define LF_TOUT_GIN8H_SM121 0
#endif
#if LF_TOUT_GIN8H_SM121 != 0 && LF_TOUT_GIN8H_SM121 != 1
#error "LF_TOUT_GIN8H_SM121 must be 0 or 1"
#endif
#ifndef LF_TOUT_GIN8H_SM12_MIN
#define LF_TOUT_GIN8H_SM12_MIN 384
#endif
#ifndef LF_TOUT_GIN8H_SM12_SMS
#define LF_TOUT_GIN8H_SM12_SMS 170
#endif
#if LF_TOUT_GIN8H_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "h90_api.h"

namespace toutgin8h12 {

inline constexpr int    C       = 128;
inline constexpr int    WARPS   = 8;
inline constexpr size_t TOG_WG  = 32768;
inline constexpr size_t TOG_CN  = TOG_WG + 16384;
inline constexpr size_t TOG_PS  = TOG_CN + 1024;
inline constexpr size_t TOG_XS  = TOG_PS + (size_t)WARPS * 4096;
inline constexpr size_t SMEM    = TOG_XS + (size_t)WARPS * 2048;  // 99,328 B (1 CTA/SM on sm_120)
static_assert(SMEM == 99328 && SMEM <= (100 << 10), "fits sm_120 100 KB SMEM");

// Per-device SMEM + sm_120 SASS readiness check (call outside CUDA Graph capture).
LF_SM120_FALSE(bool ready());

// Launch fused incoming triOutG8K (direct=true) + row gin8h12 (noGate=true, tr=false, swap=false)
// + optional 0-ULP 64-token Seer Q/K mean writer (when seerQ && seerK).
// Tile geometry: 8 warps = 2 complete 64-token row tiles/CTA (no row straddling, zero transpose,
// zero global pair re-read between Phase 1 and Phase 2).
LF_SM120_FALSE(bool launch(const __nv_bfloat16* prod,
            const float* cnScale, const float* cnOffset, const half* Wo,
            const float* lnScale, const float* lnOffset,
            const __nv_fp8_e4m3* Wg8, float alphaOut,
            void* pair,
            const float* gLnScale, const float* gLnOffset,
            const uint8_t* W8Row, const float invRow[3], const half* WbRow,
            half* outQ, uint8_t* k8, uint8_t* vt8, half* bias,
            int n, int np, int heads, int stride, unsigned* pvOvf,
            half* seerQ, half* seerK, float seerQs,
            cudaStream_t stream));

}  // namespace toutgin8h12
#endif
