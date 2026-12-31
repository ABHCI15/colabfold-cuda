// Volta sm_70 m8n8k4 D=32 gated attention (#1408, CuBeans2).
// All keys participate.
// The half-precision fragments and changed accumulation order can affect rounding.
#pragma once

// 0 disables this kernel. 1 retains the original explicit opt-in.
// 2 selects only the models and mode checked together in V100 round R6.
#ifndef LF_TRI_NATIVE32
#if defined(LF_BUILD_SM70) && LF_BUILD_SM70
#define LF_TRI_NATIVE32 2
#else
#define LF_TRI_NATIVE32 0
#endif
#endif

#if LF_TRI_NATIVE32

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace trinative32 {

static constexpr int D_HEAD = 32;
static constexpr int QB = 64;
static constexpr int QW = 32;
static constexpr int BK = 16;
static constexpr int RR = 2;

#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool ready() { return false; }
inline bool launch(const half*, const half*, int, half*,
                   int, int, size_t, float, const float*, cudaStream_t) { return false; }
#else
// Per-device TLS check: confirms cc == 70, native sm_70 cubin (including multi-arch fatbins)
// with real static SMEM allocated (rejecting lower-PTX empty stubs). Capture-safe (read-only queries).
bool ready();

// Launch D=32 gated attention on contiguous [rows, n, 4*heads*32] qkvg and
// [heads, n, stride] log2-scaled bias -> [rows, n, heads*32] out.
// Returns false without launching on unsupported arch/alignment/args (caller falls back to flashGridHalf<32>).
bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t rows, float scale, const float* qBias, cudaStream_t stream);
#endif

}  // namespace trinative32

#endif  // LF_TRI_NATIVE32
