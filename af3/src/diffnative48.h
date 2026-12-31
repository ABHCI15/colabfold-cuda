// Volta sm_70 m8n8k4 D=48 gated attention (#1372, CuBeans2).
// Full attention with half inputs and float sums. The accumulation order can change rounding.
// See af3/src/bean/diffnative48.bean.
#pragma once

// 0 disables this kernel. 1 retains the original explicit opt-in.
// 2 selects only the models and mode checked together in V100 round R6.
#ifndef LF_DIFF_NATIVE48
#if defined(LF_BUILD_SM70) && LF_BUILD_SM70
#define LF_DIFF_NATIVE48 2
#else
#define LF_DIFF_NATIVE48 0
#endif
#endif

#if LF_DIFF_NATIVE48

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace diffnative48 {

static constexpr int D_HEAD = 48;
static constexpr int QB = 64;
static constexpr int QW = 16;
static constexpr int BK = 16;

#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool ready() { return false; }
inline bool launch(const half*, const half*, int, half*,
                   int, int, size_t, float, const float*, cudaStream_t) { return false; }
#else
// Per-device TLS check: confirms cc == 70, native sm_70 cubin (including multi-arch fatbins)
// with real static SMEM allocated (rejecting lower-PTX empty stubs), and clears sticky CUDA errors.
bool ready();

// Launch 100%-exact D=48 gated attention on contiguous [rows, n, 4*heads*48] qkvg and
// [heads, n, stride] log2-scaled bias -> [rows, n, heads*48] out.
// Returns false without launching on unsupported arch/alignment/args (caller falls back to flashGridHalf<48>).
bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t rows, float scale, const float* qBias, cudaStream_t stream);
#endif

}  // namespace diffnative48

#endif  // LF_DIFF_NATIVE48
