// trinative32.h - 100%-Exact Zero-Retile Native-d8 Volta sm_70 m8n8k4 D=32 Gated Attention.
//
// Formal spec: af3/src/bean/trinative32.bean
//
// Default OFF (LF_TRI_NATIVE32=0 -> 0-byte diff). Pure exact FP16-input FP32-accumulated
// FlashAttention-2 replacing flashGrid2R<32> on Volta sm_70 (zero sparsity, zero approximation,
// zero extra VRAM, arbitrary N >= 1, arbitrary heads >= 1, arbitrary rows >= 1).
// Separate translation unit (trinative32_tu.cu); zero getenv(), zero raw exit(), zero dynamic libcuda.
//
// Compile-time switch (pass via build.sh --define=LF_TRI_NATIVE32=1):
//   LF_TRI_NATIVE32 : 1 enables Volta sm_70 Zero-Retile Native-d8 D=32 attention, 0 compiled out (default 0)
#pragma once

#ifndef LF_TRI_NATIVE32
#define LF_TRI_NATIVE32 0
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

// Per-device TLS check: confirms cc == 70, native sm_70 cubin (including multi-arch fatbins)
// with real static SMEM allocated (rejecting lower-PTX empty stubs). Capture-safe (read-only queries).
bool ready();

// Launch 100%-exact D=32 gated attention on contiguous [rows, n, 4*heads*32] qkvg and
// [heads, n, stride] log2-scaled bias -> [rows, n, heads*32] out.
// Returns false without launching on unsupported arch/alignment/args (caller falls back to flashGridHalf<32>).
bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t rows, float scale, const float* qBias, cudaStream_t stream);

}  // namespace trinative32

#endif  // LF_TRI_NATIVE32
