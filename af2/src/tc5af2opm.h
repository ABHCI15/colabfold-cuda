// Opt-in AF2 deep outer product mean on native sm_100a.
#pragma once
#ifndef LF_TC5_AF2_OPM
#define LF_TC5_AF2_OPM 0
#endif

#if LF_TC5_AF2_OPM
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace tc5af2opm {
bool configure(int dev);
void launch(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, const half* w, const float* bias,
            const float* norm, float* pair, int L, int S, int Sp, cudaStream_t stream);
}  // namespace tc5af2opm
#endif
