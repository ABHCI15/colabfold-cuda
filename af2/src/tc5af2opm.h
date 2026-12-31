// Opt-in AF2 deep outer product mean on native sm_100a.
#pragma once
#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
#include <cstdio>
#include <cstdlib>
#endif
#ifndef LF_TC5_AF2_OPM
#define LF_TC5_AF2_OPM 0
#endif

#if LF_TC5_AF2_OPM
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace tc5af2opm {
#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
inline bool configure(int dev) { return false; }
inline void launch(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, const half* w, const float* bias,
            const float* norm, float* pair, int L, int S, int Sp, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_100a image\n", __func__); std::exit(1); }
#else
bool configure(int dev);
void launch(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, const half* w, const float* bias,
            const float* norm, float* pair, int L, int S, int Sp, cudaStream_t stream);
#endif
}  // namespace tc5af2opm
#endif
