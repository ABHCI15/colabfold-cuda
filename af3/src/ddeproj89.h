// OpenDDE's trunk projections, RTX 4090. Disable with --define=LF_DDE_PROJ_SM89=0.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#ifndef LF_DDE_PROJ_SM89
#define LF_DDE_PROJ_SM89 1
#endif

#if LF_DDE_PROJ_SM89
namespace ddeproj89 {
constexpr int C = 384, SHARED = 48 * 1024;
cudaError_t probe(bool& enabled);
cudaError_t triangle(const float* pair, const float* sc, const float* of, const half* w, half* work, int n, int np,
                     int live, bool tr, const float* mask, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, half* t2, cudaStream_t stream);
cudaError_t grid(const float* pair, const float* sc, const float* of, const half* w, half* work, int n, int r0,
                 int rows, bool tr, half* out, cudaStream_t stream);
}  // namespace ddeproj89
#endif
