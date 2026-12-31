#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

// (Mol-1 and OpenDDE at --no-fp8 --approx=2: 150 FoldBench complexes, six seeds each, no loss)
#ifndef LF_GOUT16_GLU_WIDE
#define LF_GOUT16_GLU_WIDE 1
#endif

#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
namespace glu90 {
inline void launchPackFusedR3F16(const half*, half*, const half*, half*, int, int, cudaStream_t) {
  std::fprintf(stderr, "Error: glu90::launchPackFusedR3F16 called in build without sm_90a kernels\n");
  std::abort();
}
inline void launchFusedWide16R3TU(int, const CUtensorMap&, const CUtensorMap&,
                                  const __nv_bfloat16*, __nv_bfloat16*,
                                  const float*, const float*, float, float, long long, int, cudaStream_t) {
  std::fprintf(stderr, "Error: glu90::launchFusedWide16R3TU called in build without sm_90a kernels\n");
  std::abort();
}
#if LF_GOUT16_GLU_WIDE
inline void launchPackWoutR3F16(const half*, half*, int, cudaStream_t) {
  std::fprintf(stderr, "Error: glu90::launchPackWoutR3F16 called in build without sm_90a kernels\n");
  std::abort();
}
inline void launchGoutFusedWide16R3TU(int, const CUtensorMap&, const CUtensorMap&, const CUtensorMap&,
                                      const __nv_bfloat16*, __nv_bfloat16*,
                                      const float*, const float*, unsigned*, float, float, long long, int, cudaStream_t) {
  std::fprintf(stderr, "Error: glu90::launchGoutFusedWide16R3TU called in build without sm_90a kernels\n");
  std::abort();
}
#endif
}  // namespace glu90
#else
namespace glu90 {
void launchPackFusedR3F16(const half* W1, half* outW1, const half* W2, half* outW2,
                          int C, int I, cudaStream_t stream);
void launchFusedWide16R3TU(int C, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                           const __nv_bfloat16* x, __nv_bfloat16* dst,
                           const float* gamma, const float* beta,
                           float hsc, float inv2, long long rows, int nt,
                           cudaStream_t stream);
#if LF_GOUT16_GLU_WIDE
void launchPackWoutR3F16(const half* Wout, half* outWout, int C, cudaStream_t stream);
void launchGoutFusedWide16R3TU(int C, const CUtensorMap& tm_wout, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                               const __nv_bfloat16* g16, __nv_bfloat16* dst,
                               const float* gamma, const float* beta,
                               unsigned* pvOvf, float hsc, float inv2, long long rows, int nt,
                               cudaStream_t stream);
#endif
}  // namespace glu90
#endif
