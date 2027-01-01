// af2_msa8_12.h - Blackwell (sm_120a / sm_121a) End-to-End FP8 Main MSA Row + Col Attention for cf-af2.
// Standalone TU (af2_msa8_12_tu.cu): -DLF_AF2_MSA8_12_SM12=0 compiles out with zero SASS diff.
// Strictly gated behind lfmath::allowApprox() (--approx) with active pvOvf sticky fallback.
#pragma once
#ifndef LF_AF2_MSA8_12_SM12
#define LF_AF2_MSA8_12_SM12 0
#endif
#if LF_AF2_MSA8_12_SM12 != 0 && LF_AF2_MSA8_12_SM12 != 1
#error "LF_AF2_MSA8_12_SM12 must be 0 or 1"
#endif
#if LF_AF2_MSA8_12_SM12
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>

namespace af2msa8_12 {
constexpr float O8_SCALE = 4.f;

#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool ready() { return false; }
inline void launchMsaQkvg8(bool, const __nv_bfloat16*, const __nv_fp8_e4m3*, const float*, const float*, float,
                           const __nv_fp8_e4m3*, const float*, float, float, float, float,
                           uint8_t*, uint8_t*, uint8_t*, uint8_t*, int, int, int, cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1);
}
inline bool launchFlash8hMsa(bool, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
                             const half*, int, uint8_t*, int, int, int, size_t, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1);
}
inline void launchOutLn8(int, const uint8_t*, const __nv_fp8_e4m3*, float, const float*, __nv_bfloat16*,
                         const float*, const float*, __nv_fp8_e4m3*, float, int, int, size_t, cudaStream_t) {
  std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1);
}
#else
bool ready();

void launchMsaQkvg8(bool fuseLn,
                    const __nv_bfloat16* m16, const __nv_fp8_e4m3* xn8,
                    const float* lnScale, const float* lnOffset, float xnScale,
                    const __nv_fp8_e4m3* W8, const float* qb,
                    float aQ, float aK, float aV, float aG,
                    uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                    int rows, int n, int NK, cudaStream_t stream);

bool launchFlash8hMsa(bool noBias,
                      const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8, const uint8_t* G8,
                      const half* bias, int biasStride,
                      uint8_t* out8,
                      int n, int NK, int heads, size_t rows,
                      unsigned* pvOvf, cudaStream_t stream);

void launchOutLn8(int transMode,
                  const uint8_t* O8, const __nv_fp8_e4m3* W8, float alpha, const float* ob,
                  __nv_bfloat16* m16, const float* lnScale, const float* lnOffset,
                  __nv_fp8_e4m3* xn8, float xnScale,
                  int N, int L, size_t live, cudaStream_t stream);
#endif

}  // namespace af2msa8_12
#endif
