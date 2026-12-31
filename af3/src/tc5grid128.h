// tc5grid128.h - B200 (sm_100a) cta_group::2 C=128 grid-attention input projections (F8+Vt8 and F16).
// Compiled as a dedicated TU (tc5grid128_tu.cu) and opt-out controlled via -DLF_TC5_GRID128=0/1.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "vsmooth_sm100.h"
#include "h90_api.h"

#ifndef LF_TC5_GRID128
#define LF_TC5_GRID128 1
#endif

namespace tc5grid128 {

LF_SM100_FALSE(bool ready());

LF_SM100_ACTION(void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream));

#if defined(LF_BUILD_NO_SM100)
inline void gridInTc2Vt8Launch(const CUtensorMap&, const CUtensorMap&, const CUtensorMap&,
                               const float*, const float*, const half*, const half*,
                               half*, uint8_t*, int, int, int, int, int, int,
                               bool, int, int, bool, const float*,
                               int, cudaStream_t
#if LF_VSMOOTH_SM100
                               , const float* = nullptr
#endif
                               ) {
  std::fprintf(stderr, "%s requires an sm_100a image\n", __func__);
  std::exit(1);
}
#else
void gridInTc2Vt8Launch(const CUtensorMap& mapP, const CUtensorMap& mapO, const CUtensorMap& mapK,
                        const float* lnScale, const float* lnOffset, const half* WqT, const half* WbT,
                        half* bias, uint8_t* vt8, int n, int NK, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream
#if LF_VSMOOTH_SM100
                        , const float* vCorr = nullptr
#endif
                        );
#endif

LF_SM100_ACTION(void gridInTc2F16Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const float* lnScale, const float* lnOffset, const half* WqT, const half* WbT,
                        half* bias, int n, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream));

}  // namespace tc5grid128
