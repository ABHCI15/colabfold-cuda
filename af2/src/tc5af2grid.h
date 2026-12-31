// tc5af2grid.h - Standalone B200 (sm_100a) cta_group::2 C=128 AlphaFold 2 grid-attention input kernels.
//   - af2GridInTc2Vt8K: BF16 pair -> FP16 Q/Gate + E4M3 K + 4-group zero-stall TMA SW64 transposed/permuted Vt8
//                       (eliminates software-emulated f8k::gridIn8K + separate fp8VtK pass in default runs).
//   - af2GridInTc2F16K: BF16 pair -> exact FP16 Q/K/V/Gate + bias (--no-fp8). The host side runs both from 384 residues.
// Compiled as a dedicated TU (af2/src/tc5af2grid_tu.cu); pure-SASS bit-exact opt-out via -DLF_TC5_AF2_GRID=0.
#pragma once
#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
#include <cstdio>
#include <cstdlib>
#endif
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_AF2_GRID
#define LF_TC5_AF2_GRID 1
#endif

namespace tc5af2grid {

#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
inline bool ready() { return false; }
inline void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_100a image\n", __func__); std::exit(1); }
inline bool gridInTc2Vt8Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const CUtensorMap& mapK, const CUtensorMap& mapVt,
                        const float* lnScale, const float* lnOffset,
                        const half* WqT, const half* WbT,
                        half* bias, int n, int NK, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream) { return false; }
inline bool gridInTc2F16Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const float* lnScale, const float* lnOffset,
                        const half* WqT, const half* WbT,
                        half* bias, int n, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream) { return false; }
#else
bool ready();

void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream);

bool gridInTc2Vt8Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const CUtensorMap& mapK, const CUtensorMap& mapVt,
                        const float* lnScale, const float* lnOffset,
                        const half* WqT, const half* WbT,
                        half* bias, int n, int NK, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream);

bool gridInTc2F16Launch(const CUtensorMap& mapP, const CUtensorMap& mapO,
                        const float* lnScale, const float* lnOffset,
                        const half* WqT, const half* WbT,
                        half* bias, int n, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream);
#endif

}  // namespace tc5af2grid
