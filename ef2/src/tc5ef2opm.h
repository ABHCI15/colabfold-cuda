// Opt-in output projection of the full ESMFold2 MSA encoder.
#pragma once
#ifndef LF_TC5_EF2_OPM
#define LF_TC5_EF2_OPM 0
#endif
// Only a complete 0 or 1 token expands to two arguments. Never evaluate
// the supplied text as an expression with unknown identifiers set to zero.
#define LF_OPM_TOKEN_0_OK unused, 1
#define LF_OPM_TOKEN_1_OK unused, 1
#define LF_OPM_TOKEN_I(x) LF_OPM_TOKEN_##x##_OK
#define LF_OPM_TOKEN(x) LF_OPM_TOKEN_I(x)
#define LF_OPM_SECOND(a, b, ...) b
#define LF_OPM_VALID(...) LF_OPM_SECOND(__VA_ARGS__, 0, 0)
#if !LF_OPM_VALID(LF_OPM_TOKEN(LF_TC5_EF2_OPM))
#error "LF_TC5_EF2_OPM must be 0 or 1"
#endif
#undef LF_OPM_VALID
#undef LF_OPM_SECOND
#undef LF_OPM_TOKEN
#undef LF_OPM_TOKEN_I
#undef LF_OPM_TOKEN_1_OK
#undef LF_OPM_TOKEN_0_OK

#if LF_TC5_EF2_OPM
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <map>
#include <tuple>

namespace tc5ef2opm {
using Cache = std::map<std::tuple<int, cudaStream_t, const half*>, CUtensorMap>;
const CUtensorMap* prepare(Cache& cache, const half* P, const half* W, const float* bias, const float* count,
                           const __nv_bfloat16* base, __nv_bfloat16* pair, int S, int T, int C, int Hh, int Bi,
                           cudaStream_t stream);
cudaError_t launch(const CUtensorMap& w, const half* P, const float* bias, const float* count,
                   const __nv_bfloat16* base, __nv_bfloat16* pair, int bi, int T, float scale, cudaStream_t stream);
}  // namespace tc5ef2opm
#endif
