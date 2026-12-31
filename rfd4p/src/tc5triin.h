#pragma once

#ifndef LF_TC5_RFD4P_TRIIN
#define LF_TC5_RFD4P_TRIIN 0
#endif
#if LF_TC5_RFD4P_TRIIN != 0 && LF_TC5_RFD4P_TRIIN != 1
#error "LF_TC5_RFD4P_TRIIN must be 0 or 1"
#endif

#if LF_TC5_RFD4P_TRIIN
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace rfd4p::tc5triin {

struct Input {
  const half* x;
  const float* mask;
  half *a, *b, *t2;
  size_t pairs, cs;
  const float2* stats;
  unsigned gn, gnp;
};

#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
inline bool ready(const Input&, cudaStream_t) { return false; }
inline bool launch(const Input&, const half*, const float2*, cudaStream_t, cudaError_t& status) {
  status = cudaSuccess;
  return false;
}
#else
bool ready(const Input& p, cudaStream_t stream);
// A false return permits fallback. Once submitted, the caller checks status
// and never issues a second projection, including on a launch error.
bool launch(const Input& p, const half* w, const float2* uv, cudaStream_t stream, cudaError_t& status);
#endif

}  // namespace rfd4p::tc5triin
#endif
