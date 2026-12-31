#pragma once

#ifndef LF_TC5_RFD4P_PAIRTR
#define LF_TC5_RFD4P_PAIRTR 0
#endif
// Unknown identifiers in an integer #if expression would otherwise select zero.
#define LF_PAIRTR_VALID_0_END 1
#define LF_PAIRTR_VALID_1_END 1
#define LF_PAIRTR_CHECK_IMPL(x) LF_PAIRTR_VALID_##x##_END
#define LF_PAIRTR_CHECK(x) LF_PAIRTR_CHECK_IMPL(x)
#if LF_TC5_RFD4P_PAIRTR != 0 && LF_TC5_RFD4P_PAIRTR != 1
#error "LF_TC5_RFD4P_PAIRTR must be 0 or 1"
#elif !LF_PAIRTR_CHECK(LF_TC5_RFD4P_PAIRTR)
#error "LF_TC5_RFD4P_PAIRTR must be 0 or 1"
#endif
#undef LF_PAIRTR_CHECK
#undef LF_PAIRTR_CHECK_IMPL
#undef LF_PAIRTR_VALID_0_END
#undef LF_PAIRTR_VALID_1_END

#if LF_TC5_RFD4P_PAIRTR
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

namespace rfd4p::tc5pairtr {

struct Input {
  const __nv_fp8_e4m3* x;
  half* z;
  const float* mask;
  size_t rows;
  const __nv_bfloat16* b1;
  const half* b2;
  float up, down, hScale;
  bool allLive;
};

struct Maps { CUtensorMap w1, w2; };
using Cache = std::map<std::tuple<int, uintptr_t, uintptr_t, uintptr_t>, Maps>;

// Only a pre-launch rejection permits another transition on the same z.
#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
inline bool launch(Cache&, const Input&, int, int, const void*, const void*,
                   cudaStream_t, cudaError_t& status) {
  status = cudaSuccess;
  return false;
}
#else
bool launch(Cache& cache, const Input& in, int P, int hidden, const void* w1, const void* w2,
            cudaStream_t stream, cudaError_t& status);
#endif

}  // namespace rfd4p::tc5pairtr
#endif
