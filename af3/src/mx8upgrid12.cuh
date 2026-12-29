#pragma once
#include <stddef.h>
#include <stdint.h>

// Grid rows for the SM12 MXFP8 up projections. Bit 0 selects the two-way
// kernel. Bit 1 selects the three-way kernels. Keep the packed strides.
#ifndef LF_MX8_UP_LIVE_SM12
#define LF_MX8_UP_LIVE_SM12 1
#endif
namespace mx8upgrid {
template <int Ways, int BM>
constexpr bool live = BM != 128 && (LF_MX8_UP_LIVE_SM12 & (1 << (Ways - 2)));

template <int Ways, int BM>
__host__ __device__ __forceinline__ int rows(int M, int Mp) {
  static_assert(Ways == 2 || Ways == 3);
  if constexpr (live<Ways, BM>) return (M - 1) / BM + 1;
  if constexpr (128 % BM == 0) return Mp / BM;
  return (Mp + BM - 1) / BM;
}

// A block wholly beyond M writes only neutral scale bytes. Give those
// stores to the last live block of the same column. Rows inside its own
// tile keep the usual writes, including the partially padded sector.
template <int Ways, int BM>
__device__ __forceinline__ void finish(uint16_t* sfG16, int bn, int m0, int M, int Mp) {
  if constexpr (live<Ways, BM>) {
    const int first = m0 + BM;
    if (first >= M && first < Mp) {
      for (int r = first + int(threadIdx.x); r < Mp; r += int(blockDim.x))
        sfG16[(size_t)r * 2 + (bn & 1)] = 0x7f7fu;
    }
  }
}
}  // namespace mx8upgrid
