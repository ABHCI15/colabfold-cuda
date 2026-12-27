#pragma once
// Nonfinite half-sum reports for EF2's two E4M3 projections. One peak per
// fragment row lets the cold path discard padding without a vote per tile.
#include <cuda_runtime.h>
#include <cstdint>

namespace ef2peak {

__device__ __forceinline__ void add(float& peak, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1209
  asm("max.NaN.abs.f32 %0, %0, %1, %2;" : "+f"(peak) : "f"(x), "f"(y));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("max.NaN.xorsign.abs.f32 %0, %0, %1;" : "+f"(peak) : "f"(x));
  asm("max.NaN.xorsign.abs.f32 %0, %0, %1;" : "+f"(peak) : "f"(y));
#else
  (void)peak; (void)x; (void)y;  // no E4M3 MMA on this target
#endif
}

__device__ __forceinline__ bool bad(float peak) {
  return (__float_as_uint(peak) & 0x7fffffffu) >= 0x7f800000u;
}

// The untransposed gating linear stages its results as eight halves.
__device__ __forceinline__ void addHalf8(float& peak, uint4 h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t lo, hi;
  asm("max.NaN.xorsign.abs.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(h.x), "r"(h.y));
  asm("max.NaN.xorsign.abs.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(h.z), "r"(h.w));
  asm("max.NaN.xorsign.abs.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(hi));
  if (((lo & 0x7c007c00u) + 0x04000400u) & 0x80008000u) peak = __uint_as_float(0x7f800000u);
#else
  (void)peak; (void)h;
#endif
}

}  // namespace ef2peak
