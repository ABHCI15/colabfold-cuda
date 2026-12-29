// The FP16 sums of ada384_*_tu.cu: a clamp to E4M3 would hide one that overflowed. A sum that was once infinite stays infinite or becomes
// NaN, so the largest magnitude at the end of a tile is enough, and one report a kernel
#pragma once
#include <cstdint>
namespace ada384 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
// (the larger magnitude of each half; NaN if either is)
static __device__ __forceinline__ uint32_t maxAbs(uint32_t a, uint32_t b) {
  uint32_t r; asm("max.NaN.xorsign.abs.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
#else
static __device__ __forceinline__ uint32_t maxAbs(uint32_t a, uint32_t) { return a; }
#endif
// (nonzero where a half is infinite or not a number)
static __device__ __forceinline__ uint32_t notFinite(uint32_t u) { return ((u & 0x7c007c00u) + 0x04000400u) & 0x80008000u; }
// (non-negative variance clamp that turns NaN/+-Inf into NaN instead of fmaxf(NaN, 0.f) -> 0.f)
static __device__ __forceinline__ float varNonNeg(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  float r;
  asm("{ .reg .f32 z; sub.rn.f32 z, %1, %1; max.NaN.f32 %0, %1, z; }" : "=f"(r) : "f"(v));
  return r;
#else
  const uint32_t u = __float_as_uint(v);
  if ((u & 0x7f800000u) == 0x7f800000u) return __uint_as_float(0x7fc00000u);
  return (u & 0x80000000u) ? 0.f : v;
#endif
}
static __device__ __forceinline__ void take(uint32_t& top, uint32_t v) { top = maxAbs(top, v); }
template <class T, int N>
static __device__ __forceinline__ void take(uint32_t& top, const T (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) take(top, v[i]);
}
static __device__ __forceinline__ void report(uint32_t top, unsigned* ovf) {
  if (__any_sync(~0u, notFinite(top) != 0u) && (threadIdx.x & 31) == 0) atomicExch(ovf, 1u);
}
// (at once, where a kernel has no register to hold the maximum in)
template <class... T>
static __device__ __forceinline__ void check(unsigned* ovf, const T&... v) {
  uint32_t top = 0u;
  (take(top, v), ...);
  if (notFinite(top)) atomicExch(ovf, 1u);
}
}  // namespace ada384
