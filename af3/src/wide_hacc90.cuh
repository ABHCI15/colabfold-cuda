#pragma once
#include <cstdint>

// The 512-channel triangle (IntelliFold-2, OpenDDE-v2) in 16-bit under --approx: 0 keeps its sums in FP32, as without the
// flag. 1 adds them in FP16, about 1% of the trunk faster, and has no accuracy score yet.
#ifndef LF_TRI512_F16_HACC
#define LF_TRI512_F16_HACC 0
#endif
namespace tr90 {
#if defined(LF_AF3_MAIN_TU)
// Read the retry state for this pass. A cold capture cannot allocate a flag.
inline unsigned* wideHaccFlag() {
  if (!lfmath::allowApprox() || !fl90::trunkHacc16()) return nullptr;
  if (!fl90::pvOvfSlot() && capturingNow()) return nullptr;
  unsigned* flag = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  return flag;
}
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// The two rows of a WGMMA fragment are eight apart. A padded row must
// never request a retry. Keep only two packed peaks, preserving NaNs.
template <int Words = 0, int N>
__device__ __forceinline__ void reportWideHacc(const uint32_t (&acc)[N], bool live0, bool live1, unsigned* ovf) {
  constexpr int used = Words ? Words : N;
  static_assert(used >= 2 && used <= N && used % 2 == 0, "paired live rows");
  uint32_t a = acc[0], b = acc[1];
#pragma unroll
  for (int i = 2; i < used; i += 2) {
    asm("max.NaN.xorsign.abs.f16x2 %0, %0, %1;" : "+r"(a) : "r"(acc[i]));
    asm("max.NaN.xorsign.abs.f16x2 %0, %0, %1;" : "+r"(b) : "r"(acc[i + 1]));
  }
  const bool bad0 = (a & 0x7c00u) == 0x7c00u || (a & 0x7c000000u) == 0x7c000000u;
  const bool bad1 = (b & 0x7c00u) == 0x7c00u || (b & 0x7c000000u) == 0x7c000000u;
  if (__any_sync(0xffffffffu, (live0 && bad0) || (live1 && bad1)) && (threadIdx.x & 31) == 0 && ovf)
    atomicExch(ovf, 1u);
}
// The same check for a kernel that writes many panels of the same rows: the two peaks run on over the panels, and one
// report ends the rows. (Asked for each panel, liveness and vote made the 384-channel triangle input 7% slower.)
template <int Words = 0, int N>
__device__ __forceinline__ void wideHaccPeak(const uint32_t (&acc)[N], uint32_t (&pk)[2]) {
  constexpr int used = Words ? Words : N;
  static_assert(used >= 2 && used <= N && used % 2 == 0, "paired live rows");
#pragma unroll
  for (int i = 0; i < used; i += 2) {
    asm("max.NaN.xorsign.abs.f16x2 %0, %0, %1;" : "+r"(pk[0]) : "r"(acc[i]));
    asm("max.NaN.xorsign.abs.f16x2 %0, %0, %1;" : "+r"(pk[1]) : "r"(acc[i + 1]));
  }
}
__device__ __forceinline__ void reportWidePeak(const uint32_t (&pk)[2], bool live0, bool live1, unsigned* ovf) {
  const bool bad0 = (pk[0] & 0x7c00u) == 0x7c00u || (pk[0] & 0x7c000000u) == 0x7c000000u;
  const bool bad1 = (pk[1] & 0x7c00u) == 0x7c00u || (pk[1] & 0x7c000000u) == 0x7c000000u;
  if (((live0 && bad0) || (live1 && bad1)) && ovf) atomicExch(ovf, 1u);
}
#endif
}  // namespace tr90
