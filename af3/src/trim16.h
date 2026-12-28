// Trimmed operands of the 16-bit trunk (from WARP, #1150 / #1171 / #1175 / #1181): values that a tensor core reads as FP16 keep only a few
// of their mantissa bits. Products and sums are as before. Fewer switching bits draw less power, and at the card's power limit that is clock.
// Only in the kernels that sum in FP16, so --no-fp8 --approx on Hopper alone; a fold that overflows is folded again without those kernels.
#pragma once
#include <cstdint>
#ifndef LF_LNTRIM16
#define LF_LNTRIM16 0       // layer-norm rows on a 1/16 grid, SwiGLU rows cut to 5 mantissa bits
#endif
#ifndef LF_PTRIM16
#define LF_PTRIM16 0        // the triangle's two planes on a 1/8 grid, then cut to 2 mantissa bits
#endif
namespace trim16 {
// A layer-norm row: the offset carries C = 96, the conversion to FP16 rounds at C's step (1/16), and C comes off exactly. |v| <= sqrt(127).
// NaN and Inf stay what they are
template <bool ON> __device__ __forceinline__ float off(float m) { return ON && LF_LNTRIM16 ? m + 96.f : m; }
template <bool ON> __device__ __forceinline__ uint32_t row(uint32_t w) {
  if constexpr (ON && LF_LNTRIM16) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(w), "r"(0x56005600u)); return r; }
  else return w;
}
// A SwiGLU row: cut toward zero, the mean loss put back in the factor 1/2 before it (31 / 2048 of a binade, over ln 2's inverse)
template <bool ON> __device__ __forceinline__ float half() { return ON && LF_LNTRIM16 ? 0.5f * (1.f + 31.f / 2048.f / 1.442695f) : 0.5f; }
template <bool ON> __device__ __forceinline__ uint32_t cut5(uint32_t w) { return ON && LF_LNTRIM16 ? w & 0xffe0ffe0u : w; }
// The triangle's planes: p * gate on the grid of C = 192 (1/8), so small products are exact zeros, then two mantissa bits of the BF16 value
constexpr float PSC = LF_PTRIM16 ? 1.0904f : 1.f;
__device__ __forceinline__ uint32_t gated(uint32_t p2, uint32_t t) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n sub.rn.f16x2 %0, %0, %3;\n" : "=&r"(r) : "r"(p2), "r"(t), "r"(0x5a005a00u));
  return r;
}
__device__ __forceinline__ uint32_t plane(uint32_t bf2) { return bf2 & 0xffe0ffe0u; }
}
