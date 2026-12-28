#pragma once
#include <stdint.h>
namespace bytes16 {
inline bool MODEL = false;      // (the loaded model stores these as bytes: all three of LF_Q16_BYTES, LF_O16_BYTES, LF_T2_BYTES16)

// Round magnitudes independently. A signed packed add can turn a NaN (0x7fff)
// into -0 or carry from 0xffff into the other lane. Preserve the original bits
// for nonfinite inputs and for finite values that would round to infinity.
template <int Drop, uint32_t Inf>
__device__ __forceinline__ uint32_t roundMagnitude16x2(uint32_t u) {
  static_assert((Inf == 0x7c00u && (Drop == 4 || Drop == 5)) || (Inf == 0x7f80u && Drop == 2));
  constexpr uint32_t one = 0x00010001u, sign = 0x80008000u;
  constexpr uint32_t bias = ((1u << (Drop - 1)) - 1u) * one;
  constexpr uint32_t mask = ~(((1u << Drop) - 1u) * one);
  const uint32_t r = (u & ~sign) + bias + ((u >> Drop) & one);
  // Each half of r is at most 0x800f. The bias below sets bit 15 iff r >= Inf.
  const uint32_t ok = ~(r + (0x8000u - Inf) * one) & sign;
  const uint32_t change = ok - (ok >> 15);  // 0x7fff for a finite result, 0 otherwise
  return (u & ~change) | (r & change & mask);
}
template <int Drop>
__device__ __forceinline__ uint32_t roundKV16x2(uint32_t u) {
  return roundMagnitude16x2<Drop, 0x7c00u>(u);
}
__device__ __forceinline__ uint32_t roundPlaneBF16x2(uint32_t u) {
  return roundMagnitude16x2<2, 0x7f80u>(u);
}
}  // namespace bytes16

// 16-bit mode, --approx: the queries, already times the score scale and log2 e, STORED as e4m3 (saturating at 448) and read back as f16;
// every product stays 16-bit. The packed-by-head layout of the 8-bit mode's queries, in the first quarter of qkvg. The wide models'
// (ginw90F16K256, no KV16_BUF) stay by pair: of its 8 C bytes the queries are [0, C), the gates times 16 are [6 C, 7 C), e4m3 both; keys and
// values are f16 in [2 C, 6 C) as ever. For the models FoldBench has passed with it (bytes16::MODEL, set in af3.cu).
#ifndef LF_Q16_BYTES
#define LF_Q16_BYTES 1
#endif
// (the wide form at 256 channels, Protenix-2's: level to -0.5% of the trunk at 400 to 1,202 tokens on an H100, where Mol-1's gains 2.3%: not worth the rounding)
#ifndef LF_Q16_BYTES_256
#define LF_Q16_BYTES_256 0
#endif
// The same for the row attention's output O (128 channels, from the packed kernels' lengths on): written e4m3 in the 8-bit mode's order (each 16
// channels as 0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15; GATE_OUT.gatherE8), widened to f16 in goutgGin90K before its gate and product.
// 1: on (wants a writer in flash90); 2: a test, O written f16 and packed by a kernel of its own
#ifndef LF_O16_BYTES
#define LF_O16_BYTES 1
#endif
