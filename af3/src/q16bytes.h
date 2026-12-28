#pragma once
#include <stdint.h>
// Low FP16 bits rounded away in the 16-bit triangle attention's keys, values and queries (Hopper, --no-fp8 --approx; NaN and Inf kept).
// 6, 8, 8 = the bits WARP keeps (#1170, there by truncation of shifted keys). Fewer switching bits: clock at the power limit
#ifndef LF_KTRIM16
#define LF_KTRIM16 4
#endif
#ifndef LF_VTRIM16
#define LF_VTRIM16 5
#endif
#ifndef LF_QTRIM16
#define LF_QTRIM16 0
#endif
namespace bytes16 {
template <bool RF3> struct RoundBits {
  static constexpr int k = RF3 ? 6 : LF_KTRIM16;
  static constexpr int v = RF3 ? 8 : LF_VTRIM16;
  static constexpr int q = RF3 ? 8 : LF_QTRIM16;
};
inline bool MODEL = false;      // (the loaded model stores these as bytes: all three of LF_Q16_BYTES, LF_O16_BYTES, LF_T2_BYTES16)

// Round the two FP16 magnitudes independently. Adding to signed words could round
// 0x7fff (NaN) to -0 or carry from 0xffff into its neighbor. Keep either lane
// unchanged if its rounded magnitude would reach infinity, including 0x7bff.
template <int Drop>
__device__ __forceinline__ uint32_t roundKV16x2(uint32_t u) {
  static_assert(Drop >= 0 && Drop <= 8);
  if constexpr (Drop == 0) return u;
  else {
  constexpr uint32_t one = 0x00010001u, sign = 0x80008000u;
  constexpr uint32_t bias = ((1u << (Drop - 1)) - 1u) * one;
  constexpr uint32_t mask = ~(((1u << Drop) - 1u) * one);
  const uint32_t r = (u & ~sign) + bias + ((u >> Drop) & one);
  // At Drop=8 the largest lane is 0x7fff + 0x80 = 0x807f.
  // Adding 0x400 marks r >= 0x7c00 in bit 15 without carrying out of either lane.
  const uint32_t ok = ~(r + 0x04000400u) & sign;
  const uint32_t change = ok - (ok >> 15);  // 0x7fff for a finite result, 0 otherwise
  return (u & ~change) | (r & change & mask);
  }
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
