#pragma once
// 128-channel, four-head Hopper attention. Test extra accumulator range separately
// for half values (bit 0) and transposed E4M3 values (bit 1). The latter trades
// one bit of absolute resolution near zero for twice the range in the sum.
// Add 4 for plain FP8 Q/K with half V at 3,073 through 4,096 tokens.
// LF_FL_LONG_HEADROOM=7 enables all three options. The default remains 3.
#ifndef LF_FL_LONG_HEADROOM
#define LF_FL_LONG_HEADROOM 3  // (0: off. Only between 3,073 and 4,096 tokens: Boltz-2 at 4,000 overflowed and folded its trunk twice)
#endif

namespace fl90 {
__host__ __device__ constexpr bool longPvRoom(int n) {
  return n > 3072 && n <= 4096;
}
__host__ __device__ constexpr bool longV8tHalf(int n) {
  return (LF_FL_LONG_HEADROOM & 2) && longPvRoom(n);
}
__host__ __device__ constexpr float v8tVScale(int n) {
  return longV8tHalf(n) ? 0.03125f : 0.0625f;
}
} // namespace fl90
