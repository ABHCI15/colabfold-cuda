#pragma once

#include <cstdint>
#include <numeric>

namespace bench {
// Visit every query once per sweep. The stride covers one residue class per period.
inline int referenceQuery(int sample, int n) {
  constexpr int stride = 40503;
  const int position = sample % n;
  const int period = n / std::gcd(n, stride);
  return int((std::int64_t(position) * stride + position / period) % n);
}
}  // namespace bench
