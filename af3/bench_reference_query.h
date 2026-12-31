#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace bench {
// Visit every query once per sweep. The stride covers one residue class per period.
inline int referenceQuery(int sample, int n) {
  if (n <= 0) throw std::invalid_argument("bench::referenceQuery requires n > 0");
  constexpr int stride = 40503;
  int position = sample % n;
  if (position < 0) position += n;
  const int period = n / std::gcd(n, stride);
  return int((std::int64_t(position) * stride + position / period) % n);
}
}  // namespace bench
