#pragma once

#include <cstddef>
#include <cstdint>
#include <numeric>

namespace bench {
struct ReferenceSample {
  std::size_t row;
  int query, head;
};

// The tcgen05 reference checks at most 512 samples over positive dimensions.
inline ReferenceSample referenceSample(int t, int n, int heads, std::size_t rows) {
  const int position = t % n, sweep = t / n;
  constexpr int stride = 40503;
  const int period = n / std::gcd(n, stride);
  // The stride visits one residue class per period. Offset each class to cover all n queries.
  const int query = int((std::int64_t(position) * stride + position / period) % n);
  // Repeated query sweeps visit each head, then rotate the row.
  const int head = (position + sweep) % heads;
  const std::size_t row = (std::size_t(position * 2654435761u) + sweep / heads) % rows;
  return {row, query, head};
}
}  // namespace bench
