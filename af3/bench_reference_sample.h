#pragma once

#include "bench_reference_query.h"
#include <cstddef>
#include <stdexcept>

namespace bench {
struct ReferenceSample {
  std::size_t row;
  int query, head;
};

// The tcgen05 reference checks at most 512 samples over positive dimensions.
inline ReferenceSample referenceSample(int t, int n, int heads, std::size_t rows) {
  if (t < 0 || n <= 0 || heads <= 0 || rows == 0)
    throw std::invalid_argument("bench::referenceSample requires t >= 0 and positive dimensions");
  const int position = t % n, sweep = t / n;
  const int query = referenceQuery(t, n);
  // Repeated query sweeps visit each head, then rotate the row.
  const int head = (position + sweep) % heads;
  const std::size_t row = (std::size_t(position * 2654435761u) + sweep / heads) % rows;
  return {row, query, head};
}
}  // namespace bench
