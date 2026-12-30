#pragma once

#include <cstddef>
#include <utility>

namespace bench {
// In the general query sweep, rotate the head within each group and on each return to the same sweep position.
inline std::pair<std::size_t, int> hopperSweepRowHead(int t, int n, int heads, std::size_t rows) {
  const int position = t % n, sweep = t / n;
  const int head = (position + position / heads + sweep) % heads;
  // Keep the original physical rows through the first cycle of heads.
  const int rowPosition = position + (sweep % heads) * n;
  const std::size_t row = (std::size_t(rowPosition * 2654435761u) + sweep / heads) % rows;
  return {row, head};
}
}  // namespace bench
