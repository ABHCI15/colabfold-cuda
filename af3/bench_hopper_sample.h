#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace bench {
// In the general query sweep, rotate the head within each group and on each return to the same sweep position.
inline std::pair<std::size_t, int> hopperSweepRowHead(int t, int n, int heads, std::size_t rows) {
  if (t < 0 || n <= 0 || heads <= 0 || rows == 0)
    throw std::invalid_argument("bench::hopperSweepRowHead requires t >= 0 and positive dimensions");
  const std::uint64_t position = static_cast<std::uint64_t>(t % n);
  const std::uint64_t sweep = static_cast<std::uint64_t>(t / n);
  const std::uint64_t h = static_cast<std::uint64_t>(heads);
  const int head = static_cast<int>((position + position / h + sweep) % h);
  // Keep the original physical rows through the first cycle of heads.
  const std::uint32_t rowPosition = static_cast<std::uint32_t>(position + (sweep % h) * static_cast<std::uint64_t>(n));
  const std::uint32_t hashed = rowPosition * 2654435761u;
  const std::size_t row = static_cast<std::size_t>((std::uint64_t{hashed} + sweep / h) % rows);
  return {row, head};
}
}  // namespace bench
