#pragma once

#include <algorithm>
#include <vector>

namespace bench {
// Each caller collects one timing per positive repetition.
inline double medianTime(std::vector<float>& samples) {
  std::sort(samples.begin(), samples.end());
  const auto n = samples.size();
  return 0.5 * (double(samples[(n - 1) / 2]) + samples[n / 2]);
}
}  // namespace bench
