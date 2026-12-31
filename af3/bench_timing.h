#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace bench {
// Each caller collects one timing per positive repetition.
inline double medianTime(std::vector<float>& samples) {
  const auto n = samples.size();
  if (n == 0) return std::numeric_limits<double>::quiet_NaN();
  for (float v : samples) {
    if (std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
  }
  std::sort(samples.begin(), samples.end());
  return 0.5 * (double(samples[(n - 1) / 2]) + samples[n / 2]);
}
}  // namespace bench
