#pragma once
#include <climits>
#include <cstdint>

namespace grad {
// Reserve room for the next update. Idle parameters can lag the global step.
inline bool validCheckpointSteps(int64_t step, int64_t paramStep) {
  return step >= 0 && step < LONG_MAX && step < INT64_MAX && paramStep >= 0 && paramStep <= step;
}
}  // namespace grad
