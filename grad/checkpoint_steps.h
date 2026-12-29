#pragma once
#include <climits>
#include <cstdint>

namespace grad {
// Reserve room for the next update. Idle parameters can lag the global step.
inline bool validCheckpointSteps(int64_t step, int64_t paramStep) {
  return step >= 0 && step < LONG_MAX && step < INT64_MAX && paramStep >= 0 && paramStep <= step;
}
// Every intermediate and final state must be readable by the checkpoint loader.
inline bool validCheckpointRun(int64_t step, int64_t updates) {
  return validCheckpointSteps(step, 0) && updates >= 0 &&
         updates < INT64_MAX - step && updates < LONG_MAX - step;
}
}  // namespace grad
