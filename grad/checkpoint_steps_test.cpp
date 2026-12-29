#include <cstdio>
#include "checkpoint_steps.h"

int main() {
  using grad::validCheckpointSteps;
  const int64_t maxValid = (LONG_MAX < INT64_MAX ? (int64_t)LONG_MAX : INT64_MAX) - 1;
  auto check = [](const char* name, bool got, bool want) {
    if (got == want) return true;
    std::fprintf(stderr, "FAIL checkpoint_steps_test (%s): got=%d want=%d\n", name, (int)got, (int)want);
    return false;
  };
  bool ok = true;
  ok &= check("zero", validCheckpointSteps(0, 0), true);
  ok &= check("idle_lag", validCheckpointSteps(7, 3), true);
  ok &= check("max_valid", validCheckpointSteps(maxValid, maxValid), true);
  ok &= check("neg_step", validCheckpointSteps(-1, 0), false);
  ok &= check("neg_param_step", validCheckpointSteps(7, -1), false);
  ok &= check("param_gt_step", validCheckpointSteps(7, 8), false);
  ok &= check("param_int64_max", validCheckpointSteps(7, INT64_MAX), false);
  ok &= check("step_long_max", validCheckpointSteps(LONG_MAX, 0), false);
  ok &= check("step_int64_max", validCheckpointSteps(INT64_MAX, 0), false);
  ok &= check("both_int64_max", validCheckpointSteps(INT64_MAX, INT64_MAX), false);
  using grad::validCheckpointRun;
  ok &= check("last_readable", validCheckpointRun(maxValid, 0), true);
  ok &= check("last_update", validCheckpointRun(maxValid - 1, 1), true);
  ok &= check("no_successor", validCheckpointRun(maxValid, 1), false);
  ok &= check("overrun", validCheckpointRun(maxValid - 2, 3), false);
  ok &= check("neg_updates", validCheckpointRun(0, -1), false);
  ok &= check("extreme", validCheckpointRun(INT64_MIN, INT64_MAX), false);
  if (!ok) return 1;
  std::printf("PASS checkpoint_steps_test\n");
  return 0;
}
