#include <cassert>
#include "checkpoint_steps.h"

int main() {
  using grad::validCheckpointSteps;
  assert(validCheckpointSteps(0, 0));
  assert(validCheckpointSteps(7, 3));
  assert(validCheckpointSteps(LONG_MAX - 1, LONG_MAX - 1));
  assert(!validCheckpointSteps(-1, 0));
  assert(!validCheckpointSteps(7, -1));
  assert(!validCheckpointSteps(7, 8));
  assert(!validCheckpointSteps(7, INT64_MAX));
  assert(!validCheckpointSteps(LONG_MAX, 0));
  assert(!validCheckpointSteps(INT64_MAX, INT64_MAX));
}
