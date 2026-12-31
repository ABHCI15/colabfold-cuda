// nvcc -std=c++17 -O2 -Iaf3/src tests/budget_free_not_above_total_test.cu -lcublas -lcublasLt -o /tmp/budget_free_not_above_total_test
//
// deviceMemInfo must never report more free than the card has, and a --memory budget makes the card smaller
// (memBudget). The two meet on a unified GPU, where unifiedAvailable() raises free to the host's MemAvailable:
// that ceiling has to be the BUDGETED total, so the budget still steers every short-of-room rule. A budget that
// shrinks the total while free keeps its old ceiling is the failure the file's own note describes - "free (the
// pool's idle pages) outgrew the budgeted total and --mem printed 18446744073 GB in use".
//
// MEM_BALLAST set without the matching allocation is exactly that state, and it reproduces on any card: the total
// shrinks by the budget, the driver's free does not. No integrated GPU needed to hold the invariant.
#include "common.cuh"

// Deterministic even on a busy discrete GPU. Totals below are after ballast.
static_assert(freeWithIdle(4, 30, 0, 10) == 10);
static_assert(freeWithIdle(4, 8, 5, 10) == 10);
static_assert(freeWithIdle(4, 7, 1, 10) == 8);
static_assert(freeWithIdle(4, 0, 1, 10) == 5);
static_assert(freeWithIdle(30, 0, 4, 10) == 10);
static_assert(freeWithIdle(4, 0, 1, 0) == 0);

int main() {
  size_t f0 = 0, t0 = 0;
  ++MEM_GEN;
  deviceMemInfo(&f0, &t0);
  if (t0 == 0) { std::fputs("no device total to budget against\n", stderr); return 1; }
  if (f0 > t0) { std::fputs("free already above total with no budget\n", stderr); return 1; }

  // A budget that leaves a tenth of the card, as --memory=<a tenth> would.
  MEM_BALLAST = t0 - t0 / 10;
  ++MEM_GEN;
  size_t f = 0, t = 0;
  deviceMemInfo(&f, &t);

  if (t >= t0) {
    std::fprintf(stderr, "a budget did not shrink the card: %zu vs %zu\n", t, t0);
    return 1;
  }
  if (f > t) {
    std::fprintf(stderr, "free %zu above the budgeted total %zu: every short-of-room rule reads both, so the "
                         "budget steers nothing\n", f, t);
    return 1;
  }

  // And the answer must stay inside the card once the budget is lifted.
  MEM_BALLAST = 0;
  ++MEM_GEN;
  deviceMemInfo(&f, &t);
  if (f > t) {
    std::fprintf(stderr, "free %zu above total %zu with no budget\n", f, t);
    return 1;
  }
  std::puts("budget_free_not_above_total_test: ok");
  return 0;
}
