// Standalone CPU regression for overflow, NaN/Inf, and negative-bound guards in grad/sb_plan.h.
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include "sb_plan.h"

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL sb_plan_bounds_test: %s\n", msg);
    ++failCount;
  }
}

}  // namespace

int main() {
  using namespace grad;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. sbCapWidth: NaN / +Inf / -Inf must return 0 (no bound); huge finite work must clamp to INT_MAX without UB.
  check(sbCapWidth(nan, 100) == 0, "sbCapWidth(NaN, 100) == 0");
  check(sbCapWidth(inf, 100) == 0, "sbCapWidth(+Inf, 100) == 0");
  check(sbCapWidth(-inf, 100) == 0, "sbCapWidth(-Inf, 100) == 0");
  check(sbCapWidth(1e20, 100) == INT_MAX, "sbCapWidth(1e20, 100) == INT_MAX");
  check(sbCapWidth(1e308, 100) == INT_MAX, "sbCapWidth(1e308, 100) == INT_MAX");
  check(sbCapWidth(0.1, 100) == 1, "sbCapWidth(0.1, 100) == 1");

  // 2. sbEven: INT_MAX must not overflow (rest + f - 1) in signed int.
  check(sbEven(INT_MAX, 2) == 2, "sbEven(INT_MAX, 2) == 2");
  check(sbEven(INT_MAX, INT_MAX) == INT_MAX, "sbEven(INT_MAX, INT_MAX) == INT_MAX");
  check(sbEven(0, 4) == 0, "sbEven(0, 4) == 0");

  // 3. sbKeepWins: INT_MAX must not overflow ceiling division, and NaN/Inf timing falls back to cK <= cN.
  check(!sbKeepWins(INT_MAX, 2, 4, 30.0, 0.0), "sbKeepWins(INT_MAX, 2, 4, 30, 0) == false");
  check(sbKeepWins(INT_MAX, 4, 4, 30.0, 0.0), "sbKeepWins(INT_MAX, 4, 4, 30, 0) == true");
  check(sbKeepWins(16, 8, 8, nan, 1.0), "sbKeepWins(NaN chunkMs, cK==cN) falls back to true");
  check(!sbKeepWins(16, 4, 8, nan, 1.0), "sbKeepWins(NaN chunkMs, cK>cN) falls back to false");
  check(sbKeepWins(16, 8, 8, 10.0, inf), "sbKeepWins(Inf replayMs, cK==cN) falls back to true");
  check(!sbKeepWins(0, 4, 4, 1.0, 1.0), "sbKeepWins(rest=0) == false");

  // 4. sbFitIn: negative or zero most must not wrap to SIZE_MAX.
  check(sbFitIn(1000, 10, -5) == 0, "sbFitIn(..., most=-5) == 0");
  check(sbFitIn(1000, 10, 0) == 0, "sbFitIn(..., most=0) == 0");
  check(sbFitIn(1000, 10, 1) == 1, "sbFitIn(..., most=1) == 1");

  // 5. sbSplitOneWidth: NaN/Inf shared or most must not leak NaN/Inf into the split.
  {
    const SbSplit sNan = sbSplitOneWidth(100.0, nan, 8);
    check(sNan.shared == 0.0 && std::isfinite(sNan.per) && sNan.per == 12.5,
          "sbSplitOneWidth drops split on NaN shared");

    const SbSplit mNan = sbSplitOneWidth(nan, 10.0, 8);
    check(mNan.shared == 0.0 && mNan.per == 1.0, "sbSplitOneWidth safe fallback on NaN most");

    const SbSplit mInf = sbSplitOneWidth(inf, 10.0, 8);
    check(mInf.shared == 0.0 && mInf.per == 1.0, "sbSplitOneWidth safe fallback on Inf most");

    const SbSplit sZero = sbSplitOneWidth(100.0, nan, 0);
    check(sZero.shared == 0.0 && sZero.per == 1.0, "sbSplitOneWidth(S=0, NaN shared) finite");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::puts("PASS sb_plan_bounds_test");
  return 0;
}
