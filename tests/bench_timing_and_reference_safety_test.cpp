#include "../af3/bench_reference_query.h"
#include "../af3/bench_reference_sample.h"
#include "../af3/bench_timing.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

static int check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL bench_timing_and_reference_safety_test: %s\n", msg);
    return 1;
  }
  return 0;
}

template <class Fn>
static int expectThrows(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return 0;
  }
  std::fprintf(stderr, "FAIL expected invalid_argument: %s\n", msg);
  return 1;
}

int main() {
  int err = 0;

  // 1. medianTime empty & NaN guards
  {
    std::vector<float> empty;
    err |= check(std::isnan(bench::medianTime(empty)), "empty medianTime returns NaN");

    std::vector<float> withNan = {3.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f, 2.0f};
    err |= check(std::isnan(bench::medianTime(withNan)), "NaN medianTime returns NaN without UB");

    std::vector<float> ok = {4.0f, 1.0f, 2.0f, 3.0f};
    err |= check(bench::medianTime(ok) == 2.5, "normal medianTime unchanged");
  }

  // 2. referenceQuery n <= 0 and negative sample wrapping
  {
    err |= expectThrows([] { (void)bench::referenceQuery(0, 0); }, "referenceQuery n=0");
    err |= expectThrows([] { (void)bench::referenceQuery(0, -4); }, "referenceQuery n<0");
    const int qNeg = bench::referenceQuery(-1, 16);
    err |= check(qNeg >= 0 && qNeg < 16, "referenceQuery(-1, 16) wraps into [0, 16)");
    err |= check(qNeg == bench::referenceQuery(15, 16), "referenceQuery(-1, 16) matches (15, 16)");
    const int qMin = bench::referenceQuery(std::numeric_limits<int>::min(), 16);
    err |= check(qMin >= 0 && qMin < 16, "referenceQuery(INT_MIN, 16) wraps safely");
  }

  // 3. referenceSample invalid dimensions and negative t
  {
    err |= expectThrows([] { (void)bench::referenceSample(-1, 16, 4, 5); }, "referenceSample t<0");
    err |= expectThrows([] { (void)bench::referenceSample(0, 0, 4, 5); }, "referenceSample n=0");
    err |= expectThrows([] { (void)bench::referenceSample(0, 16, 0, 5); }, "referenceSample heads=0");
    err |= expectThrows([] { (void)bench::referenceSample(0, 16, 4, 0); }, "referenceSample rows=0");
    const auto s = bench::referenceSample(7, 16, 4, 5);
    err |= check(s.row < 5 && s.query >= 0 && s.query < 16 && s.head >= 0 && s.head < 4, "valid referenceSample");
  }

  if (err == 0) std::printf("PASS bench_timing_and_reference_safety_test\n");
  return err;
}
