// Regression tests for signed int32 overflow and invalid dimension guards in
// af3/bench_hopper_sample.h.
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer af3/bench_hopper_sample_bounds_test.cpp -o /tmp/bench_hopper_sample_bounds_test && /tmp/bench_hopper_sample_bounds_test

#include "bench_hopper_sample.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

static int check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL bench_hopper_sample_bounds_test: %s\n", msg);
    return 1;
  }
  return 0;
}

template <class Fn>
static int expectThrows(Fn&& fn, const char* msg) {
  try {
    (void)fn();
  } catch (const std::invalid_argument&) {
    return 0;
  }
  std::fprintf(stderr, "FAIL bench_hopper_sample_bounds_test: expected invalid_argument (%s)\n", msg);
  return 1;
}

int main() {
  int err = 0;

  // 1. Signed int32 overflow in (position + position / heads + sweep) % heads on valid positive inputs.
  //    Before the fix, t=1799999999, n=1800000000, heads=4 overflowed int32 (UBSan crash / head == -2).
  {
    const auto [row, head] = bench::hopperSweepRowHead(1799999999, 1800000000, 4, 8);
    // position=1799999999, sweep=0 -> (1799999999 + 449999999 + 0) % 4 == 2249999998 % 4 == 2.
    err |= check(head == 2, "large positive t/n head == 2 without signed overflow");
    const std::size_t wantRow = std::size_t(1799999999u * 2654435761u) % 8u;
    err |= check(row == wantRow, "large positive t/n row matches 32-bit unsigned hash");
  }

  // 2. INT_MAX boundary inputs must not overflow signed int32 in head or rowPosition.
  {
    const int imax = std::numeric_limits<int>::max();
    const auto [row1, head1] = bench::hopperSweepRowHead(imax, imax, 1, 16);
    err |= check(head1 == 0 && row1 < 16u, "INT_MAX with heads=1");

    const auto [row2, head2] = bench::hopperSweepRowHead(imax, 2, 4, 16);
    // position=1, sweep=1073741823 -> (1 + 0 + 1073741823) % 4 == 0
    err |= check(head2 == 0 && row2 < 16u, "INT_MAX with small n=2");

    const auto [row3, head3] = bench::hopperSweepRowHead(imax, imax - 1, 3, 16);
    // position=1, sweep=1 -> (1 + 0 + 1) % 3 == 2
    err |= check(head3 == 2 && row3 < 16u, "INT_MAX with n=INT_MAX-1");

    const auto [row4, head4] = bench::hopperSweepRowHead(imax - 1, imax, 2, 16);
    // position=2147483646, sweep=0 -> (2147483646 + 1073741823 + 0) % 2 == 1
    err |= check(head4 == 1 && row4 < 16u, "INT_MAX-1 with n=INT_MAX, heads=2");
  }

  // 3. Invalid arguments (t < 0, n <= 0, heads <= 0, rows == 0) must throw std::invalid_argument
  //    matching sibling bench::referenceSample rather than crashing with SIGFPE or returning head < 0.
  {
    const int imin = std::numeric_limits<int>::min();
    err |= expectThrows([] { return bench::hopperSweepRowHead(-1, 16, 4, 8); }, "t < 0");
    err |= expectThrows([=] { return bench::hopperSweepRowHead(imin, -1, 4, 8); }, "t=INT_MIN, n=-1");
    err |= expectThrows([] { return bench::hopperSweepRowHead(0, 0, 4, 8); }, "n == 0");
    err |= expectThrows([] { return bench::hopperSweepRowHead(0, -16, 4, 8); }, "n < 0");
    err |= expectThrows([] { return bench::hopperSweepRowHead(0, 16, 0, 8); }, "heads == 0");
    err |= expectThrows([] { return bench::hopperSweepRowHead(0, 16, -4, 8); }, "heads < 0");
    err |= expectThrows([] { return bench::hopperSweepRowHead(0, 16, 4, 0); }, "rows == 0");
  }

  if (err == 0) std::printf("PASS bench_hopper_sample_bounds_test\n");
  return err;
}
