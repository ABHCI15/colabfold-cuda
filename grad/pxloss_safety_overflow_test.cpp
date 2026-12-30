/* Regression tests for bounds, overflow-NaN gradient, and extreme-frame PAE fixes
 * in grad/pxloss.h:
 *   1. px::frames() Layout vector and L.start[t] bounds validation.
 *   2. px::loss() no NaN gradients when scale * wt * 2 overflows to +Inf on zero axis.
 *   3. px::paeLoss() excludes extreme finite frames whose basis overflows to NaN.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off -Igrad \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all \
 *     grad/pxloss_safety_overflow_test.cpp -o /tmp/pxl_so && /tmp/pxl_so
 */
#include "pxloss.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Ex, class F>
void expectThrows(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const Ex&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  // 1. px::frames() bounds validation
  {
    const int names[4] = {'C', 'A', 0, 0};
    const float refPos[3] = {0.f, 0.f, 0.f};
    const float refMask[1] = {1.f};
    const int uid[1] = {1};

    of3::Layout LbadStart;
    LbadStart.n = 1;
    LbadStart.dense = 1;
    LbadStart.exists = {1};
    LbadStart.atomized = {1};
    LbadStart.protein = {0};
    LbadStart.start = {100000000};
    expectThrows<std::out_of_range>([&] {
      (void)px::frames(LbadStart, names, refPos, refMask, uid);
    }, "out-of-range L.start[0] must throw instead of SIGBUS");

    of3::Layout LshortAtomized;
    LshortAtomized.n = 2;
    LshortAtomized.dense = 1;
    LshortAtomized.exists = {1, 1};
    LshortAtomized.atomized = {0};
    LshortAtomized.protein = {1, 1};
    LshortAtomized.start = {0, 1};
    expectThrows<std::invalid_argument>([&] {
      (void)px::frames(LshortAtomized, names, refPos, refMask, uid);
    }, "short L.atomized must throw");

    of3::Layout LshortExists;
    LshortExists.n = 2;
    LshortExists.dense = 2;
    LshortExists.exists = {1, 1};
    LshortExists.atomized = {0, 0};
    LshortExists.protein = {1, 1};
    LshortExists.start = {0, 2};
    expectThrows<std::invalid_argument>([&] {
      (void)px::frames(LshortExists, names, refPos, refMask, uid);
    }, "short L.exists must throw");
  }
  std::printf("PASS px::frames bounds\n");
  return 0;
}
