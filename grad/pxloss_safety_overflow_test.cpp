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

  // 2. px::loss() finite valid inputs with huge wt (~1e308) must not write NaN into zero-axis dx
  {
    const px::Bonds b = {{0, 1}};
    const std::vector<double> x = {2.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> xt = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> gm = {1.0, 1.0};
    std::vector<double> dx(6, 0.0);
    const auto v = px::loss(b, x, xt, gm, 1e-154, 16.0, 1.0, &dx);
    require(std::isfinite(v.mean) && v.mean == 1.0, "v.mean == 1.0");
    require(!std::isnan(dx[1]) && !std::isnan(dx[2]) && !std::isnan(dx[4]) && !std::isnan(dx[5]),
            "zero-axis gradients must stay 0.0, not NaN (+Inf * 0.0)");
    require(dx[1] == 0.0 && dx[2] == 0.0 && dx[4] == 0.0 && dx[5] == 0.0,
            "zero-axis gradients must be exact 0.0");
  }
  std::printf("PASS px::loss overflow-free zero-axis gradients\n");

  // 3. px::paeLoss() extreme finite frame coords overflowing Of3FrameBasis::make to NaN
  {
    px::Frames F;
    F.has = {1, 0};
    F.f = {{0, 1, 2}, {-1, -1, -1}};
    F.centre = {1, 3};
    const std::vector<double> x = {1e308, 0.0, 0.0,  -1e308, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 100.0};
    const std::vector<double> xt = {1.0, 0.0, 0.0,   0.0, 0.0, 0.0,     0.0, 1.0, 0.0,  0.0, 0.0, 0.0};
    const std::vector<double> gm = {1.0, 1.0, 1.0, 1.0};
    const int K = 64;
    const std::vector<double> logits(2 * 2 * K, 0.0);
    std::vector<double> g(2 * 2 * K, 0.0);
    const double loss = px::paeLoss(F, 2, x, xt, gm, logits.data(), K, 1.0, g.data());
    require(loss == 0.0, "overflowed NaN frame basis must be excluded rather than mapped to bin 0");
    for (double gv : g) require(gv == 0.0, "excluded NaN frame must emit zero gradient");
  }
  std::printf("PASS px::paeLoss extreme finite frame basis guard\n");
  return 0;
}
