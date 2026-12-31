// Standalone regression test for degree/terms overflow, NaN rejection, and large-c
// parenthesization guards in omm/src/prolate.h.
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iomm/src omm/src/prolate_guards_test.cpp -o /tmp/prolate_guards_test && /tmp/prolate_guards_test
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "prolate.h"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <typename Fn>
void expectInvalidArg(Fn&& fn, const char* msg) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  require(caught, msg);
}

void testDegreeOverflowNan() {
  // degree = 600 (> 512) previously silently constructed a NaN-poisoned Prolate.
  expectInvalidArg([] { omm::Prolate p(5.0, 48, 600); (void)p.mass; },
                   "Prolate(5.0, 48, 600) must throw invalid_argument instead of returning NaN");

  // degree = 450 (<= 512, but shifted Chebyshev monomial coefficients still overflow double)
  expectInvalidArg([] { omm::Prolate p(5.0, 48, 450); (void)p.mass; },
                   "Prolate(5.0, 48, 450) with overflowed monomial coefficients must throw invalid_argument");

  std::printf("PASS degree-overflow-nan\n");
}

void testIntMaxBounds() {
  // degree == INT_MAX previously triggered signed int overflow in K = D + 1.
  expectInvalidArg([] { omm::Prolate p(5.0, 48, INT_MAX); (void)p.mass; },
                   "Prolate(5.0, 48, INT_MAX) must throw invalid_argument without overflow");

  // terms > INT_MAX / 2 previously overflowed 2 * M in evalSeriesScaled.
  expectInvalidArg([] { omm::Prolate p(5.0, INT_MAX / 2 + 1, 14); (void)p.mass; },
                   "Prolate(5.0, INT_MAX/2 + 1, 14) must throw invalid_argument");
  expectInvalidArg([] { omm::Prolate p(5.0, INT_MAX, 14); (void)p.mass; },
                   "Prolate(5.0, INT_MAX, 14) must throw invalid_argument");

  // Non-finite c
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  expectInvalidArg([&] { omm::Prolate p(qnan); (void)p.mass; }, "Prolate(NaN) must throw");
  expectInvalidArg([&] { omm::Prolate p(inf); (void)p.mass; }, "Prolate(+inf) must throw");
  expectInvalidArg([&] { omm::Prolate p(-inf); (void)p.mass; }, "Prolate(-inf) must throw");

  std::printf("PASS int-max-bounds\n");
}

void testLargeCParenthesization() {
  // c = 1e153 => c^2 = 1e306 (finite), while unparenthesized c2 * (2*n*n + 2*n - 1)
  // overflows double for n >= 2 (1e306 * 7 = 7e306; for n=8, 1e306 * 143 -> +inf -> NaN eigenvector).
  // Parenthesizing the bounded rational factor keeps d[k], e[k] finite.
  omm::Prolate p(1e153, 48, 14);
  require(std::isfinite(p.mass) && p.mass != 0.0, "Prolate(1e153) mass must be finite and nonzero");
  require(std::isfinite(p.x2()), "Prolate(1e153) x2() must be finite");
  require(std::isfinite(p.psi(0.25)) && std::isfinite(p.chi(0.25)) && std::isfinite(p.g(0.5)),
          "Prolate(1e153) evaluations must be finite");
  for (double aj : p.a) require(std::isfinite(aj), "Prolate(1e153) monomial coeffs must be finite");
  for (double pj : p.pg()) require(std::isfinite(pj), "Prolate(1e153) pg coeffs must be finite");
  std::printf("PASS large-c-parenthesization\n");
}

void testValidControls() {
  omm::Prolate p5(5.0, 48, 14);
  require(std::isfinite(p5.mass) && p5.mass > 0.0, "Prolate(5.0) positive finite mass");
  require(std::fabs(p5.chihat(0.0) - 1.0) < 1e-11, "Prolate(5.0) chihat(0) == 1");
  require(std::fabs(p5.g(1.0) - 1.0) < 1e-12, "Prolate(5.0) g(1) == 1");
  require(std::isfinite(p5.x2()) && p5.x2() > 0.0 && p5.x2() < 1.0, "Prolate(5.0) x2 in (0, 1)");

  omm::Prolate p30(5.0, 48, 30);
  require(std::isfinite(p30.mass) && std::fabs(p30.psi(0.3) - p5.psi(0.3)) < 1e-10,
          "Prolate(5.0, 48, 30) matches degree 14 fit");
  std::printf("PASS valid-controls\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  auto run = [&](const char* name, void (*fn)()) {
    if (only.empty() || only == name) fn();
  };
  run("degree-overflow-nan", testDegreeOverflowNan);
  run("int-max-bounds", testIntMaxBounds);
  run("large-c-parenthesization", testLargeCParenthesization);
  run("valid-controls", testValidControls);
  std::printf("prolate_guards_test: ok\n");
  return 0;
}
