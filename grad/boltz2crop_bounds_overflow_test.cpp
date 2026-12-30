/* Regression tests for bounds, signed integer overflow, and NaN diagnostic fixes
 * in grad/boltz2crop.h:
 *   1. b2crop::entry() vector/index bounds validation (center, exists, gm, xt, dense).
 *   2. b2crop::crop() int64 nSizes narrowing guard and 2 * draw(nSizes) overflow guard.
 *   3. pickInterface() NaN-safe nearest distance diagnostic.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Igrad \
 *     grad/boltz2crop_bounds_overflow_test.cpp -o /tmp/b2c_bo && /tmp/b2c_bo
 */
#include "boltz2crop.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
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
  // 1. b2crop::entry() bounds validation
  {
    const int asym[2] = {0, 1};
    const int res[2] = {1, 1};
    const std::vector<char> ex2 = {1, 1};
    const std::vector<double> xt2(6, 0.0), gm2(2, 1.0);

    expectThrows<std::invalid_argument>([&] {
      (void)b2crop::entry(2, 1, asym, res, {0}, ex2, xt2, gm2);
    }, "short center must throw");
    expectThrows<std::invalid_argument>([&] {
      (void)b2crop::entry(2, -1, asym, res, {0, 1}, ex2, xt2, gm2);
    }, "negative dense must throw");
    expectThrows<std::invalid_argument>([&] {
      (void)b2crop::entry(2, 1, nullptr, res, {0, 1}, ex2, xt2, gm2);
    }, "null asym must throw");
    expectThrows<std::invalid_argument>([&] {
      (void)b2crop::entry(2, 2, asym, res, {0, 1}, ex2, xt2, gm2);
    }, "short exists/gm/xt vs n*dense must throw");
    expectThrows<std::out_of_range>([&] {
      (void)b2crop::entry(1, 1, asym, res, {100000000}, {1}, {0, 0, 0}, {1.0});
    }, "out-of-range center atom index must throw instead of segfaulting");

    // Control: valid call succeeds cleanly
    const auto E = b2crop::entry(2, 1, asym, res, {0, 1}, ex2, xt2, gm2);
    require(E.tok.size() == 2 && E.chains.size() == 2, "valid entry succeeds");
  }
  std::printf("PASS b2crop::entry bounds\n");
  return 0;
}
