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

  // 2. b2crop::crop() neighbourhood nSizes narrowing wrap & 2 * draw(nSizes) overflow UB guard
  {
    b2crop::Entry E;
    E.tok = {{0, 1, {0, 0, 0}, true, 1}};
    E.chains = {0};

    expectThrows<std::invalid_argument>([&] {
      (void)b2crop::crop(E, 4, 4, [](int k) { require(k > 0, "draw must never receive negative nSizes"); return 0; },
                         -1, {-1, -1}, INT_MIN, INT_MAX);
    }, "INT_MIN..INT_MAX range must throw instead of wrapping nSizes to INT_MIN");

    // min=-2, max=INT_MAX-1 -> nSizes = 1073741825, drawIdx = 1073741824 -> 2 * drawIdx overflows int32!
    const auto kept = b2crop::crop(E, 4, 4, [](int k) { return k - 1; }, -1, {-1, -1}, -2, INT_MAX - 1);
    require(kept.size() == 1 && kept[0] == 0, "large negative-to-positive neighbourhood range must not overflow");
  }
  std::printf("PASS b2crop::crop neighbourhood int64 guard\n");

  // 3. pickInterface() NaN-safe nearest distance diagnostic
  {
    b2crop::Entry E;
    E.tok = {
        {0, 0, {(double)NAN, 0.0, 0.0}, true, 1},
        {0, 1, {0.0, 0.0, 0.0}, true, 1},
        {1, 0, {25.0, 0.0, 0.0}, true, 1},
    };
    E.chains = {0, 1};
    bool caught = false;
    try {
      (void)b2crop::crop(E, 4, 4, [](int) { return 0; }, -1, {0, 1});
    } catch (const std::runtime_error& e) {
      caught = true;
      const std::string what = e.what();
      require(what.find("nearest 25") != std::string::npos && what.find("nearest nan") == std::string::npos,
              ("expected nearest ~25 A instead of nan, got: " + what).c_str());
    }
    require(caught, "pickInterface must throw when nearest finite pair is 25 A");
  }
  std::printf("PASS pickInterface NaN-safe nearest distance\n");
  return 0;
}
