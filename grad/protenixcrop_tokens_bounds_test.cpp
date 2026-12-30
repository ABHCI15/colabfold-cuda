/* Regression tests for bounds and pointer-overflow UB guards in pxcrop::tokens()
 * (grad/protenixcrop.h).
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Igrad \
 *     grad/protenixcrop_tokens_bounds_test.cpp -o /tmp/pxc_tb && /tmp/pxc_tb
 */
#include "protenixcrop.h"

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
  const int asym[2] = {0, 1};
  const int uid[2] = {10, 20};
  const std::vector<char> ex2 = {1, 1};
  const std::vector<double> xt2(6, 0.0), gm2(2, 1.0);

  expectThrows<std::invalid_argument>([&] {
    (void)pxcrop::tokens(2, -1, asym, {-1, -1}, ex2, uid, xt2, gm2);
  }, "negative dense must throw instead of triggering pointer-overflow UB");
  expectThrows<std::invalid_argument>([&] {
    (void)pxcrop::tokens(2, 1, nullptr, {0, 1}, ex2, uid, xt2, gm2);
  }, "null asym must throw");
  expectThrows<std::invalid_argument>([&] {
    (void)pxcrop::tokens(2, 1, asym, {0, 1}, ex2, nullptr, xt2, gm2);
  }, "null uid must throw");
  expectThrows<std::invalid_argument>([&] {
    (void)pxcrop::tokens(2, 1, asym, {0}, ex2, uid, xt2, gm2);
  }, "short centre must throw");
  expectThrows<std::invalid_argument>([&] {
    (void)pxcrop::tokens(2, 2, asym, {0, 1}, ex2, uid, xt2, gm2);
  }, "short exists must throw");
  expectThrows<std::out_of_range>([&] {
    (void)pxcrop::tokens(2, 1, asym, {10, 1}, ex2, uid, xt2, gm2);
  }, "out-of-range centre atom index must throw");
  expectThrows<std::out_of_range>([&] {
    (void)pxcrop::tokens(2, 1, asym, {0, 1}, ex2, uid, {0.0, 0.0, 0.0}, gm2);
  }, "short xt for centre[1] must throw");

  // Control: valid call and dense == 0 call succeed cleanly.
  const auto ok1 = pxcrop::tokens(2, 1, asym, {0, 1}, ex2, uid, xt2, gm2);
  require(ok1.size() == 2 && ok1[0].uid == 10 && ok1[1].uid == 20 && ok1[0].atoms == 1, "valid tokens");
  const auto ok0 = pxcrop::tokens(2, 0, asym, {-1, -1}, {}, uid, {}, {});
  require(ok0.size() == 2 && ok0[0].atoms == 0, "dense == 0 succeeds cleanly");

  std::printf("PASS protenixcrop_tokens_bounds_test\n");
  return 0;
}
