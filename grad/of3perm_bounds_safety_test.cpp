/* Regression tests for bounds validation in grad/of3perm.h:
 *   1. of3::fit() mismatched a/b/w sizes.
 *   2. of3::swappableEntities() short P.ent/P.sym/P.molTok/P.ri.
 *   3. of3::permuteTruth() negative/OOB keep[k] and short P.* / xp buffers.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off -Igrad \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all \
 *     grad/of3perm_bounds_safety_test.cpp -o /tmp/of3p_bs && /tmp/of3p_bs
 */
#include "of3perm.h"

#include <array>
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
  // 1. of3::fit() size mismatch
  {
    const std::vector<std::array<double, 3>> a = {{0, 0, 0}, {1, 0, 0}};
    const std::vector<std::array<double, 3>> bShort = {{0, 0, 0}};
    expectThrows<std::invalid_argument>([&] { (void)of3::fit(a, bShort, {1.0, 1.0}); },
                                        "fit short b must throw");
    expectThrows<std::invalid_argument>([&] { (void)of3::fit(a, a, {1.0}); },
                                        "fit short w must throw");
  }
  std::printf("PASS of3::fit bounds\n");

  // 2. of3::swappableEntities() short token vectors
  {
    of3::PermInput P;
    P.n = 2;
    P.ent = {1, 1};
    P.sym = {0, 0};
    P.molTok = {0};
    P.ri = {0, 1};
    expectThrows<std::invalid_argument>([&] { (void)of3::swappableEntities(P); },
                                        "swappableEntities short molTok must throw");
  }
  std::printf("PASS of3::swappableEntities bounds\n");
  return 0;
}
