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

  // 3. of3::permuteTruth() negative keep, short xp, and short P.xt/P.gm
  {
    of3::PermInput P;
    P.n = 1; P.dense = 1; P.ent = {1}; P.sym = {0}; P.asym = {0}; P.molTok = {0};
    P.ri = {0}; P.centre = {0}; P.ligand = {0}; P.name = {"CA"}; P.xt = {0, 0, 0}; P.gm = {1};
    std::vector<double> xt, gm;
    expectThrows<std::out_of_range>([&] { of3::permuteTruth(P, {-1}, {0, 0, 0}, xt, gm); },
                                    "permuteTruth negative keep must throw");
    expectThrows<std::out_of_range>([&] { of3::permuteTruth(P, {1}, {0, 0, 0}, xt, gm); },
                                    "permuteTruth keep >= P.n must throw");

    of3::PermInput P2;
    P2.n = 1; P2.dense = 2; P2.ent = {1}; P2.sym = {0}; P2.asym = {0}; P2.molTok = {0};
    P2.ri = {0}; P2.centre = {-1}; P2.ligand = {0}; P2.name = {"OD1", "OD2"};
    P2.xt = {0, 0, 0, 1, 0, 0}; P2.gm = {1, 1};
    P2.perms[{0, 0}] = {{"OD1", "OD2"}, {"OD2", "OD1"}};
    expectThrows<std::invalid_argument>([&] { of3::permuteTruth(P2, {0}, {}, xt, gm); },
                                        "permuteTruth short xp must throw");

    of3::PermInput P3;
    P3.n = 1; P3.dense = 2; P3.ent = {1}; P3.sym = {0}; P3.asym = {0}; P3.molTok = {0};
    P3.ri = {0}; P3.centre = {0}; P3.ligand = {0}; P3.name = {"N", "CA"};
    P3.xt = {0, 0, 0}; P3.gm = {1};
    expectThrows<std::invalid_argument>([&] { of3::permuteTruth(P3, {0}, {0, 0, 0, 1, 0, 0}, xt, gm); },
                                        "permuteTruth short P.xt/P.gm must throw");
  }
  std::printf("PASS of3::permuteTruth bounds\n");
  return 0;
}
