/* Regression tests for numerical scaling, uint32 uniqPairs widening, and bounds
 * validation in grad/rf3sym.h:
 *   1. rf3sym::rmsAlign() extreme finite coordinate overflow (1e160) & underflow (1e-200)
 *      plus mismatched moving/fixed size check.
 *   2. rf3sym::residues() BatchGroup::uniqPairs uint32 widening (K_mov >= 65536).
 *   3. rf3sym::subunits(), groups(), and residues() negative/OOB index & buffer checks.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off -pthread -Igrad \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all \
 *     grad/rf3sym_safety_scale_test.cpp -o /tmp/rf3s_ss && /tmp/rf3s_ss
 */
#include "rf3sym.h"

#include <array>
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
  // 1. rf3sym::rmsAlign() extreme finite scales (1e160 overflow & 1e-200 underflow) + size check
  {
    for (double s : {1e160, 1e-200}) {
      const std::vector<std::array<double, 3>> moving = {{0, 0, 0}, {s, 0, 0}, {0, 2 * s, 0}, {0, 0, 3 * s}};
      const std::vector<std::array<double, 3>> fixed  = {{0, 0, 0}, {0, s, 0}, {-2 * s, 0, 0}, {0, 0, 3 * s}};
      double mm[3], R[3][3], mf[3];
      rf3sym::rmsAlign(fixed, moving, mm, R, mf);
      // Row-vector 90-deg rotation: (1,0,0) -> (0,1,0), (0,1,0) -> (-1,0,0), (0,0,1) -> (0,0,1)
      require(std::isfinite(R[0][0]) && std::fabs(R[0][0]) < 1e-12, "R[0][0] == 0");
      require(std::fabs(R[0][1] - 1.0) < 1e-12, "R[0][1] == 1");
      require(std::fabs(R[1][0] + 1.0) < 1e-12, "R[1][0] == -1");
      require(std::fabs(R[2][2] - 1.0) < 1e-12, "R[2][2] == 1");
    }

    const std::vector<std::array<double, 3>> f4 = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}};
    const std::vector<std::array<double, 3>> m1 = {{0, 0, 0}};
    double mm[3], R[3][3], mf[3];
    expectThrows<std::invalid_argument>([&] { rf3sym::rmsAlign(f4, m1, mm, R, mf); },
                                        "mismatched moving/fixed sizes must throw");
  }
  std::printf("PASS rf3sym::rmsAlign extreme-scale prescaling & size guard\n");

  // 2. rf3sym::residues() BatchGroup::uniqPairs uint32 widening (K_mov >= 65536)
  {
    const size_t K = 65537;
    const std::vector<char> ex = {1, 0, 1, 1, 0};
    const std::vector<double> x = {100, 0, 0,  0, 0, 0,  100, 0, 0,  0, 0, 0,  0, 0, 0};
    std::vector<double> xt = {50, 0, 0,  99, 0, 0,  100, 0, 0,  0, 0, 0,  0, 0, 0};
    std::vector<double> gm = {1, 1, 1, 0, 1};
    std::vector<int> r0(K, 3), r1(K, 4), r2(K, 4);
    r0[K - 1] = 0;
    r1[K - 1] = 4;
    r2[K - 1] = 1;
    rf3sym::residues({{r0, r1, r2}}, ex, x, xt, gm);
    require(xt[0] == 99.0, "K_mov >= 65536 must select exact optimal permutation r2 (xt[0] == 99), not wrap uint16_t");
  }
  std::printf("PASS rf3sym::residues uniqPairs uint32 widening\n");

  // 3. rf3sym::subunits(), groups(), and residues() negative/OOB index & buffer bounds
  {
    of3::PermInput P;
    P.n = 1; P.dense = 1; P.ent = {1}; P.asym = {1}; P.ri = {1};
    P.name = {"CA"}; P.xt = {0, 0, 0}; P.gm = {1};
    P.perms[{1, 1}] = {{"CA"}, {"CA"}};
    std::vector<double> x = {0, 0, 0}, xt = {0, 0, 0}, gm = {1};
    expectThrows<std::out_of_range>([&] { rf3sym::subunits(P, {-1}, x, xt, gm); },
                                    "subunits negative keep must throw");
    expectThrows<std::out_of_range>([&] { (void)rf3sym::groups(P, {-1}); },
                                    "groups negative keep must throw");

    of3::PermInput P2;
    P2.n = 4; P2.dense = 1; P2.ent = {1, 1, 1, 1}; P2.asym = {1, 1, 1, 1};
    P2.name = {"A", "B", "C", "D"};
    P2.xt = {0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3};
    P2.gm = {1, 1, 1, 1};
    std::vector<double> emptyXt, emptyGm;
    expectThrows<std::invalid_argument>([&] { rf3sym::subunits(P2, {0, 1, 2, 3}, P2.xt, emptyXt, emptyGm); },
                                        "subunits undersized output xt/gm must throw");

    std::vector<double> rx = {0, 0, 0, 1, 0, 0}, rxt = rx, rgm = {1, 1};
    expectThrows<std::out_of_range>([&] {
      rf3sym::residues({{{-1, 0}, {0, -1}}}, {1, 1}, rx, rxt, rgm);
    }, "residues negative slot in gs must throw");
    expectThrows<std::out_of_range>([&] {
      rf3sym::residues({{{0, 99}, {99, 0}}}, {1, 1}, rx, rxt, rgm);
    }, "residues OOB slot in gs must throw");
    expectThrows<std::out_of_range>([&] {
      rf3sym::residues({{{0, 1}, {1, 0}}}, {1, 1, 1}, rx, rxt, rgm);
    }, "residues active exists slot past gm/x/xt must throw");
  }
  std::printf("PASS rf3sym subunits/groups/residues bounds\n");
  return 0;
}
