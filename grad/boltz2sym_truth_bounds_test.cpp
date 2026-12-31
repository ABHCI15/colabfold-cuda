// Standalone pure-CPU regression tests for b2::symmetryTruth() input bounds validation (grad/boltz2sym.h).
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread
//       -I grad grad/boltz2sym_truth_bounds_test.cpp -o /tmp/boltz2sym_truth_bounds_test && /tmp/boltz2sym_truth_bounds_test
#include "boltz2sym.h"

#include <climits>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

template <class Ex, class Fn>
void expectThrows(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const Ex&) {
    return;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << msg << " (wrong exception: " << e.what() << ")\n";
    ++gFails;
    return;
  }
  std::cerr << "FAIL: " << msg << " (did not throw)\n";
  ++gFails;
}

of3::PermInput makeValidTwoToken() {
  of3::PermInput P;
  P.n = 2;
  P.dense = 2;
  P.ent = {0, 0};
  P.sym = {0, 0};
  P.asym = {0, 0};
  P.molTok = {0, 1};
  P.ri = {1, 2};
  P.centre = {0, 2};
  P.ligand = {0, 0};
  P.name = {"N", "CA", "N", "CA"};
  P.xt = {
      0, 0, 0,  1.5, 0, 0,
      3, 0, 0,  4.5, 0, 0,
  };
  P.gm = {1, 1, 1, 1};
  return P;
}

void testInvalidInputsThrow() {
  const std::vector<int> keep = {0, 1};
  const std::vector<double> xp(12, 0.0);
  const std::vector<std::string> standard = {"ALA", "ALA"};
  std::mt19937_64 gen(11);
  std::vector<double> xtOut, gmOut;

  // Negative dense
  {
    auto P = makeValidTwoToken();
    P.dense = -1;
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    }, "negative P.dense must throw invalid_argument");
  }
  // Short asym / ent
  {
    auto P = makeValidTwoToken();
    P.asym.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    }, "short P.asym must throw invalid_argument");
  }
  {
    auto P = makeValidTwoToken();
    P.ent.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    }, "short P.ent must throw invalid_argument");
  }
  // Short name / gm / xt
  {
    auto P = makeValidTwoToken();
    P.name.resize(3);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    }, "short P.name must throw invalid_argument");
  }
  {
    auto P = makeValidTwoToken();
    P.gm.resize(3);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    }, "short P.gm must throw invalid_argument");
  }
  {
    auto P = makeValidTwoToken();
    P.xt.resize(11);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    }, "short P.xt must throw invalid_argument");
  }
  // Short xp / standard
  {
    auto P = makeValidTwoToken();
    std::vector<double> shortXp(11, 0.0);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, shortXp, standard, gen, xtOut, gmOut);
    }, "short xp must throw invalid_argument");
  }
  {
    auto P = makeValidTwoToken();
    std::vector<std::string> shortStd = {"ALA"};
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, shortStd, gen, xtOut, gmOut);
    }, "short standard must throw invalid_argument");
  }
  // Non-empty P.perms with short P.ri
  {
    auto P = makeValidTwoToken();
    P.perms[{0, 1}] = {{"N", "CA"}, {"CA", "N"}};
    P.ri.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::symmetryTruth(P, keep, xp, {"", ""}, gen, xtOut, gmOut);
    }, "non-empty P.perms with short P.ri must throw invalid_argument");
  }
  // Out-of-range keep indices (negative and >= P.n)
  {
    auto P = makeValidTwoToken();
    expectThrows<std::out_of_range>([&] {
      (void)b2::symmetryTruth(P, {-1, 0}, xp, standard, gen, xtOut, gmOut);
    }, "negative keep index must throw out_of_range");
    expectThrows<std::out_of_range>([&] {
      (void)b2::symmetryTruth(P, {0, 2}, xp, standard, gen, xtOut, gmOut);
    }, "keep index >= P.n must throw out_of_range");
  }
}

void testValidControls() {
  std::mt19937_64 gen(17);
  std::vector<double> xtOut, gmOut;

  // Empty keep (m == 0) with non-empty P returns combos == 1 and empty outputs.
  {
    auto P = makeValidTwoToken();
    const auto rep = b2::symmetryTruth(P, {}, {}, {}, gen, xtOut, gmOut);
    check(rep.combos == 1 && xtOut.empty() && gmOut.empty(),
          "m == 0 returns combos == 1 with empty xtOut/gmOut");
  }
  // Empty P (P.n == 0) with empty keep returns combos == 1 and empty outputs.
  {
    of3::PermInput P;
    P.n = 0;
    P.dense = 2;
    const auto rep = b2::symmetryTruth(P, {}, {}, {}, gen, xtOut, gmOut);
    check(rep.combos == 1 && xtOut.empty() && gmOut.empty(),
          "P.n == 0 with empty keep succeeds");
  }
  // Valid call with optional P.keyAsym empty and P.ri empty when P.perms is empty.
  {
    auto P = makeValidTwoToken();
    P.keyAsym.clear();
    P.ri.clear();
    const auto rep = b2::symmetryTruth(P, {0, 1}, P.xt, {"ALA", "ALA"}, gen, xtOut, gmOut);
    check(rep.combos == 1 && xtOut == P.xt && gmOut == P.gm,
          "valid call with empty optional keyAsym and empty perms/ri succeeds");
  }
}

}  // namespace

int main() {
  testInvalidInputsThrow();
  testValidControls();
  if (gFails) {
    std::cerr << "boltz2sym_truth_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "PASS boltz2sym_truth_bounds_test\n";
  return 0;
}
