// Regression test for b2::symmetryTruth input & keep-index bounds validation.
#include "boltz2sym.h"
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
of3::PermInput makeValid(int n, int D) {
  of3::PermInput P;
  P.n = n; P.dense = D;
  P.asym.assign((size_t)n, 0);
  P.ent.assign((size_t)n, 0);
  P.ri.resize((size_t)n);
  for (int i = 0; i < n; ++i) P.ri[(size_t)i] = i;
  P.name.assign((size_t)n * (size_t)D, "");
  for (int i = 0; i < n; ++i) if (D > 0) P.name[(size_t)i * (size_t)D] = "CA";
  P.xt.assign((size_t)n * (size_t)D * 3u, 1.0);
  P.gm.assign((size_t)n * (size_t)D, 1.0);
  return P;
}
template <class Ex, class Fn>
void expectThrow(const char* name, Fn&& fn) {
  try { fn(); } catch (const Ex&) { return; }
  throw std::runtime_error(std::string(name) + ": expected exception");
}
}  // namespace

int main() {
  std::mt19937_64 rng(7);
  std::vector<double> xtOut, gmOut;

  // 1. Negative keep index
  {
    auto P = makeValid(2, 2);
    expectThrow<std::out_of_range>("negative keep", [&] {
      b2::symmetryTruth(P, {-1}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  // 2. keep index >= P.n
  {
    auto P = makeValid(2, 2);
    expectThrow<std::out_of_range>("keep >= P.n", [&] {
      b2::symmetryTruth(P, {2}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  // 3. Non-empty keep with P.n == 0
  {
    auto P = makeValid(0, 2);
    expectThrow<std::out_of_range>("keep with n=0", [&] {
      b2::symmetryTruth(P, {0}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  // 4. Negative dense / negative P.n
  {
    auto P = makeValid(1, 1); P.dense = -1;
    expectThrow<std::invalid_argument>("negative dense", [&] {
      b2::symmetryTruth(P, {}, {}, {}, rng, xtOut, gmOut);
    });
    auto P2 = makeValid(0, 1); P2.n = -1;
    expectThrow<std::invalid_argument>("negative P.n", [&] {
      b2::symmetryTruth(P2, {}, {}, {}, rng, xtOut, gmOut);
    });
  }
  // 5. Truncated P.asym / P.ent / P.name / P.xt / P.gm / xp / standard / P.ri
  {
    auto P = makeValid(2, 2); P.asym.pop_back();
    expectThrow<std::invalid_argument>("short asym", [&] {
      b2::symmetryTruth(P, {0}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  {
    auto P = makeValid(2, 2); P.name.pop_back();
    expectThrow<std::invalid_argument>("short name", [&] {
      b2::symmetryTruth(P, {0}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  {
    auto P = makeValid(2, 2); P.xt.pop_back();
    expectThrow<std::invalid_argument>("short xt", [&] {
      b2::symmetryTruth(P, {0}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  {
    auto P = makeValid(2, 2); P.gm.pop_back();
    expectThrow<std::invalid_argument>("short gm", [&] {
      b2::symmetryTruth(P, {0}, std::vector<double>(6, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  {
    auto P = makeValid(2, 2);
    expectThrow<std::invalid_argument>("short xp", [&] {
      b2::symmetryTruth(P, {0, 1}, std::vector<double>(3, 0.0), {"ALA", "GLY"}, rng, xtOut, gmOut);
    });
    expectThrow<std::invalid_argument>("short standard", [&] {
      b2::symmetryTruth(P, {0, 1}, std::vector<double>(12, 0.0), {"ALA"}, rng, xtOut, gmOut);
    });
  }
  {
    auto P = makeValid(2, 2);
    P.perms[{0, 0}] = {{"CA"}};
    P.ri.clear();
    expectThrow<std::invalid_argument>("short ri with perms", [&] {
      b2::symmetryTruth(P, {0}, std::vector<double>(6, 0.0), {""}, rng, xtOut, gmOut);
    });
  }
  // 6. Valid smoke case
  {
    auto P = makeValid(2, 2);
    auto rep = b2::symmetryTruth(P, {0, 1}, std::vector<double>(12, 1.0), {"ALA", "GLY"}, rng, xtOut, gmOut);
    (void)rep;
    if (xtOut.size() != 12 || gmOut.size() != 4) throw std::runtime_error("valid output size mismatch");
  }
  std::puts("boltz2sym_input_bounds_test: ok");
  return 0;
}
