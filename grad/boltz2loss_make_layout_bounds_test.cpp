// Standalone pure-CPU regression tests for b2::makeLayout() bounds and null-pointer guards (grad/boltz2loss.h).
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread
//       -I grad grad/boltz2loss_make_layout_bounds_test.cpp -o /tmp/boltz2loss_make_layout_bounds_test && /tmp/boltz2loss_make_layout_bounds_test
#include "boltz2loss.h"

#include <climits>
#include <iostream>
#include <stdexcept>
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

of3::Layout makeManualLayout(int n, int dense) {
  of3::Layout L;
  L.n = n;
  L.dense = dense;
  if (n > 0) {
    L.start.assign((size_t)n, 0);
    L.ligand.assign((size_t)n, 0);
    L.asym.assign((size_t)n, 0);
    L.protein.assign((size_t)n, 1);
    L.dna.assign((size_t)n, 0);
    L.rna.assign((size_t)n, 0);
    for (int t = 0; t < n; ++t) L.start[(size_t)t] = dense > 0 ? t * dense : -1;
    if (dense > 0) L.exists.assign((size_t)n * (size_t)dense, 1);
  }
  return L;
}

void testInvalidLayoutsThrow() {
  const std::vector<int> dummyNames(64, 0);

  // Negative n / dense
  {
    auto L = makeManualLayout(1, 1);
    L.n = -1;
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "negative L.n must throw invalid_argument");
  }
  {
    auto L = makeManualLayout(1, 1);
    L.dense = -1;
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "negative L.dense must throw invalid_argument");
  }
  // Short token arrays
  {
    auto L = makeManualLayout(2, 1);
    L.start.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "short L.start must throw invalid_argument");
  }
  {
    auto L = makeManualLayout(2, 1);
    L.ligand.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "short L.ligand must throw invalid_argument");
  }
  {
    auto L = makeManualLayout(2, 1);
    L.asym.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "short L.asym must throw invalid_argument");
  }
  {
    auto L = makeManualLayout(2, 1);
    L.protein.resize(1);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "short L.protein must throw invalid_argument");
  }
  // Short exists
  {
    auto L = makeManualLayout(2, 3);
    L.exists.resize(5);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, dummyNames.data(), nullptr, nullptr);
    }, "short L.exists must throw invalid_argument");
  }
  // Null names for non-modified polymer with existing atom (protein and nucleotide)
  {
    auto L = makeManualLayout(1, 2);
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, nullptr, nullptr, nullptr);
    }, "null names for non-modified protein with exists != 0 must throw invalid_argument");
  }
  {
    auto L = makeManualLayout(1, 2);
    L.protein = {0};
    L.dna = {1};
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, nullptr, nullptr, nullptr);
    }, "null names for nucleotide with exists != 0 must throw invalid_argument");
  }
  // Ligand chain with L.dense == 0 (would divide by zero in B.ligandChain[a / L.dense])
  {
    auto L = makeManualLayout(3, 0);
    L.ligand = {1, 1, 1};
    L.protein = {0, 0, 0};
    L.start = {0, 1, 2};
    expectThrows<std::invalid_argument>([&] {
      (void)b2::makeLayout(L, nullptr, nullptr, nullptr);
    }, "ligand atoms with L.dense == 0 must throw invalid_argument");
  }
  // Ligand chain with out-of-range L.start[t] >= n * dense (would write past B.ligandChain)
  {
    auto L = makeManualLayout(3, 2);
    L.ligand = {1, 1, 1};
    L.protein = {0, 0, 0};
    L.start = {0, 2, 100};
    expectThrows<std::out_of_range>([&] {
      (void)b2::makeLayout(L, nullptr, nullptr, nullptr);
    }, "ligand atom index >= n * dense must throw out_of_range");
  }
}

void testValidControls() {
  // Empty layout (L.n == 0) with names == nullptr
  {
    of3::Layout L;
    L.n = 0;
    L.dense = 0;
    auto B = b2::makeLayout(L, nullptr, nullptr, nullptr);
    check(B.n == 0 && B.rep.empty() && B.ligandChain.empty(), "L.n == 0 with null names succeeds");
  }
  // Ligand-only layout with names == nullptr
  {
    auto L = makeManualLayout(3, 2);
    L.ligand = {1, 1, 1};
    L.protein = {0, 0, 0};
    L.start = {0, 2, 4};
    auto B = b2::makeLayout(L, nullptr, nullptr, nullptr);
    check(B.chains.size() == 1 && B.ligandChain == std::vector<int>({0, 0, 0}),
          "ligand-only layout with null names succeeds");
  }
  // Empty ligand tokens (L.start[t] == -1) with L.dense == 0 and null names
  {
    auto L = makeManualLayout(3, 0);
    L.ligand = {1, 1, 1};
    L.protein = {0, 0, 0};
    L.start = {-1, -1, -1};
    auto B = b2::makeLayout(L, nullptr, nullptr, nullptr);
    check(B.chains.empty() && B.ligandChain == std::vector<int>({-1, -1, -1}),
          "empty ligand tokens (start == -1) succeed");
  }
  // Modified protein with names == nullptr
  {
    auto L = makeManualLayout(1, 2);
    const int mod[1] = {1};
    auto B = b2::makeLayout(L, nullptr, nullptr, mod);
    check(B.rep[0] == 0 && B.center[0] == 0, "modified protein with null names succeeds");
  }
}

}  // namespace

int main() {
  testInvalidLayoutsThrow();
  testValidControls();
  if (gFails) {
    std::cerr << "boltz2loss_make_layout_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "PASS boltz2loss_make_layout_bounds_test\n";
  return 0;
}
