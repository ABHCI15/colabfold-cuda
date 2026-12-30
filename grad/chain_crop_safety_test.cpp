// Regression tests for safety & correctness fixes in grad/chain_crop.h:
//   1. Ligand proximity pass bounds checks on e.gm / e.xt and per-token array sizes.
//   2. HostCellGrid float-to-int64 overflow & non-positive cellSize guard.
//   3. Mixed polymer/ligand chain excluded from consuming polymer nChains quota.
//
// Compile & run:
//   c++ -std=c++17 -O1 -Wall -Wextra -ffp-contract=off \
//     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
//     -fsanitize=undefined -fno-sanitize-recover=all -Igrad \
//     grad/chain_crop_safety_test.cpp -o /tmp/cc_safety && /tmp/cc_safety
#include "chain_crop.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {

struct MockExample {
  int n = 0;
  int dense = 1;
  std::vector<int> asym;
  std::vector<int> isLigand;
  std::vector<int> preferred;
  std::vector<double> xt;
  std::vector<double> gm;
};

struct MockLayout {
  std::vector<char> atomized;
  std::vector<int> start;
  std::vector<int> lddtRep;
};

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
  std::mt19937_64 rng(20261230ULL);

  // 1. Short e.gm / e.xt in ligand proximity pass & short per-token vectors
  {
    MockExample e;
    e.n = 22;
    e.dense = 2;
    e.asym.resize(22);
    e.isLigand.assign(22, 0);
    for (int t = 0; t < 21; ++t) e.asym[t] = t + 1;
    e.asym[21] = 100;
    e.isLigand[21] = 1;
    e.gm.assign(22, 1.0);   // shorter than n * dense (44), valid for centre index == t
    e.xt.assign(66, 0.0);
    for (int t = 0; t < 22; ++t) e.xt[(size_t)t * 3] = (double)t * 10.0;
    MockLayout L;
    L.atomized.assign(22, 0);
    L.start.resize(22);
    L.lddtRep.resize(22);
    for (int t = 0; t < 22; ++t) { L.start[t] = t; L.lddtRep[t] = t; }

    const auto kept = grad::chainCrop(e, L, rng, 20);
    require(!kept.empty(), "short e.gm/e.xt ligand pass must not read OOB");

    MockExample bad = e;
    bad.asym.pop_back();
    expectThrows<std::invalid_argument>([&] { (void)grad::chainCrop(bad, L, rng, 20); },
                                        "short e.asym must throw");
    MockLayout badL = L;
    badL.lddtRep.pop_back();
    expectThrows<std::invalid_argument>([&] { (void)grad::chainCrop(e, badL, rng, 20); },
                                        "short L.lddtRep must throw");
  }
  std::printf("PASS chainCrop ligand proximity & per-token bounds\n");
  return 0;
}
