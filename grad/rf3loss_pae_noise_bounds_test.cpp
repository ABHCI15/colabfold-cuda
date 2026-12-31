// Standalone ASan/UBSan regression test for grad/rf3loss.h:
// 1) paeLoss with K <= 0 (including K = -1) must return 0.0 without pointer-overflow UB.
// 2) noiseStart with empty/non-positive layout, short gm/xt/exists/atomized/rep/lddtRep/asym, and OOB rep/src.
// 3) capAtoms with D <= 0, out-of-range keep[k], short exists/atomized/start/lddtRep.
//
// Build & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -pthread
//       -I grad grad/rf3loss_pae_noise_bounds_test.cpp -o /tmp/rf3loss_pae_noise_bounds_test && /tmp/rf3loss_pae_noise_bounds_test
#include "rf3loss.h"

#include <cmath>
#include <cstring>
#include <iostream>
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

void testPaeNegativeAndZeroK() {
  rf3::Frames F;
  F.f = {{0, 1, 2}, {3, 4, 5}};
  F.has = {1, 1};
  F.ca = {1, 4};
  std::vector<double> x = {
      0, 0, 0,  1.5, 0, 0,  1.5, 1.5, 0,
      3, 0, 0,  4.5, 0, 0,  4.5, 1.5, 0,
  };
  std::vector<double> xt = x;
  std::vector<double> gm(6, 1.0);
  const double* nullLogits = nullptr;
  for (int badK : {0, -1}) {
    const double loss = rf3::paeLoss(F, 2, x, xt, gm, nullLogits, badK, 1.0, nullptr);
    check(loss == 0.0, "rf3::paeLoss returns 0 for K<=0 without pointer-overflow");
  }
}

void testNoiseStartBounds() {
  // 1. Non-positive L.n or L.dense returns empty cleanly.
  {
    of3::Layout L;
    L.n = 0;
    L.dense = 0;
    check(rf3::noiseStart(L, {}, {}, {}).empty(), "noiseStart returns empty for L.n<=0");
    L.n = 2;
    L.dense = -1;
    check(rf3::noiseStart(L, {0, 0}, {}, {}).empty(), "noiseStart returns empty for L.dense<=0");
  }

  // 2. Short gm/xt/exists/atomized/rep/lddtRep/asym and out-of-range rep/lddtRep must not OOB-read.
  {
    of3::Layout L;
    L.n = 3;
    L.dense = 2;
    L.exists = {1, 1, 1};        // shorter than L.n * L.dense = 6
    L.atomized = {0};            // shorter than L.n = 3
    L.rep = {99, 0};             // OOB rep=99 and shorter than L.n
    L.lddtRep = {100};           // OOB cen=100 and shorter than L.n
    std::vector<int> asym = {0, 0};  // shorter than L.n
    std::vector<double> xt = {1.0, 2.0, 3.0};
    std::vector<double> gm = {1.0};
    const auto out = rf3::noiseStart(L, asym, xt, gm);
    check(out.size() == 3 * 2 * 3, "noiseStart handles short/OOB vectors cleanly");
    check(out[0] == 1.0 && out[1] == 2.0 && out[2] == 3.0, "noiseStart preserves valid resolved atom 0");
    for (double v : out) check(std::isfinite(v), "noiseStart output is finite");
  }

  // 3. Nearest-resolved fallback with OOB L.rep[toks[best]] must not OOB-read rf3Start.
  {
    of3::Layout L;
    L.n = 2;
    L.dense = 1;
    L.exists = {1, 1};
    L.atomized = {0, 0};
    L.rep = {50, 1};
    L.lddtRep = {0, 1};
    std::vector<int> asym = {0, 0};
    std::vector<double> xt = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::vector<double> gm = {1.0, 0.0};
    const auto out = rf3::noiseStart(L, asym, xt, gm);
    check(out.size() == 6 && out[0] == 1.0 && out[3] == 0.0, "noiseStart guards OOB src rep in chain fallback");
  }
}

void testCapAtomsBounds() {
  // 1. D <= 0 must not produce negative/huge index in L.exists.
  {
    of3::Layout L;
    L.n = 2;
    L.dense = -1;
    int atomsIn = -1;
    const auto kept = rf3::capAtoms(L, {0, 1}, -1, {}, {}, 1, &atomsIn);
    check(atomsIn == 0 && kept.size() == 2, "capAtoms handles D <= 0 safely");
  }

  // 2. Out-of-range keep[k], short L.exists, short atomized/start/lddtRep when atoms > maxAtoms.
  {
    of3::Layout L;
    L.n = 2;
    L.dense = 2;
    L.exists = {1, 1, 1};   // shorter than 4
    L.atomized = {1};       // shorter than 2
    L.start = {0};          // shorter than 2
    L.lddtRep = {};         // shorter than 2
    std::vector<double> xt = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    std::vector<double> gm = {1.0, 1.0};
    int atomsIn = -1;
    const auto kept = rf3::capAtoms(L, {-1, 0, 1, 5}, 0, xt, gm, 1, &atomsIn);
    check(atomsIn == 3, "capAtoms counts only in-bounds exists entries");
    check(kept.size() <= 4, "capAtoms completes safely with OOB keep and short layout vectors");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--case=", 7) == 0) only = argv[i] + 7;
  }
  auto run = [&](const char* name, auto fn) {
    if (only.empty() || only == name) fn();
  };
  run("pae-neg-k", testPaeNegativeAndZeroK);
  run("noise-start", testNoiseStartBounds);
  run("cap-atoms", testCapAtomsBounds);

  if (gFails) {
    std::cerr << "rf3loss_pae_noise_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "rf3loss_pae_noise_bounds_test PASSED\n";
  return 0;
}
