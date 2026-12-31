// Standalone regression test for NaN/non-finite admission, float-to-size_t cast overflow,
// negative dimensions, divide-by-zero, and INT_MAX arithmetic guards in af3/src/deep_msa_plan.h.
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all af3/test_deep_msa_plan_guards.cpp -o /tmp/test_deep_msa_plan_guards && /tmp/test_deep_msa_plan_guards
#include "src/deep_msa_plan.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

DeepMsaInputs makeBase() {
  DeepMsaInputs in;
  in.n = 256;
  in.C = 128;
  in.Cm = 64;
  in.outerCh = 32;
  in.rawRows = 4096;
  in.numMsa = 1024;
  in.native = true;
  in.hasMsaBlocks = true;
  in.fast = true;
  in.pair16 = true;
  in.ccMajor = 8;
  in.cc = 80;
  in.fitsOpmOut80Smem = true;
  in.freeBytes = 20e9;
  in.shortPairRoom = 20e9;
  in.seeds = {35846ULL};
  in.lastPass = 0;
  return in;
}

void testBalBiDivZeroAndOverflow() {
  require(deepMsaBalBi(16, 0) == 1, "deepMsaBalBi(16, 0) must return 1 without SIGFPE");
  require(deepMsaBalBi(16, -4) == 1, "deepMsaBalBi(16, -4) must return 1");
  require(deepMsaBalBi(0, 8) == 0, "deepMsaBalBi(0, 8) must return 0");
  require(deepMsaBalBi(-5, 8) == 0, "deepMsaBalBi(-5, 8) must return 0");
  require(deepMsaBalBi(0, 0) == 0, "deepMsaBalBi(0, 0) must return 0");
  const int hi = deepMsaBalBi(INT_MAX, 8);
  require(hi >= 1 && hi <= 8, "deepMsaBalBi(INT_MAX, 8) must stay in [1, 8] without signed overflow");
  require(deepMsaBalBi(16, 16) == 16, "valid control cap >= rowsN");
  require(deepMsaBalBi(17, 10) == 10 || deepMsaBalBi(17, 10) == 9 || deepMsaBalBi(17, 10) == 12,
          "valid control positive");
  std::printf("PASS balbi-divzero-and-overflow\n");
}

void testNanAndNonFiniteAdmission() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  {
    auto in = makeBase();
    in.freeBytes = qnan;
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits, "NaN freeBytes must be rejected (fits == false)");
  }
  {
    auto in = makeBase();
    in.pendingBytes = qnan;
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits, "NaN needBytes (from pendingBytes) must be rejected (fits == false)");
  }
  {
    auto in = makeBase();
    in.freeBytes = inf;
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits, "non-finite +inf freeBytes must be rejected (fits == false)");
  }
  {
    auto in = makeBase();
    in.pendingBytes = inf;
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits, "non-finite +inf needBytes must be rejected (fits == false)");
  }
  {
    auto in = makeBase();
    in.freeBytes = -inf;
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits, "-inf freeBytes must be rejected (fits == false)");
  }
  std::printf("PASS nan-and-nonfinite-admission\n");
}

void testNegativeDimensions() {
  for (int which = 0; which < 4; ++which) {
    auto in = makeBase();
    if (which == 0) in.n = -1;
    if (which == 1) in.C = -1;
    if (which == 2) in.Cm = -1;
    if (which == 3) in.outerCh = -1;
    const auto p = computeDeepMsaPlan(in);
    require(!p.fits, "negative dimension must be rejected (fits == false)");
  }
  std::printf("PASS negative-dimensions\n");
}

void testFloatCastOverflow() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // pendingCache = -1.0 on ordinary-room branch (deepMsaFloor must match pendingCache = 0.0, no cast UB)
  {
    auto in0 = makeBase();
    in0.pendingCache = 0.0;
    const auto p0 = computeDeepMsaPlan(in0);
    auto in = makeBase();
    in.pendingCache = -1.0;
    const auto p = computeDeepMsaPlan(in);
    require(p.fits && !p.clampShortPair, "ordinary branch with pendingCache=-1.0 fits");
    require(p.deepMsaFloor == p0.deepMsaFloor, "pendingCache=-1.0 must clamp to 0 and match pendingCache=0.0");
  }
  // pendingCache = 1e20 (> 2^64) on ordinary-room branch -> saturates to SIZE_MAX without UBSan float-cast-overflow
  {
    auto in = makeBase();
    in.pendingCache = 1e20;
    const auto p = computeDeepMsaPlan(in);
    require(p.fits && !p.clampShortPair, "ordinary branch with pendingCache=1e20 fits");
    require(p.deepMsaFloor == SIZE_MAX, "deepMsaFloor saturates to SIZE_MAX for pendingCache=1e20");
  }
  // pendingCache = NaN on ordinary-room branch -> clamped to 0 without UB
  {
    auto in = makeBase();
    in.pendingCache = qnan;
    const auto p = computeDeepMsaPlan(in);
    require(p.fits && !p.clampShortPair, "ordinary branch with pendingCache=NaN fits");
    require(p.deepMsaFloor > 0, "deepMsaFloor ignores NaN pendingCache");
  }
  // clampRem with huge leftBytes (> 2^64) on clamped branch (ordinaryBytes > leftBytes > 2^64)
  {
    auto in = makeBase();
    in.n = 10000000;
    in.C = 10000000;
    in.Cm = 1;
    in.outerCh = 0;
    in.hasMsaBlocks = false;
    in.freeBytes = 1e30;
    in.shortPairRoom = 1e20;
    const auto p = computeDeepMsaPlan(in);
    require(p.fits && p.clampShortPair && p.clampRem == SIZE_MAX,
            "clampRem saturates to SIZE_MAX for leftBytes=1e20");
  }
  // shortPairRoom = +inf on ordinary-room branch
  {
    auto in = makeBase();
    in.shortPairRoom = inf;
    const auto p = computeDeepMsaPlan(in);
    require(p.fits && !p.clampShortPair && p.deepMsaFloor > 0, "ordinary branch with shortPairRoom=+inf");
  }
  std::printf("PASS float-cast-overflow\n");
}

void testIntMaxOverflow() {
  // 1. msaNativeDrawCount with pass == INT_MAX (previously signed int overflow pass + 1)
  {
    const int d = msaNativeDrawCount(42ULL, INT_MAX, 16384, 16384);
    require(d >= 1 && d <= 16384, "msaNativeDrawCount(pass=INT_MAX) in [1, 16384]");
  }
  // 2. S == INT_MAX on plainOpm8 (Ada sm_89): previously (S + 63) & ~63 signed overflow
  {
    auto in = makeBase();
    in.C = 128;
    in.Cm = 64;
    in.outerCh = 32;
    in.ccMajor = 8;
    in.cc = 89;
    in.fp8Tensor = true;
    in.allowApprox = true;
    in.opm8Sm89 = true;
    in.rawRows = INT_MAX;
    in.seeds.clear();
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits && std::isfinite(p.opmPeakBytes), "S=INT_MAX plainOpm8 no overflow");
  }
  // 3. n == INT_MAX, S == INT_MAX on Hopper canOpm8Fused & canOpm16Fused & opm12Mx8
  {
    auto in = makeBase();
    in.n = INT_MAX;
    in.C = 128;
    in.Cm = 64;
    in.outerCh = 32;
    in.ccMajor = 9;
    in.cc = 90;
    in.hopperKernels = true;
    in.fp8TriHopper = true;
    in.rawRows = INT_MAX;
    in.seeds.clear();
    const auto p8 = computeDeepMsaPlan(in);
    require(p8.applies && !p8.fits && std::isfinite(p8.opmPeakBytes), "n=INT_MAX S=INT_MAX canOpm8Fused");

    in.fp8TriHopper = false;
    in.allowApprox = true;
    const auto p16 = computeDeepMsaPlan(in);
    require(p16.applies && !p16.fits && std::isfinite(p16.opmPeakBytes), "n=INT_MAX S=INT_MAX canOpm16Fused");

    in.hopperKernels = false;
    in.ccMajor = 12;
    in.cc = 120;
    in.opm12Mx8 = true;
    const auto p12 = computeDeepMsaPlan(in);
    require(p12.applies && !p12.fits && std::isfinite(p12.opmPeakBytes), "n=INT_MAX S=INT_MAX opm12Mx8");
  }
  // 4. n == INT_MAX - 1 on fusedOut90 && plainOpm8 (exercises deepMsaBalBi and bi4 check)
  {
    auto in = makeBase();
    in.n = INT_MAX - 1;
    in.C = 256;
    in.Cm = 64;
    in.outerCh = 32;
    in.ccMajor = 9;
    in.cc = 90;
    in.hopperKernels = true;
    in.fp8TriHopper = true;
    in.rawRows = 4096;
    in.seeds.clear();
    const auto p = computeDeepMsaPlan(in);
    require(p.applies && !p.fits && std::isfinite(p.opmPeakBytes), "n=INT_MAX-1 fusedOut90+plainOpm8");
  }
  std::printf("PASS int-max-overflow\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  auto run = [&](const char* name, void (*fn)()) {
    if (only.empty() || only == name) fn();
  };
  run("balbi-divzero", testBalBiDivZeroAndOverflow);
  run("nan-admission", testNanAndNonFiniteAdmission);
  run("neg-dims", testNegativeDimensions);
  run("float-cast-overflow", testFloatCastOverflow);
  run("int-max-overflow", testIntMaxOverflow);
  std::printf("test_deep_msa_plan_guards: ok\n");
  return 0;
}
