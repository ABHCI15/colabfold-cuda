/* Regression tests for sampleD() cutoff-ratio overflow and Rng::pick/sample bounds
 * in grad/boltz2contact.h.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Igrad \
 *     grad/boltz2contact_rng_cutoff_test.cpp -o /tmp/b2ct_rc && /tmp/b2ct_rc
 */
#include "boltz2contact.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. sampleD() overflow on wide finite cutoff range (cutoffMin=1e-200, cutoffMax=1e200)
  {
    const b2contact::Token t0{0, 0, b2contact::NONPOLYMER, true, {{{0.f, 0.f, 0.f}}}};
    const b2contact::Token t1{1, 0, b2contact::PROTEIN, true, {{{1e10f, 0.f, 0.f}}}};
    b2contact::Options o;
    o.pocketProp = 1.0;
    o.contactProp = 0.0;
    o.geometricP = 0.0;
    o.cutoffMin = 1e-200;
    o.cutoffMax = 1e200;
    int rcalls = 0;
    b2contact::Rng r;
    r.random = [&]() { return rcalls++ == 0 ? 0.5 : (rcalls == 2 ? 0.5 : 1.0); };
    r.pick = [](int) { return 0; };
    r.geometric = [](double) { return 1L; };
    r.sample = [](int, int) { return std::vector<int>{0}; };
    // At u = 0.5, geometric mean of 1e-200 and 1e200 is 1.0 A (NOT +Inf!), so 1e10 A pair must stay unconditioned.
    const auto C = b2contact::sample({t0, t1}, o, r);
    require(!C.conditioned(), "wide cutoff range at u=0.5 must evaluate to ~1.0 A, not +Inf");
  }
  std::printf("PASS b2contact::sample sampleD() log-space overflow guard\n");

  // 2. Out-of-range custom Rng::pick and Rng::sample indices must throw std::out_of_range
  {
    const b2contact::Token t0{0, 0, b2contact::PROTEIN, true, {{{0.f, 0.f, 0.f}}}};
    const b2contact::Token t1{0, 20, b2contact::PROTEIN, true, {{{1.f, 0.f, 0.f}}}};
    b2contact::Options o;
    o.pocketProp = 0.0;
    o.contactProp = 0.5;
    for (int badKind : {0, 1}) {
      int calls = 0;
      b2contact::Rng r;
      r.random = [&]() { return calls++ == 0 ? 0.1 : 0.9; };
      r.pick = [badKind](int bound) { return badKind == 0 ? -1 : bound; };
      r.geometric = [](double) { return 1L; };
      r.sample = [](int, int) { return std::vector<int>{}; };
      bool caught = false;
      try {
        (void)b2contact::sample({t0, t1}, o, r);
      } catch (const std::out_of_range&) {
        caught = true;
      }
      require(caught, "out-of-range Rng::pick must throw std::out_of_range");
    }

    // Out-of-range Rng::sample in pocket selection
    const b2contact::Token lig{0, 0, b2contact::NONPOLYMER, true, {{{0.f, 0.f, 0.f}}}};
    const b2contact::Token prot{1, 0, b2contact::PROTEIN, true, {{{1.f, 0.f, 0.f}}}};
    b2contact::Options po;
    po.pocketProp = 1.0;
    po.contactProp = 0.0;
    po.geometricP = 0.5;
    int pcalls = 0;
    b2contact::Rng pr;
    pr.random = [&]() { return pcalls++ == 0 ? 0.1 : (pcalls == 2 ? 0.5 : 1.0); };
    pr.pick = [](int) { return 0; };
    pr.geometric = [](double) { return 1L; };
    pr.sample = [](int count, int) { return std::vector<int>{count}; };
    bool caughtSample = false;
    try {
      (void)b2contact::sample({lig, prot}, po, pr);
    } catch (const std::out_of_range&) {
      caughtSample = true;
    }
    require(caughtSample, "out-of-range Rng::sample must throw std::out_of_range");
  }
  std::printf("PASS b2contact::sample Rng::pick & Rng::sample bounds\n");
  return 0;
}
