// Standalone CPU regression for signed-int overflow UB in af3/src/sp_conf.h:
// seer16Elems, hopperEligible, and ampereEligible.
#include "src/sp_conf.h"

#include <climits>
#include <cstdint>
#include <cstdio>

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL sp_conf_overflow_test: %s\n", msg);
    ++failCount;
  }
}

sp_conf::CommonGate makeValidCommon(int n) {
  sp_conf::CommonGate g{};
  g.enabled = true;
  g.sparseAllowed = true;
  g.approx2 = true;
  g.allowApprox = true;
  g.fast = true;
  g.confHalf = true;
  g.trunkPair16 = true;
  g.world = 1;
  g.maskAllOnes = true;
  g.pairMaskNull = true;
  g.confC = 128;
  g.confHeads = 4;
  g.confDim = 32;
  g.confBlocks = 4;
  g.allBlockDimsMatch = true;
  g.n = n;
  return g;
}

}  // namespace

int main() {
  // 1. seer16Elems(INT_MAX) must not overflow (n + 63) in signed int.
  {
    const size_t n = (size_t)INT_MAX;
    const size_t expected = n * ((n + 63u) / 64u) * 128u;
    const size_t got = sp_conf::seer16Elems(INT_MAX);
    check(got == expected, "seer16Elems(INT_MAX) exact size_t product");
    check(sp_conf::seer16Elems(0) == 0u, "seer16Elems(0) == 0");
    check(sp_conf::seer16Elems(-5) == 0u, "seer16Elems(-5) == 0");
  }

  // 2. hopperEligible with n = INT_MAX and maxN = INT_MAX must not overflow (n + 63) / 64.
  {
    sp_conf::HopperGate h{};
    h.common = makeValidCommon(INT_MAX);
    h.hopperKernels = true;
    h.seerCompiled = true;
    h.fp8Asked = true;
    h.fp8PhaseMatches = true;
    h.hasAsymId = true;
    h.seer8Compiled = true;
    h.pv8tWillConsume = true;
    h.minN8 = 900;
    h.maxN = INT_MAX;
    check(sp_conf::hopperEligible(h), "hopperEligible(n=INT_MAX, maxN=INT_MAX) must be eligible without UB");
  }

  // 3. ampereEligible with n = INT_MAX must not overflow (n + bk - 1) / bk.
  {
    sp_conf::AmpereGate a{};
    a.common = makeValidCommon(INT_MAX);
    a.sparseGrid80Compiled = true;
    a.wideOn = true;
    a.wideDeviceOk = true;
    a.wideMinN = 600;
    a.wideKKeep = 128;
    a.bk = 8;
    a.maxNkBlk = 512;
    check(!sp_conf::ampereEligible(a), "ampereEligible(n=INT_MAX, maxNkBlk=512) must reject cleanly");
  }

  // 4. ampereEligible with wideKKeep or beanKKeep near INT_MAX must not wrap kKeep + 64 negative and flip true.
  {
    sp_conf::AmpereGate a{};
    a.common = makeValidCommon(INT_MAX);
    a.sparseGrid80Compiled = true;
    a.wideOn = true;
    a.wideDeviceOk = true;
    a.wideMinN = 600;
    a.wideKKeep = INT_MAX - 10;
    a.bk = 8;
    a.maxNkBlk = INT_MAX;
    check(!sp_conf::ampereEligible(a), "ampereEligible must not flip true when wideKKeep + 64 overflows int");

    sp_conf::AmpereGate b{};
    b.common = makeValidCommon(INT_MAX);
    b.sparseGrid80Compiled = true;
    b.beanOn = true;
    b.beanArchOk = true;
    b.beanMinN = 600;
    b.beanKKeep = INT_MAX - 10;
    b.bk = 8;
    b.maxNkBlk = INT_MAX;
    check(!sp_conf::ampereEligible(b), "ampereEligible must not flip true when beanKKeep + 64 overflows int");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::puts("PASS sp_conf_overflow_test");
  return 0;
}
