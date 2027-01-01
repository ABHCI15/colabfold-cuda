// Standalone pure-CPU overflow and negative-index regression tests for af3/src/sparsegrid80_long_common.h.
#include "src/sparsegrid80_long_common.h"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

namespace sg = sparsegrid80;

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

void testKeyLiveAndSlabOverflowGuards() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // Negative kb / localK or non-positive n must never report a live key.
  REQ(!sg::longIsKeyLive(-1, 0, 4097), "negative kb must not be live");
  REQ(!sg::longIsKeyLive(0, -1, 4097), "negative localK must not be live");
  REQ(!sg::longIsKeyLive(kMin, 0, 4097), "INT_MIN kb must not be live");
  REQ(!sg::longIsKeyLive(0, 0, 0), "n=0 must not be live");
  REQ(!sg::longIsKeyLive(0, 0, -5), "negative n must not be live");
  // Overflowing kb * LONG_BK must not trigger signed int overflow UB or wrap negative.
  REQ(!sg::longIsKeyLive(kMax, 0, 4097), "INT_MAX kb must not be live");
  REQ(!sg::longIsKeyLive(kMax / 16 + 1, 0, 4097), "overflowing kb must not be live");
  REQ(sg::longIsKeyLive(0, 0, 4097), "valid key (0,0) must be live");
  REQ(sg::longIsKeyLive(256, 0, 4097), "last key (256,0) of 4097 must be live");
  REQ(!sg::longIsKeyLive(256, 1, 4097), "past-end key (256,1) of 4097 must not be live");

  // longBlockLiveKeys must reject negative kb / non-positive n and handle overflowing kb safely.
  REQ(sg::longBlockLiveKeys(-1, 4097) == 0, "negative kb must have 0 live keys");
  REQ(sg::longBlockLiveKeys(kMin, 4097) == 0, "INT_MIN kb must have 0 live keys");
  REQ(sg::longBlockLiveKeys(0, 0) == 0, "n=0 must have 0 live keys");
  REQ(sg::longBlockLiveKeys(0, -10) == 0, "negative n must have 0 live keys");
  REQ(sg::longBlockLiveKeys(kMax, 4097) == 0, "INT_MAX kb must have 0 live keys");
  REQ(sg::longBlockLiveKeys(kMax / 16 + 1, 4097) == 0, "overflowing kb must have 0 live keys");
  REQ(sg::longBlockLiveKeys(256, 4097) == 1, "tail block of 4097 has 1 live key");
  REQ(sg::longBlockLiveKeys(0, 4097) == sg::LONG_BK, "first block of 4097 has LONG_BK live keys");

  // longSlabKeyPhys must reject negative components and saturate instead of signed overflow UB.
  REQ(sg::longSlabKeyPhys(-1, 0, 0) == -1, "negative kb must return -1");
  REQ(sg::longSlabKeyPhys(0, -1, 0) == -1, "negative sub8 must return -1");
  REQ(sg::longSlabKeyPhys(0, 0, -1) == -1, "negative offsetIn8 must return -1");
  REQ(sg::longSlabKeyPhys(kMax, 0, 0) == kMax, "overflowing kb must saturate cleanly");
  REQ(sg::longSlabKeyPhys(kMax / 16, 1, 7) == kMax, "overflowing slab key must saturate cleanly");
  REQ(sg::longSlabKeyPhys(3, 1, 5) == 3 * sg::LONG_BK + 8 + 5, "normal slab key calculation mismatch");
}

void testGroupBytesOverflowFailClosed() {
  // Construct (n, heads, nkKeep) where rows=0 fits in size_t (lo > 0) while rows=LONG_RB overflows (hi == 0).
  const int nFixed = 1 << 20;        // nqBlk = 32768, nkBlk = 65536
  const int headsFixed = 1 << 28;    // lo = 3 * 2^28 * 2^15 * 2^16 * 4 = 3 * 2^61 < 2^64
  const int nkKeepHuge = 1 << 30;    // G=1 offBidx overflows size_t -> hi == 0
  const size_t loFixed = sg::metaBytesWideLong(nFixed, 0, headsFixed, nkKeepHuge, false);
  const size_t hiFixed = sg::metaBytesWideLong(nFixed, sg::LONG_RB, headsFixed, nkKeepHuge, false);
  REQ(loFixed > 0, "precondition: rows=0 fixed layout must fit in size_t");
  REQ(hiFixed == 0, "precondition: rows=LONG_RB fixed layout must overflow to 0");
  REQ(sg::groupBytesWideLong(nFixed, headsFixed, nkKeepHuge, false) == 0,
      "groupBytesWideLong(fixed) must fail closed to 0 instead of unsigned underflow");
  REQ(sg::bytesPerRowWideLong(nFixed, headsFixed, nkKeepHuge, false) == 0,
      "bytesPerRowWideLong(fixed) must fail closed to 0");
  REQ(sg::fixedBytesWideLong(nFixed, headsFixed, nkKeepHuge, false) == 0,
      "fixedBytesWideLong(fixed) must fail closed to 0");

  // Same underflow path in adaptive layout (adapt = true):
  // rows=0 uses 2 * H * nqBlk * nkBlk * 4 = H * 2^34; with H = (1 << 30) - 1, lo fits in size_t while hi overflows.
  const int nAdapt = 1 << 20;
  const int headsAdapt = (1 << 30) - 1;
  const size_t loAdapt = sg::metaBytesWideLong(nAdapt, 0, headsAdapt, sg::LONG_ADAPT_MAX_NK, true);
  const size_t hiAdapt = sg::metaBytesWideLong(nAdapt, sg::LONG_RB, headsAdapt, sg::LONG_ADAPT_MAX_NK, true);
  REQ(loAdapt > 0, "precondition: rows=0 adapt layout must fit in size_t");
  REQ(hiAdapt == 0, "precondition: rows=LONG_RB adapt layout must overflow to 0");
  REQ(sg::groupBytesWideLong(nAdapt, headsAdapt, sg::LONG_ADAPT_MAX_NK, true) == 0,
      "groupBytesWideLong(adapt) must fail closed to 0 instead of unsigned underflow");
  REQ(sg::bytesPerRowWideLong(nAdapt, headsAdapt, sg::LONG_ADAPT_MAX_NK, true) == 0,
      "bytesPerRowWideLong(adapt) must fail closed to 0");
  REQ(sg::fixedBytesWideLong(nAdapt, headsAdapt, sg::LONG_ADAPT_MAX_NK, true) == 0,
      "fixedBytesWideLong(adapt) must fail closed to 0");

  // Valid in-range inputs must keep exact agreement.
  for (bool adapt : {false, true}) {
    const size_t lo = sg::metaBytesWideLong(4097, 0, 4, 16, adapt);
    const size_t hi = sg::metaBytesWideLong(4097, sg::LONG_RB, 4, 16, adapt);
    const size_t grp = sg::groupBytesWideLong(4097, 4, 16, adapt);
    const size_t perRow = sg::bytesPerRowWideLong(4097, 4, 16, adapt);
    const size_t fix = sg::fixedBytesWideLong(4097, 4, 16, adapt);
    REQ(lo > 0 && hi > lo, "valid layouts must be strictly positive and monotonic");
    REQ(grp == hi - lo, "valid groupBytesWideLong mismatch");
    REQ(perRow == (grp - 1u) / (size_t)sg::LONG_RB + 1u, "valid bytesPerRowWideLong mismatch");
    REQ(fix == hi, "valid fixedBytesWideLong mismatch");
  }
}

}  // namespace

int main() {
  testKeyLiveAndSlabOverflowGuards();
  testGroupBytesOverflowFailClosed();
  std::printf("test_sparsegrid80_long_overflow: PASS\n");
  return 0;
}
