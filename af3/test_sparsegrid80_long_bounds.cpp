// Standalone pure-CPU bounds and overflow regression tests for af3/src/sparsegrid80_long_common.h.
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

void testBlockAndStrideOverflowGuards() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  REQ(sg::longNqBlk(0) == 0, "longNqBlk(0) must be 0");
  REQ(sg::longNqBlk(-1) == 0, "longNqBlk(-1) must be 0");
  REQ(sg::longNqBlk(-100) == 0, "longNqBlk(-100) must be 0");
  REQ(sg::longNqBlk(kMin) == 0, "longNqBlk(INT_MIN) must be 0");
  REQ(sg::longNqBlk(kMax) == 67108864, "longNqBlk(INT_MAX) mismatch");

  REQ(sg::longNkBlk(0) == 0, "longNkBlk(0) must be 0");
  REQ(sg::longNkBlk(-1) == 0, "longNkBlk(-1) must be 0");
  REQ(sg::longNkBlk(-100) == 0, "longNkBlk(-100) must be 0");
  REQ(sg::longNkBlk(kMin) == 0, "longNkBlk(INT_MIN) must be 0");
  REQ(sg::longNkBlk(kMax) == 134217728, "longNkBlk(INT_MAX) mismatch");

  REQ(sg::longMinBiasStride(0) == 0, "longMinBiasStride(0) must be 0");
  REQ(sg::longMinBiasStride(-16) == 0, "longMinBiasStride(-16) must be 0");
  REQ(sg::longMinBiasStride(kMin) == 0, "longMinBiasStride(INT_MIN) must be 0");
  REQ(sg::longMinBiasStride(kMax - 7) == kMax - 7, "longMinBiasStride(INT_MAX - 7) mismatch");
  REQ(sg::longMinBiasStride(kMax) == kMax, "longMinBiasStride(INT_MAX) must saturate cleanly");

  REQ(sg::longStrideOk(kMax - 7, kMax - 7), "INT_MAX - 7 stride must be accepted for n = INT_MAX - 7");
  REQ(!sg::longStrideOk(kMax, kMax - 7), "INT_MAX - 7 stride must be rejected for n = INT_MAX");
  REQ(!sg::longStrideOk(kMax, kMax), "unaligned INT_MAX stride must be rejected");
  REQ(!sg::longStrideOk(4097, 0), "zero stride must be rejected");
  REQ(!sg::longStrideOk(4097, -8), "negative stride must be rejected");
  REQ(!sg::longStrideOk(0, 8), "zero n must be rejected");
}

void testEarlyBlockSaturation() {
  constexpr int kMax = std::numeric_limits<int>::max();

  REQ(!sg::isLongEarlyBlock("trunk.pairformerBlocks.99999999999999999999.pairAttention1", 2),
      "overflowing block index must not wrap negative and match skipBlocks=2");
  REQ(!sg::isLongEarlyBlock("trunk.pairformerBlocks.99999999999999999999.pairAttention1", kMax),
      "overflowing block index must saturate at INT_MAX");
  REQ(!sg::isLongEarlyBlock("trunk.pairformerBlocks.2147483647.pairAttention1", kMax),
      "INT_MAX index is not < INT_MAX");
  REQ(sg::isLongEarlyBlock("trunk.pairformerBlocks.2147483646.pairAttention1", kMax),
      "INT_MAX - 1 index must be < INT_MAX");
  REQ(sg::isLongEarlyBlock("trunk.pairformerBlocks.0.pairAttention1", 2), "block 0 is early");
  REQ(sg::isLongEarlyBlock("trunk.pairformerBlocks.1.pairAttention1", 2), "block 1 is early");
  REQ(!sg::isLongEarlyBlock("trunk.pairformerBlocks.2.pairAttention1", 2), "block 2 is not early");
}

void testLayoutBoundsAndZeroRowsContract() {
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

  // Invalid dimensions must return zero-initialized MetaLayout.
  REQ(sg::layoutWideLongFor(0, 8, 4, 16).totalBytes == 0, "n=0 fixed layout must be empty");
  REQ(sg::layoutWideLongFor(-4097, 8, 4, 16).totalBytes == 0, "n<0 fixed layout must be empty");
  REQ(sg::layoutWideLongFor(4097, 8, 0, 16).totalBytes == 0, "heads=0 fixed layout must be empty");
  REQ(sg::layoutWideLongFor(4097, 8, -4, 16).totalBytes == 0, "heads<0 fixed layout must be empty");
  REQ(sg::layoutWideLongFor(4097, 8, 4, -1).totalBytes == 0, "nkKeep<0 fixed layout must be empty");

  REQ(sg::layoutWideAdaptLong(0, 8, 4).totalBytes == 0, "n=0 adapt layout must be empty");
  REQ(sg::layoutWideAdaptLong(-4097, 8, 4).totalBytes == 0, "n<0 adapt layout must be empty");
  REQ(sg::layoutWideAdaptLong(4097, 8, 0).totalBytes == 0, "heads=0 adapt layout must be empty");
  REQ(sg::layoutWideAdaptLong(4097, 8, -4).totalBytes == 0, "heads<0 adapt layout must be empty");

  // rows == SIZE_MAX must NOT wrap (rows + LONG_RB - 1) to 0 and mimic rows == 0.
  REQ(sg::layoutWideLongFor(4097, kSizeMax, 4, 16).totalBytes == 0, "SIZE_MAX rows fixed layout must fail closed");
  REQ(sg::layoutWideAdaptLong(4097, kSizeMax, 4).totalBytes == 0, "SIZE_MAX rows adapt layout must fail closed");

  // rows == 0 MUST preserve valid fixed bias bytes for groupBytesWideLong / fixedBytesWideLong.
  for (bool adapt : {false, true}) {
    const size_t base0 = sg::metaBytesWideLong(4097, 0, 4, 16, adapt);
    const size_t base8 = sg::metaBytesWideLong(4097, 8, 4, 16, adapt);
    const size_t grp = sg::groupBytesWideLong(4097, 4, 16, adapt);
    const size_t fix = sg::fixedBytesWideLong(4097, 4, 16, adapt);
    REQ(base0 > 0, "rows == 0 must preserve fixed bias bytes");
    REQ(base8 > base0, "rows == 8 must exceed rows == 0");
    REQ(grp == base8 - base0, "groupBytesWideLong mismatch");
    REQ(fix == base0 + grp, "fixedBytesWideLong mismatch");
  }
}

}  // namespace

int main() {
  testBlockAndStrideOverflowGuards();
  testEarlyBlockSaturation();
  testLayoutBoundsAndZeroRowsContract();
  std::printf("test_sparsegrid80_long_bounds: PASS\n");
  return 0;
}
