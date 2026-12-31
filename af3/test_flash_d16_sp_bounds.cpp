// Standalone pure-CPU bounds, overflow, and NaN guards test for af3/src/flash_d16_sp.h.
#define LF_FLASH_D16_SP_HOST_TEST 1
#ifndef LF_FLASH_D16_SP
#define LF_FLASH_D16_SP 1
#endif
#include "src/flash_d16_sp.h"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

void testTileCountOverflowGuards() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  REQ(flash_d16_sp::tilesFor(0) == 0, "tilesFor(0) must be 0");
  REQ(flash_d16_sp::tilesFor(-1) == 0, "tilesFor(-1) must be 0");
  REQ(flash_d16_sp::tilesFor(-128) == 0, "tilesFor(-128) must be 0");
  REQ(flash_d16_sp::tilesFor(kMin) == 0, "tilesFor(INT_MIN) must be 0");
  REQ(flash_d16_sp::tilesFor(kMax) == 33554432, "tilesFor(INT_MAX) mismatch");

  REQ(flash_d16_sp::subTilesFor(0) == 0, "subTilesFor(0) must be 0");
  REQ(flash_d16_sp::subTilesFor(-1) == 0, "subTilesFor(-1) must be 0");
  REQ(flash_d16_sp::subTilesFor(-64) == 0, "subTilesFor(-64) must be 0");
  REQ(flash_d16_sp::subTilesFor(kMin) == 0, "subTilesFor(INT_MIN) must be 0");
  REQ(flash_d16_sp::subTilesFor(kMax) == 67108864, "subTilesFor(INT_MAX) mismatch");
}

void testEligibleBlockSaturation() {
  constexpr int kMax = std::numeric_limits<int>::max();

  REQ(flash_d16_sp::isEligibleBlock("trunk.msaBlocks.99999999999999999999.pairAttention1", 2, 0),
      "overflowing block index must saturate and stay >= skipB");
  REQ(flash_d16_sp::isEligibleBlock("trunk.template.blocks.99999999999999999999.pairAttention1", 2, kMax),
      "overflowing template block index must saturate to INT_MAX");
  REQ(!flash_d16_sp::isEligibleBlock("trunk.msaBlocks.2147483646.pairAttention1", kMax, 0),
      "INT_MAX - 1 must be < INT_MAX");
  REQ(flash_d16_sp::isEligibleBlock("trunk.msaBlocks.2147483647.pairAttention1", kMax, 0),
      "INT_MAX must be >= INT_MAX");
}

void testChainFloorAndBufWordBounds() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  const int singleAsym = 1;
  REQ(flash_d16_sp::computeChainFloorMask(&singleAsym, 0, 128) == 0ull, "n=0 must return 0");
  REQ(flash_d16_sp::computeChainFloorMask(&singleAsym, -5, 128) == 0ull, "n<0 must return 0");
  REQ(flash_d16_sp::computeChainFloorMask(&singleAsym, flash_d16_sp::MAX_N + 1, 128) == 0ull,
      "n > MAX_N must return 0");
  REQ(flash_d16_sp::computeChainFloorMask(&singleAsym, kMax, 128) == 0ull,
      "n = INT_MAX must return 0 without overflowing tilesFor or reading OOB");

  // Negative/zero rows or heads clamp payload to 0 words, preserving header and selectorVramBytes.
  REQ(flash_d16_sp::spBufWords(0, 4) == flash_d16_sp::HEADER_U32, "rows=0 words mismatch");
  REQ(flash_d16_sp::spBufWords(-1, 4) == flash_d16_sp::HEADER_U32, "rows<0 words must clamp to HEADER_U32");
  REQ(flash_d16_sp::spBufWords(4, -1) == flash_d16_sp::HEADER_U32, "heads<0 words must clamp to HEADER_U32");
  REQ(flash_d16_sp::spBufWords(kMin, kMin) == flash_d16_sp::HEADER_U32, "INT_MIN words must clamp to HEADER_U32");
  REQ(flash_d16_sp::spBufBytes(-4, 4) == flash_d16_sp::HEADER_U32 * sizeof(uint32_t), "negative rows bytes mismatch");
  REQ(flash_d16_sp::selectorVramBytes(0, 4) ==
      flash_d16_sp::bMaxBytes() + flash_d16_sp::HEADER_U32 * sizeof(uint32_t),
      "selectorVramBytes(0, 4) contract changed");
}

void testEstimatePerfGuards() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();

  auto checkZero = [](const flash_d16_sp::PerfEstimate& e, const char* msg) {
    REQ(e.denseBytes == 0.0 && e.vramBytes == 0u && e.a100DenseMs == 0.0, msg);
  };

  checkZero(flash_d16_sp::estimatePerf(0, 4, 4.0), "n=0 must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(-10, 4, 4.0), "n<0 must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(flash_d16_sp::MAX_N + 1, 4, 4.0), "n > MAX_N must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(kMax, 4, 4.0), "n = INT_MAX must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(1024, 0, 4.0), "heads=0 must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(1024, -4, 4.0), "heads<0 must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(1024, 4, kNan), "NaN avgActiveTiles64 must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(1024, 4, kInf), "+Inf avgActiveTiles64 must return empty PerfEstimate");
  checkZero(flash_d16_sp::estimatePerf(1024, 4, -kInf), "-Inf avgActiveTiles64 must return empty PerfEstimate");

  const auto valid = flash_d16_sp::estimatePerf(1024, 4, 4.0);
  REQ(valid.vramBytes == flash_d16_sp::fixedVramBytes() && valid.speedup > 2.5, "valid estimatePerf mismatch");
}

}  // namespace

int main() {
  testTileCountOverflowGuards();
  testEligibleBlockSaturation();
  testChainFloorAndBufWordBounds();
  testEstimatePerfGuards();
  std::printf("test_flash_d16_sp_bounds: PASS\n");
  return 0;
}
