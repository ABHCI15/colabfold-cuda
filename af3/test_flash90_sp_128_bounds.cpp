// Standalone pure-CPU bounds, overflow, and ROI guards test for af3/src/flash90_sp_128.h.
#define LF_SP128_HOST_TEST_ONLY 1
#ifndef LF_FL_SP_128TILE
#define LF_FL_SP_128TILE 1
#endif
#include "src/flash90_sp_128.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace fl90::sp128;

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

bool isZeroRoi(const Roi128Estimate& r) {
  return r.denseTriMs == 0.0 && r.sparseTriMs == 0.0 && r.selectorMs == 0.0 &&
         r.triSpeedup == 0.0 && r.estFoldSpeedup == 0.0 &&
         r.extraVramMiB == 0.0 && r.dollarSavedPer1k == 0.0;
}

void testOverflowAndBufferBounds() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  REQ(!isEligible128N(kMax), "isEligible128N(INT_MAX) must be false without UB");
  REQ(!isEligible128N(kMin), "isEligible128N(INT_MIN) must be false without UB");
  REQ(isEligible128N(MIN_N), "MIN_N must be eligible");
  REQ(isEligible128N(MAX_N), "MAX_N must be eligible");

  // chunkRow0 + rows overflow guard in sp128ShapeOk.
  REQ(!sp128ShapeOk(4097, 100, kMax - 3, 4, D_HEAD),
      "sp128ShapeOk must reject overflowing chunkRow0 + rows");
  REQ(!sp128ShapeOk(4097, kMax, 4, 4, D_HEAD),
      "sp128ShapeOk must reject overflowing rows");
  REQ(sp128ShapeOk(4097, 256, 0, 4, D_HEAD), "valid shape must pass");

  // Non-positive heads and INT_MAX maxRows in spBufBytes / scratchAllocBytes.
  REQ(spBufBytes(4097, 0) == 0u, "spBufBytes with heads=0 must return 0");
  REQ(spBufBytes(4097, -1) == 0u, "spBufBytes with heads<0 must return 0");
  REQ(spBufBytes(4097, kMin) == 0u, "spBufBytes with heads=INT_MIN must return 0");
  REQ(spBufBytes(0, 4) == (size_t)HEADER_U32 * sizeof(uint32_t), "spBufBytes(0, 4) keeps header");
  REQ(spBufBytes(kMax, 4) > spBufBytes(4097, 4), "spBufBytes(INT_MAX, 4) must not overflow maxRows+3");

  REQ(scratchAllocBytes(4097, 0) == 0u, "scratchAllocBytes with maxH=0 must return 0");
  REQ(scratchAllocBytes(4097, -4) == 0u, "scratchAllocBytes with maxH<0 must return 0");
  REQ(scratchAllocBytes(0, 4) == 0u, "scratchAllocBytes with n=0 must return 0");
  REQ(scratchAllocBytes(-1, 4) == 0u, "scratchAllocBytes with n<0 must return 0");
  REQ(scratchAllocBytes(4097, 4) > 0u, "valid scratchAllocBytes must be positive");
}

void testReadConsumerMaskGuards() {
  const int n = 4097;
  const int tiles = 65;
  const int heads = 4;
  const int rows = 64;
  const Mask128 dense{fullMaskLo(tiles), fullMaskHi(tiles)};

  std::vector<uint32_t> buf(spBufBytes(rows, heads) / sizeof(uint32_t), 0u);
  buf[0] = TAG;
  buf[1] = 2u;  // row diag
  buf[2] = (uint32_t)tiles;
  buf[3] = (uint32_t)heads;
  buf[4] = 0u;
  buf[5] = (uint32_t)rows;
  uint64_t* pay = reinterpret_cast<uint64_t*>(buf.data() + HEADER_U32);
  pay[mask128Index(0, 0, 0, heads)] = 0x7ull;

  // Baseline valid call returns sparse mask (not dense).
  const Mask128 mOk = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mOk.lo != dense.lo || mOk.hi != dense.hi, "valid readConsumerMask should stay sparse");

  // Out-of-range n, non-positive rows, rows > n, non-positive nq must fail closed to dense.
  const Mask128 mSmallN = readConsumerMask(buf.data(), MIN_N - 1, rows, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mSmallN.lo == dense.lo && mSmallN.hi == dense.hi, "n < MIN_N must fail closed to dense");

  const Mask128 mBigN = readConsumerMask(buf.data(), MAX_N + 1, rows, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mBigN.lo == dense.lo && mBigN.hi == dense.hi, "n > MAX_N must fail closed to dense");

  const Mask128 mNegRows = readConsumerMask(buf.data(), n, -1, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mNegRows.lo == dense.lo && mNegRows.hi == dense.hi, "rows <= 0 must fail closed to dense");

  buf[5] = (uint32_t)(n + 4);
  const Mask128 mRowsGtN = readConsumerMask(buf.data(), n, n + 4, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mRowsGtN.lo == dense.lo && mRowsGtN.hi == dense.hi, "rows > n must fail closed to dense");
  buf[5] = (uint32_t)rows;

  const Mask128 mZeroNq = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, tiles, 0, 0, 0, false);
  REQ(mZeroNq.lo == dense.lo && mZeroNq.hi == dense.hi, "nq <= 0 must fail closed to dense");

  // Huge buf[4] (chunkRow0) that would overflow int or exceed n must fail closed to dense.
  buf[4] = 0x7FFFFFFCu;
  const Mask128 mHugeRow0 = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mHugeRow0.lo == dense.lo && mHugeRow0.hi == dense.hi, "overflowing buf[4] must fail closed to dense");

  buf[4] = 4096u;  // 4096 + 64 > 4097
  const Mask128 mPastN = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, tiles, 1, 0, 0, false);
  REQ(mPastN.lo == dense.lo && mPastN.hi == dense.hi, "buf[4] + rows > n must fail closed to dense");
}

void testEstimate128TileModelBounds() {
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr int kMax = std::numeric_limits<int>::max();

  REQ(isZeroRoi(estimate128TileModel(4097, 4, 0, 0.25)), "chunkRows=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, -8, 0.25)), "chunkRows<0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(0, 4, 256, 0.25)), "n=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 0, 256, 0.25)), "heads=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 0.25, 0, 10, 0.62)), "nBlocks=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 0.25, 48, 0, 0.62)), "nPasses=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, kNan)), "NaN keepRatio must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, kInf)), "Inf keepRatio must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 0.0)), "keepRatio=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, -0.2)), "negative keepRatio must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 1.5)), "keepRatio>1 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 0.25, 48, 10, kNan)), "NaN triShare must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 0.25, 48, 10, 0.0)), "triShare=0 must return zero ROI");
  REQ(isZeroRoi(estimate128TileModel(4097, 4, 256, 0.25, 48, 10, 1.5)), "triShare>1 must return zero ROI");

  // Large finite inputs must not trigger signed int overflow on (n + 63) / 64 or (n + chunkRows - 1).
  const auto big = estimate128TileModel(kMax, 4, kMax, 0.25);
  REQ(std::isfinite(big.denseTriMs) && big.denseTriMs > 0.0 &&
      std::isfinite(big.triSpeedup) && big.triSpeedup > 0.0,
      "INT_MAX ROI estimate must stay finite and positive");
  const auto valid = estimate128TileModel(8192, 8, 256, 0.25);
  REQ(std::isfinite(valid.triSpeedup) && valid.triSpeedup > 2.5, "valid ROI estimate mismatch");
}

}  // namespace

int main() {
  testOverflowAndBufferBounds();
  testReadConsumerMaskGuards();
  testEstimate128TileModelBounds();
  std::printf("test_flash90_sp_128_bounds: PASS\n");
  return 0;
}
