// Regression test for af3/src/flash90_sp_128.h:
//   1) readConsumerMask fail-closed when qt1 <= qt0
//   2) spBufBytes / scratchAllocBytes size_t overflow guards (preserving spBufBytes(0, 4) == 64)
//   3) chunkRowTileBounds int64_t widening (no signed int overflow UB)
#define LF_SP128_HOST_TEST_ONLY 1
#ifndef LF_FL_SP_128TILE
#define LF_FL_SP_128TILE 1
#endif
#include "af3/src/flash90_sp_128.h"

#include <cstdint>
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

void testReadConsumerMaskRejectsInvalidQtRange() {
  const int n = 4097;
  const int tiles = 65;
  const int heads = 4;
  const int rows = 64;
  const Mask128 dense{fullMaskLo(tiles), fullMaskHi(tiles)};

  std::vector<uint32_t> buf(spBufBytes(rows, heads) / sizeof(uint32_t), 0u);
  buf[0] = TAG;
  buf[1] = 0u;
  buf[2] = (uint32_t)tiles;
  buf[3] = (uint32_t)heads;
  buf[4] = 0u;
  buf[5] = (uint32_t)rows;
  uint64_t* pay = reinterpret_cast<uint64_t*>(buf.data() + HEADER_U32);
  pay[mask128Index(0, 0, 10, heads)] = 0x7ull;

  // Baseline valid range stays sparse.
  const Mask128 mOk = readConsumerMask(buf.data(), n, rows, heads, tiles, 10, 11, 1, 0, 0, false);
  REQ(mOk.lo == 0x7ull && mOk.hi == 0ull, "valid [10, 11) query range must stay sparse");

  // Empty and inverted [qt0, qt1) ranges must fail closed to full dense mask (not 3-tile floor 0x7).
  for (int badQt1 : {10, 9, 0, -1, std::numeric_limits<int>::min()}) {
    const Mask128 m = readConsumerMask(buf.data(), n, rows, heads, tiles, 10, badQt1, 4, 0, 0, false);
    REQ(m.lo == dense.lo && m.hi == dense.hi, "readConsumerMask must fail closed to dense when qt1 <= qt0");
  }
  const Mask128 mZeroZero = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, 0, 4, 0, 0, false);
  REQ(mZeroZero.lo == dense.lo && mZeroZero.hi == dense.hi, "qt0 == qt1 == 0 must fail closed to dense");
}

void testSpBufAndScratchAllocOverflow() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // Preserve spBufBytes(0, 4) == 64u and valid large non-overflowing sizes.
  REQ(spBufBytes(0, 4) == 64u, "spBufBytes(0, 4) must remain 64 bytes");
  REQ(spBufBytes(-1, 4) == 0u, "spBufBytes(-1, 4) must return 0");
  REQ(spBufBytes(kMin, 4) == 0u, "spBufBytes(INT_MIN, 4) must return 0");
  REQ(spBufBytes(kMax, 4) > spBufBytes(4097, 4), "spBufBytes(INT_MAX, 4) fits in 64-bit size_t");

  // Exact 64-bit wraparound: rg4 = 2^29, heads = 2^24, perGroupHead = 2^11 -> product = 2^64 == 0 mod 2^64.
  REQ(spBufBytes(kMax, 1 << 24) == 0u, "spBufBytes exact 2^64 wraparound must return 0");
  REQ(spBufBytes(kMax, kMax) == 0u, "spBufBytes(INT_MAX, INT_MAX) overflow must return 0");

  // scratchAllocBytes must catch both spBufBytes overflow and final sum overflow.
  REQ(scratchAllocBytes(kMax, 1 << 24) == 0u, "scratchAllocBytes exact wraparound must return 0");
  REQ(scratchAllocBytes(kMax, kMax) == 0u, "scratchAllocBytes(INT_MAX, INT_MAX) must return 0");
  // Here rg4 = 2^29 - 1, heads = 2^24 -> spBufBytes = 2^64 - 2^35 + 64 (fits in size_t),
  // but adding scoreBytes (2^41) overflows size_t!
  REQ(scratchAllocBytes(kMax - 3, 1 << 24) == 0u, "scratchAllocBytes sum overflow must return 0");
  REQ(scratchAllocBytes(4097, 4) > spBufBytes(4097, 4), "valid scratchAllocBytes must remain positive");
}

void testChunkRowTileBoundsWidenedNoOverflow() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // Normal chunked case crossing a 64-row tile boundary.
  {
    int rt0 = -99, rt1 = -99;
    chunkRowTileBounds(4100, 256, 56, 8, 80, rt0, rt1);
    REQ(rt0 == 64 && rt1 == 65, "normal chunkRowTileBounds mismatch");
  }

  // chunkRow0 + row0 exceeds INT_MAX (previously signed int overflow UB wrapping rt0 negative -> 0).
  {
    int rt0 = -99, rt1 = -99;
    chunkRowTileBounds(kMax - 10, 64, 20, 8, 80, rt0, rt1);
    REQ(rt0 > rt1 && rt1 == 79, "overflowing chunkRow0 + row0 must not wrap rt0 to 0");
  }

  // row0 + nRowsItem exceeds INT_MAX (previously signed int overflow UB making row0 + nRowsItem < rows true).
  {
    int rt0 = -99, rt1 = -99;
    chunkRowTileBounds(0, 64, kMax - 2, 8, 80, rt0, rt1);
    REQ(rt0 > rt1 && rt1 == 0, "overflowing row0 + nRowsItem must clamp localEnd to rows without UB");
  }

  // chunkRow0 + rows - 1 exceeds INT_MAX.
  {
    int rt0 = -99, rt1 = -99;
    chunkRowTileBounds(4096, kMax, kMax - 4, 8, 80, rt0, rt1);
    REQ(rt0 > rt1 && rt1 == 79, "overflowing chunkRow0 + rows - 1 must not trigger signed UB");
  }

  // Negative extreme underflow guard (chunkRow0 == INT_MIN, rows == 0).
  {
    int rt0 = -99, rt1 = -99;
    chunkRowTileBounds(kMin, 0, 0, 4, 80, rt0, rt1);
    REQ(rt0 == 0 && rt1 < 0, "INT_MIN underflow case must stay well-defined");
  }
}

}  // namespace

int main() {
  testReadConsumerMaskRejectsInvalidQtRange();
  testSpBufAndScratchAllocOverflow();
  testChunkRowTileBoundsWidenedNoOverflow();
  std::printf("test_flash90_sp_128_qt_overflow: PASS\n");
  return 0;
}
