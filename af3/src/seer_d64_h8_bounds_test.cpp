// Regression tests for overflow, bounds, out-of-bounds mask reads, and division-by-zero
// guards in af3/src/seer_d64_h8.h.
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer af3/src/seer_d64_h8_bounds_test.cpp -o /tmp/seer_d64_h8_bounds_test && /tmp/seer_d64_h8_bounds_test

#include "seer_d64_h8.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static int fail(const char* what) {
  std::fprintf(stderr, "FAIL seer_d64_h8_bounds_test: %s\n", what);
  return 1;
}

int main() {
  const int imax = std::numeric_limits<int>::max();
  const int imin = std::numeric_limits<int>::min();

  // 1. bMaxElems and spBufBytes must reject negative / zero / overflowing sizes instead of
  //    wrapping negative ints to ~SIZE_MAX.
  if (seer_d64::bMaxElems(-1) != 0u) return fail("bMaxElems(-1) did not return 0");
  if (seer_d64::bMaxElems(imin) != 0u) return fail("bMaxElems(INT_MIN) did not return 0");
  if (seer_d64::bMaxElems(0) != 0u) return fail("bMaxElems(0) did not return 0");
  if (seer_d64::bMaxElems(4) != 4u * 64u * 64u) return fail("bMaxElems(4) regressed");
  if (seer_d64::bMaxElems(8) != 8u * 64u * 64u) return fail("bMaxElems(8) regressed");

  if (seer_d64::spBufBytes(-1, 8) != 0u) return fail("spBufBytes(-1, 8) did not return 0");
  if (seer_d64::spBufBytes(256, -4) != 0u) return fail("spBufBytes(256, -4) did not return 0");
  if (seer_d64::spBufBytes(-1, -1) != 0u) return fail("spBufBytes(-1, -1) did not return 0");
  if (seer_d64::spBufBytes(0, 8) != 0u) return fail("spBufBytes(0, 8) did not return 0");
  if (seer_d64::spBufBytes(256, 0) != 0u) return fail("spBufBytes(256, 0) did not return 0");
  if (seer_d64::spBufBytes(imax, imax) != 0u) return fail("spBufBytes(INT_MAX, INT_MAX) did not reject overflow");
  if (seer_d64::spBufBytes(256, 8) != 16u * sizeof(uint32_t) + 256u * 8u * 64u * sizeof(uint64_t))
    return fail("spBufBytes(256, 8) regressed");

  // 2. chunkArgsValid must reject overflowing chunkRow0 + rows and (rows + 3) / 4 cleanly.
  //    Before the fix, chunkRow0 = 0x7ffffffc (2147483644) with rows = 4 wrapped chunkRow0 + rows
  //    to INT_MIN <= n and returned true on an out-of-bounds chunkRow0.
  {
    const int hugeAlignedRow0 = imax & ~3;  // 0x7ffffffc, divisible by 4
    if (seer_d64::chunkArgsValid(1024, 4, hugeAlignedRow0, 1024, 8, 961, 256, 8, true, false))
      return fail("chunkArgsValid accepted overflowing chunkRow0 + rows");
    if (seer_d64::chunkArgsValid(1024, imax, 4, 1024, 8, 961, 256, 8, true, false))
      return fail("chunkArgsValid accepted rows == INT_MAX");
    if (seer_d64::chunkArgsValid(1024, imax - 2, 4, 1024, 8, 961, 256, 8, true, false))
      return fail("chunkArgsValid accepted rows == INT_MAX - 2");
    if (seer_d64::chunkArgsValid(-100, 4, 0, 1024, 8, -200, 256, 8, false, false))
      return fail("chunkArgsValid accepted negative n");
    if (!seer_d64::chunkArgsValid(1024, 64, 960, 1024, 8, 961, 256, 8, true, false))
      return fail("chunkArgsValid rejected valid tail chunk");
  }

  // 3. decodeItemMask must not read base[1] past spBuf when qt > tiles (ASan heap-buffer-overflow
  //    at the last (g, h, qt0=63) slot when tiles=64 and qt=65), and must fail closed on rows < 1
  //    or rows > n (negative rows previously bypassed unsigned comparison and wrapped uint64_t sum).
  {
    const int n = 4096;
    const int rows = 4;
    const int heads = 4;
    const int tiles = 64;
    const int rg4 = (rows + 3) / 4;  // 1
    const uint64_t fullM = seer_d64::fullMaskForTiles(tiles);
    const size_t spWords = seer_d64::spBufBytes(rg4, heads) / sizeof(uint32_t);
    std::vector<uint32_t> spBuf(spWords, 0u);
    uint64_t* m64 = reinterpret_cast<uint64_t*>(spBuf.data() + 16);
    spBuf[0] = 3u;
    spBuf[1] = 0u;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = 0u;
    spBuf[5] = (uint32_t)rows;
    // Populate the very last slot in spBuf: g=0, h=3, qt0=63.
    const uint64_t pat = 0x7ull;
    m64[seer_d64::meanMaskSlot(0u, heads - 1, heads, tiles - 1)] = pat;

    // Valid call at last tile with qt == tiles must succeed and return pat.
    if (seer_d64::decodeItemMask(spBuf.data(), n, rows, heads, tiles, tiles,
                                 (tiles - 1) * 64, 0, heads - 1, 2, false) != pat) {
      return fail("decodeItemMask regressed on valid final-tile call");
    }

    // qt > tiles (65 > 64) at qt0 == 63, kind == 2 previously read base[1] one uint64_t past spBuf.
    if (seer_d64::decodeItemMask(spBuf.data(), n, rows, heads, tiles, tiles + 1,
                                 (tiles - 1) * 64, 0, heads - 1, 2, false) != fullM) {
      return fail("decodeItemMask did not fail closed on qt > tiles");
    }
    if (seer_d64::decodeItemMask(spBuf.data(), n, rows, heads, tiles, 0,
                                 0, 0, 0, 2, false) != fullM) {
      return fail("decodeItemMask did not fail closed on qt == 0");
    }

    // Negative rows with crafted header: buf[4]=1, buf[5]=uint32_t(-1).
    // Before the fix, (uint64_t)1 + (uint64_t)(-1) wrapped to 0 <= n and bypassed fail-closed!
    std::vector<uint32_t> negBuf(spWords, 0u);
    uint64_t* negM64 = reinterpret_cast<uint64_t*>(negBuf.data() + 16);
    negBuf[0] = 3u;
    negBuf[1] = 0u;
    negBuf[2] = (uint32_t)tiles;
    negBuf[3] = (uint32_t)heads;
    negBuf[4] = 1u;
    negBuf[5] = static_cast<uint32_t>(-1);
    negM64[seer_d64::meanMaskSlot(0u, 0, heads, 0)] = pat;
    if (seer_d64::decodeItemMask(negBuf.data(), n, -1, heads, tiles, tiles,
                                 0, 0, 0, 1, false) != fullM) {
      return fail("decodeItemMask bypassed fail-closed on negative rows");
    }
    if (seer_d64::decodeItemMask(spBuf.data(), 64, 128, heads, 1, 1,
                                 0, 0, 0, 1, false) != seer_d64::fullMaskForTiles(1)) {
      return fail("decodeItemMask did not fail closed on rows > n");
    }
    if (seer_d64::decodeItemMask(spBuf.data(), n, rows, heads, tiles, tiles,
                                 -64, 0, 0, 1, false) != fullM) {
      return fail("decodeItemMask did not fail closed on negative q0");
    }
  }

  // 4. decodePack8ItemMask must fail closed on rows < 1, rows > n, negative q0, and aliasing q0 >= 4096.
  {
    const int n = 1024;
    const int heads = 4;
    const int tiles = 16;
    const uint64_t fullM = seer_d64::fullMaskForTiles(tiles);
    const size_t spWords = seer_d64::spBufBytes(1, heads) / sizeof(uint32_t);
    std::vector<uint32_t> p8Buf(spWords, 0u);
    uint64_t* m64 = reinterpret_cast<uint64_t*>(p8Buf.data() + 16);
    const uint64_t pat = 0x7ull;
    p8Buf[0] = 6u;
    p8Buf[2] = (uint32_t)tiles;
    p8Buf[3] = (uint32_t)heads;
    p8Buf[4] = 0u;
    p8Buf[5] = static_cast<uint32_t>(-1);
    m64[seer_d64::pack8MaskSlot(0u, 0, heads, 0u)] = pat;
    if (seer_d64::decodePack8ItemMask(p8Buf.data(), n, -1, heads, tiles,
                                      0, 0, 0, 4, false) != fullM) {
      return fail("decodePack8ItemMask bypassed fail-closed on negative rows");
    }
    p8Buf[5] = 4u;
    if (seer_d64::decodePack8ItemMask(p8Buf.data(), 2, 4, heads, tiles,
                                      0, 0, 0, 4, false) != fullM) {
      return fail("decodePack8ItemMask did not fail closed on rows > n");
    }
    if (seer_d64::decodePack8ItemMask(p8Buf.data(), n, 4, heads, tiles,
                                      -256, 0, 0, 4, false) != fullM) {
      return fail("decodePack8ItemMask did not fail closed on negative q0");
    }
    // q0 = 4096 has (q0 >> 8) == 16 which previously aliased sub=1 (bit 4) instead of failing closed.
    m64[seer_d64::pack8MaskSlot(0u, 0, heads, 16u)] = pat;
    if (seer_d64::decodePack8ItemMask(p8Buf.data(), n, 4, heads, tiles,
                                      4096, 0, 0, 4, false) != fullM) {
      return fail("decodePack8ItemMask allowed q0 >= 4096 to alias sub slot");
    }
  }

  // 5. itemCoords must guard nq <= 0, heads <= 0 (SIGFPE), qt <= 0, and signed int overflows
  //    without mutating output parameters on failure.
  {
    int q0 = 11, row0 = 22, h = 33, kind = 44;
    if (seer_d64::itemCoords(0, 10, 0, 4, 8, false, q0, row0, h, kind))
      return fail("itemCoords accepted nq == 0");
    if (seer_d64::itemCoords(0, 10, -2, 4, 8, false, q0, row0, h, kind))
      return fail("itemCoords accepted nq < 0");
    if (seer_d64::itemCoords(0, 10, 4, 0, 8, false, q0, row0, h, kind))
      return fail("itemCoords accepted heads == 0");
    if (seer_d64::itemCoords(0, 10, 4, -4, 8, false, q0, row0, h, kind))
      return fail("itemCoords accepted heads < 0");
    if (seer_d64::itemCoords(0, 10, 4, 4, 0, false, q0, row0, h, kind))
      return fail("itemCoords accepted qt == 0");
    if (seer_d64::itemCoords(0, 10, 4, 4, -1, false, q0, row0, h, kind))
      return fail("itemCoords accepted qt < 0");
    // 2 * sg overflow when sg > INT_MAX / 2
    if (seer_d64::itemCoords(1500000000, imax, 1, 1, 4, false, q0, row0, h, kind))
      return fail("itemCoords accepted overflowing 2 * sg");
    // 2 * qi * 64 overflow when qi > INT_MAX / 128
    if (seer_d64::itemCoords(20000000, imax, 30000000, 1, imax, false, q0, row0, h, kind))
      return fail("itemCoords accepted overflowing 2 * qi * 64");
    // Out-of-range qi relative to qt (rem <= 0)
    if (seer_d64::itemCoords(2, 10, 4, 4, 4, false, q0, row0, h, kind))
      return fail("itemCoords accepted qi yielding kind <= 0");
    if (q0 != 11 || row0 != 22 || h != 33 || kind != 44)
      return fail("itemCoords mutated output parameters on failure");

    // Valid rotated large-item coordinate still succeeds cleanly without overflow.
    if (!seer_d64::itemCoords(1073741820, imax, 2, 1, 4, true, q0, row0, h, kind))
      return fail("itemCoords rejected valid large rotated item");
    if (h != 0 || row0 != 1073741820 || (q0 != 0 && q0 != 128) || kind != 2)
      return fail("itemCoords computed wrong values for large rotated item");
  }

  std::printf("PASS seer_d64_h8_bounds_test\n");
  return 0;
}
