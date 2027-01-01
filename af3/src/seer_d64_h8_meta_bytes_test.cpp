// Regression tests for sentinel propagation and size_t overflow guards in
// ticketOffset() and metaTotalBytes() in af3/src/seer_d64_h8.h.
//
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all af3/src/seer_d64_h8_meta_bytes_test.cpp -o /tmp/seer_d64_h8_meta_bytes_test && /tmp/seer_d64_h8_meta_bytes_test

#include "seer_d64_h8.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>

namespace {

int fail(const char* msg, size_t got = 0u) {
  std::fprintf(stderr, "FAIL seer_d64_h8_meta_bytes_test: %s (got=%zu)\n", msg, got);
  return 1;
}

}  // namespace

int main() {
  const int imax = std::numeric_limits<int>::max();
  const int imin = std::numeric_limits<int>::min();
  constexpr size_t kDynBytes = LF_FL64_SP_DYN ? sizeof(uint32_t) : 0u;

  // 1. Valid normal configurations preserve exact layout sizes and offsets.
  for (int heads : {4, 8}) {
    for (int maxRg4 : {1, 64, 256, 1024}) {
      const size_t scoresB = seer_d64::bMaxElems(heads) * sizeof(float);
      const size_t spB = seer_d64::spBufBytes(maxRg4, heads);
      const size_t off = seer_d64::ticketOffset(maxRg4, heads);
      const size_t total = seer_d64::metaTotalBytes(maxRg4, heads);
      if (off != scoresB + spB) return fail("valid ticketOffset regressed", off);
      if (total != off + kDynBytes) return fail("valid metaTotalBytes regressed", total);
    }
  }

  // 2. Non-positive maxRg4 (spBufBytes == 0 sentinel) must propagate 0u through
  //    both ticketOffset and metaTotalBytes instead of returning bMax-only bytes.
  {
    constexpr size_t kZeroOff = seer_d64::ticketOffset(0, 8);
    constexpr size_t kZeroTotal = seer_d64::metaTotalBytes(0, 8);
    if (kZeroOff != 0u) return fail("ticketOffset(0, 8) did not propagate 0u sentinel", kZeroOff);
    if (kZeroTotal != 0u) return fail("metaTotalBytes(0, 8) did not propagate 0u sentinel", kZeroTotal);

    for (int badRg4 : {0, -1, -64, imin}) {
      for (int heads : {4, 8}) {
        if (const size_t v = seer_d64::ticketOffset(badRg4, heads); v != 0u) {
          return fail("ticketOffset(badRg4, heads) did not return 0u", v);
        }
        if (const size_t v = seer_d64::metaTotalBytes(badRg4, heads); v != 0u) {
          return fail("metaTotalBytes(badRg4, heads) did not return 0u", v);
        }
      }
    }
  }

  // 3. Non-positive heads must propagate 0u through metaTotalBytes rather than
  //    returning sizeof(uint32_t) == 4 when LF_FL64_SP_DYN == 1.
  {
    for (int badHeads : {0, -1, -4, imin}) {
      for (int rg4 : {256, 0, -1}) {
        if (const size_t v = seer_d64::ticketOffset(rg4, badHeads); v != 0u) {
          return fail("ticketOffset(rg4, badHeads) did not return 0u", v);
        }
        if (const size_t v = seer_d64::metaTotalBytes(rg4, badHeads); v != 0u) {
          return fail("metaTotalBytes(rg4, badHeads) did not return 0u", v);
        }
      }
    }
  }

  // 4. Overflow in spBufBytes (e.g. INT_MAX, INT_MAX) returns 0u; ticketOffset
  //    and metaTotalBytes must propagate 0u rather than returning bMax-only bytes.
  {
    if (seer_d64::spBufBytes(imax, imax) != 0u) {
      return fail("expected spBufBytes(INT_MAX, INT_MAX) == 0u");
    }
    if (const size_t v = seer_d64::ticketOffset(imax, imax); v != 0u) {
      return fail("ticketOffset(INT_MAX, INT_MAX) did not propagate spBufBytes overflow", v);
    }
    if (const size_t v = seer_d64::metaTotalBytes(imax, imax); v != 0u) {
      return fail("metaTotalBytes(INT_MAX, INT_MAX) did not propagate spBufBytes overflow", v);
    }
  }

  // 5. Addition overflow in bMaxElems(heads)*sizeof(float) + spBufBytes(maxRg4, heads):
  //    Both terms fit individually in 64-bit size_t, yet their sum wraps modulo 2^64.
  //    For heads = 2^29 and maxRg4 = 2^26 - 32:
  //      bMaxBytes = 2^43
  //      spBytes   = 64 + 2^64 - 2^43
  //      unpatched sum wraps to 64 B (ticketOffset) and 68 B (metaTotalBytes).
  if (sizeof(size_t) == 8u) {
    const int wrapHeads = 1 << 29;          // 536870912
    const int wrapRg4 = (1 << 26) - 32;     // 67108832
    if (seer_d64::bMaxElems(wrapHeads) == 0u || seer_d64::spBufBytes(wrapRg4, wrapHeads) == 0u) {
      return fail("wraparound fixture terms unexpectedly overflowed individually");
    }
    if (const size_t v = seer_d64::ticketOffset(wrapRg4, wrapHeads); v != 0u) {
      return fail("ticketOffset wrapped on bMaxBytes + spBytes overflow", v);
    }
    if (const size_t v = seer_d64::metaTotalBytes(wrapRg4, wrapHeads); v != 0u) {
      return fail("metaTotalBytes wrapped on bMaxBytes + spBytes overflow", v);
    }

    // Second near-SIZE_MAX pair: heads = INT_MAX, maxRg4 = 2^24 (spBytes = ~SIZE_MAX - 2^33).
    const int bigRg4 = 1 << 24;
    if (seer_d64::spBufBytes(bigRg4, imax) == 0u) {
      return fail("expected spBufBytes(2^24, INT_MAX) to fit in 64-bit size_t");
    }
    if (const size_t v = seer_d64::ticketOffset(bigRg4, imax); v != 0u) {
      return fail("ticketOffset(2^24, INT_MAX) wrapped on addition overflow", v);
    }
    if (const size_t v = seer_d64::metaTotalBytes(bigRg4, imax); v != 0u) {
      return fail("metaTotalBytes(2^24, INT_MAX) wrapped on addition overflow", v);
    }
  }

  std::printf("PASS seer_d64_h8_meta_bytes_test (LF_FL64_SP_DYN=%d)\n", LF_FL64_SP_DYN);
  return 0;
}
