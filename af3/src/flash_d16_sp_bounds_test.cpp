// Regression tests for size_t overflow in spBufWords/spBufBytes and row0/rows bounds
// and slice-advance safety in runStagedLaunch (af3/src/flash_d16_sp.h).
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all af3/src/flash_d16_sp_bounds_test.cpp -o /tmp/flash_d16_sp_bounds_test && /tmp/flash_d16_sp_bounds_test
//   g++ -std=c++20 -O2 -Wall -Wextra af3/src/flash_d16_sp_bounds_test.cpp -o /tmp/flash_d16_sp_bounds_test20 && /tmp/flash_d16_sp_bounds_test20

#define LF_FLASH_D16_SP_HOST_TEST 1
#ifndef LF_FLASH_D16_SP
#define LF_FLASH_D16_SP 1
#endif
#include "flash_d16_sp.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace {

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL flash_d16_sp_bounds_test (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

void testSpBufWordsAndBytesOverflow() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // Preserve HEADER_U32 contract on non-positive rows or heads.
  REQ(flash_d16_sp::spBufWords(0, 4) == flash_d16_sp::HEADER_U32,
      "spBufWords(0, 4) must stay HEADER_U32");
  REQ(flash_d16_sp::spBufWords(-1, 4) == flash_d16_sp::HEADER_U32,
      "spBufWords(-1, 4) must stay HEADER_U32");
  REQ(flash_d16_sp::spBufWords(4, 0) == flash_d16_sp::HEADER_U32,
      "spBufWords(4, 0) must stay HEADER_U32");
  REQ(flash_d16_sp::spBufWords(4, -1) == flash_d16_sp::HEADER_U32,
      "spBufWords(4, -1) must stay HEADER_U32");
  REQ(flash_d16_sp::spBufWords(kMin, kMin) == flash_d16_sp::HEADER_U32,
      "spBufWords(INT_MIN, INT_MIN) must stay HEADER_U32");
  REQ(flash_d16_sp::spBufBytes(0, 4) == flash_d16_sp::HEADER_U32 * sizeof(uint32_t),
      "spBufBytes(0, 4) must preserve header bytes");
  REQ(flash_d16_sp::spBufBytes(-4, 4) == flash_d16_sp::HEADER_U32 * sizeof(uint32_t),
      "spBufBytes(-4, 4) must preserve header bytes");
  REQ(flash_d16_sp::spBufBytes(4, -4) == flash_d16_sp::HEADER_U32 * sizeof(uint32_t),
      "spBufBytes(4, -4) must preserve header bytes");

  // Preserve valid positive geometry and constexpr usability.
  constexpr size_t kFixedWords = flash_d16_sp::spBufWords(flash_d16_sp::MAX_SLICE_ROWS,
                                                          flash_d16_sp::MAX_HEADS);
  constexpr size_t kFixedBytes = flash_d16_sp::spBufBytes(flash_d16_sp::MAX_SLICE_ROWS,
                                                          flash_d16_sp::MAX_HEADS);
  static_assert(kFixedWords == flash_d16_sp::HEADER_U32 + 256u * 16u * 64u * 2u,
                "fixed spBufWords mismatch");
  static_assert(kFixedBytes == kFixedWords * sizeof(uint32_t),
                "fixed spBufBytes mismatch");
  REQ(flash_d16_sp::spBufFixedBytes() == kFixedBytes, "spBufFixedBytes regressed");
  REQ(flash_d16_sp::fixedVramBytes() == 2359360u, "fixedVramBytes regressed");
  REQ(flash_d16_sp::selectorVramBytes(0, 4) ==
      flash_d16_sp::bMaxBytes() + flash_d16_sp::HEADER_U32 * sizeof(uint32_t),
      "selectorVramBytes(0, 4) regressed");

  // Overflow in spBufWords must fail closed to 0 instead of wrapping modulo 2^64.
  REQ(flash_d16_sp::spBufWords(kMax, kMax) == 0u,
      "spBufWords(INT_MAX, INT_MAX) must return 0 on size_t overflow");
  REQ(flash_d16_sp::spBufBytes(kMax, kMax) == 0u,
      "spBufBytes(INT_MAX, INT_MAX) must return 0 on size_t overflow");

  if constexpr (sizeof(size_t) == 8) {
    // 2^29 * 2^28 * 128 == 2^64: wrapped to HEADER_U32 (16) before overflow check.
    constexpr int kRowsWrap64 = 1 << 29;
    constexpr int kHeadsWrap64 = 1 << 28;
    REQ(flash_d16_sp::spBufWords(kRowsWrap64, kHeadsWrap64) == 0u,
        "spBufWords(2^29, 2^28) must detect exact 2^64 wrap");
    REQ(flash_d16_sp::spBufBytes(kRowsWrap64, kHeadsWrap64) == 0u,
        "spBufBytes(2^29, 2^28) must detect exact 2^64 wrap");

    // 2^28 * 2^27 * 128 == 2^62 fits in size_t words, but words * 4 wraps modulo 2^64 to 64 B.
    constexpr int kRowsByteWrap = 1 << 28;
    constexpr int kHeadsByteWrap = 1 << 27;
    constexpr size_t kExpectedWords = flash_d16_sp::HEADER_U32 + (size_t(1) << 62);
    REQ(flash_d16_sp::spBufWords(kRowsByteWrap, kHeadsByteWrap) == kExpectedWords,
        "spBufWords(2^28, 2^27) should succeed without overflow");
    REQ(flash_d16_sp::spBufBytes(kRowsByteWrap, kHeadsByteWrap) == 0u,
        "spBufBytes(2^28, 2^27) must detect words * sizeof(uint32_t) overflow");

    // Just below the byte-multiplication overflow boundary must still succeed exactly.
    constexpr int kRowsNearMax = (1 << 28) - 1;
    constexpr int kHeadsNearMax = 1 << 27;
    constexpr size_t kNearWords =
        flash_d16_sp::HEADER_U32 + (size_t)kRowsNearMax * (size_t)kHeadsNearMax * 128u;
    REQ(flash_d16_sp::spBufWords(kRowsNearMax, kHeadsNearMax) == kNearWords,
        "spBufWords just below byte overflow boundary must succeed");
    REQ(flash_d16_sp::spBufBytes(kRowsNearMax, kHeadsNearMax) == kNearWords * sizeof(uint32_t),
        "spBufBytes just below byte overflow boundary must succeed");
  }
}

void testRunStagedLaunchBoundsAndOverflow() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

  struct Trace {
    int biasCalls = 0;
    int selectCalls = 0;
    int consumerCalls = 0;
    int checkCalls = 0;
    std::vector<std::pair<size_t, int>> slices;
  };

  auto runFailFast = [](size_t rows, int row0, int failSelectOnCall) {
    Trace tr;
    const bool ok = flash_d16_sp::runStagedLaunch<int>(
        rows, row0, 0, "consumer",
        [&]() -> int {
          ++tr.biasCalls;
          return 0;
        },
        [&](size_t /*at*/, size_t r, int sliceRow0) -> int {
          ++tr.selectCalls;
          tr.slices.push_back({r, sliceRow0});
          if (failSelectOnCall > 0 && tr.selectCalls >= failSelectOnCall) return 1;
          return 0;
        },
        [&](size_t /*at*/, size_t /*r*/) -> int {
          ++tr.consumerCalls;
          return 0;
        },
        [&](int /*err*/, const char* /*stage*/) {
          ++tr.checkCalls;
        });
    return std::make_pair(ok, tr);
  };

  // 1. Negative row0 must fail closed immediately with zero launches.
  for (int badRow0 : {-1, -256, kMin}) {
    for (size_t rows : {(size_t)0, (size_t)1, (size_t)4}) {
      auto [ok, tr] = runFailFast(rows, badRow0, 1);
      REQ(!ok, "negative row0 must return false");
      REQ(tr.biasCalls == 0 && tr.selectCalls == 0 && tr.consumerCalls == 0 && tr.checkCalls == 0,
          "negative row0 must reject before launching any stage");
    }
  }

  // 2. Signed int overflow in row0 + at (or row0 + rows - 1) must fail closed before launching.
  struct BadRange { size_t rows; int row0; const char* label; };
  const BadRange badRanges[] = {
      {2u, kMax, "row0=INT_MAX, rows=2 overflows int"},
      {257u, kMax - 255, "row0=INT_MAX-255, rows=257 overflows int on slice 1"},
      {300u, kMax - 100, "row0=INT_MAX-100, rows=300 overflows int on slice 1"},
      {(size_t)kMax + 2u, 0, "rows=INT_MAX+2 overflows int"},
      {kSizeMax - 10u, 0, "rows=SIZE_MAX-10 must be rejected without loop wrap"},
      {kSizeMax, 0, "rows=SIZE_MAX must be rejected without loop wrap"},
  };
  for (const auto& tc : badRanges) {
    auto [ok, tr] = runFailFast(tc.rows, tc.row0, 2);
    REQ(!ok, tc.label);
    REQ(tr.biasCalls == 0 && tr.selectCalls == 0 && tr.consumerCalls == 0 && tr.checkCalls == 0,
        tc.label);
  }

  // 3. Exact valid upper boundaries must still succeed cleanly without overflow.
  {
    auto [ok, tr] = runFailFast(0u, 0, 0);
    REQ(ok && tr.biasCalls == 1 && tr.selectCalls == 0 && tr.consumerCalls == 0 && tr.checkCalls == 0,
        "rows=0, row0=0 must keep existing no-slice behavior");
  }
  {
    auto [ok, tr] = runFailFast(1u, kMax, 0);
    REQ(ok && tr.biasCalls == 1 && tr.selectCalls == 1 && tr.consumerCalls == 1 && tr.checkCalls == 0,
        "rows=1, row0=INT_MAX must succeed");
    REQ(tr.slices.size() == 1 && tr.slices[0].first == 1u && tr.slices[0].second == kMax,
        "rows=1, row0=INT_MAX slice geometry mismatch");
  }
  {
    auto [ok, tr] = runFailFast(256u, kMax - 255, 0);
    REQ(ok && tr.biasCalls == 1 && tr.selectCalls == 1 && tr.consumerCalls == 1 && tr.checkCalls == 0,
        "rows=256, row0=INT_MAX-255 must succeed");
    REQ(tr.slices.size() == 1 && tr.slices[0].first == 256u && tr.slices[0].second == kMax - 255,
        "rows=256, row0=INT_MAX-255 slice geometry mismatch");
  }
  {
    auto [ok, tr] = runFailFast(512u, kMax - 511, 0);
    REQ(ok && tr.biasCalls == 1 && tr.selectCalls == 2 && tr.consumerCalls == 2 && tr.checkCalls == 0,
        "rows=512, row0=INT_MAX-511 must succeed");
    REQ(tr.slices.size() == 2 &&
        tr.slices[0].first == 256u && tr.slices[0].second == kMax - 511 &&
        tr.slices[1].first == 256u && tr.slices[1].second == kMax - 255,
        "rows=512, row0=INT_MAX-511 slice geometry mismatch");
  }
  {
    auto [ok, tr] = runFailFast(300u, 64, 0);
    REQ(ok && tr.biasCalls == 1 && tr.selectCalls == 2 && tr.consumerCalls == 2 && tr.checkCalls == 0,
        "rows=300, row0=64 happy path regressed");
    REQ(tr.slices.size() == 2 &&
        tr.slices[0].first == 256u && tr.slices[0].second == 64 &&
        tr.slices[1].first == 44u && tr.slices[1].second == 320,
        "rows=300, row0=64 slice geometry mismatch");
  }

  // 4. Mid-flight stage failure propagation must remain intact.
  {
    auto [ok, tr] = runFailFast(300u, 64, 2);
    REQ(!ok && tr.biasCalls == 1 && tr.selectCalls == 2 && tr.consumerCalls == 1 && tr.checkCalls == 1,
        "select failure on slice 1 must stop before slice 1 consumer");
  }
}

}  // namespace

int main() {
  testSpBufWordsAndBytesOverflow();
  testRunStagedLaunchBoundsAndOverflow();
  std::printf("flash_d16_sp_bounds_test: PASS\n");
  return 0;
}
