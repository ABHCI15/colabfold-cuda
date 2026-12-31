// Standalone pure-CPU bounds, division-by-zero, and overflow tests for af2/src/af2_sp_sel.h.
#ifndef LF_AF2_SP
#define LF_AF2_SP 1
#endif
#include "src/af2_sp_sel.h"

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

af2sp::FoldEligibilityInput makeValidEligibility() {
  af2sp::FoldEligibilityInput in;
  in.spEnabled = true;
  in.fast = true;
  in.af2P16 = true;
  in.passes = 4;
  in.sparseAllowed = true;
  in.approx2Allowed = true;
  in.allowApprox = true;
  in.hopper = true;
  in.L = 1024;
  in.minActiveN = 769;
  in.maxN = af2sp::MAX_SP_N;
  return in;
}

void testFoldActiveAndWorkspaceOverflowGuards() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  auto in = makeValidEligibility();
  REQ(af2sp::computeFoldActive(in), "valid eligibility must pass");

  for (int badL : {0, -1, -64, kMin, af2sp::MAX_SP_N + 1, kMax - 10, kMax}) {
    in.L = badL;
    REQ(!af2sp::computeFoldActive(in), "out-of-range L must be rejected without overflow");
    const auto lay = af2sp::computeWorkspaceLayout(badL, 512, 8);
    REQ(lay.totalBytes == 0u, "out-of-range L workspace must be empty without overflow");
  }
}

void testNextChunkRowsGuards() {
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

  // R == 0 must return remaining without dividing by zero.
  REQ(af2sp::nextChunkRows(200u, 0u) == 200u, "R == 0 must return remaining");
  REQ(af2sp::nextChunkRows(0u, 0u) == 0u, "remaining == 0, R == 0 must return 0");

  // Unsplittable tails (last < remaining < last + CHUNK_MIN_ROWS) must return remaining >= CHUNK_MIN_ROWS.
  for (size_t rem = 73u; rem <= 135u; ++rem) {
    const size_t last = af2sp::CHUNK_MIN_ROWS + (rem % af2sp::CHUNK_ALIGN);
    const size_t got = af2sp::nextChunkRows(rem, 72u);
    if (rem < last + af2sp::CHUNK_MIN_ROWS) {
      REQ(got == rem && got >= af2sp::CHUNK_MIN_ROWS, "unsplittable remainder returned < CHUNK_MIN_ROWS");
    } else {
      REQ(got == af2sp::CHUNK_MIN_ROWS && got <= 72u, "exact split boundary should return CHUNK_MIN_ROWS");
    }
  }

  // Exact boundary remaining == 128, R == 72 splits cleanly into 64 + 64 (respecting <= R).
  REQ(af2sp::nextChunkRows(128u, 72u) == 64u, "remaining=128, R=72 must return 64");

  // Large size_t values must not wrap body + R - 1u or CHUNK_MIN_ROWS * (k - 1u).
  const size_t bigR = kSizeMax / 2u + 100u;
  REQ(af2sp::nextChunkRows(kSizeMax, bigR) == bigR, "body + R - 1u wraparound broke nextChunkRows");
  REQ(af2sp::nextChunkRows(kSizeMax, 1u) == 1u, "CHUNK_MIN_ROWS * (k - 1u) wraparound broke nextChunkRows");
}

}  // namespace

int main() {
  testFoldActiveAndWorkspaceOverflowGuards();
  testNextChunkRowsGuards();
  std::printf("test_af2_sp_sel_bounds: PASS\n");
  return 0;
}
