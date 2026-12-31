// Offline CPU host unit test for N5-128Tile (af3/src/flash90_sp_128.h).
// Build & run (both =0 and =1, C++17 & C++20):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SP_128TILE=0 -DLF_SP128_HOST_TEST_ONLY af3/test_flash90_sp_128.cpp -o /tmp/t0 && /tmp/t0
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SP_128TILE=1 -DLF_SP128_HOST_TEST_ONLY af3/test_flash90_sp_128.cpp -o /tmp/t1 && /tmp/t1
#define LF_SP128_HOST_TEST_ONLY 1
#ifndef LF_FL_SP_128TILE
#define LF_FL_SP_128TILE 1
#endif
#include "src/flash90_sp_128.h"

#include <iostream>

#if LF_FL_SP_128TILE == 0

int main() {
  static_assert(LF_FL_SP_128TILE == 0, "compiled-out default mode");
  std::cout << "test_flash90_sp_128 (LF_FL_SP_128TILE=0) PASS\n";
  return 0;
}

#else

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace fl90::sp128;

static int popcount128(Mask128 m) {
  return __builtin_popcountll(m.lo) + __builtin_popcountll(m.hi);
}

struct SimJobFailure : std::runtime_error {
  int errCode;
  std::string stage;
  SimJobFailure(const std::string& msg, int c = 1, std::string st = "")
      : std::runtime_error(msg), errCode(c), stage(std::move(st)) {}
};

static void testPolicyDefaults() {
  static_assert(LF_FL_SP_128TILE_ENV == 0, "default ENV must be 0 (#54)");
  static_assert(LF_FL_SP_128TILE_SEL == 0u, "fresh-per-call selection default");
  static_assert(LF_FL_SP_128TILE_POOL == 0, "default pool alpha must be 0 (mean)");
  static_assert(sp128Enabled(), "enabled when LF_FL_SP_128TILE=1");
  static_assert(!sp128All1(), "ALL1 default off");
  static_assert(sp128MinN() == 4097, "MIN_N default");
  static_assert(sp128ShortLen() == 128, "SHORT default");
  static_assert(sp128Diag() == 0, "DIAG default");
  static_assert(sp128MinKeep() == 3, "MIN_K default");
  static_assert(sp128PoolPct() == 0, "POOL default");
  static_assert(sp128ThrPct() == 75, "THR default");
  static_assert(sp128FloorPct() == 70, "FLOOR default");
  static_assert(sp128PassLimit(9) == 9, "PASSES=-1 keeps lastPass");
  static_assert(sp128JStride() == 4, "JSTRIDE default");
  static_assert(std::is_nothrow_destructible_v<Sp128JobGuard>, "Sp128JobGuard destructor must be noexcept");
  static_assert(std::is_nothrow_destructible_v<BlockScope>, "BlockScope destructor must be noexcept");

  // Eligibility boundaries: strictly N in [4097..8192], H in [4..16], D == 32,
  // and sparseAllowed() && approxAllowed(2) && lfmath::allowApprox().
  assert(!isEligible128N(4096));
  assert(isEligible128N(4097));
  assert(isEligible128N(6144));
  assert(isEligible128N(8192));
  assert(!isEligible128N(8193));

  assert(!eligibleJob(4096, 4, 32, true, true, true, true, true, true, true, true, true));
  assert(eligibleJob(4097, 4, 32, true, true, true, true, true, true, true, true, true));
  assert(eligibleJob(8192, 16, 32, true, true, true, true, true, true, true, true, true));
  assert(!eligibleJob(8193, 4, 32, true, true, true, true, true, true, true, true, true));
  assert(!eligibleJob(5000, 3, 32, true, true, true, true, true, true, true, true, true));
  assert(!eligibleJob(5000, 17, 32, true, true, true, true, true, true, true, true, true));
  assert(!eligibleJob(5000, 4, 64, true, true, true, true, true, true, true, true, true));
  assert(!eligibleJob(5000, 4, 32, true, true, false, true, true, true, true, true, true));  // sparseAllowed required
  assert(!eligibleJob(5000, 4, 32, true, true, true, false, true, true, true, true, true));  // approx2 required
  assert(!eligibleJob(5000, 4, 32, true, true, true, true, false, true, true, true, true));  // allowApprox required
  assert(!eligibleJob(5000, 4, 32, true, false, true, true, true, true, true, true, true));  // hopper required
  assert(!eligibleJob(5000, 4, 32, true, true, true, true, true, true, false, true, true));  // notSharded required
  assert(!eligibleJob(5000, 4, 32, true, true, true, true, true, true, true, false, true));  // noRecycleTol required
  assert(!eligibleJob(5000, 4, 32, true, true, true, true, true, true, true, true, false));  // pvOk required
}

static void testSpBufContract() {
  for (int n : {4097, 4160, 5120, 6144, 7000, 8192}) {
    const int tiles = (n + 63) / 64;
    assert(tiles >= MIN_TILES && tiles <= MAX_TILES);
    const uint64_t fLo = fullMaskLo(tiles);
    const uint64_t fHi = fullMaskHi(tiles);
    assert(fLo == ~0ull);
    const int hiBits = tiles - 64;
    const uint64_t expHi = (hiBits >= 64) ? ~0ull : ((1ull << hiBits) - 1ull);
    assert(fHi == expHi);
    assert(__builtin_popcountll(fLo) + __builtin_popcountll(fHi) == tiles);

    for (int heads : {4, 8, 16}) {
      const int rg4 = (n + 3) / 4;
      const size_t bytes = spBufBytes(n, heads);
      const size_t expect = (size_t)HEADER_U32 * 4u + (size_t)rg4 * (size_t)heads * 128u * 16u;
      assert(bytes == expect);
      assert(spBuf128Bytes(n, heads) == expect);
      assert(sp128ShapeOk(n, n, 0, heads, D_HEAD));
      assert(!sp128ShapeOk(n, n, 1, heads, D_HEAD));
      // Aligned chunkRow0 (including ragged tail when n % 4 != 0) must pass; unaligned chunkRow0 must fail.
      const int alignedRow0 = (n - 256) & ~3;
      assert(sp128ShapeOk(n, n - alignedRow0, alignedRow0, heads, D_HEAD));
      assert(!sp128ShapeOk(n, 256, alignedRow0 + 1, heads, D_HEAD));
      assert(!sp128ShapeOk(n, 256, alignedRow0 + 2, heads, D_HEAD));
      assert(!sp128ShapeOk(n, 256, alignedRow0 + 3, heads, D_HEAD));
    }
  }

  // Verify index spacing across (g, h, qt) has zero overlap up to MAX_TILES=128.
  assert(mask128Index(0, 0, 0, 4) == 0);
  assert(mask128Index(0, 0, 127, 4) == 254);
  assert(mask128Index(0, 1, 0, 4) == 256);
  assert(mask128Index(1, 0, 0, 4) == 1024);
}

static void testLowVramRBudgetNeverRaised() {
  // Low-VRAM R < 64 (including R < 4) and unaligned glo must NEVER raise R and must cleanly skip sp128.
  for (int n : {4097, 5120, 6144, 8192}) {
    for (size_t R : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 15u, 16u, 31u, 32u, 60u, 63u}) {
      assert(alignChunkRows4(n, R) == R);
      size_t cap = R;
      const bool ok = alignChunkRows4OrSkip(n, cap, 0);
      assert(!ok);
      assert(cap == R);  // Strictly untouched, never raised!
    }
    // Unaligned glo must also leave R untouched and skip sp128.
    for (int glo : {1, 2, 3, 5, 65}) {
      size_t cap = 256u;
      assert(!alignChunkRows4OrSkip(n, cap, glo));
      assert(cap == 256u);
    }
    // Whole grid (R >= n) with aligned glo passes without raising R.
    {
      size_t cap = (size_t)n;
      assert(alignChunkRows4OrSkip(n, cap, 0));
      assert(cap == (size_t)n);
    }
    // Chunked R >= 64 rounds down to <= R and multiple of 4.
    for (size_t R : {64u, 65u, 66u, 67u, 68u, 79u, 80u, 129u, 249u, 256u, 511u, 1025u}) {
      size_t cap = R;
      assert(alignChunkRows4OrSkip(n, cap, 0));
      assert(cap <= R && cap >= 64u && (cap & 3u) == 0u);
    }
  }

  // Verify BlockScope + runSelectorStage cleanly skips sp128 on low-VRAM R < 64 without launching or failing.
  Sp128Meta m{};
  std::vector<uint8_t> storage(scratchAllocBytes(4097, 4), 0u);
  m.bMean = reinterpret_cast<float*>(storage.data());
  m.bMax = m.bMean + 4u * MAX_TILES * MAX_TILES;
  m.dBadHead = reinterpret_cast<uint32_t*>(m.bMean + 2u * 4u * MAX_TILES * MAX_TILES);
  m.spBuf = m.dBadHead + 4u;
  m.maxRg4 = (4097 + 3) / 4;
  m.maxH = 4;
  assert(m.blockOk);

  int dummyQ = 0, dummyB = 0;
  int launchCalls = 0, failCalls = 0;
  {
    BlockScope scope(true, m);
    size_t lowR = 3u;
    if (!alignChunkRows4OrSkip(4097, lowR, 0)) m.blockOk = false;
    assert(lowR == 3u);
    assert(!m.blockOk);
    const bool ran = runSelectorStage<int>(
        m, &dummyQ, nullptr, &dummyB, false, 4097, (int)lowR, 0, 4097, 4, IN_F16, 0,
        [&](bool, const char**) -> int { ++launchCalls; return 0; },
        [&](int, const char*) { ++failCalls; });
    assert(!ran);
    assert(launchCalls == 0 && failCalls == 0);
    assert(!m.used);
  }
  // BlockScope restored blockOk on exit.
  assert(m.blockOk);
}

static void testChunkRowAlignmentAndEquivalence() {
  for (int n : {4097, 4100, 4224, 4351, 5120, 6144, 7777, 8192}) {
    for (size_t R : {64u, 65u, 67u, 99u, 129u, 228u, 249u, 256u, 511u, 1025u}) {
      const size_t r4 = alignChunkRows4(n, R);
      assert((r4 & 3u) == 0u);
      assert(r4 >= 64u && r4 <= R);
      // Every chunk starts on a 4-row group boundary.
      for (size_t r0 = 0; r0 < (size_t)n; r0 += r4) {
        const size_t rows = std::min(r4, (size_t)n - r0);
        assert((r0 & 3u) == 0u);
        assert(sp128ShapeOk(n, (int)rows, (int)r0, 4, D_HEAD));
      }
      // When R >= 256, balancing should avoid leaving a <64-row tail.
      if (R >= 256u) {
        const size_t tail = (size_t)n % r4;
        assert(tail == 0u || tail >= 64u);
      }
    }
  }

  // Whole-grid vs 4-row-aligned chunked readConsumerMask equivalence across all groups and spDiag bits.
  const int n = 4225;  // 67 tiles, ragged tail (n % 4 == 1)
  const int tiles = (n + 63) / 64;
  const int heads = 4;
  const size_t chunkR = alignChunkRows4(n, 249u);
  assert((chunkR & 3u) == 0u);

  const int totalRg4 = (n + 3) / 4;
  auto synthMask = [](int globalG, int h, int qt, int tiles_) -> Mask128 {
    Mask128 m{};
    setTileBit(m, (globalG * 7 + h * 13 + qt) % tiles_);
    setTileBit(m, (globalG * 3 + h * 5 + qt + 31) % tiles_);
    setTileBit(m, (globalG * 11 + h + qt + 64) % tiles_);
    return m;
  };

  for (uint32_t spDiag : {0u, 1u, 2u, 3u, 5u, 10u, 15u}) {
    std::vector<uint32_t> wholeBuf(spBufBytes(n, heads) / sizeof(uint32_t), 0u);
    wholeBuf[0] = BUF_TAG;
    wholeBuf[1] = spDiag;
    wholeBuf[2] = (uint32_t)tiles;
    wholeBuf[3] = (uint32_t)heads;
    wholeBuf[4] = 0u;
    wholeBuf[5] = (uint32_t)n;
    uint64_t* wholePay = reinterpret_cast<uint64_t*>(wholeBuf.data() + HEADER_U32);
    for (int g = 0; g < totalRg4; ++g) {
      for (int h = 0; h < heads; ++h) {
        for (int qt = 0; qt < tiles; ++qt) {
          Mask128 m = synthMask(g, h, qt, tiles);
          applyDiag128(m, qt, 0, g * 4, std::min(4, n - g * 4), n, tiles, spDiag);
          const size_t idx = mask128Index(g, h, qt, heads);
          wholePay[idx] = m.lo;
          wholePay[idx + 1u] = m.hi;
        }
      }
    }

    for (size_t r0 = 0; r0 < (size_t)n; r0 += chunkR) {
      const int rows = (int)std::min(chunkR, (size_t)n - r0);
      const int rg4 = (rows + 3) / 4;
      const int gBase = (int)(r0 >> 2);
      std::vector<uint32_t> chunkBuf(spBufBytes(rows, heads) / sizeof(uint32_t), 0u);
      chunkBuf[0] = BUF_TAG;
      chunkBuf[1] = spDiag;
      chunkBuf[2] = (uint32_t)tiles;
      chunkBuf[3] = (uint32_t)heads;
      chunkBuf[4] = (uint32_t)r0;
      chunkBuf[5] = (uint32_t)rows;
      uint64_t* chunkPay = reinterpret_cast<uint64_t*>(chunkBuf.data() + HEADER_U32);
      for (int g = 0; g < rg4; ++g) {
        for (int h = 0; h < heads; ++h) {
          for (int qt = 0; qt < tiles; ++qt) {
            Mask128 m = synthMask(gBase + g, h, qt, tiles);
            applyDiag128(m, qt, (int)r0, g * 4, std::min(4, rows - g * 4), rows, tiles, spDiag);
            const size_t idx = mask128Index(g, h, qt, heads);
            chunkPay[idx] = m.lo;
            chunkPay[idx + 1u] = m.hi;
          }
        }
      }
      // Spot-check quad/triple items at start, middle, and end of each chunk against whole-grid masks.
      for (int g : {0, rg4 / 2, rg4 - 1}) {
        const int localRow0 = g * 4;
        const int globalRow0 = (int)r0 + localRow0;
        for (int h = 0; h < heads; ++h) {
          for (int qt0 : {0, 32, 60, 64}) {
            const int nq = (qt0 == 64) ? 3 : 4;
            const Mask128 mw = readConsumerMask(wholeBuf.data(), n, n, heads, tiles, qt0, tiles, nq, globalRow0, h, false);
            const Mask128 mc = readConsumerMask(chunkBuf.data(), n, rows, heads, tiles, qt0, tiles, nq, localRow0, h, false);
            assert(mw.lo == mc.lo && mw.hi == mc.hi);
          }
        }
      }
    }
  }
}

static void testPrepareSp128ServeSafeOomAndErrors() {
  constexpr int OK = 0;
  constexpr int OOM = 2;
  constexpr int ERR_OTHER = 11;

  int stickyErr = OK;
  int freeCount = 0;
  size_t reportedOomBytes = 0;
  std::vector<std::vector<uint8_t>> backing;

  auto clearMatching = [&](int err) {
    if (stickyErr == err) stickyErr = OK;
  };
  auto failOom = [&](size_t bytes) {
    reportedOomBytes = bytes;
    throw SimJobFailure("oom", OOM, "fl90.sp128");
  };
  auto failErr = [&](int err, const char* msg) {
    throw SimJobFailure(msg, err, "prepareSp128");
  };

  // Case 1: Normal allocation + exact layout + stale-buffer release on re-prepare.
  {
    Sp128Meta m{};
    const size_t expBytes = scratchAllocBytes(5120, 8);
    const bool ok = prepareSp128Impl<int>(
        m, 5120, 8, false, OK, OOM,
        [&](float** p, size_t bytes) -> int {
          assert(bytes == expBytes);
          backing.emplace_back(bytes + 16u, 0u);
          uintptr_t addr = (reinterpret_cast<uintptr_t>(backing.back().data()) + 15u) & ~uintptr_t(15u);
          *p = reinterpret_cast<float*>(addr);
          return OK;
        },
        [&](void*) -> int { ++freeCount; return OK; },
        clearMatching, failOom, failErr);
    assert(ok);
    assert(m.bMean != nullptr && m.bMax != nullptr && m.dBadHead != nullptr && m.spBuf != nullptr);
    assert((reinterpret_cast<uintptr_t>(m.spBuf) & 15u) == 0u);
    assert(m.maxRg4 == 1280 && m.maxH == 8 && !m.biasReady && !m.used);
    assert(freeCount == 0);

    // Re-preparing when m.bMean is still present frees the old buffer cleanly first.
    const bool ok2 = prepareSp128Impl<int>(
        m, 4097, 4, false, OK, OOM,
        [&](float** p, size_t bytes) -> int {
          backing.emplace_back(bytes + 16u, 0u);
          uintptr_t addr = (reinterpret_cast<uintptr_t>(backing.back().data()) + 15u) & ~uintptr_t(15u);
          *p = reinterpret_cast<float*>(addr);
          return OK;
        },
        [&](void*) -> int { ++freeCount; return OK; },
        clearMatching, failOom, failErr);
    assert(ok2 && freeCount == 1 && m.maxH == 4 && m.maxRg4 == 1025);
  }

  // Case 2: OOM clears matching sticky error, reports exact bytes via scratchReportOOM, throws per-job failure,
  // and leaves all buffer pointers null (no silent sparse <-> dense flip, no process exit).
  {
    Sp128Meta m{};
    stickyErr = OOM;
    reportedOomBytes = 0;
    bool caught = false;
    try {
      (void)prepareSp128Impl<int>(
          m, 8192, 4, false, OK, OOM,
          [&](float** p, size_t) -> int { *p = nullptr; return OOM; },
          [&](void*) -> int { ++freeCount; return OK; },
          clearMatching, failOom, failErr);
    } catch (const SimJobFailure& e) {
      caught = true;
      assert(e.errCode == OOM);
      assert(e.stage == "fl90.sp128");
    }
    assert(caught);
    assert(stickyErr == OK);
    assert(reportedOomBytes == scratchAllocBytes(8192, 4));
    assert(!m.bMean && !m.bMax && !m.dBadHead && !m.spBuf && m.maxRg4 == 0 && m.maxH == 0);
  }

  // Case 3: Non-OOM allocation failure clears ONLY matching sticky error (preserves unrelated error) and fails job.
  {
    Sp128Meta m{};
    stickyErr = 99;  // unrelated error must not be consumed
    bool caught = false;
    try {
      (void)prepareSp128Impl<int>(
          m, 4097, 4, false, OK, OOM,
          [&](float** p, size_t) -> int { *p = nullptr; return ERR_OTHER; },
          [&](void*) -> int { return OK; },
          clearMatching, failOom, failErr);
    } catch (const SimJobFailure& e) {
      caught = true;
      assert(e.errCode == ERR_OTHER);
    }
    assert(caught);
    assert(stickyErr == 99);
    assert(!m.bMean && !m.spBuf);
  }

  // Case 4: Capture-time preparation is rejected via failErr without attempting allocation.
  {
    Sp128Meta m{};
    int allocCalls = 0;
    bool caught = false;
    try {
      (void)prepareSp128Impl<int>(
          m, 4097, 4, true, OK, OOM,
          [&](float**, size_t) -> int { ++allocCalls; return OK; },
          [&](void*) -> int { return OK; },
          clearMatching, failOom, failErr);
    } catch (const SimJobFailure& e) {
      caught = true;
      assert(e.errCode == OK);
    }
    assert(caught && allocCalls == 0);
  }
}

static void testNoexceptGuardsUnwinding() {
  Sp128Meta m{};
  float dummyBuf = 0.f;
  m.bMean = &dummyBuf;
  m.passActive = true;
  m.pendingN = 6144;
  m.pendingH = 8;
  m.biasReady = true;
  m.biasPtr = &dummyBuf;
  m.used = true;
  m.blockOk = false;
  m.chainFloor = Mask128{1ull, 2ull};

  bool sp128AllowedFlag = true;
  bool sparsePassFlag = true;
  bool caught = false;
  try {
    Sp128JobGuard guard{true, m, sp128AllowedFlag, sparsePassFlag};
    BlockScope blk(false, m);
    throw SimJobFailure("simulated capture/launch failure", 7, "sp128WgmmaMaskK");
  } catch (const SimJobFailure& e) {
    caught = true;
    assert(e.errCode == 7);
  }
  assert(caught);
  // Sp128JobGuard reset all TLS flags noexcept while leaving bMean intact for post-sync releaseSp128().
  assert(!sp128AllowedFlag);
  assert(!sparsePassFlag);
  assert(!m.biasReady && m.biasPtr == nullptr && !m.used);
  assert(!m.passActive && m.pendingN == 0 && m.pendingH == 0 && m.blockOk);
  assert(m.chainFloor.lo == 0ull && m.chainFloor.hi == 0ull);
  assert(m.bMean == &dummyBuf);
}

static void testStagedSelectorLaunchErrorPropagation() {
  Sp128Meta m{};
  std::vector<uint8_t> storage(scratchAllocBytes(5120, 4), 0u);
  m.bMean = reinterpret_cast<float*>(storage.data());
  m.bMax = m.bMean + 4u * MAX_TILES * MAX_TILES;
  m.dBadHead = reinterpret_cast<uint32_t*>(m.bMean + 2u * 4u * MAX_TILES * MAX_TILES);
  m.spBuf = m.dBadHead + 4u;
  m.maxRg4 = (5120 + 3) / 4;
  m.maxH = 4;

  int qDummy = 0, bDummy1 = 0, bDummy2 = 0;

  // A prior job may still own the storage while this pass is dense or ineligible.
  // A generic sparse flag alone may not launch a selector.
  auto attempted = [&] {
    return runSelectorStage<int>(
        m, &qDummy, nullptr, &bDummy1, false, 5120, 256, 0, 5120, 4, IN_F16, 0,
        [](bool, const char**) -> int { assert(false && "unexpected selector launch"); return 1; },
        [](int, const char*) { assert(false && "unexpected selector error"); });
  };
  m.pendingN = 5120;
  m.pendingH = 4;
  assert(!attempted());
  m.passActive = true;
  m.pendingN = 5000;
  assert(!attempted());
  m.pendingN = 5120;
  m.pendingH = 0;
  assert(!attempted());
  m.pendingH = 4;
  assert(!m.used && !m.biasReady);

  // 1) Multi-chunk happy path: chunk 0 runs bias, chunk 1 reuses bias, new biasPtr re-runs bias.
  {
    std::vector<bool> ranBiasLog;
    auto noFail = [](int, const char*) { assert(false && "should not fail"); };
    const bool ok0 = runSelectorStage<int>(
        m, &qDummy, nullptr, &bDummy1, false, 5120, 256, 0, 5120, 4, IN_F16, 0,
        [&](bool runBias, const char**) -> int { ranBiasLog.push_back(runBias); return 0; }, noFail);
    const bool ok1 = runSelectorStage<int>(
        m, &qDummy, nullptr, &bDummy1, false, 5120, 256, 256, 5120, 4, IN_F16, 0,
        [&](bool runBias, const char**) -> int { ranBiasLog.push_back(runBias); return 0; }, noFail);
    const bool ok2 = runSelectorStage<int>(
        m, &qDummy, nullptr, &bDummy2, false, 5120, 256, 512, 5120, 4, IN_F16, 0,
        [&](bool runBias, const char**) -> int { ranBiasLog.push_back(runBias); return 0; }, noFail);
    assert(ok0 && ok1 && ok2);
    assert(ranBiasLog.size() == 3 && ranBiasLog[0] && !ranBiasLog[1] && ranBiasLog[2]);
    assert(m.biasReady && m.biasPtr == &bDummy2 && m.used);
  }

  // 2) Staged failure at every stage (cudaMemsetAsync, biasTile128K, sp128WgmmaMaskK, sp128All1K, preexisting)
  //    must propagate to failFn (stopping before consumer!), invalidate biasReady, and never set used=true.
  for (const char* stage : {"preexisting", "cudaMemsetAsync", "biasTile128K", "sp128WgmmaMaskK", "sp128All1K"}) {
    m.used = false;
    m.biasReady = true;
    m.biasPtr = &bDummy1;
    bool consumerReached = false;
    bool caught = false;
    try {
      const bool ok = runSelectorStage<int>(
          m, &qDummy, nullptr, &bDummy1, false, 5120, 256, 0, 5120, 4, IN_F16, 0,
          [&](bool, const char** failedStage) -> int {
            if (failedStage) *failedStage = stage;
            return 9;  // simulated cudaErrorInvalidConfiguration
          },
          [](int err, const char* st) {
            throw SimJobFailure("launch failed", err, st ? st : "");
          });
      if (ok) consumerReached = true;
    } catch (const SimJobFailure& e) {
      caught = true;
      assert(e.errCode == 9);
      assert(e.stage == stage);
    }
    assert(caught);
    assert(!consumerReached);
    assert(!m.biasReady && m.biasPtr == nullptr);
    assert(!m.used);
  }
}

// Host mirror of sp128WgmmaMaskK's fail-closed scan + score reduction across all 4 layouts (JSTRIDE=4).
// Verifies that a NaN / +Inf / -Inf on ANY non-strided token (tok % JSTRIDE != 0) or on ANY row
// sets badInput -> all-ones dense mask instead of being skipped by JSTRIDE.
static void testNonStridedNonFiniteFailClosed() {
  constexpr int JSTRIDE = 4;
  const int tiles = 66;
  const uint64_t fullLo = fullMaskLo(tiles);
  const uint64_t fullHi = fullMaskHi(tiles);

  auto runTileScan = [&](int layout, const std::vector<float>& qTok, const std::vector<float>& kTok,
                         float qScale) -> Mask128 {
    (void)layout;
    bool badInput = !std::isfinite(qScale);
    float sq = 0.f, sk = 0.f;
    int cnt = 0;
    const int len = (int)qTok.size();
    for (int tok = 0; tok < len; ++tok) {
      const float qv = qTok[tok];
      const float kv = kTok[tok];
      if (!std::isfinite(qv) || !std::isfinite(kv)) { badInput = true; }
      if ((tok % JSTRIDE) != 0) continue;
      sq += qv;
      sk += kv;
      ++cnt;
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const float qm = sq * (inv * qScale);
    const float km = sk * inv;
    if (!std::isfinite(qm) || !std::isfinite(km) || std::fabs(qm) > 65504.f || std::fabs(km) > 65504.f) {
      badInput = true;
    }
    if (badInput) return Mask128{fullLo, fullHi};
    Mask128 sparse{};
    setTileBit(sparse, 0);
    setTileBit(sparse, 1);
    setTileBit(sparse, 2);
    return sparse;
  };

  const float nanV = std::numeric_limits<float>::quiet_NaN();
  const float posInf = std::numeric_limits<float>::infinity();
  const float negInf = -std::numeric_limits<float>::infinity();

  for (int layout : {IN_F16, IN_Q8_F16, IN_K8Q8, IN_K8Q8_PACK}) {
    std::vector<float> qClean(64, 0.25f), kClean(64, 0.25f);
    const Mask128 mClean = runTileScan(layout, qClean, kClean, 1.f);
    assert(popcount128(mClean) == 3);

    // Non-strided token positions (tok = 1, 2, 3, 5, 63) must trip fail-closed dense mask for both Q and K.
    for (int badTok : {1, 2, 3, 5, 63}) {
      for (float badVal : {nanV, posInf, negInf}) {
        auto qBad = qClean;
        qBad[badTok] = badVal;
        const Mask128 mq = runTileScan(layout, qBad, kClean, 1.f);
        assert(mq.lo == fullLo && mq.hi == fullHi);

        auto kBad = kClean;
        kBad[badTok] = badVal;
        const Mask128 mk = runTileScan(layout, qClean, kBad, 1.f);
        assert(mk.lo == fullLo && mk.hi == fullHi);
      }
    }

    // Non-finite qScale or FP16-overflowing tile mean must also trip fail-closed dense mask.
    const Mask128 mBadScale = runTileScan(layout, qClean, kClean, nanV);
    assert(mBadScale.lo == fullLo && mBadScale.hi == fullHi);
    const Mask128 mOvf = runTileScan(layout, std::vector<float>(64, 40000.f), kClean, 2.f);
    assert(mOvf.lo == fullLo && mOvf.hi == fullHi);
  }
}

static void testReadConsumerMaskParity() {
  const int n = 5120;      // 80 tiles
  const int tiles = 80;
  const int heads = 8;
  const int rows = 256;    // chunked rows < n
  const int chunkRow0 = 4100;  // 4-row aligned; spans tile 64 (4100..4159) -> tile 67 (4355)
  const uint32_t spDiag = 2u | 8u;  // row diag + +/-1 neighbor

  std::vector<uint32_t> buf(spBufBytes(rows, heads) / sizeof(uint32_t), 0u);
  buf[0] = BUF_TAG;
  buf[1] = spDiag;
  buf[2] = (uint32_t)tiles;
  buf[3] = (uint32_t)heads;
  buf[4] = (uint32_t)chunkRow0;
  buf[5] = (uint32_t)rows;

  uint64_t* payload = reinterpret_cast<uint64_t*>(buf.data() + HEADER_U32);
  auto putMask = [&](int g, int h, int qt, Mask128 m) {
    const size_t idx = mask128Index(g, h, qt, heads);
    payload[idx] = m.lo;
    payload[idx + 1u] = m.hi;
  };

  // Case 1: Quad (nq=4, isPair=false) at g=3 (row0=12), h=5, qt0=72.
  Mask128 q72{1ull << 10, 0ull};
  Mask128 q73{0ull, 1ull << (73 - 64)};
  Mask128 q74{1ull << 1, 0ull};
  Mask128 q75{0ull, 1ull << (79 - 64)};
  putMask(3, 5, 72, q72);
  putMask(3, 5, 73, q73);
  putMask(3, 5, 74, q74);
  putMask(3, 5, 75, q75);

  const Mask128 mQuad = readConsumerMask(buf.data(), n, rows, heads, tiles, 72, tiles, 4, 12, 5, false);
  // Union of q72..q75 plus row diag for chunkRow0+12..15 = 4112..4115 (tile 64) + neighbors 63, 65.
  assert(testTile(mQuad, 1));
  assert(testTile(mQuad, 10));
  assert(testTile(mQuad, 63));
  assert(testTile(mQuad, 64));
  assert(testTile(mQuad, 65));
  assert(testTile(mQuad, 73));
  assert(testTile(mQuad, 79));
  assert(!testTile(mQuad, 78));
  assert(popcount128(mQuad) == 7);

  // Case 2: Triple (nq=3, isPair=false) at tail qt0=77 (tiles 77, 78, 79 only).
  putMask(3, 5, 77, Mask128{1ull << 5, 0ull});
  putMask(3, 5, 78, Mask128{0ull, 1ull << (70 - 64)});
  putMask(3, 5, 79, Mask128{0ull, 1ull << (79 - 64)});
  const Mask128 mTrip = readConsumerMask(buf.data(), n, rows, heads, tiles, 77, tiles, 3, 12, 5, false);
  assert(testTile(mTrip, 5));
  assert(testTile(mTrip, 70));
  assert(testTile(mTrip, 79));
  assert(testTile(mTrip, 64));
  assert(popcount128(mTrip) == 6);

  // Case 3: PAIR8 (nq=2, isPair=true) unions g and g+1 and spans 8 rows for chunkRow0+row0.
  // Pick row0=56 so chunkRow0+56..63 = 4156..4163 crosses tile 64 -> tile 65!
  putMask(14, 2, 78, Mask128{1ull << 2, 0ull});
  putMask(14, 2, 79, Mask128{0ull, 0ull});
  putMask(15, 2, 78, Mask128{0ull, 0ull});
  putMask(15, 2, 79, Mask128{0ull, 1ull << (77 - 64)});
  const Mask128 mPair = readConsumerMask(buf.data(), n, rows, heads, tiles, 78, tiles, 2, 56, 2, true);
  assert(testTile(mPair, 2));
  assert(testTile(mPair, 77));
  // 4156>>6 == 64, 4163>>6 == 65; with spDiag&8u neighbors -> 63, 64, 65, 66.
  assert(testTile(mPair, 63));
  assert(testTile(mPair, 64));
  assert(testTile(mPair, 65));
  assert(testTile(mPair, 66));

  // Case 4: Popcount floor (< 3 bits -> OR with 7ull).
  buf[1] = 0u;  // no spDiag
  putMask(0, 0, 10, Mask128{0ull, 1ull << (75 - 64)});
  const Mask128 mFloor = readConsumerMask(buf.data(), n, rows, heads, tiles, 10, tiles, 1, 0, 0, false);
  assert(testTile(mFloor, 0) && testTile(mFloor, 1) && testTile(mFloor, 2));
  assert(testTile(mFloor, 75));
  assert(popcount128(mFloor) == 4);

  // Case 5: Invalid header / unaligned chunkRow0 / bounds / null buffer falls back to full 128-bit dense mask.
  const Mask128 expDense{fullMaskLo(tiles), fullMaskHi(tiles)};
  assert(readConsumerMask(nullptr, n, rows, heads, tiles, 0, tiles, 4, 0, 0, false).lo == expDense.lo);
  assert(readConsumerMask(nullptr, n, rows, heads, tiles, 0, tiles, 4, 0, 0, false).hi == expDense.hi);
  buf[0] = 3u;  // wrong tag
  const Mask128 mBadTag = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, tiles, 4, 0, 0, false);
  assert(mBadTag.lo == expDense.lo && mBadTag.hi == expDense.hi);
  buf[0] = BUF_TAG;
  buf[4] = (uint32_t)(chunkRow0 + 1);  // unaligned chunkRow0
  const Mask128 mBadAlign = readConsumerMask(buf.data(), n, rows, heads, tiles, 0, tiles, 4, 0, 0, false);
  assert(mBadAlign.lo == expDense.lo && mBadAlign.hi == expDense.hi);
  buf[4] = (uint32_t)chunkRow0;

  // Case 6: Out-of-range qt1 > tiles is clamped safely (doesn't read past tiles).
  const Mask128 mClamp = readConsumerMask(buf.data(), n, rows, heads, tiles, 79, tiles + 10, 4, 0, 0, false);
  assert(popcount128(mClamp) >= 3);

  // Case 7: applyDiag128 query+row diagonal parity.
  Mask128 dm{};
  applyDiag128(dm, 70, chunkRow0, 56, 8, rows, tiles, 1u | 2u | 4u | 8u);
  assert(testTile(dm, 69) && testTile(dm, 70) && testTile(dm, 71));
  assert(testTile(dm, 63) && testTile(dm, 64) && testTile(dm, 65) && testTile(dm, 66));
}

static void testBuildChainFloor128() {
  const int n = 4480;  // 70 tiles
  std::vector<int> asym(n, 1);
  // Chain 1: tokens 0..4095 (tiles 0..63, full 64-token tiles, len >= 128) -> NOT in floor.
  // Chain 2: tokens 4096..4159 (tile 64, len=64 < 128) -> IN floor (tile 64).
  for (int j = 4096; j < 4160; ++j) asym[j] = 2;
  // Chain 3: tokens 4160..4287 (tiles 65, 66, len=128 >= 128, both full) -> NOT in floor.
  for (int j = 4160; j < 4288; ++j) asym[j] = 3;
  // Chain 4 & 5: mixed inside tile 67 (4288..4351) + chain 5 spans 4320..4479 (tiles 67, 68, 69; tile 68 full, 69 partial!).
  for (int j = 4288; j < 4320; ++j) asym[j] = 4;
  for (int j = 4320; j < n; ++j) asym[j] = 5;

  const Mask128 fl = buildChainFloor128(asym.data(), n, 128);
  assert(fl.lo == 0ull);
  assert(testTile(fl, 64));   // len < 128
  assert(!testTile(fl, 65));  // full and len >= 128
  assert(!testTile(fl, 66));  // full and len >= 128
  assert(testTile(fl, 67));   // chain 4 < 128 and mixed
  // Note: chain 5 has len=160 >= 128 AND tile 68 is full (same==true), so chain 5 has full=true;
  // only chain 4 (in tile 67) lacks a full tile and has len < 128.
  assert(!testTile(fl, 68));
  assert(!testTile(fl, 69));

  // Make tokens 4420..4479 chain 6 (60 tokens < 64): must pin tile 69 even if shortLen==0!
  for (int j = 4420; j < n; ++j) asym[j] = 6;
  const Mask128 fl0 = buildChainFloor128(asym.data(), n, 0);
  assert(!testTile(fl0, 64));  // tile 64 is full, shortLen=0 doesn't pin it
  assert(testTile(fl0, 67));   // mixed tile 67 -> chain 4 has full=false
  assert(testTile(fl0, 69));   // chain 6 has only 60 tokens -> full=false -> tile 69 pinned
}

static void testEstimate128TileModel() {
  const auto r4k = estimate128TileModel(4097, 4, 256, 0.25);
  const auto r6k = estimate128TileModel(6144, 8, 256, 0.25);
  const auto r8k = estimate128TileModel(8192, 16, 256, 0.25);
  assert(r4k.triSpeedup > 2.5 && r4k.estFoldSpeedup > 1.5);
  assert(r6k.triSpeedup > 2.5 && r6k.extraVramMiB > 0.0 && r6k.dollarSavedPer1k > 0.0);
  assert(r8k.triSpeedup > 2.5 && r8k.denseTriMs > r4k.denseTriMs);

  const auto r8kLow = estimate128TileModel(8192, 16, 256, 0.15);
  assert(r8kLow.triSpeedup > r8k.triSpeedup);
  assert(r8kLow.dollarSavedPer1k > r8k.dollarSavedPer1k);
}

int main() {
  testPolicyDefaults();
  testSpBufContract();
  testLowVramRBudgetNeverRaised();
  testChunkRowAlignmentAndEquivalence();
  testPrepareSp128ServeSafeOomAndErrors();
  testNoexceptGuardsUnwinding();
  testStagedSelectorLaunchErrorPropagation();
  testNonStridedNonFiniteFailClosed();
  testReadConsumerMaskParity();
  testBuildChainFloor128();
  testEstimate128TileModel();
  std::cout << "test_flash90_sp_128 (LF_FL_SP_128TILE=1) PASS\n";
  return 0;
}

#endif
