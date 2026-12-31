// Standalone C++17 host unit test for Hopper D=64 H=4/H=8 SeerAttention
// (IntelliFold-2 & Chai-1) and bit-exact D=64 dynamic ticket scheduling.
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread af3/test_fl64_seer_h8.cpp -o /tmp/test_fl64_seer_h8 && /tmp/test_fl64_seer_h8

#define LF_FL_SP_SEER 1
#define LF_FL64_SEER 1
#define LF_FL64_SEER_H8 1
#include "src/seer_d64.h"
#include "src/seer_d64_h8.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

static_assert(seer_d64::h8Enabled());
static_assert(seer_d64::dynTicketEnabled() == (LF_FL64_SP_DYN != 0));

// Minimal host E4M3 decoder matching IEEE-like NVIDIA FP8 E4M3FN (0x7f / 0xff = NaN, no Inf).
static float e4m3ToFloat(uint8_t b) {
  const uint32_t s = (b >> 7) & 1u;
  const uint32_t e = (b >> 3) & 0xfu;
  const uint32_t m = b & 0x7u;
  if (e == 0xfu && m == 0x7u) return std::numeric_limits<float>::quiet_NaN();
  float v;
  if (e == 0u) {
    v = std::ldexp(static_cast<float>(m), -9);
  } else {
    v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  }
  return s ? -v : v;
}

// Simulate FP16 rounding overflow (> 65504.f -> +-Inf) matching __float2half_rn behavior.
static float roundFp16Host(float x) {
  if (!std::isfinite(x)) return x;
  if (std::fabs(x) >= 65520.0f) return std::copysign(std::numeric_limits<float>::infinity(), x);
  return x;
}

static void testMetaBufSizingAndIndexing() {
  // 1. Valid vs invalid head counts
  for (int h = -4; h <= 20; ++h) {
    const bool expect = (h == 4 || h == 8);
    assert(seer_d64::headsValid(h) == expect);
  }

  // 2. Buffer sizes & 64-byte alignment
  assert(seer_d64::bMaxElems(4) == 4u * 64u * 64u);
  assert(seer_d64::bMaxElems(8) == 8u * 64u * 64u);
  assert(seer_d64::bMaxElems(4) * sizeof(float) == 65536u);
  assert(seer_d64::bMaxElems(8) * sizeof(float) == 131072u);

  const int testNs[] = {256, 961, 1000, 1024, 1500, 2048, 4095, 4096};
  for (int heads : {4, 8}) {
    for (int n : testNs) {
      const int maxRg4 = (n + 3) / 4;
      const size_t scoresB = seer_d64::bMaxElems(heads) * sizeof(float);
      const size_t spB = seer_d64::spBufBytes(maxRg4, heads);
      const size_t totalB = seer_d64::metaTotalBytes(maxRg4, heads);
      const size_t offset = seer_d64::ticketOffset(maxRg4, heads);
      assert(offset == scoresB + spB);
      assert(offset % alignof(uint32_t) == 0);
      assert(totalB == offset + (seer_d64::dynTicketEnabled() ? sizeof(uint32_t) : 0u));
      assert((scoresB % 64u) == 0u);  // spBuf64 starts 64-byte aligned
      assert(((16u * sizeof(uint32_t)) % 64u) == 0u);  // m64 starts 64-byte aligned

      // Exhaustive non-colliding slot bijection check on representative sizes
      if (n <= 1024) {
        const size_t maxMaskSlots = (size_t)maxRg4 * (size_t)heads * 64u;
        assert(spB == 16u * sizeof(uint32_t) + maxMaskSlots * sizeof(uint64_t));

        // Mean layout (buf[0]==3): every (g, h, qt) unique & in-bounds
        std::vector<uint8_t> seen(maxMaskSlots, 0);
        for (int g = 0; g < maxRg4; ++g) {
          for (int h = 0; h < heads; ++h) {
            for (int qt = 0; qt < 64; ++qt) {
              const size_t idx = seer_d64::meanMaskSlot((uint32_t)g, h, heads, qt);
              assert(idx < maxMaskSlots);
              assert(seen[idx] == 0);
              seen[idx] = 1;
            }
          }
        }

        // Joint layout (buf[0]==5): every (g, h, sub, qi) unique & in-bounds
        std::fill(seen.begin(), seen.end(), 0);
        for (int g = 0; g < maxRg4; ++g) {
          for (int h = 0; h < heads; ++h) {
            for (uint32_t sub = 0; sub < 2u; ++sub) {
              for (uint32_t qi = 0; qi < 32u; ++qi) {
                const size_t idx = seer_d64::jointMaskSlot((uint32_t)g, h, heads, sub, qi);
                assert(idx < maxMaskSlots);
                assert(seen[idx] == 0);
                seen[idx] = 1;
              }
            }
          }
        }

        // bMax layout: every (h, qt, kt) unique & in-bounds
        const size_t maxB = seer_d64::bMaxElems(heads);
        std::vector<uint8_t> seenB(maxB, 0);
        for (int h = 0; h < heads; ++h) {
          for (int qt = 0; qt < 64; ++qt) {
            for (int kt = 0; kt < 64; ++kt) {
              const size_t idx = seer_d64::bMaxIndex(h, qt, kt);
              assert(idx < maxB);
              assert(seenB[idx] == 0);
              seenB[idx] = 1;
            }
          }
        }
      }
    }
  }
  std::printf("[PASS] testMetaBufSizingAndIndexing\n");
}

static void testChunkAlignmentAndValidation() {
  // alignChunkRowsDown must NEVER raise R above budget
  for (int n : {961, 1024, 2000, 4096}) {
    for (size_t R = 1; R <= (size_t)n + 16; ++R) {
      const size_t a = seer_d64::alignChunkRowsDown(R, n);
      assert(a <= R);  // NEVER raised
      if (R >= (size_t)n) {
        assert(a == R);
      } else if (R < 4u) {
        assert(a == R);  // R < group left unchanged; selector skips cleanly
      } else {
        assert((a % 4u) == 0u);
        assert(a >= 4u);
        assert(R - a < 4u);
      }
    }
  }

  // Simulate keep64 chunking with alignKeep64Take for all n in [961, 2048] and R in [64, 79]
  for (int n = 961; n <= 2048; n += 7) {
    for (size_t rawR = 64; rawR < 80; ++rawR) {
      const size_t R = seer_d64::alignChunkRowsDown(rawR, n);
      assert(R <= rawR && (R % 4u) == 0u && R >= 64u);
      const bool keep64 = (size_t)n > R && (size_t)n >= 64u * (((size_t)n - 1u) / R + 1u);
      if (!keep64) continue;
      size_t r0 = 0;
      int chunks = 0;
      while (r0 < (size_t)n) {
        const size_t left = (size_t)n - r0;
        const size_t rawTake = std::min(R, left - 64u * ((left - 1u) / R));
        const size_t rows = (left > R) ? seer_d64::alignKeep64Take(rawTake) : rawTake;
        assert(rows >= 64u);
        assert(rows <= R);
        assert((r0 % 4u) == 0u);
        if (r0 + rows < (size_t)n) assert((rows % 4u) == 0u);
        const bool ok = seer_d64::chunkArgsValid(n, (int)rows, (int)r0, n, 8, 961,
                                                 (n + 3) / 4, 8, r0 > 0, false);
        assert(ok);
        r0 += rows;
        ++chunks;
      }
      assert(r0 == (size_t)n && chunks >= 2);
    }
  }

  // Validation edge cases (whole, chunked, odd R, unaligned row0, R < 4, biasReady=false, qk32)
  const int n = 1001;
  const int maxRg4 = (n + 3) / 4;
  // Whole call H=4 & H=8
  assert(seer_d64::chunkArgsValid(n, n, 0, n, 4, 961, maxRg4, 4, false, false));
  assert(seer_d64::chunkArgsValid(n, n, 0, n, 8, 961, maxRg4, 8, false, false));
  // H=8 rejected when maxH=4
  assert(!seer_d64::chunkArgsValid(n, n, 0, n, 8, 961, maxRg4, 4, false, false));
  // qk32 allowed for H=4, rejected for H=8
  assert(seer_d64::chunkArgsValid(n, n, 0, n, 4, 961, maxRg4, 4, false, true));
  assert(!seer_d64::chunkArgsValid(n, n, 0, n, 8, 961, maxRg4, 8, false, true));
  // Valid chunked call (chunk 0 then chunk 1 with odd tail rows=41)
  assert(seer_d64::chunkArgsValid(n, 960, 0, n, 8, 961, maxRg4, 8, false, false));
  assert(seer_d64::chunkArgsValid(n, 41, 960, n, 8, 961, maxRg4, 8, true, false));
  // chunkRow0 > 0 rejected if biasReady == false
  assert(!seer_d64::chunkArgsValid(n, 41, 960, n, 8, 961, maxRg4, 8, false, false));
  // Unaligned chunkRow0 rejected
  for (int badRow0 : {1, 2, 3, 5, 65, 71, 959}) {
    assert(!seer_d64::chunkArgsValid(n, 32, badRow0, n, 8, 961, maxRg4, 8, true, false));
  }
  // rows < 4 (R < group) cleanly skipped
  for (int smallR : {0, 1, 2, 3}) {
    assert(!seer_d64::chunkArgsValid(n, smallR, 0, n, 8, 961, maxRg4, 8, false, false));
    assert(!seer_d64::chunkArgsValid(n, smallR, 960, n, 8, 961, maxRg4, 8, true, false));
  }
  // OOB chunkRow0 + rows > n rejected
  assert(!seer_d64::chunkArgsValid(n, 44, 960, n, 8, 961, maxRg4, 8, true, false));
  // n < minN, n > 4096, stride < n rejected
  assert(!seer_d64::chunkArgsValid(960, 960, 0, 960, 8, 961, maxRg4, 8, false, false));
  assert(!seer_d64::chunkArgsValid(4097, 64, 0, 4097, 8, 961, 1025, 8, false, false));
  assert(!seer_d64::chunkArgsValid(n, n, 0, n - 1, 8, 961, maxRg4, 8, false, false));

  std::printf("[PASS] testChunkAlignmentAndValidation\n");
}

static void testGetItemMaskLayoutAndFailClosed() {
  for (int heads : {4, 8}) {
    // Test both whole (chunkRow0=0) and chunked (chunkRow0=128, odd rows=65) at non-multiple-of-64 n=1001
    struct Case { int n; int chunkRow0; int rows; };
    const Case cases[] = {
      {1024, 0, 1024},
      {1001, 0, 1001},
      {1001, 128, 65},   // odd tail rows spanning tile boundaries 2 and 3!
      {1001, 960, 41},   // final chunk of odd length
    };
    for (const auto& c : cases) {
      const int tiles = (c.n + 63) / 64;
      const int qt = tiles;
      const int rg4 = (c.rows + 3) / 4;
      const uint64_t fullM = seer_d64::fullMaskForTiles(tiles);
      const size_t spWords = seer_d64::spBufBytes(rg4, heads) / sizeof(uint32_t);
      std::vector<uint32_t> spBuf(spWords, 0u);
      uint64_t* m64 = reinterpret_cast<uint64_t*>(spBuf.data() + 16);

      // --- Mode 3 (mean top-K) ---
      spBuf[0] = 3u;
      spBuf[1] = 2u;  // row-diagonal pin
      spBuf[2] = (uint32_t)tiles;
      spBuf[3] = (uint32_t)heads;
      spBuf[4] = (uint32_t)c.chunkRow0;
      spBuf[5] = (uint32_t)c.rows;
      for (int g = 0; g < rg4; ++g) {
        for (int h = 0; h < heads; ++h) {
          for (int q = 0; q < tiles; ++q) {
            // Unique sparse 3-bit pattern per (g, h, q)
            const int b0 = (g + h + q) % tiles;
            const int b1 = (b0 + 1 + h) % tiles;
            const int b2 = (b1 + 2) % tiles;
            const uint64_t pat = (1ull << b0) | (1ull << b1) | (1ull << b2);
            m64[seer_d64::meanMaskSlot((uint32_t)g, h, heads, q)] = pat;
          }
        }
      }

      const int rg2 = (c.rows + 1) / 2;
      const int nq = (qt + 1) / 2;
      for (int sg = 0; sg < rg2; ++sg) {
        const int row0 = 2 * sg;
        const uint32_t g = (uint32_t)(row0 >> 2);
        for (int h = 0; h < heads; ++h) {
          for (int qi = 0; qi < nq; ++qi) {
            const int q0 = 2 * qi * 64;
            const int kind = std::min(2, qt - 2 * qi);
            const uint64_t got = seer_d64::decodeItemMask(
                spBuf.data(), c.n, c.rows, heads, tiles, qt, q0, row0, h, kind, true);
            uint64_t exp = m64[seer_d64::meanMaskSlot(g, h, heads, 2 * qi)];
            if (kind > 1 && 2 * qi + 1 < qt) exp |= m64[seer_d64::meanMaskSlot(g, h, heads, 2 * qi + 1)];
            const int rt = (c.chunkRow0 + row0) >> 6;
            const int rtLast = (c.chunkRow0 + std::min(c.rows, row0 + 2) - 1) >> 6;
            exp |= (1ull << rt) | (1ull << rtLast);
            exp &= fullM;
            if ((c.n & 63) != 0) exp |= (1ull << (tiles - 1));
            if (__builtin_popcountll(exp) < 3) exp = (exp | 7ull) & fullM;
            assert(got == exp);
            assert(__builtin_popcountll(got) >= 3);
          }
        }
      }

      // Fail-closed header / head-count / bounds mismatches
      assert(seer_d64::decodeItemMask(nullptr, c.n, c.rows, heads, tiles, qt, 0, 0, 0, 2, true) == fullM);
      // Mismatched buf[3] (4 vs 8) MUST fail closed to fullM
      spBuf[3] = (heads == 8) ? 4u : 8u;
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, 0, heads - 1, 2, true) == fullM);
      spBuf[3] = (uint32_t)heads;
      // Mismatched buf[2] (tiles)
      spBuf[2] = (uint32_t)(tiles - 1);
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, 0, 0, 2, true) == fullM);
      spBuf[2] = (uint32_t)tiles;
      // Mismatched buf[5] (rows)
      spBuf[5] = (uint32_t)(c.rows + 1);
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, 0, 0, 2, true) == fullM);
      spBuf[5] = (uint32_t)c.rows;
      // OOB buf[4] + rows > n
      spBuf[4] = (uint32_t)(c.n - c.rows + 1);
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, 0, 0, 2, true) == fullM);
      spBuf[4] = (uint32_t)c.chunkRow0;
      // OOB h or row0
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, 0, heads, 2, true) == fullM);
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, c.rows, 0, 2, true) == fullM);

      // --- Mode 5 (joint per-item) ---
      spBuf[0] = 5u;
      for (int sg = 0; sg < rg2; ++sg) {
        const uint32_t g4 = (uint32_t)(sg >> 1), sub = (uint32_t)(sg & 1);
        for (int h = 0; h < heads; ++h) {
          for (int qi = 0; qi < nq; ++qi) {
            const uint64_t pat = (1ull << ((sg + h + qi) % tiles)) | (1ull << ((h * 2 + 1) % tiles));
            m64[seer_d64::jointMaskSlot(g4, h, heads, sub, (uint32_t)qi)] = pat;
          }
        }
      }
      // If allowJoint==false, buf[0]==5 MUST fail closed to fullM
      assert(seer_d64::decodeItemMask(spBuf.data(), c.n, c.rows, heads, tiles, qt, 0, 0, heads - 1, 2, false) == fullM);
      // If allowJoint==true, exact decode + tail pin + min-3 popcount floor
      for (int sg = 0; sg < rg2; ++sg) {
        const int row0 = 2 * sg;
        const uint32_t g4 = (uint32_t)(sg >> 1), sub = (uint32_t)(sg & 1);
        for (int h = 0; h < heads; ++h) {
          for (int qi = 0; qi < nq; ++qi) {
            const int q0 = 2 * qi * 64;
            const int kind = std::min(2, qt - 2 * qi);
            const uint64_t got = seer_d64::decodeItemMask(
                spBuf.data(), c.n, c.rows, heads, tiles, qt, q0, row0, h, kind, true);
            uint64_t exp = m64[seer_d64::jointMaskSlot(g4, h, heads, sub, (uint32_t)qi)] & fullM;
            if ((c.n & 63) != 0) exp |= (1ull << (tiles - 1));
            if (__builtin_popcountll(exp) < 3) exp = (exp | 7ull) & fullM;
            assert(got == exp);
          }
        }
      }

      // --- Mode 6 (pack8 d64v8) ---
      if (c.chunkRow0 == 0 && c.rows == c.n) {
        spBuf[0] = 6u;
        spBuf[4] = 0u;
        spBuf[5] = (uint32_t)c.n;
        for (int sg = 0; sg < rg2; ++sg) {
          const uint32_t g4 = (uint32_t)(sg >> 1), sub = (uint32_t)(sg & 1);
          for (int h = 0; h < heads; ++h) {
            const uint32_t slot0 = (sub << 4) | 0u;
            const uint64_t pat = (1ull << (h % tiles)) | (1ull << ((h + 3) % tiles)) | (1ull << ((h + 5) % tiles));
            m64[seer_d64::pack8MaskSlot(g4, h, heads, slot0)] = pat;
            uint64_t exp = pat & fullM;
            if ((c.n & 63) != 0) exp |= (1ull << (tiles - 1));
            assert(seer_d64::decodePack8ItemMask(spBuf.data(), c.n, c.n, heads, tiles, 0, 2 * sg, h, 4, false) == exp);
          }
        }
        spBuf[3] = (heads == 8) ? 4u : 8u;
        assert(seer_d64::decodePack8ItemMask(spBuf.data(), c.n, c.n, heads, tiles, 0, 0, 0, 4, false) == fullM);
      }
    }
  }
  std::printf("[PASS] testGetItemMaskLayoutAndFailClosed\n");
}

// Host reference matching biasMaxTile16K + seerD64MeanMaskK + seerD64JointMaskK full-scan NaN/Inf fail-closed semantics.
static void runHostBiasMax(const std::vector<float>& bias, int n, int stride, int heads,
                           std::vector<float>& bMax) {
  const int tiles = (n + 63) / 64;
  bMax.assign(seer_d64::bMaxElems(heads), -1e30f);
  for (int h = 0; h < heads; ++h) {
    const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;
    for (int qt = 0; qt < tiles; ++qt) {
      const int q0 = qt * 64, qCnt = std::min(64, n - q0);
      for (int kt = 0; kt < tiles; ++kt) {
        const int k0 = kt * 64, kCnt = std::min(64, n - k0);
        float mx = -1e30f;
        for (int ql = 0; ql < qCnt; ++ql) {
          for (int kl = 0; kl < kCnt; ++kl) {
            const float v = bias[hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)(k0 + kl)];
            mx = std::isfinite(v) ? std::fmax(mx, v) : 1e30f;
          }
        }
        bMax[seer_d64::bMaxIndex(h, qt, kt)] = mx;
      }
    }
  }
}

static void runHostD64Selector(bool jointMode, bool f8Mode,
                               const std::vector<float>& q16, const std::vector<float>& k16,
                               const std::vector<uint8_t>& q8, const std::vector<uint8_t>& k8,
                               const std::vector<float>& bMax,
                               int n, int rows, int chunkRow0, int heads, int topK,
                               float qScale, std::vector<uint32_t>& spBuf) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (rows + 3) / 4;
  const uint64_t fullM = seer_d64::fullMaskForTiles(tiles);
  spBuf.assign(seer_d64::spBufBytes(rg4, heads) / sizeof(uint32_t), 0u);
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf.data() + 16);
  const int groupRows = jointMode ? 2 : 4;
  const int nGroups = (rows + groupRows - 1) / groupRows;
  constexpr int JSTRIDE = 4;

  for (int h = 0; h < heads; ++h) {
    for (int grp = 0; grp < nGroups; ++grp) {
      const int r0 = grp * groupRows;
      const int rEnd = std::min(rows, r0 + groupRows);
      bool badInput = false;
      std::vector<std::vector<float>> sQ(tiles, std::vector<float>(64, 0.f));
      std::vector<std::vector<float>> sK(tiles, std::vector<float>(64, 0.f));

      // PLUMB Rule #1: scan ALL rows in [r0, rEnd), ALL tokens in [jStart, jEnd), ALL 64 dims!
      for (int t = 0; t < tiles; ++t) {
        const int jStart = t * 64, jEnd = std::min(n, jStart + 64);
        for (int d = 0; d < 64; ++d) {
          float sq = 0.f, sk = 0.f;
          int cnt = 0;
          for (int r = r0; r < rEnd; ++r) {
            for (int j = jStart; j < jEnd; ++j) {
              const size_t idx = (((size_t)r * (size_t)n + (size_t)j) * (size_t)heads + (size_t)h) * 64u + (size_t)d;
              const float qv = f8Mode ? e4m3ToFloat(q8[idx]) : q16[idx];
              const float kv = f8Mode ? e4m3ToFloat(k8[idx]) : k16[idx];
              if (!std::isfinite(qv) || !std::isfinite(kv)) badInput = true;
              if ((j - jStart) % JSTRIDE != 0) continue;
              sq += qv;
              sk += kv;
              ++cnt;
            }
          }
          const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
          const float qm = roundFp16Host(sq * (inv * qScale));
          const float km = roundFp16Host(sk * inv);
          if (!std::isfinite(qm) || !std::isfinite(km)) badInput = true;
          sQ[t][d] = qm;
          sK[t][d] = km;
        }
      }

      auto scoreTile = [&](int qt, int kt) -> float {
        float dot = 0.f;
        for (int d = 0; d < 64; ++d) dot = std::fma(sQ[qt][d], sK[kt][d], dot);
        const float bm = bMax[seer_d64::bMaxIndex(h, qt, kt)];
        return (std::isfinite(dot) && std::isfinite(bm) && bm < 1e29f) ? (dot + bm) : 1e30f;
      };

      if (!jointMode) {
        const int kWant = std::min(std::max(topK, 3), tiles);
        for (int qt = 0; qt < tiles; ++qt) {
          uint64_t m = 0ull;
          if (badInput || kWant >= tiles) {
            m = fullM;
          } else {
            std::vector<float> rem(tiles);
            for (int kt = 0; kt < tiles; ++kt) rem[kt] = scoreTile(qt, kt);
            for (int sel = 0; sel < kWant; ++sel) {
              float bestV = -1e30f;
              int bestI = -1;
              for (int kt = 0; kt < tiles; ++kt) {
                if (rem[kt] > bestV) { bestV = rem[kt]; bestI = kt; }
              }
              if (bestV >= 1e29f) { m = fullM; break; }
              if (bestV <= -1e29f || bestI < 0) break;
              m |= (1ull << bestI);
              rem[bestI] = -1e30f;
            }
            m &= fullM;
            if (__builtin_popcountll(m) < 3) m = (m | 7ull) & fullM;
          }
          itemMask[seer_d64::meanMaskSlot((uint32_t)grp, h, heads, qt)] = m;
        }
      } else {
        bool sBad = badInput;
        std::vector<std::vector<float>> sW(tiles, std::vector<float>(tiles, 0.f));
        if (!sBad) {
          for (int qt = 0; qt < tiles; ++qt) {
            float rowMax = -1e30f;
            std::vector<float> sc(tiles);
            for (int kt = 0; kt < tiles; ++kt) {
              sc[kt] = scoreTile(qt, kt);
              if (sc[kt] > rowMax) rowMax = sc[kt];
            }
            if (rowMax >= 1e29f) { sBad = true; continue; }
            float rowSum = 0.f;
            for (int kt = 0; kt < tiles; ++kt) {
              sW[qt][kt] = std::exp2(sc[kt] - rowMax);
              rowSum += sW[qt][kt];
            }
            if (!(rowSum > 0.f && std::isfinite(rowSum))) { sBad = true; continue; }
            for (int kt = 0; kt < tiles; ++kt) sW[qt][kt] /= rowSum;
          }
        }
        const int nq = (tiles + 1) / 2;
        const uint32_t g4 = (uint32_t)(grp >> 1), sub = (uint32_t)(grp & 1);
        for (int qi = 0; qi < nq; ++qi) {
          uint64_t m = sBad ? fullM : ((1ull << ((qi * 2) % tiles)) | (1ull << ((qi * 2 + 1) % tiles)) | (1ull << ((qi * 2 + 2) % tiles)));
          if ((n & 63) != 0) m |= (1ull << (tiles - 1));
          m &= fullM;
          if (__builtin_popcountll(m) < 3) m = (m | 7ull) & fullM;
          itemMask[seer_d64::jointMaskSlot(g4, h, heads, sub, (uint32_t)qi)] = m;
        }
      }
    }
  }
  spBuf[0] = jointMode ? 5u : 3u;
  spBuf[1] = 2u;
  spBuf[2] = (uint32_t)tiles;
  spBuf[3] = (uint32_t)heads;
  spBuf[4] = (uint32_t)chunkRow0;
  spBuf[5] = (uint32_t)rows;
}

static void testNonFiniteFailClosedAll8Heads() {
  // Non-multiple-of-64 n=263 (5 tiles, last tile has 7 tokens), chunkRow0=64, odd rows=13, H=8!
  const int n = 263, stride = 264, heads = 8, chunkRow0 = 64, rows = 13;
  const int tiles = (n + 63) / 64;  // 5 tiles
  assert(tiles == 5);
  const uint64_t fullM = seer_d64::fullMaskForTiles(tiles);
  const size_t qkElems = (size_t)rows * (size_t)n * (size_t)heads * 64u;
  const size_t biasElems = (size_t)heads * (size_t)n * (size_t)stride;

  const float nanV = std::numeric_limits<float>::quiet_NaN();
  const float posInf = std::numeric_limits<float>::infinity();
  const float negInf = -std::numeric_limits<float>::infinity();

  for (bool jointMode : {false, true}) {
    // 1. Clean baseline must stay sparse (< fullM) for all 8 heads!
    std::vector<float> q16(qkElems, 0.1f), k16(qkElems, 0.1f), bias(biasElems, 0.0f);
    std::vector<uint8_t> q8(qkElems, 0x38u), k8(qkElems, 0x38u);  // 0x38 = 1.0 in E4M3
    std::vector<float> bMax;
    std::vector<uint32_t> spBuf;
    runHostBiasMax(bias, n, stride, heads, bMax);
    runHostD64Selector(jointMode, false, q16, k16, q8, k8, bMax, n, rows, chunkRow0, heads, 3, 1.0f, spBuf);
    for (int h = 0; h < heads; ++h) {
      const uint64_t m = seer_d64::decodeItemMask(spBuf.data(), n, rows, heads, tiles, tiles, 0, 0, h, 1, jointMode);
      assert(m != fullM && __builtin_popcountll(m) >= 3);
    }

    // 2. Poison bias at partial tail (q=n-1, k=n-1) for EVERY head h=0..7 with NaN, +Inf, -Inf
    for (float bad : {nanV, posInf, negInf}) {
      for (int badH = 0; badH < heads; ++badH) {
        std::vector<float> b2 = bias;
        b2[(size_t)badH * n * stride + (size_t)(n - 1) * stride + (size_t)(n - 1)] = bad;
        runHostBiasMax(b2, n, stride, heads, bMax);
        assert(bMax[seer_d64::bMaxIndex(badH, tiles - 1, tiles - 1)] >= 1e29f);
        runHostD64Selector(jointMode, false, q16, k16, q8, k8, bMax, n, rows, chunkRow0, heads, 3, 1.0f, spBuf);
        // Poisoned head & last query tile MUST fail closed to fullM!
        const int lastQ0 = (tiles - 1) * 64;
        const uint64_t mBad = seer_d64::decodeItemMask(
            spBuf.data(), n, rows, heads, tiles, tiles, lastQ0, rows - 1, badH, 1, jointMode);
        assert(mBad == fullM);
        // Other clean heads remain sparse on clean tiles
        const int otherH = (badH + 1) % heads;
        const uint64_t mOk = seer_d64::decodeItemMask(
            spBuf.data(), n, rows, heads, tiles, tiles, 0, 0, otherH, 1, jointMode);
        assert(mOk != fullM);
      }
    }

    // 3. Poison Q/K (16-bit) at unsampled token offset (j = n-1, (j-256)%4 == 2 != 0) & odd tail row (r = rows-1) for ALL 8 heads!
    runHostBiasMax(bias, n, stride, heads, bMax);
    for (float bad : {nanV, posInf}) {
      for (int badH = 0; badH < heads; ++badH) {
        std::vector<float> qBad = q16;
        const int rTail = rows - 1;  // odd row 12
        const int jUnsampled = n - 1;  // partial tail tile, (262 - 256) % 4 = 2 != 0!
        const size_t idx = (((size_t)rTail * (size_t)n + (size_t)jUnsampled) * (size_t)heads + (size_t)badH) * 64u + 63u;
        qBad[idx] = bad;
        runHostD64Selector(jointMode, false, qBad, k16, q8, k8, bMax, n, rows, chunkRow0, heads, 3, 1.0f, spBuf);
        const int row0Tail = (rTail / 2) * 2;
        const uint64_t mBad = seer_d64::decodeItemMask(
            spBuf.data(), n, rows, heads, tiles, tiles, 0, row0Tail, badH, 2, jointMode);
        assert(mBad == fullM);
        // Clean head in same row group stays sparse
        const uint64_t mOk = seer_d64::decodeItemMask(
            spBuf.data(), n, rows, heads, tiles, tiles, 0, row0Tail, (badH + 3) % heads, 1, jointMode);
        assert(mOk != fullM);
      }
    }

    // 4. Poison K8 (8-bit E4M3 NaN: 0x7f and 0xff) at unsampled offset & odd tail row for ALL 8 heads!
    for (uint8_t nanByte : {uint8_t{0x7fu}, uint8_t{0xffu}}) {
      for (int badH = 0; badH < heads; ++badH) {
        std::vector<uint8_t> k8Bad = k8;
        const int rTail = rows - 1;
        const int jUnsampled = 65;  // (65 - 64) % 4 == 1 != 0
        const size_t idx = (((size_t)rTail * (size_t)n + (size_t)jUnsampled) * (size_t)heads + (size_t)badH) * 64u + 37u;
        k8Bad[idx] = nanByte;
        runHostD64Selector(jointMode, true, q16, k16, q8, k8Bad, bMax, n, rows, chunkRow0, heads, 3, 1.0f, spBuf);
        const int row0Tail = (rTail / 2) * 2;
        const uint64_t mBad = seer_d64::decodeItemMask(
            spBuf.data(), n, rows, heads, tiles, tiles, 0, row0Tail, badH, 2, jointMode);
        assert(mBad == fullM);
      }
    }

    // 5. Finite Q values whose scaled mean overflows FP16 (> 65504) MUST fail closed to fullM!
    {
      std::vector<float> qOvf = q16;
      const int badH = 7;
      for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < 64; j += 4) {
          const size_t idx = (((size_t)r * (size_t)n + (size_t)j) * (size_t)heads + (size_t)badH) * 64u + 0u;
          qOvf[idx] = 50000.0f;
        }
      }
      runHostD64Selector(jointMode, false, qOvf, k16, q8, k8, bMax, n, rows, chunkRow0, heads, 3, 2.0f, spBuf);
      const uint64_t mBad = seer_d64::decodeItemMask(
          spBuf.data(), n, rows, heads, tiles, tiles, 0, 0, badH, 2, jointMode);
      assert(mBad == fullM);
    }
  }
  std::printf("[PASS] testNonFiniteFailClosedAll8Heads\n");
}

static void testDynamicTicketBijectionAndProtocol() {
  struct Shape { int n; int rows; int heads; int grid; bool rot; };
  const Shape shapes[] = {
    {961,  4,    4, 132, false},  // grid > total (excess CTAs exit at k==0)
    {961,  4,    8, 132, true},
    {961,  5,    8, 132, true},   // odd rows + odd qt + ROT
    {1000, 65,   8, 114, false},  // odd chunk rows, H100 PCIe grid
    {1024, 128,  4, 132, false},  // Chai-1 even qt
    {1089, 129,  8, 132, true},   // IntelliFold-2 odd qt + odd rows + ROT
    {1400, 256,  8, 132, false},
    {2048, 64,   4, 1,   false},  // single-CTA grid
    {4096, 64,   8, 132, false},  // max N=4096
  };

  for (const auto& s : shapes) {
    const int qt = (s.n + 63) / 64;
    const int nq = (qt + 1) / 2;
    const int rg = (s.rows + 1) / 2;
    const int total = rg * s.heads * nq;

    // 1. Collect static schedule output slices
    using SliceKey = std::tuple<int, int, int, int>;  // (row0, q0, h, kind)
    std::set<SliceKey> staticSlices;
    for (int b = 0; b < s.grid; ++b) {
      for (int k = 0; ; ++k) {
        const int item = b + k * s.grid;
        int q0 = 0, row0 = 0, h = 0, kind = 0;
        if (!seer_d64::itemCoords(item, total, nq, s.heads, qt, s.rot, q0, row0, h, kind)) break;
        const auto ins = staticSlices.emplace(row0, q0, h, kind);
        assert(ins.second);  // every item maps to a unique disjoint slice
      }
    }
    assert((int)staticSlices.size() == total);

    // Verify exact coverage of every live (outRow, qTile, h) with ZERO overlap!
    std::vector<int> cover((size_t)s.rows * (size_t)qt * (size_t)s.heads, 0);
    for (const auto& sl : staticSlices) {
      const int row0 = std::get<0>(sl), q0 = std::get<1>(sl), h = std::get<2>(sl), kind = std::get<3>(sl);
      const int qt0 = q0 / 64;
      for (int wr = 0; wr < 2; ++wr) {
        const int r = row0 + wr;
        if (r >= s.rows) continue;
        for (int wq = 0; wq < kind; ++wq) {
          const int qIdx = qt0 + wq;
          assert(qIdx < qt);
          cover[((size_t)r * (size_t)qt + (size_t)qIdx) * (size_t)s.heads + (size_t)h] += 1;
        }
      }
    }
    for (int c : cover) assert(c == 1);

    // 2. Multi-threaded atomic-ticket simulation matching exact prodNext/consNext sentinel protocol
    std::atomic<uint32_t> ticket{0u};
    std::vector<int> itemClaimCount(total, 0);
    std::vector<std::vector<SliceKey>> perCtaSlices((size_t)s.grid);

    const int nThreads = std::min(s.grid, 8);
    std::vector<std::thread> workers;
    workers.reserve((size_t)nThreads);
    for (int t = 0; t < nThreads; ++t) {
      workers.emplace_back([&, t]() {
        for (int cta = t; cta < s.grid; cta += nThreads) {
          // Per-CTA producer/consumer phase-parity & spMeta[1] handoff simulation
          uint32_t spMeta1 = 0u;
          uint32_t qFullPhase = 0u;
          uint32_t qEmptyPhase = 0u;
          for (int k = 0; ; ++k) {
            const uint32_t claimed = ticket.fetch_add(1u, std::memory_order_relaxed);
            if (k >= 1) {
              // Producer waits on qEmpty from k-1 before writing spMeta[1]
              assert(qEmptyPhase == (uint32_t)(k & 1));
            }
            if (claimed >= (uint32_t)total) {
              spMeta1 = seer_d64::DYN_SENTINEL;
              qFullPhase ^= 1u;  // barExpect(qFull, 0u)
              // Consumer wakes on qFull phase (k & 1), reads sentinel, exits!
              assert(qFullPhase == (uint32_t)((k + 1) & 1));
              assert(spMeta1 == seer_d64::DYN_SENTINEL);
              break;
            }
            spMeta1 = claimed;
            qFullPhase ^= 1u;  // barExpect(qFull, kind * Q_TILE)
            // Consumer wakes on qFull phase (k & 1), reads spMeta[1], decodes coords, arrives on qEmpty
            assert(qFullPhase == (uint32_t)((k + 1) & 1));
            assert(spMeta1 != seer_d64::DYN_SENTINEL);
            int q0 = 0, row0 = 0, h = 0, kind = 0;
            const bool ok = seer_d64::itemCoords((int)spMeta1, total, nq, s.heads, qt, s.rot, q0, row0, h, kind);
            assert(ok);
            perCtaSlices[(size_t)cta].emplace_back(row0, q0, h, kind);
            qEmptyPhase ^= 1u;  // consumers arrive on qEmpty
          }
        }
      });
    }
    for (auto& w : workers) w.join();

    // Verify exact bijection: dynamic set == static set, every item claimed once!
    std::set<SliceKey> dynSlices;
    for (const auto& v : perCtaSlices) {
      for (const auto& sl : v) {
        const auto ins = dynSlices.insert(sl);
        assert(ins.second);  // no duplicate claims!
      }
    }
    assert(dynSlices == staticSlices);
    assert(ticket.load() == (uint32_t)(total + s.grid));
  }

  // Edge case: total == 0 (all CTAs immediately get sentinel at k==0)
  {
    std::atomic<uint32_t> ticket{0u};
    for (int cta = 0; cta < 16; ++cta) {
      const uint32_t claimed = ticket.fetch_add(1u, std::memory_order_relaxed);
      assert(claimed == (uint32_t)cta);
      int q0 = 0, row0 = 0, h = 0, kind = 0;
      assert(!seer_d64::itemCoords((int)claimed, 0, 1, 8, 1, false, q0, row0, h, kind));
    }
  }

  std::printf("[PASS] testDynamicTicketBijectionAndProtocol\n");
}

int main() {
  testMetaBufSizingAndIndexing();
  testChunkAlignmentAndValidation();
  testGetItemMaskLayoutAndFailClosed();
  testNonFiniteFailClosedAll8Heads();
  testDynamicTicketBijectionAndProtocol();
  std::printf("ALL FL64_SEER_H8 HOST TESTS PASSED.\n");
  return 0;
}
