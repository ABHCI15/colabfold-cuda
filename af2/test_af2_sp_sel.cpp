// Offline CPU-only unit test for af2/src/af2_sp_sel.h & af2/src/af2_sp_sel_tu.cu contracts.
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_SP=1 af2/test_af2_sp_sel.cpp -o /tmp/test_af2_sp_sel && /tmp/test_af2_sp_sel
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DLF_AF2_SP=1 af2/test_af2_sp_sel.cpp -o /tmp/test_af2_sp_sel && /tmp/test_af2_sp_sel
#include "src/af2_sp_sel.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Exact IEEE-754 binary16 -> float32 conversion for exhaustive classifier verification.
float fp16ToFloat(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp  = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t f = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      f = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      f = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

uint16_t floatToFp16Simple(float v) {
  if (std::isnan(v)) { return 0x7e00u; }
  if (std::isinf(v)) { return (v < 0.f) ? 0xfc00u : 0x7c00u; }
  if (v == 0.f) { return std::signbit(v) ? 0x8000u : 0x0000u; }
  uint32_t f = 0u;
  std::memcpy(&f, &v, sizeof(f));
  const uint16_t sign = (uint16_t)((f >> 16) & 0x8000u);
  int exp = (int)((f >> 23) & 0xffu) - 127 + 15;
  const uint32_t mant = f & 0x007fffffu;
  if (exp <= 0) { return sign; }
  if (exp >= 31) { return (uint16_t)(sign | 0x7bffu); }
  return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)(mant >> 13));
}

// Host reference matching af2BiasSmpK<BIAS_T, LONG64> tile-by-tile scan & WGMMA packing.
struct BiasSmpRefResult {
  std::vector<uint32_t> biasWgU32;
  std::vector<uint32_t> negInfMask;
  std::vector<uint32_t> badHead;
};

BiasSmpRefResult runBiasSmpRef(
    const std::vector<uint16_t>& bias, int stride, int H, int N, bool biasT) {
  const int tiles = (N + 63) / 64;
  const bool long64 = (tiles > 32);
  const int nQc = long64 ? 2 : 1;
  const size_t blkTotal = (size_t)nQc * (size_t)H * (size_t)tiles;

  BiasSmpRefResult res;
  res.biasWgU32.assign(blkTotal * 4u * 128u * 4u, 0u);
  res.negInfMask.assign(blkTotal * 128u, 0u);
  res.badHead.assign((size_t)H, 0u);

  for (int h = 0; h < H; ++h) {
    for (int qt = 0; qt < tiles; ++qt) {
      const int q0 = qt * 64;
      const int qCnt = std::min(64, N - q0);
      const int qlS0 = (8 < qCnt) ? 8 : (qCnt - 1);
      const int qlS1 = (40 < qCnt) ? 40 : (qCnt - 1);
      for (int kt = 0; kt < tiles; ++kt) {
        const int k0 = kt * 64;
        const int kCnt = std::min(64, N - k0);
        uint32_t ctaBad = 0u;
        uint16_t smp[2][64] = {};

        auto packRow = [&](int sub) {
          const int m = qt * 2 + sub;
          const int qc = long64 ? (m >> 6) : 0;
          const int rm = m & 63;
          const size_t blkB = ((size_t)qc * (size_t)H + (size_t)h) * (size_t)tiles + (size_t)kt;
          for (int lane = 0; lane < 32; ++lane) {
            const int n8 = lane >> 2;
            const int tid4 = lane & 3;
            const int c = n8 >> 1;
            const int halfC = n8 & 1;
            const int kLoc0 = lane * 2;
            const int kLoc1 = kLoc0 + 1;
            uint16_t out0 = 0u, out1 = 0u;
            uint32_t m0 = 1u, m1 = 1u;
            if (kLoc0 < kCnt) {
              const uint16_t u0 = smp[sub][kLoc0];
              if (af2sp::isFp16NegInf(u0)) { out0 = 0u; m0 = 1u; }
              else if (af2sp::isFp16NanOrPosInf(u0)) { out0 = 0u; m0 = 0u; ctaBad = 1u; }
              else { out0 = u0; m0 = 0u; }
            }
            if (kLoc1 < kCnt) {
              const uint16_t u1 = smp[sub][kLoc1];
              if (af2sp::isFp16NegInf(u1)) { out1 = 0u; m1 = 1u; }
              else if (af2sp::isFp16NanOrPosInf(u1)) { out1 = 0u; m1 = 0u; ctaBad = 1u; }
              else { out1 = u1; m1 = 0u; }
            }
            const uint32_t u32 = (uint32_t)out0 | ((uint32_t)out1 << 16);
            const int wDst  = rm >> 4;
            const int isHi8 = (rm >> 3) & 1;
            const int gDst  = rm & 7;
            const int tidW  = wDst * 32 + gDst * 4 + tid4;
            const int xyzw  = halfC * 2 + isHi8;
            res.biasWgU32[((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw] = u32;
            const int regIdx = 4 * c + xyzw;
            const uint32_t bits = (m0 << (2 * regIdx)) | (m1 << (2 * regIdx + 1));
            res.negInfMask[blkB * 128u + (size_t)tidW] |= bits;
          }
        };

        if (!biasT) {
          for (int ql = 0; ql < qCnt; ++ql) {
            const int qi = q0 + ql;
            for (int kl = 0; kl < kCnt; ++kl) {
              const uint16_t u = bias[((size_t)h * (size_t)N + (size_t)qi) * (size_t)stride + (size_t)(k0 + kl)];
              if (af2sp::isFp16NanOrPosInf(u)) { ctaBad = 1u; }
              if (ql == qlS0) { smp[0][kl] = u; }
              if (ql == qlS1) { smp[1][kl] = u; }
            }
          }
        } else {
          for (int kl = 0; kl < kCnt; ++kl) {
            const int kj = k0 + kl;
            for (int ql = 0; ql < qCnt; ++ql) {
              const uint16_t u = bias[((size_t)h * (size_t)N + (size_t)kj) * (size_t)stride + (size_t)(q0 + ql)];
              if (af2sp::isFp16NanOrPosInf(u)) { ctaBad = 1u; }
              if (ql == qlS0) { smp[0][kl] = u; }
              if (ql == qlS1) { smp[1][kl] = u; }
            }
          }
        }
        packRow(0);
        packRow(1);
        if (ctaBad != 0u) { res.badHead[(size_t)h] = 1u; }
      }
    }
  }
  return res;
}

// Host reference matching af2SpSoftWgmmaK 8-row CTA pooling + greedy mass selection for whole vs chunked check.
std::vector<uint64_t> runSelectorSliceRef(
    const std::vector<float>& rowWeights, // [L][tiles][tiles]: per-row softmax mass per (qt, kt)
    int L, int b0, int bc, int poolPct, float massFloor, int thrPct, int minKeep) {
  const int tiles = (L + 63) / 64;
  const int rg4 = (bc + 3) / 4;
  const int g8Cnt = (bc + 7) / 8;
  const bool forceLast = ((L & 63) != 0);
  const uint64_t fullM64 = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const float thr = 0.01f * (float)thrPct;
  std::vector<uint64_t> masks((size_t)rg4 * 64u, 0ull);

  const int nPair = (4 - (tiles % 4)) % 4;
  const int nTrip = (tiles - 3 * nPair) / 4;
  const int nItems = nTrip + nPair;
  assert(nTrip >= 0 && 4 * nTrip + 3 * nPair == tiles);

  for (int g8 = 0; g8 < g8Cnt; ++g8) {
    const int nLiveHf = (8 * g8 + 4 < bc) ? 2 : 1;
    std::vector<float> sW((size_t)2 * (size_t)tiles * (size_t)tiles, 0.f);
    for (int hf = 0; hf < nLiveHf; ++hf) {
      const int rg = 2 * g8 + hf;
      const int nrLive = (rg * 4 + 2 < bc) ? 2 : 1;
      for (int si = 0; si < nrLive; ++si) {
        const int row = b0 + rg * 4 + si * 2;
        const float scale = 1.f / (float)nrLive;
        for (int qt = 0; qt < tiles; ++qt) {
          for (int kt = 0; kt < tiles; ++kt) {
            const float w = rowWeights[((size_t)row * (size_t)tiles + (size_t)qt) * (size_t)tiles + (size_t)kt];
            sW[((size_t)hf * (size_t)tiles + (size_t)qt) * (size_t)tiles + (size_t)kt] += scale * w;
          }
        }
      }
    }
    if (nLiveHf == 2 && poolPct > 0) {
      const float a = 0.01f * (float)poolPct;
      for (int qt = 0; qt < tiles; ++qt) {
        for (int kt = 0; kt < tiles; ++kt) {
          const size_t i0 = ((size_t)0 * (size_t)tiles + (size_t)qt) * (size_t)tiles + (size_t)kt;
          const size_t i1 = ((size_t)1 * (size_t)tiles + (size_t)qt) * (size_t)tiles + (size_t)kt;
          const float x = sW[i0], y = sW[i1];
          sW[i0] = a * x + (1.f - a) * y;
          sW[i1] = a * y + (1.f - a) * x;
        }
      }
    }
    for (int it = 0; it < nItems; ++it) {
      const int qt0 = (it < nTrip) ? (it * 4) : (nTrip * 4 + (it - nTrip) * 3);
      const int nq  = (it < nTrip) ? 4 : 3;
      const uint64_t fBase = forceLast ? (1ull << (tiles - 1)) : 0ull;
      for (int hf = 0; hf < nLiveHf; ++hf) {
        const int rg = 2 * g8 + hf;
        std::vector<float> p((size_t)tiles, 0.f);
        float pSum = 0.f;
        for (int kt = 0; kt < tiles; ++kt) {
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
            p[(size_t)kt] += sW[((size_t)hf * (size_t)tiles + (size_t)q) * (size_t)tiles + (size_t)kt];
          }
          pSum += p[(size_t)kt];
        }
        if (pSum > 0.f) {
          for (int kt = 0; kt < tiles; ++kt) { p[(size_t)kt] /= pSum; }
        } else {
          for (int kt = 0; kt < tiles; ++kt) { p[(size_t)kt] = 1.f / (float)tiles; }
        }
        uint64_t m = fBase & fullM64;
        float kept = 0.f;
        for (int kt = 0; kt < tiles; ++kt) {
          if (((m >> kt) & 1ull) != 0ull) { kept += p[(size_t)kt]; }
        }
        auto popc = [](uint64_t v) { return __builtin_popcountll(v); };
        while ((kept < massFloor || popc(m) < minKeep || thrPct > 0) && m != fullM64) {
          int bestKt = -1;
          float bestV = -1.f;
          for (int kt = 0; kt < tiles; ++kt) {
            if (((m >> kt) & 1ull) != 0ull) { continue; }
            if (bestKt < 0 || p[(size_t)kt] > bestV) { bestKt = kt; bestV = p[(size_t)kt]; }
          }
          if (bestKt < 0) { break; }
          if (thrPct > 0 && kept >= massFloor && popc(m) >= minKeep && bestV * (float)tiles < thr) { break; }
          m |= (1ull << bestKt);
          if (bestV > 0.f) { kept += bestV; }
        }
        if (popc(m) < 3) { m = (m | 7ull) & fullM64; }
        m &= fullM64;
        for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
          masks[(size_t)rg * 64u + (size_t)q] = m;
        }
      }
    }
  }
  return masks;
}

void testClassifiersExhaustive() {
  // Exhaustive check of all 65,536 IEEE-754 FP16 bit patterns.
  for (uint32_t u = 0; u < 65536u; ++u) {
    const float f = fp16ToFloat((uint16_t)u);
    const bool expectBad = std::isnan(f) || (std::isinf(f) && f > 0.f);
    const bool expectNegInf = std::isinf(f) && f < 0.f;
    assert(af2sp::isFp16NanOrPosInf((uint16_t)u) == expectBad);
    assert(af2sp::isFp16NegInf((uint16_t)u) == expectNegInf);
    const bool expectNonFin = std::isnan(f) || std::isinf(f);
    // Test both low lane and high lane of hasFp16NonFinU32 with max-finite neighbor (0x7bff).
    assert((af2sp::hasFp16NonFinU32(u | (0x7bffu << 16)) != 0u) == expectNonFin);
    assert((af2sp::hasFp16NonFinU32(0x7bffu | (u << 16)) != 0u) == expectNonFin);
    assert((af2sp::hasFp16NonFinU32(u | (0xfbffu << 16)) != 0u) == expectNonFin);
  }
  assert(af2sp::hasFp16NonFinU32(0x7bff7bffu) == 0u);
  assert(af2sp::hasFp16NonFinU32(0xfbfffbffu) == 0u);
  assert(af2sp::hasFp16NonFinU32(0x7c000000u) != 0u);
  assert(af2sp::hasFp16NonFinU32(0x0000fc00u) != 0u);
  assert(af2sp::hasFp16NonFinU32(0x7e000000u) != 0u);

  // Exhaustive check of all 256 FP8-E4M3 byte values across all 4 lanes of hasE4m3NanU32.
  for (uint32_t b = 0; b < 256u; ++b) {
    const bool expectNan = (b == 0x7fu || b == 0xffu);
    for (int lane = 0; lane < 4; ++lane) {
      // Fill all other lanes with 0x7e (max finite +448) and 0xfe (min finite -448) to test carry isolation.
      uint32_t wPos = 0x7e7e7e7eu;
      wPos &= ~(0xffu << (8 * lane));
      wPos |= (b << (8 * lane));
      assert((af2sp::hasE4m3NanU32(wPos) != 0u) == expectNan);

      uint32_t wNeg = 0xfefefefeu;
      wNeg &= ~(0xffu << (8 * lane));
      wNeg |= (b << (8 * lane));
      assert((af2sp::hasE4m3NanU32(wNeg) != 0u) == expectNan);
    }
  }
}

void testBiasFull64RowScan() {
  // Test both regular (N=768, 12 tiles) and ragged tail (N=769, 13 tiles) and LONG64 (N=2112, 33 tiles).
  const int testNs[] = {384, 769, 2112};
  for (int N : testNs) {
    const int H = 4;
    const int stride = ((N + 7) / 8) * 8;
    const int tiles = (N + 63) / 64;
    std::vector<uint16_t> base((size_t)H * (size_t)N * (size_t)stride, floatToFp16Simple(0.25f));

    // Place a valid -Inf mask entry on an unsampled row AND a sampled row -> must NOT trigger badHead.
    base[((size_t)1 * (size_t)N + 17u) * (size_t)stride + 5u] = 0xfc00u;
    base[((size_t)1 * (size_t)N + 8u)  * (size_t)stride + 3u] = 0xfc00u;

    // Build transposed copy for BIAS_T=true parity check.
    std::vector<uint16_t> baseT((size_t)H * (size_t)N * (size_t)stride, 0u);
    for (int h = 0; h < H; ++h) {
      for (int q = 0; q < N; ++q) {
        for (int k = 0; k < N; ++k) {
          baseT[((size_t)h * (size_t)N + (size_t)k) * (size_t)stride + (size_t)q] =
              base[((size_t)h * (size_t)N + (size_t)q) * (size_t)stride + (size_t)k];
        }
      }
    }

    const auto r0 = runBiasSmpRef(base, stride, H, N, false);
    const auto r0T = runBiasSmpRef(baseT, stride, H, N, true);
    for (int h = 0; h < H; ++h) {
      assert(r0.badHead[(size_t)h] == 0u);
      assert(r0T.badHead[(size_t)h] == 0u);
    }
    assert(r0.biasWgU32 == r0T.biasWgU32);
    assert(r0.negInfMask == r0T.negInfMask);

    // Verify that EVERY single query row ql in [0, 64) (including ALL 62 unsampled rows != 8, 40!)
    // triggers badHead[h] == 1 for both NaN and +Inf, under both BIAS_T=false and BIAS_T=true.
    const uint16_t badVals[] = {0x7e00u, 0x7c01u, 0xfe00u, 0x7c00u};
    const int testQt = (N == 2112) ? (tiles - 1) : 1; // also exercises qc=1 on LONG64 and non-0 Q-tile
    const int q0 = testQt * 64;
    const int qCnt = std::min(64, N - q0);
    const int targetH = 2;
    const int targetK = N - 1; // tail column

    for (int ql = 0; ql < qCnt; ++ql) {
      const uint16_t badU = badVals[ql % 4];
      const int qi = q0 + ql;
      const size_t idx = ((size_t)targetH * (size_t)N + (size_t)qi) * (size_t)stride + (size_t)targetK;
      const size_t idxT = ((size_t)targetH * (size_t)N + (size_t)targetK) * (size_t)stride + (size_t)qi;
      const uint16_t saved = base[idx];
      base[idx] = badU;
      baseT[idxT] = badU;

      const auto rBad = runBiasSmpRef(base, stride, H, N, false);
      const auto rBadT = runBiasSmpRef(baseT, stride, H, N, true);
      for (int h = 0; h < H; ++h) {
        const uint32_t want = (h == targetH) ? 1u : 0u;
        assert(rBad.badHead[(size_t)h] == want);
        assert(rBadT.badHead[(size_t)h] == want);
      }
      base[idx] = saved;
      baseT[idxT] = saved;
    }
  }
}

void testChunkAlignmentAndWholeVsChunkedInvariance() {
  // 1. Exhaustive chunk alignment invariants across all L in [321, 4096] and diverse rawR values.
  const size_t rawRs[] = {1u, 32u, 50u, 64u, 71u, 72u, 87u, 100u, 128u, 131u, 200u, 500u, 4096u};
  for (size_t L = 321u; L <= 4096u; ++L) {
    // Also test exact AF2_CHUNK / (L * 512) formula from evoformer.cuh.
    const size_t af2RawR = std::max<size_t>(1u, std::min<size_t>(L, ((size_t)64 << 20) / (L * 512u)));
    auto checkOne = [&](size_t rawR) {
      const size_t R = af2sp::alignChunkSize(L, rawR);
      assert(R >= af2sp::CHUNK_MIN_ROWS && R <= L);
      size_t b0 = 0u;
      size_t chunks = 0u;
      while (b0 < L) {
        const size_t bc = af2sp::nextChunkRows(L - b0, R);
        assert(bc >= af2sp::CHUNK_MIN_ROWS);
        assert(bc <= R);
        assert(b0 % af2sp::CHUNK_ALIGN == 0u);
        if (b0 + bc < L) {
          assert(bc % af2sp::CHUNK_ALIGN == 0u);
        }
        b0 += bc;
        ++chunks;
        assert(chunks <= L);
      }
      assert(b0 == L);
    };
    checkOne(af2RawR);
    if (L <= 1024u || (L % 37u) == 0u || L >= 4000u) {
      for (size_t rawR : rawRs) { checkOne(rawR); }
    }
  }

#if LF_AF2_SP_CHUNK64
  // At 1985, 66 rows still fit. One token later 66 rows would
  // require four more pairs than the 131072-pair budget permits.
  assert(af2sp::alignChunkSize(1985, 131072 / 1985) == 65);
  assert(af2sp::alignChunkSize(1986, 131072 / 1986) > 65);
  assert(af2sp::alignChunkSize(2048, 131072 / 2048) == 64);
  assert(af2sp::alignChunkSize(2049, 131072 / 2049) > 63);
  // For each cap there is just one legal non-final height. Enumerate
  // final heights independently, including the just-too-long remainder.
  for (size_t cap = 64; cap < 72; ++cap) {
    for (size_t L = 769; L <= 4096; ++L) {
      size_t finalRows = 0;
      for (size_t f = 64; f <= cap; ++f)
        if ((L - f) % 64 == 0) finalRows = f;
      const size_t R = af2sp::alignChunkSize(L, cap);
      if (!finalRows) { assert(R > cap); continue; }
      assert(R == finalRows && R <= cap);
      size_t left = L;
      while (left > finalRows) {
        assert(af2sp::nextChunkRows(left, R) == 64);
        left -= 64;
      }
      assert(af2sp::nextChunkRows(left, R) == finalRows);
    }
  }
#endif

  // 2. Bit-exact whole vs forced-chunked selector mask invariance across diverse shapes.
  const int shapes[] = {769, 896, 900, 1000, 1024, 1500, 1857, 1924, 1985, 2048, 2610};
  for (int L : shapes) {
    const int tiles = (L + 63) / 64;
    // Generate deterministic pseudo-random non-uniform softmax weights per (row, qt, kt).
    std::vector<float> rw((size_t)L * (size_t)tiles * (size_t)tiles, 0.f);
    uint64_t rng = 0x9e3779b97f4a7c15ull ^ (uint64_t)L;
    auto nextU32 = [&]() -> uint32_t {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      return (uint32_t)((rng * 2685821657736338717ull) >> 32);
    };
    for (int row = 0; row < L; ++row) {
      for (int qt = 0; qt < tiles; ++qt) {
        float sum = 0.f;
        const int peak0 = (int)(nextU32() % (uint32_t)tiles);
        const int peak1 = (int)(nextU32() % (uint32_t)tiles);
        for (int kt = 0; kt < tiles; ++kt) {
          float v = 0.001f * (float)(nextU32() & 15u);
          if (kt == peak0) { v += 0.55f; }
          if (kt == peak1) { v += 0.25f; }
          rw[((size_t)row * (size_t)tiles + (size_t)qt) * (size_t)tiles + (size_t)kt] = v;
          sum += v;
        }
        for (int kt = 0; kt < tiles; ++kt) {
          rw[((size_t)row * (size_t)tiles + (size_t)qt) * (size_t)tiles + (size_t)kt] /= sum;
        }
      }
    }

    const auto whole = runSelectorSliceRef(rw, L, 0, L, 50, 0.70f, 50, 3);
    // Exercise the actual narrow limits, including partially filled last groups.
    const bool narrow = L == 1857 || L == 1924 || L == 1985 || L == 2048;
    const size_t raw = narrow ? ((size_t)64 << 20) / ((size_t)L * 512u) : 72u;
    const size_t R = af2sp::alignChunkSize((size_t)L, raw);
#if LF_AF2_SP_CHUNK64
    if (narrow) assert(R <= raw);
#else
    if (narrow) assert(R > raw);
#endif
    assert(R < (size_t)L);
    for (size_t b0 = 0u; b0 < (size_t)L;) {
      const size_t bc = af2sp::nextChunkRows((size_t)L - b0, R);
      const auto chunk = runSelectorSliceRef(rw, L, (int)b0, (int)bc, 50, 0.70f, 50, 3);
      const int rgBase = (int)(b0 / 4u);
      const int chunkRg4 = (int)((bc + 3u) / 4u);
      for (int rg = 0; rg < chunkRg4; ++rg) {
        for (int qt = 0; qt < tiles; ++qt) {
          assert(chunk[(size_t)rg * 64u + (size_t)qt] ==
                 whole[(size_t)(rgBase + rg) * 64u + (size_t)qt]);
        }
      }
      b0 += bc;
    }
  }
}

void testTilesGuardAndEligibility() {
  // 1. Verify itemKind==1 4/3 tile split math: tiles==5 gives negative nTrip, tiles>=6 always non-negative.
  {
    const int nPair5 = (4 - (5 % 4)) % 4;
    const int nTrip5 = (5 - 3 * nPair5) / 4;
    assert(nTrip5 < 0);
    for (int tiles = af2sp::MIN_SP_TILES; tiles <= 64; ++tiles) {
      const int nPair = (4 - (tiles % 4)) % 4;
      const int nTrip = (tiles - 3 * nPair) / 4;
      assert(nTrip >= 0 && nPair >= 0);
      assert(4 * nTrip + 3 * nPair == tiles);
    }
  }

  // 2. Unified FOLD_ACTIVE eligibility tests.
  auto makeValid = []() {
    af2sp::FoldEligibilityInput in;
    in.spEnabled = true;
    in.fast = true;
    in.af2P16 = true;
    in.af2Tight = false;
    in.dropoutEnabled = false;
    in.tolerance = 0.0;
    in.passes = 4;
    in.sparseAllowed = true;
    in.approx2Allowed = true;
    in.allowApprox = true;
    in.hopper = true;
    in.warm = false;
    in.hasOracle = false;
    in.writeFrames = false;
    in.saveEmbeddings = false;
    in.pvHaccOff = false;
    in.pvHaccHold = false;
    in.L = 1024;
    in.minActiveN = 769;
    in.maxN = 4096;
    in.seer16Active = false;
    in.fp8TriHopper = true;
    in.msaEnabled = true;
    in.f8mOn = true;
    return in;
  };

  assert(af2sp::computeFoldActive(makeValid()));

  // Every single veto condition must disable FOLD_ACTIVE.
  { auto x = makeValid(); x.spEnabled = false;      assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.fast = false;           assert(!af2sp::computeFoldActive(x)); } // --f32
  { auto x = makeValid(); x.af2P16 = false;         assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.af2Tight = true;        assert(!af2sp::computeFoldActive(x)); } // AF2_TIGHT
  { auto x = makeValid(); x.dropoutEnabled = true;  assert(!af2sp::computeFoldActive(x)); } // --use-dropout
  { auto x = makeValid(); x.tolerance = 0.5;        assert(!af2sp::computeFoldActive(x)); } // --tolerance > 0
  { auto x = makeValid(); x.tolerance = 1e-9;       assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.passes = 1;             assert(!af2sp::computeFoldActive(x)); } // passes < 2
  { auto x = makeValid(); x.passes = 2;             assert(af2sp::computeFoldActive(x));  } // passes == 2 ok
  { auto x = makeValid(); x.sparseAllowed = false;  assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.approx2Allowed = false; assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.allowApprox = false;    assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.hopper = false;         assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.warm = true;            assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.hasOracle = true;       assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.writeFrames = true;     assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.saveEmbeddings = true;  assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.pvHaccOff = true;       assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.pvHaccHold = true;      assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.L = 768;                assert(!af2sp::computeFoldActive(x)); }
  { auto x = makeValid(); x.L = 769;                assert(af2sp::computeFoldActive(x));  }
  { auto x = makeValid(); x.L = 4097;               assert(!af2sp::computeFoldActive(x)); }
  // tiles < 6 guard even if minActiveN is lowered to 1!
  { auto x = makeValid(); x.minActiveN = 1; x.L = 320; assert(!af2sp::computeFoldActive(x)); } // 5 tiles -> blocked!
  { auto x = makeValid(); x.minActiveN = 1; x.L = 321; assert(af2sp::computeFoldActive(x));  } // 6 tiles -> ok!
  // #1673 (SEER16_ACTIVE) coexistence:
  {
    auto x = makeValid();
    x.seer16Active = true; x.fp8TriHopper = false; x.msaEnabled = false; x.f8mOn = false;
    assert(!af2sp::computeFoldActive(x));
  }
  {
    auto x = makeValid();
    x.seer16Active = true; x.fp8TriHopper = false; x.msaEnabled = true; x.f8mOn = true;
    assert(af2sp::computeFoldActive(x));
  }
  {
    auto x = makeValid();
    x.seer16Active = true; x.fp8TriHopper = true; x.msaEnabled = false; x.f8mOn = false;
    assert(af2sp::computeFoldActive(x));
  }

  // 3. Deterministic workspace layout checks.
  assert(af2sp::computeWorkspaceLayout(320, 512, 8).totalBytes == 0u); // tiles=5 rejected
  assert(af2sp::computeWorkspaceLayout(4097, 512, 8).totalBytes == 0u);
  const auto lay1k = af2sp::computeWorkspaceLayout(1024, 512, 8);
  assert(lay1k.totalBytes > 0u);
  assert((lay1k.biasOff & 255u) == 0u && (lay1k.maskOff & 255u) == 0u &&
         (lay1k.badOff & 255u) == 0u && (lay1k.spBufOff & 255u) == 0u &&
         (lay1k.totalBytes & 255u) == 0u);
  assert(lay1k.biasOff + lay1k.biasBytes <= lay1k.maskOff);
  assert(lay1k.maskOff + lay1k.maskBytes <= lay1k.badOff);
  assert(lay1k.badOff + lay1k.badBytes <= lay1k.spBufOff);
  assert(lay1k.spBufOff + lay1k.spBufBytes <= lay1k.totalBytes);
  assert(lay1k.totalBytes <= (4u << 20)); // ~2.1 MiB at L=1024

  const auto lay4k = af2sp::computeWorkspaceLayout(4096, 4096, 8);
  assert(lay4k.totalBytes > 0u && lay4k.totalBytes <= (16u << 20)); // ~12.5 MiB worst-case at L=4096, N=4096
  // Verify spBuf covers both pair (L=4096, H=4) and MSA (rows=4096, H=8).
  assert(lay4k.spBufBytes >= 16u * sizeof(uint32_t) + 1024u * 8u * 64u * sizeof(uint64_t));
}

}  // namespace

int main() {
  testClassifiersExhaustive();
  testBiasFull64RowScan();
  testChunkAlignmentAndWholeVsChunkedInvariance();
  testTilesGuardAndEligibility();
  std::printf("test_af2_sp_sel: ALL PASS\n");
  return 0;
}
