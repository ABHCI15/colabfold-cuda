// Pure C++17 host unit tests for Wave-12C (LF_OFOLD_MOE90) policy, SWIZZLE_128B layout,
// WGMMA descriptor & lane->element mapping, epilogue swizzle bijections, bank-conflict checks,
// slotPos==-1 padding, exact groupedUp (Up+Gate+SiLU) & groupedDown reference simulation,
// and NaN/Inf propagation.
// Build & run:
//   /opt/homebrew/bin/g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_ofold_moe90.cpp -o /tmp/test_ofold_moe90 && /tmp/test_ofold_moe90
#undef NDEBUG
#include "src/ofold_moe90_policy.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <vector>

using namespace ofo::moe90;

namespace {

// IEEE-754 binary16 round-to-nearest-even converter matching __float2half_rn / __half2float.
uint16_t floatToHalfBits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xffu;
  const uint32_t mant = x & 0x7fffffu;
  if (exp == 0xffu) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);  // Inf
    uint16_t qnan = static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    if ((qnan & 0x03ffu) == 0u) qnan |= 1u;
    return qnan;
  }
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> Inf
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    const uint32_t h = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfBit = 1u << (shift - 1);
    const uint32_t roundUp = (rem > halfBit || (rem == halfBit && (h & 1u))) ? 1u : 0u;
    return static_cast<uint16_t>(sign | (h + roundUp));
  }
  const uint32_t h = mant >> 13;
  const uint32_t rem = mant & 0x1fffu;
  const uint32_t roundUp = (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ? 1u : 0u;
  const uint32_t res = (static_cast<uint32_t>(e) << 10) + h + roundUp;
  if (res >= 0x7c00u) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | res);
}

float halfBitsToFloat(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x3ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

float siluRef(float x) {
  return x / (1.f + std::exp(-x));
}

void testSmemLayoutsAndOccupancy() {
  // Exact byte counts & occupancy targets on Hopper (227 KiB = 232448 B).
  static_assert(Up128x64Layout::NTHR == 256 && Up128x64Layout::MIN_BLOCKS == 2);
  static_assert(Up128x64Layout::STAGE_B == 32768u && Up128x64Layout::RING_B == 98304u);
  static_assert(Up128x64Layout::TOTAL_B == 98816u);
  static_assert(Up128x64Layout::TOTAL_B * 2 <= HOPPER_MAX_SMEM);

  static_assert(Up64x64Layout::NTHR == 128 && Up64x64Layout::MIN_BLOCKS == 3);
  static_assert(Up64x64Layout::STAGE_B == 24576u && Up64x64Layout::RING_B == 73728u);
  static_assert(Up64x64Layout::TOTAL_B == 73984u);
  static_assert(Up64x64Layout::TOTAL_B * 3 <= HOPPER_MAX_SMEM);

  static_assert(Down128x128Layout::NTHR == 256 && Down128x128Layout::MIN_BLOCKS == 2);
  static_assert(Down128x128Layout::STAGE_B == 32768u && Down128x128Layout::RING_B == 98304u);
  static_assert(Down128x128Layout::TOTAL_B == 98816u);
  static_assert(Down128x128Layout::EPI_LD == 136 && Down128x128Layout::EPI_B == 69632u);

  static_assert(Down64x128Layout::NTHR == 128 && Down64x128Layout::MIN_BLOCKS == 3);
  static_assert(Down64x128Layout::STAGE_B == 24576u && Down64x128Layout::RING_B == 73728u);
  static_assert(Down64x128Layout::TOTAL_B == 73984u);
  static_assert(Down64x128Layout::EPI_B == 34816u);

  static_assert(Down64x64Layout::NTHR == 128 && Down64x64Layout::MIN_BLOCKS == 4);
  static_assert(Down64x64Layout::STAGE_B == 16384u && Down64x64Layout::RING_B == 49152u);
  static_assert(Down64x64Layout::TOTAL_B == 49408u);
  static_assert(Down64x64Layout::EPI_LD == 72 && Down64x64Layout::EPI_B == 18432u);

  // Descriptor encoding matches toutw90.cuh::desc_sw128 bit-for-bit across all stages and K-steps.
  auto refDesc = [](uint32_t a) -> uint64_t {
    return (static_cast<uint64_t>((a >> 4) & 0x3fffu)) |
           (static_cast<uint64_t>(16u >> 4) << 16) |
           (static_cast<uint64_t>(1024u >> 4) << 32) |
           (static_cast<uint64_t>(1u) << 62);
  };
  for (uint32_t st = 0; st < 3u; ++st) {
    for (uint32_t sub : {0u, 8192u, 16384u, 24576u}) {
      const uint32_t base = st * 32768u + sub;
      if (base + 128u > Up128x64Layout::RING_B) continue;
      assert((base & 1023u) == 0u);
      const uint32_t lo0 = wgmmaDescSw128Lo(sub);
      const uint32_t loSt = lo0 + ((st * 32768u) >> 4);
      for (uint32_t kOff : {0u, 32u, 64u, 96u}) {
        const uint64_t got = static_cast<uint64_t>(loSt + (kOff >> 4)) |
                             (static_cast<uint64_t>(WGMMA_DESC_SW128_HI) << 32);
        const uint64_t want = refDesc(base + kOff);
        assert(got == want);
        assert(wgmmaDescSw128(base + kOff) == want);
      }
    }
  }
}

void testSwizzle128BijectionAndCopyCoverage() {
  // Verify swz128Byte and swz128Chunk16 are exact bijections over [R, 128B] for R in {64, 128}.
  for (uint32_t R : {64u, 128u}) {
    std::vector<uint8_t> seen(R * 128u, 0u);
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t c16 = 0; c16 < 8u; ++c16) {
        const uint32_t off16 = swz128Chunk16(r, c16);
        assert(off16 == swz128Byte(r, c16 * 16u));
        assert((off16 & 15u) == 0u);
        assert(off16 + 16u <= R * 128u);
        for (uint32_t b = 0; b < 16u; ++b) {
          assert(swz128Byte(r, c16 * 16u + b) == off16 + b);
          assert(seen[off16 + b] == 0u);
          seen[off16 + b] = 1u;
        }
      }
    }
    for (uint8_t v : seen) assert(v == 1u);
  }

  // Verify cooperative cp.async thread assignment covers every 16B chunk of As/Bs exactly once
  // and that dBase + p * R_STEP * 128 == swz128Chunk16(r0 + p * R_STEP, c16).
  auto checkCopy = [](int NTHR, int rows) {
    const int R_STEP = NTHR / 8;
    const int P = rows / R_STEP;
    std::vector<int> hits(static_cast<size_t>(rows) * 8u, 0);
    for (int tid = 0; tid < NTHR; ++tid) {
      const uint32_t r0 = static_cast<uint32_t>(tid >> 3);
      const uint32_t c16 = static_cast<uint32_t>(tid & 7);
      const uint32_t dBase = swz128Chunk16(r0, c16);
      for (int p = 0; p < P; ++p) {
        const uint32_t r = r0 + static_cast<uint32_t>(p * R_STEP);
        const uint32_t addr = dBase + static_cast<uint32_t>(p * R_STEP * 128);
        assert(addr == swz128Chunk16(r, c16));
        ++hits[static_cast<size_t>(r) * 8u + c16];
      }
    }
    for (int h : hits) assert(h == 1);
  };
  checkCopy(256, 128);
  checkCopy(256, 64);
  checkCopy(128, 128);
  checkCopy(128, 64);
}

void testWgmmaCoordAndBankConflictFreeEpilogues() {
  // Verify WGMMA accumulator coordinate mapping covers [64, BN] bijectively for BN in {64, 128}.
  for (int BN : {64, 128}) {
    const int accRegs = BN / 2;
    std::vector<int> covered(static_cast<size_t>(64) * static_cast<size_t>(BN), 0);
    for (int tid = 0; tid < 128; ++tid) {
      for (int r = 0; r < accRegs; ++r) {
        const WgmmaCoord c = wgmmaAccCoord(tid, r);
        assert(c.row >= 0 && c.row < 64);
        assert(c.col >= 0 && c.col < BN);
        ++covered[static_cast<size_t>(c.row) * static_cast<size_t>(BN) + static_cast<size_t>(c.col)];
      }
    }
    for (int v : covered) assert(v == 1);
  }

  // Verify groupedUp epilogue swizzle is a bijection and 0-way bank-conflict-free on write & read.
  for (uint32_t BM : {64u, 128u}) {
    std::vector<int> slotHits(BM * 64u, 0);
    const int NWG = (BM == 128u) ? 2 : 1;
    for (int wg = 0; wg < NWG; ++wg) {
      for (int w = 0; w < 4; ++w) {
        for (uint32_t j = 0; j < 8u; ++j) {
          std::array<int, 32> banksA{}, banksB{};
          for (int lane = 0; lane < 32; ++lane) {
            const uint32_t g = static_cast<uint32_t>(lane >> 2);
            const uint32_t t = static_cast<uint32_t>(lane & 3);
            const uint32_t rA = static_cast<uint32_t>(wg * 64 + w * 16) + g;
            const uint32_t rB = rA + 8u;
            const uint32_t idxA = epiUpSwzHalf(rA, j, t, 0u);
            const uint32_t idxB = epiUpSwzHalf(rB, j, t, 0u);
            assert((idxA & 1u) == 0u && (idxB & 1u) == 0u);
            ++slotHits[idxA]; ++slotHits[idxA + 1u];
            ++slotHits[idxB]; ++slotHits[idxB + 1u];
            // half2 = 4 bytes = 1 SMEM bank.
            ++banksA[(idxA * 2u / 4u) & 31u];
            ++banksB[(idxB * 2u / 4u) & 31u];
          }
          for (int b = 0; b < 32; ++b) {
            assert(banksA[b] == 1);
            assert(banksB[b] == 1);
          }
        }
      }
    }
    for (int h : slotHits) assert(h == 1);
  }

  // Verify groupedDown epilogue EPI_LD = BN + 8 gives 0 extra bank conflicts on half-warp float2 stores.
  for (int BN : {64, 128}) {
    const int EPI_LD = BN + 8;
    for (int j = 0; j < BN / 8; ++j) {
      for (int halfWarp = 0; halfWarp < 2; ++halfWarp) {
        std::array<int, 32> banks{};
        for (int i = 0; i < 16; ++i) {
          const int lane = halfWarp * 16 + i;
          const int g = lane >> 2;
          const int t = lane & 3;
          const int col = j * 8 + t * 2;
          const int elem = g * EPI_LD + col;
          ++banks[elem & 31];
          ++banks[(elem + 1) & 31];
        }
        for (int b = 0; b < 32; ++b) assert(banks[b] == 1);
      }
    }
  }
}

void testPolicyMonotonicityAndEligibility() {
  // Small MoE (C=64, Hd in {16, 32}) stays on fusedSmall80 (never eligible for moe90).
  assert(!eligibleUpShape(64, 16, 64, 10));
  assert(!eligibleUpShape(64, 32, 64, 10));
  assert(!eligibleDownShape(64, 64, 16, 10));
  assert(!eligibleDownShape(64, 64, 32, 10));
  assert(chooseBmHopper(500, 64, 16) == 16);
  assert(chooseBmHopper(2000, 64, 32) == 64);

  // Pair MoE (C=512, Hd=256) and Token MoE (C=768, Hd=384) and Atom MoE (C=128, Hd=64).
  for (auto [C, Hd] : std::array<std::pair<int, int>, 4>{{{512, 256}, {768, 384}, {384, 192}, {128, 64}}}) {
    int prevBm = 0;
    int prevSbm = 0;
    for (size_t np : {1u, 32u, 191u, 192u, 261u, 512u, 600u, 1000u, 1500u, 1922u, 3500u, 3501u, 8192u, 9457u, 16384u}) {
      const int bm = chooseBmHopper(np, C, Hd);
      const int sbm = chooseSharedBmHopper(np, C, Hd);
      assert(bm >= prevBm);
      assert(sbm >= prevSbm);
      prevBm = bm;
      prevSbm = sbm;
    }
    assert(chooseBmHopper(9457u, C, Hd) == 128);
    assert(chooseBmHopper(1000u, C, Hd) == 64);
    assert(chooseBmHopper(261u, C, Hd) == 64);
    assert(eligibleUpShape(128, Hd, C, 581));
    assert(eligibleUpShape(64, Hd, C, 141));
    assert(eligibleDownShape(128, C, Hd, 581));
    assert(eligibleDownShape(64, C, Hd, 141));
    assert(chooseDownBnHopper(128, C) == 128);
    assert(chooseDownBnHopper(64, C) == 128);
  }

  // Narrow C (C % 64 == 0 && C % 128 != 0, e.g. C=192, Hd=128): BM=64 Down selects BN=64.
  assert(chooseBmHopper(5000u, 192, 128) == 64);
  assert(chooseDownBnHopper(64, 192) == 64);
  assert(chooseDownBnHopper(128, 192) == 0);
  assert(eligibleDownShape(64, 192, 128, 200));
  assert(!eligibleDownShape(128, 192, 128, 200));

  // Unaligned or oversized grid rejected cleanly.
  assert(!eligibleUpShape(32, 256, 512, 100));
  assert(!eligibleUpShape(128, 256, 512, 65536));
  assert(!eligibleDownShape(128, 512, 256, 65536));
  assert(!eligibleUpShape(128, 256, 96, 10));   // K % 64 != 0
  assert(!eligibleUpShape(128, 96, 512, 10));   // N % 64 != 0
  assert(isAligned16Addr(0x1000u));
  assert(!isAligned16Addr(0x1008u));
}

// End-to-end host simulation of our SWIZZLE_128B staged + WGMMA accumulator + swizzled epilogue
// kernels (groupedUp90K & groupedDown90K), verifying bit-exact parity vs naive FP32 reference,
// slotPos == -1 row preservation (canary untouched!), and NaN/Inf propagation.
template <int BM, int BN_DN>
void testSimulatedGroupedUpAndDown(int C, int Hd, int nExperts, bool includeSpecials) {
  std::mt19937 rng(12345u + static_cast<unsigned>(BM * 17 + C + Hd));
  std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

  const int P = 180;
  const int nTiles = 3;
  const int totalSlots = nTiles * BM;

  std::vector<uint16_t> A(static_cast<size_t>(P) * C);
  std::vector<uint16_t> W1(static_cast<size_t>(nExperts) * Hd * C);
  std::vector<uint16_t> W2(static_cast<size_t>(nExperts) * Hd * C);
  std::vector<uint16_t> W3(static_cast<size_t>(nExperts) * C * Hd);
  for (auto& v : A) v = floatToHalfBits(dist(rng));
  for (auto& v : W1) v = floatToHalfBits(dist(rng) * 0.25f);
  for (auto& v : W2) v = floatToHalfBits(dist(rng) * 0.25f);
  for (auto& v : W3) v = floatToHalfBits(dist(rng) * 0.25f);

  std::vector<int> tileExpert = {0, 1, 0};
  std::vector<int> slotPos(totalSlots, -1);
  for (int t = 0; t < nTiles; ++t) {
    const int validRows = (t == 0) ? BM : ((t == 1) ? (BM - 13) : (BM / 2 + 5));
    for (int r = 0; r < validRows; ++r) {
      slotPos[t * BM + r] = (t * 53 + r * 7) % P;
    }
  }

  if (includeSpecials) {
    // Inject NaN, +Inf, -Inf into specific valid rows & verify propagation without leaking to padded rows.
    const int rNan = slotPos[0];
    const int rInf = slotPos[1];
    A[static_cast<size_t>(rNan) * C + 3] = floatToHalfBits(std::numeric_limits<float>::quiet_NaN());
    A[static_cast<size_t>(rInf) * C + 5] = floatToHalfBits(std::numeric_limits<float>::infinity());
  }

  const uint16_t hbCanary = 0xbeefu;
  const float ybCanary = -99999.25f;
  std::vector<uint16_t> Hb(static_cast<size_t>(totalSlots) * Hd, hbCanary);
  std::vector<float> Yb(static_cast<size_t>(totalSlots) * C, ybCanary);

  // --- Simulate groupedUp90K<BM, 64, 3, false> using exact SWIZZLE_128B & WGMMA coord layout ---
  const int nUp = Hd / 64;
  for (int tile = 0; tile < nTiles; ++tile) {
    const int e = tileExpert[tile];
    for (int bx = 0; bx < nUp; ++bx) {
      const int n0 = bx * 64;
      std::vector<float> gateMat(static_cast<size_t>(BM) * 64u, 0.f);
      std::vector<float> upMat(static_cast<size_t>(BM) * 64u, 0.f);

      for (int k0 = 0; k0 < C; k0 += BK) {
        std::vector<uint8_t> smA(static_cast<size_t>(BM) * 128u, 0u);
        std::vector<uint8_t> smW1(64u * 128u, 0u);
        std::vector<uint8_t> smW2(64u * 128u, 0u);
        // Simulate cp.async.cg.16 into SWIZZLE_128B
        for (int r = 0; r < BM; ++r) {
          const int pos = slotPos[tile * BM + r];
          for (uint32_t c16 = 0; c16 < 8u; ++c16) {
            const uint32_t dst = swz128Chunk16(static_cast<uint32_t>(r), c16);
            if (pos >= 0) {
              std::memcpy(&smA[dst], &A[static_cast<size_t>(pos) * C + k0 + c16 * 8u], 16u);
            }
          }
        }
        for (int n = 0; n < 64; ++n) {
          for (uint32_t c16 = 0; c16 < 8u; ++c16) {
            const uint32_t dst = swz128Chunk16(static_cast<uint32_t>(n), c16);
            const size_t off = (static_cast<size_t>(e) * Hd + n0 + n) * C + k0 + c16 * 8u;
            std::memcpy(&smW1[dst], &W1[off], 16u);
            std::memcpy(&smW2[dst], &W2[off], 16u);
          }
        }
        // Simulate WGMMA reading SWIZZLE_128B in 4 k16 steps
        for (int r = 0; r < BM; ++r) {
          for (int n = 0; n < 64; ++n) {
            float gAcc = gateMat[r * 64 + n];
            float uAcc = upMat[r * 64 + n];
            for (int kk = 0; kk < BK; ++kk) {
              const uint32_t aOff = swz128Byte(static_cast<uint32_t>(r), static_cast<uint32_t>(kk * 2));
              const uint32_t bOff = swz128Byte(static_cast<uint32_t>(n), static_cast<uint32_t>(kk * 2));
              uint16_t ah = 0, w1h = 0, w2h = 0;
              std::memcpy(&ah, &smA[aOff], 2u);
              std::memcpy(&w1h, &smW1[bOff], 2u);
              std::memcpy(&w2h, &smW2[bOff], 2u);
              const float af = halfBitsToFloat(ah);
              gAcc += af * halfBitsToFloat(w1h);
              uAcc += af * halfBitsToFloat(w2h);
            }
            gateMat[r * 64 + n] = gAcc;
            upMat[r * 64 + n] = uAcc;
          }
        }
      }

      // Simulate WGMMA epilogue write via epiUpSwzHalf + coalesced uint4 readback.
      std::vector<uint16_t> epiH(static_cast<size_t>(BM) * 64u, 0u);
      const int nwg = BM / 64;
      for (int wg = 0; wg < nwg; ++wg) {
        for (int tidInWg = 0; tidInWg < 128; ++tidInWg) {
          const int lane = tidInWg & 31;
          const uint32_t t = static_cast<uint32_t>(lane & 3);
          for (uint32_t j = 0; j < 8u; ++j) {
            for (uint32_t sub = 0; sub < 4u; ++sub) {
              const WgmmaCoord c = wgmmaAccCoord(tidInWg, static_cast<int>(j * 4u + sub));
              const uint32_t r = static_cast<uint32_t>(wg * 64 + c.row);
              const float gVal = gateMat[r * 64u + static_cast<uint32_t>(c.col)];
              const float uVal = upMat[r * 64u + static_cast<uint32_t>(c.col)];
              const uint16_t outH = floatToHalfBits(siluRef(gVal) * uVal);
              epiH[epiUpSwzHalf(r, j, t, sub & 1u)] = outH;
            }
          }
        }
      }
      for (int r = 0; r < BM; ++r) {
        if (slotPos[tile * BM + r] < 0) continue;
        for (uint32_t j = 0; j < 8u; ++j) {
          const uint32_t jSwz = j ^ (static_cast<uint32_t>(r) & 7u);
          std::memcpy(&Hb[(static_cast<size_t>(tile) * BM + r) * Hd + n0 + j * 8u],
                      &epiH[static_cast<size_t>(r) * 64u + jSwz * 8u], 16u);
        }
      }
    }
  }

  // Verify groupedUp outputs vs direct FP32 reference & canary preservation.
  for (int s = 0; s < totalSlots; ++s) {
    const int tile = s / BM;
    const int e = tileExpert[tile];
    const int pos = slotPos[s];
    for (int n = 0; n < Hd; ++n) {
      if (pos < 0) {
        assert(Hb[static_cast<size_t>(s) * Hd + n] == hbCanary);
        continue;
      }
      float gRef = 0.f, uRef = 0.f;
      for (int k = 0; k < C; ++k) {
        const float af = halfBitsToFloat(A[static_cast<size_t>(pos) * C + k]);
        gRef += af * halfBitsToFloat(W1[(static_cast<size_t>(e) * Hd + n) * C + k]);
        uRef += af * halfBitsToFloat(W2[(static_cast<size_t>(e) * Hd + n) * C + k]);
      }
      const float want = halfBitsToFloat(floatToHalfBits(siluRef(gRef) * uRef));
      const float got = halfBitsToFloat(Hb[static_cast<size_t>(s) * Hd + n]);
      if (std::isnan(want)) {
        assert(std::isnan(got));
      } else if (std::isinf(want)) {
        assert(std::isinf(got) && std::signbit(want) == std::signbit(got));
      } else {
        assert(got == want);
      }
    }
  }

  // --- Simulate groupedDown90K<BM, BN_DN, 3> ---
  const int nDn = C / BN_DN;
  constexpr int EPI_LD = BN_DN + 8;
  for (int tile = 0; tile < nTiles; ++tile) {
    const int e = tileExpert[tile];
    for (int bnIdx = 0; bnIdx < nDn; ++bnIdx) {
      const int n0 = bnIdx * BN_DN;
      std::vector<float> accMat(static_cast<size_t>(BM) * BN_DN, 0.f);
      for (int k0 = 0; k0 < Hd; k0 += BK) {
        std::vector<uint8_t> smA(static_cast<size_t>(BM) * 128u, 0u);
        std::vector<uint8_t> smB(static_cast<size_t>(BN_DN) * 128u, 0u);
        for (int r = 0; r < BM; ++r) {
          for (uint32_t c16 = 0; c16 < 8u; ++c16) {
            if (slotPos[tile * BM + r] >= 0) {
              std::memcpy(&smA[swz128Chunk16(static_cast<uint32_t>(r), c16)],
                          &Hb[(static_cast<size_t>(tile) * BM + r) * Hd + k0 + c16 * 8u], 16u);
            }
          }
        }
        for (int n = 0; n < BN_DN; ++n) {
          for (uint32_t c16 = 0; c16 < 8u; ++c16) {
            std::memcpy(&smB[swz128Chunk16(static_cast<uint32_t>(n), c16)],
                        &W3[(static_cast<size_t>(e) * C + n0 + n) * Hd + k0 + c16 * 8u], 16u);
          }
        }
        for (int r = 0; r < BM; ++r) {
          for (int n = 0; n < BN_DN; ++n) {
            float acc = accMat[r * BN_DN + n];
            for (int kk = 0; kk < BK; ++kk) {
              uint16_t ah = 0, bh = 0;
              std::memcpy(&ah, &smA[swz128Byte(static_cast<uint32_t>(r), static_cast<uint32_t>(kk * 2))], 2u);
              std::memcpy(&bh, &smB[swz128Byte(static_cast<uint32_t>(n), static_cast<uint32_t>(kk * 2))], 2u);
              acc += halfBitsToFloat(ah) * halfBitsToFloat(bh);
            }
            accMat[r * BN_DN + n] = acc;
          }
        }
      }
      std::vector<float> epiF(static_cast<size_t>(BM) * EPI_LD, 0.f);
      const int nwg = BM / 64;
      for (int wg = 0; wg < nwg; ++wg) {
        for (int tidInWg = 0; tidInWg < 128; ++tidInWg) {
          for (int reg = 0; reg < BN_DN / 2; ++reg) {
            const WgmmaCoord c = wgmmaAccCoord(tidInWg, reg);
            const int r = wg * 64 + c.row;
            epiF[static_cast<size_t>(r) * EPI_LD + c.col] = accMat[static_cast<size_t>(r) * BN_DN + c.col];
          }
        }
      }
      for (int r = 0; r < BM; ++r) {
        if (slotPos[tile * BM + r] < 0) continue;
        std::memcpy(&Yb[(static_cast<size_t>(tile) * BM + r) * C + n0],
                    &epiF[static_cast<size_t>(r) * EPI_LD],
                    static_cast<size_t>(BN_DN) * sizeof(float));
      }
    }
  }

  // Verify groupedDown outputs vs direct FP32 reference & canary preservation.
  for (int s = 0; s < totalSlots; ++s) {
    const int tile = s / BM;
    const int e = tileExpert[tile];
    const int pos = slotPos[s];
    for (int n = 0; n < C; ++n) {
      if (pos < 0) {
        assert(Yb[static_cast<size_t>(s) * C + n] == ybCanary);
        continue;
      }
      float ref = 0.f;
      for (int k = 0; k < Hd; ++k) {
        ref += halfBitsToFloat(Hb[static_cast<size_t>(s) * Hd + k]) *
               halfBitsToFloat(W3[(static_cast<size_t>(e) * C + n) * Hd + k]);
      }
      const float got = Yb[static_cast<size_t>(s) * C + n];
      if (std::isnan(ref)) {
        assert(std::isnan(got));
      } else if (std::isinf(ref)) {
        assert(std::isinf(got) && std::signbit(ref) == std::signbit(got));
      } else {
        assert(got == ref);
      }
    }
  }
}

}  // namespace

int main() {
  testSmemLayoutsAndOccupancy();
  testSwizzle128BijectionAndCopyCoverage();
  testWgmmaCoordAndBankConflictFreeEpilogues();
  testPolicyMonotonicityAndEligibility();
  // Pair-like BM=128 (C=128, Hd=128 -> kc=2) and Token-like BM=64 (C=192, Hd=128 -> BN_DN=64; C=128, Hd=64 -> kc=1).
  testSimulatedGroupedUpAndDown<128, 128>(128, 128, 2, false);
  testSimulatedGroupedUpAndDown<128, 128>(128, 128, 2, true);
  testSimulatedGroupedUpAndDown<64, 128>(128, 64, 2, false);
  testSimulatedGroupedUpAndDown<64, 64>(192, 128, 2, true);
  std::printf("PASS: test_ofold_moe90 (SMEM/occupancy, SW128B bijections, WGMMA coords, 0-bank-conflict epilogues, policy, slotPos==-1 padding, NaN/Inf)\n");
  return 0;
}
