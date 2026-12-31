// Offline CPU-only regression test for af2/src/af2_msa16_sp.h (Hopper 16-bit AF2 Main MSA
// Row Attention block-sparse SeerAttention).
//
// Compile & run:
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA16_SP=1 -DLF_AF2_MSA16_SP_ENV=0 af2/test_af2_msa16_sp.cpp -o /tmp/test_af2_msa16_sp_env0 && /tmp/test_af2_msa16_sp_env0
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA16_SP=1 -DLF_AF2_MSA16_SP_ENV=1 af2/test_af2_msa16_sp.cpp -o /tmp/test_af2_msa16_sp_env1 && /tmp/test_af2_msa16_sp_env1
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA16_SP=1 -DLF_AF2_MSA16_SP_ENV=0 -DLF_AF2_MSA16_SP_TRACE=1 af2/test_af2_msa16_sp.cpp -o /tmp/test_af2_msa16_sp_tr && /tmp/test_af2_msa16_sp_tr
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_AF2_MSA16_SP=0 af2/test_af2_msa16_sp.cpp -o /tmp/test_af2_msa16_sp_off && /tmp/test_af2_msa16_sp_off

#include "src/af2_msa16_sp.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static constexpr const char* kMainMsa = "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias";
static constexpr const char* kExtraMsa = "evoformer/extra_msa_stack/msa_row_attention_with_pair_bias";
static constexpr const char* kMainCol = "evoformer/evoformer_iteration/msa_column_attention";
static constexpr const char* kMainTri = "evoformer/evoformer_iteration/triangle_attention_starting_node";

static af2msa16sp::FoldPolicy validPolicy(int L = 1024, int rows = 512, int passes = 4) {
  af2msa16sp::FoldPolicy p{};
  p.cc = 90;
  p.hopperReady = true;
  p.L = L;
  p.rows = rows;
  p.fast = true;
  p.pair16 = true;
  p.msa16Bf16 = true;
  p.fp8Msa = false;
  p.tight = false;
  p.warm = false;
  p.hasOracle = false;
  p.writeFrames = false;
  p.saveEmbeddings = false;
  p.dropout = false;
  p.tolerance = 0.0;
  p.passes = passes;
  p.pvHaccOff = false;
  p.pvHaccHold = false;
  p.sparseApprox2 = true;
  p.hasAsymId = true;
  p.vScaleActive = true;
  return p;
}

static int popcount64(uint64_t x) {
  return __builtin_popcountll(x);
}

// Reference CPU model of biasMaxTile16K + seerGated16JointMaskK + jointPhaseB/C +
// streamRows16_4x4K::getItemMask for rectangular rows != n, with canary-guarded spBuf64.
struct RefWideSelectorResult {
  std::vector<uint8_t> raw;
  size_t padBytes = 64;
  af2msa16sp::WideBufLayout lay{};

  uint32_t* spBuf() { return reinterpret_cast<uint32_t*>(raw.data() + padBytes + lay.spBufOffset); }
  const uint32_t* spBuf() const {
    return reinterpret_cast<const uint32_t*>(raw.data() + padBytes + lay.spBufOffset);
  }
  void checkCanaries() const {
    for (size_t i = 0; i < padBytes; ++i) assert(raw[i] == 0xA5u);
    for (size_t i = padBytes + lay.totalBytes; i < raw.size(); ++i) assert(raw[i] == 0xA5u);
  }
};

static RefWideSelectorResult runRefWideSelector(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& bias,
    int n, int rows, int heads, uint64_t chainFloor, float qScale,
    int massFloorPct = 70, int thrPct = 75, int minKeep = 3, int maxKeep = 64,
    bool noPairMode = true, bool rectRows = true) {
  const int tiles = af2msa16sp::tileCount(n);
  const int rg4 = af2msa16sp::rowGroupCount(rows);
  const int stride = ((n + 7) / 8) * 8;
  assert(tiles >= 4 && tiles <= af2msa16sp::MAX_TILES);
  assert(rg4 >= 1 && rg4 <= af2msa16sp::MAX_RG4);

  RefWideSelectorResult res{};
  res.lay = af2msa16sp::wideBufLayout(rows, heads);
  assert(res.lay.ok && res.lay.totalBytes > 0u);
  res.raw.assign(res.padBytes + res.lay.totalBytes + res.padBytes, 0xA5u);
  std::memset(res.raw.data() + res.padBytes, 0, res.lay.totalBytes);

  float* bMax = reinterpret_cast<float*>(res.raw.data() + res.padBytes);
  uint32_t* spBuf = res.spBuf();
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + af2msa16sp::SP_HEADER_U32);
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const uint32_t spDiag = rectRows ? af2msa16sp::rectSpDiag(true) : 2u;
  const bool pinLast = (n & 63) != 0;
  const uint64_t pinTailBit = pinLast ? (1ull << (tiles - 1)) : 0ull;
  const float massFloor = 0.01f * static_cast<float>(massFloorPct);
  const float thr = 0.01f * static_cast<float>(thrPct);
  const int kMin = std::min(std::max(minKeep, 3), tiles);
  const int kMax = std::min(std::max(maxKeep, kMin), tiles);

  // Stage 1: biasMaxTile16K<false>
  for (int h = 0; h < heads; ++h) {
    for (int qt = 0; qt < tiles; ++qt) {
      for (int kt = 0; kt < tiles; ++kt) {
        float mx = -1e30f;
        const int q0 = qt * 64, qEnd = std::min(n, q0 + 64);
        const int k0 = kt * 64, kEnd = std::min(n, k0 + 64);
        for (int qi = q0; qi < qEnd; ++qi) {
          for (int ki = k0; ki < kEnd; ++ki) {
            const float v = bias[(static_cast<size_t>(h) * n + qi) * stride + ki];
            mx = std::isfinite(v) ? std::max(mx, v) : 1e30f;
          }
        }
        bMax[(h * af2msa16sp::MAX_TILES + qt) * af2msa16sp::MAX_TILES + kt] = mx;
      }
    }
  }

  // Stage 2: seerGated16JointMaskK (Phase A + B + C)
  const bool noPair = noPairMode && ((tiles & 3) == 2);
  const bool needPair = af2msa16sp::jointNeedsPair(tiles, rg4, noPair);
  const int rem4 = tiles & 3;
  const int nTrips = (rem4 == 0) ? (tiles >= 16 ? 4 : 0) : (rem4 == 1) ? 4 : (rem4 == 2) ? 2 : 1;
  auto tripOff = [rem4](int ti) {
    if (rem4 == 0) return ti * 3;
    if (rem4 == 1) return ti == 0 ? 0 : (ti == 1 ? 2 : (ti == 2 ? 3 : 6));
    if (rem4 == 2) return ti * 3;
    return 0;
  };
  const int nQuads = tiles >> 2;
  const int g8Cnt = (rg4 + 1) / 2;

  auto pickMask = [&](const std::vector<float>& p, uint64_t fMask, bool forceDense) -> uint64_t {
    if (forceDense) return fullM;
    float pSum = 0.f;
    for (int kt = 0; kt < tiles; ++kt) pSum += p[kt];
    std::vector<float> pn(tiles, 0.f);
    if (pSum > 0.f && std::isfinite(pSum)) {
      for (int kt = 0; kt < tiles; ++kt) pn[kt] = p[kt] / pSum;
    } else {
      for (int kt = 0; kt < tiles; ++kt) pn[kt] = 1.f / static_cast<float>(tiles);
    }
    uint64_t m = fMask & fullM;
    float kept = 0.f;
    for (int kt = 0; kt < tiles; ++kt) {
      if ((m >> kt) & 1ull) kept += pn[kt];
    }
    while ((kept < massFloor || popcount64(m) < kMin || thr > 0.f) &&
           popcount64(m) < kMax && m != fullM) {
      float bestV = -1.f;
      int bestI = -1;
      for (int kt = 0; kt < tiles; ++kt) {
        if ((m >> kt) & 1ull) continue;
        if (pn[kt] > bestV) {
          bestV = pn[kt];
          bestI = kt;
        }
      }
      if (bestI < 0) break;
      if (thr > 0.f && kept >= massFloor && popcount64(m) >= kMin &&
          bestV * static_cast<float>(tiles) < thr) {
        break;
      }
      m |= (1ull << bestI);
      if (bestV > 0.f) kept += bestV;
    }
    if (popcount64(m) < 3) m = (m | 7ull) & fullM;
    return m & fullM;
  };

  const size_t W = static_cast<size_t>(heads) * af2msa16sp::D_HEAD;
  const size_t maxSlots = static_cast<size_t>(rg4) * heads * af2msa16sp::MAX_TILES;

  for (int h = 0; h < heads; ++h) {
    for (int blk = 0; blk < g8Cnt; ++blk) {
      const int nLiveHf = (2 * blk + 1 < rg4) ? 2 : 1;
      std::vector<std::vector<std::vector<float>>> sW(
          nLiveHf, std::vector<std::vector<float>>(tiles, std::vector<float>(tiles, 0.f)));
      uint32_t sBad[2] = {0u, 0u};

      for (int hf = 0; hf < nLiveHf; ++hf) {
        const int rg = 2 * blk + hf;
        const int r0 = rg * 4, rEnd = std::min(rows, r0 + 4);
        std::vector<std::vector<float>> sQ(tiles, std::vector<float>(32, 0.f));
        std::vector<std::vector<float>> sK(tiles, std::vector<float>(32, 0.f));
        bool badInput = false;
        for (int t = 0; t < tiles; ++t) {
          const int jStart = t * 64, jEnd = std::min(n, jStart + 64);
          for (int d = 0; d < 32; ++d) {
            float sq = 0.f, sk = 0.f;
            int cnt = 0;
            for (int r = r0; r < rEnd; ++r) {
              for (int j = jStart; j < jEnd; j += 4) {
                const size_t off = (static_cast<size_t>(r) * n + j) * W + h * 32 + d;
                const float qv = q[off];
                const float kv = k[off];
                if (!std::isfinite(qv) || !std::isfinite(kv)) badInput = true;
                sq += qv;
                sk += kv;
                ++cnt;
              }
            }
            const float inv = cnt > 0 ? (1.f / static_cast<float>(cnt)) : 0.f;
            sQ[t][d] = sq * (inv * qScale);
            sK[t][d] = sk * inv;
          }
        }
        if (badInput) {
          sBad[hf] = 1u;
          continue;
        }
        for (int qt = 0; qt < tiles; ++qt) {
          std::vector<float> sc(tiles, -1e30f);
          bool badAny = false;
          float mx = -1e30f;
          for (int kt = 0; kt < tiles; ++kt) {
            float dot = 0.f;
            for (int d = 0; d < 32; ++d) dot += sQ[qt][d] * sK[kt][d];
            const float bm = bMax[(h * af2msa16sp::MAX_TILES + qt) * af2msa16sp::MAX_TILES + kt];
            const float v = (std::isfinite(dot) && std::isfinite(bm)) ? (dot + bm) : 1e30f;
            sc[kt] = v;
            if (v >= 1e29f || std::isnan(v)) badAny = true;
            mx = std::max(mx, v);
          }
          float z = 0.f;
          for (int kt = 0; kt < tiles; ++kt) {
            const float e = (sc[kt] > -1e20f && mx > -1e20f) ? std::exp2(sc[kt] - mx) : 0.f;
            sW[hf][qt][kt] = e;
            z += e;
          }
          if (badAny || !(z > 0.f) || !std::isfinite(z)) {
            sBad[hf] = 1u;
            std::fill(sW[hf][qt].begin(), sW[hf][qt].end(), 0.f);
          } else {
            for (int kt = 0; kt < tiles; ++kt) sW[hf][qt][kt] /= z;
          }
        }
      }

      auto pinRowSpan = [&](uint64_t& fMask, int rStart, int rFinish) {
        if (!(spDiag & 2u) || rFinish <= rStart) return;
        const int first = rStart >> 6, last = (rFinish - 1) >> 6;
        if (first < tiles) fMask |= (1ull << first);
        if (last < tiles) fMask |= (1ull << last);
      };

      for (int hf = 0; hf < nLiveHf; ++hf) {
        const int rg = 2 * blk + hf;
        const bool dense = (sBad[hf] != 0u) || (massFloor >= 1.f);
        for (int loc = 0; loc < nQuads + nTrips; ++loc) {
          int slotIdx = 0, q0 = 0, width = 4;
          if (loc < nQuads) {
            slotIdx = loc;
            q0 = loc * 4;
            width = 4;
          } else {
            const int off = tripOff(loc - nQuads);
            q0 = tiles - 3 - off;
            if (q0 < 0) continue;
            slotIdx = af2msa16sp::JOINT_TRIP + off;
            width = 3;
          }
          std::vector<float> p(tiles, 0.f);
          if (!dense) {
            for (int qi = 0; qi < width; ++qi) {
              for (int kt = 0; kt < tiles; ++kt) p[kt] += sW[hf][q0 + qi][kt];
            }
          }
          uint64_t fMask = chainFloor | pinTailBit;
          pinRowSpan(fMask, rg * 4, std::min(rows, rg * 4 + 4));
          const uint64_t m = pickMask(p, fMask, dense);
          size_t idx = 0u;
          assert(af2msa16sp::maskSlotOffsetChecked(rg, rg4, h, heads, slotIdx, idx));
          assert(idx < maxSlots);
          itemMask[idx] = m;
        }
      }

      if (needPair) {
        const bool dense = (sBad[0] != 0u) || (nLiveHf == 2 && sBad[1] != 0u) || (massFloor >= 1.f);
        const int q0 = tiles - 2;
        std::vector<float> p(tiles, 0.f);
        if (!dense) {
          for (int hf = 0; hf < nLiveHf; ++hf) {
            for (int kt = 0; kt < tiles; ++kt) p[kt] += sW[hf][q0][kt] + sW[hf][q0 + 1][kt];
          }
        }
        uint64_t fMask = chainFloor | pinTailBit;
        pinRowSpan(fMask, 8 * blk, std::min(rows, 8 * blk + (nLiveHf == 2 ? 8 : 4)));
        const uint64_t m = pickMask(p, fMask, dense);
        size_t idx0 = 0u;
        assert(af2msa16sp::maskSlotOffsetChecked(2 * blk, rg4, h, heads, af2msa16sp::JOINT_PAIR, idx0));
        assert(idx0 < maxSlots);
        itemMask[idx0] = m;
        if (nLiveHf == 2) {
          size_t idx1 = 0u;
          assert(af2msa16sp::maskSlotOffsetChecked(2 * blk + 1, rg4, h, heads, af2msa16sp::JOINT_PAIR, idx1));
          assert(idx1 < maxSlots);
          itemMask[idx1] = m;
        }
      }
    }
  }

  spBuf[0] = af2msa16sp::JOINT_TAG;
  spBuf[1] = spDiag;
  spBuf[2] = static_cast<uint32_t>(tiles);
  spBuf[3] = static_cast<uint32_t>(heads);
  spBuf[4] = 0u;
  spBuf[5] = static_cast<uint32_t>(rows);
  for (size_t z = 6; z < af2msa16sp::SP_HEADER_U32; ++z) spBuf[z] = 0u;
  res.checkCanaries();
  return res;
}

static uint64_t consumerGetItemMask(const uint32_t* buf, int n, int rows, int heads,
                                    int q0, int row0, int h, bool isTrip, bool isPair) {
  const int tiles = af2msa16sp::tileCount(n);
  const int qt0 = q0 >> 6;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  if (buf && heads <= 16 && tiles <= 64 && static_cast<unsigned>(row0) < static_cast<unsigned>(rows) &&
      static_cast<unsigned>(h) < static_cast<unsigned>(heads) &&
      static_cast<unsigned>(qt0) < static_cast<unsigned>(tiles) &&
      buf[0] == af2msa16sp::JOINT_TAG && buf[2] == static_cast<uint32_t>(tiles) &&
      buf[3] == static_cast<uint32_t>(heads) && buf[5] == static_cast<uint32_t>(rows)) {
    const int idx = af2msa16sp::jointSlotIndex(tiles, qt0, isTrip, isPair);
    const uint64_t* masks = reinterpret_cast<const uint64_t*>(buf + af2msa16sp::SP_HEADER_U32);
    uint64_t jm = (idx >= 0 && static_cast<unsigned>(idx) < 64u)
                      ? masks[af2msa16sp::maskSlotOffset(row0 >> 2, h, heads, idx)]
                      : fullM;
    jm &= fullM;
    if (popcount64(jm) < 3) jm = (jm | 7ull) & fullM;
    return jm;
  }
  return fullM;
}

static void testEligibilityGates() {
  // Compile-time default MIN_ROWS == 128
  assert(af2msa16sp::minRows() == 128);

  // Base valid policy (S >= 128)
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(900, 128, 2)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(1024, 256, 4)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(1024, 512, 4)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(4096, 516, 4)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(900, 1024, 4)));  // rows > n
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(4096, 4096, 4)));

  // CC gate (strictly cc == 90 Hopper)
  for (int cc : {0, 75, 80, 86, 89, 91, 100, 120, 121}) {
    auto p = validPolicy();
    p.cc = cc;
    assert(!af2msa16sp::foldPolicyAllowed(p));
  }
  { auto p = validPolicy(); p.hopperReady = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }

  // Approx/spatt & precision gates
  { auto p = validPolicy(); p.sparseApprox2 = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.fp8Msa = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.msa16Bf16 = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.pair16 = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.fast = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.tight = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.warm = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.hasOracle = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.writeFrames = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.saveEmbeddings = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.dropout = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.tolerance = 0.1; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.tolerance = std::numeric_limits<double>::quiet_NaN(); assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.tolerance = std::numeric_limits<double>::infinity(); assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.passes = 1; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.pvHaccOff = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.pvHaccHold = true; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.hasAsymId = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }
  { auto p = validPolicy(); p.vScaleActive = false; assert(!af2msa16sp::foldPolicyAllowed(p)); }

  // N bounds [900, 4096]
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(899, 512)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(0, 512)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(900, 512)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(960, 512)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(2048, 512)));
  assert(af2msa16sp::foldPolicyAllowed(validPolicy(4096, 512)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(4097, 512)));

  // rows bounds [128, 4096]: S=64 and all S < 128 strictly rejected (100% dense)!
  for (int r : {-128, -1, 0, 1, 2, 4, 8, 15, 16, 32, 63, 64, 65, 96, 127, 4097, 5120}) {
    assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, r)));
  }
  for (int r : {128, 129, 132, 256, 508, 509, 512, 516, 1024, 4096}) {
    assert(af2msa16sp::foldPolicyAllowed(validPolicy(1024, r)));
  }

  // Per-call shape / block / prefix gates
  assert(af2msa16sp::callShapeEligible(kMainMsa, 2, 900, 904, 8, 32, 256, 128, false, false));
  assert(af2msa16sp::callShapeEligible(kMainMsa, 2, 1000, 1000, 8, 32, 256, 256, false, false));
  assert(af2msa16sp::callShapeEligible(kMainMsa, 2, 1000, 1000, 8, 32, 256, 512, false, false));
  assert(af2msa16sp::callShapeEligible(kMainMsa, 47, 4096, 4096, 8, 32, 256, 516, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 0, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 1, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kExtraMsa, 2, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainCol, 2, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainTri, 2, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(nullptr, 2, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 4, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 16, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 64, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 64, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 256, 512, true, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 256, 512, false, true));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 900, 900, 8, 32, 256, 512, false, false));  // unaligned stride
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 900, 896, 8, 32, 256, 512, false, false));  // stride < n
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 899, 904, 8, 32, 256, 512, false, false));
  for (int r : {4, 15, 16, 32, 64, 96, 127, 4097}) {
    assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 256, r, false, false));
  }

  // Final recycle pass ALWAYS dense
  assert(af2msa16sp::sparsePassLimit(1, -1) == 0);
  assert(af2msa16sp::sparsePassLimit(2, -1) == 1);
  assert(af2msa16sp::sparsePassLimit(4, -1) == 3);
  assert(af2msa16sp::sparsePassLimit(4, 2) == 2);
  assert(af2msa16sp::sparsePassLimit(4, 10) == 3);
  assert(af2msa16sp::sparsePassLimit(4, 0) == 0);
  assert(af2msa16sp::passEligible(0, 4, -1, false, false));
  assert(af2msa16sp::passEligible(1, 4, -1, false, false));
  assert(af2msa16sp::passEligible(2, 4, -1, false, false));
  assert(!af2msa16sp::passEligible(3, 4, -1, false, false));  // final pass dense!
  assert(!af2msa16sp::passEligible(0, 4, -1, true, false));   // pvHaccOff
  assert(!af2msa16sp::passEligible(0, 4, -1, false, true));   // pvHaccHold
  assert(!af2msa16sp::passEligible(-1, 4, -1, false, false));
  std::printf("[PASS] eligibility gates (cc, approx/spatt, N, MIN_ROWS=128 [S=64 rejected], blocks, final pass dense)\n");
}

static void testOverflowAndNegativeHardening() {
  constexpr int kMin = std::numeric_limits<int>::min();
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

  // 1) Overflow-safe tileCount and rowGroupCount across negative / zero / INT_MAX
  assert(af2msa16sp::tileCount(kMin) == 0);
  assert(af2msa16sp::tileCount(-1) == 0);
  assert(af2msa16sp::tileCount(0) == 0);
  assert(af2msa16sp::tileCount(1) == 1);
  assert(af2msa16sp::tileCount(64) == 1);
  assert(af2msa16sp::tileCount(65) == 2);
  assert(af2msa16sp::tileCount(4096) == 64);
  assert(af2msa16sp::tileCount(kMax) == 33554432);
  assert(af2msa16sp::tileCount(kMax - 1) == 33554432);

  assert(af2msa16sp::rowGroupCount(kMin) == 0);
  assert(af2msa16sp::rowGroupCount(-1) == 0);
  assert(af2msa16sp::rowGroupCount(0) == 0);
  assert(af2msa16sp::rowGroupCount(1) == 1);
  assert(af2msa16sp::rowGroupCount(4) == 1);
  assert(af2msa16sp::rowGroupCount(5) == 2);
  assert(af2msa16sp::rowGroupCount(4096) == 1024);
  assert(af2msa16sp::rowGroupCount(kMax) == 536870912);
  assert(af2msa16sp::rowGroupCount(kMax - 1) == 536870912);

  // 2) Checked 64-bit size_t multiply / add / alignment helpers
  {
    size_t out = 0;
    assert(af2msa16sp::checkedMulSize(0u, kSizeMax, out) && out == 0u);
    assert(af2msa16sp::checkedMulSize(kSizeMax, 0u, out) && out == 0u);
    assert(af2msa16sp::checkedMulSize(1u, kSizeMax, out) && out == kSizeMax);
    assert(!af2msa16sp::checkedMulSize(2u, (kSizeMax / 2u) + 1u, out));
    assert(!af2msa16sp::checkedMulSize(size_t(1) << 32, size_t(1) << 32, out));
    assert(af2msa16sp::checkedMulSize((size_t(1) << 32) - 1u, size_t(1) << 32, out));

    assert(af2msa16sp::checkedAddSize(kSizeMax, 0u, out) && out == kSizeMax);
    assert(!af2msa16sp::checkedAddSize(kSizeMax, 1u, out));
    assert(!af2msa16sp::checkedAddSize(kSizeMax - 10u, 11u, out));
    assert(af2msa16sp::checkedAddSize(kSizeMax - 10u, 10u, out) && out == kSizeMax);

    assert(!af2msa16sp::checkedAlignUp(100u, 0u, out));
    assert(!af2msa16sp::checkedAlignUp(100u, 3u, out));
    assert(!af2msa16sp::checkedAlignUp(100u, 48u, out));
    assert(af2msa16sp::checkedAlignUp(0u, 64u, out) && out == 0u);
    assert(af2msa16sp::checkedAlignUp(1u, 64u, out) && out == 64u);
    assert(af2msa16sp::checkedAlignUp(64u, 64u, out) && out == 64u);
    assert(af2msa16sp::checkedAlignUp(kSizeMax - 63u, 64u, out) && out == (kSizeMax - 63u));
    assert(!af2msa16sp::checkedAlignUp(kSizeMax - 62u, 64u, out));
    assert(!af2msa16sp::checkedAlignUp(kSizeMax, 64u, out));
  }

  // 3) wideBufLayout rejects invalid / negative / INT_MAX dims cleanly with ok == false
  for (int r : {kMin, -4096, -1, 0, 4097, kMax}) {
    const auto l = af2msa16sp::wideBufLayout(r, 8);
    assert(!l.ok && l.totalBytes == 0u);
  }
  for (int h : {kMin, -8, -1, 0, 1, 4, 17, kMax}) {
    const auto l = af2msa16sp::wideBufLayout(512, h);
    assert(!l.ok && l.totalBytes == 0u);
  }

  // 4) wideBufLayoutFromDims catches 64-bit overflow at every multiplication/addition stage
  assert(!af2msa16sp::wideBufLayoutFromDims(0u, 8u, 64u).ok);
  assert(!af2msa16sp::wideBufLayoutFromDims(128u, 0u, 64u).ok);
  assert(!af2msa16sp::wideBufLayoutFromDims(128u, 8u, 0u).ok);
  assert(!af2msa16sp::wideBufLayoutFromDims(kSizeMax, 8u, 64u).ok);
  assert(!af2msa16sp::wideBufLayoutFromDims(128u, kSizeMax, 64u).ok);
  // maxTiles * maxTiles overflow
  assert(!af2msa16sp::wideBufLayoutFromDims(1u, 1u, size_t(1) << 32).ok);
  // bMaxElems * sizeof(float) overflow
  assert(!af2msa16sp::wideBufLayoutFromDims(1u, 8u, size_t(1) << 31).ok);
  // spMaskBytes overflow (rg4 * heads * maxTiles * 8)
  assert(!af2msa16sp::wideBufLayoutFromDims(size_t(1) << 30, size_t(1) << 30, 64u).ok);
  // totalBytes = spBufOffset + spBufBytes overflow (each individually fits near SIZE_MAX/2)
  assert(!af2msa16sp::wideBufLayoutFromDims(static_cast<size_t>(kMax), static_cast<size_t>(kMax), size_t(1) << 30).ok);

  // 5) maskSlotOffsetChecked / jointSlotIndex / jointNeedsPair / computeChainFloorMask
  {
    size_t off = 123u;
    assert(!af2msa16sp::maskSlotOffsetChecked(-1, 128, 0, 8, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(128, 128, 0, 8, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 0, 0, 8, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 1025, 0, 8, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 128, -1, 8, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 128, 8, 8, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 128, 0, 0, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 128, 0, 17, 0, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 128, 0, 8, -1, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(0, 128, 0, 8, 64, off));
    assert(!af2msa16sp::maskSlotOffsetChecked(kMax, kMax, kMax, kMax, kMax, off));
    assert(af2msa16sp::maskSlotOffset(kMin, kMin, kMin, kMin) == 0u);
    assert(af2msa16sp::maskSlotOffset(kMax, kMax, kMax, kMax) == 0u);
  }
  assert(af2msa16sp::jointSlotIndex(kMin, 0, false, false) == -1);
  assert(af2msa16sp::jointSlotIndex(kMax, 0, true, false) == -1);
  assert(af2msa16sp::jointSlotIndex(16, -1, false, false) == -1);
  assert(af2msa16sp::jointSlotIndex(16, 16, false, false) == -1);
  assert(af2msa16sp::jointSlotIndex(16, kMax, true, false) == -1);
  assert(!af2msa16sp::jointNeedsPair(kMin, 128, false));
  assert(!af2msa16sp::jointNeedsPair(kMax, 128, false));
  assert(!af2msa16sp::jointNeedsPair(17, kMin, false));
  assert(!af2msa16sp::jointNeedsPair(17, kMax, false));
  {
    int dummy = 1;
    assert(af2msa16sp::computeChainFloorMask(&dummy, kMin) == 0ull);
    assert(af2msa16sp::computeChainFloorMask(&dummy, -1) == 0ull);
    assert(af2msa16sp::computeChainFloorMask(&dummy, 0) == 0ull);
    assert(af2msa16sp::computeChainFloorMask(&dummy, 4097) == 0ull);
    assert(af2msa16sp::computeChainFloorMask(&dummy, kMax) == 0ull);
  }

  // 6) Policy / shape / pass / allocPrecondition / wideSelectorArgsValid with INT_MIN & INT_MAX
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(kMin, 512)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(kMax, 512)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, kMin)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, kMax)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, 512, kMin)));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, 512), 0, 4096, 128));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, 512), 900, 4097, 128));
  assert(!af2msa16sp::foldPolicyAllowed(validPolicy(1024, 512), 900, 4096, 0));

  assert(!af2msa16sp::callShapeEligible(kMainMsa, kMin, 1024, 1024, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, kMax, kMax, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, kMin, 8, 32, 256, 512, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 256, kMax, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 256, kMin, false, false));
  assert(!af2msa16sp::callShapeEligible(kMainMsa, 2, 1024, 1024, 8, 32, 256, 512, false, false, -1));

  assert(af2msa16sp::sparsePassLimit(kMin, -1) == 0);
  assert(af2msa16sp::sparsePassLimit(4, kMin) == 3);
  assert(af2msa16sp::sparsePassLimit(kMax, -1) == kMax - 1);
  assert(!af2msa16sp::passEligible(kMin, 4, -1, false, false));
  assert(!af2msa16sp::passEligible(kMax, 4, -1, false, false));

  assert(!af2msa16sp::allocPreconditionOk(false, 0, false, kMin, 8, true));
  assert(!af2msa16sp::allocPreconditionOk(false, 0, false, kMax, 8, true));
  assert(!af2msa16sp::allocPreconditionOk(false, 0, false, 512, kMax, true));
  assert(!af2msa16sp::allocPreconditionOk(false, kMin, false, 512, 8, true));

  // 7) wideSelectorArgsValid (mirrors seer::launchWide16MeanSelector overflow hardening)
  assert(af2msa16sp::wideSelectorArgsValid(true, true, 900, 128, 0, 904, 8, 900, 32, 8));
  assert(af2msa16sp::wideSelectorArgsValid(true, true, 900, 1024, 0, 904, 8, 900, 256, 8));
  assert(!af2msa16sp::wideSelectorArgsValid(false, true, 900, 128, 0, 904, 8, 900, 32, 8));
  assert(!af2msa16sp::wideSelectorArgsValid(true, true, 900, 128, 4, 904, 8, 900, 32, 8));      // rect chunkRow0 != 0
  assert(!af2msa16sp::wideSelectorArgsValid(true, true, kMax, 128, 0, kMax, 8, 900, 32, 8));    // n == INT_MAX
  assert(!af2msa16sp::wideSelectorArgsValid(true, true, 900, kMax, 0, 904, 8, 900, 1024, 8));   // rows == INT_MAX
  assert(!af2msa16sp::wideSelectorArgsValid(true, true, 900, 4097, 0, 904, 8, 900, 1024, 8));   // rows > MAX_ROWS
  assert(!af2msa16sp::wideSelectorArgsValid(true, false, 1024, 16, kMax, 1024, 8, 900, 256, 8)); // chunkRow0+rows overflow!
  assert(!af2msa16sp::wideSelectorArgsValid(true, false, 1024, 16, 1012, 1024, 8, 900, 256, 8)); // chunkRow0 > n - rows
  assert(af2msa16sp::wideSelectorArgsValid(true, false, 1024, 16, 1008, 1024, 8, 900, 256, 8));  // exact fit
  assert(!af2msa16sp::wideSelectorArgsValid(true, true, 900, 128, 0, 904, 8, 900, 1025, 8));    // maxRg4 > MAX_RG4
  assert(!af2msa16sp::wideSelectorArgsValid(true, true, 900, 128, 0, 904, 8, 900, 32, 17));     // maxH > MAX_HEADS
  std::printf("[PASS] 64-bit overflow, negative, INT_MIN/INT_MAX, and SIZE_MAX hardening\n");
}

static void testRectSizingAndChainFloor() {
  // Rectangular buffer sizing: bMax (128 KiB) + spBuf64 (64 B + rg4 * 8 * 64 * 8 B), zero qMean/kMean HBM
  const auto l512 = af2msa16sp::wideBufLayout(512, 8);
  assert(l512.ok && l512.rg4 == 128 && l512.heads == 8);
  assert(l512.bMaxBytes == 131072u);
  assert(l512.spBufOffset == 131072u);
  assert((l512.spBufOffset & 63u) == 0u);  // spBuf64 is 64-byte aligned
  assert(l512.spBufBytes == 64u + 128u * 8u * 64u * 8u);
  assert(l512.totalBytes == 655424u);

  const auto l516 = af2msa16sp::wideBufLayout(516, 8);
  assert(l516.ok && l516.rg4 == 129);
  assert(l516.totalBytes == 131072u + 64u + 129u * 4096u);

  const auto l128 = af2msa16sp::wideBufLayout(128, 8);
  assert(l128.ok && l128.rg4 == 32);
  assert(l128.totalBytes == 131072u + 64u + 32u * 4096u);

  const auto l129 = af2msa16sp::wideBufLayout(129, 8);
  assert(l129.ok && l129.rg4 == 33);
  assert(l129.totalBytes == 131072u + 64u + 33u * 4096u);

  const auto l4096 = af2msa16sp::wideBufLayout(4096, 8);
  assert(l4096.ok && l4096.rg4 == 1024);
  assert(l4096.totalBytes == 131072u + 64u + 1024u * 4096u);

  assert(!af2msa16sp::wideBufLayout(0, 8).ok);
  assert(!af2msa16sp::wideBufLayout(4097, 8).ok);
  assert(!af2msa16sp::wideBufLayout(512, 4).ok);
  assert(!af2msa16sp::wideBufLayout(512, 17).ok);

  // Rectangular spDiag never pins row0 >> 6 (bit 1 = 2u)
  assert((af2msa16sp::rectSpDiag(true) & 2u) == 0u);
  assert(af2msa16sp::rectSpDiag(true) == 0u);
  assert((af2msa16sp::rectSpDiag(false) & 2u) == 0u);
  assert(af2msa16sp::rectSpDiag(false) == 1u);

  // Chain floor mask
  assert(af2msa16sp::computeChainFloorMask(nullptr, 1000) == 0ull);
  {
    std::vector<int> mono(900, 1);
    assert(af2msa16sp::computeChainFloorMask(mono.data(), 900) == 0ull);
  }
  {
    // Chain 1: [0..899], Chain 2 (short peptide, 20 res): [900..919] spanning tile 14 (only partial)
    std::vector<int> asym(920, 1);
    for (int i = 900; i < 920; ++i) asym[i] = 2;
    const uint64_t fl = af2msa16sp::computeChainFloorMask(asym.data(), 920);
    assert(fl == (1ull << 14));
  }
  {
    // Short peptide straddling boundary between tile 1 and tile 2: [120..140)
    std::vector<int> asym(1000, 1);
    for (int i = 120; i < 140; ++i) asym[i] = 2;
    const uint64_t fl = af2msa16sp::computeChainFloorMask(asym.data(), 1000);
    assert(fl == ((1ull << 1) | (1ull << 2)));
  }
  {
    // L = 4096 boundary: short chain on tile 63
    std::vector<int> asym(4096, 1);
    for (int i = 4080; i < 4096; ++i) asym[i] = 2;
    const uint64_t fl = af2msa16sp::computeChainFloorMask(asym.data(), 4096);
    assert(fl == (1ull << 63));
  }
  std::printf("[PASS] rows != n sizing, alignment, rectSpDiag, and chainFloorMask\n");
}

static void testRectIndexingAndNonFiniteFallback() {
  struct Case { int n; int rows; bool expectNoRowDiagPin; };
  const Case cases[] = {
      {900, 128, true},   // n=900 (tiles=15, rem=3), MIN_ROWS=128
      {960, 129, true},   // tiles=15, ragged rows % 4 == 1 (odd rg4=33)
      {1056, 128, true},  // tiles=17, rem=1, LAST=32, even rg4=32 -> PAIR8=2
      {1056, 132, true},  // tiles=17, rem=1, LAST=32, odd rg4=33 -> no PAIR8
      {1024, 512, true},  // tiles=16, rem=0 -> SplitTail triples
      {1408, 256, true},  // tiles=22, rem=2 -> NOPAIR=1 -> two triples
      {900, 1024, true},  // rows > n!
      {2049, 132, true},  // tiles=33 (>32, PAIR_HF=true, odd rg4=33!)
  };

  for (const auto& c : cases) {
    const int n = c.n, rows = c.rows, heads = 8;
    const int tiles = af2msa16sp::tileCount(n);
    const int rg4 = af2msa16sp::rowGroupCount(rows);
    const int stride = ((n + 7) / 8) * 8;
    const size_t W = static_cast<size_t>(heads) * af2msa16sp::D_HEAD;

    // Construct strongly peaked bias on key tiles {0, 1, 2} so any spurious row0>>6 pin is detectable!
    std::vector<float> q(static_cast<size_t>(rows) * n * W, 0.05f);
    std::vector<float> k(static_cast<size_t>(rows) * n * W, 0.05f);
    std::vector<float> bias(static_cast<size_t>(heads) * n * stride, -20.0f);
    for (int h = 0; h < heads; ++h) {
      for (int qi = 0; qi < n; ++qi) {
        for (int ki = 0; ki < std::min(n, 192); ++ki) {
          bias[(static_cast<size_t>(h) * n + qi) * stride + ki] = 6.0f;
        }
      }
    }

    const uint64_t chainFloor = (1ull << 3);  // synthetic short chain in tile 3
    const float qScale = (1.0f / std::sqrt(32.0f)) * 1.4426950408889634f;
    auto res = runRefWideSelector(q, k, bias, n, rows, heads, chainFloor, qScale);
    const uint32_t* buf = res.spBuf();
    assert(buf[0] == af2msa16sp::JOINT_TAG);
    assert(buf[1] == 0u);  // rectRows -> spDiag == 0
    assert(buf[2] == static_cast<uint32_t>(tiles));
    assert(buf[3] == static_cast<uint32_t>(heads));
    assert(buf[4] == 0u);
    assert(buf[5] == static_cast<uint32_t>(rows));

    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
    const uint64_t expectedTail = (n & 63) ? (1ull << (tiles - 1)) : 0ull;
    const uint64_t expectedMask = (0x7ull | chainFloor | expectedTail) & fullM;

    const int qtp = (tiles + 3) / 4;
    const int nQuad = tiles - 3 * qtp;
    const bool p8Rem1 = ((tiles & 3) == 1) && (((n - 1) & 63) + 1 <= 32) && (rg4 >= 2) && ((rg4 & 1) == 0);

    for (int rg = 0; rg < rg4; ++rg) {
      const int row0 = rg * 4;
      for (int h = 0; h < heads; ++h) {
        for (int qi = 0; qi < nQuad; ++qi) {
          const uint64_t m = consumerGetItemMask(buf, n, rows, heads, qi * 4 * 64, row0, h, false, false);
          assert(m == expectedMask);
          // Verify MSA row index row0 >> 6 was NOT spuriously pinned as a residue tile!
          if (c.expectNoRowDiagPin) {
            const int bogusRt = row0 >> 6;
            if (bogusRt >= 4 && bogusRt < tiles - ((n & 63) ? 1 : 0)) {
              assert(((m >> bogusRt) & 1ull) == 0ull);
            }
          }
        }
        // Check triples (normal or SplitTail)
        if ((tiles & 3) == 0 && tiles >= 16) {
          for (int off : {0, 3, 6, 9}) {
            const int qt0 = tiles - 3 - off;
            const uint64_t m = consumerGetItemMask(buf, n, rows, heads, qt0 * 64, row0, h, true, false);
            assert(m == expectedMask);
          }
        } else if (p8Rem1) {
          const uint64_t mt = consumerGetItemMask(buf, n, rows, heads, (tiles - 5) * 64, row0, h, true, false);
          const uint64_t mp = consumerGetItemMask(buf, n, rows, heads, (tiles - 2) * 64, row0, h, false, true);
          assert(mt == expectedMask);
          assert(mp == expectedMask);
        } else {
          for (int ti = nQuad; ti < qtp; ++ti) {
            const int qt0 = nQuad * 4 + (ti - nQuad) * 3;
            const uint64_t m = consumerGetItemMask(buf, n, rows, heads, qt0 * 64, row0, h, true, false);
            assert(m == expectedMask);
          }
        }
      }
    }
  }

  // Non-finite fallback tests: Q NaN, K +Inf, Bias NaN -> all-ones mask (fullM)
  {
    const int n = 900, rows = 132, heads = 8;
    const int tiles = af2msa16sp::tileCount(n);
    const int stride = ((n + 7) / 8) * 8;
    const size_t W = static_cast<size_t>(heads) * af2msa16sp::D_HEAD;
    const uint64_t fullM = (1ull << tiles) - 1ull;
    const float qScale = (1.0f / std::sqrt(32.0f)) * 1.4426950408889634f;

    auto makeInputs = [&](std::vector<float>& q, std::vector<float>& k, std::vector<float>& bias) {
      q.assign(static_cast<size_t>(rows) * n * W, 0.05f);
      k.assign(static_cast<size_t>(rows) * n * W, 0.05f);
      bias.assign(static_cast<size_t>(heads) * n * stride, -20.0f);
      for (int h = 0; h < heads; ++h)
        for (int qi = 0; qi < n; ++qi)
          for (int ki = 0; ki < 192; ++ki) bias[(static_cast<size_t>(h) * n + qi) * stride + ki] = 6.0f;
    };

    // 1) NaN in Q on row 9 (rg=2), head 3 -> (rg=2, h=3) falls back dense, others stay sparse
    {
      std::vector<float> q, k, bias;
      makeInputs(q, k, bias);
      q[(static_cast<size_t>(9) * n + 64) * W + 3 * 32 + 5] = std::numeric_limits<float>::quiet_NaN();
      auto res = runRefWideSelector(q, k, bias, n, rows, heads, 0ull, qScale);
      assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, 8, 3, false, false) == fullM);
      assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, 8, 2, false, false) != fullM);
      assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, 0, 3, false, false) != fullM);
    }

    // 2) +Inf in K on row 129 (rg=32, odd last group of 4 with rows=132), head 7
    {
      std::vector<float> q, k, bias;
      makeInputs(q, k, bias);
      k[(static_cast<size_t>(129) * n + 128) * W + 7 * 32 + 0] = std::numeric_limits<float>::infinity();
      auto res = runRefWideSelector(q, k, bias, n, rows, heads, 0ull, qScale);
      assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, 128, 7, false, false) == fullM);
      assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, 128, 0, false, false) != fullM);
    }

    // 3) NaN in bias on head 5 -> all row groups for head 5 fall back dense, head 4 stays sparse
    {
      std::vector<float> q, k, bias;
      makeInputs(q, k, bias);
      bias[(static_cast<size_t>(5) * n + 10) * stride + 200] = std::numeric_limits<float>::quiet_NaN();
      auto res = runRefWideSelector(q, k, bias, n, rows, heads, 0ull, qScale);
      for (int rg = 0; rg < af2msa16sp::rowGroupCount(rows); ++rg) {
        assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, rg * 4, 5, false, false) == fullM);
        assert(consumerGetItemMask(res.spBuf(), n, rows, heads, 0, rg * 4, 4, false, false) != fullM);
      }
    }
  }
  std::printf("[PASS] rows != n producer/consumer indexing (incl. rows > n, ragged rg4) & non-finite fallback\n");
}

static void testCaptureRefusalAndMultiDevice() {
  // Capture refusal on cold allocation precondition
  assert(af2msa16sp::allocPreconditionOk(false, 0, false, 512, 8, true));
  assert(!af2msa16sp::allocPreconditionOk(true, 0, false, 512, 8, true));   // capturing -> refuse!
  assert(!af2msa16sp::allocPreconditionOk(false, -1, false, 512, 8, true)); // invalid dev
  assert(!af2msa16sp::allocPreconditionOk(false, 0, true, 512, 8, true));   // already allocated
  assert(!af2msa16sp::allocPreconditionOk(false, 0, false, 512, 8, false)); // no room (OOM)
  assert(!af2msa16sp::allocPreconditionOk(false, 0, false, 4097, 8, true)); // rows > MAX_ROWS

#if LF_AF2_MSA16_SP
#if LF_AF2_MSA16_SP_ENV
  setenv("AF2_MSA16_SP", "1", 1);
#endif
  const auto pol = validPolicy(1024, 512, 4);
  const auto lay = af2msa16sp::wideBufLayout(512, 8);
  assert(lay.ok);

  // Refusal when pre-allocation failed (hasPreallocBuf == false)
  assert(!af2msa16sp::foldBegin(pol, false, 0, lay.rg4, lay.heads, false, false));
  assert(!af2msa16sp::isFoldActive());
  assert(!af2msa16sp::canArmCall(0, 1024, 512, 8, false));

  // Refusal when maxRg4 < required rg4
  assert(!af2msa16sp::foldBegin(pol, true, 0, lay.rg4 - 1, lay.heads, true, true));

  // Normal activation on device 0
  assert(af2msa16sp::foldBegin(pol, true, 0, lay.rg4, lay.heads, true, true));
  assert(af2msa16sp::isFoldActive());
  assert(!af2msa16sp::isPassActive());
  assert(!af2msa16sp::canArmCall(0, 1024, 512, 8, true));  // pass not armed yet

  af2msa16sp::setPassActive(true);
  assert(af2msa16sp::canArmCall(0, 1024, 512, 8, true));
  assert(af2msa16sp::canArmCall(0, 900, 128, 8, true));
  assert(af2msa16sp::canArmCall(0, 1000, 256, 8, true));
  assert(!af2msa16sp::canArmCall(0, 1000, 64, 8, true));    // S=64 strictly rejected!
  assert(!af2msa16sp::canArmCall(0, 1024, 127, 8, true));   // below MIN_ROWS=128
  assert(!af2msa16sp::canArmCall(1, 1024, 512, 8, true));   // multi-device mismatch -> dense fallback!
  assert(!af2msa16sp::canArmCall(-1, 1024, 512, 8, true));  // invalid dev
  assert(!af2msa16sp::canArmCall(0, 1024, 512, 8, false));  // missing buffer -> no cold alloc!
  assert(!af2msa16sp::canArmCall(0, 1024, 516, 8, true));   // rg4=129 > allocated maxRg4=128
  assert(!af2msa16sp::canArmCall(0, 1024, 512, 4, true));   // wrong heads
  assert(!af2msa16sp::canArmCall(0, 899, 512, 8, true));    // below minN
  assert(!af2msa16sp::canArmCall(0, INT_MAX, 512, 8, true));
  assert(!af2msa16sp::canArmCall(0, 1024, INT_MAX, 8, true));

  af2msa16sp::foldReset();
  assert(!af2msa16sp::isFoldActive());
  assert(!af2msa16sp::isPassActive());
  assert(!af2msa16sp::canArmCall(0, 1024, 512, 8, true));
#endif
  std::printf("[PASS] graph-capture refusal, OOM fallback, and multi-device safety\n");
}

static void testReplayTraceAccounting() {
#if LF_AF2_MSA16_SP
#if LF_AF2_MSA16_SP_ENV
  setenv("AF2_MSA16_SP", "1", 1);
#endif
  constexpr int kMainBlks = 48;
  constexpr int kSkip = LF_AF2_MSA16_SP_SKIP_BLOCKS;
  constexpr uint64_t kPerPass = static_cast<uint64_t>(kMainBlks - kSkip);

  auto simFold = [&](int passes, int capturePass, bool captureSucceeds, bool triggerOverflow) -> uint64_t {
    const auto pol = validPolicy(1024, 512, passes);
    const auto lay = af2msa16sp::wideBufLayout(512, 8);
    assert(lay.ok);
    assert(af2msa16sp::foldBegin(pol, true, 0, lay.rg4, lay.heads, true, true));
    const int spEnd = af2msa16sp::sparsePassLimit(passes, -1);
    bool hasGraph = false;
    bool pvHaccOff = false;

    for (int attempt = 0; attempt < 2; ++attempt) {
      for (int pass = 0; pass < passes; ++pass) {
        const bool passSp = af2msa16sp::passEligible(pass, passes, -1, pvHaccOff, false);
        if (af2msa16sp::isPassActive() != passSp) {
          hasGraph = false;
          af2msa16sp::clearCaptured();
        }
        af2msa16sp::setPassActive(passSp);

        auto runBlocks = [&](bool capturing) {
          for (int blk = 0; blk < kMainBlks; ++blk) {
            const bool elig = af2msa16sp::isPassActive() &&
                              af2msa16sp::callShapeEligible(kMainMsa, blk, 1024, 1024, 8, 32, 256, 512, false, false);
            if (elig && af2msa16sp::canArmCall(0, 1024, 512, 8, true)) {
              af2msa16sp::recordLaunch(true, capturing);
            }
          }
          // Non-used launch (e.g. selector rejected) must never increment
          af2msa16sp::recordLaunch(false, capturing);
        };

        if (pass <= capturePass || !hasGraph) {
          runBlocks(false);
          int graphEnd = std::max(passes, 2);
          if (passSp) graphEnd = std::min(graphEnd, spEnd);
          if (pass == capturePass && pass + 1 < graphEnd && !hasGraph) {
            af2msa16sp::beginCapture();
            runBlocks(true);
            af2msa16sp::endCapture(captureSucceeds);
            hasGraph = captureSucceeds;
          }
        } else {
          af2msa16sp::recordReplay();
        }
      }
      if (triggerOverflow && attempt == 0) {
        pvHaccOff = true;
        hasGraph = false;
        af2msa16sp::resetCallsOnRetry();
        continue;
      }
      break;
    }
    const uint64_t total = af2msa16sp::executedCalls();
    af2msa16sp::foldReset();
    return total;
  };

  // Warm shape (capturePass=0): pass 0 eager + pass 1 replay + pass 2 replay + pass 3 dense
  assert(simFold(4, 0, true, false) == 3u * kPerPass);
  // Cold shape (capturePass=1): pass 0 eager + pass 1 eager + pass 2 replay + pass 3 dense
  assert(simFold(4, 1, true, false) == 3u * kPerPass);
  // Capture refused: passes 0, 1, 2 all eager + pass 3 dense (no double-count of discarded capture!)
  assert(simFold(4, 0, false, false) == 3u * kPerPass);
  // Two passes: pass 0 eager (no wasted capture!), pass 1 final dense
  assert(simFold(2, 0, true, false) == 1u * kPerPass);
  // Ten passes (R10): 9 sparse passes + 1 final dense
  assert(simFold(10, 0, true, false) == 9u * kPerPass);
  // Overflow retry: resets calls to 0 and runs dense
  assert(simFold(4, 0, true, true) == 0u);
  std::printf("[PASS] eager + CUDA-graph replay + refusal + retry trace accounting\n");
#else
  assert(af2msa16sp::executedCalls() == 0u);
  std::printf("[PASS] trace accounting disabled when LF_AF2_MSA16_SP=0\n");
#endif
}

static void testEnvAndCompileModes() {
#if LF_AF2_MSA16_SP
  const auto pol = validPolicy(1024, 512, 4);
  const auto lay = af2msa16sp::wideBufLayout(512, 8);
  assert(lay.ok);
#if LF_AF2_MSA16_SP_ENV
  // Default (unset) -> enabled=true, trace=LF_AF2_MSA16_SP_TRACE
  unsetenv("AF2_MSA16_SP");
  unsetenv("AF2_MSA16_SP_TRACE");
  assert(af2msa16sp::envEnabled());
  assert(af2msa16sp::envTraceEnabled() == (LF_AF2_MSA16_SP_TRACE != 0));
  assert(af2msa16sp::foldBegin(pol, true, 0, lay.rg4, lay.heads, true, true));
  af2msa16sp::foldReset();

  // AF2_MSA16_SP=0 disables at runtime
  setenv("AF2_MSA16_SP", "0", 1);
  assert(!af2msa16sp::envEnabled());
  assert(!af2msa16sp::foldBegin(pol, true, 0, lay.rg4, lay.heads, true, true));

  // AF2_MSA16_SP=1 re-enables at runtime
  setenv("AF2_MSA16_SP", "1", 1);
  assert(af2msa16sp::envEnabled());
  assert(af2msa16sp::foldBegin(pol, true, 0, lay.rg4, lay.heads, true, true));
  af2msa16sp::foldReset();

  // Malformed or out-of-int-range values fall back safely to default (1)
  for (const char* bad : {"bogus", "99999999999999999999999", "-99999999999999999999999", "2147483648"}) {
    setenv("AF2_MSA16_SP", bad, 1);
    assert(af2msa16sp::envEnabled());
  }

  // AF2_MSA16_SP_TRACE runtime toggle
  setenv("AF2_MSA16_SP_TRACE", "1", 1);
  assert(af2msa16sp::envTraceEnabled());
  setenv("AF2_MSA16_SP_TRACE", "0", 1);
  assert(!af2msa16sp::envTraceEnabled());
  unsetenv("AF2_MSA16_SP");
  unsetenv("AF2_MSA16_SP_TRACE");
  std::printf("[PASS] ENV=1 runtime AF2_MSA16_SP & AF2_MSA16_SP_TRACE toggles (incl. ERANGE fallback)\n");
#else
  // ENV=0: must ignore environment completely (0 std::getenv calls)
  setenv("AF2_MSA16_SP", "0", 1);
  setenv("AF2_MSA16_SP_TRACE", LF_AF2_MSA16_SP_TRACE ? "0" : "1", 1);
  assert(af2msa16sp::envEnabled());
  assert(af2msa16sp::envTraceEnabled() == (LF_AF2_MSA16_SP_TRACE != 0));
  assert(af2msa16sp::foldBegin(pol, true, 0, lay.rg4, lay.heads, true, true));
  af2msa16sp::foldReset();
  unsetenv("AF2_MSA16_SP");
  unsetenv("AF2_MSA16_SP_TRACE");
  std::printf("[PASS] ENV=0 ignores env vars (0 getenv calls) & respects LF_AF2_MSA16_SP_TRACE=%d\n",
              LF_AF2_MSA16_SP_TRACE);
#endif
#else
  assert(!af2msa16sp::envEnabled());
  assert(!af2msa16sp::envTraceEnabled());
  assert(!af2msa16sp::foldBegin(validPolicy(), true, 0, 128, 8, true, true));
  assert(!af2msa16sp::isFoldActive());
  assert(!af2msa16sp::isPassActive());
  assert(!af2msa16sp::canArmCall(0, 1024, 512, 8, true));
  assert(af2msa16sp::executedCalls() == 0u);
  std::printf("[PASS] LF_AF2_MSA16_SP=0 compiles cleanly to disabled no-ops\n");
#endif
}

}  // namespace

int main() {
  testEligibilityGates();
  testOverflowAndNegativeHardening();
  testRectSizingAndChainFloor();
  testRectIndexingAndNonFiniteFallback();
  testCaptureRefusalAndMultiDevice();
  testReplayTraceAccounting();
  testEnvAndCompileModes();
  std::printf("ALL af2_msa16_sp TESTS PASSED (SP=%d, ENV=%d, TRACE=%d)\n",
              LF_AF2_MSA16_SP, LF_AF2_MSA16_SP_ENV, LF_AF2_MSA16_SP_TRACE);
  return 0;
}
