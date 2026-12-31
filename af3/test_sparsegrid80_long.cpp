// Host C++17 unit test for Ampere sm_80 BK=16 sparsegrid80 long-sequence extension (N=4097..8192).
//
// Build & run (no GPU/nvcc required):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_SPARSE_GRID80_LONG=1 -DLF_SPARSE_GRID80_LONG_ENV=0 \
//       af3/test_sparsegrid80_long.cpp -o /tmp/test_sparsegrid80_long && /tmp/test_sparsegrid80_long
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_SPARSE_GRID80_LONG=0 -DLF_SPARSE_GRID80_LONG_ENV=0 \
//       af3/test_sparsegrid80_long.cpp -o /tmp/test_sparsegrid80_long_off && /tmp/test_sparsegrid80_long_off

#include "src/sparsegrid80_long_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

namespace sg = sparsegrid80;

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

constexpr float INV_LOG2E = 0.6931471805599453f;
constexpr float INV_T_PM  = 1.0f / 1.25f;

// Minimal IEEE-754 float <-> binary16 conversion for exact bit-level pad-mask testing.
uint16_t f32ToF16Bits(float x) {
  if (std::isnan(x)) return 0x7E00u;
  if (std::isinf(x)) return std::signbit(x) ? 0xFC00u : 0x7C00u;
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

float f16BitsToF32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      float v = std::ldexp((float)mant, -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

// Mirror of wide_topk_long_k's exact 32-step IEEE-754 order-preserving uint32 binary search.
std::vector<int> warpBsearchTopK(const std::vector<float>& scores, int nkKeep) {
  const int nkBlk = (int)scores.size();
  REQ(nkKeep > 0 && nkKeep < nkBlk && nkBlk <= sg::LONG_MAX_NK_BLK, "invalid warpBsearchTopK dims");
  std::vector<uint32_t> ord(nkBlk);
  uint32_t loKey = 0xFFFFFFFFu, hiKey = 0u;
  for (int i = 0; i < nkBlk; ++i) {
    ord[i] = sg::longScoreToOrderedU32(scores[i]);
    loKey = std::min(loKey, ord[i]);
    hiKey = std::max(hiKey, ord[i]);
  }
  uint32_t lo = loKey, hi = hiKey, thr = lo;
  int gtCnt = -1;
  for (int it = 0; it < 32; ++it) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    int cnt = 0;
    for (int i = 0; i < nkBlk; ++i) cnt += (ord[i] > mid) ? 1 : 0;
    if (cnt == nkKeep) {
      thr = mid;
      gtCnt = cnt;
      break;
    }
    if (cnt > nkKeep) lo = mid + 1u;
    else hi = mid;
    if (lo >= hi) {
      thr = lo;
      break;
    }
  }
  std::vector<int> out;
  out.reserve(nkKeep);
  if (gtCnt == nkKeep) {
    for (int i = 0; i < nkBlk; ++i) {
      if (ord[i] > thr) out.push_back(i);
    }
  } else {
    int gtTot = 0;
    for (int i = 0; i < nkBlk; ++i) gtTot += (ord[i] > thr) ? 1 : 0;
    const int eqNeed = nkKeep - gtTot;
    int eqTaken = 0;
    for (int i = 0; i < nkBlk; ++i) {
      if (ord[i] > thr) {
        out.push_back(i);
      } else if (ord[i] == thr && eqTaken < eqNeed) {
        out.push_back(i);
        ++eqTaken;
      }
    }
  }
  return out;
}

// Reference sort oracle matching (ordered_key DESC, block_index ASC) then output sorted ASC.
std::vector<int> sortOracleTopK(const std::vector<float>& scores, int nkKeep) {
  const int nkBlk = (int)scores.size();
  std::vector<int> idx(nkBlk);
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    const uint32_t oa = sg::longScoreToOrderedU32(scores[a]);
    const uint32_t ob = sg::longScoreToOrderedU32(scores[b]);
    if (oa != ob) return oa > ob;
    return a < b;
  });
  idx.resize(nkKeep);
  std::sort(idx.begin(), idx.end());
  return idx;
}

// Mirror of wide_agg_bias_long_k for a single (head, qb) tile window [q0, q1) (rows shifted by -q0).
void aggBiasLongWindowHost(const std::vector<float>& biasLocal, int qRows, int n, int stride,
                           std::vector<float>& bLse, std::vector<float>& bMean, std::vector<float>& bPmass) {
  const int nkBlk = sg::longNkBlk(n);
  bLse.resize(nkBlk);
  bMean.resize(nkBlk);
  bPmass.resize(nkBlk);
  std::vector<float> sLseT(nkBlk);

  float gmax = -1e30f;
  for (int kb = 0; kb < nkBlk; ++kb) {
    const int k0 = kb * sg::LONG_BK;
    const int k1 = std::min(n, k0 + sg::LONG_BK);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    bool anyNanOrPosInf = false;
    for (int q = 0; q < qRows; ++q) {
      for (int k = k0; k < k1; ++k) {
        const float v = biasLocal[(size_t)q * stride + k] * INV_LOG2E;
        if (!(v <= 65504.f)) anyNanOrPosInf = true;
        if (v > mx) mx = v;
        sum += v;
        ++cnt;
      }
    }
    float lse = 0.0f, mean = 0.0f;
    if (anyNanOrPosInf) {
      lse = std::numeric_limits<float>::quiet_NaN();
      mean = std::numeric_limits<float>::quiet_NaN();
    } else {
      float esum = 0.0f;
      for (int q = 0; q < qRows; ++q) {
        for (int k = k0; k < k1; ++k) {
          const float v = biasLocal[(size_t)q * stride + k] * INV_LOG2E;
          esum += std::exp(v - mx);
        }
      }
      lse = mx + std::log(esum / (float)std::max(cnt, 1) + 1e-12f);
      mean = sum / (float)std::max(cnt, 1);
    }
    bLse[kb] = lse;
    bMean[kb] = mean;
    const float lt = lse * INV_T_PM;
    sLseT[kb] = lt;
    if (std::isfinite(lt) && lt > gmax) gmax = lt;
  }

  float gsum = 1e-12f;
  for (int kb = 0; kb < nkBlk; ++kb) {
    if (std::isfinite(sLseT[kb])) {
      sLseT[kb] = std::exp(sLseT[kb] - gmax);
      gsum += sLseT[kb];
    }
  }
  for (int kb = 0; kb < nkBlk; ++kb) {
    bPmass[kb] = sLseT[kb] / gsum;
  }
}

void testConstantsAndCompileFlags() {
  static_assert(sg::LONG_QB == 32, "LONG_QB must be 32");
  static_assert(sg::LONG_BK == 16, "LONG_BK must be 16");
  static_assert(sg::LONG_RB == 8, "LONG_RB must be 8");
  static_assert(sg::LONG_HEADS == 4, "LONG_HEADS must be 4");
  static_assert(sg::LONG_D_HEAD == 32, "LONG_D_HEAD must be 32");
  static_assert(sg::LONG_MAX_NK_BLK == 512, "LONG_MAX_NK_BLK must stay 512");
  static_assert(sg::LONG_SHORT_MAX_N == 4096, "N<=4096 boundary");
  static_assert(sg::LONG_MIN_N == 4097, "LONG_MIN_N must be 4097");
  static_assert(sg::LONG_MAX_N == 8192, "LONG_MAX_N must be 8192");
  static_assert(sg::LONG_BK_SLAB == 64 && sg::LONG_BLKS_PER_SLAB == 4, "4 BK=16 blocks per 64-key slab");
  static_assert(sg::LONG_SMEM_BYTES == 40960, "zero SMEM growth (40 KB)");

#if !LF_SPARSE_GRID80_LONG
  REQ(!sg::wideLongEnvEnabled(), "wideLongEnvEnabled must be false when LF_SPARSE_GRID80_LONG=0");
#elif !LF_SPARSE_GRID80_LONG_ENV
  REQ(sg::wideLongEnvEnabled(), "wideLongEnvEnabled must be true when LONG=1 and LONG_ENV=0");
#endif
}

void testDispatchGating() {
  const char* goodPre = "trunk.pairformerBlocks.2.pairAttention1";
  const char* goodCol = "trunk.pairformerBlocks.47.pairAttention2";
  const char* goodConf = "confidence.blocks.2.pairAttention1";
  const char* ddeConf = "ddeConfidence.blocks.3.pairAttention1";
  const char* earlyPf0 = "trunk.pairformerBlocks.0.pairAttention1";
  const char* earlyPf1 = "trunk.pairformerBlocks.1.pairAttention2";
  const char* earlyMsa0 = "trunk.msaBlocks.0.pairAttention1";
  const char* earlyConf1 = "confidence.blocks.1.pairAttention1";

  // N <= 4096 must ALWAYS be false (N <= 4096 untouched!).
  for (int n : {1, 256, 600, 1536, 2048, 4095, 4096}) {
    REQ(!sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, 32, 8, goodPre),
        "N <= 4096 must never enter long path");
    REQ(!sg::eligibleWideLongState(true, true, false, 2, 80, n, 4, 32, 8, goodPre),
        "N <= 4096 must never enter adaptive long path");
  }

  // N > 8192 must ALWAYS be false.
  for (int n : {8193, 8200, 10000, 16384}) {
    REQ(!sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, 32, 8, goodPre),
        "N > 8192 must be rejected");
  }

  // N in 4097..8192: true iff LF_SPARSE_GRID80_LONG == 1 and all gates pass.
  const bool expectOn = (LF_SPARSE_GRID80_LONG != 0);
  for (int n : {4097, 4104, 4105, 4224, 5120, 6144, 8191, 8192}) {
    REQ(sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, 32, 1, goodPre) == expectOn,
        "N=4097..8192 fixed dispatch gate mismatch");
    REQ(sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, 32, 256, goodCol) == expectOn,
        "N=4097..8192 col dispatch gate mismatch");
    REQ(sg::eligibleWideLongState(true, true, false, 2, 80, n, 4, 32, 64, goodConf) == expectOn,
        "N=4097..8192 adaptive dispatch gate mismatch");

    // --spatt off / --approx < 2 (longOn == false): MUST be false!
    REQ(!sg::eligibleWideLongState(false, false, false, 2, 80, n, 4, 32, 8, goodPre),
        "spatt off / approx < 2 must be rejected");
    REQ(!sg::eligibleWideLongState(false, true, false, 2, 80, n, 4, 32, 8, goodPre),
        "spatt off adaptive must be rejected");

    // Non-sm_80 cards MUST be false.
    for (int cc : {70, 75, 86, 89, 90, 100, 120, 121}) {
      REQ(!sg::eligibleWideLongState(true, false, false, 2, cc, n, 4, 32, 8, goodPre),
          "non-sm_80 compute capability must be rejected");
    }

    // Non-H=4 MUST be false.
    for (int h : {0, 1, 2, 3, 5, 8, 10, 12, 16}) {
      REQ(!sg::eligibleWideLongState(true, false, false, 2, 80, n, h, 32, 8, goodPre),
          "non-H=4 must be rejected");
    }

    // Non-D=32 MUST be false.
    for (int d : {16, 24, 64, 128}) {
      REQ(!sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, d, 8, goodPre),
          "non-D=32 must be rejected");
    }

    // rows == 0 MUST be false.
    REQ(!sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, 32, 0, goodPre),
        "rows == 0 must be rejected");

    // Early blocks MUST be kept dense.
    for (const char* early : {earlyPf0, earlyPf1, earlyMsa0, earlyConf1}) {
      REQ(!sg::eligibleWideLongState(true, false, false, 2, 80, n, 4, 32, 8, early),
          "early block must stay dense");
    }

    // Adaptive skipConf gate.
    REQ(!sg::eligibleWideLongState(true, true, true, 2, 80, n, 4, 32, 8, goodConf),
        "skipConf must reject confidence.* in adaptive mode");
    REQ(!sg::eligibleWideLongState(true, true, true, 2, 80, n, 4, 32, 8, ddeConf),
        "skipConf must reject ddeConfidence.* in adaptive mode");
  }
}

void testWorkspaceSizingAndStrideBounds() {
  const std::array<int, 11> testNs = {4097, 4104, 4105, 4111, 4112, 4113, 4224, 5120, 6144, 8191, 8192};
  const std::array<size_t, 12> testRows = {1, 2, 3, 7, 8, 9, 16, 32, 64, 128, 256, 512};

  for (int n : testNs) {
    const int nqBlk = sg::longNqBlk(n);
    const int nkBlk = sg::longNkBlk(n);
    REQ(nkBlk >= 257 && nkBlk <= sg::LONG_MAX_NK_BLK, "nkBlk out of 257..512 range");
    REQ(2 * nqBlk >= nkBlk, "2 * nqBlk must cover all nkBlk key blocks");

    // gridBiasStride(n) on Ampere aligns to 8 halfs.
    const int ampStride = ((n + 7) / 8) * 8;
    REQ(sg::longStrideOk(n, ampStride), "Ampere gridBiasStride(n) must be accepted");
    REQ(sg::longStrideOk(n, ((n + 15) / 16) * 16), "16-aligned stride must be accepted");
    REQ(!sg::longStrideOk(n, ampStride - 8), "stride < ceil8(N) must be rejected");
    REQ(!sg::longStrideOk(n, ampStride + 4), "non-multiple-of-8 stride must be rejected");

    // Fixed-K layouts for all supported K in {64, 128, 192, 256, 384, 512}.
    for (int nkKeep : {4, 8, 12, 16, 24, 32}) {
      const size_t fixedB = sg::fixedBytesWideLong(n, sg::LONG_HEADS, nkKeep, false);
      const size_t perRowB = sg::bytesPerRowWideLong(n, sg::LONG_HEADS, nkKeep, false);
      for (size_t rows : testRows) {
        const sg::MetaLayout m = sg::layoutWideLongFor(n, rows, sg::LONG_HEADS, nkKeep);
        const size_t G = (rows + sg::LONG_RB - 1) / sg::LONG_RB;
        const size_t H = sg::LONG_HEADS;
        REQ((m.offQblk & 15u) == 0 && (m.offQrad & 15u) == 0 &&
            (m.offKblk & 15u) == 0 && (m.offKrad & 15u) == 0 &&
            (m.offBlse & 15u) == 0 && (m.offBmean & 15u) == 0 &&
            (m.offBpm & 15u) == 0 && (m.offBidx & 15u) == 0 &&
            (m.totalBytes & 15u) == 0, "all fixed layout offsets must be 16B aligned");
        REQ(m.offQblk + G * H * nqBlk * sg::LONG_D_HEAD * sizeof(float) <= m.offQrad, "Qblk overlap");
        REQ(m.offQrad + G * H * nqBlk * sizeof(float) <= m.offKblk, "Qrad overlap");
        REQ(m.offKblk + G * H * nkBlk * sg::LONG_D_HEAD * sizeof(float) <= m.offKrad, "Kblk overlap");
        REQ(m.offKrad + G * H * nkBlk * sizeof(float) <= m.offBlse, "Krad overlap");
        REQ(m.offBlse + H * nqBlk * nkBlk * sizeof(float) <= m.offBmean, "Blse overlap");
        REQ(m.offBmean + H * nqBlk * nkBlk * sizeof(float) <= m.offBpm, "Bmean overlap");
        REQ(m.offBpm + H * nqBlk * nkBlk * sizeof(float) <= m.offBidx, "Bpm overlap");
        REQ(m.offBidx + G * H * nqBlk * (size_t)nkKeep * sizeof(int32_t) <= m.totalBytes, "Bidx overflow");
        REQ(m.totalBytes <= fixedB + rows * perRowB, "fixed workspace exceeds planner budget");
      }
    }

    // Adaptive-K layout.
    const size_t adaptFixedB = sg::fixedBytesWideLong(n, sg::LONG_HEADS, sg::LONG_ADAPT_MAX_NK, true);
    const size_t adaptPerRowB = sg::bytesPerRowWideLong(n, sg::LONG_HEADS, sg::LONG_ADAPT_MAX_NK, true);
    for (size_t rows : testRows) {
      const sg::MetaLayout m = sg::layoutWideAdaptLong(n, rows, sg::LONG_HEADS);
      const size_t G = (rows + sg::LONG_RB - 1) / sg::LONG_RB;
      const size_t H = sg::LONG_HEADS;
      REQ((m.offQblk & 15u) == 0 && (m.offQrad & 15u) == 0 &&
          (m.offKblk & 15u) == 0 && (m.offKrad & 15u) == 0 &&
          (m.offBlse & 15u) == 0 && (m.offBmean & 15u) == 0 &&
          (m.offBpm & 15u) == 0 && (m.offBidx & 15u) == 0 &&
          (m.totalBytes & 15u) == 0, "all adaptive layout offsets must be 16B aligned");
      REQ(m.offQblk + G * H * nqBlk * (2 * sg::LONG_D_HEAD) * sizeof(uint16_t) <= m.offQrad, "adapt Qenv overlap");
      REQ(m.offQrad + G * H * nqBlk * sizeof(uint8_t) <= m.offKblk, "adapt Qbad overlap");
      REQ(m.offKblk + G * H * nkBlk * (2 * sg::LONG_D_HEAD) * sizeof(uint16_t) <= m.offKrad, "adapt Kenv overlap");
      REQ(m.offKrad + G * H * nkBlk * sizeof(uint8_t) <= m.offBlse, "adapt Kbad overlap");
      REQ(m.offBlse + H * nqBlk * nkBlk * sizeof(float) <= m.offBmean, "adapt Bqavg overlap");
      REQ(m.offBmean + H * nqBlk * nkBlk * sizeof(float) <= m.offBpm, "adapt Bqmax overlap");
      REQ(m.offBpm + G * H * nqBlk * sizeof(uint8_t) <= m.offBidx, "adapt BlkCnt overlap");
      REQ(m.offBidx + G * H * nqBlk * (size_t)sg::LONG_ADAPT_MAX_NK * sizeof(int32_t) <= m.totalBytes, "adapt Bidx overflow");
      REQ(m.totalBytes <= adaptFixedB + rows * adaptPerRowB, "adaptive workspace exceeds planner budget");
    }
  }

  // Exhaustive OOB safety proof across EVERY N in 4097..8192 for cp.async 8-key bias chunks!
  for (int n = sg::LONG_MIN_N; n <= sg::LONG_MAX_N; ++n) {
    const int nkBlk = sg::longNkBlk(n);
    const int minStride = sg::longMinBiasStride(n);
    REQ(nkBlk <= sg::LONG_MAX_NK_BLK, "nkBlk exceeds 512");
    REQ(sg::longStrideOk(n, minStride), "minStride must pass longStrideOk");
    for (int kb = 0; kb < nkBlk; ++kb) {
      for (int sub8 = 0; sub8 < 2; ++sub8) {
        const int physK0 = sg::longSlabKeyPhys(kb, sub8, 0);
        REQ((physK0 & 7) == 0, "cp.async bias chunk must be 16B aligned");
        const bool kbOk = (physK0 < n);
        if (kbOk) {
          REQ(physK0 + 8 <= minStride, "live cp.async bias chunk exceeds minStride");
        } else {
          // Every key in this sub-block is >= n and must be masked out.
          for (int j = 0; j < 8; ++j) {
            REQ(!sg::longIsKeyLive(kb, sub8 * 8 + j, n), "skipped sub-block contained a live key");
          }
        }
      }
    }
  }
}

void testFourWarpPoolerReduction() {
  // Verify 4-warp -> 2-pair (BK=16) reduction matches direct ground-truth BK=16 pooling
  // across partial tail lengths and partial row groups.
  for (int n : {4097, 4104, 4105, 4112, 4113, 4224, 5120, 8191, 8192}) {
    const int nqBlk = sg::longNqBlk(n);
    const int nkBlk = sg::longNkBlk(n);
    const int lastQb = nqBlk - 1;
    for (int rows : {1, 2, 5, 8, 9}) {
      const int G = (rows + sg::LONG_RB - 1) / sg::LONG_RB;
      const int g = G - 1;
      const int b0 = g * sg::LONG_RB;
      const int b1 = std::min(rows, b0 + sg::LONG_RB);
      const int nRows = (b1 - b0 + 1) >> 1;

      auto synthQ = [](int b, int k, int d) {
        return std::sin(0.013f * (b + 1) + 0.007f * k + 0.11f * d);
      };
      auto synthK = [](int b, int k, int d) {
        return std::cos(0.019f * (b + 1) - 0.005f * k + 0.07f * d);
      };

      // Simulate 4-warp partial sums in lastQb.
      std::array<std::array<float, 32>, 4> sQsum{}, sKsum{};
      std::array<float, 4> sKwsum{};
      std::array<int, 4> sCnt{};
      for (int w = 0; w < 4; ++w) {
        const int tokBase = lastQb * sg::LONG_QB + w * 8;
        const int nTok = (tokBase < n) ? std::min(8, n - tokBase) : 0;
        sCnt[w] = nRows * nTok;
        for (int r = 0; r < nRows; ++r) {
          const int b = b0 + r * 2;
          for (int t = 0; t < nTok; ++t) {
            const int k = tokBase + t;
            float n2 = 0.0f;
            std::array<float, 32> kv{};
            for (int d = 0; d < 32; ++d) {
              sQsum[w][d] += synthQ(b, k, d);
              kv[d] = synthK(b, k, d);
              n2 += kv[d] * kv[d];
            }
            const float wt = std::sqrt(n2 + 1e-8f);
            sKwsum[w] += wt;
            for (int d = 0; d < 32; ++d) sKsum[w][d] += kv[d] * wt;
          }
        }
      }

      // Check each of the 2 BK=16 K-blocks in lastQb against direct ground truth.
      for (int p = 0; p < 2; ++p) {
        const int kb = lastQb * 2 + p;
        if (kb >= nkBlk) {
          REQ(sCnt[2 * p] + sCnt[2 * p + 1] == 0, "out-of-range K-block had nonzero samples");
          continue;
        }
        const int k0 = kb * sg::LONG_BK;
        const int k1 = std::min(n, k0 + sg::LONG_BK);
        std::array<float, 32> refAcc{};
        float refWsum = 0.0f;
        int refCnt = 0;
        for (int r = 0; r < nRows; ++r) {
          const int b = b0 + r * 2;
          for (int k = k0; k < k1; ++k) {
            float n2 = 0.0f;
            std::array<float, 32> kv{};
            for (int d = 0; d < 32; ++d) {
              kv[d] = synthK(b, k, d);
              n2 += kv[d] * kv[d];
            }
            const float wt = std::sqrt(n2 + 1e-8f);
            refWsum += wt;
            for (int d = 0; d < 32; ++d) refAcc[d] += kv[d] * wt;
            ++refCnt;
          }
        }
        REQ(sCnt[2 * p] + sCnt[2 * p + 1] == refCnt, "BK=16 sample count mismatch");
        const float pairW = sKwsum[2 * p] + sKwsum[2 * p + 1];
        for (int d = 0; d < 32; ++d) {
          const float got = (sKsum[2 * p][d] + sKsum[2 * p + 1][d]) / pairW;
          const float ref = refAcc[d] / refWsum;
          REQ(std::abs(got - ref) < 1e-5f, "BK=16 K mean mismatch");
        }
      }
    }
  }
}

void testBiasAggAndTopKSelection() {
  // 1. Verify BK=16 bias aggregation ignores NaN-poisoned pad columns [N, stride)
  //    and selects exact top-K blocks for N in {4097, 4104, 4105, 4224, 5120, 8191, 8192}.
  for (int n : {4097, 4104, 4105, 4224, 5120, 8191, 8192}) {
    const int nkBlk = sg::longNkBlk(n);
    const int nqBlk = sg::longNqBlk(n);
    const int stride = sg::longMinBiasStride(n);
    const int lastQb = nqBlk - 1;
    const int q0 = lastQb * sg::LONG_QB;
    const int q1 = std::min(n, q0 + sg::LONG_QB);
    const int nkKeep = sg::LONG_NK_KEEP;

    // Allocate ONLY the slice [q0, q1) x stride (shifted to local rows for speed).
    std::vector<float> biasLocal((size_t)(q1 - q0) * stride, -16.0f);
    // Poison every pad column k in [n, stride) with quiet NaN!
    for (int q = 0; q < q1 - q0; ++q) {
      for (int k = n; k < stride; ++k) {
        biasLocal[(size_t)q * stride + k] = std::numeric_limits<float>::quiet_NaN();
      }
    }
    // Choose nkKeep target blocks INCLUDING the partial tail block nkBlk - 1.
    std::vector<int> expected;
    for (int i = 0; i < nkKeep - 1; ++i) expected.push_back((i * 13 + 5) % (nkBlk - 1));
    std::sort(expected.begin(), expected.end());
    expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
    int fill = 0;
    while ((int)expected.size() < nkKeep - 1) {
      if (std::find(expected.begin(), expected.end(), fill) == expected.end()) expected.push_back(fill);
      ++fill;
    }
    expected.push_back(nkBlk - 1);
    std::sort(expected.begin(), expected.end());

    for (int kb : expected) {
      const int k0 = kb * sg::LONG_BK;
      const int k1 = std::min(n, k0 + sg::LONG_BK);
      for (int q = 0; q < q1 - q0; ++q) {
        for (int k = k0; k < k1; ++k) {
          biasLocal[(size_t)q * stride + k] = 2.0f + 0.01f * (float)(k & 15);
        }
      }
    }

    std::vector<float> bLse, bMean, bPmass;
    aggBiasLongWindowHost(biasLocal, q1 - q0, n, stride, bLse, bMean, bPmass);
    for (int kb = 0; kb < nkBlk; ++kb) {
      REQ(std::isfinite(bLse[kb]) && std::isfinite(bMean[kb]) && std::isfinite(bPmass[kb]),
          "pad NaN leaked into live BK=16 bias aggregation!");
    }

    std::vector<float> scores(nkBlk);
    for (int kb = 0; kb < nkBlk; ++kb) {
      scores[kb] = sg::longComputeScore(0.0f, 0.0f, 0.0f, 0.1767767f, bLse[kb], bMean[kb], bPmass[kb]);
      REQ(std::isfinite(scores[kb]), "finite live inputs produced non-finite score");
    }
    const auto got = warpBsearchTopK(scores, nkKeep);
    const auto ref = sortOracleTopK(scores, nkKeep);
    REQ(got == expected, "BK=16 selector missed expected blocks (incl. tail)");
    REQ(got == ref, "warpBsearchTopK diverged from sort oracle");

    // Verify a single live NaN inside an unselected BK=16 block does NOT poison other blocks' b_pmass
    // AND forces that block to be selected by warpBsearchTopK.
    int poisonedKb = 0;
    while (std::find(expected.begin(), expected.end(), poisonedKb) != expected.end()) ++poisonedKb;
    biasLocal[(size_t)0 * stride + poisonedKb * sg::LONG_BK] = std::numeric_limits<float>::quiet_NaN();
    aggBiasLongWindowHost(biasLocal, q1 - q0, n, stride, bLse, bMean, bPmass);
    REQ(std::isnan(bLse[poisonedKb]) && std::isnan(bMean[poisonedKb]), "live NaN block must produce NaN");
    for (int kb = 0; kb < nkBlk; ++kb) {
      if (kb != poisonedKb) REQ(std::isfinite(bPmass[kb]), "live NaN poisoned other blocks' b_pmass");
      scores[kb] = sg::longComputeScore(0.0f, 0.0f, 0.0f, 0.1767767f, bLse[kb], bMean[kb], bPmass[kb]);
    }
    const auto gotPoison = warpBsearchTopK(scores, nkKeep);
    REQ(std::find(gotPoison.begin(), gotPoison.end(), poisonedKb) != gotPoison.end(),
        "live NaN bias block was not prioritized into Top-K");
  }

  // 2. Test live NaN / +Inf / -0.0f / ties across cutoff in Top-K warp binary search.
  {
    const int nkBlk = 512;
    const int nkKeep = 16;

    // 2a. All equal scores -> must pick indices 0..15 in ascending order.
    std::vector<float> equalScores(nkBlk, -0.0f);
    equalScores[0] = +0.0f;
    const auto gotEq = warpBsearchTopK(equalScores, nkKeep);
    REQ((int)gotEq.size() == nkKeep, "equal scores wrong count");
    for (int i = 0; i < nkKeep; ++i) REQ(gotEq[i] == i, "equal scores tie-break failed");

    // 2b. Ties straddling cutoff: 5 strictly larger, 20 tied at cutoff, rest smaller.
    std::vector<float> tieScores(nkBlk, -5.0f);
    for (int i : {10, 50, 200, 350, 511}) tieScores[i] = 10.0f;
    for (int i = 100; i < 120; ++i) tieScores[i] = 3.0f;
    const auto gotTie = warpBsearchTopK(tieScores, nkKeep);
    const auto refTie = sortOracleTopK(tieScores, nkKeep);
    REQ(gotTie == refTie, "cutoff tie-break mismatch vs oracle");
    REQ(std::is_sorted(gotTie.begin(), gotTie.end()), "indices not ascending");

    // 2c. Live NaN in b_mean or score MUST prioritize that block to +Inf so it is selected!
    std::vector<float> nanScores(nkBlk, 1.0f);
    nanScores[413] = sg::longComputeScore(0.0f, 0.0f, 0.0f, 1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f);
    REQ(std::isnan(nanScores[413]), "b_mean NaN was dropped by longComputeScore");
    nanScores[511] = std::numeric_limits<float>::infinity();
    const auto gotNan = warpBsearchTopK(nanScores, nkKeep);
    const auto refNan = sortOracleTopK(nanScores, nkKeep);
    REQ(gotNan == refNan, "NaN/+Inf priority mismatch");
    REQ(std::find(gotNan.begin(), gotNan.end(), 413) != gotNan.end(), "NaN block not selected");
    REQ(std::find(gotNan.begin(), gotNan.end(), 511) != gotNan.end(), "+Inf block not selected");

    // 2d. Deterministic pseudo-random stress test across NK_BLK in {257, 320, 511, 512}.
    uint32_t rng = 0x12345678u;
    auto nextF = [&]() -> float {
      rng = rng * 1664525u + 1013904223u;
      return ((float)(int32_t)(rng >> 8) / 8388608.0f) * 20.0f;
    };
    for (int nb : {257, 320, 511, 512}) {
      for (int kk : {4, 8, 12, 16, 24, 32}) {
        std::vector<float> sc(nb);
        for (int i = 0; i < nb; ++i) sc[i] = nextF();
        const auto g = warpBsearchTopK(sc, kk);
        const auto r = sortOracleTopK(sc, kk);
        REQ(g == r, "random stress warpBsearchTopK mismatch");
      }
    }
  }
}

void testAdaptiveTierSelection() {
  const float tau128 = 0.700f;
  const float tau192 = 0.800f;
  const float tauDense = 0.450f;
  const float logGap = std::log(0.350f);  // -1.0498221f

  // Tier 0: K=256 (16 BK=16 blocks) when cov16 >= 0.70 and no buried peak > 0.35.
  REQ(sg::longAdaptChooseTier(320, 0.75f, 0.88f, 0.95f, -2.0f, -3.0f, -4.0f, tau128, tau192, tauDense, logGap) == 16,
      "expected K256 (16 blocks)");

  // Buried peak > 0.35 at K256 -> bumps to K384 (24 blocks) if cov24 >= 0.80 and u24 <= logGap.
  REQ(sg::longAdaptChooseTier(320, 0.85f, 0.90f, 0.96f, -0.5f, -2.0f, -3.0f, tau128, tau192, tauDense, logGap) == 24,
      "expected buried peak bump to K384 (24 blocks)");

  // Low cov16 and cov24, decent cov32 >= 0.45 -> K512 (32 blocks).
  REQ(sg::longAdaptChooseTier(320, 0.40f, 0.60f, 0.70f, -2.0f, -2.0f, -2.0f, tau128, tau192, tauDense, logGap) == 32,
      "expected K512 (32 blocks)");

  // Flat/diffuse tile (cov32 < 0.45) -> DENSE (0).
  REQ(sg::longAdaptChooseTier(320, 0.15f, 0.25f, 0.35f, -2.0f, -2.0f, -2.0f, tau128, tau192, tauDense, logGap) == 0,
      "expected diffuse tile promotion to DENSE (0)");

  // Buried peak still > 0.35 even after K512 -> DENSE (0).
  REQ(sg::longAdaptChooseTier(320, 0.50f, 0.65f, 0.75f, -0.2f, -0.2f, -0.2f, tau128, tau192, tauDense, logGap) == 0,
      "expected persistent buried peak promotion to DENSE (0)");

  // Edge case: nkBlk <= 16 -> DENSE (0).
  REQ(sg::longAdaptChooseTier(16, 1.0f, 1.0f, 1.0f, -10.0f, -10.0f, -10.0f, tau128, tau192, tauDense, logGap) == 0,
      "expected nkBlk <= 16 promotion to DENSE (0)");
}

void testExactTailKeyMaskingAndAttention() {
  // Specifically includes N=4104 where (N & 7) == 0 BUT (N & 15) == 8!
  const std::array<int, 10> testNs = {4097, 4104, 4105, 4111, 4112, 4113, 4224, 5120, 8191, 8192};

  for (int n : testNs) {
    const int nkBlk = sg::longNkBlk(n);
    const int tailKb = nkBlk - 1;
    const int tailStart = tailKb * sg::LONG_BK;
    const int liveTail = sg::longBlockLiveKeys(tailKb, n);
    REQ(liveTail == n - tailStart && liveTail >= 1 && liveTail <= sg::LONG_BK, "wrong liveTail count");
    const bool expectPartial = ((n & 15) != 0);
    REQ(expectPartial == (liveTail < sg::LONG_BK), "(n & 15) != 0 must exactly characterize partial BK=16 tail");

    // Verify bit-level half2 pad masking across all 8 pairs of the last BK=16 block,
    // with NaN (0x7E00) placed in every pad key >= n and finite 1.0 (0x3C00) in every live key < n.
    const uint16_t f16One = f32ToF16Bits(1.0f);
    const uint16_t f16Nan = 0x7E00u;
    const uint16_t f16NegInf = 0xFC00u;
    for (int sub8 = 0; sub8 < 2; ++sub8) {
      for (int tig = 0; tig < 4; ++tig) {
        const int phys0 = sg::longSlabKeyPhys(tailKb, sub8, tig * 2);
        const uint16_t loIn = (phys0 < n) ? f16One : f16Nan;
        const uint16_t hiIn = (phys0 + 1 < n) ? f16One : f16Nan;
        const uint32_t packedIn = (uint32_t)loIn | ((uint32_t)hiIn << 16);
        const uint32_t packedOut = expectPartial ? sg::longMaskHalf2Pair(packedIn, phys0, n) : packedIn;
        const uint16_t loOut = (uint16_t)(packedOut & 0xFFFFu);
        const uint16_t hiOut = (uint16_t)(packedOut >> 16);
        REQ(loOut == ((phys0 < n) ? f16One : f16NegInf), "wrong low-half tail mask");
        REQ(hiOut == ((phys0 + 1 < n) ? f16One : f16NegInf), "wrong high-half tail mask");
      }
    }

    // End-to-end slab gather + tail masking + softmax attention simulation matching test_wide_key_tail.cu:
    // Q=0, K=0, Gate=0 (sigmoid=0.5), V=3 on live tail keys [tailStart, n) and 0 elsewhere,
    // bias=0 on live selected keys and NaN on pad keys [n, stride).
    const int nkKeep = sg::LONG_NK_KEEP;
    const int keepKeys = nkKeep * sg::LONG_BK;
    const int stride = sg::longMinBiasStride(n);

    for (bool selectTail : {true, false}) {
      std::vector<int> sel(nkKeep);
      for (int i = 0; i < nkKeep; ++i) sel[i] = i;
      if (selectTail) sel[nkKeep - 1] = tailKb;

      // Simulate bias row with NaN on [n, stride) and 0 on [0, n).
      std::vector<uint16_t> biasRow(stride, f32ToF16Bits(0.0f));
      for (int k = n; k < stride; ++k) biasRow[k] = f16Nan;

      // Simulate slab gather (64-key slabs = 4 BK=16 blocks) + exact (n & 15) != 0 tail masking.
      const int slabs = nkKeep / sg::LONG_BLKS_PER_SLAB;
      double sumW = 0.0, sumWV = 0.0;
      for (int slab = 0; slab < slabs; ++slab) {
        for (int nt = 0; nt < 8; ++nt) {
          const int kb = sel[slab * 4 + (nt >> 1)];
          const int sub8 = nt & 1;
          const int physK0 = sg::longSlabKeyPhys(kb, sub8, 0);
          const bool kbOk = (physK0 < n);
          std::array<uint16_t, 8> smB{};
          if (kbOk) {
            REQ(physK0 + 8 <= stride, "simulated cp.async read out of stride");
            for (int j = 0; j < 8; ++j) smB[j] = biasRow[physK0 + j];
          } else {
            smB.fill(0u);  // sgLongCp16z zeroes SMEM without touching global memory
          }
          for (int tig = 0; tig < 4; ++tig) {
            const int phys0 = physK0 + tig * 2;
            uint32_t pair = (uint32_t)smB[tig * 2] | ((uint32_t)smB[tig * 2 + 1] << 16);
            if ((n & 15) != 0) pair = sg::longMaskHalf2Pair(pair, phys0, n);
            for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
              const int phys = phys0 + halfIdx;
              const uint16_t bits = (uint16_t)((pair >> (16 * halfIdx)) & 0xFFFFu);
              const float score = f16BitsToF32(bits);
              REQ(!std::isnan(score), "NaN survived tail masking into softmax!");
              const double w = std::exp2((double)score);
              const double v = (phys < n && phys >= tailStart) ? 3.0 : 0.0;
              sumW += w;
              sumWV += w * v;
            }
          }
        }
      }
      const double got = 0.5 * (sumWV / sumW);
      const double expected = selectTail
          ? (0.5 * 3.0 * (double)liveTail / (double)(keepKeys - sg::LONG_BK + liveTail))
          : 0.0;
      REQ(std::isfinite(got) && std::abs(got - expected) < 1e-6,
          "end-to-end BK=16 masked softmax output mismatch");
    }
  }
}

#if LF_SPARSE_GRID80_LONG && LF_SPARSE_GRID80_LONG_ENV
void testEnvOverride() {
  const char* envVal = std::getenv("LF_SPARSE_GRID80_LONG");
  const bool expected = (!envVal || !*envVal) ? true : (std::strcmp(envVal, "0") != 0);
  REQ(sg::wideLongEnvEnabled() == expected, "wideLongEnvEnabled did not match env");
}
#endif

}  // namespace

int main() {
  testConstantsAndCompileFlags();
  testDispatchGating();
  testWorkspaceSizingAndStrideBounds();
  testFourWarpPoolerReduction();
  testBiasAggAndTopKSelection();
  testAdaptiveTierSelection();
  testExactTailKeyMaskingAndAttention();
#if LF_SPARSE_GRID80_LONG && LF_SPARSE_GRID80_LONG_ENV
  testEnvOverride();
#endif
  std::printf("test_sparsegrid80_long PASSED (LONG=%d LONG_ENV=%d LONG_K=%d)\n",
              LF_SPARSE_GRID80_LONG, LF_SPARSE_GRID80_LONG_ENV, sg::LONG_K_KEEP);
  return 0;
}
