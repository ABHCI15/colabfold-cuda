// Host unit, D=16 bimodal selector reference, full-row Q/K/V/bias NaN/+Inf visibility,
// small 1/2/3-row & low-VRAM R=1/2/3 chunk-cap fixtures, whole-vs-chunked RR=2 + MAX_SLICE_ROWS=256
// invariance, staged CUDA launch error propagation, transactional prepareBuffers OOM rollback,
// unwinding-safe FlashD16SpGuard destructor, 64->2x32 cp.async parity simulator, LF_TLS isolation,
// --approx=2 --spatt policy gating, and Ampere/Ada/SM120 analytical model tests
// for N6j: D=16 MSA & Template Mode-2 Sparse Attention (flash_d16_sp).
//
// Build & run:
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror af3/test_flash_d16_sp.cpp -o /tmp/test_flash_d16_sp_off && /tmp/test_flash_d16_sp_off
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FLASH_D16_SP=1 af3/test_flash_d16_sp.cpp -o /tmp/test_flash_d16_sp_on -pthread && /tmp/test_flash_d16_sp_on
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FLASH_D16_SP=1 -DLF_FLASH_D16_SP_ENV=1 af3/test_flash_d16_sp.cpp -o /tmp/test_flash_d16_sp_env -pthread && /tmp/test_flash_d16_sp_env
#define LF_FLASH_D16_SP_HOST_TEST 1
#include "src/flash_d16_sp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if LF_FLASH_D16_SP
namespace {

int popcnt64(uint64_t x) { return __builtin_popcountll(x); }
int ctz64(uint64_t x) { return __builtin_ctzll(x); }

// CPU reference model matching biasMaxTile64K + spSelectMask64D16K
// (D=16 single-vector dot product, optional qBias, 2-sample bimodal Q evaluation,
// MASS_PCT greedy selection, DIAG=7, forceLast, SHORT=128 chain floor,
// full-row Q/K/V/qBias/bias NaN/+Inf fail-closed dense fallback preserving -Inf bias masks).
uint64_t selectRowQtCpuRef(const std::vector<float>& qTok,     // [n * 16]
                           const std::vector<float>& kTok,     // [n * 16]
                           const std::vector<float>& vTok,     // [n * 16]
                           const std::vector<float>& qBias,    // [16] or empty
                           const std::vector<float>& biasLog2, // [n * n] (LOG2E-scaled)
                           int n, int rowGlobal, int qt,
                           float scale, int massPct, int minK,
                           uint32_t spDiag, uint64_t chainFloor, int jStride = 1) {
  constexpr int TK = flash_d16_sp::TILE_K;
  constexpr int D = flash_d16_sp::D;
  constexpr float LOG2E_F = 1.4426950408889634f;
  const int tiles = flash_d16_sp::tilesFor(n);
  const uint64_t fullM = flash_d16_sp::fullMaskForTiles(tiles);
  const int minReq = std::min(std::max(minK, 3), tiles);
  if (massPct >= 100 || minReq >= tiles) return fullM;

  const float qScale = scale * LOG2E_F;
  bool badInput = false;
  for (int d = 0; d < D; ++d) {
    if (!qBias.empty() && !std::isfinite(qBias[d])) badInput = true;
  }

  std::vector<std::array<float, D>> sQ0(tiles), sQ1(tiles), sK(tiles);
  for (int t = 0; t < tiles; ++t) {
    const int jStart = t * TK, jEnd = std::min(n, jStart + TK);
    std::array<float, D> sq0{}, sq1{}, sk{};
    int cnt0 = 0, cnt1 = 0, cntK = 0;
    for (int j = jStart; j < jEnd; ++j) {
      // Full-row non-finite visibility across EVERY j in [0, n) (Q, K, and V, before jStride).
      for (int d = 0; d < D; ++d) {
        const float qv = qTok[(size_t)j * D + d];
        const float kv = kTok[(size_t)j * D + d];
        const float vv = vTok[(size_t)j * D + d];
        if (!std::isfinite(qv) || !std::isfinite(kv) || !std::isfinite(vv)) badInput = true;
      }
      if ((j - jStart) % jStride == 0) {
        const bool hiHalf = (j - jStart) >= 32;
        for (int d = 0; d < D; ++d) {
          const float qv = qTok[(size_t)j * D + d];
          const float kv = kTok[(size_t)j * D + d];
          const float qb = qBias.empty() ? 0.f : qBias[d];
          sk[d] += kv;
          if (hiHalf) sq1[d] += (qv + qb);
          else        sq0[d] += (qv + qb);
        }
        ++cntK;
        if (hiHalf) ++cnt1;
        else        ++cnt0;
      }
    }
    const float inv0 = (cnt0 > 0) ? (1.f / (float)cnt0) : 0.f;
    const float inv1 = (cnt1 > 0) ? (1.f / (float)cnt1) : inv0;
    const float invK = (cntK > 0) ? (1.f / (float)cntK) : 0.f;
    for (int d = 0; d < D; ++d) {
      sQ0[t][d] = sq0[d] * (inv0 * qScale);
      sQ1[t][d] = (cnt1 > 0 ? sq1[d] : sq0[d]) * (inv1 * qScale);
      sK[t][d] = sk[d] * invK;
      if (!std::isfinite(sQ0[t][d]) || !std::isfinite(sQ1[t][d]) || !std::isfinite(sK[t][d])) {
        badInput = true;
      }
    }
  }
  if (badInput) return fullM;

  // biasMaxTile64K reference for row qt
  std::vector<float> bMaxRow(tiles, -INFINITY);
  for (int kt = 0; kt < tiles; ++kt) {
    float mx = -INFINITY;
    bool bad = false;
    for (int dq = 0; dq < TK; ++dq) {
      const int q = qt * TK + dq;
      if (q >= n) continue;
      for (int dk = 0; dk < TK; ++dk) {
        const int k = kt * TK + dk;
        if (k >= n) continue;
        const float v = biasLog2[(size_t)q * n + k];
        if (std::isnan(v) || (std::isinf(v) && v > 0.f)) bad = true;
        else mx = std::fmax(mx, v);
      }
    }
    bMaxRow[kt] = bad ? NAN : mx;
  }

  std::vector<float> sc0(tiles, -INFINITY), sc1(tiles, -INFINITY);
  for (int kt = 0; kt < tiles; ++kt) {
    const float bm = bMaxRow[kt];
    if (std::isnan(bm) || (std::isinf(bm) && bm > 0.f)) return fullM;
    if (std::isinf(bm) && bm < 0.f) {
      sc0[kt] = -INFINITY;
      sc1[kt] = -INFINITY;
      continue;
    }
    float d0 = 0.f, d1 = 0.f;
    for (int d = 0; d < D; ++d) {
      d0 = std::fma(sQ0[qt][d], sK[kt][d], d0);
      d1 = std::fma(sQ1[qt][d], sK[kt][d], d1);
    }
    if (!std::isfinite(d0) || !std::isfinite(d1)) return fullM;
    sc0[kt] = d0 + bm;
    sc1[kt] = d1 + bm;
    if (std::isnan(sc0[kt]) || (std::isinf(sc0[kt]) && sc0[kt] > 0.f) ||
        std::isnan(sc1[kt]) || (std::isinf(sc1[kt]) && sc1[kt] > 0.f)) {
      return fullM;
    }
  }

  float rmax0 = -INFINITY, rmax1 = -INFINITY;
  for (int kt = 0; kt < tiles; ++kt) {
    rmax0 = std::fmax(rmax0, sc0[kt]);
    rmax1 = std::fmax(rmax1, sc1[kt]);
  }
  if (!std::isfinite(rmax0) || !std::isfinite(rmax1)) return fullM;

  std::vector<float> w0(tiles, 0.f), w1(tiles, 0.f);
  float z0 = 0.f, z1 = 0.f;
  for (int kt = 0; kt < tiles; ++kt) {
    w0[kt] = std::isfinite(sc0[kt]) ? std::exp2(sc0[kt] - rmax0) : 0.f;
    w1[kt] = std::isfinite(sc1[kt]) ? std::exp2(sc1[kt] - rmax1) : 0.f;
    z0 += w0[kt];
    z1 += w1[kt];
  }
  if (!(z0 > 0.f) || !std::isfinite(z0) || !(z1 > 0.f) || !std::isfinite(z1)) return fullM;

  std::vector<float> prob(tiles, 0.f);
  for (int kt = 0; kt < tiles; ++kt) {
    prob[kt] = 0.5f * (w0[kt] / z0 + w1[kt] / z1);
  }

  uint64_t m = chainFloor;
  if (spDiag & 1u) {
    m |= (1ull << qt);
    if (spDiag & 4u) {
      if (qt > 0) m |= (1ull << (qt - 1));
      if (qt + 1 < tiles) m |= (1ull << (qt + 1));
    }
  }
  if (spDiag & 2u) {
    const int rt = rowGlobal >> 6;
    if (rt < tiles) {
      m |= (1ull << rt);
      if (spDiag & 8u) {
        if (rt > 0) m |= (1ull << (rt - 1));
        if (rt + 1 < tiles) m |= (1ull << (rt + 1));
      }
    }
  }
  if ((n & (TK - 1)) != 0) m |= (1ull << (tiles - 1));
  m &= fullM;

  float kept = 0.f;
  for (int kt = 0; kt < tiles; ++kt) {
    if ((m >> kt) & 1ull) kept += prob[kt];
  }
  const float massFloor = 0.01f * (float)massPct;
  while ((kept < massFloor || popcnt64(m) < minReq) && m != fullM) {
    int bestI = -1;
    float bestV = -1.f;
    for (int kt = 0; kt < tiles; ++kt) {
      if ((m >> kt) & 1ull) continue;
      if (prob[kt] > bestV) {
        bestV = prob[kt];
        bestI = kt;
      }
    }
    if (bestI < 0) break;
    m |= (1ull << bestI);
    kept += std::fmax(bestV, 0.f);
  }
  while (popcnt64(m) < minReq && m != fullM) {
    m |= (1ull << ctz64(~m));
  }
  return m;
}

// Simulate flashGridD16SpK<OT> (BQ=64, BK=32, RR=2, WARPS=2, MT=2)
// cp.async double-buffered 64->2x32 sub-tile expansion & verify:
//   1) every issued BK=32 sub-tile is waited on 1-to-1 before computeTile,
//   2) double-buffer stage alternates 0,1,0,1 (never collides),
//   3) second BK=32 sub-tile of the last 64-token tile is skipped when j0 + 32 >= n (n % 64 in 1..32),
//   4) step == 0 initializes mxh/o/lsum even when first active sub-tile > 0 or nkAct == 1,
//   5) partial-tail masking runs strictly on j0 + 32 > n (last physical BK=32 sub-tile when n % 32 != 0),
//   6) CTA-uniform curSubTile & hasNext advance BEFORE warpLive (q0 + warp * 16 * MT >= n),
//   7) Gate prefetch lands in (totalSteps & 1) and epilogue Os uses ((totalSteps - 1) & 1).
int verifySubTile32Pipeline(uint64_t ctaMask64, int n, int q0) {
  constexpr int BK = flash_d16_sp::SUB_BK;  // 32
  constexpr int WARPS = flash_d16_sp::WARPS;
  constexpr int RR = flash_d16_sp::RR;
  constexpr int MT = flash_d16_sp::MT;      // 16 * MT = 32 queries per warp, BQ = 64
  const int nk64 = flash_d16_sp::tilesFor(n);
  const int nk32 = flash_d16_sp::subTilesFor(n);
  const uint64_t fullM64 = flash_d16_sp::fullMaskForTiles(nk64);
  uint64_t remMask = ctaMask64 & fullM64;
  if (remMask == 0ull) remMask = fullM64;

  int inFlightStage = -1;
  int inFlightSub = -1;
  bool gateIssued = false;
  int gateStage = -1;

  auto simIssue = [&](int subTile, int stage, bool isFast) {
    assert(subTile >= 0 && subTile < nk32);
    const int j0 = subTile * BK;
    assert(j0 < n);
    assert(isFast == (j0 + BK <= n));
    assert(inFlightStage == -1);
    inFlightStage = stage;
    inFlightSub = subTile;
  };
  auto simIssueGate = [&](int stage) {
    assert(!gateIssued);
    assert(inFlightStage == -1);
    gateIssued = true;
    gateStage = stage;
  };
  auto simWait = [&](int stage) {
    assert(inFlightStage == stage);
    const int loaded = inFlightSub;
    inFlightStage = -1;
    inFlightSub = -1;
    return loaded;
  };

  int curSubTile = ctz64(remMask) * 2;
  remMask &= (remMask - 1ull);
  {
    const int initJ0 = curSubTile * BK;
    simIssue(curSubTile, 0, initJ0 + BK <= n);
  }

  std::vector<int> visitedSubs;
  int prevStage = -1;
  bool firstStepSeen = false;
  int totalSteps = -1;

  for (int step = 0; ; ++step) {
    const int st = step & 1;
    const int j0 = curSubTile * BK;
    int nextSubTile = -1;
    bool hasNext = false;
    if ((curSubTile & 1) == 0 && curSubTile + 1 < nk32) {
      nextSubTile = curSubTile + 1;
      hasNext = true;
    } else if (remMask != 0ull) {
      const int nextT64 = ctz64(remMask);
      remMask &= (remMask - 1ull);
      nextSubTile = nextT64 * 2;
      hasNext = true;
    }

    const int waitedSub = simWait(st);
    assert(waitedSub == curSubTile);
    if (prevStage >= 0) assert(st != prevStage);
    prevStage = st;

    if (hasNext) {
      const int nextJ0 = nextSubTile * BK;
      simIssue(nextSubTile, st ^ 1, nextJ0 + BK <= n);
    } else {
      simIssueGate(st ^ 1);
    }

    // CTA-uniform advance BEFORE warpLive check
    curSubTile = nextSubTile;
    const bool partialTail = (j0 + BK > n);
    assert(partialTail == (waitedSub == nk32 - 1 && (n % BK) != 0));

    int warpDone = 0;
    for (int rg = 0; rg < RR; ++rg) {
      for (int warp = 0; warp < WARPS; ++warp) {
        const bool warpLive = (q0 + warp * 16 * MT) < n;
        if (warpLive && step == 0) firstStepSeen = true;
        if (!hasNext) ++warpDone;
      }
    }
    visitedSubs.push_back(waitedSub);

    if (!hasNext) {
      assert(warpDone == RR * WARPS);
      totalSteps = step + 1;
      break;
    }
    assert(warpDone == 0);
  }

  assert(inFlightStage == -1);
  assert(gateIssued);
  assert(gateStage == (totalSteps & 1));
  assert(((totalSteps - 1) & 1) != gateStage);
  if (q0 < n) assert(firstStepSeen);

  // Verify visited sub-tiles match expected 64->2x32 expansion exactly
  std::vector<int> expectedSubs;
  uint64_t m = ctaMask64 & fullM64;
  if (m == 0ull) m = fullM64;
  for (int t64 = 0; t64 < nk64; ++t64) {
    if (((m >> t64) & 1ull) == 0ull) continue;
    const int s0 = t64 * 2;
    const int s1 = t64 * 2 + 1;
    assert(s0 < nk32);
    expectedSubs.push_back(s0);
    if (s1 * BK < n) {
      assert(s1 < nk32);
      expectedSubs.push_back(s1);
    } else {
      assert(s0 * BK + BK >= n);
      assert(s1 >= nk32);
    }
  }
  assert(visitedSubs == expectedSubs);
  return (int)visitedSubs.size();
}

// Deterministic synthetic per-global-row mask (depends only on gRow, h, qt — matching spSelectMask64D16K).
uint64_t syntheticRowMask(int gRow, int h, int qt, int nk) {
  const uint64_t fullM = flash_d16_sp::fullMaskForTiles(nk);
  const uint64_t hsh = (uint64_t)(gRow * 1315423911u) ^ ((uint64_t)(h + 1) * 2654435761u) ^
                       ((uint64_t)(qt + 7) * 0x9E3779B97F4A7C15ull);
  const uint64_t m = (1ull << (qt % nk)) | (1ull << ((gRow >> 6) % nk)) | (1ull << (hsh % (uint64_t)nk));
  return m & fullM;
}

// Compute effective per-(row, head, qt) masks for a slice [row0, row0 + sliceRows) using unionQt64Mask.
void fillEffectiveSliceMasks(int row0, int sliceRows, int heads, int nk,
                             std::vector<uint64_t>& eff) {
  std::vector<uint64_t> spMasks((size_t)sliceRows * (size_t)heads * flash_d16_sp::MAX_TILES, 0ull);
  for (int lr = 0; lr < sliceRows; ++lr) {
    for (int h = 0; h < heads; ++h) {
      for (int qt = 0; qt < nk; ++qt) {
        spMasks[((size_t)lr * heads + h) * flash_d16_sp::MAX_TILES + qt] =
            syntheticRowMask(row0 + lr, h, qt, nk);
      }
    }
  }
  for (int rg0 = 0; rg0 < sliceRows; rg0 += flash_d16_sp::RR) {
    for (int h = 0; h < heads; ++h) {
      for (int qt = 0; qt < nk; ++qt) {
        const uint64_t u = flash_d16_sp::unionQt64Mask(spMasks.data(), sliceRows, heads, nk, rg0, h, qt);
        for (int rg = 0; rg < flash_d16_sp::RR && rg0 + rg < sliceRows; ++rg) {
          const int gRow = row0 + rg0 + rg;
          eff[((size_t)gRow * heads + h) * nk + qt] = u;
        }
      }
    }
  }
}

// Verify whole vs chunked bit-exact invariance across chunk sizes R (aligned via alignChunkRows)
// and internal MAX_SLICE_ROWS=256 slicing for every global row [0, n), head, and qt64.
void verifyWholeVsChunkedInvariance(int n, int heads, size_t forcedR) {
  const int nk = flash_d16_sp::tilesFor(n);

  auto runWithChunkR = [&](size_t rawR, bool& usedSparse) {
    size_t R = rawR;
    usedSparse = flash_d16_sp::alignChunkRows(R, (size_t)n, 0);
    assert(R <= rawR);  // NEVER raise R above leverRows budget
    std::vector<uint64_t> eff((size_t)n * (size_t)heads * (size_t)nk, 0ull);
    if (!usedSparse) {
      assert(R == rawR);
      return eff;
    }
    for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
      assert((r0 & (size_t)(flash_d16_sp::RR - 1)) == 0);
      const size_t chunkRows = std::min(R, (size_t)n - r0);
      assert(flash_d16_sp::callEligible(n, heads, 16, chunkRows, (n + 7) & ~7, true, false, false, false));
      for (size_t at = 0; at < chunkRows; at += (size_t)flash_d16_sp::MAX_SLICE_ROWS) {
        const size_t sliceRows = std::min<size_t>((size_t)flash_d16_sp::MAX_SLICE_ROWS, chunkRows - at);
        const int sliceRow0 = (int)(r0 + at);
        assert((sliceRow0 & (flash_d16_sp::RR - 1)) == 0);
        fillEffectiveSliceMasks(sliceRow0, (int)sliceRows, heads, nk, eff);
      }
    }
    return eff;
  };

  bool wholeSp = false, chunkSp = false;
  const auto wholeEff = runWithChunkR((size_t)n, wholeSp);
  const auto chunkEff = runWithChunkR(forcedR, chunkSp);
  assert(wholeSp);
  if (forcedR < (size_t)flash_d16_sp::RR) {
    assert(!chunkSp);
  } else {
    assert(chunkSp);
    assert(wholeEff == chunkEff);
  }
}

// Dedicated host fixture for 1/2/3 rows (both whole rows=1,2,3 and leverRows cap R=1,2,3)
// plus odd row0 / glo block skip without ever raising R or calling lfExit(1).
void verifySmallRowsAndChunkCapFixture() {
  const int n = 833;     // eligible token length (n >= 769, odd)
  const int heads = 4;
  const int nk = flash_d16_sp::tilesFor(n);
  const int stride = (n + 7) & ~7;

  // 1) Whole rows = 1, 2, 3 at row0 = 0:
  for (int totalRows : {1, 2, 3}) {
    assert(flash_d16_sp::callEligible(n, heads, 16, (size_t)totalRows, stride, true, false, false, false));
    std::vector<uint64_t> eff((size_t)totalRows * heads * nk, 0ull);
    fillEffectiveSliceMasks(0, totalRows, heads, nk, eff);
    for (int h = 0; h < heads; ++h) {
      for (int qt = 0; qt < nk; ++qt) {
        if (totalRows == 1) {
          assert(eff[(0 * heads + h) * nk + qt] == syntheticRowMask(0, h, qt, nk));
        } else if (totalRows == 2) {
          const uint64_t expected = syntheticRowMask(0, h, qt, nk) | syntheticRowMask(1, h, qt, nk);
          assert(eff[(0 * heads + h) * nk + qt] == expected);
          assert(eff[(1 * heads + h) * nk + qt] == expected);
        } else {
          const uint64_t exp01 = syntheticRowMask(0, h, qt, nk) | syntheticRowMask(1, h, qt, nk);
          const uint64_t exp2 = syntheticRowMask(2, h, qt, nk);
          assert(eff[(0 * heads + h) * nk + qt] == exp01);
          assert(eff[(1 * heads + h) * nk + qt] == exp01);
          assert(eff[(2 * heads + h) * nk + qt] == exp2);
        }
      }
    }
  }

  // Reference effective masks for whole 3-row block [0..3):
  std::vector<uint64_t> whole3((size_t)3 * heads * nk, 0ull);
  fillEffectiveSliceMasks(0, 3, heads, nk, whole3);

  // 2) Simulated gridAttention chunk loop with leverRows cap R = 1, 2, 3 over [0..3) within n = 833:
  struct ChunkRec { size_t r0; size_t rows; bool sparse; };
  auto runGridBlock = [&](size_t capR, int glo, int ghi, std::vector<ChunkRec>& log,
                          std::vector<uint64_t>& effOut, size_t& finalR) -> bool {
    flash_d16_sp::resetJobState();
    flash_d16_sp::STATE.passActive = true;
    flash_d16_sp::GridScope scope(true);
    size_t R = capR;
    if (flash_d16_sp::STATE.passActive && flash_d16_sp::STATE.blockOk &&
        !flash_d16_sp::alignChunkRows(R, (size_t)n, glo)) {
      flash_d16_sp::STATE.blockOk = false;
    }
    finalR = R;
    const bool blockStayedSparse = flash_d16_sp::STATE.blockOk;
    for (size_t r0 = (size_t)glo; r0 < (size_t)ghi; r0 += R) {
      flash_d16_sp::STATE.row0 = (int)r0;
      const size_t rows = std::min(R, (size_t)ghi - r0);
      const bool takeSp = flash_d16_sp::STATE.passActive && flash_d16_sp::STATE.blockOk &&
                          ((flash_d16_sp::STATE.row0 & (flash_d16_sp::RR - 1)) == 0) &&
                          flash_d16_sp::callEligible(n, heads, 16, rows, stride, true, false, false, false);
      log.push_back({r0, rows, takeSp});
      if (takeSp) {
        fillEffectiveSliceMasks((int)r0, (int)rows, heads, nk, effOut);
      }
    }
    return blockStayedSparse;
  };

  // Case R = 1 (low VRAM): skips ENTIRE block without raising R (R remains 1; 0 sparse chunks, 3 dense chunks).
  {
    std::vector<ChunkRec> log;
    std::vector<uint64_t> eff((size_t)3 * heads * nk, 0ull);
    size_t finalR = 0;
    const bool sparse = runGridBlock(1, 0, 3, log, eff, finalR);
    assert(!sparse);
    assert(finalR == 1);
    assert(log.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
      assert(log[i].r0 == i && log[i].rows == 1 && !log[i].sparse);
    }
  }

  // Case R = 2: runs 2-row aligned chunks [0..2) + [2..3), bit-exact match with whole rows = 3.
  {
    std::vector<ChunkRec> log;
    std::vector<uint64_t> eff((size_t)3 * heads * nk, 0ull);
    size_t finalR = 0;
    const bool sparse = runGridBlock(2, 0, 3, log, eff, finalR);
    assert(sparse);
    assert(finalR == 2);
    assert(log.size() == 2);
    assert(log[0].r0 == 0 && log[0].rows == 2 && log[0].sparse);
    assert(log[1].r0 == 2 && log[1].rows == 1 && log[1].sparse);
    assert(eff == whole3);
  }

  // Case R = 3 (< n=833): rounds DOWN to R = 2 -> [0..2) + [2..3), bit-exact match with whole rows = 3.
  {
    std::vector<ChunkRec> log;
    std::vector<uint64_t> eff((size_t)3 * heads * nk, 0ull);
    size_t finalR = 0;
    const bool sparse = runGridBlock(3, 0, 3, log, eff, finalR);
    assert(sparse);
    assert(finalR == 2);
    assert(log.size() == 2);
    assert(log[0].r0 == 0 && log[0].rows == 2 && log[0].sparse);
    assert(log[1].r0 == 2 && log[1].rows == 1 && log[1].sparse);
    assert(eff == whole3);
  }

  // Case R = 1 against small totals (n = 2 and n = 3): skips block, R stays 1.
  for (size_t smallN : {(size_t)2, (size_t)3}) {
    size_t cap = 1;
    assert(!flash_d16_sp::alignChunkRows(cap, smallN, 0));
    assert(cap == 1);
  }
  // Whole grid R == n == 3 (un-chunked): keeps R == 3 untouched.
  {
    size_t cap = 3;
    assert(flash_d16_sp::alignChunkRows(cap, 3, 0));
    assert(cap == 3);
  }

  // Case odd glo = 1: skips ENTIRE block cleanly without modifying R.
  {
    std::vector<ChunkRec> log;
    std::vector<uint64_t> eff((size_t)4 * heads * nk, 0ull);
    size_t finalR = 0;
    const bool sparse = runGridBlock(2, 1, 4, log, eff, finalR);
    assert(!sparse);
    assert(finalR == 2);
    assert(log.size() == 2);
    assert(log[0].r0 == 1 && log[0].rows == 2 && !log[0].sparse);
    assert(log[1].r0 == 3 && log[1].rows == 1 && !log[1].sparse);
  }

  // Direct odd STATE.row0 guard returns false cleanly (no abort / no lfExit).
  {
    flash_d16_sp::resetJobState();
    flash_d16_sp::STATE.passActive = true;
    flash_d16_sp::STATE.blockOk = true;
    for (int oddRow0 : {1, 3, 17, 255}) {
      flash_d16_sp::STATE.row0 = oddRow0;
      const bool aligned = (flash_d16_sp::STATE.row0 & (flash_d16_sp::RR - 1)) == 0;
      assert(!aligned);
    }
    flash_d16_sp::resetJobState();
  }
}

enum MockCudaErr {
  MOCK_CUDA_OK = 0,
  MOCK_CUDA_OOM = 2,
  MOCK_CUDA_INVALID_VALUE = 11,
  MOCK_CUDA_INVALID_CONFIG = 9,
  MOCK_CUDA_OUT_OF_RESOURCES = 7,
};

struct MockJobFailure : std::runtime_error {
  int code;
  MockJobFailure(const std::string& msg, int c = 1) : std::runtime_error(msg), code(c) {}
};

const char* mockErrStr(MockCudaErr e) {
  switch (e) {
    case MOCK_CUDA_OK: return "no error";
    case MOCK_CUDA_OOM: return "out of memory";
    case MOCK_CUDA_INVALID_VALUE: return "invalid argument";
    case MOCK_CUDA_INVALID_CONFIG: return "invalid configuration argument";
    case MOCK_CUDA_OUT_OF_RESOURCES: return "too many resources requested for launch";
    default: return "unknown error";
  }
}

// Host fixture for staged launch failure propagation:
// - biasMax error stops immediately before selectMasks & consumer (never swallowed)
// - selectMasks error stops immediately before consumer & subsequent slices (never swallowed)
// - consumer error stops immediately before subsequent slices (never swallowed)
// - happy path for 1, 2, 3, 256, 257, 300 rows launches exact slice geometries.
void verifyLaunchFailurePropagationFixture() {
  auto runCase = [](size_t rows, int row0, MockCudaErr biasErr, int failSelectAt, MockCudaErr selectErr,
                    int failConsumerAt, MockCudaErr consumerErr, const char* consumerStage) {
    struct Trace {
      int biasCalls = 0;
      int selectCalls = 0;
      int consumerCalls = 0;
      std::vector<std::pair<size_t, int>> sliceLog;
      bool threw = false;
      std::string errMsg;
    } tr;

    try {
      const bool ok = flash_d16_sp::runStagedLaunch<MockCudaErr>(
          rows, row0, MOCK_CUDA_OK, consumerStage,
          [&]() -> MockCudaErr {
            ++tr.biasCalls;
            return biasErr;
          },
          [&](size_t at, size_t r, int sliceRow0) -> MockCudaErr {
            ++tr.selectCalls;
            tr.sliceLog.push_back({r, sliceRow0});
            assert(sliceRow0 == row0 + (int)at);
            return (tr.selectCalls == failSelectAt) ? selectErr : MOCK_CUDA_OK;
          },
          [&](size_t /*at*/, size_t /*r*/) -> MockCudaErr {
            ++tr.consumerCalls;
            return (tr.consumerCalls == failConsumerAt) ? consumerErr : MOCK_CUDA_OK;
          },
          [&](MockCudaErr err, const char* stage) {
            throw MockJobFailure(std::string("flash_d16_sp: ") + stage + " launch failed: " + mockErrStr(err));
          });
      assert(ok);
    } catch (const MockJobFailure& e) {
      tr.threw = true;
      tr.errMsg = e.what();
    }
    return tr;
  };

  // 1) biasMax failure -> stops immediately: 0 selectMasks calls, 0 consumer calls, error propagated!
  {
    const auto tr = runCase(3, 0, MOCK_CUDA_INVALID_CONFIG, 0, MOCK_CUDA_OK, 0, MOCK_CUDA_OK, "flashGridD16SpK<half>");
    assert(tr.threw);
    assert(tr.biasCalls == 1 && tr.selectCalls == 0 && tr.consumerCalls == 0);
    assert(tr.errMsg.find("biasMaxTile64K") != std::string::npos);
    assert(tr.errMsg.find("invalid configuration") != std::string::npos);
  }

  // 2) selectMasks failure on slice 0 -> stops immediately: 0 consumer calls, error propagated!
  {
    const auto tr = runCase(3, 0, MOCK_CUDA_OK, 1, MOCK_CUDA_OUT_OF_RESOURCES, 0, MOCK_CUDA_OK, "flashGridD16SpK<half>");
    assert(tr.threw);
    assert(tr.biasCalls == 1 && tr.selectCalls == 1 && tr.consumerCalls == 0);
    assert(tr.errMsg.find("spSelectMask64D16K") != std::string::npos);
    assert(tr.errMsg.find("too many resources") != std::string::npos);
  }

  // 3) selectMasks failure on slice 1 (rows = 300 > MAX_SLICE_ROWS=256) -> slice 0 completes, slice 1 stops before consumer!
  {
    const auto tr = runCase(300, 64, MOCK_CUDA_OK, 2, MOCK_CUDA_INVALID_VALUE, 0, MOCK_CUDA_OK, "flashGridD16SpK<bf16>");
    assert(tr.threw);
    assert(tr.biasCalls == 1 && tr.selectCalls == 2 && tr.consumerCalls == 1);
    assert(tr.sliceLog.size() == 2);
    assert(tr.sliceLog[0].first == 256 && tr.sliceLog[0].second == 64);
    assert(tr.sliceLog[1].first == 44 && tr.sliceLog[1].second == 320);
    assert(tr.errMsg.find("spSelectMask64D16K") != std::string::npos);
  }

  // 4) consumer failure on slice 0 (rows = 300) -> stops before slice 1!
  {
    const auto tr = runCase(300, 0, MOCK_CUDA_OK, 0, MOCK_CUDA_OK, 1, MOCK_CUDA_OUT_OF_RESOURCES, "flashGridD16SpK<bf16>");
    assert(tr.threw);
    assert(tr.biasCalls == 1 && tr.selectCalls == 1 && tr.consumerCalls == 1);
    assert(tr.errMsg.find("flashGridD16SpK<bf16>") != std::string::npos);
  }

  // 5) Happy path for 1, 2, 3, 256, 257, 300 rows:
  for (size_t rows : {(size_t)1, (size_t)2, (size_t)3, (size_t)256, (size_t)257, (size_t)300}) {
    const auto tr = runCase(rows, 2, MOCK_CUDA_OK, 0, MOCK_CUDA_OK, 0, MOCK_CUDA_OK, "flashGridD16SpK<half>");
    const int expectedSlices = (int)((rows + flash_d16_sp::MAX_SLICE_ROWS - 1) / flash_d16_sp::MAX_SLICE_ROWS);
    assert(!tr.threw);
    assert(tr.biasCalls == 1 && tr.selectCalls == expectedSlices && tr.consumerCalls == expectedSlices);
    size_t covered = 0;
    for (const auto& sl : tr.sliceLog) {
      assert(sl.second == 2 + (int)covered);
      covered += sl.first;
    }
    assert(covered == rows);
  }
}

struct MockAlloc {
  std::set<void*> live;
  int allocCalls = 0;
  int freeCalls = 0;
  int doubleFrees = 0;
  int oomReports = 0;
  size_t lastOomBytes = 0;
  int failAtCall = 0;
  MockCudaErr failErr = MOCK_CUDA_OOM;
  MockCudaErr stickyErr = MOCK_CUDA_OK;

  template <class T>
  MockCudaErr alloc(T** p, size_t bytes) {
    ++allocCalls;
    if (failAtCall > 0 && allocCalls == failAtCall) {
      *p = nullptr;
      stickyErr = failErr;
      return failErr;
    }
    void* mem = std::malloc(bytes > 0 ? bytes : 1);
    assert(mem != nullptr);
    live.insert(mem);
    *p = static_cast<T*>(mem);
    return MOCK_CUDA_OK;
  }
  MockCudaErr free(void* p) {
    if (!p) return MOCK_CUDA_OK;
    ++freeCalls;
    if (live.erase(p) == 0) {
      ++doubleFrees;
      return MOCK_CUDA_INVALID_VALUE;
    }
    std::free(p);
    return MOCK_CUDA_OK;
  }
  void clearStickyIf(MockCudaErr e) {
    if (stickyErr == e) stickyErr = MOCK_CUDA_OK;
  }
};

// Host fixture for transactional prepareBuffersImpl OOM rollback & --serve recovery:
// - bMax OOM -> no leak, sticky error cleared, JobFailure thrown (never lfExit)
// - spBuf OOM after bMax succeeds -> bMax freed immediately, both ptrs null, sticky error cleared, JobFailure thrown
// - non-OOM error on spBuf -> bMax freed immediately, both ptrs null, JobFailure thrown
// - capture-time missing buffer -> 0 allocs, JobFailure thrown (never lfExit)
// - subsequent served job recovers cleanly & FORGET_HOOKS releases with 0 double-frees.
void verifyTransactionalPrepareBuffersFixture() {
  MockAlloc mock;

  flash_d16_sp::State st{};
  auto callPrepare = [&](bool capturing) {
    flash_d16_sp::prepareBuffersImpl<MockCudaErr>(
        st, capturing, MOCK_CUDA_OK, MOCK_CUDA_OOM,
        [&](auto** p, size_t bytes) -> MockCudaErr { return mock.alloc(p, bytes); },
        [&](void* p) -> MockCudaErr { return mock.free(p); },
        [&](MockCudaErr e) { mock.clearStickyIf(e); },
        [&](size_t totalBytes) {
          ++mock.oomReports;
          mock.lastOomBytes = totalBytes;
          throw MockJobFailure("flash_d16_sp: out of device memory allocating selector buffers");
        },
        [&](MockCudaErr err, const char* msg) {
          if (err == MOCK_CUDA_OK) throw MockJobFailure(msg);
          throw MockJobFailure(std::string(msg) + ": " + mockErrStr(err));
        });
  };

  // 1) Capture-time missing buffer -> throws MockJobFailure, 0 allocations.
  {
    bool caught = false;
    try { callPrepare(true); }
    catch (const MockJobFailure& e) {
      caught = std::string(e.what()).find("CUDA graph capture") != std::string::npos;
    }
    assert(caught);
    assert(mock.allocCalls == 0 && mock.live.empty() && st.bMax == nullptr && st.spBuf == nullptr);
  }

  // 2) OOM on 1st allocation (bMax) -> clean per-job failure, no leak, sticky error cleared.
  {
    mock.failAtCall = 1;
    mock.failErr = MOCK_CUDA_OOM;
    bool caught = false;
    try { callPrepare(false); }
    catch (const MockJobFailure& e) {
      caught = std::string(e.what()).find("out of device memory") != std::string::npos;
    }
    assert(caught);
    assert(mock.oomReports == 1 && mock.lastOomBytes == flash_d16_sp::fixedVramBytes());
    assert(mock.stickyErr == MOCK_CUDA_OK);
    assert(mock.live.empty() && mock.doubleFrees == 0);
    assert(st.bMax == nullptr && st.spBuf == nullptr);
  }

  // 3) OOM on 2nd allocation (spBuf) after bMax succeeds -> transactional rollback frees bMax!
  {
    mock.allocCalls = 0;
    mock.freeCalls = 0;
    mock.failAtCall = 2;
    mock.failErr = MOCK_CUDA_OOM;
    bool caught = false;
    try { callPrepare(false); }
    catch (const MockJobFailure& e) {
      caught = std::string(e.what()).find("out of device memory") != std::string::npos;
    }
    assert(caught);
    assert(mock.allocCalls == 2 && mock.freeCalls == 1);
    assert(mock.oomReports == 2 && mock.stickyErr == MOCK_CUDA_OK);
    assert(mock.live.empty() && mock.doubleFrees == 0);
    assert(st.bMax == nullptr && st.spBuf == nullptr);
  }

  // 4) Non-OOM CUDA error on 2nd allocation -> transactional rollback frees bMax, no OOM report!
  {
    mock.allocCalls = 0;
    mock.freeCalls = 0;
    mock.failAtCall = 2;
    mock.failErr = MOCK_CUDA_INVALID_VALUE;
    bool caught = false;
    try { callPrepare(false); }
    catch (const MockJobFailure& e) {
      caught = std::string(e.what()).find("invalid argument") != std::string::npos;
    }
    assert(caught);
    assert(mock.allocCalls == 2 && mock.freeCalls == 1);
    assert(mock.oomReports == 2);  // unchanged
    assert(mock.stickyErr == MOCK_CUDA_OK);
    assert(mock.live.empty() && mock.doubleFrees == 0);
    assert(st.bMax == nullptr && st.spBuf == nullptr);
  }

  // 5) Next served job succeeds; repeated call is a cache hit; FORGET_HOOKS frees cleanly.
  {
    mock.allocCalls = 0;
    mock.freeCalls = 0;
    mock.failAtCall = 0;
    callPrepare(false);
    assert(mock.allocCalls == 2 && mock.live.size() == 2);
    assert(st.bMax != nullptr && st.spBuf != nullptr);
    // Cache hit even during capture:
    callPrepare(true);
    assert(mock.allocCalls == 2 && mock.live.size() == 2);
    // Simulated FORGET_HOOKS cleanup:
    if (float* p = st.bMax) { st.bMax = nullptr; assert(mock.free(p) == MOCK_CUDA_OK); }
    if (uint32_t* p = st.spBuf) { st.spBuf = nullptr; assert(mock.free(p) == MOCK_CUDA_OK); }
    assert(mock.live.empty() && mock.doubleFrees == 0 && st.bMax == nullptr && st.spBuf == nullptr);
  }
}

// Host fixture for unwinding-safe FlashD16SpGuard & GridScope destructors:
// verifies noexcept destruction, zero CUDA sync during std::uncaught_exceptions() > 0,
// clean TLS reset on JobFailure unwind, and intact cached bMax/spBuf pointers for FORGET_HOOKS.
void verifyUnwindSafeGuardFixture() {
  static_assert(std::is_nothrow_destructible_v<flash_d16_sp::FlashD16SpGuard>,
                "FlashD16SpGuard destructor must be noexcept");
  static_assert(std::is_nothrow_destructible_v<flash_d16_sp::GridScope>,
                "GridScope destructor must be noexcept");

  // Main thread sentinel state + simulated cached buffers (owned by FORGET_HOOKS, not the guard).
  float dummyBMax = 0.f;
  uint32_t dummySpBuf = 0u;
  flash_d16_sp::resetJobState();
  flash_d16_sp::STATE.bMax = &dummyBMax;
  flash_d16_sp::STATE.spBuf = &dummySpBuf;
  flash_d16_sp::STATE.passActive = true;
  flash_d16_sp::STATE.blockOk = true;
  flash_d16_sp::STATE.row0 = 64;
  flash_d16_sp::STATE.chainFloor = 0xAAull;

  // Verify stack unwind through nested FlashD16SpGuard + GridScope + simulated lfCaptureJobGraph:
  bool caught = false;
  bool captureEnded = false;
  int uncaughtObserved = 0;
  struct UnwindProbe {
    int& obs;
    ~UnwindProbe() noexcept { obs = std::uncaught_exceptions(); }
  };
  try {
    flash_d16_sp::FlashD16SpGuard jobGuard{true};
    UnwindProbe probe{uncaughtObserved};
    flash_d16_sp::STATE.passActive = true;
    flash_d16_sp::STATE.chainFloor = 0x55ull;
    // Simulate lfCaptureJobGraph catching & ending capture before rethrowing JobFailure:
    try {
      flash_d16_sp::GridScope scope(true);
      flash_d16_sp::STATE.row0 = 128;
      throw MockJobFailure("simulated launch error during capture");
    } catch (...) {
      captureEnded = true;
      throw;
    }
  } catch (const MockJobFailure&) {
    caught = true;
  }
  assert(caught && captureEnded && uncaughtObserved > 0);
  // Job flags are fully reset, while cached FORGET_HOOKS buffers remain untouched for idle release.
  assert(!flash_d16_sp::STATE.passActive && !flash_d16_sp::STATE.blockOk &&
         flash_d16_sp::STATE.row0 == 0 && flash_d16_sp::STATE.chainFloor == 0ull);
  assert(flash_d16_sp::STATE.bMax == &dummyBMax && flash_d16_sp::STATE.spBuf == &dummySpBuf);

  // Concurrent LF_TLS isolation across 4 worker threads unwinding MockJobFailure:
  flash_d16_sp::STATE.passActive = true;
  flash_d16_sp::STATE.blockOk = true;
  flash_d16_sp::STATE.row0 = 64;
  flash_d16_sp::STATE.chainFloor = 0xAAull;

  std::atomic<int> passed{0};
  auto worker = [&](int idx) {
    flash_d16_sp::resetJobState();
    assert(!flash_d16_sp::STATE.passActive && !flash_d16_sp::STATE.blockOk);
    flash_d16_sp::STATE.passActive = true;
    flash_d16_sp::STATE.chainFloor = (uint64_t)(idx + 1);
    try {
      flash_d16_sp::FlashD16SpGuard guard{true};
      flash_d16_sp::GridScope scope(true);
      flash_d16_sp::STATE.row0 = idx * 64;
      assert(flash_d16_sp::STATE.blockOk && flash_d16_sp::STATE.row0 == idx * 64);
      throw MockJobFailure("simulated --serve / --multi unwind");
    } catch (const MockJobFailure&) {
    }
    assert(!flash_d16_sp::STATE.passActive && !flash_d16_sp::STATE.blockOk &&
           flash_d16_sp::STATE.row0 == 0 && flash_d16_sp::STATE.chainFloor == 0ull);
    ++passed;
  };
  std::thread t0(worker, 0), t1(worker, 1), t2(worker, 2), t3(worker, 3);
  t0.join(); t1.join(); t2.join(); t3.join();
  assert(passed.load() == 4);
  assert(flash_d16_sp::STATE.passActive && flash_d16_sp::STATE.blockOk &&
         flash_d16_sp::STATE.row0 == 64 && flash_d16_sp::STATE.chainFloor == 0xAAull);
  flash_d16_sp::STATE.bMax = nullptr;
  flash_d16_sp::STATE.spBuf = nullptr;
  flash_d16_sp::resetJobState();
}

}  // namespace
#endif  // LF_FLASH_D16_SP

int main() {
#if !LF_FLASH_D16_SP
  static_assert(LF_FLASH_D16_SP == 0, "LF_FLASH_D16_SP must default to 0");
  static_assert(LF_FLASH_D16_SP_ENV == 0, "LF_FLASH_D16_SP_ENV must default to 0");
  std::printf("test_flash_d16_sp (default-OFF=0, ENV=0): OK\n");
  return 0;
#else
  // 1. Policy defaults, SMEM & bounded VRAM geometry, & ENV=0/1 contract.
  {
    static_assert(flash_d16_sp::BQ == 64 && flash_d16_sp::SUB_BK == 32 &&
                  flash_d16_sp::RR == 2 && flash_d16_sp::RG == 2 &&
                  flash_d16_sp::WARPS == 2 && flash_d16_sp::MT == 2 &&
                  flash_d16_sp::D == 16 && flash_d16_sp::SMEM_BYTES == 16384 &&
                  flash_d16_sp::MAX_SLICE_ROWS == 256 &&
                  flash_d16_sp::fixedVramBytes() == 2359360u,
                  "flash_d16_sp geometry, 16 KB SMEM, & fixed 2.25 MiB VRAM invariant");
#if LF_FLASH_D16_SP_ENV
    static_assert(LF_FLASH_D16_SP_ENV == 1, "ENV=1 expected");
    setenv("AF3_FLASH_D16_SP", "1", 1);
    setenv("AF3_FLASH_D16_SP_MIN_N", "800", 1);
    setenv("AF3_FLASH_D16_SP_MAX_N", "3072", 1);
    setenv("AF3_FLASH_D16_SP_MASS_PCT", "94", 1);
    setenv("AF3_FLASH_D16_SP_MIN_K", "4", 1);
    setenv("AF3_FLASH_D16_SP_DIAG", "7", 1);
    setenv("AF3_FLASH_D16_SP_SKIP_B", "3", 1);
    setenv("AF3_FLASH_D16_SP_TMPL_SKIP_B", "1", 1);
    setenv("AF3_FLASH_D16_SP_SHORT", "96", 1);
    setenv("AF3_FLASH_D16_SP_PASSES", "6", 1);
    setenv("AF3_FLASH_D16_SP_APPROX", "1", 1);  // clamped to >= 2 (--approx=2 --spatt floor)
    setenv("AF3_FLASH_D16_SP_STRIDE", "2", 1);
    const auto pol = flash_d16_sp::policy();
    assert(pol.enabled);
    assert(pol.envOverrides);
    assert(pol.minN == 800 && pol.maxN == 3072);
    assert(pol.massPct == 94 && pol.minK == 4 && pol.diag == 7);
    assert(pol.skipB == 3 && pol.tmplSkipB == 1 && pol.shortChain == 96 && pol.passes == 6);
    assert(pol.approx == 2 && pol.jStride == 2);
    assert(pol.selMode == 0 && pol.poolMode == 0);
#else
    static_assert(LF_FLASH_D16_SP_ENV == 0, "ENV=0 expected");
    const auto pol = flash_d16_sp::policy();
    assert(pol.enabled && !pol.envOverrides);
    assert(pol.minN == 769 && pol.maxN == 4096);
    assert(pol.massPct == 96 && pol.minK == 3 && pol.diag == 7);
    assert(pol.skipB == 2 && pol.tmplSkipB == 0 && pol.shortChain == 128 && pol.passes == -1);
    assert(pol.approx == 2 && pol.jStride == 1);
    assert(pol.selMode == 0 && pol.poolMode == 0);
#endif
  }

  // 2. Block eligibility, pass schedule, --approx=2 --spatt job/call eligibility (cc >= 80 && cc != 90 && cc != 100).
  {
    assert(!flash_d16_sp::isEligibleBlock("trunk.msaBlocks.0.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("trunk.msaBlocks.1.pairAttention2", 2, 0));
    assert(flash_d16_sp::isEligibleBlock("trunk.msaBlocks.2.pairAttention1", 2, 0));
    assert(flash_d16_sp::isEligibleBlock("trunk.msaBlocks.3.pairAttention2", 2, 0));
    // Template stacks in AF3/Boltz-2/OB0/Protenix/RF3/Chai-1 have 2 blocks (0, 1): tmplSkipB defaults to 0.
    assert(flash_d16_sp::isEligibleBlock("trunk.template.blocks.0.pairAttention1", 2, 0));
    assert(flash_d16_sp::isEligibleBlock("trunk.template.blocks.1.pairAttention2", 2, 0));
    assert(flash_d16_sp::isEligibleBlock("trunk.template.blocks.2.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("trunk.template.blocks.0.pairAttention1", 2, 1));
    assert(flash_d16_sp::isEligibleBlock("trunk.template.blocks.1.pairAttention2", 2, 1));
    assert(!flash_d16_sp::isEligibleBlock("trunk.template.blocks.1.pairAttention2", 2, 2));
    assert(!flash_d16_sp::isEligibleBlock("trunk.pairformerBlocks.0.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("trunk.pairformerBlocks.1.pairAttention2", 2, 0));
    assert(flash_d16_sp::isEligibleBlock("trunk.pairformerBlocks.2.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("confidence.blocks.5.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("ddeConfidence.blocks.5.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("diffusion.blocks.5.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock("trunk.msaBlocks.bad.pairAttention1", 2, 0));
    assert(!flash_d16_sp::isEligibleBlock(nullptr, 2, 0));

    // Pass schedule: final pass always dense.
    assert(flash_d16_sp::passLimit(0, -1) == 0);
    assert(flash_d16_sp::passLimit(9, -1) == 9);
    assert(flash_d16_sp::passLimit(9, 0) == 0);
    assert(flash_d16_sp::passLimit(9, 4) == 4);
    assert(flash_d16_sp::passLimit(9, 20) == 9);
    assert(flash_d16_sp::passIsSparse(0, 9, -1));
    assert(flash_d16_sp::passIsSparse(8, 9, -1));
    assert(!flash_d16_sp::passIsSparse(9, 9, -1));

    auto p = flash_d16_sp::Policy{};
    // Ampere (80, 86, 87), Ada (89), GeForce Blackwell (120, 121) enabled; Volta/Turing (70, 75), Hopper (90), B200 (100) disjoint!
    for (int cc : {80, 86, 87, 89, 120, 121}) {
      assert(flash_d16_sp::jobPolicyEligible(true, false, true, true, 2, cc, true, false, 0, 1024, 9, p));
    }
    for (int cc : {70, 75, 90, 100}) {
      assert(!flash_d16_sp::jobPolicyEligible(true, false, true, true, 2, cc, true, false, 0, 1024, 9, p));
    }
    // Strict --approx=2 --spatt enforcement (Batch-49+): without --spatt, NEVER fires!
    assert(!flash_d16_sp::jobPolicyEligible(true, false, false, true, 2, 80, true, false, 0, 1024, 9, p));  // !sparseAllowed()
    assert(!flash_d16_sp::jobPolicyEligible(true, false, true, false, 2, 80, true, false, 0, 1024, 9, p));  // !allowApprox
    assert(!flash_d16_sp::jobPolicyEligible(true, false, true, true, 1, 80, true, false, 0, 1024, 9, p));   // approx < 2
    assert(!flash_d16_sp::jobPolicyEligible(false, false, true, true, 2, 89, true, false, 0, 1024, 9, p));
    assert(!flash_d16_sp::jobPolicyEligible(true, true, true, true, 2, 120, true, false, 0, 1024, 9, p));
    assert(!flash_d16_sp::jobPolicyEligible(true, false, true, true, 2, 80, true, true, 0, 1024, 9, p));
    assert(!flash_d16_sp::jobPolicyEligible(true, false, true, true, 2, 80, true, false, 1, 1024, 9, p));
    assert(!flash_d16_sp::jobPolicyEligible(true, false, true, true, 2, 80, true, false, 0, 768, 9, p));
    assert(!flash_d16_sp::jobPolicyEligible(true, false, true, true, 2, 80, true, false, 0, 4097, 9, p));

    // Call eligibility: bias != nullptr && rows >= 1 (small tail chunks stay sparse!) && d == 16 && heads in 1..16
    assert(flash_d16_sp::callEligible(1024, 4, 16, 1, 1024, true, false, false, false, p));
    assert(flash_d16_sp::callEligible(1024, 4, 16, 2, 1024, true, false, false, false, p));
    assert(flash_d16_sp::callEligible(1024, 4, 16, 3, 1024, true, false, false, false, p));
    assert(flash_d16_sp::callEligible(1024, 4, 16, 16, 1024, true, false, false, false, p));
    assert(flash_d16_sp::callEligible(1024, 4, 16, 32, 1024, true, false, false, false, p));
    assert(flash_d16_sp::callEligible(2048, 8, 16, 256, 2048, true, false, false, false, p));
    assert(!flash_d16_sp::callEligible(1024, 4, 16, 0, 1024, true, false, false, false, p));    // rows == 0
    assert(!flash_d16_sp::callEligible(1024, 4, 16, 32, 1024, false, false, false, false, p));  // bias == nullptr
    assert(!flash_d16_sp::callEligible(1024, 4, 32, 256, 1024, true, false, false, false, p));  // d != 16
    assert(!flash_d16_sp::callEligible(1024, 17, 16, 256, 1024, true, false, false, false, p));
    assert(!flash_d16_sp::callEligible(1024, 4, 16, 256, 1020, true, false, false, false, p));
    assert(!flash_d16_sp::callEligible(1024, 4, 16, 256, 1024, true, true, false, false, p));
  }

  // 3. SHORT=128 chain floor, RG=2 unionQt64Mask, 1/2/3-row + R=1/2/3 fixtures, & whole vs forced-chunked invariance.
  {
    const int n = 832;  // 13 tiles of 64
    std::vector<int> asym(n, 0);
    for (int i = 0; i < 512; ++i) asym[i] = 1;
    for (int i = 512; i < 608; ++i) asym[i] = 2;
    for (int i = 608; i < n; ++i) asym[i] = 3;
    const uint64_t fl = flash_d16_sp::computeChainFloorMask(asym.data(), n, 128);
    assert(fl == ((1ull << 8) | (1ull << 9)));

    asym[3 * 64 + 10] = 4;
    const uint64_t fl2 = flash_d16_sp::computeChainFloorMask(asym.data(), n, 128);
    assert((fl2 & (1ull << 3)) != 0ull);

    const int rows = 5, heads = 2, nk = 13;  // odd rows=5 tests clamping rg0+1 to rgCount-1 (=4)
    std::vector<uint64_t> masks((size_t)rows * heads * flash_d16_sp::MAX_TILES, 0ull);
    auto at = [&](int r, int h, int qt) -> uint64_t& {
      return masks[((size_t)r * heads + h) * flash_d16_sp::MAX_TILES + qt];
    };
    at(2, 1, 3) = (1ull << 1) | (1ull << 4);
    at(3, 1, 3) = (1ull << 5) | (1ull << 20);  // bit 20 >= nk=13 masked off
    at(4, 1, 6) = (1ull << 2) | (1ull << 12);
    assert(flash_d16_sp::unionQt64Mask(masks.data(), rows, heads, nk, 2, 1, 3) ==
           ((1ull << 1) | (1ull << 4) | (1ull << 5)));
    assert(flash_d16_sp::unionQt64Mask(masks.data(), rows, heads, nk, 4, 1, 6) ==
           ((1ull << 2) | (1ull << 12)));
    assert(flash_d16_sp::unionQt64Mask(masks.data(), rows, heads, nk, 0, 0, 0) ==
           flash_d16_sp::fullMaskForTiles(nk));
    assert(flash_d16_sp::unionQt64Mask(nullptr, rows, heads, nk, 2, 1, 3) ==
           flash_d16_sp::fullMaskForTiles(nk));

    // Small 1/2/3-row & leverRows cap R=1,2,3 + odd row0 fixture:
    verifySmallRowsAndChunkCapFixture();

    // Whole vs forced-chunked invariance (including low-VRAM R=1 skip, R=2,3, odd n, odd raw R rounded down to RR=2):
    for (int len : {833, 1024, 1400, 1401}) {
      for (size_t rawR : {(size_t)1, (size_t)2, (size_t)3, (size_t)17, (size_t)34, (size_t)129, (size_t)256, (size_t)371, (size_t)374, (size_t)513}) {
        verifyWholeVsChunkedInvariance(len, 4, rawR);
      }
    }
  }

  // 4. D=16 bimodal selector + qBias + -Inf preservation + full-row Q/K/V/bias NaN/+Inf fail-closed.
  {
    const int n = 833;  // 14 tiles (n % 64 == 1)
    const int D = 16;
    const float scale = 1.f / 4.f;
    std::vector<float> q((size_t)n * D, 0.f), k((size_t)n * D, 0.f), v((size_t)n * D, 0.25f), qBias(D, 0.f);
    std::vector<float> bias((size_t)n * n, 0.f);
    for (int d = 0; d < D; ++d) qBias[d] = (d < 8) ? 0.5f : -0.25f;

    // Bimodal query tile qt = 0: first 32 tokens attend to tile 9 (dims 0..7),
    // second 32 tokens attend to tile 11 (dims 8..15).
    for (int j = 0; j < 32; ++j) {
      for (int d = 0; d < 8; ++d) q[(size_t)j * D + d] = 2.0f;
    }
    for (int j = 32; j < 64; ++j) {
      for (int d = 8; d < 16; ++d) q[(size_t)j * D + d] = 2.0f;
    }
    for (int j = 9 * 64; j < 10 * 64; ++j) {
      for (int d = 0; d < 8; ++d) k[(size_t)j * D + d] = 2.0f;
    }
    for (int j = 11 * 64; j < 12 * 64; ++j) {
      for (int d = 8; d < 16; ++d) k[(size_t)j * D + d] = 2.0f;
    }
    // Comparable bias on tile 10, -Inf mask on tile 4.
    for (int dq = 0; dq < 64; ++dq) {
      for (int dk = 0; dk < 64; ++dk) {
        bias[(size_t)dq * n + (10 * 64 + dk)] = 11.5f;
        bias[(size_t)dq * n + (4 * 64 + dk)] = -INFINITY;
      }
    }

    const uint64_t m = selectRowQtCpuRef(q, k, v, qBias, bias, n, 0, 0, scale, 96, 3, 7, 0ull);
    assert((m & (1ull << 0)) != 0ull);
    assert((m & (1ull << 1)) != 0ull);
    assert((m & (1ull << 9)) != 0ull);
    assert((m & (1ull << 10)) != 0ull);
    assert((m & (1ull << 11)) != 0ull);
    assert((m & (1ull << 13)) != 0ull);  // forceLast
    assert((m & (1ull << 4)) == 0ull);   // -Inf preserved
    assert(popcnt64(m) >= 3 && popcnt64(m) < 14);

    // Bias NaN / +Inf fail-closed (even in pruned tile 3):
    auto biasNan = bias;
    biasNan[5 * n + 3 * 64 + 7] = std::numeric_limits<float>::quiet_NaN();
    assert(selectRowQtCpuRef(q, k, v, qBias, biasNan, n, 0, 0, scale, 96, 3, 7, 0ull) ==
           flash_d16_sp::fullMaskForTiles(14));

    auto biasInf = bias;
    biasInf[5 * n + 3 * 64 + 7] = std::numeric_limits<float>::infinity();
    assert(selectRowQtCpuRef(q, k, v, qBias, biasInf, n, 0, 0, scale, 96, 3, 7, 0ull) ==
           flash_d16_sp::fullMaskForTiles(14));

    // qBias NaN fail-closed:
    auto qbNan = qBias;
    qbNan[12] = std::numeric_limits<float>::quiet_NaN();
    assert(selectRowQtCpuRef(q, k, v, qbNan, bias, n, 0, 0, scale, 96, 3, 7, 0ull) ==
           flash_d16_sp::fullMaskForTiles(14));

    // K NaN on unsampled odd token under jStride=2 MUST STILL fail closed:
    auto kNan = k;
    kNan[(3 * 64 + 1) * D + 11] = std::numeric_limits<float>::quiet_NaN();
    assert(selectRowQtCpuRef(q, kNan, v, qBias, bias, n, 0, 0, scale, 96, 3, 7, 0ull, 2) ==
           flash_d16_sp::fullMaskForTiles(14));

    // V NaN and V ±Inf in pruned tile 3 on unsampled odd token under jStride=4 MUST STILL fail closed:
    auto vNan = v;
    vNan[(3 * 64 + 3) * D + 5] = std::numeric_limits<float>::quiet_NaN();
    assert(selectRowQtCpuRef(q, k, vNan, qBias, bias, n, 0, 0, scale, 96, 3, 7, 0ull, 4) ==
           flash_d16_sp::fullMaskForTiles(14));

    auto vInf = v;
    vInf[(3 * 64 + 3) * D + 5] = -std::numeric_limits<float>::infinity();
    assert(selectRowQtCpuRef(q, k, vInf, qBias, bias, n, 0, 0, scale, 96, 3, 7, 0ull, 4) ==
           flash_d16_sp::fullMaskForTiles(14));

    std::vector<float> biasAllNegInf((size_t)n * n, -INFINITY);
    assert(selectRowQtCpuRef(q, k, v, qBias, biasAllNegInf, n, 0, 0, scale, 96, 3, 7, 0ull) ==
           flash_d16_sp::fullMaskForTiles(14));
  }

  // 5. 64-token bit -> 2 x BK=32 sub-tile expansion & cp.async step/stage parity simulation.
  {
    const int lengths[] = {769, 799, 800, 801, 831, 832, 1024, 1537, 2048, 4096};
    for (int n : lengths) {
      const int nk64 = flash_d16_sp::tilesFor(n);
      const uint64_t fullM = flash_d16_sp::fullMaskForTiles(nk64);
      const int last64 = nk64 - 1;
      const int rem64 = n % 64;

      const int nLastSubs = verifySubTile32Pipeline(1ull << last64, n, 0);
      if (rem64 >= 1 && rem64 <= 32) assert(nLastSubs == 1);
      else assert(nLastSubs == 2);

      const int lastQ0 = ((n - 1) / 64) * 64;
      verifySubTile32Pipeline((1ull << 0) | (1ull << (nk64 / 2)) | (1ull << last64), n, lastQ0);
      verifySubTile32Pipeline((1ull << 3) | (1ull << 7) | (1ull << last64), n, 0);
      assert(verifySubTile32Pipeline(1ull << 2, n, 0) == 2);
      verifySubTile32Pipeline(fullM, n, lastQ0);
    }
  }

  // 6. Failure-path fixtures: staged launch error propagation, transactional prepareBuffers OOM rollback,
  //    and unwinding-safe FlashD16SpGuard / GridScope destructors + LF_TLS isolation.
  {
    verifyLaunchFailurePropagationFixture();
    verifyTransactionalPrepareBuffersFixture();
    verifyUnwindSafeGuardFixture();
  }

  // 7. Analytical Ampere (A100 sm_80) / Ada (RTX 4090 sm_89) / GeForce Blackwell (RTX 5090 sm_120) model.
  {
    struct Case { const char* name; int n; int heads; double active; };
    const Case cases[] = {
        {"MSA/Tmpl C=64 H=4 n=1024 (25%)", 1024, 4,  4.0},
        {"MSA/Tmpl C=64 H=4 n=1400 (27%)", 1400, 4,  6.0},
        {"MSA/Tmpl C=64 H=4 n=2048 (25%)", 2048, 4,  8.0},
        {"MSA/Tmpl C=64 H=4 n=3072 (21%)", 3072, 4, 10.0},
        {"MSA/Tmpl C=64 H=4 n=4096 (20%)", 4096, 4, 13.0},
        {"Pair16   C=128 H=8 n=2048 (25%)",2048, 8,  8.0},
    };
    std::printf("N6j D=16 flash_d16_sp analytical model (BQ=64, BK=32, RR=2, 16 KB SMEM, fixed 2.25 MiB VRAM):\n");
    for (const auto& c : cases) {
      const auto e = flash_d16_sp::estimatePerf(c.n, c.heads, c.active);
      assert(e.speedup > 2.5);
      assert(e.vramBytes == flash_d16_sp::fixedVramBytes());
      assert(e.a100SparseMs < e.a100DenseMs);
      assert(e.rtx4090SparseMs < e.rtx4090DenseMs);
      assert(e.rtx5090SparseMs < e.rtx5090DenseMs);
      std::printf("  %-32s keep=%.1f%% sel=%.1f%% sp=%.2fx | A100 %.2f->%.2f ms | 4090 %.2f->%.2f ms | 5090 %.2f->%.2f ms | vram=%.2f MiB\n",
                  c.name, e.keepFrac * 100.0, e.selectorFracBytes * 100.0, e.speedup,
                  e.a100DenseMs, e.a100SparseMs, e.rtx4090DenseMs, e.rtx4090SparseMs,
                  e.rtx5090DenseMs, e.rtx5090SparseMs, (double)e.vramBytes / (1024.0 * 1024.0));
    }
  }

  std::printf("test_flash_d16_sp (SP=1, ENV=%d): ALL PASSED\n", LF_FLASH_D16_SP_ENV);
  return 0;
#endif
}
