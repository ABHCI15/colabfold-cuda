// Standalone regression test for non-finite coordinates, sort strict-weak-ordering,
// and negative token count in grad/chain_crop.h.
// Build:
//   g++ -std=c++17 -O2 -g -Wall -Wextra -Werror -D_GLIBCXX_DEBUG grad/chain_crop_nan_test.cpp -o chain_crop_nan_test
//   g++ -std=c++17 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined grad/chain_crop_nan_test.cpp -o chain_crop_nan_test
#include "chain_crop.h"

#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

struct MockExample {
  int n = 0;
  int dense = 1;
  std::vector<int> asym;
  std::vector<int> isLigand;
  std::vector<int> preferred;
  std::vector<double> xt;
  std::vector<double> gm;
};

struct MockLayout {
  std::vector<char> atomized;
  std::vector<int> start;
  std::vector<int> lddtRep;
};

MockExample makeExample(int nTok, int dense) {
  MockExample e;
  e.n = nTok;
  e.dense = dense;
  e.asym.resize(static_cast<size_t>(nTok), 0);
  e.isLigand.resize(static_cast<size_t>(nTok), 0);
  e.xt.resize(static_cast<size_t>(nTok) * static_cast<size_t>(dense) * 3u, 0.0);
  e.gm.resize(static_cast<size_t>(nTok) * static_cast<size_t>(dense), 0.0);
  return e;
}

MockLayout makeLayout(int nTok, int dense) {
  MockLayout L;
  L.atomized.resize(static_cast<size_t>(nTok), 0);
  L.start.resize(static_cast<size_t>(nTok), 0);
  L.lddtRep.resize(static_cast<size_t>(nTok), 0);
  for (int t = 0; t < nTok; ++t) {
    L.start[static_cast<size_t>(t)] = t * dense;
    L.lddtRep[static_cast<size_t>(t)] = t * dense;
  }
  return L;
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL chain_crop_nan_test: %s\n", msg);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  bool ok = true;
  std::mt19937_64 rng(12345);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. Non-finite resolved centres (NaN / +Inf / -Inf) must be excluded rather than
  //    producing NaN sort keys (which abort under -D_GLIBCXX_DEBUG or corrupt crop selection).
  {
    const int nPoly = 25;
    MockExample e = makeExample(nPoly, 1);
    MockLayout L = makeLayout(nPoly, 1);
    for (int t = 0; t < nPoly; ++t) {
      e.asym[static_cast<size_t>(t)] = t + 1;
      e.gm[static_cast<size_t>(t)] = 1.0;
      e.xt[static_cast<size_t>(t) * 3u] = static_cast<double>(t) * 10.0;
    }
    // Corrupt three resolved centres with NaN, +Inf, -Inf.
    e.xt[1u * 3u + 0u] = qnan;
    e.xt[2u * 3u + 1u] = inf;
    e.xt[3u * 3u + 2u] = -inf;
    e.preferred = {1};
    const auto got = grad::chainCrop(e, L, rng, 20);
    // Token 0 is ref (x=0), tokens 1,2,3 have non-finite centres and must be excluded;
    // the 20 nearest finite chains are 0 and 4..22.
    std::vector<int> want = {0};
    for (int t = 4; t <= 22; ++t) want.push_back(t);
    ok &= check(got == want, "non-finite centres were not excluded cleanly");
  }

  // 2. Negative e.n must return empty cleanly without size_t wraparound.
  {
    MockExample e;
    e.n = -5;
    MockLayout L;
    const auto got = grad::chainCrop(e, L, rng, 20);
    ok &= check(got.empty(), "negative e.n did not return empty");
  }

  // 3. All resolved centres non-finite falls back cleanly to first nChains polymer chains + preferred.
  {
    const int nPoly = 23;
    MockExample e = makeExample(nPoly, 1);
    MockLayout L = makeLayout(nPoly, 1);
    for (int t = 0; t < nPoly; ++t) {
      e.asym[static_cast<size_t>(t)] = t + 1;
      e.gm[static_cast<size_t>(t)] = 1.0;
      e.xt[static_cast<size_t>(t) * 3u] = qnan;
    }
    e.preferred = {23};
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want;
    for (int t = 0; t < 20; ++t) want.push_back(t);
    want.push_back(22);
    ok &= check(got == want, "all-NaN centres fallback mismatch");
  }

  // 4. Extreme finite coordinates whose squared distance overflows to +Inf must sort cleanly.
  {
    const int nPoly = 24;
    MockExample e = makeExample(nPoly, 1);
    MockLayout L = makeLayout(nPoly, 1);
    for (int t = 0; t < nPoly; ++t) {
      e.asym[static_cast<size_t>(t)] = t + 1;
      e.gm[static_cast<size_t>(t)] = 1.0;
      e.xt[static_cast<size_t>(t) * 3u] = (t == 0) ? 0.0 : ((t % 2 == 0) ? 1e200 : -1e200);
    }
    e.preferred = {1};
    const auto got = grad::chainCrop(e, L, rng, 20);
    ok &= check(got.size() == 20 && got[0] == 0, "overflowing finite d2 crop mismatch");
  }

  // 5. Out-of-bounds centre atom index in layout is safely ignored rather than reading OOB.
  {
    const int nPoly = 22;
    MockExample e = makeExample(nPoly, 1);
    MockLayout L = makeLayout(nPoly, 1);
    for (int t = 0; t < nPoly; ++t) {
      e.asym[static_cast<size_t>(t)] = t + 1;
      e.gm[static_cast<size_t>(t)] = 1.0;
      e.xt[static_cast<size_t>(t) * 3u] = static_cast<double>(t) * 5.0;
    }
    L.lddtRep[1] = 999;  // OOB into e.gm and e.xt
    e.preferred = {1};
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want = {0};
    for (int t = 2; t <= 20; ++t) want.push_back(t);
    ok &= check(got == want, "OOB layout centre index was not skipped safely");
  }

  if (!ok) return 1;
  std::printf("PASS chain_crop_nan_test\n");
  return 0;
}
