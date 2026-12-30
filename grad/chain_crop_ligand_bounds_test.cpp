// Standalone CPU regression for truncated gm/xt and non-positive dense in grad/chain_crop.h
// during ligand-proximity filtering.
#include <cstdio>
#include <random>
#include <vector>
#include "chain_crop.h"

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

}  // namespace

int main() {
  bool ok = true;
  std::mt19937_64 rng(7);

  // 1. Polymer chains > nChains with a ligand chain and truncated gm/xt (< n * dense).
  //    Centre atoms are valid (indices 0..24), while dense=4 implies 26*4=104 atom slots
  //    exceeding the 26-atom gm/xt buffers.
  {
    const int nPoly = 25;
    const int nTok = nPoly + 1;  // last token is a ligand
    MockExample e;
    e.n = nTok;
    e.dense = 4;
    e.asym.resize((size_t)nTok);
    e.isLigand.assign((size_t)nTok, 0);
    for (int t = 0; t < nPoly; ++t) e.asym[(size_t)t] = t + 1;
    e.asym[(size_t)nPoly] = 100;
    e.isLigand[(size_t)nPoly] = 1;
    e.preferred = {1};

    // Only 26 atoms present (indices 0..25), far fewer than nTok * dense = 104.
    e.gm.assign((size_t)nTok, 1.0);
    e.xt.assign((size_t)nTok * 3u, 0.0);
    for (int t = 0; t < nPoly; ++t) e.xt[(size_t)t * 3u] = (double)t * 10.0;
    e.xt[(size_t)nPoly * 3u] = 1.0;  // within 5 A of chain 1

    MockLayout L;
    L.atomized.assign((size_t)nTok, 0);
    L.start.resize((size_t)nTok);
    L.lddtRep.resize((size_t)nTok);
    for (int t = 0; t < nTok; ++t) {
      L.start[(size_t)t] = t;
      L.lddtRep[(size_t)t] = t;
    }

    const auto got = grad::chainCrop(e, L, rng, 20);
    if (got.size() != 20) {
      std::fprintf(stderr, "FAIL truncated gm/xt: expected 20 polymer tokens, got %zu\n", got.size());
      ok = false;
    }
  }

  // 2. Truncated xt (fewer triples than gm entries) must also stay strictly in bounds.
  {
    const int nPoly = 22;
    const int nTok = nPoly + 1;
    MockExample e;
    e.n = nTok;
    e.dense = 2;
    e.asym.resize((size_t)nTok);
    e.isLigand.assign((size_t)nTok, 0);
    for (int t = 0; t < nPoly; ++t) e.asym[(size_t)t] = t + 1;
    e.asym[(size_t)nPoly] = 200;
    e.isLigand[(size_t)nPoly] = 1;
    e.preferred = {1};

    e.gm.assign((size_t)nTok * 2u, 1.0);
    // Only 10 coordinate triples (< nTok * 2 = 46), so atom 10+ has gm=1 but no xt triple.
    e.xt.assign(10u * 3u, 0.0);
    for (int t = 0; t < 10; ++t) e.xt[(size_t)t * 3u] = (double)t * 10.0;

    MockLayout L;
    L.atomized.assign((size_t)nTok, 0);
    L.start.resize((size_t)nTok);
    L.lddtRep.resize((size_t)nTok);
    for (int t = 0; t < nTok; ++t) {
      L.start[(size_t)t] = t;
      L.lddtRep[(size_t)t] = t;
    }

    const auto got = grad::chainCrop(e, L, rng, 20);
    if (got.size() != 10) {
      std::fprintf(stderr, "FAIL truncated xt: expected 10 tokens with valid centres, got %zu\n", got.size());
      ok = false;
    }
  }

  if (!ok) return 1;
  std::puts("PASS chain_crop_ligand_bounds_test");
  return 0;
}
