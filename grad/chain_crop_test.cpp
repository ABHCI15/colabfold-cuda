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

MockExample makeExample(int nTok, int dense) {
  MockExample e;
  e.n = nTok;
  e.dense = dense;
  e.asym.resize((size_t)nTok, 0);
  e.isLigand.resize((size_t)nTok, 0);
  e.xt.resize((size_t)nTok * (size_t)dense * 3, 0.0);
  e.gm.resize((size_t)nTok * (size_t)dense, 0.0);
  return e;
}

MockLayout makeLayout(int nTok, int dense) {
  MockLayout L;
  L.atomized.resize((size_t)nTok, 0);
  L.start.resize((size_t)nTok, 0);
  L.lddtRep.resize((size_t)nTok, 0);
  for (int t = 0; t < nTok; ++t) {
    L.start[(size_t)t] = t * dense;
    L.lddtRep[(size_t)t] = t * dense;
  }
  return L;
}

bool checkVec(const char* name, const std::vector<int>& got, const std::vector<int>& want) {
  if (got == want) return true;
  std::fprintf(stderr, "FAIL chain_crop_test (%s): got %zu tokens, want %zu tokens\n",
               name, got.size(), want.size());
  return false;
}

}  // namespace

int main() {
  bool ok = true;
  std::mt19937_64 rng(42);

  // 1. Ligand-only resolved centre, empty preferred, > nChains polymer chains:
  //    previously returned empty keep instead of falling back to the first nChains polymer chains.
  {
    MockExample e = makeExample(23, 1);
    MockLayout L = makeLayout(23, 1);
    for (int t = 0; t < 22; ++t) {
      e.asym[(size_t)t] = t + 1;
      e.isLigand[(size_t)t] = 0;
    }
    e.asym[22] = 100;
    e.isLigand[22] = 1;
    L.atomized[22] = 1;
    e.gm[22] = 1.0;
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want;
    for (int t = 0; t < 20; ++t) want.push_back(t);
    ok &= checkVec("ligand_only_centres_empty_pref", got, want);
  }

  // 2. Ligand-only resolved centre + resolved non-centre atom on chosen polymer chain within 5 A:
  //    fallback populates chosen/seen so nearby ligand is retained.
  {
    MockExample e = makeExample(23, 2);
    MockLayout L = makeLayout(23, 2);
    for (int t = 0; t < 22; ++t) {
      e.asym[(size_t)t] = t + 1;
      e.isLigand[(size_t)t] = 0;
    }
    // Non-centre atom (slot 1) on polymer chain 1 at (1, 0, 0), within 5 A of ligand at (0, 0, 0).
    e.gm[1] = 1.0;
    e.xt[3] = 1.0;
    e.asym[22] = 100;
    e.isLigand[22] = 1;
    L.atomized[22] = 1;
    e.gm[22 * 2] = 1.0;
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want;
    for (int t = 0; t < 20; ++t) want.push_back(t);
    want.push_back(22);
    ok &= checkVec("ligand_only_centres_keeps_near_ligand", got, want);
  }

  // 3. Ligand-only resolved centre with a preferred polymer chain outside the first nChains:
  //    keeps first nChains polymer chains plus the preferred chain (matches centres.empty()).
  {
    MockExample e = makeExample(23, 1);
    MockLayout L = makeLayout(23, 1);
    for (int t = 0; t < 22; ++t) {
      e.asym[(size_t)t] = t + 1;
      e.isLigand[(size_t)t] = 0;
    }
    e.asym[22] = 100;
    e.isLigand[22] = 1;
    L.atomized[22] = 1;
    e.gm[22] = 1.0;
    e.preferred = {22};
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want;
    for (int t = 0; t < 20; ++t) want.push_back(t);
    want.push_back(21);
    ok &= checkVec("ligand_only_centres_with_preferred", got, want);
  }

  // 4. nChains == 0 with resolved polymer centres and a preferred chain keeps only preferred.
  {
    MockExample e = makeExample(5, 1);
    MockLayout L = makeLayout(5, 1);
    for (int t = 0; t < 5; ++t) {
      e.asym[(size_t)t] = t + 1;
      e.gm[(size_t)t] = 1.0;
      e.xt[(size_t)t * 3] = (double)t * 10.0;
    }
    e.preferred = {3};
    const auto got = grad::chainCrop(e, L, rng, 0);
    ok &= checkVec("zero_nChains_with_preferred", got, {2});
  }

  // 5. nChains == 0 with empty or unmatched preferred never returns empty when e.n > 0.
  {
    MockExample e = makeExample(5, 1);
    MockLayout L = makeLayout(5, 1);
    for (int t = 0; t < 5; ++t) {
      e.asym[(size_t)t] = t + 1;
      e.gm[(size_t)t] = 1.0;
      e.xt[(size_t)t * 3] = (double)t * 10.0;
    }
    const auto gotEmpty = grad::chainCrop(e, L, rng, 0);
    ok &= checkVec("zero_nChains_empty_preferred_falls_back_to_all", gotEmpty, {0, 1, 2, 3, 4});
    e.preferred = {999};
    const auto gotUnmatched = grad::chainCrop(e, L, rng, 0);
    ok &= checkVec("zero_nChains_unmatched_preferred_falls_back_to_all", gotUnmatched, {0, 1, 2, 3, 4});
  }

  // 6. Standard resolved polymer centres + nearby/far ligands keeps nearest nChains + near ligand.
  {
    MockExample e = makeExample(27, 1);
    MockLayout L = makeLayout(27, 1);
    for (int t = 0; t < 25; ++t) {
      e.asym[(size_t)t] = t + 1;
      e.gm[(size_t)t] = 1.0;
      e.xt[(size_t)t * 3] = (double)t * 10.0;
    }
    // Near ligand (within 4 A of chain 1 at x=0) and far ligand (at x=1000).
    e.asym[25] = 100; e.isLigand[25] = 1; L.atomized[25] = 1; e.gm[25] = 1.0; e.xt[25 * 3] = 4.0;
    e.asym[26] = 101; e.isLigand[26] = 1; L.atomized[26] = 1; e.gm[26] = 1.0; e.xt[26 * 3] = 1000.0;
    e.preferred = {1};
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want;
    for (int t = 0; t < 20; ++t) want.push_back(t);
    want.push_back(25);
    ok &= checkVec("normal_resolved_nearest_plus_near_ligand", got, want);
  }

  // 7. All centres unresolved still matches centres.empty() fallback.
  {
    MockExample e = makeExample(22, 1);
    MockLayout L = makeLayout(22, 1);
    for (int t = 0; t < 22; ++t) e.asym[(size_t)t] = t + 1;
    e.preferred = {22};
    const auto got = grad::chainCrop(e, L, rng, 20);
    std::vector<int> want;
    for (int t = 0; t < 20; ++t) want.push_back(t);
    want.push_back(21);
    ok &= checkVec("all_centres_unresolved", got, want);
  }

  if (!ok) return 1;
  std::printf("PASS chain_crop_test\n");
  return 0;
}
