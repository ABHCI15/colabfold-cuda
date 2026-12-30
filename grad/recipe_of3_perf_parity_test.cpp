// Host parity + paired benchmark for Of3Recipe (grad/recipe_of3.h).
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

// Minimal host stubs matching grad/test_of3_msa_step.cpp (no CUDA/NCCL required).
struct Example {
  int n = 0, P = 0, dense = 0;
  double resolution = 2.0, weight = 1.0;
  std::string set = "pdb";
  std::vector<int> asym, isDna, isRna, isLigand, msaCode;
  std::vector<float> msaDel, msaMask;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm;
  size_t atoms() const { return (size_t)n * dense; }
};
struct ParamStub { std::string name; };
struct ParamSetStub { std::vector<ParamStub*> all; };
struct OptStub { std::vector<int> frozen; };
struct OptimizerSetup { ParamSetStub ps; mutable OptStub opt; };
struct Dev {};
struct Sampler {};
struct Losses { double total = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, mse = 0, bond = 0, lddt = 0; };
struct CropWeights { double a = 0, b = 0, c = 0; };
namespace g {
  using real = float;
  namespace af3 { struct ConfidenceHead { int PB = 50, NB = 64; }; }
}
namespace of3 {
  struct Layout {};
  struct PermInput {};
  struct DiffusionWeights { double mse = 4, bond = 0, lddt = 4, dna = 5, rna = 5, ligand = 10, sigmaData = 16; bool rf3Lddt = false; };
  struct DiffOut { double mse = 0, bond = 0, lddt = 0, total = 0; };
  inline void permuteTruth(const PermInput&, const std::vector<int>&, const std::vector<double>&, std::vector<double>&, std::vector<double>&, void*, bool) {}
  inline double distogramLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double plddtLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double pdeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double paeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double resolvedLoss(const Layout&, const std::vector<double>&, const g::real*, double, double*) { return 0; }
  inline DiffOut diffusionLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, double, const DiffusionWeights&, std::vector<double>*, double, const std::function<double(double, std::vector<double>*)>&, const std::vector<double>*) { return {}; }
}
inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, CropWeights, std::mt19937_64&, std::string&) { return {}; }

#include "recipe_of3.h"

using Clock = std::chrono::steady_clock;

static double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

static void mix(uint64_t& h, const void* p, size_t n) noexcept {
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static uint64_t hashExample(const Example& e, std::mt19937_64& gen) {
  uint64_t h = 14695981039346656037ULL;
  mix(h, &e.n, sizeof(e.n));
  mix(h, &e.P, sizeof(e.P));
  mix(h, e.msaCode.data(), e.msaCode.size() * sizeof(int));
  mix(h, e.msaDel.data(), e.msaDel.size() * sizeof(float));
  mix(h, e.msaMask.data(), e.msaMask.size() * sizeof(float));
  mix(h, e.msaPaired.data(), e.msaPaired.size() * sizeof(char));
  mix(h, e.msaPairedCell.data(), e.msaPairedCell.size() * sizeof(unsigned char));
  const uint64_t nextRng = gen();
  mix(h, &nextRng, sizeof(nextRng));
  return h;
}

static Example makeBlockDiag(int chains, int tokPerChain, int paired, int rowsPerChain, bool withCell, bool sparse = false) {
  Example e;
  e.n = chains * tokPerChain;
  e.P = paired + chains * rowsPerChain;
  e.asym.resize(e.n);
  for (int c = 0; c < chains; ++c) {
    for (int t = 0; t < tokPerChain; ++t) e.asym[c * tokPerChain + t] = c;
  }
  e.msaCode.assign((size_t)e.P * e.n, 21);
  e.msaDel.assign((size_t)e.P * e.n, 0.f);
  e.msaMask.assign((size_t)e.P * e.n, 0.f);
  e.msaPaired.assign((size_t)e.P, 0);
  if (withCell) e.msaPairedCell.assign((size_t)e.P * e.n, 0);
  for (int r = 0; r < paired; ++r) {
    e.msaPaired[r] = 1;
    for (int t = 0; t < e.n; ++t) {
      e.msaCode[(size_t)r * e.n + t] = (r + t) % 20;
      e.msaDel[(size_t)r * e.n + t] = 0.05f * (float)(r % 4);
      e.msaMask[(size_t)r * e.n + t] = 1.f;
      if (withCell) e.msaPairedCell[(size_t)r * e.n + t] = (unsigned char)((r + t) & 1);
    }
  }
  for (int c = 0; c < chains; ++c) {
    const int t0 = c * tokPerChain;
    for (int i = 0; i < rowsPerChain; ++i) {
      const int r = paired + c * rowsPerChain + i;
      if (sparse && (i % 3 == 0)) continue;  // all-gap row
      for (int t = 0; t < tokPerChain; ++t) {
        if (sparse && t < tokPerChain - 3) continue;  // hit only near chain end
        e.msaCode[(size_t)r * e.n + t0 + t] = (c * 7 + i + t) % 20;
        e.msaDel[(size_t)r * e.n + t0 + t] = (float)(t % 3) * 0.1f;
        e.msaMask[(size_t)r * e.n + t0 + t] = 1.f;
        if (withCell) e.msaPairedCell[(size_t)r * e.n + t0 + t] = (unsigned char)((i + t) & 1);
      }
    }
  }
  return e;
}

static Example makeInterleaved(int chains, int tokPerChain, int paired, int totalUnpaired) {
  Example e;
  e.n = chains * tokPerChain;
  e.P = paired + totalUnpaired;
  e.asym.resize(e.n);
  for (int t = 0; t < e.n; ++t) e.asym[t] = (t % chains) * 10 + 1;  // non-contiguous, non-zero asym IDs
  e.msaCode.assign((size_t)e.P * e.n, 21);
  e.msaDel.assign((size_t)e.P * e.n, 0.f);
  e.msaMask.assign((size_t)e.P * e.n, 0.f);
  e.msaPaired.assign((size_t)e.P, 0);
  e.msaPairedCell.assign((size_t)e.P * e.n, 0);
  for (int r = 0; r < paired; ++r) {
    e.msaPaired[r] = 1;
    for (int t = 0; t < e.n; ++t) {
      e.msaCode[(size_t)r * e.n + t] = t % 20;
      e.msaMask[(size_t)r * e.n + t] = 1.f;
    }
  }
  for (int i = 0; i < totalUnpaired; ++i) {
    const int r = paired + i;
    const int c1 = i % chains;
    const int c2 = (i + 1) % chains;
    for (int t = 0; t < e.n; ++t) {
      const int cid = (t % chains);
      if (cid == c1 || (i % 5 == 0 && cid == c2)) {
        e.msaCode[(size_t)r * e.n + t] = (r + t) % 20;
        e.msaDel[(size_t)r * e.n + t] = 0.25f;
        e.msaMask[(size_t)r * e.n + t] = 1.f;
        e.msaPairedCell[(size_t)r * e.n + t] = (unsigned char)(r & 3);
      }
    }
  }
  return e;
}

// The fixtures above leave msaDel at 0 - the value an unwritten cell has - on the last token of every span, and
// give no chain a span longer than one token unless it is its only span. Here three chains are cut into spans of
// 5, 4, 3, 6, 2 and 1 tokens, and every cell a chain owns holds a deletion value, a mask and a paired-cell byte that
// are not the defaults. Some rows are a chain's by mask but all gap, or by residue but masked out: not its rows.
// (contiguous: the same rows over three chains of one span each, which the step reads by another path)
static Example makeSplitSpans(int paired, int unpaired, bool contiguous = false) {
  Example e;
  const int spanChain[6] = {0, 1, 0, 2, 1, 2}, spanLen[6] = {5, 4, 3, 6, 2, 1};
  const int wholeLen[3] = {8, 6, 7};
  if (contiguous) for (int c = 0; c < 3; ++c) e.asym.insert(e.asym.end(), wholeLen[c], c * 5 + 2);
  else for (int s = 0; s < 6; ++s) e.asym.insert(e.asym.end(), spanLen[s], spanChain[s] * 5 + 2);
  e.n = (int)e.asym.size();
  e.P = paired + unpaired;
  e.msaCode.assign((size_t)e.P * e.n, 21);
  e.msaDel.assign((size_t)e.P * e.n, 0.f);
  e.msaMask.assign((size_t)e.P * e.n, 0.f);
  e.msaPaired.assign((size_t)e.P, 0);
  e.msaPairedCell.assign((size_t)e.P * e.n, 0);
  for (int r = 0; r < e.P; ++r) {
    const int i = r - paired;
    if (r < paired) e.msaPaired[r] = 1;
    for (int t = 0; t < e.n; ++t) {
      const int chain = (e.asym[t] - 2) / 5;
      const bool own = r < paired || chain == i % 3 || (i % 4 == 0 && chain == (i + 1) % 3);
      if (!own) continue;
      const size_t at = (size_t)r * e.n + t;
      e.msaCode[at] = (r * 7 + t) % 20;
      e.msaDel[at] = 0.5f + 0.01f * (float)((r * 31 + t) % 97);
      e.msaMask[at] = 1.f;
      e.msaPairedCell[at] = (unsigned char)(1 + (r + t) % 250);
      if (r >= paired && i % 11 == 5) e.msaCode[at] = 21;      // masked in, but a gap
      if (r >= paired && i % 13 == 7) e.msaMask[at] = 0.f;     // a residue, but masked out
    }
  }
  return e;
}

static Example makeDisordered(int n, int dense) {
  Example e;
  e.n = n;
  e.dense = dense;
  e.set = "disordered";
  e.resolution = 2.0;
  e.isDna.assign(n, 0);
  e.isRna.assign(n, 0);
  e.isLigand.assign(n, 0);
  for (int t = 0; t < n; ++t) {
    if (t % 11 == 0) e.isDna[t] = 1;
    else if (t % 13 == 0) e.isRna[t] = 1;
    else if (t % 17 == 0) e.isLigand[t] = 1;
  }
  return e;
}

// The step as it stood before the single-pass rewrite (492e0df1^): one scan of every token for each chain and each
// row, and a token-by-token copy. The hashes below are printed, not compared, so this is what holds msaStep to
// "bit-exact": every field of the Example, and the generator's next draw.
static void referenceMsaStep(Example& e, std::mt19937_64& gen) {
  const int n = e.n;
  int paired = 0; while (paired < e.P && e.msaPaired[paired]) ++paired;
  const int lim = std::max(0, 16384 - paired);
  std::vector<int> chains; for (int t = 0; t < n; ++t) if (!std::count(chains.begin(), chains.end(), e.asym[t])) chains.push_back(e.asym[t]);
  std::vector<std::vector<int>> chainKept(chains.size());
  int maxUnpaired = 0;
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const int c = chains[ci];
    std::vector<int> rows;
    for (int r = paired; r < e.P; ++r) {
      bool own = false;
      for (int t = 0; t < n && !own; ++t) own = e.asym[t] == c && e.msaMask[(size_t)r * n + t] > 0 && e.msaCode[(size_t)r * n + t] != 21;
      if (own) rows.push_back(r);
    }
    if (rows.empty() || lim == 0) continue;
    const int k = std::uniform_int_distribution<int>(1, (int)rows.size())(gen);
    std::vector<int> idx(rows.size()); for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    for (int i = 0; i < k; ++i) std::swap(idx[i], idx[std::uniform_int_distribution<int>(i, (int)idx.size() - 1)(gen)]);
    idx.resize(k); std::sort(idx.begin(), idx.end()); if ((int)idx.size() > lim) idx.resize(lim);
    chainKept[ci].reserve(idx.size());
    for (int i : idx) chainKept[ci].push_back(rows[i]);
    maxUnpaired = std::max(maxUnpaired, (int)chainKept[ci].size());
  }
  const int newP = paired + maxUnpaired;
  std::vector<int> code((size_t)newP * n, 21);
  std::vector<float> del((size_t)newP * n, 0.f), mask((size_t)newP * n, 0.f);
  std::vector<char> pr((size_t)newP, 0);
  std::vector<unsigned char> cell(e.msaPairedCell.empty() ? 0 : (size_t)newP * n, 0);
  for (int r = 0; r < paired; ++r) {
    pr[r] = e.msaPaired[r];
    std::copy_n(&e.msaCode[(size_t)r * n], n, &code[(size_t)r * n]);
    std::copy_n(&e.msaDel[(size_t)r * n], n, &del[(size_t)r * n]);
    std::copy_n(&e.msaMask[(size_t)r * n], n, &mask[(size_t)r * n]);
    if (!cell.empty()) std::copy_n(&e.msaPairedCell[(size_t)r * n], n, &cell[(size_t)r * n]);
  }
  for (size_t ci = 0; ci < chains.size(); ++ci) {
    const int c = chains[ci];
    for (size_t j = 0; j < chainKept[ci].size(); ++j) {
      const int srcR = chainKept[ci][j], dstR = paired + (int)j;
      for (int t = 0; t < n; ++t) {
        if (e.asym[t] != c) continue;
        code[(size_t)dstR * n + t] = e.msaCode[(size_t)srcR * n + t];
        del[(size_t)dstR * n + t] = e.msaDel[(size_t)srcR * n + t];
        mask[(size_t)dstR * n + t] = e.msaMask[(size_t)srcR * n + t];
        if (!cell.empty()) cell[(size_t)dstR * n + t] = e.msaPairedCell[(size_t)srcR * n + t];
      }
    }
  }
  e.msaCode.swap(code); e.msaDel.swap(del); e.msaMask.swap(mask); e.msaPaired.swap(pr); e.msaPairedCell.swap(cell); e.P = newP;
}

static int failures = 0, checks = 0;
static void expect(bool ok, const char* what, const char* name, unsigned long long seed) {
  ++checks;
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL %s: %s (seed %llu)\n", name, what, seed);
}

// Field by field rather than by hash, so a failure names what moved. The floats are compared as bytes.
template <class T> static bool sameBytes(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}
static void expectMsaStep(const Of3Recipe& recipe, const char* name, const Example& src, uint64_t seed) {
  Example got = src, want = src;
  std::mt19937_64 genGot(seed), genWant(seed);
  recipe.msaStep(got, genGot);
  referenceMsaStep(want, genWant);
  expect(got.n == want.n && got.P == want.P, "n or P differs from the reference step", name, seed);
  expect(sameBytes(got.msaCode, want.msaCode), "msaCode differs from the reference step", name, seed);
  expect(sameBytes(got.msaDel, want.msaDel), "msaDel differs from the reference step", name, seed);
  expect(sameBytes(got.msaMask, want.msaMask), "msaMask differs from the reference step", name, seed);
  expect(sameBytes(got.msaPaired, want.msaPaired), "msaPaired differs from the reference step", name, seed);
  expect(sameBytes(got.msaPairedCell, want.msaPairedCell), "msaPairedCell differs from the reference step", name, seed);
  expect(genGot() == genWant(), "the generator was advanced differently from the reference step", name, seed);
}

int main(int argc, char** argv) {
  bool dump = false, bench = false;
  int scale = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--dump")) dump = true;
    else if (!std::strcmp(argv[i], "--bench")) bench = true;
    else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) scale = std::stoi(argv[++i]);
  }

  Of3Recipe recipe;

  if (dump || !bench) {
    auto chk = [&](const char* name, const Example& src, uint64_t seed) {
      Example e = src;
      std::mt19937_64 gen(seed);
      recipe.msaStep(e, gen);
      std::printf("%s=%016llx\n", name, (unsigned long long)hashExample(e, gen));
      // (the printed seed, then others: k and the rows drawn differ with each)
      expectMsaStep(recipe, name, src, seed);
      for (uint64_t s = 1; s <= 8; ++s) expectMsaStep(recipe, name, src, seed * 1000 + s);
    };
    chk("block6", makeBlockDiag(6, 64, 16, 336, false), 42);
    chk("block6_cell", makeBlockDiag(6, 64, 16, 336, true), 1337);
    chk("block4_sparse", makeBlockDiag(4, 64, 8, 256, true, true), 99);
    chk("interleaved", makeInterleaved(4, 32, 4, 508), 7);
    chk("single", makeBlockDiag(1, 256, 4, 1024, false), 2025);
    chk("split_spans", makeSplitSpans(3, 90), 11);
    chk("gap_rows", makeSplitSpans(3, 90, true), 13);

    // Edge cases: empty P, empty n, all-paired, empty-chain rows, lim == 0
    {
      Example emptyP;
      emptyP.n = 10; emptyP.P = 0; emptyP.asym.assign(10, 0);
      std::mt19937_64 g(1);
      recipe.msaStep(emptyP, g);
      std::printf("emptyP=%016llx\n", (unsigned long long)hashExample(emptyP, g));
      {
        Example src; src.n = 10; src.P = 0; src.asym.assign(10, 0);
        expectMsaStep(recipe, "emptyP", src, 1);
        std::mt19937_64 fresh(1);
        recipe.msaStep(src, fresh);
        expect(src.P == 0 && src.n == 10 && fresh() == std::mt19937_64(1)(), "an empty MSA was changed or drew", "emptyP", 1);
      }

      Example emptyN;
      emptyN.n = 0; emptyN.P = 4; emptyN.msaPaired = {1, 0, 0, 0};
      std::mt19937_64 g2(2);
      recipe.msaStep(emptyN, g2);
      std::printf("emptyN=%016llx\n", (unsigned long long)hashExample(emptyN, g2));
      {
        // (not through the reference step, which takes the address of row 0 of an empty matrix)
        Example src; src.n = 0; src.P = 4; src.msaPaired = {1, 0, 0, 0};
        std::mt19937_64 fresh(2);
        recipe.msaStep(src, fresh);
        expect(src.P == 1 && src.msaPaired == std::vector<char>{1} && src.msaCode.empty() && fresh() == std::mt19937_64(2)(),
               "no tokens: the paired row was not kept alone, or it drew", "emptyN", 2);
      }

      Example limZero;
      limZero.n = 4; limZero.P = 16385; limZero.asym = {0, 0, 1, 1};
      limZero.msaCode.assign((size_t)limZero.P * 4, 1);
      limZero.msaDel.assign((size_t)limZero.P * 4, 0.f);
      limZero.msaMask.assign((size_t)limZero.P * 4, 1.f);
      limZero.msaPaired.assign(limZero.P, 1);
      limZero.msaPaired[16384] = 0;
      std::mt19937_64 g3(3);
      recipe.msaStep(limZero, g3);
      const uint64_t drawZero = g3();
      std::printf("limZero_P=%d rng=%016llx\n", limZero.P, (unsigned long long)drawZero);
      // 16384 paired rows leave no room: the unpaired row goes, the paired block stays as it was, and nothing is drawn.
      expect(limZero.P == 16384, "a full paired block did not drop the unpaired row", "limZero", 3);
      expect(drawZero == std::mt19937_64(3)(), "a full paired block drew from the generator", "limZero", 3);
      expect(limZero.msaPaired == std::vector<char>(16384, 1) && limZero.msaCode == std::vector<int>((size_t)16384 * 4, 1) &&
             limZero.msaDel == std::vector<float>((size_t)16384 * 4, 0.f) && limZero.msaMask == std::vector<float>((size_t)16384 * 4, 1.f),
             "a full paired block was not kept as it was", "limZero", 3);

      Example limExact;
      limExact.n = 4; limExact.P = 16384; limExact.asym = {0, 0, 1, 1};
      limExact.msaCode.assign((size_t)limExact.P * 4, 1);
      limExact.msaDel.assign((size_t)limExact.P * 4, 0.f);
      limExact.msaMask.assign((size_t)limExact.P * 4, 1.f);
      limExact.msaPaired.assign(limExact.P, 1);
      std::mt19937_64 g4(4);
      recipe.msaStep(limExact, g4);
      const uint64_t drawExact = g4();
      std::printf("limExact_P=%d rng=%016llx\n", limExact.P, (unsigned long long)drawExact);
      expect(limExact.P == 16384 && drawExact == std::mt19937_64(4)(), "an all-paired MSA was changed or drew", "limExact", 4);
      expect(limExact.msaPaired == std::vector<char>(16384, 1) && limExact.msaCode == std::vector<int>((size_t)16384 * 4, 1) &&
             limExact.msaDel == std::vector<float>((size_t)16384 * 4, 0.f) && limExact.msaMask == std::vector<float>((size_t)16384 * 4, 1.f),
             "an all-paired MSA was not kept as it was", "limExact", 4);
    }

    // Check begin() disordered lossAtom (including dense == 0)
    {
      const Example dis = makeDisordered(384, 24);
      of3::Layout lay;
      std::mt19937_64 g(5);
      auto ex = recipe.begin(dis, dis, lay, g, false);
      uint64_t h = 14695981039346656037ULL;
      mix(h, ex.lossAtom.data(), ex.lossAtom.size() * sizeof(double));
      std::printf("begin_dis=%016llx\n", (unsigned long long)h);
      // A disordered example's loss is the protein's alone: every atom slot of a protein token, none of the others.
      std::vector<double> want(dis.atoms(), 0.0);
      int proteinTokens = 0;
      for (int t = 0; t < dis.n; ++t) {
        if (dis.isDna[t] || dis.isRna[t] || dis.isLigand[t]) continue;
        ++proteinTokens;
        for (int k = 0; k < dis.dense; ++k) want[(size_t)t * dis.dense + k] = 1.0;
      }
      expect(proteinTokens > 0 && proteinTokens < dis.n, "the fixture does not mix protein with other tokens", "begin_dis", 5);
      expect(ex.lossAtom == want, "lossAtom is not 1 on protein tokens and 0 elsewhere", "begin_dis", 5);

      const Example dis0 = makeDisordered(16, 0);
      auto ex0 = recipe.begin(dis0, dis0, lay, g, false);
      std::printf("begin_dis0_sz=%zu\n", ex0.lossAtom.size());
      expect(ex0.lossAtom.empty(), "dense == 0 left atoms in lossAtom", "begin_dis0", 5);
    }

    // Check templateDraw, optimizer finetune3, configure, setWeight
    {
      std::mt19937_64 g(6);
      auto td = recipe.templateDraw(12, 32, g);
      uint64_t h = 14695981039346656037ULL;
      mix(h, td.data(), td.size() * sizeof(int));
      std::printf("templateDraw=%016llx\n", (unsigned long long)h);
      // One seed can draw k = 0, and then the hash above is of nothing. Over many seeds: at most four, each a
      // different template of the l, every count from 0 to 4 seen, and each template drawn at least once.
      bool sizes[5] = {}, drawn[12] = {};
      for (uint64_t seed = 1; seed <= 256; ++seed) {
        std::mt19937_64 gs(seed);
        const std::vector<int> t = recipe.templateDraw(12, 32, gs);
        bool ok = t.size() <= 4;
        for (size_t i = 0; ok && i < t.size(); ++i) {
          ok = t[i] >= 0 && t[i] < 12 && std::count(t.begin(), t.end(), t[i]) == 1;
          if (ok) drawn[t[i]] = true;
        }
        expect(ok, "more than four templates, a repeated one, or one out of range", "templateDraw", seed);
        if (ok) sizes[t.size()] = true;
        // Fewer than five tokens, or no templates: none, and nothing drawn.
        std::mt19937_64 gf(seed), gz(seed);
        expect(recipe.templateDraw(12, 4, gf).empty() && gf() == std::mt19937_64(seed)(), "a chain under five tokens drew", "templateDraw", seed);
        expect(recipe.templateDraw(0, 32, gz).empty() && gz() == std::mt19937_64(seed)(), "no templates, yet it drew", "templateDraw", seed);
      }
      expect(std::count(sizes, sizes + 5, true) == 5, "not every count from 0 to 4 was drawn in 256 seeds", "templateDraw", 0);
      expect(std::count(drawn, drawn + 12, true) == 12, "a template was never drawn in 256 seeds", "templateDraw", 0);
    }
  }

  if (bench) {
    const Example b6 = makeBlockDiag(6, 64, 16, 336, false);
    const Example b6c = makeBlockDiag(6, 64, 16, 336, true);
    const Example b4s = makeBlockDiag(4, 64, 8, 512, true, true);
    const Example bil = makeInterleaved(4, 32, 4, 508);
    const Example b1 = makeBlockDiag(1, 256, 4, 2048, false);
    const Example bdis = makeDisordered(512, 24);
    of3::Layout lay;

    auto runMsa = [&](const char* name, int reps, const Example& tpl, uint64_t seedBase) {
      double totalMs = 0.0;
      uint64_t sink = 0;
      for (int r = 0; r < reps; ++r) {
        Example e = tpl;
        std::mt19937_64 g(seedBase + r);
        auto t0 = Clock::now();
        recipe.msaStep(e, g);
        auto t1 = Clock::now();
        totalMs += elapsedMs(t0, t1);
        sink += (uint64_t)e.P;
      }
      std::printf("%-26s %8.3f ms (reps=%d sink=%llu)\n", name, totalMs / reps, reps, (unsigned long long)sink);
    };
    auto run = [](const char* name, int reps, auto fn) {
      auto t0 = Clock::now();
      uint64_t sink = 0;
      for (int r = 0; r < reps; ++r) sink += fn(r);
      auto t1 = Clock::now();
      std::printf("%-26s %8.3f ms (reps=%d sink=%llu)\n", name, elapsedMs(t0, t1) / reps, reps, (unsigned long long)sink);
    };

    runMsa("msaStep_block6_2032x384", 8 * scale, b6, 100);
    runMsa("msaStep_block6cell_2032", 8 * scale, b6c, 200);
    runMsa("msaStep_sparse4_2056x256", 8 * scale, b4s, 300);
    runMsa("msaStep_interleaved_4c", 16 * scale, bil, 400);
    runMsa("msaStep_single_2052x256", 8 * scale, b1, 500);
    run("begin_disordered_512x24", 1000 * scale, [&](int r) {
      std::mt19937_64 g(600 + r);
      auto ex = recipe.begin(bdis, bdis, lay, g, false);
      return (uint64_t)ex.lossAtom[0] + ex.lossAtom.size();
    });
  }
  if (dump || !bench) {
    std::printf("%d checks, %d failed\n", checks, failures);
    if (failures) return 1;
  }
  return 0;
}
