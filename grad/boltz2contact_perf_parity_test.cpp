// 0-ULP bit-exact parity and throughput benchmark for grad/boltz2contact.h.
// c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I. grad/boltz2contact_perf_parity_test.cpp -o /tmp/b2c_perf && /tmp/b2c_perf
#include "grad/boltz2contact.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

// Unmodified reference implementation from origin/faster (c69c480f) for 0-ULP differential testing.
namespace ref_b2contact {

using b2contact::BINDER_POCKET;
using b2contact::Conditioning;
using b2contact::CONTACT;
using b2contact::NONPOLYMER;
using b2contact::Options;
using b2contact::POCKET_BINDER;
using b2contact::PROTEIN;
using b2contact::Rng;
using b2contact::Token;
using b2contact::UNSELECTED;
using b2contact::UNSPECIFIED;

inline Conditioning sample(const std::vector<Token>& T, const Options& o, const Rng& r) {
  if (!std::isfinite(o.pocketProp) || o.pocketProp < 0.0 || o.pocketProp > 1.0)
    throw std::invalid_argument("b2contact::sample: pocketProp must be in [0, 1]");
  if (!std::isfinite(o.contactProp) || o.contactProp < 0.0 || o.contactProp >= 1.0)
    throw std::invalid_argument("b2contact::sample: contactProp must be in [0, 1)");
  if (!std::isfinite(o.cutoffMin) || !std::isfinite(o.cutoffMax) || o.cutoffMin <= 0.0 || o.cutoffMax < o.cutoffMin)
    throw std::invalid_argument("b2contact::sample: invalid cutoff range");
  if (!std::isfinite(o.geometricP) || o.geometricP < 0.0 || o.geometricP > 1.0)
    throw std::invalid_argument("b2contact::sample: geometricP must be in [0, 1]");
  const int n = (int)T.size();
  Conditioning C; C.n = n;
  C.cls.assign((size_t)n * n, UNSELECTED);
  std::vector<double> thr((size_t)n * n, 0.0);
  auto sampleD = [&] { return o.cutoffMin * std::pow(o.cutoffMax / o.cutoffMin, r.random()); };
  if (o.pocketProp > 0) {
    std::vector<int> binders = b2contact::uniqueAsym(T, NONPOLYMER);
    if (binders.empty() && !o.onlyLigandBinderPocket) binders = b2contact::uniqueAsym(T);
    while (r.random() < o.pocketProp) {
      if (binders.empty()) break;
      const int pocketAsym = binders[r.pick((int)binders.size())];
      binders.erase(std::find(binders.begin(), binders.end(), pocketAsym));
      const double cutoff = sampleD();
      const auto bx = b2contact::chainAtoms(T, pocketAsym);
      std::vector<char> pocket(n, 0);
      int count = 0;
      for (int i = 0; i < n; ++i) {
        const Token& t = T[i];
        if (t.mol == NONPOLYMER || t.asym == pocketAsym || !t.resolved) continue;
        if (t.atoms.empty() || bx.empty()) throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");
        float m = INFINITY;
        bool hasNan = false;
        for (const auto& a : t.atoms) {
          for (const auto& b : bx) {
            const float d = b2contact::dist32(a, b);
            if (std::isnan(d)) { hasNan = true; break; }
            if (d < m) m = d;
          }
          if (hasNan) break;
        }
        if (!hasNan && (double)m < cutoff) { pocket[i] = 1; ++count; }
      }
      if (!count) continue;
      if (o.geometricP > 0) {
        const long g = r.geometric(o.geometricP);
        if (g < 1) throw std::invalid_argument("b2contact::sample: geometric draw must be >= 1");
        const int k = (g >= (long)count - 1) ? count : (int)(g + 1);
        std::vector<int> trueIdx; for (int i = 0; i < n; ++i) if (pocket[i]) trueIdx.push_back(i);
        const std::vector<int> pickd = r.sample(count, k);
        std::fill(pocket.begin(), pocket.end(), 0);
        for (int s : pickd) pocket[trueIdx[s]] = 1;
      }
      for (int i = 0; i < n; ++i) if (T[i].asym == pocketAsym) for (int j = 0; j < n; ++j) if (pocket[j]) {
        C.cls[(size_t)i * n + j] = BINDER_POCKET; thr[(size_t)i * n + j] = cutoff; }
      for (int i = 0; i < n; ++i) if (pocket[i]) for (int j = 0; j < n; ++j) if (T[j].asym == pocketAsym) {
        C.cls[(size_t)i * n + j] = POCKET_BINDER; thr[(size_t)i * n + j] = cutoff; }
    }
  }
  auto setContact = [&](int a, int b) { C.cls[(size_t)a * n + b] = CONTACT; C.cls[(size_t)b * n + a] = CONTACT; };
  if (o.contactProp > 0) {
    while (r.random() < o.contactProp) {
      const double cutoff = sampleD();
      const std::vector<int> chains = o.onlyPPContact ? b2contact::uniqueAsym(T, PROTEIN) : b2contact::uniqueAsym(T);
      if (chains.size() > 1) {
        const int chain = chains[r.pick((int)chains.size())];
        const auto cx = b2contact::chainAtoms(T, chain);
        std::vector<int> others;
        for (int other : chains) {
          if (other == chain) continue;
          for (const auto& t : T) {
            if (t.asym != other || t.atoms.empty()) continue;
            if (b2contact::within64(cx, t.atoms, cutoff)) { others.push_back(other); break; }
          }
        }
        if (others.empty()) continue;
        const int other = others[r.pick((int)others.size())];
        std::vector<std::pair<int, int>> pairs;
        for (int a = 0; a < n; ++a) {
          if (T[a].asym != chain || T[a].atoms.empty()) continue;
          for (int b = 0; b < n; ++b)
            if (T[b].asym == other && !T[b].atoms.empty() && b2contact::within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
        }
        if (pairs.empty()) throw std::runtime_error("assert len(pairs) > 0");
        const auto p = pairs[r.pick((int)pairs.size())];
        setContact(p.first, p.second);
      } else if (!o.onlyPPContact) {
        std::vector<std::pair<int, int>> pairs;
        for (int a = 0; a < n; ++a) {
          if (T[a].atoms.empty()) continue;
          for (int b = 0; b < n; ++b) {
            if (std::llabs((long long)T[a].res - (long long)T[b].res) <= 8 || T[b].atoms.empty()) continue;
            if (b2contact::within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
          }
        }
        if (!pairs.empty()) { const auto p = pairs[r.pick((int)pairs.size())]; setContact(p.first, p.second); }
      }
    }
  }
  bool any = false; for (int c : C.cls) any = any || c != UNSELECTED;
  if (!any) std::fill(C.cls.begin(), C.cls.end(), (int)UNSPECIFIED);
  C.thr.resize(thr.size());
  for (size_t k = 0; k < thr.size(); ++k) C.thr[k] = (float)thr[k];
  return C;
}

}  // namespace ref_b2contact

static void assertExactSample(const char* tag, const std::vector<b2contact::Token>& T,
                              const b2contact::Options& o, uint64_t seed) {
  std::mt19937_64 gRef(seed), gOpt(seed);
  auto rRef = b2contact::engineRng(gRef);
  auto rOpt = b2contact::engineRng(gOpt);

  bool threwRef = false, threwOpt = false;
  std::string errRef, errOpt;
  b2contact::Conditioning cRef, cOpt;
  try {
    cRef = ref_b2contact::sample(T, o, rRef);
  } catch (const std::exception& e) {
    threwRef = true;
    errRef = e.what();
  }
  try {
    cOpt = b2contact::sample(T, o, rOpt);
  } catch (const std::exception& e) {
    threwOpt = true;
    errOpt = e.what();
  }

  if (threwRef != threwOpt || errRef != errOpt) {
    std::fprintf(stderr, "FAIL exception parity on %s: ref(%d '%s') vs opt(%d '%s')\n",
                 tag, (int)threwRef, errRef.c_str(), (int)threwOpt, errOpt.c_str());
    std::exit(1);
  }
  if (threwRef) return;

  // Verify identical RNG stream consumption!
  const uint64_t nextRef = gRef(), nextOpt = gOpt();
  if (nextRef != nextOpt) {
    std::fprintf(stderr, "FAIL RNG stream desync on %s (nextRef=%llu vs nextOpt=%llu)\n",
                 tag, (unsigned long long)nextRef, (unsigned long long)nextOpt);
    std::exit(1);
  }

  if (cRef.n != cOpt.n || cRef.cls != cOpt.cls || cRef.thr.size() != cOpt.thr.size() ||
      (!cRef.thr.empty() && std::memcmp(cRef.thr.data(), cOpt.thr.data(), cRef.thr.size() * sizeof(float)) != 0)) {
    std::fprintf(stderr, "FAIL 0-ULP output parity on %s (n=%d)\n", tag, cRef.n);
    std::exit(1);
  }
}

static std::vector<b2contact::Token> buildComplexTokens(int nProteinChains, int lenPerChain,
                                                        int nLigandChains, int ligTokens, uint64_t seed,
                                                        double residueRadius = 2.4) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::vector<b2contact::Token> T;
  T.reserve((size_t)(nProteinChains * lenPerChain + nLigandChains * ligTokens));

  int asym = (seed & 1) ? -20 : 1;
  std::vector<std::array<double, 3>> chainCenters;

  for (int c = 0; c < nProteinChains; ++c) {
    const int curAsym = asym;
    asym += 1 + (int)(rng() % 3);
    // Realistic folded globule (~3.8 A C-alpha steps, Rg ~ 2.2 * L^(1/3) A) with inter- & intra-chain contacts
    double x = 22.0 * (c % 3), y = 22.0 * ((c / 3) % 3), z = 22.0 * (c / 9);
    for (int r = 0; r < lenPerChain; ++r) {
      const double ox = 22.0 * (c % 3), oy = 22.0 * ((c / 3) % 3), oz = 22.0 * (c / 9);
      x += 3.8 * N(rng) + 0.025 * (ox - x);
      y += 3.8 * N(rng) + 0.025 * (oy - y);
      z += 3.8 * N(rng) + 0.025 * (oz - z);
      b2contact::Token t;
      t.asym = curAsym;
      t.res = r + 1;
      t.mol = (c % 5 == 4) ? b2contact::RNA : b2contact::PROTEIN;
      t.resolved = U(rng) > 0.04;
      const int na = 5 + (int)(rng() % 8);
      t.atoms.resize((size_t)na);
      for (int a = 0; a < na; ++a) {
        t.atoms[a] = {
            (float)(x + residueRadius * N(rng)),
            (float)(y + residueRadius * N(rng)),
            (float)(z + residueRadius * N(rng)),
        };
      }
      T.push_back(std::move(t));
      if (r == lenPerChain / 2) chainCenters.push_back({x, y, z});
    }
  }

  for (int l = 0; l < nLigandChains; ++l) {
    const int curAsym = asym++;
    std::array<double, 3> base = {0.0, 0.0, 0.0};
    if (!chainCenters.empty()) base = chainCenters[(size_t)l % chainCenters.size()];
    for (int k = 0; k < ligTokens; ++k) {
      b2contact::Token t;
      t.asym = curAsym;
      t.res = k + 1;
      t.mol = b2contact::NONPOLYMER;
      t.resolved = true;
      const int na = 1 + (int)(rng() % 4);
      for (int a = 0; a < na; ++a) {
        t.atoms.push_back({
            (float)(base[0] + 3.0 * N(rng)),
            (float)(base[1] + 3.0 * N(rng)),
            (float)(base[2] + 3.0 * N(rng)),
        });
      }
      T.push_back(std::move(t));
    }
  }
  return T;
}

int main(int argc, char** argv) {
  const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);

  // 1. Edge, exception, NaN/Inf, huge-coordinate (1e30f UBSan guard), and wide-residue (>15 A, 4 A cutoff) tests
  {
    b2contact::Options active;
    active.pocketProp = 0.75;
    active.contactProp = 0.75;

    assertExactSample("empty_tokens", {}, active, 1);

    // Wide residues (radius 9.0 A -> >25 A diameter) with tight cutoff [4.0, 4.5] to stress inflated voxel grid
    b2contact::Options tight = active;
    tight.cutoffMin = 4.0;
    tight.cutoffMax = 4.5;
    auto wideMulti = buildComplexTokens(4, 60, 2, 4, 101, /*residueRadius=*/9.0);
    for (uint64_t s = 0; s < 25; ++s) assertExactSample("wide_residue_multi", wideMulti, tight, 500 + s);
    auto wideSingle = buildComplexTokens(1, 180, 0, 0, 102, /*residueRadius=*/9.0);
    for (uint64_t s = 0; s < 25; ++s) assertExactSample("wide_residue_single", wideSingle, tight, 600 + s);

    // Partial-chain NaN (one token of chain 0 has NaN, earlier token of chain 0 touches chain 1!)
    auto partialNan = buildComplexTokens(3, 30, 1, 2, 202);
    partialNan[15].atoms[0][0] = std::numeric_limits<float>::quiet_NaN();
    for (uint64_t s = 0; s < 20; ++s) assertExactSample("partial_chain_nan", partialNan, active, 700 + s);

    // Astronomical finite coordinates (1e30f) ensuring zero float-to-int overflow UB
    auto hugeCoords = buildComplexTokens(3, 40, 1, 2, 303);
    hugeCoords[0].atoms[0][0] = 1e30f;
    hugeCoords[50].atoms[0][0] = -1e30f;
    for (uint64_t s = 0; s < 15; ++s) assertExactSample("huge_1e30_coords", hugeCoords, active, 800 + s);

    // Empty-atom binder / empty-atom chain exception parity
    auto emptyChain = buildComplexTokens(2, 10, 1, 1, 404);
    emptyChain.back().atoms.clear();  // empty ligand binder
    for (uint64_t s = 0; s < 10; ++s) assertExactSample("empty_ligand_binder", emptyChain, active, 900 + s);
    for (int i = 0; i < 10; ++i) emptyChain[i].atoms.clear();  // entire chain 0 empty
    for (uint64_t s = 0; s < 10; ++s) assertExactSample("empty_polymer_chain", emptyChain, active, 950 + s);

    // 1-ULP IEEE-754 cutoff boundary parity (cutoffMin == cutoffMax == 6.0)
    b2contact::Options exactCut;
    exactCut.pocketProp = 0.9;
    exactCut.contactProp = 0.9;
    exactCut.cutoffMin = 6.0;
    exactCut.cutoffMax = 6.0;
    exactCut.geometricP = 0.0;
    float f6 = 6.0f;
    for (int ulp = -4; ulp <= 4; ++ulp) {
      float fx = f6;
      for (int k = 0; k < std::abs(ulp); ++k) fx = std::nextafter(fx, ulp < 0 ? 0.0f : 100.0f);
      std::vector<b2contact::Token> bnd = {
          {0, 0, b2contact::NONPOLYMER, true, {{{0.0f, 0.0f, 0.0f}}}},
          {1, 0, b2contact::PROTEIN, true, {{{fx, 0.0f, 0.0f}}}},
          {1, 20, b2contact::PROTEIN, true, {{{0.0f, fx, 0.0f}}}},
      };
      assertExactSample("ulp_boundary_multi", bnd, exactCut, 1100 + (uint64_t)(ulp + 4));
      std::vector<b2contact::Token> bnd1 = {
          {0, 0, b2contact::PROTEIN, true, {{{0.0f, 0.0f, 0.0f}}}},
          {0, 20, b2contact::PROTEIN, true, {{{fx, 0.0f, 0.0f}}}},
      };
      assertExactSample("ulp_boundary_single", bnd1, exactCut, 1200 + (uint64_t)(ulp + 4));
    }
  }

  // 2. Randomized 0-ULP + RNG-stream-sync fuzzing across train & val settings
  const int nComplexes = quick ? 20 : 80;
  for (int i = 0; i < nComplexes; ++i) {
    std::mt19937_64 r(20000 + i);
    const int nProt = 1 + (int)(r() % 6);
    const int len = 20 + (int)(r() % 90);
    const int nLig = (int)(r() % 4);
    const int ligToks = 1 + (int)(r() % 6);
    auto T = buildComplexTokens(nProt, len, nLig, ligToks, 30000 + i);

    b2contact::Options o;
    // Alternate realistic default (0.15/0.15) and high-activity (0.65/0.65) draws so multi-draw loops are heavily tested
    if (i % 3 == 0) {
      o.pocketProp = 0.15;
      o.contactProp = 0.15;
    } else {
      o.pocketProp = 0.65;
      o.contactProp = 0.65;
    }
    o.geometricP = (i % 4 == 0) ? 0.0 : 0.3;
    o.onlyLigandBinderPocket = (i & 1) != 0;
    o.onlyPPContact = (i & 2) != 0;

    for (int d = 0; d < 6; ++d) {
      char tag[64];
      std::snprintf(tag, sizeof(tag), "rand_%d_draw_%d", i, d);
      assertExactSample(tag, T, o, 80000 + (uint64_t)i * 10 + (uint64_t)d);
    }
  }

  // 3. Throughput benchmarks across realistic Boltz-2 training crop regimes
  struct Bench {
    const char* name;
    std::vector<b2contact::Token> T;
    b2contact::Options opts;
    int drawsPerSweep;
  };
  b2contact::Options defaultTrain;  // 0.15 / 0.15 (realistic mixed conditioned + unconditioned distribution)
  b2contact::Options activeCond;    // 0.60 / 0.60 (heavy pocket + contact conditioning)
  activeCond.pocketProp = 0.60;
  activeCond.contactProp = 0.60;

  std::vector<Bench> benches = {
      {"train_default_hetero_512tok", buildComplexTokens(4, 124, 2, 8, 7001), defaultTrain, quick ? 20 : 120},
      {"conditioned_hetero_512tok", buildComplexTokens(4, 124, 2, 8, 7002), activeCond, quick ? 10 : 50},
      {"conditioned_single_512tok", buildComplexTokens(1, 512, 0, 0, 7003), activeCond, quick ? 10 : 40},
      {"conditioned_8chain_768tok", buildComplexTokens(8, 94, 2, 8, 7004), activeCond, quick ? 8 : 30},
  };

  const int sweeps = quick ? 1 : 5;
  std::printf("PASS boltz2contact_perf_parity_test (%d complexes x 6 draws + edge/UBSan cases 0-ULP exact)\n",
              nComplexes);
  for (const auto& b : benches) {
    for (int d = 0; d < 10; ++d) assertExactSample(b.name, b.T, b.opts, 555000 + (uint64_t)d);

    std::vector<double> refMs, optMs;
    for (int s = 0; s < sweeps; ++s) {
      auto t0 = std::chrono::steady_clock::now();
      for (int d = 0; d < b.drawsPerSweep; ++d) {
        std::mt19937_64 g(990000 + (uint64_t)d);
        (void)ref_b2contact::sample(b.T, b.opts, b2contact::engineRng(g));
      }
      auto t1 = std::chrono::steady_clock::now();
      for (int d = 0; d < b.drawsPerSweep; ++d) {
        std::mt19937_64 g(990000 + (uint64_t)d);
        (void)b2contact::sample(b.T, b.opts, b2contact::engineRng(g));
      }
      auto t2 = std::chrono::steady_clock::now();
      refMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / b.drawsPerSweep);
      optMs.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count() / b.drawsPerSweep);
    }
    std::sort(refMs.begin(), refMs.end());
    std::sort(optMs.begin(), optMs.end());
    const double rm = refMs[refMs.size() / 2];
    const double om = optMs[optMs.size() / 2];
    std::printf("  %-30s ref %7.3f ms -> opt %7.3f ms (%5.2fx)\n", b.name, rm, om, rm / om);
  }
  return 0;
}
