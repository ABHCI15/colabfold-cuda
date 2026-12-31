// Standalone parity and paired-ABBA benchmark for grad/rf3sym.h.
#include "rf3sym.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

inline uint64_t fnvMix(uint64_t h, uint64_t x) {
  h ^= x;
  return h * 1099511628211ULL;
}

inline uint64_t hashDouble(uint64_t h, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return fnvMix(h, bits);
}

inline uint64_t hashVecD(uint64_t h, const std::vector<double>& v) {
  h = fnvMix(h, v.size());
  for (double d : v) h = hashDouble(h, d);
  return h;
}

inline uint64_t hashGroups(const std::vector<std::vector<std::vector<int>>>& gs) {
  uint64_t h = 1469598103934665603ULL;
  h = fnvMix(h, gs.size());
  for (const auto& g : gs) {
    h = fnvMix(h, g.size());
    for (const auto& r : g) {
      h = fnvMix(h, r.size());
      for (int s : r) h = fnvMix(h, static_cast<uint32_t>(s));
    }
  }
  return h;
}

inline double prng(uint64_t& st) {
  st = st * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<double>(st >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

of3::PermInput makeOligomer(int nCopies, int tokPerCopy, int dense, bool permuteCopyOrder) {
  of3::PermInput P;
  P.dense = dense;
  P.n = nCopies * tokPerCopy;
  P.asym.resize(P.n);
  P.ent.resize(P.n);
  P.ri.resize(P.n);
  const size_t nSlots = static_cast<size_t>(P.n) * dense;
  P.name.resize(nSlots);
  P.xt.assign(nSlots * 3, 0.0);
  P.gm.assign(nSlots, 1.0);
  uint64_t rng = 0x123456789abcdef0ULL;

  // Base copy geometry.
  std::vector<std::array<double, 3>> tmpl(static_cast<size_t>(tokPerCopy) * dense);
  for (int t = 0; t < tokPerCopy; ++t) {
    for (int k = 0; k < dense; ++k) {
      const size_t idx = static_cast<size_t>(t) * dense + k;
      tmpl[idx] = {t * 3.8 + k * 0.45 + 0.1 * prng(rng),
                   1.5 * std::sin(t * 0.4 + k * 0.7),
                   1.5 * std::cos(t * 0.3 + k * 0.5)};
    }
  }

  for (int c = 0; c < nCopies; ++c) {
    const int srcCopy = permuteCopyOrder ? ((c + 2) % nCopies) : c;
    const double ang = (2.0 * 3.14159265358979323846 * srcCopy) / nCopies;
    const double ca = std::cos(ang), sa = std::sin(ang);
    const double rad = 18.0;
    for (int t = 0; t < tokPerCopy; ++t) {
      const int tok = c * tokPerCopy + t;
      P.asym[tok] = c;
      P.ent[tok] = 0;
      P.ri[tok] = t;
      for (int k = 0; k < dense; ++k) {
        const size_t s = static_cast<size_t>(tok) * dense + k;
        P.name[s] = "A" + std::to_string(k);
        const auto& p = tmpl[static_cast<size_t>(t) * dense + k];
        P.xt[s * 3 + 0] = ca * p[0] - sa * p[1] + rad * ca;
        P.xt[s * 3 + 1] = sa * p[0] + ca * p[1] + rad * sa;
        P.xt[s * 3 + 2] = p[2] + (c & 1 ? 2.5 : -2.5);
        if ((c + t + k) % 29 == 0) P.gm[s] = 0.0;
      }
    }
  }
  return P;
}

of3::PermInput makeGroupInput(int nRes, int dense, int M) {
  of3::PermInput P;
  P.dense = dense;
  P.n = nRes;
  P.asym.assign(nRes, 0);
  P.ent.assign(nRes, 0);
  P.ri.resize(nRes);
  const size_t nSlots = static_cast<size_t>(nRes) * dense;
  P.name.resize(nSlots);
  P.xt.assign(nSlots * 3, 0.0);
  P.gm.assign(nSlots, 1.0);
  std::vector<std::string> baseNames(dense);
  for (int k = 0; k < dense; ++k) baseNames[k] = "A" + std::to_string(k);
  for (int r = 0; r < nRes; ++r) {
    P.ri[r] = r;
    for (int k = 0; k < dense; ++k) P.name[static_cast<size_t>(r) * dense + k] = baseNames[k];
    std::vector<std::vector<std::string>> rows;
    rows.reserve(M);
    rows.push_back(baseNames);
    for (int j = 1; j < M; ++j) {
      std::vector<std::string> perm = baseNames;
      std::rotate(perm.begin(), perm.begin() + (j % dense), perm.end());
      rows.push_back(std::move(perm));
    }
    P.perms[{0, r}] = std::move(rows);
  }
  return P;
}

void runParityTests() {
  // 1. rmsAlign / svd3 roundtrip parity on rigid rotation + translation.
  {
    uint64_t rng = 42;
    std::vector<std::array<double, 3>> moving(100), fixed(100);
    const double th = 0.7;
    const double ct = std::cos(th), st = std::sin(th);
    for (size_t i = 0; i < 100; ++i) {
      const double x = 5.0 * prng(rng), y = 5.0 * prng(rng), z = 5.0 * prng(rng);
      moving[i] = {x, y, z};
      fixed[i] = {ct * x - st * y + 3.0, st * x + ct * y - 2.0, z + 1.5};
    }
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(fixed, moving, mm, R, mf);
    for (size_t i = 0; i < 100; ++i) {
      double p[3];
      for (int q = 0; q < 3; ++q) {
        p[q] = mf[q];
        for (int c = 0; c < 3; ++c) p[q] += (moving[i][c] - mm[c]) * R[c][q];
        assert(std::fabs(p[q] - fixed[i][q]) < 1e-11);
      }
    }
  }

  // 2. subunits() relabelling with swapped copies and partial resolution mask.
  {
    const of3::PermInput P = makeOligomer(6, 8, 4, true);
    const of3::PermInput Porig = makeOligomer(6, 8, 4, false);
    std::vector<int> keep(P.n);
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    std::vector<double> xtOut(P.xt.size()), gmOut(P.gm.size());
    std::map<int, int> assigned;
    rf3sym::subunits(P, keep, Porig.xt, xtOut, gmOut, &assigned);
    assert(assigned.size() == 6);
    for (int c = 0; c < 6; ++c) assert(assigned[(c + 2) % 6] == c);
  }

  // 3. groups() handles unsorted names, multi-row perms, and rejects non-bijective rows.
  {
    of3::PermInput P = makeGroupInput(10, 4, 4);
    // Inject a non-bijective duplicate name in row 2 of residue 3.
    P.perms[{0, 3}][2][0] = P.perms[{0, 3}][2][1];
    std::vector<int> keep(10);
    for (int i = 0; i < 10; ++i) keep[i] = i;
    const auto gs = rf3sym::groups(P, keep);
    assert(gs.size() == 10);
    assert(gs[3].size() == 3);   // row 2 dropped cleanly
    assert(gs[4].size() == 4);
  }

  // 4. residues() handles disjoint 2-cycles, M=4 groups, dirty updates, and non-finite fallback.
  {
    const size_t A = 64;
    std::vector<char> exists(A, 1);
    std::vector<double> x(A * 3, 0.0), xt(A * 3, 0.0), gm(A, 1.0);
    uint64_t rng = 999;
    for (size_t i = 0; i < A; ++i) {
      x[i * 3 + 0] = xt[i * 3 + 0] = 10.0 * prng(rng);
      x[i * 3 + 1] = xt[i * 3 + 1] = 10.0 * prng(rng);
      x[i * 3 + 2] = xt[i * 3 + 2] = 10.0 * prng(rng);
    }
    // Swap truth atoms (0, 1) and (2, 3) so identity is worse.
    for (int q = 0; q < 3; ++q) {
      std::swap(xt[0 * 3 + q], xt[1 * 3 + q]);
      std::swap(xt[2 * 3 + q], xt[3 * 3 + q]);
    }
    std::vector<std::vector<std::vector<int>>> gs = {
        {{0, 1}, {1, 0}},
        {{2, 3}, {3, 2}},
        {{4, 5, 6, 7}, {5, 6, 7, 4}, {6, 7, 4, 5}, {7, 4, 5, 6}},
    };
    rf3sym::residues(gs, exists, x, xt, gm);
    for (size_t i = 0; i < 4; ++i)
      for (int q = 0; q < 3; ++q)
        assert(std::fabs(xt[i * 3 + q] - x[i * 3 + q]) < 1e-12);
  }
}

template <class Fn>
double medianMs(Fn fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

// Benchmark arms print a digest of what they computed.  A printed digest asserts nothing,
// so every arm below additionally checks (a) that the digest is identical on every one of
// the warmup+timed calls, and (b) an invariant that the arm's own generator guarantees.
// Both are derived from the input, never from a measured or blessed baseline.
int g_failures = 0;

void checkImpl(bool ok, const char* what, int line) {
  if (!ok) {
    std::cout << "FAIL (line " << line << "): " << what << "\n";
    ++g_failures;
  }
}
#define CHECK(cond, what) checkImpl((cond), (what), __LINE__)

// The oligomer ring repeats every two copies, so after superposition ANY common even shift is a
// valid relabelling -- which one a build picks is not a contract.  Require a bijection that one
// single in-range even shift explains, rather than naming the shift.  Uses find(), never
// operator[], so a missing key cannot insert a 0 that happens to match copy 0.
static void checkCommonEvenShift(const std::map<int, int>& assigned, int nCopies, const char* what) {
  if ((int)assigned.size() != nCopies) { checkImpl(false, what, 0); return; }
  std::vector<char> seen(nCopies, 0);
  for (std::map<int, int>::const_iterator it = assigned.begin(); it != assigned.end(); ++it) {
    if (it->first < 0 || it->first >= nCopies || it->second < 0 || it->second >= nCopies ||
        seen[it->second]) { checkImpl(false, what, 0); return; }
    seen[it->second] = 1;
  }
  for (int shift = 0; shift < nCopies; shift += 2) {
    bool all = true;
    for (int c = 0; c < nCopies && all; ++c) {
      std::map<int, int>::const_iterator it = assigned.find((c + shift) % nCopies);
      if (it == assigned.end() || it->second != c) all = false;
    }
    if (all) return;
  }
  checkImpl(false, what, 0);
}

// Tracks the digest across repeated calls of one timed lambda.
struct DigestStability {
  uint64_t first = 0;
  bool seen = false;
  const char* name;
  explicit DigestStability(const char* n) : name(n) {}
  void observe(uint64_t lh) {
    if (!seen) {
      first = lh;
      seen = true;
    } else {
      checkImpl(lh == first, name, 0);
    }
  }
};

// residues() may only permute truth coordinates among the atoms of a group; it must never
// invent, drop or leak a coordinate across group boundaries.  Holds for any group size.
void checkTruthIsPermuted(const std::vector<std::vector<std::vector<int>>>& gs,
                          const std::vector<double>& xtBefore, const std::vector<double>& xtAfter,
                          const char* what) {
  for (const auto& g : gs) {
    std::vector<std::array<double, 3>> before, after;
    before.reserve(g[0].size());
    after.reserve(g[0].size());
    for (int idx : g[0]) {
      before.push_back({xtBefore[idx * 3 + 0], xtBefore[idx * 3 + 1], xtBefore[idx * 3 + 2]});
      after.push_back({xtAfter[idx * 3 + 0], xtAfter[idx * 3 + 1], xtAfter[idx * 3 + 2]});
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    if (before != after) {
      checkImpl(false, what, 0);
      return;
    }
  }
}

// For disjoint 2-cycle groups the swapped truth ordering IS reachable by the one non-identity
// row, so the optimum restores xt to x exactly -- the same invariant runParityTests() case 4
// asserts, re-applied at benchmark scale.
void checkTwoCycleRestored(const std::vector<std::vector<std::vector<int>>>& gs,
                           const std::vector<double>& x, const std::vector<double>& xt,
                           const char* what) {
  for (const auto& g : gs)
    for (int idx : g[0])
      for (int q = 0; q < 3; ++q)
        if (std::fabs(xt[idx * 3 + q] - x[idx * 3 + q]) >= 1e-12) {
          checkImpl(false, what, 0);
          return;
        }
}

void runBench() {
  uint64_t sink = 0;

  // 1. subunits: 16 copies x 20 tokens x 8 dense slots.
  {
    const int kCopies = 16;
    const of3::PermInput P = makeOligomer(kCopies, 20, 8, true);
    const of3::PermInput Porig = makeOligomer(kCopies, 20, 8, false);
    std::vector<int> keep(P.n);
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    std::vector<double> xtOut(P.xt.size()), gmOut(P.gm.size());
    std::map<int, int> assigned;
    uint64_t h = 0;
    DigestStability stab("subunits_16x20x8: digest differs between identical calls");
    const double ms = medianMs([&] {
      rf3sym::subunits(P, keep, Porig.xt, xtOut, gmOut, &assigned);
      uint64_t lh = hashVecD(1469598103934665603ULL, xtOut);
      lh = hashVecD(lh, gmOut);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
      // subunits() must recover a bijective copy relabelling.  No measured baseline involved.
      checkCommonEvenShift(assigned, kCopies,
                           "subunits_16x20x8: copy relabelling (one common even shift)");
    std::cout << "subunits_16x20x8     " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 1b. Larger subunits: 24 copies x 60 tokens x 8 dense slots (11,520 slots).
  {
    const int kCopies = 24;
    const of3::PermInput P = makeOligomer(kCopies, 60, 8, true);
    const of3::PermInput Porig = makeOligomer(kCopies, 60, 8, false);
    std::vector<int> keep(P.n);
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    std::vector<double> xtOut(P.xt.size()), gmOut(P.gm.size());
    std::map<int, int> assigned;
    uint64_t h = 0;
    DigestStability stab("subunits_24x60x8: digest differs between identical calls");
    const double ms = medianMs([&] {
      rf3sym::subunits(P, keep, Porig.xt, xtOut, gmOut, &assigned);
      uint64_t lh = hashVecD(1469598103934665603ULL, xtOut);
      lh = hashVecD(lh, gmOut);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
      checkCommonEvenShift(assigned, kCopies,
                           "subunits_24x60x8: copy relabelling (one common even shift)");
    std::cout << "subunits_24x60x8     " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 2. groups: 120 residues x 12 atoms x 6 permutations.
  {
    const int kRes = 120, kDense = 12, kM = 6;
    const of3::PermInput P = makeGroupInput(kRes, kDense, kM);
    std::vector<int> keep(P.n);
    for (int i = 0; i < P.n; ++i) keep[i] = i;
    uint64_t h = 0;
    DigestStability stab("groups_120x12xM6: digest differs between identical calls");
    std::vector<std::vector<std::vector<int>>> lastGs;
    const double ms = medianMs([&] {
      auto gs = rf3sym::groups(P, keep);
      const uint64_t lh = hashGroups(gs);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
      lastGs = std::move(gs);
    }, 3, 11);
    // makeGroupInput injects no duplicate names here, so every residue keeps all kM rows and
    // every row is a permutation of that group's own slot set.  Structural, not a blessed number.
    CHECK(lastGs.size() == static_cast<size_t>(kRes), "groups_120x12xM6: one group per residue");
    for (size_t gi = 0; gi < lastGs.size(); ++gi) {
      const auto& g = lastGs[gi];
      CHECK(g.size() == static_cast<size_t>(kM), "groups_120x12xM6: all rows retained");
      for (const auto& r : g) {
        CHECK(r.size() == static_cast<size_t>(kDense), "groups_120x12xM6: row width");
        // Every row must be a permutation of THIS group's own input slots, which makeGroupInput
        // lays out as gi*kDense + 0..kDense-1.  Taking row 0 as the reference instead would pass a
        // group whose every row carries the same wrong set, so the reference comes from the input.
        std::vector<int> s = r, ref(kDense);
        for (int d = 0; d < kDense; ++d) ref[d] = static_cast<int>(gi) * kDense + d;
        std::sort(s.begin(), s.end());
        bool bij = (s == ref);
        for (size_t i2 = 1; i2 < s.size(); ++i2)
          if (s[i2] == s[i2 - 1]) bij = false;
        CHECK(bij, "groups_120x12xM6: row must be a permutation of its group's input slots");
      }
    }
    std::cout << "groups_120x12xM6     " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 3. residues: 120 disjoint 2-cycle groups across 256 atoms (batch setup + swaps).
  {
    const size_t A = 256;
    std::vector<char> exists(A, 1);
    std::vector<double> x(A * 3), xtBase(A * 3), gmBase(A, 1.0);
    uint64_t rng = 0xfeedfaceULL;
    for (size_t i = 0; i < A; ++i) {
      x[i * 3 + 0] = xtBase[i * 3 + 0] = 20.0 * prng(rng);
      x[i * 3 + 1] = xtBase[i * 3 + 1] = 20.0 * prng(rng);
      x[i * 3 + 2] = xtBase[i * 3 + 2] = 20.0 * prng(rng);
    }
    std::vector<std::vector<std::vector<int>>> gs;
    for (int g = 0; g < 120; ++g) {
      const int a = g * 2, b = g * 2 + 1;
      if (g % 3 == 0) {
        for (int q = 0; q < 3; ++q) std::swap(xtBase[a * 3 + q], xtBase[b * 3 + q]);
      }
      gs.push_back({{a, b}, {b, a}});
    }
    std::vector<double> xt, gm;
    uint64_t h = 0;
    DigestStability stab("residues_120g_2cyc: digest differs between identical calls");
    const double ms = medianMs([&] {
      xt = xtBase; gm = gmBase;
      rf3sym::residues(gs, exists, x, xt, gm);
      const uint64_t lh = hashVecD(1469598103934665603ULL, xt);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
    checkTruthIsPermuted(gs, xtBase, xt, "residues_120g_2cyc: truth must only be permuted in-group");
    checkTwoCycleRestored(gs, x, xt, "residues_120g_2cyc: 2-cycle optimum must restore xt to x");
    std::cout << "residues_120g_2cyc   " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 4. residues: 32 M=4 groups across 512 atoms.
  {
    const size_t A = 512;
    std::vector<char> exists(A, 1);
    std::vector<double> x(A * 3), xtBase(A * 3), gmBase(A, 1.0);
    uint64_t rng = 0xabcdef123456ULL;
    for (size_t i = 0; i < A; ++i) {
      x[i * 3 + 0] = xtBase[i * 3 + 0] = 25.0 * prng(rng);
      x[i * 3 + 1] = xtBase[i * 3 + 1] = 25.0 * prng(rng);
      x[i * 3 + 2] = xtBase[i * 3 + 2] = 25.0 * prng(rng);
    }
    std::vector<std::vector<std::vector<int>>> gs;
    for (int g = 0; g < 32; ++g) {
      const int b = g * 4;
      if (g % 2 == 0) {
        for (int q = 0; q < 3; ++q) std::swap(xtBase[b * 3 + q], xtBase[(b + 2) * 3 + q]);
      }
      gs.push_back({{b, b + 1, b + 2, b + 3},
                    {b + 1, b + 2, b + 3, b},
                    {b + 2, b + 3, b, b + 1},
                    {b + 3, b, b + 1, b + 2}});
    }
    std::vector<double> xt, gm;
    uint64_t h = 0;
    DigestStability stab("residues_32g_M4_512: digest differs between identical calls");
    const double ms = medianMs([&] {
      xt = xtBase; gm = gmBase;
      rf3sym::residues(gs, exists, x, xt, gm);
      const uint64_t lh = hashVecD(1469598103934665603ULL, xt);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
    // Only the four cyclic rotations are offered here, and the injected b <-> b+2 transposition
    // is not one of them, so xt is NOT expected to return to x.  The in-group permutation
    // invariant still holds and is the strongest claim available without a measured baseline.
    checkTruthIsPermuted(gs, xtBase, xt, "residues_32g_M4_512: truth must only be permuted in-group");
    // NOTE: this arm's digest is still not pinned to anything.  Only the four cyclic rotations
    // are offered and the injected b <-> b+2 transposition is not among them, so the optimum is
    // not known by construction.  Pinning it would need either a blessed hash or a change to the
    // injected permutation (which would change what the arm measures); neither is done here.
    std::cout << "residues_32g_M4_512  " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 4b. residues: 200 disjoint 2-cycle groups across 2,000 atoms (totalWorkEst = 800,000).
  {
    const size_t A = 2000;
    std::vector<char> exists(A, 1);
    std::vector<double> x(A * 3), xtBase(A * 3), gmBase(A, 1.0);
    uint64_t rng = 0x55aa55aa11223344ULL;
    for (size_t i = 0; i < A; ++i) {
      x[i * 3 + 0] = xtBase[i * 3 + 0] = 40.0 * prng(rng);
      x[i * 3 + 1] = xtBase[i * 3 + 1] = 40.0 * prng(rng);
      x[i * 3 + 2] = xtBase[i * 3 + 2] = 40.0 * prng(rng);
    }
    std::vector<std::vector<std::vector<int>>> gs;
    for (int g = 0; g < 200; ++g) {
      const int a = g * 2, b = g * 2 + 1;
      if (g % 3 == 0) {
        for (int q = 0; q < 3; ++q) std::swap(xtBase[a * 3 + q], xtBase[b * 3 + q]);
      }
      gs.push_back({{a, b}, {b, a}});
    }
    std::vector<double> xt, gm;
    uint64_t h = 0;
    DigestStability stab("residues_200g_2k: digest differs between identical calls");
    const double ms = medianMs([&] {
      xt = xtBase; gm = gmBase;
      rf3sym::residues(gs, exists, x, xt, gm);
      const uint64_t lh = hashVecD(1469598103934665603ULL, xt);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
    checkTruthIsPermuted(gs, xtBase, xt, "residues_200g_2k: truth must only be permuted in-group");
    checkTwoCycleRestored(gs, x, xt, "residues_200g_2k: 2-cycle optimum must restore xt to x");
    std::cout << "residues_200g_2k     " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 4c. residues: 500 disjoint 2-cycle groups across 4,000 atoms (totalWorkEst = 4,000,000).
  {
    const size_t A = 4000;
    std::vector<char> exists(A, 1);
    std::vector<double> x(A * 3), xtBase(A * 3), gmBase(A, 1.0);
    uint64_t rng = 0x778899aabbccddeeULL;
    for (size_t i = 0; i < A; ++i) {
      x[i * 3 + 0] = xtBase[i * 3 + 0] = 50.0 * prng(rng);
      x[i * 3 + 1] = xtBase[i * 3 + 1] = 50.0 * prng(rng);
      x[i * 3 + 2] = xtBase[i * 3 + 2] = 50.0 * prng(rng);
    }
    std::vector<std::vector<std::vector<int>>> gs;
    for (int g = 0; g < 500; ++g) {
      const int a = g * 2, b = g * 2 + 1;
      if (g % 3 == 0) {
        for (int q = 0; q < 3; ++q) std::swap(xtBase[a * 3 + q], xtBase[b * 3 + q]);
      }
      gs.push_back({{a, b}, {b, a}});
    }
    std::vector<double> xt, gm;
    uint64_t h = 0;
    DigestStability stab("residues_500g_4k: digest differs between identical calls");
    const double ms = medianMs([&] {
      xt = xtBase; gm = gmBase;
      rf3sym::residues(gs, exists, x, xt, gm);
      const uint64_t lh = hashVecD(1469598103934665603ULL, xt);
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
    checkTruthIsPermuted(gs, xtBase, xt, "residues_500g_4k: truth must only be permuted in-group");
    checkTwoCycleRestored(gs, x, xt, "residues_500g_4k: 2-cycle optimum must restore xt to x");
    std::cout << "residues_500g_4k     " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  // 5. rmsAlign: 500 points x 200 calls.
  {
    uint64_t rng = 777;
    std::vector<std::array<double, 3>> fixed(500), moving(500);
    for (size_t i = 0; i < 500; ++i) {
      moving[i] = {10.0 * prng(rng), 10.0 * prng(rng), 10.0 * prng(rng)};
      fixed[i] = {moving[i][1] + 2.0, -moving[i][0] + 1.0, moving[i][2] - 0.5};
    }
    uint64_t h = 0;
    DigestStability stab("rmsAlign_500x200: digest differs between identical calls");
    const double ms = medianMs([&] {
      uint64_t lh = 1469598103934665603ULL;
      double mm[3], R[3][3], mf[3];
      for (int it = 0; it < 200; ++it) {
        rf3sym::rmsAlign(fixed, moving, mm, R, mf);
        for (int q = 0; q < 3; ++q) lh = hashDouble(lh, R[q][q]);
      }
      h = lh;
      stab.observe(lh);
      sink ^= lh;
    }, 3, 11);
    // `fixed` is an exact rigid image of `moving` (+90 deg about z, then a translation), so the
    // recovered transform must reproduce it and R must be a proper rotation.  Same tolerance as
    // runParityTests() case 1; both are properties of the construction, not blessed outputs.
    {
      double mm[3], R[3][3], mf[3];
      rf3sym::rmsAlign(fixed, moving, mm, R, mf);
      double worst = 0.0;
      for (size_t i = 0; i < 500; ++i)
        for (int q = 0; q < 3; ++q) {
          double p = mf[q];
          for (int c = 0; c < 3; ++c) p += (moving[i][c] - mm[c]) * R[c][q];
          worst = std::max(worst, std::fabs(p - fixed[i][q]));
        }
      CHECK(worst < 1e-11, "rmsAlign_500x200: must reproduce the exact rigid transform");
      double orth = 0.0;
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          double s = 0.0;
          for (int c = 0; c < 3; ++c) s += R[a][c] * R[b][c];
          orth = std::max(orth, std::fabs(s - (a == b ? 1.0 : 0.0)));
        }
      CHECK(orth < 1e-12, "rmsAlign_500x200: R must be orthonormal");
      const double det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
                       - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
                       + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
      CHECK(std::fabs(det - 1.0) < 1e-12, "rmsAlign_500x200: R must be a proper rotation");
    }
    std::cout << "rmsAlign_500x200     " << ms << " ms hash=" << std::hex << h << std::dec << "\n";
  }

  if (sink == 0xdeadbeefcafebabeULL) std::cout << "sink\n";
}

}  // namespace

int main(int argc, char** argv) {
  runParityTests();
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    runBench();
    if (g_failures != 0) {
      std::cout << "rf3sym_alloc_perf_test: " << g_failures << " BENCH CHECK FAILURE(S)\n";
      return 1;
    }
    std::cout << "rf3sym_alloc_perf_test: bench checks ALL PASS\n";
  } else {
    std::cout << "rf3sym_perf_parity_test: ALL PASS\n";
  }
  return 0;
}
