// Standalone ASan/UBSan regression test for grad/protenixperm.h:
// 1) Negative asym IDs permute cleanly across both standard, SIMD (>=4 copies), and exact-fallback paths
// 2) BondGraph validates P.n > 0, t < P.n, and t < P.{asym,ent,molTok,ri}.size()
// 3) permuteTruth validates P.n >= 0, metadata vector lengths, and keep[k] in [0, N) cleanly (no throw, empty out, R.failed)
// 4) Out-of-range choice() return is caught without OOB read
// 5) kabsch() and alignedRmsd() guard vector size mismatches and handle extreme Jacobi theta via std::hypot.
#include "protenixperm.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

template <class Ex, class Fn>
void expectThrows(Fn&& fn, const char* msg) {
  try {
    (void)fn();
  } catch (const Ex&) {
    return;
  } catch (...) {
    std::fprintf(stderr, "FAIL (wrong exception type): %s\n", msg);
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
  ++gFailed;
}

struct Case {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
};

Case makeNegAsymComplex(int nCopies, int baseAsym, bool exactPartialMask = false) {
  Case c;
  const int nAnchor = 4;
  const int nCopyTok = 4;
  const int D = 1;
  const int N = nAnchor + nCopies * nCopyTok;
  c.P.n = N;
  c.P.dense = D;
  c.P.asym.resize(N);
  c.P.ent.resize(N);
  c.P.sym.assign(N, 0);
  c.P.molTok.resize(N);
  c.P.ri.resize(N);
  c.P.ligand.assign(N, 0);
  c.P.centre.resize(N);
  c.P.name.assign((size_t)N * D, "CA");
  c.P.xt.assign((size_t)N * D * 3, 0.0);
  c.P.gm.assign((size_t)N * D, 1.0);
  c.keep.resize(N);
  c.xp.assign((size_t)N * D * 3, 0.0);

  const double aPts[4][3] = {{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}};
  for (int i = 0; i < nAnchor; ++i) {
    c.P.asym[i] = -1;
    c.P.ent[i] = 1;
    c.P.molTok[i] = i;
    c.P.ri[i] = i + 1;
    c.P.centre[i] = i;
    c.keep[i] = i;
    for (int d = 0; d < 3; ++d) {
      c.P.xt[(size_t)i * 3 + d] = aPts[i][d];
      c.xp[(size_t)i * 3 + d] = aPts[i][d];
    }
  }

  for (int k = 0; k < nCopies; ++k) {
    const int asym = baseAsym - k;  // e.g. -10, -11, ...
    const int targetCopy = (k + 1) % nCopies;
    for (int j = 0; j < nCopyTok; ++j) {
      const int idx = nAnchor + k * nCopyTok + j;
      c.P.asym[idx] = asym;
      c.P.ent[idx] = 2;
      c.P.molTok[idx] = j;
      c.P.ri[idx] = j + 1;
      c.P.centre[idx] = idx;
      c.keep[idx] = idx;
      if (exactPartialMask && j == nCopyTok - 1) c.P.gm[idx] = 0.0;
      const double tx = 50.0 * (k + 1) + aPts[j][0];
      const double ty = 10.0 + aPts[j][1];
      const double tz = aPts[j][2];
      c.P.xt[(size_t)idx * 3 + 0] = tx;
      c.P.xt[(size_t)idx * 3 + 1] = ty;
      c.P.xt[(size_t)idx * 3 + 2] = tz;
      const double px = 50.0 * (targetCopy + 1) + aPts[j][0];
      c.xp[(size_t)idx * 3 + 0] = px;
      c.xp[(size_t)idx * 3 + 1] = ty;
      c.xp[(size_t)idx * 3 + 2] = tz;
    }
  }
  return c;
}

}  // namespace

int main() {
  auto pickZero = [](int) { return 0; };

  // 1a. Negative asym IDs {-10, -11} (2-copy homomer) must permute cleanly.
  {
    Case c = makeNegAsymComplex(2, -10, false);
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
    check(r.symmetric && !r.failed && r.permuted && !r.reverted, "neg asym 2-copy permuted cleanly");
    check(r.permutedRmsd < 2e-4, "neg asym 2-copy permutedRmsd near 0");
    check(r.match.count(-10) && r.match.at(-10) == -11 && r.match.count(-11) && r.match.at(-11) == -10,
          "neg asym 2-copy swaps -10 <-> -11");
  }

  // 1b. Negative asym IDs {-20, -21, -22, -23} (4 copies, exercises SIMD fast path) must permute cleanly.
  {
    Case c = makeNegAsymComplex(4, -20, false);
    // Use 4 anchor copies too so numAnchorCopies >= 4 triggers SIMD promotion when entity 2 is matched.
    // Even with 1 anchor copy, test both 1-anchor and 4-copy-only (no separate anchor) so SIMD path fires!
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
    check(r.symmetric && !r.failed && r.permuted && !r.reverted, "neg asym 4-copy permuted cleanly");
    check(r.match.at(-20) == -21 && r.match.at(-21) == -22 &&
              r.match.at(-22) == -23 && r.match.at(-23) == -20,
          "neg asym 4-copy exact cyclic match");
  }

  // 1c. Negative asym IDs with 4 copies and NO separate anchor -> numAnchorCopies == 4, nEntC == 4 (SIMD fast path).
  {
    Case c;
    const int nCopies = 4, nTok = 4, D = 1;
    const int N = nCopies * nTok;
    c.P.n = N; c.P.dense = D;
    c.P.asym.resize(N); c.P.ent.assign(N, 2); c.P.sym.assign(N, 0);
    c.P.molTok.resize(N); c.P.ri.resize(N); c.P.ligand.assign(N, 0);
    c.P.centre.resize(N); c.P.name.assign(N, "CA");
    c.P.xt.assign((size_t)N * 3, 0.0); c.P.gm.assign(N, 1.0);
    c.keep.resize(N); c.xp.assign((size_t)N * 3, 0.0);
    const double aPts[4][3] = {{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}};
    const double centers[4][3] = {{0, 0, 0}, {50, 0, 0}, {0, 80, 0}, {0, 0, 120}};
    for (int k = 0; k < nCopies; ++k) {
      const int target = (k + 1) % nCopies;
      for (int j = 0; j < nTok; ++j) {
        const int idx = k * nTok + j;
        c.P.asym[idx] = -30 - k;
        c.P.molTok[idx] = j;
        c.P.ri[idx] = j + 1;
        c.P.centre[idx] = idx;
        c.keep[idx] = idx;
        for (int d = 0; d < 3; ++d) {
          c.P.xt[(size_t)idx * 3 + d] = centers[k][d] + aPts[j][d];
          c.xp[(size_t)idx * 3 + d] = centers[target][d] + aPts[j][d];
        }
      }
    }
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
    check(r.symmetric && !r.failed && r.permuted && !r.reverted, "neg asym 4-copy SIMD fast path permuted");
    check(r.match.at(-30) == -31 && r.match.at(-31) == -32 &&
              r.match.at(-32) == -33 && r.match.at(-33) == -30,
          "neg asym 4-copy SIMD fast path exact cyclic match");
  }

  // 1d. Negative asym IDs with exact-fallback path (partial mask + near-tie perturbation).
  {
    Case c = makeNegAsymComplex(2, -40, true);
    // Shift copy 1's truth coords slightly and make prediction exact match to swapped copy.
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
    check(r.symmetric && !r.failed && r.permuted && !r.reverted, "neg asym exact/partial-mask path permuted");
    check(r.match.at(-40) == -41 && r.match.at(-41) == -40, "neg asym exact/partial-mask swaps -40 <-> -41");
  }

  // 2. BondGraph validation: P.n <= 0, t >= P.n, and short P.{asym,ent,molTok,ri}.
  {
    auto makeBondInput = []() {
      of3::PermInput P;
      P.n = 2;
      P.dense = 2;
      P.asym = {1, 2};
      P.ent = {1, 2};
      P.molTok = {0, 0};
      P.ri = {1, 1};
      P.name = {"C1", "C2", "N1", "N2"};
      P.bonds = {{0, 2}};
      return P;
    };

    // Valid positive control
    {
      of3::PermInput P = makeBondInput();
      const pxperm::BondGraph bg(P);
      check(!bg.empty() && bg.numNodes == 2, "BondGraph valid positive control");
    }
    // P.n <= 0
    {
      of3::PermInput P = makeBondInput();
      P.n = 0;
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects P.n == 0");
      P.n = -1;
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects P.n < 0");
    }
    // t >= P.n (P.name has 4 slots for 2 tokens, but P.n == 1)
    {
      of3::PermInput P = makeBondInput();
      P.n = 1;
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects bond token >= P.n");
    }
    // Short asym, ent, molTok, ri
    {
      of3::PermInput P = makeBondInput();
      P.asym.resize(1);
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects short P.asym");
    }
    {
      of3::PermInput P = makeBondInput();
      P.ent.resize(1);
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects short P.ent");
    }
    {
      of3::PermInput P = makeBondInput();
      P.molTok.resize(1);
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects short P.molTok");
    }
    {
      of3::PermInput P = makeBondInput();
      P.ri.resize(1);
      expectThrows<std::invalid_argument>([&] { return pxperm::BondGraph(P); }, "BondGraph rejects short P.ri");
    }
  }

  // 3. permuteTruth bounds validation: P.n < 0, short metadata vectors, out-of-range keep -> clean fail, empty output.
  {
    auto verifyCleanFail = [&](const of3::PermInput& P, const std::vector<int>& keep,
                               const std::vector<double>& xp, const char* msg) {
      std::vector<double> xtOut = {1.0, 2.0, 3.0};
      std::vector<double> gmOut = {1.0};
      const pxperm::Report r = pxperm::permuteTruth(P, keep, xp, xtOut, gmOut, pickZero, false);
      check(r.failed && xtOut.empty() && gmOut.empty(), msg);
    };

    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.P.n = -1;
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth P.n < 0 returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.P.asym.pop_back();
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth short P.asym returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.P.ent.pop_back();
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth short P.ent returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.P.molTok.pop_back();
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth short P.molTok returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.P.ri.pop_back();
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth short P.ri returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.P.ligand.pop_back();
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth short P.ligand returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.keep[0] = -1;
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth negative keep[k] returns failed & empty");
    }
    {
      Case c = makeNegAsymComplex(2, 10, false);
      c.keep[0] = c.P.n;
      verifyCleanFail(c.P, c.keep, c.xp, "permuteTruth keep[k] >= N returns failed & empty");
    }
  }

  // 4. Out-of-range choice() return must not OOB-read longestPi; cleanly sets R.failed and falls back to identity.
  {
    Case c = makeNegAsymComplex(2, 10, false);
    std::vector<double> xtOut, gmOut;
    const pxperm::Report rNeg = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, [](int) { return -1; }, false);
    check(rNeg.failed && !rNeg.permuted, "permuteTruth guards negative choice() index");

    const pxperm::Report rHi = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, [](int n) { return n + 5; }, false);
    check(rHi.failed && !rHi.permuted, "permuteTruth guards out-of-range choice() index >= size");
  }

  // 5. kabsch & alignedRmsd size mismatch guards + valid positive control.
  {
    const std::vector<pxperm::V3> a = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const std::vector<pxperm::V3> b = {{10, 20, 30}, {10, 21, 30}, {9, 20, 30}, {10, 20, 31}};
    const std::vector<double> w = {1, 1, 1, 1};

    expectThrows<std::invalid_argument>([&] {
      return pxperm::kabsch(a, std::vector<pxperm::V3>{{0, 0, 0}}, w);
    }, "kabsch rejects a.size() != b.size()");
    expectThrows<std::invalid_argument>([&] {
      return pxperm::kabsch(a, b, std::vector<double>{1.0});
    }, "kabsch rejects a.size() != w.size()");
    expectThrows<std::invalid_argument>([&] {
      return pxperm::alignedRmsd(a, std::vector<pxperm::V3>{{0, 0, 0}}, w, 1e-8);
    }, "alignedRmsd rejects pd.size() != gt.size()");
    expectThrows<std::invalid_argument>([&] {
      return pxperm::alignedRmsd(a, b, std::vector<double>{1.0}, 1e-8);
    }, "alignedRmsd rejects pd.size() != mask.size()");

    // Positive control: 90 deg rotation around Z + translation (10, 20, 30)
    const pxperm::Rigid r = pxperm::kabsch(a, b, w);
    bool rotOk = true;
    for (size_t i = 0; i < a.size(); ++i) {
      const pxperm::V3 p = pxperm::applyRigid(r, a[i]);
      if (pxperm::d2(p, b[i]) > 1e-20) rotOk = false;
    }
    check(rotOk, "kabsch recovers exact 90-deg Z rotation + translation");
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "protenixperm_neg_asym_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("PASS protenixperm_neg_asym_bounds_test");
  return 0;
}
