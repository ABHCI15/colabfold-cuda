// CPU regression for post-swap P.perms lookup, keyAsym bounds, and full-row bijectivity in rf3sym.
#include "rf3sym.h"
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

static bool near(const std::vector<double>& a, const std::vector<double>& b, double tol = 1e-12) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::fabs(a[i] - b[i]) > tol) return false;
  return true;
}

static void setAtom(of3::PermInput& P, int t, int s, const char* nm, double x, double y, double z, double g = 1.0) {
  const size_t slot = (size_t)t * P.dense + s;
  P.name[slot] = nm;
  P.xt[slot * 3 + 0] = x;
  P.xt[slot * 3 + 1] = y;
  P.xt[slot * 3 + 2] = z;
  P.gm[slot] = g;
}

static void setPred(std::vector<double>& xp, int D, int k, int s, double x, double y, double z) {
  const size_t slot = (size_t)k * D + s;
  xp[slot * 3 + 0] = x;
  xp[slot * 3 + 1] = y;
  xp[slot * 3 + 2] = z;
}

// Four non-coplanar anchor tokens on asym=1, ent=0 so subunits() selects asym=1 as source and fits identity.
static void addAnchor(of3::PermInput& P, std::vector<double>& xp, int baseTok) {
  const double pts[4][3] = {{0, 0, 0}, {5, 0, 0}, {0, 5, 0}, {0, 0, 5}};
  for (int i = 0; i < 4; ++i) {
    const int t = baseTok + i;
    P.ent[t] = 0; P.sym[t] = 0; P.asym[t] = 1;
    if (P.keyAsym.size() == (size_t)P.n) P.keyAsym[t] = 1;
    P.molTok[t] = i; P.ri[t] = i + 1; P.ligand[t] = 0;
    P.centre[t] = t * P.dense;
    setAtom(P, t, 0, "CA", pts[i][0], pts[i][1], pts[i][2]);
    setPred(xp, P.dense, t, 0, pts[i][0], pts[i][1], pts[i][2]);
  }
}

int main() {
  int failures = 0;

  // 1. Two file-chain components share feature chain asym=4 and ri=7 with keyAsym {11, 22}.
  // Only (22, 7) allows A/B swap.
  {
    of3::PermInput P;
    P.n = 6; P.dense = 3;
    P.ent = {0, 0, 0, 0, 1, 1};
    P.sym = {0, 0, 0, 0, 0, 0};
    P.asym = {1, 1, 1, 1, 4, 4};
    P.keyAsym = {1, 1, 1, 1, 11, 22};
    P.molTok = {0, 1, 2, 3, 0, 1};
    P.ri = {1, 2, 3, 4, 7, 7};
    P.ligand = {0, 0, 0, 0, 1, 1};
    P.centre = {0, 3, 6, 9, 12, 15};
    P.name.assign((size_t)P.n * P.dense, "");
    P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
    P.gm.assign((size_t)P.n * P.dense, 0.0);
    std::vector<double> xp((size_t)P.n * P.dense * 3, 0.0);
    addAnchor(P, xp, 0);

    setAtom(P, 4, 0, "C", 10, 0, 0);
    setAtom(P, 4, 1, "A", 11, 0, 0);
    setAtom(P, 4, 2, "B", 10, 4, 0);
    setAtom(P, 5, 0, "C", 30, 0, 0);
    setAtom(P, 5, 1, "A", 31, 0, 0);
    setAtom(P, 5, 2, "B", 30, 4, 0);

    setPred(xp, P.dense, 4, 0, 10, 0, 0);
    setPred(xp, P.dense, 4, 1, 10, 4, 0);
    setPred(xp, P.dense, 4, 2, 11, 0, 0);
    setPred(xp, P.dense, 5, 0, 30, 0, 0);
    setPred(xp, P.dense, 5, 1, 30, 4, 0);
    setPred(xp, P.dense, 5, 2, 31, 0, 0);
    P.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};

    const std::vector<int> keep = {0, 1, 2, 3, 4, 5};
    std::vector<double> xt = P.xt, gm = P.gm;
    std::map<int, int> assigned;
    rf3sym::subunits(P, keep, xp, xt, gm, &assigned);
    std::vector<char> ex(P.name.size(), 0);
    for (size_t i = 0; i < P.name.size(); ++i) ex[i] = !P.name[i].empty();
    const auto gs = rf3sym::groups(P, keep, &assigned);
    rf3sym::residues(gs, ex, xp, xt, gm);

    std::vector<double> want = P.xt;
    for (int q = 0; q < 3; ++q) {
      want[(5 * P.dense + 1) * 3 + q] = P.xt[(5 * P.dense + 2) * 3 + q];
      want[(5 * P.dense + 2) * 3 + q] = P.xt[(5 * P.dense + 1) * 3 + q];
    }
    if (gs.size() != 1 || !near(xt, want) || gm != P.gm) {
      std::fprintf(stderr, "FAIL distinct keyAsym components: groups=%zu (want 1)\n", gs.size());
      ++failures;
    }
  }

  // 2. Post-swap P.perms lookup: subunits() swaps copy 0 <-> copy 1.
  // Only matched truth copy (22, 7) has an A/B swap in P.perms.
  // Run both with keyAsym populated and with keyAsym empty.
  for (bool useKeyAsym : {true, false}) {
    of3::PermInput P;
    P.n = 6; P.dense = 3;
    P.ent = {0, 0, 0, 0, 1, 1};
    P.sym = {0, 0, 0, 0, 0, 1};
    P.asym = useKeyAsym ? std::vector<int>{1, 1, 1, 1, 4, 5} : std::vector<int>{1, 1, 1, 1, 11, 22};
    if (useKeyAsym) P.keyAsym = {1, 1, 1, 1, 11, 22};
    P.molTok = {0, 1, 2, 3, 0, 0};
    P.ri = {1, 2, 3, 4, 7, 7};
    P.ligand = {0, 0, 0, 0, 1, 1};
    P.centre = {0, 3, 6, 9, 12, 15};
    P.name.assign((size_t)P.n * P.dense, "");
    P.xt.assign((size_t)P.n * P.dense * 3, 0.0);
    P.gm.assign((size_t)P.n * P.dense, 0.0);
    std::vector<double> xp((size_t)P.n * P.dense * 3, 0.0);
    addAnchor(P, xp, 0);

    // Truth copy 0 (11, 7) near x=10; truth copy 1 (22, 7) near x=30.
    setAtom(P, 4, 0, "C", 10, 0, 0);
    setAtom(P, 4, 1, "A", 11, 0, 0);
    setAtom(P, 4, 2, "B", 10, 4, 0);
    setAtom(P, 5, 0, "C", 30, 0, 0);
    setAtom(P, 5, 1, "A", 31, 0, 0);
    setAtom(P, 5, 2, "B", 30, 4, 0);
    P.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};

    // Prediction swaps the two copies AND swaps A/B on both copies.
    setPred(xp, P.dense, 4, 0, 30, 0, 0);
    setPred(xp, P.dense, 4, 1, 30, 4, 0);
    setPred(xp, P.dense, 4, 2, 31, 0, 0);
    setPred(xp, P.dense, 5, 0, 10, 0, 0);
    setPred(xp, P.dense, 5, 1, 10, 4, 0);
    setPred(xp, P.dense, 5, 2, 11, 0, 0);

    const std::vector<int> keep = {0, 1, 2, 3, 4, 5};
    std::vector<double> xt = P.xt, gm = P.gm;
    std::map<int, int> assigned;
    rf3sym::subunits(P, keep, xp, xt, gm, &assigned);
    const int a0 = P.asym[4], a1 = P.asym[5];
    if (assigned[a0] != a1 || assigned[a1] != a0) {
      std::fprintf(stderr, "FAIL subunit assignment (useKeyAsym=%d): %d->%d, %d->%d\n",
                   (int)useKeyAsym, a0, assigned[a0], a1, assigned[a1]);
      ++failures;
    }

    std::vector<char> ex(P.name.size(), 0);
    for (size_t i = 0; i < P.name.size(); ++i) ex[i] = !P.name[i].empty();
    const auto gs = rf3sym::groups(P, keep, &assigned);
    rf3sym::residues(gs, ex, xp, xt, gm);

    // Token 4 matched truth (22, 7) -> swaps A/B to match xp;
    // Token 5 matched truth (11, 7) -> keeps unswapped A=(11,0,0), B=(10,4,0).
    std::vector<double> want = xp;
    setPred(want, P.dense, 5, 1, 11, 0, 0);
    setPred(want, P.dense, 5, 2, 10, 4, 0);
    if (gs.size() != 1 || !near(xt, want) || gm != P.gm) {
      std::fprintf(stderr, "FAIL post-swap lookup (useKeyAsym=%d): groups=%zu (want 1)\n",
                   (int)useKeyAsym, gs.size());
      ++failures;
    }
  }

  // 3. Partial P.keyAsym (shorter than P.n) must fall back to P.asym without OOB access.
  {
    of3::PermInput P;
    P.n = 3; P.dense = 1;
    P.asym = {1, 1, 2};
    P.keyAsym = {1};  // intentionally shorter than P.n
    P.ri = {1, 1, 1};
    P.name = {"A", "B", "R"};
    P.perms[{1, 1}] = {{"A", "B"}, {"B", "A"}};
    const auto gs = rf3sym::groups(P, {0, 1, 2});
    const std::vector<std::vector<std::vector<int>>> want = {{{0, 1}, {1, 0}}};
    if (gs != want) {
      std::fprintf(stderr, "FAIL partial keyAsym fallback: groups=%zu (want 1)\n", gs.size());
      ++failures;
    }
  }

  // 4. Full-row bijectivity on P.perms rows before projecting onto crop slots.
  // Component has 4 atomized tokens (A, B, C, D); crop keeps {A, B, C} and omits D.
  {
    auto runRowCheck = [&](const char* label, const std::vector<std::vector<std::string>>& rows, bool expectSwap) {
      of3::PermInput P;
      P.n = 5; P.dense = 1;
      P.asym = {1, 1, 1, 1, 2};
      P.ri = {7, 7, 7, 7, 1};
      P.name = {"A", "B", "C", "D", "R"};
      P.perms[{1, 7}] = rows;
      const auto gs = rf3sym::groups(P, {0, 1, 2, 4});
      const std::vector<std::vector<std::vector<int>>> want = {{{0, 1, 2}, {1, 0, 2}}};
      const bool ok = expectSwap ? (gs == want) : gs.empty();
      if (!ok) {
        std::fprintf(stderr, "FAIL full-row bijectivity (%s): groups=%zu (expectSwap=%d)\n",
                     label, gs.size(), (int)expectSwap);
        ++failures;
      }
    };

    runRowCheck("duplicate in base spanning crop", {{"A", "B", "C", "A"}, {"B", "A", "C", "A"}}, false);
    runRowCheck("duplicate in base outside crop", {{"A", "B", "D", "D"}, {"B", "A", "D", "D"}}, false);
    runRowCheck("duplicate in alt outside crop", {{"A", "B", "C", "D"}, {"B", "A", "C", "A"}}, false);
    runRowCheck("foreign name outside crop", {{"A", "B", "C", "D"}, {"B", "A", "C", "X"}}, false);
    runRowCheck("duplicate inside crop", {{"A", "B", "C", "D"}, {"B", "B", "C", "D"}}, false);
    runRowCheck("later valid row", {{"A", "B", "C", "D"}, {"B", "A", "C", "A"}, {"B", "A", "C", "X"}, {"B", "A", "C", "D"}}, true);
    runRowCheck("valid cropped swap", {{"A", "B", "C", "D"}, {"B", "A", "C", "D"}}, true);
  }

  // 5. subunits() clears any stale output map when early-returning without transforms.
  {
    of3::PermInput P;
    P.n = 1; P.dense = 1;
    P.ent = {1}; P.asym = {1};
    P.name = {""};
    P.xt = {1, 2, 3}; P.gm = {0};
    std::vector<double> xt = P.xt, gm = P.gm;
    std::map<int, int> assigned = {{99, 100}};
    rf3sym::subunits(P, {0}, P.xt, xt, gm, &assigned);
    if (!assigned.empty()) {
      std::fprintf(stderr, "FAIL stale assigned not cleared on early return\n");
      ++failures;
    }
  }

  if (failures) return 1;
  std::puts("PASS rf3sym_component_naming_test");
  return 0;
}
