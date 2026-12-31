// Standalone pure-CPU regression test for exact backtracking in BondGraph::preservesFast() (grad/protenixperm.h).
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Igrad grad/protenixperm_bondgraph_backtrack_test.cpp -o /tmp/pxperm_bg_bt && /tmp/pxperm_bg_bt
#include "protenixperm.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL protenixperm_bondgraph_backtrack_test: %s\n", msg);
    ++failCount;
  }
}

struct GraphBuilder {
  of3::PermInput P;

  GraphBuilder() { P.dense = 1; }

  // Adds a single-atom chain (or multi-token chain with nTok tokens) and returns its first token/atom slot index.
  int addChain(int asym, int ent, int nTok, double x0, double y0, double z0) {
    const int base = P.n;
    const double pts[4][3] = {{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}};
    for (int k = 0; k < nTok; ++k) {
      const int idx = P.n++;
      P.asym.push_back(asym);
      P.ent.push_back(ent);
      P.sym.push_back(0);
      P.molTok.push_back(k);
      P.ri.push_back(k + 1);
      P.ligand.push_back(nTok == 1 ? 1 : 0);
      P.centre.push_back(idx);
      P.name.push_back("C1");
      P.xt.push_back(x0 + pts[k % 4][0]);
      P.xt.push_back(y0 + pts[k % 4][1]);
      P.xt.push_back(z0 + pts[k % 4][2]);
      P.gm.push_back(1.0);
    }
    return base;
  }

  void addBond(int slotA, int slotB) { P.bonds.push_back({slotA, slotB}); }
};

// Build two isomorphic covalent components rooted at asym 10 and asym 11 whose two locally-identical uncropped
// branches diverge 2 hops away, with asym ordering reversed in component 11 so greedy BFS picks the wrong first match:
//   Comp 10: 10 -- 101 -- 103 -- 105 (cap)
//             \-- 102 -- 104          (uncapped)
//   Comp 11: 11 -- 201 -- 203          (uncapped, smaller node id!)
//             \-- 202 -- 204 -- 205 (cap, larger node id!)
GraphBuilder makeTwoHopReversedBranches(bool makeNonIsomorphic = false) {
  GraphBuilder g;
  // Unique anchor chain (asym 1, ent 1, 4 tokens) so permuteTruth has a deterministic anchor.
  (void)g.addChain(1, 1, 4, 0.0, 0.0, 0.0);

  // Two symmetric root chains (asym 10 and 11, ent 2, 4 tokens each).
  const int r10 = g.addChain(10, 2, 4, 30.0, 0.0, 0.0);
  const int r11 = g.addChain(11, 2, 4, 90.0, 0.0, 0.0);

  // Component 10 uncropped branches (ent 3 = linker, ent 4 = stem, ent 5 = cap).
  const int u1 = g.addChain(101, 3, 1, 35.0, 2.0, 0.0);
  const int u2 = g.addChain(102, 3, 1, 35.0, -2.0, 0.0);
  const int m1 = g.addChain(103, 4, 1, 40.0, 2.0, 0.0);
  const int m2 = g.addChain(104, 4, 1, 40.0, -2.0, 0.0);
  const int x1 = g.addChain(105, 5, 1, 45.0, 2.0, 0.0);
  g.addBond(r10, u1);
  g.addBond(r10, u2);
  g.addBond(u1, m1);
  g.addBond(u2, m2);
  g.addBond(m1, x1);

  // Component 11 uncropped branches in reversed asym order (201 is uncapped, 202 is capped).
  const int v1 = g.addChain(201, 3, 1, 95.0, 2.0, 0.0);
  const int v2 = g.addChain(202, 3, 1, 95.0, -2.0, 0.0);
  const int n1 = g.addChain(203, 4, 1, 100.0, 2.0, 0.0);
  const int n2 = g.addChain(204, 4, 1, 100.0, -2.0, 0.0);
  const int y2 = g.addChain(205, 5, 1, 105.0, -2.0, 0.0);
  g.addBond(r11, v1);
  g.addBond(r11, v2);
  g.addBond(v1, n1);
  g.addBond(v2, n2);
  g.addBond(n2, y2);

  if (makeNonIsomorphic) {
    // Also cap n1 so component 11 has TWO capped branches while component 10 has ONE.
    const int y1 = g.addChain(206, 5, 1, 105.0, 2.0, 0.0);
    g.addBond(n1, y1);
  }
  return g;
}

// Build a 3-hop branching + cycle test where three identical local branches exist at root,
// and only the third candidate matches the 3-hop capped/cycle structure.
GraphBuilder makeThreeBranchDeepBacktrack() {
  GraphBuilder g;
  const int r10 = g.addChain(10, 2, 1, 0.0, 0.0, 0.0);
  const int r11 = g.addChain(11, 2, 1, 50.0, 0.0, 0.0);

  // Component 10:
  //   branch A (101 -> 111 -> 121 -> 131 [cap])
  //   branch B (102 -> 112 -> 122)  with cross-link 112 -- 113
  //   branch C (103 -> 113 -> 123)
  const int a1 = g.addChain(101, 3, 1, 1, 0, 0), a2 = g.addChain(111, 4, 1, 2, 0, 0),
            a3 = g.addChain(121, 5, 1, 3, 0, 0), a4 = g.addChain(131, 6, 1, 4, 0, 0);
  const int b1 = g.addChain(102, 3, 1, 1, 1, 0), b2 = g.addChain(112, 4, 1, 2, 1, 0),
            b3 = g.addChain(122, 5, 1, 3, 1, 0);
  const int c1 = g.addChain(103, 3, 1, 1, 2, 0), c2 = g.addChain(113, 4, 1, 2, 2, 0),
            c3 = g.addChain(123, 5, 1, 3, 2, 0);
  g.addBond(r10, a1); g.addBond(a1, a2); g.addBond(a2, a3); g.addBond(a3, a4);
  g.addBond(r10, b1); g.addBond(b1, b2); g.addBond(b2, b3);
  g.addBond(r10, c1); g.addBond(c1, c2); g.addBond(c2, c3);
  g.addBond(b2, c2);

  // Component 11: permute branches so the capped branch is LAST (203) and the cross-linked pair is FIRST (201, 202).
  const int p1 = g.addChain(201, 3, 1, 51, 0, 0), p2 = g.addChain(211, 4, 1, 52, 0, 0),
            p3 = g.addChain(221, 5, 1, 53, 0, 0);
  const int q1 = g.addChain(202, 3, 1, 51, 1, 0), q2 = g.addChain(212, 4, 1, 52, 1, 0),
            q3 = g.addChain(222, 5, 1, 53, 1, 0);
  const int s1 = g.addChain(203, 3, 1, 51, 2, 0), s2 = g.addChain(213, 4, 1, 52, 2, 0),
            s3 = g.addChain(223, 5, 1, 53, 2, 0), s4 = g.addChain(233, 6, 1, 54, 2, 0);
  g.addBond(r11, p1); g.addBond(p1, p2); g.addBond(p2, p3);
  g.addBond(r11, q1); g.addBond(q1, q2); g.addBond(q2, q3);
  g.addBond(p2, q2);
  g.addBond(r11, s1); g.addBond(s1, s2); g.addBond(s2, s3); g.addBond(s3, s4);
  return g;
}

// Stress-test twin-leaf automorphism pruning: 12 identical uncropped leaves + 1 mismatched 2-hop tail.
// Without twin pruning, proving non-isomorphism would explore 12! permutations.
GraphBuilder makeManyIdenticalLeavesNonIsomorphic() {
  GraphBuilder g;
  const int r10 = g.addChain(10, 2, 1, 0, 0, 0);
  const int r11 = g.addChain(11, 2, 1, 50, 0, 0);
  for (int k = 0; k < 12; ++k) {
    const int la = g.addChain(100 + k, 3, 1, 1, k, 0);
    const int lb = g.addChain(200 + k, 3, 1, 51, k, 0);
    g.addBond(r10, la);
    g.addBond(r11, lb);
  }
  // Identical 1-hop linker on both, but only r10 has a 2-hop cap on it (non-isomorphic).
  const int ta1 = g.addChain(150, 4, 1, 2, 0, 0);
  const int ta2 = g.addChain(151, 5, 1, 3, 0, 0);
  const int ta3 = g.addChain(152, 6, 1, 4, 0, 0);
  g.addBond(r10, ta1); g.addBond(ta1, ta2); g.addBond(ta2, ta3);

  const int tb1 = g.addChain(250, 4, 1, 52, 0, 0);
  const int tb2 = g.addChain(251, 5, 1, 53, 0, 0);
  g.addBond(r11, tb1); g.addBond(tb1, tb2);
  return g;
}

}  // namespace

int main() {
  auto pickZero = [](int) { return 0; };

  // 1. Direct BondGraph::preservesFast() on 2-hop reversed branches (exact isomorphism).
  {
    GraphBuilder g = makeTwoHopReversedBranches(false);
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(bg.preservesFast({10}, {11}, mTo, mFrom, todo),
          "preservesFast(10 -> 11) must return true on isomorphic 2-hop reversed branches");
    check(bg.preservesFast({10, 11}, {11, 10}, mTo, mFrom, todo),
          "preservesFast(10<->11) must return true on isomorphic 2-hop reversed branches");
  }

  // 2. End-to-end pxperm::permuteTruth() with only roots (1, 10, 11) in the crop and 10<->11 coords swapped.
  {
    GraphBuilder g = makeTwoHopReversedBranches(false);
    // Keep anchor (tokens 0..3) and root chains 10 (tokens 4..7) and 11 (tokens 8..11); omit uncropped branches.
    std::vector<int> keep;
    for (int t = 0; t < 12; ++t) keep.push_back(t);
    std::vector<double> xp(keep.size() * 3, 0.0);
    // Anchor unmoved; predicted chain 10 sits at truth chain 11's coords and vice versa.
    for (int k = 0; k < 4; ++k) {
      for (int d = 0; d < 3; ++d) {
        xp[(size_t)k * 3 + d] = g.P.xt[(size_t)k * 3 + d];
        xp[(size_t)(4 + k) * 3 + d] = g.P.xt[(size_t)(8 + k) * 3 + d];
        xp[(size_t)(8 + k) * 3 + d] = g.P.xt[(size_t)(4 + k) * 3 + d];
      }
    }
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(g.P, keep, xp, xtOut, gmOut, pickZero, false);
    check(r.symmetric && !r.failed && r.permuted && !r.reverted,
          "permuteTruth must swap isomorphic 2-hop bonded homomers when branches are uncropped");
    check(r.match.count(10) && r.match.at(10) == 11 && r.match.count(11) && r.match.at(11) == 10,
          "permuteTruth must match 10 -> 11 and 11 -> 10");
    check(r.permutedRmsd < 2e-4, "permuteTruth swapped RMSD must be near zero");
  }

  // 3. Non-isomorphic 2-hop branches must still be rejected by both preservesFast() and permuteTruth().
  {
    GraphBuilder g = makeTwoHopReversedBranches(true);
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(!bg.preservesFast({10}, {11}, mTo, mFrom, todo),
          "preservesFast(10 -> 11) must return false on non-isomorphic 2-hop branches");
    check(!bg.preservesFast({10, 11}, {11, 10}, mTo, mFrom, todo),
          "preservesFast(10<->11) must return false on non-isomorphic 2-hop branches");
    check(bg.preservesFast({10, 11}, {10, 11}, mTo, mFrom, todo),
          "identity mapping must still preserve bonds");

    std::vector<int> keep;
    for (int t = 0; t < 12; ++t) keep.push_back(t);
    std::vector<double> xp(keep.size() * 3, 0.0);
    for (int k = 0; k < 4; ++k) {
      for (int d = 0; d < 3; ++d) {
        xp[(size_t)k * 3 + d] = g.P.xt[(size_t)k * 3 + d];
        xp[(size_t)(4 + k) * 3 + d] = g.P.xt[(size_t)(8 + k) * 3 + d];
        xp[(size_t)(8 + k) * 3 + d] = g.P.xt[(size_t)(4 + k) * 3 + d];
      }
    }
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(g.P, keep, xp, xtOut, gmOut, pickZero, false);
    check(!r.permuted, "permuteTruth must not swap non-isomorphic 2-hop bonded chains");
  }

  // 4. 3-hop branching + cross-link cycle requiring multiple backtracks across 3 locally identical branches.
  {
    GraphBuilder g = makeThreeBranchDeepBacktrack();
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(bg.preservesFast({10}, {11}, mTo, mFrom, todo),
          "preservesFast(10 -> 11) must succeed on 3-branch deep cycle backtrack");
    check(bg.preservesFast({10, 11}, {11, 10}, mTo, mFrom, todo),
          "preservesFast(10<->11) must succeed on 3-branch deep cycle backtrack");
  }

  // 5. 12 identical leaves + 1 mismatched tail: must terminate fast and return false.
  {
    GraphBuilder g = makeManyIdenticalLeavesNonIsomorphic();
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(!bg.preservesFast({10}, {11}, mTo, mFrom, todo),
          "12 identical leaves + mismatched tail must return false quickly");
    check(bg.preservesFast({10}, {10}, mTo, mFrom, todo),
          "12 identical leaves identity mapping must return true");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::printf("PASS protenixperm_bondgraph_backtrack_test\n");
  return 0;
}
