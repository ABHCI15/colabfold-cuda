// Standalone pure-CPU regression test for DFS node/work budgeting in BondGraph::preservesFast() (grad/protenixperm.h).
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Igrad grad/protenixperm_dfs_budget_test.cpp -o /tmp/pxperm_dfs_budget && /tmp/pxperm_dfs_budget
#include "protenixperm.h"
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL protenixperm_dfs_budget_test: %s\n", msg);
    ++failCount;
  }
}

struct GraphBuilder {
  of3::PermInput P;

  GraphBuilder() { P.dense = 1; }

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

// Pathological sparse tree: two roots (10 and 11) each have 12 identical length-2 uncropped branches
// (defeating leaf-twin pruning because each depth-1 branch node has an unmapped leaf child) plus a
// mismatched length-3 vs length-2 tail. Without a DFS budget, proving non-isomorphism explores 12!
// branch permutations before advancing to the mismatched tail.
GraphBuilder makeExponentialBranchingTree(int numBranches) {
  GraphBuilder g;
  (void)g.addChain(1, 1, 4, 0.0, 0.0, 0.0);
  const int r10 = g.addChain(10, 2, 4, 30.0, 0.0, 0.0);
  const int r11 = g.addChain(11, 2, 4, 90.0, 0.0, 0.0);

  for (int k = 0; k < numBranches; ++k) {
    const int uA = g.addChain(100 + 2 * k, 3, 1, 35.0, (double)k, 0.0);
    const int vA = g.addChain(101 + 2 * k, 4, 1, 40.0, (double)k, 0.0);
    g.addBond(r10, uA);
    g.addBond(uA, vA);

    const int uB = g.addChain(500 + 2 * k, 3, 1, 95.0, (double)k, 0.0);
    const int vB = g.addChain(501 + 2 * k, 4, 1, 100.0, (double)k, 0.0);
    g.addBond(r11, uB);
    g.addBond(uB, vB);
  }

  // Unique 1-hop tail entry (ent 5) on both roots, diverging 2 hops later (ent 6 -> ent 7 vs ent 6 only).
  const int tA1 = g.addChain(190, 5, 1, 35.0, -5.0, 0.0);
  const int tA2 = g.addChain(191, 6, 1, 40.0, -5.0, 0.0);
  const int tA3 = g.addChain(192, 7, 1, 45.0, -5.0, 0.0);
  g.addBond(r10, tA1);
  g.addBond(tA1, tA2);
  g.addBond(tA2, tA3);

  const int tB1 = g.addChain(590, 5, 1, 95.0, -5.0, 0.0);
  const int tB2 = g.addChain(591, 6, 1, 100.0, -5.0, 0.0);
  g.addBond(r11, tB1);
  g.addBond(tB1, tB2);
  return g;
}

// Build two (n-3)-regular graphs on n vertices with identical local signatures everywhere:
//   Component A: K_n minus a single Hamiltonian cycle C_n
//   Component B: K_n minus two disjoint cycles C_{n/2} U C_{n/2}
// Both components are regular of degree n-3 with identical sigId at every vertex, yet non-isomorphic.
GraphBuilder makeDenseRegularComplementCycles(int n) {
  GraphBuilder g;
  const int half = n / 2;
  std::vector<int> aSlots((size_t)n), bSlots((size_t)n);
  for (int i = 0; i < n; ++i) {
    aSlots[i] = g.addChain(1000 + i, 2, 1, (double)i, 0.0, 0.0);
    bSlots[i] = g.addChain(2000 + i, 2, 1, (double)i, 50.0, 0.0);
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const bool inCn = (j == i + 1) || (i == 0 && j == n - 1);
      if (!inCn) g.addBond(aSlots[i], aSlots[j]);

      bool inSplit = false;
      if (i < half && j < half) {
        inSplit = (j == i + 1) || (i == 0 && j == half - 1);
      } else if (i >= half && j >= half) {
        inSplit = (j == i + 1) || (i == half && j == n - 1);
      }
      if (!inSplit) g.addBond(bSlots[i], bSlots[j]);
    }
  }
  return g;
}

// Large sparse realistic polymer: two 500-chain linear backbones with reversed node IDs in component B.
GraphBuilder makeLongLinearChainPair(int len, bool breakFarEnd) {
  GraphBuilder g;
  std::vector<int> aSlots((size_t)len), bSlots((size_t)len);
  for (int i = 0; i < len; ++i) {
    aSlots[i] = g.addChain(100 + i, 2, 1, (double)i, 0.0, 0.0);
    // Reverse asym IDs on interior nodes of component B so greedy index order differs.
    const int bAsym = (i == 0) ? 5000 : (5000 + len - i);
    bSlots[i] = g.addChain(bAsym, 2, 1, (double)i, 20.0, 0.0);
  }
  for (int i = 0; i + 1 < len; ++i) {
    g.addBond(aSlots[i], aSlots[i + 1]);
    g.addBond(bSlots[i], bSlots[i + 1]);
  }
  if (breakFarEnd) {
    const int extra = g.addChain(9999, 3, 1, (double)len, 20.0, 0.0);
    g.addBond(bSlots[(size_t)(len - 1)], extra);
  }
  return g;
}

GraphBuilder makeGraphPairFromEdges(int n, const std::vector<std::pair<int, int>>& edgesA,
                                    const std::vector<std::pair<int, int>>& edgesB,
                                    const std::vector<int>& permB) {
  GraphBuilder g;
  std::vector<int> aSlots((size_t)n), bSlots((size_t)n);
  for (int i = 0; i < n; ++i) {
    aSlots[i] = g.addChain(100 + i, 2, 1, (double)i, 0.0, 0.0);
    bSlots[i] = g.addChain(200 + permB[(size_t)i], 2, 1, (double)i, 30.0, 0.0);
  }
  for (auto [u, v] : edgesA) g.addBond(aSlots[(size_t)u], aSlots[(size_t)v]);
  for (auto [u, v] : edgesB) g.addBond(bSlots[(size_t)u], bSlots[(size_t)v]);
  return g;
}

}  // namespace

int main() {
  auto pickZero = [](int) { return 0; };

  // 1. Pathological sparse 12-branch length-2 tree + mismatched 3-hop tail (12! = 479M unpatched).
  {
    GraphBuilder g = makeExponentialBranchingTree(12);
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(!bg.preservesFast({10}, {11}, mTo, mFrom, todo),
          "12-branch adversarial tree must terminate and reject 10 -> 11");
    check(!bg.preservesFast({10, 11}, {11, 10}, mTo, mFrom, todo),
          "12-branch adversarial tree must terminate and reject 10 <-> 11");
    check(bg.preservesFast({10, 11}, {10, 11}, mTo, mFrom, todo),
          "12-branch adversarial tree identity mapping must still return true");

    // End-to-end permuteTruth() with only anchor (1) and roots (10, 11) in the crop and swapped coords.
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
    check(r.symmetric && !r.permuted,
          "permuteTruth must terminate quickly and not apply invalid swap on 12-branch adversarial tree");
    check(r.match.count(10) && r.match.at(10) == 10 && r.match.count(11) && r.match.at(11) == 11,
          "permuteTruth must keep identity match on 12-branch adversarial tree");
  }

  // 2. Dense regular non-isomorphic graphs: K_16 \ C_16 vs K_16 \ (C_8 U C_8).
  {
    GraphBuilder g = makeDenseRegularComplementCycles(16);
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(!bg.preservesFast({1000}, {2000}, mTo, mFrom, todo),
          "K_16 complement-cycle non-isomorphic pair must terminate and return false");
    check(bg.preservesFast({1000}, {1000}, mTo, mFrom, todo),
          "K_16 complement-cycle identity mapping must return true");
  }

  // 3. Large dense regular non-isomorphic graphs: K_120 \ C_120 vs K_120 \ (C_60 U C_60) (240 chains, deg 117).
  {
    GraphBuilder g = makeDenseRegularComplementCycles(120);
    pxperm::BondGraph bg(g.P);
    std::vector<int> mTo, mFrom, todo;
    check(!bg.preservesFast({1000}, {2000}, mTo, mFrom, todo),
          "Large K_120 dense graph must terminate quickly within edge-work budget and return false");
    check(bg.preservesFast({1000}, {1000}, mTo, mFrom, todo),
          "Large K_120 dense graph identity mapping must return true");
  }

  // 4. Large sparse 500-chain linear polymer: exact true when isomorphic, exact false on hop-499 mismatch.
  {
    GraphBuilder gIso = makeLongLinearChainPair(500, false);
    pxperm::BondGraph bgIso(gIso.P);
    std::vector<int> mTo, mFrom, todo;
    check(bgIso.preservesFast({100}, {5000}, mTo, mFrom, todo),
          "500-chain isomorphic linear polymer must stay exact within budget");
    check(bgIso.preservesFast({100, 5000}, {5000, 100}, mTo, mFrom, todo),
          "500-chain isomorphic linear polymer swap must stay exact within budget");

    GraphBuilder gDiff = makeLongLinearChainPair(500, true);
    pxperm::BondGraph bgDiff(gDiff.P);
    check(!bgDiff.preservesFast({100}, {5000}, mTo, mFrom, todo),
          "500-chain linear polymer with hop-499 cap must return false");
  }

  // 5. Realistic symmetric multi-ring cages: cubane Q_3 vs scrambled Q_3 vs non-isomorphic Wagner M_8,
  //    and 20-vertex 3-regular dodecahedrane vs scrambled dodecahedrane.
  {
    const std::vector<std::pair<int, int>> q3 = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    const std::vector<std::pair<int, int>> m8 = {
        {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 0}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    const std::vector<int> perm8 = {7, 4, 2, 5, 0, 3, 6, 1};

    GraphBuilder gCube = makeGraphPairFromEdges(8, q3, q3, perm8);
    pxperm::BondGraph bgCube(gCube.P);
    std::vector<int> mTo, mFrom, todo;
    check(bgCube.preservesFast({100}, {200 + perm8[0]}, mTo, mFrom, todo),
          "Scrambled cubane Q_3 isomorphism must return exact true within budget");

    GraphBuilder gWagner = makeGraphPairFromEdges(8, q3, m8, perm8);
    pxperm::BondGraph bgWagner(gWagner.P);
    check(!bgWagner.preservesFast({100}, {200 + perm8[0]}, mTo, mFrom, todo),
          "Cubane Q_3 vs non-isomorphic 3-regular Wagner M_8 must return false");

    const std::vector<std::pair<int, int>> dodec = {
        {0, 1},   {1, 2},   {2, 3},   {3, 4},   {4, 0},   {0, 5},   {1, 7},   {2, 9},   {3, 11},  {4, 13},
        {5, 6},   {6, 7},   {7, 8},   {8, 9},   {9, 10},  {10, 11}, {11, 12}, {12, 13}, {13, 14}, {14, 5},
        {6, 15},  {8, 16},  {10, 17}, {12, 18}, {14, 19}, {15, 16}, {16, 17}, {17, 18}, {18, 19}, {19, 15}};
    const std::vector<int> perm20 = {19, 14, 3, 11, 7, 0, 16, 8, 1, 13, 5, 18, 2, 10, 6, 15, 4, 12, 17, 9};
    GraphBuilder gDodec = makeGraphPairFromEdges(20, dodec, dodec, perm20);
    pxperm::BondGraph bgDodec(gDodec.P);
    check(bgDodec.preservesFast({100}, {200 + perm20[0]}, mTo, mFrom, todo),
          "Scrambled 20-vertex dodecahedrane isomorphism must return exact true within budget");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::printf("PASS protenixperm_dfs_budget_test\n");
  return 0;
}
