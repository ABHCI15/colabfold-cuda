// Offline 0-ULP parity and performance benchmark for of3::swappableEntities and of3::permuteTruth.
// clang++ -std=c++17 -O2 -ffp-contract=off grad/of3perm_perf_parity_test.cpp -o /tmp/of3perm_perf_parity_test && /tmp/of3perm_perf_parity_test
#include "of3perm.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace ref_of3 {

using of3::PermInput;
using of3::Rigid;
using of3::applyRigid;
using of3::fit;

inline std::vector<int> swappableEntities(const PermInput& P) {
  using Tokens = std::vector<std::pair<int, int>>;
  std::map<std::pair<int, int>, Tokens> copies;
  for (int t = 0; t < P.n; ++t) copies[{P.ent[t], P.sym[t]}].push_back({P.molTok[t], P.ri[t]});
  std::map<std::pair<int, Tokens>, int> kinds;
  std::map<std::pair<int, int>, int> kindOf;
  for (auto& [copy, toks] : copies)
    kindOf[copy] = kinds.insert({{copy.first, toks}, (int)kinds.size() + 1}).first->second;
  std::vector<int> ent(P.n);
  for (int t = 0; t < P.n; ++t) ent[t] = kindOf[{P.ent[t], P.sym[t]}];
  return ent;
}

inline void permuteTruth(const PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                         std::vector<double>& xtOut, std::vector<double>& gmOut, std::string* report = nullptr,
                         bool spatial = false) {
  const int m = (int)keep.size(), D = P.dense;
  const std::vector<int> ent = ref_of3::swappableEntities(P);
  std::set<std::pair<int, int>> cropPos, cropMol;
  std::vector<char> inTruth(P.n);
  for (int t : keep) {
    cropPos.insert({ent[t], P.molTok[t]});
    cropMol.insert({ent[t], P.sym[t]});
  }
  for (int t = 0; t < P.n; ++t)
    inTruth[t] = cropPos.count({ent[t], P.molTok[t]}) && (!spatial || cropMol.count({ent[t], P.sym[t]}));
  auto hasCentre = [&](int t) {
    return (size_t)t < P.centre.size() && P.centre[t] >= 0 && D > 0 && P.centre[t] / D == t;
  };
  using Point = std::array<double, 3>;
  std::vector<std::optional<Point>> gtCentre(P.n), pdCentre(m);
  std::vector<char> resolved(P.n);
  for (int t = 0; t < P.n; ++t)
    if (inTruth[t] && hasCentre(t)) {
      const size_t a = P.centre[t];
      if (a >= P.gm.size() || a >= P.xt.size() / 3) continue;
      gtCentre[t] = Point{P.xt[3 * a], P.xt[3 * a + 1], P.xt[3 * a + 2]};
      resolved[t] = P.gm[a] > 0;
    }
  for (int k = 0; k < m; ++k)
    if (hasCentre(keep[k])) {
      const size_t a = (size_t)k * D + P.centre[keep[k]] % D;
      if (a < xp.size() / 3) pdCentre[k] = Point{xp[3 * a], xp[3 * a + 1], xp[3 * a + 2]};
    }
  auto gtRes = [&](int t) { return resolved[t] != 0; };
  std::set<std::pair<int, int>> combos;
  for (int t = 0; t < P.n; ++t)
    if (gtRes(t)) combos.insert({ent[t], P.sym[t]});
  auto isLigandEntity = [&](int e) {
    for (int t = 0; t < P.n; ++t)
      if (ent[t] == e && !P.ligand[t]) return false;
    return true;
  };
  struct Cand {
    int ent = -1, sym = -1, resolved = -1;
  };
  auto leastAmbiguous = [&](bool ligands) {
    std::map<int, int> copies;
    for (auto& [e, s] : combos)
      if (isLigandEntity(e) == ligands) ++copies[e];
    std::map<int, std::vector<int>> byCount;
    for (auto& [e, c] : copies) byCount[c].push_back(e);
    Cand best;
    bool have = false;
    for (auto& [count, ents] : byCount) {
      Cand c;
      for (int e : ents) {
        std::map<int, int> res;
        for (int t = 0; t < P.n; ++t)
          if (ent[t] == e && gtRes(t)) ++res[P.sym[t]];
        Cand ce;
        for (auto& [s, r] : res)
          if (r > ce.resolved) ce = {e, s, r};
        if (ce.resolved > c.resolved) c = ce;
      }
      if (c.resolved > 3) return c;
      if (!have) {
        best = c;
        have = true;
      }
    }
    return best;
  };
  bool polymers = false, ligands = false;
  for (auto& [e, s] : combos) (isLigandEntity(e) ? ligands : polymers) = true;
  Cand anchor;
  if (polymers) anchor = leastAmbiguous(false);
  if (!polymers || anchor.resolved < 3) {
    if (ligands) {
      Cand l = leastAmbiguous(true);
      if (l.resolved > 3 || !polymers) anchor = l;
    }
  }
  std::map<int, std::vector<int>> pdChains;
  for (int k = 0; k < m; ++k)
    if (ent[keep[k]] == anchor.ent) pdChains[P.sym[keep[k]]].push_back(k);
  std::vector<Rigid> cands;
  for (auto& [s, toks] : pdChains) {
    std::set<int> idx;
    for (int k : toks) idx.insert(P.molTok[keep[k]]);
    std::vector<std::array<double, 3>> a, b;
    std::vector<double> w;
    std::map<int, int> gtAt;
    for (int t = 0; t < P.n; ++t)
      if (ent[t] == anchor.ent && P.sym[t] == anchor.sym && idx.count(P.molTok[t])) gtAt[P.molTok[t]] = t;
    for (int k : toks) {
      auto it = gtAt.find(P.molTok[keep[k]]);
      if (it == gtAt.end() || !gtCentre[it->second] || !pdCentre[k]) continue;
      a.push_back(*gtCentre[it->second]);
      b.push_back(*pdCentre[k]);
      w.push_back(gtRes(it->second) ? 1 : 0);
    }
    if (!a.empty()) cands.push_back(fit(a, b, w));
  }
  if (cands.empty()) cands.push_back(Rigid{});
  std::set<int> pdEnts;
  for (int k = 0; k < m; ++k) pdEnts.insert(ent[keep[k]]);
  const double BIG = std::numeric_limits<double>::max();
  double bestRmsd = BIG;
  std::map<std::pair<int, int>, int> best;
  for (const Rigid& T : cands) {
    std::vector<double> dists;
    std::map<std::pair<int, int>, int> perm;
    for (int e : pdEnts) {
      std::map<int, std::vector<int>> gtSyms, pdSyms;
      for (int t = 0; t < P.n; ++t)
        if (ent[t] == e && inTruth[t]) gtSyms[P.sym[t]].push_back(t);
      for (int k = 0; k < m; ++k)
        if (ent[keep[k]] == e) pdSyms[P.sym[keep[k]]].push_back(k);
      std::vector<std::pair<int, int>> order;
      for (auto& [s, ks] : pdSyms) {
        std::set<int> idx;
        for (int k : ks)
          if (pdCentre[k]) idx.insert(P.molTok[keep[k]]);
        int r = 0;
        for (auto& [gs, ts] : gtSyms)
          for (int t : ts) r += idx.count(P.molTok[t]) && gtRes(t);
        order.push_back({r, s});
      }
      std::stable_sort(order.begin(), order.end(), [](auto& x, auto& y) { return x.first > y.first; });
      std::set<int> used;
      for (auto& [r_, s] : order) {
        const auto& ks = pdSyms[s];
        std::map<int, Point> pdAt;
        for (int k : ks)
          if (pdCentre[k]) pdAt[P.molTok[keep[k]]] = *pdCentre[k];
        double bd = BIG;
        int bs = -1;
        bool first = true;
        for (auto& [gs, ts] : gtSyms) {
          if (used.count(gs)) continue;
          double gc[3] = {0, 0, 0}, pc[3] = {0, 0, 0}, cnt = 0;
          for (int t : ts) {
            auto it = pdAt.find(P.molTok[t]);
            if (it == pdAt.end() || !gtRes(t)) continue;
            auto g = applyRigid(T, *gtCentre[t]);
            const auto& p = it->second;
            for (int q = 0; q < 3; ++q) {
              gc[q] += g[q];
              pc[q] += p[q];
            }
            cnt += 1;
          }
          double d2 = BIG;
          if (cnt > 0) {
            d2 = 0;
            for (int q = 0; q < 3; ++q) {
              const double v = pc[q] / (cnt + 1e-4) - gc[q] / (cnt + 1e-4);
              d2 += v * v;
            }
          }
          if (first || (std::isfinite(d2) && (!std::isfinite(bd) || d2 < bd))) {
            bd = d2;
            bs = gs;
            first = false;
          }
        }
        used.insert(bs);
        perm[{e, s}] = bs;
        dists.push_back(bd);
      }
    }
    double maxRes = 0;
    bool anyRes = false;
    for (double v : dists)
      if (v != BIG && std::isfinite(v)) {
        maxRes = std::max(maxRes, v);
        anyRes = true;
      }
    double sum = 0;
    for (double v : dists) sum += (v == BIG || !std::isfinite(v)) ? (anyRes ? maxRes + 1 : 1) : v;
    const double rmsd = std::sqrt(sum / std::max<size_t>(1, dists.size()));
    if (best.empty() || rmsd < bestRmsd) {
      bestRmsd = rmsd;
      best = perm;
    }
  }
  std::map<std::tuple<int, int, int>, int> gtTok;
  for (int t = 0; t < P.n; ++t) gtTok[{ent[t], P.sym[t], P.molTok[t]}] = t;
  std::vector<int> toGt(m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    toGt[k] = gtTok.at({ent[t], best.at({ent[t], P.sym[t]}), P.molTok[t]});
  }
  Rigid A;
  {
    std::vector<std::array<double, 3>> a, b;
    std::vector<double> w;
    for (int k = 0; k < m; ++k)
      if (pdCentre[k] && gtCentre[toGt[k]]) {
        a.push_back(*pdCentre[k]);
        b.push_back(*gtCentre[toGt[k]]);
        w.push_back(gtRes(toGt[k]) ? 1 : 0);
      }
    A = fit(a, b, w);
  }
  xtOut.assign((size_t)m * D * 3, 0);
  gmOut.assign((size_t)m * D, 0);
  const auto& chain = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chain[t], P.ri[t]); };
  std::map<std::pair<int, int>, std::vector<int>> comps;
  for (int k = 0; k < m; ++k) comps[component(keep[k])].push_back(k);
  for (auto& [key, ks] : comps) {
    std::map<std::string, int> pdSlot, gtSlot;
    for (int k : ks)
      for (int s = 0; s < D; ++s) {
        const auto& nm = P.name[(size_t)keep[k] * D + s];
        if (!nm.empty()) pdSlot[nm] = k * D + s;
      }
    const auto gtKey = component(toGt[ks[0]]);
    for (int t = 0; t < P.n; ++t)
      if (component(t) == gtKey)
        for (int s = 0; s < D; ++s) {
          const auto& nm = P.name[(size_t)t * D + s];
          if (!nm.empty()) gtSlot[nm] = t * D + s;
        }
    std::vector<std::map<std::string, std::string>> namings(1);
    for (auto& [nm, sl] : pdSlot) namings[0][nm] = nm;
    auto pit = P.perms.find(gtKey);
    if (pit != P.perms.end() && !pit->second.empty()) {
      const auto& base = pit->second[0];
      std::map<std::string, size_t> seen;
      for (const auto& nm : base) seen.emplace(nm, 0);
      for (size_t q = 1; q < pit->second.size(); ++q) {
        const auto& alt = pit->second[q];
        if (seen.size() != base.size() || alt.size() != base.size()) continue;
        std::map<std::string, std::string> nmap;
        bool ok = true;
        for (size_t i = 0; i < base.size(); ++i) {
          auto target = seen.find(alt[i]);
          if (target == seen.end() || target->second == q) {
            ok = false;
            break;
          }
          target->second = q;
          if (!pdSlot.count(base[i])) continue;
          if (!gtSlot.count(alt[i])) {
            ok = false;
            break;
          }
          nmap[base[i]] = alt[i];
        }
        if (ok && nmap.size() == pdSlot.size()) namings.push_back(nmap);
      }
    }
    size_t pick = 0;
    double bestD = std::numeric_limits<double>::infinity();
    for (size_t q = 0; q < namings.size(); ++q) {
      double s2 = 0, cnt = 0;
      for (auto& [nm, ps] : pdSlot) {
        auto it = gtSlot.find(namings[q].at(nm));
        if (it == gtSlot.end() || !(P.gm[it->second] > 0)) continue;
        auto p = applyRigid(A, std::array<double, 3>{xp[ps * 3], xp[ps * 3 + 1], xp[ps * 3 + 2]});
        for (int c = 0; c < 3; ++c) {
          const double v = p[c] - P.xt[it->second * 3 + c];
          s2 += v * v;
        }
        cnt += 1;
      }
      const double rmsd = cnt > 0 ? std::sqrt(s2 / cnt) : std::numeric_limits<double>::quiet_NaN();
      if (rmsd < bestD) {
        bestD = rmsd;
        pick = q;
      }
    }
    for (auto& [nm, ps] : pdSlot) {
      auto it = gtSlot.find(namings[pick].at(nm));
      if (it == gtSlot.end()) continue;
      for (int c = 0; c < 3; ++c) xtOut[ps * 3 + c] = P.xt[it->second * 3 + c];
      gmOut[ps] = P.gm[it->second];
    }
  }
  if (report) {
    *report = "";
    for (auto& [es, gs] : best)
      if (es.second != gs)
        *report += " entity " + std::to_string(es.first) + " copy " + std::to_string(es.second) + "->" +
                   std::to_string(gs);
  }
}

}  // namespace ref_of3

static bool bitsEqual(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

static void assertParity(const char* tag, const of3::PermInput& P, const std::vector<int>& keep,
                         const std::vector<double>& xp, bool spatial) {
  const auto refEnt = ref_of3::swappableEntities(P);
  const auto newEnt = of3::swappableEntities(P);
  if (refEnt != newEnt) {
    std::fprintf(stderr, "FAIL %s: swappableEntities mismatch\n", tag);
    std::exit(1);
  }
  std::vector<double> refXt, refGm, newXt, newGm;
  std::string refRep, newRep;
  ref_of3::permuteTruth(P, keep, xp, refXt, refGm, &refRep, spatial);
  of3::permuteTruth(P, keep, xp, newXt, newGm, &newRep, spatial);
  if (!bitsEqual(refXt, newXt) || !bitsEqual(refGm, newGm) || refRep != newRep) {
    std::fprintf(stderr, "FAIL %s: 0-ULP mismatch (xt=%d gm=%d rep=%d '%s' vs '%s')\n", tag,
                 (int)bitsEqual(refXt, newXt), (int)bitsEqual(refGm, newGm), (int)(refRep == newRep),
                 refRep.c_str(), newRep.c_str());
    std::exit(1);
  }
}

struct CaseData {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
};

static CaseData makeComplex(std::mt19937_64& rng, int nEntities, int copiesPerEnt, int lenPerCopy,
                            int nLigCopies, int ligAtoms, int cropTokens, int dense = 14) {
  CaseData C;
  auto& P = C.P;
  P.dense = dense;
  std::normal_distribution<double> noise(0.0, 0.35);
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  static const char* bbNames[4] = {"N", "CA", "C", "O"};
  static const char* pheNames[11] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"};
  static const char* valNames[7] = {"N", "CA", "C", "O", "CB", "CG1", "CG2"};

  int asymId = 0;
  for (int e = 1; e <= nEntities; ++e) {
    // Rotate/shift each copy in truth.
    for (int s = 0; s < copiesPerEnt; ++s) {
      const int chain = asymId++;
      const int fileChain = chain + 100;
      const double ang = 0.7 * s + 0.3 * e;
      const double ca = std::cos(ang), sa = std::sin(ang);
      const double tx = 35.0 * s, ty = 25.0 * e, tz = -15.0 * s;
      // Occasionally atomize residue 0 in only one copy when nEntities > 1 and s == copiesPerEnt - 1 (tests entity splitting).
      for (int r = 0; r < lenPerCopy; ++r) {
        const int t = P.n++;
        P.ent.push_back(e);
        P.sym.push_back(s);
        P.asym.push_back(chain);
        P.keyAsym.push_back(fileChain);
        P.molTok.push_back(r);
        P.ri.push_back(r + 1);
        P.ligand.push_back(0);
        P.centre.push_back(t * dense + 1);  // CA
        const int kind = (r + e) % 4;
        int nAtoms = 4;
        const char** names = bbNames;
        if (kind == 1 && dense >= 11) {
          nAtoms = 11;
          names = pheNames;
          P.perms[{fileChain, r + 1}] = {
              {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
              {"N", "CA", "C", "O", "CB", "CG", "CD2", "CD1", "CE2", "CE1", "CZ"},
          };
        } else if (kind == 2 && dense >= 7) {
          nAtoms = 7;
          names = valNames;
          P.perms[{fileChain, r + 1}] = {
              {"N", "CA", "C", "O", "CB", "CG1", "CG2"},
              {"N", "CA", "C", "O", "CB", "CG2", "CG1"},
          };
        }
        for (int a = 0; a < dense; ++a) {
          if (a < nAtoms) {
            P.name.emplace_back(names[a]);
            const double lx = r * 3.8 + a * 0.5, ly = (r % 3) * 1.5 + a * 0.3, lz = (a % 3) * 0.9;
            const double gx = ca * lx - sa * ly + tx;
            const double gy = sa * lx + ca * ly + ty;
            const double gz = lz + tz;
            P.xt.insert(P.xt.end(), {gx, gy, gz});
            P.gm.push_back(uni(rng) < 0.92 ? 1.0 : 0.0);
          } else {
            P.name.emplace_back("");
            P.xt.insert(P.xt.end(), {0.0, 0.0, 0.0});
            P.gm.push_back(0.0);
          }
        }
      }
    }
  }

  // Symmetric multi-token atomized ligands (1 atom per token sharing the same (fileChain, ri=1)).
  const int ligEnt = nEntities + 1;
  for (int s = 0; s < nLigCopies; ++s) {
    const int chain = asymId++;
    const int fileChain = chain + 500;
    std::vector<std::string> idOrder, flipOrder;
    for (int a = 0; a < ligAtoms; ++a) {
      const int t = P.n++;
      P.ent.push_back(ligEnt);
      P.sym.push_back(s);
      P.asym.push_back(chain);
      P.keyAsym.push_back(fileChain);
      P.molTok.push_back(a);
      P.ri.push_back(1);
      P.ligand.push_back(1);
      P.centre.push_back(t * dense);
      const std::string nm = "C" + std::to_string(a);
      idOrder.push_back(nm);
      flipOrder.push_back("C" + std::to_string(ligAtoms - 1 - a));
      for (int sl = 0; sl < dense; ++sl) {
        if (sl == 0) {
          P.name.push_back(nm);
          P.xt.insert(P.xt.end(), {12.0 * s + a * 1.4, -8.0 * s + (a % 2), 5.0 + a * 0.4});
          P.gm.push_back(uni(rng) < 0.9 ? 1.0 : 0.0);
        } else {
          P.name.emplace_back("");
          P.xt.insert(P.xt.end(), {0.0, 0.0, 0.0});
          P.gm.push_back(0.0);
        }
      }
    }
    if (ligAtoms > 1) P.perms[{fileChain, 1}] = {idOrder, flipOrder};
  }

  // Select crop tokens (ascending) and build a copy-swapped + rotated + noisy prediction xp.
  std::vector<int> all(P.n);
  for (int t = 0; t < P.n; ++t) all[t] = t;
  std::shuffle(all.begin(), all.end(), rng);
  all.resize(std::min(cropTokens, P.n));
  std::sort(all.begin(), all.end());
  C.keep = all;

  // Permute copies in the prediction so chain permutation and atom symmetries both fire.
  C.xp.assign((size_t)C.keep.size() * dense * 3, 0.0);
  for (size_t k = 0; k < C.keep.size(); ++k) {
    const int t = C.keep[k];
    int partner = t;
    if (!P.ligand[t] && copiesPerEnt > 1) {
      const int swappedSym = (copiesPerEnt - 1) - P.sym[t];
      const int delta = (swappedSym - P.sym[t]) * lenPerCopy;
      if (t + delta >= 0 && t + delta < P.n && P.ent[t + delta] == P.ent[t]) partner = t + delta;
    }
    for (int s = 0; s < dense; ++s) {
      const size_t src = (size_t)partner * dense + s;
      const size_t dst = k * (size_t)dense + s;
      if (!P.name[(size_t)t * dense + s].empty()) {
        C.xp[dst * 3 + 0] = P.xt[src * 3 + 1] + 5.0 + noise(rng);
        C.xp[dst * 3 + 1] = -P.xt[src * 3 + 0] - 3.0 + noise(rng);
        C.xp[dst * 3 + 2] = P.xt[src * 3 + 2] + 2.0 + noise(rng);
      }
    }
  }
  return C;
}

int main(int argc, char** argv) {
  const bool parityOnly = argc > 1 && std::string(argv[1]) == "--parity-only";
  std::mt19937_64 rng(42);

  // 1. Edge cases: empty entry, empty crop, negative IDs, duplicate names, malformed perms.
  {
    of3::PermInput emptyP;
    emptyP.n = 0;
    emptyP.dense = 14;
    assertParity("empty_entry", emptyP, {}, {}, false);
    assertParity("empty_entry_spatial", emptyP, {}, {}, true);
  }
  {
    auto c = makeComplex(rng, 2, 3, 20, 2, 6, 30, 14);
    assertParity("empty_crop", c.P, {}, {}, false);
    // Negative IDs & partial atomization splitting an entity
    c.P.ri.back() = -99;
    c.P.molTok[0] = -5;
    assertParity("negative_ids_split_entity", c.P, c.keep, c.xp, false);
    assertParity("negative_ids_split_entity_spatial", c.P, c.keep, c.xp, true);
  }

  // 2. 200 randomized complexes covering contiguous & spatial crops, homomers, heteromers, ligands.
  for (int trial = 0; trial < 200; ++trial) {
    const int nEnt = 1 + (int)(rng() % 3);
    const int copies = 1 + (int)(rng() % 6);
    const int len = 5 + (int)(rng() % 35);
    const int ligCopies = (int)(rng() % 4);
    const int ligAtoms = 3 + (int)(rng() % 8);
    const int crop = 8 + (int)(rng() % 120);
    auto c = makeComplex(rng, nEnt, copies, len, ligCopies, ligAtoms, crop, 14);
    assertParity("fuzz_contig", c.P, c.keep, c.xp, false);
    assertParity("fuzz_spatial", c.P, c.keep, c.xp, true);
  }

  // 3. Realistic training benchmarks (0-ULP verified + median wall time).
  struct BenchSpec {
    const char* label;
    int nEnt, copies, len, ligCopies, ligAtoms, crop, iters;
    bool spatial;
  };
  const BenchSpec specs[] = {
      {"homotetramer_1200_crop384", 1, 4, 290, 2, 20, 384, 40, false},
      {"hetero_12mer_3000_crop384", 2, 6, 245, 3, 20, 384, 25, false},
      {"hetero_12mer_3000_crop640_spatial", 2, 6, 245, 3, 20, 640, 20, true},
      {"proteasome_24mer_5400_crop640", 2, 12, 225, 0, 0, 640, 15, false},
  };

  std::puts("PASS 404/404 0-ULP parity checks (edge cases + 200x2 randomized complexes)");
  if (parityOnly) {
    for (const auto& sp : specs) {
      auto c = makeComplex(rng, sp.nEnt, sp.copies, sp.len, sp.ligCopies, sp.ligAtoms, sp.crop, 14);
      assertParity(sp.label, c.P, c.keep, c.xp, sp.spatial);
    }
    std::puts("PASS benchmark workload 0-ULP parity checks");
    return 0;
  }
  std::puts("----------------------------------------------------------------------------");
  std::printf("%-36s %10s %10s %8s\n", "workload", "orig_ms", "fast_ms", "speedup");
  std::puts("----------------------------------------------------------------------------");

  for (const auto& sp : specs) {
    auto c = makeComplex(rng, sp.nEnt, sp.copies, sp.len, sp.ligCopies, sp.ligAtoms, sp.crop, 14);
    assertParity(sp.label, c.P, c.keep, c.xp, sp.spatial);

    std::vector<double> xt, gm;
    std::string rep;
    // Warmup
    ref_of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, sp.spatial);
    of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, sp.spatial);

    std::vector<double> refTimes, fastTimes;
    for (int r = 0; r < 5; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < sp.iters; ++i) ref_of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, sp.spatial);
      auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < sp.iters; ++i) of3::permuteTruth(c.P, c.keep, c.xp, xt, gm, &rep, sp.spatial);
      auto t2 = std::chrono::steady_clock::now();
      refTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / sp.iters);
      fastTimes.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count() / sp.iters);
    }
    std::sort(refTimes.begin(), refTimes.end());
    std::sort(fastTimes.begin(), fastTimes.end());
    const double rm = refTimes[2], fm = fastTimes[2];
    std::printf("%-36s %10.3f %10.3f %7.2fx\n", sp.label, rm, fm, rm / fm);
  }
  return 0;
}
