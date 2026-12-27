// OpenFold3's ground-truth permutation (openfold3/core/utils/permutation_alignment.py, AF3 SI 4.2): which copy of a
// repeated molecule in the truth each predicted molecule is scored against, and which naming of each symmetric
// component (a Val's CG1/CG2, a Phe's ring, a symmetric ligand) - chosen on the mini-rollout's prediction and then
// used by every loss of the step. On the host, in float64.
//
//   anchor        the truth's least ambiguous molecule: of the entities with the fewest copies, the copy with the
//                 most resolved token centres (more than 3), a polymer before a ligand (get_gt_anchor_mask)
//   alignments    the anchor's resolved centres onto each predicted copy of its entity, one candidate each
//                 (get_anchor_transformations)
//   matching      for each candidate, every predicted molecule greedily to the nearest unused truth copy of its entity
//                 by centroid (the predicted molecules with the most resolved truth first); the candidate whose
//                 matched centroids are nearest wins (find_greedy_optimal_mol_permutation)
//   atoms         the prediction aligned onto the permuted truth's centres, then within each component the RDKit
//                 automorphism (grad/make_of3_example.py's perms.txt) nearest over the resolved atoms
//                 (get_final_atom_permutation_index)
//
// The prediction is the crop, and the truth what of the entry is symmetry-related to it (separate_cropped_and_gt): a
// cropped copy of chain A may be matched to chain B's same residues - after a spatial crop, only if B is in the crop
// (mol_labels.py:794-814). The anchor is chosen as there (permutation_alignment.py:195-346), by the resolved centres of
// that truth: a spatial crop's anchor copy counts its centres outside the crop too.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include "of3loss.h"

namespace of3 {

struct PermInput {
  // the whole entry: per token its entity, copy (sym), chain (asym), position in its molecule, residue index, whether
  // a ligand's, its centre slot (-1 none); per slot its name; the truth and its resolved mask
  int n = 0, dense = 0;
  std::vector<int> ent, sym, asym, molTok, ri, centre;
  std::vector<int> keyAsym;                // (the files' chain for a token - Example::keyAsym; empty: asym)
  std::vector<char> ligand;
  std::vector<std::string> name;           // [n * dense], "" where no atom
  std::vector<double> xt, gm;
  // a component's symmetric namings (perms.txt): (asym, residue) -> namings, the first the identity's order
  std::map<std::pair<int, int>, std::vector<std::vector<std::string>>> perms;
  std::vector<std::array<int, 2>> bonds{};  // Protenix / Mol-1: external covalent edges, whole-entry atom slots
};

// R, t minimising sum w |R a_i + t - b_i|^2 (weightedAlign's quaternion method), applied to points
struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };
inline Rigid fit(const std::vector<std::array<double, 3>>& a, const std::vector<std::array<double, 3>>& b, const std::vector<double>& w) {
  std::vector<double> A(a.size() * 3), B(b.size() * 3);
  for (size_t i = 0; i < a.size(); ++i) for (int q = 0; q < 3; ++q) { A[i * 3 + q] = a[i][q]; B[i * 3 + q] = b[i][q]; }
  Rigid r; weightedAlign(A, B, w, r.R, r.t); return r;
}
inline std::array<double, 3> applyRigid(const Rigid& r, const std::array<double, 3>& p) {
  std::array<double, 3> o;
  for (int q = 0; q < 3; ++q) { o[q] = r.t[q]; for (int c = 0; c < 3; ++c) o[q] += r.R[q][c] * p[c]; }
  return o;
}

namespace detail {

inline uint64_t mix64(uint64_t v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  v ^= v >> 31;
  return v;
}

inline uint64_t packPair(int a, int b) {
  return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
}

inline size_t tableCap(size_t count) {
  size_t cap = 8;
  while (cap < count * 2 + 2) cap <<= 1;
  return cap;
}

struct PairSet {
  std::vector<uint64_t> keys;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.assign(cap, 0);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void insert(int a, int b) {
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return;
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = k;
  }
  bool contains(int a, int b) const {
    if (used.empty()) return false;
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return true;
      idx = (idx + 1) & mask;
    }
    return false;
  }
};

template <typename V>
struct IntMap {
  std::vector<int> keys;
  std::vector<V> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.assign(cap, 0);
    vals.resize(cap);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void set(int k, const V& v) {
    size_t idx = (size_t)mix64((uint32_t)k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) { vals[idx] = v; return; }
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = k;
    vals[idx] = v;
  }
  const V* find(int k) const {
    if (used.empty()) return nullptr;
    size_t idx = (size_t)mix64((uint32_t)k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return &vals[idx];
      idx = (idx + 1) & mask;
    }
    return nullptr;
  }
};

template <typename V>
struct PairMap {
  std::vector<uint64_t> keys;
  std::vector<V> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.assign(cap, 0);
    vals.resize(cap);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void set(int a, int b, const V& v) {
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) { vals[idx] = v; return; }
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = k;
    vals[idx] = v;
  }
  const V* find(int a, int b) const {
    if (used.empty()) return nullptr;
    const uint64_t k = packPair(a, b);
    size_t idx = (size_t)mix64(k) & mask;
    while (used[idx]) {
      if (keys[idx] == k) return &vals[idx];
      idx = (idx + 1) & mask;
    }
    return nullptr;
  }
};

struct Tuple3Map {
  struct Key { int a, b, c; };
  std::vector<Key> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  static uint64_t hash(int a, int b, int c) {
    return mix64(packPair(a, b) ^ (mix64((uint32_t)c + 0x9e3779b97f4a7c15ULL)));
  }
  void init(size_t expected) {
    const size_t cap = tableCap(expected);
    keys.resize(cap);
    vals.assign(cap, -1);
    used.assign(cap, 0);
    mask = cap - 1;
  }
  void set(int a, int b, int c, int v) {
    size_t idx = (size_t)hash(a, b, c) & mask;
    while (used[idx]) {
      if (keys[idx].a == a && keys[idx].b == b && keys[idx].c == c) { vals[idx] = v; return; }
      idx = (idx + 1) & mask;
    }
    used[idx] = 1;
    keys[idx] = {a, b, c};
    vals[idx] = v;
  }
  int at(int a, int b, int c) const {
    if (!used.empty()) {
      size_t idx = (size_t)hash(a, b, c) & mask;
      while (used[idx]) {
        if (keys[idx].a == a && keys[idx].b == b && keys[idx].c == c) return vals[idx];
        idx = (idx + 1) & mask;
      }
    }
    throw std::out_of_range("of3::permuteTruth: missing matched truth token");
  }
};

inline std::vector<int> swappableEntitiesImpl(const PermInput& P, int& numKindsOut) {
  numKindsOut = 0;
  if (P.n <= 0) return {};
  std::vector<int> order(P.n);
  bool alreadySorted = true;
  order[0] = 0;
  for (int t = 1; t < P.n; ++t) {
    order[t] = t;
    if (P.ent[t] < P.ent[t - 1] || (P.ent[t] == P.ent[t - 1] && P.sym[t] < P.sym[t - 1])) alreadySorted = false;
  }
  if (!alreadySorted) {
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (P.ent[a] != P.ent[b]) return P.ent[a] < P.ent[b];
      if (P.sym[a] != P.sym[b]) return P.sym[a] < P.sym[b];
      return a < b;
    });
  }

  struct Slice { int origEnt, lo, hi; uint64_t hash; };
  std::vector<Slice> slices;
  for (int lo = 0; lo < P.n;) {
    const int e0 = P.ent[order[lo]], s0 = P.sym[order[lo]];
    int hi = lo + 1;
    while (hi < P.n && P.ent[order[hi]] == e0 && P.sym[order[hi]] == s0) ++hi;
    uint64_t h = mix64(packPair(e0, hi - lo));
    for (int i = lo; i < hi; ++i) {
      const int t = order[i];
      h = mix64(h ^ (packPair(P.molTok[t], P.ri[t]) + 0x9e3779b97f4a7c15ULL));
    }
    slices.push_back({e0, lo, hi, h});
    lo = hi;
  }

  const size_t cap = tableCap(slices.size());
  const size_t mask = cap - 1;
  std::vector<int> table(cap, -1);
  std::vector<int> sliceKind(slices.size(), 0);
  std::vector<int> ent(P.n);

  auto sameSlice = [&](const Slice& x, const Slice& y) {
    if (x.origEnt != y.origEnt || (x.hi - x.lo) != (y.hi - y.lo)) return false;
    const int len = x.hi - x.lo;
    for (int k = 0; k < len; ++k) {
      const int tx = order[x.lo + k], ty = order[y.lo + k];
      if (P.molTok[tx] != P.molTok[ty] || P.ri[tx] != P.ri[ty]) return false;
    }
    return true;
  };

  for (size_t c = 0; c < slices.size(); ++c) {
    const Slice& cur = slices[c];
    size_t idx = (size_t)cur.hash & mask;
    int kind = 0;
    while (table[idx] >= 0) {
      const int prev = table[idx];
      if (slices[prev].hash == cur.hash && sameSlice(slices[prev], cur)) {
        kind = sliceKind[prev];
        break;
      }
      idx = (idx + 1) & mask;
    }
    if (kind == 0) {
      kind = ++numKindsOut;
      table[idx] = (int)c;
    }
    sliceKind[c] = kind;
    for (int i = cur.lo; i < cur.hi; ++i) ent[order[i]] = kind;
  }
  return ent;
}

struct NamedSlot {
  std::string_view name;
  int order;
  int slot;
};

inline void sortUniqueKeepLast(std::vector<NamedSlot>& v) {
  if (v.size() <= 1) return;
  std::sort(v.begin(), v.end(), [](const NamedSlot& a, const NamedSlot& b) {
    return a.name != b.name ? a.name < b.name : a.order < b.order;
  });
  size_t out = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i + 1 < v.size() && v[i + 1].name == v[i].name) continue;
    v[out++] = v[i];
  }
  v.resize(out);
}

struct BaseEntry {
  std::string_view name;
  size_t origPos;
  int pdIdx;
  int gtSlot;
};

}  // namespace detail

// each token's entity, an entity split where its copies are tokenised differently (a residue atomised for its bond to a
// ligand in some copies alone): only copies that match token for token can be swapped
inline std::vector<int> swappableEntities(const PermInput& P) {
  int numKinds = 0;
  return detail::swappableEntitiesImpl(P, numKinds);
}

// The permuted truth for a prediction over tokens `keep` (indices into the whole entry, ascending) with positions
// `xp` in the crop's dense layout: xtOut/gmOut in that layout. `report` (optional) gets the chain matching;
// `spatial`: the crop was a spatial one.
inline void permuteTruth(const PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                         std::vector<double>& xtOut, std::vector<double>& gmOut, std::string* report = nullptr, bool spatial = false) {
  const int m = (int)keep.size(), D = P.dense;
  if (m == 0 || P.n <= 0) {
    const size_t outSlots = (m > 0 && D > 0) ? (size_t)m * (size_t)D : 0;
    xtOut.assign(outSlots * 3, 0);
    gmOut.assign(outSlots, 0);
    if (report) *report = "";
    return;
  }

  int numKinds = 0;
  const std::vector<int> ent = detail::swappableEntitiesImpl(P, numKinds);

  detail::PairSet cropPos, cropMol;
  cropPos.init((size_t)m);
  if (spatial) cropMol.init((size_t)m);
  for (int t : keep) {
    cropPos.insert(ent[t], P.molTok[t]);
    if (spatial) cropMol.insert(ent[t], P.sym[t]);
  }

  auto hasCentre = [&](int t) {
    return (size_t)t < P.centre.size() && P.centre[t] >= 0 && D > 0 && P.centre[t] / D == t;
  };
  using Point = std::array<double, 3>;
  std::vector<char> inTruth(P.n, 0), hasGtCentre(P.n, 0), resolved(P.n, 0);
  std::vector<Point> gtCentre(P.n);
  std::vector<char> isLigandEnt((size_t)numKinds + 1, 1);

  const size_t xtPoints = P.xt.size() / 3;
  std::vector<std::pair<int, int>> resPairs;
  resPairs.reserve((size_t)P.n);
  for (int t = 0; t < P.n; ++t) {
    const int e = ent[t];
    if (!P.ligand[t]) isLigandEnt[e] = 0;
    const bool inT = cropPos.contains(e, P.molTok[t]) && (!spatial || cropMol.contains(e, P.sym[t]));
    inTruth[t] = inT;
    if (inT && hasCentre(t)) {
      const size_t a = (size_t)P.centre[t];
      if (a < P.gm.size() && a < xtPoints) {
        hasGtCentre[t] = 1;
        gtCentre[t] = Point{P.xt[3 * a], P.xt[3 * a + 1], P.xt[3 * a + 2]};
        if (P.gm[a] > 0) {
          resolved[t] = 1;
          resPairs.push_back({e, P.sym[t]});
        }
      }
    }
  }

  std::vector<char> hasPdCentre(m, 0);
  std::vector<Point> pdCentre(m);
  const size_t xpPoints = xp.size() / 3;
  for (int k = 0; k < m; ++k) {
    if (hasCentre(keep[k])) {
      const size_t a = (size_t)k * (size_t)D + (size_t)(P.centre[keep[k]] % D);
      if (a < xpPoints) {
        hasPdCentre[k] = 1;
        pdCentre[k] = Point{xp[3 * a], xp[3 * a + 1], xp[3 * a + 2]};
      }
    }
  }

  // ---- the anchor
  if (!std::is_sorted(resPairs.begin(), resPairs.end())) std::sort(resPairs.begin(), resPairs.end());
  std::vector<int> entCopies((size_t)numKinds + 1, 0);
  std::vector<int> entBestSym((size_t)numKinds + 1, -1);
  std::vector<int> entBestRes((size_t)numKinds + 1, -1);
  bool polymers = false, ligands = false;
  for (size_t i = 0; i < resPairs.size();) {
    const int e = resPairs[i].first, s = resPairs[i].second;
    size_t j = i + 1;
    while (j < resPairs.size() && resPairs[j].first == e && resPairs[j].second == s) ++j;
    const int r = (int)(j - i);
    ++entCopies[e];
    if (r > entBestRes[e]) {
      entBestRes[e] = r;
      entBestSym[e] = s;
    }
    (isLigandEnt[e] ? ligands : polymers) = true;
    i = j;
  }

  struct Cand { int ent = -1, sym = -1, resolved = -1; };
  auto leastAmbiguous = [&](bool wantLig) {
    std::vector<std::pair<int, int>> countEnt;
    for (int e = 1; e <= numKinds; ++e) {
      if (entCopies[e] > 0 && (isLigandEnt[e] != 0) == wantLig) countEnt.push_back({entCopies[e], e});
    }
    std::sort(countEnt.begin(), countEnt.end());
    Cand best;
    bool have = false;
    for (size_t i = 0; i < countEnt.size();) {
      const int cnt = countEnt[i].first;
      size_t j = i;
      Cand c;
      while (j < countEnt.size() && countEnt[j].first == cnt) {
        const int e = countEnt[j].second;
        if (entBestRes[e] > c.resolved) c = {e, entBestSym[e], entBestRes[e]};
        ++j;
      }
      if (c.resolved > 3) return c;
      if (!have) { best = c; have = true; }
      i = j;
    }
    return best;
  };
  Cand anchor;
  if (polymers) anchor = leastAmbiguous(false);
  if (!polymers || anchor.resolved < 3) {
    if (ligands) { Cand l = leastAmbiguous(true); if (l.resolved > 3 || !polymers) anchor = l; }
  }

  // ---- the candidate alignments: the anchor's centres onto each predicted copy of its entity
  std::vector<std::pair<int, int>> anchorPd;
  for (int k = 0; k < m; ++k) if (ent[keep[k]] == anchor.ent) anchorPd.push_back({P.sym[keep[k]], k});
  std::sort(anchorPd.begin(), anchorPd.end());

  std::vector<Rigid> cands;
  if (!anchorPd.empty()) {
    std::vector<int> anchorGtToks;
    for (int t = 0; t < P.n; ++t) if (ent[t] == anchor.ent && P.sym[t] == anchor.sym) anchorGtToks.push_back(t);
    detail::IntMap<int> anchorGtAt;
    anchorGtAt.init(anchorGtToks.size());
    for (int t : anchorGtToks) anchorGtAt.set(P.molTok[t], t);

    std::vector<Point> a, b;
    std::vector<double> w;
    for (size_t i = 0; i < anchorPd.size();) {
      const int s = anchorPd[i].first;
      size_t j = i;
      a.clear(); b.clear(); w.clear();
      while (j < anchorPd.size() && anchorPd[j].first == s) {
        const int k = anchorPd[j].second;
        const int* gtT = anchorGtAt.find(P.molTok[keep[k]]);
        if (gtT && hasGtCentre[*gtT] && hasPdCentre[k]) {
          a.push_back(gtCentre[*gtT]);
          b.push_back(pdCentre[k]);
          w.push_back(resolved[*gtT] ? 1.0 : 0.0);
        }
        ++j;
      }
      if (!a.empty()) cands.push_back(fit(a, b, w));
      i = j;
    }
  }
  if (cands.empty()) cands.push_back(Rigid{});

  // ---- precompute per-entity predicted and truth copy structures once across all candidate transforms
  std::vector<char> inPdEnt((size_t)numKinds + 1, 0);
  for (int k = 0; k < m; ++k) inPdEnt[ent[keep[k]]] = 1;

  struct GtCopy {
    int sym;
    int resBegin, resEnd;  // slice into EntityMatchData::resMolTok / resGtPt
  };
  struct PdCopy {
    int sym;
    std::vector<int> uniqueMolToks;
    detail::IntMap<Point> pdAt;
  };
  struct PairOverlap {
    double pc[3] = {0, 0, 0};
    double cnt = 0;
    int matchBegin = 0, matchEnd = 0;  // slice into EntityMatchData::matchedRi
  };
  struct EntityMatchData {
    int entId;
    std::vector<GtCopy> gtCopies;
    std::vector<int> resMolTok;
    std::vector<Point> resGtPt;
    std::vector<PdCopy> pdCopies;
    std::vector<int> order;  // indices into pdCopies, sorted by resolved overlap descending
    bool hasPairTable = false;
    std::vector<PairOverlap> pairTable;  // [pdCopies.size() * gtCopies.size()]
    std::vector<int> matchedRi;
  };

  struct EntSymIdx { int e, s, idx; };
  auto entSymLess = [](const EntSymIdx& x, const EntSymIdx& y) {
    if (x.e != y.e) return x.e < y.e;
    if (x.s != y.s) return x.s < y.s;
    return x.idx < y.idx;
  };
  std::vector<EntSymIdx> gtEntToks;
  gtEntToks.reserve((size_t)P.n);
  for (int t = 0; t < P.n; ++t) {
    if (inTruth[t] && inPdEnt[ent[t]]) gtEntToks.push_back({ent[t], P.sym[t], t});
  }
  if (!std::is_sorted(gtEntToks.begin(), gtEntToks.end(), entSymLess)) {
    std::sort(gtEntToks.begin(), gtEntToks.end(), entSymLess);
  }

  std::vector<EntSymIdx> pdEntToks(m);
  for (int k = 0; k < m; ++k) pdEntToks[k] = {ent[keep[k]], P.sym[keep[k]], k};
  if (!std::is_sorted(pdEntToks.begin(), pdEntToks.end(), entSymLess)) {
    std::sort(pdEntToks.begin(), pdEntToks.end(), entSymLess);
  }

  std::vector<EntityMatchData> entData;
  size_t gi = 0, pi = 0;
  size_t totalPairs = 0, maxResInEnt = 0, maxGtCopies = 0;
  for (int e = 1; e <= numKinds; ++e) {
    if (!inPdEnt[e]) continue;
    EntityMatchData ed;
    ed.entId = e;
    while (gi < gtEntToks.size() && gtEntToks[gi].e == e) {
      const int gs = gtEntToks[gi].s;
      const int rb = (int)ed.resMolTok.size();
      while (gi < gtEntToks.size() && gtEntToks[gi].e == e && gtEntToks[gi].s == gs) {
        const int t = gtEntToks[gi].idx;
        if (resolved[t]) {
          ed.resMolTok.push_back(P.molTok[t]);
          ed.resGtPt.push_back(gtCentre[t]);
        }
        ++gi;
      }
      ed.gtCopies.push_back({gs, rb, (int)ed.resMolTok.size()});
    }

    detail::IntMap<int> resCountByMolTok;
    resCountByMolTok.init(ed.resMolTok.size());
    for (int mt : ed.resMolTok) {
      if (const int* prev = resCountByMolTok.find(mt)) resCountByMolTok.set(mt, *prev + 1);
      else resCountByMolTok.set(mt, 1);
    }

    while (pi < pdEntToks.size() && pdEntToks[pi].e == e) {
      const int ps = pdEntToks[pi].s;
      const size_t pStart = pi;
      while (pi < pdEntToks.size() && pdEntToks[pi].e == e && pdEntToks[pi].s == ps) ++pi;
      PdCopy pc;
      pc.sym = ps;
      pc.pdAt.init(pi - pStart);
      for (size_t u = pStart; u < pi; ++u) {
        const int k = pdEntToks[u].idx;
        if (hasPdCentre[k]) {
          const int mt = P.molTok[keep[k]];
          if (!pc.pdAt.find(mt)) pc.uniqueMolToks.push_back(mt);
          pc.pdAt.set(mt, pdCentre[k]);
        }
      }
      ed.pdCopies.push_back(std::move(pc));
    }

    std::vector<std::pair<int, int>> ord(ed.pdCopies.size());
    for (size_t pIdx = 0; pIdx < ed.pdCopies.size(); ++pIdx) {
      int r = 0;
      for (int mt : ed.pdCopies[pIdx].uniqueMolToks) {
        if (const int* c = resCountByMolTok.find(mt)) r += *c;
      }
      ord[pIdx] = {r, (int)pIdx};
    }
    std::stable_sort(ord.begin(), ord.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    ed.order.resize(ord.size());
    for (size_t i = 0; i < ord.size(); ++i) ed.order[i] = ord[i].second;

    // When multiple candidate transforms exist and copy-pair table fits comfortably, precompute (pc, cnt, matched ri)
    // once so candidate evaluation skips hash lookups and predicted-point summation completely.
    const size_t nP = ed.pdCopies.size(), nG = ed.gtCopies.size();
    if (cands.size() > 1 && nP * nG <= 4096) {
      ed.hasPairTable = true;
      ed.pairTable.resize(nP * nG);
      for (size_t pIdx = 0; pIdx < nP; ++pIdx) {
        const auto& pdAt = ed.pdCopies[pIdx].pdAt;
        for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
          const auto& gcInfo = ed.gtCopies[gIdx];
          PairOverlap po;
          po.matchBegin = (int)ed.matchedRi.size();
          for (int ri = gcInfo.resBegin; ri < gcInfo.resEnd; ++ri) {
            const Point* p = pdAt.find(ed.resMolTok[ri]);
            if (!p) continue;
            for (int q = 0; q < 3; ++q) po.pc[q] += (*p)[q];
            po.cnt += 1;
            ed.matchedRi.push_back(ri);
          }
          po.matchEnd = (int)ed.matchedRi.size();
          ed.pairTable[pIdx * nG + gIdx] = po;
        }
      }
    }

    totalPairs += nP;
    maxResInEnt = std::max(maxResInEnt, ed.resGtPt.size());
    maxGtCopies = std::max(maxGtCopies, nG);
    entData.push_back(std::move(ed));
  }

  // ---- the greedy matching under each candidate
  const double BIG = std::numeric_limits<double>::max();
  double bestRmsd = BIG;
  bool haveBest = false;
  struct MatchEntry { int e, s, gs; };
  std::vector<MatchEntry> best, curPerm;
  best.reserve(totalPairs);
  curPerm.reserve(totalPairs);
  std::vector<double> dists;
  dists.reserve(totalPairs);
  std::vector<Point> alignedRes(maxResInEnt);
  std::vector<uint8_t> usedGt(maxGtCopies, 0);

  for (const Rigid& T : cands) {
    dists.clear();
    curPerm.clear();
    for (const auto& ed : entData) {
      const size_t nRes = ed.resGtPt.size();
      for (size_t i = 0; i < nRes; ++i) alignedRes[i] = applyRigid(T, ed.resGtPt[i]);
      const size_t nG = ed.gtCopies.size();
      std::fill(usedGt.begin(), usedGt.begin() + (ptrdiff_t)nG, 0);
      const size_t permBase = curPerm.size();
      curPerm.resize(permBase + ed.pdCopies.size());

      for (int pIdx : ed.order) {
        const auto& pdCopy = ed.pdCopies[pIdx];
        double bd = BIG;
        int bs = -1;
        int bestGIdx = -1;
        bool first = true;
        for (size_t gIdx = 0; gIdx < nG; ++gIdx) {
          if (usedGt[gIdx]) continue;
          const auto& gcInfo = ed.gtCopies[gIdx];
          double gc[3] = {0, 0, 0}, pc[3] = {0, 0, 0}, cnt = 0;
          if (ed.hasPairTable) {
            const PairOverlap& po = ed.pairTable[(size_t)pIdx * nG + gIdx];
            cnt = po.cnt;
            if (cnt > 0) {
              pc[0] = po.pc[0]; pc[1] = po.pc[1]; pc[2] = po.pc[2];
              for (int mi = po.matchBegin; mi < po.matchEnd; ++mi) {
                const Point& g = alignedRes[ed.matchedRi[mi]];
                for (int q = 0; q < 3; ++q) gc[q] += g[q];
              }
            }
          } else {
            for (int ri = gcInfo.resBegin; ri < gcInfo.resEnd; ++ri) {
              const Point* p = pdCopy.pdAt.find(ed.resMolTok[ri]);
              if (!p) continue;
              const Point& g = alignedRes[ri];
              for (int q = 0; q < 3; ++q) { gc[q] += g[q]; pc[q] += (*p)[q]; }
              cnt += 1;
            }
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
            bs = gcInfo.sym;
            bestGIdx = (int)gIdx;
            first = false;
          }
        }
        if (bestGIdx >= 0) usedGt[bestGIdx] = 1;
        curPerm[permBase + (size_t)pIdx] = {ed.entId, pdCopy.sym, bs};
        dists.push_back(bd);
      }
    }
    double maxRes = 0;
    bool anyRes = false;
    for (double v : dists) if (v != BIG && std::isfinite(v)) { maxRes = std::max(maxRes, v); anyRes = true; }
    double sum = 0;
    for (double v : dists) sum += (v == BIG || !std::isfinite(v)) ? (anyRes ? maxRes + 1 : 1) : v;
    const double rmsd = std::sqrt(sum / std::max<size_t>(1, dists.size()));
    if (!haveBest || rmsd < bestRmsd) {
      bestRmsd = rmsd;
      best = curPerm;
      haveBest = true;
    }
  }

  // ---- the crop's tokens in the matched truth copies, and the prediction aligned onto them
  detail::PairMap<int> bestMap;
  detail::PairSet wantedEntSym;
  bestMap.init(best.size());
  wantedEntSym.init(best.size());
  for (const auto& me : best) {
    bestMap.set(me.e, me.s, me.gs);
    wantedEntSym.insert(me.e, me.gs);
  }

  std::vector<int> matchedTruthToks;
  matchedTruthToks.reserve((size_t)m);
  for (int t = 0; t < P.n; ++t) {
    if (inTruth[t] && wantedEntSym.contains(ent[t], P.sym[t])) matchedTruthToks.push_back(t);
  }
  detail::Tuple3Map gtTok;
  gtTok.init(matchedTruthToks.size());
  for (int t : matchedTruthToks) gtTok.set(ent[t], P.sym[t], P.molTok[t], t);

  std::vector<int> toGt(m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const int* gs = bestMap.find(ent[t], P.sym[t]);
    if (!gs) throw std::out_of_range("of3::permuteTruth: missing copy permutation");
    toGt[k] = gtTok.at(ent[t], *gs, P.molTok[t]);
  }

  Rigid A;
  {
    std::vector<Point> a, b;
    std::vector<double> w;
    a.reserve((size_t)m); b.reserve((size_t)m); w.reserve((size_t)m);
    for (int k = 0; k < m; ++k) {
      if (hasPdCentre[k] && hasGtCentre[toGt[k]]) {
        a.push_back(pdCentre[k]);
        b.push_back(gtCentre[toGt[k]]);
        w.push_back(resolved[toGt[k]] ? 1.0 : 0.0);
      }
    }
    A = fit(a, b, w);
  }

  // ---- each component's naming: the automorphism nearest the aligned prediction over the resolved atoms
  const size_t outSlots = D > 0 ? (size_t)m * (size_t)D : 0;
  xtOut.assign(outSlots * 3, 0);
  gmOut.assign(outSlots, 0);

  if (D > 0) {
    const auto& chain = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;

    // Group crop indices k in 0..m-1 by component (chain[keep[k]], P.ri[keep[k]]).
    std::vector<int> pdCompOrder(m);
    bool pdCompSorted = true;
    pdCompOrder[0] = 0;
    for (int k = 1; k < m; ++k) {
      pdCompOrder[k] = k;
      const int ta = keep[k - 1], tb = keep[k];
      if (chain[tb] < chain[ta] || (chain[tb] == chain[ta] && P.ri[tb] < P.ri[ta])) pdCompSorted = false;
    }
    if (!pdCompSorted) {
      std::sort(pdCompOrder.begin(), pdCompOrder.end(), [&](int x, int y) {
        const int tx = keep[x], ty = keep[y];
        if (chain[tx] != chain[ty]) return chain[tx] < chain[ty];
        if (P.ri[tx] != P.ri[ty]) return P.ri[tx] < P.ri[ty];
        return x < y;
      });
    }

    // Collect only the matched truth component keys needed by the crop, then index only their whole-entry tokens.
    detail::PairSet wantedGtComps;
    wantedGtComps.init((size_t)m);
    for (int ci = 0; ci < m;) {
      const int k0 = pdCompOrder[ci];
      const int c0 = chain[keep[k0]], r0 = P.ri[keep[k0]];
      int cj = ci + 1;
      while (cj < m && chain[keep[pdCompOrder[cj]]] == c0 && P.ri[keep[pdCompOrder[cj]]] == r0) ++cj;
      const int gtTok0 = toGt[k0];
      wantedGtComps.insert(chain[gtTok0], P.ri[gtTok0]);
      ci = cj;
    }

    std::vector<int> gtCompOrder;
    gtCompOrder.reserve((size_t)m * 2);
    bool gtCompSorted = true;
    for (int t = 0; t < P.n; ++t) {
      if (!wantedGtComps.contains(chain[t], P.ri[t])) continue;
      if (!gtCompOrder.empty()) {
        const int prev = gtCompOrder.back();
        if (chain[t] < chain[prev] || (chain[t] == chain[prev] && P.ri[t] < P.ri[prev])) gtCompSorted = false;
      }
      gtCompOrder.push_back(t);
    }
    if (!gtCompSorted) {
      std::sort(gtCompOrder.begin(), gtCompOrder.end(), [&](int x, int y) {
        if (chain[x] != chain[y]) return chain[x] < chain[y];
        if (P.ri[x] != P.ri[y]) return P.ri[x] < P.ri[y];
        return x < y;
      });
    }

    detail::PairMap<std::pair<int, int>> gtCompSlices;
    size_t uniqueGtComps = 0;
    const int nGtTok = (int)gtCompOrder.size();
    for (int i = 0; i < nGtTok;) {
      const int c0 = chain[gtCompOrder[i]], r0 = P.ri[gtCompOrder[i]];
      int j = i + 1;
      while (j < nGtTok && chain[gtCompOrder[j]] == c0 && P.ri[gtCompOrder[j]] == r0) ++j;
      ++uniqueGtComps;
      i = j;
    }
    gtCompSlices.init(uniqueGtComps);
    for (int i = 0; i < nGtTok;) {
      const int c0 = chain[gtCompOrder[i]], r0 = P.ri[gtCompOrder[i]];
      int j = i + 1;
      while (j < nGtTok && chain[gtCompOrder[j]] == c0 && P.ri[gtCompOrder[j]] == r0) ++j;
      gtCompSlices.set(c0, r0, {i, j});
      i = j;
    }

    std::vector<detail::NamedSlot> pdSlots, gtSlots;
    std::vector<detail::BaseEntry> baseSorted;
    std::vector<int> basePdByOrig, namingGt, altGtForPd;
    std::vector<size_t> seenRow;
    std::vector<Point> alignedPd;

    for (int ci = 0; ci < m;) {
      const int k0 = pdCompOrder[ci];
      const int c0 = chain[keep[k0]], r0 = P.ri[keep[k0]];
      int cj = ci + 1;
      while (cj < m && chain[keep[pdCompOrder[cj]]] == c0 && P.ri[keep[pdCompOrder[cj]]] == r0) ++cj;

      pdSlots.clear();
      int ord = 0;
      for (int u = ci; u < cj; ++u) {
        const int k = pdCompOrder[u];
        const size_t base = (size_t)keep[k] * (size_t)D;
        for (int s = 0; s < D; ++s) {
          const auto& nm = P.name[base + (size_t)s];
          if (!nm.empty()) pdSlots.push_back({nm, ord++, k * D + s});
        }
      }
      ci = cj;
      if (pdSlots.empty()) continue;
      detail::sortUniqueKeepLast(pdSlots);

      const int gtTok0 = toGt[k0];
      const std::pair<int, int> gtKey = {chain[gtTok0], P.ri[gtTok0]};
      gtSlots.clear();
      if (const auto* sl = gtCompSlices.find(gtKey.first, gtKey.second)) {
        int gord = 0;
        for (int u = sl->first; u < sl->second; ++u) {
          const int t = gtCompOrder[u];
          const size_t base = (size_t)t * (size_t)D;
          for (int s = 0; s < D; ++s) {
            const auto& nm = P.name[base + (size_t)s];
            if (!nm.empty()) gtSlots.push_back({nm, gord++, t * D + s});
          }
        }
      }
      if (gtSlots.empty()) continue;
      detail::sortUniqueKeepLast(gtSlots);

      const size_t pCnt = pdSlots.size();
      namingGt.assign(pCnt, -1);
      {
        size_t gi2 = 0;
        for (size_t p = 0; p < pCnt; ++p) {
          while (gi2 < gtSlots.size() && gtSlots[gi2].name < pdSlots[p].name) ++gi2;
          if (gi2 < gtSlots.size() && gtSlots[gi2].name == pdSlots[p].name) namingGt[p] = gtSlots[gi2].slot;
        }
      }

      size_t numNamings = 1;
      if (!P.perms.empty()) {
        auto pit = P.perms.find(gtKey);
        if (pit != P.perms.end() && pit->second.size() > 1) {
          const auto& base = pit->second[0];
          const size_t B = base.size();
          baseSorted.resize(B);
          for (size_t i = 0; i < B; ++i) baseSorted[i] = {base[i], i, -1, -1};
          std::sort(baseSorted.begin(), baseSorted.end(),
                    [](const detail::BaseEntry& x, const detail::BaseEntry& y) { return x.name < y.name; });
          bool dupBase = false;
          for (size_t i = 0; i + 1 < B; ++i) {
            if (baseSorted[i].name == baseSorted[i + 1].name) { dupBase = true; break; }
          }
          if (!dupBase && B > 0) {
            basePdByOrig.assign(B, -1);
            size_t pi2 = 0, gi2 = 0;
            for (size_t i = 0; i < B; ++i) {
              const auto nm = baseSorted[i].name;
              while (pi2 < pCnt && pdSlots[pi2].name < nm) ++pi2;
              if (pi2 < pCnt && pdSlots[pi2].name == nm) {
                baseSorted[i].pdIdx = (int)pi2;
                basePdByOrig[baseSorted[i].origPos] = (int)pi2;
              }
              while (gi2 < gtSlots.size() && gtSlots[gi2].name < nm) ++gi2;
              if (gi2 < gtSlots.size() && gtSlots[gi2].name == nm) baseSorted[i].gtSlot = gtSlots[gi2].slot;
            }

            seenRow.assign(B, 0);
            altGtForPd.resize(pCnt);
            for (size_t q = 1; q < pit->second.size(); ++q) {
              const auto& alt = pit->second[q];
              if (alt.size() != B) continue;
              bool ok = true;
              size_t mapped = 0;
              for (size_t i = 0; i < B; ++i) {
                const std::string_view targetNm(alt[i]);
                auto it = std::lower_bound(baseSorted.begin(), baseSorted.end(), targetNm,
                                           [](const detail::BaseEntry& e, std::string_view s) { return e.name < s; });
                if (it == baseSorted.end() || it->name != targetNm) { ok = false; break; }
                const size_t pos = (size_t)(it - baseSorted.begin());
                if (seenRow[pos] == q) { ok = false; break; }
                seenRow[pos] = q;
                const int pIdx = basePdByOrig[i];
                if (pIdx < 0) continue;
                if (it->gtSlot < 0) { ok = false; break; }
                altGtForPd[(size_t)pIdx] = it->gtSlot;
                ++mapped;
              }
              if (ok && mapped == pCnt) {
                namingGt.insert(namingGt.end(), altGtForPd.begin(), altGtForPd.end());
                ++numNamings;
              }
            }
          }
        }
      }

      size_t pick = 0;
      if (numNamings > 1) {
        alignedPd.resize(pCnt);
        for (size_t p = 0; p < pCnt; ++p) {
          const int ps = pdSlots[p].slot;
          alignedPd[p] = applyRigid(A, Point{xp[(size_t)ps * 3], xp[(size_t)ps * 3 + 1], xp[(size_t)ps * 3 + 2]});
        }
        double bestD = std::numeric_limits<double>::infinity();
        for (size_t q = 0; q < numNamings; ++q) {
          const int* gtMap = &namingGt[q * pCnt];
          double s2 = 0, cnt = 0;
          for (size_t p = 0; p < pCnt; ++p) {
            const int gs = gtMap[p];
            if (gs < 0 || !(P.gm[(size_t)gs] > 0)) continue;
            const Point& pt = alignedPd[p];
            for (int c = 0; c < 3; ++c) {
              const double v = pt[c] - P.xt[(size_t)gs * 3 + (size_t)c];
              s2 += v * v;
            }
            cnt += 1;
          }
          const double rmsd = cnt > 0 ? std::sqrt(s2 / cnt) : std::numeric_limits<double>::quiet_NaN();
          if (rmsd < bestD) { bestD = rmsd; pick = q; }
        }
      }

      const int* pickedGt = &namingGt[pick * pCnt];
      for (size_t p = 0; p < pCnt; ++p) {
        const int gs = pickedGt[p];
        if (gs < 0) continue;
        const size_t ps = (size_t)pdSlots[p].slot;
        for (int c = 0; c < 3; ++c) xtOut[ps * 3 + (size_t)c] = P.xt[(size_t)gs * 3 + (size_t)c];
        gmOut[ps] = P.gm[(size_t)gs];
      }
    }
  }

  if (report) {
    *report = "";
    for (const auto& me : best) {
      if (me.s != me.gs) {
        *report += " entity " + std::to_string(me.e) + " copy " + std::to_string(me.s) + "->" + std::to_string(me.gs);
      }
    }
  }
}

}  // namespace of3
