// Protenix's training-time truth permutation (bytedance/Protenix: protenix/utils/permutation/permutation.py,
// SymmetricPermutation.permute_label_to_match_mini_rollout, with configs_base.py's perm_configs) - the ground truth
// renamed to match the mini-rollout's prediction before every loss of the step. On the host, in float64 (Protenix
// aligns and scores in float32). Two stages, as there:
//
//   chains (chain_permutation/heuristic.py, MultiChainPermutation; use_center_rmsd, find_gt_anchor_first and
//   accept_it_as_it_is all off; max_num_chains -1 from chain_permutation.run, so no cap)
//     the label       the whole entry restricted as get_gt_full_complex_features restricts it: the atoms of every
//                     crop entity at the positions the crop holds in ANY of its copies, and - for a spatial crop
//                     (get_cropped_asym_only) - only the molecules the crop holds
//     no symmetry     as many label entities as molecules: the truth as it is
//     the anchor      the predicted molecule (at least 4 centre tokens) of an entity some label copy of which has at
//                     least 4 resolved centres at those positions; polymer entities first (the crop's tokens of it
//                     at least 12, at most half ligand), then the fewest label copies, then the longest, a random one
//                     among those left (random.choice: `choice`)
//     candidates      each label copy of the anchor's entity aligned onto the predicted anchor (its resolved centres
//                     at the anchor's positions; skipped when none); then every other predicted molecule, longest
//                     first, to the unused label copy of its entity whose resolved centres' centroid is nearest the
//                     prediction's over the same tokens (the first copy when none is resolved); the candidate with the
//                     smallest mean per-molecule centre RMSD (no re-alignment) wins
//     revert          unless the winner's all-atom aligned RMSD (self_aligned_rmsd, eps 1e-8) beats the identity's by
//                     1e-12, the identity; on any failure (no anchor, no candidate) the identity too, as
//                     chain_permutation.run's except clause leaves the cropped label as it was
//   atoms (atom_permutation.py, AtomPermutation; global_align_wo_symmetric_atom off)
//     the prediction aligned onto the chain-permuted truth over its resolved atoms; then within each component (a
//     reference space: (asym, residue)) with at least 3 resolved atoms, the identity and every distinct naming that
//     moves a resolved atom, the one with the smallest RMSD (sqrt(mean + 1e-8), the permuted truth's mask) - the first
//     on a tie, the namings in torch.unique's (lexicographic) order
//
// Score by chain (asym), but require the match to preserve whole covalently linked components. Pin externally
// bonded atoms in the naming step too, including for old perms.txt files and partners lost to the token crop.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
#include "of3perm.h"

namespace pxperm {

using V3 = std::array<double, 3>;

namespace detail {

inline uint64_t packPairKey(int a, int b) {
  return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

inline uint64_t mix64(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}

struct FlatKeyTable {
  std::vector<uint64_t> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    keys.assign(cap, 0);
    vals.assign(cap, 0);
    used.assign(cap, 0);
    mask = cap - 1;
  }

  // Insert if absent; returns existing value or newly inserted val.
  int putIfAbsent(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (used[s]) {
      if (keys[s] == key) return vals[s];
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = key;
    vals[s] = val;
    return val;
  }

  // Insert or overwrite value for key (matching std::map::operator[]).
  void putOverwrite(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (used[s]) {
      if (keys[s] == key) {
        vals[s] = val;
        return;
      }
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = key;
    vals[s] = val;
  }

  bool find(uint64_t key, int& out) const {
    if (used.empty()) return false;
    size_t s = (size_t)mix64(key) & mask;
    while (used[s]) {
      if (keys[s] == key) {
        out = vals[s];
        return true;
      }
      s = (s + 1) & mask;
    }
    return false;
  }

  int get(uint64_t key) const {
    int out = -1;
    return find(key, out) ? out : -1;
  }
};

}  // namespace detail

// R, t minimising sum w |R a_i + t - b_i|^2, a proper rotation (align_pred_to_true without reflection: a, the pose
// moved; b, the target) - Horn's quaternion, no epsilon in the centroids
struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };
inline Rigid kabsch(const std::vector<V3>& a, const std::vector<V3>& b, const std::vector<double>& w) {
  Rigid r;
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0}, sw = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(w[i] > 0)) continue;
    sw += w[i]; for (int c = 0; c < 3; ++c) { ca[c] += w[i] * a[i][c]; cb[c] += w[i] * b[i][c]; }
  }
  if (!(sw > 0)) return r;
  for (int c = 0; c < 3; ++c) { ca[c] /= sw; cb[c] /= sw; }
  double S[3][3] = {{0}};
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(w[i] > 0)) continue;
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) S[p][q] += w[i] * (a[i][p] - ca[p]) * (b[i][q] - cb[q]);
  }
  double A[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
                    {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                    {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
                    {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}}, V[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) V[i][j] = i == j;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0; for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-300) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(tt * tt + 1), s = tt * c;
      for (int k = 0; k < 4; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  int best = 0; for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
  const double Rm[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                           {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                           {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) r.R[p][q] = Rm[p][q];
  for (int p = 0; p < 3; ++p) { r.t[p] = cb[p]; for (int q = 0; q < 3; ++q) r.t[p] -= r.R[p][q] * ca[q]; }
  return r;
}
inline V3 applyRigid(const Rigid& r, const V3& p) {
  V3 o; for (int q = 0; q < 3; ++q) { o[q] = r.t[q]; for (int c = 0; c < 3; ++c) o[q] += r.R[q][c] * p[c]; } return o;
}
inline double d2(const V3& a, const V3& b) { double s = 0; for (int q = 0; q < 3; ++q) s += (a[q] - b[q]) * (a[q] - b[q]); return s; }

// self_aligned_rmsd: the prediction aligned onto the truth over the mask, sqrt(sum mask |.|^2 / sum mask + eps)
inline double alignedRmsd(const std::vector<V3>& pd, const std::vector<V3>& gt, const std::vector<double>& mask, double eps) {
  double sw = 0; for (double v : mask) sw += v;
  if (!(sw > 0)) return std::numeric_limits<double>::quiet_NaN();
  const Rigid r = kabsch(pd, gt, mask);
  double s = 0; for (size_t i = 0; i < pd.size(); ++i) if (mask[i] > 0) s += mask[i] * d2(applyRigid(r, pd[i]), gt[i]);
  return std::sqrt(s / sw + eps);
}

// Chain matching copies slot s at position molTok. Both ends must agree at those exact slots, including the
// residue and atom names, even for masked atoms or positions outside the crop. Chain ids themselves can change.
struct BondGraph {
  using Site = std::tuple<int, int, int, int, std::string>;  // entity, position, residue, slot, name
  using Links = std::set<std::pair<Site, Site>>;            // all directed links to one partner
  std::map<int, std::map<int, Links>> adj;
  std::map<int, std::multiset<Links>> signature;
  std::vector<int> pinnedVec;

  explicit BondGraph(const of3::PermInput& P) {
    if (P.bonds.empty()) return;
    auto site = [&](int i) {
      const int t = i / P.dense;
      return Site{P.ent[t], P.molTok[t], P.ri[t], i % P.dense, P.name[i]};
    };
    pinnedVec.reserve(P.bonds.size() * 2);
    for (auto [i, j] : P.bonds) {
      if (P.dense <= 0 || i < 0 || j < 0 || (size_t)i >= P.name.size() || (size_t)j >= P.name.size() ||
          P.name[i].empty() || P.name[j].empty()) throw std::invalid_argument("invalid covalent bond endpoint");
      pinnedVec.push_back(i);
      pinnedVec.push_back(j);
      const int a = P.asym[i / P.dense], b = P.asym[j / P.dense];
      adj[a][b].insert({site(i), site(j)});
      adj[b][a].insert({site(j), site(i)});
    }
    std::sort(pinnedVec.begin(), pinnedVec.end());
    pinnedVec.erase(std::unique(pinnedVec.begin(), pinnedVec.end()), pinnedVec.end());
    for (const auto& [a, neighbours] : adj)
      for (const auto& edge : neighbours) signature[a].insert(edge.second);
  }

  bool isPinned(int slot) const {
    return !pinnedVec.empty() && std::binary_search(pinnedVec.begin(), pinnedVec.end(), slot);
  }

  // Compare unassigned partners by their sites, assigned partners also by their actual chain mapping.
  bool compatible(int a, int g, const std::map<int, int>& matched) const {
    if (adj.empty()) return true;
    const auto src = adj.find(a), dst = adj.find(g);
    if (src == adj.end()) return dst == adj.end();
    if (dst == adj.end() || signature.at(a) != signature.at(g)) return false;
    auto sameLinks = [&](int b, int h) {
      const auto x = src->second.find(b), y = dst->second.find(h);
      if (x == src->second.end()) return y == dst->second.end();
      return y != dst->second.end() && x->second == y->second;
    };
    if (!sameLinks(a, g)) return false;
    for (const auto& [b, h] : matched) if (!sameLinks(b, h)) return false;
    return true;
  }

  // Complete only the touched components, including chains missing from the crop. An injective mapping
  // preserving every edge and degree maps whole components onto whole components. A greedy dead end rejects
  // just this anchor candidate; hidden partners are never scored or copied into the crop.
  bool preserves(std::map<int, int> matched) const {
    if (adj.empty()) return true;
    std::set<int> used;
    std::vector<int> todo;
    for (auto [a, g] : matched) {
      if (!used.insert(g).second || !compatible(a, g, matched)) return false;
      if (adj.count(a)) todo.push_back(a);
    }
    for (size_t i = 0; i < todo.size(); ++i) {
      const int a = todo[i], g = matched.at(a);
      for (const auto& [b, links] : adj.at(a)) {
        if (matched.count(b)) continue;
        for (const auto& [h, other] : adj.at(g)) {
          if (used.count(h) || links != other || !compatible(b, h, matched)) continue;
          matched[b] = h; used.insert(h); todo.push_back(b); break;
        }
        if (!matched.count(b)) return false;
      }
    }
    return true;
  }
};

struct Report {
  bool symmetric = false, failed = false, permuted = false, reverted = false;
  int anchorPred = -1;                 // the predicted anchor molecule (asym)
  std::vector<int> anchorCandidates;   // the molecules random.choice chose among, in Protenix's order
  std::map<int, int> match;            // predicted asym -> truth asym (as applied)
  double permutedRmsd = NAN, unpermutedRmsd = NAN;
  int residuesWithSymmetry = 0, residuesPermuted = 0;
  std::string text;
};

// The permuted truth for a prediction over tokens `keep` (indices into the whole entry P, ascending) at positions xp
// (the crop's dense layout, [keep.size() * dense * 3]): xtOut/gmOut in that layout. `spatial`: the crop was spatial
// (Protenix's "spatial" in crop_method - SpatialCropping or SpatialInterfaceCropping), so the truth holds only the
// crop's molecules. `choice(n)` is random.choice's index in [0, n).
inline Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, const std::function<int(int)>& choice,
                           bool spatial, std::string* reportText = nullptr) {
  Report R;
  const BondGraph bonds(P);
  const int m = (int)keep.size(), D = P.dense;
  const int N = P.n > 0 ? P.n : 0;

  // ---- the crop's atoms (crop slot), each with its truth token's slot offset; tokens by centre
  auto gtAt = [&](int t, int s) { const size_t i = (size_t)t * D + s; return V3{P.xt[i * 3], P.xt[i * 3 + 1], P.xt[i * 3 + 2]}; };
  auto pdAt = [&](int k, int s) { const size_t i = (size_t)k * D + s; return V3{xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]}; };
  auto hasCentre = [&](int t) {
    return D > 0 && t >= 0 && (size_t)t < P.centre.size() && P.centre[t] >= 0 &&
           P.centre[t] / D == t && (size_t)P.centre[t] < P.gm.size() &&
           (size_t)P.centre[t] < P.xt.size() / 3;
  };
  auto centreSlot = [&](int t) { return hasCentre(t) ? P.centre[t] - t * D : -1; };
  auto gtResolved = [&](int t) { return hasCentre(t) && P.gm[P.centre[t]] > 0; };

  // truthOf copies by slot. Require the same token positions and atom names
  // (including padding), but let the resolved masks differ between copies.
  // Flat sort-and-hash equivalence class assignment in exact ascending (ent, asym) first-appearance order.
  std::vector<int> ent(N, 0);
  int numKinds = 0;
  if (N > 0) {
    struct TokOrd { int e, a, t; };
    std::vector<TokOrd> ord(N);
    for (int t = 0; t < N; ++t) ord[t] = {P.ent[t], P.asym[t], t};
    std::sort(ord.begin(), ord.end(), [](const TokOrd& x, const TokOrd& y) {
      if (x.e != y.e) return x.e < y.e;
      if (x.a != y.a) return x.a < y.a;
      return x.t < y.t;
    });

    std::vector<int> copyToks(N);
    std::vector<int> copyOff;
    copyOff.reserve(64);
    copyOff.push_back(0);
    for (int i = 0; i < N; ++i) {
      copyToks[i] = ord[i].t;
      if (i + 1 == N || ord[i + 1].e != ord[i].e || ord[i + 1].a != ord[i].a) {
        copyOff.push_back(i + 1);
      }
    }
    const int numCopies = (int)copyOff.size() - 1;
    const size_t namedTokens = D > 0 ? P.name.size() / D : 0;

    auto tokenEq = [&](int t, int u) -> bool {
      if (P.ent[t] != P.ent[u] || P.molTok[t] != P.molTok[u] || P.ri[t] != P.ri[u]) return false;
      if ((size_t)std::max(t, u) >= namedTokens) return t == u;
      for (int s = 0; s < D; ++s) {
        if (P.name[(size_t)t * D + s] != P.name[(size_t)u * D + s]) return false;
      }
      return true;
    };
    auto copyEq = [&](int c1, int c2) -> bool {
      const int b1 = copyOff[c1], e1 = copyOff[c1 + 1];
      const int b2 = copyOff[c2], e2 = copyOff[c2 + 1];
      if (e1 - b1 != e2 - b2) return false;
      const int len = e1 - b1;
      for (int j = 0; j < len; ++j) {
        if (!tokenEq(copyToks[b1 + j], copyToks[b2 + j])) return false;
      }
      return true;
    };
    auto hashCopy = [&](int c) -> uint64_t {
      const int b = copyOff[c], e = copyOff[c + 1];
      uint64_t h = 14695981039346656037ULL ^ (uint64_t)(e - b);
      auto mixU64 = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
      for (int j = b; j < e; ++j) {
        const int t = copyToks[j];
        mixU64((uint64_t)(uint32_t)P.ent[t]);
        mixU64((uint64_t)(uint32_t)P.molTok[t]);
        mixU64((uint64_t)(uint32_t)P.ri[t]);
        if ((size_t)t >= namedTokens) {
          mixU64(0x9e3779b97f4a7c15ULL ^ (uint64_t)(uint32_t)t);
        } else {
          const size_t base = (size_t)t * D;
          for (int s = 0; s < D; ++s) {
            const std::string& nm = P.name[base + s];
            mixU64(nm.size());
            for (unsigned char ch : nm) { h ^= ch; h *= 1099511628211ULL; }
          }
        }
      }
      return detail::mix64(h);
    };

    size_t cap = 16;
    while (cap < (size_t)numCopies * 2 + 8) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<uint64_t> slotHash(cap, 0);
    std::vector<int> slotRep(cap, -1);
    std::vector<int> slotKind(cap, 0);

    for (int c = 0; c < numCopies; ++c) {
      const uint64_t h = hashCopy(c);
      size_t s = (size_t)h & mask;
      int kind = 0;
      while (slotRep[s] >= 0) {
        if (slotHash[s] == h && copyEq(slotRep[s], c)) {
          kind = slotKind[s];
          break;
        }
        s = (s + 1) & mask;
      }
      if (kind == 0) {
        kind = ++numKinds;
        slotHash[s] = h;
        slotRep[s] = c;
        slotKind[s] = kind;
      }
      for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
    }
  }

  // ---- the label (get_gt_full_complex_features): the crop's entities at the positions any copy holds
  detail::FlatKeyTable cropAsymTab;
  detail::FlatKeyTable posOfTab;
  cropAsymTab.init((size_t)m);
  posOfTab.init((size_t)m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    cropAsymTab.putIfAbsent(detail::packPairKey(P.asym[t], 0), 1);
    posOfTab.putIfAbsent(detail::packPairKey(ent[t], P.molTok[t]), 1);
  }

  std::vector<char> inLabel(N, 0);
  int labelTokCount = 0;
  for (int t = 0; t < N; ++t) {
    if (posOfTab.get(detail::packPairKey(ent[t], P.molTok[t])) < 0) continue;
    if (spatial && cropAsymTab.get(detail::packPairKey(P.asym[t], 0)) < 0) continue;
    inLabel[t] = 1;
    ++labelTokCount;
  }

  detail::FlatKeyTable labelTokTab;
  labelTokTab.init((size_t)labelTokCount);

  detail::FlatKeyTable rawLabelAsymTab;
  rawLabelAsymTab.init((size_t)labelTokCount);
  struct LabelMolInfo { int asym, ent, resolvedCount; };
  std::vector<LabelMolInfo> labelMols;
  std::vector<int> labelCentreToks;
  labelCentreToks.reserve((size_t)labelTokCount);

  for (int t = 0; t < N; ++t) {
    if (!inLabel[t]) continue;
    labelTokTab.putOverwrite(detail::packPairKey(P.asym[t], P.molTok[t]), t);
    const uint64_t ak = detail::packPairKey(P.asym[t], 0);
    int idx = rawLabelAsymTab.get(ak);
    if (idx < 0) {
      idx = (int)labelMols.size();
      rawLabelAsymTab.putOverwrite(ak, idx);
      labelMols.push_back({P.asym[t], ent[t], 0});
    } else {
      labelMols[idx].ent = ent[t];  // match entOfAsym[P.asym[t]] = ent[t]
    }
    if (hasCentre(t)) {
      labelCentreToks.push_back(t);
      if (P.gm[P.centre[t]] > 0) ++labelMols[idx].resolvedCount;
    }
  }
  std::sort(labelMols.begin(), labelMols.end(), [](const LabelMolInfo& x, const LabelMolInfo& y) {
    return x.asym < y.asym;
  });
  const int numLabelMols = (int)labelMols.size();
  detail::FlatKeyTable labelAsymToIdx;
  labelAsymToIdx.init((size_t)numLabelMols);
  std::vector<std::vector<int>> labelEntAsyms((size_t)numKinds + 1);
  std::vector<char> labelEntHas4Resolved((size_t)numKinds + 1, 0);
  int numNonEmptyLabelEnts = 0;
  for (int gi = 0; gi < numLabelMols; ++gi) {
    labelAsymToIdx.putOverwrite(detail::packPairKey(labelMols[gi].asym, 0), gi);
    const int e = labelMols[gi].ent;
    if (labelEntAsyms[e].empty()) ++numNonEmptyLabelEnts;
    labelEntAsyms[e].push_back(labelMols[gi].asym);
    if (labelMols[gi].resolvedCount >= 4) labelEntHas4Resolved[e] = 1;
  }

  // ---- the predicted molecules: their centre tokens in order
  struct PredMolInfo {
    int asym = 0;
    int ent = 0;
    std::vector<int> repK;
    std::vector<int> molToks;
    std::vector<V3> centres;
    int ligCount = 0;
  };
  detail::FlatKeyTable rawPredAsymTab;
  rawPredAsymTab.init((size_t)m);
  std::vector<PredMolInfo> predMols;
  const size_t xpAtoms = xp.size() / 3;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const uint64_t ak = detail::packPairKey(P.asym[t], 0);
    int pi = rawPredAsymTab.get(ak);
    if (pi < 0) {
      pi = (int)predMols.size();
      rawPredAsymTab.putOverwrite(ak, pi);
      PredMolInfo pm;
      pm.asym = P.asym[t];
      pm.ent = ent[t];
      predMols.push_back(std::move(pm));
    } else {
      predMols[pi].ent = ent[t];  // match pdEntOf[P.asym[t]] = ent[t]
    }
    const int cs = centreSlot(t);
    if (cs >= 0 && (size_t)k * D + cs < xpAtoms) {
      predMols[pi].repK.push_back(k);
      predMols[pi].molToks.push_back(P.molTok[t]);
      predMols[pi].centres.push_back(pdAt(k, cs));
      predMols[pi].ligCount += (P.ligand[t] != 0);
    }
  }
  std::sort(predMols.begin(), predMols.end(), [](const PredMolInfo& x, const PredMolInfo& y) {
    return x.asym < y.asym;
  });
  const int numPredMols = (int)predMols.size();
  detail::FlatKeyTable predAsymToIdx;
  predAsymToIdx.init((size_t)numPredMols);
  std::vector<std::vector<int>> pdEntMolIdx((size_t)numKinds + 1);
  for (int pi = 0; pi < numPredMols; ++pi) {
    predAsymToIdx.putOverwrite(detail::packPairKey(predMols[pi].asym, 0), pi);
    pdEntMolIdx[predMols[pi].ent].push_back(pi);
  }

  std::map<int, int> identity;
  for (int pi = 0; pi < numPredMols; ++pi) identity.emplace_hint(identity.end(), predMols[pi].asym, predMols[pi].asym);
  std::map<int, int> best = identity;

  R.symmetric = numNonEmptyLabelEnts != numLabelMols;
  if (R.symmetric) {
    auto fillSel = [&](int g, int pi, std::vector<int>& gtOut) {
      const auto& mts = predMols[pi].molToks;
      gtOut.resize(mts.size());
      for (size_t i = 0; i < mts.size(); ++i) {
        const int u = labelTokTab.get(detail::packPairKey(g, mts[i]));
        if (u < 0) throw std::out_of_range("labelTok");
        gtOut[i] = u;
      }
    };
    try {
      // ---- the anchor (find_anchor_asym_chain_in_predictions)
      std::vector<std::pair<int, int>> validEA;  // (entity, predMolIdx)
      std::vector<int> candEntList;
      std::vector<char> inCandEnt((size_t)numKinds + 1, 0);
      for (int e = 1; e <= numKinds; ++e) {
        if (labelEntAsyms[e].empty() || !labelEntHas4Resolved[e]) continue;
        if (pdEntMolIdx[e].empty()) throw std::out_of_range("pdEntAsyms");
        for (int pi : pdEntMolIdx[e]) {
          if (predMols[pi].repK.size() >= 4) {
            validEA.push_back({e, pi});
            if (!inCandEnt[e]) {
              inCandEnt[e] = 1;
              candEntList.push_back(e);
            }
          }
        }
      }
      std::vector<int> polyList;
      for (int e : candEntList) {
        int cnt = 0, lig = 0;
        for (int pi : pdEntMolIdx[e]) {
          cnt += (int)predMols[pi].repK.size();
          lig += predMols[pi].ligCount;
        }
        if (lig <= cnt / 2.0 && cnt >= 12) polyList.push_back(e);
      }
      if (!polyList.empty()) {
        std::fill(inCandEnt.begin(), inCandEnt.end(), 0);
        for (int e : polyList) inCandEnt[e] = 1;
        candEntList = std::move(polyList);
      }
      if (candEntList.empty()) throw std::runtime_error("no anchor");

      size_t minCount = std::numeric_limits<size_t>::max();
      for (int e : candEntList) minCount = std::min(minCount, labelEntAsyms[e].size());

      std::vector<int> candPi;
      size_t maxLen = 0;
      for (auto [e, pi] : validEA) {
        if (inCandEnt[e] && labelEntAsyms[e].size() == minCount) {
          candPi.push_back(pi);
          maxLen = std::max(maxLen, predMols[pi].repK.size());
        }
      }
      std::vector<int> longestPi;
      R.anchorCandidates.clear();
      for (int pi : candPi) {
        if (predMols[pi].repK.size() == maxLen) {
          longestPi.push_back(pi);
          R.anchorCandidates.push_back(predMols[pi].asym);
        }
      }
      const int chosenIdx = choice((int)longestPi.size());
      const int paPi = longestPi[chosenIdx];
      const int pa = predMols[paPi].asym;
      R.anchorPred = pa;
      const int anchorEnt = predMols[paPi].ent;

      // Precompute todo order (longest first, ties broken by ascending asym order) once across anchor candidates.
      std::vector<int> todoPi;
      todoPi.reserve(numPredMols > 0 ? (size_t)numPredMols - 1 : 0);
      for (int pi = 0; pi < numPredMols; ++pi) if (pi != paPi) todoPi.push_back(pi);
      std::stable_sort(todoPi.begin(), todoPi.end(), [&](int x, int y) {
        return predMols[x].repK.size() > predMols[y].repK.size();
      });

      // ---- every label copy of the anchor's entity (compute_best_match_heuristic)
      double bestRmsd = std::numeric_limits<double>::infinity();
      bool have = false;
      std::vector<V3> aligned(N);
      std::vector<int> gtBuf;
      std::vector<V3> kabA, kabB;
      std::vector<double> kabW;
      std::vector<uint8_t> isFree((size_t)numLabelMols, 1);
      std::vector<int> cands;

      const std::map<int, int> emptyMatch;
      for (int ga : labelEntAsyms[anchorEnt]) {
        if (!bonds.compatible(pa, ga, emptyMatch)) continue;
        fillSel(ga, paPi, gtBuf);
        kabA.clear(); kabB.clear(); kabW.clear();
        for (size_t i = 0; i < gtBuf.size(); ++i) {
          if (gtResolved(gtBuf[i])) {
            kabA.push_back(gtAt(gtBuf[i], centreSlot(gtBuf[i])));
            kabB.push_back(predMols[paPi].centres[i]);
            kabW.push_back(1.0);
          }
        }
        if (kabA.empty()) continue;
        const Rigid T = kabsch(kabA, kabB, kabW);
        for (int t : labelCentreToks) aligned[t] = applyRigid(T, gtAt(t, centreSlot(t)));

        std::map<int, int> matched{{pa, ga}};
        std::fill(isFree.begin(), isFree.end(), (uint8_t)1);
        const int gaIdx = labelAsymToIdx.get(detail::packPairKey(ga, 0));
        if (gaIdx >= 0) isFree[gaIdx] = 0;

        for (int pi2 : todoPi) {
          const int a2 = predMols[pi2].asym;
          const int e2 = predMols[pi2].ent;
          if (labelEntAsyms[e2].empty()) throw std::out_of_range("labelEntAsyms");
          cands.clear();
          for (int g : labelEntAsyms[e2]) {
            const int gi = labelAsymToIdx.get(detail::packPairKey(g, 0));
            if (gi >= 0 && isFree[gi] && bonds.compatible(a2, g, matched)) cands.push_back(g);
          }
          if (cands.empty()) break;
          double bestErr = std::numeric_limits<double>::infinity();
          int bg = -1;
          const auto& pdC = predMols[pi2].centres;
          for (int g : cands) {
            fillSel(g, pi2, gtBuf);
            double gc[3] = {0, 0, 0}, pc[3] = {0, 0, 0};
            int c = 0;
            for (size_t i = 0; i < gtBuf.size(); ++i) {
              if (gtResolved(gtBuf[i])) {
                const V3& x = aligned[gtBuf[i]];
                const V3& y = pdC[i];
                for (int q = 0; q < 3; ++q) { gc[q] += x[q]; pc[q] += y[q]; }
                ++c;
              }
            }
            if (c == 0) continue;
            double s = 0;
            for (int q = 0; q < 3; ++q) { const double v = gc[q] / c - pc[q] / c; s += v * v; }
            const double delta = std::sqrt(s);
            if (delta < bestErr) { bestErr = delta; bg = g; }
          }
          if (bg < 0) bg = cands[0];
          matched[a2] = bg;
          const int bgi = labelAsymToIdx.get(detail::packPairKey(bg, 0));
          if (bgi >= 0) isFree[bgi] = 0;
        }

        if ((int)matched.size() != numPredMols || (!P.bonds.empty() && !bonds.preserves(matched))) continue;

        // Build fast array predMolIdx -> matched truth asym for O(1) coverage & scoring.
        std::vector<int> matchedTruth((size_t)numPredMols);
        for (int pi = 0; pi < numPredMols; ++pi) matchedTruth[pi] = matched.at(predMols[pi].asym);

        bool tokensCovered = true;
        for (int k = 0; k < m && tokensCovered; ++k) {
          const int t = keep[k];
          const int pi = predAsymToIdx.get(detail::packPairKey(P.asym[t], 0));
          const int g = matchedTruth[pi];
          if (g != P.asym[t] && labelTokTab.get(detail::packPairKey(g, P.molTok[t])) < 0) tokensCovered = false;
        }
        if (!tokensCovered) continue;

        // Accumulate total in ascending predicted asym order (matching `for (auto& [a2, g] : matched)`).
        double total = 0;
        for (int pi2 = 0; pi2 < numPredMols; ++pi2) {
          const int g = matchedTruth[pi2];
          fillSel(g, pi2, gtBuf);
          const auto& pdC = predMols[pi2].centres;
          double s = 0;
          int c = 0;
          for (size_t i = 0; i < gtBuf.size(); ++i) {
            if (gtResolved(gtBuf[i])) {
              s += d2(pdC[i], aligned[gtBuf[i]]);
              ++c;
            }
          }
          total += c ? std::sqrt(s / c) : 0.0;
        }
        total /= matched.size();
        if (total < bestRmsd) { bestRmsd = total; best = std::move(matched); have = true; }
      }
      if (!have) throw std::runtime_error("no candidate");
    } catch (const std::exception&) { R.failed = true; best = identity; }
  }

  // Fast table predAsym -> matched truth asym for O(1) atom truth lookup.
  detail::FlatKeyTable bestMapTab;
  bestMapTab.init((size_t)numPredMols);
  for (const auto& [a, g] : best) bestMapTab.putOverwrite(detail::packPairKey(a, 0), g);

  // ---- the crop's atoms in the matched copies
  struct Atom { int k, s; };
  std::vector<Atom> atoms;
  if (D > 0) atoms.reserve((size_t)m * (size_t)std::min(D, 16));
  for (int k = 0; k < m; ++k) {
    const size_t base = (size_t)keep[k] * D;
    for (int s = 0; s < D; ++s) if (!P.name[base + s].empty()) atoms.push_back({k, s});
  }
  const size_t A = atoms.size();
  auto truthOf = [&](bool isIdentity, std::vector<V3>& x, std::vector<double>& g) {
    x.resize(A); g.resize(A);
    for (size_t i = 0; i < A; ++i) {
      const int t = keep[atoms[i].k];
      int u = t;
      if (!isIdentity) {
        int ga = P.asym[t];
        if (!bestMapTab.find(detail::packPairKey(P.asym[t], 0), ga)) throw std::out_of_range("best");
        if (ga != P.asym[t]) {
          u = labelTokTab.get(detail::packPairKey(ga, P.molTok[t]));
          if (u < 0) throw std::out_of_range("labelTok");
        }
      }
      x[i] = gtAt(u, atoms[i].s);
      g[i] = P.gm[(size_t)u * D + atoms[i].s];
    }
  };

  std::vector<V3> pd(A);
  for (size_t i = 0; i < A; ++i) pd[i] = pdAt(atoms[i].k, atoms[i].s);
  std::vector<V3> xt;
  std::vector<double> gm;
  const bool bestIsIdentity = (best == identity);
  truthOf(bestIsIdentity, xt, gm);
  if (!bestIsIdentity) {
    std::vector<V3> xu;
    std::vector<double> gu;
    truthOf(true, xu, gu);
    R.permutedRmsd = alignedRmsd(pd, xt, gm, 1e-8);
    R.unpermutedRmsd = alignedRmsd(pd, xu, gu, 1e-8);
    if (!(R.unpermutedRmsd - R.permutedRmsd >= 1e-12)) {
      R.reverted = true;
      best = identity;
      for (const auto& [a, g] : best) bestMapTab.putOverwrite(detail::packPairKey(a, 0), g);
      xt = std::move(xu);
      gm = std::move(gu);
    } else {
      R.permuted = true;
    }
  }
  R.match = best;

  // ---- the atoms (AtomPermutation): residues by reference space, in the crop's order
  // The featuriser can move a residue to another chain. Truth atoms and perms.txt use its original chain.
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };
  auto matchedTok = [&](int t) {
    int g = P.asym[t];
    if (!bestMapTab.find(detail::packPairKey(P.asym[t], 0), g)) throw std::out_of_range("best");
    if (g == P.asym[t]) return t;
    const int u = labelTokTab.get(detail::packPairKey(g, P.molTok[t]));
    if (u < 0) throw std::out_of_range("labelTok");
    return u;
  };

  struct Sym { size_t lo, hi; std::vector<std::vector<int>> perms; };   // perms[0] the identity
  std::vector<Sym> syms;
  if (!P.perms.empty() && A > 0) {
    std::vector<std::pair<size_t, size_t>> res;
    res.reserve((size_t)m);
    for (size_t i = 0; i < A; ++i) {
      const int t = keep[atoms[i].k];
      if (i == 0 || component(t) != component(keep[atoms[i - 1].k])) res.push_back({i, i + 1});
      else res.back().second = i + 1;
    }

    struct NameSlot { std::string_view name; int slot; };
    struct BaseSeen { std::string_view name; size_t seenRow; };
    std::vector<NameSlot> idxVec;
    std::vector<BaseSeen> seenVec;
    std::vector<std::vector<int>> uniqPerms;
    std::vector<char> hit;

    for (auto [lo, hi] : res) {
      const int n = (int)(hi - lo);
      int resolved = 0;
      for (size_t i = lo; i < hi; ++i) resolved += gm[i] > 0;
      if (resolved < 3) continue;
      const int t0 = matchedTok(keep[atoms[lo].k]);
      auto pit = P.perms.find(component(t0));
      if (pit == P.perms.end() || pit->second.empty()) continue;

      idxVec.clear();
      idxVec.reserve((size_t)n);
      for (size_t i = lo; i < hi; ++i) {
        idxVec.push_back({P.name[(size_t)keep[atoms[i].k] * D + atoms[i].s], (int)(i - lo)});
      }
      std::stable_sort(idxVec.begin(), idxVec.end(), [](const NameSlot& x, const NameSlot& y) {
        return x.name < y.name;
      });
      // Keep last index on duplicate atom names (matching `idx[name] = i - lo`).
      size_t idxWrite = 0;
      for (size_t i = 0; i < idxVec.size(); ++i) {
        if (idxWrite > 0 && idxVec[idxWrite - 1].name == idxVec[i].name) idxVec[idxWrite - 1].slot = idxVec[i].slot;
        else idxVec[idxWrite++] = idxVec[i];
      }
      idxVec.resize(idxWrite);

      auto findIdx = [&](std::string_view nm) -> int {
        auto it = std::lower_bound(idxVec.begin(), idxVec.end(), nm, [](const NameSlot& x, std::string_view v) {
          return x.name < v;
        });
        return (it != idxVec.end() && it->name == nm) ? it->slot : -1;
      };

      const auto& base = pit->second[0];
      seenVec.clear();
      seenVec.reserve(base.size());
      for (const auto& name : base) seenVec.push_back({name, 0});
      std::sort(seenVec.begin(), seenVec.end(), [](const BaseSeen& x, const BaseSeen& y) {
        return x.name < y.name;
      });
      bool baseUnique = true;
      for (size_t i = 1; i < seenVec.size(); ++i) {
        if (seenVec[i].name == seenVec[i - 1].name) { baseUnique = false; break; }
      }

      uniqPerms.clear();
      if (baseUnique) {
        for (size_t row = 1; row < pit->second.size(); ++row) {
          const auto& nm = pit->second[row];
          if (nm.size() != base.size()) continue;
          std::vector<int> p((size_t)n);
          for (int i = 0; i < n; ++i) p[i] = i;
          bool ok = true;
          for (size_t q = 0; q < base.size() && ok; ++q) {
            std::string_view nmv = nm[q];
            auto tit = std::lower_bound(seenVec.begin(), seenVec.end(), nmv, [](const BaseSeen& x, std::string_view v) {
              return x.name < v;
            });
            if (tit == seenVec.end() || tit->name != nmv || tit->seenRow == row) { ok = false; break; }
            tit->seenRow = row;
            const int aSlot = findIdx(base[q]);
            if (aSlot < 0) continue;
            const int bSlot = findIdx(nmv);
            if (bSlot < 0) { ok = false; break; }
            const Atom& atom = atoms[lo + (size_t)aSlot];
            if (aSlot != bSlot && bonds.isPinned(matchedTok(keep[atom.k]) * D + atom.s)) { ok = false; break; }
            p[aSlot] = bSlot;
          }
          if (!ok) continue;
          hit.assign((size_t)n, 0);
          for (int v : p) hit[v] = 1;
          if (std::count(hit.begin(), hit.end(), 1) != n) continue;
          uniqPerms.push_back(std::move(p));
        }
        std::sort(uniqPerms.begin(), uniqPerms.end());
        uniqPerms.erase(std::unique(uniqPerms.begin(), uniqPerms.end()), uniqPerms.end());
      }

      Sym S{lo, hi, {}};
      std::vector<int> id((size_t)n);
      for (int i = 0; i < n; ++i) id[i] = i;
      S.perms.push_back(std::move(id));
      for (auto& p : uniqPerms) {
        bool valid = false;
        for (int i = 0; i < n; ++i) if (p[i] != i && gm[lo + (size_t)i] > 0) valid = true;
        if (valid) S.perms.push_back(std::move(p));
      }
      if (S.perms.size() > 1) syms.push_back(std::move(S));
    }
  }

  R.residuesWithSymmetry = (int)syms.size();
  double sw = 0;
  for (double v : gm) sw += v;
  std::vector<V3> xo = xt;
  std::vector<double> go = gm;
  if (!syms.empty() && sw >= 3) {
    const Rigid T = kabsch(pd, xt, gm);
    std::vector<V3> tpd;
    for (const Sym& S : syms) {
      const int n = (int)(S.hi - S.lo);
      tpd.resize((size_t)n);
      for (int i = 0; i < n; ++i) tpd[i] = applyRigid(T, pd[S.lo + (size_t)i]);
      size_t pick = 0;
      double bestR = std::numeric_limits<double>::infinity();
      for (size_t q = 0; q < S.perms.size(); ++q) {
        double s = 0, c = 0;
        const auto& pq = S.perms[q];
        for (int i = 0; i < n; ++i) {
          const size_t j = S.lo + (size_t)pq[i];
          if (!(gm[j] > 0)) continue;
          s += d2(tpd[i], xt[j]) * gm[j];
          c += gm[j];
        }
        const double r = std::sqrt(s / c + 1e-8);
        if (r < bestR) { bestR = r; pick = q; }
      }
      if (pick > 0) ++R.residuesPermuted;
      for (int i = 0; i < n; ++i) {
        const size_t j = S.lo + (size_t)S.perms[pick][i];
        xo[S.lo + (size_t)i] = xt[j];
        go[S.lo + (size_t)i] = gm[j];
      }
    }
  }

  xtOut.assign((size_t)m * D * 3, 0);
  gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    const size_t o = (size_t)atoms[i].k * D + atoms[i].s;
    for (int q = 0; q < 3; ++q) xtOut[o * 3 + q] = xo[i][q];
    gmOut[o] = go[i];
  }

  // ---- the report
  std::string& s = R.text;
  if (!R.symmetric) s = "chains: no symmetric copies";
  else if (R.failed) s = "chains: no anchor or candidate, the truth as cropped";
  else {
    s = "chains: anchor " + std::to_string(R.anchorPred) + " of " + std::to_string(R.anchorCandidates.size());
    for (auto& [a, g] : R.match) if (a != g) s += " " + std::to_string(a) + "->" + std::to_string(g);
    if (R.reverted) s += " (reverted: aligned RMSD " + std::to_string(R.permutedRmsd) + " not below " + std::to_string(R.unpermutedRmsd) + ")";
    else if (!R.permuted) s += " (the identity)";
  }
  s += "; atoms: " + std::to_string(R.residuesPermuted) + " of " + std::to_string(R.residuesWithSymmetry) + " symmetric components renamed";
  if (reportText) *reportText = s;
  return R;
}

// the trainer's form: random.choice from the step's generator
inline Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, std::mt19937_64& gen, bool spatial,
                           std::string* reportText = nullptr) {
  return permuteTruth(P, keep, xp, xtOut, gmOut, [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(gen); },
                      spatial, reportText);
}

}  // namespace pxperm
