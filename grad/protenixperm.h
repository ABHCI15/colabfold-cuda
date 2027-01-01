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
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <memory>
#include <vector>
#if !(defined(LF_GRAD_PX_PERM_HOST) && LF_GRAD_PX_PERM_HOST && !defined(LF_GRAD_PX_PERM_HOST_IMPL))
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define PXPERM_X86_RUNTIME_SIMD 1
#endif
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#endif
#include "of3perm.h"

#if defined(__GNUC__) && !defined(__clang__)
#define PXPERM_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define PXPERM_NO_CONTRACT
#endif

namespace pxperm {

using V3 = std::array<double, 3>;

// R, t minimising sum w |R a_i + t - b_i|^2, a proper rotation (align_pred_to_true without reflection: a, the pose
// moved; b, the target) - Horn's quaternion, no epsilon in the centroids
struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };

inline V3 applyRigid(const Rigid& r, const V3& p) {
  V3 o;
  for (int q = 0; q < 3; ++q) {
    double v = r.t[q];
    v += r.R[q][0] * p[0];
    v += r.R[q][1] * p[1];
    v += r.R[q][2] * p[2];
    o[q] = v;
  }
  return o;
}
inline double d2(const V3& a, const V3& b) {
  const double d0 = a[0] - b[0], d1 = a[1] - b[1], d2v = a[2] - b[2];
  double s = 0;
  s += d0 * d0;
  s += d1 * d1;
  s += d2v * d2v;
  return s;
}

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

// Chain matching copies slot s at position molTok. Both ends must agree at those exact slots, including the
// residue and atom names, even for masked atoms or positions outside the crop. Chain ids themselves can change.
struct BondGraph {
  using Site = std::tuple<int, int, int, int, std::string>;  // entity, position, residue, slot, name
  using Links = std::set<std::pair<Site, Site>>;            // all directed links to one partner
  std::vector<int> pinnedVec;
  detail::FlatKeyTable asymToNode;
  std::vector<int> sigId;
  std::vector<int> selfLink;
  std::vector<std::vector<std::pair<int, int>>> nbrs;       // per bonded node: sorted (partnerNode, linkId)
  int numNodes = 0;

  explicit BondGraph(const of3::PermInput& P) {
    if (P.bonds.empty()) return;
    auto site = [&](int i) {
      const int t = i / P.dense;
      return Site{P.ent[t], P.molTok[t], P.ri[t], i % P.dense, P.name[i]};
    };
    std::map<int, std::map<int, Links>> adj;
    pinnedVec.reserve(P.bonds.size() * 2);
    for (auto [i, j] : P.bonds) {
      if (P.n <= 0 || P.dense <= 0 || i < 0 || j < 0 || (size_t)i >= P.name.size() || (size_t)j >= P.name.size() ||
          P.name[i].empty() || P.name[j].empty()) throw std::invalid_argument("invalid covalent bond endpoint");
      const int ti = i / P.dense, tj = j / P.dense;
      if (ti >= P.n || tj >= P.n ||
          (size_t)ti >= P.asym.size() || (size_t)tj >= P.asym.size() ||
          (size_t)ti >= P.ent.size() || (size_t)tj >= P.ent.size() ||
          (size_t)ti >= P.molTok.size() || (size_t)tj >= P.molTok.size() ||
          (size_t)ti >= P.ri.size() || (size_t)tj >= P.ri.size()) {
        throw std::invalid_argument("invalid covalent bond token index");
      }
      pinnedVec.push_back(i);
      pinnedVec.push_back(j);
      const int a = P.asym[ti], b = P.asym[tj];
      adj[a][b].insert({site(i), site(j)});
      adj[b][a].insert({site(j), site(i)});
    }
    std::sort(pinnedVec.begin(), pinnedVec.end());
    pinnedVec.erase(std::unique(pinnedVec.begin(), pinnedVec.end()), pinnedVec.end());

    numNodes = (int)adj.size();
    asymToNode.init((size_t)numNodes);
    int idx = 0;
    for (const auto& [a, _] : adj) asymToNode.putOverwrite(detail::packPairKey(a, 0), idx++);

    std::map<Links, int> linkIntern;
    std::map<std::vector<int>, int> sigIntern;
    sigId.resize((size_t)numNodes, 0);
    selfLink.resize((size_t)numNodes, 0);
    nbrs.resize((size_t)numNodes);

    std::vector<int> sigTmp;
    int u = 0;
    for (const auto& [a, neighbours] : adj) {
      nbrs[u].reserve(neighbours.size());
      sigTmp.clear();
      sigTmp.reserve(neighbours.size());
      for (const auto& [b, links] : neighbours) {
        auto [it, inserted] = linkIntern.emplace(links, (int)linkIntern.size() + 1);
        const int lid = it->second;
        const int v = asymToNode.get(detail::packPairKey(b, 0));
        nbrs[u].push_back({v, lid});
        if (v == u) selfLink[u] = lid;
        sigTmp.push_back(lid);
      }
      std::sort(sigTmp.begin(), sigTmp.end());
      auto [sit, sinserted] = sigIntern.emplace(sigTmp, (int)sigIntern.size() + 1);
      sigId[u] = sit->second;
      ++u;
    }
  }

  bool empty() const { return numNodes == 0; }

  int nodeOf(int asym) const {
    return numNodes == 0 ? -1 : asymToNode.get(detail::packPairKey(asym, 0));
  }

  int linkBetween(int u, int v) const {
    const auto& nb = nbrs[u];
    const size_t sz = nb.size();
    if (sz <= 8) {
      for (size_t i = 0; i < sz; ++i) {
        if (nb[i].first == v) return nb[i].second;
      }
      return 0;
    }
    auto it = std::lower_bound(nb.begin(), nb.end(), v,
                               [](const std::pair<int, int>& e, int target) { return e.first < target; });
    return (it != nb.end() && it->first == v) ? it->second : 0;
  }

  bool isPinned(int slot) const {
    return !pinnedVec.empty() && std::binary_search(pinnedVec.begin(), pinnedVec.end(), slot);
  }

  // O(deg) compatibility check using pre-resolved bonded node indices.
  bool compatibleNodes(int na, int ng, const int* mTo, const int* mFrom) const {
    if (numNodes == 0) return true;
    if (na < 0) return ng < 0;
    if (ng < 0 || sigId[na] != sigId[ng] || selfLink[na] != selfLink[ng]) return false;
    if (!mTo) return true;
    for (const auto& [nb, lid] : nbrs[na]) {
      const int h = mTo[nb];
      if (h == -1) continue;
      if (h < 0 || linkBetween(ng, h) != lid) return false;
    }
    for (const auto& [nh, lid] : nbrs[ng]) {
      const int b = mFrom[nh];
      if (b == -1) continue;
      if (b < 0 || linkBetween(na, b) != lid) return false;
    }
    return true;
  }

  bool compatibleFast(int a, int g, const int* mTo, const int* mFrom) const {
    if (numNodes == 0) return true;
    return compatibleNodes(nodeOf(a), nodeOf(g), mTo, mFrom);
  }

  // Cap DFS backtracking work in preservesFast() so adversarial or highly symmetric bond graphs
  // always terminate quickly; exceeding the budget conservatively rejects the non-identity candidate.
  static constexpr int kDefaultMaxDfsNodes = 4096;
  static constexpr int64_t kMaxEdgeWorkPerDfsNode = 256;

  // Complete only the touched components, including chains missing from the crop.
  bool preservesFast(const std::vector<int>& predAsyms, const std::vector<int>& matchedTruth,
                     std::vector<int>& mTo, std::vector<int>& mFrom, std::vector<int>& todo,
                     int maxDfsNodes = kDefaultMaxDfsNodes) const {
    if (numNodes == 0) return true;
    if (predAsyms.size() != matchedTruth.size()) return false;
    mTo.assign((size_t)numNodes, -1);
    mFrom.assign((size_t)numNodes, -1);
    todo.clear();
    const size_t np = predAsyms.size();
    bool allIdentity = true;
    for (size_t i = 0; i < np; ++i) {
      const int na = nodeOf(predAsyms[i]);
      const int ng = nodeOf(matchedTruth[i]);
      if (na >= 0) {
        if (ng < 0) return false;
        if (mTo[na] != -1 || mFrom[ng] != -1) return false;
        if (na != ng) allIdentity = false;
        mTo[na] = ng;
        mFrom[ng] = na;
        todo.push_back(na);
      } else if (ng >= 0) {
        return false;
      }
    }
    // Every touched bonded chain maps to itself, so the global identity extends mTo trivially.
    if (allIdentity) return true;
    for (int na : todo) {
      const int ng = mTo[na];
      if (sigId[na] != sigId[ng] || selfLink[na] != selfLink[ng]) return false;
      for (const auto& [nb, lid] : nbrs[na]) {
        const int h = mTo[nb];
        if (h != -1 && (h < 0 || linkBetween(ng, h) != lid)) return false;
      }
      for (const auto& [nh, lid] : nbrs[ng]) {
        const int b = mFrom[nh];
        if (b != -1 && (b < 0 || linkBetween(na, b) != lid)) return false;
      }
    }
    if (maxDfsNodes <= 0) return false;
    int dfsNodes = 0;
    int64_t edgeWork = 0;
    const int64_t maxEdgeWork = (int64_t)maxDfsNodes * kMaxEdgeWorkPerDfsNode;
    bool exhausted = false;
    auto dfs = [&](auto& self, size_t pos) -> bool {
      if (dfsNodes >= maxDfsNodes) {
        exhausted = true;
        return false;
      }
      ++dfsNodes;
      const size_t baseTodo = todo.size();
      auto rollback = [&]() {
        while (todo.size() > baseTodo) {
          const int u = todo.back();
          todo.pop_back();
          const int v = mTo[u];
          mTo[u] = -1;
          mFrom[v] = -1;
        }
      };
      while (pos < todo.size()) {
        const int na = todo[pos], ng = mTo[na];
        edgeWork += (int64_t)nbrs[na].size() + 1;
        if (edgeWork > maxEdgeWork) {
          exhausted = true;
          rollback();
          return false;
        }
        int bestNb = -1, bestLid = 0, bestFirstCand = -1;
        int bestCount = std::numeric_limits<int>::max();
        for (const auto& [nb, lid] : nbrs[na]) {
          if (mTo[nb] != -1) continue;
          edgeWork += (int64_t)nbrs[nb].size() + (int64_t)nbrs[ng].size() + 1;
          if (edgeWork > maxEdgeWork) {
            exhausted = true;
            rollback();
            return false;
          }
          bool hasUnmappedNbr = false;
          for (const auto& [nb2, _] : nbrs[nb]) {
            if (nb2 != nb && mTo[nb2] == -1) { hasUnmappedNbr = true; break; }
          }
          int firstCand = -1, candCount = 0;
          for (const auto& [nh, otherLid] : nbrs[ng]) {
            if (mFrom[nh] != -1 || lid != otherLid) continue;
            edgeWork += (int64_t)nbrs[nb].size() + (int64_t)nbrs[nh].size() + 1;
            if (edgeWork > maxEdgeWork) {
              exhausted = true;
              rollback();
              return false;
            }
            if (!compatibleNodes(nb, nh, mTo.data(), mFrom.data())) continue;
            if (candCount == 0) firstCand = nh;
            ++candCount;
            // All non-self neighbors of nb (and hence of every compatible nh) are already mapped,
            // so any compatible candidates are strict graph automorphisms (interchangeable twins).
            if (!hasUnmappedNbr) break;
            if (candCount >= bestCount) break;
          }
          if (candCount == 0) {
            rollback();
            return false;
          }
          if (candCount < bestCount) {
            bestNb = nb;
            bestLid = lid;
            bestFirstCand = firstCand;
            bestCount = candCount;
            if (bestCount == 1) break;
          }
        }
        if (bestNb < 0) {
          ++pos;
          continue;
        }
        if (bestCount == 1) {
          mTo[bestNb] = bestFirstCand;
          mFrom[bestFirstCand] = bestNb;
          todo.push_back(bestNb);
          continue;
        }
        edgeWork += (int64_t)nbrs[ng].size() + 1;
        if (edgeWork > maxEdgeWork) {
          exhausted = true;
          rollback();
          return false;
        }
        for (const auto& [nh, otherLid] : nbrs[ng]) {
          if (mFrom[nh] != -1 || bestLid != otherLid) continue;
          edgeWork += (int64_t)nbrs[bestNb].size() + (int64_t)nbrs[nh].size() + 1;
          if (edgeWork > maxEdgeWork) {
            exhausted = true;
            rollback();
            return false;
          }
          if (!compatibleNodes(bestNb, nh, mTo.data(), mFrom.data())) continue;
          mTo[bestNb] = nh;
          mFrom[nh] = bestNb;
          todo.push_back(bestNb);
          if (self(self, pos)) return true;
          todo.pop_back();
          mTo[bestNb] = -1;
          mFrom[nh] = -1;
          if (exhausted) {
            rollback();
            return false;
          }
        }
        rollback();
        return false;
      }
      return true;
    };
    return dfs(dfs, 0);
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

// With a host object, only that translation unit sees the ISA-specific
// implementation. Keep the header-only path for standalone callers.
#define PXPERM_HAS_DISPATCH_API 1
#if defined(LF_GRAD_PX_PERM_HOST) && LF_GRAD_PX_PERM_HOST && !defined(LF_GRAD_PX_PERM_HOST_IMPL)
void setSimdTierCap(int cap) noexcept;
int simdTierCap() noexcept;
const char* activeDispatchTier() noexcept;
Rigid kabschPtr(const V3* __restrict__ ap, const V3* __restrict__ bp, const double* __restrict__ wp, size_t n);
Rigid kabsch(const std::vector<V3>& a, const std::vector<V3>& b, const std::vector<double>& w);
double alignedRmsdPtr(const V3* __restrict__ ap, const V3* __restrict__ bp, const double* __restrict__ mp,
                      size_t n, double eps, Rigid& outRigid);
double alignedRmsd(const std::vector<V3>& pd, const std::vector<V3>& gt, const std::vector<double>& mask,
                   double eps);
Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                    std::vector<double>& xtOut, std::vector<double>& gmOut, const std::function<int(int)>& choice,
                    bool spatial, std::string* reportText = nullptr);
Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                    std::vector<double>& xtOut, std::vector<double>& gmOut, std::mt19937_64& gen, bool spatial,
                    std::string* reportText = nullptr);
#else
#ifdef LF_GRAD_PX_PERM_HOST_IMPL
#define PXPERM_API
#else
#define PXPERM_API inline
#endif

namespace detail {

// Runtime tier cap:
//   < 0 : uncapped (auto hardware dispatch)
//     0 : scalar
//     1 : AVX2 (with FMA if CPU supports FMA)
//     2 : AVX-512F (up to AVX-512F if CPU supports AVX-512F)
//     3 : AVX2 without FMA
// Hardware CPUID checks always remain enforced (caps can only lower the tier).
inline std::atomic<int>& simdTierCapRef() noexcept {
  static std::atomic<int> cap{-1};
  return cap;
}
#if defined(PXPERM_X86_RUNTIME_SIMD)
inline int effectiveTierCap() noexcept {
  int cap = simdTierCapRef().load(std::memory_order_relaxed);
#if defined(PXPERM_FORCE_SIMD_LEVEL)
  const int compileCap = (PXPERM_FORCE_SIMD_LEVEL);
  if (cap < 0) {
    cap = compileCap;
  } else if (compileCap == 0) {
    cap = 0;
  } else if (compileCap == 1 && cap == 2) {
    cap = 1;
  }
#endif
  return cap;
}
inline bool hwAvx512F() noexcept {
  static const bool ok = __builtin_cpu_supports("avx512f") != 0;
  return ok;
}
inline bool hwAvx2() noexcept {
  static const bool ok = __builtin_cpu_supports("avx2") != 0;
  return ok;
}
inline bool hwFma() noexcept {
  static const bool ok = __builtin_cpu_supports("fma") != 0;
  return ok;
}
inline bool hasAvx512F() noexcept {
  const int cap = effectiveTierCap();
  return hwAvx512F() && (cap < 0 || cap == 2);
}
inline bool hasAvx2() noexcept {
  const int cap = effectiveTierCap();
  return hwAvx2() && (cap != 0);
}
inline bool hasFma() noexcept {
  const int cap = effectiveTierCap();
  return hwFma() && (cap != 0) && (cap != 3);
}
inline int simdLevel() noexcept {
  if (hasAvx512F()) return 2;
  if (hasAvx2()) return 1;
  return 0;
}

// Detect whether the enclosing translation unit contracts `a * b + c` into FMA.
// Exact result of (1 + 2^-27)^2 - (1 + 2^-26) is 2^-54:
//   contracted FMA returns exactly 2^-54 in ALL 4 IEEE rounding modes;
//   non-contracted mul+add returns 0.0 (RN/RD/RZ) or 2^-52 (RU), never 2^-54.
__attribute__((noinline))
inline double evalFpContractProbe(double a, double b, double c) {
  return a * b + c;
}
inline bool tuUsesFpContract() {
  static const bool contracted = []() {
    volatile double va = 1.0 + 0x1p-27;
    volatile double vb = 1.0 + 0x1p-27;
    volatile double vc = -(1.0 + 0x1p-26);
    const double a = va, b = vb, c = vc;
    return evalFpContractProbe(a, b, c) == 0x1p-54;
  }();
  return contracted;
}
#endif

// Exact IEEE-754 hardware sqrt (bit-identical to std::sqrt in all 4 IEEE rounding modes for x >= 0 / +Inf / NaN).
inline double fastSqrt(double x) {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__))
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
  return vgetq_lane_f64(vsqrtq_f64(vdupq_n_f64(x)), 0);
#else
  return std::sqrt(x);
#endif
}


inline uint64_t hashStr64(std::string_view sv) {
  const size_t len = sv.size();
  const char* p = sv.data();
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len;
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 0xff51afd7ed558ccdULL;
  }
  if (i < len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, len - i);
    h = (h ^ tail) * 0xff51afd7ed558ccdULL;
  }
  return h ^ (h >> 33);
}

inline bool strEqFast(const std::string& a, const std::string& b) {
  const size_t n = a.size();
  if (n != b.size()) return false;
  const char* pa = a.data();
  const char* pb = b.data();
  if (n <= 4) {
    const size_t last = n ? (n - 1) : 0;
    const size_t hi = n >> 1;
    const size_t lo = last >> 1;
    return (((unsigned char)pa[0] ^ (unsigned char)pb[0]) |
            ((unsigned char)pa[last] ^ (unsigned char)pb[last]) |
            ((unsigned char)pa[hi] ^ (unsigned char)pb[hi]) |
            ((unsigned char)pa[lo] ^ (unsigned char)pb[lo])) == 0;
  }
  return std::memcmp(pa, pb, n) == 0;
}

// Length-tagged pack for atom names up to 7 bytes: a single uint64_t equality checks both length and bytes.
inline uint64_t packSmallName7(std::string_view sv) {
  const size_t n = sv.size();
  const char* p = sv.data();
  uint64_t v = (uint64_t)n << 56;
  switch (n) {
    case 0: return v;
    case 1: return v | (uint64_t)(uint8_t)p[0];
    case 2: { uint16_t x; std::memcpy(&x, p, 2); return v | (uint64_t)x; }
    case 3: { uint16_t x; std::memcpy(&x, p, 2); return v | (uint64_t)x | ((uint64_t)(uint8_t)p[2] << 16); }
    case 4: { uint32_t x; std::memcpy(&x, p, 4); return v | (uint64_t)x; }
    default: {
      uint64_t body = 0;
      std::memcpy(&body, p, n);
      return v | body;
    }
  }
}

// Only re-read the points if the covariance is outside the useful range
// for the squared Jacobi convergence test. No max-reduction in the hot loop.
struct ScaledMoments {
  V3 a{}, b{};
  double cov[3][3]{};
};
inline bool scaleMoments(const V3* a, const V3* b, const double* w, size_t n, ScaledMoments& out) {
  double ma = 0, mb = 0, mw = 0;
  for (size_t i = 0; i < n; ++i) if (w[i] > 0) {
    mw = std::max(mw, w[i]);
    for (int j = 0; j < 3; ++j) {
      if (!std::isfinite(a[i][j]) || !std::isfinite(b[i][j])) return false;
      ma = std::max(ma, std::fabs(a[i][j]));
      mb = std::max(mb, std::fabs(b[i][j]));
    }
  }
  if (!(mw > 0) || !std::isfinite(mw)) return false;
  // Positive power-of-two factors cancel in the rotation. Scale before
  // forming weighted means, which can overflow even for finite points.
  const int ea = ma ? -std::ilogb(ma) : 0, eb = mb ? -std::ilogb(mb) : 0, ew = -std::ilogb(mw);
  double sw = 0;
  for (size_t i = 0; i < n; ++i) if (w[i] > 0) {
    const double wi = std::ldexp(w[i], ew);
    sw += wi;
    for (int j = 0; j < 3; ++j) {
      out.a[j] += wi * std::ldexp(a[i][j], ea);
      out.b[j] += wi * std::ldexp(b[i][j], eb);
    }
  }
  for (int j = 0; j < 3; ++j) { out.a[j] /= sw; out.b[j] /= sw; }
  for (size_t i = 0; i < n; ++i) if (w[i] > 0) {
    const double wi = std::ldexp(w[i], ew);
    V3 wa, db;
    for (int j = 0; j < 3; ++j) {
      wa[j] = wi * (std::ldexp(a[i][j], ea) - out.a[j]);
      db[j] = std::ldexp(b[i][j], eb) - out.b[j];
    }
    for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) out.cov[j][k] += wa[j] * db[k];
  }
  for (int j = 0; j < 3; ++j) {
    out.a[j] = std::ldexp(out.a[j], -ea);
    out.b[j] = std::ldexp(out.b[j], -eb);
  }
  return true;
}

inline bool scaleMomentsSoa(const double* ax, const double* ay, const double* az,
                            const double* bx, const double* by, const double* bz,
                            const double* w, size_t n, ScaledMoments& out) {
  double ma = 0, mb = 0, mw = 0;
  for (size_t i = 0; i < n; ++i) if (w[i] > 0) {
    mw = std::max(mw, w[i]);
    const double a0 = ax[i], a1 = ay[i], a2 = az[i];
    const double b0 = bx[i], b1 = by[i], b2 = bz[i];
    if (!std::isfinite(a0) || !std::isfinite(a1) || !std::isfinite(a2) ||
        !std::isfinite(b0) || !std::isfinite(b1) || !std::isfinite(b2)) return false;
    ma = std::max(ma, std::max(std::fabs(a0), std::max(std::fabs(a1), std::fabs(a2))));
    mb = std::max(mb, std::max(std::fabs(b0), std::max(std::fabs(b1), std::fabs(b2))));
  }
  if (!(mw > 0) || !std::isfinite(mw)) return false;
  const int ea = ma ? -std::ilogb(ma) : 0, eb = mb ? -std::ilogb(mb) : 0, ew = -std::ilogb(mw);
  double sw = 0;
  for (size_t i = 0; i < n; ++i) if (w[i] > 0) {
    const double wi = std::ldexp(w[i], ew);
    sw += wi;
    out.a[0] += wi * std::ldexp(ax[i], ea);
    out.a[1] += wi * std::ldexp(ay[i], ea);
    out.a[2] += wi * std::ldexp(az[i], ea);
    out.b[0] += wi * std::ldexp(bx[i], eb);
    out.b[1] += wi * std::ldexp(by[i], eb);
    out.b[2] += wi * std::ldexp(bz[i], eb);
  }
  for (int j = 0; j < 3; ++j) { out.a[j] /= sw; out.b[j] /= sw; }
  for (size_t i = 0; i < n; ++i) if (w[i] > 0) {
    const double wi = std::ldexp(w[i], ew);
    const double wa[3] = {wi * (std::ldexp(ax[i], ea) - out.a[0]),
                          wi * (std::ldexp(ay[i], ea) - out.a[1]),
                          wi * (std::ldexp(az[i], ea) - out.a[2])};
    const double db[3] = {std::ldexp(bx[i], eb) - out.b[0],
                          std::ldexp(by[i], eb) - out.b[1],
                          std::ldexp(bz[i], eb) - out.b[2]};
    for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) out.cov[j][k] += wa[j] * db[k];
  }
  for (int j = 0; j < 3; ++j) {
    out.a[j] = std::ldexp(out.a[j], -ea);
    out.b[j] = std::ldexp(out.b[j], -eb);
  }
  return true;
}

#if defined(PXPERM_X86_RUNTIME_SIMD)
// 0-ULP non-FMA AVX2 4x4 Jacobi eigensolver (exact match to non-contracted scalar).
__attribute__((target("avx2"))) PXPERM_NO_CONTRACT
inline void jacobi4x4Avx2NoFma(double A[4][4], double VT[4][4]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0;
    for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-300) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const double hyp = std::fabs(th) > 1e150 ? std::hypot(th, 1.0) : fastSqrt(th * th + 1);
      const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + hyp);
      const double c = 1 / fastSqrt(tt * tt + 1), s = tt * c;
      for (int k = 0; k < 4; ++k) {
        const double x = A[k][p], y = A[k][q];
        A[k][p] = c * x - s * y;
        A[k][q] = s * x + c * y;
      }
      const __m256d vc = _mm256_set1_pd(c), vs = _mm256_set1_pd(s);
      {
        const __m256d vx = _mm256_loadu_pd(A[p]), vy = _mm256_loadu_pd(A[q]);
        _mm256_storeu_pd(A[p], _mm256_sub_pd(_mm256_mul_pd(vc, vx), _mm256_mul_pd(vs, vy)));
        _mm256_storeu_pd(A[q], _mm256_add_pd(_mm256_mul_pd(vs, vx), _mm256_mul_pd(vc, vy)));
      }
      {
        const __m256d vx = _mm256_loadu_pd(VT[p]), vy = _mm256_loadu_pd(VT[q]);
        _mm256_storeu_pd(VT[p], _mm256_sub_pd(_mm256_mul_pd(vc, vx), _mm256_mul_pd(vs, vy)));
        _mm256_storeu_pd(VT[q], _mm256_add_pd(_mm256_mul_pd(vs, vx), _mm256_mul_pd(vc, vy)));
      }
    }
  }
}

// ---- 0-ULP SoA Pass 1 (centroids + sw/swPos) ----
__attribute__((target("avx512f"))) PXPERM_NO_CONTRACT
inline void centroidsSoaAvx512NoFma(const double* __restrict__ ax, const double* __restrict__ ay,
                                    const double* __restrict__ az, const double* __restrict__ bx,
                                    const double* __restrict__ by, const double* __restrict__ bz,
                                    const double* __restrict__ mp, size_t n,
                                    double& sw, double& swPos, double& ca0, double& ca1, double& ca2,
                                    double& cb0, double& cb1, double& cb2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vZero = _mm512_setzero_pd();
  __m256d vca = _mm256_setzero_pd();  // {ca0, ca1, ca2, swPos}
  __m256d vcb = _mm256_setzero_pd();  // {cb0, cb1, cb2, sw}
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512d vm = _mm512_loadu_pd(mp + i);
    const __mmask8 pos = _mm512_cmp_pd_mask(vm, vZero, _CMP_GT_OQ);
    if (pos == 0xFF) {
      const __m512d pax = _mm512_mul_pd(vm, _mm512_loadu_pd(ax + i));
      const __m512d pay = _mm512_mul_pd(vm, _mm512_loadu_pd(ay + i));
      const __m512d paz = _mm512_mul_pd(vm, _mm512_loadu_pd(az + i));
      const __m512d pbx = _mm512_mul_pd(vm, _mm512_loadu_pd(bx + i));
      const __m512d pby = _mm512_mul_pd(vm, _mm512_loadu_pd(by + i));
      const __m512d pbz = _mm512_mul_pd(vm, _mm512_loadu_pd(bz + i));
      const __m256d mLo = _mm512_castpd512_pd256(vm);
      const __m256d mHi = _mm512_extractf64x4_pd(vm, 1);
      const __m256d aRows[2][4] = {
          {_mm512_castpd512_pd256(pax), _mm512_castpd512_pd256(pay), _mm512_castpd512_pd256(paz), mLo},
          {_mm512_extractf64x4_pd(pax, 1), _mm512_extractf64x4_pd(pay, 1), _mm512_extractf64x4_pd(paz, 1), mHi}
      };
      const __m256d bRows[2][4] = {
          {_mm512_castpd512_pd256(pbx), _mm512_castpd512_pd256(pby), _mm512_castpd512_pd256(pbz), mLo},
          {_mm512_extractf64x4_pd(pbx, 1), _mm512_extractf64x4_pd(pby, 1), _mm512_extractf64x4_pd(pbz, 1), mHi}
      };
      for (int h = 0; h < 2; ++h) {
        const __m256d t0 = _mm256_unpacklo_pd(aRows[h][0], aRows[h][1]);
        const __m256d t1 = _mm256_unpackhi_pd(aRows[h][0], aRows[h][1]);
        const __m256d t2 = _mm256_unpacklo_pd(aRows[h][2], aRows[h][3]);
        const __m256d t3 = _mm256_unpackhi_pd(aRows[h][2], aRows[h][3]);
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t0, t2, 0x20));
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t1, t3, 0x20));
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t0, t2, 0x31));
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t1, t3, 0x31));
      }
      for (int h = 0; h < 2; ++h) {
        const __m256d t0 = _mm256_unpacklo_pd(bRows[h][0], bRows[h][1]);
        const __m256d t1 = _mm256_unpackhi_pd(bRows[h][0], bRows[h][1]);
        const __m256d t2 = _mm256_unpacklo_pd(bRows[h][2], bRows[h][3]);
        const __m256d t3 = _mm256_unpackhi_pd(bRows[h][2], bRows[h][3]);
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t0, t2, 0x20));
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t1, t3, 0x20));
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t0, t2, 0x31));
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t1, t3, 0x31));
      }
    } else {
      alignas(32) double aArr[4], bArr[4];
      _mm256_store_pd(aArr, vca);
      _mm256_store_pd(bArr, vcb);
      for (size_t k = 0; k < 8; ++k) {
        const double mi = mp[i + k];
        bArr[3] += mi;
        if (!(mi > 0)) continue;
        aArr[3] += mi;
        aArr[0] += mi * ax[i + k]; aArr[1] += mi * ay[i + k]; aArr[2] += mi * az[i + k];
        bArr[0] += mi * bx[i + k]; bArr[1] += mi * by[i + k]; bArr[2] += mi * bz[i + k];
      }
      vca = _mm256_load_pd(aArr);
      vcb = _mm256_load_pd(bArr);
    }
  }
  alignas(32) double aArr[4], bArr[4];
  _mm256_store_pd(aArr, vca);
  _mm256_store_pd(bArr, vcb);
  ca0 = aArr[0]; ca1 = aArr[1]; ca2 = aArr[2]; swPos = aArr[3];
  cb0 = bArr[0]; cb1 = bArr[1]; cb2 = bArr[2]; sw = bArr[3];
  for (; i < n; ++i) {
    const double mi = mp[i];
    sw += mi;
    if (!(mi > 0)) continue;
    swPos += mi;
    ca0 += mi * ax[i]; ca1 += mi * ay[i]; ca2 += mi * az[i];
    cb0 += mi * bx[i]; cb1 += mi * by[i]; cb2 += mi * bz[i];
  }
}

__attribute__((target("avx512f,fma")))
inline void centroidsSoaAvx512Fma(const double* __restrict__ ax, const double* __restrict__ ay,
                                  const double* __restrict__ az, const double* __restrict__ bx,
                                  const double* __restrict__ by, const double* __restrict__ bz,
                                  const double* __restrict__ mp, size_t n,
                                  double& sw, double& swPos, double& ca0, double& ca1, double& ca2,
                                  double& cb0, double& cb1, double& cb2) {
  const __m512d vZero = _mm512_setzero_pd();
  const __m256d vOne4 = _mm256_set1_pd(1.0);
  __m512d vAcc = _mm512_setzero_pd();  // {ca0, ca1, ca2, swPos, cb0, cb1, cb2, sw}
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512d vm = _mm512_loadu_pd(mp + i);
    const __mmask8 pos = _mm512_cmp_pd_mask(vm, vZero, _CMP_GT_OQ);
    if (pos == 0xFF) {
      for (size_t base = i; base < i + 8; base += 4) {
        const __m256d r0 = _mm256_loadu_pd(ax + base), r1 = _mm256_loadu_pd(ay + base), r2 = _mm256_loadu_pd(az + base);
        const __m256d u0 = _mm256_unpacklo_pd(r0, r1), u1 = _mm256_unpackhi_pd(r0, r1);
        const __m256d u2 = _mm256_unpacklo_pd(r2, vOne4), u3 = _mm256_unpackhi_pd(r2, vOne4);
        const __m256d a0 = _mm256_permute2f128_pd(u0, u2, 0x20), a1 = _mm256_permute2f128_pd(u1, u3, 0x20);
        const __m256d a2 = _mm256_permute2f128_pd(u0, u2, 0x31), a3 = _mm256_permute2f128_pd(u1, u3, 0x31);

        const __m256d s0 = _mm256_loadu_pd(bx + base), s1 = _mm256_loadu_pd(by + base), s2 = _mm256_loadu_pd(bz + base);
        const __m256d v0 = _mm256_unpacklo_pd(s0, s1), v1 = _mm256_unpackhi_pd(s0, s1);
        const __m256d v2 = _mm256_unpacklo_pd(s2, vOne4), v3 = _mm256_unpackhi_pd(s2, vOne4);
        const __m256d b0 = _mm256_permute2f128_pd(v0, v2, 0x20), b1 = _mm256_permute2f128_pd(v1, v3, 0x20);
        const __m256d b2 = _mm256_permute2f128_pd(v0, v2, 0x31), b3 = _mm256_permute2f128_pd(v1, v3, 0x31);

        vAcc = _mm512_fmadd_pd(_mm512_set1_pd(mp[base + 0]), _mm512_insertf64x4(_mm512_castpd256_pd512(a0), b0, 1), vAcc);
        vAcc = _mm512_fmadd_pd(_mm512_set1_pd(mp[base + 1]), _mm512_insertf64x4(_mm512_castpd256_pd512(a1), b1, 1), vAcc);
        vAcc = _mm512_fmadd_pd(_mm512_set1_pd(mp[base + 2]), _mm512_insertf64x4(_mm512_castpd256_pd512(a2), b2, 1), vAcc);
        vAcc = _mm512_fmadd_pd(_mm512_set1_pd(mp[base + 3]), _mm512_insertf64x4(_mm512_castpd256_pd512(a3), b3, 1), vAcc);
      }
    } else {
      for (size_t k = 0; k < 8; ++k) {
        const double mi = mp[i + k];
        if (mi > 0) {
          const __m256d aVec = _mm256_setr_pd(ax[i + k], ay[i + k], az[i + k], 1.0);
          const __m256d bVec = _mm256_setr_pd(bx[i + k], by[i + k], bz[i + k], 1.0);
          vAcc = _mm512_fmadd_pd(_mm512_set1_pd(mi), _mm512_insertf64x4(_mm512_castpd256_pd512(aVec), bVec, 1), vAcc);
        } else {
          const __m512d swAdd = _mm512_setr_pd(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mi);
          vAcc = _mm512_add_pd(vAcc, swAdd);
        }
      }
    }
  }
  alignas(64) double acc[8];
  _mm512_store_pd(acc, vAcc);
  ca0 = acc[0]; ca1 = acc[1]; ca2 = acc[2]; swPos = acc[3];
  cb0 = acc[4]; cb1 = acc[5]; cb2 = acc[6]; sw = acc[7];
  for (; i < n; ++i) {
    const double mi = mp[i];
    sw += mi;
    if (!(mi > 0)) continue;
    swPos += mi;
    const __m128d vm = _mm_set_sd(mi);
    ca0 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(ax[i]), _mm_set_sd(ca0)));
    ca1 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(ay[i]), _mm_set_sd(ca1)));
    ca2 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(az[i]), _mm_set_sd(ca2)));
    cb0 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(bx[i]), _mm_set_sd(cb0)));
    cb1 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(by[i]), _mm_set_sd(cb1)));
    cb2 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(bz[i]), _mm_set_sd(cb2)));
  }
}

__attribute__((target("avx2"))) PXPERM_NO_CONTRACT
inline void centroidsSoaAvx2NoFma(const double* __restrict__ ax, const double* __restrict__ ay,
                                  const double* __restrict__ az, const double* __restrict__ bx,
                                  const double* __restrict__ by, const double* __restrict__ bz,
                                  const double* __restrict__ mp, size_t n,
                                  double& sw, double& swPos, double& ca0, double& ca1, double& ca2,
                                  double& cb0, double& cb1, double& cb2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vZero = _mm256_setzero_pd();
  __m256d vca = _mm256_setzero_pd();
  __m256d vcb = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d vm = _mm256_loadu_pd(mp + i);
    const int pos = _mm256_movemask_pd(_mm256_cmp_pd(vm, vZero, _CMP_GT_OQ));
    if (pos == 0xF) {
      const __m256d pax = _mm256_mul_pd(vm, _mm256_loadu_pd(ax + i));
      const __m256d pay = _mm256_mul_pd(vm, _mm256_loadu_pd(ay + i));
      const __m256d paz = _mm256_mul_pd(vm, _mm256_loadu_pd(az + i));
      const __m256d pbx = _mm256_mul_pd(vm, _mm256_loadu_pd(bx + i));
      const __m256d pby = _mm256_mul_pd(vm, _mm256_loadu_pd(by + i));
      const __m256d pbz = _mm256_mul_pd(vm, _mm256_loadu_pd(bz + i));
      {
        const __m256d t0 = _mm256_unpacklo_pd(pax, pay), t1 = _mm256_unpackhi_pd(pax, pay);
        const __m256d t2 = _mm256_unpacklo_pd(paz, vm), t3 = _mm256_unpackhi_pd(paz, vm);
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t0, t2, 0x20));
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t1, t3, 0x20));
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t0, t2, 0x31));
        vca = _mm256_add_pd(vca, _mm256_permute2f128_pd(t1, t3, 0x31));
      }
      {
        const __m256d t0 = _mm256_unpacklo_pd(pbx, pby), t1 = _mm256_unpackhi_pd(pbx, pby);
        const __m256d t2 = _mm256_unpacklo_pd(pbz, vm), t3 = _mm256_unpackhi_pd(pbz, vm);
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t0, t2, 0x20));
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t1, t3, 0x20));
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t0, t2, 0x31));
        vcb = _mm256_add_pd(vcb, _mm256_permute2f128_pd(t1, t3, 0x31));
      }
    } else {
      for (size_t k = 0; k < 4; ++k) {
        const double mi = mp[i + k];
        if (mi > 0) {
          const __m256d vm1 = _mm256_set1_pd(mi);
          vca = _mm256_add_pd(vca, _mm256_mul_pd(vm1, _mm256_setr_pd(ax[i + k], ay[i + k], az[i + k], 1.0)));
          vcb = _mm256_add_pd(vcb, _mm256_mul_pd(vm1, _mm256_setr_pd(bx[i + k], by[i + k], bz[i + k], 1.0)));
        } else {
          vcb = _mm256_add_pd(vcb, _mm256_setr_pd(0.0, 0.0, 0.0, mi));
        }
      }
    }
  }
  alignas(32) double aArr[4], bArr[4];
  _mm256_store_pd(aArr, vca);
  _mm256_store_pd(bArr, vcb);
  ca0 = aArr[0]; ca1 = aArr[1]; ca2 = aArr[2]; swPos = aArr[3];
  cb0 = bArr[0]; cb1 = bArr[1]; cb2 = bArr[2]; sw = bArr[3];
  for (; i < n; ++i) {
    const double mi = mp[i];
    sw += mi;
    if (!(mi > 0)) continue;
    swPos += mi;
    ca0 += mi * ax[i]; ca1 += mi * ay[i]; ca2 += mi * az[i];
    cb0 += mi * bx[i]; cb1 += mi * by[i]; cb2 += mi * bz[i];
  }
}

__attribute__((target("avx2,fma")))
inline void centroidsSoaAvx2Fma(const double* __restrict__ ax, const double* __restrict__ ay,
                                const double* __restrict__ az, const double* __restrict__ bx,
                                const double* __restrict__ by, const double* __restrict__ bz,
                                const double* __restrict__ mp, size_t n,
                                double& sw, double& swPos, double& ca0, double& ca1, double& ca2,
                                double& cb0, double& cb1, double& cb2) {
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vOne4 = _mm256_set1_pd(1.0);
  __m256d vca = _mm256_setzero_pd();
  __m256d vcb = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d vm = _mm256_loadu_pd(mp + i);
    const int pos = _mm256_movemask_pd(_mm256_cmp_pd(vm, vZero, _CMP_GT_OQ));
    if (pos == 0xF) {
      const __m256d r0 = _mm256_loadu_pd(ax + i), r1 = _mm256_loadu_pd(ay + i), r2 = _mm256_loadu_pd(az + i);
      const __m256d u0 = _mm256_unpacklo_pd(r0, r1), u1 = _mm256_unpackhi_pd(r0, r1);
      const __m256d u2 = _mm256_unpacklo_pd(r2, vOne4), u3 = _mm256_unpackhi_pd(r2, vOne4);
      const __m256d s0 = _mm256_loadu_pd(bx + i), s1 = _mm256_loadu_pd(by + i), s2 = _mm256_loadu_pd(bz + i);
      const __m256d v0 = _mm256_unpacklo_pd(s0, s1), v1 = _mm256_unpackhi_pd(s0, s1);
      const __m256d v2 = _mm256_unpacklo_pd(s2, vOne4), v3 = _mm256_unpackhi_pd(s2, vOne4);
      const __m256d m0 = _mm256_set1_pd(mp[i + 0]), m1 = _mm256_set1_pd(mp[i + 1]);
      const __m256d m2 = _mm256_set1_pd(mp[i + 2]), m3 = _mm256_set1_pd(mp[i + 3]);
      vca = _mm256_fmadd_pd(m0, _mm256_permute2f128_pd(u0, u2, 0x20), vca);
      vca = _mm256_fmadd_pd(m1, _mm256_permute2f128_pd(u1, u3, 0x20), vca);
      vca = _mm256_fmadd_pd(m2, _mm256_permute2f128_pd(u0, u2, 0x31), vca);
      vca = _mm256_fmadd_pd(m3, _mm256_permute2f128_pd(u1, u3, 0x31), vca);
      vcb = _mm256_fmadd_pd(m0, _mm256_permute2f128_pd(v0, v2, 0x20), vcb);
      vcb = _mm256_fmadd_pd(m1, _mm256_permute2f128_pd(v1, v3, 0x20), vcb);
      vcb = _mm256_fmadd_pd(m2, _mm256_permute2f128_pd(v0, v2, 0x31), vcb);
      vcb = _mm256_fmadd_pd(m3, _mm256_permute2f128_pd(v1, v3, 0x31), vcb);
    } else {
      for (size_t k = 0; k < 4; ++k) {
        const double mi = mp[i + k];
        if (mi > 0) {
          const __m256d vm1 = _mm256_set1_pd(mi);
          vca = _mm256_fmadd_pd(vm1, _mm256_setr_pd(ax[i + k], ay[i + k], az[i + k], 1.0), vca);
          vcb = _mm256_fmadd_pd(vm1, _mm256_setr_pd(bx[i + k], by[i + k], bz[i + k], 1.0), vcb);
        } else {
          vcb = _mm256_add_pd(vcb, _mm256_setr_pd(0.0, 0.0, 0.0, mi));
        }
      }
    }
  }
  alignas(32) double aArr[4], bArr[4];
  _mm256_store_pd(aArr, vca);
  _mm256_store_pd(bArr, vcb);
  ca0 = aArr[0]; ca1 = aArr[1]; ca2 = aArr[2]; swPos = aArr[3];
  cb0 = bArr[0]; cb1 = bArr[1]; cb2 = bArr[2]; sw = bArr[3];
  for (; i < n; ++i) {
    const double mi = mp[i];
    sw += mi;
    if (!(mi > 0)) continue;
    swPos += mi;
    const __m128d vm = _mm_set_sd(mi);
    ca0 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(ax[i]), _mm_set_sd(ca0)));
    ca1 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(ay[i]), _mm_set_sd(ca1)));
    ca2 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(az[i]), _mm_set_sd(ca2)));
    cb0 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(bx[i]), _mm_set_sd(cb0)));
    cb1 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(by[i]), _mm_set_sd(cb1)));
    cb2 = _mm_cvtsd_f64(_mm_fmadd_sd(vm, _mm_set_sd(bz[i]), _mm_set_sd(cb2)));
  }
}

// ---- 0-ULP SoA Pass 2 (covariance s00..s22) ----
__attribute__((target("avx512f"))) PXPERM_NO_CONTRACT
inline void covSoaAvx512NoFma(const double* __restrict__ ax, const double* __restrict__ ay,
                              const double* __restrict__ az, const double* __restrict__ bx,
                              const double* __restrict__ by, const double* __restrict__ bz,
                              const double* __restrict__ mp, size_t n,
                              double ca0, double ca1, double ca2, double cb0, double cb1, double cb2,
                              double& s00, double& s01, double& s02,
                              double& s10, double& s11, double& s12,
                              double& s20, double& s21, double& s22) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vZero = _mm512_setzero_pd();
  const __m256d vZero4 = _mm256_setzero_pd();
  const __m512d vca0 = _mm512_set1_pd(ca0), vca1 = _mm512_set1_pd(ca1), vca2 = _mm512_set1_pd(ca2);
  const __m512d vcb0 = _mm512_set1_pd(cb0), vcb1 = _mm512_set1_pd(cb1), vcb2 = _mm512_set1_pd(cb2);
  __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd(), vs2 = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512d vm = _mm512_loadu_pd(mp + i);
    const __mmask8 pos = _mm512_cmp_pd_mask(vm, vZero, _CMP_GT_OQ);
    if (pos == 0) continue;
    if (pos == 0xFF) {
      const __m512d vwa0 = _mm512_mul_pd(vm, _mm512_sub_pd(_mm512_loadu_pd(ax + i), vca0));
      const __m512d vwa1 = _mm512_mul_pd(vm, _mm512_sub_pd(_mm512_loadu_pd(ay + i), vca1));
      const __m512d vwa2 = _mm512_mul_pd(vm, _mm512_sub_pd(_mm512_loadu_pd(az + i), vca2));
      const __m512d vdb0 = _mm512_sub_pd(_mm512_loadu_pd(bx + i), vcb0);
      const __m512d vdb1 = _mm512_sub_pd(_mm512_loadu_pd(by + i), vcb1);
      const __m512d vdb2 = _mm512_sub_pd(_mm512_loadu_pd(bz + i), vcb2);
      const __m256d wHalves[2][3] = {
          {_mm512_castpd512_pd256(vwa0), _mm512_castpd512_pd256(vwa1), _mm512_castpd512_pd256(vwa2)},
          {_mm512_extractf64x4_pd(vwa0, 1), _mm512_extractf64x4_pd(vwa1, 1), _mm512_extractf64x4_pd(vwa2, 1)}
      };
      const __m256d dHalves[2][3] = {
          {_mm512_castpd512_pd256(vdb0), _mm512_castpd512_pd256(vdb1), _mm512_castpd512_pd256(vdb2)},
          {_mm512_extractf64x4_pd(vdb0, 1), _mm512_extractf64x4_pd(vdb1, 1), _mm512_extractf64x4_pd(vdb2, 1)}
      };
      for (int h = 0; h < 2; ++h) {
        const __m256d t0 = _mm256_unpacklo_pd(dHalves[h][0], dHalves[h][1]);
        const __m256d t1 = _mm256_unpackhi_pd(dHalves[h][0], dHalves[h][1]);
        const __m256d t2 = _mm256_unpacklo_pd(dHalves[h][2], vZero4);
        const __m256d t3 = _mm256_unpackhi_pd(dHalves[h][2], vZero4);
        const __m256d db0 = _mm256_permute2f128_pd(t0, t2, 0x20);
        const __m256d db1 = _mm256_permute2f128_pd(t1, t3, 0x20);
        const __m256d db2 = _mm256_permute2f128_pd(t0, t2, 0x31);
        const __m256d db3 = _mm256_permute2f128_pd(t1, t3, 0x31);
        const __m256d a0 = wHalves[h][0], a1 = wHalves[h][1], a2 = wHalves[h][2];
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_permute4x64_pd(a0, 0x00), db0));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_permute4x64_pd(a1, 0x00), db0));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_permute4x64_pd(a2, 0x00), db0));
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_permute4x64_pd(a0, 0x55), db1));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_permute4x64_pd(a1, 0x55), db1));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_permute4x64_pd(a2, 0x55), db1));
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_permute4x64_pd(a0, 0xAA), db2));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_permute4x64_pd(a1, 0xAA), db2));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_permute4x64_pd(a2, 0xAA), db2));
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_permute4x64_pd(a0, 0xFF), db3));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_permute4x64_pd(a1, 0xFF), db3));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_permute4x64_pd(a2, 0xFF), db3));
      }
    } else {
      for (uint32_t bits = (uint32_t)pos; bits; bits &= bits - 1) {
        const size_t idx = i + (size_t)__builtin_ctz(bits);
        const double wi = mp[idx];
        const double wa0 = wi * (ax[idx] - ca0), wa1 = wi * (ay[idx] - ca1), wa2 = wi * (az[idx] - ca2);
        const __m256d db = _mm256_setr_pd(bx[idx] - cb0, by[idx] - cb1, bz[idx] - cb2, 0.0);
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_set1_pd(wa0), db));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_set1_pd(wa1), db));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_set1_pd(wa2), db));
      }
    }
  }
  for (; i < n; ++i) {
    const double wi = mp[i];
    if (!(wi > 0)) continue;
    const double wa0 = wi * (ax[i] - ca0), wa1 = wi * (ay[i] - ca1), wa2 = wi * (az[i] - ca2);
    const __m256d db = _mm256_setr_pd(bx[i] - cb0, by[i] - cb1, bz[i] - cb2, 0.0);
    vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_set1_pd(wa0), db));
    vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_set1_pd(wa1), db));
    vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_set1_pd(wa2), db));
  }
  alignas(32) double a0[4], a1[4], a2[4];
  _mm256_store_pd(a0, vs0); _mm256_store_pd(a1, vs1); _mm256_store_pd(a2, vs2);
  s00 = a0[0]; s01 = a0[1]; s02 = a0[2];
  s10 = a1[0]; s11 = a1[1]; s12 = a1[2];
  s20 = a2[0]; s21 = a2[1]; s22 = a2[2];
}

__attribute__((target("avx512f,fma")))
inline void covSoaAvx512Fma(const double* __restrict__ ax, const double* __restrict__ ay,
                            const double* __restrict__ az, const double* __restrict__ bx,
                            const double* __restrict__ by, const double* __restrict__ bz,
                            const double* __restrict__ mp, size_t n,
                            double ca0, double ca1, double ca2, double cb0, double cb1, double cb2,
                            double& s00, double& s01, double& s02,
                            double& s10, double& s11, double& s12,
                            double& s20, double& s21, double& s22) {
  const __m512d vZero = _mm512_setzero_pd();
  const __m256d vZero4 = _mm256_setzero_pd();
  const __m512d vca0 = _mm512_set1_pd(ca0), vca1 = _mm512_set1_pd(ca1), vca2 = _mm512_set1_pd(ca2);
  const __m512d vcb0 = _mm512_set1_pd(cb0), vcb1 = _mm512_set1_pd(cb1), vcb2 = _mm512_set1_pd(cb2);
  __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd(), vs2 = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512d vm = _mm512_loadu_pd(mp + i);
    const __mmask8 pos = _mm512_cmp_pd_mask(vm, vZero, _CMP_GT_OQ);
    if (pos == 0) continue;
    if (pos == 0xFF) {
      const __m512d vwa0 = _mm512_mul_pd(vm, _mm512_sub_pd(_mm512_loadu_pd(ax + i), vca0));
      const __m512d vwa1 = _mm512_mul_pd(vm, _mm512_sub_pd(_mm512_loadu_pd(ay + i), vca1));
      const __m512d vwa2 = _mm512_mul_pd(vm, _mm512_sub_pd(_mm512_loadu_pd(az + i), vca2));
      const __m512d vdb0 = _mm512_sub_pd(_mm512_loadu_pd(bx + i), vcb0);
      const __m512d vdb1 = _mm512_sub_pd(_mm512_loadu_pd(by + i), vcb1);
      const __m512d vdb2 = _mm512_sub_pd(_mm512_loadu_pd(bz + i), vcb2);
      const __m256d wHalves[2][3] = {
          {_mm512_castpd512_pd256(vwa0), _mm512_castpd512_pd256(vwa1), _mm512_castpd512_pd256(vwa2)},
          {_mm512_extractf64x4_pd(vwa0, 1), _mm512_extractf64x4_pd(vwa1, 1), _mm512_extractf64x4_pd(vwa2, 1)}
      };
      const __m256d dHalves[2][3] = {
          {_mm512_castpd512_pd256(vdb0), _mm512_castpd512_pd256(vdb1), _mm512_castpd512_pd256(vdb2)},
          {_mm512_extractf64x4_pd(vdb0, 1), _mm512_extractf64x4_pd(vdb1, 1), _mm512_extractf64x4_pd(vdb2, 1)}
      };
      for (int h = 0; h < 2; ++h) {
        const __m256d t0 = _mm256_unpacklo_pd(dHalves[h][0], dHalves[h][1]);
        const __m256d t1 = _mm256_unpackhi_pd(dHalves[h][0], dHalves[h][1]);
        const __m256d t2 = _mm256_unpacklo_pd(dHalves[h][2], vZero4);
        const __m256d t3 = _mm256_unpackhi_pd(dHalves[h][2], vZero4);
        const __m256d db0 = _mm256_permute2f128_pd(t0, t2, 0x20);
        const __m256d db1 = _mm256_permute2f128_pd(t1, t3, 0x20);
        const __m256d db2 = _mm256_permute2f128_pd(t0, t2, 0x31);
        const __m256d db3 = _mm256_permute2f128_pd(t1, t3, 0x31);
        const __m256d a0 = wHalves[h][0], a1 = wHalves[h][1], a2 = wHalves[h][2];
        vs0 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a0, 0x00), db0, vs0);
        vs1 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a1, 0x00), db0, vs1);
        vs2 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a2, 0x00), db0, vs2);
        vs0 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a0, 0x55), db1, vs0);
        vs1 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a1, 0x55), db1, vs1);
        vs2 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a2, 0x55), db1, vs2);
        vs0 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a0, 0xAA), db2, vs0);
        vs1 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a1, 0xAA), db2, vs1);
        vs2 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a2, 0xAA), db2, vs2);
        vs0 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a0, 0xFF), db3, vs0);
        vs1 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a1, 0xFF), db3, vs1);
        vs2 = _mm256_fmadd_pd(_mm256_permute4x64_pd(a2, 0xFF), db3, vs2);
      }
    } else {
      for (uint32_t bits = (uint32_t)pos; bits; bits &= bits - 1) {
        const size_t idx = i + (size_t)__builtin_ctz(bits);
        const double wi = mp[idx];
        const double wa0 = wi * (ax[idx] - ca0), wa1 = wi * (ay[idx] - ca1), wa2 = wi * (az[idx] - ca2);
        const __m256d db = _mm256_setr_pd(bx[idx] - cb0, by[idx] - cb1, bz[idx] - cb2, 0.0);
        vs0 = _mm256_fmadd_pd(_mm256_set1_pd(wa0), db, vs0);
        vs1 = _mm256_fmadd_pd(_mm256_set1_pd(wa1), db, vs1);
        vs2 = _mm256_fmadd_pd(_mm256_set1_pd(wa2), db, vs2);
      }
    }
  }
  for (; i < n; ++i) {
    const double wi = mp[i];
    if (!(wi > 0)) continue;
    const double wa0 = wi * (ax[i] - ca0), wa1 = wi * (ay[i] - ca1), wa2 = wi * (az[i] - ca2);
    const __m256d db = _mm256_setr_pd(bx[i] - cb0, by[i] - cb1, bz[i] - cb2, 0.0);
    vs0 = _mm256_fmadd_pd(_mm256_set1_pd(wa0), db, vs0);
    vs1 = _mm256_fmadd_pd(_mm256_set1_pd(wa1), db, vs1);
    vs2 = _mm256_fmadd_pd(_mm256_set1_pd(wa2), db, vs2);
  }
  alignas(32) double a0[4], a1[4], a2[4];
  _mm256_store_pd(a0, vs0); _mm256_store_pd(a1, vs1); _mm256_store_pd(a2, vs2);
  s00 = a0[0]; s01 = a0[1]; s02 = a0[2];
  s10 = a1[0]; s11 = a1[1]; s12 = a1[2];
  s20 = a2[0]; s21 = a2[1]; s22 = a2[2];
}

__attribute__((target("avx2"))) PXPERM_NO_CONTRACT
inline void covSoaAvx2NoFma(const double* __restrict__ ax, const double* __restrict__ ay,
                            const double* __restrict__ az, const double* __restrict__ bx,
                            const double* __restrict__ by, const double* __restrict__ bz,
                            const double* __restrict__ mp, size_t n,
                            double ca0, double ca1, double ca2, double cb0, double cb1, double cb2,
                            double& s00, double& s01, double& s02,
                            double& s10, double& s11, double& s12,
                            double& s20, double& s21, double& s22) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vca0 = _mm256_set1_pd(ca0), vca1 = _mm256_set1_pd(ca1), vca2 = _mm256_set1_pd(ca2);
  const __m256d vcb0 = _mm256_set1_pd(cb0), vcb1 = _mm256_set1_pd(cb1), vcb2 = _mm256_set1_pd(cb2);
  __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd(), vs2 = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d vm = _mm256_loadu_pd(mp + i);
    const int pos = _mm256_movemask_pd(_mm256_cmp_pd(vm, vZero, _CMP_GT_OQ));
    if (pos == 0) continue;
    if (pos == 0xF) {
      const __m256d vwa0 = _mm256_mul_pd(vm, _mm256_sub_pd(_mm256_loadu_pd(ax + i), vca0));
      const __m256d vwa1 = _mm256_mul_pd(vm, _mm256_sub_pd(_mm256_loadu_pd(ay + i), vca1));
      const __m256d vwa2 = _mm256_mul_pd(vm, _mm256_sub_pd(_mm256_loadu_pd(az + i), vca2));
      const __m256d r0 = _mm256_sub_pd(_mm256_loadu_pd(bx + i), vcb0);
      const __m256d r1 = _mm256_sub_pd(_mm256_loadu_pd(by + i), vcb1);
      const __m256d r2 = _mm256_sub_pd(_mm256_loadu_pd(bz + i), vcb2);
      alignas(32) double wa0[4], wa1[4], wa2[4];
      _mm256_store_pd(wa0, vwa0); _mm256_store_pd(wa1, vwa1); _mm256_store_pd(wa2, vwa2);
      const __m256d t0 = _mm256_unpacklo_pd(r0, r1), t1 = _mm256_unpackhi_pd(r0, r1);
      const __m256d t2 = _mm256_unpacklo_pd(r2, vZero), t3 = _mm256_unpackhi_pd(r2, vZero);
      const __m256d db[4] = {
          _mm256_permute2f128_pd(t0, t2, 0x20), _mm256_permute2f128_pd(t1, t3, 0x20),
          _mm256_permute2f128_pd(t0, t2, 0x31), _mm256_permute2f128_pd(t1, t3, 0x31)
      };
      for (int k = 0; k < 4; ++k) {
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_set1_pd(wa0[k]), db[k]));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_set1_pd(wa1[k]), db[k]));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_set1_pd(wa2[k]), db[k]));
      }
    } else {
      for (uint32_t bits = (uint32_t)pos; bits; bits &= bits - 1) {
        const size_t idx = i + (size_t)__builtin_ctz(bits);
        const double wi = mp[idx];
        const double wa0 = wi * (ax[idx] - ca0), wa1 = wi * (ay[idx] - ca1), wa2 = wi * (az[idx] - ca2);
        const __m256d db = _mm256_setr_pd(bx[idx] - cb0, by[idx] - cb1, bz[idx] - cb2, 0.0);
        vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_set1_pd(wa0), db));
        vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_set1_pd(wa1), db));
        vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_set1_pd(wa2), db));
      }
    }
  }
  for (; i < n; ++i) {
    const double wi = mp[i];
    if (!(wi > 0)) continue;
    const double wa0 = wi * (ax[i] - ca0), wa1 = wi * (ay[i] - ca1), wa2 = wi * (az[i] - ca2);
    const __m256d db = _mm256_setr_pd(bx[i] - cb0, by[i] - cb1, bz[i] - cb2, 0.0);
    vs0 = _mm256_add_pd(vs0, _mm256_mul_pd(_mm256_set1_pd(wa0), db));
    vs1 = _mm256_add_pd(vs1, _mm256_mul_pd(_mm256_set1_pd(wa1), db));
    vs2 = _mm256_add_pd(vs2, _mm256_mul_pd(_mm256_set1_pd(wa2), db));
  }
  alignas(32) double a0[4], a1[4], a2[4];
  _mm256_store_pd(a0, vs0); _mm256_store_pd(a1, vs1); _mm256_store_pd(a2, vs2);
  s00 = a0[0]; s01 = a0[1]; s02 = a0[2];
  s10 = a1[0]; s11 = a1[1]; s12 = a1[2];
  s20 = a2[0]; s21 = a2[1]; s22 = a2[2];
}

__attribute__((target("avx2,fma")))
inline void covSoaAvx2Fma(const double* __restrict__ ax, const double* __restrict__ ay,
                          const double* __restrict__ az, const double* __restrict__ bx,
                          const double* __restrict__ by, const double* __restrict__ bz,
                          const double* __restrict__ mp, size_t n,
                          double ca0, double ca1, double ca2, double cb0, double cb1, double cb2,
                          double& s00, double& s01, double& s02,
                          double& s10, double& s11, double& s12,
                          double& s20, double& s21, double& s22) {
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vca0 = _mm256_set1_pd(ca0), vca1 = _mm256_set1_pd(ca1), vca2 = _mm256_set1_pd(ca2);
  const __m256d vcb0 = _mm256_set1_pd(cb0), vcb1 = _mm256_set1_pd(cb1), vcb2 = _mm256_set1_pd(cb2);
  __m256d vs0 = _mm256_setzero_pd(), vs1 = _mm256_setzero_pd(), vs2 = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d vm = _mm256_loadu_pd(mp + i);
    const int pos = _mm256_movemask_pd(_mm256_cmp_pd(vm, vZero, _CMP_GT_OQ));
    if (pos == 0) continue;
    if (pos == 0xF) {
      const __m256d vwa0 = _mm256_mul_pd(vm, _mm256_sub_pd(_mm256_loadu_pd(ax + i), vca0));
      const __m256d vwa1 = _mm256_mul_pd(vm, _mm256_sub_pd(_mm256_loadu_pd(ay + i), vca1));
      const __m256d vwa2 = _mm256_mul_pd(vm, _mm256_sub_pd(_mm256_loadu_pd(az + i), vca2));
      const __m256d r0 = _mm256_sub_pd(_mm256_loadu_pd(bx + i), vcb0);
      const __m256d r1 = _mm256_sub_pd(_mm256_loadu_pd(by + i), vcb1);
      const __m256d r2 = _mm256_sub_pd(_mm256_loadu_pd(bz + i), vcb2);
      alignas(32) double wa0[4], wa1[4], wa2[4];
      _mm256_store_pd(wa0, vwa0); _mm256_store_pd(wa1, vwa1); _mm256_store_pd(wa2, vwa2);
      const __m256d t0 = _mm256_unpacklo_pd(r0, r1), t1 = _mm256_unpackhi_pd(r0, r1);
      const __m256d t2 = _mm256_unpacklo_pd(r2, vZero), t3 = _mm256_unpackhi_pd(r2, vZero);
      const __m256d db[4] = {
          _mm256_permute2f128_pd(t0, t2, 0x20), _mm256_permute2f128_pd(t1, t3, 0x20),
          _mm256_permute2f128_pd(t0, t2, 0x31), _mm256_permute2f128_pd(t1, t3, 0x31)
      };
      for (int k = 0; k < 4; ++k) {
        vs0 = _mm256_fmadd_pd(_mm256_set1_pd(wa0[k]), db[k], vs0);
        vs1 = _mm256_fmadd_pd(_mm256_set1_pd(wa1[k]), db[k], vs1);
        vs2 = _mm256_fmadd_pd(_mm256_set1_pd(wa2[k]), db[k], vs2);
      }
    } else {
      for (uint32_t bits = (uint32_t)pos; bits; bits &= bits - 1) {
        const size_t idx = i + (size_t)__builtin_ctz(bits);
        const double wi = mp[idx];
        const double wa0 = wi * (ax[idx] - ca0), wa1 = wi * (ay[idx] - ca1), wa2 = wi * (az[idx] - ca2);
        const __m256d db = _mm256_setr_pd(bx[idx] - cb0, by[idx] - cb1, bz[idx] - cb2, 0.0);
        vs0 = _mm256_fmadd_pd(_mm256_set1_pd(wa0), db, vs0);
        vs1 = _mm256_fmadd_pd(_mm256_set1_pd(wa1), db, vs1);
        vs2 = _mm256_fmadd_pd(_mm256_set1_pd(wa2), db, vs2);
      }
    }
  }
  for (; i < n; ++i) {
    const double wi = mp[i];
    if (!(wi > 0)) continue;
    const double wa0 = wi * (ax[i] - ca0), wa1 = wi * (ay[i] - ca1), wa2 = wi * (az[i] - ca2);
    const __m256d db = _mm256_setr_pd(bx[i] - cb0, by[i] - cb1, bz[i] - cb2, 0.0);
    vs0 = _mm256_fmadd_pd(_mm256_set1_pd(wa0), db, vs0);
    vs1 = _mm256_fmadd_pd(_mm256_set1_pd(wa1), db, vs1);
    vs2 = _mm256_fmadd_pd(_mm256_set1_pd(wa2), db, vs2);
  }
  alignas(32) double a0[4], a1[4], a2[4];
  _mm256_store_pd(a0, vs0); _mm256_store_pd(a1, vs1); _mm256_store_pd(a2, vs2);
  s00 = a0[0]; s01 = a0[1]; s02 = a0[2];
  s10 = a1[0]; s11 = a1[1]; s12 = a1[2];
  s20 = a2[0]; s21 = a2[1]; s22 = a2[2];
}

// ---- 0-ULP SoA Pass 3 (rigid transform + squared residual sum) ----
__attribute__((target("avx512f"))) PXPERM_NO_CONTRACT
inline double residualSoaAvx512NoFma(const double* __restrict__ ax, const double* __restrict__ ay,
                                     const double* __restrict__ az, const double* __restrict__ bx,
                                     const double* __restrict__ by, const double* __restrict__ bz,
                                     const double* __restrict__ mp, size_t n,
                                     double r00, double r01, double r02, double t0,
                                     double r10, double r11, double r12, double t1,
                                     double r20, double r21, double r22, double t2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vZero = _mm512_setzero_pd();
  const __m512d vr00 = _mm512_set1_pd(r00), vr01 = _mm512_set1_pd(r01), vr02 = _mm512_set1_pd(r02), vt0 = _mm512_set1_pd(t0);
  const __m512d vr10 = _mm512_set1_pd(r10), vr11 = _mm512_set1_pd(r11), vr12 = _mm512_set1_pd(r12), vt1 = _mm512_set1_pd(t1);
  const __m512d vr20 = _mm512_set1_pd(r20), vr21 = _mm512_set1_pd(r21), vr22 = _mm512_set1_pd(r22), vt2 = _mm512_set1_pd(t2);
  double s = 0;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512d vm = _mm512_loadu_pd(mp + i);
    const __mmask8 pos = _mm512_cmp_pd_mask(vm, vZero, _CMP_GT_OQ);
    if (pos == 0) continue;
    if (pos == 0xFF) {
      const __m512d px = _mm512_loadu_pd(ax + i), py = _mm512_loadu_pd(ay + i), pz = _mm512_loadu_pd(az + i);
      const __m512d ox = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vt0, _mm512_mul_pd(vr00, px)), _mm512_mul_pd(vr01, py)), _mm512_mul_pd(vr02, pz));
      const __m512d oy = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vt1, _mm512_mul_pd(vr10, px)), _mm512_mul_pd(vr11, py)), _mm512_mul_pd(vr12, pz));
      const __m512d oz = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(vt2, _mm512_mul_pd(vr20, px)), _mm512_mul_pd(vr21, py)), _mm512_mul_pd(vr22, pz));
      const __m512d dx = _mm512_sub_pd(ox, _mm512_loadu_pd(bx + i));
      const __m512d dy = _mm512_sub_pd(oy, _mm512_loadu_pd(by + i));
      const __m512d dz = _mm512_sub_pd(oz, _mm512_loadu_pd(bz + i));
      const __m512d dd = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
      alignas(64) double md[8];
      _mm512_store_pd(md, _mm512_mul_pd(vm, dd));
      s += md[0]; s += md[1]; s += md[2]; s += md[3];
      s += md[4]; s += md[5]; s += md[6]; s += md[7];
    } else {
      for (size_t k = 0; k < 8; ++k) {
        const double mi = mp[i + k];
        if (!(mi > 0)) continue;
        const double px = ax[i + k], py = ay[i + k], pz = az[i + k];
        double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
        double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
        double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
        const double dx = ox - bx[i + k], dy = oy - by[i + k], dz = oz - bz[i + k];
        double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
        s += mi * dd;
      }
    }
  }
  for (; i < n; ++i) {
    const double mi = mp[i];
    if (!(mi > 0)) continue;
    const double px = ax[i], py = ay[i], pz = az[i];
    double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
    double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
    double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
    const double dx = ox - bx[i], dy = oy - by[i], dz = oz - bz[i];
    double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
    s += mi * dd;
  }
  return s;
}

__attribute__((target("avx512f,fma")))
inline double residualSoaAvx512Fma(const double* __restrict__ ax, const double* __restrict__ ay,
                                   const double* __restrict__ az, const double* __restrict__ bx,
                                   const double* __restrict__ by, const double* __restrict__ bz,
                                   const double* __restrict__ mp, size_t n,
                                   double r00, double r01, double r02, double t0,
                                   double r10, double r11, double r12, double t1,
                                   double r20, double r21, double r22, double t2) {
  const __m512d vZero = _mm512_setzero_pd();
  const __m512d vr00 = _mm512_set1_pd(r00), vr01 = _mm512_set1_pd(r01), vr02 = _mm512_set1_pd(r02), vt0 = _mm512_set1_pd(t0);
  const __m512d vr10 = _mm512_set1_pd(r10), vr11 = _mm512_set1_pd(r11), vr12 = _mm512_set1_pd(r12), vt1 = _mm512_set1_pd(t1);
  const __m512d vr20 = _mm512_set1_pd(r20), vr21 = _mm512_set1_pd(r21), vr22 = _mm512_set1_pd(r22), vt2 = _mm512_set1_pd(t2);
  double s = 0;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512d vm = _mm512_loadu_pd(mp + i);
    const __mmask8 pos = _mm512_cmp_pd_mask(vm, vZero, _CMP_GT_OQ);
    if (pos == 0) continue;
    if (pos == 0xFF) {
      const __m512d px = _mm512_loadu_pd(ax + i), py = _mm512_loadu_pd(ay + i), pz = _mm512_loadu_pd(az + i);
      const __m512d ox = _mm512_fmadd_pd(vr02, pz, _mm512_fmadd_pd(vr01, py, _mm512_fmadd_pd(vr00, px, vt0)));
      const __m512d oy = _mm512_fmadd_pd(vr12, pz, _mm512_fmadd_pd(vr11, py, _mm512_fmadd_pd(vr10, px, vt1)));
      const __m512d oz = _mm512_fmadd_pd(vr22, pz, _mm512_fmadd_pd(vr21, py, _mm512_fmadd_pd(vr20, px, vt2)));
      const __m512d dx = _mm512_sub_pd(ox, _mm512_loadu_pd(bx + i));
      const __m512d dy = _mm512_sub_pd(oy, _mm512_loadu_pd(by + i));
      const __m512d dz = _mm512_sub_pd(oz, _mm512_loadu_pd(bz + i));
      const __m512d dd = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
      alignas(64) double dArr[8];
      _mm512_store_pd(dArr, dd);
      for (int k = 0; k < 8; ++k) {
        s = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(mp[i + k]), _mm_set_sd(dArr[k]), _mm_set_sd(s)));
      }
    } else {
      for (uint32_t bits = (uint32_t)pos; bits; bits &= bits - 1) {
        const size_t idx = i + (size_t)__builtin_ctz(bits);
        const double mi = mp[idx];
        const __m128d px = _mm_set_sd(ax[idx]), py = _mm_set_sd(ay[idx]), pz = _mm_set_sd(az[idx]);
        const __m128d ox = _mm_fmadd_sd(_mm_set_sd(r02), pz, _mm_fmadd_sd(_mm_set_sd(r01), py, _mm_fmadd_sd(_mm_set_sd(r00), px, _mm_set_sd(t0))));
        const __m128d oy = _mm_fmadd_sd(_mm_set_sd(r12), pz, _mm_fmadd_sd(_mm_set_sd(r11), py, _mm_fmadd_sd(_mm_set_sd(r10), px, _mm_set_sd(t1))));
        const __m128d oz = _mm_fmadd_sd(_mm_set_sd(r22), pz, _mm_fmadd_sd(_mm_set_sd(r21), py, _mm_fmadd_sd(_mm_set_sd(r20), px, _mm_set_sd(t2))));
        const __m128d dx = _mm_sub_sd(ox, _mm_set_sd(bx[idx]));
        const __m128d dy = _mm_sub_sd(oy, _mm_set_sd(by[idx]));
        const __m128d dz = _mm_sub_sd(oz, _mm_set_sd(bz[idx]));
        const __m128d dd = _mm_fmadd_sd(dz, dz, _mm_fmadd_sd(dy, dy, _mm_mul_sd(dx, dx)));
        s = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(mi), dd, _mm_set_sd(s)));
      }
    }
  }
  for (; i < n; ++i) {
    const double mi = mp[i];
    if (!(mi > 0)) continue;
    const __m128d px = _mm_set_sd(ax[i]), py = _mm_set_sd(ay[i]), pz = _mm_set_sd(az[i]);
    const __m128d ox = _mm_fmadd_sd(_mm_set_sd(r02), pz, _mm_fmadd_sd(_mm_set_sd(r01), py, _mm_fmadd_sd(_mm_set_sd(r00), px, _mm_set_sd(t0))));
    const __m128d oy = _mm_fmadd_sd(_mm_set_sd(r12), pz, _mm_fmadd_sd(_mm_set_sd(r11), py, _mm_fmadd_sd(_mm_set_sd(r10), px, _mm_set_sd(t1))));
    const __m128d oz = _mm_fmadd_sd(_mm_set_sd(r22), pz, _mm_fmadd_sd(_mm_set_sd(r21), py, _mm_fmadd_sd(_mm_set_sd(r20), px, _mm_set_sd(t2))));
    const __m128d dx = _mm_sub_sd(ox, _mm_set_sd(bx[i]));
    const __m128d dy = _mm_sub_sd(oy, _mm_set_sd(by[i]));
    const __m128d dz = _mm_sub_sd(oz, _mm_set_sd(bz[i]));
    const __m128d dd = _mm_fmadd_sd(dz, dz, _mm_fmadd_sd(dy, dy, _mm_mul_sd(dx, dx)));
    s = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(mi), dd, _mm_set_sd(s)));
  }
  return s;
}

__attribute__((target("avx2"))) PXPERM_NO_CONTRACT
inline double residualSoaAvx2NoFma(const double* __restrict__ ax, const double* __restrict__ ay,
                                   const double* __restrict__ az, const double* __restrict__ bx,
                                   const double* __restrict__ by, const double* __restrict__ bz,
                                   const double* __restrict__ mp, size_t n,
                                   double r00, double r01, double r02, double t0,
                                   double r10, double r11, double r12, double t1,
                                   double r20, double r21, double r22, double t2) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vr00 = _mm256_set1_pd(r00), vr01 = _mm256_set1_pd(r01), vr02 = _mm256_set1_pd(r02), vt0 = _mm256_set1_pd(t0);
  const __m256d vr10 = _mm256_set1_pd(r10), vr11 = _mm256_set1_pd(r11), vr12 = _mm256_set1_pd(r12), vt1 = _mm256_set1_pd(t1);
  const __m256d vr20 = _mm256_set1_pd(r20), vr21 = _mm256_set1_pd(r21), vr22 = _mm256_set1_pd(r22), vt2 = _mm256_set1_pd(t2);
  double s = 0;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d vm = _mm256_loadu_pd(mp + i);
    const int pos = _mm256_movemask_pd(_mm256_cmp_pd(vm, vZero, _CMP_GT_OQ));
    if (pos == 0) continue;
    if (pos == 0xF) {
      const __m256d px = _mm256_loadu_pd(ax + i), py = _mm256_loadu_pd(ay + i), pz = _mm256_loadu_pd(az + i);
      const __m256d ox = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vt0, _mm256_mul_pd(vr00, px)), _mm256_mul_pd(vr01, py)), _mm256_mul_pd(vr02, pz));
      const __m256d oy = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vt1, _mm256_mul_pd(vr10, px)), _mm256_mul_pd(vr11, py)), _mm256_mul_pd(vr12, pz));
      const __m256d oz = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vt2, _mm256_mul_pd(vr20, px)), _mm256_mul_pd(vr21, py)), _mm256_mul_pd(vr22, pz));
      const __m256d dx = _mm256_sub_pd(ox, _mm256_loadu_pd(bx + i));
      const __m256d dy = _mm256_sub_pd(oy, _mm256_loadu_pd(by + i));
      const __m256d dz = _mm256_sub_pd(oz, _mm256_loadu_pd(bz + i));
      const __m256d dd = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
      alignas(32) double md[4];
      _mm256_store_pd(md, _mm256_mul_pd(vm, dd));
      s += md[0]; s += md[1]; s += md[2]; s += md[3];
    } else {
      for (size_t k = 0; k < 4; ++k) {
        const double mi = mp[i + k];
        if (!(mi > 0)) continue;
        const double px = ax[i + k], py = ay[i + k], pz = az[i + k];
        double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
        double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
        double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
        const double dx = ox - bx[i + k], dy = oy - by[i + k], dz = oz - bz[i + k];
        double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
        s += mi * dd;
      }
    }
  }
  for (; i < n; ++i) {
    const double mi = mp[i];
    if (!(mi > 0)) continue;
    const double px = ax[i], py = ay[i], pz = az[i];
    double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
    double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
    double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
    const double dx = ox - bx[i], dy = oy - by[i], dz = oz - bz[i];
    double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
    s += mi * dd;
  }
  return s;
}

__attribute__((target("avx2,fma")))
inline double residualSoaAvx2Fma(const double* __restrict__ ax, const double* __restrict__ ay,
                                 const double* __restrict__ az, const double* __restrict__ bx,
                                 const double* __restrict__ by, const double* __restrict__ bz,
                                 const double* __restrict__ mp, size_t n,
                                 double r00, double r01, double r02, double t0,
                                 double r10, double r11, double r12, double t1,
                                 double r20, double r21, double r22, double t2) {
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vr00 = _mm256_set1_pd(r00), vr01 = _mm256_set1_pd(r01), vr02 = _mm256_set1_pd(r02), vt0 = _mm256_set1_pd(t0);
  const __m256d vr10 = _mm256_set1_pd(r10), vr11 = _mm256_set1_pd(r11), vr12 = _mm256_set1_pd(r12), vt1 = _mm256_set1_pd(t1);
  const __m256d vr20 = _mm256_set1_pd(r20), vr21 = _mm256_set1_pd(r21), vr22 = _mm256_set1_pd(r22), vt2 = _mm256_set1_pd(t2);
  double s = 0;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d vm = _mm256_loadu_pd(mp + i);
    const int pos = _mm256_movemask_pd(_mm256_cmp_pd(vm, vZero, _CMP_GT_OQ));
    if (pos == 0) continue;
    if (pos == 0xF) {
      const __m256d px = _mm256_loadu_pd(ax + i), py = _mm256_loadu_pd(ay + i), pz = _mm256_loadu_pd(az + i);
      const __m256d ox = _mm256_fmadd_pd(vr02, pz, _mm256_fmadd_pd(vr01, py, _mm256_fmadd_pd(vr00, px, vt0)));
      const __m256d oy = _mm256_fmadd_pd(vr12, pz, _mm256_fmadd_pd(vr11, py, _mm256_fmadd_pd(vr10, px, vt1)));
      const __m256d oz = _mm256_fmadd_pd(vr22, pz, _mm256_fmadd_pd(vr21, py, _mm256_fmadd_pd(vr20, px, vt2)));
      const __m256d dx = _mm256_sub_pd(ox, _mm256_loadu_pd(bx + i));
      const __m256d dy = _mm256_sub_pd(oy, _mm256_loadu_pd(by + i));
      const __m256d dz = _mm256_sub_pd(oz, _mm256_loadu_pd(bz + i));
      const __m256d dd = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
      alignas(32) double dArr[4];
      _mm256_store_pd(dArr, dd);
      for (int k = 0; k < 4; ++k) {
        s = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(mp[i + k]), _mm_set_sd(dArr[k]), _mm_set_sd(s)));
      }
    } else {
      for (uint32_t bits = (uint32_t)pos; bits; bits &= bits - 1) {
        const size_t idx = i + (size_t)__builtin_ctz(bits);
        const double mi = mp[idx];
        const __m128d px = _mm_set_sd(ax[idx]), py = _mm_set_sd(ay[idx]), pz = _mm_set_sd(az[idx]);
        const __m128d ox = _mm_fmadd_sd(_mm_set_sd(r02), pz, _mm_fmadd_sd(_mm_set_sd(r01), py, _mm_fmadd_sd(_mm_set_sd(r00), px, _mm_set_sd(t0))));
        const __m128d oy = _mm_fmadd_sd(_mm_set_sd(r12), pz, _mm_fmadd_sd(_mm_set_sd(r11), py, _mm_fmadd_sd(_mm_set_sd(r10), px, _mm_set_sd(t1))));
        const __m128d oz = _mm_fmadd_sd(_mm_set_sd(r22), pz, _mm_fmadd_sd(_mm_set_sd(r21), py, _mm_fmadd_sd(_mm_set_sd(r20), px, _mm_set_sd(t2))));
        const __m128d dx = _mm_sub_sd(ox, _mm_set_sd(bx[idx]));
        const __m128d dy = _mm_sub_sd(oy, _mm_set_sd(by[idx]));
        const __m128d dz = _mm_sub_sd(oz, _mm_set_sd(bz[idx]));
        const __m128d dd = _mm_fmadd_sd(dz, dz, _mm_fmadd_sd(dy, dy, _mm_mul_sd(dx, dx)));
        s = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(mi), dd, _mm_set_sd(s)));
      }
    }
  }
  for (; i < n; ++i) {
    const double mi = mp[i];
    if (!(mi > 0)) continue;
    const __m128d px = _mm_set_sd(ax[i]), py = _mm_set_sd(ay[i]), pz = _mm_set_sd(az[i]);
    const __m128d ox = _mm_fmadd_sd(_mm_set_sd(r02), pz, _mm_fmadd_sd(_mm_set_sd(r01), py, _mm_fmadd_sd(_mm_set_sd(r00), px, _mm_set_sd(t0))));
    const __m128d oy = _mm_fmadd_sd(_mm_set_sd(r12), pz, _mm_fmadd_sd(_mm_set_sd(r11), py, _mm_fmadd_sd(_mm_set_sd(r10), px, _mm_set_sd(t1))));
    const __m128d oz = _mm_fmadd_sd(_mm_set_sd(r22), pz, _mm_fmadd_sd(_mm_set_sd(r21), py, _mm_fmadd_sd(_mm_set_sd(r20), px, _mm_set_sd(t2))));
    const __m128d dx = _mm_sub_sd(ox, _mm_set_sd(bx[i]));
    const __m128d dy = _mm_sub_sd(oy, _mm_set_sd(by[i]));
    const __m128d dz = _mm_sub_sd(oz, _mm_set_sd(bz[i]));
    const __m128d dd = _mm_fmadd_sd(dz, dz, _mm_fmadd_sd(dy, dy, _mm_mul_sd(dx, dx)));
    s = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(mi), dd, _mm_set_sd(s)));
  }
  return s;
}

// ---- 0-ULP transposed multi-copy centroid accumulation (AVX-512F 8-wide / AVX2 4-wide) ----
// Each lane sums cent[d * stride + c] in exact ascending token order i=0..nMts-1 and scales by invC = 1.0/nMts.
__attribute__((target("avx512f")))
inline void sumCentroidsTransposedAvx512(const double* __restrict__ centX, const double* __restrict__ centY,
                                         const double* __restrict__ centZ, int nEntC, size_t rowStride,
                                         const int* __restrict__ mtsP, size_t nMts, int minMt, double invC,
                                         double* __restrict__ outGx, double* __restrict__ outGy, double* __restrict__ outGz,
                                         float* __restrict__ outGxF, float* __restrict__ outGyF, float* __restrict__ outGzF) {
  const __m512d vInv = _mm512_set1_pd(invC);
  int c = 0;
  for (; c + 8 <= nEntC; c += 8) {
    __m512d sx = _mm512_setzero_pd(), sy = _mm512_setzero_pd(), sz = _mm512_setzero_pd();
    for (size_t i = 0; i < nMts; ++i) {
      const size_t base = (size_t)(mtsP[i] - minMt) * rowStride + (size_t)c;
      sx = _mm512_add_pd(sx, _mm512_loadu_pd(centX + base));
      sy = _mm512_add_pd(sy, _mm512_loadu_pd(centY + base));
      sz = _mm512_add_pd(sz, _mm512_loadu_pd(centZ + base));
    }
    sx = _mm512_mul_pd(sx, vInv);
    sy = _mm512_mul_pd(sy, vInv);
    sz = _mm512_mul_pd(sz, vInv);
    _mm512_storeu_pd(outGx + c, sx);
    _mm512_storeu_pd(outGy + c, sy);
    _mm512_storeu_pd(outGz + c, sz);
    _mm256_storeu_ps(outGxF + c, _mm512_cvtpd_ps(sx));
    _mm256_storeu_ps(outGyF + c, _mm512_cvtpd_ps(sy));
    _mm256_storeu_ps(outGzF + c, _mm512_cvtpd_ps(sz));
  }
  if (c < nEntC) {
    const __mmask8 m = (__mmask8)((1u << (nEntC - c)) - 1u);
    __m512d sx = _mm512_setzero_pd(), sy = _mm512_setzero_pd(), sz = _mm512_setzero_pd();
    for (size_t i = 0; i < nMts; ++i) {
      const size_t base = (size_t)(mtsP[i] - minMt) * rowStride + (size_t)c;
      sx = _mm512_add_pd(sx, _mm512_maskz_loadu_pd(m, centX + base));
      sy = _mm512_add_pd(sy, _mm512_maskz_loadu_pd(m, centY + base));
      sz = _mm512_add_pd(sz, _mm512_maskz_loadu_pd(m, centZ + base));
    }
    sx = _mm512_mul_pd(sx, vInv);
    sy = _mm512_mul_pd(sy, vInv);
    sz = _mm512_mul_pd(sz, vInv);
    _mm512_mask_storeu_pd(outGx + c, m, sx);
    _mm512_mask_storeu_pd(outGy + c, m, sy);
    _mm512_mask_storeu_pd(outGz + c, m, sz);
    alignas(32) float fx[8], fy[8], fz[8];
    _mm256_store_ps(fx, _mm512_cvtpd_ps(sx));
    _mm256_store_ps(fy, _mm512_cvtpd_ps(sy));
    _mm256_store_ps(fz, _mm512_cvtpd_ps(sz));
    for (int k = 0; k < nEntC - c; ++k) {
      outGxF[c + k] = fx[k]; outGyF[c + k] = fy[k]; outGzF[c + k] = fz[k];
    }
  }
}

__attribute__((target("avx2")))
inline void sumCentroidsTransposedAvx2(const double* __restrict__ centX, const double* __restrict__ centY,
                                       const double* __restrict__ centZ, int nEntC, size_t rowStride,
                                       const int* __restrict__ mtsP, size_t nMts, int minMt, double invC,
                                       double* __restrict__ outGx, double* __restrict__ outGy, double* __restrict__ outGz,
                                       float* __restrict__ outGxF, float* __restrict__ outGyF, float* __restrict__ outGzF) {
  const __m256d vInv = _mm256_set1_pd(invC);
  int c = 0;
  for (; c + 4 <= nEntC; c += 4) {
    __m256d sx = _mm256_setzero_pd(), sy = _mm256_setzero_pd(), sz = _mm256_setzero_pd();
    for (size_t i = 0; i < nMts; ++i) {
      const size_t base = (size_t)(mtsP[i] - minMt) * rowStride + (size_t)c;
      sx = _mm256_add_pd(sx, _mm256_loadu_pd(centX + base));
      sy = _mm256_add_pd(sy, _mm256_loadu_pd(centY + base));
      sz = _mm256_add_pd(sz, _mm256_loadu_pd(centZ + base));
    }
    sx = _mm256_mul_pd(sx, vInv);
    sy = _mm256_mul_pd(sy, vInv);
    sz = _mm256_mul_pd(sz, vInv);
    _mm256_storeu_pd(outGx + c, sx);
    _mm256_storeu_pd(outGy + c, sy);
    _mm256_storeu_pd(outGz + c, sz);
    _mm_storeu_ps(outGxF + c, _mm256_cvtpd_ps(sx));
    _mm_storeu_ps(outGyF + c, _mm256_cvtpd_ps(sy));
    _mm_storeu_ps(outGzF + c, _mm256_cvtpd_ps(sz));
  }
  for (; c < nEntC; ++c) {
    double sx = 0, sy = 0, sz = 0;
    for (size_t i = 0; i < nMts; ++i) {
      const size_t base = (size_t)(mtsP[i] - minMt) * rowStride + (size_t)c;
      sx += centX[base]; sy += centY[base]; sz += centZ[base];
    }
    const double gx = sx * invC, gy = sy * invC, gz = sz * invC;
    outGx[c] = gx; outGy[c] = gy; outGz[c] = gz;
    outGxF[c] = (float)gx; outGyF[c] = (float)gy; outGzF[c] = (float)gz;
  }
}

__attribute__((target("avx512f,fma")))
inline float minD2F32Avx512(const float* __restrict__ gx, const float* __restrict__ gy,
                            const float* __restrict__ gz, int n, int skipIdx,
                            float qx, float qy, float qz) {
  const float kInfF = std::numeric_limits<float>::infinity();
  const __m512 vqx = _mm512_set1_ps(qx), vqy = _mm512_set1_ps(qy), vqz = _mm512_set1_ps(qz);
  const __m512 vInf = _mm512_set1_ps(kInfF);
  __m512 vMin0 = vInf, vMin1 = vInf;
  const __m512i vSkip = _mm512_set1_epi32(skipIdx);
  __m512i vCur = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512i vStep = _mm512_set1_epi32(16);
  int c = 0;
  for (; c + 32 <= n; c += 32) {
    const __m512 dx0 = _mm512_sub_ps(_mm512_loadu_ps(gx + c), vqx);
    const __m512 dy0 = _mm512_sub_ps(_mm512_loadu_ps(gy + c), vqy);
    const __m512 dz0 = _mm512_sub_ps(_mm512_loadu_ps(gz + c), vqz);
    __m512 vd0 = _mm512_fmadd_ps(dz0, dz0, _mm512_fmadd_ps(dy0, dy0, _mm512_mul_ps(dx0, dx0)));
    const __mmask16 sk0 = _mm512_cmpeq_epi32_mask(vCur, vSkip);
    if (sk0) vd0 = _mm512_mask_mov_ps(vd0, sk0, vInf);
    vMin0 = _mm512_min_ps(vMin0, vd0);
    vCur = _mm512_add_epi32(vCur, vStep);

    const __m512 dx1 = _mm512_sub_ps(_mm512_loadu_ps(gx + c + 16), vqx);
    const __m512 dy1 = _mm512_sub_ps(_mm512_loadu_ps(gy + c + 16), vqy);
    const __m512 dz1 = _mm512_sub_ps(_mm512_loadu_ps(gz + c + 16), vqz);
    __m512 vd1 = _mm512_fmadd_ps(dz1, dz1, _mm512_fmadd_ps(dy1, dy1, _mm512_mul_ps(dx1, dx1)));
    const __mmask16 sk1 = _mm512_cmpeq_epi32_mask(vCur, vSkip);
    if (sk1) vd1 = _mm512_mask_mov_ps(vd1, sk1, vInf);
    vMin1 = _mm512_min_ps(vMin1, vd1);
    vCur = _mm512_add_epi32(vCur, vStep);
  }
  for (; c + 16 <= n; c += 16) {
    const __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(gx + c), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(gy + c), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(gz + c), vqz);
    __m512 vd = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
    const __mmask16 sk = _mm512_cmpeq_epi32_mask(vCur, vSkip);
    if (sk) vd = _mm512_mask_mov_ps(vd, sk, vInf);
    vMin0 = _mm512_min_ps(vMin0, vd);
    vCur = _mm512_add_epi32(vCur, vStep);
  }
  if (c < n) {
    const __mmask16 m = (__mmask16)((1u << (n - c)) - 1u);
    const __m512 dx = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gx + c), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gy + c), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gz + c), vqz);
    __m512 vd = _mm512_mask_mov_ps(vInf, m, _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx))));
    const __mmask16 sk = _mm512_cmpeq_epi32_mask(vCur, vSkip);
    if (sk) vd = _mm512_mask_mov_ps(vd, sk, vInf);
    vMin0 = _mm512_min_ps(vMin0, vd);
  }
  return _mm512_reduce_min_ps(_mm512_min_ps(vMin0, vMin1));
}

__attribute__((target("avx2")))
inline float minD2F32Avx2(const float* __restrict__ gx, const float* __restrict__ gy,
                          const float* __restrict__ gz, int n, int skipIdx,
                          float qx, float qy, float qz) {
  const float kInfF = std::numeric_limits<float>::infinity();
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  const __m256 vInf = _mm256_set1_ps(kInfF);
  __m256 vMin = vInf;
  const __m256i vSkip = _mm256_set1_epi32(skipIdx);
  __m256i vCur = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256i vEight = _mm256_set1_epi32(8);
  int c = 0;
  for (; c + 8 <= n; c += 8) {
    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(gx + c), vqx);
    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(gy + c), vqy);
    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(gz + c), vqz);
    __m256 vd = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
    const __m256 sk = _mm256_castsi256_ps(_mm256_cmpeq_epi32(vCur, vSkip));
    vd = _mm256_blendv_ps(vd, vInf, sk);
    vMin = _mm256_min_ps(vMin, vd);
    vCur = _mm256_add_epi32(vCur, vEight);
  }
  __m128 lo = _mm256_castps256_ps128(vMin), hi = _mm256_extractf128_ps(vMin, 1);
  __m128 m4 = _mm_min_ps(lo, hi);
  m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  float bMin = _mm_cvtss_f32(m4);
  for (; c < n; ++c) {
    if (c == skipIdx) continue;
    const float vx = gx[c] - qx, vy = gy[c] - qy, vz = gz[c] - qz;
    const float d2v = vx * vx + vy * vy + vz * vz;
    if (d2v < bMin) bMin = d2v;
  }
  return bMin;
}

// ---- Runtime-dispatched certified nearest-neighbor search (float32 16-wide AVX-512F / 8-wide AVX2) ----
// Fast 2-pass certified threshold finder: Pass 1 computes d2[] + min (2x unrolled, zero vSecond/vIdx chain);
// Pass 2 counts entries <= thresh2f (certified unique winner iff count == 1, else caller falls back to f64/exact).
__attribute__((target("avx512f,fma")))
inline int findCertifiedWinnerF32Avx512(const float* __restrict__ gx, const float* __restrict__ gy,
                                        const float* __restrict__ gz, const float* __restrict__ usedP,
                                        int n, float qx, float qy, float qz,
                                        double baseErr, float& outBestD2) {
  const float kInfF = std::numeric_limits<float>::infinity();
  alignas(64) float d2Buf[512];
  const __m512 vqx = _mm512_set1_ps(qx), vqy = _mm512_set1_ps(qy), vqz = _mm512_set1_ps(qz);
  const __m512 vInf = _mm512_set1_ps(kInfF);
  __m512 vMin0 = vInf, vMin1 = vInf;
  int c = 0;
  for (; c + 32 <= n; c += 32) {
    const __m512 dx0 = _mm512_sub_ps(_mm512_loadu_ps(gx + c), vqx);
    const __m512 dy0 = _mm512_sub_ps(_mm512_loadu_ps(gy + c), vqy);
    const __m512 dz0 = _mm512_sub_ps(_mm512_loadu_ps(gz + c), vqz);
    const __m512 vd0 = _mm512_add_ps(_mm512_fmadd_ps(dz0, dz0, _mm512_fmadd_ps(dy0, dy0, _mm512_mul_ps(dx0, dx0))),
                                     _mm512_loadu_ps(usedP + c));
    _mm512_store_ps(d2Buf + c, vd0);
    vMin0 = _mm512_min_ps(vMin0, vd0);

    const __m512 dx1 = _mm512_sub_ps(_mm512_loadu_ps(gx + c + 16), vqx);
    const __m512 dy1 = _mm512_sub_ps(_mm512_loadu_ps(gy + c + 16), vqy);
    const __m512 dz1 = _mm512_sub_ps(_mm512_loadu_ps(gz + c + 16), vqz);
    const __m512 vd1 = _mm512_add_ps(_mm512_fmadd_ps(dz1, dz1, _mm512_fmadd_ps(dy1, dy1, _mm512_mul_ps(dx1, dx1))),
                                     _mm512_loadu_ps(usedP + c + 16));
    _mm512_store_ps(d2Buf + c + 16, vd1);
    vMin1 = _mm512_min_ps(vMin1, vd1);
  }
  for (; c + 16 <= n; c += 16) {
    const __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(gx + c), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(gy + c), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(gz + c), vqz);
    const __m512 vd = _mm512_add_ps(_mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx))),
                                    _mm512_loadu_ps(usedP + c));
    _mm512_store_ps(d2Buf + c, vd);
    vMin0 = _mm512_min_ps(vMin0, vd);
  }
  if (c < n) {
    const __mmask16 m = (__mmask16)((1u << (n - c)) - 1u);
    const __m512 dx = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gx + c), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gy + c), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gz + c), vqz);
    const __m512 u = _mm512_mask_loadu_ps(vInf, m, usedP + c);
    const __m512 vd = _mm512_add_ps(_mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx))), u);
    _mm512_store_ps(d2Buf + c, vd);
    vMin0 = _mm512_min_ps(vMin0, vd);
  }
  const float bMin = _mm512_reduce_min_ps(_mm512_min_ps(vMin0, vMin1));
  outBestD2 = bMin;
  if (!(bMin < kInfF)) return -2;  // 0 free copies
  const double bestDf = fastSqrt((double)bMin);
  if (!std::isfinite(bestDf) || !std::isfinite(baseErr)) return -1;
  const double threshD = (bestDf + 2.0 * baseErr) * 1.001 + 1e-7;
  const double thresh2d = threshD * threshD * 1.0001;
  if (!std::isfinite(thresh2d) || thresh2d >= 1e35) return -1;
  const __m512 vThresh = _mm512_set1_ps((float)thresh2d);
  int winIdx = -1;
  int hits = 0;
  for (int j = 0; j < n; j += 16) {
    const __mmask16 le = _mm512_cmp_ps_mask(_mm512_load_ps(d2Buf + j), vThresh, _CMP_LE_OQ);
    if (le) {
      const unsigned ule = (unsigned)le;
      if (hits == 0 && (ule & (ule - 1u)) == 0u) {
        winIdx = j + __builtin_ctz(ule);
        hits = 1;
      } else {
        return -1;  // >= 2 candidates within threshold -> fall back to f64
      }
    }
  }
  return (hits == 1) ? winIdx : -1;
}

__attribute__((target("avx512f,fma")))
inline void findBestTwoF32Avx512(const float* __restrict__ gx, const float* __restrict__ gy,
                                 const float* __restrict__ gz, const float* __restrict__ usedP,
                                 int n, float qx, float qy, float qz,
                                 float& bestD2, float& secondD2, int& bestCopy) {
  const float kInfF = std::numeric_limits<float>::infinity();
  const __m512 vqx = _mm512_set1_ps(qx), vqy = _mm512_set1_ps(qy), vqz = _mm512_set1_ps(qz);
  const __m512 vInf = _mm512_set1_ps(kInfF);
  __m512 vBest = vInf;
  __m512 vSecond = vInf;
  __m512i vIdx = _mm512_set1_epi32(-1);
  __m512i vCur = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const __m512i vStep = _mm512_set1_epi32(16);
  int c = 0;
  for (; c + 16 <= n; c += 16) {
    const __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(gx + c), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_loadu_ps(gy + c), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_loadu_ps(gz + c), vqz);
    const __m512 vd2 = _mm512_add_ps(_mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx))),
                                     _mm512_loadu_ps(usedP + c));
    const __mmask16 lt = _mm512_cmp_ps_mask(vd2, vBest, _CMP_LT_OQ);
    vSecond = _mm512_mask_mov_ps(_mm512_min_ps(vSecond, vd2), lt, vBest);
    vBest = _mm512_mask_mov_ps(vBest, lt, vd2);
    vIdx = _mm512_mask_mov_epi32(vIdx, lt, vCur);
    vCur = _mm512_add_epi32(vCur, vStep);
  }
  if (c < n) {
    const __mmask16 m = (__mmask16)((1u << (n - c)) - 1u);
    const __m512 dx = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gx + c), vqx);
    const __m512 dy = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gy + c), vqy);
    const __m512 dz = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, gz + c), vqz);
    const __m512 u = _mm512_mask_loadu_ps(vInf, m, usedP + c);
    const __m512 vd2 = _mm512_add_ps(_mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx))), u);
    const __mmask16 lt = _mm512_cmp_ps_mask(vd2, vBest, _CMP_LT_OQ);
    vSecond = _mm512_mask_mov_ps(_mm512_min_ps(vSecond, vd2), lt, vBest);
    vBest = _mm512_mask_mov_ps(vBest, lt, vd2);
    vIdx = _mm512_mask_mov_epi32(vIdx, lt, vCur);
  }
  const float bMin = _mm512_reduce_min_ps(vBest);
  if (!(bMin < kInfF)) {
    bestD2 = kInfF; secondD2 = kInfF; bestCopy = -1;
    return;
  }
  const __mmask16 eq = _mm512_cmp_ps_mask(vBest, _mm512_set1_ps(bMin), _CMP_EQ_OQ);
  const int lane = __builtin_ctz((unsigned)eq);
  alignas(64) int32_t iArr[16];
  _mm512_store_si512((__m512i*)iArr, vIdx);
  bestD2 = bMin;
  bestCopy = iArr[lane];
  const __m512 vNoWin = _mm512_mask_mov_ps(vBest, (__mmask16)(1u << lane), vInf);
  secondD2 = _mm512_reduce_min_ps(_mm512_min_ps(vNoWin, vSecond));
}

__attribute__((target("avx2,fma")))
inline int findCertifiedWinnerF32Avx2(const float* __restrict__ gx, const float* __restrict__ gy,
                                      const float* __restrict__ gz, const float* __restrict__ usedP,
                                      int n, float qx, float qy, float qz,
                                      double baseErr, float& outBestD2) {
  const float kInfF = std::numeric_limits<float>::infinity();
  alignas(32) float d2Buf[520];
  const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
  __m256 vMin0 = _mm256_set1_ps(kInfF), vMin1 = _mm256_set1_ps(kInfF);
  int c = 0;
  for (; c + 16 <= n; c += 16) {
    const __m256 dx0 = _mm256_sub_ps(_mm256_loadu_ps(gx + c), vqx);
    const __m256 dy0 = _mm256_sub_ps(_mm256_loadu_ps(gy + c), vqy);
    const __m256 dz0 = _mm256_sub_ps(_mm256_loadu_ps(gz + c), vqz);
    const __m256 vd0 = _mm256_add_ps(_mm256_fmadd_ps(dz0, dz0, _mm256_fmadd_ps(dy0, dy0, _mm256_mul_ps(dx0, dx0))),
                                     _mm256_loadu_ps(usedP + c));
    _mm256_store_ps(d2Buf + c, vd0);
    vMin0 = _mm256_min_ps(vMin0, vd0);

    const __m256 dx1 = _mm256_sub_ps(_mm256_loadu_ps(gx + c + 8), vqx);
    const __m256 dy1 = _mm256_sub_ps(_mm256_loadu_ps(gy + c + 8), vqy);
    const __m256 dz1 = _mm256_sub_ps(_mm256_loadu_ps(gz + c + 8), vqz);
    const __m256 vd1 = _mm256_add_ps(_mm256_fmadd_ps(dz1, dz1, _mm256_fmadd_ps(dy1, dy1, _mm256_mul_ps(dx1, dx1))),
                                     _mm256_loadu_ps(usedP + c + 8));
    _mm256_store_ps(d2Buf + c + 8, vd1);
    vMin1 = _mm256_min_ps(vMin1, vd1);
  }
  for (; c + 8 <= n; c += 8) {
    const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(gx + c), vqx);
    const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(gy + c), vqy);
    const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(gz + c), vqz);
    const __m256 vd = _mm256_add_ps(_mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx))),
                                    _mm256_loadu_ps(usedP + c));
    _mm256_store_ps(d2Buf + c, vd);
    vMin0 = _mm256_min_ps(vMin0, vd);
  }
  __m256 vMin = _mm256_min_ps(vMin0, vMin1);
  __m128 lo = _mm256_castps256_ps128(vMin), hi = _mm256_extractf128_ps(vMin, 1);
  __m128 m4 = _mm_min_ps(lo, hi);
  m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
  float bMin = _mm_cvtss_f32(m4);
  const int paddedEnd = (n + 7) & ~7;
  for (; c < n; ++c) {
    const float vx = gx[c] - qx, vy = gy[c] - qy, vz = gz[c] - qz;
    const float d2v = (vx * vx + vy * vy + vz * vz) + usedP[c];
    d2Buf[c] = d2v;
    if (d2v < bMin) bMin = d2v;
  }
  for (int j = n; j < paddedEnd; ++j) d2Buf[j] = kInfF;
  outBestD2 = bMin;
  if (!(bMin < kInfF)) return -2;
  const double bestDf = fastSqrt((double)bMin);
  if (!std::isfinite(bestDf) || !std::isfinite(baseErr)) return -1;
  const double threshD = (bestDf + 2.0 * baseErr) * 1.001 + 1e-7;
  const double thresh2d = threshD * threshD * 1.0001;
  if (!std::isfinite(thresh2d) || thresh2d >= 1e35) return -1;
  const __m256 vThresh = _mm256_set1_ps((float)thresh2d);
  int winIdx = -1;
  int hits = 0;
  for (int j = 0; j < paddedEnd; j += 8) {
    const int le = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(d2Buf + j), vThresh, _CMP_LE_OQ));
    if (le) {
      const unsigned ule = (unsigned)le;
      if (hits == 0 && (ule & (ule - 1u)) == 0u) {
        winIdx = j + __builtin_ctz(ule);
        hits = 1;
      } else {
        return -1;
      }
    }
  }
  return (hits == 1) ? winIdx : -1;
}

__attribute__((target("avx2")))
inline void findBestTwoF32Avx2(const float* __restrict__ gx, const float* __restrict__ gy,
                               const float* __restrict__ gz, const float* __restrict__ usedP,
                               int n, float qx, float qy, float qz,
                               float& bestD2, float& secondD2, int& bestCopy) {
  const float kInfF = std::numeric_limits<float>::infinity();
  bestD2 = kInfF; secondD2 = kInfF; bestCopy = -1;
  int c = 0;
  if (n >= 8) {
    const __m256 vqx = _mm256_set1_ps(qx), vqy = _mm256_set1_ps(qy), vqz = _mm256_set1_ps(qz);
    __m256 vBest = _mm256_set1_ps(kInfF);
    __m256 vSecond = _mm256_set1_ps(kInfF);
    __m256i vIdx = _mm256_set1_epi32(-1);
    __m256i vCur = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i vEight = _mm256_set1_epi32(8);
    for (; c + 8 <= n; c += 8) {
      const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(gx + c), vqx);
      const __m256 dy = _mm256_sub_ps(_mm256_loadu_ps(gy + c), vqy);
      const __m256 dz = _mm256_sub_ps(_mm256_loadu_ps(gz + c), vqz);
      const __m256 vd2 = _mm256_add_ps(
          _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz)),
          _mm256_loadu_ps(usedP + c));
      const __m256 lt = _mm256_cmp_ps(vd2, vBest, _CMP_LT_OQ);
      vSecond = _mm256_blendv_ps(_mm256_min_ps(vSecond, vd2), vBest, lt);
      vBest = _mm256_blendv_ps(vBest, vd2, lt);
      vIdx = _mm256_blendv_epi8(vIdx, vCur, _mm256_castps_si256(lt));
      vCur = _mm256_add_epi32(vCur, vEight);
    }
    alignas(32) float bArr[8], sArr[8];
    alignas(32) int32_t iArr[8];
    _mm256_store_ps(bArr, vBest);
    _mm256_store_ps(sArr, vSecond);
    _mm256_store_si256((__m256i*)iArr, vIdx);
    for (int k = 0; k < 8; ++k) {
      const float lb = bArr[k];
      if (lb < bestD2) { secondD2 = bestD2; bestD2 = lb; bestCopy = iArr[k]; }
      else if (lb < secondD2) { secondD2 = lb; }
      if (sArr[k] < secondD2) secondD2 = sArr[k];
    }
  }
  for (; c < n; ++c) {
    const float vx = gx[c] - qx, vy = gy[c] - qy, vz = gz[c] - qz;
    const float d2v = (vx * vx + vy * vy + vz * vz) + usedP[c];
    if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestCopy = c; }
    else if (d2v < secondD2) { secondD2 = d2v; }
  }
}

// ---- Runtime-dispatched float64 nearest-neighbor search (AVX-512F / AVX2) ----
__attribute__((target("avx512f,fma")))
inline void findBestTwoF64Avx512(const double* __restrict__ gx, const double* __restrict__ gy,
                                 const double* __restrict__ gz, const double* __restrict__ usedP,
                                 int n, double qx, double qy, double qz,
                                 double& bestD2, double& secondD2, int& bestCopy) {
  const double kInf = std::numeric_limits<double>::infinity();
  const __m512d vqx = _mm512_set1_pd(qx), vqy = _mm512_set1_pd(qy), vqz = _mm512_set1_pd(qz);
  const __m512d vInf = _mm512_set1_pd(kInf);
  __m512d vBest = vInf, vSecond = vInf;
  __m512i vIdx = _mm512_set1_epi64(-1);
  __m512i vCur = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
  const __m512i vEight = _mm512_set1_epi64(8);
  int c = 0;
  for (; c + 8 <= n; c += 8) {
    const __m512d dx = _mm512_sub_pd(_mm512_loadu_pd(gx + c), vqx);
    const __m512d dy = _mm512_sub_pd(_mm512_loadu_pd(gy + c), vqy);
    const __m512d dz = _mm512_sub_pd(_mm512_loadu_pd(gz + c), vqz);
    const __m512d vd2 = _mm512_add_pd(_mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx))),
                                      _mm512_loadu_pd(usedP + c));
    const __mmask8 lt = _mm512_cmp_pd_mask(vd2, vBest, _CMP_LT_OQ);
    vSecond = _mm512_mask_mov_pd(_mm512_min_pd(vSecond, vd2), lt, vBest);
    vBest = _mm512_mask_mov_pd(vBest, lt, vd2);
    vIdx = _mm512_mask_mov_epi64(vIdx, lt, vCur);
    vCur = _mm512_add_epi64(vCur, vEight);
  }
  if (c < n) {
    const __mmask8 m = (__mmask8)((1u << (n - c)) - 1u);
    const __m512d dx = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, gx + c), vqx);
    const __m512d dy = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, gy + c), vqy);
    const __m512d dz = _mm512_sub_pd(_mm512_maskz_loadu_pd(m, gz + c), vqz);
    const __m512d u = _mm512_mask_loadu_pd(vInf, m, usedP + c);
    const __m512d vd2 = _mm512_add_pd(_mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx))), u);
    const __mmask8 lt = _mm512_cmp_pd_mask(vd2, vBest, _CMP_LT_OQ);
    vSecond = _mm512_mask_mov_pd(_mm512_min_pd(vSecond, vd2), lt, vBest);
    vBest = _mm512_mask_mov_pd(vBest, lt, vd2);
    vIdx = _mm512_mask_mov_epi64(vIdx, lt, vCur);
  }
  const double bMin = _mm512_reduce_min_pd(vBest);
  if (!(bMin < kInf)) {
    bestD2 = kInf; secondD2 = kInf; bestCopy = -1;
    return;
  }
  const __mmask8 eq = _mm512_cmp_pd_mask(vBest, _mm512_set1_pd(bMin), _CMP_EQ_OQ);
  const int lane = __builtin_ctz((unsigned)eq);
  alignas(64) int64_t iArr[8];
  _mm512_store_si512((__m512i*)iArr, vIdx);
  bestD2 = bMin;
  bestCopy = (int)iArr[lane];
  const __m512d vNoWin = _mm512_mask_mov_pd(vBest, (__mmask8)(1u << lane), vInf);
  secondD2 = _mm512_reduce_min_pd(_mm512_min_pd(vNoWin, vSecond));
}

__attribute__((target("avx2")))
inline void findBestTwoF64Avx2(const double* __restrict__ gx, const double* __restrict__ gy,
                               const double* __restrict__ gz, const double* __restrict__ usedP,
                               int n, double qx, double qy, double qz,
                               double& bestD2, double& secondD2, int& bestCopy) {
  const double kInf = std::numeric_limits<double>::infinity();
  bestD2 = kInf; secondD2 = kInf; bestCopy = -1;
  int c = 0;
  if (n >= 4) {
    const __m256d vqx = _mm256_set1_pd(qx), vqy = _mm256_set1_pd(qy), vqz = _mm256_set1_pd(qz);
    __m256d vBest = _mm256_set1_pd(kInf);
    __m256d vSecond = _mm256_set1_pd(kInf);
    __m256d vIdx = _mm256_set1_pd(-1.0);
    __m256d vCur = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    const __m256d vFour = _mm256_set1_pd(4.0);
    for (; c + 4 <= n; c += 4) {
      const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(gx + c), vqx);
      const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(gy + c), vqy);
      const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(gz + c), vqz);
      const __m256d vd2 = _mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz)),
          _mm256_loadu_pd(usedP + c));
      const __m256d lt = _mm256_cmp_pd(vd2, vBest, _CMP_LT_OQ);
      vSecond = _mm256_blendv_pd(_mm256_min_pd(vSecond, vd2), vBest, lt);
      vBest = _mm256_blendv_pd(vBest, vd2, lt);
      vIdx = _mm256_blendv_pd(vIdx, vCur, lt);
      vCur = _mm256_add_pd(vCur, vFour);
    }
    alignas(32) double bArr[4], sArr[4], iArr[4];
    _mm256_store_pd(bArr, vBest);
    _mm256_store_pd(sArr, vSecond);
    _mm256_store_pd(iArr, vIdx);
    for (int k = 0; k < 4; ++k) {
      const double lb = bArr[k];
      if (lb < bestD2) { secondD2 = bestD2; bestD2 = lb; bestCopy = (int)iArr[k]; }
      else if (lb < secondD2) { secondD2 = lb; }
      if (sArr[k] < secondD2) secondD2 = sArr[k];
    }
  }
  for (; c < n; ++c) {
    const double vx = gx[c] - qx, vy = gy[c] - qy, vz = gz[c] - qz;
    const double d2v = (vx * vx + vy * vy + vz * vz) + usedP[c];
    if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestCopy = c; }
    else if (d2v < secondD2) { secondD2 = d2v; }
  }
}

// ---- 0-ULP batch rigid transform for atom-permutation symmetry spans ----
__attribute__((target("avx2"))) PXPERM_NO_CONTRACT
inline void transformPointsAvx2NoFma(const double* __restrict__ px, const double* __restrict__ py,
                                     const double* __restrict__ pz, int n,
                                     double r00, double r01, double r02, double t0,
                                     double r10, double r11, double r12, double t1,
                                     double r20, double r21, double r22, double t2,
                                     double* __restrict__ ox, double* __restrict__ oy, double* __restrict__ oz) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vr00 = _mm256_set1_pd(r00), vr01 = _mm256_set1_pd(r01), vr02 = _mm256_set1_pd(r02), vt0 = _mm256_set1_pd(t0);
  const __m256d vr10 = _mm256_set1_pd(r10), vr11 = _mm256_set1_pd(r11), vr12 = _mm256_set1_pd(r12), vt1 = _mm256_set1_pd(t1);
  const __m256d vr20 = _mm256_set1_pd(r20), vr21 = _mm256_set1_pd(r21), vr22 = _mm256_set1_pd(r22), vt2 = _mm256_set1_pd(t2);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d x = _mm256_loadu_pd(px + i), y = _mm256_loadu_pd(py + i), z = _mm256_loadu_pd(pz + i);
    _mm256_storeu_pd(ox + i, _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vt0, _mm256_mul_pd(vr00, x)), _mm256_mul_pd(vr01, y)), _mm256_mul_pd(vr02, z)));
    _mm256_storeu_pd(oy + i, _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vt1, _mm256_mul_pd(vr10, x)), _mm256_mul_pd(vr11, y)), _mm256_mul_pd(vr12, z)));
    _mm256_storeu_pd(oz + i, _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(vt2, _mm256_mul_pd(vr20, x)), _mm256_mul_pd(vr21, y)), _mm256_mul_pd(vr22, z)));
  }
  for (; i < n; ++i) {
    const double x = px[i], y = py[i], z = pz[i];
    ox[i] = ((t0 + r00 * x) + r01 * y) + r02 * z;
    oy[i] = ((t1 + r10 * x) + r11 * y) + r12 * z;
    oz[i] = ((t2 + r20 * x) + r21 * y) + r22 * z;
  }
}

__attribute__((target("avx2,fma")))
inline void transformPointsAvx2Fma(const double* __restrict__ px, const double* __restrict__ py,
                                   const double* __restrict__ pz, int n,
                                   double r00, double r01, double r02, double t0,
                                   double r10, double r11, double r12, double t1,
                                   double r20, double r21, double r22, double t2,
                                   double* __restrict__ ox, double* __restrict__ oy, double* __restrict__ oz) {
  const __m256d vr00 = _mm256_set1_pd(r00), vr01 = _mm256_set1_pd(r01), vr02 = _mm256_set1_pd(r02), vt0 = _mm256_set1_pd(t0);
  const __m256d vr10 = _mm256_set1_pd(r10), vr11 = _mm256_set1_pd(r11), vr12 = _mm256_set1_pd(r12), vt1 = _mm256_set1_pd(t1);
  const __m256d vr20 = _mm256_set1_pd(r20), vr21 = _mm256_set1_pd(r21), vr22 = _mm256_set1_pd(r22), vt2 = _mm256_set1_pd(t2);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d x = _mm256_loadu_pd(px + i), y = _mm256_loadu_pd(py + i), z = _mm256_loadu_pd(pz + i);
    _mm256_storeu_pd(ox + i, _mm256_fmadd_pd(vr02, z, _mm256_fmadd_pd(vr01, y, _mm256_fmadd_pd(vr00, x, vt0))));
    _mm256_storeu_pd(oy + i, _mm256_fmadd_pd(vr12, z, _mm256_fmadd_pd(vr11, y, _mm256_fmadd_pd(vr10, x, vt1))));
    _mm256_storeu_pd(oz + i, _mm256_fmadd_pd(vr22, z, _mm256_fmadd_pd(vr21, y, _mm256_fmadd_pd(vr20, x, vt2))));
  }
  for (; i < n; ++i) {
    const double x = px[i], y = py[i], z = pz[i];
    ox[i] = ((t0 + r00 * x) + r01 * y) + r02 * z;
    oy[i] = ((t1 + r10 * x) + r11 * y) + r12 * z;
    oz[i] = ((t2 + r20 * x) + r21 * y) + r22 * z;
  }
}
#endif

}  // namespace detail


namespace detail {

inline void kabschFromCov(double s00, double s01, double s02,
                          double s10, double s11, double s12,
                          double s20, double s21, double s22,
                          double ca0, double ca1, double ca2,
                          double cb0, double cb1, double cb2,
                          Rigid& r) {
  alignas(32) double A[4][4] = {{s00 + s11 + s22, s12 - s21, s20 - s02, s01 - s10},
                                {s12 - s21, s00 - s11 - s22, s01 + s10, s20 + s02},
                                {s20 - s02, s01 + s10, -s00 + s11 - s22, s12 + s21},
                                {s01 - s10, s20 + s02, s12 + s21, -s00 - s11 + s22}};
  alignas(32) double VT[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
#if defined(PXPERM_X86_RUNTIME_SIMD)
  if (simdLevel() >= 1 && !tuUsesFpContract()) {
    jacobi4x4Avx2NoFma(A, VT);
  } else
#endif
  {
    for (int sweep = 0; sweep < 100; ++sweep) {
      double off = 0;
      for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
      if (off < 1e-300) break;
      for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
        if (std::fabs(A[p][q]) < 1e-300) continue;
        const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const double hyp = std::fabs(th) > 1e150 ? std::hypot(th, 1.0) : fastSqrt(th * th + 1);
        const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + hyp), c = 1 / fastSqrt(tt * tt + 1), s = tt * c;
        for (int k = 0; k < 4; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
        for (int k = 0; k < 4; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
        for (int k = 0; k < 4; ++k) { const double x = VT[p][k], y = VT[q][k]; VT[p][k] = c * x - s * y; VT[q][k] = s * x + c * y; }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double q0 = VT[best][0], q1 = VT[best][1], q2 = VT[best][2], q3 = VT[best][3];
  const double Rm[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                           {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                           {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  const double ca[3] = {ca0, ca1, ca2}, cb[3] = {cb0, cb1, cb2};
  for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) r.R[p][q] = Rm[p][q];
  for (int p = 0; p < 3; ++p) { r.t[p] = cb[p]; for (int q = 0; q < 3; ++q) r.t[p] -= r.R[p][q] * ca[q]; }
}

inline Rigid kabschSoa(const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                       const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,
                       const double* __restrict__ wp, size_t n) {
  Rigid r;
  double sw = 0, swPos = 0, ca0 = 0, ca1 = 0, ca2 = 0, cb0 = 0, cb1 = 0, cb2 = 0;
#if defined(PXPERM_X86_RUNTIME_SIMD)
  const int sl = simdLevel();
  const bool ct = tuUsesFpContract();
  if (sl >= 2 && n >= 8) {
    if (ct) centroidsSoaAvx512Fma(ax, ay, az, bx, by, bz, wp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
    else centroidsSoaAvx512NoFma(ax, ay, az, bx, by, bz, wp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
  } else if (sl >= 1 && n >= 4) {
    if (ct) centroidsSoaAvx2Fma(ax, ay, az, bx, by, bz, wp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
    else centroidsSoaAvx2NoFma(ax, ay, az, bx, by, bz, wp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
  } else
#endif
  {
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
    for (size_t i = 0; i < n; ++i) {
      const double wi = wp[i];
      if (!(wi > 0)) continue;
      swPos += wi;
      ca0 += wi * ax[i]; ca1 += wi * ay[i]; ca2 += wi * az[i];
      cb0 += wi * bx[i]; cb1 += wi * by[i]; cb2 += wi * bz[i];
    }
  }
  if (!(swPos > 0)) return r;
  ca0 /= swPos; ca1 /= swPos; ca2 /= swPos;
  cb0 /= swPos; cb1 /= swPos; cb2 /= swPos;
  double s00 = 0, s01 = 0, s02 = 0, s10 = 0, s11 = 0, s12 = 0, s20 = 0, s21 = 0, s22 = 0;
#if defined(PXPERM_X86_RUNTIME_SIMD)
  if (sl >= 2 && n >= 8) {
    if (ct) covSoaAvx512Fma(ax, ay, az, bx, by, bz, wp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
    else covSoaAvx512NoFma(ax, ay, az, bx, by, bz, wp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
  } else if (sl >= 1 && n >= 4) {
    if (ct) covSoaAvx2Fma(ax, ay, az, bx, by, bz, wp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
    else covSoaAvx2NoFma(ax, ay, az, bx, by, bz, wp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
  } else
#endif
  {
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
    for (size_t i = 0; i < n; ++i) {
      const double wi = wp[i];
      if (!(wi > 0)) continue;
      const double wa0 = wi * (ax[i] - ca0), wa1 = wi * (ay[i] - ca1), wa2 = wi * (az[i] - ca2);
      const double db0 = bx[i] - cb0, db1 = by[i] - cb1, db2 = bz[i] - cb2;
      s00 += wa0 * db0; s01 += wa0 * db1; s02 += wa0 * db2;
      s10 += wa1 * db0; s11 += wa1 * db1; s12 += wa1 * db2;
      s20 += wa2 * db0; s21 += wa2 * db1; s22 += wa2 * db2;
    }
  }
  const double mag = std::fabs(s00) + std::fabs(s01) + std::fabs(s02)
                   + std::fabs(s10) + std::fabs(s11) + std::fabs(s12)
                   + std::fabs(s20) + std::fabs(s21) + std::fabs(s22);
  if (!(mag >= 1e-120 && mag <= 1e120)) {
    ScaledMoments m;
    if (scaleMomentsSoa(ax, ay, az, bx, by, bz, wp, n, m)) {
      ca0 = m.a[0]; ca1 = m.a[1]; ca2 = m.a[2];
      cb0 = m.b[0]; cb1 = m.b[1]; cb2 = m.b[2];
      s00 = m.cov[0][0]; s01 = m.cov[0][1]; s02 = m.cov[0][2];
      s10 = m.cov[1][0]; s11 = m.cov[1][1]; s12 = m.cov[1][2];
      s20 = m.cov[2][0]; s21 = m.cov[2][1]; s22 = m.cov[2][2];
    }
  }
  kabschFromCov(s00, s01, s02, s10, s11, s12, s20, s21, s22, ca0, ca1, ca2, cb0, cb1, cb2, r);
  return r;
}

inline double alignedRmsdSoa(const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                             const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,
                             const double* __restrict__ mp, size_t n, double eps, Rigid& outRigid) {
  double sw = 0, swPos = 0, ca0 = 0, ca1 = 0, ca2 = 0, cb0 = 0, cb1 = 0, cb2 = 0;
#if defined(PXPERM_X86_RUNTIME_SIMD)
  const int sl = simdLevel();
  const bool ct = tuUsesFpContract();
  if (sl >= 2 && n >= 8) {
    if (ct) centroidsSoaAvx512Fma(ax, ay, az, bx, by, bz, mp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
    else centroidsSoaAvx512NoFma(ax, ay, az, bx, by, bz, mp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
  } else if (sl >= 1 && n >= 4) {
    if (ct) centroidsSoaAvx2Fma(ax, ay, az, bx, by, bz, mp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
    else centroidsSoaAvx2NoFma(ax, ay, az, bx, by, bz, mp, n, sw, swPos, ca0, ca1, ca2, cb0, cb1, cb2);
  } else
#endif
  {
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
    for (size_t i = 0; i < n; ++i) {
      const double mi = mp[i];
      sw += mi;
      if (!(mi > 0)) continue;
      swPos += mi;
      ca0 += mi * ax[i]; ca1 += mi * ay[i]; ca2 += mi * az[i];
      cb0 += mi * bx[i]; cb1 += mi * by[i]; cb2 += mi * bz[i];
    }
  }
  if (!(sw > 0)) { outRigid = Rigid{}; return std::numeric_limits<double>::quiet_NaN(); }
  if (!(swPos > 0)) {
    outRigid = Rigid{};
  } else {
    ca0 /= swPos; ca1 /= swPos; ca2 /= swPos;
    cb0 /= swPos; cb1 /= swPos; cb2 /= swPos;
    double s00 = 0, s01 = 0, s02 = 0, s10 = 0, s11 = 0, s12 = 0, s20 = 0, s21 = 0, s22 = 0;
#if defined(PXPERM_X86_RUNTIME_SIMD)
    if (sl >= 2 && n >= 8) {
      if (ct) covSoaAvx512Fma(ax, ay, az, bx, by, bz, mp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
      else covSoaAvx512NoFma(ax, ay, az, bx, by, bz, mp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
    } else if (sl >= 1 && n >= 4) {
      if (ct) covSoaAvx2Fma(ax, ay, az, bx, by, bz, mp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
      else covSoaAvx2NoFma(ax, ay, az, bx, by, bz, mp, n, ca0, ca1, ca2, cb0, cb1, cb2, s00, s01, s02, s10, s11, s12, s20, s21, s22);
    } else
#endif
    {
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
      for (size_t i = 0; i < n; ++i) {
        const double wi = mp[i];
        if (!(wi > 0)) continue;
        const double wa0 = wi * (ax[i] - ca0), wa1 = wi * (ay[i] - ca1), wa2 = wi * (az[i] - ca2);
        const double db0 = bx[i] - cb0, db1 = by[i] - cb1, db2 = bz[i] - cb2;
        s00 += wa0 * db0; s01 += wa0 * db1; s02 += wa0 * db2;
        s10 += wa1 * db0; s11 += wa1 * db1; s12 += wa1 * db2;
        s20 += wa2 * db0; s21 += wa2 * db1; s22 += wa2 * db2;
      }
    }
    const double mag = std::fabs(s00) + std::fabs(s01) + std::fabs(s02)
                     + std::fabs(s10) + std::fabs(s11) + std::fabs(s12)
                     + std::fabs(s20) + std::fabs(s21) + std::fabs(s22);
    if (!(mag >= 1e-120 && mag <= 1e120)) {
      ScaledMoments m;
      if (scaleMomentsSoa(ax, ay, az, bx, by, bz, mp, n, m)) {
        ca0 = m.a[0]; ca1 = m.a[1]; ca2 = m.a[2];
        cb0 = m.b[0]; cb1 = m.b[1]; cb2 = m.b[2];
        s00 = m.cov[0][0]; s01 = m.cov[0][1]; s02 = m.cov[0][2];
        s10 = m.cov[1][0]; s11 = m.cov[1][1]; s12 = m.cov[1][2];
        s20 = m.cov[2][0]; s21 = m.cov[2][1]; s22 = m.cov[2][2];
      }
    }
    kabschFromCov(s00, s01, s02, s10, s11, s12, s20, s21, s22, ca0, ca1, ca2, cb0, cb1, cb2, outRigid);
  }
  const Rigid& r = outRigid;
  const double r00 = r.R[0][0], r01 = r.R[0][1], r02 = r.R[0][2], t0 = r.t[0];
  const double r10 = r.R[1][0], r11 = r.R[1][1], r12 = r.R[1][2], t1 = r.t[1];
  const double r20 = r.R[2][0], r21 = r.R[2][1], r22 = r.R[2][2], t2 = r.t[2];
  double s = 0;
#if defined(PXPERM_X86_RUNTIME_SIMD)
  if (sl >= 2 && n >= 8) {
    s = ct ? residualSoaAvx512Fma(ax, ay, az, bx, by, bz, mp, n, r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2)
           : residualSoaAvx512NoFma(ax, ay, az, bx, by, bz, mp, n, r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2);
  } else if (sl >= 1 && n >= 4) {
    s = ct ? residualSoaAvx2Fma(ax, ay, az, bx, by, bz, mp, n, r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2)
           : residualSoaAvx2NoFma(ax, ay, az, bx, by, bz, mp, n, r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2);
  } else
#endif
  {
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
    for (size_t i = 0; i < n; ++i) {
      const double mi = mp[i];
      if (!(mi > 0)) continue;
      const double px = ax[i], py = ay[i], pz = az[i];
      double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
      double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
      double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
      const double dx = ox - bx[i], dy = oy - by[i], dz = oz - bz[i];
      double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
      s += mi * dd;
    }
  }
  const double mean = s / sw;
  if (std::isfinite(sw) && std::isfinite(mean) &&
      ((s >= std::numeric_limits<double>::min() && mean >= std::numeric_limits<double>::min()) ||
       (sw >= 1 && mean < std::numeric_limits<double>::min() && eps >= std::numeric_limits<double>::min())))
    return (mean + eps >= 0) ? fastSqrt(mean + eps) : std::sqrt(mean + eps);
  if (eps < 0) return std::sqrt(mean + eps);
  double md = std::max({std::fabs(t0), std::fabs(t1), std::fabs(t2)}), mw = 0;
  for (size_t i = 0; i < n; ++i) if (mp[i] > 0) {
    mw = std::max(mw, mp[i]);
    md = std::max({md, std::fabs(ax[i]), std::fabs(ay[i]), std::fabs(az[i]),
                   std::fabs(bx[i]), std::fabs(by[i]), std::fabs(bz[i])});
  }
  if (!(md > 0 && mw > 0) || !std::isfinite(md) || !std::isfinite(mw)) return std::sqrt(mean + eps);
  const int ed = -std::ilogb(md), ew = -std::ilogb(mw);
  double ss = 0, sumW = 0;
  for (size_t i = 0; i < n; ++i) {
    const double wi = std::ldexp(mp[i], ew);
    sumW += wi;
    if (!(wi > 0)) continue;
    const V3 scaled{std::ldexp(ax[i], ed), std::ldexp(ay[i], ed), std::ldexp(az[i], ed)};
    const double bScaled[3] = {std::ldexp(bx[i], ed), std::ldexp(by[i], ed), std::ldexp(bz[i], ed)};
    for (int j = 0; j < 3; ++j) {
      double v = std::ldexp(r.t[j], ed);
      for (int k = 0; k < 3; ++k) v += r.R[j][k] * scaled[k];
      const double d = v - bScaled[j];
      ss += wi * d * d;
    }
  }
  return std::hypot(std::ldexp(std::sqrt(ss / sumW), -ed), std::sqrt(eps));
}

}  // namespace detail

PXPERM_API void setSimdTierCap(int cap) noexcept {
  detail::simdTierCapRef().store(cap, std::memory_order_relaxed);
}
PXPERM_API int simdTierCap() noexcept {
  return detail::simdTierCapRef().load(std::memory_order_relaxed);
}
PXPERM_API const char* activeDispatchTier() noexcept {
#if defined(PXPERM_X86_RUNTIME_SIMD)
  const int sl = detail::simdLevel();
  if (sl >= 2) return "AVX-512F";
  if (sl == 1) return detail::hasFma() ? "AVX2+FMA" : "AVX2";
  return "scalar";
#else
  return "scalar";
#endif
}

PXPERM_API Rigid kabschPtr(const V3* __restrict__ ap, const V3* __restrict__ bp, const double* __restrict__ wp, size_t n) {
  Rigid r;
  double ca0 = 0, ca1 = 0, ca2 = 0, cb0 = 0, cb1 = 0, cb2 = 0, sw = 0;
  for (size_t i = 0; i < n; ++i) {
    const double wi = wp[i];
    if (!(wi > 0)) continue;
    sw += wi;
    ca0 += wi * ap[i][0]; ca1 += wi * ap[i][1]; ca2 += wi * ap[i][2];
    cb0 += wi * bp[i][0]; cb1 += wi * bp[i][1]; cb2 += wi * bp[i][2];
  }
  if (!(sw > 0)) return r;
  ca0 /= sw; ca1 /= sw; ca2 /= sw;
  cb0 /= sw; cb1 /= sw; cb2 /= sw;
  double s00 = 0, s01 = 0, s02 = 0, s10 = 0, s11 = 0, s12 = 0, s20 = 0, s21 = 0, s22 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double wi = wp[i];
    if (!(wi > 0)) continue;
    const double wa0 = wi * (ap[i][0] - ca0), wa1 = wi * (ap[i][1] - ca1), wa2 = wi * (ap[i][2] - ca2);
    const double db0 = bp[i][0] - cb0, db1 = bp[i][1] - cb1, db2 = bp[i][2] - cb2;
    s00 += wa0 * db0; s01 += wa0 * db1; s02 += wa0 * db2;
    s10 += wa1 * db0; s11 += wa1 * db1; s12 += wa1 * db2;
    s20 += wa2 * db0; s21 += wa2 * db1; s22 += wa2 * db2;
  }
  const double mag = std::fabs(s00) + std::fabs(s01) + std::fabs(s02)
                   + std::fabs(s10) + std::fabs(s11) + std::fabs(s12)
                   + std::fabs(s20) + std::fabs(s21) + std::fabs(s22);
  if (!(mag >= 1e-120 && mag <= 1e120)) {
    detail::ScaledMoments m;
    if (detail::scaleMoments(ap, bp, wp, n, m)) {
      ca0 = m.a[0]; ca1 = m.a[1]; ca2 = m.a[2];
      cb0 = m.b[0]; cb1 = m.b[1]; cb2 = m.b[2];
      s00 = m.cov[0][0]; s01 = m.cov[0][1]; s02 = m.cov[0][2];
      s10 = m.cov[1][0]; s11 = m.cov[1][1]; s12 = m.cov[1][2];
      s20 = m.cov[2][0]; s21 = m.cov[2][1]; s22 = m.cov[2][2];
    }
  }
  detail::kabschFromCov(s00, s01, s02, s10, s11, s12, s20, s21, s22, ca0, ca1, ca2, cb0, cb1, cb2, r);
  return r;
}
PXPERM_API Rigid kabsch(const std::vector<V3>& a, const std::vector<V3>& b, const std::vector<double>& w) {
  if (a.size() != b.size() || a.size() != w.size()) {
    throw std::invalid_argument("pxperm::kabsch: mismatched input vector sizes");
  }
  return kabschPtr(a.data(), b.data(), w.data(), a.size());
}

// self_aligned_rmsd: the prediction aligned onto the truth over the mask, sqrt(sum mask |.|^2 / sum mask + eps)
PXPERM_API double alignedRmsdPtr(const V3* __restrict__ ap, const V3* __restrict__ bp, const double* __restrict__ mp,
                             size_t n, double eps, Rigid& outRigid) {
  double sw = 0, swPos = 0, ca0 = 0, ca1 = 0, ca2 = 0, cb0 = 0, cb1 = 0, cb2 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double mi = mp[i];
    sw += mi;
    if (!(mi > 0)) continue;
    swPos += mi;
    ca0 += mi * ap[i][0]; ca1 += mi * ap[i][1]; ca2 += mi * ap[i][2];
    cb0 += mi * bp[i][0]; cb1 += mi * bp[i][1]; cb2 += mi * bp[i][2];
  }
  if (!(sw > 0)) { outRigid = Rigid{}; return std::numeric_limits<double>::quiet_NaN(); }
  if (!(swPos > 0)) {
    outRigid = Rigid{};
  } else {
    ca0 /= swPos; ca1 /= swPos; ca2 /= swPos;
    cb0 /= swPos; cb1 /= swPos; cb2 /= swPos;
    double s00 = 0, s01 = 0, s02 = 0, s10 = 0, s11 = 0, s12 = 0, s20 = 0, s21 = 0, s22 = 0;
    for (size_t i = 0; i < n; ++i) {
      const double wi = mp[i];
      if (!(wi > 0)) continue;
      const double wa0 = wi * (ap[i][0] - ca0), wa1 = wi * (ap[i][1] - ca1), wa2 = wi * (ap[i][2] - ca2);
      const double db0 = bp[i][0] - cb0, db1 = bp[i][1] - cb1, db2 = bp[i][2] - cb2;
      s00 += wa0 * db0; s01 += wa0 * db1; s02 += wa0 * db2;
      s10 += wa1 * db0; s11 += wa1 * db1; s12 += wa1 * db2;
      s20 += wa2 * db0; s21 += wa2 * db1; s22 += wa2 * db2;
    }
    const double mag = std::fabs(s00) + std::fabs(s01) + std::fabs(s02)
                     + std::fabs(s10) + std::fabs(s11) + std::fabs(s12)
                     + std::fabs(s20) + std::fabs(s21) + std::fabs(s22);
    if (!(mag >= 1e-120 && mag <= 1e120)) {
      detail::ScaledMoments m;
      if (detail::scaleMoments(ap, bp, mp, n, m)) {
        ca0 = m.a[0]; ca1 = m.a[1]; ca2 = m.a[2];
        cb0 = m.b[0]; cb1 = m.b[1]; cb2 = m.b[2];
        s00 = m.cov[0][0]; s01 = m.cov[0][1]; s02 = m.cov[0][2];
        s10 = m.cov[1][0]; s11 = m.cov[1][1]; s12 = m.cov[1][2];
        s20 = m.cov[2][0]; s21 = m.cov[2][1]; s22 = m.cov[2][2];
      }
    }
    detail::kabschFromCov(s00, s01, s02, s10, s11, s12, s20, s21, s22, ca0, ca1, ca2, cb0, cb1, cb2, outRigid);
  }
  const Rigid& r = outRigid;
  const double r00 = r.R[0][0], r01 = r.R[0][1], r02 = r.R[0][2], t0 = r.t[0];
  const double r10 = r.R[1][0], r11 = r.R[1][1], r12 = r.R[1][2], t1 = r.t[1];
  const double r20 = r.R[2][0], r21 = r.R[2][1], r22 = r.R[2][2], t2 = r.t[2];
  double s = 0;
  for (size_t i = 0; i < n; ++i) {
    const double mi = mp[i];
    if (!(mi > 0)) continue;
    const double px = ap[i][0], py = ap[i][1], pz = ap[i][2];
    double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
    double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
    double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
    const double dx = ox - bp[i][0], dy = oy - bp[i][1], dz = oz - bp[i][2];
    double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
    s += mi * dd;
  }
  const double mean = s / sw;
  if (std::isfinite(sw) && std::isfinite(mean) &&
      ((s >= std::numeric_limits<double>::min() && mean >= std::numeric_limits<double>::min()) ||
       (sw >= 1 && mean < std::numeric_limits<double>::min() && eps >= std::numeric_limits<double>::min())))
    return (mean + eps >= 0) ? detail::fastSqrt(mean + eps) : std::sqrt(mean + eps);
  // A squared residual can overflow or underflow even when its RMS fits.
  // Scale the coordinates first and add sqrt(eps) in the original units.
  if (eps < 0) return std::sqrt(mean + eps);
  double md = std::max({std::fabs(t0), std::fabs(t1), std::fabs(t2)}), mw = 0;
  for (size_t i = 0; i < n; ++i) if (mp[i] > 0) {
    mw = std::max(mw, mp[i]);
    for (int j = 0; j < 3; ++j)
      md = std::max({md, std::fabs(ap[i][j]), std::fabs(bp[i][j])});
  }
  if (!(md > 0 && mw > 0) || !std::isfinite(md) || !std::isfinite(mw)) return std::sqrt(mean + eps);
  const int ed = -std::ilogb(md), ew = -std::ilogb(mw);
  double ss = 0, sumW = 0;
  for (size_t i = 0; i < n; ++i) {
    const double wi = std::ldexp(mp[i], ew);
    sumW += wi;
    if (!(wi > 0)) continue;
    const V3 scaled{std::ldexp(ap[i][0], ed), std::ldexp(ap[i][1], ed), std::ldexp(ap[i][2], ed)};
    for (int j = 0; j < 3; ++j) {
      double v = std::ldexp(r.t[j], ed);
      for (int k = 0; k < 3; ++k) v += r.R[j][k] * scaled[k];
      const double d = v - std::ldexp(bp[i][j], ed);
      ss += wi * d * d;
    }
  }
  return std::hypot(std::ldexp(std::sqrt(ss / sumW), -ed), std::sqrt(eps));
}
PXPERM_API double alignedRmsd(const std::vector<V3>& pd, const std::vector<V3>& gt, const std::vector<double>& mask, double eps) {
  if (pd.size() != gt.size() || pd.size() != mask.size()) {
    throw std::invalid_argument("pxperm::alignedRmsd: mismatched input vector sizes");
  }
  Rigid r;
  return alignedRmsdPtr(pd.data(), gt.data(), mask.data(), pd.size(), eps, r);
}


// The permuted truth for a prediction over tokens `keep` (indices into the whole entry P, ascending) at positions xp
// (the crop's dense layout, [keep.size() * dense * 3]): xtOut/gmOut in that layout. `spatial`: the crop was spatial
// (Protenix's "spatial" in crop_method - SpatialCropping or SpatialInterfaceCropping), so the truth holds only the
// crop's molecules. `choice(n)` is random.choice's index in [0, n).
PXPERM_API Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, const std::function<int(int)>& choice,
                           bool spatial, std::string* reportText = nullptr) {
  Report R;
  const BondGraph bonds(P);
  const int m = (int)keep.size(), D = P.dense;
  if (P.n < 0 ||
      P.asym.size() < (size_t)P.n || P.ent.size() < (size_t)P.n ||
      P.molTok.size() < (size_t)P.n || P.ri.size() < (size_t)P.n ||
      P.ligand.size() < (size_t)P.n) {
    xtOut.clear();
    gmOut.clear();
    R.failed = true;
    return R;
  }
  const int N = P.n;
  for (int k = 0; k < m; ++k) {
    if (keep[k] < 0 || keep[k] >= N) {
      xtOut.clear();
      gmOut.clear();
      R.failed = true;
      return R;
    }
  }

  // ---- the crop's atoms (crop slot), each with its truth token's slot offset; tokens by centre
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
  detail::FlatKeyTable cropAsymTab;
  detail::FlatKeyTable cropRawEntTab;
  cropAsymTab.init((size_t)m);
  cropRawEntTab.init((size_t)m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    cropAsymTab.putIfAbsent(detail::packPairKey(P.asym[t], 0), 1);
    cropRawEntTab.putIfAbsent(detail::packPairKey(P.ent[t], 0), 1);
  }

  // Stateless reusable scratch workspace (capped to avoid retaining oversized allocations;
  // every buffer is overwritten before read so no semantic state carries across calls).
  struct Atom { int k, s; };
  struct PairMeta {
    V3 pcMean = {0, 0, 0};
    int32_t resolvedCount = 0;
    float errA = 0.0f;
    float errB = 0.0f;
    float maxGt = 0.0f;
    uint8_t exactOnly = 0;
  };
  constexpr size_t kMaxScratchCap = 524288;  // 4 MB cap
  struct PermScratch {
    std::vector<double> soaBuf;
    std::vector<double> transCentBuf;
    std::vector<Atom> atoms;
    std::vector<V3> pdAos, xtAos, xuAos;
    std::vector<double> gmAos, guAos;
    std::vector<int> ent;
    std::vector<int> copyToks;
    std::vector<int> copyLblToks;
    std::vector<int> lblDenseToks;
    std::vector<uint8_t> pairState;
    std::vector<uint8_t> pairCovered;
    std::vector<double> pairGx, pairGy, pairGz;
    std::vector<float> pairGxF, pairGyF, pairGzF;
    std::vector<PairMeta> pairMeta;
  };
  thread_local PermScratch scratch;

  std::vector<int> entLocal;
  std::vector<int>& ent = ((size_t)N <= kMaxScratchCap) ? scratch.ent : entLocal;
  ent.assign((size_t)N, 0);
  int numKinds = 0;
  std::vector<int> copyToksLocal;
  std::vector<int>& copyToks = ((size_t)N <= kMaxScratchCap) ? scratch.copyToks : copyToksLocal;
  copyToks.clear();
  std::vector<int> copyOff;
  std::vector<int> copyAsym;
  std::vector<int> copyKind;
  int numCopies = 0;
  if (N > 0 && m > 0) {
    struct TokOrd { int e, a, t; };
    std::vector<TokOrd> ord;
    ord.reserve((size_t)N);
    bool sorted = true;
    int lastPe = 0;
    bool haveLastPe = false, lastPeOk = false;
    for (int t = 0; t < N; ++t) {
      const int pe = P.ent[t];
      bool ok;
      if (haveLastPe && pe == lastPe) {
        ok = lastPeOk;
      } else {
        ok = (cropRawEntTab.get(detail::packPairKey(pe, 0)) >= 0);
        lastPe = pe;
        haveLastPe = true;
        lastPeOk = ok;
      }
      if (!ok) continue;
      const int pa = P.asym[t];
      if (!ord.empty()) {
        const auto& prev = ord.back();
        if (pe < prev.e || (pe == prev.e && pa < prev.a)) sorted = false;
      }
      ord.push_back({pe, pa, t});
    }
    if (!sorted) {
      std::sort(ord.begin(), ord.end(), [](const TokOrd& x, const TokOrd& y) {
        if (x.e != y.e) return x.e < y.e;
        if (x.a != y.a) return x.a < y.a;
        return x.t < y.t;
      });
    }

    const int nOrd = (int)ord.size();
    copyToks.resize((size_t)nOrd);
    std::vector<int> copyRawEnt;
    copyOff.reserve(64);
    copyRawEnt.reserve(64);
    copyAsym.reserve(64);
    copyOff.push_back(0);
    for (int i = 0; i < nOrd; ++i) {
      copyToks[i] = ord[i].t;
      if (i + 1 == nOrd || ord[i + 1].e != ord[i].e || ord[i + 1].a != ord[i].a) {
        copyRawEnt.push_back(ord[i].e);
        copyAsym.push_back(ord[i].a);
        copyOff.push_back(i + 1);
      }
    }
    numCopies = (int)copyRawEnt.size();
    copyKind.assign((size_t)numCopies, 0);
    const size_t namedTokens = D > 0 ? P.name.size() / D : 0;
    const std::string* namePtr = P.name.data();
    const int* molTokPtr = P.molTok.data();
    const int* riPtr = P.ri.data();

    // Detect contiguous copies with all tokens < namedTokens for fast memcmp + flat string loop.
    std::vector<uint8_t> copyContig((size_t)numCopies, 0);
    for (int c = 0; c < numCopies; ++c) {
      const int b = copyOff[c], e = copyOff[c + 1];
      if (b < e) {
        const int t0 = copyToks[b];
        if ((size_t)(t0 + (e - b)) <= namedTokens && copyToks[e - 1] == t0 + (e - b - 1)) {
          copyContig[c] = 1;
        }
      }
    }

    auto copyEq = [&](int c1, int c2) -> bool {
      const int b1 = copyOff[c1], e1 = copyOff[c1 + 1];
      const int b2 = copyOff[c2], e2 = copyOff[c2 + 1];
      if (e1 - b1 != e2 - b2) return false;
      const int len = e1 - b1;
      if (copyContig[c1] && copyContig[c2]) {
        const int t0 = copyToks[b1], u0 = copyToks[b2];
        if (std::memcmp(molTokPtr + t0, molTokPtr + u0, (size_t)len * sizeof(int)) != 0) return false;
        if (std::memcmp(riPtr + t0, riPtr + u0, (size_t)len * sizeof(int)) != 0) return false;
        const std::string* nt = namePtr + (size_t)t0 * D;
        const std::string* nu = namePtr + (size_t)u0 * D;
        const size_t nStr = (size_t)len * (size_t)D;
        for (size_t i = 0; i < nStr; ++i) {
          if (!detail::strEqFast(nt[i], nu[i])) return false;
        }
        return true;
      }
      for (int j = 0; j < len; ++j) {
        const int t = copyToks[b1 + j], u = copyToks[b2 + j];
        if (molTokPtr[t] != molTokPtr[u] || riPtr[t] != riPtr[u]) return false;
        if ((size_t)t >= namedTokens || (size_t)u >= namedTokens) {
          if (t != u) return false;
          continue;
        }
        const std::string* nt = namePtr + (size_t)t * D;
        const std::string* nu = namePtr + (size_t)u * D;
        for (int s = 0; s < D; ++s) {
          if (!detail::strEqFast(nt[s], nu[s])) return false;
        }
      }
      return true;
    };
    auto hashCopy = [&](int c) -> uint64_t {
      const int b = copyOff[c], e = copyOff[c + 1];
      uint64_t h = 14695981039346656037ULL ^ (uint64_t)(e - b);
      for (int j = b; j < e; ++j) {
        const int t = copyToks[j];
        const uint64_t hdr = detail::packPairKey(molTokPtr[t], riPtr[t]);
        h = (h ^ hdr) * 0xff51afd7ed558ccdULL;
        if ((size_t)t >= namedTokens) {
          h = (h ^ (0x9e3779b97f4a7c15ULL ^ (uint64_t)(uint32_t)t)) * 0xc4ceb9fe1a85ec53ULL;
        } else {
          const std::string* nt = namePtr + (size_t)t * D;
          uint64_t occ = 0;
          for (int s = 0; s < D; ++s) {
            if (!nt[s].empty()) {
              if (s < 64) occ |= (1ULL << s);
              else h = (h ^ (uint64_t)s) * 0xff51afd7ed558ccdULL;
              h = (h ^ detail::hashStr64(nt[s])) * 0xc4ceb9fe1a85ec53ULL;
            }
          }
          h = (h ^ occ) * 0xff51afd7ed558ccdULL;
        }
      }
      return detail::mix64(h);
    };

    std::vector<uint64_t> slotHash;
    std::vector<int> slotRep;
    std::vector<int> slotKind;
    std::vector<int> croppedCopies;

    // Process each raw entity group independently (copies with different P.ent can never share a kind).
    for (int gBegin = 0; gBegin < numCopies;) {
      int gEnd = gBegin + 1;
      while (gEnd < numCopies && copyRawEnt[gEnd] == copyRawEnt[gBegin]) ++gEnd;
      const int gCount = gEnd - gBegin;

      if (gCount == 1) {
        const int kind = ++numKinds;
        copyKind[gBegin] = kind;
        for (int j = copyOff[gBegin]; j < copyOff[gBegin + 1]; ++j) ent[copyToks[j]] = kind;
        gBegin = gEnd;
        continue;
      }

      // For spatial crops, uncropped copies cannot enter inLabel. If all cropped copies of this raw entity
      // share one layout (the common case), skip hashing/comparing uncropped copies while preserving exact kind order.
      if (spatial) {
        croppedCopies.clear();
        for (int c = gBegin; c < gEnd; ++c) {
          if (cropAsymTab.get(detail::packPairKey(copyAsym[c], 0)) >= 0) croppedCopies.push_back(c);
        }
        if (croppedCopies.empty()) {
          gBegin = gEnd;
          continue;
        }
        if (croppedCopies.size() == 1) {
          const int c = croppedCopies[0];
          const int kind = ++numKinds;
          copyKind[c] = kind;
          for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
          gBegin = gEnd;
          continue;
        }
        bool allSame = true;
        for (size_t i = 1; i < croppedCopies.size(); ++i) {
          if (!copyEq(croppedCopies[0], croppedCopies[i])) { allSame = false; break; }
        }
        if (allSame) {
          const int kind = ++numKinds;
          for (int c : croppedCopies) {
            copyKind[c] = kind;
            for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
          }
          gBegin = gEnd;
          continue;
        }
      }

      // Common fast path: compare copies directly against gBegin without hashing until a differing copy appears.
      const int kind0 = ++numKinds;
      copyKind[gBegin] = kind0;
      for (int j = copyOff[gBegin]; j < copyOff[gBegin + 1]; ++j) ent[copyToks[j]] = kind0;
      int firstDiff = gEnd;
      for (int c = gBegin + 1; c < gEnd; ++c) {
        if (copyEq(gBegin, c)) {
          copyKind[c] = kind0;
          for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind0;
        } else {
          firstDiff = c;
          break;
        }
      }
      if (firstDiff == gEnd) {
        gBegin = gEnd;
        continue;
      }

      size_t cap = 16;
      while (cap < (size_t)gCount * 2 + 8) cap <<= 1;
      const size_t mask = cap - 1;
      slotHash.assign(cap, 0);
      slotRep.assign(cap, -1);
      slotKind.assign(cap, 0);
      {
        const uint64_t h0 = hashCopy(gBegin);
        const size_t s0 = (size_t)h0 & mask;
        slotHash[s0] = h0;
        slotRep[s0] = gBegin;
        slotKind[s0] = kind0;
      }

      for (int c = firstDiff; c < gEnd; ++c) {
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
        copyKind[c] = kind;
        for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
      }
      gBegin = gEnd;
    }
  }

  // ---- the label (get_gt_full_complex_features): the crop's entities at the positions any copy holds
  struct KindPosDense { int minMt = 0, span = 0; uint32_t off = 0; bool dense = false; };
  std::vector<KindPosDense> kindPos((size_t)numKinds + 1);
  std::vector<uint8_t> kindPosMask;
  detail::FlatKeyTable posOfTab;
  bool anySparsePos = false;
  if (numKinds > 0 && m > 0) {
    std::vector<int> kMin((size_t)numKinds + 1, std::numeric_limits<int>::max());
    std::vector<int> kMax((size_t)numKinds + 1, std::numeric_limits<int>::min());
    std::vector<int> kCnt((size_t)numKinds + 1, 0);
    for (int k = 0; k < m; ++k) {
      const int t = keep[k], ek = ent[t], mt = P.molTok[t];
      if (ek <= 0) continue;
      if (mt < kMin[ek]) kMin[ek] = mt;
      if (mt > kMax[ek]) kMax[ek] = mt;
      ++kCnt[ek];
    }
    size_t totPos = 0;
    for (int ek = 1; ek <= numKinds; ++ek) {
      if (kCnt[ek] == 0) continue;
      const int64_t span = (int64_t)kMax[ek] - (int64_t)kMin[ek] + 1;
      if (span > 0 && span <= (int64_t)kCnt[ek] * 4 + 64 && totPos + (size_t)span <= (size_t)N * 4 + 4096) {
        kindPos[ek] = {kMin[ek], (int)span, (uint32_t)totPos, true};
        totPos += (size_t)span;
      } else {
        anySparsePos = true;
      }
    }
    if (totPos > 0) kindPosMask.assign(totPos, 0);
    if (anySparsePos) posOfTab.init((size_t)m);
    for (int k = 0; k < m; ++k) {
      const int t = keep[k], ek = ent[t], mt = P.molTok[t];
      if (ek <= 0) continue;
      const KindPosDense& kp = kindPos[ek];
      if (kp.dense) kindPosMask[kp.off + (uint32_t)(mt - kp.minMt)] = 1;
      else posOfTab.putIfAbsent(detail::packPairKey(ek, mt), 1);
    }
  }
  auto hasCropPos = [&](int ek, int mt) -> bool {
    const KindPosDense& kp = kindPos[ek];
    if (kp.dense) {
      const int64_t d = (int64_t)mt - (int64_t)kp.minMt;
      return d >= 0 && d < (int64_t)kp.span && kindPosMask[kp.off + (uint32_t)d] != 0;
    }
    return anySparsePos && posOfTab.get(detail::packPairKey(ek, mt)) >= 0;
  };

  struct LabelMolInfo { int asym, ent, resolvedCount, copyIdx, minMt, maxMt, cntMt; };
  std::vector<LabelMolInfo> labelMols;
  struct LabelDense {
    int minMt = 0;
    int span = 0;
    uint32_t off = 0;
    bool dense = false;
  };
  std::vector<LabelDense> lblDense;
  std::vector<int> lblDenseToksLocal;
  std::vector<int>& lblDenseToks = ((size_t)N * 4 + 4096 <= kMaxScratchCap) ? scratch.lblDenseToks : lblDenseToksLocal;
  lblDenseToks.clear();
  detail::FlatKeyTable asymToLabelGi;
  detail::FlatKeyTable labelTokTab;
  bool useLabelTokTab = false;

  // Fast copy-grouped label construction when every active copy has a distinct asym ID (the 99.99% case);
  // falls back to ascending-token scan if a single asym spans multiple raw entities.
  bool uniqueCopyAsym = (numCopies > 0);
  if (uniqueCopyAsym) {
    detail::FlatKeyTable seenCopyAsym;
    seenCopyAsym.init((size_t)numCopies);
    for (int c = 0; c < numCopies; ++c) {
      if (copyKind[c] == 0) continue;
      if (spatial && cropAsymTab.get(detail::packPairKey(copyAsym[c], 0)) < 0) {
        copyKind[c] = 0;
        continue;
      }
      const uint64_t ak = detail::packPairKey(copyAsym[c], 0);
      if (seenCopyAsym.get(ak) >= 0) { uniqueCopyAsym = false; break; }
      seenCopyAsym.putOverwrite(ak, c);
    }
  }

  std::vector<int> copyLblToksLocal;
  std::vector<int>& copyLblToks = ((size_t)N <= kMaxScratchCap) ? scratch.copyLblToks : copyLblToksLocal;
  copyLblToks.clear();
  std::vector<uint32_t> copyLblOff;
  std::vector<uint32_t> copyLblEnd;
  std::vector<char> inLabelFallback;
  if (uniqueCopyAsym) {
    copyLblToks.reserve((size_t)copyToks.size());
    copyLblOff.assign((size_t)numCopies, 0);
    copyLblEnd.assign((size_t)numCopies, 0);
    labelMols.reserve((size_t)numCopies);
    const int* mtPtr = P.molTok.data();
    for (int c = 0; c < numCopies; ++c) {
      const int ek = copyKind[c];
      if (ek == 0) continue;
      const KindPosDense& kp = kindPos[ek];
      const int b = copyOff[c], e = copyOff[c + 1];
      const uint32_t lStart = (uint32_t)copyLblToks.size();
      int minMt = std::numeric_limits<int>::max();
      int maxMt = std::numeric_limits<int>::min();
      int resCnt = 0;
      if (kp.dense) {
        const int kpMin = kp.minMt, kpSpan = kp.span;
        const uint8_t* kpMask = kindPosMask.data() + kp.off;
        for (int j = b; j < e; ++j) {
          const int t = copyToks[j];
          const int mt = mtPtr[t];
          const int64_t d = (int64_t)mt - (int64_t)kpMin;
          if (d < 0 || d >= (int64_t)kpSpan || !kpMask[(size_t)d]) continue;
          copyLblToks.push_back(t);
          if (mt < minMt) minMt = mt;
          if (mt > maxMt) maxMt = mt;
          if (gtResolved(t)) ++resCnt;
        }
      } else {
        for (int j = b; j < e; ++j) {
          const int t = copyToks[j];
          const int mt = mtPtr[t];
          if (!hasCropPos(ek, mt)) continue;
          copyLblToks.push_back(t);
          if (mt < minMt) minMt = mt;
          if (mt > maxMt) maxMt = mt;
          if (gtResolved(t)) ++resCnt;
        }
      }
      const uint32_t lEnd = (uint32_t)copyLblToks.size();
      if (lEnd > lStart) {
        copyLblOff[c] = lStart;
        copyLblEnd[c] = lEnd;
        labelMols.push_back({copyAsym[c], ek, resCnt, c, minMt, maxMt, (int)(lEnd - lStart)});
      }
    }
  } else if (N > 0 && m > 0) {
    inLabelFallback.assign((size_t)N, 0);
    int labelTokCount = 0;
    for (int t = 0; t < N; ++t) {
      if (ent[t] == 0) continue;
      if (!hasCropPos(ent[t], P.molTok[t])) continue;
      if (spatial && cropAsymTab.get(detail::packPairKey(P.asym[t], 0)) < 0) continue;
      inLabelFallback[t] = 1;
      ++labelTokCount;
    }
    detail::FlatKeyTable rawLabelAsymTab;
    rawLabelAsymTab.init((size_t)labelTokCount);
    for (int t = 0; t < N; ++t) {
      if (!inLabelFallback[t]) continue;
      const uint64_t ak = detail::packPairKey(P.asym[t], 0);
      int idx = rawLabelAsymTab.get(ak);
      const int mt = P.molTok[t];
      if (idx < 0) {
        idx = (int)labelMols.size();
        rawLabelAsymTab.putOverwrite(ak, idx);
        labelMols.push_back({P.asym[t], ent[t], 0, -1, mt, mt, 0});
      } else {
        labelMols[idx].ent = ent[t];  // match entOfAsym[P.asym[t]] = ent[t]
        if (mt < labelMols[idx].minMt) labelMols[idx].minMt = mt;
        if (mt > labelMols[idx].maxMt) labelMols[idx].maxMt = mt;
      }
      ++labelMols[idx].cntMt;
      if (gtResolved(t)) ++labelMols[idx].resolvedCount;
    }
  }

  std::sort(labelMols.begin(), labelMols.end(), [](const LabelMolInfo& x, const LabelMolInfo& y) {
    return x.asym < y.asym;
  });
  const int numLabelMols = (int)labelMols.size();
  std::vector<std::vector<int>> labelEntAsyms((size_t)numKinds + 1);
  std::vector<std::vector<int>> labelEntGi((size_t)numKinds + 1);
  std::vector<char> labelEntHas4Resolved((size_t)numKinds + 1, 0);
  int numNonEmptyLabelEnts = 0;
  for (int gi = 0; gi < numLabelMols; ++gi) {
    const int e = labelMols[gi].ent;
    if (labelEntAsyms[e].empty()) ++numNonEmptyLabelEnts;
    labelEntAsyms[e].push_back(labelMols[gi].asym);
    labelEntGi[e].push_back(gi);
    if (labelMols[gi].resolvedCount >= 4) labelEntHas4Resolved[e] = 1;
  }

  // ---- the predicted molecules: their centre tokens in order
  struct PredMolInfo {
    int asym = 0;
    int ent = 0;
    std::vector<int> repK;
    std::vector<int> molToks;
    std::vector<int> allMolToks;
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
    predMols[pi].allMolToks.push_back(P.molTok[t]);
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
  std::vector<int> predAsyms((size_t)numPredMols);
  std::vector<std::vector<int>> pdEntMolIdx((size_t)numKinds + 1);
  for (int pi = 0; pi < numPredMols; ++pi) {
    predAsyms[pi] = predMols[pi].asym;
    pdEntMolIdx[predMols[pi].ent].push_back(pi);
  }

  std::vector<int> bestTruth((size_t)numPredMols);
  for (int pi = 0; pi < numPredMols; ++pi) bestTruth[pi] = predMols[pi].asym;
  bool bestIsIdentity = true;

  R.symmetric = numNonEmptyLabelEnts != numLabelMols;
  auto lookupLabelEnc = [&](int gi, int g, int mt) -> int {
    const LabelDense& ld = lblDense[gi];
    if (ld.dense) {
      const int64_t d = (int64_t)mt - (int64_t)ld.minMt;
      return (d >= 0 && d < (int64_t)ld.span) ? lblDenseToks[ld.off + (uint32_t)d] : -1;
    }
    const int u = useLabelTokTab ? labelTokTab.get(detail::packPairKey(g, mt)) : -1;
    if (u < 0) return -1;
    return gtResolved(u) ? u : (-u - 2);
  };

  if (R.symmetric) {
    // Build dense per-labelMol O(1) molTok -> encoded token table (and fallback hash table ONLY if non-dense):
    //   -1      : missing
    //   u >= 0  : token u exists AND gtResolved(u) == true
    //   <= -2   : token u = -enc - 2 exists AND gtResolved(u) == false
    lblDense.resize((size_t)numLabelMols);
    asymToLabelGi.init((size_t)numLabelMols);
    size_t totalDense = 0;
    size_t nonDenseToks = 0;
    for (int gi = 0; gi < numLabelMols; ++gi) {
      asymToLabelGi.putOverwrite(detail::packPairKey(labelMols[gi].asym, 0), gi);
      if (labelMols[gi].cntMt > 0) {
        const int64_t span = (int64_t)labelMols[gi].maxMt - (int64_t)labelMols[gi].minMt + 1;
        if (span > 0 && span <= (int64_t)labelMols[gi].cntMt * 4 + 64 && totalDense + (size_t)span <= (size_t)N * 4 + 4096) {
          lblDense[gi] = {labelMols[gi].minMt, (int)span, (uint32_t)totalDense, true};
          totalDense += (size_t)span;
        } else {
          nonDenseToks += (size_t)labelMols[gi].cntMt;
        }
      }
    }
    lblDenseToks.assign(totalDense, -1);
    if (nonDenseToks > 0) {
      useLabelTokTab = true;
      labelTokTab.init(nonDenseToks);
    }
    if (uniqueCopyAsym) {
      const int* mtPtr = P.molTok.data();
      for (int gi = 0; gi < numLabelMols; ++gi) {
        const int c = labelMols[gi].copyIdx;
        const uint32_t lStart = copyLblOff[c], lEnd = copyLblEnd[c];
        if (lblDense[gi].dense) {
          int* dst = lblDenseToks.data() + lblDense[gi].off;
          const int minMt = lblDense[gi].minMt;
          for (uint32_t j = lStart; j < lEnd; ++j) {
            const int t = copyLblToks[j];
            dst[(uint32_t)(mtPtr[t] - minMt)] = gtResolved(t) ? t : (-t - 2);
          }
        } else {
          const int g = labelMols[gi].asym;
          for (uint32_t j = lStart; j < lEnd; ++j) {
            const int t = copyLblToks[j];
            labelTokTab.putOverwrite(detail::packPairKey(g, mtPtr[t]), t);
          }
        }
      }
    } else {
      for (int t = 0; t < N; ++t) {
        if (!inLabelFallback[t]) continue;
        const int gi = asymToLabelGi.get(detail::packPairKey(P.asym[t], 0));
        if (lblDense[gi].dense) {
          lblDenseToks[lblDense[gi].off + (uint32_t)(P.molTok[t] - lblDense[gi].minMt)] = gtResolved(t) ? t : (-t - 2);
        } else {
          labelTokTab.putOverwrite(detail::packPairKey(P.asym[t], P.molTok[t]), t);
        }
      }
    }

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
      if (longestPi.empty()) throw std::runtime_error("no anchor");
      const int chosenIdx = choice((int)longestPi.size());
      if (chosenIdx < 0 || chosenIdx >= (int)longestPi.size()) throw std::out_of_range("anchor choice");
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

      // Pre-resolve BondGraph node indices for pred and label molecules (zero hash lookups inside ga loop).
      std::vector<int> predBondNode((size_t)numPredMols, -1);
      std::vector<int> labelBondNode((size_t)numLabelMols, -1);
      std::vector<int> bondNodeToLabelGi;
      std::vector<int> bondNodeToCopyIdx;
      if (!bonds.empty()) {
        for (int pi = 0; pi < numPredMols; ++pi) predBondNode[pi] = bonds.nodeOf(predMols[pi].asym);
        bondNodeToLabelGi.assign((size_t)bonds.numNodes, -1);
        bondNodeToCopyIdx.assign((size_t)bonds.numNodes, -1);
        for (int gi = 0; gi < numLabelMols; ++gi) {
          const int bn = bonds.nodeOf(labelMols[gi].asym);
          labelBondNode[gi] = bn;
          if (bn >= 0) bondNodeToLabelGi[bn] = gi;
        }
        for (int e = 1; e <= numKinds; ++e) {
          const auto& gis = labelEntGi[e];
          for (size_t c = 0; c < gis.size(); ++c) {
            const int bn = labelBondNode[gis[c]];
            if (bn >= 0) bondNodeToCopyIdx[bn] = (int)c;
          }
        }
      }
      // Check if labelEntGi[e] is a contiguous range [gi0, gi0 + nEntC) for direct SIMD copyUsedInf loads.
      std::vector<uint8_t> entGiContig((size_t)numKinds + 1, 0);
      for (int e = 1; e <= numKinds; ++e) {
        const auto& gis = labelEntGi[e];
        if (!gis.empty()) {
          bool ok = true;
          const int g0 = gis[0];
          for (size_t c = 1; c < gis.size(); ++c) {
            if (gis[c] != g0 + (int)c) { ok = false; break; }
          }
          entGiContig[e] = ok ? 1 : 0;
        }
      }
      // For each predMol, check if every copy of its entity shares its static bond signature & self-link.
      std::vector<uint8_t> piUniformBondSig((size_t)numPredMols, 1);
      if (!bonds.empty()) {
        for (int pi = 0; pi < numPredMols; ++pi) {
          const int na = predBondNode[pi];
          const auto& gis = labelEntGi[predMols[pi].ent];
          bool ok = true;
          for (int gi : gis) {
            if (!bonds.compatibleNodes(na, labelBondNode[gi], nullptr, nullptr)) { ok = false; break; }
          }
          piUniformBondSig[pi] = ok ? 1 : 0;
        }
      }

      // Precompute all-centres mean per predicted molecule (reused when all crop tokens of pi are resolved in g).
      std::vector<V3> predAllMean((size_t)numPredMols, {0, 0, 0});
      std::vector<double> predAllMaxAbs((size_t)numPredMols, 0.0);
      std::vector<uint8_t> predAllBad((size_t)numPredMols, 0);
      for (int pi = 0; pi < numPredMols; ++pi) {
        const auto& pdC = predMols[pi].centres;
        const size_t L = pdC.size();
        if (L == 0) continue;
        double s0 = 0, s1 = 0, s2 = 0;
        bool bad = false;
        for (size_t i = 0; i < L; ++i) {
          const double x = pdC[i][0], y = pdC[i][1], z = pdC[i][2];
          s0 += x; s1 += y; s2 += z;
          const double a = std::max(std::fabs(x), std::max(std::fabs(y), std::fabs(z)));
          if (!(a <= 1e140)) bad = true;
        }
        predAllMean[pi] = {s0 / (double)L, s1 / (double)L, s2 / (double)L};
        const double ma = std::max(std::fabs(predAllMean[pi][0]),
                                   std::max(std::fabs(predAllMean[pi][1]), std::fabs(predAllMean[pi][2])));
        if (!(ma <= 1e140)) bad = true;
        predAllMaxAbs[pi] = ma;
        predAllBad[pi] = bad ? 1 : 0;
      }

      // SoA lazy memoized (predMolIdx, entityCopyIdx) -> raw GT centroid (L1-resident contiguous arrays).
      std::vector<uint32_t> pairOff((size_t)numPredMols + 1, 0);
      int maxLabelEntCopies = 0;
      for (int pi = 0; pi < numPredMols; ++pi) {
        const int nC = (int)labelEntAsyms[predMols[pi].ent].size();
        if (nC > maxLabelEntCopies) maxLabelEntCopies = nC;
        pairOff[pi + 1] = pairOff[pi] + (uint32_t)nC;
      }
      bool useF32Prefilter = false;
#if defined(PXPERM_X86_RUNTIME_SIMD)
      useF32Prefilter = (detail::simdLevel() >= 1 && maxLabelEntCopies >= 8);
#endif
      const size_t totPairs = pairOff[numPredMols];
      // state: 0=uninit, 1=all-resolved & finite (uses predAllMean[pi]), 2=missing labelTok, 3=partial or exactOnly
      const bool usePairTls = (totPairs <= 65536);
      std::vector<uint8_t> pairStateLocal, pairCoveredLocal;
      std::vector<double> pairGxLocal, pairGyLocal, pairGzLocal;
      std::vector<float> pairGxFLocal, pairGyFLocal, pairGzFLocal;
      std::vector<PairMeta> pairMetaLocal;
      std::vector<uint8_t>& pairState = usePairTls ? scratch.pairState : pairStateLocal;
      std::vector<uint8_t>& pairCovered = usePairTls ? scratch.pairCovered : pairCoveredLocal;
      std::vector<double>& pairGx = usePairTls ? scratch.pairGx : pairGxLocal;
      std::vector<double>& pairGy = usePairTls ? scratch.pairGy : pairGyLocal;
      std::vector<double>& pairGz = usePairTls ? scratch.pairGz : pairGzLocal;
      std::vector<float>& pairGxF = usePairTls ? scratch.pairGxF : pairGxFLocal;
      std::vector<float>& pairGyF = usePairTls ? scratch.pairGyF : pairGyFLocal;
      std::vector<float>& pairGzF = usePairTls ? scratch.pairGzF : pairGzFLocal;
      std::vector<PairMeta>& pairMeta = usePairTls ? scratch.pairMeta : pairMetaLocal;
      pairState.assign(totPairs, 0);
      pairCovered.assign(totPairs, 0);
      pairGx.resize(totPairs);
      pairGy.resize(totPairs);
      pairGz.resize(totPairs);
      if (useF32Prefilter) {
        pairGxF.resize(totPairs);
        pairGyF.resize(totPairs);
        pairGzF.resize(totPairs);
      }
      pairMeta.resize(totPairs);
      // Fast per-pi summary once every copy of predMols[pi].ent is initialized in state 1.
      std::vector<uint8_t> piFastReady((size_t)numPredMols, 0);  // 0=unknown, 1=all copies state==1, 2=mixed
      std::vector<float> piMaxErrA((size_t)numPredMols, 0.0f);
      std::vector<float> piMaxErrB((size_t)numPredMols, 0.0f);
      std::vector<float> piMaxGt((size_t)numPredMols, 0.0f);
      const double* pxtPtr0 = P.xt.data();
      const int* pCentrePtr = P.centre.data();

      auto finishPairMeta = [&](int pi, int copyIdx, int gi, int g, uint32_t idx,
                                double rawGc0, double rawGc1, double rawGc2,
                                double maxGt, bool bad, int cnt, bool allRes) -> uint8_t {
        PairMeta& pm = pairMeta[idx];
        pm.resolvedCount = cnt;
        pm.errA = 0.0f;
        pm.errB = 0.0f;
        pm.maxGt = (maxGt <= 1e30) ? (float)maxGt : 1e30f;
        if (cnt > 0) {
          const double invC = 1.0 / (double)cnt;
          const double gxm = rawGc0 * invC, gym = rawGc1 * invC, gzm = rawGc2 * invC;
          pairGx[idx] = gxm; pairGy[idx] = gym; pairGz[idx] = gzm;
          if (useF32Prefilter) { pairGxF[idx] = (float)gxm; pairGyF[idx] = (float)gym; pairGzF[idx] = (float)gzm; }
          double maxPc = 0.0;
          if (allRes) {
            pm.pcMean = predAllMean[pi];
            maxPc = predAllMaxAbs[pi];
            if (predAllBad[pi]) bad = true;
          } else {
            const auto& mts = predMols[pi].molToks;
            const auto& pdC = predMols[pi].centres;
            double pc0 = 0, pc1 = 0, pc2 = 0;
            for (size_t i = 0; i < mts.size(); ++i) {
              if (lookupLabelEnc(gi, g, mts[i]) >= 0) {
                const double py0 = pdC[i][0], py1 = pdC[i][1], py2 = pdC[i][2];
                pc0 += py0; pc1 += py1; pc2 += py2;
                const double ap = std::max(std::fabs(py0), std::max(std::fabs(py1), std::fabs(py2)));
                if (!(ap <= 1e140)) bad = true;
              }
            }
            pm.pcMean = {pc0 / cnt, pc1 / cnt, pc2 / cnt};
            maxPc = std::max(std::fabs(pm.pcMean[0]), std::max(std::fabs(pm.pcMean[1]), std::fabs(pm.pcMean[2])));
          }
          const double maxRg = std::max(std::fabs(gxm), std::max(std::fabs(gym), std::fabs(gzm)));
          if (!(maxPc <= 1e140) || !(maxRg <= 1e140)) bad = true;
          const double ea = (4.0 * cnt + 32.0) * 1e-15 * 1.05;
          const double eb = ea * (3.0 * maxGt + maxPc + 1.0) * 1.05;
          if (!(ea <= 1e30) || !(eb <= 1e30)) bad = true;
          else {
            pm.errA = (float)ea;
            pm.errB = (float)eb;
          }
        }
        (void)copyIdx;
        pm.exactOnly = bad ? 1 : 0;
        const uint8_t st = (allRes && cnt > 0 && !bad) ? 1 : 3;
        pairState[idx] = st;
        return st;
      };

      auto initPairNoThrow = [&](int pi, int copyIdx) -> uint8_t {
        const uint32_t idx = pairOff[pi] + (uint32_t)copyIdx;
        uint8_t st = pairState[idx];
        if (st != 0) return st;
        const int e = predMols[pi].ent;
        const int g = labelEntAsyms[e][copyIdx];
        const int gi = labelEntGi[e][copyIdx];
        const auto& mts = predMols[pi].molToks;
        const size_t nMts = mts.size();
        const int* mtsP = mts.data();
        double rawGc0 = 0, rawGc1 = 0, rawGc2 = 0;
        double maxGt = 0.0;
        bool bad = false;
        int cnt = 0;
        const LabelDense& ld = lblDense[gi];
        bool allRes = true;
        if (ld.dense) {
          const int minMt = ld.minMt, span = ld.span;
          const int* dToks = lblDenseToks.data() + ld.off;
          for (size_t i = 0; i < nMts; ++i) {
            const int64_t d = (int64_t)mtsP[i] - (int64_t)minMt;
            const int enc = (d >= 0 && d < (int64_t)span) ? dToks[(size_t)d] : -1;
            if (enc == -1) { pairState[idx] = 2; return 2; }
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              const double gx0 = pxtPtr0[slot * 3 + 0];
              const double gx1 = pxtPtr0[slot * 3 + 1];
              const double gx2 = pxtPtr0[slot * 3 + 2];
              rawGc0 += gx0; rawGc1 += gx1; rawGc2 += gx2;
              const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
              if (!(ag <= 1e140)) bad = true;
              if (ag > maxGt) maxGt = ag;
              ++cnt;
            } else {
              allRes = false;
            }
          }
        } else {
          for (size_t i = 0; i < nMts; ++i) {
            const int enc = lookupLabelEnc(gi, g, mtsP[i]);
            if (enc == -1) { pairState[idx] = 2; return 2; }
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              const double gx0 = pxtPtr0[slot * 3 + 0];
              const double gx1 = pxtPtr0[slot * 3 + 1];
              const double gx2 = pxtPtr0[slot * 3 + 2];
              rawGc0 += gx0; rawGc1 += gx1; rawGc2 += gx2;
              const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
              if (!(ag <= 1e140)) bad = true;
              if (ag > maxGt) maxGt = ag;
              ++cnt;
            } else {
              allRes = false;
            }
          }
        }
        return finishPairMeta(pi, copyIdx, gi, g, idx, rawGc0, rawGc1, rawGc2, maxGt, bad, cnt, allRes);
      };

      auto initPair = [&](int pi, int copyIdx) -> uint8_t {
        const uint8_t st = initPairNoThrow(pi, copyIdx);
        if (st == 2) throw std::out_of_range("labelTok");
        return st;
      };

      std::vector<double> copyCentX, copyCentY, copyCentZ;
      std::vector<uint8_t> copyCentTag;
      std::vector<int> promElig;
      std::vector<uint8_t> promAll1;
      std::vector<float> promMea, promMeb, promMgt;

      auto tryPromotePi = [&](int pi) {
        if (piFastReady[pi] != 0) return;
        const int e = predMols[pi].ent;
        const int nEntC = (int)labelEntAsyms[e].size();
        const auto& entPis = pdEntMolIdx[e];
        if (entPis.size() >= 2 && nEntC >= 4) {
          // Copy-outer L1 entity promotion: unpack each copy's centres once into L1 and populate all predMols of e.
          promElig.clear();
          for (int pj : entPis) {
            if (piFastReady[pj] == 0) promElig.push_back(pj);
          }
          if (promElig.size() >= 2) {
            const size_t ne = promElig.size();
            promAll1.assign(ne, 1);
            promMea.assign(ne, 0.0f);
            promMeb.assign(ne, 0.0f);
            promMgt.assign(ne, 0.0f);
            std::vector<int> promMinMt(ne, 0), promMaxMt(ne, -1);
            std::vector<double> promInvCnt(ne, 0.0), promEaD(ne, 0.0);
            std::vector<uint8_t> promBad(ne, 0);
            for (size_t k = 0; k < ne; ++k) {
              const int pj = promElig[k];
              const auto& mts = predMols[pj].molToks;
              if (mts.empty() || predAllBad[pj]) {
                promBad[k] = 1;
              } else {
                int lo = mts[0], hi = mts[0];
                for (size_t i = 1; i < mts.size(); ++i) {
                  if (mts[i] < lo) lo = mts[i];
                  if (mts[i] > hi) hi = mts[i];
                }
                promMinMt[k] = lo;
                promMaxMt[k] = hi;
                promInvCnt[k] = 1.0 / (double)mts.size();
                promEaD[k] = (4.0 * (double)mts.size() + 32.0) * 1e-15 * 1.05;
                if (!(promEaD[k] <= 1e30)) promBad[k] = 1;
              }
            }
            const auto& entGis = labelEntGi[e];
            const auto& entAsyms = labelEntAsyms[e];

            // Transposed SIMD entity promotion when all copies share uniform dense resolved layout:
            // unpacks cent[d * rowStride + c] once (L2-resident), then loops pj OUTER / c INNER with
            // unit-stride AVX-512F/AVX2 loads+stores and skips 48B/pair pairMeta writes completely.
            const LabelDense& ld0 = lblDense[entGis[0]];
            bool wantTransposed = false;
#if defined(PXPERM_X86_RUNTIME_SIMD)
            wantTransposed = (detail::simdLevel() >= 1 && nEntC >= 8);
#endif
            bool uniformDense = wantTransposed && ld0.dense && ld0.span > 0 && ld0.span <= 8192;
            const int uMinMt = ld0.minMt, uSpan = ld0.span;
            const size_t rowStride = ((size_t)nEntC + 7) & ~(size_t)7;
            const size_t planeSz = (size_t)uSpan * rowStride;
            if (uniformDense && (planeSz * 3 > kMaxScratchCap || (size_t)uSpan * (size_t)nEntC > 65536)) {
              uniformDense = false;
            }
            for (int c = 1; c < nEntC && uniformDense; ++c) {
              const LabelDense& ldc = lblDense[entGis[c]];
              if (!ldc.dense || ldc.minMt != uMinMt || ldc.span != uSpan) uniformDense = false;
            }
            if (uniformDense) {
              scratch.transCentBuf.resize(planeSz * 3);
              double* tcX = scratch.transCentBuf.data();
              double* tcY = tcX + planeSz;
              double* tcZ = tcY + planeSz;
              double entMaxGt = 0.0;
              bool allCopiesClean = true;
              for (int c = 0; c < nEntC && allCopiesClean; ++c) {
                const int* dToks = lblDenseToks.data() + lblDense[entGis[c]].off;
                for (int d = 0; d < uSpan; ++d) {
                  const int enc = dToks[d];
                  if (enc < 0) { allCopiesClean = false; break; }
                  const size_t slot = (size_t)pCentrePtr[enc];
                  const double gx0 = pxtPtr0[slot * 3 + 0];
                  const double gx1 = pxtPtr0[slot * 3 + 1];
                  const double gx2 = pxtPtr0[slot * 3 + 2];
                  const size_t pos = (size_t)d * rowStride + (size_t)c;
                  tcX[pos] = gx0; tcY[pos] = gx1; tcZ[pos] = gx2;
                  const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
                  if (!(ag <= 1e140)) { allCopiesClean = false; break; }
                  if (ag > entMaxGt) entMaxGt = ag;
                }
              }
              if (allCopiesClean) {
                const int uMaxLim = uMinMt + uSpan;
                const float entMaxGtF = (entMaxGt <= 1e30) ? (float)entMaxGt : 1e30f;
#if defined(PXPERM_X86_RUNTIME_SIMD)
                const int tsl = detail::simdLevel();
#endif
                for (size_t k = 0; k < ne; ++k) {
                  const int pj = promElig[k];
                  const uint32_t pOff = pairOff[pj];
                  const auto& mts = predMols[pj].molToks;
                  const size_t nMts = mts.size();
                  const double ea = promEaD[k];
                  const double eb = ea * (3.0 * entMaxGt + predAllMaxAbs[pj] + 1.0) * 1.05;
                  if (!promBad[k] && nMts > 0 && promMinMt[k] >= uMinMt && promMaxMt[k] < uMaxLim && eb <= 1e30) {
                    const int* mtsP = mts.data();
                    const double invC = promInvCnt[k];
                    double* oGx = pairGx.data() + pOff;
                    double* oGy = pairGy.data() + pOff;
                    double* oGz = pairGz.data() + pOff;
                    float* oGxF = pairGxF.data() + pOff;
                    float* oGyF = pairGyF.data() + pOff;
                    float* oGzF = pairGzF.data() + pOff;
#if defined(PXPERM_X86_RUNTIME_SIMD)
                    if (tsl >= 2 && nEntC >= 8) {
                      detail::sumCentroidsTransposedAvx512(tcX, tcY, tcZ, nEntC, rowStride, mtsP, nMts, uMinMt, invC,
                                                           oGx, oGy, oGz, oGxF, oGyF, oGzF);
                    } else if (tsl >= 1 && nEntC >= 4) {
                      detail::sumCentroidsTransposedAvx2(tcX, tcY, tcZ, nEntC, rowStride, mtsP, nMts, uMinMt, invC,
                                                         oGx, oGy, oGz, oGxF, oGyF, oGzF);
                    } else
#endif
                    {
                      for (int c = 0; c < nEntC; ++c) {
                        double sx = 0, sy = 0, sz = 0;
                        for (size_t i = 0; i < nMts; ++i) {
                          const size_t pos = (size_t)(mtsP[i] - uMinMt) * rowStride + (size_t)c;
                          sx += tcX[pos]; sy += tcY[pos]; sz += tcZ[pos];
                        }
                        const double gx = sx * invC, gy = sy * invC, gz = sz * invC;
                        oGx[c] = gx; oGy[c] = gy; oGz[c] = gz;
                        oGxF[c] = (float)gx; oGyF[c] = (float)gy; oGzF[c] = (float)gz;
                      }
                    }
                    std::memset(pairState.data() + pOff, 1, (size_t)nEntC);
                    piFastReady[pj] = 1;
                    piMaxErrA[pj] = (float)ea;
                    piMaxErrB[pj] = (float)eb;
                    piMaxGt[pj] = entMaxGtF;
                  } else {
                    bool all1 = true;
                    float mea = 0.0f, meb = 0.0f, mgt = 0.0f;
                    for (int c = 0; c < nEntC; ++c) {
                      const uint8_t st = initPairNoThrow(pj, c);
                      if (st != 1) { all1 = false; break; }
                      const PairMeta& pm = pairMeta[pOff + (uint32_t)c];
                      if (pm.errA > mea) mea = pm.errA;
                      if (pm.errB > meb) meb = pm.errB;
                      if (pm.maxGt > mgt) mgt = pm.maxGt;
                    }
                    if (all1) {
                      piFastReady[pj] = 1;
                      piMaxErrA[pj] = mea;
                      piMaxErrB[pj] = meb;
                      piMaxGt[pj] = mgt;
                    } else {
                      piFastReady[pj] = 2;
                    }
                  }
                }
                return;
              }
            }

            for (int c = 0; c < nEntC; ++c) {
              const int gi = entGis[c];
              const int g = entAsyms[c];
              const LabelDense& ld = lblDense[gi];
              const bool useL1 = ld.dense && ld.span > 0 && ld.span <= 65536;
              if (useL1) {
                const int span = ld.span;
                copyCentX.resize((size_t)span);
                copyCentY.resize((size_t)span);
                copyCentZ.resize((size_t)span);
                copyCentTag.resize((size_t)span);
                const int* dToks = lblDenseToks.data() + ld.off;
                double* cxP = copyCentX.data();
                double* cyP = copyCentY.data();
                double* czP = copyCentZ.data();
                uint8_t* ctP = copyCentTag.data();
                bool copyAllRes = true;
                bool copyBad = false;
                double copyMaxGt = 0.0;
                for (int d = 0; d < span; ++d) {
                  const int enc = dToks[d];
                  if (enc >= 0) {
                    const size_t slot = (size_t)pCentrePtr[enc];
                    const double gx0 = pxtPtr0[slot * 3 + 0];
                    const double gx1 = pxtPtr0[slot * 3 + 1];
                    const double gx2 = pxtPtr0[slot * 3 + 2];
                    cxP[d] = gx0; cyP[d] = gx1; czP[d] = gx2;
                    ctP[d] = 2;
                    const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
                    if (!(ag <= 1e140)) copyBad = true;
                    if (ag > copyMaxGt) copyMaxGt = ag;
                  } else {
                    copyAllRes = false;
                    ctP[d] = (enc == -1) ? 0 : 1;
                  }
                }
                const int minMt = ld.minMt;
                const int maxMtLim = minMt + span;
                const float copyMaxGtF = (copyMaxGt <= 1e30) ? (float)copyMaxGt : 1e30f;
                for (size_t k = 0; k < ne; ++k) {
                  if (!promAll1[k]) continue;
                  const int pj = promElig[k];
                  const uint32_t idx = pairOff[pj] + (uint32_t)c;
                  uint8_t st = pairState[idx];
                  if (st == 0) {
                    const auto& mts = predMols[pj].molToks;
                    const size_t nMts = mts.size();
                    const int* mtsP = mts.data();
                    if (copyAllRes && !copyBad && !promBad[k] &&
                        promMinMt[k] >= minMt && promMaxMt[k] < maxMtLim) {
                      const double ea = promEaD[k];
                      const double eb = ea * (3.0 * copyMaxGt + predAllMaxAbs[pj] + 1.0) * 1.05;
                      if (eb <= 1e30) {
                        double rawGc0 = 0, rawGc1 = 0, rawGc2 = 0;
                        for (size_t i = 0; i < nMts; ++i) {
                          const size_t d = (size_t)(mtsP[i] - minMt);
                          rawGc0 += cxP[d];
                          rawGc1 += cyP[d];
                          rawGc2 += czP[d];
                        }
                        const double invC = promInvCnt[k];
                        const double gxm = rawGc0 * invC, gym = rawGc1 * invC, gzm = rawGc2 * invC;
                        pairGx[idx] = gxm; pairGy[idx] = gym; pairGz[idx] = gzm;
                        if (useF32Prefilter) { pairGxF[idx] = (float)gxm; pairGyF[idx] = (float)gym; pairGzF[idx] = (float)gzm; }
                        PairMeta& pm = pairMeta[idx];
                        pm.pcMean = predAllMean[pj];
                        pm.resolvedCount = (int32_t)nMts;
                        pm.errA = (float)ea;
                        pm.errB = (float)eb;
                        pm.maxGt = copyMaxGtF;
                        pm.exactOnly = 0;
                        pairState[idx] = 1;
                        st = 1;
                        if (pm.errA > promMea[k]) promMea[k] = pm.errA;
                        if (pm.errB > promMeb[k]) promMeb[k] = pm.errB;
                        if (pm.maxGt > promMgt[k]) promMgt[k] = pm.maxGt;
                        continue;
                      }
                    }
                    double rawGc0 = 0, rawGc1 = 0, rawGc2 = 0, maxGt = 0.0;
                    bool bad = false, allRes = true, missing = false;
                    int cnt = 0;
                    for (size_t i = 0; i < nMts; ++i) {
                      const int64_t d = (int64_t)mtsP[i] - (int64_t)minMt;
                      const uint8_t tag = (d >= 0 && d < (int64_t)span) ? ctP[(size_t)d] : 0;
                      if (tag == 0) { pairState[idx] = 2; missing = true; break; }
                      if (tag == 2) {
                        const double gx0 = cxP[(size_t)d], gx1 = cyP[(size_t)d], gx2 = czP[(size_t)d];
                        rawGc0 += gx0; rawGc1 += gx1; rawGc2 += gx2;
                        const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
                        if (!(ag <= 1e140)) bad = true;
                        if (ag > maxGt) maxGt = ag;
                        ++cnt;
                      } else {
                        allRes = false;
                      }
                    }
                    st = missing ? 2 : finishPairMeta(pj, c, gi, g, idx, rawGc0, rawGc1, rawGc2, maxGt, bad, cnt, allRes);
                  }
                  if (st != 1) {
                    promAll1[k] = 0;
                  } else {
                    const PairMeta& pm = pairMeta[idx];
                    if (pm.errA > promMea[k]) promMea[k] = pm.errA;
                    if (pm.errB > promMeb[k]) promMeb[k] = pm.errB;
                    if (pm.maxGt > promMgt[k]) promMgt[k] = pm.maxGt;
                  }
                }
              } else {
                for (size_t k = 0; k < ne; ++k) {
                  if (!promAll1[k]) continue;
                  const int pj = promElig[k];
                  const uint8_t st = initPairNoThrow(pj, c);
                  if (st != 1) {
                    promAll1[k] = 0;
                  } else {
                    const PairMeta& pm = pairMeta[pairOff[pj] + (uint32_t)c];
                    if (pm.errA > promMea[k]) promMea[k] = pm.errA;
                    if (pm.errB > promMeb[k]) promMeb[k] = pm.errB;
                    if (pm.maxGt > promMgt[k]) promMgt[k] = pm.maxGt;
                  }
                }
              }
            }
            for (size_t k = 0; k < ne; ++k) {
              const int pj = promElig[k];
              if (promAll1[k]) {
                piFastReady[pj] = 1;
                piMaxErrA[pj] = promMea[k];
                piMaxErrB[pj] = promMeb[k];
                piMaxGt[pj] = promMgt[k];
              } else {
                piFastReady[pj] = 2;
              }
            }
            return;
          }
        }
        const uint32_t pOff = pairOff[pi];
        bool all1 = true;
        float mea = 0.0f, meb = 0.0f, mgt = 0.0f;
        for (int c = 0; c < nEntC; ++c) {
          const uint8_t st = initPairNoThrow(pi, c);
          if (st != 1) { all1 = false; break; }
          const PairMeta& pm = pairMeta[pOff + (uint32_t)c];
          if (pm.errA > mea) mea = pm.errA;
          if (pm.errB > meb) meb = pm.errB;
          if (pm.maxGt > mgt) mgt = pm.maxGt;
        }
        if (all1) {
          piFastReady[pi] = 1;
          piMaxErrA[pi] = mea;
          piMaxErrB[pi] = meb;
          piMaxGt[pi] = mgt;
        } else {
          piFastReady[pi] = 2;
        }
      };

      auto isPairCovered = [&](int pi, int copyIdx) -> bool {
        uint8_t& cov = pairCovered[pairOff[pi] + (uint32_t)copyIdx];
        if (cov != 0) return cov == 1;
        const int e = predMols[pi].ent;
        const int g = labelEntAsyms[e][copyIdx];
        if (g == predMols[pi].asym) { cov = 1; return true; }
        const int gi = labelEntGi[e][copyIdx];
        for (int mt : predMols[pi].allMolToks) {
          if (lookupLabelEnc(gi, g, mt) == -1) { cov = 2; return false; }
        }
        cov = 1;
        return true;
      };

      // ---- every label copy of the anchor's entity (compute_best_match_heuristic)
      double bestRmsd = std::numeric_limits<double>::infinity();
      bool have = false;
      std::vector<V3> kabA, kabB;
      std::vector<double> kabW;
      std::vector<uint8_t> isFree((size_t)numLabelMols, 1);
      std::vector<double> copyUsedInf((size_t)numLabelMols, 0.0);
      std::vector<double> copyUsedBuf;
      std::vector<float> copyUsedInfF(useF32Prefilter ? (size_t)numLabelMols : 0, 0.0f);
      std::vector<float> copyUsedBufF;
      std::vector<int> matchedTruth((size_t)numPredMols);
      std::vector<int> matchedCopy((size_t)numPredMols);
      std::vector<double> matchedCentLb((size_t)numPredMols, 0.0);
      std::vector<int> candCopies;
      std::vector<int> mTo, mFrom, presTo, presFrom, presTodo;
      std::vector<int> predNbrMatched, truthNbrMatched;
      if (!bonds.empty()) {
        mTo.resize((size_t)bonds.numNodes, -1);
        mFrom.resize((size_t)bonds.numNodes, -1);
        predNbrMatched.resize((size_t)bonds.numNodes, 0);
        truthNbrMatched.resize((size_t)bonds.numNodes, 0);
      }

      const int numAnchorCopies = (int)labelEntAsyms[anchorEnt].size();
      const int paBondNode = predBondNode[paPi];
      const double kInf = std::numeric_limits<double>::infinity();
      const float kInfF = std::numeric_limits<float>::infinity();

      // When multiple anchors exist, eagerly promote all predMols so we know whether noThrow holds
      // (enabling exact branch-and-bound anchor ordering + inner-loop Jensen early pruning with identical tie-breaking).
      bool allFastReady = false;
      if (numAnchorCopies >= 8 && !todoPi.empty()) {
        allFastReady = true;
        for (int pi = 0; pi < numPredMols; ++pi) {
          if (labelEntAsyms[predMols[pi].ent].empty()) { allFastReady = false; break; }
          if (piFastReady[pi] == 0) tryPromotePi(pi);
          if (piFastReady[pi] != 1) { allFastReady = false; break; }
        }
      }

      auto pairResolvedCount = [&](int pi, int cIdx) -> int32_t {
        const uint32_t idx = pairOff[pi] + (uint32_t)cIdx;
        if (pairState[idx] == 1) return (int32_t)predMols[pi].molToks.size();
        return pairMeta[idx].resolvedCount;
      };

      auto computeAnchorRigid = [&](int gaCopy) -> Rigid {
        const int ga = labelEntAsyms[anchorEnt][gaCopy];
        const int gaGi = labelEntGi[anchorEnt][gaCopy];
        const int32_t resCnt = pairResolvedCount(paPi, gaCopy);
        kabA.clear(); kabB.clear(); kabW.clear();
        const auto& mts = predMols[paPi].molToks;
        const auto& pdC = predMols[paPi].centres;
        kabA.reserve((size_t)resCnt);
        kabB.reserve((size_t)resCnt);
        kabW.reserve((size_t)resCnt);
        const LabelDense& ld = lblDense[gaGi];
        if (ld.dense) {
          const int minMt = ld.minMt, span = ld.span;
          const int* dToks = lblDenseToks.data() + ld.off;
          for (size_t i = 0; i < mts.size(); ++i) {
            const int64_t d = (int64_t)mts[i] - (int64_t)minMt;
            const int enc = (d >= 0 && d < (int64_t)span) ? dToks[(size_t)d] : -1;
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              kabA.push_back({pxtPtr0[slot * 3], pxtPtr0[slot * 3 + 1], pxtPtr0[slot * 3 + 2]});
              kabB.push_back(pdC[i]);
              kabW.push_back(1.0);
            }
          }
        } else {
          for (size_t i = 0; i < mts.size(); ++i) {
            const int enc = lookupLabelEnc(gaGi, ga, mts[i]);
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              kabA.push_back({pxtPtr0[slot * 3], pxtPtr0[slot * 3 + 1], pxtPtr0[slot * 3 + 2]});
              kabB.push_back(pdC[i]);
              kabW.push_back(1.0);
            }
          }
        }
        return kabschPtr(kabA.data(), kabB.data(), kabW.data(), kabA.size());
      };

      // Exact anchor pre-ordering for >= 6 copies when allFastReady guarantees no exceptions:
      // score each compatible anchor by its 1-molecule probe distance on todoPi[0] so the best anchor
      // runs first and tightens bestRmsd immediately; tie-breaking on bestGaCopy preserves exact sequential order.
      struct AnchorOrderEntry { double probeD2; int gaCopy; };
      std::vector<AnchorOrderEntry> anchorOrder;
      std::vector<Rigid> cachedAnchorRigids;
      const bool useAnchorOrdering = allFastReady && numAnchorCopies >= 8 && !todoPi.empty();
      if (useAnchorOrdering) {
        anchorOrder.reserve((size_t)numAnchorCopies);
        cachedAnchorRigids.resize((size_t)numAnchorCopies);
        const int probePi = todoPi[0];
        const int probeEnt = predMols[probePi].ent;
        const int probeN = (int)labelEntAsyms[probeEnt].size();
        const uint32_t probeOff = pairOff[probePi];
        const float* probeGxF = useF32Prefilter ? (pairGxF.data() + probeOff) : nullptr;
        const float* probeGyF = useF32Prefilter ? (pairGyF.data() + probeOff) : nullptr;
        const float* probeGzF = useF32Prefilter ? (pairGzF.data() + probeOff) : nullptr;
        const double* probeGx = pairGx.data() + probeOff;
        const double* probeGy = pairGy.data() + probeOff;
        const double* probeGz = pairGz.data() + probeOff;
        const V3 probeMean = predAllMean[probePi];
        const bool probeSameEnt = (probeEnt == anchorEnt);
#if defined(PXPERM_X86_RUNTIME_SIMD)
        const int psl = detail::simdLevel();
#endif
        for (int gc = 0; gc < numAnchorCopies; ++gc) {
          const int gaGi = labelEntGi[anchorEnt][gc];
          const int gaBondNode = labelBondNode[gaGi];
          if (!bonds.compatibleNodes(paBondNode, gaBondNode, nullptr, nullptr)) continue;
          if (pairResolvedCount(paPi, gc) == 0) continue;
          const Rigid T = computeAnchorRigid(gc);
          cachedAnchorRigids[(size_t)gc] = T;
          const double pm0 = probeMean[0] - T.t[0];
          const double pm1 = probeMean[1] - T.t[1];
          const double pm2 = probeMean[2] - T.t[2];
          const double qx = T.R[0][0] * pm0 + T.R[1][0] * pm1 + T.R[2][0] * pm2;
          const double qy = T.R[0][1] * pm0 + T.R[1][1] * pm1 + T.R[2][1] * pm2;
          const double qz = T.R[0][2] * pm0 + T.R[1][2] * pm1 + T.R[2][2] * pm2;
          const int skipIdx = probeSameEnt ? gc : -1;
          double pd2 = kInf;
#if defined(PXPERM_X86_RUNTIME_SIMD)
          if (useF32Prefilter && psl >= 2 && probeN >= 8 && std::fabs(qx) <= 1e6 && std::fabs(qy) <= 1e6 && std::fabs(qz) <= 1e6) {
            pd2 = (double)detail::minD2F32Avx512(probeGxF, probeGyF, probeGzF, probeN, skipIdx, (float)qx, (float)qy, (float)qz);
          } else if (useF32Prefilter && psl >= 1 && probeN >= 8 && std::fabs(qx) <= 1e6 && std::fabs(qy) <= 1e6 && std::fabs(qz) <= 1e6) {
            pd2 = (double)detail::minD2F32Avx2(probeGxF, probeGyF, probeGzF, probeN, skipIdx, (float)qx, (float)qy, (float)qz);
          } else
#endif
          {
            for (int c = 0; c < probeN; ++c) {
              if (c == skipIdx) continue;
              const double vx = probeGx[c] - qx, vy = probeGy[c] - qy, vz = probeGz[c] - qz;
              const double d2v = vx * vx + vy * vy + vz * vz;
              if (d2v < pd2) pd2 = d2v;
            }
          }
          anchorOrder.push_back({std::isfinite(pd2) ? pd2 : kInf, gc});
        }
        std::sort(anchorOrder.begin(), anchorOrder.end(), [](const AnchorOrderEntry& a, const AnchorOrderEntry& b) {
          if (a.probeD2 != b.probeD2) return a.probeD2 < b.probeD2;
          return a.gaCopy < b.gaCopy;
        });
      }

      int bestGaCopy = numAnchorCopies;
      const int numAnchorsToRun = useAnchorOrdering ? (int)anchorOrder.size() : numAnchorCopies;
      for (int aOrd = 0; aOrd < numAnchorsToRun; ++aOrd) {
        const int gaCopy = useAnchorOrdering ? anchorOrder[(size_t)aOrd].gaCopy : aOrd;
        const int ga = labelEntAsyms[anchorEnt][gaCopy];
        const int gaGi = labelEntGi[anchorEnt][gaCopy];
        const int gaBondNode = labelBondNode[gaGi];
        if (!useAnchorOrdering) {
          if (!bonds.compatibleNodes(paBondNode, gaBondNode, nullptr, nullptr)) continue;
          initPair(paPi, gaCopy);
          if (pairResolvedCount(paPi, gaCopy) == 0) continue;
        }
        const Rigid T = useAnchorOrdering ? cachedAnchorRigids[(size_t)gaCopy] : computeAnchorRigid(gaCopy);

        const double r00 = T.R[0][0], r01 = T.R[0][1], r02 = T.R[0][2], t0 = T.t[0];
        const double r10 = T.R[1][0], r11 = T.R[1][1], r12 = T.R[1][2], t1 = T.t[1];
        const double r20 = T.R[2][0], r21 = T.R[2][1], r22 = T.R[2][2], t2 = T.t[2];
        const double tAbsMax = std::max(std::fabs(t0), std::max(std::fabs(t1), std::fabs(t2)));
        // Verify orthogonality of R so ||R*g + t - p|| == ||g - R^T*(p - t)|| holds to <= 1e-10.
        const double g00 = std::fabs((r00 * r00 + r01 * r01 + r02 * r02) - 1.0);
        const double g11 = std::fabs((r10 * r10 + r11 * r11 + r12 * r12) - 1.0);
        const double g22 = std::fabs((r20 * r20 + r21 * r21 + r22 * r22) - 1.0);
        const double g01 = std::fabs(r00 * r10 + r01 * r11 + r02 * r12);
        const double g02 = std::fabs(r00 * r20 + r01 * r21 + r02 * r22);
        const double g12 = std::fabs(r10 * r20 + r11 * r21 + r12 * r22);
        const double orthoErr = std::max(std::max(g00, std::max(g11, g22)), std::max(g01, std::max(g02, g12)));
        const bool tValid = std::isfinite(orthoErr) && (orthoErr <= 1e-10) && (tAbsMax <= 1e140);

        std::fill(isFree.begin(), isFree.end(), (uint8_t)1);
        std::fill(copyUsedInf.begin(), copyUsedInf.end(), 0.0);
        isFree[gaGi] = 0;
        copyUsedInf[gaGi] = kInf;
        if (useF32Prefilter) {
          std::fill(copyUsedInfF.begin(), copyUsedInfF.end(), 0.0f);
          copyUsedInfF[gaGi] = kInfF;
        }
        matchedTruth[paPi] = ga;
        matchedCopy[paPi] = gaCopy;
        matchedCentLb[paPi] = 0.0;
        int matchedCount = 1;
        const bool hasB = !bonds.empty();
        if (hasB) {
          std::fill(mTo.begin(), mTo.end(), -1);
          std::fill(mFrom.begin(), mFrom.end(), -1);
          std::fill(predNbrMatched.begin(), predNbrMatched.end(), 0);
          std::fill(truthNbrMatched.begin(), truthNbrMatched.end(), 0);
          if (paBondNode >= 0) {
            mTo[paBondNode] = (gaBondNode >= 0) ? gaBondNode : -2;
            for (const auto& [nb, _] : bonds.nbrs[paBondNode]) {
              if (nb != paBondNode) ++predNbrMatched[nb];
            }
          }
          if (gaBondNode >= 0) {
            mFrom[gaBondNode] = (paBondNode >= 0) ? paBondNode : -2;
            for (const auto& [nh, _] : bonds.nbrs[gaBondNode]) {
              if (nh != gaBondNode) {
                ++truthNbrMatched[nh];
                const int nhGi = bondNodeToLabelGi[nh];
                if (nhGi >= 0) {
                  copyUsedInf[nhGi] = kInf;
                  if (useF32Prefilter) copyUsedInfF[nhGi] = kInfF;
                }
              }
            }
          }
        }

        const int* mToP = hasB ? mTo.data() : nullptr;
        const int* mFromP = hasB ? mFrom.data() : nullptr;
        const uint8_t* isFreeP = isFree.data();

        // Inner-loop Jensen branch-and-bound pruning when allFastReady guarantees no exceptions or NaN scores.
        const bool canInnerPrune = have && allFastReady && tValid && std::isfinite(bestRmsd) && bestRmsd < 1e140;
        const double innerPruneLimit = canInnerPrune ? (bestRmsd * (double)numPredMols * (1.0 + 1e-9) + 1e-12) : kInf;
        double runningLb = 0.0;
        bool prunedEarly = false;

        for (int pi2 : todoPi) {
          const int e2 = predMols[pi2].ent;
          const auto& entAsyms = labelEntAsyms[e2];
          if (entAsyms.empty()) throw std::out_of_range("labelEntAsyms");
          const auto& entGis = labelEntGi[e2];
          const int nEntC = (int)entAsyms.size();
          const int na2 = predBondNode[pi2];
          const uint32_t pOff = pairOff[pi2];
          const double* __restrict__ gxArr = pairGx.data() + pOff;
          const double* __restrict__ gyArr = pairGy.data() + pOff;
          const double* __restrict__ gzArr = pairGz.data() + pOff;
          const uint8_t* __restrict__ stArr = pairState.data() + pOff;

          // Promote pi2 to branchless SIMD fast path on its first multi-anchor evaluation when eligible.
          if (piFastReady[pi2] == 0 && numAnchorCopies >= 4 && nEntC >= 4 &&
              (!hasB || (piUniformBondSig[pi2] && (na2 < 0 || predNbrMatched[na2] == 0)))) {
            tryPromotePi(pi2);
          }

          // Branchless SIMD fast path: all copies in state 1, uniform bond signature, and no matched bond neighbor.
          const bool canSimdFast = (piFastReady[pi2] == 1 && tValid &&
                                    (!hasB || (piUniformBondSig[pi2] && (na2 < 0 || predNbrMatched[na2] == 0))));
          if (canSimdFast) {
            const double pm0 = predAllMean[pi2][0] - t0;
            const double pm1 = predAllMean[pi2][1] - t1;
            const double pm2 = predAllMean[pi2][2] - t2;
            const double qx = r00 * pm0 + r10 * pm1 + r20 * pm2;
            const double qy = r01 * pm0 + r11 * pm1 + r21 * pm2;
            const double qz = r02 * pm0 + r12 * pm1 + r22 * pm2;
            const int* __restrict__ gisP = entGis.data();

            auto commitSimdMatch = [&](int bgCopy, double bgLb) {
              const int bg = entAsyms[bgCopy];
              const int bgi = entGis[bgCopy];
              matchedTruth[pi2] = bg;
              matchedCopy[pi2] = bgCopy;
              matchedCentLb[pi2] = bgLb;
              runningLb += bgLb;
              if (canInnerPrune && runningLb > innerPruneLimit) {
                prunedEarly = true;
                return;
              }
              isFree[bgi] = 0;
              copyUsedInf[bgi] = kInf;
              if (useF32Prefilter) copyUsedInfF[bgi] = kInfF;
              ++matchedCount;
              if (hasB) {
                const int nbg = labelBondNode[bgi];
                if (na2 >= 0) {
                  mTo[na2] = (nbg >= 0) ? nbg : -2;
                  for (const auto& [nb, _] : bonds.nbrs[na2]) {
                    if (nb != na2) ++predNbrMatched[nb];
                  }
                }
                if (nbg >= 0) {
                  mFrom[nbg] = (na2 >= 0) ? na2 : -2;
                  for (const auto& [nh, _] : bonds.nbrs[nbg]) {
                    if (nh != nbg) {
                      ++truthNbrMatched[nh];
                      const int nhGi = bondNodeToLabelGi[nh];
                      if (nhGi >= 0) {
                        copyUsedInf[nhGi] = kInf;
                        if (useF32Prefilter) copyUsedInfF[nhGi] = kInfF;
                      }
                    }
                  }
                }
              }
            };

#if defined(PXPERM_X86_RUNTIME_SIMD)
            const int sl = detail::simdLevel();
            // Certified 16-wide AVX-512F / 8-wide AVX2 float32 prefilter for >= 8 copies with moderate coordinates.
            if (useF32Prefilter && sl >= 1 && nEntC >= 8 && tAbsMax <= 1e6 && predAllMaxAbs[pi2] <= 1e6 &&
                (double)piMaxGt[pi2] <= 1e6 &&
                std::fabs(qx) <= 1e6 && std::fabs(qy) <= 1e6 && std::fabs(qz) <= 1e6) {
              const float* __restrict__ usedFP;
              if (entGiContig[e2]) {
                usedFP = copyUsedInfF.data() + gisP[0];
              } else {
                copyUsedBufF.resize((size_t)nEntC);
                float* __restrict__ ub = copyUsedBufF.data();
                const float* __restrict__ cu = copyUsedInfF.data();
                for (int c = 0; c < nEntC; ++c) ub[c] = cu[gisP[c]];
                usedFP = ub;
              }
              const float* __restrict__ gxF = pairGxF.data() + pOff;
              const float* __restrict__ gyF = pairGyF.data() + pOff;
              const float* __restrict__ gzF = pairGzF.data() + pOff;
              const double scaleM = std::max(std::max(std::fabs(qx), std::max(std::fabs(qy), std::fabs(qz))),
                                             std::max(predAllMaxAbs[pi2], (double)piMaxGt[pi2])) + 1.0;
              const double baseErr = 1e-4 * (scaleM + 1.0) +
                                     2.0 * ((double)piMaxErrA[pi2] * tAbsMax + (double)piMaxErrB[pi2]) +
                                     1e-9 * (predAllMaxAbs[pi2] + tAbsMax + 1.0);
              if (nEntC <= 512 && (sl >= 2 || detail::hasFma())) {
                float bestD2f = kInfF;
                const int win = (sl >= 2)
                                    ? detail::findCertifiedWinnerF32Avx512(gxF, gyF, gzF, usedFP, nEntC, (float)qx, (float)qy, (float)qz, baseErr, bestD2f)
                                    : detail::findCertifiedWinnerF32Avx2(gxF, gyF, gzF, usedFP, nEntC, (float)qx, (float)qy, (float)qz, baseErr, bestD2f);
                if (win == -2) break;  // 0 free compatible copies
                if (win >= 0) {
                  const double bestDf = detail::fastSqrt((double)bestD2f);
                  const double ebAtBest = baseErr + 1.0001e-4 * bestDf;
                  double bgLb = 0.0;
                  const double lb = bestDf - ebAtBest - 1e-12 * (bestDf + 1.0);
                  if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
                  commitSimdMatch(win, bgLb);
                  if (prunedEarly) break;
                  continue;
                }
              } else {
                float bestD2f = kInfF, secondD2f = kInfF;
                int bestCopyF = -1;
                if (sl >= 2) {
                  detail::findBestTwoF32Avx512(gxF, gyF, gzF, usedFP, nEntC, (float)qx, (float)qy, (float)qz,
                                               bestD2f, secondD2f, bestCopyF);
                } else {
                  detail::findBestTwoF32Avx2(gxF, gyF, gzF, usedFP, nEntC, (float)qx, (float)qy, (float)qz,
                                             bestD2f, secondD2f, bestCopyF);
                }
                if (bestCopyF < 0) break;  // 0 free compatible copies
                const bool singleCandF = (secondD2f == kInfF);
                const double bestDf = detail::fastSqrt((double)bestD2f);
                const double secondDf = singleCandF ? kInf : detail::fastSqrt((double)secondD2f);
                const double ebF32 = baseErr + 1.0001e-4 * (singleCandF ? bestDf : secondDf);
                if (singleCandF || (std::isfinite(bestDf) && std::isfinite(secondDf) && std::isfinite(ebF32) &&
                                    (secondDf - bestDf > 2.0 * ebF32))) {
                  double bgLb = 0.0;
                  const double lb = bestDf - ebF32 - 1e-12 * (bestDf + 1.0);
                  if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
                  commitSimdMatch(bestCopyF, bgLb);
                  if (prunedEarly) break;
                  continue;
                }
              }
            }
#endif

            const double* __restrict__ usedP;
            if (entGiContig[e2]) {
              usedP = copyUsedInf.data() + gisP[0];
            } else {
              copyUsedBuf.resize((size_t)nEntC);
              double* __restrict__ ub = copyUsedBuf.data();
              const double* __restrict__ cu = copyUsedInf.data();
              for (int c = 0; c < nEntC; ++c) ub[c] = cu[gisP[c]];
              usedP = ub;
            }

            double bestD2 = kInf;
            double secondD2 = kInf;
            int bestCopy = -1;
#if defined(PXPERM_X86_RUNTIME_SIMD)
            if (sl >= 2 && nEntC >= 8) {
              detail::findBestTwoF64Avx512(gxArr, gyArr, gzArr, usedP, nEntC, qx, qy, qz, bestD2, secondD2, bestCopy);
            } else if (sl >= 1 && nEntC >= 4) {
              detail::findBestTwoF64Avx2(gxArr, gyArr, gzArr, usedP, nEntC, qx, qy, qz, bestD2, secondD2, bestCopy);
            } else
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
            int c = 0;
            if (nEntC >= 2) {
              const float64x2_t vqx = vdupq_n_f64(qx), vqy = vdupq_n_f64(qy), vqz = vdupq_n_f64(qz);
              float64x2_t vBest = vdupq_n_f64(kInf);
              float64x2_t vSecond = vdupq_n_f64(kInf);
              int64x2_t vIdx = vdupq_n_s64(-1);
              const int64_t initI[2] = {0, 1};
              int64x2_t vCur = vld1q_s64(initI);
              const int64x2_t vTwo = vdupq_n_s64(2);
              for (; c + 2 <= nEntC; c += 2) {
                const float64x2_t dx = vsubq_f64(vld1q_f64(gxArr + c), vqx);
                const float64x2_t dy = vsubq_f64(vld1q_f64(gyArr + c), vqy);
                const float64x2_t dz = vsubq_f64(vld1q_f64(gzArr + c), vqz);
                const float64x2_t vd2 = vaddq_f64(
                    vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz)),
                    vld1q_f64(usedP + c));
                const uint64x2_t lt = vcltq_f64(vd2, vBest);
                vSecond = vbslq_f64(lt, vBest, vminq_f64(vSecond, vd2));
                vBest = vbslq_f64(lt, vd2, vBest);
                vIdx = vbslq_s64(lt, vCur, vIdx);
                vCur = vaddq_s64(vCur, vTwo);
              }
              const double b0 = vgetq_lane_f64(vBest, 0), b1 = vgetq_lane_f64(vBest, 1);
              const double s0 = vgetq_lane_f64(vSecond, 0), s1 = vgetq_lane_f64(vSecond, 1);
              const int i0 = (int)vgetq_lane_s64(vIdx, 0), i1 = (int)vgetq_lane_s64(vIdx, 1);
              if (b0 < bestD2) { secondD2 = bestD2; bestD2 = b0; bestCopy = i0; }
              else if (b0 < secondD2) { secondD2 = b0; }
              if (s0 < secondD2) secondD2 = s0;
              if (b1 < bestD2) { secondD2 = bestD2; bestD2 = b1; bestCopy = i1; }
              else if (b1 < secondD2) { secondD2 = b1; }
              if (s1 < secondD2) secondD2 = s1;
            }
            for (; c < nEntC; ++c) {
              const double vx = gxArr[c] - qx, vy = gyArr[c] - qy, vz = gzArr[c] - qz;
              const double d2v = (vx * vx + vy * vy + vz * vz) + usedP[c];
              if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestCopy = c; }
              else if (d2v < secondD2) { secondD2 = d2v; }
            }
#endif
#if !defined(__ARM_NEON) || !(defined(__aarch64__) || defined(_M_ARM64)) || defined(__CUDACC__)
            {
              for (int c = 0; c < nEntC; ++c) {
                const double vx = gxArr[c] - qx, vy = gyArr[c] - qy, vz = gzArr[c] - qz;
                const double d2v = (vx * vx + vy * vy + vz * vz) + usedP[c];
                if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestCopy = c; }
                else if (d2v < secondD2) { secondD2 = d2v; }
              }
            }
#endif

            if (bestCopy < 0) break;  // 0 free compatible copies
            const bool singleCand = (secondD2 == kInf);
            const double bestD = detail::fastSqrt(bestD2);
            const double secondD = singleCand ? kInf : detail::fastSqrt(secondD2);
            const double ebMax = 2.0 * ((double)piMaxErrA[pi2] * tAbsMax + (double)piMaxErrB[pi2]) +
                                 1e-9 * (predAllMaxAbs[pi2] + tAbsMax + (singleCand ? bestD : secondD) + 1.0);
            if (singleCand || (std::isfinite(bestD) && std::isfinite(secondD) && std::isfinite(ebMax) &&
                               (secondD - bestD > 2.0 * ebMax))) {
              double bgLb = 0.0;
              const double lb = bestD - ebMax - 1e-12 * (bestD + 1.0);
              if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
              commitSimdMatch(bestCopy, bgLb);
              if (prunedEarly) break;
              continue;
            }
            // Fall through to exact evaluation below on near-tie.
          }

          candCopies.clear();
          if (hasB && na2 >= 0 && predNbrMatched[na2] > 0) {
            // Bonded chain with an already-matched neighbor: only neighbors of mTo[nb] can be compatible (O(deg)!).
            int anchorH = -1;
            bool impossible = false;
            for (const auto& [nb, lid] : bonds.nbrs[na2]) {
              (void)lid;
              if (nb == na2) continue;
              const int h = mToP[nb];
              if (h == -1) continue;
              if (h < 0) { impossible = true; break; }
              anchorH = h;
              break;
            }
            if (!impossible && anchorH >= 0) {
              // bonds.nbrs[anchorH] is already sorted in ascending truth asym order.
              for (const auto& [nh, _] : bonds.nbrs[anchorH]) {
                const int gi = bondNodeToLabelGi[nh];
                if (gi < 0 || !isFreeP[gi] || labelMols[gi].ent != e2) continue;
                if (bonds.compatibleNodes(na2, nh, mToP, mFromP)) {
                  candCopies.push_back(bondNodeToCopyIdx[nh]);
                }
              }
            }
          } else {
            for (int cIdx = 0; cIdx < nEntC; ++cIdx) {
              const int gi = entGis[cIdx];
              if (isFreeP[gi] && (!hasB || bonds.compatibleNodes(na2, labelBondNode[gi], mToP, mFromP))) {
                candCopies.push_back(cIdx);
              }
            }
          }
          if (candCopies.empty()) break;

          int bgCopy = -1;
          double bgLb = 0.0;
          if (candCopies.size() == 1) {
            const int c0 = candCopies[0];
            const uint8_t st = initPair(pi2, c0);
            bgCopy = c0;
            if (tValid && st == 1) {
              const double gx = t0 + r00 * gxArr[c0] + r01 * gyArr[c0] + r02 * gzArr[c0];
              const double gy = t1 + r10 * gxArr[c0] + r11 * gyArr[c0] + r12 * gzArr[c0];
              const double gz = t2 + r20 * gxArr[c0] + r21 * gyArr[c0] + r22 * gzArr[c0];
              const V3& pcM = predAllMean[pi2];
              const double vx = gx - pcM[0], vy = gy - pcM[1], vz = gz - pcM[2];
              const double d = detail::fastSqrt(vx * vx + vy * vy + vz * vz);
              const float ea = (piFastReady[pi2] == 1) ? piMaxErrA[pi2] : pairMeta[pOff + (uint32_t)c0].errA;
              const float eb = (piFastReady[pi2] == 1) ? piMaxErrB[pi2] : pairMeta[pOff + (uint32_t)c0].errB;
              const double epsC = (double)ea * tAbsMax + (double)eb;
              const double lb = d - (2.0 * epsC + 1e-12 * (d + 1.0));
              if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
            } else if (tValid && st != 2) {
              const PairMeta& pm = pairMeta[pOff + (uint32_t)c0];
              if (!pm.exactOnly && pm.resolvedCount > 0) {
                const double gx = t0 + r00 * gxArr[c0] + r01 * gyArr[c0] + r02 * gzArr[c0];
                const double gy = t1 + r10 * gxArr[c0] + r11 * gyArr[c0] + r12 * gzArr[c0];
                const double gz = t2 + r20 * gxArr[c0] + r21 * gyArr[c0] + r22 * gzArr[c0];
                const double vx = gx - pm.pcMean[0], vy = gy - pm.pcMean[1], vz = gz - pm.pcMean[2];
                const double d = detail::fastSqrt(vx * vx + vy * vy + vz * vz);
                const double epsC = (double)pm.errA * tAbsMax + (double)pm.errB;
                const double lb = d - (2.0 * epsC + 1e-12 * (d + 1.0));
                if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
              }
            }
          } else {
            const size_t nc = candCopies.size();
            const double pm0 = predAllMean[pi2][0] - t0;
            const double pm1 = predAllMean[pi2][1] - t1;
            const double pm2 = predAllMean[pi2][2] - t2;
            const double qx = r00 * pm0 + r10 * pm1 + r20 * pm2;
            const double qy = r01 * pm0 + r11 * pm1 + r21 * pm2;
            const double qz = r02 * pm0 + r12 * pm1 + r22 * pm2;

            double bestD2 = kInf;
            double secondD2 = kInf;
            int bestJ = -1;
            float maxErrA = 0.0f, maxErrB = 0.0f;
            bool needExact = !tValid;

            if (!needExact) {
              for (size_t j = 0; j < nc; ++j) {
                const int cIdx = candCopies[j];
                const uint8_t st = (stArr[cIdx] == 1) ? 1 : initPair(pi2, cIdx);
                if (st == 1) {
                  const double vx = gxArr[cIdx] - qx, vy = gyArr[cIdx] - qy, vz = gzArr[cIdx] - qz;
                  const double d2v = vx * vx + vy * vy + vz * vz;
                  const float ea = (piFastReady[pi2] == 1) ? piMaxErrA[pi2] : pairMeta[pOff + (uint32_t)cIdx].errA;
                  const float eb = (piFastReady[pi2] == 1) ? piMaxErrB[pi2] : pairMeta[pOff + (uint32_t)cIdx].errB;
                  if (ea > maxErrA) maxErrA = ea;
                  if (eb > maxErrB) maxErrB = eb;
                  if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestJ = (int)j; }
                  else if (d2v < secondD2) { secondD2 = d2v; }
                } else {
                  const PairMeta& pm = pairMeta[pOff + (uint32_t)cIdx];
                  if (pm.resolvedCount == 0) continue;
                  if (pm.exactOnly) { needExact = true; break; }
                  const double gx = t0 + r00 * gxArr[cIdx] + r01 * gyArr[cIdx] + r02 * gzArr[cIdx];
                  const double gy = t1 + r10 * gxArr[cIdx] + r11 * gyArr[cIdx] + r12 * gzArr[cIdx];
                  const double gz = t2 + r20 * gxArr[cIdx] + r21 * gyArr[cIdx] + r22 * gzArr[cIdx];
                  const double vx = gx - pm.pcMean[0], vy = gy - pm.pcMean[1], vz = gz - pm.pcMean[2];
                  const double d2v = vx * vx + vy * vy + vz * vz;
                  if (pm.errA > maxErrA) maxErrA = pm.errA;
                  if (pm.errB > maxErrB) maxErrB = pm.errB;
                  if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestJ = (int)j; }
                  else if (d2v < secondD2) { secondD2 = d2v; }
                }
              }
            }

            if (!needExact) {
              if (bestJ < 0) {
                bgCopy = candCopies[0];
              } else if (secondD2 == kInf) {
                bgCopy = candCopies[bestJ];
                const double bestD = std::sqrt(bestD2);
                const double ebMax = 2.0 * ((double)maxErrA * tAbsMax + (double)maxErrB) +
                                     1e-9 * (predAllMaxAbs[pi2] + tAbsMax + bestD + 1.0);
                if (!std::isfinite(bestD) || !std::isfinite(ebMax)) {
                  needExact = true;
                } else {
                  const double lb = bestD - ebMax - 1e-12 * (bestD + 1.0);
                  if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
                }
              } else {
                const double bestD = std::sqrt(bestD2);
                const double secondD = std::sqrt(secondD2);
                const double ebMax = 2.0 * ((double)maxErrA * tAbsMax + (double)maxErrB) +
                                     1e-9 * (predAllMaxAbs[pi2] + tAbsMax + secondD + 1.0);
                if (std::isfinite(bestD) && std::isfinite(secondD) && std::isfinite(ebMax) &&
                    (secondD - bestD > 2.0 * ebMax)) {
                  bgCopy = candCopies[bestJ];
                  const double lb = bestD - ebMax - 1e-12 * (bestD + 1.0);
                  if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
                } else {
                  needExact = true;
                }
              }
            }

            if (needExact) {
              // Exact 0-ULP evaluation on ties, near-ties, or non-finite/huge coordinates.
              double bestErr = kInf;
              int bgIdx = -1;
              const auto& mts = predMols[pi2].molToks;
              const auto& pdC = predMols[pi2].centres;
              const size_t nMts = mts.size();
              for (size_t j = 0; j < nc; ++j) {
                const int cIdx = candCopies[j];
                initPair(pi2, cIdx);
                if (pairResolvedCount(pi2, cIdx) == 0) continue;
                const int g = entAsyms[cIdx];
                const int gi = entGis[cIdx];
                double gc0 = 0, gc1 = 0, gc2 = 0, pc0 = 0, pc1 = 0, pc2 = 0;
                int c = 0;
                for (size_t i = 0; i < nMts; ++i) {
                  const int enc = lookupLabelEnc(gi, g, mts[i]);
                  if (enc >= 0) {
                    const size_t slot = (size_t)pCentrePtr[enc];
                    const double px = pxtPtr0[slot * 3 + 0];
                    const double py = pxtPtr0[slot * 3 + 1];
                    const double pz = pxtPtr0[slot * 3 + 2];
                    gc0 += ((t0 + r00 * px) + r01 * py) + r02 * pz;
                    gc1 += ((t1 + r10 * px) + r11 * py) + r12 * pz;
                    gc2 += ((t2 + r20 * px) + r21 * py) + r22 * pz;
                    pc0 += pdC[i][0]; pc1 += pdC[i][1]; pc2 += pdC[i][2];
                    ++c;
                  }
                }
                if (c == 0) continue;
                const double v0 = gc0 / c - pc0 / c;
                const double v1 = gc1 / c - pc1 / c;
                const double v2 = gc2 / c - pc2 / c;
                const double delta = std::sqrt((v0 * v0 + v1 * v1) + v2 * v2);
                if (delta < bestErr) { bestErr = delta; bgIdx = cIdx; }
              }
              bgCopy = (bgIdx < 0) ? candCopies[0] : bgIdx;
            }
          }

          const int bg = entAsyms[bgCopy];
          const int bgi = entGis[bgCopy];
          matchedTruth[pi2] = bg;
          matchedCopy[pi2] = bgCopy;
          matchedCentLb[pi2] = bgLb;
          runningLb += bgLb;
          if (canInnerPrune && runningLb > innerPruneLimit) {
            prunedEarly = true;
            break;
          }
          isFree[bgi] = 0;
          copyUsedInf[bgi] = kInf;
          if (useF32Prefilter) copyUsedInfF[bgi] = kInfF;
          ++matchedCount;
          if (hasB) {
            const int nbg = labelBondNode[bgi];
            if (na2 >= 0) {
              mTo[na2] = (nbg >= 0) ? nbg : -2;
              for (const auto& [nb, _] : bonds.nbrs[na2]) {
                if (nb != na2) ++predNbrMatched[nb];
              }
            }
            if (nbg >= 0) {
              mFrom[nbg] = (na2 >= 0) ? na2 : -2;
              for (const auto& [nh, _] : bonds.nbrs[nbg]) {
                if (nh != nbg) {
                  ++truthNbrMatched[nh];
                  const int nhGi = bondNodeToLabelGi[nh];
                  if (nhGi >= 0) {
                    copyUsedInf[nhGi] = kInf;
                    if (useF32Prefilter) copyUsedInfF[nhGi] = kInfF;
                  }
                }
              }
            }
          }
        }

        if (prunedEarly || matchedCount != numPredMols || (hasB && !bonds.preservesFast(predAsyms, matchedTruth, presTo, presFrom, presTodo))) continue;

        bool tokensCovered = true;
        for (int pi = 0; pi < numPredMols && tokensCovered; ++pi) {
          if (!isPairCovered(pi, matchedCopy[pi])) tokensCovered = false;
        }
        if (!tokensCovered) continue;

        // Check if Jensen centroid lower bound already proves this anchor cannot beat bestRmsd.
        bool anyExactOnly = !tValid;
        double lbSum = 0.0;
        for (int pi2 = 0; pi2 < numPredMols; ++pi2) {
          const int cIdx = matchedCopy[pi2];
          const uint8_t st = initPair(pi2, cIdx);
          if (st != 1 && pairMeta[pairOff[pi2] + (uint32_t)cIdx].exactOnly) anyExactOnly = true;
          lbSum += matchedCentLb[pi2];
        }
        const bool canPrune = have && !anyExactOnly && std::isfinite(bestRmsd) && bestRmsd < 1e140;
        const double pruneLimit = canPrune ? (bestRmsd * (double)numPredMols * (1.0 + 1e-12) + 1e-15)
                                           : std::numeric_limits<double>::infinity();
        if (canPrune && lbSum > pruneLimit) continue;

        // Accumulate total in exact ascending predicted asym order.
        double total = 0;
        bool pruned = false;
        for (int pi2 = 0; pi2 < numPredMols; ++pi2) {
          const int cIdx = matchedCopy[pi2];
          if (pairResolvedCount(pi2, cIdx) > 0) {
            const int e2 = predMols[pi2].ent;
            const int g = labelEntAsyms[e2][cIdx];
            const int gi = labelEntGi[e2][cIdx];
            const auto& mts = predMols[pi2].molToks;
            const auto& pdC = predMols[pi2].centres;
            const size_t nMts = mts.size();
            const int* mtsP = mts.data();
            const V3* pdP = pdC.data();
            double s = 0;
            int c = 0;
            const LabelDense& ld = lblDense[gi];
            if (ld.dense) {
              const int minMt = ld.minMt, span = ld.span;
              const int* dToks = lblDenseToks.data() + ld.off;
              for (size_t i = 0; i < nMts; ++i) {
                const int64_t d = (int64_t)mtsP[i] - (int64_t)minMt;
                const int enc = (d >= 0 && d < (int64_t)span) ? dToks[(size_t)d] : -1;
                if (enc >= 0) {
                  const size_t slot = (size_t)pCentrePtr[enc];
                  const double gx = pxtPtr0[slot * 3 + 0];
                  const double gy = pxtPtr0[slot * 3 + 1];
                  const double gz = pxtPtr0[slot * 3 + 2];
                  const double ax = ((t0 + r00 * gx) + r01 * gy) + r02 * gz;
                  const double ay = ((t1 + r10 * gx) + r11 * gy) + r12 * gz;
                  const double az = ((t2 + r20 * gx) + r21 * gy) + r22 * gz;
                  const double dx = pdP[i][0] - ax, dy = pdP[i][1] - ay, dz = pdP[i][2] - az;
                  s += (dx * dx + dy * dy) + dz * dz;
                  ++c;
                }
              }
            } else {
              for (size_t i = 0; i < nMts; ++i) {
                const int enc = lookupLabelEnc(gi, g, mtsP[i]);
                if (enc >= 0) {
                  const size_t slot = (size_t)pCentrePtr[enc];
                  const double gx = pxtPtr0[slot * 3 + 0];
                  const double gy = pxtPtr0[slot * 3 + 1];
                  const double gz = pxtPtr0[slot * 3 + 2];
                  const double ax = ((t0 + r00 * gx) + r01 * gy) + r02 * gz;
                  const double ay = ((t1 + r10 * gx) + r11 * gy) + r12 * gz;
                  const double az = ((t2 + r20 * gx) + r21 * gy) + r22 * gz;
                  const double dx = pdP[i][0] - ax, dy = pdP[i][1] - ay, dz = pdP[i][2] - az;
                  s += (dx * dx + dy * dy) + dz * dz;
                  ++c;
                }
              }
            }
            if (c > 0) total += detail::fastSqrt(s / c);
          }
          if (canPrune && total > pruneLimit) { pruned = true; break; }
        }
        if (pruned) continue;
        total /= (double)numPredMols;
        if (total < bestRmsd || (have && total == bestRmsd && gaCopy < bestGaCopy)) {
          bestRmsd = total;
          bestGaCopy = gaCopy;
          bestTruth = matchedTruth;
          have = true;
        }
      }
      if (!have) throw std::runtime_error("no candidate");
      bestIsIdentity = true;
      for (int pi = 0; pi < numPredMols; ++pi) {
        if (bestTruth[pi] != predAsyms[pi]) { bestIsIdentity = false; break; }
      }
    } catch (const std::exception&) {
      R.failed = true;
      for (int pi = 0; pi < numPredMols; ++pi) bestTruth[pi] = predAsyms[pi];
      bestIsIdentity = true;
    }
  }

  // Fast table predAsym -> matched truth asym + per-crop-token matched truth token (O(m) instead of O(A)).
  std::vector<int> tokMatched((size_t)m);
  if (bestIsIdentity) {
    for (int k = 0; k < m; ++k) tokMatched[k] = keep[k];
  } else {
    detail::FlatKeyTable bestMapTab;
    bestMapTab.init((size_t)numPredMols);
    for (int pi = 0; pi < numPredMols; ++pi) bestMapTab.putOverwrite(detail::packPairKey(predAsyms[pi], 0), bestTruth[pi]);
    int lastAsym = 0, lastGa = 0, lastGi = -1;
    bool haveLastAsym = false;
    for (int k = 0; k < m; ++k) {
      const int t = keep[k];
      const int pa = P.asym[t];
      int ga, gi;
      if (haveLastAsym && pa == lastAsym) {
        ga = lastGa;
        gi = lastGi;
      } else {
        if (!bestMapTab.find(detail::packPairKey(pa, 0), ga)) throw std::out_of_range("best");
        gi = (ga != pa) ? asymToLabelGi.get(detail::packPairKey(ga, 0)) : -1;
        lastAsym = pa;
        lastGa = ga;
        lastGi = gi;
        haveLastAsym = true;
      }
      int u = t;
      if (ga != pa) {
        if (gi < 0) throw std::out_of_range("labelTok");
        const int enc = lookupLabelEnc(gi, ga, P.molTok[t]);
        if (enc == -1) throw std::out_of_range("labelTok");
        u = (enc >= 0) ? enc : (-enc - 2);
      }
      tokMatched[k] = u;
    }
  }

  // ---- the crop's atoms in the matched copies
  // Use anti-aliased SoA layout only when SIMD is active and atom count amortizes the split;
  // scalar / __CUDACC__ / tiny fixtures take the direct AoS path with zero multi-stream overhead.
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };

  const size_t maxA = D > 0 ? (size_t)m * (size_t)D : 0;
  bool useAtomSoa = false;
#if defined(PXPERM_X86_RUNTIME_SIMD)
  useAtomSoa = (detail::simdLevel() >= 1 && maxA >= 2048);
#endif
  std::vector<Atom> atomsLocal;
  std::vector<Atom>& atomsVec = (maxA <= 131072) ? scratch.atoms : atomsLocal;
  atomsVec.resize(maxA);
  Atom* atomW = maxA ? atomsVec.data() : nullptr;

  std::vector<double> soaLocal;
  double* pdX = nullptr; double* pdY = nullptr; double* pdZ = nullptr;
  double* xtX = nullptr; double* xtY = nullptr; double* xtZ = nullptr;
  double* xuX = nullptr; double* xuY = nullptr; double* xuZ = nullptr;
  std::vector<V3> pdAosLocal, xtAosLocal, xuAosLocal;
  std::vector<double> gmAosLocal, guAosLocal;
  V3* pdW = nullptr; V3* xtW = nullptr; V3* xuW = nullptr;
  double* gmW = nullptr; double* guW = nullptr;

  if (useAtomSoa) {
    // Odd multiple of 8 doubles (64 bytes mod 128) prevents 4 KB L1D set-aliasing across the 7..11 SoA planes.
    const size_t stride = maxA ? (((maxA + 7) & ~(size_t)7) | (size_t)8) : 0;
    const size_t nPlanes = bestIsIdentity ? 7 : 11;
    const size_t totalSoa = nPlanes * stride;
    std::vector<double>& soaVec = (totalSoa <= kMaxScratchCap) ? scratch.soaBuf : soaLocal;
    soaVec.resize(totalSoa);
    double* soaBase = totalSoa ? soaVec.data() : nullptr;
    pdX = soaBase ? soaBase + 0 * stride : nullptr;
    pdY = soaBase ? soaBase + 1 * stride : nullptr;
    pdZ = soaBase ? soaBase + 2 * stride : nullptr;
    xtX = soaBase ? soaBase + 3 * stride : nullptr;
    xtY = soaBase ? soaBase + 4 * stride : nullptr;
    xtZ = soaBase ? soaBase + 5 * stride : nullptr;
    gmW = soaBase ? soaBase + 6 * stride : nullptr;
    xuX = (!bestIsIdentity && soaBase) ? soaBase + 7 * stride : nullptr;
    xuY = (!bestIsIdentity && soaBase) ? soaBase + 8 * stride : nullptr;
    xuZ = (!bestIsIdentity && soaBase) ? soaBase + 9 * stride : nullptr;
    guW = (!bestIsIdentity && soaBase) ? soaBase + 10 * stride : nullptr;
  } else {
    const bool useAosTls = (maxA <= 131072);
    std::vector<V3>& pdAos = useAosTls ? scratch.pdAos : pdAosLocal;
    std::vector<V3>& xtAos = useAosTls ? scratch.xtAos : xtAosLocal;
    std::vector<double>& gmAos = useAosTls ? scratch.gmAos : gmAosLocal;
    pdAos.resize(maxA);
    xtAos.resize(maxA);
    gmAos.resize(maxA);
    pdW = maxA ? pdAos.data() : nullptr;
    xtW = maxA ? xtAos.data() : nullptr;
    gmW = maxA ? gmAos.data() : nullptr;
    if (!bestIsIdentity) {
      std::vector<V3>& xuAos = useAosTls ? scratch.xuAos : xuAosLocal;
      std::vector<double>& guAos = useAosTls ? scratch.guAos : guAosLocal;
      xuAos.resize(maxA);
      guAos.resize(maxA);
      xuW = maxA ? xuAos.data() : nullptr;
      guW = maxA ? guAos.data() : nullptr;
    }
  }

  std::vector<std::pair<size_t, size_t>> res;
  if (!P.perms.empty() && maxA > 0) res.reserve((size_t)m);

  const std::string* namePtr = P.name.data();
  const size_t nameSz = P.name.size();
  const double* pxtPtr = P.xt.data();
  const double* pgmPtr = P.gm.data();
  const double* xpPtr = xp.data();
  size_t A = 0;
  std::pair<int, int> prevComp = {0, 0};
  const bool trackRes = !P.perms.empty();
  const size_t pxtAtoms = P.xt.size() / 3;
  const size_t pgmAtoms = P.gm.size();
  if (useAtomSoa) {
    for (int k = 0; k < m; ++k) {
#if defined(__GNUC__) || defined(__clang__)
      if (k + 2 < m) {
        const size_t ntPref = (size_t)keep[k + 2] * D;
        const size_t nuPref = (size_t)tokMatched[k + 2] * D;
        if (ntPref < nameSz) __builtin_prefetch(namePtr + ntPref, 0, 1);
        if (nuPref < pxtAtoms) __builtin_prefetch(pxtPtr + nuPref * 3, 0, 1);
        if (!bestIsIdentity && ntPref < pxtAtoms) __builtin_prefetch(pxtPtr + ntPref * 3, 0, 1);
      }
#endif
      const int t = keep[k];
      const int u = tokMatched[k];
      const size_t tBase = (size_t)t * D;
      const size_t uBase = (size_t)u * D;
      const size_t kBase = (size_t)k * D;
      const size_t aStart = A;
      if (bestIsIdentity) {
        if (tBase + (size_t)D <= nameSz && kBase + (size_t)D <= xpAtoms &&
            uBase + (size_t)D <= pxtAtoms && uBase + (size_t)D <= pgmAtoms) {
          const std::string* nt = namePtr + tBase;
          const double* xpK = xpPtr + kBase * 3;
          const double* xtU = pxtPtr + uBase * 3;
          const double* gmU = pgmPtr + uBase;
          for (int s = 0; s < D; ++s) {
            if (nt[s].empty()) continue;
            atomW[A] = {k, s};
            pdX[A] = xpK[(size_t)s * 3 + 0];
            pdY[A] = xpK[(size_t)s * 3 + 1];
            pdZ[A] = xpK[(size_t)s * 3 + 2];
            xtX[A] = xtU[(size_t)s * 3 + 0];
            xtY[A] = xtU[(size_t)s * 3 + 1];
            xtZ[A] = xtU[(size_t)s * 3 + 2];
            gmW[A] = gmU[s];
            ++A;
          }
        } else {
          for (int s = 0; s < D; ++s) {
            const size_t tSlot = tBase + (size_t)s;
            const size_t uSlot = uBase + (size_t)s;
            const size_t kSlot = kBase + (size_t)s;
            if (tSlot >= nameSz || namePtr[tSlot].empty()) continue;
            if (kSlot >= xpAtoms || uSlot >= pxtAtoms || uSlot >= pgmAtoms) continue;
            atomW[A] = {k, s};
            pdX[A] = xpPtr[kSlot * 3 + 0];
            pdY[A] = xpPtr[kSlot * 3 + 1];
            pdZ[A] = xpPtr[kSlot * 3 + 2];
            xtX[A] = pxtPtr[uSlot * 3 + 0];
            xtY[A] = pxtPtr[uSlot * 3 + 1];
            xtZ[A] = pxtPtr[uSlot * 3 + 2];
            gmW[A] = pgmPtr[uSlot];
            ++A;
          }
        }
      } else {
        if (tBase + (size_t)D <= nameSz && kBase + (size_t)D <= xpAtoms &&
            uBase + (size_t)D <= pxtAtoms && uBase + (size_t)D <= pgmAtoms &&
            tBase + (size_t)D <= pxtAtoms && tBase + (size_t)D <= pgmAtoms) {
          const std::string* nt = namePtr + tBase;
          const double* xpK = xpPtr + kBase * 3;
          const double* xtU = pxtPtr + uBase * 3;
          const double* gmU = pgmPtr + uBase;
          const double* xtT = pxtPtr + tBase * 3;
          const double* gmT = pgmPtr + tBase;
          for (int s = 0; s < D; ++s) {
            if (nt[s].empty()) continue;
            atomW[A] = {k, s};
            pdX[A] = xpK[(size_t)s * 3 + 0];
            pdY[A] = xpK[(size_t)s * 3 + 1];
            pdZ[A] = xpK[(size_t)s * 3 + 2];
            xtX[A] = xtU[(size_t)s * 3 + 0];
            xtY[A] = xtU[(size_t)s * 3 + 1];
            xtZ[A] = xtU[(size_t)s * 3 + 2];
            gmW[A] = gmU[s];
            xuX[A] = xtT[(size_t)s * 3 + 0];
            xuY[A] = xtT[(size_t)s * 3 + 1];
            xuZ[A] = xtT[(size_t)s * 3 + 2];
            guW[A] = gmT[s];
            ++A;
          }
        } else {
          for (int s = 0; s < D; ++s) {
            const size_t tSlot = tBase + (size_t)s;
            const size_t uSlot = uBase + (size_t)s;
            const size_t kSlot = kBase + (size_t)s;
            if (tSlot >= nameSz || namePtr[tSlot].empty()) continue;
            if (kSlot >= xpAtoms || uSlot >= pxtAtoms || uSlot >= pgmAtoms ||
                tSlot >= pxtAtoms || tSlot >= pgmAtoms) continue;
            atomW[A] = {k, s};
            pdX[A] = xpPtr[kSlot * 3 + 0];
            pdY[A] = xpPtr[kSlot * 3 + 1];
            pdZ[A] = xpPtr[kSlot * 3 + 2];
            xtX[A] = pxtPtr[uSlot * 3 + 0];
            xtY[A] = pxtPtr[uSlot * 3 + 1];
            xtZ[A] = pxtPtr[uSlot * 3 + 2];
            gmW[A] = pgmPtr[uSlot];
            xuX[A] = pxtPtr[tSlot * 3 + 0];
            xuY[A] = pxtPtr[tSlot * 3 + 1];
            xuZ[A] = pxtPtr[tSlot * 3 + 2];
            guW[A] = pgmPtr[tSlot];
            ++A;
          }
        }
      }
      if (trackRes && A > aStart) {
        const auto comp = component(t);
        if (res.empty() || comp != prevComp) {
          res.push_back({aStart, A});
          prevComp = comp;
        } else {
          res.back().second = A;
        }
      }
    }
  } else {
    for (int k = 0; k < m; ++k) {
      const int t = keep[k];
      const int u = tokMatched[k];
      const size_t tBase = (size_t)t * D;
      const size_t uBase = (size_t)u * D;
      const size_t kBase = (size_t)k * D;
      const size_t aStart = A;
      if (bestIsIdentity) {
        if (tBase + (size_t)D <= nameSz && kBase + (size_t)D <= xpAtoms &&
            uBase + (size_t)D <= pxtAtoms && uBase + (size_t)D <= pgmAtoms) {
          const std::string* nt = namePtr + tBase;
          const double* xpK = xpPtr + kBase * 3;
          const double* xtU = pxtPtr + uBase * 3;
          const double* gmU = pgmPtr + uBase;
          for (int s = 0; s < D; ++s) {
            if (nt[s].empty()) continue;
            atomW[A] = {k, s};
            const size_t s3 = (size_t)s * 3;
            pdW[A] = {xpK[s3], xpK[s3 + 1], xpK[s3 + 2]};
            xtW[A] = {xtU[s3], xtU[s3 + 1], xtU[s3 + 2]};
            gmW[A] = gmU[s];
            ++A;
          }
        } else {
          for (int s = 0; s < D; ++s) {
            const size_t tSlot = tBase + (size_t)s;
            const size_t uSlot = uBase + (size_t)s;
            const size_t kSlot = kBase + (size_t)s;
            if (tSlot >= nameSz || namePtr[tSlot].empty()) continue;
            if (kSlot >= xpAtoms || uSlot >= pxtAtoms || uSlot >= pgmAtoms) continue;
            atomW[A] = {k, s};
            pdW[A] = {xpPtr[kSlot * 3], xpPtr[kSlot * 3 + 1], xpPtr[kSlot * 3 + 2]};
            xtW[A] = {pxtPtr[uSlot * 3], pxtPtr[uSlot * 3 + 1], pxtPtr[uSlot * 3 + 2]};
            gmW[A] = pgmPtr[uSlot];
            ++A;
          }
        }
      } else {
        if (tBase + (size_t)D <= nameSz && kBase + (size_t)D <= xpAtoms &&
            uBase + (size_t)D <= pxtAtoms && uBase + (size_t)D <= pgmAtoms &&
            tBase + (size_t)D <= pxtAtoms && tBase + (size_t)D <= pgmAtoms) {
          const std::string* nt = namePtr + tBase;
          const double* xpK = xpPtr + kBase * 3;
          const double* xtU = pxtPtr + uBase * 3;
          const double* gmU = pgmPtr + uBase;
          const double* xtT = pxtPtr + tBase * 3;
          const double* gmT = pgmPtr + tBase;
          for (int s = 0; s < D; ++s) {
            if (nt[s].empty()) continue;
            atomW[A] = {k, s};
            const size_t s3 = (size_t)s * 3;
            pdW[A] = {xpK[s3], xpK[s3 + 1], xpK[s3 + 2]};
            xtW[A] = {xtU[s3], xtU[s3 + 1], xtU[s3 + 2]};
            gmW[A] = gmU[s];
            xuW[A] = {xtT[s3], xtT[s3 + 1], xtT[s3 + 2]};
            guW[A] = gmT[s];
            ++A;
          }
        } else {
          for (int s = 0; s < D; ++s) {
            const size_t tSlot = tBase + (size_t)s;
            const size_t uSlot = uBase + (size_t)s;
            const size_t kSlot = kBase + (size_t)s;
            if (tSlot >= nameSz || namePtr[tSlot].empty()) continue;
            if (kSlot >= xpAtoms || uSlot >= pxtAtoms || uSlot >= pgmAtoms ||
                tSlot >= pxtAtoms || tSlot >= pgmAtoms) continue;
            atomW[A] = {k, s};
            pdW[A] = {xpPtr[kSlot * 3], xpPtr[kSlot * 3 + 1], xpPtr[kSlot * 3 + 2]};
            xtW[A] = {pxtPtr[uSlot * 3], pxtPtr[uSlot * 3 + 1], pxtPtr[uSlot * 3 + 2]};
            gmW[A] = pgmPtr[uSlot];
            xuW[A] = {pxtPtr[tSlot * 3], pxtPtr[tSlot * 3 + 1], pxtPtr[tSlot * 3 + 2]};
            guW[A] = pgmPtr[tSlot];
            ++A;
          }
        }
      }
      if (trackRes && A > aStart) {
        const auto comp = component(t);
        if (res.empty() || comp != prevComp) {
          res.push_back({aStart, A});
          prevComp = comp;
        } else {
          res.back().second = A;
        }
      }
    }
  }

  bool haveCachedRigid = false;
  Rigid cachedRigid;
  if (!bestIsIdentity) {
    Rigid rPerm, rUnperm;
    if (useAtomSoa) {
      R.permutedRmsd = detail::alignedRmsdSoa(pdX, pdY, pdZ, xtX, xtY, xtZ, gmW, A, 1e-8, rPerm);
      R.unpermutedRmsd = detail::alignedRmsdSoa(pdX, pdY, pdZ, xuX, xuY, xuZ, guW, A, 1e-8, rUnperm);
    } else {
      R.permutedRmsd = alignedRmsdPtr(pdW, xtW, gmW, A, 1e-8, rPerm);
      R.unpermutedRmsd = alignedRmsdPtr(pdW, xuW, guW, A, 1e-8, rUnperm);
    }
    if (!(R.unpermutedRmsd - R.permutedRmsd >= 1e-12)) {
      R.reverted = true;
      for (int pi = 0; pi < numPredMols; ++pi) bestTruth[pi] = predAsyms[pi];
      for (int k = 0; k < m; ++k) tokMatched[k] = keep[k];
      if (useAtomSoa) {
        xtX = xuX; xtY = xuY; xtZ = xuZ; gmW = guW;
      } else {
        xtW = xuW; gmW = guW;
      }
      cachedRigid = rUnperm;
      haveCachedRigid = true;
    } else {
      R.permuted = true;
      cachedRigid = rPerm;
      haveCachedRigid = true;
    }
  }
  for (int pi = 0; pi < numPredMols; ++pi) R.match.emplace_hint(R.match.end(), predAsyms[pi], bestTruth[pi]);

  // ---- the atoms (AtomPermutation): residues by reference space, in the crop's order
  // The featuriser can move a residue to another chain. Truth atoms and perms.txt use its original chain.
  struct SymSpan { size_t lo, hi, permOff, nNonIdPerms; };  // identity is implicit (q == 0)
  std::vector<SymSpan> syms;
  std::vector<int> permPool;
  if (!P.perms.empty() && A > 0) {

    struct NameSlot { std::string_view name; int slot; };
    struct BaseSeen { std::string_view name; size_t seenRow; int basePos; };
    std::vector<NameSlot> idxVec;
    std::vector<BaseSeen> seenVec;
    std::vector<int> baseToSlot;
    std::vector<int> rowPerm;
    std::vector<int> candPermsFlat;
    std::vector<int> permOrder;
    std::vector<char> hit;
    std::string_view smallNames[32];
    uint64_t smallPack[32];
    uint64_t basePack[16];
    std::string_view baseViews[16];

    auto pitCursor = P.perms.end();
    auto findPerms = [&](const std::pair<int, int>& key) -> decltype(P.perms.end()) {
      if (pitCursor != P.perms.end()) {
        if (pitCursor->first == key) return pitCursor;
        if (pitCursor->first.first == key.first && pitCursor->first.second < key.second &&
            (int64_t)key.second - (int64_t)pitCursor->first.second <= 4) {
          auto it = pitCursor;
          for (int step = 0; step < 2; ++step) {
            auto nxt = std::next(it);
            if (nxt == P.perms.end()) { pitCursor = nxt; return pitCursor; }
            if (nxt->first == key) { pitCursor = nxt; return pitCursor; }
            if (nxt->first > key) { pitCursor = it; return P.perms.end(); }
            if (nxt->first.first != key.first) break;
            it = nxt;
          }
        }
      }
      auto it = P.perms.find(key);
      if (it != P.perms.end()) pitCursor = it;
      return it;
    };

    const bool hasBonds = !bonds.pinnedVec.empty();
    for (auto [lo, hi] : res) {
      const int n = (int)(hi - lo);
      int resolved = 0;
      for (size_t i = lo; i < hi; ++i) resolved += gmW[i] > 0;
      if (resolved < 3) continue;
      const int t0 = tokMatched[atomW[lo].k];
      auto pit = findPerms(component(t0));
      if (pit == P.perms.end() || pit->second.size() <= 1) continue;

      const auto& rows = pit->second;
      const auto& base = rows[0];
      const size_t B = base.size();
      if (rows.size() == 2 && rows[1].size() != B) continue;
      const bool smallPath = (n <= 32 && B <= 16);

      bool baseUnique = true;
      bool allPack7 = smallPath;
      baseToSlot.resize(B);

      if (smallPath) {
        for (size_t q = 0; q < B; ++q) {
          const std::string_view bq = base[q];
          baseViews[q] = bq;
          if (bq.size() <= 7) basePack[q] = detail::packSmallName7(bq);
          else allPack7 = false;
        }
        if (allPack7) {
          for (size_t q = 0; q < B && baseUnique; ++q) {
            const uint64_t pq = basePack[q];
            for (size_t r = 0; r < q; ++r) {
              if (basePack[r] == pq) { baseUnique = false; break; }
            }
          }
          if (!baseUnique) continue;
          for (int i = 0; i < n; ++i) {
            const Atom& at = atomW[lo + (size_t)i];
            const std::string_view sv = namePtr[(size_t)keep[at.k] * D + at.s];
            smallNames[i] = sv;
            smallPack[i] = (sv.size() <= 7) ? detail::packSmallName7(sv) : ~0ULL;
          }
          for (size_t q = 0; q < B; ++q) {
            const uint64_t pq = basePack[q];
            int slot = -1;
            for (int i = n; i-- > 0;) {
              if (smallPack[i] == pq) { slot = i; break; }
            }
            baseToSlot[q] = slot;
          }
        } else {
          for (size_t q = 0; q < B && baseUnique; ++q) {
            const std::string_view bq = baseViews[q];
            for (size_t r = 0; r < q; ++r) {
              if (baseViews[r] == bq) { baseUnique = false; break; }
            }
          }
          if (!baseUnique) continue;
          for (int i = 0; i < n; ++i) {
            const Atom& at = atomW[lo + (size_t)i];
            smallNames[i] = namePtr[(size_t)keep[at.k] * D + at.s];
          }
          for (size_t q = 0; q < B; ++q) {
            const std::string_view bq = baseViews[q];
            int slot = -1;
            for (int i = n; i-- > 0;) {
              if (smallNames[i] == bq) { slot = i; break; }
            }
            baseToSlot[q] = slot;
          }
        }
      } else {
        idxVec.clear();
        idxVec.reserve((size_t)n);
        for (int i = 0; i < n; ++i) {
          const Atom& at = atomW[lo + (size_t)i];
          idxVec.push_back({namePtr[(size_t)keep[at.k] * D + at.s], i});
        }
        std::stable_sort(idxVec.begin(), idxVec.end(), [](const NameSlot& x, const NameSlot& y) {
          return x.name < y.name;
        });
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

        seenVec.clear();
        seenVec.reserve(B);
        for (size_t q = 0; q < B; ++q) seenVec.push_back({base[q], 0, (int)q});
        std::sort(seenVec.begin(), seenVec.end(), [](const BaseSeen& x, const BaseSeen& y) {
          return x.name < y.name;
        });
        for (size_t i = 1; i < B; ++i) {
          if (seenVec[i].name == seenVec[i - 1].name) { baseUnique = false; break; }
        }
        if (baseUnique) {
          for (size_t q = 0; q < B; ++q) baseToSlot[q] = findIdx(base[q]);
        }
      }

      if (!baseUnique) continue;

      const bool singleRow = (rows.size() == 2);
      if (!singleRow) candPermsFlat.clear();
      int nCand = 0;
      rowPerm.resize((size_t)n);

      for (size_t row = 1; row < rows.size(); ++row) {
        const auto& nm = rows[row];
        if (nm.size() != B) continue;
        for (int i = 0; i < n; ++i) rowPerm[i] = i;
        bool ok = true;
        if (allPack7) {
          uint32_t seenMask = 0;
          for (size_t q = 0; q < B; ++q) {
            const std::string_view nmv = nm[q];
            if (nmv.size() > 7) { ok = false; break; }
            const uint64_t np = detail::packSmallName7(nmv);
            int bi = -1;
            for (size_t r = 0; r < B; ++r) {
              if (basePack[r] == np) { bi = (int)r; break; }
            }
            if (bi < 0 || (seenMask & (1u << bi))) { ok = false; break; }
            seenMask |= (1u << bi);
            const int aSlot = baseToSlot[q];
            if (aSlot < 0) continue;
            const int bSlot = baseToSlot[bi];
            if (bSlot < 0) { ok = false; break; }
            if (hasBonds && aSlot != bSlot) {
              const Atom& atom = atomW[lo + (size_t)aSlot];
              if (bonds.isPinned(tokMatched[atom.k] * D + atom.s)) { ok = false; break; }
            }
            rowPerm[aSlot] = bSlot;
          }
        } else if (smallPath) {
          uint32_t seenMask = 0;
          for (size_t q = 0; q < B; ++q) {
            const std::string_view nmv = nm[q];
            int bi = -1;
            for (size_t r = 0; r < B; ++r) {
              if (baseViews[r] == nmv) { bi = (int)r; break; }
            }
            if (bi < 0 || (seenMask & (1u << bi))) { ok = false; break; }
            seenMask |= (1u << bi);
            const int aSlot = baseToSlot[q];
            if (aSlot < 0) continue;
            const int bSlot = baseToSlot[bi];
            if (bSlot < 0) { ok = false; break; }
            if (hasBonds && aSlot != bSlot) {
              const Atom& atom = atomW[lo + (size_t)aSlot];
              if (bonds.isPinned(tokMatched[atom.k] * D + atom.s)) { ok = false; break; }
            }
            rowPerm[aSlot] = bSlot;
          }
        } else {
          for (size_t q = 0; q < B; ++q) {
            const std::string_view nmv = nm[q];
            auto tit = std::lower_bound(seenVec.begin(), seenVec.end(), nmv, [](const BaseSeen& x, std::string_view v) {
              return x.name < v;
            });
            if (tit == seenVec.end() || tit->name != nmv || tit->seenRow == row) { ok = false; break; }
            tit->seenRow = row;
            const int aSlot = baseToSlot[q];
            if (aSlot < 0) continue;
            const int bSlot = baseToSlot[tit->basePos];
            if (bSlot < 0) { ok = false; break; }
            if (hasBonds && aSlot != bSlot) {
              const Atom& atom = atomW[lo + (size_t)aSlot];
              if (bonds.isPinned(tokMatched[atom.k] * D + atom.s)) { ok = false; break; }
            }
            rowPerm[aSlot] = bSlot;
          }
        }
        if (!ok) continue;
        if (smallPath) {
          uint32_t hitMask = 0;
          for (int i = 0; i < n; ++i) hitMask |= (1u << rowPerm[i]);
          const uint32_t wantMask = (n == 32) ? ~0u : ((1u << n) - 1u);
          if (hitMask != wantMask) continue;
        } else {
          hit.assign((size_t)n, 0);
          int hitCnt = 0;
          for (int i = 0; i < n; ++i) {
            const int v = rowPerm[i];
            if (!hit[v]) { hit[v] = 1; ++hitCnt; }
          }
          if (hitCnt != n) continue;
        }
        bool movesResolved = false;
        for (int i = 0; i < n; ++i) {
          if (rowPerm[i] != i && gmW[lo + (size_t)i] > 0) { movesResolved = true; break; }
        }
        if (!movesResolved) continue;
        if (singleRow) {
          const size_t permOff = permPool.size();
          permPool.insert(permPool.end(), rowPerm.begin(), rowPerm.end());
          syms.push_back({lo, hi, permOff, 1});
          nCand = 1;
          break;
        }
        candPermsFlat.insert(candPermsFlat.end(), rowPerm.begin(), rowPerm.end());
        ++nCand;
      }

      if (singleRow || nCand == 0) continue;
      const size_t permOff = permPool.size();
      if (nCand == 1) {
        permPool.insert(permPool.end(), candPermsFlat.begin(), candPermsFlat.end());
        syms.push_back({lo, hi, permOff, 1});
      } else {
        permOrder.resize((size_t)nCand);
        for (int c = 0; c < nCand; ++c) permOrder[c] = c;
        const int* flatPtr = candPermsFlat.data();
        std::sort(permOrder.begin(), permOrder.end(), [&](int a, int b) {
          const int* pa = flatPtr + (size_t)a * n;
          const int* pb = flatPtr + (size_t)b * n;
          for (int i = 0; i < n; ++i) if (pa[i] != pb[i]) return pa[i] < pb[i];
          return false;
        });
        size_t nUniq = 0;
        int prev = -1;
        for (int idx : permOrder) {
          if (prev >= 0 && std::memcmp(flatPtr + (size_t)prev * n, flatPtr + (size_t)idx * n, (size_t)n * sizeof(int)) == 0) continue;
          permPool.insert(permPool.end(), flatPtr + (size_t)idx * n, flatPtr + (size_t)(idx + 1) * n);
          prev = idx;
          ++nUniq;
        }
        if (nUniq > 0) syms.push_back({lo, hi, permOff, nUniq});
      }
    }
  }

  R.residuesWithSymmetry = (int)syms.size();
  double sw = 0;
  for (size_t i = 0; i < A; ++i) sw += gmW[i];
  if (!syms.empty() && sw >= 3) {
    const Rigid T = haveCachedRigid
                        ? cachedRigid
                        : (useAtomSoa ? detail::kabschSoa(pdX, pdY, pdZ, xtX, xtY, xtZ, gmW, A)
                                      : kabschPtr(pdW, xtW, gmW, A));
    const double r00 = T.R[0][0], r01 = T.R[0][1], r02 = T.R[0][2], t0 = T.t[0];
    const double r10 = T.R[1][0], r11 = T.R[1][1], r12 = T.R[1][2], t1 = T.t[1];
    const double r20 = T.R[2][0], r21 = T.R[2][1], r22 = T.R[2][2], t2 = T.t[2];
    if (useAtomSoa) {
      std::vector<double> tpdX, tpdY, tpdZ, idTerm, idMask;
      std::vector<double> tmpX, tmpY, tmpZ, tmpG;
#if defined(PXPERM_X86_RUNTIME_SIMD)
      const int slSym = detail::simdLevel();
      const bool ctSym = detail::tuUsesFpContract();
#endif
      for (const SymSpan& S : syms) {
        const int n = (int)(S.hi - S.lo);
        tpdX.resize((size_t)n);
        tpdY.resize((size_t)n);
        tpdZ.resize((size_t)n);
        idTerm.resize((size_t)n);
        idMask.resize((size_t)n);
        const double* pxS = pdX + S.lo;
        const double* pyS = pdY + S.lo;
        const double* pzS = pdZ + S.lo;
        double* txP = tpdX.data();
        double* tyP = tpdY.data();
        double* tzP = tpdZ.data();
#if defined(PXPERM_X86_RUNTIME_SIMD)
        if (slSym >= 1 && n >= 4) {
          if (ctSym) {
            detail::transformPointsAvx2Fma(pxS, pyS, pzS, n, r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2, txP, tyP, tzP);
          } else {
            detail::transformPointsAvx2NoFma(pxS, pyS, pzS, n, r00, r01, r02, t0, r10, r11, r12, t1, r20, r21, r22, t2, txP, tyP, tzP);
          }
        } else
#endif
        {
          for (int i = 0; i < n; ++i) {
            const double px = pxS[i], py = pyS[i], pz = pzS[i];
            txP[i] = ((t0 + r00 * px) + r01 * py) + r02 * pz;
            tyP[i] = ((t1 + r10 * px) + r11 * py) + r12 * pz;
            tzP[i] = ((t2 + r20 * px) + r21 * py) + r22 * pz;
          }
        }
        const double* xtXS = xtX + S.lo;
        const double* xtYS = xtY + S.lo;
        const double* xtZS = xtZ + S.lo;
        const double* gmS = gmW + S.lo;
        double bestR = std::numeric_limits<double>::infinity();
        size_t pick = 0;
        {
          double s = 0, c = 0;
          for (int i = 0; i < n; ++i) {
            const double gj = gmS[i];
            if (!(gj > 0)) { idMask[i] = 0.0; continue; }
            const double d0 = txP[i] - xtXS[i], d1 = tyP[i] - xtYS[i], d2v = tzP[i] - xtZS[i];
            double dd = 0; dd += d0 * d0; dd += d1 * d1; dd += d2v * d2v;
            const double term = dd * gj;
            idTerm[i] = term;
            idMask[i] = gj;
            s += term;
            c += gj;
          }
          const double r = detail::fastSqrt(s / c + 1e-8);
          if (r < bestR) { bestR = r; pick = 0; }
        }
        for (size_t q = 0; q < S.nNonIdPerms; ++q) {
          double s = 0, c = 0;
          const int* pq = permPool.data() + S.permOff + q * (size_t)n;
          for (int i = 0; i < n; ++i) {
            const int pqi = pq[i];
            if (pqi == i) {
              const double gj = idMask[i];
              if (gj > 0) { s += idTerm[i]; c += gj; }
            } else {
              const double gj = gmS[pqi];
              if (!(gj > 0)) continue;
              const double d0 = txP[i] - xtXS[pqi], d1 = tyP[i] - xtYS[pqi], d2v = tzP[i] - xtZS[pqi];
              double dd = 0; dd += d0 * d0; dd += d1 * d1; dd += d2v * d2v;
              s += dd * gj;
              c += gj;
            }
          }
          const double r = detail::fastSqrt(s / c + 1e-8);
          if (r < bestR) { bestR = r; pick = q + 1; }
        }
        if (pick > 0) {
          ++R.residuesPermuted;
          tmpX.assign(xtXS, xtXS + n);
          tmpY.assign(xtYS, xtYS + n);
          tmpZ.assign(xtZS, xtZS + n);
          tmpG.assign(gmS, gmS + n);
          const int* pq = permPool.data() + S.permOff + (pick - 1) * (size_t)n;
          for (int i = 0; i < n; ++i) {
            const int src = pq[i];
            xtX[S.lo + (size_t)i] = tmpX[src];
            xtY[S.lo + (size_t)i] = tmpY[src];
            xtZ[S.lo + (size_t)i] = tmpZ[src];
            gmW[S.lo + (size_t)i] = tmpG[src];
          }
        }
      }
    } else {
      std::vector<V3> tpd, tmpX;
      std::vector<double> idTerm, idMask, tmpG;
      for (const SymSpan& S : syms) {
        const int n = (int)(S.hi - S.lo);
        tpd.resize((size_t)n);
        idTerm.resize((size_t)n);
        idMask.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
          const V3& p = pdW[S.lo + (size_t)i];
          tpd[i] = {((t0 + r00 * p[0]) + r01 * p[1]) + r02 * p[2],
                    ((t1 + r10 * p[0]) + r11 * p[1]) + r12 * p[2],
                    ((t2 + r20 * p[0]) + r21 * p[1]) + r22 * p[2]};
        }
        const V3* xtS = xtW + S.lo;
        const double* gmS = gmW + S.lo;
        double bestR = std::numeric_limits<double>::infinity();
        size_t pick = 0;
        {
          double s = 0, c = 0;
          for (int i = 0; i < n; ++i) {
            const double gj = gmS[i];
            if (!(gj > 0)) { idMask[i] = 0.0; continue; }
            const double term = d2(tpd[i], xtS[i]) * gj;
            idTerm[i] = term;
            idMask[i] = gj;
            s += term;
            c += gj;
          }
          const double r = detail::fastSqrt(s / c + 1e-8);
          if (r < bestR) { bestR = r; pick = 0; }
        }
        for (size_t q = 0; q < S.nNonIdPerms; ++q) {
          double s = 0, c = 0;
          const int* pq = permPool.data() + S.permOff + q * (size_t)n;
          for (int i = 0; i < n; ++i) {
            const int pqi = pq[i];
            if (pqi == i) {
              const double gj = idMask[i];
              if (gj > 0) { s += idTerm[i]; c += gj; }
            } else {
              const double gj = gmS[pqi];
              if (!(gj > 0)) continue;
              s += d2(tpd[i], xtS[pqi]) * gj;
              c += gj;
            }
          }
          const double r = detail::fastSqrt(s / c + 1e-8);
          if (r < bestR) { bestR = r; pick = q + 1; }
        }
        if (pick > 0) {
          ++R.residuesPermuted;
          tmpX.assign(xtS, xtS + n);
          tmpG.assign(gmS, gmS + n);
          const int* pq = permPool.data() + S.permOff + (pick - 1) * (size_t)n;
          for (int i = 0; i < n; ++i) {
            const int src = pq[i];
            xtW[S.lo + (size_t)i] = tmpX[src];
            gmW[S.lo + (size_t)i] = tmpG[src];
          }
        }
      }
    }
  }

  const size_t outSlots = (m > 0 && D > 0) ? (size_t)m * (size_t)D : 0;
  xtOut.assign(outSlots * 3, 0);
  gmOut.assign(outSlots, 0);
  double* xtOutPtr = xtOut.data();
  double* gmOutPtr = gmOut.data();
  if (useAtomSoa) {
    for (size_t i = 0; i < A; ++i) {
      const size_t o = (size_t)atomW[i].k * D + atomW[i].s;
      xtOutPtr[o * 3 + 0] = xtX[i];
      xtOutPtr[o * 3 + 1] = xtY[i];
      xtOutPtr[o * 3 + 2] = xtZ[i];
      gmOutPtr[o] = gmW[i];
    }
  } else {
    for (size_t i = 0; i < A; ++i) {
      const size_t o = (size_t)atomW[i].k * D + atomW[i].s;
      xtOutPtr[o * 3 + 0] = xtW[i][0];
      xtOutPtr[o * 3 + 1] = xtW[i][1];
      xtOutPtr[o * 3 + 2] = xtW[i][2];
      gmOutPtr[o] = gmW[i];
    }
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
PXPERM_API Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, std::mt19937_64& gen, bool spatial,
                           std::string* reportText = nullptr) {
  return permuteTruth(P, keep, xp, xtOut, gmOut, [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(gen); },
                      spatial, reportText);
}

#undef PXPERM_API
#endif

}  // namespace pxperm
