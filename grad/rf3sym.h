// RoseTTAFold3's truth symmetry resolution on a rollout sample (foundry models/rf3/src/rf3/loss/af3_losses.py), run by
// its confidence stage only (RF3TrainerWithConfidence.training_step: subunit, then residue):
//   subunits   SubunitSymmetryResolution - the molecule instance with the most atoms in the crop is the source; its
//              prediction is Kabsch-aligned (SVD) onto each equivalent truth instance (more than 3 resolved atoms), each
//              alignment a candidate transform; every instance pair's centres - the truth's (instance i's atoms where
//              j is in the crop and i is resolved) moved by the transform, the prediction's (j's in the crop where i is
//              resolved) - give distances; per transform the instances are matched greedily within each entity (the
//              entities in rising order of their modelled atoms, the pair of least distance first, its row and column
//              then struck, each match costed by the distance times the k-th instance's modelled count - as written);
//              the cheapest transform's matching is the truth's relabelling
//   residues   ResidueSymmetryResolution - each automorphism group in turn: of its permutations the one whose
//              distances from the group's atoms to every other atom best match the prediction's (squared difference,
//              unresolved pairs 0, clamped at 15, meaned over every pair) relabels the truth, later groups seeing it
// A molecule is a chain here (asym; RF3 joins covalently bonded chains), its entity the chain's; the instances of one
// entity have the same atoms in the same order (the dense layout, as RF3 assumes its atom arrays are); the automorphisms
// are the example's perms (RDKit's symmetry classes - RF3's are networkx's graph automorphisms, the same here).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include "of3perm.h"

namespace rf3sym {

// a 3x3 SVD by scale-normalized one-sided Jacobi on C (C = U S V^T)
inline void svd3(const double input[3][3], double U[3][3], double S[3], double V[3][3]) {
  double scale = 0;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    if (!std::isfinite(input[i][j])) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (int a = 0; a < 3; ++a) { S[a] = nan; for (int b = 0; b < 3; ++b) U[a][b] = V[a][b] = nan; }
      return;
    }
    scale = std::max(scale, std::fabs(input[i][j]));
  }
  if (scale == 0.0) {
    for (int i = 0; i < 3; ++i) { S[i] = 0; for (int j = 0; j < 3; ++j) U[i][j] = V[i][j] = i == j ? 1.0 : 0.0; }
    return;
  }
  double W[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { W[i][j] = input[i][j] / scale; V[i][j] = i == j ? 1.0 : 0.0; }
  for (int sweep = 0; sweep < 60; ++sweep) {
    bool rotated = false;
    for (int p = 0; p < 3; ++p) for (int q = p + 1; q < 3; ++q) {
      double a = 0, b = 0, g = 0;
      for (int i = 0; i < 3; ++i) { a += W[i][p] * W[i][p]; b += W[i][q] * W[i][q]; g += W[i][p] * W[i][q]; }
      if (g * g <= 1e-30 * a * b) continue;
      rotated = true;
      const double th = (b - a) / (2 * g);
      const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::hypot(th, 1.0));
      const double c = 1 / std::hypot(t, 1.0), s = t * c;
      for (int i = 0; i < 3; ++i) { const double wp = W[i][p], wq = W[i][q]; W[i][p] = c * wp - s * wq; W[i][q] = s * wp + c * wq; }
      for (int i = 0; i < 3; ++i) { const double vp = V[i][p], vq = V[i][q]; V[i][p] = c * vp - s * vq; V[i][q] = s * vp + c * vq; }
    }
    if (!rotated) break;
  }
  double colNorm2[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) colNorm2[k] += W[i][k] * W[i][k];
  int o[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) if (colNorm2[o[j]] > colNorm2[o[i]]) std::swap(o[i], o[j]);
  double Ws[3][3], Vs[3][3];
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) { Ws[i][k] = W[i][o[k]]; Vs[i][k] = V[i][o[k]]; }
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { V[i][k] = Vs[i][k]; U[i][k] = 0; }
  for (int k = 0; k < 3; ++k) {
    double u[3] = {Ws[0][k], Ws[1][k], Ws[2][k]};
    for (int pass = 0; pass < 2; ++pass) {
      for (int j = 0; j < k; ++j) {
        double dot = 0; for (int i = 0; i < 3; ++i) dot += u[i] * U[i][j];
        for (int i = 0; i < 3; ++i) u[i] -= dot * U[i][j];
      }
    }
    double nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (nu < 1e-14) {   // (a degenerate direction: complete an orthonormal basis from earlier columns)
      S[k] = 0;
      if (k == 0) {
        u[0] = 1; u[1] = 0; u[2] = 0; nu = 1;
      } else if (k == 1) {
        const double e[3] = {std::fabs(U[0][0]) < 0.9 ? 1.0 : 0.0, std::fabs(U[0][0]) < 0.9 ? 0.0 : 1.0, 0.0};
        u[0] = U[1][0] * e[2] - U[2][0] * e[1];
        u[1] = U[2][0] * e[0] - U[0][0] * e[2];
        u[2] = U[0][0] * e[1] - U[1][0] * e[0];
        nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      } else {
        u[0] = U[1][0] * U[2][1] - U[2][0] * U[1][1];
        u[1] = U[2][0] * U[0][1] - U[0][0] * U[2][1];
        u[2] = U[0][0] * U[1][1] - U[1][0] * U[0][1];
        nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      }
    } else {
      S[k] = nu * scale;
    }
    for (int i = 0; i < 3; ++i) U[i][k] = u[i] / nu;
  }
}

// _rms_align(fixed, moving): the moving's mean, R (row vectors times R: x' = (x - mean_moving) R + mean_fixed), the fixed's mean
inline void rmsAlign(const std::vector<std::array<double, 3>>& fixed, const std::vector<std::array<double, 3>>& moving,
                     double mm[3], double R[3][3], double mf[3]) {
  const size_t n = fixed.size();
  for (int q = 0; q < 3; ++q) { mm[q] = 0; mf[q] = 0; }
  if (n == 0) {
    for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) R[i][k] = i == k ? 1.0 : 0.0;
    return;
  }
  for (size_t i = 0; i < n; ++i) for (int q = 0; q < 3; ++q) { mm[q] += moving[i][q] / n; mf[q] += fixed[i][q] / n; }
  double C[3][3] = {{0}};
  for (size_t a = 0; a < n; ++a) for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) C[i][k] += (moving[a][i] - mm[i]) * (fixed[a][k] - mf[k]);
  double U[3][3], S[3], V[3][3];
  svd3(C, U, S, V);
  // (torch's svd returns Vh: R = U Vh = U V^T, its sign fixed by det)
  double Rr[3][3];
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { Rr[i][k] = 0; for (int j = 0; j < 3; ++j) Rr[i][k] += U[i][j] * V[k][j]; }
  const double det = Rr[0][0] * (Rr[1][1] * Rr[2][2] - Rr[1][2] * Rr[2][1]) - Rr[0][1] * (Rr[1][0] * Rr[2][2] - Rr[1][2] * Rr[2][0]) +
                     Rr[0][2] * (Rr[1][0] * Rr[2][1] - Rr[1][1] * Rr[2][0]);
  const double f = det > 0 ? 1 : det < 0 ? -1 : 0;
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) R[i][k] = U[i][0] * V[k][0] + U[i][1] * V[k][1] + f * U[i][2] * V[k][2];
}

namespace detail {

// Open-addressed int -> int table safe for all signed int keys (including -1 and INT_MIN).
struct FlatIntMap {
  size_t mask = 0;
  std::vector<int> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2) cap <<= 1;
    mask = cap - 1;
    keys.assign(cap, 0);
    vals.assign(cap, 0);
    used.assign(cap, 0);
  }

  static size_t hashInt(int k, size_t mask) {
    uint64_t x = (uint32_t)k;
    x = (x ^ (x >> 16)) * 0x45d9f3bULL;
    x = (x ^ (x >> 16));
    return (size_t)x & mask;
  }

  int findOrInsert(int k, int nextVal, bool& inserted) {
    size_t s = hashInt(k, mask);
    while (used[s]) {
      if (keys[s] == k) { inserted = false; return vals[s]; }
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = k;
    vals[s] = nextVal;
    inserted = true;
    return nextVal;
  }

  int find(int k) const {
    if (used.empty()) return -1;
    size_t s = hashInt(k, mask);
    while (used[s]) {
      if (keys[s] == k) return vals[s];
      s = (s + 1) & mask;
    }
    return -1;
  }
};

struct PairSizeHash {
  size_t operator()(const std::pair<int, size_t>& p) const noexcept {
    uint64_t h = (uint64_t)(uint32_t)p.first * 0x9e3779b97f4a7c15ULL ^ (uint64_t)p.second;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (size_t)h;
  }
};

inline double distPtr3(const double* a, const double* b) {
  double d2 = 0;
  for (int q = 0; q < 3; ++q) {
    const double e = a[q] - b[q];
    d2 += e * e;
  }
  return std::sqrt(d2);
}

// Reusable spin-first worker team capped to hardware_concurrency() to avoid OS scheduler preemption stalls.
// Every multi-thread dispatch acts as a full generation barrier across all T - 1 helpers so variable useT
// across consecutive batches can never straddle generations or race on fnPtr / caller stack state.
struct ResidueWorkerTeam {
  int T = 1;
  uint64_t curGen = 0;
  // Packed (gen << 16) | useT; useT == 0 with gen > 0 signals shutdown.
  std::atomic<uint64_t> state{0};
  std::atomic<int> doneCnt{0};
  const std::function<void(int, int)>* fnPtr = nullptr;
  std::vector<std::thread> workers;
  std::vector<std::exception_ptr> errors;

  static inline void cpuPause() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#endif
  }

  explicit ResidueWorkerTeam(int maxThreads, bool capToHw = true) {
    const int hw = (int)std::max(1u, std::thread::hardware_concurrency());
    T = std::max(1, capToHw ? std::min(maxThreads, hw) : maxThreads);
    if (T <= 1) return;
    errors.resize((size_t)T);
    workers.reserve((size_t)(T - 1));
    for (int t = 1; t < T; ++t) {
      auto worker = [this, t] {
        uint64_t seenGen = 0;
        while (true) {
          uint64_t s = state.load(std::memory_order_acquire);
          int spins = 0;
          while ((s >> 16) == seenGen) {
            if (++spins < 4096) cpuPause();
            else std::this_thread::yield();
            s = state.load(std::memory_order_acquire);
          }
          seenGen = (s >> 16);
          const int useT = (int)(s & 0xffffu);
          if (useT == 0) return;
          if (t < useT) {
            (*fnPtr)(t, useT);
          }
          doneCnt.fetch_add(1, std::memory_order_acq_rel);
        }
      };
      try { workers.emplace_back(worker); }
      catch (...) { T = t; break; }  // the caller plus the helpers that started
    }
  }

  ~ResidueWorkerTeam() {
    if (T <= 1) return;
    ++curGen;
    state.store(curGen << 16, std::memory_order_release);
    for (auto& w : workers) w.join();
  }

  template <class F>
  void run(int requestedT, const F& f) {
    const int useT = std::min(requestedT, T);
    if (useT <= 1) {
      f(0, 1);
      return;
    }
    // A worker cannot throw through std::thread. The caller must also
    // keep wrap and the batch alive until every helper has acknowledged it.
    std::function<void(int, int)> wrap = [&](int tid, int tot) noexcept {
      try { f(tid, tot); }
      catch (...) { errors[(size_t)tid] = std::current_exception(); }
    };
    fnPtr = &wrap;
    doneCnt.store(0, std::memory_order_relaxed);
    ++curGen;
    state.store((curGen << 16) | (uint64_t)(useT & 0xffff), std::memory_order_release);
    wrap(0, useT);
    int spins = 0;
    while (doneCnt.load(std::memory_order_acquire) < T - 1) {
      if (++spins < 4096) cpuPause();
      else std::this_thread::yield();
    }
    fnPtr = nullptr;
    for (int t = 0; t < useT; ++t) if (errors[(size_t)t]) {
      auto error = errors[(size_t)t];
      std::fill(errors.begin(), errors.end(), std::exception_ptr{});
      std::rethrow_exception(error);
    }
  }
};

}  // namespace detail

// the whole entry (P: its tokens' asym and entity, truth, mask and atom names), the crop (keep: whole-entry tokens),
// one sample's prediction over the crop's dense slots (x); writes the crop's truth and mask (xt, gm)
inline void subunits(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& x, std::vector<double>& xt,
                     std::vector<double>& gm, std::map<int, int>* assigned = nullptr) {
  if (assigned) assigned->clear();
  const int D = P.dense;
  if (P.n <= 0 || D <= 0) return;

  // each instance's atoms in order (token, slot), and where each sits in the crop (-1 out)
  std::vector<int> cropAt((size_t)P.n * D, -1);
  for (size_t a = 0; a < keep.size(); ++a) {
    const size_t base = (size_t)keep[a] * D;
    for (int k = 0; k < D; ++k) cropAt[base + k] = (int)(a * D + k);
  }

  // Group slots by asym in a single flat pass without per-atom std::map lookups.
  detail::FlatIntMap asymToRaw;
  asymToRaw.init((size_t)P.n);
  std::vector<int> rawAsym, rawFirstEnt;
  std::vector<std::vector<size_t>> rawAtoms;
  for (int t = 0; t < P.n; ++t) {
    const int a = P.asym[t];
    bool ins = false;
    const int rid = asymToRaw.findOrInsert(a, (int)rawAsym.size(), ins);
    if (ins) {
      rawAsym.push_back(a);
      rawFirstEnt.push_back(P.ent[t]);  // (a molecule's entity its first token's)
      rawAtoms.emplace_back();
    }
    const size_t base = (size_t)t * D;
    auto& dst = rawAtoms[rid];
    for (int k = 0; k < D; ++k) {
      if (!P.name[base + k].empty()) dst.push_back(base + k);
    }
  }

  // Only chains with >= 1 named atom enter atomsOf / iids, sorted ascending by asym id to match std::map order.
  std::vector<std::pair<int, int>> nonEmpty;
  nonEmpty.reserve(rawAsym.size());
  for (size_t r = 0; r < rawAsym.size(); ++r) {
    if (!rawAtoms[r].empty()) nonEmpty.push_back({rawAsym[r], (int)r});
  }
  if (nonEmpty.empty()) return;  // no source to align, as for an empty transform list
  std::sort(nonEmpty.begin(), nonEmpty.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

  const int N = (int)nonEmpty.size();
  std::vector<int> iids(N), entOf(N);
  std::vector<std::vector<size_t>> atomsOf(N);
  for (int u = 0; u < N; ++u) {
    const int rid = nonEmpty[u].second;
    iids[u] = nonEmpty[u].first;
    entOf[u] = rawFirstEnt[rid];
    atomsOf[u] = std::move(rawAtoms[rid]);
  }

  // (an entity's instances must have the same atoms, as RF3's atom arrays do: one keyed by its first token's entity and
  // its atom count, so a chain whose atoms differ - a featuriser's chain id over two molecules - is its own)
  std::unordered_map<std::pair<int, size_t>, int, detail::PairSizeHash> keyMap;
  keyMap.reserve((size_t)N * 2);
  std::vector<std::vector<int>> byEnt;
  for (int u = 0; u < N; ++u) {
    auto k = std::make_pair(entOf[u], atomsOf[u].size());
    auto [it, ins] = keyMap.emplace(k, (int)byEnt.size());
    if (ins) byEnt.emplace_back();
    entOf[u] = it->second;
    byEnt[it->second].push_back(u);
  }
  const int nEnt = (int)byEnt.size();

  // Pre-pack per-instance resolved truth and crop flags/counts once so centre calculation is contiguous.
  std::vector<double> nmod(N, 0.0);
  std::vector<size_t> nResolved(N, 0);
  std::vector<std::vector<uint8_t>> isInCrop(N), isRes(N);
  for (int u = 0; u < N; ++u) {
    const auto& slots = atomsOf[u];
    const size_t L = slots.size();
    isInCrop[u].resize(L);
    isRes[u].resize(L);
    size_t mc = 0, rc = 0;
    for (size_t p = 0; p < L; ++p) {
      const size_t s = slots[p];
      const uint8_t ic = cropAt[s] >= 0 ? 1 : 0;
      const uint8_t ir = P.gm[s] > 0 ? 1 : 0;
      isInCrop[u][p] = ic;
      isRes[u][p] = ir;
      mc += ic;
      rc += ir;
    }
    nmod[u] = (double)mc;
    nResolved[u] = rc;
  }

  int srcU = 0;
  for (int u = 1; u < N; ++u) if (nmod[u] > nmod[srcU]) srcU = u;

  auto getT = [&](int u, size_t p) -> std::array<double, 3> {
    const size_t off = atomsOf[u][p] * 3;
    return {P.xt[off], P.xt[off + 1], P.xt[off + 2]};
  };
  auto getX = [&](int u, size_t p) -> std::array<double, 3> {
    const size_t off = (size_t)cropAt[atomsOf[u][p]] * 3;
    return {x[off], x[off + 1], x[off + 2]};
  };

  // the transforms: the source's prediction onto each equivalent truth instance
  struct Xf { double mm[3], R[3][3], mf[3]; };
  std::vector<Xf> xf;
  auto finite3 = [](const std::array<double, 3>& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
  };
  auto finiteXf = [](const Xf& f) {
    for (int q = 0; q < 3; ++q) {
      if (!std::isfinite(f.mm[q]) || !std::isfinite(f.mf[q])) return false;
      for (int c = 0; c < 3; ++c) if (!std::isfinite(f.R[q][c])) return false;
    }
    return true;
  };
  std::vector<std::array<double, 3>> fixed, moving;
  const size_t srcLen = atomsOf[srcU].size();
  fixed.reserve(srcLen);
  moving.reserve(srcLen);
  for (int nnU : byEnt[entOf[srcU]]) {
    if (nResolved[nnU] <= 3 || nmod[srcU] <= 3) continue;
    fixed.clear();
    moving.clear();
    const size_t lim = std::min(srcLen, atomsOf[nnU].size());
    for (size_t p = 0; p < lim; ++p) {
      if (!isInCrop[srcU][p] || !isRes[nnU][p]) continue;
      const auto xv = getX(srcU, p), tv = getT(nnU, p);
      if (!finite3(xv) || !finite3(tv)) continue;
      fixed.push_back(xv);
      moving.push_back(tv);
    }
    if (fixed.size() > 3) {
      Xf f;
      rmsAlign(fixed, moving, f.mm, f.R, f.mf);
      if (finiteXf(f)) xf.push_back(f);
    }
  }
  if (xf.empty()) return;  // (nothing to align: the truth as it is)

  // Entities ordered in rising order of their modelled atoms; only entities with nRes > 0 participate in matching.
  std::vector<double> byEquiv(nEnt, 0.0);
  std::vector<int> entNRes(nEnt, 0);
  for (int e = 0; e < nEnt; ++e) {
    for (int u : byEnt[e]) {
      if (nmod[u] > 0) {
        byEquiv[e] += nmod[u];
        ++entNRes[e];
      }
    }
  }
  std::vector<int> order(nEnt);
  for (int e = 0; e < nEnt; ++e) order[e] = e;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return byEquiv[a] < byEquiv[b]; });

  // Compute centres only for intra-entity pairs (in[a], in[b]) of entities with entNRes[e] > 0, skipping cross-entity NaNs
  // and skipping pairs immediately in O(1) when nResolved[i] == 0 or nmod[j] == 0.
  const double NaN = std::nan("");
  struct EntCentres {
    int nI = 0;
    std::vector<std::array<double, 3>> natC, predC;
  };
  std::vector<EntCentres> entC(nEnt);
  for (int e : order) {
    if (entNRes[e] == 0) continue;
    const auto& in = byEnt[e];
    const int nI = (int)in.size();
    auto& ec = entC[e];
    ec.nI = nI;
    ec.natC.assign((size_t)nI * nI, {NaN, NaN, NaN});
    ec.predC.assign((size_t)nI * nI, {NaN, NaN, NaN});
    for (int a = 0; a < nI; ++a) {
      const int u = in[a];
      if (nResolved[u] == 0) continue;
      const auto& sU = atomsOf[u];
      const uint8_t* rU = isRes[u].data();
      for (int b = 0; b < nI; ++b) {
        const int v = in[b];
        if (!(nmod[v] > 0)) continue;
        const auto& sV = atomsOf[v];
        const uint8_t* cV = isInCrop[v].data();
        const size_t lim = std::min(sU.size(), sV.size());
        double sn[3] = {0, 0, 0}, sp[3] = {0, 0, 0};
        double cn = 0, cp = 0;
        for (size_t p = 0; p < lim; ++p) {
          if (!cV[p] || !rU[p]) continue;
          const size_t offT = sU[p] * 3;
          const size_t offX = (size_t)cropAt[sV[p]] * 3;
          for (int q = 0; q < 3; ++q) {
            sn[q] += P.xt[offT + q];
            sp[q] += x[offX + q];
          }
          cn += 1;
          cp += 1;
        }
        if (cn > 0) for (int q = 0; q < 3; ++q) ec.natC[(size_t)a * nI + b][q] = sn[q] / cn;
        if (cp > 0) for (int q = 0; q < 3; ++q) ec.predC[(size_t)a * nI + b][q] = sp[q] / cp;
      }
    }
  }

  const int nT = (int)xf.size();
  const double unavailable = std::numeric_limits<double>::infinity();
  bool haveBest = false;
  double bestCost = unavailable;
  std::vector<int> bestSrcU(N, -1);

  // Reusable scratch for O(nI^2) row-minimum greedy assignment (exact same tie-breaking as full O(nI^3) scan).
  std::vector<double> w, rowMinVal;
  std::vector<int> sourcePos, posOfNat, rowMinCol;
  std::vector<uint8_t> rowActive, colActive;

  for (int t = 0; t < nT; ++t) {
    double cost = 0;
    std::vector<int> asgU(N, -1);
    const Xf& f = xf[t];
    for (int e : order) {
      const int nRes = entNRes[e];
      if (!nRes) continue;
      const auto& in = byEnt[e];
      const int nI = (int)in.size();
      const auto& ec = entC[e];
      w.resize((size_t)nI * nI);
      rowMinVal.assign(nI, unavailable);
      rowMinCol.assign(nI, 0);
      rowActive.assign(nI, 1);
      colActive.assign(nI, 1);

      for (int a = 0; a < nI; ++a) {
        double rBest = unavailable;
        int rCol = 0;
        for (int b = 0; b < nI; ++b) {
          const auto& nc = ec.natC[(size_t)a * nI + b];
          const auto& pc = ec.predC[(size_t)a * nI + b];
          double m[3];
          for (int q = 0; q < 3; ++q) {
            m[q] = f.mf[q];
            for (int c = 0; c < 3; ++c) m[q] += (nc[c] - f.mm[c]) * f.R[c][q];
          }
          double d2 = 0;
          for (int q = 0; q < 3; ++q) { const double df = pc[q] - m[q]; d2 += df * df; }
          const double d = std::sqrt(d2);
          const double val = std::isfinite(d) ? d : unavailable;
          w[(size_t)a * nI + b] = val;
          if (val < rBest) { rBest = val; rCol = b; }
        }
        rowMinVal[a] = rBest;
        rowMinCol[a] = rCol;
      }

      // Swap sources in a full permutation with O(1) inverse index tracking.
      sourcePos.resize(nI);
      posOfNat.resize(nI);
      for (int a = 0; a < nI; ++a) { sourcePos[a] = a; posOfNat[a] = a; }

      for (int k = 0; k < nRes; ++k) {
        double bestW = unavailable;
        int iNat = -1, iPred = -1;
        for (int a = 0; a < nI; ++a) {
          if (!rowActive[a]) continue;
          if (rowMinVal[a] < bestW) {
            bestW = rowMinVal[a];
            iNat = a;
            iPred = rowMinCol[a];
          }
        }
        if (iNat < 0 || bestW == unavailable) break;
        cost += bestW * nmod[in[k]];

        const int owner = posOfNat[iNat];
        const int displaced = sourcePos[iPred];
        std::swap(sourcePos[iPred], sourcePos[owner]);
        posOfNat[iNat] = iPred;
        posOfNat[displaced] = owner;

        rowActive[iNat] = 0;
        colActive[iPred] = 0;
        for (int a = 0; a < nI; ++a) {
          if (!rowActive[a] || rowMinCol[a] != iPred) continue;
          double rBest = unavailable;
          int rCol = 0;
          const double* rowPtr = &w[(size_t)a * nI];
          for (int b = 0; b < nI; ++b) {
            if (colActive[b] && rowPtr[b] < rBest) { rBest = rowPtr[b]; rCol = b; }
          }
          rowMinVal[a] = rBest;
          rowMinCol[a] = rCol;
        }
      }
      for (int b = 0; b < nI; ++b) {
        if (nmod[in[b]] > 0) asgU[in[b]] = in[sourcePos[b]];
      }
    }
    if (!haveBest || cost < bestCost) {
      haveBest = true;
      bestCost = cost;
      bestSrcU = std::move(asgU);
    }
  }

  if (assigned) {
    for (int u = 0; u < N; ++u) {
      if (bestSrcU[u] >= 0) (*assigned)[iids[u]] = iids[bestSrcU[u]];
    }
  }
  // the relabelled truth over the crop
  std::fill(xt.begin(), xt.end(), 0.0);
  std::fill(gm.begin(), gm.end(), 0.0);
  for (int u = 0; u < N; ++u) {
    const int su = bestSrcU[u];
    if (su < 0) continue;
    const auto& dstAtoms = atomsOf[u];
    const auto& srcAtoms = atomsOf[su];
    const uint8_t* cU = isInCrop[u].data();
    for (size_t p = 0; p < dstAtoms.size(); ++p) {
      if (!cU[p]) continue;
      const size_t c = (size_t)cropAt[dstAtoms[p]], s = srcAtoms[p];
      const bool res = P.gm[s] > 0;
      gm[c] = res;
      for (int q = 0; q < 3; ++q) xt[c * 3 + q] = res ? P.xt[s * 3 + q] : 0.0;
    }
  }
}

// the automorphism groups of the crop (each a list of permutations, each the crop slots in the identity's order), from
// P.perms by (asym, residue index): a component instance's atoms by name within its tokens of the crop.
// When `assigned` is provided (from subunits(), mapping predicted asym -> matched truth asym), P.perms is looked up
// under the matched truth copy's file chain (keyAsym when sized to P.n, else asym).
inline std::vector<std::vector<std::vector<int>>> groups(const of3::PermInput& P, const std::vector<int>& keep,
                                                         const std::map<int, int>* assigned = nullptr) {
  const int D = P.dense;
  if (D <= 0 || P.n <= 0 || keep.empty() || P.perms.empty()) return {};

  bool anyNonIdentity = false;
  if (assigned) {
    for (const auto& [pa, sa] : *assigned) {
      if (pa != sa) { anyNonIdentity = true; break; }
    }
  }

  detail::FlatIntMap asymToChain;
  std::vector<std::vector<size_t>> atomsOfVec;
  std::vector<size_t> posInChain;
  if (anyNonIdentity) {
    asymToChain.init((size_t)P.n);
    posInChain.assign((size_t)P.n * D, 0);
    for (int t = 0; t < P.n; ++t) {
      bool ins = false;
      const int cid = asymToChain.findOrInsert(P.asym[t], (int)atomsOfVec.size(), ins);
      if (ins) atomsOfVec.emplace_back();
      auto& v = atomsOfVec[cid];
      const size_t base = (size_t)t * D;
      for (int k = 0; k < D; ++k) {
        const size_t s = base + k;
        if (!P.name[s].empty()) {
          posInChain[s] = v.size();
          v.push_back(s);
        }
      }
    }
  }

  auto matchedSlot = [&](size_t s) -> size_t {
    if (!anyNonIdentity) return s;
    const int pa = P.asym[s / D];
    auto it = assigned->find(pa);
    if (it == assigned->end() || it->second == pa) return s;
    const int gcid = asymToChain.find(it->second);
    if (gcid < 0 || posInChain[s] >= atomsOfVec[gcid].size()) return s;
    return atomsOfVec[gcid][posInChain[s]];
  };

  // Group crop indices by (ka[keep[a]], P.ri[keep[a]]) in sorted key order without per-key heap vectors.
  struct TokEntry { int ka, ri, a; };
  const auto& ka = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  std::vector<TokEntry> entries(keep.size());
  for (size_t a = 0; a < keep.size(); ++a) {
    const int t = keep[a];
    entries[a] = {ka[t], P.ri[t], (int)a};
  }
  std::sort(entries.begin(), entries.end(), [](const TokEntry& x, const TokEntry& y) {
    if (x.ka != y.ka) return x.ka < y.ka;
    if (x.ri != y.ri) return x.ri < y.ri;
    return x.a < y.a;
  });

  std::vector<std::vector<std::vector<int>>> out;
  std::unordered_map<std::string, int> slot;
  std::unordered_map<std::string, size_t> baseIdx;
  std::vector<size_t> rowSeen, cols;
  std::vector<int> baseSlot;
  std::vector<uint8_t> isMember;
  std::vector<size_t> memberUsed;

  size_t e0 = 0;
  while (e0 < entries.size()) {
    size_t e1 = e0 + 1;
    while (e1 < entries.size() && entries[e1].ka == entries[e0].ka && entries[e1].ri == entries[e0].ri) ++e1;

    slot.clear();
    int gtTok = -1;
    for (size_t ei = e0; ei < e1; ++ei) {
      const int a = entries[ei].a;
      const size_t base = (size_t)keep[a] * D;
      for (int k = 0; k < D; ++k) {
        const size_t orig = base + k;
        if (P.name[orig].empty()) continue;
        const size_t src = matchedSlot(orig);
        if (gtTok < 0) gtTok = (int)(src / D);
        slot[P.name[src]] = a * D + k;
      }
    }
    e0 = e1;
    if (gtTok < 0) continue;
    auto it = P.perms.find({ka[gtTok], P.ri[gtTok]});
    if (it == P.perms.end() || it->second.size() < 2) continue;

    // Validate full-row bijectivity on the component naming before projecting onto crop slots.
    const auto& base = it->second.front();
    const size_t width = base.size();
    if (width == 0) continue;
    baseIdx.clear();
    baseIdx.reserve(width * 2);
    for (size_t q = 0; q < width; ++q) baseIdx.emplace(base[q], q);
    if (baseIdx.size() != width) continue;

    baseSlot.assign(width, -1);
    isMember.assign(width, 0);
    cols.clear();
    std::vector<std::vector<int>> g(1);
    bool dupMemberSlot = false;
    std::vector<int> sortedSlots;
    for (size_t q = 0; q < width; ++q) {
      auto s = slot.find(base[q]);
      if (s == slot.end()) continue;
      baseSlot[q] = s->second;
      isMember[q] = 1;
      cols.push_back(q);
      g[0].push_back(s->second);
      sortedSlots.push_back(s->second);
    }
    if (cols.empty()) continue;
    std::sort(sortedSlots.begin(), sortedSlots.end());
    if (std::adjacent_find(sortedSlots.begin(), sortedSlots.end()) != sortedSlots.end()) dupMemberSlot = true;
    if (dupMemberSlot) continue;

    rowSeen.assign(width, 0);
    memberUsed.assign(width, 0);
    for (size_t j = 1; j < it->second.size(); ++j) {
      const auto& naming = it->second[j];
      if (naming.size() != width) continue;
      bool bijective = true;
      for (size_t q = 0; q < width; ++q) {
        auto target = baseIdx.find(naming[q]);
        if (target == baseIdx.end() || rowSeen[target->second] == j) { bijective = false; break; }
        rowSeen[target->second] = j;
      }
      if (!bijective) continue;

      std::vector<int> row;
      row.reserve(cols.size());
      bool closed = true;
      for (size_t q : cols) {
        const size_t tIdx = baseIdx.at(naming[q]);
        if (!isMember[tIdx] || memberUsed[tIdx] == j) { closed = false; break; }
        memberUsed[tIdx] = j;
        row.push_back(baseSlot[tIdx]);
      }
      if (closed && row.size() == cols.size()) g.push_back(std::move(row));
    }
    if (g.size() > 1) out.push_back(std::move(g));
  }
  return out;
}

// ResidueSymmetryResolution on the crop's truth (xt, gm over dense slots; exists the crop's real atoms)
inline void residues(const std::vector<std::vector<std::vector<int>>>& gs, const std::vector<char>& exists, const std::vector<double>& x,
                     std::vector<double>& xt, std::vector<double>& gm) {
  if (gs.empty() || exists.empty()) return;
  const size_t nSlots = exists.size();
  std::vector<size_t> all;
  all.reserve(nSlots);
  std::vector<int> slotToAll(nSlots, -1);
  for (size_t i = 0; i < nSlots; ++i) {
    if (exists[i]) {
      slotToAll[i] = (int)all.size();
      all.push_back(i);
    }
  }
  const size_t A = all.size();
  if (A == 0) return;

  // Pack real crop atoms into SoA arrays for unit-stride SIMD vectorization (fsqrt.2d / vsqrtpd).
  std::vector<double> allX0(A), allX1(A), allX2(A);
  std::vector<double> allXt0(A), allXt1(A), allXt2(A);
  std::vector<uint8_t> allGm(A, 0);
  for (size_t a = 0; a < A; ++a) {
    const size_t s = all[a];
    allX0[a] = x[s * 3 + 0];
    allX1[a] = x[s * 3 + 1];
    allX2[a] = x[s * 3 + 2];
    allXt0[a] = xt[s * 3 + 0];
    allXt1[a] = xt[s * 3 + 1];
    allXt2[a] = xt[s * 3 + 2];
    allGm[a] = gm[s] > 0 ? 1 : 0;
  }

  std::vector<uint32_t> inStamp(nSlots, 0), batchSlotStamp(nSlots, 0), dirtyAllStamp(A, 0);
  uint32_t stamp = 0, bStamp = 0, dStamp = 0;
  std::vector<uint8_t> validMask = allGm;
  size_t totalResolvedAll = 0;
  for (size_t a = 0; a < A; ++a) totalResolvedAll += allGm[a];

  size_t totalWorkEst = 0;
  for (const auto& g : gs) {
    if (!g.empty() && !g[0].empty()) totalWorkEst += g[0].size() * A;
  }
  const int teamThreads = (totalWorkEst >= 65536 && gs.size() >= 2) ? of3::LOSS_THREADS : 1;
  detail::ResidueWorkerTeam team(teamThreads);

  constexpr size_t MAX_BATCH = 8;
  struct BatchGroup {
    size_t gi = 0, K = 0, M = 0, firstMov = 0, restCount = 0;
    bool active = false;
    std::vector<int> touchedAllIdx;
    std::vector<uint8_t> uNeeded;
    std::vector<size_t> uniqueSrc;
    std::vector<int> srcIdxByJM;  // [M * K] -> index in uniqueSrc, or -1 if unresolved
    std::vector<double> dpMat, dtMat, rmsOut;
  };
  std::vector<BatchGroup> batch(MAX_BATCH);
  std::vector<uint32_t> localSrcSeen(nSlots, 0);
  std::vector<int> localSrcIdx(nSlots, -1);
  uint32_t localSrcStamp = 0;
  std::vector<int> dirtyAllIdx;

  size_t gPos = 0;
  while (gPos < gs.size()) {
    // Form a batch of up to MAX_BATCH groups with mutually disjoint slots so gm[src] and xt[src] are batch-invariant.
    ++bStamp;
    size_t nb = 0;
    while (gPos < gs.size() && nb < MAX_BATCH) {
      const auto& g = gs[gPos];
      if (!g.empty() && !g[0].empty()) {
        bool overlaps = false;
        for (const auto& row : g) {
          for (int sl : row) {
            if (sl >= 0 && (size_t)sl < nSlots && batchSlotStamp[(size_t)sl] == bStamp) {
              overlaps = true;
              break;
            }
          }
          if (overlaps) break;
        }
        if (overlaps && nb > 0) break;
        for (const auto& row : g) {
          for (int sl : row) {
            if (sl >= 0 && (size_t)sl < nSlots) batchSlotStamp[(size_t)sl] = bStamp;
          }
        }
      }

      BatchGroup& bg = batch[nb];
      bg.gi = gPos;
      bg.active = false;
      bg.touchedAllIdx.clear();
      if (!g.empty() && !g[0].empty()) {
        const auto& id = g[0];
        const size_t K = id.size(), M = g.size();
        bg.K = K;
        bg.M = M;
        size_t firstMov = 0;
        while (firstMov < K) {
          const int s0 = g[0][firstMov];
          bool same = true;
          for (size_t j = 1; j < M; ++j) {
            if (g[j][firstMov] != s0) { same = false; break; }
          }
          if (!same) break;
          ++firstMov;
        }
        bg.firstMov = firstMov;
        if (firstMov < K) {
          ++stamp;
          size_t inAllCount = 0, inResAll = 0;
          for (int sl : id) {
            if (sl >= 0 && (size_t)sl < nSlots && inStamp[(size_t)sl] != stamp) {
              inStamp[(size_t)sl] = stamp;
              const int ai = slotToAll[(size_t)sl];
              if (ai >= 0) {
                ++inAllCount;
                inResAll += allGm[(size_t)ai];
                bg.touchedAllIdx.push_back(ai);
              }
            }
          }
          bg.restCount = A - inAllCount;
          bg.uNeeded.assign(K, 0);
          bg.uniqueSrc.clear();
          bg.srcIdxByJM.assign(M * K, -1);
          ++localSrcStamp;
          bool anyMovingResolved = false;
          for (size_t j = 0; j < M; ++j) {
            for (size_t u = 0; u < K; ++u) {
              if (j > 0 && u < firstMov) {
                bg.srcIdxByJM[j * K + u] = bg.srcIdxByJM[u];
                continue;
              }
              const size_t src = (size_t)g[j][u];
              if (!(gm[src] > 0)) continue;
              if (u >= firstMov) anyMovingResolved = true;
              bg.uNeeded[u] = 1;
              int vIdx = -1;
              if (src < nSlots) {
                if (localSrcSeen[src] != localSrcStamp) {
                  localSrcSeen[src] = localSrcStamp;
                  localSrcIdx[src] = (int)bg.uniqueSrc.size();
                  bg.uniqueSrc.push_back(src);
                }
                vIdx = localSrcIdx[src];
              } else {
                vIdx = (int)bg.uniqueSrc.size();
                bg.uniqueSrc.push_back(src);
              }
              bg.srcIdxByJM[j * K + u] = vIdx;
            }
          }
          if (anyMovingResolved && totalResolvedAll > inResAll) bg.active = true;
        }
      }
      ++nb;
      ++gPos;
    }

    // Parallel dynamic work-stealing evaluation of all active groups in the batch against the batch-start snapshot.
    const double *pAx0 = allX0.data(), *pAx1 = allX1.data(), *pAx2 = allX2.data();
    const double *pAxt0 = allXt0.data(), *pAxt1 = allXt1.data(), *pAxt2 = allXt2.data();
    const uint8_t* pSnapGm = allGm.data();

    auto evalGroupSnapshot = [&](BatchGroup& bg) {
      if (!bg.active) return;
      const auto& g = gs[bg.gi];
      const auto& id = g[0];
      const size_t K = bg.K, M = bg.M, S = bg.uniqueSrc.size();
      bg.dpMat.resize(K * A);
      bg.dtMat.resize(S * A);
      bg.rmsOut.assign(M, 0.0);

      for (size_t u = 0; u < K; ++u) {
        if (!bg.uNeeded[u]) continue;
        const double px0 = x[(size_t)id[u] * 3 + 0];
        const double px1 = x[(size_t)id[u] * 3 + 1];
        const double px2 = x[(size_t)id[u] * 3 + 2];
        double* __restrict__ row = &bg.dpMat[u * A];
        for (size_t a = 0; a < A; ++a) {
          const double e0 = px0 - pAx0[a];
          const double e1 = px1 - pAx1[a];
          const double e2 = px2 - pAx2[a];
          double d2 = 0;
          d2 += e0 * e0;
          d2 += e1 * e1;
          d2 += e2 * e2;
          row[a] = std::sqrt(d2);
        }
      }
      for (size_t v = 0; v < S; ++v) {
        const size_t sl = bg.uniqueSrc[v];
        const double tx0 = xt[sl * 3 + 0];
        const double tx1 = xt[sl * 3 + 1];
        const double tx2 = xt[sl * 3 + 2];
        double* __restrict__ row = &bg.dtMat[v * A];
        for (size_t a = 0; a < A; ++a) {
          const double e0 = tx0 - pAxt0[a];
          const double e1 = tx1 - pAxt1[a];
          const double e2 = tx2 - pAxt2[a];
          double d2 = 0;
          d2 += e0 * e0;
          d2 += e1 * e1;
          d2 += e2 * e2;
          row[a] = std::sqrt(d2);
        }
      }

      // Build sorted excluded indices in [0, A) so we sum contiguous segments with zero per-atom membership branch.
      std::vector<size_t> excl;
      excl.reserve(bg.touchedAllIdx.size());
      for (int ai : bg.touchedAllIdx) excl.push_back((size_t)ai);
      std::sort(excl.begin(), excl.end());

      auto sumRowSnap = [&](double& acc, const double* dpRow, const double* dtRow) {
        size_t pos = 0;
        for (size_t ex : excl) {
          for (size_t a = pos; a < ex; ++a) {
            if (!pSnapGm[a]) continue;
            const double diff = dpRow[a] - dtRow[a];
            const double v = diff * diff;
            acc += v > 15 ? 15 : v;
          }
          pos = ex + 1;
        }
        for (size_t a = pos; a < A; ++a) {
          if (!pSnapGm[a]) continue;
          const double diff = dpRow[a] - dtRow[a];
          const double v = diff * diff;
          acc += v > 15 ? 15 : v;
        }
      };

      double sPrefix = 0;
      for (size_t u = 0; u < bg.firstMov; ++u) {
        const int vIdx = bg.srcIdxByJM[u];
        if (vIdx < 0) continue;
        sumRowSnap(sPrefix, &bg.dpMat[u * A], &bg.dtMat[(size_t)vIdx * A]);
      }
      const double denom = (double)std::max<size_t>(1, K * bg.restCount);
      for (size_t j = 0; j < M; ++j) {
        double s = sPrefix;
        for (size_t u = bg.firstMov; u < K; ++u) {
          const int vIdx = bg.srcIdxByJM[j * K + u];
          if (vIdx < 0) continue;
          sumRowSnap(s, &bg.dpMat[u * A], &bg.dtMat[(size_t)vIdx * A]);
        }
        bg.rmsOut[j] = s / denom;
      }
    };

    size_t nActive = 0;
    for (size_t bi = 0; bi < nb; ++bi) nActive += batch[bi].active ? 1 : 0;
    if (nActive > 0) {
      const int useT = (nActive <= 1 || team.T <= 1) ? 1 : (int)std::min<size_t>(nActive, (size_t)team.T);
      if (useT <= 1) {
        for (size_t bi = 0; bi < nb; ++bi) if (batch[bi].active) evalGroupSnapshot(batch[bi]);
      } else {
        std::atomic<size_t> nextBi{0};
        team.run(useT, [&](int, int) {
          while (true) {
            const size_t bi = nextBi.fetch_add(1, std::memory_order_relaxed);
            if (bi >= nb) break;
            if (batch[bi].active) evalGroupSnapshot(batch[bi]);
          }
        });
      }
    }

    // Commit groups sequentially in exact order; if an earlier group in this batch swapped (bestJ > 0), patch only
    // the dirty columns of dtMat in O(S * |dirty|) and re-sum sequentially for 0-ULP exactness.
    dirtyAllIdx.clear();
    ++dStamp;
    for (size_t bi = 0; bi < nb; ++bi) {
      BatchGroup& bg = batch[bi];
      if (!bg.active) continue;
      const auto& g = gs[bg.gi];
      const auto& id = g[0];
      const size_t K = bg.K, M = bg.M, S = bg.uniqueSrc.size();

      if (!dirtyAllIdx.empty()) {
        size_t inResNow = 0;
        for (int ai : bg.touchedAllIdx) inResNow += allGm[(size_t)ai];
        if (totalResolvedAll <= inResNow) continue;

        for (size_t v = 0; v < S; ++v) {
          const size_t sl = bg.uniqueSrc[v];
          const double tx0 = xt[sl * 3 + 0];
          const double tx1 = xt[sl * 3 + 1];
          const double tx2 = xt[sl * 3 + 2];
          double* row = &bg.dtMat[v * A];
          for (int da : dirtyAllIdx) {
            const size_t a = (size_t)da;
            const double e0 = tx0 - allXt0[a];
            const double e1 = tx1 - allXt1[a];
            const double e2 = tx2 - allXt2[a];
            double d2 = 0;
            d2 += e0 * e0;
            d2 += e1 * e1;
            d2 += e2 * e2;
            row[a] = std::sqrt(d2);
          }
        }

        for (int ai : bg.touchedAllIdx) validMask[(size_t)ai] = 0;
        const uint8_t* pValid = validMask.data();
        auto sumRowLive = [&](double& acc, const double* dpRow, const double* dtRow) {
          for (size_t a = 0; a < A; ++a) {
            if (!pValid[a]) continue;
            const double diff = dpRow[a] - dtRow[a];
            const double v = diff * diff;
            acc += v > 15 ? 15 : v;
          }
        };
        double sPrefix = 0;
        for (size_t u = 0; u < bg.firstMov; ++u) {
          const int vIdx = bg.srcIdxByJM[u];
          if (vIdx < 0) continue;
          sumRowLive(sPrefix, &bg.dpMat[u * A], &bg.dtMat[(size_t)vIdx * A]);
        }
        const double denom = (double)std::max<size_t>(1, K * bg.restCount);
        for (size_t j = 0; j < M; ++j) {
          double s = sPrefix;
          for (size_t u = bg.firstMov; u < K; ++u) {
            const int vIdx = bg.srcIdxByJM[j * K + u];
            if (vIdx < 0) continue;
            sumRowLive(s, &bg.dpMat[u * A], &bg.dtMat[(size_t)vIdx * A]);
          }
          bg.rmsOut[j] = s / denom;
        }
        for (int ai : bg.touchedAllIdx) validMask[(size_t)ai] = allGm[(size_t)ai];
      }

      size_t bestJ = 0;
      double bestRms = bg.rmsOut[0];
      for (size_t j = 1; j < M; ++j) {
        if (bg.rmsOut[j] < bestRms) {
          bestRms = bg.rmsOut[j];
          bestJ = j;
        }
      }
      if (bestJ == 0) continue;

      std::vector<double> nx(K * 3), ng(K);
      for (size_t u = 0; u < K; ++u) {
        const size_t s = (size_t)g[bestJ][u];
        ng[u] = gm[s];
        for (int q = 0; q < 3; ++q) nx[u * 3 + q] = xt[s * 3 + q];
      }
      for (size_t u = 0; u < K; ++u) {
        const size_t dst = (size_t)id[u];
        gm[dst] = ng[u];
        for (int q = 0; q < 3; ++q) xt[dst * 3 + q] = nx[u * 3 + q];
        if (dst < nSlots && slotToAll[dst] >= 0) {
          const size_t a = (size_t)slotToAll[dst];
          const uint8_t newG = ng[u] > 0 ? 1 : 0;
          totalResolvedAll = totalResolvedAll - allGm[a] + newG;
          allGm[a] = newG;
          validMask[a] = newG;
          allXt0[a] = nx[u * 3 + 0];
          allXt1[a] = nx[u * 3 + 1];
          allXt2[a] = nx[u * 3 + 2];
          if (dirtyAllStamp[a] != dStamp) {
            dirtyAllStamp[a] = dStamp;
            dirtyAllIdx.push_back((int)a);
          }
        }
      }
    }
  }
}

}  // namespace rf3sym
