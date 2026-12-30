#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace grad {

// Flat open-addressing 3D spatial grid for exact distance-cutoff queries without per-cell heap allocations.
struct HostCellGrid {
  struct CellEntry { int64_t x, y, z; uint32_t begin, end; };
  std::vector<CellEntry> table;
  std::vector<int> items;
  std::vector<int> extreme;
  size_t mask = 0;
  double invCs = 1.0 / 15.01;
  static constexpr double LIMIT = 1e9;

  static uint64_t hash3(int64_t x, int64_t y, int64_t z) {
    uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ULL;
    h ^= (uint64_t)z * 0x94d049bb133111ebULL;
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
    return h;
  }
  static bool isGridable(double x, double y, double z, double inv) {
    constexpr double kMaxScaled = 4.5e18;  // safely below INT64_MAX so cx0 +/- 1 cannot overflow
    return inv > 0.0 && std::isfinite(inv) &&
           std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
           std::fabs(x) < LIMIT && std::fabs(y) < LIMIT && std::fabs(z) < LIMIT &&
           std::fabs(x) * inv < kMaxScaled && std::fabs(y) * inv < kMaxScaled && std::fabs(z) * inv < kMaxScaled;
  }
  template <class PosFn>
  void build(size_t count, double cellSize, PosFn&& posFn) {
    invCs = (std::isfinite(cellSize) && cellSize > 0.0) ? (1.0 / cellSize) : 0.0;
    if (!std::isfinite(invCs)) invCs = 0.0;
    table.clear(); items.clear(); extreme.clear(); mask = 0;
    if (count == 0) return;
    struct Rec { int64_t cx, cy, cz; int idx; };
    std::vector<Rec> recs;
    recs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      double x = 0, y = 0, z = 0;
      const int idx = posFn(i, x, y, z);
      if (!isGridable(x, y, z, invCs)) { extreme.push_back(idx); continue; }
      recs.push_back({(int64_t)std::floor(x * invCs), (int64_t)std::floor(y * invCs),
                      (int64_t)std::floor(z * invCs), idx});
    }
    if (recs.empty()) return;
    std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
      if (a.cx != b.cx) return a.cx < b.cx;
      if (a.cy != b.cy) return a.cy < b.cy;
      return a.cz < b.cz;
    });
    size_t nCells = 1;
    for (size_t i = 1; i < recs.size(); ++i) {
      if (recs[i].cx != recs[i - 1].cx || recs[i].cy != recs[i - 1].cy || recs[i].cz != recs[i - 1].cz) ++nCells;
    }
    size_t cap = 16;
    while (cap < nCells * 2) cap <<= 1;
    mask = cap - 1;
    table.assign(cap, {0, 0, 0, 0, 0});
    items.resize(recs.size());
    for (size_t i = 0; i < recs.size();) {
      const int64_t cx = recs[i].cx, cy = recs[i].cy, cz = recs[i].cz;
      size_t j = i;
      while (j < recs.size() && recs[j].cx == cx && recs[j].cy == cy && recs[j].cz == cz) {
        items[j] = recs[j].idx;
        ++j;
      }
      size_t slot = (size_t)hash3(cx, cy, cz) & mask;
      while (table[slot].begin != table[slot].end) slot = (slot + 1) & mask;
      table[slot] = {cx, cy, cz, (uint32_t)i, (uint32_t)j};
      i = j;
    }
  }
  template <class Fn>
  bool anyNeighbor(double x, double y, double z, Fn&& pred) const {
    if (!isGridable(x, y, z, invCs)) {
      for (int idx : items) if (pred(idx)) return true;
      for (int idx : extreme) if (pred(idx)) return true;
      return false;
    }
    if (!table.empty()) {
      const int64_t cx0 = (int64_t)std::floor(x * invCs);
      const int64_t cy0 = (int64_t)std::floor(y * invCs);
      const int64_t cz0 = (int64_t)std::floor(z * invCs);
      for (int64_t dx = -1; dx <= 1; ++dx)
        for (int64_t dy = -1; dy <= 1; ++dy)
          for (int64_t dz = -1; dz <= 1; ++dz) {
            const int64_t cx = cx0 + dx, cy = cy0 + dy, cz = cz0 + dz;
            size_t slot = (size_t)hash3(cx, cy, cz) & mask;
            for (;;) {
              const CellEntry& ce = table[slot];
              if (ce.begin == ce.end) break;
              if (ce.x == cx && ce.y == cy && ce.z == cz) {
                for (uint32_t k = ce.begin; k < ce.end; ++k) if (pred(items[k])) return true;
                break;
              }
              slot = (slot + 1) & mask;
            }
          }
    }
    for (int idx : extreme) if (pred(idx)) return true;
    return false;
  }
};

// OpenFold3's chain crop (crop_chainwise, AF3 SI 2.5.4): past 20 polymer chains, the 20 nearest a random preferred
// (interface) centre - chains by the first of their centres in distance order, ligands held out - plus the preferred
// chains and every ligand chain within 5 A of a kept one (any atoms); all tokens when there are no more than 20
template <class ExampleT, class LayoutT>
inline std::vector<int> chainCrop(const ExampleT& e, const LayoutT& L, std::mt19937_64& rng, int nChains = 20) {
  if (e.n <= 0) return {};
  const size_t nTok = (size_t)e.n;
  if (e.asym.size() < nTok || e.isLigand.size() < nTok ||
      L.atomized.size() < nTok || L.start.size() < nTok || L.lddtRep.size() < nTok) {
    throw std::invalid_argument("grad::chainCrop: per-token array shorter than e.n");
  }
  std::vector<int> all(e.n); for (int t = 0; t < e.n; ++t) all[t] = t;
  std::vector<int> poly, lig;
  poly.reserve(64); lig.reserve(64);
  for (int t = 0; t < e.n; ++t) (e.isLigand[t] ? lig : poly).push_back(e.asym[t]);
  std::sort(poly.begin(), poly.end()); poly.erase(std::unique(poly.begin(), poly.end()), poly.end());
  std::sort(lig.begin(), lig.end()); lig.erase(std::unique(lig.begin(), lig.end()), lig.end());
  if (!lig.empty() && !poly.empty()) {
    size_t w = 0;
    for (int c : poly) if (!std::binary_search(lig.begin(), lig.end(), c)) poly[w++] = c;
    poly.resize(w);
  }
  if ((int)poly.size() <= nChains) return all;
  auto centre = [&](int t) { return L.atomized[t] ? L.start[t] : L.lddtRep[t]; };
  std::vector<int> centres;
  std::vector<double> cx(e.n, 0.0), cy(e.n, 0.0), cz(e.n, 0.0);
  for (int t = 0; t < e.n; ++t) {
    const int a = centre(t);
    if (a >= 0 && (size_t)a < e.gm.size() && e.gm[a] > 0 && (size_t)a * 3 + 2 < e.xt.size()) {
      const double x = e.xt[(size_t)a * 3 + 0];
      const double y = e.xt[(size_t)a * 3 + 1];
      const double z = e.xt[(size_t)a * 3 + 2];
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
        centres.push_back(t);
        cx[t] = x;
        cy[t] = y;
        cz[t] = z;
      }
    }
  }
  if (centres.empty()) {
    std::unordered_set<int> keepChains;
    for (int c : poly) { if ((int)keepChains.size() >= nChains) break; keepChains.insert(c); }
    for (int c : e.preferred) keepChains.insert(c);
    std::vector<int> out;
    for (int t = 0; t < e.n; ++t) if (keepChains.count(e.asym[t])) out.push_back(t);
    return out.empty() ? all : out;
  }
  auto d2 = [&](int s, int t) {
    const double dx = cx[s] - cx[t], dy = cy[s] - cy[t], dz = cz[s] - cz[t];
    double v = 0;
    v += dx * dx;
    v += dy * dy;
    v += dz * dz;
    return v;
  };
  std::unordered_set<int> prefSet;
  const bool usePrefSet = e.preferred.size() > 8;
  if (usePrefSet) prefSet.insert(e.preferred.begin(), e.preferred.end());
  auto isPref = [&](int asym) {
    if (e.preferred.empty()) return true;
    if (usePrefSet) return prefSet.count(asym) > 0;
    for (int p : e.preferred) if (p == asym) return true;
    return false;
  };
  std::vector<int> pref;
  pref.reserve(centres.size());
  for (int t : centres) if (isPref(e.asym[t])) pref.push_back(t);
  if (pref.empty()) pref = centres;
  if (e.preferred.size() == 2) {
    HostCellGrid grid;
    grid.build(pref.size(), 15.01, [&](size_t i, double& x, double& y, double& z) {
      const int t = pref[i]; x = cx[t]; y = cy[t]; z = cz[t]; return t;
    });
    std::vector<int> face;
    face.reserve(pref.size());
    for (int s : pref) {
      const int sa = e.asym[s];
      const bool hit = grid.anyNeighbor(cx[s], cy[s], cz[s], [&](int t) {
        return sa != e.asym[t] && d2(s, t) < 15.0 * 15.0;
      });
      if (hit) face.push_back(s);
    }
    if (!face.empty()) pref = std::move(face);
  }
  const int ref = pref[std::uniform_int_distribution<size_t>(0, pref.size() - 1)(rng)];
  std::vector<std::pair<double, int>> by;
  by.reserve(centres.size());
  for (int t : centres) {
    if (!e.isLigand[t] && (lig.empty() || !std::binary_search(lig.begin(), lig.end(), e.asym[t])))
      by.push_back({d2(ref, t), t});
  }
  std::stable_sort(by.begin(), by.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
    const bool aNan = std::isnan(a.first), bNan = std::isnan(b.first);
    if (aNan != bNan) return !aNan;
    if (!aNan && a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });
  std::vector<int> chosen;
  std::unordered_set<int> seen;
  for (const auto& entry : by) {
    if ((int)chosen.size() >= nChains) break;
    const int t = entry.second;
    if (seen.insert(e.asym[t]).second) chosen.push_back(e.asym[t]);
  }
  if (chosen.empty()) {
    for (int c : poly) {
      if ((int)chosen.size() >= nChains) break;
      if (seen.insert(c).second) chosen.push_back(c);
    }
  }
  std::unordered_set<int> keepChains(chosen.begin(), chosen.end());
  for (int c : e.preferred) keepChains.insert(c);
  if (!lig.empty() && !chosen.empty() && e.dense > 0) {
    const size_t nAtoms = std::min(e.gm.size(), e.xt.size() / 3);
    // Bin resolved atoms of chosen polymer chains on a 5.01 A grid (matches exact v <= 25.0).
    std::vector<int> chosenAtoms;
    for (int s = 0; s < e.n; ++s) {
      if (!seen.count(e.asym[s])) continue;
      for (int b = 0; b < e.dense; ++b) {
        const size_t j = (size_t)s * (size_t)e.dense + (size_t)b;
        if (j >= nAtoms) break;
        if (e.gm[j] > 0) chosenAtoms.push_back((int)j);
      }
    }
    if (!chosenAtoms.empty()) {
      HostCellGrid atomGrid;
      atomGrid.build(chosenAtoms.size(), 5.01, [&](size_t i, double& x, double& y, double& z) {
        const int j = chosenAtoms[i];
        x = e.xt[(size_t)j * 3 + 0]; y = e.xt[(size_t)j * 3 + 1]; z = e.xt[(size_t)j * 3 + 2];
        return j;
      });
      std::vector<std::vector<int>> ligToks(lig.size());
      for (int t = 0; t < e.n; ++t) {
        auto it = std::lower_bound(lig.begin(), lig.end(), e.asym[t]);
        if (it != lig.end() && *it == e.asym[t]) ligToks[(size_t)(it - lig.begin())].push_back(t);
      }
      for (size_t li = 0; li < lig.size(); ++li) {
        bool near = false;
        for (int t : ligToks[li]) {
          if (near) break;
          for (int a = 0; a < e.dense && !near; ++a) {
            const size_t i = (size_t)t * (size_t)e.dense + (size_t)a;
            if (i >= nAtoms) break;
            if (!(e.gm[i] > 0)) continue;
            const double ax = e.xt[i * 3 + 0], ay = e.xt[i * 3 + 1], az = e.xt[i * 3 + 2];
            near = atomGrid.anyNeighbor(ax, ay, az, [&](int j) {
              const double dx = ax - e.xt[(size_t)j * 3 + 0];
              const double dy = ay - e.xt[(size_t)j * 3 + 1];
              const double dz = az - e.xt[(size_t)j * 3 + 2];
              double v = 0;
              v += dx * dx;
              v += dy * dy;
              v += dz * dz;
              return v <= 25.0;
            });
          }
        }
        if (near) keepChains.insert(lig[li]);
      }
    }
  }
  std::vector<int> keep;
  keep.reserve((size_t)e.n);
  for (int t = 0; t < e.n; ++t) if (keepChains.count(e.asym[t])) keep.push_back(t);
  return keep.empty() ? all : keep;
}

}  // namespace grad
