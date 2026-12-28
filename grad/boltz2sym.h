// Boltz-2's symmetry correction for its confidence losses (boltz/data/mol.py: get_chain_symmetries,
// get_amino_acids_symmetries, minimum_lddt_symmetry_coords), on the trainer's layout: the truth the confidence head is
// scored against, chosen against the rollout sample by lDDT.
//
//   chain swaps   every chain in the crop may take the atoms of any chain of its entity with as many atoms (itself
//                 included); the combinations are itertools.product over the crop's chains in order, the first 1000,
//                 those sending no two chains to one, and at most 100 of them (a random sample beyond) - each scored by
//                 lDDT over the crop's atoms (cutoff 15 for every pair, resolved in the swapped truth, l != m) against
//                 the sample, the first best kept where more than 3 atoms are resolved
//   atom swaps    then greedily, a residue or molecule at a time - the standard ones first (const.ref_symmetries: ASP
//                 OD1/OD2, GLU OE1/OE2, PHE and TYR CD1/CD2 with CE1/CE2, a nucleotide OP1/OP2; nothing else, so
//                 not ARG's NH1/NH2), then the ligands and modified residues (their components' automorphisms) - the
//                 alternative whose lDDT over the residue's columns improves most, if any does
//
// The ligand and modified-residue alternatives are perms.txt's (make_of3_example.py: RDKit's self-matches of the CCD
// component, as Boltz-2's are of its CCD molecule); a standard residue's perms.txt entry is not read. Boltz-2's sample
// of 100 is Python's unseeded random.sample, so beyond 100 combinations the sample here is the trainer's own.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "of3perm.h"

namespace b2 {

namespace detail {

constexpr double LDDT_CUTOFF = 15.0;
constexpr double LDDT_CUTOFF_SQ = LDDT_CUTOFF * LDDT_CUTOFF;
constexpr double CELL_SIZE = 15.01;
constexpr double COORD_GRID_LIMIT = 1e9;
constexpr int64_t MAX_DENSE_CELLS = 262144;
constexpr size_t MAX_CACHED_TRUTH_PAIRS = 4000000;
constexpr size_t STAGE2_OVERFLOW_REBUILD = 64;

struct LddtAcc {
  uint64_t q = 0;
  uint64_t c = 0;
};

struct Aabb3 {
  double minX = 0, maxX = 0, minY = 0, maxY = 0, minZ = 0, maxZ = 0;
  bool valid = false;
  bool hasExtreme = false;
};

struct TruthAtom {
  uint32_t inChain = 0;
  double x = 0, y = 0, z = 0;
};

struct TruthPair {
  uint32_t idx1 = 0;
  uint32_t idx2 = 0;
  double dt = 0;
};

enum class GridMode : uint8_t { Empty = 0, Dense3D = 1, HashCSR = 2 };

struct CellKey {
  int64_t x = 0, y = 0, z = 0;
};

inline uint64_t mix64(uint64_t v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  v ^= v >> 31;
  return v;
}

inline uint64_t hashCellKey(int64_t x, int64_t y, int64_t z) {
  uint64_t h = mix64((uint64_t)x + 0x9e3779b97f4a7c15ULL);
  h ^= mix64((uint64_t)y + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2));
  h ^= mix64((uint64_t)z + 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2));
  return h;
}

inline size_t nextPow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

inline bool isFiniteCoord(double x, double y, double z) {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

inline bool isGridCoord(double x, double y, double z) {
  return isFiniteCoord(x, y, z) && std::fabs(x) < COORD_GRID_LIMIT &&
         std::fabs(y) < COORD_GRID_LIMIT && std::fabs(z) < COORD_GRID_LIMIT;
}

inline double distSq3(double ax, double ay, double az, double bx, double by, double bz) {
  const double e0 = ax - bx;
  const double e1 = ay - by;
  const double e2 = az - bz;
  return ((0.0 + e0 * e0) + e1 * e1) + e2 * e2;
}

inline double distSq3Ptr(const double* a, const double* b) {
  const double e0 = a[0] - b[0];
  const double e1 = a[1] - b[1];
  const double e2 = a[2] - b[2];
  return ((0.0 + e0 * e0) + e1 * e1) + e2 * e2;
}

inline bool aabbWithinCutoff(const Aabb3& a, const Aabb3& b) {
  if (!a.valid || !b.valid) return false;
  if (a.hasExtreme || b.hasExtreme) return true;
  double dx = 0.0, dy = 0.0, dz = 0.0;
  if (a.maxX < b.minX) dx = b.minX - a.maxX;
  else if (b.maxX < a.minX) dx = a.minX - b.maxX;
  if (a.maxY < b.minY) dy = b.minY - a.maxY;
  else if (b.maxY < a.minY) dy = a.minY - b.maxY;
  if (a.maxZ < b.minZ) dz = b.minZ - a.maxZ;
  else if (b.maxZ < a.minZ) dz = a.minZ - b.maxZ;
  // Tiny safety margin so exact boundary pairs are never rejected by AABB arithmetic.
  return dx * dx + dy * dy + dz * dz <= (LDDT_CUTOFF + 1e-4) * (LDDT_CUTOFF + 1e-4);
}

inline void lddtAddKnownDt(const double* pa, const double* pb, double dt, LddtAcc& acc) {
  acc.c += 1;
  const double dp2 = distSq3Ptr(pa, pb);
  const double hi = dt + 4.0001;
  if (dp2 > hi * hi) return;
  const double lo = dt - 4.0001;
  if (lo > 0.0 && dp2 < lo * lo) return;
  const double dp = std::sqrt(dp2);
  const double d = std::fabs(dt - dp);
  acc.q += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
}

struct SpatialGrid {
  GridMode mode = GridMode::Empty;
  double cellSize = CELL_SIZE;
  double invCellSize = 1.0 / CELL_SIZE;
  double minX = 0, minY = 0, minZ = 0;
  int64_t nx = 0, ny = 0, nz = 0;
  std::vector<uint32_t> cellOffset;
  std::vector<uint32_t> cellItems;
  std::vector<TruthAtom> cellTruthAtoms;
  std::vector<TruthAtom> extremeTruthAtoms;
  std::vector<CellKey> hashKeys;
  std::vector<uint32_t> hashCellId;
  std::vector<CellKey> cellCoords;
  size_t hashMask = 0;
  std::vector<uint32_t> extremeItems;
  std::vector<int32_t> itemCell;

  void clear() {
    mode = GridMode::Empty;
    nx = ny = nz = 0;
    cellOffset.clear();
    cellItems.clear();
    cellTruthAtoms.clear();
    extremeTruthAtoms.clear();
    hashKeys.clear();
    hashCellId.clear();
    cellCoords.clear();
    hashMask = 0;
    extremeItems.clear();
    itemCell.clear();
  }

  void attachTruthAtoms(const std::vector<TruthAtom>& atoms) {
    cellTruthAtoms.resize(cellItems.size());
    for (size_t i = 0; i < cellItems.size(); ++i) cellTruthAtoms[i] = atoms[cellItems[i]];
    extremeTruthAtoms.resize(extremeItems.size());
    for (size_t i = 0; i < extremeItems.size(); ++i) extremeTruthAtoms[i] = atoms[extremeItems[i]];
  }

  template <class CoordFn>
  void build(size_t nItems, CoordFn&& getCoord, double h = CELL_SIZE) {
    clear();
    cellSize = h;
    invCellSize = 1.0 / h;
    itemCell.assign(nItems, -1);
    if (nItems == 0) return;

    double loX = 0, hiX = 0, loY = 0, hiY = 0, loZ = 0, hiZ = 0;
    size_t nGrid = 0;
    for (size_t i = 0; i < nItems; ++i) {
      double x = 0, y = 0, z = 0;
      if (!getCoord(i, x, y, z)) continue;
      if (!isFiniteCoord(x, y, z)) continue;
      if (!isGridCoord(x, y, z)) {
        extremeItems.push_back((uint32_t)i);
        itemCell[i] = -3;
        continue;
      }
      if (nGrid == 0) {
        loX = hiX = x; loY = hiY = y; loZ = hiZ = z;
      } else {
        if (x < loX) loX = x;
        if (x > hiX) hiX = x;
        if (y < loY) loY = y;
        if (y > hiY) hiY = y;
        if (z < loZ) loZ = z;
        if (z > hiZ) hiZ = z;
      }
      ++nGrid;
    }
    if (nGrid == 0) return;

    const double spanX = (hiX - loX) * invCellSize;
    const double spanY = (hiY - loY) * invCellSize;
    const double spanZ = (hiZ - loZ) * invCellSize;
    bool useDense = false;
    int64_t dnx = 0, dny = 0, dnz = 0;
    if (spanX < (double)MAX_DENSE_CELLS && spanY < (double)MAX_DENSE_CELLS && spanZ < (double)MAX_DENSE_CELLS) {
      dnx = (int64_t)std::floor(spanX) + 1;
      dny = (int64_t)std::floor(spanY) + 1;
      dnz = (int64_t)std::floor(spanZ) + 1;
      if (dnx > 0 && dny > 0 && dnz > 0 && dnx <= MAX_DENSE_CELLS && dny <= MAX_DENSE_CELLS &&
          dnz <= MAX_DENSE_CELLS && dnx * dny <= MAX_DENSE_CELLS && dnx * dny * dnz <= MAX_DENSE_CELLS) {
        useDense = true;
      }
    }

    if (useDense) {
      mode = GridMode::Dense3D;
      minX = loX; minY = loY; minZ = loZ;
      nx = dnx; ny = dny; nz = dnz;
      const size_t nCells = (size_t)(nx * ny * nz);
      cellOffset.assign(nCells + 1, 0);
      for (size_t i = 0; i < nItems; ++i) {
        if (itemCell[i] == -3) continue;
        double x = 0, y = 0, z = 0;
        if (!getCoord(i, x, y, z) || !isGridCoord(x, y, z)) continue;
        int64_t ix = (int64_t)std::floor((x - minX) * invCellSize);
        int64_t iy = (int64_t)std::floor((y - minY) * invCellSize);
        int64_t iz = (int64_t)std::floor((z - minZ) * invCellSize);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        const uint32_t cid = (uint32_t)(((ix * ny) + iy) * nz + iz);
        itemCell[i] = (int32_t)cid;
        ++cellOffset[cid + 1];
      }
      for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] += cellOffset[c];
      cellItems.resize(nGrid);
      std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (ptrdiff_t)nCells);
      for (size_t i = 0; i < nItems; ++i) {
        const int32_t cid = itemCell[i];
        if (cid >= 0) cellItems[cursor[(size_t)cid]++] = (uint32_t)i;
      }
      return;
    }

    mode = GridMode::HashCSR;
    const size_t cap = nextPow2(std::max<size_t>(16, nGrid * 2));
    hashMask = cap - 1;
    hashKeys.resize(cap);
    hashCellId.assign(cap, UINT32_MAX);
    std::vector<uint32_t> counts;
    counts.reserve(nGrid);
    cellCoords.reserve(nGrid);
    for (size_t i = 0; i < nItems; ++i) {
      if (itemCell[i] == -3) continue;
      double x = 0, y = 0, z = 0;
      if (!getCoord(i, x, y, z) || !isGridCoord(x, y, z)) continue;
      const int64_t ix = (int64_t)std::floor(x * invCellSize);
      const int64_t iy = (int64_t)std::floor(y * invCellSize);
      const int64_t iz = (int64_t)std::floor(z * invCellSize);
      size_t slot = (size_t)hashCellKey(ix, iy, iz) & hashMask;
      uint32_t cid = UINT32_MAX;
      for (;;) {
        const uint32_t cur = hashCellId[slot];
        if (cur == UINT32_MAX) {
          cid = (uint32_t)counts.size();
          hashKeys[slot] = {ix, iy, iz};
          hashCellId[slot] = cid;
          counts.push_back(1);
          cellCoords.push_back({ix, iy, iz});
          break;
        }
        if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) {
          cid = cur;
          ++counts[cid];
          break;
        }
        slot = (slot + 1) & hashMask;
      }
      itemCell[i] = (int32_t)cid;
    }
    const size_t nCells = counts.size();
    cellOffset.assign(nCells + 1, 0);
    for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] = cellOffset[c] + counts[c];
    cellItems.resize(nGrid);
    std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (ptrdiff_t)nCells);
    for (size_t i = 0; i < nItems; ++i) {
      const int32_t cid = itemCell[i];
      if (cid >= 0) cellItems[cursor[(size_t)cid]++] = (uint32_t)i;
    }
  }

  inline int32_t findCell(double x, double y, double z) const {
    if (mode == GridMode::Empty) return -1;
    if (mode == GridMode::Dense3D) {
      const int64_t ix = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t iy = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t iz = (int64_t)std::floor((z - minZ) * invCellSize);
      if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return -1;
      return (int32_t)(((ix * ny) + iy) * nz + iz);
    }
    const int64_t ix = (int64_t)std::floor(x * invCellSize);
    const int64_t iy = (int64_t)std::floor(y * invCellSize);
    const int64_t iz = (int64_t)std::floor(z * invCellSize);
    return lookupHashCell(ix, iy, iz);
  }

  inline int32_t lookupHashCell(int64_t ix, int64_t iy, int64_t iz) const {
    size_t slot = (size_t)hashCellKey(ix, iy, iz) & hashMask;
    for (;;) {
      const uint32_t cur = hashCellId[slot];
      if (cur == UINT32_MAX) return -1;
      if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) return (int32_t)cur;
      slot = (slot + 1) & hashMask;
    }
  }

  template <class Fn>
  inline void forEachNeighborCell(double x, double y, double z, Fn&& fn) const {
    if (mode == GridMode::Empty) return;
    if (mode == GridMode::Dense3D) {
      const int64_t cx = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t cy = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t cz = (int64_t)std::floor((z - minZ) * invCellSize);
      const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
      const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
      const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
      if (x0 > x1 || y0 > y1 || z0 > z1) return;
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * nz;
          for (int64_t iz = z0; iz <= z1; ++iz) {
            const uint32_t cid = (uint32_t)(xyBase + iz);
            const uint32_t b = cellOffset[cid], e = cellOffset[cid + 1];
            if (b < e) fn(cid, b, e);
          }
        }
      }
      return;
    }
    const int64_t cx = (int64_t)std::floor(x * invCellSize);
    const int64_t cy = (int64_t)std::floor(y * invCellSize);
    const int64_t cz = (int64_t)std::floor(z * invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) fn((uint32_t)cid, b, e);
          }
        }
  }
  template <class Fn>
  inline void forEachNeighborSlice(double x, double y, double z, Fn&& fn) const {
    if (mode == GridMode::Empty) return;
    if (mode == GridMode::Dense3D) {
      const int64_t cx = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t cy = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t cz = (int64_t)std::floor((z - minZ) * invCellSize);
      const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
      const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
      const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
      if (x0 > x1 || y0 > y1 || z0 > z1) return;
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * nz;
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) fn(b, e);
        }
      }
      return;
    }
    const int64_t cx = (int64_t)std::floor(x * invCellSize);
    const int64_t cy = (int64_t)std::floor(y * invCellSize);
    const int64_t cz = (int64_t)std::floor(z * invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) fn(b, e);
          }
        }
  }
};

// Enumerate all unordered intra-chain pairs with dt < 15.0 via 13-offset half-neighborhood + disjoint extreme partition.
template <class EmitFn>
inline void forEachIntraTruthPair(const SpatialGrid& grid, EmitFn&& emit) {
  const auto& cAtoms = grid.cellTruthAtoms;
  auto pairRange = [&](uint32_t b1, uint32_t e1, uint32_t b2, uint32_t e2) {
    if (b2 >= e2) return;
    for (uint32_t i = b1; i < e1; ++i) {
      const TruthAtom& a = cAtoms[i];
      for (uint32_t j = b2; j < e2; ++j) {
        const TruthAtom& t = cAtoms[j];
        const double d2 = distSq3(a.x, a.y, a.z, t.x, t.y, t.z);
        if (!(d2 < LDDT_CUTOFF_SQ)) continue;
        const double dt = std::sqrt(d2);
        if (!(dt < LDDT_CUTOFF)) continue;
        emit(a.inChain, t.inChain, dt);
      }
    }
  };
  if (grid.mode == GridMode::Dense3D) {
    const int64_t nx = grid.nx, ny = grid.ny, nz = grid.nz;
    for (int64_t ix = 0; ix < nx; ++ix) {
      for (int64_t iy = 0; iy < ny; ++iy) {
        const int64_t xyBase = (ix * ny + iy) * nz;
        for (int64_t iz = 0; iz < nz; ++iz) {
          const uint32_t cid = (uint32_t)(xyBase + iz);
          const uint32_t b1 = grid.cellOffset[cid], e1 = grid.cellOffset[cid + 1];
          if (b1 == e1) continue;
          // 1a. Same cell (i < j)
          for (uint32_t i = b1; i < e1; ++i) {
            const TruthAtom& a = cAtoms[i];
            for (uint32_t j = i + 1; j < e1; ++j) {
              const TruthAtom& t = cAtoms[j];
              const double d2 = distSq3(a.x, a.y, a.z, t.x, t.y, t.z);
              if (!(d2 < LDDT_CUTOFF_SQ)) continue;
              const double dt = std::sqrt(d2);
              if (!(dt < LDDT_CUTOFF)) continue;
              emit(a.inChain, t.inChain, dt);
            }
          }
          // 1b. (0, 0, +1)
          if (iz + 1 < nz) pairRange(b1, e1, grid.cellOffset[cid + 1], grid.cellOffset[cid + 2]);
          const int64_t z0 = std::max<int64_t>(0, iz - 1), z1 = std::min<int64_t>(nz - 1, iz + 1);
          // 1c. (0, +1, -1..+1) merged slice
          if (iy + 1 < ny) {
            const int64_t nb = (ix * ny + (iy + 1)) * nz;
            pairRange(b1, e1, grid.cellOffset[(size_t)(nb + z0)], grid.cellOffset[(size_t)(nb + z1 + 1)]);
          }
          // 1d. (+1, -1..+1, -1..+1) 3 merged slices
          if (ix + 1 < nx) {
            const int64_t y0 = std::max<int64_t>(0, iy - 1), y1 = std::min<int64_t>(ny - 1, iy + 1);
            for (int64_t jy = y0; jy <= y1; ++jy) {
              const int64_t nb = ((ix + 1) * ny + jy) * nz;
              pairRange(b1, e1, grid.cellOffset[(size_t)(nb + z0)], grid.cellOffset[(size_t)(nb + z1 + 1)]);
            }
          }
        }
      }
    }
  } else if (grid.mode == GridMode::HashCSR) {
    static constexpr int64_t FWD[13][3] = {
        {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
        {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1},
        {1, 1, -1}, {1, 1, 0}, {1, 1, 1}};
    const size_t nCells = grid.cellCoords.size();
    for (size_t c = 0; c < nCells; ++c) {
      const uint32_t b1 = grid.cellOffset[c], e1 = grid.cellOffset[c + 1];
      for (uint32_t i = b1; i < e1; ++i) {
        const TruthAtom& a = cAtoms[i];
        for (uint32_t j = i + 1; j < e1; ++j) {
          const TruthAtom& t = cAtoms[j];
          const double d2 = distSq3(a.x, a.y, a.z, t.x, t.y, t.z);
          if (!(d2 < LDDT_CUTOFF_SQ)) continue;
          const double dt = std::sqrt(d2);
          if (!(dt < LDDT_CUTOFF)) continue;
          emit(a.inChain, t.inChain, dt);
        }
      }
      const CellKey ck = grid.cellCoords[c];
      for (int o = 0; o < 13; ++o) {
        const int32_t ncId = grid.lookupHashCell(ck.x + FWD[o][0], ck.y + FWD[o][1], ck.z + FWD[o][2]);
        if (ncId >= 0) pairRange(b1, e1, grid.cellOffset[(size_t)ncId], grid.cellOffset[(size_t)ncId + 1]);
      }
    }
  }
  // 2. Extreme vs Normal (once each) and 3. Extreme vs Extreme (ei < ej)
  const auto& eAtoms = grid.extremeTruthAtoms;
  const size_t nExt = eAtoms.size();
  if (nExt == 0) return;
  for (size_t ei = 0; ei < nExt; ++ei) {
    const TruthAtom& a = eAtoms[ei];
    for (const TruthAtom& t : cAtoms) {
      const double d2 = distSq3(a.x, a.y, a.z, t.x, t.y, t.z);
      if (!(d2 < LDDT_CUTOFF_SQ)) continue;
      const double dt = std::sqrt(d2);
      if (!(dt < LDDT_CUTOFF)) continue;
      emit(a.inChain, t.inChain, dt);
    }
    for (size_t ej = ei + 1; ej < nExt; ++ej) {
      const TruthAtom& t = eAtoms[ej];
      const double d2 = distSq3(a.x, a.y, a.z, t.x, t.y, t.z);
      if (!(d2 < LDDT_CUTOFF_SQ)) continue;
      const double dt = std::sqrt(d2);
      if (!(dt < LDDT_CUTOFF)) continue;
      emit(a.inChain, t.inChain, dt);
    }
  }
}

// Enumerate all inter-chain pairs (a in A, b in B) with dt < 15.0, emitting (inChainA, inChainB, dt).
template <class EmitFn>
inline void forEachInterTruthPair(const SpatialGrid& gridA, const SpatialGrid& gridB, EmitFn&& emit) {
  const size_t nA = gridA.cellTruthAtoms.size() + gridA.extremeTruthAtoms.size();
  const size_t nB = gridB.cellTruthAtoms.size() + gridB.extremeTruthAtoms.size();
  if (nA == 0 || nB == 0) return;
  const bool queryA = nA <= nB;
  const SpatialGrid& qGrid = queryA ? gridA : gridB;
  const SpatialGrid& tGrid = queryA ? gridB : gridA;
  const auto& qNormal = qGrid.cellTruthAtoms;
  const auto& qExt = qGrid.extremeTruthAtoms;
  const auto& tNormal = tGrid.cellTruthAtoms;
  const auto& tExt = tGrid.extremeTruthAtoms;

  for (const TruthAtom& qa : qNormal) {
    tGrid.forEachNeighborSlice(qa.x, qa.y, qa.z, [&](uint32_t b, uint32_t e) {
      for (uint32_t idx = b; idx < e; ++idx) {
        const TruthAtom& ta = tNormal[idx];
        const double d2 = distSq3(qa.x, qa.y, qa.z, ta.x, ta.y, ta.z);
        if (!(d2 < LDDT_CUTOFF_SQ)) continue;
        const double dt = std::sqrt(d2);
        if (!(dt < LDDT_CUTOFF)) continue;
        if (queryA) emit(qa.inChain, ta.inChain, dt);
        else emit(ta.inChain, qa.inChain, dt);
      }
    });
    for (const TruthAtom& ta : tExt) {
      const double d2 = distSq3(qa.x, qa.y, qa.z, ta.x, ta.y, ta.z);
      if (!(d2 < LDDT_CUTOFF_SQ)) continue;
      const double dt = std::sqrt(d2);
      if (!(dt < LDDT_CUTOFF)) continue;
      if (queryA) emit(qa.inChain, ta.inChain, dt);
      else emit(ta.inChain, qa.inChain, dt);
    }
  }
  for (const TruthAtom& qa : qExt) {
    for (const TruthAtom& ta : tNormal) {
      const double d2 = distSq3(qa.x, qa.y, qa.z, ta.x, ta.y, ta.z);
      if (!(d2 < LDDT_CUTOFF_SQ)) continue;
      const double dt = std::sqrt(d2);
      if (!(dt < LDDT_CUTOFF)) continue;
      if (queryA) emit(qa.inChain, ta.inChain, dt);
      else emit(ta.inChain, qa.inChain, dt);
    }
    for (const TruthAtom& ta : tExt) {
      const double d2 = distSq3(qa.x, qa.y, qa.z, ta.x, ta.y, ta.z);
      if (!(d2 < LDDT_CUTOFF_SQ)) continue;
      const double dt = std::sqrt(d2);
      if (!(dt < LDDT_CUTOFF)) continue;
      if (queryA) emit(qa.inChain, ta.inChain, dt);
      else emit(ta.inChain, qa.inChain, dt);
    }
  }
}

}  // namespace detail

struct SymReport { int combos = 0, chosen = -1; double lddt = -1; int atomSwaps = 0; };

// two sums over rows [0, n) on fixed parts, each part's added in order (the same sums on any machine)
template <class F> inline std::pair<double, double> sums2(size_t n, const F& f) {
  const int T = (int)std::min<size_t>(of3::LOSS_THREADS, std::max<size_t>(n, 1));
  std::vector<std::pair<double, double>> part(T, {0, 0});
  std::vector<std::thread> th;
  for (int t = 1; t < T; ++t) th.emplace_back([&, t] { part[t] = f(n * t / T, n * (t + 1) / T); });
  part[0] = f(0, n / T);
  for (auto& h : th) h.join();
  std::pair<double, double> s{0, 0};
  for (auto& p : part) { s.first += p.first; s.second += p.second; }
  return s;
}
// one lDDT term (lddt_dist): counted where the true distance is under 15
inline void lddtTerm(double dp, double dt, double& s, double& c) {
  if (!(dt < 15)) return;
  const double d = std::fabs(dt - dp);
  s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
}
inline double dist3(const std::vector<double>& x, size_t a, size_t b) {
  double d2 = 0; for (int k = 0; k < 3; ++k) { const double e = x[a * 3 + k] - x[b * 3 + k]; d2 += e * e; } return std::sqrt(d2);
}

// P: the chain-cropped entry (of3perm.h's); keep: the crop's tokens in P; xp: the sample in the crop's dense layout;
// standard[k]: crop token k's residue name for a standard residue (the twenty, UNK, A G C U N, DA DG DC DT DN), "" for a
// ligand or a modified residue - a standard one swaps only by the table (and most have nothing to swap), the others by
// their perms.txt alternatives. Writes the truth in the crop's dense layout.
inline SymReport symmetryTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                               const std::vector<std::string>& standard, std::mt19937_64& gen,
                               std::vector<double>& xtOut, std::vector<double>& gmOut) {
  SymReport rep;
  const int D = P.dense, m = (int)keep.size();
  // the chains, in P's order, and each chain's existing atom slots (flat, matching Boltz-2's atom_idx + offset)
  std::vector<int> chainOf(P.n), count, ent;
  std::vector<std::vector<size_t>> chainSlots;
  std::vector<size_t> atomInChain((size_t)P.n * D, 0);
  for (int t = 0; t < P.n; ++t) {
    if (t == 0 || P.asym[t] != P.asym[t - 1]) { count.push_back(0); ent.push_back(P.ent[t]); chainSlots.emplace_back(); }
    chainOf[t] = (int)count.size() - 1;
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) {
        atomInChain[slot] = chainSlots.back().size();
        chainSlots.back().push_back(slot);
        ++count.back();
      }
    }
  }
  const int nc = (int)count.size();
  // the crop's atoms, in its order: the crop slot, its chain, its flat index within the chain, the dense slot
  struct At { size_t slot; int chain; size_t inChain; int s; };
  std::vector<At> atoms;
  std::vector<char> inCrop(nc, 0);
  std::vector<size_t> tokenStart(m + 1, 0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k], c = chainOf[t];
    inCrop[c] = 1;
    tokenStart[k] = atoms.size();
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (!P.name[slot].empty()) atoms.push_back({(size_t)k * D + s, c, atomInChain[slot], s});
    }
  }
  tokenStart[m] = atoms.size();
  const size_t A = atoms.size();
  auto source = [&](const At& a, int to) { return chainSlots[to][a.inChain]; };
  // the combinations: product over the crop's chains of their swaps
  std::vector<int> cropChains; for (int c = 0; c < nc; ++c) if (inCrop[c]) cropChains.push_back(c);
  std::vector<std::vector<int>> options;
  for (int c : cropChains) {
    std::vector<int> o; for (int j = 0; j < nc; ++j) if (ent[j] == ent[c] && count[j] == count[c]) o.push_back(j);
    options.push_back(o);
  }
  std::vector<std::vector<int>> combos;
  {
    std::vector<size_t> at(options.size(), 0);
    for (int seen = 0; seen < 1000; ++seen) {
      std::vector<int> pick(options.size());
      for (size_t i = 0; i < options.size(); ++i) pick[i] = options[i][at[i]];
      std::vector<int> sorted = pick; std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) combos.push_back(pick);
      size_t i = options.size();          // (itertools.product: the last position fastest)
      while (i > 0 && ++at[i - 1] == options[i - 1].size()) at[--i] = 0;
      if (i == 0) break;
    }
  }
  if (combos.size() > 100) { std::shuffle(combos.begin(), combos.end(), gen); combos.resize(100); }
  rep.combos = (int)combos.size();

  // Compact predicted coordinates indexed by crop atom [0, A) (avoids dense A*A dp matrix).
  std::vector<double> xpCompact(A * 3);
  for (size_t i = 0; i < A; ++i) {
    const double* srcP = &xp[atoms[i].slot * 3];
    xpCompact[i * 3 + 0] = srcP[0];
    xpCompact[i * 3 + 1] = srcP[1];
    xpCompact[i * 3 + 2] = srcP[2];
  }

  // Group crop atoms by crop chain index u in [0, C) and build per-chain L1-compact xpByInChain.
  const int C = (int)cropChains.size();
  std::vector<int> cropChainIdx(nc, -1);
  for (int u = 0; u < C; ++u) cropChainIdx[cropChains[u]] = u;
  std::vector<std::vector<uint32_t>> chainAtoms(C);
  std::vector<std::vector<uint32_t>> cropAtomOfInChain(C);
  std::vector<std::vector<double>> xpByInChain(C);
  std::vector<char> fullChainInCrop(C, 0);
  bool hasDupInChain = false;
  for (int u = 0; u < C; ++u) {
    const size_t nCh = (size_t)count[cropChains[u]];
    cropAtomOfInChain[u].assign(nCh, UINT32_MAX);
    xpByInChain[u].assign(nCh * 3, 0.0);
  }
  for (size_t i = 0; i < A; ++i) {
    const int u = cropChainIdx[atoms[i].chain];
    const size_t ic = atoms[i].inChain;
    chainAtoms[u].push_back((uint32_t)i);
    if (cropAtomOfInChain[u][ic] != UINT32_MAX) hasDupInChain = true;
    cropAtomOfInChain[u][ic] = (uint32_t)i;
    xpByInChain[u][ic * 3 + 0] = xpCompact[i * 3 + 0];
    xpByInChain[u][ic * 3 + 1] = xpCompact[i * 3 + 1];
    xpByInChain[u][ic * 3 + 2] = xpCompact[i * 3 + 2];
  }
  if (!hasDupInChain) {
    for (int u = 0; u < C; ++u) fullChainInCrop[u] = (chainAtoms[u].size() == (size_t)count[cropChains[u]]);
  }

  // Stage 1: Dyadic-integer Chain-Pair Memoization DAG + 15 A Truth CSR Cell List.
  std::vector<double> xt(A * 3), gm(A);
  std::vector<int> bestToVec(nc, -1);
  for (int c : cropChains) bestToVec[c] = c;

  if (!combos.empty() && A > 0 && !hasDupInChain) {
    // 1. Identify referenced truth chains and compute per-(u, T_u) resolved counts (decoupled from finiteness).
    std::vector<char> truthUsed(nc, 0);
    std::vector<uint32_t> resolvedMap((size_t)C * nc, UINT32_MAX);
    std::vector<size_t> comboResolved(combos.size(), 0);
    bool anyValidCombo = false;
    for (size_t ci = 0; ci < combos.size(); ++ci) {
      size_t res = 0;
      for (int u = 0; u < C; ++u) {
        const int T = combos[ci][u];
        truthUsed[T] = 1;
        uint32_t& cell = resolvedMap[(size_t)u * nc + T];
        if (cell == UINT32_MAX) {
          uint32_t cnt = 0;
          for (uint32_t ai : chainAtoms[u]) cnt += (uint32_t)(P.gm[chainSlots[T][atoms[ai].inChain]] > 0);
          cell = cnt;
        }
        res += cell;
      }
      comboResolved[ci] = res;
      if (res > 3) anyValidCombo = true;
    }

    if (anyValidCombo) {
      // 2. Build compact resolved finite truth atoms, AABBs, and 15 A CSR spatial grids per referenced truth chain.
      std::vector<std::vector<detail::TruthAtom>> truthAtoms(nc);
      std::vector<detail::Aabb3> truthAabb(nc);
      std::vector<detail::SpatialGrid> truthGrid(nc);
      for (int T = 0; T < nc; ++T) {
        if (!truthUsed[T]) continue;
        auto& ta = truthAtoms[T];
        auto& box = truthAabb[T];
        const auto& slots = chainSlots[T];
        ta.reserve(slots.size());
        for (size_t idx = 0; idx < slots.size(); ++idx) {
          const size_t slot = slots[idx];
          if (!(P.gm[slot] > 0)) continue;
          const double x = P.xt[slot * 3 + 0];
          const double y = P.xt[slot * 3 + 1];
          const double z = P.xt[slot * 3 + 2];
          if (!detail::isFiniteCoord(x, y, z)) continue;
          ta.push_back({(uint32_t)idx, x, y, z});
          if (!detail::isGridCoord(x, y, z)) box.hasExtreme = true;
          if (!box.valid) {
            box.minX = box.maxX = x; box.minY = box.maxY = y; box.minZ = box.maxZ = z;
            box.valid = true;
          } else {
            if (x < box.minX) box.minX = x;
            if (x > box.maxX) box.maxX = x;
            if (y < box.minY) box.minY = y;
            if (y > box.maxY) box.maxY = y;
            if (z < box.minZ) box.minZ = z;
            if (z > box.maxZ) box.maxZ = z;
          }
        }
        truthGrid[T].build(ta.size(), [&](size_t i, double& x, double& y, double& z) {
          x = ta[i].x; y = ta[i].y; z = ta[i].z;
          return true;
        });
        truthGrid[T].attachTruthAtoms(ta);
      }

      // 3. Deduplicate intra-chain tasks (u, T_u) and inter-chain tasks (u, T_u, v, T_v) across valid combos.
      struct IntraTask { int u, T; };
      struct InterTask { int u, Tu, v, Tv; };
      std::vector<IntraTask> intraTasks;
      std::vector<int> intraId((size_t)C * nc, -1);
      std::vector<uint32_t> truthIntraUse(nc, 0);

      std::vector<InterTask> interTasks;
      std::map<uint64_t, int> interIdMap;
      auto makeInterKey = [&](int u, int Tu, int v, int Tv) -> uint64_t {
        return (((((uint64_t)(uint32_t)u << 16) | (uint64_t)(uint32_t)Tu) << 16) |
                (uint64_t)(uint32_t)v) << 16 | (uint64_t)(uint32_t)Tv;
      };
      const bool smallIds = (C < 65536 && nc < 65536);
      std::map<std::array<int, 4>, int> interIdMapLarge;
      std::map<std::pair<int, int>, uint32_t> truthInterUse;

      // Per-combo task references (flat CSR-style indexing: C intra + C*(C-1)/2 inter per combo).
      const size_t nInterPerCombo = (size_t)C * (size_t)(C > 0 ? C - 1 : 0) / 2;
      std::vector<int> comboIntraIds(combos.size() * (size_t)C, -1);
      std::vector<int> comboInterIds(combos.size() * nInterPerCombo, -1);

      for (size_t ci = 0; ci < combos.size(); ++ci) {
        if (comboResolved[ci] <= 3) continue;
        for (int u = 0; u < C; ++u) {
          const int T = combos[ci][u];
          int& id = intraId[(size_t)u * nc + T];
          if (id < 0) {
            id = (int)intraTasks.size();
            intraTasks.push_back({u, T});
            ++truthIntraUse[T];
          }
          comboIntraIds[ci * (size_t)C + (size_t)u] = id;
        }
        size_t pairPos = 0;
        for (int u = 0; u < C; ++u) {
          const int Tu = combos[ci][u];
          for (int v = u + 1; v < C; ++v, ++pairPos) {
            const int Tv = combos[ci][v];
            if (!detail::aabbWithinCutoff(truthAabb[Tu], truthAabb[Tv])) continue;
            int id = -1;
            if (smallIds) {
              const uint64_t key = makeInterKey(u, Tu, v, Tv);
              auto [it, ins] = interIdMap.emplace(key, (int)interTasks.size());
              id = it->second;
              if (ins) {
                interTasks.push_back({u, Tu, v, Tv});
                ++truthInterUse[{std::min(Tu, Tv), std::max(Tu, Tv)}];
              }
            } else {
              const std::array<int, 4> key{u, Tu, v, Tv};
              auto [it, ins] = interIdMapLarge.emplace(key, (int)interTasks.size());
              id = it->second;
              if (ins) {
                interTasks.push_back({u, Tu, v, Tv});
                ++truthInterUse[{std::min(Tu, Tv), std::max(Tu, Tv)}];
              }
            }
            comboInterIds[ci * nInterPerCombo + pairPos] = id;
          }
        }
      }

      // 4. Build truth-pair caches in parallel for reused truth chains/pairs within MAX_CACHED_TRUTH_PAIRS.
      struct CacheJob {
        bool isIntra = true;
        int T1 = 0, T2 = 0;
        std::vector<detail::TruthPair> pairs;
        bool valid = false;
      };
      std::vector<CacheJob> cacheJobs;
      std::vector<int> intraCacheJob(nc, -1);
      std::map<std::pair<int, int>, int> interCacheJob;
      for (int T = 0; T < nc; ++T) {
        if (truthIntraUse[T] <= 1 || truthAtoms[T].size() < 2) continue;
        intraCacheJob[T] = (int)cacheJobs.size();
        cacheJobs.push_back({true, T, T, {}, false});
      }
      for (const auto& [tp, useCnt] : truthInterUse) {
        if (useCnt <= 1) continue;
        interCacheJob[tp] = (int)cacheJobs.size();
        cacheJobs.push_back({false, tp.first, tp.second, {}, false});
      }
      if (!cacheJobs.empty()) {
        std::atomic<size_t> budgetUsed{0};
        auto runCacheJob = [&](size_t ji) {
          CacheJob& job = cacheJobs[ji];
          bool overflow = false;
          size_t localBatch = 0;
          auto pushPair = [&](uint32_t i1, uint32_t i2, double dt) {
            if (overflow) return;
            if (++localBatch == 256) {
              if (budgetUsed.fetch_add(256, std::memory_order_relaxed) + 256 > detail::MAX_CACHED_TRUTH_PAIRS) {
                overflow = true;
                return;
              }
              localBatch = 0;
            }
            job.pairs.push_back({i1, i2, dt});
          };
          if (job.isIntra) {
            detail::forEachIntraTruthPair(truthGrid[job.T1], pushPair);
          } else {
            detail::forEachInterTruthPair(truthGrid[job.T1], truthGrid[job.T2], pushPair);
          }
          if (!overflow && localBatch > 0) {
            if (budgetUsed.fetch_add(localBatch, std::memory_order_relaxed) + localBatch > detail::MAX_CACHED_TRUTH_PAIRS) {
              overflow = true;
            }
          }
          if (overflow) {
            job.pairs.clear();
            job.pairs.shrink_to_fit();
            job.valid = false;
          } else {
            job.valid = true;
          }
        };
        if (cacheJobs.size() > 1 && A >= 256) {
          const int nThreads = (int)std::min<size_t>(of3::LOSS_THREADS, cacheJobs.size());
          std::atomic<size_t> nextJob{0};
          auto worker = [&]() {
            for (;;) {
              const size_t ji = nextJob.fetch_add(1, std::memory_order_relaxed);
              if (ji >= cacheJobs.size()) break;
              runCacheJob(ji);
            }
          };
          std::vector<std::thread> th;
          th.reserve((size_t)(nThreads - 1));
          for (int t = 1; t < nThreads; ++t) th.emplace_back(worker);
          worker();
          for (auto& h : th) h.join();
        } else {
          for (size_t ji = 0; ji < cacheJobs.size(); ++ji) runCacheJob(ji);
        }
      }

      // 5. Evaluate unique memoized chain-pair tasks (parallel when workload warrants threading).
      const size_t nIntra = intraTasks.size();
      const size_t nInter = interTasks.size();
      const size_t nTasks = nIntra + nInter;
      std::vector<detail::LddtAcc> intraScores(nIntra);
      std::vector<detail::LddtAcc> interScores(nInter);

      auto evalIntra = [&](size_t ti) {
        const IntraTask& task = intraTasks[ti];
        const double* xpU = xpByInChain[task.u].data();
        const bool fullU = fullChainInCrop[task.u] != 0;
        const auto& mapU = cropAtomOfInChain[task.u];
        detail::LddtAcc acc;
        const int cj = intraCacheJob[task.T];
        if (cj >= 0 && cacheJobs[cj].valid) {
          const auto& pairs = cacheJobs[cj].pairs;
          if (fullU) {
            for (const detail::TruthPair& pr : pairs) {
              detail::lddtAddKnownDt(&xpU[(size_t)pr.idx1 * 3], &xpU[(size_t)pr.idx2 * 3], pr.dt, acc);
            }
          } else {
            for (const detail::TruthPair& pr : pairs) {
              if (mapU[pr.idx1] == UINT32_MAX || mapU[pr.idx2] == UINT32_MAX) continue;
              detail::lddtAddKnownDt(&xpU[(size_t)pr.idx1 * 3], &xpU[(size_t)pr.idx2 * 3], pr.dt, acc);
            }
          }
        } else {
          detail::forEachIntraTruthPair(truthGrid[task.T], [&](uint32_t i1, uint32_t i2, double dt) {
            if (!fullU && (mapU[i1] == UINT32_MAX || mapU[i2] == UINT32_MAX)) return;
            detail::lddtAddKnownDt(&xpU[(size_t)i1 * 3], &xpU[(size_t)i2 * 3], dt, acc);
          });
        }
        // Unordered intra pairs (i < j) contribute identically for (i, j) and (j, i).
        intraScores[ti] = {acc.q * 2, acc.c * 2};
      };

      auto evalInter = [&](size_t ti) {
        const InterTask& task = interTasks[ti];
        const double* xpU = xpByInChain[task.u].data();
        const double* xpV = xpByInChain[task.v].data();
        const bool fullUV = (fullChainInCrop[task.u] != 0) && (fullChainInCrop[task.v] != 0);
        const auto& mapU = cropAtomOfInChain[task.u];
        const auto& mapV = cropAtomOfInChain[task.v];
        detail::LddtAcc acc;
        const int T1 = std::min(task.Tu, task.Tv);
        const int T2 = std::max(task.Tu, task.Tv);
        const bool swapped = (task.Tu > task.Tv);
        auto it = interCacheJob.find({T1, T2});
        if (it != interCacheJob.end() && cacheJobs[it->second].valid) {
          const auto& pairs = cacheJobs[it->second].pairs;
          const double* xp1 = swapped ? xpV : xpU;
          const double* xp2 = swapped ? xpU : xpV;
          if (fullUV) {
            for (const detail::TruthPair& pr : pairs) {
              detail::lddtAddKnownDt(&xp1[(size_t)pr.idx1 * 3], &xp2[(size_t)pr.idx2 * 3], pr.dt, acc);
            }
          } else {
            const auto& map1 = swapped ? mapV : mapU;
            const auto& map2 = swapped ? mapU : mapV;
            for (const detail::TruthPair& pr : pairs) {
              if (map1[pr.idx1] == UINT32_MAX || map2[pr.idx2] == UINT32_MAX) continue;
              detail::lddtAddKnownDt(&xp1[(size_t)pr.idx1 * 3], &xp2[(size_t)pr.idx2 * 3], pr.dt, acc);
            }
          }
        } else {
          detail::forEachInterTruthPair(truthGrid[task.Tu], truthGrid[task.Tv],
                                        [&](uint32_t i1, uint32_t i2, double dt) {
                                          if (!fullUV && (mapU[i1] == UINT32_MAX || mapV[i2] == UINT32_MAX)) return;
                                          detail::lddtAddKnownDt(&xpU[(size_t)i1 * 3], &xpV[(size_t)i2 * 3], dt, acc);
                                        });
        }
        // Unordered chain pair (u < v) contributes identically for (u, v) and (v, u).
        interScores[ti] = {acc.q * 2, acc.c * 2};
      };

      if (nTasks > 1 && A >= 128) {
        const int nThreads = (int)std::min<size_t>(of3::LOSS_THREADS, nTasks);
        std::atomic<size_t> nextTask{0};
        auto worker = [&]() {
          for (;;) {
            const size_t idx = nextTask.fetch_add(1, std::memory_order_relaxed);
            if (idx >= nTasks) break;
            if (idx < nIntra) evalIntra(idx);
            else evalInter(idx - nIntra);
          }
        };
        std::vector<std::thread> th;
        th.reserve((size_t)(nThreads - 1));
        for (int t = 1; t < nThreads; ++t) th.emplace_back(worker);
        worker();
        for (auto& h : th) h.join();
      } else {
        for (size_t ti = 0; ti < nIntra; ++ti) evalIntra(ti);
        for (size_t ti = 0; ti < nInter; ++ti) evalInter(ti);
      }

      // 6. Exact combo reduction in ci = 0 .. combos.size()-1 order with strict tie-breaking.
      int bestComboIdx = -1;
      for (size_t ci = 0; ci < combos.size(); ++ci) {
        if (comboResolved[ci] <= 3) continue;
        uint64_t qSum = 0, cSum = 0;
        const size_t intraBase = ci * (size_t)C;
        for (int u = 0; u < C; ++u) {
          const int id = comboIntraIds[intraBase + (size_t)u];
          qSum += intraScores[id].q;
          cSum += intraScores[id].c;
        }
        const size_t interBase = ci * nInterPerCombo;
        for (size_t p = 0; p < nInterPerCombo; ++p) {
          const int id = comboInterIds[interBase + p];
          if (id >= 0) {
            qSum += interScores[id].q;
            cSum += interScores[id].c;
          }
        }
        const double l = (1e-10 + 0.25 * (double)qSum) / (1e-10 + (double)cSum);
        if (l > rep.lddt && comboResolved[ci] > 3) {
          rep.lddt = l;
          rep.chosen = (int)ci;
          bestComboIdx = (int)ci;
        }
      }
      if (bestComboIdx >= 0) {
        for (int u = 0; u < C; ++u) bestToVec[cropChains[u]] = combos[bestComboIdx][u];
      }
    }
  } else if (!combos.empty() && A > 0 && hasDupInChain) {
    // Fallback for degenerate crops with duplicate token entries in `keep`.
    std::vector<double> xc(A * 3), gc(A);
    for (size_t ci = 0; ci < combos.size(); ++ci) {
      std::vector<int> toVec(nc, -1);
      for (int u = 0; u < C; ++u) toVec[cropChains[u]] = combos[ci][u];
      size_t resolved = 0;
      for (size_t i = 0; i < A; ++i) {
        const size_t sa = source(atoms[i], toVec[atoms[i].chain]);
        for (int k = 0; k < 3; ++k) xc[i * 3 + k] = P.xt[sa * 3 + k];
        gc[i] = P.gm[sa];
        resolved += gc[i] > 0;
      }
      if (resolved <= 3) continue;
      detail::LddtAcc acc;
      for (size_t i = 0; i < A; ++i) {
        if (!(gc[i] > 0)) continue;
        for (size_t q = i + 1; q < A; ++q) {
          if (!(gc[q] > 0)) continue;
          const double d2 = detail::distSq3Ptr(&xc[i * 3], &xc[q * 3]);
          if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
          const double dt = std::sqrt(d2);
          if (!(dt < detail::LDDT_CUTOFF)) continue;
          detail::lddtAddKnownDt(&xpCompact[i * 3], &xpCompact[q * 3], dt, acc);
        }
      }
      const double l = (1e-10 + 0.25 * (double)(acc.q * 2)) / (1e-10 + (double)(acc.c * 2));
      if (l > rep.lddt && resolved > 3) {
        rep.lddt = l;
        rep.chosen = (int)ci;
        bestToVec = std::move(toVec);
      }
    }
  }

  // Materialize post-Stage-1 truth directly from P.xt/P.gm via bestToVec (preserves any non-finite coords bit-for-bit).
  for (size_t i = 0; i < A; ++i) {
    const size_t sa = source(atoms[i], bestToVec[atoms[i].chain]);
    for (int k = 0; k < 3; ++k) xt[i * 3 + k] = P.xt[sa * 3 + k];
    gm[i] = P.gm[sa];
  }
  // the atom swaps: each a list of alternatives, an alternative a list of (i, j) - atom i takes atom j's truth
  using Alt = std::vector<std::pair<size_t, size_t>>;
  std::vector<std::vector<Alt>> groups;
  static const std::map<std::string, std::vector<std::vector<std::pair<const char*, const char*>>>> TABLE = {
      {"ASP", {{{"OD1", "OD2"}, {"OD2", "OD1"}}}}, {"GLU", {{{"OE1", "OE2"}, {"OE2", "OE1"}}}},
      {"PHE", {{{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}}}},
      {"TYR", {{{"CD1", "CD2"}, {"CD2", "CD1"}, {"CE1", "CE2"}, {"CE2", "CE1"}}}},
      {"A", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"G", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"C", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"U", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"DA", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"DG", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}},
      {"DC", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}, {"DT", {{{"OP1", "OP2"}, {"OP2", "OP1"}}}}};
  auto atomOf = [&](size_t a0, size_t a1, const std::string& nm) -> long {
    for (size_t i = a0; i < a1; ++i) {
      const At& a = atoms[i];
      if (P.name[(size_t)keep[(a.slot / D)] * D + a.s] == nm) return (long)i;
    }
    return -1;
  };
  for (int k = 0; k < m; ++k) {
    auto it = TABLE.find(standard[k]);
    if (it == TABLE.end()) continue;
    std::vector<Alt> alts;
    for (const auto& sym : it->second) {
      Alt a; bool ok = true;
      for (auto [x, y] : sym) {
        const long i = atomOf(tokenStart[k], tokenStart[k + 1], x), j = atomOf(tokenStart[k], tokenStart[k + 1], y);
        if (i < 0 || j < 0) { ok = false; break; }
        a.push_back({(size_t)i, (size_t)j});
      }
      if (ok) alts.push_back(a);
    }
    if (!alts.empty()) groups.push_back(alts);
  }
  // the ligands and modified residues: a molecule (asym, residue) a group, first appearance in the crop's order; an
  // alternative's atom pairs where every alternative names an atom the crop has (slice_valid_index)
  // The featuriser can move a residue to another chain. Truth atoms and perms.txt use its original chain.
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };
  std::set<std::pair<int, int>> done;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const auto mol = component(t);
    if (!standard[k].empty() || done.count(mol)) continue;
    done.insert(mol);
    std::map<std::string, size_t> byName;     // the molecule's atoms in the crop
    int gtTok = -1;
    for (int k2 = k; k2 < m; ++k2) {
      if (component(keep[k2]) != mol) continue;
      for (size_t i = tokenStart[k2]; i < tokenStart[k2 + 1]; ++i) {
        const size_t sa = source(atoms[i], bestToVec[atoms[i].chain]);
        if (gtTok < 0) gtTok = (int)(sa / D);
        byName[P.name[sa]] = i;
      }
    }
    if (gtTok < 0) continue;
    auto pit = P.perms.find(component(gtTok));
    if (pit == P.perms.end()) continue;
    const auto& namings = pit->second;
    if (namings.empty() || namings[0].empty()) continue;
    // Reject malformed rows before they can remove columns from valid alternatives.
    const auto& ref = namings[0];
    const size_t width = ref.size();
    std::vector<std::string> names = ref, sorted;
    std::sort(names.begin(), names.end());
    if (std::adjacent_find(names.begin(), names.end()) != names.end()) continue;
    std::vector<const std::vector<std::string>*> valid{&ref};
    for (size_t r = 1; r < namings.size(); ++r) {
      if (namings[r].size() != width) continue;
      sorted = namings[r];
      std::sort(sorted.begin(), sorted.end());
      if (sorted == names) valid.push_back(&namings[r]);
    }
    std::vector<size_t> cols;
    std::set<std::string> retained;
    for (size_t q = 0; q < width; ++q) {
      bool all = true;
      for (const auto* nm : valid) all = all && byName.count((*nm)[q]);
      if (all) { cols.push_back(q); retained.insert(ref[q]); }
    }
    std::vector<Alt> alts;
    for (const auto* nm : valid) {
      // A full permutation is still one on the crop only if every source is also a destination. (Boltz-2 itself scores the others
      // too, two atoms then taking one atom's place: a departure from it.)
      if (!std::all_of(cols.begin(), cols.end(), [&](size_t q) { return retained.count((*nm)[q]); })) continue;
      Alt a; for (size_t q : cols) a.push_back({byName.at(ref[q]), byName.at((*nm)[q])});
      alts.push_back(a);
    }
    if (!cols.empty()) groups.push_back(alts);
  }
  if (!groups.empty() && A > 0) {
    // Stage 2: Zero-copy atom swaps using a 15 A CSR spatial grid over post-Stage-1 resolved finite atoms.
    detail::SpatialGrid s2Grid;
    auto rebuildS2Grid = [&]() {
      s2Grid.build(A, [&](size_t i, double& x, double& y, double& z) {
        if (!(gm[i] > 0)) return false;
        x = xt[i * 3 + 0]; y = xt[i * 3 + 1]; z = xt[i * 3 + 2];
        return true;
      });
    };
    rebuildS2Grid();
    std::vector<uint32_t> overflowItems;
    std::vector<uint8_t> inOverflow(A, 0);
    std::vector<uint32_t> inIdxStamp(A, 0);
    std::vector<uint32_t> idxPos(A, 0);
    uint32_t stamp = 0;
    std::vector<size_t> idx;
    std::vector<double> tmpX, bestTmpX;
    std::vector<double> tmpG, bestTmpG;

    auto evalSubLddt = [&](const std::vector<size_t>& groupIdx, const std::vector<double>& gx,
                           const std::vector<double>& gg, uint32_t curStamp) -> double {
      const size_t K = groupIdx.size();
      detail::LddtAcc acc;
      for (size_t p = 0; p < K; ++p) {
        if (!(gg[p] > 0)) continue;
        const size_t q = groupIdx[p];
        const double qx = gx[p * 3 + 0], qy = gx[p * 3 + 1], qz = gx[p * 3 + 2];
        if (!detail::isFiniteCoord(qx, qy, qz)) continue;
        const double* pq = &xpCompact[q * 3];

        // 1. Pairs (r, q) where r is also inside groupIdx (tentative coords gx/gg).
        for (size_t rp = 0; rp < K; ++rp) {
          if (rp == p || !(gg[rp] > 0)) continue;
          const double d2 = detail::distSq3(gx[rp * 3 + 0], gx[rp * 3 + 1], gx[rp * 3 + 2], qx, qy, qz);
          if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
          const double dt = std::sqrt(d2);
          if (!(dt < detail::LDDT_CUTOFF)) continue;
          detail::lddtAddKnownDt(&xpCompact[groupIdx[rp] * 3], pq, dt, acc);
        }

        // 2. Pairs (r, q) where r is outside groupIdx (unmodified xt/gm).
        if (detail::isGridCoord(qx, qy, qz)) {
          s2Grid.forEachNeighborCell(qx, qy, qz, [&](uint32_t cid, uint32_t b, uint32_t e) {
            for (uint32_t ci = b; ci < e; ++ci) {
              const uint32_t r = s2Grid.cellItems[ci];
              if (s2Grid.itemCell[r] != (int32_t)cid || inIdxStamp[r] == curStamp) continue;
              const double d2 = detail::distSq3(xt[(size_t)r * 3 + 0], xt[(size_t)r * 3 + 1], xt[(size_t)r * 3 + 2],
                                                qx, qy, qz);
              if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
              const double dt = std::sqrt(d2);
              if (!(dt < detail::LDDT_CUTOFF)) continue;
              detail::lddtAddKnownDt(&xpCompact[(size_t)r * 3], pq, dt, acc);
            }
          });
          for (uint32_t r : s2Grid.extremeItems) {
            if (s2Grid.itemCell[r] != -3 || inIdxStamp[r] == curStamp) continue;
            const double d2 = detail::distSq3(xt[(size_t)r * 3 + 0], xt[(size_t)r * 3 + 1], xt[(size_t)r * 3 + 2],
                                              qx, qy, qz);
            if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
            const double dt = std::sqrt(d2);
            if (!(dt < detail::LDDT_CUTOFF)) continue;
            detail::lddtAddKnownDt(&xpCompact[(size_t)r * 3], pq, dt, acc);
          }
          for (uint32_t r : overflowItems) {
            if (s2Grid.itemCell[r] != -2 || inIdxStamp[r] == curStamp) continue;
            const double d2 = detail::distSq3(xt[(size_t)r * 3 + 0], xt[(size_t)r * 3 + 1], xt[(size_t)r * 3 + 2],
                                              qx, qy, qz);
            if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
            const double dt = std::sqrt(d2);
            if (!(dt < detail::LDDT_CUTOFF)) continue;
            detail::lddtAddKnownDt(&xpCompact[(size_t)r * 3], pq, dt, acc);
          }
        } else {
          // Extreme query atom (|coord| >= 1e9): scan all resolved finite atoms outside groupIdx directly.
          for (size_t r = 0; r < A; ++r) {
            if (inIdxStamp[r] == curStamp || !(gm[r] > 0)) continue;
            const double d2 = detail::distSq3(xt[r * 3 + 0], xt[r * 3 + 1], xt[r * 3 + 2], qx, qy, qz);
            if (!(d2 < detail::LDDT_CUTOFF_SQ)) continue;
            const double dt = std::sqrt(d2);
            if (!(dt < detail::LDDT_CUTOFF)) continue;
            detail::lddtAddKnownDt(&xpCompact[r * 3], pq, dt, acc);
          }
        }
      }
      return (1e-10 + 0.25 * (double)acc.q) / (1e-10 + (double)acc.c);
    };

    for (const auto& alts : groups) {
      std::set<size_t> idxSet;
      for (const auto& a : alts) for (auto [i, j] : a) idxSet.insert(i);
      idx.assign(idxSet.begin(), idxSet.end());
      const size_t K = idx.size();
      if (K == 0) continue;
      if (++stamp == 0) { std::fill(inIdxStamp.begin(), inIdxStamp.end(), 0); stamp = 1; }
      tmpX.resize(K * 3);
      tmpG.resize(K);
      for (size_t p = 0; p < K; ++p) {
        const size_t i = idx[p];
        inIdxStamp[i] = stamp;
        idxPos[i] = (uint32_t)p;
        tmpX[p * 3 + 0] = xt[i * 3 + 0];
        tmpX[p * 3 + 1] = xt[i * 3 + 1];
        tmpX[p * 3 + 2] = xt[i * 3 + 2];
        tmpG[p] = gm[i];
      }
      const double cur = evalSubLddt(idx, tmpX, tmpG, stamp);
      double bestGain = 0;
      bool haveBest = false;
      for (const auto& a : alts) {
        for (size_t p = 0; p < K; ++p) {
          const size_t i = idx[p];
          tmpX[p * 3 + 0] = xt[i * 3 + 0];
          tmpX[p * 3 + 1] = xt[i * 3 + 1];
          tmpX[p * 3 + 2] = xt[i * 3 + 2];
          tmpG[p] = gm[i];
        }
        for (auto [i, j] : a) {
          const uint32_t p = idxPos[i];
          tmpX[(size_t)p * 3 + 0] = xt[j * 3 + 0];
          tmpX[(size_t)p * 3 + 1] = xt[j * 3 + 1];
          tmpX[(size_t)p * 3 + 2] = xt[j * 3 + 2];
          tmpG[p] = gm[j];
        }
        const double gain = evalSubLddt(idx, tmpX, tmpG, stamp) - cur;
        if (gain > bestGain) {
          bestGain = gain;
          haveBest = true;
          bestTmpX = tmpX;
          bestTmpG = tmpG;
        }
      }
      if (haveBest) {
        for (size_t p = 0; p < K; ++p) {
          const size_t i = idx[p];
          const double nx = bestTmpX[p * 3 + 0], ny = bestTmpX[p * 3 + 1], nz = bestTmpX[p * 3 + 2];
          const double ng = bestTmpG[p];
          xt[i * 3 + 0] = nx; xt[i * 3 + 1] = ny; xt[i * 3 + 2] = nz;
          gm[i] = ng;
          const int32_t oldCell = s2Grid.itemCell[i];
          if (!(ng > 0) || !detail::isFiniteCoord(nx, ny, nz)) {
            s2Grid.itemCell[i] = -1;
          } else if (detail::isGridCoord(nx, ny, nz)) {
            const int32_t newCell = s2Grid.findCell(nx, ny, nz);
            if (newCell >= 0 && newCell == oldCell) continue;
            if (!inOverflow[i]) {
              overflowItems.push_back((uint32_t)i);
              inOverflow[i] = 1;
            }
            s2Grid.itemCell[i] = -2;
          } else {
            if (oldCell != -3) {
              if (!inOverflow[i]) {
                overflowItems.push_back((uint32_t)i);
                inOverflow[i] = 1;
              }
              s2Grid.itemCell[i] = -2;
            }
          }
        }
        if (overflowItems.size() > detail::STAGE2_OVERFLOW_REBUILD) {
          rebuildS2Grid();
          for (uint32_t r : overflowItems) inOverflow[r] = 0;
          overflowItems.clear();
        }
        ++rep.atomSwaps;
      }
    }
  }
  xtOut.assign((size_t)m * D * 3, 0); gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    for (int k = 0; k < 3; ++k) xtOut[atoms[i].slot * 3 + k] = xt[i * 3 + k];
    gmOut[atoms[i].slot] = gm[i];
  }
  return rep;
}

}  // namespace b2

namespace b2 {
// a crop token's standard residue name (symmetryTruth's `standard`), from AF3's aatype and the token's kind
inline std::string standardName(int aatype, bool dna, bool ligand, bool modified) {
  static const char* NAMES[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
                                "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "-", "A", "G", "C", "U", "DA", "DG",
                                "DC", "DT", "N"};
  if (ligand || modified || aatype < 0 || aatype > 30 || aatype == 21) return "";
  if (aatype == 30) return dna ? "DN" : "N";
  return NAMES[aatype];
}
}  // namespace b2
