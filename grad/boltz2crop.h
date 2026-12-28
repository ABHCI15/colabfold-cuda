// Boltz-2's training crop (BoltzCropper, src/boltz/data/crop/boltz.py in jwohlwend/boltz - the cp branch's copy, which
// fixes the v2 branch's neighbourhood loop): a query token - from the sampled interface, the sampled chain, or a random
// interface or chain of the entry - then every resolved token in order of its distance from it, each bringing the
// residues within a neighbourhood of it along its chain (0-40 tokens a crop, drawn in steps of 2: 0 the residue alone,
// larger a contiguous run - "interpolate between contiguous and spatial crops"), until the next would pass max_tokens
// or max_atoms. Held to cp's own crop by test-boltz2crop + boltz2_crop_oracle.py, which replays its random draws.
//
// A token's fields, as Boltz-2's tokenizer has them: its chain (asym), its residue index (res_idx: every token of a
// residue - a ligand's atoms - shares it), its centre atom's position (CA, C1', a ligand's atom) and whether that atom is
// resolved, its atom count. The entry's interfaces are its chain pairs with resolved atoms within 5 A
// (scripts/process/mmcif.py compute_interfaces); every chain is valid (Boltz's structure.mask). The DNA double-helix
// option is off in Boltz-2's configs and not ported.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b2crop {

struct Token { int asym, res; std::array<double, 3> c; bool resolved; int atoms; };

namespace detail {
// Keep ordinary squared distances unchanged. At either end of the range, shift by a
// power of two before squaring, leaving room to sum three squared components.
inline int distanceExponent(double length) {
  if (length >= std::sqrt(std::numeric_limits<double>::min()) &&
      length <= std::sqrt(std::numeric_limits<double>::max()) / 2) return 0;
  int e = 0;
  if (length > 0 && std::isfinite(length)) std::frexp(length, &e);
  return e;
}
inline double squaredDistance(const std::array<double, 3>& p, const std::array<double, 3>& q, int e) {
  double d2 = 0;
  for (int k = 0; k < 3; ++k) {
    double d = p[k] - q[k];
    if (e) d = std::ldexp(d, -e);
    d2 += d * d;
  }
  return d2;
}

// Sentinel-free open-addressed int -> non-negative int map: packs ((uint32_t)key << 32) | (uint32_t)(val + 1),
// with 0ull representing empty so every 32-bit int (including INT_MIN, -1, 0, INT_MAX) is valid.
struct FlatIntMap {
  std::vector<uint64_t> slots;
  size_t mask = 0;

  static inline uint64_t mix32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    slots.assign(cap, 0ull);
    mask = cap - 1;
  }

  inline int find(int key) const noexcept {
    if (slots.empty()) return -1;
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) return -1;
      if ((uint32_t)(s >> 32) == uk) return (int)((uint32_t)s - 1u);
      pos = (pos + 1) & mask;
    }
  }

  inline int findOrInsert(int key, int newVal, bool& inserted) noexcept {
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) {
        slots[pos] = ((uint64_t)uk << 32) | (uint64_t)(uint32_t)(newVal + 1);
        inserted = true;
        return newVal;
      }
      if ((uint32_t)(s >> 32) == uk) {
        inserted = false;
        return (int)((uint32_t)s - 1u);
      }
      pos = (pos + 1) & mask;
    }
  }
};

static inline uint64_t mix64(uint64_t h) noexcept {
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebull;
  h ^= h >> 31;
  return h;
}

struct IfaceVoxel {
  int64_t key = 0;
  int64_t a = 0, b = 0, c = 0;
  int start = 0;
  int count = 0;
  int firstCid = 0;
  bool multiChain = false;
};

struct ResTok {
  int res;
  int tokIdx;
};

}  // namespace detail

// the chain pairs (low, high) with present atoms within `cutoff` of each other - a 5 A grid
inline std::vector<std::pair<int, int>> interfaces(const std::vector<std::array<double, 3>>& x, const std::vector<int>& chain,
                                                   double cutoff = 5.0) {
  if (!(cutoff > 0.0) || !std::isfinite(cutoff)) return {};
  const size_t n = std::min(x.size(), chain.size());
  if (n < 2) return {};

  const int e = detail::distanceExponent(cutoff);
  const double radius = e ? std::ldexp(cutoff, -e) : cutoff;
  const double r2 = radius * radius;
  auto finitePt = [&](const std::array<double, 3>& p) noexcept {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
           std::fabs(p[0] / cutoff) < 1e15 && std::fabs(p[1] / cutoff) < 1e15 && std::fabs(p[2] / cutoff) < 1e15;
  };
  auto cell = [&](double v) noexcept { return (int64_t)std::floor(v / cutoff); };
  auto key = [](int64_t a, int64_t b, int64_t c) noexcept {
    return (a & 0x1fffff) | ((b & 0x1fffff) << 21) | ((c & 0x1fffff) << 42);
  };

  // Map chains of finite points to compact IDs [0..C-1] and populate flat CSR voxel buckets in one pass.
  detail::FlatIntMap chainMap;
  chainMap.init(64);
  std::vector<int> rawChain;
  int lastChain = 0, lastCid = -1;

  size_t hcap = 32;
  while (hcap < n * 2u + 16u) hcap <<= 1;
  const size_t hmask = hcap - 1;
  std::vector<uint32_t> htab(hcap, 0u);
  std::vector<detail::IfaceVoxel> buckets;
  buckets.reserve(std::min<size_t>(n, 4096));

  std::vector<int> ptBucket(n, -1);
  std::vector<int> ptCid(n, -1);
  int totalFinite = 0;

  for (size_t i = 0; i < n; ++i) {
    if (!finitePt(x[i])) continue;
    ++totalFinite;
    const int ch = chain[i];
    int cid;
    if (lastCid >= 0 && ch == lastChain) {
      cid = lastCid;
    } else {
      if ((rawChain.size() + 1) * 2 >= chainMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((rawChain.size() + 1) * 2);
        for (size_t u = 0; u < rawChain.size(); ++u) {
          bool ins = false;
          grown.findOrInsert(rawChain[u], (int)u, ins);
        }
        chainMap = std::move(grown);
      }
      bool ins = false;
      cid = chainMap.findOrInsert(ch, (int)rawChain.size(), ins);
      if (ins) rawChain.push_back(ch);
      lastChain = ch;
      lastCid = cid;
    }
    ptCid[i] = cid;

    const int64_t ca = cell(x[i][0]), cb = cell(x[i][1]), cc = cell(x[i][2]);
    const int64_t k = key(ca, cb, cc);
    size_t pos = (size_t)detail::mix64((uint64_t)k) & hmask;
    int bid = -1;
    while (true) {
      const uint32_t slot = htab[pos];
      if (slot == 0u) {
        bid = (int)buckets.size();
        htab[pos] = (uint32_t)(bid + 1);
        buckets.push_back({k, ca, cb, cc, 0, 1, cid, false});
        break;
      }
      auto& bk = buckets[(size_t)(slot - 1u)];
      if (bk.key == k) {
        bid = (int)(slot - 1u);
        ++bk.count;
        if (bk.firstCid != cid) bk.multiChain = true;
        break;
      }
      pos = (pos + 1) & hmask;
    }
    ptBucket[i] = bid;
  }

  const size_t C = rawChain.size();
  if (C < 2) return {};

  int off = 0;
  for (auto& bk : buckets) {
    bk.start = off;
    off += bk.count;
    bk.count = 0;
  }
  std::vector<int> cellPts((size_t)totalFinite);
  for (size_t i = 0; i < n; ++i) {
    const int bid = ptBucket[i];
    if (bid >= 0) {
      auto& bk = buckets[(size_t)bid];
      cellPts[(size_t)(bk.start + bk.count++)] = (int)i;
    }
  }

  // Track discovered chain pairs in O(1) so once (c1, c2) is known in contact, all remaining (c1, c2) atoms/voxels skip.
  const bool densePairs = (C <= 2048);
  std::vector<uint8_t> pairMat(densePairs ? C * C : 0u, 0u);
  std::vector<uint64_t> pairHash;
  size_t pairHashMask = 0;
  if (!densePairs) {
    size_t pcap = 1024;
    while (pcap < C * 8u) pcap <<= 1;
    pairHash.assign(pcap, 0ull);
    pairHashMask = pcap - 1;
  }
  std::vector<std::pair<int, int>> out;
  out.reserve(std::min<size_t>(C * 4u, 256u));

  auto hasPair = [&](int c1, int c2) noexcept -> bool {
    if (densePairs) return pairMat[(size_t)c1 * C + (size_t)c2] != 0;
    const uint32_t lo = (uint32_t)std::min(c1, c2), hi = (uint32_t)std::max(c1, c2);
    const uint64_t pk = ((uint64_t)(lo + 1u) << 32) | (uint64_t)(hi + 1u);
    size_t pos = (size_t)detail::mix64(pk) & pairHashMask;
    while (true) {
      const uint64_t s = pairHash[pos];
      if (s == 0ull) return false;
      if (s == pk) return true;
      pos = (pos + 1) & pairHashMask;
    }
  };
  auto insertPairKey = [&](uint64_t pk) {
    size_t pos = (size_t)detail::mix64(pk) & pairHashMask;
    while (pairHash[pos] != 0ull && pairHash[pos] != pk) pos = (pos + 1) & pairHashMask;
    pairHash[pos] = pk;
  };
  auto recordPair = [&](int c1, int c2) {
    if (densePairs) {
      pairMat[(size_t)c1 * C + (size_t)c2] = 1;
      pairMat[(size_t)c2 * C + (size_t)c1] = 1;
    } else {
      const uint32_t lo = (uint32_t)std::min(c1, c2), hi = (uint32_t)std::max(c1, c2);
      const uint64_t pk = ((uint64_t)(lo + 1u) << 32) | (uint64_t)(hi + 1u);
      // Each distinct pair contributes one output. The count can grow quadratically
      // in C, so leave empty slots for the next lookup even on well-connected inputs.
      if (out.size() >= pairHash.size() / 2) {
        if (pairHash.size() > pairHash.max_size() / 2) throw std::length_error("Too many chain pairs");
        std::vector<uint64_t> old(pairHash.size() * 2, 0ull);
        pairHash.swap(old);
        pairHashMask = pairHash.size() - 1;
        for (uint64_t k : old) if (k) insertPairKey(k);
      }
      insertPairKey(pk);
    }
    const int ch1 = rawChain[(size_t)c1], ch2 = rawChain[(size_t)c2];
    out.push_back({std::min(ch1, ch2), std::max(ch1, ch2)});
  };

  // 13 positive half-space neighbor offsets cover every unordered adjacent voxel pair once (squaredDistance is symmetric).
  static constexpr int64_t HALF_OFFS[13][3] = {
      {0, 0, 1},  {0, 1, -1}, {0, 1, 0},  {0, 1, 1},
      {1, -1, -1},{1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0},
      {1, 0, 1},  {1, 1, -1}, {1, 1, 0},  {1, 1, 1},
  };

  const size_t nBuckets = buckets.size();
  for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {
    const auto& bk = buckets[bIdx];
    const int s1 = bk.start, e1 = bk.start + bk.count;

    // Intra-voxel pairs only when >= 2 chains share this cell.
    if (bk.multiChain) {
      for (int p = s1; p < e1; ++p) {
        const int i = cellPts[(size_t)p];
        const int ci = ptCid[(size_t)i];
        for (int q = p + 1; q < e1; ++q) {
          const int j = cellPts[(size_t)q];
          const int cj = ptCid[(size_t)j];
          if (ci == cj || hasPair(ci, cj)) continue;
          if (detail::squaredDistance(x[(size_t)i], x[(size_t)j], e) <= r2) recordPair(ci, cj);
        }
      }
    }

    for (int d = 0; d < 13; ++d) {
      const int64_t nk = key(bk.a + HALF_OFFS[d][0], bk.b + HALF_OFFS[d][1], bk.c + HALF_OFFS[d][2]);
      if (nk == bk.key) continue;
      size_t pos = (size_t)detail::mix64((uint64_t)nk) & hmask;
      int nbIdx = -1;
      while (true) {
        const uint32_t slot = htab[pos];
        if (slot == 0u) break;
        if (buckets[(size_t)(slot - 1u)].key == nk) {
          nbIdx = (int)(slot - 1u);
          break;
        }
        pos = (pos + 1) & hmask;
      }
      if (nbIdx < 0) continue;
      const auto& nb = buckets[(size_t)nbIdx];
      const int s2 = nb.start, e2 = nb.start + nb.count;

      if (!bk.multiChain && !nb.multiChain) {
        const int c1 = bk.firstCid, c2 = nb.firstCid;
        if (c1 == c2 || hasPair(c1, c2)) continue;
        bool hit = false;
        for (int p = s1; p < e1 && !hit; ++p) {
          const int i = cellPts[(size_t)p];
          for (int q = s2; q < e2; ++q) {
            const int j = cellPts[(size_t)q];
            if (detail::squaredDistance(x[(size_t)i], x[(size_t)j], e) <= r2) {
              recordPair(c1, c2);
              hit = true;
              break;
            }
          }
        }
      } else {
        for (int p = s1; p < e1; ++p) {
          const int i = cellPts[(size_t)p];
          const int ci = ptCid[(size_t)i];
          if (!nb.multiChain && (ci == nb.firstCid || hasPair(ci, nb.firstCid))) continue;
          for (int q = s2; q < e2; ++q) {
            const int j = cellPts[(size_t)q];
            const int cj = ptCid[(size_t)j];
            if (ci == cj || hasPair(ci, cj)) continue;
            if (detail::squaredDistance(x[(size_t)i], x[(size_t)j], e) <= r2) recordPair(ci, cj);
          }
        }
      }
    }
  }

  std::sort(out.begin(), out.end());
  return out;
}

// an entry's tokens and interfaces from the trainer's layout: [n] chains and residue indices, each token's centre slot
// (b2::Layout's, -1 for none) and its existing slots, the truth and its resolved mask by slot
struct Entry { std::vector<Token> tok; std::vector<int> chains; std::vector<std::pair<int, int>> ifaces; };
inline Entry entry(int n, int dense, const int* asym, const int* res, const std::vector<int>& center, const std::vector<char>& exists,
                   const std::vector<double>& xt, const std::vector<double>& gm) {
  Entry E;
  if (n <= 0) return E;
  E.tok.resize((size_t)n);
  std::vector<std::array<double, 3>> x;
  std::vector<int> ch;
  x.reserve((size_t)n * (size_t)std::max(1, std::min(dense, 8)));
  ch.reserve(x.capacity());

  detail::FlatIntMap seenChains;
  seenChains.init(64);
  int lastAsym = 0;
  bool haveLast = false;

  for (int t = 0; t < n; ++t) {
    const int a = asym[t];
    Token k{a, res[t], {0, 0, 0}, false, 0};
    const int c = center[t];
    if (c >= 0) {
      const size_t c3 = (size_t)c * 3;
      k.c = {xt[c3], xt[c3 + 1], xt[c3 + 2]};
      k.resolved = gm[c] > 0;
    }
    const size_t base = (size_t)t * (size_t)dense;
    for (int s = 0; s < dense; ++s) {
      const size_t i = base + (size_t)s;
      if (!exists[i]) continue;
      ++k.atoms;
      if (gm[i] > 0) {
        const size_t i3 = i * 3;
        x.push_back({xt[i3], xt[i3 + 1], xt[i3 + 2]});
        ch.push_back(a);
      }
    }
    E.tok[(size_t)t] = k;

    if (!haveLast || a != lastAsym) {
      if ((E.chains.size() + 1) * 2 >= seenChains.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((E.chains.size() + 1) * 2);
        for (size_t u = 0; u < E.chains.size(); ++u) {
          bool ins = false;
          grown.findOrInsert(E.chains[u], (int)u, ins);
        }
        seenChains = std::move(grown);
      }
      bool ins = false;
      seenChains.findOrInsert(a, (int)E.chains.size(), ins);
      if (ins) E.chains.push_back(a);
      lastAsym = a;
      haveLast = true;
    }
  }
  E.ifaces = interfaces(x, ch);
  return E;
}

inline double dist(const std::array<double, 3>& p, const std::array<double, 3>& q) {
  const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
  const double ax = std::fabs(dx), ay = std::fabs(dy), az = std::fabs(dz);
  const double largest = std::max(ax, std::max(ay, az));
  // 0x1p-511 == sqrt(DBL_MIN) and 0x1p510 < sqrt(DBL_MAX)/2: distanceExponent(largest) is identically 0 here.
  if (largest == 0.0 || (largest >= 0x1p-511 && largest <= 0x1p510)) {
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  const int e = detail::distanceExponent(largest);
  const double d = std::sqrt(detail::squaredDistance(p, q, e));
  return e ? std::ldexp(d, e) : d;
}

// the crop: the kept tokens' indices, ascending. `draw(n)` is a uniform draw in [0, n) - numpy's randint(n), and
// choice(list) as list[randint(len)]; `chain` / `iface` the sampler's chain or interface (-1 / {-1, -1}: none).
// Throws where Boltz raises.
inline std::vector<int> crop(const Entry& E,
                             int maxTokens, int maxAtoms, const std::function<int(int)>& draw, int chain = -1,
                             std::pair<int, int> iface = {-1, -1}, int minNeighbourhood = 0, int maxNeighbourhood = 40) {
  const auto& tok = E.tok;
  const auto& chains = E.chains;
  const auto& ifaces = E.ifaces;
  if (minNeighbourhood > maxNeighbourhood) throw std::invalid_argument("Empty neighbourhood size range");
  const int nSizes = (int)(((int64_t)maxNeighbourhood - (int64_t)minNeighbourhood) / 2 + 1);
  const int neighbourhood = minNeighbourhood + 2 * draw(nSizes);

  const int n = (int)tok.size();
  std::vector<int> valid;
  valid.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if (tok[(size_t)t].resolved) valid.push_back(t);
  }
  if (valid.empty()) throw std::runtime_error("No valid tokens in structure");

  auto pickFrom = [&](const std::vector<int>& from) { return from[(size_t)draw((int)from.size())]; };
  auto ofChain = [&](int c) {
    std::vector<int> o;
    for (int t : valid) {
      if (tok[(size_t)t].asym == c) o.push_back(t);
    }
    return o;
  };
  auto pickChain = [&](int c) {
    auto o = ofChain(c);
    return pickFrom(o.empty() ? valid : o);
  };
  auto pickInterface = [&](std::pair<int, int> f) {
    auto a = ofChain(f.first), b = ofChain(f.second);
    if (!a.empty() && b.empty()) return pickFrom(a);
    if (a.empty() && !b.empty()) return pickFrom(b);
    if (a.empty() && b.empty()) return pickFrom(valid);

    // Single-pass 15 A / 20 A hit classification (with 20.0625 A CSR voxel grid when |a|*|b| is large).
    const size_t na = a.size(), nb = b.size();
    std::vector<uint8_t> hit15A(na, 0), hit15B(nb, 0), hit20A(na, 0), hit20B(nb, 0);
    bool any15 = false, any20 = false;

    bool gridSafe = (na * nb > 2048);
    if (gridSafe) {
      for (int s : a) {
        const auto& p = tok[(size_t)s].c;
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            !(std::fabs(p[0]) < 1e13 && std::fabs(p[1]) < 1e13 && std::fabs(p[2]) < 1e13)) {
          gridSafe = false;
          break;
        }
      }
      for (size_t jb = 0; jb < nb && gridSafe; ++jb) {
        const auto& p = tok[(size_t)b[jb]].c;
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            !(std::fabs(p[0]) < 1e13 && std::fabs(p[1]) < 1e13 && std::fabs(p[2]) < 1e13)) {
          gridSafe = false;
          break;
        }
      }
    }

    if (gridSafe) {
      // Exact 20.0625 A (321/16 > 20.0 A) voxel grid over b so every pair < 20 A sits in adjacent 3x3x3 cells.
      constexpr double INV_CELL = 16.0 / 321.0;
      struct BVox { int64_t cx, cy, cz; int start, count; };
      size_t hcap = 32;
      while (hcap < nb * 2u + 16u) hcap <<= 1;
      const size_t hmask = hcap - 1;
      std::vector<uint32_t> htab(hcap, 0u);
      std::vector<BVox> buckets;
      buckets.reserve(nb);
      std::vector<int> bBid(nb, -1);

      auto hCell = [](int64_t x, int64_t y, int64_t z) noexcept {
        return detail::mix64((uint64_t)x * 0x9e3779b97f4a7c15ull ^
                             (uint64_t)y * 0xbf58476d1ce4e5b9ull ^
                             (uint64_t)z * 0x94d049bb133111ebull);
      };

      for (size_t jb = 0; jb < nb; ++jb) {
        const auto& p = tok[(size_t)b[jb]].c;
        const int64_t cx = (int64_t)std::floor(p[0] * INV_CELL);
        const int64_t cy = (int64_t)std::floor(p[1] * INV_CELL);
        const int64_t cz = (int64_t)std::floor(p[2] * INV_CELL);
        size_t pos = (size_t)hCell(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int bid = (int)buckets.size();
            htab[pos] = (uint32_t)(bid + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            bBid[jb] = bid;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
            ++bk.count;
            bBid[jb] = (int)(slot - 1u);
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
      int off = 0;
      for (auto& bk : buckets) { bk.start = off; off += bk.count; bk.count = 0; }
      std::vector<size_t> cellB(nb);
      for (size_t jb = 0; jb < nb; ++jb) {
        auto& bk = buckets[(size_t)bBid[jb]];
        cellB[(size_t)(bk.start + bk.count++)] = jb;
      }

      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        const int64_t cx = (int64_t)std::floor(pa[0] * INV_CELL);
        const int64_t cy = (int64_t)std::floor(pa[1] * INV_CELL);
        const int64_t cz = (int64_t)std::floor(pa[2] * INV_CELL);
        for (int64_t dx = -1; dx <= 1; ++dx) {
          for (int64_t dy = -1; dy <= 1; ++dy) {
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
              size_t pos = (size_t)hCell(qx, qy, qz) & hmask;
              while (true) {
                const uint32_t slot = htab[pos];
                if (slot == 0u) break;
                const auto& bk = buckets[(size_t)(slot - 1u)];
                if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                  const int end = bk.start + bk.count;
                  for (int p = bk.start; p < end; ++p) {
                    const size_t jb = cellB[(size_t)p];
                    if (hit15A[ia] && hit15B[jb]) continue;
                    const double d = dist(pa, tok[(size_t)b[jb]].c);
                    if (d < 15.0) {
                      hit15A[ia] = 1; hit15B[jb] = 1; any15 = true;
                    } else if (!any15 && d < 20.0) {
                      hit20A[ia] = 1; hit20B[jb] = 1; any20 = true;
                    }
                  }
                  break;
                }
                pos = (pos + 1) & hmask;
              }
            }
          }
        }
      }
    } else {
      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        for (size_t jb = 0; jb < nb; ++jb) {
          if (hit15A[ia] && hit15B[jb]) continue;
          const double d = dist(pa, tok[(size_t)b[jb]].c);
          if (d < 15.0) {
            hit15A[ia] = 1; hit15B[jb] = 1; any15 = true;
          } else if (!any15 && d < 20.0) {
            hit20A[ia] = 1; hit20B[jb] = 1; any20 = true;
          }
        }
      }
    }

    std::vector<int> cand;
    if (any15) {
      cand.reserve(na + nb);
      for (size_t ia = 0; ia < na; ++ia) if (hit15A[ia]) cand.push_back(a[ia]);
      for (size_t jb = 0; jb < nb; ++jb) if (hit15B[jb]) cand.push_back(b[jb]);
    } else if (any20) {
      cand.reserve(na + nb);
      for (size_t ia = 0; ia < na; ++ia) if (hit20A[ia]) cand.push_back(a[ia]);
      for (size_t jb = 0; jb < nb; ++jb) if (hit20B[jb]) cand.push_back(b[jb]);
    }
    if (cand.empty()) {
      double nearest = dist(tok[(size_t)a.front()].c, tok[(size_t)b.front()].c);
      for (int s : a) for (int t : b) nearest = std::min(nearest, dist(tok[(size_t)s].c, tok[(size_t)t].c));
      throw std::runtime_error("No centre pair < 20 A for interface " + std::to_string(f.first) + "-" + std::to_string(f.second)
                               + " (resolved centres " + std::to_string(a.size()) + "/" + std::to_string(b.size())
                               + ", nearest " + std::to_string(nearest) + " A)");
    }
    return pickFrom(cand);
  };

  int query;
  if (chain >= 0) query = pickChain(chain);
  else if (iface.first >= 0) query = pickInterface(iface);
  else if (!ifaces.empty()) query = pickInterface(ifaces[(size_t)draw((int)ifaces.size())]);
  else if (!chains.empty()) query = pickChain(chains[(size_t)draw((int)chains.size())]);
  else query = pickFrom(valid);

  // Resolved tokens ordered by distance from query (explicit index tie-break matches stable_sort without temp buffer).
  std::vector<std::pair<double, int>> order;
  order.reserve(valid.size());
  const auto& qc = tok[(size_t)query].c;
  for (int t : valid) {
    const double d = dist(tok[(size_t)t].c, qc);
    if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
    order.push_back({d, t});
  }
  auto orderCmp = [](const std::pair<double, int>& p, const std::pair<double, int>& q) {
    return (p.first < q.first) || (p.first == q.first && p.second < q.second);
  };
  // Proof: when neighbourhood >= 0, every non-breaking iteration m places order[m].second in isCropped,
  // and all order[m].second are distinct, so at most maxTokens non-breaking iterations can ever run
  // before iteration <= maxTokens breaks. Thus sorting only the top (maxTokens + 1) entries is 100% exact.
  const size_t kOrder = (neighbourhood >= 0)
                            ? std::min(order.size(), (size_t)std::max(0, maxTokens) + 1u)
                            : order.size();
  if (kOrder < order.size()) {
    std::nth_element(order.begin(), order.begin() + (ptrdiff_t)kOrder, order.end(), orderCmp);
    std::sort(order.begin(), order.begin() + (ptrdiff_t)kOrder, orderCmp);
    order.resize(kOrder);
  } else {
    std::sort(order.begin(), order.end(), orderCmp);
  }

  // Group every token of each chain into flat CSR slices sorted by res ascending for O(log L + neighbourhood) expansion.
  detail::FlatIntMap asymToCid;
  asymToCid.init((size_t)std::max<size_t>(16, chains.size()));
  std::vector<int> chainCount;
  std::vector<int> tokCid((size_t)n);
  int lastAsym = 0, lastCid = -1;
  for (int t = 0; t < n; ++t) {
    const int a = tok[(size_t)t].asym;
    int cid;
    if (lastCid >= 0 && a == lastAsym) {
      cid = lastCid;
    } else {
      if ((chainCount.size() + 1) * 2 >= asymToCid.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((chainCount.size() + 1) * 2);
        for (uint64_t s : asymToCid.slots) {
          if (s != 0ull) {
            bool ins = false;
            grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
          }
        }
        asymToCid = std::move(grown);
      }
      bool ins = false;
      cid = asymToCid.findOrInsert(a, (int)chainCount.size(), ins);
      if (ins) chainCount.push_back(0);
      lastAsym = a;
      lastCid = cid;
    }
    ++chainCount[(size_t)cid];
    tokCid[(size_t)t] = cid;
  }

  const size_t nC = chainCount.size();
  std::vector<int> chainStart(nC, 0), chainWrite(nC, 0);
  int totalTok = 0;
  for (size_t c = 0; c < nC; ++c) {
    chainStart[c] = totalTok;
    chainWrite[c] = totalTok;
    totalTok += chainCount[c];
  }
  std::vector<detail::ResTok> chainSlices((size_t)n);
  for (int t = 0; t < n; ++t) {
    const int cid = tokCid[(size_t)t];
    chainSlices[(size_t)chainWrite[(size_t)cid]++] = {tok[(size_t)t].res, t};
  }
  for (size_t c = 0; c < nC; ++c) {
    auto beg = chainSlices.begin() + chainStart[c];
    auto end = beg + chainCount[c];
    if (!std::is_sorted(beg, end, [](const detail::ResTok& x, const detail::ResTok& y) { return x.res < y.res; })) {
      std::sort(beg, end, [](const detail::ResTok& x, const detail::ResTok& y) {
        return (x.res < y.res) || (x.res == y.res && x.tokIdx < y.tokIdx);
      });
    }
  }

  std::vector<uint8_t> isCropped((size_t)n, 0u);
  int croppedCount = 0;
  long atoms = 0;

  for (const auto& [d, t] : order) {
    (void)d;
    const int cid = tokCid[(size_t)t];
    const int cStart = chainStart[(size_t)cid];
    const int cLen = chainCount[(size_t)cid];
    int pLo = cStart, pHi = cStart + cLen;

    if (cLen > neighbourhood) {
      if (neighbourhood < 0) {
        pLo = pHi = cStart;
      } else {
        const int64_t r = tok[(size_t)t].res;
        const int64_t minR = r - (int64_t)neighbourhood;
        const int64_t maxR = r + (int64_t)neighbourhood;
        const auto cBeg = chainSlices.begin() + cStart;
        const auto cEnd = cBeg + cLen;

        const int wLo = (int)(std::lower_bound(cBeg, cEnd, minR,
                                               [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                              chainSlices.begin());
        const int wHi = (int)(std::upper_bound(chainSlices.begin() + wLo, cEnd, maxR,
                                               [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                              chainSlices.begin());
        const int target = std::min(neighbourhood, wHi - wLo);

        pLo = (int)(std::lower_bound(chainSlices.begin() + wLo, chainSlices.begin() + wHi, r,
                                     [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                    chainSlices.begin());
        pHi = (int)(std::upper_bound(chainSlices.begin() + pLo, chainSlices.begin() + wHi, r,
                                     [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                    chainSlices.begin());

        while (pHi - pLo < target) {
          const int64_t dL = (pLo > wLo) ? (r - (int64_t)chainSlices[(size_t)(pLo - 1)].res) : INT64_MAX;
          const int64_t dR = (pHi < wHi) ? ((int64_t)chainSlices[(size_t)pHi].res - r) : INT64_MAX;
          const int64_t nextK = std::min(dL, dR);
          const int64_t loR = r - nextK, hiR = r + nextK;
          while (pLo > wLo && (int64_t)chainSlices[(size_t)(pLo - 1)].res >= loR) --pLo;
          while (pHi < wHi && (int64_t)chainSlices[(size_t)pHi].res <= hiR) ++pHi;
        }
      }
    }

    int addCount = 0;
    long more = 0;
    for (int p = pLo; p < pHi; ++p) {
      const int u = chainSlices[(size_t)p].tokIdx;
      if (!isCropped[(size_t)u]) {
        ++addCount;
        more += tok[(size_t)u].atoms;
      }
    }
    if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
    for (int p = pLo; p < pHi; ++p) {
      isCropped[(size_t)chainSlices[(size_t)p].tokIdx] = 1u;
    }
    croppedCount += addCount;
    atoms += more;
  }

  std::vector<int> result;
  result.reserve((size_t)std::max(0, croppedCount));
  for (int t = 0; t < n; ++t) {
    if (isCropped[(size_t)t]) result.push_back(t);
  }
  return result;
}

}  // namespace b2crop
