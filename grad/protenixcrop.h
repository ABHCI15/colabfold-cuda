// Protenix's training crop (protenix/utils/cropping.py, bytedance/Protenix: CropData.get_crop_indices) with the options
// its training dataset passes (dataset.py's crop: contiguous_crop_complete_lig, spatial_crop_complete_lig, drop_last,
// remove_metal all on): one of ContiguousCropping, SpatialCropping, SpatialInterfaceCropping by method_weights
// (0.2 / 0.4 / 0.4) -
//   contiguous   AF-Multimer's Algorithm 1: the chains in a random order, each a random-length run at a random start,
//                its ends moved off the middle of a ligand or non-standard residue (one reference space), the last
//                fragment dropped rather than cut, a metal ion (a one-token chain of one atom) left out
//   spatial      a random resolved token of the reference chains (the sampled chain or interface), then the crop's
//                nearest tokens to it by centre-atom distance - float32, with 1e-3 x the token index added to break
//                ties - the unresolved at infinity, and a molecule the crop would cut dropped whole
//   interface    the same, the reference token one of the reference chains' within 15 A of another chain
// Held to Protenix's own by test-protenixcrop + protenix_crop_oracle.py, which replays its random draws.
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

namespace pxcrop {

// a token: its chain (Protenix's asym_id_int, numbered from 0 in order), its centre atom's position (float32, as the
// AtomArray holds it) and whether that atom is resolved, its reference space (ref_space_uid: a residue or molecule),
// its atom count
struct Token { int chain; std::array<float, 3> c; bool resolved; int uid, atoms; };

// the random draws, as Protenix makes them: random.choices(k=1, weights) (an index), torch.randint(lo, hi) ([lo, hi)),
// torch.randperm(n)
struct Draws {
  std::function<int(const std::vector<double>&)> choice;
  std::function<int(int, int)> randint;
  std::function<std::vector<int>(int)> randperm;
};

struct Crop { std::vector<int> keep; std::string method; int reference = -1; };

namespace detail {

// Sentinel-free open-addressed int -> non-negative int map: packs ((uint32_t)key << 32) | (uint32_t)(val + 1),
// with 0ull representing an empty slot so every 32-bit int (including INT_MIN, -1, 0, INT_MAX) is valid.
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

  inline void insertSet(int key) noexcept {
    bool ins = false;
    (void)findOrInsert(key, 0, ins);
  }
};

struct UidSpan {
  int first = -1;
  int last = -1;
  int count = 0;
  int atoms = 0;
};

struct CellBucket {
  int64_t cx = 0, cy = 0, cz = 0;
  int start = 0;
  int count = 0;
  int firstChain = 0;
  bool multiChain = false;
};

static inline uint64_t hashVoxel(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ull;
  h ^= (uint64_t)z * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

}  // namespace detail

// the tokens from the trainer's layout: [n] chains (any labels: numbered from 0 here in order of appearance), each
// token's centre slot (CA, C1', an atomised token's atom; -1 none), its existing slots, the reference spaces and the
// truth by slot
inline std::vector<Token> tokens(int n, int dense, const int* asym, const std::vector<int>& centre, const std::vector<char>& exists,
                                 const int* uid, const std::vector<double>& xt, const std::vector<double>& gm) {
  if (n <= 0) return {};
  std::vector<Token> out((size_t)n);
  detail::FlatIntMap chainOf;
  chainOf.init(64);
  int nextChain = 0;
  int lastAsym = 0, lastChain = -1;

  for (int t = 0; t < n; ++t) {
    const int a = asym[t];
    int ch;
    if (lastChain >= 0 && a == lastAsym) {
      ch = lastChain;
    } else {
      if ((size_t)(nextChain + 1) * 2 >= chainOf.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((size_t)(nextChain + 1) * 2);
        for (uint64_t s : chainOf.slots) {
          if (s != 0ull) {
            bool ins = false;
            grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
          }
        }
        chainOf = std::move(grown);
      }
      bool ins = false;
      ch = chainOf.findOrInsert(a, nextChain, ins);
      if (ins) ++nextChain;
      lastAsym = a;
      lastChain = ch;
    }

    Token k{ch, {0.f, 0.f, 0.f}, false, -1, 0};
    const int c = centre[t];
    if (c >= 0) {
      const size_t c3 = (size_t)c * 3;
      k.c[0] = (float)xt[c3 + 0];
      k.c[1] = (float)xt[c3 + 1];
      k.c[2] = (float)xt[c3 + 2];
      k.resolved = gm[c] > 0;
      k.uid = uid[c];
    }
    const size_t base = (size_t)t * (size_t)dense;
    for (int s = 0; s < dense; ++s) {
      if (exists[base + (size_t)s]) {
        ++k.atoms;
        if (k.uid < 0) k.uid = uid[base + (size_t)s];
      }
    }
    out[(size_t)t] = k;
  }
  return out;
}

inline Crop crop(const std::vector<Token>& tok, int cropSize, const std::vector<int>& refChains, Draws& D,
                 const std::vector<double>& weights = {0.2, 0.4, 0.4}) {
  const int n = (int)tok.size();
  static const char* names[3] = {"ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping"};
  Crop out;
  const int method = D.choice(weights);
  if (method < 0 || method >= 3) throw std::runtime_error("Invalid crop method index");
  out.method = names[method];

  if (method == 0) {
    if (tok.empty()) throw std::runtime_error("No tokens to crop");
    for (int t = 0; t < n; ++t) {
      if (tok[t].chain < 0) throw std::runtime_error("Negative chain index");
    }

    // Group unique chains, token lengths, and first-appearance offsets in O(n + C log C) without std::map or O(C*n) std::find.
    detail::FlatIntMap chainMap;
    chainMap.init((size_t)std::min(n, 256));
    std::vector<int> rawChain, rawLen, rawFirst, tokCid((size_t)n);
    int lastCh = -1, lastCid = -1;
    int maxUid = -1;
    for (int t = 0; t < n; ++t) {
      const int c = tok[t].chain;
      int cid;
      if (c == lastCh && lastCid >= 0) {
        cid = lastCid;
      } else {
        if ((rawChain.size() + 1) * 2 >= chainMap.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((rawChain.size() + 1) * 2);
          for (size_t i = 0; i < rawChain.size(); ++i) {
            bool ins = false;
            grown.findOrInsert(rawChain[i], (int)i, ins);
          }
          chainMap = std::move(grown);
        }
        bool ins = false;
        cid = chainMap.findOrInsert(c, (int)rawChain.size(), ins);
        if (ins) {
          rawChain.push_back(c);
          rawLen.push_back(0);
          rawFirst.push_back(t);
        }
        lastCh = c;
        lastCid = cid;
      }
      ++rawLen[(size_t)cid];
      tokCid[(size_t)t] = cid;
      if (tok[t].uid > maxUid) maxUid = tok[t].uid;
    }

    const int nChains = (int)rawChain.size();
    std::vector<int> perm((size_t)nChains);
    for (int i = 0; i < nChains; ++i) perm[(size_t)i] = i;
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return rawChain[(size_t)a] < rawChain[(size_t)b]; });
    std::vector<int> chainLen((size_t)nChains), offset((size_t)nChains);
    for (int i = 0; i < nChains; ++i) {
      const int cid = perm[(size_t)i];
      chainLen[(size_t)i] = rawLen[(size_t)cid];
      offset[(size_t)i] = rawFirst[(size_t)cid];
    }

    // identify_mol_type: each reference space's first/last token, token count, and atom sum in O(n).
    std::vector<int> first((size_t)n), last((size_t)n);
    std::vector<char> metal((size_t)n, 0);
    if (maxUid >= 0 && (size_t)maxUid <= (size_t)n * 4u + 64u) {
      std::vector<detail::UidSpan> spans((size_t)maxUid + 1u);
      for (int t = 0; t < n; ++t) {
        const int u = tok[t].uid;
        if (u >= 0) {
          auto& sp = spans[(size_t)u];
          if (sp.first < 0) sp.first = t;
          sp.last = t;
          ++sp.count;
          sp.atoms += tok[t].atoms;
        }
      }
      for (int t = 0; t < n; ++t) {
        const int u = tok[t].uid;
        if (u >= 0) {
          const auto& sp = spans[(size_t)u];
          first[(size_t)t] = sp.first;
          last[(size_t)t] = sp.last;
          if (sp.count == 1 && rawLen[(size_t)tokCid[(size_t)t]] == 1) metal[(size_t)t] = (char)(sp.atoms == 1);
        } else {
          first[(size_t)t] = t;
          last[(size_t)t] = t;
        }
      }
    } else if (maxUid >= 0) {
      detail::FlatIntMap uidMap;
      uidMap.init((size_t)n);
      std::vector<detail::UidSpan> spans;
      spans.reserve((size_t)n);
      std::vector<int> tokUidIdx((size_t)n, -1);
      for (int t = 0; t < n; ++t) {
        const int u = tok[t].uid;
        if (u >= 0) {
          bool ins = false;
          const int idx = uidMap.findOrInsert(u, (int)spans.size(), ins);
          if (ins) spans.push_back({t, t, 1, tok[t].atoms});
          else {
            auto& sp = spans[(size_t)idx];
            sp.last = t;
            ++sp.count;
            sp.atoms += tok[t].atoms;
          }
          tokUidIdx[(size_t)t] = idx;
        }
      }
      for (int t = 0; t < n; ++t) {
        const int idx = tokUidIdx[(size_t)t];
        if (idx >= 0) {
          const auto& sp = spans[(size_t)idx];
          first[(size_t)t] = sp.first;
          last[(size_t)t] = sp.last;
          if (sp.count == 1 && rawLen[(size_t)tokCid[(size_t)t]] == 1) metal[(size_t)t] = (char)(sp.atoms == 1);
        } else {
          first[(size_t)t] = t;
          last[(size_t)t] = t;
        }
      }
    } else {
      for (int t = 0; t < n; ++t) {
        first[(size_t)t] = t;
        last[(size_t)t] = t;
      }
    }

    auto qualify = [&](int size, int minSize, int added) { return size >= minSize && size + added <= cropSize; };
    // _determine_start_end_point: a run's ends off the middle of a reference space (drop_last on)
    auto ends = [&](int s, int e, int minSize, int added) -> std::pair<int, int> {
      if (s == e) return {s, e};
      int ls = s, rs = s; bool sm = false;
      if (first[s] != s) { sm = true; ls = first[s]; rs = last[s] + 1; }
      int le = e, re = e; bool em = false;
      if (e > 0 && last[e - 1] != e - 1) { em = true; le = first[e - 1]; re = last[e - 1] + 1; }
      if (!sm && !em) return {s, e};
      if (sm && em) { sm = false; s = ls; }
      if (!sm && em) {
        const bool lok = qualify(le - s, minSize, added), rok = qualify(re - s, minSize, added);
        if (lok && rok) return {s, D.randint(0, 2) == 0 ? le : re};
        if (lok) return {s, le};
        if (rok) return {s, re};
        int ep = le;
        while (ep - s + added > cropSize) { if (ep > s) ep = first[ep - 1]; else break; }
        return {s, ep};
      }
      const bool lok = qualify(e - ls, minSize, added), rok = qualify(e - rs, minSize, added);
      if (lok && rok) return {D.randint(0, 2) == 0 ? ls : rs, e};
      if (lok) return {ls, e};
      if (rok) return {rs, e};
      return {rs, e};
    };

    const std::vector<int> order = D.randperm(nChains);
    int added = 0, remaining = n;
    for (int t = 0; t < n; ++t) remaining -= metal[(size_t)t];
    std::vector<int> keep;
    keep.reserve((size_t)std::max(0, std::min(cropSize, n)));
    for (int i : order) {
      if (added >= cropSize) break;
      if (metal[(size_t)offset[(size_t)i]]) continue;
      const int L = chainLen[(size_t)i];
      remaining -= L;
      const int lo = std::min(L, std::max(0, cropSize - (added + remaining))), hi = std::min(cropSize - added, L);
      const int size0 = D.randint(lo, hi + 1);
      const int start0 = D.randint(0, L - size0 + 1);
      auto [s, e] = ends(offset[(size_t)i] + start0, offset[(size_t)i] + start0 + size0, lo, added);
      if (e < s) throw std::runtime_error("invalid crop indices");
      for (int t = s; t < e; ++t) keep.push_back(t);
      added += e - s;
    }
    std::sort(keep.begin(), keep.end());
    if ((int)keep.size() > cropSize) throw std::runtime_error("contiguous crop past its size");
    out.keep = std::move(keep);
    return out;
  }

  // spatial / interface: build O(1) refChains membership test while validating all resolved centres for finiteness.
  detail::FlatIntMap refSet;
  const size_t nRefCh = refChains.size();
  const int rc0 = nRefCh >= 1 ? refChains[0] : 0;
  const int rc1 = nRefCh >= 2 ? refChains[1] : 0;
  if (nRefCh > 2) {
    refSet.init(nRefCh);
    for (int c : refChains) refSet.insertSet(c);
  }
  auto inRefChains = [&](int c) noexcept -> bool {
    if (nRefCh == 0) return false;
    if (nRefCh == 1) return c == rc0;
    if (nRefCh == 2) return c == rc0 || c == rc1;
    return refSet.find(c) >= 0;
  };

  std::vector<int> ref;
  ref.reserve((size_t)n);
  bool coordsGridSafe = true;
  bool anyResolved = false, multiResolvedChains = false;
  int firstResolvedChain = 0;
  int maxUid = -1;
  for (int t = 0; t < n; ++t) {
    if (tok[t].uid > maxUid) maxUid = tok[t].uid;
    if (tok[t].resolved) {
      for (int q = 0; q < 3; ++q) {
        const float x = tok[t].c[(size_t)q];
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite resolved crop centre");
        if (!(std::fabs((double)x) < 1e13)) coordsGridSafe = false;
      }
      if (!anyResolved) {
        anyResolved = true;
        firstResolvedChain = tok[t].chain;
      } else if (tok[t].chain != firstResolvedChain) {
        multiResolvedChains = true;
      }
    }
    if (inRefChains(tok[t].chain)) ref.push_back(t);
  }

  auto distanceSq = [&](int a, int b) noexcept -> double {
    const double dx = (double)tok[a].c[0] - (double)tok[b].c[0];
    const double dy = (double)tok[a].c[1] - (double)tok[b].c[1];
    const double dz = (double)tok[a].c[2] - (double)tok[b].c[2];
    return dx * dx + dy * dy + dz * dz;
  };
  auto distance = [&](int a, int b) noexcept -> float {
    return (float)std::sqrt(distanceSq(a, b));
  };

  std::vector<int> rows;
  rows.reserve(ref.size());
  if (method == 2) {
    if (!ref.empty() && multiResolvedChains) {
      if (coordsGridSafe) {
        // Exact 3D spatial voxel grid (CELL = 15.0625 = 241/16 > 15.0 A so binary FP floor never misses a < 15 A pair).
        constexpr double INV_CELL = 16.0 / 241.0;
        size_t hcap = 32;
        while (hcap < (size_t)n * 2u + 16u) hcap <<= 1;
        const size_t hmask = hcap - 1;
        std::vector<uint32_t> htab(hcap, 0u);
        std::vector<detail::CellBucket> buckets;
        buckets.reserve((size_t)n);
        std::vector<int> tokBucket((size_t)n, -1);

        for (int b = 0; b < n; ++b) {
          if (!tok[b].resolved) continue;
          const int64_t cx = (int64_t)std::floor((double)tok[b].c[0] * INV_CELL);
          const int64_t cy = (int64_t)std::floor((double)tok[b].c[1] * INV_CELL);
          const int64_t cz = (int64_t)std::floor((double)tok[b].c[2] * INV_CELL);
          size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
          int bid = -1;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) {
              bid = (int)buckets.size();
              htab[pos] = (uint32_t)(bid + 1);
              buckets.push_back({cx, cy, cz, 0, 1, tok[b].chain, false});
              break;
            }
            auto& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
              bid = (int)(slot - 1u);
              ++bk.count;
              if (bk.firstChain != tok[b].chain) bk.multiChain = true;
              break;
            }
            pos = (pos + 1) & hmask;
          }
          tokBucket[(size_t)b] = bid;
        }

        // Pack resolved tokens into contiguous CSR bucket slices for cache-local 27-cell scans.
        int totalRes = 0;
        for (auto& bk : buckets) {
          bk.start = totalRes;
          totalRes += bk.count;
          bk.count = 0;
        }
        std::vector<int> cellToks((size_t)totalRes);
        for (int b = 0; b < n; ++b) {
          const int bid = tokBucket[(size_t)b];
          if (bid >= 0) {
            auto& bk = buckets[(size_t)bid];
            cellToks[(size_t)(bk.start + bk.count++)] = b;
          }
        }

        for (int r = 0; r < (int)ref.size(); ++r) {
          const int a = ref[(size_t)r];
          if (!tok[a].resolved) continue;
          const int chA = tok[a].chain;
          const auto& ownBk = buckets[(size_t)tokBucket[(size_t)a]];
          const int64_t cx = ownBk.cx, cy = ownBk.cy, cz = ownBk.cz;
          bool hit = false;
          for (int64_t dx = -1; dx <= 1 && !hit; ++dx) {
            for (int64_t dy = -1; dy <= 1 && !hit; ++dy) {
              for (int64_t dz = -1; dz <= 1 && !hit; ++dz) {
                const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
                while (true) {
                  const uint32_t slot = htab[pos];
                  if (slot == 0u) break;
                  const auto& bk = buckets[(size_t)(slot - 1u)];
                  if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                    // Skip entire voxel in O(1) when all its tokens belong to chain chA.
                    if (bk.multiChain || bk.firstChain != chA) {
                      const int end = bk.start + bk.count;
                      for (int p = bk.start; p < end; ++p) {
                        const int b = cellToks[(size_t)p];
                        if (tok[b].chain != chA) {
                          const double d2 = distanceSq(a, b);
                          if (d2 <= 225.0 && (float)std::sqrt(d2) < 15.0f) {
                            hit = true;
                            break;
                          }
                        }
                      }
                    }
                    break;
                  }
                  pos = (pos + 1) & hmask;
                }
              }
            }
          }
          if (hit) rows.push_back(r);
        }
      } else {
        for (int r = 0; r < (int)ref.size(); ++r) {
          const int a = ref[(size_t)r];
          bool hit = false;
          if (tok[a].resolved) {
            for (int b = 0; b < n && !hit; ++b) {
              hit = tok[b].resolved && tok[b].chain != tok[a].chain && distance(a, b) < 15.0f;
            }
          }
          if (hit) rows.push_back(r);
        }
      }
    }
    if (rows.empty() && refChains.size() == 1) {
      for (int r = 0; r < (int)ref.size(); ++r) {
        if (tok[ref[(size_t)r]].resolved) rows.push_back(r);
      }
    }
  } else {
    for (int r = 0; r < (int)ref.size(); ++r) {
      if (tok[ref[(size_t)r]].resolved) rows.push_back(r);
    }
  }

  if (rows.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
  const int row = rows[(size_t)D.randint(0, (int)rows.size())], a = ref[(size_t)row];
  out.reference = a;

  const int k = std::max(0, std::min(cropSize, n));
  if (k == 0) {
    out.keep.clear();
    return out;
  }
  if (k == n) {
    // Every token is selected, so no molecule is cut (`in[t] == 1` for all t).
    out.keep.resize((size_t)n);
    for (int t = 0; t < n; ++t) out.keep[(size_t)t] = t;
    return out;
  }

  std::vector<std::pair<float, int>> by((size_t)n);
  const float ax = tok[a].c[0], ay = tok[a].c[1], az = tok[a].c[2];
  for (int b = 0; b < n; ++b) {
    float key = std::numeric_limits<float>::infinity();
    if (tok[b].resolved) {
      const double dx = (double)ax - (double)tok[b].c[0];
      const double dy = (double)ay - (double)tok[b].c[1];
      const double dz = (double)az - (double)tok[b].c[2];
      key = (float)std::sqrt(dx * dx + dy * dy + dz * dz) + (float)b * 1e-3f;
    }
    by[(size_t)b] = {key, b};
  }

  // O(n) selection with explicit secondary index tie-break matching std::stable_sort's exact top-k subset.
  std::nth_element(by.begin(), by.begin() + k, by.end(), [](const auto& p, const auto& q) {
    return (p.first < q.first) || (p.first == q.first && p.second < q.second);
  });
  std::vector<int> keep((size_t)k);
  for (int i = 0; i < k; ++i) keep[(size_t)i] = by[(size_t)i].second;
  std::sort(keep.begin(), keep.end());

  // drop_uncompleted_mol: a reference space the crop cuts, dropped whole.
  if (maxUid < 0) {
    out.keep = std::move(keep);
    return out;
  }
  std::vector<uint8_t> in((size_t)n, 0);
  for (int t : keep) in[(size_t)t] = 1;

  std::vector<int> kept;
  kept.reserve(keep.size());
  if ((size_t)maxUid <= (size_t)n * 4u + 64u) {
    std::vector<uint8_t> outside((size_t)maxUid + 1u, 0);
    for (int t = 0; t < n; ++t) {
      if (!in[(size_t)t] && tok[t].uid >= 0) outside[(size_t)tok[t].uid] = 1;
    }
    for (int t : keep) {
      if (tok[t].uid < 0 || !outside[(size_t)tok[t].uid]) kept.push_back(t);
    }
  } else {
    detail::FlatIntMap outside;
    outside.init((size_t)(n - k + 1));
    for (int t = 0; t < n; ++t) {
      if (!in[(size_t)t] && tok[t].uid >= 0) outside.insertSet(tok[t].uid);
    }
    for (int t : keep) {
      if (tok[t].uid < 0 || outside.find(tok[t].uid) < 0) kept.push_back(t);
    }
  }
  out.keep = std::move(kept);
  return out;
}

}  // namespace pxcrop
