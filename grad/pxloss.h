// Protenix's own where its losses are not OpenFold3's: the bond loss over the structure's covalent ligand-polymer
// bonds, and the PAE loss over its token frames.
//
// The bonds: make_of3_example.py's bonds.txt, one line a bond, `chain residue name chain residue name` in the truth
// file's keys (the job's chain, residueIndex and the atom's own name) - the entry's struct_conn covalent bonds
// (covale*, disulf, modres; no metalc) between a ligand that is not an ion and a polymer, the asymmetric ones gone
// (protenix/data/utils.py get_ligand_polymer_bond_mask, filter.py remove_asymmetric_polymer_ligand_bonds). Resolved
// to atom slots of the featurised layout; a bond that names no slot refuses. Optional "#perm " lines in the same
// keys constrain symmetry only. Older readers skip them, and ordinary rows still serve both purposes.
//
// The loss (protenix/model/loss.py BondLoss.sparse_forward): per sample the mean, over the bonds whose two atoms are
// resolved, of (|x_i - x_j| - |x^_i - x^_j|)^2, weighted by the noise level's (t^2 + sd^2) / (t sd)^2; no bond, 0.
// ProtenixLoss weighs it alpha_diffusion * alpha_bond (4 x 1 in its fine-tuning stages 1 and 2) and means the samples.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "of3loss.h"

namespace px {

using Bonds = std::vector<std::array<int, 2>>;   // (atom slot, atom slot): token * dense + slot

namespace detail {

static constexpr uint32_t packLit4(const char* s) noexcept {
  uint32_t u = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  return u;
}

static inline uint32_t packSlotName4(const int* names4, int& lenOut) noexcept {
  uint32_t u = 0;
  int len = 0;
  for (int q = 0; q < 4; ++q) {
    const int ch = names4[q];
    if (ch > 0) {
      u |= (uint32_t)(uint8_t)(char)(ch + 32) << (len * 8);
      ++len;
    }
  }
  lenOut = len;
  return u;
}

static inline bool packQueryName4(const std::string& s, uint32_t& out, int& lenOut) noexcept {
  if (s.size() > 4) return false;
  uint32_t u = 0;
  for (size_t q = 0; q < s.size(); ++q) {
    if (s[q] == '\0') return false;
    u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  }
  out = u;
  lenOut = (int)s.size();
  return true;
}

struct AtomSlotEntry {
  int asym = 0;
  int ri = 0;
  uint32_t nm = 0;
  int len = -1;  // -1 = empty
  int slot = -1;
};

static inline uint64_t hashAtomKey(int asym, int ri, uint32_t nm, int len) noexcept {
  uint64_t h = (uint64_t)(uint32_t)asym * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)(uint32_t)ri * 0xbf58476d1ce4e5b9ull;
  h ^= ((uint64_t)nm | ((uint64_t)(uint32_t)len << 32)) * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

// Sentinel-free open-addressed int -> non-negative int map: ((uint32_t)key << 32) | (uint32_t)(val + 1), 0 = empty.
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

struct Of3FrameBasis {
  double e1[3], e2[3], e3[3], o[3];

  static inline Of3FrameBasis make(const std::vector<double>& x, const std::array<int, 3>& f) noexcept {
    Of3FrameBasis B{};
    double w1[3], w2[3], n1 = of3::EPS, n2 = of3::EPS;
    for (int p = 0; p < 3; ++p) {
      B.o[p] = x[(size_t)f[1] * 3 + (size_t)p];
      w1[p] = x[(size_t)f[0] * 3 + (size_t)p] - B.o[p];
      w2[p] = x[(size_t)f[2] * 3 + (size_t)p] - B.o[p];
      n1 += w1[p] * w1[p];
      n2 += w2[p] * w2[p];
    }
    n1 = std::sqrt(n1);
    n2 = std::sqrt(n2);
    double a = of3::EPS, b = of3::EPS;
    for (int p = 0; p < 3; ++p) {
      w1[p] /= n1;
      w2[p] /= n2;
      B.e1[p] = w1[p] + w2[p];
      B.e2[p] = w2[p] - w1[p];
      a += B.e1[p] * B.e1[p];
      b += B.e2[p] * B.e2[p];
    }
    a = std::sqrt(a);
    b = std::sqrt(b);
    for (int p = 0; p < 3; ++p) {
      B.e1[p] /= a;
      B.e2[p] /= b;
    }
    B.e3[0] = B.e1[1] * B.e2[2] - B.e1[2] * B.e2[1];
    B.e3[1] = B.e1[2] * B.e2[0] - B.e1[0] * B.e2[2];
    B.e3[2] = B.e1[0] * B.e2[1] - B.e1[1] * B.e2[0];
    return B;
  }

  inline void apply(const double* pt, double out[3]) const noexcept {
    const double d0 = pt[0] - o[0], d1 = pt[1] - o[1], d2 = pt[2] - o[2];
    out[0] = e1[0] * d0 + e1[1] * d1 + e1[2] * d2;
    out[1] = e2[0] * d0 + e2[1] * d1 + e2[2] * d2;
    out[2] = e3[0] * d0 + e3[1] * d1 + e3[2] * d2;
  }
};

// 0-ULP bit-identical crossEntropy caching std::exp(lg[k] - mx) once on the stack instead of evaluating exp() twice per bin.
template <class R>
inline double crossEntropyFast(const R* lg, int K, int bin, double scale, double* g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  if (!g || K > 128) return of3::crossEntropy(lg, K, bin, scale, g);
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  double ex[128];
  double other = 0;
  for (int k = 0; k < K; ++k) {
    if (k != bin) {
      const double e = std::exp((double)lg[k] - mx);
      ex[k] = e;
      other += e;
    }
  }
  const double target = (double)lg[bin] - mx;
  const double z = std::exp(target) + other;
  for (int k = 0; k < K; ++k) {
    g[k] += scale * ((k == bin ? -other : ex[k]) / z);
  }
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

}  // namespace detail

// names: the batch's refAtomNameChars (four chars a slot, 32 subtracted, 0 none); exists: predDenseAtomMask
template <class F, class I>
inline Bonds resolve(const std::string& path, int n, int dense, const F* exists, const I* names, const I* asym, const I* ri,
                     Bonds* permutation = nullptr) {
  size_t liveEst = 0;
  const size_t totalSlots = (n > 0 && dense > 0) ? (size_t)n * (size_t)dense : 0u;
  for (size_t i = 0; i < totalSlots; ++i) if (exists[i] > 0) ++liveEst;
  size_t hcap = 32;
  while (hcap < liveEst * 2u + 16u) hcap <<= 1;
  const size_t hmask = hcap - 1;
  std::vector<detail::AtomSlotEntry> table(hcap);

  for (int t = 0; t < n; ++t) {
    const int ca = (int)asym[t], cr = (int)ri[t];
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * (size_t)dense + (size_t)k;
      if (!(exists[i] > 0)) continue;
      uint32_t packed = 0;
      int len = 0;
      for (int q = 0; q < 4; ++q) {
        const int ch = (int)names[i * 4 + (size_t)q];
        if (ch > 0) {
          packed |= (uint32_t)(uint8_t)(char)(ch + 32) << (len * 8);
          ++len;
        }
      }
      size_t pos = (size_t)detail::hashAtomKey(ca, cr, packed, len) & hmask;
      while (true) {
        auto& e = table[pos];
        if (e.len < 0 || (e.asym == ca && e.ri == cr && e.nm == packed && e.len == len)) {
          e = {ca, cr, packed, len, (int)i};
          break;
        }
        pos = (pos + 1) & hmask;
      }
    }
  }

  auto lookup = [&](int ca, int cr, const std::string& nm) -> int {
    uint32_t packed = 0;
    int len = 0;
    if (!detail::packQueryName4(nm, packed, len)) return -1;
    size_t pos = (size_t)detail::hashAtomKey(ca, cr, packed, len) & hmask;
    while (true) {
      const auto& e = table[pos];
      if (e.len < 0) return -1;
      if (e.asym == ca && e.ri == cr && e.nm == packed && e.len == len) return e.slot;
      pos = (pos + 1) & hmask;
    }
  };

  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  Bonds out;
  if (permutation) permutation->clear();
  for (std::string line; std::getline(f, line);) {
    std::istringstream ls(line);
    ls >> std::ws;
    const bool permOnly = ls.peek() == '#';
    if (permOnly) {
      std::string tag;
      if (!permutation || !(ls >> tag) || tag != "#perm") continue;
    }
    int c1, r1, c2, r2; std::string a1, a2;
    if (!(ls >> c1 >> r1 >> a1 >> c2 >> r2 >> a2)) {
      if (!permOnly) continue;
      fprintf(stderr, "%s: malformed permutation bond: %s\n", path.c_str(), line.c_str());
      exit(1);
    }
    const int p = lookup(c1, r1, a1), q = lookup(c2, r2, a2);
    if (p < 0 || q < 0) {
      fprintf(stderr, "%s: the bond %d %d %s - %d %d %s names an atom the featurised input does not have\n", path.c_str(), c1, r1,
              a1.c_str(), c2, r2, a2.c_str());
      exit(1);
    }
    if (permutation) permutation->push_back({p, q});
    if (!permOnly) out.push_back({p, q});
  }
  return out;
}

// a crop's: the bonds whose two tokens it keeps, at their new places
inline Bonds subset(const Bonds& b, int n, int dense, const std::vector<int>& keep) {
  std::vector<int> at((size_t)std::max(0, n), -1);
  for (size_t a = 0; a < keep.size(); ++a) at[(size_t)keep[a]] = (int)a;
  Bonds out;
  out.reserve(b.size());
  for (const auto& p : b) {
    const int ti = p[0] / dense, tj = p[1] / dense;
    if (at[(size_t)ti] < 0 || at[(size_t)tj] < 0) continue;
    out.push_back({at[(size_t)ti] * dense + p[0] % dense, at[(size_t)tj] * dense + p[1] % dense});
  }
  return out;
}

struct Value { double mean = 0, weighted = 0; };   // (the mean squared error, and it times the noise weight)

// x the prediction, xt the truth, gm the resolved mask, [atoms * 3] / [atoms]; dx += scale * d(weighted)/dx
inline Value loss(const Bonds& b, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm,
                  double t, double sd, double scale, std::vector<double>* dx) {
  Value v;
  int live = 0;
  for (const auto& p : b) live += gm[(size_t)p[0]] > 0 && gm[(size_t)p[1]] > 0;
  if (!live) return v;
  const double wt = (t * t + sd * sd) / ((t * sd) * (t * sd));
  for (const auto& p : b) {
    const int i = p[0], j = p[1];
    if (!(gm[(size_t)i] > 0 && gm[(size_t)j] > 0)) continue;
    double d[3], dp = 0, dt = 0;
    for (int q = 0; q < 3; ++q) {
      d[q] = x[(size_t)i * 3 + (size_t)q] - x[(size_t)j * 3 + (size_t)q]; dp += d[q] * d[q];
      const double e = xt[(size_t)i * 3 + (size_t)q] - xt[(size_t)j * 3 + (size_t)q]; dt += e * e;
    }
    dp = sqrt(dp); dt = sqrt(dt);
    const double e = dp - dt;
    v.mean += e * e / live;
    if (dx && dp > 0)
      for (int q = 0; q < 3; ++q) {
        const double g = scale * wt * 2 * e / live * d[q] / dp;
        (*dx)[(size_t)i * 3 + (size_t)q] += g; (*dx)[(size_t)j * 3 + (size_t)q] -= g;
      }
  }
  v.weighted = wt * v.mean;
  return v;
}

// ---- the PAE (loss.py PAELoss, its frames featurizer.py get_token_frame): each token's frame FIXED by the input - a
// standard residue's (N, CA, C) or (C1', C3', C4'); an atomised token's its atom with the two nearest of its residue's
// or component's atoms (one reference space) in the reference conformer, none under three atoms, a masked one or an
// angle within 25 degrees of a line - the same three atoms in the prediction and the truth (OpenFold3 chooses an
// atomised token's per structure, and orders a nucleotide's C3', C1', C4'). A pair (frame i, token j) counts when the
// truth's three frame atoms and j's centre atom (CA, C1', the atomised token's own) are resolved; its bin the number of
// squared boundaries linspace(0, 32, 65)^2 the squared error exceeds, clamped to 1..64, less one
struct Frames { std::vector<std::array<int, 3>> f; std::vector<char> has; std::vector<int> centre; };
inline Frames frames(const of3::Layout& L, const int* names, const float* refPos, const float* refMask, const int* uid) {
  const int n = L.n, D = L.dense;
  Frames F;
  F.f.assign((size_t)std::max(0, n), {-1, -1, -1});
  F.has.assign((size_t)std::max(0, n), 0);
  F.centre.assign((size_t)std::max(0, n), -1);
  if (n <= 0) return F;

  // Build CSR reference-space -> existing atom slots only when at least one atomized token is present.
  bool anyAtomized = false;
  for (int t = 0; t < n; ++t) if (L.atomized[t]) { anyAtomized = true; break; }

  detail::FlatIntMap uidMap;
  std::vector<int> uidStart, uidCount, spaceAtoms;
  if (anyAtomized) {
    const size_t A = L.atoms();
    uidMap.init((size_t)std::max(16, n));
    int lastU = 0, lastId = -1;
    std::vector<int> slotUidId(A, -1);
    int totalEx = 0;
    for (size_t i = 0; i < A; ++i) {
      if (!L.exists[i]) continue;
      ++totalEx;
      const int u = uid[i];
      int id;
      if (lastId >= 0 && u == lastU) {
        id = lastId;
      } else {
        if ((uidCount.size() + 1) * 2 >= uidMap.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((uidCount.size() + 1) * 2);
          for (uint64_t s : uidMap.slots) {
            if (s != 0ull) {
              bool ins = false;
              grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
            }
          }
          uidMap = std::move(grown);
        }
        bool ins = false;
        id = uidMap.findOrInsert(u, (int)uidCount.size(), ins);
        if (ins) uidCount.push_back(0);
        lastU = u;
        lastId = id;
      }
      ++uidCount[(size_t)id];
      slotUidId[i] = id;
    }
    const size_t nU = uidCount.size();
    uidStart.resize(nU, 0);
    std::vector<int> uidWrite(nU, 0);
    int off = 0;
    for (size_t u = 0; u < nU; ++u) { uidStart[u] = uidWrite[u] = off; off += uidCount[u]; }
    spaceAtoms.resize((size_t)totalEx);
    for (size_t i = 0; i < A; ++i) {
      const int id = slotUidId[i];
      if (id >= 0) spaceAtoms[(size_t)uidWrite[(size_t)id]++] = (int)i;
    }
  }

  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC3p = detail::packLit4("C3'");
  constexpr uint32_t kC4p = detail::packLit4("C4'");

  // Keep NaNs out of the distance ordering. A finite masked neighbour still vetoes the frame below.
  auto finitePos = [&](size_t i) noexcept {
    const float* p = refPos + i * 3;
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
  };

  for (int t = 0; t < n; ++t) {
    if (!L.atomized[t]) {
      const bool prot = L.protein[t];
      const uint32_t w0 = prot ? kN : kC1p;
      const uint32_t w1 = prot ? kCA : kC3p;
      const uint32_t w2 = prot ? kC : kC4p;
      int s0 = -1, s1 = -1, s2 = -1;
      for (int k = 0; k < D; ++k) {
        const size_t i = (size_t)t * (size_t)D + (size_t)k;
        if (!L.exists[i]) continue;
        int len = 0;
        const uint32_t u = detail::packSlotName4(names + i * 4, len);
        if (len == 4) continue;
        if (s0 < 0 && u == w0) s0 = (int)i;
        if (s1 < 0 && u == w1) s1 = (int)i;
        if (s2 < 0 && u == w2) s2 = (int)i;
      }
      F.centre[t] = prot ? s1 : s0;  // CA for protein, C1' for nucleotide
      if (s0 >= 0 && s1 >= 0 && s2 >= 0) {
        F.f[t] = {s0, s1, s2};
        F.has[t] = 1;
      }
      continue;
    }

    const int b = L.start[t];
    F.centre[t] = b;
    if (b < 0) continue;
    F.f[t] = {-1, b, -1};
    const int uidId = uidMap.find(uid[b]);
    if (uidId < 0 || uidCount[(size_t)uidId] < 3 || !finitePos((size_t)b)) continue;

    // (the KD-tree's three nearest to b's reference position: b itself first)
    // Zero-allocation O(|g|) top-3 (s2, i) selection matching std::partial_sort on (double, int) pairs.
    std::pair<double, int> top0{std::numeric_limits<double>::infinity(), INT32_MAX};
    std::pair<double, int> top1 = top0, top2 = top0;
    int finCnt = 0;
    const int gBeg = uidStart[(size_t)uidId], gEnd = gBeg + uidCount[(size_t)uidId];
    const double bx = (double)refPos[(size_t)b * 3], by = (double)refPos[(size_t)b * 3 + 1], bz = (double)refPos[(size_t)b * 3 + 2];
    for (int p = gBeg; p < gEnd; ++p) {
      const int i = spaceAtoms[(size_t)p];
      if (!finitePos((size_t)i)) continue;
      ++finCnt;
      const double ev[3] = {(double)refPos[(size_t)i * 3] - bx,
                            (double)refPos[(size_t)i * 3 + 1] - by,
                            (double)refPos[(size_t)i * 3 + 2] - bz};
      double s2 = 0;
      for (int q = 0; q < 3; ++q) s2 += ev[q] * ev[q];
      const std::pair<double, int> cur{s2, i};
      if (cur < top0) { top2 = top1; top1 = top0; top0 = cur; }
      else if (cur < top1) { top2 = top1; top1 = cur; }
      else if (cur < top2) { top2 = cur; }
    }
    if (finCnt < 3) continue;
    const std::array<int, 3> fr = {top1.second, b, top2.second};
    F.f[t] = fr;
    if (!(refMask[fr[0]] > 0 && refMask[fr[1]] > 0 && refMask[fr[2]] > 0)) continue;
    double u[3], v[3], uu = 0, vv = 0, uv = 0;
    for (int q = 0; q < 3; ++q) {
      u[q] = (double)refPos[(size_t)fr[1] * 3 + (size_t)q] - refPos[(size_t)fr[0] * 3 + (size_t)q];
      v[q] = (double)refPos[(size_t)fr[2] * 3 + (size_t)q] - refPos[(size_t)fr[1] * 3 + (size_t)q];
      uu += u[q] * u[q]; vv += v[q] * v[q]; uv += u[q] * v[q];
    }
    if (std::sqrt(uu) < 1e-8 || std::sqrt(vv) < 1e-8) continue;
    const double th = std::acos(std::max(-1.0, std::min(1.0, uv / (std::sqrt(uu) * std::sqrt(vv))))) * 180 / M_PI;
    if (th <= 25 || th >= 155) continue;
    F.has[t] = 1;
  }
  return F;
}

// logits [n * n * K], i the frame token; g += scale * d(loss)/d(logits)
template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (n <= 0 || K <= 0 || !logits) return 0.0;
  auto finiteXYZ = [](const std::vector<double>& xyz, size_t atom) {
    if (atom >= xyz.size() / 3) return false;
    const size_t i = atom * 3;
    return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
  };
  auto usable = [&](int atom) {
    return atom >= 0 && (size_t)atom < gm.size() && gm[(size_t)atom] > 0 &&
           finiteXYZ(xt, (size_t)atom) && finiteXYZ(x, (size_t)atom);
  };

  // Exclude unusable frames and targets before counting pairs. A NaN error would land in bin zero.
  std::vector<int> fiIdx, tjIdx;
  fiIdx.reserve((size_t)n);
  tjIdx.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if ((size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] &&
        usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2])) {
      fiIdx.push_back(t);
    }
    if ((size_t)t < F.centre.size() && usable(F.centre[t])) {
      tjIdx.push_back(t);
    }
  }
  const size_t Mi = fiIdx.size(), Mj = tjIdx.size();
  const double cnt = (double)Mi * (double)Mj;
  const double den = 1e-6 + cnt;
  if (Mi == 0 || Mj == 0) return 0.0;

  std::vector<double> bound2((size_t)K + 1u);
  for (int k = 0; k <= K; ++k) { const double b = 32.0 * k / K; bound2[(size_t)k] = b * b; }

  std::vector<double> tXp(Mj * 3), tXt(Mj * 3);
  for (size_t v = 0; v < Mj; ++v) {
    const size_t c = (size_t)F.centre[(size_t)tjIdx[v]] * 3;
    for (int q = 0; q < 3; ++q) {
      tXp[v * 3 + (size_t)q] = x[c + (size_t)q];
      tXt[v * 3 + (size_t)q] = xt[c + (size_t)q];
    }
  }

  const double sc = scale / den;
  auto evalRow = [&](size_t u, double* ceRow, double* sumPtr) {
    const int i = fiIdx[u];
    // Hoist frame i's orthonormal basis out of the inner j loop (exact IEEE-754 operations of of3::inFrame).
    const auto bp = detail::Of3FrameBasis::make(x, F.f[(size_t)i]);
    const auto bt = detail::Of3FrameBasis::make(xt, F.f[(size_t)i]);
    for (size_t v = 0; v < Mj; ++v) {
      const int j = tjIdx[v];
      double a[3], b[3];
      bp.apply(&tXp[v * 3], a);
      bt.apply(&tXt[v * 3], b);
      const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
      int bin = std::isnan(e2) ? 0 : (int)(std::lower_bound(bound2.begin(), bound2.end(), e2) - bound2.begin());
      bin = std::min(std::max(bin, 1), K) - 1;
      const size_t ij = (size_t)i * (size_t)n + (size_t)j;
      const double ce = detail::crossEntropyFast(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      if (ceRow) ceRow[v] = ce;
      else *sumPtr += ce;
    }
  };

  if (Mi < 16) {
    double sum = 0;
    for (size_t u = 0; u < Mi; ++u) evalRow(u, nullptr, &sum);
    return sum / den;
  }

  std::vector<double> ceBuf(Mi * Mj);
  of3::parallelLossRows(Mi, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) evalRow(u, ceBuf.data() + u * Mj, nullptr);
  });
  double sum = 0;
  for (size_t uv = 0; uv < Mi * Mj; ++uv) sum += ceBuf[uv];
  return sum / den;
}

}  // namespace px
