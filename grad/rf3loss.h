// RoseTTAFold3's own where its losses are not OpenFold3's (RosettaCommons foundry, models/rf3/src/rf3/loss/):
//   distogram     af3_losses.py distogram_loss: 65 classes, a distance's the number of boundaries linspace(2, 22, 64)
//                 below it (torch.bucketize), over the representative atoms (CB, CA for glycine, C4 / C2, an atomised
//                 token's own - AF3's) both resolved, the cross entropy summed over the mask and divided by its sum
//                 + 1e-4. OpenFold3 bins by the nearest of 64 centres over 2-22.
//   smooth LDDT   in of3loss.h behind DiffusionWeights::rf3Lddt / of3dev::lddtPair (a token's own pairs out, the
//                 lower token's type for the cutoff, |d - d^ + 1e-6|); the mse is OpenFold3's as it stands (aligned
//                 with the type weights, over the resolved count), as is w(sigma) and the x4
// Held to RF3's own functions by rf3_loss_reference.py on test-rf3loss's case.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include "of3loss.h"

namespace rf3 {

namespace detail {

inline bool finiteXYZ(const std::vector<double>& xyz, size_t atom) {
  if (atom >= xyz.size() / 3) return false;
  const size_t i = atom * 3;
  return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
}
inline bool resolvedXYZ(int atom, const std::vector<double>& gm, const std::vector<double>& xt) {
  return atom >= 0 && (size_t)atom < gm.size() && gm[atom] > 0 && finiteXYZ(xt, (size_t)atom);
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

static inline uint64_t hashVoxel(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ull;
  h ^= (uint64_t)z * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

// Pack up to 4 ASCII chars (from names[i*4 + 0..3], which store ch - 32, 0 = none) into a uint32_t for O(1) comparison.
static constexpr uint32_t packLit4(const char* s) noexcept {
  uint32_t u = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  return u;
}
static inline uint32_t packSlotName4(const int* names4) noexcept {
  uint32_t u = 0;
  int shift = 0;
  for (int q = 0; q < 4; ++q) {
    const int ch = names4[q];
    if (ch > 0) {
      u |= (uint32_t)(uint8_t)(char)(ch + 32) << shift;
      shift += 8;
    }
  }
  return u;
}

// Precomputed O(log K) bucketize tables matching binOf / binOfF for every IEEE-754 value (including NaN -> 0).
struct BinTableD {
  int n = 0;
  double w = 0.0;
  std::vector<double> edges;

  BinTableD(double maxValue, int nBins) : n(nBins), w(nBins > 0 ? maxValue / nBins : 0.0) {
    if (n > 2) {
      edges.resize((size_t)(n - 1));
      for (int k = 0; k < n - 1; ++k) edges[(size_t)k] = w + (maxValue - 2 * w) * k / (n - 2);
    }
  }
  inline int operator()(double v) const noexcept {
    if (n <= 1 || std::isnan(v)) return 0;
    if (n == 2) return w <= v ? 1 : 0;
    return (int)(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
  }
};

struct BinTableF {
  int n = 0;
  float a = 0.f;
  std::vector<float> edges;

  BinTableF(double maxValue, int nBins) : n(nBins) {
    if (n <= 1) return;
    const double w = maxValue / n;
    a = (float)w;
    const float b = (float)(maxValue - w);
    if (n > 2) {
      const int m = n - 1;
      const float step = (b - a) / (float)(m - 1);
      edges.resize((size_t)m);
      for (int k = 0; k < m; ++k) {
        edges[(size_t)k] = k < m / 2 ? (float)((double)a + (double)step * k)
                                     : (float)((double)b - (double)step * (m - 1 - k));
      }
    }
  }
  inline int operator()(float v) const noexcept {
    if (n <= 1 || std::isnan(v)) return 0;
    if (n == 2) return a <= v ? 1 : 0;
    return (int)(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
  }
};

// 0-ULP bit-identical crossEntropy that caches std::exp(lg[k] - mx) once on the stack instead of evaluating exp() twice per bin.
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

template <class R> inline double distogramLoss(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                               const R* logits, int K, double scale, double* g) {
  if (K != 65) { fprintf(stderr, "rf3::distogramLoss: RF3's head has 65 bins, this one %d\n", K); exit(1); }
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)std::max(0, L.n));
  for (int i = 0; i < L.n; ++i) if (ok[i]) okIdx.push_back(i);
  const size_t M = okIdx.size();
  const double cnt = (double)M * (double)M;
  const double den = cnt + 1e-4;
  if (M == 0) return 0.0;

  double edges[64];
  for (int k = 0; k < 64; ++k) edges[k] = 2.0 + 20.0 * k / 63;

  std::vector<double> repX(M * 3);
  for (size_t u = 0; u < M; ++u) {
    const size_t s = (size_t)ri[(size_t)okIdx[u]] * 3;
    repX[u * 3 + 0] = xt[s + 0];
    repX[u * 3 + 1] = xt[s + 1];
    repX[u * 3 + 2] = xt[s + 2];
  }

  const double sc = scale / den;
  if (M < 16) {
    double sum = 0;
    for (size_t u = 0; u < M; ++u) {
      const int i = okIdx[u];
      const double xi = repX[u * 3 + 0], yi = repX[u * 3 + 1], zi = repX[u * 3 + 2];
      for (size_t v = 0; v < M; ++v) {
        const int j = okIdx[v];
        const double dv[3] = {xi - repX[v * 3 + 0], yi - repX[v * 3 + 1], zi - repX[v * 3 + 2]};
        double d2 = 0;
        for (int p = 0; p < 3; ++p) d2 += dv[p] * dv[p];
        const double d = std::sqrt(d2);
        const int bin = std::isnan(d) ? 0 : (int)(std::lower_bound(edges, edges + 64, d) - edges);
        const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
        sum += detail::crossEntropyFast(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return sum / den;
  }

  // Evaluate disjoint crossEntropy + gradient writes in parallel, then accumulate ceBuf in exact (i, j) order for 0-ULP parity.
  std::vector<double> ceBuf(M * M);
  of3::parallelLossRows(M, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) {
      const int i = okIdx[u];
      const double xi = repX[u * 3 + 0], yi = repX[u * 3 + 1], zi = repX[u * 3 + 2];
      double* ceRow = ceBuf.data() + u * M;
      for (size_t v = 0; v < M; ++v) {
        const int j = okIdx[v];
        const double dv[3] = {xi - repX[v * 3 + 0], yi - repX[v * 3 + 1], zi - repX[v * 3 + 2]};
        double d2 = 0;
        for (int p = 0; p < 3; ++p) d2 += dv[p] * dv[p];
        const double d = std::sqrt(d2);
        const int bin = std::isnan(d) ? 0 : (int)(std::lower_bound(edges, edges + 64, d) - edges);
        const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
        ceRow[v] = detail::crossEntropyFast(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
  });
  double sum = 0;
  for (size_t uv = 0; uv < M * M; ++uv) sum += ceBuf[uv];
  return sum / den;
}

// the start the noise is added to (atomworks' featurize_unresolved_residues.py, RF3's pipeline): an unresolved atom of
// a polymer token placed on its token's representative atom - its centre atom (CA, C1') where that is unresolved too;
// then every atom of a token with none resolved on the representative of its chain's nearest resolved token in
// sequence, a tie to the left; a chain with none resolved at 0, as the NaN it had. The resolved atoms are the truth.
inline std::vector<double> noiseStart(const of3::Layout& L, const std::vector<int>& asym, const std::vector<double>& xt,
                                      const std::vector<double>& gm) {
  const size_t A = L.atoms();
  const double NaN = std::nan("");
  std::vector<double> rf3Start(A * 3, NaN);
  for (size_t i = 0; i < A; ++i) {
    if (gm[i] > 0) {
      rf3Start[i * 3 + 0] = xt[i * 3 + 0];
      rf3Start[i * 3 + 1] = xt[i * 3 + 1];
      rf3Start[i * 3 + 2] = xt[i * 3 + 2];
    }
  }
  for (int t = 0; t < L.n; ++t) {
    if (L.atomized[t]) continue;
    bool any = false;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * L.dense + k;
      any = any || (L.exists[i] && !(gm[i] > 0));
    }
    if (!any) continue;
    const int rep = L.rep[t], cen = L.lddtRep[t];
    const int at = rep >= 0 && gm[rep] > 0 ? rep : cen;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * L.dense + k;
      if (L.exists[i] && !(gm[i] > 0)) {
        for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = at >= 0 ? rf3Start[(size_t)at * 3 + q] : NaN;
      }
    }
  }

  if (L.n > 0) {
    detail::FlatIntMap asymToCid;
    asymToCid.init(64);
    std::vector<int> chainCount;
    std::vector<int> tokCid((size_t)L.n);
    int lastAsym = 0, lastCid = -1;
    for (int t = 0; t < L.n; ++t) {
      const int a = asym[(size_t)t];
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
    std::vector<int> cStart(nC, 0), cWrite(nC, 0);
    int off = 0;
    for (size_t c = 0; c < nC; ++c) { cStart[c] = cWrite[c] = off; off += chainCount[c]; }
    std::vector<int> chainToks((size_t)L.n);
    for (int t = 0; t < L.n; ++t) chainToks[(size_t)cWrite[(size_t)tokCid[(size_t)t]]++] = t;

    std::vector<uint8_t> res;
    std::vector<size_t> yes;
    for (size_t c = 0; c < nC; ++c) {
      const size_t m = (size_t)chainCount[c];
      const int* toks = chainToks.data() + cStart[c];
      res.assign(m, 0);
      yes.clear();
      for (size_t u = 0; u < m; ++u) {
        const size_t base = (size_t)toks[u] * (size_t)L.dense;
        uint8_t ok = 0;
        for (int k = 0; k < L.dense; ++k) {
          if (L.exists[base + (size_t)k] && gm[base + (size_t)k] > 0) { ok = 1; break; }
        }
        res[u] = ok;
        if (ok) yes.push_back(u);
      }
      if (yes.size() == m || yes.empty()) continue;

      // Monotonic O(m) two-pointer nearest-resolved sweep preserving strict tie-to-the-left.
      size_t cur = 0;
      for (size_t u = 0; u < m; ++u) {
        if (res[u]) continue;
        while (cur + 1 < yes.size() && yes[cur + 1] <= u) ++cur;
        size_t best = yes[cur];
        const size_t dBest = best > u ? best - u : u - best;
        if (cur + 1 < yes.size()) {
          const size_t dNext = yes[cur + 1] > u ? yes[cur + 1] - u : u - yes[cur + 1];
          if (dNext < dBest) best = yes[cur + 1];
        }
        const int src = L.rep[toks[best]];
        const size_t base = (size_t)toks[u] * (size_t)L.dense;
        for (int k = 0; k < L.dense; ++k) {
          const size_t i = base + (size_t)k;
          if (L.exists[i]) {
            for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = src >= 0 ? rf3Start[(size_t)src * 3 + q] : NaN;
          }
        }
      }
    }
  }
  for (double& v : rf3Start) if (std::isnan(v)) v = 0;
  return rf3Start;
}

// ---- the confidence losses (af3_confidence_loss.py ConfidenceLoss, its config confidence_loss.yaml: each weight 1,
// pLDDT 50 bins to 1, PAE and PDE 64 bins to 32, resolved 2), on one rollout sample - RF3 pools its D samples' sums
// over their counts, which is each sample's mean averaged while the counts agree (the truth's masks: the same every
// sample), and divides the resolved term by D once more, which is each sample's mean averaged too. bin_values:
// torch.bucketize(v, linspace(w, max - w, n - 1), right=True), w = max / n - the boundaries at or below v
// (pLDDT's in float32, as RF3 computes it - its lDDT a fraction of quarter-counts that lands on its bins' edges, so the
// float rounding decides the bin: torch.linspace's float32 edges exactly - the step in float, (end - start) / (n - 1),
// each edge start + step k (end - step (n - 1 - k) past halfway) in double, then float; all 49 of torch's reproduced)
inline int binOfF(float v, double maxValue, int n) {
  if (n <= 1) return 0;
  const double w = maxValue / n;
  const float a = (float)w, b = (float)(maxValue - w);
  if (n == 2) return a <= v ? 1 : 0;
  const int m = n - 1;
  const float step = (b - a) / (float)(m - 1);
  int bin = 0;
  for (int k = 0; k < m; ++k) {
    const float e = k < m / 2 ? (float)((double)a + (double)step * k) : (float)((double)b - (double)step * (m - 1 - k));
    bin += e <= v;
  }
  return bin;
}
inline int binOf(double v, double maxValue, int n) {
  if (n <= 1) return 0;
  const double w = maxValue / n;
  if (n == 2) return w <= v ? 1 : 0;
  int b = 0; for (int k = 0; k < n - 1; ++k) b += w + (maxValue - 2 * w) * k / (n - 2) <= v;
  return b;
}

// RF3's crop cap (atomworks crop.py resize_crop_info_if_too_many_atoms, max_atoms_in_crop 5000), after either crop and
// with none: past maxAtoms atoms, the tokens nearest the crop's centre atom - a spatial crop's (its centre token's centre
// atom), else the mean of the kept tokens' centres - while their atoms fit. A token's centre its centre atom (CA, C1',
// an atomised token's own); an unresolved one's distance is NaN, which numpy's argsort puts last in an order of its own
// (unstable, by size and platform): here last in crop order - and so, a mean taken over one, every token in crop order.
// keep ascending; atomsIn (optional) the crop's atoms before
inline std::vector<int> capAtoms(const of3::Layout& L, const std::vector<int>& keep, int centre, const std::vector<double>& xt,
                                 const std::vector<double>& gm, int maxAtoms, int* atomsIn = nullptr) {
  const int D = L.dense;
  const size_t K = keep.size();
  std::vector<int> tokAtoms(K);
  int atoms = 0;
  for (size_t k = 0; k < K; ++k) {
    int cnt = 0;
    const size_t base = (size_t)keep[k] * (size_t)D;
    for (int q = 0; q < D; ++q) cnt += L.exists[base + (size_t)q];
    tokAtoms[k] = cnt;
    atoms += cnt;
  }
  if (atomsIn) *atomsIn = atoms;
  if (atoms <= maxAtoms) return keep;

  auto cAtom = [&](int t) { return L.atomized[t] ? L.start[t] : L.lddtRep[t]; };
  // Keep missing and non-finite centres on the unresolved path. NaN is not a valid sort key.
  auto resolved = [&](int t) { return detail::resolvedXYZ(cAtom(t), gm, xt); };
  double c[3] = {0, 0, 0}; bool cOk = true;
  if (centre >= 0) {
    if (centre >= L.n || !resolved(centre)) cOk = false;
    else for (int q = 0; q < 3; ++q) c[q] = xt[(size_t)cAtom(centre) * 3 + q];
  } else {
    for (int t : keep) {
      if (!resolved(t)) { cOk = false; break; }
      for (int q = 0; q < 3; ++q) c[q] += xt[(size_t)cAtom(t) * 3 + q] / K;
    }
  }
  std::vector<std::pair<double, size_t>> by(K);
  for (size_t k = 0; k < K; ++k) {
    double d = std::numeric_limits<double>::infinity();
    if (cOk && resolved(keep[k])) {
      const size_t i = (size_t)cAtom(keep[k]) * 3;
      const double dx = xt[i] - c[0], dy = xt[i + 1] - c[1], dz = xt[i + 2] - c[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      // Keep the usual rounding, but avoid false ties with zero or infinity when squaring loses range.
      d = std::isnormal(d2) ? std::sqrt(d2) : std::hypot(std::hypot(dx, dy), dz);
    }
    by[k] = {d, k};
  }
  std::sort(by.begin(), by.end(), [](const auto& a, const auto& b) {
    return (a.first < b.first) || (a.first == b.first && a.second < b.second);
  });
  std::vector<char> in(K, 0);
  int used = 0;
  for (const auto& [d, k] : by) {
    (void)d;
    const int na = tokAtoms[k];
    if (used + na > maxAtoms) break;
    used += na;
    in[k] = 1;
  }
  std::vector<int> out;
  out.reserve(K);
  for (size_t k = 0; k < K; ++k) if (in[k]) out.push_back(keep[k]);
  return out;
}

// RF2AA's atom frames (atomworks atom_frames.py AddAtomFrames / get_rf2aa_atom_frames), for the atomised tokens: each
// chain's atomised tokens one molecule, its graph their token bonds, nodes and edges in token order; every path of
// three bonded atoms, each oriented first < last, made unique by a Python set - and the set's order is the tie-break
// among equal priorities (sorted() is stable over it), so CPython 3.12's is reproduced here: the tuple's xxHash-style
// hash and the set's open-addressed table (LINEAR_PROBES 9, PERTURB_SHIFT 5, resized at fill*5 >= mask*3 to used*4).
// An atom's frame the first by its two other atoms' element priorities (sorted, FRAME_PRIORITY_TO_ATOM, ATM for an
// element RF2AA does not code) among the paths through it as their centre, else among those it ends; none when it is
// in none. Returns (token, a, b, c) - the tokens of the frame's atoms - for each framed atomised token. Held to
// atomworks' own function (rf3_frames.py) by test-of3loss --frames=.
namespace py312 {
inline uint64_t tupleHash(const std::array<int, 3>& t) {
  const uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
  uint64_t acc = P5;
  for (int v : t) {
    uint64_t lane = (uint64_t)(int64_t)(v == -1 ? -2 : v);
    acc += lane * P2; acc = (acc << 31) | (acc >> 33); acc *= P1;
  }
  acc += (uint64_t)3 ^ (P5 ^ 3527539ull);
  if (acc == ~0ull) return 1546275796ull;
  return acc;
}
// set(list): the distinct items in the set's iteration order
inline std::vector<std::array<int, 3>> setOrder(const std::vector<std::array<int, 3>>& items) {
  struct E { bool used = false; uint64_t h = 0; std::array<int, 3> k{}; };
  std::vector<E> table(8); size_t fill = 0;
  auto insertClean = [](std::vector<E>& tb, const E& e) {
    const size_t mask = tb.size() - 1; size_t perturb = e.h, i = e.h & mask;
    while (true) {
      if (!tb[i].used) { tb[i] = e; return; }
      if (i + 9 <= mask) for (size_t j = 1; j <= 9; ++j) if (!tb[i + j].used) { tb[i + j] = e; return; }
      perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
    }
  };
  for (const auto& k : items) {
    const uint64_t h = tupleHash(k);
    const size_t mask = table.size() - 1; size_t perturb = h, i = h & mask;
    bool present = false, placed = false;
    while (!present && !placed) {
      const size_t probes = i + 9 <= mask ? 9 : 0;
      for (size_t j = 0; j <= probes; ++j) {
        E& e = table[i + j];
        if (!e.used) { e.used = true; e.h = h; e.k = k; placed = true; break; }
        if (e.h == h && e.k == k) { present = true; break; }
      }
      if (present || placed) break;
      perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
    }
    if (present) continue;
    if (++fill * 5 < mask * 3) continue;
    size_t size = 8; while (size <= fill * 4) size <<= 1;
    std::vector<E> nt(size);
    for (const auto& e : table) if (e.used) insertClean(nt, e);
    table.swap(nt);
  }
  std::vector<std::array<int, 3>> out;
  out.reserve(fill);
  for (const auto& e : table) if (e.used) out.push_back(e.k);
  return out;
}
}  // namespace py312

// the element's frame priority (z the atomic number, the input's refElement) - O(1) lookup table
inline int framePriority(int z) {
  static constexpr int8_t LUT[93] = {
      46,  // 0: ATM
      46, 46, 44, 41, 16, 12,  8,  4,  0, 46,  // 1..10:  H He Li Be B C N O F Ne
      46, 42, 17, 13,  9,  5,  1, 46, 45, 43,  // 11..20: Na Mg Al Si P S Cl Ar K Ca
      46, 46, 37, 34, 32, 29, 25, 22, 20, 18,  // 21..30: Sc Ti V Cr Mn Fe Co Ni Cu Zn
      46, 46, 10,  6,  2, 46, 46, 46, 40, 46,  // 31..40: Ga Ge As Se Br Kr Rb Sr Y Zr
      46, 35, 46, 30, 26, 23, 46, 46, 46, 14,  // 41..50: Nb Mo Tc Ru Rh Pd Ag Cd In Sn
      11,  7,  3, 46, 46, 46, 46, 46, 28, 46,  // 51..60: Sb Te I Xe Cs Ba La Ce Pr Nd
      46, 46, 46, 46, 39, 46, 46, 46, 46, 46,  // 61..70: Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
      46, 46, 46, 36, 33, 31, 27, 24, 21, 19,  // 71..80: Lu Hf Ta W Re Os Ir Pt Au Hg
      46, 15, 46, 46, 46, 46, 46, 46, 46, 46,  // 81..90: Tl Pb Bi Po At Rn Fr Ra Ac Th
      46, 38                                   // 91..92: Pa U
  };
  return (z >= 1 && z <= 92) ? (int)LUT[z] : 46;
}

// tokens' atomised flags (a ligand's or a modified residue's: one atom a token), asym, element, bond matrix [n * n]
inline std::vector<std::array<int, 4>> atomFrames(int n, int dense, const float* predMask, const int* element, const int* asym,
                                                  const int* isLigand, const int* isMod, const float* bonds) {
  std::vector<std::array<int, 4>> out;
  if (n <= 0) return out;

  // Group atomised tokens by asym in O(n + C log C) instead of O(C * n).
  detail::FlatIntMap asymMap;
  asymMap.init(64);
  std::vector<int> rawAsym;
  std::vector<std::vector<int>> byChain;
  for (int t = 0; t < n; ++t) {
    if (!(isLigand[t] || isMod[t])) continue;
    if ((rawAsym.size() + 1) * 2 >= asymMap.slots.size()) {
      detail::FlatIntMap grown;
      grown.init((rawAsym.size() + 1) * 2);
      for (size_t i = 0; i < rawAsym.size(); ++i) {
        bool ins = false;
        grown.findOrInsert(rawAsym[i], (int)i, ins);
      }
      asymMap = std::move(grown);
    }
    bool ins = false;
    const int cid = asymMap.findOrInsert(asym[t], (int)rawAsym.size(), ins);
    if (ins) {
      rawAsym.push_back(asym[t]);
      byChain.emplace_back();
    }
    byChain[(size_t)cid].push_back(t);
  }
  if (rawAsym.empty()) return out;

  std::vector<size_t> cOrder(rawAsym.size());
  for (size_t i = 0; i < cOrder.size(); ++i) cOrder[i] = i;
  std::sort(cOrder.begin(), cOrder.end(), [&](size_t a, size_t b) { return rawAsym[a] < rawAsym[b]; });

  std::vector<int> pri, nodes;
  std::vector<char> seen;
  std::vector<std::array<int, 3>> paths, with;

  for (size_t ci : cOrder) {
    const auto& toks = byChain[ci];
    const int m = (int)toks.size();
    pri.resize((size_t)m);
    for (int a = 0; a < m; ++a) {
      int live = -1, count = 0;
      const size_t base = (size_t)toks[(size_t)a] * (size_t)dense;
      for (int k = 0; k < dense; ++k) {
        if (predMask[base + (size_t)k] > 0) { live = k; ++count; }
      }
      if (count != 1) { fprintf(stderr, "rf3::atomFrames: token %d, an atomised token of %d atoms\n", toks[(size_t)a], count); exit(1); }
      pri[(size_t)a] = framePriority(element[base + (size_t)live]);
    }
    if (!bonds || m < 3) continue;

    // (networkx: nodes in the order an edge first names them, each node's neighbours in edge order)
    nodes.clear();
    seen.assign((size_t)m, 0);
    std::vector<std::vector<int>> adj((size_t)m);
    for (int a = 0; a < m; ++a) {
      const float* bRow = bonds + (size_t)toks[(size_t)a] * (size_t)n;
      for (int b = a + 1; b < m; ++b) {
        if (!(bRow[toks[(size_t)b]] > 0)) continue;
        if (!seen[(size_t)a]) { seen[(size_t)a] = 1; nodes.push_back(a); }
        if (!seen[(size_t)b]) { seen[(size_t)b] = 1; nodes.push_back(b); }
        adj[(size_t)a].push_back(b);
        adj[(size_t)b].push_back(a);
      }
    }
    paths.clear();
    for (int u : nodes) {
      for (int v : adj[(size_t)u]) {
        for (int w : adj[(size_t)v]) {
          if (w == u) continue;
          paths.push_back(u < w ? std::array<int, 3>{u, v, w} : std::array<int, 3>{w, v, u});
        }
      }
    }
    if (paths.empty()) continue;
    const auto frames = py312::setOrder(paths);

    // Every path {f[0], f[1], f[2]} has 3 distinct vertices, so excluding `a` leaves exactly 2 priorities.
    // Single O(|frames|) minimum scan preserves exact first-appearance tie-break without per-atom vector sorts.
    for (int a = 0; a < m; ++a) {
      with.clear();
      for (const auto& f : frames) if (f[1] == a) with.push_back(f);
      if (with.empty()) {
        for (const auto& f : frames) if (f[0] == a || f[1] == a || f[2] == a) with.push_back(f);
      }
      if (with.empty()) continue;

      size_t bestIdx = 0;
      std::pair<int, int> bestKey{INT32_MAX, INT32_MAX};
      for (size_t i = 0; i < with.size(); ++i) {
        const auto& f = with[i];
        int p0 = -1, p1 = -1;
        for (int x : f) {
          if (x != a) {
            if (p0 < 0) p0 = pri[(size_t)x];
            else p1 = pri[(size_t)x];
          }
        }
        const std::pair<int, int> k{std::min(p0, p1), std::max(p0, p1)};
        if (k < bestKey) {
          bestKey = k;
          bestIdx = i;
        }
      }
      const auto& f = with[bestIdx];
      out.push_back({toks[(size_t)a], toks[(size_t)f[0]], toks[(size_t)f[1]], toks[(size_t)f[2]]});
    }
  }
  return out;
}
// each token's frame (atom_frames.py AddPolymerFrameIndices / AddAtomFrames, frames.py get_frames): three atom slots
// - (N, CA, C), (O4', C1', C2'), or an atomised token's chosen bonded triple (has false where it has none) - and the
// atom every frame expresses (CA, C1', the atomised token's own: the faux atom-36's slot 1)
struct Frames { std::vector<std::array<int, 3>> f; std::vector<char> has; std::vector<int> ca; };
// a cropped example's frames: a polymer token's by atom name ((N, CA, C), (O4', C1', C2')), an atomised token's from
// rf3_frames.py's (token a b c, the crop's token indices - each token's one atom), none otherwise

inline Frames frames(const of3::Layout& L, const int* names, const std::vector<std::array<int, 4>>& lig) {
  const int n = L.n, D = L.dense;
  Frames F; F.f.assign((size_t)std::max(0, n), {-1, -1, -1}); F.has.assign((size_t)std::max(0, n), 0); F.ca.assign((size_t)std::max(0, n), -1);
  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kO4p = detail::packLit4("O4'");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC2p = detail::packLit4("C2'");

  for (int t = 0; t < n; ++t) {
    if (L.atomized[t]) { F.ca[t] = L.start[t]; continue; }
    const bool prot = L.protein[t];
    const uint32_t w0 = prot ? kN : kO4p;
    const uint32_t w1 = prot ? kCA : kC1p;
    const uint32_t w2 = prot ? kC : kC2p;
    int s0 = -1, s1 = -1, s2 = -1;
    for (int k = 0; k < D; ++k) {
      const size_t i = (size_t)t * (size_t)D + (size_t)k;
      if (!L.exists[i]) continue;
      if (names[i * 4 + 3] > 0) {
        // Guard rare 4+ non-zero char edge case identically to baseline string match (none of N/CA/C/O4'/C1'/C2' is 4 chars).
        int nonZero = 0;
        for (int q = 0; q < 4; ++q) nonZero += (names[i * 4 + q] > 0);
        if (nonZero == 4) continue;
      }
      const uint32_t u = detail::packSlotName4(names + i * 4);
      if (s0 < 0 && u == w0) s0 = (int)i;
      if (s1 < 0 && u == w1) s1 = (int)i;
      if (s2 < 0 && u == w2) s2 = (int)i;
    }
    F.ca[t] = s1;
    if (s0 >= 0 && s1 >= 0 && s2 >= 0) {
      F.f[t] = {s0, s1, s2};
      F.has[t] = 1;
    }
  }
  for (const auto& q : lig) {
    if (q[0] < 0 || q[0] >= n || q[1] < 0 || q[1] >= n || q[2] < 0 || q[2] >= n || q[3] < 0 || q[3] >= n) continue;
    const std::array<int, 3> fr = {L.start[q[1]], L.start[q[2]], L.start[q[3]]};
    if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[q[0]] = fr; F.has[q[0]] = 1; }
  }
  return F;
}

// pLDDT: logits [atoms * 50] (by headRow); per atom l, its lDDT over the resolved atoms m of other tokens within 15 A
// in the truth (every type: no 30 A case), thresholds 0.5 / 1 / 2 / 4 as hard steps; over the resolved atoms
template <class R> inline double plddtLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                           const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const size_t A = L.atoms();
  std::vector<size_t> live;
  live.reserve(A);
  for (size_t i = 0; i < A; ++i) if (L.exists[i] && gm[i] > 0) live.push_back(i);
  const size_t M = live.size();
  const double den = (double)M + 1e-6;
  if (M == 0) return 0.0;

  const detail::BinTableF binTab(1.0, K);
  const double sc = scale / den;

  // (in float32 throughout, as RF3 runs it - its cdist and its thresholds - since its quarter-count fractions sit on
  // the bins' edges and a distance's last bit can move an atom a bin: 1 atom of 672 did on the kitchen sink in double)
  // Pre-cast coordinates to float32 once and build an exact 15.0625f 3D CSR voxel grid over finite truth atoms.
  std::vector<float> xtF(M * 3), xF(M * 3);
  std::vector<int> tokOf(M);
  std::vector<uint8_t> xtFin(M, 0);
  bool gridSafe = (M >= 64);
  for (size_t a = 0; a < M; ++a) {
    const size_t sl = live[a];
    tokOf[a] = (int)(sl / (size_t)L.dense);
    const float tx = (float)xt[sl * 3 + 0], ty = (float)xt[sl * 3 + 1], tz = (float)xt[sl * 3 + 2];
    xtF[a * 3 + 0] = tx; xtF[a * 3 + 1] = ty; xtF[a * 3 + 2] = tz;
    xF[a * 3 + 0] = (float)x[sl * 3 + 0]; xF[a * 3 + 1] = (float)x[sl * 3 + 1]; xF[a * 3 + 2] = (float)x[sl * 3 + 2];
    if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
      xtFin[a] = 1;
      if (!(std::fabs((double)tx) < 1e13 && std::fabs((double)ty) < 1e13 && std::fabs((double)tz) < 1e13)) gridSafe = false;
    }
  }

  if (!gridSafe) {
    return of3::rowsInParallel(M, [&](size_t a0, size_t a1) {
      double part = 0;
      for (size_t a = a0; a < a1; ++a) {
        int q4 = 0, cntI = 0;
        if (xtFin[a]) {
          const int ta = tokOf[a];
          const float tx = xtF[a * 3 + 0], ty = xtF[a * 3 + 1], tz = xtF[a * 3 + 2];
          const float px = xF[a * 3 + 0], py = xF[a * 3 + 1], pz = xF[a * 3 + 2];
          for (size_t b = 0; b < M; ++b) {
            if (ta == tokOf[b] || !xtFin[b]) continue;
            const float ex = tx - xtF[b * 3 + 0], ey = ty - xtF[b * 3 + 1], ez = tz - xtF[b * 3 + 2];
            const float g2 = ex * ex + ey * ey + ez * ez;
            const float dg = std::sqrt(g2);
            if (!(dg < 15.0f)) continue;
            const float fx = px - xF[b * 3 + 0], fy = py - xF[b * 3 + 1], fz = pz - xF[b * 3 + 2];
            const float del = std::fabs(dg - std::sqrt(fx * fx + fy * fy + fz * fz));
            q4 += (del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f);
            ++cntI;
          }
        }
        const double num = 0.25 * (double)q4, cnt = (double)cntI;
        const int bin = binTab((float)num / ((float)cnt + 1e-6f));
        const size_t hr = L.headRow(live[a]);
        part += of3::crossEntropy(logits + hr * K, K, bin, sc, g ? g + hr * K : nullptr);
      }
      return part;
    }) / den;
  }

  constexpr double INV_CELL = 16.0 / 241.0;  // CELL = 15.0625 A > 15.0 A
  struct Vox { int64_t cx, cy, cz; int start, count; };
  size_t hcap = 64;
  while (hcap < M * 2u + 16u) hcap <<= 1;
  const size_t hmask = hcap - 1;
  std::vector<uint32_t> htab(hcap, 0u);
  std::vector<Vox> buckets;
  buckets.reserve(M / 4 + 16);
  std::vector<int> atomBid(M, -1);

  for (size_t b = 0; b < M; ++b) {
    if (!xtFin[b]) continue;
    const int64_t cx = (int64_t)std::floor((double)xtF[b * 3 + 0] * INV_CELL);
    const int64_t cy = (int64_t)std::floor((double)xtF[b * 3 + 1] * INV_CELL);
    const int64_t cz = (int64_t)std::floor((double)xtF[b * 3 + 2] * INV_CELL);
    size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
    while (true) {
      const uint32_t slot = htab[pos];
      if (slot == 0u) {
        const int bid = (int)buckets.size();
        htab[pos] = (uint32_t)(bid + 1);
        buckets.push_back({cx, cy, cz, 0, 1});
        atomBid[b] = bid;
        break;
      }
      auto& bk = buckets[(size_t)(slot - 1u)];
      if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
        ++bk.count;
        atomBid[b] = (int)(slot - 1u);
        break;
      }
      pos = (pos + 1) & hmask;
    }
  }
  int totalFin = 0;
  for (auto& bk : buckets) { bk.start = totalFin; totalFin += bk.count; bk.count = 0; }
  std::vector<uint32_t> cellAtoms((size_t)totalFin);
  for (size_t b = 0; b < M; ++b) {
    const int bid = atomBid[b];
    if (bid >= 0) {
      auto& bk = buckets[(size_t)bid];
      cellAtoms[(size_t)(bk.start + bk.count++)] = (uint32_t)b;
    }
  }

  return of3::rowsInParallel(M, [&](size_t a0, size_t a1) {
    double part = 0;
    for (size_t a = a0; a < a1; ++a) {
      int q4 = 0, cntI = 0;
      const int bidA = atomBid[a];
      if (bidA >= 0) {
        const int ta = tokOf[a];
        const float tx = xtF[a * 3 + 0], ty = xtF[a * 3 + 1], tz = xtF[a * 3 + 2];
        const float px = xF[a * 3 + 0], py = xF[a * 3 + 1], pz = xF[a * 3 + 2];
        const int64_t cx = buckets[(size_t)bidA].cx, cy = buckets[(size_t)bidA].cy, cz = buckets[(size_t)bidA].cz;
        for (int64_t dx = -1; dx <= 1; ++dx) {
          for (int64_t dy = -1; dy <= 1; ++dy) {
            for (int64_t dz = -1; dz <= 1; ++dz) {
              const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
              size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
              while (true) {
                const uint32_t slot = htab[pos];
                if (slot == 0u) break;
                const auto& bk = buckets[(size_t)(slot - 1u)];
                if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                  const int end = bk.start + bk.count;
                  for (int p = bk.start; p < end; ++p) {
                    const uint32_t b = cellAtoms[(size_t)p];
                    if (ta == tokOf[b]) continue;
                    const float ev[3] = {tx - xtF[(size_t)b * 3 + 0], ty - xtF[(size_t)b * 3 + 1], tz - xtF[(size_t)b * 3 + 2]};
                    float g2 = 0;
                    for (int q = 0; q < 3; ++q) g2 += ev[q] * ev[q];
                    if (g2 <= 225.0f) {
                      const float dg = std::sqrt(g2);
                      if (dg < 15.0f) {
                        const float fv[3] = {px - xF[(size_t)b * 3 + 0], py - xF[(size_t)b * 3 + 1], pz - xF[(size_t)b * 3 + 2]};
                        float p2 = 0;
                        for (int q = 0; q < 3; ++q) p2 += fv[q] * fv[q];
                        const float del = std::fabs(dg - std::sqrt(p2));
                        q4 += (del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f);
                        ++cntI;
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
      }
      // Exact dyadic quarter-integer sum (0.25 * q4) has 0 rounding error in IEEE-754 double regardless of cell visit order.
      const double num = 0.25 * (double)q4, cnt = (double)cntI;
      const int bin = binTab((float)num / ((float)cnt + 1e-6f));
      const size_t hr = L.headRow(live[a]);
      part += detail::crossEntropyFast(logits + hr * K, K, bin, sc, g ? g + hr * K : nullptr);
    }
    return part;
  }) / den;
}

// experimentally resolved: logits [atoms * 2] over every real atom
template <class R> inline double resolvedLoss(const of3::Layout& L, const std::vector<double>& gm, const R* logits, double scale, double* g) {
  double cnt = 0; for (size_t i = 0; i < L.atoms(); ++i) cnt += L.exists[i];
  const double den = cnt + 1e-6;
  double sum = 0;
  for (size_t i = 0; i < L.atoms(); ++i)
    if (L.exists[i]) sum += of3::crossEntropy(logits + L.headRow(i) * 2, 2, gm[i] > 0, scale / den, g ? g + L.headRow(i) * 2 : nullptr);
  return sum / den;
}

// PDE: logits [n * n * K] over the representative atoms both resolved, the diagonal too
template <class R> inline double pdeLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)std::max(0, L.n));
  for (int i = 0; i < L.n; ++i) if (ok[i]) okIdx.push_back(i);
  const size_t M = okIdx.size();
  const double cnt = (double)M * (double)M;
  const double den = cnt + 1e-6;
  if (M == 0) return 0.0;

  const detail::BinTableD binTab(32.0, K);
  std::vector<double> repXt(M * 3), repX(M * 3);
  for (size_t u = 0; u < M; ++u) {
    const size_t s = (size_t)ri[(size_t)okIdx[u]] * 3;
    for (int q = 0; q < 3; ++q) {
      repXt[u * 3 + (size_t)q] = xt[s + (size_t)q];
      repX[u * 3 + (size_t)q] = x[s + (size_t)q];
    }
  }

  const double sc = scale / den;
  if (M < 16) {
    double sum = 0;
    for (size_t u = 0; u < M; ++u) {
      const int i = okIdx[u];
      const double txi = repXt[u * 3], tyi = repXt[u * 3 + 1], tzi = repXt[u * 3 + 2];
      const double pxi = repX[u * 3], pyi = repX[u * 3 + 1], pzi = repX[u * 3 + 2];
      for (size_t v = 0; v < M; ++v) {
        const int j = okIdx[v];
        const double ev[3] = {txi - repXt[v * 3], tyi - repXt[v * 3 + 1], tzi - repXt[v * 3 + 2]};
        const double fv[3] = {pxi - repX[v * 3], pyi - repX[v * 3 + 1], pzi - repX[v * 3 + 2]};
        double g2 = 0, p2 = 0;
        for (int q = 0; q < 3; ++q) { g2 += ev[q] * ev[q]; p2 += fv[q] * fv[q]; }
        const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
        sum += detail::crossEntropyFast(logits + ij * K, K, binTab(std::fabs(std::sqrt(g2) - std::sqrt(p2))),
                                        sc, g ? g + ij * K : nullptr);
      }
    }
    return sum / den;
  }

  std::vector<double> ceBuf(M * M);
  of3::parallelLossRows(M, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) {
      const int i = okIdx[u];
      const double txi = repXt[u * 3], tyi = repXt[u * 3 + 1], tzi = repXt[u * 3 + 2];
      const double pxi = repX[u * 3], pyi = repX[u * 3 + 1], pzi = repX[u * 3 + 2];
      double* ceRow = ceBuf.data() + u * M;
      for (size_t v = 0; v < M; ++v) {
        const int j = okIdx[v];
        const double ev[3] = {txi - repXt[v * 3], tyi - repXt[v * 3 + 1], tzi - repXt[v * 3 + 2]};
        const double fv[3] = {pxi - repX[v * 3], pyi - repX[v * 3 + 1], pzi - repX[v * 3 + 2]};
        double g2 = 0, p2 = 0;
        for (int q = 0; q < 3; ++q) { g2 += ev[q] * ev[q]; p2 += fv[q] * fv[q]; }
        const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
        ceRow[v] = detail::crossEntropyFast(logits + ij * K, K, binTab(std::fabs(std::sqrt(g2) - std::sqrt(p2))),
                                            sc, g ? g + ij * K : nullptr);
      }
    }
  });
  double sum = 0;
  for (size_t uv = 0; uv < M * M; ++uv) sum += ceBuf[uv];
  return sum / den;
}

// frames.py rigid_from_3_points (RF2's: Gram-Schmidt on C - CA and N - CA, then a turn about e3 that puts the N-CA-C
// angle at its ideal, cos -0.3616 - the protein's, for every frame, as the PAE calls it without is_na), eps 1e-4
inline void rigidFrom3(const double* N, const double* Ca, const double* C, double Rm[3][3]) {
  const double eps = 1e-4;
  double v1[3], v2[3], n1 = 0, n2 = 0;
  for (int q = 0; q < 3; ++q) { v1[q] = C[q] - Ca[q]; v2[q] = N[q] - Ca[q]; n1 += v1[q] * v1[q]; n2 += v2[q] * v2[q]; }
  n1 = std::sqrt(n1); n2 = std::sqrt(n2);
  double e1[3], u2[3], e2[3], e3[3], d = 0, nu = 0;
  for (int q = 0; q < 3; ++q) e1[q] = v1[q] / (n1 + eps);
  for (int q = 0; q < 3; ++q) d += e1[q] * v2[q];
  for (int q = 0; q < 3; ++q) { u2[q] = v2[q] - d * e1[q]; nu += u2[q] * u2[q]; }
  nu = std::sqrt(nu);
  for (int q = 0; q < 3; ++q) e2[q] = u2[q] / (nu + eps);
  e3[0] = e1[1] * e2[2] - e1[2] * e2[1]; e3[1] = e1[2] * e2[0] - e1[0] * e2[2]; e3[2] = e1[0] * e2[1] - e1[1] * e2[0];
  double cosref = 0; for (int q = 0; q < 3; ++q) cosref += e1[q] * v2[q] / (n2 + eps);
  const double costgt = -0.3616;
  const double cos2del = std::min(1.0, std::max(-1.0, cosref * costgt + std::sqrt((1 - cosref * cosref) * (1 - costgt * costgt) + eps)));
  const double cosdel = std::sqrt(0.5 * (1 + cos2del) + eps);
  const double sg = costgt - cosref > 0 ? 1.0 : costgt - cosref < 0 ? -1.0 : 0.0;
  const double sindel = sg * std::sqrt(1 - 0.5 * (1 + cos2del) + eps);
  const double B[3][3] = {{e1[0], e2[0], e3[0]}, {e1[1], e2[1], e3[1]}, {e1[2], e2[2], e3[2]}};
  const double P[3][3] = {{cosdel, -sindel, 0}, {sindel, cosdel, 0}, {0, 0, 1}};
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { Rm[i][k] = 0; for (int j = 0; j < 3; ++j) Rm[i][k] += B[i][j] * P[j][k]; }
}

// PAE: logits [n * n * K], i the frame token; token j's frame-slot-1 atom in frame i, R^T (x_j - x_mid), the error
// sqrt(|e|^2 + 1e-4) between the prediction's and the truth's; a pair counts where i's three frame atoms and j's atom
// are resolved
template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (n <= 0) return 0.0;
  // Exclude unusable frames and targets before counting pairs. A NaN error would land in bin zero.
  auto usable = [&](int a) { return detail::resolvedXYZ(a, gm, xt) && detail::finiteXYZ(x, (size_t)a); };
  std::vector<int> fiIdx, tjIdx;
  fiIdx.reserve((size_t)n);
  tjIdx.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if ((size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] &&
        usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2])) {
      fiIdx.push_back(t);
    }
    if ((size_t)t < F.ca.size() && usable(F.ca[t])) {
      tjIdx.push_back(t);
    }
  }
  const size_t Mi = fiIdx.size(), Mj = tjIdx.size();
  const double cnt = (double)Mi * (double)Mj;
  const double den = cnt + 1e-6;
  if (Mi == 0 || Mj == 0) return 0.0;

  const detail::BinTableD binTab(32.0, K);
  const double sc = scale / den;

  std::vector<double> tXp(Mj * 3), tXt(Mj * 3);
  for (size_t v = 0; v < Mj; ++v) {
    const size_t c = (size_t)F.ca[(size_t)tjIdx[v]] * 3;
    for (int q = 0; q < 3; ++q) {
      tXp[v * 3 + (size_t)q] = x[c + (size_t)q];
      tXt[v * 3 + (size_t)q] = xt[c + (size_t)q];
    }
  }

  auto evalRow = [&](size_t u, double* ceRow, double* sumPtr) {
    const int i = fiIdx[u];
    double Rp[3][3], Rt[3][3];
    rigidFrom3(&x[(size_t)F.f[i][0] * 3], &x[(size_t)F.f[i][1] * 3], &x[(size_t)F.f[i][2] * 3], Rp);
    rigidFrom3(&xt[(size_t)F.f[i][0] * 3], &xt[(size_t)F.f[i][1] * 3], &xt[(size_t)F.f[i][2] * 3], Rt);
    const size_t o = (size_t)F.f[i][1] * 3;
    const double ox0 = x[o], ox1 = x[o + 1], ox2 = x[o + 2];
    const double ot0 = xt[o], ot1 = xt[o + 1], ot2 = xt[o + 2];
    for (size_t v = 0; v < Mj; ++v) {
      const int j = tjIdx[v];
      const double dx[3] = {tXp[v * 3] - ox0, tXp[v * 3 + 1] - ox1, tXp[v * 3 + 2] - ox2};
      const double dt[3] = {tXt[v * 3] - ot0, tXt[v * 3 + 1] - ot1, tXt[v * 3 + 2] - ot2};
      double e2 = 0;
      for (int k = 0; k < 3; ++k) {
        double a = 0, b = 0;
        for (int q = 0; q < 3; ++q) { a += Rp[q][k] * dx[q]; b += Rt[q][k] * dt[q]; }
        e2 += (a - b) * (a - b);
      }
      const size_t ij = (size_t)i * (size_t)n + (size_t)j;
      const double ce = detail::crossEntropyFast(logits + ij * K, K, binTab(std::sqrt(e2 + 1e-4)), sc, g ? g + ij * K : nullptr);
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

}  // namespace rf3
