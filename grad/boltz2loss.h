// Boltz-2's training losses (jwohlwend/boltz 2.2.1, boltz/model/loss: diffusionv2.py, distogramv2.py, confidencev2.py,
// bfactor.py; the atoms and frames they read from data/tokenize/boltz2.py and data/feature/featurizerv2.py), on the
// host in float64 as of3loss.h has OpenFold3's: each value and its gradient - into the denoised positions for the
// diffusion terms (the alignment and every target detached, as there), into the logits for the cross entropies. The
// layout is the trainer's dense one ([tokens][dense] slots, of3::Layout), and the weights are the checkpoint's
// training_args (diffusion 4, distogram 0.03, confidence 0.3, B-factor 0.001).
//
// Where Boltz-2 differs from OpenFold3 (of3loss.h), by function:
//   mse                 the truth weighted-rigid-aligned onto the prediction (weights 1 + 5 DNA/RNA + 10 NONPOLYMER),
//                       sum w |x - x_gt|^2 over the resolved atoms / (3 sum w + 1e-5) - a WEIGHTED mean, where
//                       OpenFold3 divides by the atom count; no bond term (add_bond_loss false)
//   smooth_lddt_loss    the same pairs and cutoffs; the predicted distance F.pairwise_distance's (1e-6 added to each
//                       difference), the count + 1e-5
//   distogram           63 edges linspace(2, 22) - bin = how many a distance exceeds - not 64 nearest centres; the
//                       diagonal out; the distogram atom (token_to_rep_atom: CB, CA for glycine, C4 a purine, C2 a
//                       pyrimidine, C1' an unknown base, a ligand's own atom, a modified residue's FIRST atom)
//   plddt (per token)   the token's distogram atom against the R set - the CENTRE atoms (CA, C1'; a modified residue's
//                       first) of resolved polymer tokens, no ligand - cutoff by the R atom's type (15, 30 nucleotide),
//                       l != m; floor(lddt * 50) bins, the lDDT in float32 as Boltz-2 has it; a token with no pair is out
//   pde                 |d - d_gt| of the distogram atoms, both resolved, the diagonal in; floor(e * 64 / 32) bins
//   pae                 Boltz's own frames: (N, CA, C) a standard protein residue, (C1', C3', C4') a nucleotide - its
//                       centre C3', not C1' - none for UNK or a modified amino acid (its "b" its first atom), a ligand
//                       atom (its nearest resolved same-chain atom, itself, the next) in chains of >= 3 atoms; the
//                       point is each token's frame centre b; valid where the truth's frame is resolved and both
//                       structures' are not collinear (|cos| < 0.9063, both arms > 0.01 A)
//   resolved (per token) its distogram atom resolved: class 0 resolved, 1 not - the opposite of OpenFold3's order
//   bfactor             64 bins a token on its distogram atom's B-factor, 63 edges linspace(0, 100), B > 1e-5 only
// Every confidence term is a mean over its own mask (+ 1e-7), and Boltz-2's confidence is the four summed
// (alpha_pae 1). The per-token heads are read and written at slot 0 of the port's per-slot logits: the bundle tiles
// Boltz-2's one token head across the 24 slots (af3-any-model converters/boltz2.py, put_tiled), so a slot's gradient
// is the head's, and train-of3 --source sums the slots back into Boltz-2's own tensor.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include "of3loss.h"

namespace b2 {

using of3::crossEntropy;
using of3::rowsInParallel;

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

struct EdgeBinTable {
  int K = 0;
  double lo = 0.0;
  std::vector<double> edges;

  EdgeBinTable(double loVal, double hiVal, int kBins) : K(kBins), lo(loVal) {
    if (K > 2) {
      edges.resize((size_t)(K - 1));
      for (int k = 0; k < K - 1; ++k) edges[(size_t)k] = loVal + (hiVal - loVal) * k / (K - 2);
    }
  }
  inline int operator()(double v) const noexcept {
    if (K <= 1 || std::isnan(v)) return 0;
    if (K == 2) return v > lo ? 1 : 0;
    // v > edges[k] holds iff edges[k] < v, i.e., for indices [0, lower_bound(v)).
    return (int)(std::lower_bound(edges.begin(), edges.end(), v) - edges.begin());
  }
};

struct B2FrameBasis {
  double e1[3], e2[3], e3[3], o[3];

  static inline B2FrameBasis make(const std::vector<double>& x, const std::array<int, 3>& fi) noexcept {
    B2FrameBasis B{};
    double w1[3], w2[3], n1 = 0, n2 = 0;
    for (int p = 0; p < 3; ++p) {
      B.o[p] = x[(size_t)fi[1] * 3 + (size_t)p];
      w1[p] = x[(size_t)fi[0] * 3 + (size_t)p] - B.o[p];
      w2[p] = x[(size_t)fi[2] * 3 + (size_t)p] - B.o[p];
      n1 += w1[p] * w1[p];
      n2 += w2[p] * w2[p];
    }
    n1 = std::sqrt(n1) + 1e-5;
    n2 = std::sqrt(n2) + 1e-5;
    double a = 0, b = 0;
    for (int p = 0; p < 3; ++p) {
      w1[p] /= n1;
      w2[p] /= n2;
      B.e1[p] = w1[p] + w2[p];
      B.e2[p] = w2[p] - w1[p];
      a += B.e1[p] * B.e1[p];
      b += B.e2[p] * B.e2[p];
    }
    a = std::sqrt(a) + 1e-5;
    b = std::sqrt(b) + 1e-5;
    for (int p = 0; p < 3; ++p) {
      B.e1[p] /= a;
      B.e2[p] /= b;
    }
    B.e3[0] = B.e1[1] * B.e2[2] - B.e1[2] * B.e2[1];
    B.e3[1] = B.e1[2] * B.e2[0] - B.e1[0] * B.e2[2];
    B.e3[2] = B.e1[0] * B.e2[1] - B.e1[1] * B.e2[0];
    return B;
  }

  inline void apply(const std::vector<double>& x, int bj, double out[3]) const noexcept {
    const size_t j3 = (size_t)bj * 3;
    const double d0 = x[j3] - o[0], d1 = x[j3 + 1] - o[1], d2 = x[j3 + 2] - o[2];
    out[0] = e1[0] * d0 + e1[1] * d1 + e1[2] * d2;
    out[1] = e2[0] * d0 + e2[1] * d1 + e2[2] * d2;
    out[2] = e3[0] * d0 + e3[1] * d1 + e3[2] * d2;
  }
};

}  // namespace detail

// the Boltz-2 token selections over of3::Layout (from the batch's slot names, aatype - AF3's alphabet, UNK 20, an
// unknown base 30 - and its modified flags)
struct Layout {
  const of3::Layout* L = nullptr;
  int n = 0, dense = 0;
  std::vector<int> rep, center;                 // [n]: the distogram atom and the centre atom, slots
  std::vector<char> polymer;                    // [n]: not NONPOLYMER (an R-set token, where its centre is resolved)
  std::vector<std::array<int, 3>> frame;        // [n]: a polymer token's (a, b, c); with no frame, its first atom x3
  std::vector<char> hasFrame;                   // [n]: the featuriser found one (a ligand's: per structure, below)
  std::vector<int> ligandChain;                 // [n]: a ligand token's chain in `chains` (>= 3 atoms), -1 none
  std::vector<std::vector<int>> chains;         // each such chain's atom slots, in order
  bool nucleotide(int t) const { return L->nucleotide(t); }
};

inline Layout makeLayout(const of3::Layout& L, const int* names, const int* aatype, const int* isModified) {
  Layout B; B.L = &L; B.n = L.n; B.dense = L.dense;
  const int n = L.n;
  B.rep.assign((size_t)std::max(0, n), -1);
  B.center.assign((size_t)std::max(0, n), -1);
  B.polymer.assign((size_t)std::max(0, n), 0);
  B.hasFrame.assign((size_t)std::max(0, n), 0);
  B.frame.assign((size_t)std::max(0, n), {-1, -1, -1});
  B.ligandChain.assign((size_t)std::max(0, n), -1);

  detail::FlatIntMap ligAsymMap;
  ligAsymMap.init(32);
  std::vector<std::pair<int, std::vector<int>>> byAsym;

  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kCB  = detail::packLit4("CB");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC3p = detail::packLit4("C3'");
  constexpr uint32_t kC4p = detail::packLit4("C4'");
  constexpr uint32_t kC4  = detail::packLit4("C4");
  constexpr uint32_t kC2  = detail::packLit4("C2");

  for (int t = 0; t < n; ++t) {
    const int first = L.start[t];
    B.frame[t] = {first, first, first};
    if (L.ligand[t]) {
      B.rep[t] = B.center[t] = first;
      if ((byAsym.size() + 1) * 2 >= ligAsymMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((byAsym.size() + 1) * 2);
        for (size_t i = 0; i < byAsym.size(); ++i) {
          bool ins = false;
          grown.findOrInsert(byAsym[i].first, (int)i, ins);
        }
        ligAsymMap = std::move(grown);
      }
      bool ins = false;
      const int cid = ligAsymMap.findOrInsert(L.asym[t], (int)byAsym.size(), ins);
      if (ins) byAsym.push_back({L.asym[t], {}});
      if (first >= 0) byAsym[(size_t)cid].second.push_back(first);
      continue;
    }

    B.polymer[t] = 1;
    const bool modified = isModified && isModified[t] > 0;
    const int aa = aatype ? aatype[t] : -1;
    if (L.protein[t]) {
      if (modified) { B.rep[t] = B.center[t] = first; continue; }
      int ca = -1, cb = -1, nn = -1, cc = -1;
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)t * (size_t)L.dense + (size_t)k;
        if (!L.exists[i]) continue;
        int len = 0;
        const uint32_t u = detail::packSlotName4(names + i * 4, len);
        if (len == 4) continue;
        if (ca < 0 && u == kCA) ca = (int)i;
        if (cb < 0 && u == kCB) cb = (int)i;
        if (nn < 0 && u == kN) nn = (int)i;
        if (cc < 0 && u == kC) cc = (int)i;
      }
      B.center[t] = ca;
      B.rep[t] = aa == 7 ? ca : cb >= 0 ? cb : ca;
      if (aa != 20 && nn >= 0 && ca >= 0 && cc >= 0) { B.frame[t] = {nn, ca, cc}; B.hasFrame[t] = 1; }
    } else {
      int c1 = -1, c3 = -1, c4p = -1, c4 = -1, c2 = -1;
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)t * (size_t)L.dense + (size_t)k;
        if (!L.exists[i]) continue;
        int len = 0;
        const uint32_t u = detail::packSlotName4(names + i * 4, len);
        if (len == 4) continue;
        if (c1 < 0 && u == kC1p) c1 = (int)i;
        if (c3 < 0 && u == kC3p) c3 = (int)i;
        if (c4p < 0 && u == kC4p) c4p = (int)i;
        if (c4 < 0 && u == kC4) c4 = (int)i;
        if (c2 < 0 && u == kC2) c2 = (int)i;
      }
      if (modified) B.rep[t] = B.center[t] = first;
      else {
        B.center[t] = c1;
        const bool purine = aa == 22 || aa == 23 || aa == 26 || aa == 27;
        B.rep[t] = aa == 30 ? c1 : purine ? c4 : c2;
      }
      if (c1 >= 0 && c3 >= 0 && c4p >= 0) { B.frame[t] = {c1, c3, c4p}; B.hasFrame[t] = 1; }
    }
  }
  for (auto& [asym, atoms] : byAsym) {
    (void)asym;
    if (atoms.size() < 3) continue;
    const int c = (int)B.chains.size();
    B.chains.push_back(atoms);
    for (int a : atoms) B.ligandChain[(size_t)(a / L.dense)] = c;
  }
  return B;
}

inline double dist(const std::vector<double>& x, size_t a, size_t b) {     // torch.cdist's: no eps
  double d2 = 0; for (int p = 0; p < 3; ++p) { double e = x[a * 3 + p] - x[b * 3 + p]; d2 += e * e; } return std::sqrt(d2);
}

// ---------------------------------------------------------------- diffusion (AtomDiffusion.compute_loss)
struct Diffusion { double mse = 0, lddt = 0, total = 0; };
struct DiffusionWeights { double dna = 5, rna = 5, ligand = 10, sigmaData = 16, mse = 1; };
// one diffusion sample: x the denoised positions, xt/gm the truth and its resolved mask, sigma its noise level;
// total = (sigma^2 + sd^2) / (sigma sd)^2 mse + (1 - smooth lddt), and dx += d total / d x * scale. `smoothLddt` (null:
// Boltz-2's own below) computes 1 - lddt and adds its scaled gradient - of3dev::SmoothLddt on the device, whose eps
// are OpenFold3's (test-boltz2loss says by how much that moves it)

inline Diffusion diffusionLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double sigma, const DiffusionWeights& W,
                               std::vector<double>* dx, double scale = 1,
                               const std::function<double(double, std::vector<double>*)>& smoothLddt = {}) {
  const of3::Layout& L = *B.L;
  Diffusion D;
  const size_t A = L.atoms();
  const double sd = W.sigmaData;
  const double lw = (std::isfinite(sigma) && sigma > 0 && std::isfinite(sd) && sd > 0)
                        ? (sigma * sigma + sd * sd) / ((sigma * sd) * (sigma * sd))
                        : 0.0;
  std::vector<double> wa(A, 0);
  std::vector<size_t> live;
  live.reserve(A);
  double sw = 0;
  for (size_t i = 0; i < A; ++i) {
    if (!L.exists[i] || !(gm[i] > 0)) continue;
    const int tk = (int)(i / L.dense);
    wa[i] = 1 + W.dna * L.dna[tk] + W.rna * L.rna[tk] + W.ligand * L.ligand[tk];
    sw += wa[i];
    live.push_back(i);
  }
  {
    double R[3][3], tr[3];
    of3::weightedAlign(xt, x, wa, R, tr);
    const double den = 3 * sw + 1e-5;
    for (size_t i : live)
      for (int p = 0; p < 3; ++p) {
        double al = tr[p]; for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + c];
        const double e = x[i * 3 + p] - al;
        D.mse += wa[i] * e * e / den;
        if (dx) (*dx)[i * 3 + p] += scale * W.mse * lw * 2 * wa[i] * e / den;
      }
  }
  if (smoothLddt) D.lddt = smoothLddt(scale, dx);
  else {
    const size_t M = live.size();
    struct LddtTerm { size_t l, m; double e; bool hasGrad; double u[3]; };
    bool gridSafe = (M >= 64);
    std::vector<uint8_t> isNuc(M, 0), xtFin(M, 0);
    for (size_t a = 0; a < M; ++a) {
      const size_t l = live[a];
      isNuc[a] = (uint8_t)L.nucleotide((int)(l / (size_t)L.dense));
      const double tx = xt[l * 3], ty = xt[l * 3 + 1], tz = xt[l * 3 + 2];
      if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
        xtFin[a] = 1;
        if (!(std::fabs(tx) < 1e13 && std::fabs(ty) < 1e13 && std::fabs(tz) < 1e13)) gridSafe = false;
      }
    }

    auto evalPair = [&](size_t l, size_t m, double dg, LddtTerm& out) {
      out.l = l; out.m = m; out.hasGrad = false;
      double v[3], d2 = 0;
      for (int p = 0; p < 3; ++p) { v[p] = x[l * 3 + (size_t)p] - x[m * 3 + (size_t)p] + 1e-6; d2 += v[p] * v[p]; }
      const double dp = std::sqrt(d2);
      const double del = std::fabs(dg - dp);
      double e = 0, de = 0;
      for (double c : {0.5, 1.0, 2.0, 4.0}) {
        const double s = 1 / (1 + std::exp(-(c - del)));
        e += s / 4;
        de -= s * (1 - s) / 4;
      }
      out.e = e;
      // Count the pair, but take the zero subgradient of the shifted norm or absolute error at zero.
      if (dx && dp != 0 && dp != dg) {
        out.hasGrad = true;
        const double g0 = de * (dp > dg ? 1 : -1);
        for (int p = 0; p < 3; ++p) out.u[p] = -scale * g0 * v[p] / dp;
      }
    };

    if (!gridSafe) {
      std::vector<LddtTerm> terms;
      double num = 0, cnt = 0;
      for (size_t a = 0; a < M; ++a) {
        if (!xtFin[a]) continue;
        const size_t l = live[a];
        const double cut = isNuc[a] ? 30.0 : 15.0;
        for (size_t b = 0; b < M; ++b) {
          if (a == b || !xtFin[b]) continue;
          const size_t m = live[b];
          const double dg = dist(xt, l, m);
          if (!(dg < cut)) continue;
          LddtTerm lt{};
          evalPair(l, m, dg, lt);
          num += lt.e; cnt += 1;
          if (lt.hasGrad) terms.push_back(lt);
        }
      }
      const double denLddt = cnt + 1e-5;
      D.lddt = 1 - num / denLddt;
      if (dx) for (const auto& lt : terms)
        for (int p = 0; p < 3; ++p) {
          const double g = lt.u[p] / denLddt;
          (*dx)[lt.l * 3 + (size_t)p] += g; (*dx)[lt.m * 3 + (size_t)p] -= g;
        }
    } else {
      // Always use exact 15.0625 A (241/16) voxels: +-1 cells cover 15.0 A (protein/ligand) and +-2 cells cover 30.125 > 30.0 A (nucleotide).
      constexpr double invCell = 16.0 / 241.0;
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
        const size_t sl = live[b];
        const int64_t cx = (int64_t)std::floor(xt[sl * 3] * invCell);
        const int64_t cy = (int64_t)std::floor(xt[sl * 3 + 1] * invCell);
        const int64_t cz = (int64_t)std::floor(xt[sl * 3 + 2] * invCell);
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

      // Compute active neighbor terms in parallel across contiguous row chunks, sorting each row's active `b`
      // ascending so the sequential reduction visits pairs in exact lexicographic (a, b) order -> 0-ULP bit-exact!
      const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
      const int T = (int)std::min<size_t>((size_t)of3::LOSS_THREADS, std::min(hw, std::max<size_t>(M, 1)));
      std::vector<std::vector<LddtTerm>> chunkTerms((size_t)T);
      auto runChunk = [&](int t) {
        const size_t a0 = M * (size_t)t / (size_t)T;
        const size_t a1 = M * (size_t)(t + 1) / (size_t)T;
        auto& out = chunkTerms[(size_t)t];
        out.reserve((a1 - a0) * 64);
        std::vector<std::pair<uint32_t, double>> hits;
        hits.reserve(256);
        for (size_t a = a0; a < a1; ++a) {
          const int bidA = atomBid[a];
          if (bidA < 0) continue;
          const size_t l = live[a];
          const double cut = isNuc[a] ? 30.0 : 15.0;
          const double cut2 = cut * cut;
          const int64_t cx = buckets[(size_t)bidA].cx, cy = buckets[(size_t)bidA].cy, cz = buckets[(size_t)bidA].cz;
          const int64_t rad = isNuc[a] ? 2 : 1;
          hits.clear();
          for (int64_t dxi = -rad; dxi <= rad; ++dxi) {
            for (int64_t dyi = -rad; dyi <= rad; ++dyi) {
              for (int64_t dzi = -rad; dzi <= rad; ++dzi) {
                const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
                size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
                while (true) {
                  const uint32_t slot = htab[pos];
                  if (slot == 0u) break;
                  const auto& bk = buckets[(size_t)(slot - 1u)];
                  if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                    const int end = bk.start + bk.count;
                    for (int p = bk.start; p < end; ++p) {
                      const uint32_t b = cellAtoms[(size_t)p];
                      if (b == (uint32_t)a) continue;
                      const size_t m = live[b];
                      double d2 = 0;
                      for (int q = 0; q < 3; ++q) {
                        const double df = xt[l * 3 + (size_t)q] - xt[m * 3 + (size_t)q];
                        d2 += df * df;
                      }
                      if (d2 <= cut2) {
                        const double dg = std::sqrt(d2);
                        if (dg < cut) hits.push_back({b, dg});
                      }
                    }
                    break;
                  }
                  pos = (pos + 1) & hmask;
                }
              }
            }
          }
          if (hits.empty()) continue;
          std::sort(hits.begin(), hits.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
          const size_t base = out.size();
          out.resize(base + hits.size());
          for (size_t h = 0; h < hits.size(); ++h) {
            evalPair(l, live[hits[h].first], hits[h].second, out[base + h]);
          }
        }
      };
      of3::runLossParts(T, runChunk);

      double num = 0, cnt = 0;
      for (int t = 0; t < T; ++t) {
        for (const auto& lt : chunkTerms[(size_t)t]) {
          num += lt.e;
          cnt += 1;
        }
      }
      const double denLddt = cnt + 1e-5;
      D.lddt = 1 - num / denLddt;
      if (dx) {
        for (int t = 0; t < T; ++t) {
          for (const auto& lt : chunkTerms[(size_t)t]) {
            if (!lt.hasGrad) continue;
            for (int p = 0; p < 3; ++p) {
              const double g = lt.u[p] / denLddt;
              (*dx)[lt.l * 3 + (size_t)p] += g;
              (*dx)[lt.m * 3 + (size_t)p] -= g;
            }
          }
        }
      }
    }
  }
  D.total = W.mse * lw * D.mse + D.lddt;
  return D;
}

// ---------------------------------------------------------------- distogram (distogram_loss, one conformer)
inline int clampBin(double v, int K) {
  if (K <= 0) return -1;
  if (!(v >= 0.0)) return 0;
  const double f = std::floor(v);
  return f >= K - 1 ? K - 1 : (int)f;
}
inline int edgeBin(double v, double lo, double hi, int K) {      // (v > linspace(lo, hi, K - 1)).sum()
  if (K <= 1 || std::isnan(v)) return 0;
  if (K == 2) return v > lo ? 1 : 0;
  int b = 0; for (int k = 0; k < K - 1; ++k) b += v > lo + (hi - lo) * k / (K - 2);
  return b;
}

template <class R> inline double distogramLoss(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<char> ok((size_t)std::max(0, n), 0);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)std::max(0, n));
  for (int t = 0; t < n; ++t) {
    if (B.rep[t] >= 0 && gm[B.rep[t]] > 0) {
      ok[(size_t)t] = 1;
      okIdx.push_back(t);
    }
  }
  const double m = (double)okIdx.size();
  const double cnt = m > 1.0 ? m * (m - 1.0) : 0.0;
  const double den = 1e-5 + cnt;
  const double sc = scale / den;
  const detail::EdgeBinTable binTab(2.0, 22.0, K);

  // Preserve exact rowsInParallel(n, ...) row partition so floating-point row-sum reduction is 0-ULP identical.
  const double sum = rowsInParallel((size_t)std::max(0, n), [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[(size_t)i]) continue;
      const int ri = B.rep[i];
      for (int j : okIdx) {
        if (i == j) continue;
        const size_t ij = (size_t)i * (size_t)n + (size_t)j;
        part += detail::crossEntropyFast(logits + ij * K, K, binTab(dist(xt, (size_t)ri, (size_t)B.rep[j])),
                                         sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}

// ---------------------------------------------------------------- confidence (confidence_loss, token level)
// pLDDT: logits at [n * stride] (the token's at t * stride, K bins)
template <class R> inline double plddtLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, size_t stride,
                                            double scale, double* g) {
  const of3::Layout& L = *B.L;
  const int n = B.n;
  if (n <= 0) return 0.0;
  std::vector<std::pair<int, bool>> rset;
  rset.reserve((size_t)n);
  bool anyNuc = false;
  bool gridSafe = true;
  for (int t = 0; t < n; ++t) {
    if (B.polymer[t] && B.center[t] >= 0 && gm[B.center[t]] > 0) {
      const int m = B.center[t];
      const bool nuc = L.nucleotide(t);
      if (nuc) anyNuc = true;
      rset.push_back({m, nuc});
      const double tx = xt[(size_t)m * 3], ty = xt[(size_t)m * 3 + 1], tz = xt[(size_t)m * 3 + 2];
      if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
        if (!(std::fabs(tx) < 1e13 && std::fabs(ty) < 1e13 && std::fabs(tz) < 1e13)) gridSafe = false;
      }
    }
  }

  std::vector<int> bin((size_t)n, -1);
  if (!rset.empty()) {
    for (int t = 0; t < n && gridSafe; ++t) {
      const int l = B.rep[t];
      if (l >= 0 && gm[l] > 0) {
        const double tx = xt[(size_t)l * 3], ty = xt[(size_t)l * 3 + 1], tz = xt[(size_t)l * 3 + 2];
        if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
          if (!(std::fabs(tx) < 1e13 && std::fabs(ty) < 1e13 && std::fabs(tz) < 1e13)) gridSafe = false;
        }
      }
    }

    if (!gridSafe || rset.size() < 48) {
      of3::parallelLossRows((size_t)n, [&](size_t t0, size_t t1) {
        for (int t = (int)t0; t < (int)t1; ++t) {
          const int l = B.rep[t];
          if (l < 0 || !(gm[l] > 0)) continue;
          int q4 = 0, cntI = 0;
          for (auto [m, nuc] : rset) {
            if (m == l) continue;
            const double dg = dist(xt, (size_t)l, (size_t)m);
            if (!(dg < (nuc ? 30.0 : 15.0))) continue;
            const double d = std::fabs(dg - dist(x, (size_t)l, (size_t)m));
            q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
            ++cntI;
          }
          if (cntI == 0) continue;
          const double s = 0.25 * (double)q4, c = (double)cntI;
          // (in float32, as lddt_dist computes it: an lDDT on a bin edge - a quarter-sum over a small count often is -
          // lands in the bin below where float64 would put it)
          const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
          bin[(size_t)t] = clampBin((double)(lddt * (float)K), K);
        }
      });
    } else {
      // Separate 15.0625 A CSR grid for 15 A polymer R-set atoms + compact list for 30 A nucleotide R-set atoms.
      constexpr double invCell = 16.0 / 241.0;
      struct Vox { int64_t cx, cy, cz; int start, count; };
      const size_t NR = rset.size();
      size_t hcap = 64;
      while (hcap < NR * 2u + 16u) hcap <<= 1;
      const size_t hmask = hcap - 1;
      std::vector<uint32_t> htab(hcap, 0u);
      std::vector<Vox> buckets;
      buckets.reserve(NR / 2 + 16);
      std::vector<int> rBid(NR, -1);
      std::vector<int> nucR;
      if (anyNuc) nucR.reserve(NR);

      for (size_t r = 0; r < NR; ++r) {
        const int m = rset[r].first;
        const double tx = xt[(size_t)m * 3], ty = xt[(size_t)m * 3 + 1], tz = xt[(size_t)m * 3 + 2];
        if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) continue;
        if (rset[r].second) {
          nucR.push_back(m);
          continue;
        }
        const int64_t cx = (int64_t)std::floor(tx * invCell);
        const int64_t cy = (int64_t)std::floor(ty * invCell);
        const int64_t cz = (int64_t)std::floor(tz * invCell);
        size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int bid = (int)buckets.size();
            htab[pos] = (uint32_t)(bid + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            rBid[r] = bid;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
            ++bk.count;
            rBid[r] = (int)(slot - 1u);
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
      int totalFin = 0;
      for (auto& bk : buckets) { bk.start = totalFin; totalFin += bk.count; bk.count = 0; }
      std::vector<int> cellR((size_t)totalFin);
      for (size_t r = 0; r < NR; ++r) {
        if (rBid[r] >= 0) {
          auto& bk = buckets[(size_t)rBid[r]];
          cellR[(size_t)(bk.start + bk.count++)] = rset[r].first;
        }
      }

      of3::parallelLossRows((size_t)n, [&](size_t t0, size_t t1) {
        for (int t = (int)t0; t < (int)t1; ++t) {
          const int l = B.rep[t];
          if (l < 0 || !(gm[l] > 0)) continue;
          const double tx = xt[(size_t)l * 3], ty = xt[(size_t)l * 3 + 1], tz = xt[(size_t)l * 3 + 2];
          if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) continue;
          const int64_t cx = (int64_t)std::floor(tx * invCell);
          const int64_t cy = (int64_t)std::floor(ty * invCell);
          const int64_t cz = (int64_t)std::floor(tz * invCell);
          int q4 = 0, cntI = 0;
          if (!cellR.empty()) {
            for (int64_t dxi = -1; dxi <= 1; ++dxi) {
              for (int64_t dyi = -1; dyi <= 1; ++dyi) {
                for (int64_t dzi = -1; dzi <= 1; ++dzi) {
                  const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
                  size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
                  while (true) {
                    const uint32_t slot = htab[pos];
                    if (slot == 0u) break;
                    const auto& bk = buckets[(size_t)(slot - 1u)];
                    if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                      const int end = bk.start + bk.count;
                      for (int p = bk.start; p < end; ++p) {
                        const int m = cellR[(size_t)p];
                        if (m == l) continue;
                        const double dg = dist(xt, (size_t)l, (size_t)m);
                        if (!(dg < 15.0)) continue;
                        const double d = std::fabs(dg - dist(x, (size_t)l, (size_t)m));
                        q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
                        ++cntI;
                      }
                      break;
                    }
                    pos = (pos + 1) & hmask;
                  }
                }
              }
            }
          }
          for (int m : nucR) {
            if (m == l) continue;
            const double dg = dist(xt, (size_t)l, (size_t)m);
            if (!(dg < 30.0)) continue;
            const double d = std::fabs(dg - dist(x, (size_t)l, (size_t)m));
            q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
            ++cntI;
          }
          if (cntI == 0) continue;
          const double s = 0.25 * (double)q4, c = (double)cntI;
          const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
          bin[(size_t)t] = clampBin((double)(lddt * (float)K), K);
        }
      });
    }
  }

  double cnt = 0;
  for (int t = 0; t < n; ++t) if (bin[(size_t)t] >= 0) cnt += 1;
  const double den = 1e-7 + cnt;
  const double sc = scale / den;
  double sum = 0;
  for (int t = 0; t < n; ++t) {
    if (bin[(size_t)t] >= 0) {
      sum += detail::crossEntropyFast(logits + (size_t)t * stride, K, bin[(size_t)t], sc,
                                      g ? g + (size_t)t * stride : nullptr);
    }
  }
  return sum / den;
}

inline int errBin(double e, int K) {
  if (K <= 1) return 0;
  if (!(e >= 0)) return K - 1;
  const double scaled = e * K / 32.0;
  if (!std::isfinite(scaled) || scaled >= K - 1) return K - 1;
  return std::max(0, (int)std::floor(scaled));
}

// PDE: logits [n * n * K]
template <class R> inline double pdeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<char> ok((size_t)std::max(0, n), 0);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)std::max(0, n));
  for (int t = 0; t < n; ++t) {
    if (B.rep[t] >= 0 && gm[B.rep[t]] > 0) {
      ok[(size_t)t] = 1;
      okIdx.push_back(t);
    }
  }
  const double cnt = (double)okIdx.size() * (double)okIdx.size();
  const double den = 1e-7 + cnt;
  const double sc = scale / den;
  const double sum = rowsInParallel((size_t)std::max(0, n), [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[(size_t)i]) continue;
      const size_t ri = (size_t)B.rep[i];
      for (int j : okIdx) {
        const size_t rj = (size_t)B.rep[j];
        const double e = std::fabs(dist(xt, ri, rj) - dist(x, ri, rj));
        const size_t ij = (size_t)i * (size_t)n + (size_t)j;
        part += detail::crossEntropyFast(logits + ij * K, K, errBin(e, K), sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}

// compute_collinear_mask: the arms b - a and b - c
inline bool notCollinear(const std::vector<double>& x, const std::array<int, 3>& f) {
  if (f[0] < 0 || f[1] < 0 || f[2] < 0) return false;
  double v1[3], v2[3], n1 = 0, n2 = 0;
  for (int p = 0; p < 3; ++p) { v1[p] = x[f[1] * 3 + p] - x[f[0] * 3 + p]; v2[p] = x[f[1] * 3 + p] - x[f[2] * 3 + p]; n1 += v1[p] * v1[p]; n2 += v2[p] * v2[p]; }
  n1 = std::sqrt(n1); n2 = std::sqrt(n2);
  double c = 0; for (int p = 0; p < 3; ++p) c += v1[p] / (n1 + 1e-6) * v2[p] / (n2 + 1e-6);
  return std::fabs(c) < 0.9063 && n1 > 1e-2 && n2 > 1e-2;
}
// a structure's frames (compute_frame_pred): the polymer frames as found, each ligand atom's from its chain - its
// nearest atom, itself, the next, the distances +inf where either atom is unresolved in the truth (`gm`), ties in order.
// 🔴 AN UNRESOLVED LIGAND ATOM HAS NO FRAME HERE AND IS ITS OWN CENTRE. In Boltz-2 its row is all +inf, so its
// "nearest" atoms - and its centre b, which other tokens' PAE is measured to - are whatever order an argsort of equal
// values returns (numpy's in the featuriser, torch's in the loss), and can be three resolved atoms elsewhere in the
// chain: a frame for an atom that is not there. Its own unresolved atom as b masks it out as a point too, which is
// what every other unresolved token gets.

inline void frames(const Layout& B, const std::vector<double>& x, const std::vector<double>& gm,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& collinearOk) {
  const int n = B.n;
  f = B.frame;
  auto finiteXYZ = [&](int a) {
    return std::isfinite(x[(size_t)a * 3]) && std::isfinite(x[(size_t)a * 3 + 1]) && std::isfinite(x[(size_t)a * 3 + 2]);
  };
  for (const auto& atoms : B.chains) {
    const size_t k = atoms.size();
    if (k < 3) continue;
    for (size_t r = 0; r < k; ++r) {
      if (!(gm[atoms[r]] > 0) || !finiteXYZ(atoms[r])) {
        f[atoms[r] / B.dense] = {atoms[r], atoms[r], atoms[r]};
        continue;
      }
      // O(k) top-2 distinct-neighbour selection with index tie-break matching std::stable_sort on (ds, s).
      std::pair<double, int> top0{INFINITY, INT32_MAX}, top1 = top0;
      for (size_t s = 0; s < k; ++s) {
        if (s == r) continue;
        double ds = INFINITY;
        if (gm[atoms[s]] > 0 && finiteXYZ(atoms[s])) {
          const double v = dist(x, (size_t)atoms[r], (size_t)atoms[s]);
          if (std::isfinite(v)) ds = v;
        }
        const std::pair<double, int> cur{ds, (int)s};
        if (cur < top0) { top1 = top0; top0 = cur; }
        else if (cur < top1) { top1 = cur; }
      }
      f[atoms[r] / B.dense] = {atoms[(size_t)top0.second], atoms[r], atoms[(size_t)top1.second]};
    }
  }
  collinearOk.assign((size_t)std::max(0, n), 0);
  for (int t = 0; t < n; ++t) collinearOk[(size_t)t] = notCollinear(x, f[(size_t)t]);
}

// express_coordinate_in_frame: b_j - b_i in frame i's basis
inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& fi, int bj, double out[3]) {
  if (fi[0] < 0 || fi[1] < 0 || fi[2] < 0 || bj < 0) { out[0] = out[1] = out[2] = 0; return; }
  const auto basis = detail::B2FrameBasis::make(x, fi);
  basis.apply(x, bj, out);
}

// PAE: logits [n * n * K], i the frame token
template <class R> inline double paeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> cp, cg;
  frames(B, x, gm, fp, cp); frames(B, xt, gm, fg, cg);
  std::vector<char> rowOk((size_t)std::max(0, n), 0);
  std::vector<int> tjIdx;
  tjIdx.reserve((size_t)std::max(0, n));
  int nRowOk = 0;
  for (int t = 0; t < n; ++t) {
    const bool found = B.L->ligand[t] ? B.ligandChain[t] >= 0 : B.hasFrame[t];
    const bool valid = fg[t][0] >= 0 && fg[t][1] >= 0 && fg[t][2] >= 0 && fp[t][0] >= 0 && fp[t][1] >= 0 && fp[t][2] >= 0;
    const bool fOk = found && valid && gm[fg[t][0]] > 0 && gm[fg[t][1]] > 0 && gm[fg[t][2]] > 0 && cg[t];
    rowOk[(size_t)t] = fOk && cg[t] && cp[t];
    if (rowOk[(size_t)t]) ++nRowOk;
    if (fg[t][1] >= 0 && fp[t][1] >= 0 && gm[fg[t][1]] > 0) tjIdx.push_back(t);
  }
  const double cnt = (double)nRowOk * (double)tjIdx.size();
  const double den = 1e-7 + cnt;
  const double sc = scale / den;
  const double sum = rowsInParallel((size_t)std::max(0, n), [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!rowOk[(size_t)i]) continue;
      // Hoist frame i's orthonormal bases once per row instead of recomputing 4 sqrts + 12 divs per target j.
      const auto bg = detail::B2FrameBasis::make(xt, fg[(size_t)i]);
      const auto bp = detail::B2FrameBasis::make(x, fp[(size_t)i]);
      for (int j : tjIdx) {
        double a[3], b[3];
        bg.apply(xt, fg[(size_t)j][1], a);
        bp.apply(x, fp[(size_t)j][1], b);
        const double e = std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]) + 1e-8);
        const size_t ij = (size_t)i * (size_t)n + (size_t)j;
        part += detail::crossEntropyFast(logits + ij * K, K, errBin(e, K), sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}
// resolved: logits at [n * stride] (2 a token), class 0 where its distogram atom is resolved

template <class R> inline double resolvedLoss(const Layout& B, const std::vector<double>& gm, const R* logits, size_t stride,
                                               double scale, double* g) {
  const double den = 1e-7 + B.n;
  const double sc = scale / den;
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    const bool res = B.rep[t] >= 0 && gm[B.rep[t]] > 0;
    sum += detail::crossEntropyFast(logits + (size_t)t * stride, 2, res ? 0 : 1, sc, g ? g + (size_t)t * stride : nullptr);
  }
  return sum / den;
}

// ---------------------------------------------------------------- B-factor (bfactor_loss_fn)
// logits [n * K]; bf the per-slot B-factors
template <class R> inline double bfactorLoss(const Layout& B, const std::vector<double>& bf, const R* logits, int K, double scale,
                                              double* g) {
  double cnt = 0;
  for (int t = 0; t < B.n; ++t) cnt += B.rep[t] >= 0 && bf[B.rep[t]] > 1e-5;
  const double den = 1e-5 + cnt;
  const double sc = scale / den;
  const detail::EdgeBinTable binTab(0.0, 100.0, K);
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    if (!(B.rep[t] >= 0 && bf[B.rep[t]] > 1e-5)) continue;
    sum += detail::crossEntropyFast(logits + (size_t)t * K, K, binTab(bf[B.rep[t]]), sc, g ? g + (size_t)t * K : nullptr);
  }
  return sum / den;
}

}  // namespace b2
