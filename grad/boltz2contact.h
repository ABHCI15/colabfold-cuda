// Boltz-2's training-time pocket and contact conditioning: which constraints an example is conditioned on, decided per
// example after the crop (process_token_features in src/boltz/data/feature/featurizerv2_train.py of jwohlwend/boltz's cp
// branch, the "Pocket conditioned feature" and "Contact conditioning feature" blocks), and what the featuriser makes of
// it - contact_conditioning, a class per token pair (const.contact_conditioning_info: UNSPECIFIED 0, UNSELECTED 1,
// POCKET>BINDER 2, BINDER>POCKET 3, CONTACT 4), and contact_threshold, the pocket's cutoff on its pairs.
//
// Pocket (while random() < pocketProp): a binder chain drawn without replacement from the crop's ligand chains (all its
// chains if it has none, unless onlyLigandBinderPocket), a cutoff from 1/d on [cutoffMin, cutoffMax], and the pocket the
// resolved polymer tokens of other chains with a present atom within the cutoff of a present binder atom (float32
// distances, as numpy's norm on Boltz's float32 coordinates) - a geometric (p, at least 2) subset of it when
// geometricP > 0. Binder x pocket pairs BINDER>POCKET, pocket x binder POCKET>BINDER, both at the cutoff.
// Contact (while random() < contactProp): a cutoff, then with two or more chains (protein chains, if onlyPPContact) one
// chain, one other chain that touches it within the cutoff, and one token pair of the two that does (scipy's cdist:
// float64); with one chain (and not onlyPPContact) a pair within it more than 8 residues apart. CONTACT both ways - and
// Boltz sets NO threshold on a contact pair: it keeps 0 (or a pocket's cutoff it overwrote).
// Nothing chosen: every pair UNSPECIFIED (what the trunk embedder adds today). Held to the cp branch's own function by
// test-boltz2contact + boltz2_contact_oracle.py, which replays its random draws.
//
// Defaults are scripts/train/configs/structurev2.yaml's (train and val 0.15 / 0.15, cutoffs 4-20, geometric p 0.3; the
// validation set sets onlyLigandBinderPocket and onlyPPContact). No padding: a padded pair (Boltz's pad_dim, a one-hot of
// zeros) is class -1 in the module (boltz2contact.cuh) should a caller pad.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace b2contact {

enum { UNSPECIFIED = 0, UNSELECTED = 1, POCKET_BINDER = 2, BINDER_POCKET = 3, CONTACT = 4, CLASSES = 5 };
enum { PROTEIN = 0, DNA = 1, RNA = 2, NONPOLYMER = 3 };   // const.chain_type_ids

// a token as the featuriser reads it: chain, residue index, molecule type, resolved (its centre atom present), and its
// PRESENT atoms' coordinates in float32 (Boltz's atoms["coords"][is_present])
struct Token { int asym, res, mol; bool resolved; std::vector<std::array<float, 3>> atoms; };

// the trainer's layout (as boltz2crop.h's entry): [n] chain, residue index and molecule type, each token's centre slot
// (-1 none) and its existing slots, the truth [n*dense*3] and its resolved mask by slot
inline std::vector<Token> tokens(int n, int dense, const int* asym, const int* res, const int* mol, const std::vector<int>& center,
                                 const std::vector<char>& exists, const std::vector<double>& xt, const std::vector<double>& gm) {
  if (n < 0 || dense < 0) throw std::invalid_argument("b2contact::tokens: negative n or dense");
  const size_t total = (size_t)n * (size_t)dense;
  if (n > 0 && (!asym || !res || !mol)) throw std::invalid_argument("b2contact::tokens: null token metadata");
  if (center.size() < (size_t)n || exists.size() < total || gm.size() < total || xt.size() < total * 3)
    throw std::invalid_argument("b2contact::tokens: truncated input buffers");
  std::vector<Token> T(n);
  for (int t = 0; t < n; ++t) {
    Token& k = T[t];
    k.asym = asym[t]; k.res = res[t]; k.mol = mol[t];
    if (center[t] >= (int)gm.size()) throw std::out_of_range("b2contact::tokens: center index out of range");
    k.resolved = center[t] >= 0 && gm[center[t]] > 0;
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * dense + s;
      if (exists[i] && gm[i] > 0) k.atoms.push_back({(float)xt[i * 3], (float)xt[i * 3 + 1], (float)xt[i * 3 + 2]});
    }
  }
  return T;
}

struct Options {
  double pocketProp = 0.15, contactProp = 0.15, cutoffMin = 4.0, cutoffMax = 20.0, geometricP = 0.3;
  bool onlyLigandBinderPocket = false, onlyPPContact = false;
};

// The draws, as numpy's RandomState makes them (trainingv2.py hands the featuriser np.random):
struct Rng {
  std::function<double()> random;                           // random.random(), and sample_d's random.random(1)[0]
  std::function<int(int)> pick;                             // random.choice(a) of a length-n array, random.randint(n)
  std::function<long(double)> geometric;                    // random.geometric(p): trials to the first success, >= 1
  std::function<std::vector<int>(int, int)> sample;         // random.choice(n-array, size=k, replace=False): k indices
};
// the same draws from a C++ engine, for the trainer (not numpy's stream: only its distributions)
inline Rng engineRng(std::mt19937_64& g) {
  Rng r;
  r.random = [&g] { return std::uniform_real_distribution<double>(0, 1)(g); };
  r.pick = [&g](int n) {
    if (n <= 0) throw std::invalid_argument("b2contact::engineRng: pick requires n > 0");
    return std::uniform_int_distribution<int>(0, n - 1)(g);
  };
  r.geometric = [&g](double p) -> long {
    if (!std::isfinite(p) || p <= 0.0 || p > 1.0)
      throw std::invalid_argument("b2contact::engineRng: geometric p must be in (0, 1]");
    if (p == 1.0) return 1L;  // numpy.random.geometric(1.0) == 1; std::geometric_distribution requires p < 1
    const long draws = std::geometric_distribution<long>(p)(g);
    return draws >= std::numeric_limits<long>::max() ? std::numeric_limits<long>::max() : draws + 1;
  };
  r.sample = [&g](int n, int k) {
    if (n < 0 || k < 0 || k > n) throw std::invalid_argument("b2contact::engineRng: invalid sample(n, k)");
    std::vector<int> a(n); for (int i = 0; i < n; ++i) a[i] = i;
    for (int i = 0; i < k; ++i) std::swap(a[i], a[std::uniform_int_distribution<int>(i, n - 1)(g)]);
    a.resize(k); return a;
  };
  return r;
}

struct Conditioning {
  int n = 0;
  std::vector<int> cls;      // [n*n] the class, row-major (i, j)
  std::vector<float> thr;    // [n*n] contact_threshold, Angstrom (float32, as the featuriser's .float())
  bool conditioned() const { for (int c : cls) if (c != UNSPECIFIED) return true; return false; }
};

// numpy's float32 norm: the difference, squares and their sum ((a + b) + c) in float32, then a float32 sqrt
inline float dist32(const std::array<float, 3>& p, const std::array<float, 3>& q) {
  const float a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2];
  const float aa = a * a, bb = b * b, cc = c * c;
  const float s = (aa + bb) + cc;
  return std::sqrt(s);
}
// scipy's cdist: float64
inline double dist64(const std::array<float, 3>& p, const std::array<float, 3>& q) {
  double s = 0; for (int k = 0; k < 3; ++k) { const double d = (double)p[k] - (double)q[k]; s += d * d; }
  return std::sqrt(s);
}
// np.min(cdist(A, B)) < cutoff; an empty side is np.min of a zero-size array, which raises
inline bool within64(const std::vector<std::array<float, 3>>& A, const std::vector<std::array<float, 3>>& B, double cutoff) {
  if (A.empty() || B.empty()) throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");
  double m = INFINITY;
  for (const auto& a : A) for (const auto& b : B) {
    const double d = dist64(a, b);
    if (std::isnan(d)) return false;  // match numpy np.min NaN propagation (NaN < cutoff is false)
    if (d < m) m = d;
  }
  return m < cutoff;
}

inline std::vector<int> uniqueAsym(const std::vector<Token>& T, int mol = -1) {
  std::vector<int> u; for (const auto& t : T) if (mol < 0 || t.mol == mol) u.push_back(t.asym);
  std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end()); return u;
}
inline std::vector<std::array<float, 3>> chainAtoms(const std::vector<Token>& T, int asym) {
  std::vector<std::array<float, 3>> x;
  for (const auto& t : T) if (t.asym == asym) x.insert(x.end(), t.atoms.begin(), t.atoms.end());
  return x;
}

namespace detail {

struct BoxF32 {
  float lo[3] = {INFINITY, INFINITY, INFINITY};
  float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
};

struct BoxF64 {
  double lo[3] = {INFINITY, INFINITY, INFINITY};
  double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  double mid[3] = {0.0, 0.0, 0.0};
  double rad = 0.0;  // max L_inf radius around mid over all atoms
};

// IEEE-754 exact comparison `boxLowerBound32(A, B) < cutoff` avoiding float32 sqrt outside a 1e-5 relative band.
inline bool boxWithin32(const BoxF32& A, const BoxF32& B, double cutoff, float c2Lo, float c2Hi) {
  const float dx = std::max(0.0f, std::max(A.lo[0] - B.hi[0], B.lo[0] - A.hi[0]));
  const float dy = std::max(0.0f, std::max(A.lo[1] - B.hi[1], B.lo[1] - A.hi[1]));
  const float dz = std::max(0.0f, std::max(A.lo[2] - B.hi[2], B.lo[2] - A.hi[2]));
  const float s = ((dx * dx) + (dy * dy)) + (dz * dz);
  if (s > c2Hi) return false;
  if (s < c2Lo) return true;
  return (double)std::sqrt(s) < cutoff;
}

inline bool atomWithin32(const std::array<float, 3>& p, const std::array<float, 3>& q,
                         double cutoff, float c2Lo, float c2Hi) {
  const float a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2];
  const float s = ((a * a) + (b * b)) + (c * c);
  if (s > c2Hi) return false;
  if (s < c2Lo) return true;
  return (double)std::sqrt(s) < cutoff;
}

// IEEE-754 exact comparison `boxLowerBound64(A, B) < cutoff` avoiding float64 sqrt outside a 1e-13 relative band.
inline bool boxWithin64(const BoxF64& A, const BoxF64& B, double cutoff, double c2Lo, double c2Hi) {
  double s = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double d = std::max(0.0, std::max(A.lo[k] - B.hi[k], B.lo[k] - A.hi[k]));
    s += d * d;
  }
  if (s > c2Hi) return false;
  if (s < c2Lo) return true;
  return std::sqrt(s) < cutoff;
}

// Exact fast equivalent of within64(A, B, cutoff) when both A and B are non-empty and all-finite (no NaN possible).
inline bool within64Finite(const std::vector<std::array<float, 3>>& A,
                           const std::vector<std::array<float, 3>>& B,
                           double cutoff, double c2Lo, double c2Hi) {
  for (const auto& a : A) {
    for (const auto& b : B) {
      const double d0 = (double)a[0] - (double)b[0];
      const double d1 = (double)a[1] - (double)b[1];
      const double d2 = (double)a[2] - (double)b[2];
      const double s = (d0 * d0 + d1 * d1) + d2 * d2;
      if (s > c2Hi) continue;
      if (s < c2Lo || std::sqrt(s) < cutoff) return true;
    }
  }
  return false;
}

// Spatial hash grid over token midpoints with inflated cell size H > cutoff + 2 * maxRad, guaranteeing
// that any touching token pair lies within the 3x3x3 neighbor cells with zero false negatives.
struct TokenVoxelGrid {
  double origin[3] = {0.0, 0.0, 0.0};
  double invH = 0.0;
  double maxR = 0.0;
  bool valid = false;
  size_t mask = 0;
  std::vector<uint64_t> slotKey;
  std::vector<int> slotHead;
  std::vector<int> nextTok;
  std::vector<int> nodeTok;

  static uint64_t packCell(int ix, int iy, int iz) {
    return ((uint64_t)(uint32_t)ix * 73856093ULL) ^
           ((uint64_t)(uint32_t)iy * 19349663ULL) ^
           ((uint64_t)(uint32_t)iz * 83492791ULL);
  }
  static uint64_t exactCellKey(int ix, int iy, int iz) {
    // 21 bits signed per axis (valid up to +-1,000,000 cells; guarded by span check below)
    const uint64_t ux = (uint64_t)(uint32_t)(ix + (1 << 20)) & 0x1FFFFFULL;
    const uint64_t uy = (uint64_t)(uint32_t)(iy + (1 << 20)) & 0x1FFFFFULL;
    const uint64_t uz = (uint64_t)(uint32_t)(iz + (1 << 20)) & 0x1FFFFFULL;
    return (ux << 42) | (uy << 21) | uz;
  }

  void build(const std::vector<int>& tokIds, const std::vector<BoxF64>& boxes, double cutoff) {
    valid = false;
    if (tokIds.size() < 24 || !(cutoff > 0.0) || !std::isfinite(cutoff)) return;
    double lo[3] = {INFINITY, INFINITY, INFINITY};
    double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    double maxR = 0.0;
    for (int t : tokIds) {
      const BoxF64& b = boxes[t];
      for (int k = 0; k < 3; ++k) {
        if (b.mid[k] < lo[k]) lo[k] = b.mid[k];
        if (b.mid[k] > hi[k]) hi[k] = b.mid[k];
      }
      if (b.rad > maxR) maxR = b.rad;
    }
    this->maxR = maxR;
    const double H = (cutoff + 2.0 * maxR) * (1.0 + 1e-9) + 1e-6;
    if (!(H > 1e-6) || !std::isfinite(H)) return;
    for (int k = 0; k < 3; ++k) {
      const double span = hi[k] - lo[k];
      if (!std::isfinite(span) || !(span <= 500000.0 * H)) return;
      origin[k] = lo[k];
    }
    invH = 1.0 / H;
    if (!std::isfinite(invH) || !(invH > 0.0)) return;

    size_t cap = 32;
    while (cap < tokIds.size() * 2 + 16) cap <<= 1;
    mask = cap - 1;
    slotKey.assign(cap, 0);
    slotHead.assign(cap, -1);
    nextTok.resize(tokIds.size());
    nodeTok.resize(tokIds.size());

    for (size_t idx = 0; idx < tokIds.size(); ++idx) {
      const int t = tokIds[idx];
      const BoxF64& b = boxes[t];
      const int ix = (int)std::floor((b.mid[0] - origin[0]) * invH);
      const int iy = (int)std::floor((b.mid[1] - origin[1]) * invH);
      const int iz = (int)std::floor((b.mid[2] - origin[2]) * invH);
      const uint64_t key = exactCellKey(ix, iy, iz);
      size_t s = (size_t)packCell(ix, iy, iz) & mask;
      while (slotHead[s] >= 0 && slotKey[s] != key) s = (s + 1) & mask;
      slotKey[s] = key;
      nodeTok[idx] = t;
      nextTok[idx] = slotHead[s];
      slotHead[s] = (int)idx;
    }
    valid = true;
  }

  template <typename Fn>
  bool queryBox(const BoxF64& qbox, Fn&& visit) const {
    if (qbox.rad > maxR) {
      for (int t : nodeTok) {
        if (!visit(t)) return false;
      }
      return true;
    }
    const double* mid = qbox.mid;
    for (int k = 0; k < 3; ++k) {
      const double rel = (mid[k] - origin[k]) * invH;
      if (!std::isfinite(rel) || rel < -2.0 || rel > 500002.0) return true;
    }
    const int cx = (int)std::floor((mid[0] - origin[0]) * invH);
    const int cy = (int)std::floor((mid[1] - origin[1]) * invH);
    const int cz = (int)std::floor((mid[2] - origin[2]) * invH);
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const int ix = cx + dx, iy = cy + dy, iz = cz + dz;
          const uint64_t key = exactCellKey(ix, iy, iz);
          size_t s = (size_t)packCell(ix, iy, iz) & mask;
          while (slotHead[s] >= 0) {
            if (slotKey[s] == key) {
              for (int node = slotHead[s]; node >= 0; node = nextTok[node]) {
                if (!visit(nodeTok[node])) return false;
              }
              break;
            }
            s = (s + 1) & mask;
          }
        }
      }
    }
    return true;
  }
};

struct SampleAccel {
  int n = 0;
  std::vector<char> tokFinite;
  std::vector<BoxF32> tokBox32;
  std::vector<BoxF64> tokBox64;

  std::vector<int> allAsyms;
  std::vector<std::vector<int>> chainToks;       // chainIdx -> all token indices in ascending order
  std::vector<std::vector<int>> chainNonEmpty;   // chainIdx -> non-empty token indices in ascending order
  std::vector<size_t> chainAtomCount;
  std::vector<char> chainAllFinite;
  std::vector<BoxF32> chainBox32;
  std::vector<BoxF64> chainBox64;

  int findChainIdx(int asym) const {
    auto it = std::lower_bound(allAsyms.begin(), allAsyms.end(), asym);
    return (it != allAsyms.end() && *it == asym) ? (int)(it - allAsyms.begin()) : -1;
  }

  void init(const std::vector<Token>& T) {
    n = (int)T.size();
    tokFinite.assign((size_t)n, 1);
    tokBox32.resize((size_t)n);
    tokBox64.resize((size_t)n);

    allAsyms.reserve((size_t)n);
    for (int i = 0; i < n; ++i) allAsyms.push_back(T[i].asym);
    std::sort(allAsyms.begin(), allAsyms.end());
    allAsyms.erase(std::unique(allAsyms.begin(), allAsyms.end()), allAsyms.end());

    const size_t C = allAsyms.size();
    chainToks.assign(C, {});
    chainNonEmpty.assign(C, {});
    chainAtomCount.assign(C, 0);
    chainAllFinite.assign(C, 1);
    chainBox32.assign(C, BoxF32{});
    chainBox64.assign(C, BoxF64{});

    for (int i = 0; i < n; ++i) {
      const Token& t = T[i];
      const int ci = findChainIdx(t.asym);
      chainToks[ci].push_back(i);
      if (t.atoms.empty()) continue;
      chainNonEmpty[ci].push_back(i);
      chainAtomCount[ci] += t.atoms.size();

      BoxF32 b32;
      BoxF64 b64;
      bool fin = true;
      for (const auto& a : t.atoms) {
        if (!std::isfinite(a[0]) || !std::isfinite(a[1]) || !std::isfinite(a[2])) {
          fin = false;
          break;
        }
        for (int k = 0; k < 3; ++k) {
          if (a[k] < b32.lo[k]) b32.lo[k] = a[k];
          if (a[k] > b32.hi[k]) b32.hi[k] = a[k];
          const double d = (double)a[k];
          if (d < b64.lo[k]) b64.lo[k] = d;
          if (d > b64.hi[k]) b64.hi[k] = d;
        }
      }
      tokFinite[i] = fin ? 1 : 0;
      if (!fin) {
        chainAllFinite[ci] = 0;
        continue;
      }
      for (int k = 0; k < 3; ++k) b64.mid[k] = 0.5 * (b64.lo[k] + b64.hi[k]);
      double r = 0.0;
      for (const auto& a : t.atoms) {
        for (int k = 0; k < 3; ++k) {
          const double d = std::fabs((double)a[k] - b64.mid[k]);
          if (d > r) r = d;
        }
      }
      b64.rad = r;
      tokBox32[i] = b32;
      tokBox64[i] = b64;

      BoxF32& cb32 = chainBox32[ci];
      BoxF64& cb64 = chainBox64[ci];
      for (int k = 0; k < 3; ++k) {
        if (b32.lo[k] < cb32.lo[k]) cb32.lo[k] = b32.lo[k];
        if (b32.hi[k] > cb32.hi[k]) cb32.hi[k] = b32.hi[k];
        if (b64.lo[k] < cb64.lo[k]) cb64.lo[k] = b64.lo[k];
        if (b64.hi[k] > cb64.hi[k]) cb64.hi[k] = b64.hi[k];
      }
    }
  }
};

}  // namespace detail

// The conditioning for one (cropped) example. Throws where Boltz raises.
inline Conditioning sample(const std::vector<Token>& T, const Options& o, const Rng& r) {
  if (!std::isfinite(o.pocketProp) || o.pocketProp < 0.0 || o.pocketProp > 1.0)
    throw std::invalid_argument("b2contact::sample: pocketProp must be in [0, 1]");
  if (!std::isfinite(o.contactProp) || o.contactProp < 0.0 || o.contactProp >= 1.0)
    throw std::invalid_argument("b2contact::sample: contactProp must be in [0, 1)");
  if (!std::isfinite(o.cutoffMin) || !std::isfinite(o.cutoffMax) || o.cutoffMin <= 0.0 || o.cutoffMax < o.cutoffMin)
    throw std::invalid_argument("b2contact::sample: invalid cutoff range");
  if (!std::isfinite(o.geometricP) || o.geometricP < 0.0 || o.geometricP > 1.0)
    throw std::invalid_argument("b2contact::sample: geometricP must be in [0, 1]");

  const int n = (int)T.size();
  Conditioning C;
  C.n = n;
  bool any = false;
  auto ensureBuffers = [&] {
    if (C.cls.empty() && n > 0) {
      C.cls.assign((size_t)n * n, (int)UNSELECTED);
      C.thr.assign((size_t)n * n, 0.0f);
    }
  };

  detail::SampleAccel acc;
  bool accReady = false;
  auto getAcc = [&]() -> const detail::SampleAccel& {
    if (!accReady) {
      acc.init(T);
      accReady = true;
    }
    return acc;
  };

  auto sampleD = [&] { return o.cutoffMin * std::pow(o.cutoffMax / o.cutoffMin, r.random()); };

  if (o.pocketProp > 0) {
    std::vector<int> binders = uniqueAsym(T, NONPOLYMER);
    if (binders.empty() && !o.onlyLigandBinderPocket) binders = uniqueAsym(T);
    while (r.random() < o.pocketProp) {
      if (binders.empty()) break;
      const int pocketAsym = binders[r.pick((int)binders.size())];
      binders.erase(std::find(binders.begin(), binders.end(), pocketAsym));
      const double cutoff = sampleD();
      const double c2 = cutoff * cutoff;
      const float c2Lo32 = std::isfinite(c2) && c2 < 1e38 ? (float)(c2 * (1.0 - 1e-5)) : 0.0f;
      const float c2Hi32 = std::isfinite(c2) && c2 < 1e38 ? (float)(c2 * (1.0 + 1e-5)) : INFINITY;
      const auto& A = getAcc();
      const int bci = A.findChainIdx(pocketAsym);
      const bool bxEmpty = (bci < 0 || A.chainAtomCount[bci] == 0);
      const bool bxFinite = (!bxEmpty && A.chainAllFinite[bci]);

      std::vector<std::array<float, 3>> bxFallback;
      if (!bxEmpty && !bxFinite) bxFallback = chainAtoms(T, pocketAsym);

      std::vector<char> pocket((size_t)n, 0);
      int count = 0;
      for (int i = 0; i < n; ++i) {
        const Token& t = T[i];
        if (t.mol == NONPOLYMER || t.asym == pocketAsym || !t.resolved) continue;
        if (t.atoms.empty() || bxEmpty)
          throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");

        if (bxFinite && A.tokFinite[i]) {
          if (!detail::boxWithin32(A.tokBox32[i], A.chainBox32[bci], cutoff, c2Lo32, c2Hi32)) continue;
          bool hit = false;
          for (int bt : A.chainNonEmpty[bci]) {
            if (!detail::boxWithin32(A.tokBox32[i], A.tokBox32[bt], cutoff, c2Lo32, c2Hi32)) continue;
            for (const auto& a : t.atoms) {
              for (const auto& b : T[bt].atoms) {
                if (detail::atomWithin32(a, b, cutoff, c2Lo32, c2Hi32)) { hit = true; break; }
              }
              if (hit) break;
            }
            if (hit) break;
          }
          if (hit) { pocket[i] = 1; ++count; }
        } else {
          if (bxFallback.empty()) bxFallback = chainAtoms(T, pocketAsym);
          float m = INFINITY;
          bool hasNan = false;
          for (const auto& a : t.atoms) {
            for (const auto& b : bxFallback) {
              const float d = dist32(a, b);
              if (std::isnan(d)) { hasNan = true; break; }
              if (d < m) m = d;
            }
            if (hasNan) break;
          }
          if (!hasNan && (double)m < cutoff) { pocket[i] = 1; ++count; }
        }
      }
      if (!count) continue;

      std::vector<int> pocketIdx;
      pocketIdx.reserve((size_t)count);
      for (int i = 0; i < n; ++i) if (pocket[i]) pocketIdx.push_back(i);

      if (o.geometricP > 0) {    // select_subset_from_mask
        const long g = r.geometric(o.geometricP);
        if (g < 1) throw std::invalid_argument("b2contact::sample: geometric draw must be >= 1");
        const int k = (g >= (long)count - 1) ? count : (int)(g + 1);
        const std::vector<int> pickd = r.sample(count, k);
        std::vector<int> subIdx;
        subIdx.reserve(pickd.size());
        for (int s : pickd) subIdx.push_back(pocketIdx[s]);
        std::sort(subIdx.begin(), subIdx.end());
        pocketIdx = std::move(subIdx);
      }

      if (!pocketIdx.empty() && bci >= 0 && !A.chainToks[bci].empty()) {
        ensureBuffers();
        const float fcut = (float)cutoff;
        for (int i : A.chainToks[bci]) {
          for (int j : pocketIdx) {
            C.cls[(size_t)i * n + j] = BINDER_POCKET;
            C.thr[(size_t)i * n + j] = fcut;
            any = true;
          }
        }
        for (int i : pocketIdx) {
          for (int j : A.chainToks[bci]) {
            C.cls[(size_t)i * n + j] = POCKET_BINDER;
            C.thr[(size_t)i * n + j] = fcut;
            any = true;
          }
        }
      }
    }
  }

  auto setContact = [&](int a, int b) {
    ensureBuffers();
    C.cls[(size_t)a * n + b] = CONTACT;
    C.cls[(size_t)b * n + a] = CONTACT;
    any = true;
  };

  if (o.contactProp > 0) {
    std::vector<int> chainsCache;
    bool chainsReady = false;
    detail::TokenVoxelGrid grid;
    std::vector<int> candB;

    while (r.random() < o.contactProp) {
      const double cutoff = sampleD();
      const double c2 = cutoff * cutoff;
      const double c2Lo64 = std::isfinite(c2) ? c2 * (1.0 - 1e-13) : 0.0;
      const double c2Hi64 = std::isfinite(c2) ? c2 * (1.0 + 1e-13) : INFINITY;
      if (!chainsReady) {
        chainsCache = o.onlyPPContact ? uniqueAsym(T, PROTEIN) : uniqueAsym(T);
        chainsReady = true;
      }
      const std::vector<int>& chains = chainsCache;
      const auto& A = getAcc();

      if (chains.size() > 1) {
        const int chain = chains[r.pick((int)chains.size())];
        const int ci = A.findChainIdx(chain);
        const bool cxEmpty = (ci < 0 || A.chainAtomCount[ci] == 0);
        const bool cxFinite = (!cxEmpty && A.chainAllFinite[ci]);

        std::vector<std::array<float, 3>> cxFallback;
        bool gridBuilt = false;

        std::vector<int> others;
        for (int other : chains) {
          if (other == chain) continue;
          const int oi = A.findChainIdx(other);
          if (oi < 0 || A.chainNonEmpty[oi].empty()) continue;
          if (cxEmpty)
            throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");

          if (cxFinite && A.chainAllFinite[oi]) {
            if (!detail::boxWithin64(A.chainBox64[ci], A.chainBox64[oi], cutoff, c2Lo64, c2Hi64)) continue;
            if (!gridBuilt) {
              grid.build(A.chainNonEmpty[ci], A.tokBox64, cutoff);
              gridBuilt = true;
            }
            bool touches = false;
            if (grid.valid) {
              for (int b : A.chainNonEmpty[oi]) {
                if (!detail::boxWithin64(A.chainBox64[ci], A.tokBox64[b], cutoff, c2Lo64, c2Hi64)) continue;
                grid.queryBox(A.tokBox64[b], [&](int a) {
                  if (detail::boxWithin64(A.tokBox64[a], A.tokBox64[b], cutoff, c2Lo64, c2Hi64) &&
                      detail::within64Finite(T[a].atoms, T[b].atoms, cutoff, c2Lo64, c2Hi64)) {
                    touches = true;
                    return false;
                  }
                  return true;
                });
                if (touches) break;
              }
            } else {
              for (int b : A.chainNonEmpty[oi]) {
                if (!detail::boxWithin64(A.chainBox64[ci], A.tokBox64[b], cutoff, c2Lo64, c2Hi64)) continue;
                for (int a : A.chainNonEmpty[ci]) {
                  if (detail::boxWithin64(A.tokBox64[a], A.tokBox64[b], cutoff, c2Lo64, c2Hi64) &&
                      detail::within64Finite(T[a].atoms, T[b].atoms, cutoff, c2Lo64, c2Hi64)) {
                    touches = true;
                    break;
                  }
                }
                if (touches) break;
              }
            }
            if (touches) others.push_back(other);
          } else {
            if (cxFallback.empty()) cxFallback = chainAtoms(T, chain);
            for (int b : A.chainNonEmpty[oi]) {
              if (within64(cxFallback, T[b].atoms, cutoff)) {
                others.push_back(other);
                break;
              }
            }
          }
        }
        if (others.empty()) continue;

        const int other = others[r.pick((int)others.size())];
        const int oi = A.findChainIdx(other);
        std::vector<std::pair<int, int>> pairs;
        if (cxFinite && oi >= 0 && A.chainAllFinite[oi]) {
          grid.build(A.chainNonEmpty[oi], A.tokBox64, cutoff);
          if (grid.valid) {
            for (int a : A.chainNonEmpty[ci]) {
              if (!detail::boxWithin64(A.tokBox64[a], A.chainBox64[oi], cutoff, c2Lo64, c2Hi64)) continue;
              candB.clear();
              grid.queryBox(A.tokBox64[a], [&](int b) {
                if (detail::boxWithin64(A.tokBox64[a], A.tokBox64[b], cutoff, c2Lo64, c2Hi64) &&
                    detail::within64Finite(T[a].atoms, T[b].atoms, cutoff, c2Lo64, c2Hi64)) {
                  candB.push_back(b);
                }
                return true;
              });
              if (candB.size() > 1) std::sort(candB.begin(), candB.end());
              for (int b : candB) pairs.push_back({a, b});
            }
          } else {
            for (int a : A.chainNonEmpty[ci]) {
              if (!detail::boxWithin64(A.tokBox64[a], A.chainBox64[oi], cutoff, c2Lo64, c2Hi64)) continue;
              for (int b : A.chainNonEmpty[oi]) {
                if (detail::boxWithin64(A.tokBox64[a], A.tokBox64[b], cutoff, c2Lo64, c2Hi64) &&
                    detail::within64Finite(T[a].atoms, T[b].atoms, cutoff, c2Lo64, c2Hi64)) {
                  pairs.push_back({a, b});
                }
              }
            }
          }
        } else if (ci >= 0 && oi >= 0) {
          for (int a : A.chainNonEmpty[ci]) {
            for (int b : A.chainNonEmpty[oi]) {
              if (within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
            }
          }
        }
        if (pairs.empty()) throw std::runtime_error("assert len(pairs) > 0");
        const auto p = pairs[r.pick((int)pairs.size())];
        setContact(p.first, p.second);
      } else if (!o.onlyPPContact) {
        std::vector<std::pair<int, int>> pairs;
        bool allFin = true;
        std::vector<int> nonEmptyToks;
        nonEmptyToks.reserve((size_t)n);
        for (int i = 0; i < n; ++i) {
          if (T[i].atoms.empty()) continue;
          nonEmptyToks.push_back(i);
          if (!A.tokFinite[i]) allFin = false;
        }
        if (allFin) {
          grid.build(nonEmptyToks, A.tokBox64, cutoff);
          if (grid.valid) {
            for (int a : nonEmptyToks) {
              grid.queryBox(A.tokBox64[a], [&](int b) {
                if (b > a && std::llabs((long long)T[a].res - (long long)T[b].res) > 8 &&
                    detail::boxWithin64(A.tokBox64[a], A.tokBox64[b], cutoff, c2Lo64, c2Hi64) &&
                    detail::within64Finite(T[a].atoms, T[b].atoms, cutoff, c2Lo64, c2Hi64)) {
                  pairs.push_back({a, b});
                  pairs.push_back({b, a});
                }
                return true;
              });
            }
            std::sort(pairs.begin(), pairs.end());
          } else {
            for (size_t ia = 0; ia < nonEmptyToks.size(); ++ia) {
              const int a = nonEmptyToks[ia];
              for (size_t ib = ia + 1; ib < nonEmptyToks.size(); ++ib) {
                const int b = nonEmptyToks[ib];
                if (std::llabs((long long)T[a].res - (long long)T[b].res) <= 8) continue;
                if (detail::boxWithin64(A.tokBox64[a], A.tokBox64[b], cutoff, c2Lo64, c2Hi64) &&
                    detail::within64Finite(T[a].atoms, T[b].atoms, cutoff, c2Lo64, c2Hi64)) {
                  pairs.push_back({a, b});
                  pairs.push_back({b, a});
                }
              }
            }
            std::sort(pairs.begin(), pairs.end());
          }
        } else {
          for (int a : nonEmptyToks) {
            for (int b : nonEmptyToks) {
              if (std::llabs((long long)T[a].res - (long long)T[b].res) <= 8) continue;
              if (within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
            }
          }
        }
        if (!pairs.empty()) {
          const auto p = pairs[r.pick((int)pairs.size())];
          setContact(p.first, p.second);
        }
      }
    }
  }

  if (!any) {
    C.cls.assign((size_t)n * n, (int)UNSPECIFIED);
    C.thr.assign((size_t)n * n, 0.0f);
  }
  return C;
}

}  // namespace b2contact
