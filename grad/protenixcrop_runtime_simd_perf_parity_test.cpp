// Standalone 0-ULP parity, 4-rounding-mode, boundary, and warm benchmark suite
// for grad/protenixcrop.h runtime x86-64 AVX-512F / AVX2 SIMD dispatch.
// Supports --ref-digest <hex> (exits non-zero on mismatch) and --bench.
#include "protenixcrop.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

static uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

static bool exactHitOracle(float ax, float ay, float az, float bx, float by, float bz) noexcept {
  const double dx = (double)ax - (double)bx;
  const double dy = (double)ay - (double)by;
  const double dz = (double)az - (double)bz;
  double d2 = 0.0;
  d2 += dx * dx;
  d2 += dy * dy;
  d2 += dz * dz;
  return d2 <= 225.0 && (float)std::sqrt(d2) < 15.0f;
}

// Verbatim scalar FP64 reference oracle for pxcrop::crop.
static pxcrop::Crop refCrop(const std::vector<pxcrop::Token>& tok, int cropSize,
                            const std::vector<int>& refChains, pxcrop::Draws& D,
                            const std::vector<double>& weights = {0.2, 0.4, 0.4}) {
  if (cropSize < 0) throw std::invalid_argument("pxcrop::crop: negative cropSize");
  const int n = (int)tok.size();
  static const char* names[3] = {"ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping"};
  pxcrop::Crop out;
  const int method = D.choice(weights);
  if (method < 0 || method >= 3) throw std::runtime_error("Invalid crop method index");
  out.method = names[method];
  if (method == 0) {
    if (tok.empty()) throw std::runtime_error("No tokens to crop");
    std::map<int, int> uidAtoms;
    for (const auto& t : tok) uidAtoms[t.uid] += t.atoms;
    std::vector<int> chains;
    for (const auto& t : tok) {
      if (t.chain < 0) throw std::runtime_error("Negative chain index");
      chains.push_back(t.chain);
    }
    std::vector<int> uniq(chains);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::map<int, int> len;
    for (int c : chains) ++len[c];
    std::vector<int> offset;
    for (int c : uniq) offset.push_back((int)(std::find(chains.begin(), chains.end(), c) - chains.begin()));
    std::map<int, std::pair<int, int>> span;
    std::map<int, int> count;
    for (int t = 0; t < n; ++t) {
      if (tok[t].uid >= 0) {
        auto it = span.find(tok[t].uid);
        if (it == span.end()) span[tok[t].uid] = {t, t};
        else it->second.second = t;
        ++count[tok[t].uid];
      }
    }
    std::vector<int> first(n), last(n);
    std::vector<char> metal(n, 0);
    for (int t = 0; t < n; ++t) {
      if (tok[t].uid >= 0) {
        first[t] = span[tok[t].uid].first;
        last[t] = span[tok[t].uid].second;
        if (count[tok[t].uid] == 1 && len[tok[t].chain] == 1) metal[t] = uidAtoms[tok[t].uid] == 1;
      } else {
        first[t] = t;
        last[t] = t;
      }
    }
    auto qualify = [&](int size, int minSize, int added) { return size >= minSize && size + added <= cropSize; };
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
    const std::vector<int> order = D.randperm((int)uniq.size());
    int added = 0, remaining = n;
    for (int t = 0; t < n; ++t) remaining -= metal[t];
    std::vector<int> keep;
    for (int i : order) {
      if (added >= cropSize) break;
      if (metal[offset[i]]) continue;
      const int L = len[uniq[i]];
      remaining -= L;
      const int lo = std::min(L, std::max(0, cropSize - (added + remaining)));
      const int hi = std::min(cropSize - added, L);
      const int size0 = D.randint(lo, hi + 1);
      const int start0 = D.randint(0, L - size0 + 1);
      auto [s, e] = ends(offset[i] + start0, offset[i] + start0 + size0, lo, added);
      if (e < s) throw std::runtime_error("invalid crop indices");
      for (int t = s; t < e; ++t) keep.push_back(t);
      added += e - s;
    }
    std::sort(keep.begin(), keep.end());
    if ((int)keep.size() > cropSize) throw std::runtime_error("contiguous crop past its size");
    out.keep = keep;
    return out;
  }
  std::vector<int> ref;
  for (int t = 0; t < n; ++t) {
    if (tok[t].resolved) {
      for (float x : tok[t].c) {
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite resolved crop centre");
      }
    }
    if (std::count(refChains.begin(), refChains.end(), tok[t].chain)) ref.push_back(t);
  }
  auto distance = [&](int a, int b) {
    double v = 0.0;
    for (int q = 0; q < 3; ++q) {
      const double e = (double)tok[a].c[q] - (double)tok[b].c[q];
      v += e * e;
    }
    return (float)std::sqrt(v);
  };
  std::vector<int> rows;
  if (method == 2) {
    for (int r = 0; r < (int)ref.size(); ++r) {
      const int a = ref[r];
      bool hit = false;
      if (tok[a].resolved) {
        for (int b = 0; b < n && !hit; ++b) {
          hit = tok[b].resolved && tok[b].chain != tok[a].chain && distance(a, b) < 15.0f;
        }
      }
      if (hit) rows.push_back(r);
    }
    if (rows.empty() && refChains.size() == 1) {
      for (int r = 0; r < (int)ref.size(); ++r) {
        if (tok[ref[r]].resolved) rows.push_back(r);
      }
    }
  } else {
    for (int r = 0; r < (int)ref.size(); ++r) {
      if (tok[ref[r]].resolved) rows.push_back(r);
    }
  }
  if (rows.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
  const int row = rows[D.randint(0, (int)rows.size())];
  const int a = ref[row];
  out.reference = a;
  std::vector<std::pair<float, int>> by(n);
  for (int b = 0; b < n; ++b) {
    const float d = tok[b].resolved ? distance(a, b) : std::numeric_limits<float>::infinity();
    by[b] = {d + (float)b * 1e-3f, b};
  }
  const int k = std::min(cropSize, n);
  std::stable_sort(by.begin(), by.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::vector<int> keep;
  keep.reserve((size_t)k);
  for (int i = 0; i < k; ++i) keep.push_back(by[i].second);
  std::sort(keep.begin(), keep.end());
  std::vector<char> in(n, 0);
  for (int t : keep) in[t] = 1;
  std::set<int> outside;
  for (int t = 0; t < n; ++t) {
    if (!in[t] && tok[t].uid >= 0) outside.insert(tok[t].uid);
  }
  std::vector<int> kept;
  for (int t : keep) {
    if (tok[t].uid < 0 || !outside.count(tok[t].uid)) kept.push_back(t);
  }
  out.keep = kept;
  return out;
}

struct LoggedDraws {
  std::mt19937_64 rng;
  int fixedMethod = -1;
  std::vector<uint64_t> trace;

  explicit LoggedDraws(uint64_t seed, int method = -1) : rng(seed), fixedMethod(method) {}

  pxcrop::Draws make() {
    pxcrop::Draws D;
    D.choice = [this](const std::vector<double>& w) -> int {
      trace.push_back(0xC0000000ull | (uint64_t)w.size());
      if (fixedMethod != -1) return fixedMethod;
      std::discrete_distribution<int> dist(w.begin(), w.end());
      return dist(rng);
    };
    D.randint = [this](int lo, int hi) -> int {
      trace.push_back(0xD0000000ull);
      trace.push_back(((uint64_t)(uint32_t)lo << 32) | (uint32_t)hi);
      if (hi <= lo) return lo;
      std::uniform_int_distribution<int> dist(lo, hi - 1);
      return dist(rng);
    };
    D.randperm = [this](int m) -> std::vector<int> {
      trace.push_back(0xA0000000ull | (uint64_t)(uint32_t)m);
      std::vector<int> p((size_t)std::max(0, m));
      for (int i = 0; i < m; ++i) p[(size_t)i] = i;
      std::shuffle(p.begin(), p.end(), rng);
      return p;
    };
    return D;
  }
};

static size_t checkCropCase(const char* label, const std::vector<pxcrop::Token>& tok, int cropSize,
                            const std::vector<int>& refChains, uint64_t seed, int method,
                            uint64_t& digest) {
  LoggedDraws logRef(seed, method), logGot(seed, method);
  auto dRef = logRef.make();
  auto dGot = logGot.make();

  bool threwRef = false, threwGot = false;
  std::string errRef, errGot;
  pxcrop::Crop cRef, cGot;
  try { cRef = refCrop(tok, cropSize, refChains, dRef); } catch (const std::exception& e) { threwRef = true; errRef = e.what(); }
  try { cGot = pxcrop::crop(tok, cropSize, refChains, dGot); } catch (const std::exception& e) { threwGot = true; errGot = e.what(); }

  digest = fnvMix(digest, threwGot ? 1ULL : 0ULL);
  digest = fnvMix(digest, (uint64_t)logGot.trace.size());
  for (uint64_t v : logGot.trace) digest = fnvMix(digest, v);

  if (threwRef != threwGot) {
    std::fprintf(stderr, "DIFF %s (m=%d): throw mismatch ref=%d(%s) got=%d(%s)\n",
                 label, method, (int)threwRef, errRef.c_str(), (int)threwGot, errGot.c_str());
    return 1;
  }
  if (logRef.trace != logGot.trace) {
    std::fprintf(stderr, "DIFF %s (m=%d): draw trace mismatch\n", label, method);
    return 1;
  }
  if (threwGot) return 0;

  digest = fnvMix(digest, (uint64_t)(uint32_t)cGot.reference);
  digest = fnvMix(digest, (uint64_t)cGot.keep.size());
  for (int idx : cGot.keep) digest = fnvMix(digest, (uint64_t)(uint32_t)idx);

  if (cRef.method != cGot.method || cRef.reference != cGot.reference || cRef.keep != cGot.keep) {
    std::fprintf(stderr, "DIFF %s (m=%d): output mismatch ref(r=%d,k=%zu) got(r=%d,k=%zu)\n",
                 label, method, cRef.reference, cRef.keep.size(), cGot.reference, cGot.keep.size());
    return 1;
  }
  return 0;
}

static std::vector<pxcrop::Token> buildSyntheticEntry(uint64_t seed, int nChains, int resPerChain,
                                                      int nLigands, int ligAtoms, int nMetals) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const int dense = 8;
  std::vector<int> asym, centre, uid;
  std::vector<char> exists;
  std::vector<double> xt, gm;
  int nextUid = 0;

  auto appendTok = [&](int ch, double x, double y, double z, bool res, int u, int nAt) {
    const int t = (int)asym.size();
    asym.push_back(ch);
    centre.push_back(nAt > 0 ? t * dense : -1);
    exists.resize((size_t)(t + 1) * dense, 0);
    uid.resize((size_t)(t + 1) * dense, -1);
    xt.resize((size_t)(t + 1) * dense * 3, 0.0);
    gm.resize((size_t)(t + 1) * dense, 0.0);
    for (int s = 0; s < std::min(nAt, dense); ++s) {
      const size_t sl = (size_t)t * dense + (size_t)s;
      exists[sl] = 1;
      uid[sl] = u;
      xt[sl * 3 + 0] = x + 0.5 * s;
      xt[sl * 3 + 1] = y - 0.3 * s;
      xt[sl * 3 + 2] = z + 0.2 * s;
      gm[sl] = res ? 1.0 : 0.0;
    }
  };

  for (int c = 0; c < nChains; ++c) {
    const double cx = (c % 3) * 14.0;
    const double cy = ((c / 3) % 3) * 14.0;
    const double cz = (c / 9) * 14.0;
    for (int r = 0; r < resPerChain; ++r) {
      const double ang = 0.35 * r;
      const double px = cx + 9.0 * std::cos(ang) + 0.5 * N(rng);
      const double py = cy + 9.0 * std::sin(ang) + 0.5 * N(rng);
      const double pz = cz + 0.45 * r + 0.5 * N(rng);
      const bool resolved = U(rng) > 0.06;
      if (r % 29 == 0 && r + 2 < resPerChain) {
        const int sharedUid = nextUid++;
        for (int k = 0; k < 3; ++k) appendTok(c * 10 + 3, px + k * 1.4, py, pz, resolved, sharedUid, 1);
        r += 2;
      } else if (r % 47 == 0) {
        appendTok(c * 10 + 3, px, py, pz, false, -1, 0);
      } else {
        appendTok(c * 10 + 3, px, py, pz, resolved, nextUid++, 5 + (r % 4));
      }
    }
  }
  for (int l = 0; l < nLigands; ++l) {
    const int ch = 1000 + l;
    const int u = nextUid++;
    const double lx = (l % 3) * 12.0 + 3.0, ly = ((l / 3) % 3) * 12.0 + 3.0, lz = 6.0;
    for (int a = 0; a < ligAtoms; ++a) {
      appendTok(ch, lx + 1.3 * std::cos(a), ly + 1.3 * std::sin(a), lz + 0.3 * a, U(rng) > 0.05, u, 1);
    }
  }
  for (int m = 0; m < nMetals; ++m) {
    appendTok(2000 + m, 4.0 * m, 4.0, 4.0, true, nextUid++, 1);
  }
  return pxcrop::tokens((int)asym.size(), dense, asym.data(), centre, exists, uid.data(), xt, gm);
}

static size_t testKernelsInMode(uint64_t seedBase, uint64_t& digest) {
  size_t diffs = 0;
  std::mt19937_64 rng(seedBase);
  const float bndDists[] = {
      14.99f, std::nextafter(14.999f, 0.0f), std::nextafter(15.0f, 0.0f),
      15.0f, std::nextafter(15.0f, 16.0f), 15.001f, 15.01f, 20.0f, 5.0f,
      std::sqrt(224.99f), std::sqrt(224.995f), std::sqrt(225.005f), std::sqrt(225.01f),
  };
  const int lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65};

  for (int len : lengths) {
    // 1. Direct sweepRefCell test across boundary distances, same-chain masks, and non-zero cs0.
    const int cs0 = (len >= 5) ? 3 : 0;
    const int total = cs0 + len;
    std::vector<float> rx((size_t)total), ry((size_t)total), rz((size_t)total);
    std::vector<int> rch((size_t)total), ridx((size_t)total);
    for (int pat = 0; pat < 6; ++pat) {
      const float bx = 1.25f, by = -2.5f, bz = 3.75f;
      const int chB = 2;
      for (int i = 0; i < total; ++i) {
        ridx[(size_t)i] = i;
        if (pat == 0) {
          rch[(size_t)i] = chB;  // all same chain -> 0 hits
          rx[(size_t)i] = bx + 1.0f; ry[(size_t)i] = by; rz[(size_t)i] = bz;
        } else if (pat == 1) {
          // Exact 15.0 A boundary band on every lane along x and 3D diagonals
          rch[(size_t)i] = (i % 3 == 0) ? chB : (i % 4);
          const float d = bndDists[(size_t)(i + pat) % (sizeof(bndDists) / sizeof(bndDists[0]))];
          if (i & 1) {
            const float s = d / std::sqrt(3.0f);
            rx[(size_t)i] = bx + s; ry[(size_t)i] = by - s; rz[(size_t)i] = bz + s;
          } else {
            rx[(size_t)i] = bx + d; ry[(size_t)i] = by; rz[(size_t)i] = bz;
          }
        } else {
          rch[(size_t)i] = (int)(rng() % 3);
          const float d = bndDists[(size_t)(rng() % (sizeof(bndDists) / sizeof(bndDists[0])))];
          const double th = (double)(rng() % 1000) * 0.0062831853;
          const double ph = (double)(rng() % 1000) * 0.0031415926;
          rx[(size_t)i] = bx + (float)(d * std::sin(ph) * std::cos(th));
          ry[(size_t)i] = by + (float)(d * std::sin(ph) * std::sin(th));
          rz[(size_t)i] = bz + (float)(d * std::cos(ph));
        }
      }

      std::vector<uint8_t> wantHit((size_t)total, 0);
      int wantRem = total;
      for (int i = cs0; i < total; ++i) {
        if (rch[(size_t)i] != chB && exactHitOracle(bx, by, bz, rx[(size_t)i], ry[(size_t)i], rz[(size_t)i])) {
          wantHit[(size_t)ridx[(size_t)i]] = 1;
          --wantRem;
        }
      }
      const int wantCe = cs0 + (wantRem - cs0);

      auto rxG = rx, ryG = ry, rzG = rz;
      auto rchG = rch, ridxG = ridx;
      std::vector<uint8_t> gotHit((size_t)total, 0);
      int gotRem = total;
      const int gotCe = pxcrop::detail::sweepRefCell(bx, by, bz, chB, rxG.data(), ryG.data(), rzG.data(),
                                                     rchG.data(), ridxG.data(), gotHit.data(), cs0, total, gotRem);

      digest = fnvMix(digest, (uint64_t)(uint32_t)gotCe);
      digest = fnvMix(digest, (uint64_t)(uint32_t)gotRem);
      for (uint8_t h : gotHit) digest = fnvMix(digest, h);

      if (gotCe != wantCe || gotRem != wantRem || gotHit != wantHit) {
        std::fprintf(stderr, "DIFF sweepRefCell(len=%d, pat=%d): ce=%d/%d rem=%d/%d\n",
                     len, pat, gotCe, wantCe, gotRem, wantRem);
        ++diffs;
      }
      // Verify surviving slice [cs0, gotCe) contains exact unhit tokens with intact payload.
      for (int i = cs0; i < gotCe; ++i) {
        const int orig = ridxG[(size_t)i];
        if (orig < cs0 || orig >= total || gotHit[(size_t)orig] != 0 ||
            rxG[(size_t)i] != rx[(size_t)orig] || ryG[(size_t)i] != ry[(size_t)orig] ||
            rzG[(size_t)i] != rz[(size_t)orig] || rchG[(size_t)i] != rch[(size_t)orig]) {
          std::fprintf(stderr, "DIFF sweepRefCell survivor corruption(len=%d, pat=%d, i=%d)\n", len, pat, i);
          ++diffs;
          break;
        }
      }
    }

    // 2. Direct cellScanHit test: place single hit or boundary near-miss at every lane position.
    std::vector<float> cx((size_t)len), cy((size_t)len), cz((size_t)len);
    std::vector<int> cch((size_t)len);
    const float ax = -5.5f, ay = 7.25f, az = -1.75f;
    const int chA = 1;
    // All far or exact 15.0f -> must be false
    for (int i = 0; i < len; ++i) {
      cch[(size_t)i] = (i & 1) ? chA : 0;
      cx[(size_t)i] = ax + ((i % 2 == 0) ? 15.0f : 25.0f);
      cy[(size_t)i] = ay;
      cz[(size_t)i] = az;
    }
    const bool gotFalse = pxcrop::detail::cellScanHit(ax, ay, az, chA, cx.data(), cy.data(), cz.data(), cch.data(), 0, len);
    digest = fnvMix(digest, gotFalse ? 1ULL : 0ULL);
    if (gotFalse) {
      std::fprintf(stderr, "DIFF cellScanHit(len=%d): false positive on d==15.0f\n", len);
      ++diffs;
    }
    // Single hit at each lane (alternating sure hit < 224.99 and boundary hit nextafter(15.0f, 0.0f))
    for (int hitPos = 0; hitPos < len; ++hitPos) {
      for (int kind = 0; kind < 2; ++kind) {
        for (int i = 0; i < len; ++i) {
          cch[(size_t)i] = 0;
          cx[(size_t)i] = ax + 15.0f;
          cy[(size_t)i] = ay;
          cz[(size_t)i] = az;
        }
        const float d = (kind == 0) ? 10.0f : std::nextafter(15.0f, 0.0f);
        if (kind == 1 && (hitPos & 1)) {
          const float s = d / std::sqrt(3.0f);
          cx[(size_t)hitPos] = ax + s;
          cy[(size_t)hitPos] = ay + s;
          cz[(size_t)hitPos] = az - s;
        } else {
          cx[(size_t)hitPos] = ax + d;
        }
        const bool want = exactHitOracle(ax, ay, az, cx[(size_t)hitPos], cy[(size_t)hitPos], cz[(size_t)hitPos]);
        const bool got = pxcrop::detail::cellScanHit(ax, ay, az, chA, cx.data(), cy.data(), cz.data(), cch.data(), 0, len);
        digest = fnvMix(digest, got ? 1ULL : 0ULL);
        if (got != want) {
          std::fprintf(stderr, "DIFF cellScanHit(len=%d, hitPos=%d, kind=%d): got=%d want=%d\n",
                       len, hitPos, kind, (int)got, (int)want);
          ++diffs;
        }
      }
    }
  }
  return diffs;
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  bool benchOnly = false;
  std::string expectedDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--bench-only") == 0) { doBench = true; benchOnly = true; }
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
  }

  if (!benchOnly) {
    size_t diffs = 0;
    uint64_t digest = 14695981039346656037ULL;
    const int prevRound = std::fegetround();
    const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};

    // Pre-build reusable synthetic complexes (dense, sparse, large Pass 1 + Pass 2, adversarial).
    const auto cDense600 = buildSyntheticEntry(4242, 4, 140, 3, 10, 2);
    const auto cDense1592 = buildSyntheticEntry(9001, 4, 384, 4, 14, 6);
    auto cSparse = buildSyntheticEntry(7070, 4, 160, 2, 10, 2);
    // Wide coordinate span (> 128 * 16 A) forces sparse hash grid + vectorized cellScanHit.
    cSparse[0].c = {-2600.0f, -2600.0f, -2600.0f};
    cSparse[1].c = {2600.0f, 2600.0f, 2600.0f};
    // Inject unresolved NaN/Inf tokens (must never be read) and exact 15.0f boundary tokens.
    const float qNaN = std::numeric_limits<float>::quiet_NaN();
    const float pInf = std::numeric_limits<float>::infinity();
    auto cUnresNan = cDense600;
    for (size_t i = 0; i < cUnresNan.size(); i += 19) {
      cUnresNan[i].resolved = false;
      cUnresNan[i].c = {qNaN, pInf, -pInf};
    }
    // Single-chain complex (tests single-chain interface fallback and multi-ref throw).
    const auto cSingleChain = buildSyntheticEntry(5151, 1, 300, 0, 0, 0);

    for (int mi = 0; mi < 4; ++mi) {
      const int rm = modes[mi];
      if (std::fesetround(rm) != 0) {
        std::fprintf(stderr, "FAIL: fesetround(%d) failed\n", rm);
        return 1;
      }

      // 1. Direct SIMD kernel tests (sweepRefCell & cellScanHit) across lengths 0..65 and 15.0 A boundaries.
      diffs += testKernelsInMode(0x505843524f50ULL ^ (uint64_t)(mi + 1), digest);

      // 2. Empty, single-chain, NaN/Inf resolved, unresolved NaN/Inf, extreme 1e20f, INT_MIN/INT_MAX.
      for (int m : {0, 1, 2}) {
        diffs += checkCropCase("empty", {}, 16, {0}, 100 + mi, m, digest);
        diffs += checkCropCase("single_chain_one_ref", cSingleChain, 128, {0}, 110 + mi, m, digest);
        diffs += checkCropCase("single_chain_two_ref", cSingleChain, 128, {0, 1}, 120 + mi, m, digest);
      }
      {
        const std::vector<pxcrop::Token> badNan = {{0, {qNaN, 0.f, 0.f}, true, 0, 2}, {1, {1.f, 0.f, 0.f}, true, 1, 2}};
        const std::vector<pxcrop::Token> badInf = {{0, {0.f, pInf, 0.f}, true, 0, 2}, {1, {1.f, 0.f, 0.f}, true, 1, 2}};
        const std::vector<pxcrop::Token> badNInf = {{0, {0.f, 0.f, -pInf}, true, 0, 2}, {1, {1.f, 0.f, 0.f}, true, 1, 2}};
        for (int m : {1, 2}) {
          diffs += checkCropCase("resolved_nan", badNan, 1, {0, 1}, 130 + mi, m, digest);
          diffs += checkCropCase("resolved_pinf", badInf, 1, {0, 1}, 131 + mi, m, digest);
          diffs += checkCropCase("resolved_ninf", badNInf, 1, {0, 1}, 132 + mi, m, digest);
        }
        const std::vector<pxcrop::Token> extreme = {
            {INT_MAX, {1e20f, 0.f, 0.f}, true, INT_MAX, 3},
            {0, {1e20f + 10.f, 0.f, 0.f}, true, INT_MAX - 1, 3},
            {INT_MIN, {0.f, 0.f, 0.f}, false, -1, 0},
        };
        for (int m : {1, 2}) {
          diffs += checkCropCase("extreme_1e20", extreme, 2, {INT_MAX, 0}, 140 + mi, m, digest);
        }
      }

      // 3. Exact 15.0 A interface boundary cases right around [224.99, 225.01] in full pxcrop::crop().
      {
        const float ds[] = {std::nextafter(15.0f, 0.0f), 15.0f, std::nextafter(15.0f, 16.0f),
                            std::sqrt(224.99f), std::sqrt(225.01f)};
        for (int di = 0; di < 5; ++di) {
          const float d = ds[di];
          const float diag = d / std::sqrt(3.0f);
          std::vector<pxcrop::Token> bnd = {
              {0, {-16.0f, 15.99995f, -1e-7f}, true, 0, 4},
              {1, {-16.0f + d, 15.99995f, -1e-7f}, true, 1, 4},
              {0, {0.f, 0.f, 0.f}, true, 2, 4},
              {1, {diag, -diag, diag}, true, 3, 4},
              {1, {80.f, 80.f, 80.f}, true, 4, 4},
          };
          diffs += checkCropCase("crop_15A_dense", bnd, 3, {0, 1}, 200 + mi * 10 + di, 2, digest);
          bnd.push_back({0, {3000.f, 3000.f, 3000.f}, true, 5, 4});
          diffs += checkCropCase("crop_15A_sparse", bnd, 3, {0, 1}, 250 + mi * 10 + di, 2, digest);
        }
      }

      // 4. Full Pass 1 (k*2 <= n), Pass 2 (k*2 > n), k=0, k>=n, dense & sparse interface + unresolved NaN/Inf.
      for (int cs : {0, 128, 384, 450, (int)cDense600.size(), (int)cDense600.size() + 32}) {
        diffs += checkCropCase("dense600_iface", cDense600, cs, {0, 1}, 300 + mi * 100 + cs, 2, digest);
        diffs += checkCropCase("dense600_spat", cDense600, cs, {0, 1}, 350 + mi * 100 + cs, 1, digest);
      }
      diffs += checkCropCase("dense1592_iface_p1", cDense1592, 384, {0, 1}, 600 + mi, 2, digest);
      diffs += checkCropCase("dense1592_iface_p2", cDense1592, 1024, {0, 1}, 610 + mi, 2, digest);
      diffs += checkCropCase("dense1592_spat_p1", cDense1592, 384, {0, 1}, 620 + mi, 1, digest);
      diffs += checkCropCase("dense1592_spat_p2", cDense1592, 1024, {0, 1}, 630 + mi, 1, digest);
      diffs += checkCropCase("sparse_iface_p1", cSparse, 200, {0, 1}, 700 + mi, 2, digest);
      diffs += checkCropCase("sparse_iface_p2", cSparse, 480, {0, 1}, 710 + mi, 2, digest);
      diffs += checkCropCase("unres_nan_iface_p1", cUnresNan, 200, {0, 1}, 800 + mi, 2, digest);
      diffs += checkCropCase("unres_nan_spat_p2", cUnresNan, 450, {0, 1}, 810 + mi, 1, digest);
      diffs += checkCropCase("contig_600", cDense600, 256, {0, 1}, 900 + mi, 0, digest);
    }
    std::fesetround(prevRound);

    char hexBuf[32];
    std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)digest);
    std::printf("DIFFS=%zu DIGEST=%s\n", diffs, hexBuf);
    if (diffs != 0) return 1;
    if (!expectedDigest.empty() && expectedDigest != hexBuf) {
      std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
      return 1;
    }
  }
  if (!doBench) return 0;

  struct BenchCase {
    const char* name;
    int nc, rc, nl, cs, method, reps;
    bool sparse;
  };
  const BenchCase cases[] = {
      {"Iface_1592->384", 4, 384, 4, 384, 2, 400, false},
      {"Iface_4180->384", 8, 512, 6, 384, 2, 200, false},
      {"Iface_7792->640", 12, 640, 8, 640, 2, 100, false},
      {"Iface_sparse4180", 8, 512, 6, 384, 2, 100, true},
      {"Spat_1592->384", 4, 384, 4, 384, 1, 500, false},
      {"Spat_4180->384", 8, 512, 6, 384, 1, 400, false},
      {"Spat_4180->2500", 8, 512, 6, 2500, 1, 400, false},
      {"Spat_7792->640", 12, 640, 8, 640, 1, 250, false},
      {"Spat_7792->4500", 12, 640, 8, 4500, 1, 250, false},
  };
  for (const auto& c : cases) {
    auto tok = buildSyntheticEntry(9001, c.nc, c.rc, c.nl, 14, 6);
    if (c.sparse) {
      tok[0].c = {-2500.0f, -2500.0f, -2500.0f};
      tok[1].c = {2500.0f, 2500.0f, 2500.0f};
    }
    const std::vector<int> refCh = {0, 1};
    LoggedDraws ld(12345, c.method);
    auto d = ld.make();
    size_t sink = 0;
    for (int w = 0; w < 15; ++w) sink += pxcrop::crop(tok, c.cs, refCh, d).keep.size();
    std::vector<double> us;
    for (int t = 0; t < 3; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < c.reps; ++r) sink += pxcrop::crop(tok, c.cs, refCh, d).keep.size();
      const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / c.reps;
      us.push_back(dt);
    }
    std::sort(us.begin(), us.end());
    std::printf("BENCH %-18s n=%zu median=%.3f us min=%.3f us sink=%zu\n",
                c.name, tok.size(), us[1], us[0], sink);
  }
  return 0;
}
