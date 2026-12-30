// Differential 0-ULP parity, adversarial boundary, and performance benchmark suite for grad/boltz2loss.h.
#include "boltz2loss.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Verbatim baseline b2::* from origin/faster (87a8f991) for exact 0-ULP bit-for-bit verification.
namespace ref_b2 {

using b2::Diffusion;
using b2::DiffusionWeights;
using b2::Layout;
using b2::dist;
using b2::errBin;
using b2::notCollinear;
using of3::crossEntropy;
using of3::rowsInParallel;

inline Layout makeLayout(const of3::Layout& L, const int* names, const int* aatype, const int* isModified) {
  Layout B; B.L = &L; B.n = L.n; B.dense = L.dense;
  const int n = L.n;
  B.rep.assign(n, -1); B.center.assign(n, -1); B.polymer.assign(n, 0); B.hasFrame.assign(n, 0);
  B.frame.assign(n, {-1, -1, -1}); B.ligandChain.assign(n, -1);
  std::vector<std::pair<int, std::vector<int>>> byAsym;
  for (int t = 0; t < n; ++t) {
    const int first = L.start[t];
    auto slot = [&](const char* want) {
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)t * L.dense + k;
        if (!L.exists[i]) continue;
        std::string nm; for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) nm += (char)(ch + 32); }
        if (nm == want) return (int)i;
      }
      return -1;
    };
    B.frame[t] = {first, first, first};
    if (L.ligand[t]) {
      B.rep[t] = B.center[t] = first;
      size_t c = 0; while (c < byAsym.size() && byAsym[c].first != L.asym[t]) ++c;
      if (c == byAsym.size()) byAsym.push_back({L.asym[t], {}});
      if (first >= 0) byAsym[c].second.push_back(first);
      continue;
    }
    B.polymer[t] = 1;
    const bool modified = isModified && isModified[t] > 0;
    const int aa = aatype ? aatype[t] : -1;
    if (L.protein[t]) {
      if (modified) { B.rep[t] = B.center[t] = first; continue; }
      const int ca = slot("CA"), cb = slot("CB");
      B.center[t] = ca;
      B.rep[t] = aa == 7 ? ca : cb >= 0 ? cb : ca;
      const int nn = slot("N"), cc = slot("C");
      if (aa != 20 && nn >= 0 && ca >= 0 && cc >= 0) { B.frame[t] = {nn, ca, cc}; B.hasFrame[t] = 1; }
    } else {
      const int c1 = slot("C1'"), c3 = slot("C3'"), c4p = slot("C4'");
      if (modified) B.rep[t] = B.center[t] = first;
      else {
        B.center[t] = c1;
        const bool purine = aa == 22 || aa == 23 || aa == 26 || aa == 27;
        B.rep[t] = aa == 30 ? c1 : purine ? slot("C4") : slot("C2");
      }
      if (c1 >= 0 && c3 >= 0 && c4p >= 0) { B.frame[t] = {c1, c3, c4p}; B.hasFrame[t] = 1; }
    }
  }
  for (auto& [asym, atoms] : byAsym) {
    if (atoms.size() < 3) continue;
    const int c = (int)B.chains.size();
    B.chains.push_back(atoms);
    for (int a : atoms) B.ligandChain[a / L.dense] = c;
  }
  return B;
}

inline Diffusion diffusionLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double sigma, const DiffusionWeights& W,
                               std::vector<double>* dx, double scale = 1) {
  const of3::Layout& L = *B.L;
  Diffusion D;
  const size_t A = L.atoms();
  const double lw = (sigma * sigma + W.sigmaData * W.sigmaData) / ((sigma * W.sigmaData) * (sigma * W.sigmaData));
  std::vector<double> wa(A, 0);
  std::vector<size_t> live;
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
  {
    struct T { size_t l, m; double g, v[3], dp; };
    std::vector<T> terms;
    double num = 0, cnt = 0;
    for (size_t l : live) {
      const bool nuc = L.nucleotide((int)(l / L.dense));
      for (size_t m : live) {
        if (l == m) continue;
        const double dg = dist(xt, l, m);
        if (!(dg < (nuc ? 30 : 15))) continue;
        T t_{l, m, 0, {0, 0, 0}, 0};
        double d2 = 0;
        for (int p = 0; p < 3; ++p) { t_.v[p] = x[l * 3 + p] - x[m * 3 + p] + 1e-6; d2 += t_.v[p] * t_.v[p]; }
        t_.dp = std::sqrt(d2);
        const double del = std::fabs(dg - t_.dp);
        double e = 0, de = 0;
        for (double c : {0.5, 1.0, 2.0, 4.0}) { const double s = 1 / (1 + std::exp(-(c - del))); e += s / 4; de -= s * (1 - s) / 4; }
        num += e; cnt += 1;
        if (t_.dp == 0 || t_.dp == dg) continue;
        t_.g = de * (t_.dp > dg ? 1 : -1);
        terms.push_back(t_);
      }
    }
    D.lddt = 1 - num / (cnt + 1e-5);
    if (dx) for (auto& t_ : terms)
      for (int p = 0; p < 3; ++p) {
        const double g = -scale * t_.g * t_.v[p] / t_.dp / (cnt + 1e-5);
        (*dx)[t_.l * 3 + p] += g; (*dx)[t_.m * 3 + p] -= g;
      }
  }
  D.total = W.mse * lw * D.mse + D.lddt;
  return D;
}

inline int edgeBin(double v, double lo, double hi, int K) {
  if (K <= 1) return 0;
  if (K == 2) return v > lo ? 1 : 0;
  int b = 0; for (int k = 0; k < K - 1; ++k) b += v > lo + (hi - lo) * k / (K - 2);
  return b;
}

template <class R> inline double distogramLoss(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<char> ok(n); for (int t = 0; t < n; ++t) ok[t] = B.rep[t] >= 0 && gm[B.rep[t]] > 0;
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += i != j && ok[i] && ok[j];
  const double den = 1e-5 + cnt;
  const double sum = rowsInParallel(n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) for (int j = 0; j < n; ++j) {
      if (i == j || !ok[i] || !ok[j]) continue;
      const size_t ij = (size_t)i * n + j;
      part += crossEntropy(logits + ij * K, K, ref_b2::edgeBin(dist(xt, B.rep[i], B.rep[j]), 2, 22, K), scale / den, g ? g + ij * K : nullptr);
    }
    return part;
  });
  return sum / den;
}

template <class R> inline double plddtLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, size_t stride,
                                            double scale, double* g) {
  const of3::Layout& L = *B.L;
  const int n = B.n;
  std::vector<std::pair<int, bool>> rset;
  for (int t = 0; t < n; ++t) if (B.polymer[t] && B.center[t] >= 0 && gm[B.center[t]] > 0) rset.push_back({B.center[t], L.nucleotide(t)});
  std::vector<int> bin(n, -1);
  double cnt = 0;
  for (int t = 0; t < n; ++t) {
    const int l = B.rep[t];
    if (l < 0 || !(gm[l] > 0)) continue;
    double s = 0, c = 0;
    for (auto [m, nuc] : rset) {
      if (m == l) continue;
      const double dg = dist(xt, l, m);
      if (!(dg < (nuc ? 30 : 15))) continue;
      const double d = std::fabs(dg - dist(x, l, m));
      s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
    }
    if (c == 0) continue;
    const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
    bin[t] = std::min(K - 1, (int)std::floor(lddt * (float)K));
    cnt += 1;
  }
  const double den = 1e-7 + cnt;
  double sum = 0;
  for (int t = 0; t < n; ++t)
    if (bin[t] >= 0) sum += crossEntropy(logits + t * stride, K, bin[t], scale / den, g ? g + t * stride : nullptr);
  return sum / den;
}

template <class R> inline double pdeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<char> ok(n); for (int t = 0; t < n; ++t) ok[t] = B.rep[t] >= 0 && gm[B.rep[t]] > 0;
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += ok[i] && ok[j];
  const double den = 1e-7 + cnt;
  const double sum = rowsInParallel(n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) for (int j = 0; j < n; ++j) {
      if (!ok[i] || !ok[j]) continue;
      const double e = std::fabs(dist(xt, B.rep[i], B.rep[j]) - dist(x, B.rep[i], B.rep[j]));
      const size_t ij = (size_t)i * n + j;
      part += crossEntropy(logits + ij * K, K, errBin(e, K), scale / den, g ? g + ij * K : nullptr);
    }
    return part;
  });
  return sum / den;
}

inline void frames(const Layout& B, const std::vector<double>& x, const std::vector<double>& gm,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& collinearOk) {
  const int n = B.n;
  f = B.frame;
  auto finiteXYZ = [&](int a) {
    return std::isfinite(x[(size_t)a * 3]) && std::isfinite(x[(size_t)a * 3 + 1]) && std::isfinite(x[(size_t)a * 3 + 2]);
  };
  for (const auto& atoms : B.chains) {
    const size_t k = atoms.size();
    for (size_t r = 0; r < k; ++r) {
      if (!(gm[atoms[r]] > 0) || !finiteXYZ(atoms[r])) {
        f[atoms[r] / B.dense] = {atoms[r], atoms[r], atoms[r]};
        continue;
      }
      std::vector<std::pair<double, int>> d(k);
      for (size_t s = 0; s < k; ++s) {
        double ds = INFINITY;
        if (s == r) ds = 0.0;
        else if (gm[atoms[s]] > 0 && finiteXYZ(atoms[s])) {
          const double v = dist(x, atoms[r], atoms[s]);
          if (std::isfinite(v)) ds = v;
        }
        d[s] = {ds, (int)s};
      }
      std::stable_sort(d.begin(), d.end(), [](auto& a, auto& b) { return a.first < b.first; });
      f[atoms[r] / B.dense] = {atoms[d[1].second], atoms[d[0].second], atoms[d[2].second]};
    }
  }
  collinearOk.assign(n, 0);
  for (int t = 0; t < n; ++t) collinearOk[t] = notCollinear(x, f[t]);
}

inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& fi, int bj, double out[3]) {
  double w1[3], w2[3], n1 = 0, n2 = 0;
  for (int p = 0; p < 3; ++p) { w1[p] = x[fi[0] * 3 + p] - x[fi[1] * 3 + p]; w2[p] = x[fi[2] * 3 + p] - x[fi[1] * 3 + p]; n1 += w1[p] * w1[p]; n2 += w2[p] * w2[p]; }
  n1 = std::sqrt(n1) + 1e-5; n2 = std::sqrt(n2) + 1e-5;
  double e1[3], e2[3], a = 0, b = 0;
  for (int p = 0; p < 3; ++p) { w1[p] /= n1; w2[p] /= n2; e1[p] = w1[p] + w2[p]; e2[p] = w2[p] - w1[p]; a += e1[p] * e1[p]; b += e2[p] * e2[p]; }
  a = std::sqrt(a) + 1e-5; b = std::sqrt(b) + 1e-5;
  for (int p = 0; p < 3; ++p) { e1[p] /= a; e2[p] /= b; }
  const double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
  double d[3]; for (int p = 0; p < 3; ++p) d[p] = x[(size_t)bj * 3 + p] - x[(size_t)fi[1] * 3 + p];
  out[0] = e1[0] * d[0] + e1[1] * d[1] + e1[2] * d[2];
  out[1] = e2[0] * d[0] + e2[1] * d[1] + e2[2] * d[2];
  out[2] = e3[0] * d[0] + e3[1] * d[1] + e3[2] * d[2];
}

template <class R> inline double paeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> cp, cg;
  ref_b2::frames(B, x, gm, fp, cp); ref_b2::frames(B, xt, gm, fg, cg);
  std::vector<char> frameOk(n, 0);
  for (int t = 0; t < n; ++t) {
    const bool found = B.L->ligand[t] ? B.ligandChain[t] >= 0 : B.hasFrame[t];
    const bool valid = fg[t][0] >= 0 && fg[t][1] >= 0 && fg[t][2] >= 0 && fp[t][0] >= 0 && fp[t][1] >= 0 && fp[t][2] >= 0;
    frameOk[t] = found && valid && gm[fg[t][0]] > 0 && gm[fg[t][1]] > 0 && gm[fg[t][2]] > 0 && cg[t];
  }
  std::vector<char> rowOk(n);
  for (int i = 0; i < n; ++i) rowOk[i] = frameOk[i] && cg[i] && cp[i];
  auto targetOk = [&](int j) { return fg[j][1] >= 0 && fp[j][1] >= 0 && gm[fg[j][1]] > 0; };
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += rowOk[i] && targetOk(j);
  const double den = 1e-7 + cnt;
  const double sum = rowsInParallel(n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!rowOk[i]) continue;
      for (int j = 0; j < n; ++j) {
        if (!targetOk(j)) continue;
        double a[3], b[3];
        ref_b2::inFrame(xt, fg[i], fg[j][1], a); ref_b2::inFrame(x, fp[i], fp[j][1], b);
        const double e = std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]) + 1e-8);
        const size_t ij = (size_t)i * n + j;
        part += crossEntropy(logits + ij * K, K, errBin(e, K), scale / den, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}

template <class R> inline double bfactorLoss(const Layout& B, const std::vector<double>& bf, const R* logits, int K, double scale,
                                              double* g) {
  double cnt = 0;
  for (int t = 0; t < B.n; ++t) cnt += B.rep[t] >= 0 && bf[B.rep[t]] > 1e-5;
  const double den = 1e-5 + cnt;
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    if (!(B.rep[t] >= 0 && bf[B.rep[t]] > 1e-5)) continue;
    sum += crossEntropy(logits + (size_t)t * K, K, ref_b2::edgeBin(bf[B.rep[t]], 0, 100, K), scale / den, g ? g + (size_t)t * K : nullptr);
  }
  return sum / den;
}

}  // namespace ref_b2

static void assertBitDouble(double got, double want, const char* label) {
  if (std::memcmp(&got, &want, sizeof(double)) != 0) {
    if (std::isnan(got) && std::isnan(want)) return;
    std::fprintf(stderr, "FAIL %s: %.17g != %.17g\n", label, got, want);
    std::exit(1);
  }
}

static void assertBitVec(const std::vector<double>& got, const std::vector<double>& want, const char* label) {
  assert(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &want[i], sizeof(double)) != 0) {
      if (std::isnan(got[i]) && std::isnan(want[i])) continue;
      std::fprintf(stderr, "FAIL %s[%zu]: %.17g != %.17g\n", label, i, got[i], want[i]);
      std::exit(1);
    }
  }
}

static void setSlotName(std::vector<int>& names, size_t sl, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[sl * 4 + q] = (int)s[q] - 32;
}

struct B2LossCase {
  of3::Layout L;
  b2::Layout B;
  std::vector<float> existsF;
  std::vector<int> names, aatype, isMod, asym, isDna, isRna, isLig;
  std::vector<double> xt, x, gm, bf;
};

// B.L points into C, so construct both in their final storage.
static void buildB2LossCase(B2LossCase& C, uint64_t seed, int nChains, int resPerChain, int nLigands, int ligAtoms, int dense = 8) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const int nTok = nChains * resPerChain + nLigands * ligAtoms;
  C.existsF.assign((size_t)nTok * dense, 0.0f);
  C.names.assign((size_t)nTok * dense * 4, 0);
  C.aatype.assign((size_t)nTok, 0);
  C.isMod.assign((size_t)nTok, 0);
  C.asym.resize((size_t)nTok);
  C.isDna.assign((size_t)nTok, 0);
  C.isRna.assign((size_t)nTok, 0);
  C.isLig.assign((size_t)nTok, 0);
  C.xt.assign((size_t)nTok * dense * 3, 0.0);
  C.x.assign((size_t)nTok * dense * 3, 0.0);
  C.gm.assign((size_t)nTok * dense, 0.0);
  C.bf.assign((size_t)nTok * dense, 0.0);

  int t = 0;
  for (int c = 0; c < nChains; ++c) {
    const bool nuc = (c % 3 == 2);
    for (int r = 0; r < resPerChain; ++r, ++t) {
      C.asym[(size_t)t] = c * 3 + 1;
      C.isRna[(size_t)t] = nuc ? 1 : 0;
      C.isMod[(size_t)t] = (r % 23 == 11) ? 1 : 0;
      C.aatype[(size_t)t] = nuc ? (21 + (r % 5)) : (r % 21);
      const double bx = (c % 3) * 13.0 + 8.0 * std::cos(0.36 * r);
      const double by = (c / 3) * 13.0 + 8.0 * std::sin(0.36 * r);
      const double bz = 0.44 * r;
      const bool res = U(rng) > 0.07;
      for (int s = 0; s < 5; ++s) {
        const size_t sl = (size_t)t * dense + (size_t)s;
        C.existsF[sl] = 1.0f;
        const char* pNm = nuc ? ((s == 0) ? "C1'" : (s == 1) ? "C3'" : (s == 2) ? "C4'" : (s == 3) ? "C4" : "C2")
                              : ((s == 0) ? "N" : (s == 1) ? "CA" : (s == 2) ? "C" : (s == 3) ? "O" : "CB");
        setSlotName(C.names, sl, pNm);
        C.xt[sl * 3 + 0] = bx + 1.35 * std::cos(s * 1.15);
        C.xt[sl * 3 + 1] = by + 1.35 * std::sin(s * 1.15);
        C.xt[sl * 3 + 2] = bz + 0.38 * s;
        C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.35 * N(rng);
        C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.35 * N(rng);
        C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.35 * N(rng);
        C.gm[sl] = res ? 1.0 : 0.0;
        C.bf[sl] = res ? 10.0 + 60.0 * U(rng) : 0.0;
      }
    }
  }
  for (int l = 0; l < nLigands; ++l) {
    for (int a = 0; a < ligAtoms; ++a, ++t) {
      C.asym[(size_t)t] = 400 + l;
      C.isLig[(size_t)t] = 1;
      const size_t sl = (size_t)t * dense;
      C.existsF[sl] = 1.0f;
      setSlotName(C.names, sl, "C1");
      C.xt[sl * 3 + 0] = 6.0 * l + 1.9 * std::cos(a * 0.8);
      C.xt[sl * 3 + 1] = 3.0 + 1.9 * std::sin(a * 0.8);
      C.xt[sl * 3 + 2] = 2.0 + 0.35 * a;
      C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.3 * N(rng);
      C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.3 * N(rng);
      C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.3 * N(rng);
      C.gm[sl] = U(rng) > 0.05 ? 1.0 : 0.0;
      C.bf[sl] = 25.0 * U(rng);
    }
  }
  C.L = of3::makeLayout(nTok, dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(),
                        C.isLig.data(), C.isMod.data(), C.asym.data(), nullptr);
  const auto bRef = ref_b2::makeLayout(C.L, C.names.data(), C.aatype.data(), C.isMod.data());
  C.B = b2::makeLayout(C.L, C.names.data(), C.aatype.data(), C.isMod.data());
  assert(bRef.rep == C.B.rep && bRef.center == C.B.center && bRef.polymer == C.B.polymer &&
         bRef.frame == C.B.frame && bRef.hasFrame == C.B.hasFrame &&
         bRef.ligandChain == C.B.ligandChain && bRef.chains == C.B.chains);
}

static void assertFullB2LossParity(const B2LossCase& C, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> U(-1.5f, 1.5f);

  // 1. diffusionLoss + dx
  {
    b2::DiffusionWeights W;
    std::vector<double> dxRef(C.xt.size(), 0.0), dxNew(C.xt.size(), 0.0);
    const auto dRef = ref_b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, &dxRef, 1.3);
    const auto dNew = b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, &dxNew, 1.3);
    assertBitDouble(dNew.mse, dRef.mse, "b2::diffusionLoss.mse");
    assertBitDouble(dNew.lddt, dRef.lddt, "b2::diffusionLoss.lddt");
    assertBitDouble(dNew.total, dRef.total, "b2::diffusionLoss.total");
    assertBitVec(dxNew, dxRef, "b2::diffusionLoss.dx");
  }

  const size_t n = (size_t)C.B.n, n2 = n * n;
  std::vector<float> lg64(n2 * 64), lg50(n * 50), lgBf(n * 64);
  for (float& v : lg64) v = U(rng);
  for (float& v : lg50) v = U(rng);
  for (float& v : lgBf) v = U(rng);

  // 2. distogramLoss
  {
    std::vector<double> gRef(lg64.size(), 0.0), gNew(lg64.size(), 0.0);
    const double lRef = ref_b2::distogramLoss(C.B, C.xt, C.gm, lg64.data(), 64, 0.03, gRef.data());
    const double lNew = b2::distogramLoss(C.B, C.xt, C.gm, lg64.data(), 64, 0.03, gNew.data());
    assertBitDouble(lNew, lRef, "b2::distogramLoss");
    assertBitVec(gNew, gRef, "b2::distogramGrad");
  }

  // 3. plddtLoss
  {
    std::vector<double> gRef(lg50.size(), 0.0), gNew(lg50.size(), 0.0);
    const double lRef = ref_b2::plddtLoss(C.B, C.x, C.xt, C.gm, lg50.data(), 50, 50, 0.3, gRef.data());
    const double lNew = b2::plddtLoss(C.B, C.x, C.xt, C.gm, lg50.data(), 50, 50, 0.3, gNew.data());
    assertBitDouble(lNew, lRef, "b2::plddtLoss");
    assertBitVec(gNew, gRef, "b2::plddtGrad");
  }

  // 4. pdeLoss
  {
    std::vector<double> gRef(lg64.size(), 0.0), gNew(lg64.size(), 0.0);
    const double lRef = ref_b2::pdeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, gRef.data());
    const double lNew = b2::pdeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, gNew.data());
    assertBitDouble(lNew, lRef, "b2::pdeLoss");
    assertBitVec(gNew, gRef, "b2::pdeGrad");
  }

  // 5. paeLoss
  {
    std::vector<double> gRef(lg64.size(), 0.0), gNew(lg64.size(), 0.0);
    const double lRef = ref_b2::paeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, gRef.data());
    const double lNew = b2::paeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, gNew.data());
    assertBitDouble(lNew, lRef, "b2::paeLoss");
    assertBitVec(gNew, gRef, "b2::paeGrad");
  }

  // 6. bfactorLoss
  {
    std::vector<double> gRef(lgBf.size(), 0.0), gNew(lgBf.size(), 0.0);
    const double lRef = ref_b2::bfactorLoss(C.B, C.bf, lgBf.data(), 64, 0.001, gRef.data());
    const double lNew = b2::bfactorLoss(C.B, C.bf, lgBf.data(), 64, 0.001, gNew.data());
    assertBitDouble(lNew, lRef, "b2::bfactorLoss");
    assertBitVec(gNew, gRef, "b2::bfactorGrad");
  }
}

static void checkGridCutoffs() {
  for (int n : {0, 1, 47, 48, 63, 64}) {
    of3::Layout L;
    L.n = n; L.dense = 1; L.exists.assign(n, 1);
    L.dna.assign(n, 0); L.rna.assign(n, 0); L.ligand.assign(n, 0);
    b2::Layout B;
    B.L = &L; B.n = n; B.dense = 1; B.polymer.assign(n, 1);
    std::vector<double> xyz(3 * n), gm(n, 1.0);
    for (int i = 0; i < n; ++i) {
      xyz[3 * i + 1] = 100.0 * i;
      B.center.push_back(i); B.rep.push_back(i);
    }
    // Six isolated pairs spanning one or two cells. The second set exercises
    // opposite directed cutoffs in diffusion and pLDDT.
    for (int p = 0; p < 6 && 2 * p + 1 < n; ++p) {
      const double cut = p < 3 ? 15.0 : 30.0;
      const double d = std::nextafter(cut, cut + (p % 3 - 1));
      L.rna[2 * p + 1] = p >= 3;
      xyz[6 * p] = -0.03125;
      xyz[6 * p + 3] = d - 0.03125;
      xyz[6 * p + 4] = xyz[6 * p + 1];
    }
    std::vector<float> logits(53 * n, 0.0f);
    std::vector<double> a(logits.size(), 0.125), b = a;
    const double ref = ref_b2::plddtLoss(B, xyz, xyz, gm, logits.data(), 50, 53, 1., a.data());
    const double got = b2::plddtLoss(B, xyz, xyz, gm, logits.data(), 50, 53, 1., b.data());
    assertBitDouble(got, ref, "pLDDT cutoff");
    assertBitVec(b, a, "pLDDT cutoff gradient and padding");
    std::vector<double> da(xyz.size()), db(xyz.size());
    const b2::DiffusionWeights W;
    const auto ra = ref_b2::diffusionLoss(B, xyz, xyz, gm, 4., W, &da);
    const auto rb = b2::diffusionLoss(B, xyz, xyz, gm, 4., W, &db);
    assertBitDouble(rb.lddt, ra.lddt, "smooth cutoff");
    assertBitVec(db, da, "smooth cutoff gradient");
  }
}

__attribute__((noinline)) static double ceRefWitness(const double* x, int K, int bin, double sc, double* g) {
  return of3::crossEntropy(x, K, bin, sc, g);
}
__attribute__((noinline)) static double ceGotWitness(const double* x, int K, int bin, double sc, double* g) {
  return b2::detail::crossEntropyFast(x, K, bin, sc, g);
}

static void checkReviewerWitnesses() {
  // 1. Directed rounding modes must match scalar of3::crossEntropy bit-for-bit.
  {
    volatile double v[4] = {0.0, -0.5, -20.0, -35.0};
    volatile int vK = 4, vBin = 1;
    volatile double vSc = 1.0;
    const double lg[4] = {v[0], v[1], v[2], v[3]};
    const int saved = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      std::fesetround(mode);
      double gRef[4] = {0, 0, 0, 0}, gGot[4] = {0, 0, 0, 0};
      const double lRef = ceRefWitness(lg, vK, vBin, vSc, gRef);
      const double lGot = ceGotWitness(lg, vK, vBin, vSc, gGot);
      assertBitDouble(lGot, lRef, "crossEntropyFast directed rounding loss");
      for (int k = 0; k < 4; ++k) assertBitDouble(gGot[k], gRef[k], "crossEntropyFast directed rounding grad");
      double eRef[4], eGot[4];
      for (int k = 0; k < 4; ++k) eRef[k] = std::exp(lg[k]);
      b2::detail::exp4Fast(lg, eGot);
      for (int k = 0; k < 4; ++k) assertBitDouble(eGot[k], eRef[k], "exp4Fast directed rounding");
    }
    std::fesetround(saved);
  }
  // 2. Spurious FE_UNDERFLOW must not be raised on tiny arguments (or near multiples of ln(2)/128).
  {
    const double cases[][4] = {
      {0.0, -1e-200, 0.0, 0.0},
      {0.0, -1e-310, 0.0, -0x1p-1074},
      {0.0, -std::log(2.0) / 128.0 - 1e-310, -1e-200, -0.5},
    };
    for (size_t ci = 0; ci < 3; ++ci) {
      const auto& lg = cases[ci];
      double gRef[4] = {0, 0, 0, 0}, gGot[4] = {0, 0, 0, 0};
      std::feclearexcept(FE_ALL_EXCEPT);
      const double lRef = of3::crossEntropy(lg, 4, 0, 1.0, gRef);
      const int uRef = std::fetestexcept(FE_UNDERFLOW);
      std::feclearexcept(FE_ALL_EXCEPT);
      const double lGot = b2::detail::crossEntropyFast(lg, 4, 0, 1.0, gGot);
      const int uGot = std::fetestexcept(FE_UNDERFLOW);
      assertBitDouble(lGot, lRef, "crossEntropyFast tiny arg loss");
      for (int k = 0; k < 4; ++k) assertBitDouble(gGot[k], gRef[k], "crossEntropyFast tiny arg grad");
      if ((ci == 0 && uGot != 0) || (uGot && !uRef)) {
        std::fprintf(stderr, "FAIL spurious FE_UNDERFLOW (case %zu): got=%d ref=%d\n", ci, uGot, uRef);
        std::exit(1);
      }
      std::feclearexcept(FE_ALL_EXCEPT);
      double eRef[4], eGot[4];
      for (int k = 0; k < 4; ++k) eRef[k] = std::exp(lg[k]);
      const int ueRef = std::fetestexcept(FE_UNDERFLOW);
      std::feclearexcept(FE_ALL_EXCEPT);
      b2::detail::exp4Fast(lg, eGot);
      const int ueGot = std::fetestexcept(FE_UNDERFLOW);
      for (int k = 0; k < 4; ++k) assertBitDouble(eGot[k], eRef[k], "exp4Fast tiny arg");
      if ((ci == 0 && ueGot != 0) || (ueGot && !ueRef)) {
        std::fprintf(stderr, "FAIL exp4Fast spurious FE_UNDERFLOW (case %zu): got=%d ref=%d\n", ci, ueGot, ueRef);
        std::exit(1);
      }
    }
  }
  // 3. FMA-contraction parity witnesses (K=5 zero logits & K=50).
  {
    const double lg5[5] = {0, 0, 0, 0, 0};
    double gRef[5] = {-0.06, -0.06, -0.06, -0.06, -0.06};
    double gGot[5] = {-0.06, -0.06, -0.06, -0.06, -0.06};
    const double lRef = of3::crossEntropy(lg5, 5, 0, 0.3, gRef);
    const double lGot = b2::detail::crossEntropyFast(lg5, 5, 0, 0.3, gGot);
    assertBitDouble(lGot, lRef, "crossEntropyFast K=5 zero loss");
    for (int k = 0; k < 5; ++k) assertBitDouble(gGot[k], gRef[k], "crossEntropyFast K=5 zero grad");

    std::vector<double> lg50(50, 0.0), r50(50, -0.06), o50(50, -0.06);
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> u(-2.0, 2.0);
    for (int t = 0; t < 16; ++t) {
      if (t > 0) for (double& v : lg50) v = u(rng);
      const int bin = t % 50;
      const double sc = 0.3;
      std::fill(r50.begin(), r50.end(), -0.06);
      std::fill(o50.begin(), o50.end(), -0.06);
      assertBitDouble(b2::detail::crossEntropyFast(lg50.data(), 50, bin, sc, o50.data()),
                      of3::crossEntropy(lg50.data(), 50, bin, sc, r50.data()), "crossEntropyFast K=50 loss");
      assertBitVec(o50, r50, "crossEntropyFast K=50 grad");
    }
  }
  // 4. Non-float/double R types (int32_t and _Float16 if supported) must take scalar path without reinterpret_cast UB.
  {
    const int32_t lgI[16] = {0, 1, -2, 3, 4, -1, 2, 0, 1, -3, 2, 1, 0, 2, -1, 1};
    double gRef[16] = {}, gGot[16] = {};
    assertBitDouble(b2::detail::crossEntropyFast(lgI, 16, 3, 0.5, gGot),
                    of3::crossEntropy(lgI, 16, 3, 0.5, gRef), "crossEntropyFast int32_t loss");
    for (int k = 0; k < 16; ++k) assertBitDouble(gGot[k], gRef[k], "crossEntropyFast int32_t grad");
#if defined(__FLT16_MAX__) && !defined(__CUDACC__)
    _Float16 lgH[16];
    for (int k = 0; k < 16; ++k) lgH[k] = (_Float16)(lgI[k] * 0.25f);
    double hRef[16] = {}, hGot[16] = {};
    assertBitDouble(b2::detail::crossEntropyFast(lgH, 16, 3, 0.5, hGot),
                    of3::crossEntropy(lgH, 16, 3, 0.5, hRef), "crossEntropyFast _Float16 loss");
    for (int k = 0; k < 16; ++k) assertBitDouble(hGot[k], hRef[k], "crossEntropyFast _Float16 grad");
#endif
  }
}

int main(int argc, char** argv) {
  checkGridCutoffs();
  checkReviewerWitnesses();
  std::printf("Running 50 randomized full-pipeline 0-ULP differential tests for boltz2loss.h...\n");
  for (int i = 0; i < 50; ++i) {
    const int nCh = 1 + (i % 4);
    const int res = 12 + (i % 30);
    const int nLig = i % 3;
    B2LossCase C;
    buildB2LossCase(C, 6000 + (uint64_t)i, nCh, res, nLig, 12, 8);
    assertFullB2LossParity(C, 12000 + (uint64_t)i);
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  B2LossCase C;
  buildB2LossCase(C, 8888, 6, 170, 4, 16, 8);  // 1084 tokens (~5.1k live atoms)
  const size_t n = (size_t)C.B.n, n2 = n * n;
  std::vector<float> lg64(n2 * 64, 0.1f), lg50(n * 50, 0.1f);
  std::vector<double> g64(lg64.size()), g50(lg50.size()), dx(C.xt.size());
  b2::DiffusionWeights W;

  auto bench = [](const char* name, int reps, auto refFn, auto optFn) {
    double bestRef = 1e18, bestOpt = 1e18, sink = 0;
    for (int tr = 0; tr < 3; ++tr) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink += refFn();
      bestRef = std::min(bestRef, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
      const auto t1 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink += optFn();
      bestOpt = std::min(bestOpt, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / reps);
    }
    if (sink == 1e99) std::puts("");
    std::printf("%-48s | %10.3f | %10.3f | %7.2fx\n", name, bestRef, bestOpt, bestRef / bestOpt);
  };

  std::printf("=== Boltz-2 Loss Suite Benchmark (1,084t 6-chain + 4 ligands, ~5.1k live atoms) ===\n");
  std::printf("%-48s | %10s | %10s | %8s\n", "Function", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-------------------------------------------------+------------+------------+---------\n");
  bench("b2::diffusionLoss (host smooth LDDT + MSE + dx)", 2,
        [&] { return ref_b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, &dx, 1.0).total; },
        [&] { return b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, &dx, 1.0).total; });
  bench("b2::paeLoss (1084x1084 x 64)", 4,
        [&] { return ref_b2::paeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, g64.data()); },
        [&] { return b2::paeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, g64.data()); });
  bench("b2::distogramLoss (1084x1084 x 64)", 4,
        [&] { return ref_b2::distogramLoss(C.B, C.xt, C.gm, lg64.data(), 64, 0.03, g64.data()); },
        [&] { return b2::distogramLoss(C.B, C.xt, C.gm, lg64.data(), 64, 0.03, g64.data()); });
  bench("b2::pdeLoss (1084x1084 x 64)", 4,
        [&] { return ref_b2::pdeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, g64.data()); },
        [&] { return b2::pdeLoss(C.B, C.x, C.xt, C.gm, lg64.data(), 64, 0.3, g64.data()); });
  bench("b2::plddtLoss (1084t vs R-set)", 20,
        [&] { return ref_b2::plddtLoss(C.B, C.x, C.xt, C.gm, lg50.data(), 50, 50, 0.3, g50.data()); },
        [&] { return b2::plddtLoss(C.B, C.x, C.xt, C.gm, lg50.data(), 50, 50, 0.3, g50.data()); });
  bench("b2::makeLayout + b2::frames + b2::bfactorLoss", 40,
        [&] {
          auto b0 = ref_b2::makeLayout(C.L, C.names.data(), C.aatype.data(), C.isMod.data());
          std::vector<std::array<int, 3>> f; std::vector<char> col;
          ref_b2::frames(b0, C.x, C.gm, f, col);
          return ref_b2::bfactorLoss(b0, C.bf, lg64.data(), 64, 0.001, g64.data()) + (double)col[0];
        },
        [&] {
          auto b0 = b2::makeLayout(C.L, C.names.data(), C.aatype.data(), C.isMod.data());
          std::vector<std::array<int, 3>> f; std::vector<char> col;
          b2::frames(b0, C.x, C.gm, f, col);
          return b2::bfactorLoss(b0, C.bf, lg64.data(), 64, 0.001, g64.data()) + (double)col[0];
        });
  return 0;
}
