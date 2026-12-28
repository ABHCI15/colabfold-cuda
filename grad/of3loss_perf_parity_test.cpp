// Standalone 0-ULP differential parity, boundary/tie/voxel-edge stress, and performance test for grad/of3loss.h.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "of3loss.h"

namespace ref_of3 {

using of3::Diffusion;
using of3::DiffusionWeights;
using of3::EPS;
using of3::LOSS_THREADS;
using of3::Layout;
using of3::den32;
using of3::dist;
using of3::finiteXYZ;
using of3::weightedAlign;

inline double rowsInParallelRef(size_t n, const std::function<double(size_t, size_t)>& f) {
  const int T = (int)std::min<size_t>(LOSS_THREADS, std::max<size_t>(n, 1));
  std::vector<double> part((size_t)T, 0);
  for (int t = 0; t < T; ++t) part[(size_t)t] = f(n * (size_t)t / (size_t)T, n * (size_t)(t + 1) / (size_t)T);
  double sum = 0;
  for (double v : part) sum += v;
  return sum;
}

inline Layout makeLayout(int n, int dense, const float* exists, const int* names, const int* isDna, const int* isRna,
                         const int* isLigand, const int* isModified, const int* asym, const float* bonds) {
  Layout L; L.n = n; L.dense = dense;
  if (n <= 0 || dense <= 0) return L;
  L.exists.assign((size_t)n * (size_t)dense, 0);
  for (size_t i = 0; i < L.exists.size(); ++i) L.exists[i] = exists[i] > 0;
  L.protein.assign((size_t)n, 0); L.dna.assign((size_t)n, 0); L.rna.assign((size_t)n, 0);
  L.ligand.assign((size_t)n, 0); L.atomized.assign((size_t)n, 0);
  L.asym.assign(asym, asym + n); L.rep.assign((size_t)n, -1); L.lddtRep.assign((size_t)n, -1); L.start.assign((size_t)n, -1);
  L.frame.assign((size_t)n, {-1, -1, -1});
  if (bonds) {
    L.bondTok.assign((size_t)n * (size_t)n, 0);
    for (size_t i = 0; i < (size_t)n * (size_t)n; ++i) L.bondTok[i] = bonds[i] > 0;
  }
  for (int t = 0; t < n; ++t) {
    L.dna[t] = isDna && isDna[t] > 0; L.rna[t] = isRna && isRna[t] > 0; L.ligand[t] = isLigand && isLigand[t] > 0;
    L.protein[t] = !L.dna[t] && !L.rna[t] && !L.ligand[t];
    int count = 0;
    std::vector<std::pair<std::string, int>> at;
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * (size_t)dense + (size_t)k;
      if (!L.exists[i]) continue;
      if (L.start[t] < 0) L.start[t] = (int)i;
      ++count;
      std::string nm;
      for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) nm += (char)(ch + 32); }
      at.push_back({nm, (int)i});
    }
    L.atomized[t] = L.ligand[t] || (isModified && isModified[t] > 0) || count == 1;
    auto slot = [&](const char* nm) { for (auto& [a, idx] : at) if (a == nm) return idx; return -1; };
    if (L.atomized[t]) { L.rep[t] = L.start[t]; continue; }
    if (L.protein[t]) {
      const int cb = slot("CB");
      L.rep[t] = cb >= 0 ? cb : slot("CA");
      L.lddtRep[t] = slot("CA");
      L.frame[t] = {slot("N"), slot("CA"), slot("C")};
    } else {
      const bool purine = slot("N9") >= 0;
      L.rep[t] = purine ? slot("C4") : slot("C2");
      L.lddtRep[t] = slot("C1'");
      L.frame[t] = {slot("C3'"), slot("C1'"), slot("C4'")};
    }
  }
  return L;
}

inline Diffusion diffusionLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double t, const DiffusionWeights& W, std::vector<double>* dx,
                               double scale = 1,
                               const std::function<double(double, std::vector<double>*)>& smoothLddt = {},
                               const std::vector<double>* lossAtom = nullptr) {
  Diffusion D;
  const size_t A = L.atoms();
  if (A == 0) return D;
  const double wt = (t * t + W.sigmaData * W.sigmaData) / ((t * W.sigmaData) * (t * W.sigmaData));
  std::vector<double> w(A, 0), m(A, 0);
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size(); ++i) {
    if (!L.exists[i]) continue;
    const int tk = (int)(i / (size_t)L.dense);
    w[i] = 1 + W.dna * L.dna[tk] + W.rna * L.rna[tk] + W.ligand * L.ligand[tk];
    m[i] = i < gm.size() && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i);
    if (m[i] && (!lossAtom || (i < lossAtom->size() && (*lossAtom)[i] > 0))) live.push_back(i);
  }
  {
    std::vector<double> wa(A); for (size_t i = 0; i < A; ++i) wa[i] = w[i] * m[i];
    double R[3][3], tr[3];
    weightedAlign(xt, x, wa, R, tr);
    const double cnt = (double)live.size();
    for (size_t i : live) {
      for (int p = 0; p < 3; ++p) {
        double al = tr[p]; for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + (size_t)c];
        const double e = x[i * 3 + (size_t)p] - al;
        D.mse += e * e * w[i] / 3.0 / (cnt + EPS);
        if (dx) (*dx)[i * 3 + (size_t)p] += scale * wt * W.mse * 2 * e * w[i] / 3.0 / (cnt + EPS);
      }
    }
  }
  if (W.bond != 0) {
    std::vector<std::pair<size_t, size_t>> pairs;
    for (int i = 0; i < L.n; ++i) {
      if (!L.ligand[i]) continue;
      for (int j = 0; j < L.n; ++j) {
        if (L.ligand[j] || L.bondTok.empty() || !L.bondTok[(size_t)i * (size_t)L.n + (size_t)j]) continue;
        for (int a = 0; a < L.dense; ++a) for (int b = 0; b < L.dense; ++b) {
          const size_t l = (size_t)i * (size_t)L.dense + (size_t)a, mm = (size_t)j * (size_t)L.dense + (size_t)b;
          if (L.exists[l] && L.exists[mm] && m[l] && m[mm]) pairs.push_back({l, mm});
        }
      }
    }
    for (auto [l, mm] : pairs) {
      const double dp = dist(x, l, mm), dg = dist(xt, l, mm), e = dp - dg;
      D.bond += e * e / den32((double)pairs.size());
      if (dx) for (int p = 0; p < 3; ++p) {
        const double g = scale * wt * W.bond * 2 * e / den32((double)pairs.size()) * (x[l * 3 + (size_t)p] - x[mm * 3 + (size_t)p]) / dp;
        (*dx)[l * 3 + (size_t)p] += g; (*dx)[mm * 3 + (size_t)p] -= g;
      }
    }
  }
  if (smoothLddt) D.lddt = smoothLddt(scale * W.lddt, dx);
  else {
    double num = 0, den = 0;
    struct T { size_t l, m; double g; };
    std::vector<T> terms;
    for (size_t l : live) {
      const int tl = (int)(l / (size_t)L.dense);
      const bool nuc = L.nucleotide(tl);
      for (size_t mm : live) {
        if (l == mm) continue;
        const int tm = (int)(mm / (size_t)L.dense);
        const double dg = dist(xt, l, mm), sh = W.rf3Lddt ? 1e-6 : 0;
        if (W.rf3Lddt ? tl == tm || !(dg < (L.nucleotide(std::min(tl, tm)) ? 30 : 15)) : !(dg < (nuc ? 30 : 15))) continue;
        const double dp = dist(x, l, mm), del = std::fabs(dp - dg + sh);
        double e = 0, de = 0;
        for (double c : {0.5, 1.0, 2.0, 4.0}) { const double s = 1 / (1 + std::exp(-(c - del))); e += s / 4; de -= s * (1 - s) / 4; }
        num += e; den += 1;
        terms.push_back({l, mm, de * (dp - dg + sh > 0 ? 1 : -1) / dp});
      }
    }
    D.lddt = 1 - num / (den + EPS);
    if (dx) for (auto& T_ : terms)
      for (int p = 0; p < 3; ++p) {
        const double g = -scale * W.lddt * T_.g * (x[T_.l * 3 + (size_t)p] - x[T_.m * 3 + (size_t)p]) / (den + EPS);
        (*dx)[T_.l * 3 + (size_t)p] += g; (*dx)[T_.m * 3 + (size_t)p] -= g;
      }
  }
  D.total = wt * (W.mse * D.mse + W.bond * D.bond) + W.lddt * D.lddt;
  return D;
}

inline double lddt(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i)
    if (L.exists[i] && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i)) live.push_back(i);
  double num = 0, den = 0;
  for (size_t l : live) for (size_t m : live) {
    if (l == m) continue;
    const double dg = dist(xt, l, m);
    if (!(dg < (L.nucleotide((int)(m / (size_t)L.dense)) ? 30 : 15))) continue;
    const double d = std::fabs(dist(x, l, m) - dg);
    num += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); den += 1;
  }
  return den > 0 ? num / den : 0;
}

template <class R> inline double crossEntropy(const R* lg, int K, int bin, double scale, double* g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  double mx = (double)lg[0]; for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  double other = 0;
  for (int k = 0; k < K; ++k) if (k != bin) other += std::exp(lg[k] - mx);
  const double target = lg[bin] - mx, z = std::exp(target) + other;
  if (g) for (int k = 0; k < K; ++k)
    g[k] += scale * ((k == bin ? -other : std::exp(lg[k] - mx)) / z);
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

inline int nearestBin(double v, double lo, double hi, int K) {
  if (K <= 0 || std::isnan(v)) return -1;
  if (K == 1) return 0;
  if (v >= hi) return K - 1;
  if (v <= lo) return 0;
  const double w = (hi - lo) / K;
  int best = 0; double bd = std::numeric_limits<double>::infinity();
  for (int k = 0; k < K; ++k) { const double d = std::fabs(v - (lo + w / 2 + k * w)); if (d < bd) { bd = d; best = k; } }
  return best;
}

template <class R> inline double distogramLoss(const Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok, &xt);
  double sum = 0, cnt = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  if (cnt == 0) return 0;
  sum = of3::rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) for (int j = 0; j < L.n; ++j) {
      if (!ok[i] || !ok[j]) continue;
      double d2 = 0; for (int p = 0; p < 3; ++p) { double e = xt[(size_t)ri[i] * 3 + (size_t)p] - xt[(size_t)ri[j] * 3 + (size_t)p]; d2 += e * e; }
      const int bin = ref_of3::nearestBin(std::sqrt(d2), 2, 22, K);
      if (bin < 0) continue;
      const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
      part += ref_of3::crossEntropy(logits + ij * K, K, bin, scale / den32(cnt), g ? g + ij * K : nullptr);
    }
    return part;
  });
  return sum / den32(cnt);
}

template <class R> inline double plddtLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i)
    if (L.exists[i] && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i)) live.push_back(i);
  if (live.empty()) return 0;
  std::vector<std::pair<size_t, bool>> refs;
  for (int t = 0; t < L.n && t < (int)L.atomized.size() && t < (int)L.lddtRep.size(); ++t) {
    const int r = L.lddtRep[t];
    if (!L.atomized[t] && r >= 0 && (size_t)r < gm.size() && gm[r] > 0 && finiteXYZ(xt, r) && finiteXYZ(x, r))
      refs.push_back({(size_t)r, L.nucleotide(t)});
  }
  const double sum = of3::rowsInParallel(live.size(), [&](size_t k0, size_t k1) {
    double part = 0;
    for (size_t k = k0; k < k1; ++k) {
      const size_t l = live[k];
      double acc = 0, cnt = 0;
      for (auto [mm, nuc] : refs) {
        if (mm == l) continue;
        const double dg = dist(xt, l, mm);
        if (!(dg < (nuc ? 30 : 15))) continue;
        const double d = std::fabs(dg - dist(x, l, mm));
        acc += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); cnt += 1;
      }
      const double lddtVal = acc / den32(cnt);
      const int bin = ref_of3::nearestBin(lddtVal, 0, 1, K);
      if (bin < 0) continue;
      part += ref_of3::crossEntropy(logits + L.headRow(l) * K, K, bin, scale / den32((double)live.size()), g ? g + L.headRow(l) * K : nullptr);
    }
    return part;
  });
  return sum / den32((double)live.size());
}

template <class R> inline double pdeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok, &xt);
  for (int t = 0; t < L.n; ++t) ok[t] = ok[t] && finiteXYZ(x, ri[t]);
  double sum = 0, cnt = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  if (cnt == 0) return 0;
  sum = of3::rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) for (int j = 0; j < L.n; ++j) {
      if (!ok[i] || !ok[j]) continue;
      const double e = std::fabs(dist(x, (size_t)ri[i], (size_t)ri[j]) - dist(xt, (size_t)ri[i], (size_t)ri[j]));
      const int bin = ref_of3::nearestBin(e, 0, 32, K);
      if (bin < 0) continue;
      const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
      part += ref_of3::crossEntropy(logits + ij * K, K, bin, scale / den32(cnt), g ? g + ij * K : nullptr);
    }
    return part;
  });
  return sum / den32(cnt);
}

inline void frames(const Layout& L, const std::vector<double>& x, const std::vector<double>& am,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& valid, double angle = 25) {
  const int n = std::max(0, L.n);
  f.assign((size_t)n, {-1, -1, -1}); valid.assign((size_t)n, 0);
  auto hasMask = [&](int a) { return a >= 0 && (size_t)a < am.size() && am[a] > 0; };
  const double cmax = std::cos(angle * M_PI / 180), cmin = std::cos((180 - angle) * M_PI / 180);
  const size_t A = std::min(L.atoms(), L.exists.size());
  for (int t = 0; t < n; ++t) {
    std::array<int, 3> fr = t < (int)L.frame.size() ? L.frame[t] : std::array<int, 3>{-1, -1, -1};
    const bool isAtomized = t < (int)L.atomized.size() && L.atomized[t];
    if (isAtomized) {
      const int s = t < (int)L.start.size() ? L.start[t] : -1;
      if (!hasMask(s) || !finiteXYZ(x, s)) continue;
      std::vector<std::pair<double, int>> d;
      for (size_t i = 0; i < A; ++i) {
        if ((int)i == s || !L.exists[i] || !hasMask((int)i) || L.asym[i / (size_t)L.dense] != L.asym[t] || !finiteXYZ(x, (int)i)) continue;
        double s2 = 0; for (int p = 0; p < 3; ++p) { double e = x[(size_t)s * 3 + (size_t)p] - x[i * 3 + (size_t)p]; s2 += EPS + e * e; }
        const double distVal = std::sqrt(s2);
        if (std::isfinite(distVal)) d.push_back({distVal, (int)i});
      }
      if (d.size() < 2) continue;
      std::partial_sort(d.begin(), d.begin() + 2, d.end());
      fr = {d[0].second, s, d[1].second};
    }
    if (!hasMask(fr[0]) || !hasMask(fr[1]) || !hasMask(fr[2])) continue;
    if (!finiteXYZ(x, fr[0]) || !finiteXYZ(x, fr[1]) || !finiteXYZ(x, fr[2])) continue;
    if (isAtomized) {
      double u[3], v[3], uv = 0, uu = EPS, vv = EPS;
      for (int p = 0; p < 3; ++p) { u[p] = x[(size_t)fr[0] * 3 + (size_t)p] - x[(size_t)fr[1] * 3 + (size_t)p]; v[p] = x[(size_t)fr[2] * 3 + (size_t)p] - x[(size_t)fr[1] * 3 + (size_t)p]; }
      for (int p = 0; p < 3; ++p) { uv += u[p] * v[p]; uu += u[p] * u[p]; vv += v[p] * v[p]; }
      if (uu - EPS <= 1e-16 || vv - EPS <= 1e-16) continue;
      const double c = uv / (std::sqrt(uu) * std::sqrt(vv));
      if (!(c < cmax && c > cmin)) continue;
    }
    f[t] = fr; valid[t] = 1;
  }
}

inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& f, const double* pt, double out[3]) {
  double w1[3], w2[3], n1 = EPS, n2 = EPS;
  for (int p = 0; p < 3; ++p) { w1[p] = x[(size_t)f[0] * 3 + (size_t)p] - x[(size_t)f[1] * 3 + (size_t)p]; w2[p] = x[(size_t)f[2] * 3 + (size_t)p] - x[(size_t)f[1] * 3 + (size_t)p]; n1 += w1[p] * w1[p]; n2 += w2[p] * w2[p]; }
  n1 = std::sqrt(n1); n2 = std::sqrt(n2);
  double e1[3], e2[3], a = EPS, b = EPS;
  for (int p = 0; p < 3; ++p) { w1[p] /= n1; w2[p] /= n2; e1[p] = w1[p] + w2[p]; e2[p] = w2[p] - w1[p]; a += e1[p] * e1[p]; b += e2[p] * e2[p]; }
  a = std::sqrt(a); b = std::sqrt(b);
  for (int p = 0; p < 3; ++p) { e1[p] /= a; e2[p] /= b; }
  const double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
  double d[3]; for (int p = 0; p < 3; ++p) d[p] = pt[p] - x[(size_t)f[1] * 3 + (size_t)p];
  out[0] = e1[0] * d[0] + e1[1] * d[1] + e1[2] * d[2];
  out[1] = e2[0] * d[0] + e2[1] * d[1] + e2[2] * d[2];
  out[2] = e3[0] * d[0] + e3[1] * d[1] + e3[2] * d[2];
}

template <class R> inline double paeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  const size_t A = L.atoms();
  std::vector<double> all(A, 0); for (size_t i = 0; i < A && i < L.exists.size(); ++i) all[i] = L.exists[i];
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> vp, vg;
  ref_of3::frames(L, x, all, fp, vp); ref_of3::frames(L, xt, gm, fg, vg);
  std::vector<int> rp, rg; std::vector<char> op, og; of3::reps(L, all, rp, op, &x); of3::reps(L, gm, rg, og, &xt);
  double sum = 0, cnt = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += vp[i] && op[j] && vg[i] && og[j];
  if (cnt == 0) return 0;
  sum = of3::rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!vp[i] || !vg[i]) continue;
      for (int j = 0; j < L.n; ++j) {
        if (!op[j] || !og[j]) continue;
        double a[3], b[3];
        ref_of3::inFrame(x, fp[i], &x[(size_t)rp[j] * 3], a); ref_of3::inFrame(xt, fg[i], &xt[(size_t)rg[j] * 3], b);
        const double e = std::sqrt(EPS + (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
        const int bin = ref_of3::nearestBin(e, 0, 32, K);
        if (bin < 0) continue;
        const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
        part += ref_of3::crossEntropy(logits + ij * K, K, bin, scale / (cnt + EPS), g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / (cnt + EPS);
}

}  // namespace ref_of3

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
  for (int q = 0; q < 4 && s[q]; ++q) names[sl * 4 + (size_t)q] = (int)s[q] - 32;
}

struct Of3Case {
  of3::Layout L;
  std::vector<float> existsF, bondsF;
  std::vector<int> names, asym, isDna, isRna, isLig, isMod;
  std::vector<double> xt, x, gm, lossAtom;
};

static Of3Case buildOf3Case(uint64_t seed, int nChains, int resPerChain, int nLigands, int ligAtoms, int dense = 8,
                            bool withBonds = true) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  Of3Case C;
  const int nTok = nChains * resPerChain + nLigands * ligAtoms;
  C.existsF.assign((size_t)nTok * (size_t)dense, 0.0f);
  C.names.assign((size_t)nTok * (size_t)dense * 4, 0);
  C.asym.resize((size_t)nTok);
  C.isDna.assign((size_t)nTok, 0);
  C.isRna.assign((size_t)nTok, 0);
  C.isLig.assign((size_t)nTok, 0);
  C.isMod.assign((size_t)nTok, 0);
  C.xt.assign((size_t)nTok * (size_t)dense * 3, 0.0);
  C.x.assign((size_t)nTok * (size_t)dense * 3, 0.0);
  C.gm.assign((size_t)nTok * (size_t)dense, 0.0);
  C.lossAtom.assign((size_t)nTok * (size_t)dense, 1.0);
  if (withBonds) C.bondsF.assign((size_t)nTok * (size_t)nTok, 0.0f);

  int t = 0;
  for (int c = 0; c < nChains; ++c) {
    const int kind = c % 3;  // 0 protein, 1 RNA, 2 DNA
    for (int r = 0; r < resPerChain; ++r, ++t) {
      C.asym[(size_t)t] = c * 5 + 2;
      C.isRna[(size_t)t] = (kind == 1) ? 1 : 0;
      C.isDna[(size_t)t] = (kind == 2) ? 1 : 0;
      C.isMod[(size_t)t] = (r % 29 == 13) ? 1 : 0;
      const double bx = (c % 3) * 18.0 + 8.5 * std::cos(0.37 * r);
      const double by = (c / 3) * 18.0 + 8.5 * std::sin(0.37 * r);
      const double bz = 0.45 * r;
      const bool res = U(rng) > 0.08;
      const bool isGly = (kind == 0 && (r % 11 == 3));
      const bool isPur = (kind != 0 && (r % 2 == 0));
      const int nSlots = isGly ? 4 : 6;
      for (int s = 0; s < nSlots; ++s) {
        const size_t sl = (size_t)t * (size_t)dense + (size_t)s;
        C.existsF[sl] = 1.0f;
        const char* nm = (kind == 0)
            ? (s == 0 ? "N" : s == 1 ? "CA" : s == 2 ? "C" : s == 3 ? "O" : s == 4 ? "CB" : "CG")
            : (s == 0 ? "C1'" : s == 1 ? "C3'" : s == 2 ? "C4'" : s == 3 ? "C2" : s == 4 ? "C4" : (isPur ? "N9" : "N1"));
        setSlotName(C.names, sl, nm);
        C.xt[sl * 3 + 0] = bx + 1.4 * std::cos(s * 1.1);
        C.xt[sl * 3 + 1] = by + 1.4 * std::sin(s * 1.1);
        C.xt[sl * 3 + 2] = bz + 0.36 * s;
        C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.35 * N(rng);
        C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.35 * N(rng);
        C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.35 * N(rng);
        C.gm[sl] = res ? 1.0 : 0.0;
        C.lossAtom[sl] = (r % 17 == 5) ? 0.0 : 1.0;
      }
    }
  }
  const int ligStart = t;
  for (int l = 0; l < nLigands; ++l) {
    for (int a = 0; a < ligAtoms; ++a, ++t) {
      C.asym[(size_t)t] = 500 + l;
      C.isLig[(size_t)t] = 1;
      const size_t sl = (size_t)t * (size_t)dense;
      C.existsF[sl] = 1.0f;
      setSlotName(C.names, sl, "C1");
      C.xt[sl * 3 + 0] = 7.0 * l + 1.8 * std::cos(a * 0.85);
      C.xt[sl * 3 + 1] = 2.5 + 1.8 * std::sin(a * 0.85);
      C.xt[sl * 3 + 2] = 1.5 + 0.35 * a;
      C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.3 * N(rng);
      C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.3 * N(rng);
      C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.3 * N(rng);
      C.gm[sl] = U(rng) > 0.06 ? 1.0 : 0.0;
    }
    if (withBonds && nChains * resPerChain > 0 && ligAtoms > 0) {
      const int lt = ligStart + l * ligAtoms;
      const int pt = (l * 7) % (nChains * resPerChain);
      C.bondsF[(size_t)lt * (size_t)nTok + (size_t)pt] = 1.0f;
      C.bondsF[(size_t)pt * (size_t)nTok + (size_t)lt] = 1.0f;
    }
  }
  const auto Lref = ref_of3::makeLayout(nTok, dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(),
                                        C.isLig.data(), C.isMod.data(), C.asym.data(), withBonds ? C.bondsF.data() : nullptr);
  C.L = of3::makeLayout(nTok, dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(),
                        C.isLig.data(), C.isMod.data(), C.asym.data(), withBonds ? C.bondsF.data() : nullptr);
  assert(Lref.exists == C.L.exists && Lref.protein == C.L.protein && Lref.dna == C.L.dna && Lref.rna == C.L.rna &&
         Lref.ligand == C.L.ligand && Lref.atomized == C.L.atomized && Lref.asym == C.L.asym && Lref.rep == C.L.rep &&
         Lref.lddtRep == C.L.lddtRep && Lref.frame == C.L.frame && Lref.start == C.L.start && Lref.bondTok == C.L.bondTok);
  return C;
}

static void assertFullOf3Parity(const Of3Case& C, uint64_t seed);

static void testExactBoundariesTiesAndVoxelEdges() {
  // 1. Bin edges, centres, midpoints of the rounded centres and adjacent doubles.
  for (int K = 1; K <= 65; ++K) {
    for (auto [lo, hi] : {std::pair<double, double>{0.0, 1.0}, {2.0, 22.0}, {0.0, 32.0}, {-10.0, 10.0}}) {
      const double w = (hi - lo) / K;
      for (int k = 0; k <= K; ++k) {
        const double centre = lo + w / 2 + k * w;
        const double midpoint = ((lo + w / 2 + (k - 1) * w) + centre) / 2;
        for (double base : {lo + k * w, centre, midpoint}) {
          double vPrev = std::nextafter(base, -INFINITY);
          double vNext = std::nextafter(base, INFINITY);
          for (double v : {vPrev, base, vNext}) {
            if (of3::nearestBin(v, lo, hi, K) != ref_of3::nearestBin(v, lo, hi, K)) {
              std::fprintf(stderr, "FAIL nearestBin tie K=%d v=%.17g got=%d want=%d\n",
                           K, v, of3::nearestBin(v, lo, hi, K), ref_of3::nearestBin(v, lo, hi, K));
              std::exit(1);
            }
          }
        }
      }
    }
  }

  // 2. Keep both grids active. Tokens 0..3 are protein, 28..31 are RNA.
  // Use the reference atoms so the same boundaries also reach plddtLoss.
  auto C = buildOf3Case(4242, 3, 28, 2, 10, 6, true);
  C.gm.assign(C.existsF.begin(), C.existsF.end());
  for (int t : {0, 28}) {
    const bool nuc = t == 28;
    const double cut = nuc ? 30.0 : 15.0;
    // A single coordinate sqrt(900 - EPS) rounds back to a distance below 30.
    // Splitting off an exact 2^2 makes the rounded distance land on 30.
    const double dx = nuc ? 2.0 : 0.0;
    const double dy = std::sqrt(cut * cut - dx * dx - of3::EPS);
    const double z = nuc ? 60.25 : -60.25;
    auto place = [&](int tok, double x, double y, double error) {
      const size_t s = (size_t)C.L.lddtRep[(size_t)tok];
      C.x[3*s] = C.xt[3*s] = x;
      C.xt[3*s+1] = y;
      C.x[3*s+1] = y + error;
      C.x[3*s+2] = C.xt[3*s+2] = z;
      return s;
    };
    const size_t a = place(t, -15.0625, 0.0, 0.0);
    const double bx = -15.0625 + dx;
    const size_t b = place(t+1, bx, std::nextafter(dy, 0.0), 0.0);
    const size_t c = place(t+2, bx, dy, 2.5);
    const size_t d = place(t+3, bx, std::nextafter(dy, 40.0), 2.5);
    assertBitDouble(of3::dist(C.xt, a, b), std::nextafter(cut, 0.0), "below cutoff");
    assertBitDouble(of3::dist(C.xt, a, c), cut, "at cutoff");
    assertBitDouble(of3::dist(C.xt, a, d), std::nextafter(cut, 40.0), "above cutoff");
  }
  assertFullOf3Parity(C, 4243);

  for (bool rf3Mode : {false, true}) {
    of3::DiffusionWeights W;
    W.bond = 1.5;
    W.rf3Lddt = rf3Mode;
    std::vector<double> dxRef(C.xt.size(), 0.0), dxNew(C.xt.size(), 0.0);
    const auto dRef = ref_of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 2.5, W, &dxRef, 1.25);
    const auto dNew = of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 2.5, W, &dxNew, 1.25);
    assertBitDouble(dNew.mse, dRef.mse, "edge.diffusion.mse");
    assertBitDouble(dNew.bond, dRef.bond, "edge.diffusion.bond");
    assertBitDouble(dNew.lddt, dRef.lddt, "edge.diffusion.lddt");
    assertBitDouble(dNew.total, dRef.total, "edge.diffusion.total");
    assertBitVec(dxNew, dxRef, "edge.diffusion.dx");
  }
  assertBitDouble(of3::lddt(C.L, C.x, C.xt, C.gm), ref_of3::lddt(C.L, C.x, C.xt, C.gm), "edge.lddt");

  // 3. Exact distance tie in atomized of3::frames() (two equidistant same-chain ligand atoms -> lower slot index wins)
  {
    const size_t l0 = (size_t)C.L.start[(size_t)(C.L.n - 4)];
    const size_t l1 = (size_t)C.L.start[(size_t)(C.L.n - 3)];
    const size_t l2 = (size_t)C.L.start[(size_t)(C.L.n - 2)];
    const size_t l3 = (size_t)C.L.start[(size_t)(C.L.n - 1)];
    C.x[l0 * 3 + 0] = 0.0; C.x[l0 * 3 + 1] = 0.0; C.x[l0 * 3 + 2] = 0.0;
    C.x[l1 * 3 + 0] = 2.0; C.x[l1 * 3 + 1] = 0.0; C.x[l1 * 3 + 2] = 0.0;
    C.x[l2 * 3 + 0] = 0.0; C.x[l2 * 3 + 1] = 2.0; C.x[l2 * 3 + 2] = 0.0;
    C.x[l3 * 3 + 0] = 0.0; C.x[l3 * 3 + 1] = 0.0; C.x[l3 * 3 + 2] = 2.0;
    for (size_t s : {l0, l1, l2, l3}) C.gm[s] = 1.0;
    std::vector<std::array<int, 3>> fRef, fNew;
    std::vector<char> vRef, vNew;
    ref_of3::frames(C.L, C.x, C.gm, fRef, vRef);
    of3::frames(C.L, C.x, C.gm, fNew, vNew);
    assert(fRef == fNew && vRef == vNew);
  }
}

static void assertFullOf3Parity(const Of3Case& C, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> U(-1.6f, 1.6f);

  for (bool rf3Mode : {false, true}) {
    const std::vector<double>* maskPtr = rf3Mode ? nullptr : &C.lossAtom;
    of3::DiffusionWeights W;
    W.bond = rf3Mode ? 0.0 : 1.2;
    W.rf3Lddt = rf3Mode;
    std::vector<double> dxRef(C.xt.size(), 0.0), dxNew(C.xt.size(), 0.0);
    const auto dRef = ref_of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 3.0, W, &dxRef, 1.15, {}, maskPtr);
    const auto dNew = of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 3.0, W, &dxNew, 1.15, {}, maskPtr);
    assertBitDouble(dNew.mse, dRef.mse, "of3::diffusionLoss.mse");
    assertBitDouble(dNew.bond, dRef.bond, "of3::diffusionLoss.bond");
    assertBitDouble(dNew.lddt, dRef.lddt, "of3::diffusionLoss.lddt");
    assertBitDouble(dNew.total, dRef.total, "of3::diffusionLoss.total");
    assertBitVec(dxNew, dxRef, "of3::diffusionLoss.dx");
  }

  assertBitDouble(of3::lddt(C.L, C.x, C.xt, C.gm), ref_of3::lddt(C.L, C.x, C.xt, C.gm), "of3::lddt");

  const size_t n = (size_t)C.L.n, n2 = n * n, A = C.L.atoms();
  std::vector<float> lg64(n2 * 64), lg50(A * 50);
  for (float& v : lg64) v = U(rng);
  for (float& v : lg50) v = U(rng);

  {
    std::vector<double> gRef(lg64.size(), 0.0), gNew(lg64.size(), 0.0);
    assertBitDouble(of3::distogramLoss(C.L, C.xt, C.gm, lg64.data(), 64, 0.03, gNew.data()),
                    ref_of3::distogramLoss(C.L, C.xt, C.gm, lg64.data(), 64, 0.03, gRef.data()),
                    "of3::distogramLoss");
    assertBitVec(gNew, gRef, "of3::distogramGrad");
  }
  {
    std::vector<double> gRef(lg50.size(), 0.0), gNew(lg50.size(), 0.0);
    assertBitDouble(of3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 0.5, gNew.data()),
                    ref_of3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 0.5, gRef.data()),
                    "of3::plddtLoss");
    assertBitVec(gNew, gRef, "of3::plddtGrad");
  }
  {
    std::vector<double> gRef(lg64.size(), 0.0), gNew(lg64.size(), 0.0);
    assertBitDouble(of3::pdeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, gNew.data()),
                    ref_of3::pdeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, gRef.data()),
                    "of3::pdeLoss");
    assertBitVec(gNew, gRef, "of3::pdeGrad");
  }
  {
    std::vector<double> gRef(lg64.size(), 0.0), gNew(lg64.size(), 0.0);
    assertBitDouble(of3::paeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, gNew.data()),
                    ref_of3::paeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, gRef.data()),
                    "of3::paeLoss");
    assertBitVec(gNew, gRef, "of3::paeGrad");
  }
}

int main(int argc, char** argv) {
  std::printf("Running boundary/tie/voxel-edge + 60 randomized 0-ULP differential tests for of3loss.h...\n");
  testExactBoundariesTiesAndVoxelEdges();
  for (int i = 0; i < 60; ++i) {
    const int nCh = 1 + (i % 4);
    const int res = 10 + (i % 28);
    const int nLig = i % 4;
    auto C = buildOf3Case(9100 + (uint64_t)i, nCh, res, nLig, 10, 8, (i % 2) == 0);
    assertFullOf3Parity(C, 19100 + (uint64_t)i);
  }
  std::printf("All 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  auto C = buildOf3Case(7788, 6, 170, 6, 16, 8, false);  // 1,116 tokens (~5.4k live atoms)
  const size_t n = (size_t)C.L.n, n2 = n * n, A = C.L.atoms();
  std::vector<float> lg64(n2 * 64, 0.1f), lg50(A * 50, 0.1f);
  std::vector<double> g64(lg64.size()), g50(lg50.size()), dx(C.xt.size());
  of3::DiffusionWeights W;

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

  std::printf("=== OpenFold3 Loss Suite Benchmark (1,116t 6-chain + 6 ligands, ~5.4k live atoms) ===\n");
  std::printf("%-48s | %10s | %10s | %8s\n", "Function", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-------------------------------------------------+------------+------------+---------\n");
  bench("of3::lddt (all-atom validation LDDT)", 4,
        [&] { return ref_of3::lddt(C.L, C.x, C.xt, C.gm); },
        [&] { return of3::lddt(C.L, C.x, C.xt, C.gm); });
  bench("of3::diffusionLoss (host smooth LDDT + MSE + dx)", 2,
        [&] { return ref_of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 3.0, W, &dx, 1.0).total; },
        [&] { return of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 3.0, W, &dx, 1.0).total; });
  bench("of3::plddtLoss (~5.4k atoms vs polymer refs)", 10,
        [&] { return ref_of3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 0.5, g50.data()); },
        [&] { return of3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 0.5, g50.data()); });
  bench("of3::frames (6 chains + 96 ligand atoms)", 40,
        [&] { std::vector<std::array<int, 3>> f; std::vector<char> v; ref_of3::frames(C.L, C.x, C.gm, f, v); return (double)v[0]; },
        [&] { std::vector<std::array<int, 3>> f; std::vector<char> v; of3::frames(C.L, C.x, C.gm, f, v); return (double)v[0]; });
  bench("of3::paeLoss (1116x1116 x 64, 16T baseline)", 4,
        [&] { return ref_of3::paeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, g64.data()); },
        [&] { return of3::paeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, g64.data()); });
  bench("of3::distogramLoss (1116x1116 x 64, 16T base)", 4,
        [&] { return ref_of3::distogramLoss(C.L, C.xt, C.gm, lg64.data(), 64, 0.03, g64.data()); },
        [&] { return of3::distogramLoss(C.L, C.xt, C.gm, lg64.data(), 64, 0.03, g64.data()); });
  bench("of3::pdeLoss (1116x1116 x 64, 16T baseline)", 4,
        [&] { return ref_of3::pdeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, g64.data()); },
        [&] { return of3::pdeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 0.5, g64.data()); });
  bench("of3::makeLayout (1,116t x 8 slots)", 80,
        [&] { return (double)ref_of3::makeLayout(C.L.n, C.L.dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(), C.isLig.data(), C.isMod.data(), C.asym.data(), nullptr).rep[0]; },
        [&] { return (double)of3::makeLayout(C.L.n, C.L.dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(), C.isLig.data(), C.isMod.data(), C.asym.data(), nullptr).rep[0]; });
  return 0;
}
