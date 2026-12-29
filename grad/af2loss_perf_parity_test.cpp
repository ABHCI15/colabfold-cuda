// Standalone 0-ULP (bit-exact memcmp == 0) parity + paired ABBA performance test for grad/af2loss.h.
// Compares grad::af2loss against a verbatim pre-optimization reference transcription across:
//   - N = 128, 256, 512, 768 residues built from real PDB structures (fixtures/5caj-crystal.pdb, 1brs-crystal.pdb)
//   - Clamped (1.0), unclamped (0.0), and mixed (0.7, 0.9) FAPE; fresh and reused/dirty/-0.0 Grads; W.pae = 0 and 0.1
//   - Missing heads, resolution-filtered heads, layers = 0/1/8, msaRows = 0/16/64, W.violation = 0/1
//   - Adversarial NaN/Inf (active & masked), negative/out-of-range aatype, exact bin & distance cutoff +/-1 ULP
//     boundaries, fractional masks, custom altPos14, sparse 50,000 A HashCSR boxes, and extreme 1e15 coordinates.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "af2loss.h"

namespace ref {

using grad::af2loss::AF2T_AMBIGUOUS14;
using grad::af2loss::AF2T_ATOM14_MASK;
using grad::af2loss::AF2T_ATOM14_TO_37;
using grad::af2loss::AF2T_ATOM37_MASK;
using grad::af2loss::AF2T_BOUND_HI;
using grad::af2loss::AF2T_BOUND_LO;
using grad::af2loss::AF2T_CHI_ATOMS37;
using grad::af2loss::AF2T_CHI_MASK;
using grad::af2loss::AF2T_CHI_PI_PERIODIC;
using grad::af2loss::AF2T_CN_LENGTH;
using grad::af2loss::AF2T_CN_STDDEV;
using grad::af2loss::AF2T_COS_CA_C_N;
using grad::af2loss::AF2T_COS_C_N_CA;
using grad::af2loss::AF2T_CYS_SG14;
using grad::af2loss::AF2T_GROUP_AMBIGUOUS;
using grad::af2loss::AF2T_GROUP_BASE37;
using grad::af2loss::AF2T_GROUP_MASK;
using grad::af2loss::AF2T_PRO;
using grad::af2loss::AF2T_SWAP14;
using grad::af2loss::AF2T_VDW37;
using grad::af2loss::GLY;
using grad::af2loss::Grads;
using grad::af2loss::Pred;
using grad::af2loss::Terms;
using grad::af2loss::Truth;
using grad::af2loss::Weights;
namespace detail = grad::af2loss::detail;

inline void parallelFor(int n, const std::function<void(int, int, int)>& f) {
  int T = std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32));
  T = std::min(T, std::max(1, n));
  std::vector<std::thread> ts;
  for (int w = 0; w < T; ++w) ts.emplace_back([&, w] { f((int)((long)n * w / T), (int)((long)n * (w + 1) / T), w); });
  for (auto& t : ts) t.join();
}
inline int workers(int n) { return std::min(std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32)), std::max(1, n)); }

inline void frameFrom3(const double* negX, const double* origin, const double* xy, double* r) {
  double e0[3], e1[3], e2[3];
  for (int k = 0; k < 3; ++k) e0[k] = origin[k] - negX[k];
  double n0 = std::sqrt(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e0[k] /= n0;
  for (int k = 0; k < 3; ++k) e1[k] = xy[k] - origin[k];
  double c = e1[0] * e0[0] + e1[1] * e0[1] + e1[2] * e0[2];
  for (int k = 0; k < 3; ++k) e1[k] -= c * e0[k];
  double n1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e1[k] /= n1;
  e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
  for (int i = 0; i < 3; ++i) { r[i * 3] = e0[i]; r[i * 3 + 1] = e1[i]; r[i * 3 + 2] = e2[i]; }
  for (int k = 0; k < 3; ++k) r[9 + k] = origin[k];
}
inline void rotDiag(double* r, double d0, double d1, double d2) {
  for (int i = 0; i < 3; ++i) { r[i * 3] *= d0; r[i * 3 + 1] *= d1; r[i * 3 + 2] *= d2; }
}
inline void toLocal(const double* r, const double* x, double* o) {
  double v[3] = {x[0] - r[9], x[1] - r[10], x[2] - r[11]};
  for (int j = 0; j < 3; ++j) o[j] = r[j] * v[0] + r[3 + j] * v[1] + r[6 + j] * v[2];
}
inline double dist(const double* a, const double* b, double eps) {
  double s = eps;
  for (int k = 0; k < 3; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
  return std::sqrt(s);
}
inline int clampAa(int a) { return a < 0 || a > 20 ? 20 : a; }

inline Truth makeTruth(int L, const std::vector<int>& aatype, const std::vector<double>& residueIndex,
                       const std::vector<double>& pos37, const std::vector<double>& mask37, double resolution) {
  Truth T;
  T.L = L; T.aatype = aatype; T.residueIndex = residueIndex; T.pos37 = pos37; T.mask37 = mask37; T.resolution = resolution;
  T.seqMask.assign(L, 1);
  T.gtFrames.assign((size_t)L * 96, 0); T.altFrames.assign((size_t)L * 96, 0); T.frameExists.assign((size_t)L * 8, 0);
  T.pos14.assign((size_t)L * 42, 0); T.altPos14.assign((size_t)L * 42, 0); T.exists14.assign((size_t)L * 14, 0);
  T.altExists14.assign((size_t)L * 14, 0); T.atomExists14.assign((size_t)L * 14, 0); T.ambiguous14.assign((size_t)L * 14, 0);
  T.atomExists37.assign((size_t)L * 37, 0);
  T.chi.assign((size_t)L * 8, 0); T.chiMask.assign((size_t)L * 4, 0);
  T.pseudoBeta.assign((size_t)L * 3, 0); T.pseudoBetaMask.assign(L, 0);
  for (int i = 0; i < L; ++i) {
    const int a = clampAa(aatype[i]);
    const double* p = &pos37[(size_t)i * 111];
    const double* m = &mask37[(size_t)i * 37];
    for (int k = 0; k < 14; ++k) {
      const double ex = AF2T_ATOM14_MASK[a * 14 + k];
      const int at = AF2T_ATOM14_TO_37[a * 14 + k];
      T.atomExists14[i * 14 + k] = ex;
      T.ambiguous14[i * 14 + k] = AF2T_AMBIGUOUS14[a * 14 + k];
      T.exists14[i * 14 + k] = ex * m[at];
      for (int c = 0; c < 3; ++c) T.pos14[(size_t)i * 42 + k * 3 + c] = T.exists14[i * 14 + k] != 0 ? p[at * 3 + c] * T.exists14[i * 14 + k] : 0.0;
    }
    for (int k = 0; k < 14; ++k) {
      const int s = AF2T_SWAP14[a * 14 + k];
      T.altExists14[i * 14 + k] = T.exists14[i * 14 + s];
      for (int c = 0; c < 3; ++c) T.altPos14[(size_t)i * 42 + k * 3 + c] = T.pos14[(size_t)i * 42 + s * 3 + c];
    }
    for (int k = 0; k < 37; ++k) T.atomExists37[i * 37 + k] = AF2T_ATOM37_MASK[a * 37 + k];
    for (int g = 0; g < 8; ++g) {
      const int* b = &AF2T_GROUP_BASE37[(a * 8 + g) * 3];
      T.frameExists[i * 8 + g] = std::min(m[b[0]], std::min(m[b[1]], m[b[2]])) * AF2T_GROUP_MASK[a * 8 + g];
      bool finite = true;
      for (int k = 0; k < 3; ++k) for (int c = 0; c < 3; ++c) finite &= std::isfinite(p[b[k] * 3 + c]);
      if (T.frameExists[i * 8 + g] == 0 && !finite) continue;
      double* r = &T.gtFrames[(size_t)i * 96 + g * 12];
      frameFrom3(p + b[0] * 3, p + b[1] * 3, p + b[2] * 3, r);
      if (g == 0) rotDiag(r, -1, 1, -1);
      double* q = &T.altFrames[(size_t)i * 96 + g * 12];
      std::copy(r, r + 12, q);
      if (AF2T_GROUP_AMBIGUOUS[a * 8 + g] > 0) rotDiag(q, 1, -1, -1);
    }
    for (int c = 0; c < 4; ++c) {
      const int* at = &AF2T_CHI_ATOMS37[(a * 4 + c) * 4];
      T.chiMask[i * 4 + c] = AF2T_CHI_MASK[a * 4 + c] * m[at[0]] * m[at[1]] * m[at[2]] * m[at[3]];
      if (T.chiMask[i * 4 + c] == 0) { T.chi[(size_t)i * 8 + c * 2] = 0; T.chi[(size_t)i * 8 + c * 2 + 1] = 1; continue; }
      double r[12], f[3];
      frameFrom3(p + at[1] * 3, p + at[2] * 3, p + at[0] * 3, r);
      toLocal(r, p + at[3] * 3, f);
      const double n = std::sqrt(f[2] * f[2] + f[1] * f[1]);
      T.chi[(size_t)i * 8 + c * 2] = n > 0 ? f[2] / n : 0;
      T.chi[(size_t)i * 8 + c * 2 + 1] = n > 0 ? f[1] / n : 1;
    }
    const int pb = aatype[i] == GLY ? 1 : 3;
    for (int c = 0; c < 3; ++c) T.pseudoBeta[i * 3 + c] = p[pb * 3 + c];
    T.pseudoBetaMask[i] = m[pb];
  }
  return T;
}

inline double fape(int nF, const double* F, const double* Ft, const double* fm, int nP, const double* X, const double* Xt,
                   const double* pm, double lengthScale, double clamp, double scale, double* dF, double* dX,
                   double eps = 1e-4) {
  double sf = 0, sp = 0;
  for (int f = 0; f < nF; ++f) sf += fm[f];
  for (int p = 0; p < nP; ++p) sp += pm[p];
  const double Z = eps + sf * sp;
  std::vector<int> live;
  for (int p = 0; p < nP; ++p) if (pm[p] != 0) live.push_back(p);
  const int W = workers(nF);
  std::vector<double> part(W, 0);
  std::vector<std::vector<double>> dXw(dX ? W : 0, std::vector<double>(dX ? (size_t)nP * 3 : 0, 0));
  parallelFor(nF, [&](int f0, int f1, int w) {
    double s = 0;
    for (int f = f0; f < f1; ++f) {
      if (fm[f] == 0) continue;
      const double* r = F + (size_t)f * 12; const double* rt = Ft + (size_t)f * 12;
      double dR[12] = {0};
      for (int p : live) {
        double lp[3], lt[3];
        toLocal(r, X + (size_t)p * 3, lp); toLocal(rt, Xt + (size_t)p * 3, lt);
        double d[3] = {lp[0] - lt[0], lp[1] - lt[1], lp[2] - lt[2]};
        double e = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps);
        const double wgt = fm[f] * pm[p] / lengthScale;
        bool cl = clamp > 0 && e > clamp;
        s += wgt * (cl ? clamp : e);
        if (cl || (!dF && !dX)) continue;
        const double g0 = scale * wgt / (Z * e);
        double g[3] = {g0 * d[0], g0 * d[1], g0 * d[2]};
        double v[3] = {X[p * 3] - r[9], X[p * 3 + 1] - r[10], X[p * 3 + 2] - r[11]};
        double dv[3];
        for (int i = 0; i < 3; ++i) {
          dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
          for (int j = 0; j < 3; ++j) dR[i * 3 + j] += v[i] * g[j];
        }
        if (dX) for (int c = 0; c < 3; ++c) dXw[w][(size_t)p * 3 + c] += dv[c];
        for (int c = 0; c < 3; ++c) dR[9 + c] -= dv[c];
      }
      if (dF) for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR[k];
    }
    part[w] = s;
  });
  if (dX) for (auto& b : dXw) for (size_t k = 0; k < b.size(); ++k) dX[k] += b[k];
  double s = 0;
  for (double v : part) s += v;
  return s / Z;
}

inline double softmaxXent(const double* logits, int K, int label, double scale, double* g) {
  int peak = 0;
  for (int k = 1; k < K; ++k) if (logits[k] > logits[peak]) peak = k;
  const double mx = logits[peak];
  double tail = 0;
  for (int k = 0; k < K; ++k) if (k != peak) tail += std::exp(logits[k] - mx);
  const double logZ = std::log1p(tail);
  if (g) for (int k = 0; k < K; ++k) {
    const double logp = (logits[k] - mx) - logZ;
    g[k] += scale * (k == label ? std::expm1(logp) : std::exp(logp));
  }
  return (mx - logits[label]) + logZ;
}
inline bool resolutionOk(const Truth& T, const Weights& W) { return T.resolution >= W.minResolution && T.resolution <= W.maxResolution; }

inline void unitBack(const double* v, double n, const double* g, double* out) {
  const double vg = v[0] * g[0] + v[1] * g[1] + v[2] * g[2];
  for (int k = 0; k < 3; ++k) out[k] = g[k] / n - v[k] * vg / (n * n * n);
}

inline double violationLoss(const Truth& T, const double* x, double scale, double* dx, Terms& out) {
  const int L = T.L;
  const double* ex = T.atomExists14.data();
  auto P = [&](int i, int k) { return x + (size_t)i * 42 + k * 3; };
  auto D = [&](int i, int k) { return dx + (size_t)i * 42 + k * 3; };
  double numAtoms = 0;
  for (int k = 0; k < L * 14; ++k) numAtoms += ex[k];
  double sCN = 0, mCN = 0, sCACN = 0, mCACN = 0, sCNCA = 0, mCNCA = 0;
  std::vector<double> lenCN(L), lenCAC(L), lenNCA(L), errCN(L), errCACN(L), errCNCA(L), cos1(L), cos2(L), gtL(L), sdL(L);
  std::vector<double> mkCN(L, 0), mkCACN(L, 0), mkCNCA(L, 0);
  const double tol = 12;
  for (int i = 0; i + 1 < L; ++i) {
    const double gap = (T.residueIndex[i + 1] - T.residueIndex[i]) == 1.0 ? 1 : 0;
    mkCN[i] = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    mkCACN[i] = ex[i * 14 + 1] * ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    mkCNCA[i] = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * ex[(i + 1) * 14 + 1] * gap;
    if (mkCN[i] == 0 && mkCACN[i] == 0 && mkCNCA[i] == 0) continue;
    const bool pro = T.aatype[i + 1] == AF2T_PRO;
    const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
    lenCN[i] = dist(c, n, 1e-6);
    double u2[3];
    for (int k = 0; k < 3; ++k) u2[k] = (n[k] - c[k]) / lenCN[i];
    if (mkCN[i] > 0) {
      gtL[i] = pro ? AF2T_CN_LENGTH[1] : AF2T_CN_LENGTH[0]; sdL[i] = pro ? AF2T_CN_STDDEV[1] : AF2T_CN_STDDEV[0];
      errCN[i] = std::sqrt(1e-6 + (lenCN[i] - gtL[i]) * (lenCN[i] - gtL[i]));
      sCN += mkCN[i] * std::max(0.0, errCN[i] - tol * sdL[i]); mCN += mkCN[i];
    }
    if (mkCACN[i] > 0) {
      lenCAC[i] = dist(ca, c, 1e-6);
      double u1[3];
      for (int k = 0; k < 3; ++k) u1[k] = (ca[k] - c[k]) / lenCAC[i];
      cos1[i] = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
      errCACN[i] = std::sqrt(1e-6 + (cos1[i] - AF2T_COS_CA_C_N[0]) * (cos1[i] - AF2T_COS_CA_C_N[0]));
      sCACN += mkCACN[i] * std::max(0.0, errCACN[i] - tol * AF2T_CN_STDDEV[0]); mCACN += mkCACN[i];
    }
    if (mkCNCA[i] > 0) {
      lenNCA[i] = dist(n, ca2, 1e-6);
      double u3[3];
      for (int k = 0; k < 3; ++k) u3[k] = (ca2[k] - n[k]) / lenNCA[i];
      cos2[i] = -(u2[0] * u3[0] + u2[1] * u3[1] + u2[2] * u3[2]);
      errCNCA[i] = std::sqrt(1e-6 + (cos2[i] - AF2T_COS_C_N_CA[0]) * (cos2[i] - AF2T_COS_C_N_CA[0]));
      sCNCA += mkCNCA[i] * std::max(0.0, errCNCA[i] - tol * AF2T_COS_C_N_CA[1]); mCNCA += mkCNCA[i];
    }
  }
  out.bondCN = sCN / (mCN + 1e-6); out.angleCACN = sCACN / (mCACN + 1e-6); out.angleCNCA = sCNCA / (mCNCA + 1e-6);
  if (dx) {
    for (int i = 0; i + 1 < L; ++i) {
      if (mkCN[i] == 0 && mkCACN[i] == 0 && mkCNCA[i] == 0) continue;
      const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
      double vCN[3], vCAC[3] = {0, 0, 0}, vNCA[3] = {0, 0, 0};
      for (int k = 0; k < 3; ++k) vCN[k] = n[k] - c[k];
      double gLenCN = 0;
      double gU1[3] = {0, 0, 0}, gU2[3] = {0, 0, 0}, gU3[3] = {0, 0, 0};
      bool hasU1 = false, hasU2 = false, hasU3 = false;
      if (mkCN[i] > 0 && errCN[i] - tol * sdL[i] > 0) gLenCN += scale * mkCN[i] / (mCN + 1e-6) * (lenCN[i] - gtL[i]) / errCN[i];
      if (mkCACN[i] > 0 && errCACN[i] - tol * AF2T_CN_STDDEV[0] > 0) {
        const double g = scale * mkCACN[i] / (mCACN + 1e-6) * (cos1[i] - AF2T_COS_CA_C_N[0]) / errCACN[i];
        for (int k = 0; k < 3; ++k) { vCAC[k] = ca[k] - c[k]; gU1[k] += g * vCN[k] / lenCN[i]; gU2[k] += g * vCAC[k] / lenCAC[i]; }
        hasU1 = hasU2 = true;
      }
      if (mkCNCA[i] > 0 && errCNCA[i] - tol * AF2T_COS_C_N_CA[1] > 0) {
        const double g = scale * mkCNCA[i] / (mCNCA + 1e-6) * (cos2[i] - AF2T_COS_C_N_CA[0]) / errCNCA[i];
        for (int k = 0; k < 3; ++k) { vNCA[k] = ca2[k] - n[k]; gU2[k] -= g * vNCA[k] / lenNCA[i]; gU3[k] -= g * vCN[k] / lenCN[i]; }
        hasU2 = hasU3 = true;
      }
      if (gLenCN != 0 || hasU2) {
        double b[3] = {0, 0, 0};
        if (hasU2) unitBack(vCN, lenCN[i], gU2, b);
        for (int k = 0; k < 3; ++k) {
          const double gCN = (gLenCN != 0 ? gLenCN * vCN[k] / lenCN[i] : 0.0) + b[k];
          D(i + 1, 0)[k] += gCN; D(i, 2)[k] -= gCN;
        }
      }
      if (hasU1) {
        double a[3]; unitBack(vCAC, lenCAC[i], gU1, a);
        for (int k = 0; k < 3; ++k) { D(i, 1)[k] += a[k]; D(i, 2)[k] -= a[k]; }
      }
      if (hasU3) {
        double cc[3]; unitBack(vNCA, lenNCA[i], gU3, cc);
        for (int k = 0; k < 3; ++k) { D(i + 1, 1)[k] += cc[k]; D(i + 1, 0)[k] -= cc[k]; }
      }
    }
  }
  std::vector<double> radius((size_t)L * 14);
  for (int i = 0; i < L; ++i)
    for (int k = 0; k < 14; ++k) radius[i * 14 + k] = ex[i * 14 + k] * AF2T_VDW37[AF2T_ATOM14_TO_37[clampAa(T.aatype[i]) * 14 + k]];
  const double clashScale = 2 / (1e-6 + numAtoms);
  const int W = workers(L);
  std::vector<double> part(W, 0.0);

  bool useExactFallback = (L <= 16);
  double maxRadius = 0.0;
  std::vector<detail::ActiveAtom> activeAtoms;
  std::vector<uint32_t> resStart((size_t)L + 1, 0);
  if (!useExactFallback) {
    activeAtoms.reserve((size_t)L * 10);
    for (int i = 0; i < L && !useExactFallback; ++i) {
      resStart[i] = (uint32_t)activeAtoms.size();
      const double ri = T.residueIndex[i];
      for (int a = 0; a < 14; ++a) {
        if (ex[i * 14 + a] == 0) continue;
        const double* p = P(i, a);
        const double rad = radius[i * 14 + a];
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            std::fabs(p[0]) >= detail::CLASH_COORD_LIMIT || std::fabs(p[1]) >= detail::CLASH_COORD_LIMIT ||
            std::fabs(p[2]) >= detail::CLASH_COORD_LIMIT || !std::isfinite(rad) ||
            std::fabs(rad) >= detail::CLASH_RAD_LIMIT) {
          useExactFallback = true;
          break;
        }
        if (rad > maxRadius) maxRadius = rad;
        activeAtoms.push_back({p[0], p[1], p[2], rad, ri, i, (uint8_t)a});
      }
    }
    resStart[L] = (uint32_t)activeAtoms.size();
  }
  const double maxCutoff = 2.0 * maxRadius - 1.5;
  if (!std::isfinite(maxCutoff) || !std::isfinite(maxCutoff + 0.01)) useExactFallback = true;
  if (!useExactFallback && activeAtoms.size() <= 64) useExactFallback = true;

  if (useExactFallback) {
    std::vector<std::vector<double>> dxw(dx ? W : 0, std::vector<double>(dx ? (size_t)L * 42 : 0, 0.0));
    parallelFor(L, [&](int i0, int i1, int w) {
      double s = 0.0;
      for (int i = i0; i < i1; ++i)
        for (int j = 0; j < L; ++j) {
          if (!(T.residueIndex[i] < T.residueIndex[j])) continue;
          const bool next = T.residueIndex[i] + 1 == T.residueIndex[j];
          for (int a = 0; a < 14; ++a) {
            if (ex[i * 14 + a] == 0) continue;
            for (int b = 0; b < 14; ++b) {
              if (ex[j * 14 + b] == 0) continue;
              if (next && a == 2 && b == 0) continue;
              if (a == AF2T_CYS_SG14 && b == AF2T_CYS_SG14) continue;
              const double* p = P(i, a); const double* q = P(j, b);
              const double d = dist(p, q, 1e-10);
              const double e = radius[i * 14 + a] + radius[j * 14 + b] - 1.5 - d;
              if (e <= 0) continue;
              s += e;
              if (dx) {
                const double g = -scale * clashScale / d;
                for (int k = 0; k < 3; ++k) {
                  dxw[w][(size_t)i * 42 + a * 3 + k] += g * (p[k] - q[k]);
                  dxw[w][(size_t)j * 42 + b * 3 + k] -= g * (p[k] - q[k]);
                }
              }
            }
          }
        }
      part[w] = s;
    });
    if (dx) for (auto& b : dxw) for (size_t k = 0; k < b.size(); ++k) dx[k] += b[k];
  } else if (maxCutoff > 0.0) {
    std::vector<double> chunkDx(dx ? (size_t)L * 42 : 0, 0.0);
    std::vector<uint32_t> touchedStamp(dx ? (size_t)L * 14 : 0, 0);
    std::vector<uint32_t> touchedAtoms;
    uint32_t touchGen = 0;
    auto touch = [&](int res, int atom) -> double* {
      const uint32_t aid = (uint32_t)res * 14u + (uint32_t)atom;
      if (touchedStamp[aid] != touchGen) {
        touchedStamp[aid] = touchGen;
        touchedAtoms.push_back(aid);
      }
      return &chunkDx[(size_t)aid * 3];
    };
    auto flushChunk = [&]() {
      for (uint32_t aid : touchedAtoms) {
        double* src = &chunkDx[(size_t)aid * 3];
        double* dst = &dx[(size_t)aid * 3];
        dst[0] += src[0]; dst[1] += src[1]; dst[2] += src[2];
        src[0] = 0.0; src[1] = 0.0; src[2] = 0.0;
      }
      touchedAtoms.clear();
    };
    detail::ClashSpatialGrid grid;
    grid.build(activeAtoms, maxCutoff + 0.01);
    std::vector<detail::ClashHit> resHits;
    for (int w = 0; w < W; ++w) {
      const int i0 = (int)((long)L * w / W), i1 = (int)((long)L * (w + 1) / W);
      double s = 0.0;
      if (dx) {
        if (++touchGen == 0) { std::fill(touchedStamp.begin(), touchedStamp.end(), 0); touchGen = 1; }
      }
      for (int i = i0; i < i1; ++i) {
        resHits.clear();
        const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
        if (aBeg == aEnd) continue;
        const double ri = T.residueIndex[i];
        const double riNext = ri + 1.0;
        for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
          const detail::ActiveAtom& pa = activeAtoms[ai];
          grid.forEachNeighborCell(pa.x, pa.y, pa.z, [&](uint32_t cBeg, uint32_t cEnd) {
            for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
              const detail::ActiveAtom& qb = grid.cellAtoms[ci];
              if (!(ri < qb.resIdx)) continue;
              if (pa.atom == AF2T_CYS_SG14 && qb.atom == AF2T_CYS_SG14) continue;
              if (riNext == qb.resIdx && pa.atom == 2 && qb.atom == 0) continue;
              const double rCut = pa.rad + qb.rad - 1.5;
              if (!(rCut > 0.0)) continue;
              const double d0 = pa.x - qb.x;
              const double d1 = pa.y - qb.y;
              const double d2 = pa.z - qb.z;
              double sDist = 1e-10; sDist += d0 * d0; sDist += d1 * d1; sDist += d2 * d2;
              const double rSup = rCut + 1e-6;
              if (sDist >= rSup * rSup) continue;
              const double d = std::sqrt(sDist);
              const double e = rCut - d;
              if (e <= 0.0) continue;
              const uint64_t key = ((uint64_t)(uint32_t)qb.res << 8) | ((uint64_t)pa.atom << 4) | (uint64_t)qb.atom;
              resHits.push_back({key, qb.res, pa.atom, qb.atom, d, e});
            }
          });
        }
        if (!resHits.empty()) {
          if (resHits.size() > 1) {
            std::sort(resHits.begin(), resHits.end(),
                      [](const detail::ClashHit& u, const detail::ClashHit& v) { return u.sortKey < v.sortKey; });
          }
          for (const detail::ClashHit& h : resHits) {
            s += h.e;
            if (dx) {
              const double g = -scale * clashScale / h.d;
              const double* p = P(i, h.a); const double* q = P(h.j, h.b);
              double* da = touch(i, h.a);
              for (int k = 0; k < 3; ++k) da[k] += g * (p[k] - q[k]);
              double* db = touch(h.j, h.b);
              for (int k = 0; k < 3; ++k) db[k] -= g * (p[k] - q[k]);
            }
          }
        }
      }
      part[w] = s;
      if (dx) flushChunk();
    }
    if (dx && W > 0) for (size_t k = 0; k < (size_t)L * 42; ++k) dx[k] += 0.0;
  } else {
    if (dx && W > 0) for (size_t k = 0; k < (size_t)L * 42; ++k) dx[k] += 0.0;
  }
  double clash = 0;
  for (double v : part) clash += v;
  double within = 0;
  for (int i = 0; i < L; ++i) {
    const int t = clampAa(T.aatype[i]);
    for (int a = 0; a < 14; ++a)
      for (int b = 0; b < 14; ++b) {
        if (a == b || ex[i * 14 + a] == 0 || ex[i * 14 + b] == 0) continue;
        const double* p = P(i, a); const double* q = P(i, b);
        const double d = dist(p, q, 1e-10);
        const double lo = AF2T_BOUND_LO[(t * 14 + a) * 14 + b], hi = AF2T_BOUND_HI[(t * 14 + a) * 14 + b];
        double l = 0, gd = 0;
        if (lo - d > 0) { l += lo - d; gd -= 1; }
        if (d - hi > 0) { l += d - hi; gd += 1; }
        within += l;
        if (dx && gd != 0) {
          const double g = scale * clashScale * gd / d;
          for (int k = 0; k < 3; ++k) { D(i, a)[k] += g * (p[k] - q[k]); D(i, b)[k] -= g * (p[k] - q[k]); }
        }
      }
  }
  out.clash = 2 * clash; out.within = 2 * within;
  out.violation = out.bondCN + out.angleCACN + out.angleCNCA + (out.clash + out.within) / (1e-6 + numAtoms);
  return out.violation;
}

inline std::vector<double> optimalRenaming(const Truth& T, const double* x) {
  const int L = T.L;
  std::vector<double> alt(L, 0);
  std::vector<int> amb;
  for (int i = 0; i < L; ++i) for (int a = 0; a < 14; ++a) if (T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0) { amb.push_back(i); break; }
  parallelFor((int)amb.size(), [&](int u0, int u1, int) {
    for (int u = u0; u < u1; ++u) {
      const int i = amb[u];
      double s = 0, sa = 0;
      for (int a = 0; a < 14; ++a) {
        if (!(T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0)) continue;
        for (int j = 0; j < L; ++j)
          for (int b = 0; b < 14; ++b) {
            if (!(T.exists14[j * 14 + b] > 0 && T.ambiguous14[j * 14 + b] == 0)) continue;
            const double dp = dist(x + (size_t)i * 42 + a * 3, x + (size_t)j * 42 + b * 3, 1e-10);
            const double dg = dist(&T.pos14[(size_t)i * 42 + a * 3], &T.pos14[(size_t)j * 42 + b * 3], 1e-10);
            const double da = dist(&T.altPos14[(size_t)i * 42 + a * 3], &T.altPos14[(size_t)j * 42 + b * 3], 1e-10);
            s += std::sqrt(1e-10 + (dp - dg) * (dp - dg)); sa += std::sqrt(1e-10 + (dp - da) * (dp - da));
          }
      }
      alt[i] = sa < s ? 1 : 0;
    }
  });
  return alt;
}

inline std::vector<double> lddtCa(const Truth& T, const double* x14) {
  const int L = T.L;
  std::vector<double> out(L);
  for (int i = 0; i < L; ++i) {
    double num = 0, den = 0;
    const double mi = T.mask37[(size_t)i * 37 + 1];
    double pi[3], ti[3];
    for (int k = 0; k < 3; ++k) { pi[k] = x14[(size_t)i * 42 + 3 + k] * AF2T_ATOM37_MASK[clampAa(T.aatype[i]) * 37 + 1]; ti[k] = T.pos37[(size_t)i * 111 + 3 + k]; }
    for (int j = 0; j < L; ++j) {
      if (j == i) continue;
      double pj[3], tj[3];
      for (int k = 0; k < 3; ++k) { pj[k] = x14[(size_t)j * 42 + 3 + k] * AF2T_ATOM37_MASK[clampAa(T.aatype[j]) * 37 + 1]; tj[k] = T.pos37[(size_t)j * 111 + 3 + k]; }
      const double dt = dist(ti, tj, 1e-10), dp = dist(pi, pj, 1e-10);
      const double w = (dt < 15 ? 1 : 0) * mi * T.mask37[(size_t)j * 37 + 1];
      const double l1 = std::fabs(dt - dp);
      num += w * 0.25 * ((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
      den += w;
    }
    out[i] = (1e-10 + num) / (1e-10 + den);
  }
  return out;
}

inline Terms af2Loss(const Truth& T, const Pred& P, const Weights& W, Grads& G) {
  const int L = T.L, NL = P.layers;
  const size_t nLayers = NL > 0 ? (size_t)NL : 0;
  Terms out;
  auto zeros = [](std::vector<double>& v, size_t n) { v.assign(n, 0); };
  zeros(G.traj, nLayers * L * 12); zeros(G.scFrames, (size_t)L * 96); zeros(G.pos14, (size_t)L * 42);
  zeros(G.angles, nLayers * L * 14); zeros(G.unnormAngles, nLayers * L * 14);
  std::vector<double> bbMask(L), gtBb((size_t)L * 12);
  for (int i = 0; i < L; ++i) { bbMask[i] = T.frameExists[i * 8]; std::copy(&T.gtFrames[(size_t)i * 96], &T.gtFrames[(size_t)i * 96] + 12, &gtBb[(size_t)i * 12]); }
  std::vector<double> gtT((size_t)L * 3);
  for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) gtT[i * 3 + c] = gtBb[(size_t)i * 12 + 9 + c];
  if (NL > 0) {
    const double wBb = W.structure * (1 - W.sidechainFrac) / NL;
    for (int l = 0; l < NL; ++l) {
      const double* F = P.traj + (size_t)l * L * 12;
      std::vector<double> X((size_t)L * 3), dX((size_t)L * 3, 0);
      for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) X[i * 3 + c] = F[(size_t)i * 12 + 9 + c];
      double* dF = &G.traj[(size_t)l * L * 12];
      const double u = T.useClampedFape;
      double v = 0;
      if (u != 0) v += u * fape(L, F, gtBb.data(), bbMask.data(), L, X.data(), gtT.data(), bbMask.data(), W.fapeScale, W.fapeClamp, wBb * u, dF, dX.data());
      if (u != 1) v += (1 - u) * fape(L, F, gtBb.data(), bbMask.data(), L, X.data(), gtT.data(), bbMask.data(), W.fapeScale, 0, wBb * (1 - u), dF, dX.data());
      for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) dF[(size_t)i * 12 + 9 + c] += dX[i * 3 + c];
      out.bbFape += v / NL;
      if (l == NL - 1) out.bbFapeLast = v;
    }
  }
  out.altNamingIsBetter = ref::optimalRenaming(T, P.pos14);
  {
    std::vector<double> gtF((size_t)L * 96), gtX((size_t)L * 42), gtM((size_t)L * 14);
    for (int i = 0; i < L; ++i) {
      const bool alt = out.altNamingIsBetter[i] > 0.5;
      for (int k = 0; k < 96; ++k) gtF[(size_t)i * 96 + k] = alt ? T.altFrames[(size_t)i * 96 + k] : T.gtFrames[(size_t)i * 96 + k];
      for (int k = 0; k < 42; ++k) gtX[(size_t)i * 42 + k] = alt ? T.altPos14[(size_t)i * 42 + k] : T.pos14[(size_t)i * 42 + k];
      for (int k = 0; k < 14; ++k) gtM[(size_t)i * 14 + k] = alt ? T.altExists14[i * 14 + k] : T.exists14[i * 14 + k];
    }
    out.scFape = fape(L * 8, P.scFrames, gtF.data(), T.frameExists.data(), L * 14, P.pos14, gtX.data(), gtM.data(),
                      W.scScale, W.scClamp, W.structure * W.sidechainFrac, G.scFrames.data(), G.pos14.data());
  }
  if (NL > 0) {
    double chiDen = 0, seqDen = 0;
    for (int i = 0; i < L; ++i) { for (int c = 0; c < 4; ++c) chiDen += T.chiMask[i * 4 + c]; seqDen += T.seqMask[i]; }
    chiDen = chiDen * NL + 1e-10; seqDen = seqDen * NL * 7 + 1e-10;
    double chi = 0, nrm = 0;
    for (int l = 0; l < NL; ++l)
      for (int i = 0; i < L; ++i) {
        const int a = clampAa(T.aatype[i]);
        for (int c = 0; c < 4; ++c) {
          const double m = T.chiMask[i * 4 + c];
          if (m == 0) continue;
          const size_t o = ((size_t)l * L + i) * 14 + (3 + c) * 2;
          const double* p = P.angles + o;
          const double ts = T.chi[(size_t)i * 8 + c * 2], tc = T.chi[(size_t)i * 8 + c * 2 + 1];
          const double sh = 1 - 2 * AF2T_CHI_PI_PERIODIC[a * 4 + c];
          const double e1 = (ts - p[0]) * (ts - p[0]) + (tc - p[1]) * (tc - p[1]);
          const double e2 = (sh * ts - p[0]) * (sh * ts - p[0]) + (sh * tc - p[1]) * (sh * tc - p[1]);
          const double f = e1 <= e2 ? 1 : sh;
          chi += m * std::min(e1, e2);
          const double g = W.structure * W.chi * m / chiDen * 2;
          G.angles[o] += g * (p[0] - f * ts); G.angles[o + 1] += g * (p[1] - f * tc);
        }
        for (int k = 0; k < 7; ++k) {
          const size_t o = ((size_t)l * L + i) * 14 + k * 2;
          const double* u = P.unnormAngles + o;
          const double n = std::sqrt(u[0] * u[0] + u[1] * u[1] + 1e-6);
          nrm += T.seqMask[i] * std::fabs(n - 1);
          const double g = W.structure * W.angleNorm * T.seqMask[i] / seqDen * (n > 1 ? 1 : n < 1 ? -1 : 0) / n;
          G.unnormAngles[o] += g * u[0]; G.unnormAngles[o + 1] += g * u[1];
        }
      }
    out.chi = chi / chiDen; out.angleNorm = nrm / seqDen;
  }
  if (W.violation != 0) ref::violationLoss(T, P.pos14, W.structure * W.violation, G.pos14.data(), out);
  else ref::violationLoss(T, P.pos14, 0, nullptr, out);
  out.structure = (1 - W.sidechainFrac) * out.bbFape + W.sidechainFrac * out.scFape + W.chi * out.chi +
                  W.angleNorm * out.angleNorm + W.violation * out.violation;
  out.total = W.structure * out.structure;
  zeros(G.distogram, P.distogram ? (size_t)L * L * 64 : 0);
  if (!G.distogram.empty()) {
    double den = 1e-6, s = 0;
    for (int i = 0; i < L; ++i) for (int j = 0; j < L; ++j) den += T.pseudoBetaMask[i] * T.pseudoBetaMask[j];
    for (int i = 0; i < L; ++i)
      for (int j = 0; j < L; ++j) {
        const double m = T.pseudoBetaMask[i] * T.pseudoBetaMask[j];
        if (m == 0) continue;
        double d2 = 0;
        for (int c = 0; c < 3; ++c) d2 += (T.pseudoBeta[i * 3 + c] - T.pseudoBeta[j * 3 + c]) * (T.pseudoBeta[i * 3 + c] - T.pseudoBeta[j * 3 + c]);
        int bin = 0;
        for (int b = 0; b < 63; ++b) { const double br = 2.3125 + (21.6875 - 2.3125) * b / 62; if (d2 > br * br) ++bin; }
        const size_t o = ((size_t)i * L + j) * 64;
        s += m * softmaxXent(P.distogram + o, 64, bin, W.distogram * m / den, &G.distogram[o]);
      }
    out.distogram = s / den; out.total += W.distogram * out.distogram;
  }
  const size_t R = P.maskedMsa ? (size_t)P.msaRows * L : 0;
  zeros(G.maskedMsa, R * 23);
  if (R > 0) {
    double den = 1e-8, s = 0;
    for (size_t r = 0; r < R; ++r) den += P.bertMask[r];
    for (size_t r = 0; r < R; ++r) {
      const double m = P.bertMask[r];
      if (m == 0) continue;
      s += m * softmaxXent(P.maskedMsa + r * 23, 23, P.trueMsa[r], W.maskedMsa * m / den, &G.maskedMsa[r * 23]);
    }
    out.maskedMsa = s / den; out.total += W.maskedMsa * out.maskedMsa;
  }
  const bool resOk = ref::resolutionOk(T, W);
  out.lddtCa = ref::lddtCa(T, P.pos14);
  zeros(G.plddt, P.plddt ? (size_t)L * 50 : 0);
  if (resOk && !G.plddt.empty()) {
    double den = 1e-8, s = 0;
    for (int i = 0; i < L; ++i) den += T.mask37[(size_t)i * 37 + 1];
    for (int i = 0; i < L; ++i) {
      const double m = T.mask37[(size_t)i * 37 + 1];
      if (m == 0) continue;
      const int bin = std::min((int)std::floor(out.lddtCa[i] * 50), 49);
      s += m * softmaxXent(P.plddt + (size_t)i * 50, 50, bin, W.plddt * m / den, &G.plddt[(size_t)i * 50]);
    }
    out.plddt = s / den; out.total += W.plddt * out.plddt;
  }
  zeros(G.resolved, P.resolved ? (size_t)L * 37 : 0);
  if (resOk && !G.resolved.empty()) {
    double den = 1e-8, s = 0;
    for (int k = 0; k < L * 37; ++k) den += T.atomExists37[k];
    for (int k = 0; k < L * 37; ++k) {
      const double e = T.atomExists37[k];
      if (e == 0) continue;
      const double z = P.resolved[k], y = T.mask37[k];
      const double t = std::exp(-std::fabs(z)), tail = t / (1 + t);
      s += e * (std::log1p(t) + (z >= 0 ? (1 - y) * z : -y * z));
      G.resolved[k] += W.resolved * e / den * (z >= 0 ? (1 - y) - tail : tail - y);
    }
    out.resolved = s / den; out.total += W.resolved * out.resolved;
  }
  zeros(G.pae, P.pae && NL > 0 ? (size_t)L * L * 64 : 0);
  if (resOk && !G.pae.empty()) {
    const double* F = P.traj + (size_t)(NL - 1) * L * 12;
    double den = 1e-8, s = 0;
    for (int i = 0; i < L; ++i) for (int j = 0; j < L; ++j) den += bbMask[i] * bbMask[j];
    for (int i = 0; i < L; ++i)
      for (int j = 0; j < L; ++j) {
        const double m = bbMask[i] * bbMask[j];
        if (m == 0) continue;
        double a[3], b[3];
        toLocal(F + (size_t)i * 12, F + (size_t)j * 12 + 9, a); toLocal(&gtBb[(size_t)i * 12], &gtBb[(size_t)j * 12 + 9], b);
        const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
        int bin = 0;
        for (int k = 0; k < 63; ++k) { const double br = 31.0 * k / 62; if (e2 > br * br) ++bin; }
        const size_t o = ((size_t)i * L + j) * 64;
        s += m * softmaxXent(P.pae + o, 64, bin, W.pae * m / den, &G.pae[o]);
      }
    out.pae = s / den; out.total += W.pae * out.pae;
  }
  return out;
}

}  // namespace ref

static uint64_t gChecks = 0;
static uint64_t gMismatches = 0;

static bool bitEq(double a, double b) {
  ++gChecks;
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

static void checkScalar(const char* label, const char* field, double opt, double want) {
  if (!bitEq(opt, want)) {
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &opt, 8); std::memcpy(&ub, &want, 8);
    if (gMismatches < 20) {
      std::fprintf(stderr, "FAIL %s (%s): opt=%.17g (0x%016llx) != ref=%.17g (0x%016llx)\n",
                   label, field, opt, (unsigned long long)ua, want, (unsigned long long)ub);
    }
    ++gMismatches;
  }
}

static void checkVec(const char* label, const char* field, const std::vector<double>& opt,
                     const std::vector<double>& want) {
  if (opt.size() != want.size()) {
    std::fprintf(stderr, "FAIL %s (%s): size %zu != %zu\n", label, field, opt.size(), want.size());
    ++gMismatches;
    return;
  }
  gChecks += opt.size();
  if (opt.empty() || std::memcmp(opt.data(), want.data(), opt.size() * sizeof(double)) == 0) return;
  for (size_t i = 0; i < opt.size(); ++i) {
    if (std::isnan(opt[i]) && std::isnan(want[i])) continue;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &opt[i], 8); std::memcpy(&ub, &want[i], 8);
    if (ua != ub) {
      if (gMismatches < 20) {
        std::fprintf(stderr, "FAIL %s (%s[%zu]): opt=%.17g (0x%016llx) != ref=%.17g (0x%016llx)\n",
                     label, field, i, opt[i], (unsigned long long)ua, want[i], (unsigned long long)ub);
      }
      ++gMismatches;
    }
  }
}

static void verifyFullLoss(const char* label, const grad::af2loss::Truth& T, const grad::af2loss::Pred& P,
                           const grad::af2loss::Weights& W, const grad::af2loss::Grads* seedG = nullptr) {
  grad::af2loss::Grads gOpt, gRef;
  if (seedG) { gOpt = *seedG; gRef = *seedG; }
  const auto tOpt = grad::af2loss::af2Loss(T, P, W, gOpt);
  const auto tRef = ref::af2Loss(T, P, W, gRef);

  checkScalar(label, "bbFape", tOpt.bbFape, tRef.bbFape);
  checkScalar(label, "bbFapeLast", tOpt.bbFapeLast, tRef.bbFapeLast);
  checkScalar(label, "scFape", tOpt.scFape, tRef.scFape);
  checkScalar(label, "chi", tOpt.chi, tRef.chi);
  checkScalar(label, "angleNorm", tOpt.angleNorm, tRef.angleNorm);
  checkScalar(label, "violation", tOpt.violation, tRef.violation);
  checkScalar(label, "bondCN", tOpt.bondCN, tRef.bondCN);
  checkScalar(label, "angleCACN", tOpt.angleCACN, tRef.angleCACN);
  checkScalar(label, "angleCNCA", tOpt.angleCNCA, tRef.angleCNCA);
  checkScalar(label, "clash", tOpt.clash, tRef.clash);
  checkScalar(label, "within", tOpt.within, tRef.within);
  checkScalar(label, "distogram", tOpt.distogram, tRef.distogram);
  checkScalar(label, "maskedMsa", tOpt.maskedMsa, tRef.maskedMsa);
  checkScalar(label, "plddt", tOpt.plddt, tRef.plddt);
  checkScalar(label, "resolved", tOpt.resolved, tRef.resolved);
  checkScalar(label, "pae", tOpt.pae, tRef.pae);
  checkScalar(label, "structure", tOpt.structure, tRef.structure);
  checkScalar(label, "total", tOpt.total, tRef.total);
  checkVec(label, "altNamingIsBetter", tOpt.altNamingIsBetter, tRef.altNamingIsBetter);
  checkVec(label, "lddtCa", tOpt.lddtCa, tRef.lddtCa);

  checkVec(label, "G.traj", gOpt.traj, gRef.traj);
  checkVec(label, "G.scFrames", gOpt.scFrames, gRef.scFrames);
  checkVec(label, "G.pos14", gOpt.pos14, gRef.pos14);
  checkVec(label, "G.angles", gOpt.angles, gRef.angles);
  checkVec(label, "G.unnormAngles", gOpt.unnormAngles, gRef.unnormAngles);
  checkVec(label, "G.distogram", gOpt.distogram, gRef.distogram);
  checkVec(label, "G.maskedMsa", gOpt.maskedMsa, gRef.maskedMsa);
  checkVec(label, "G.plddt", gOpt.plddt, gRef.plddt);
  checkVec(label, "G.resolved", gOpt.resolved, gRef.resolved);
  checkVec(label, "G.pae", gOpt.pae, gRef.pae);
}

static void readPdb(const std::string& path, std::vector<int>& aa, std::vector<double>& ri,
                    std::vector<double>& pos, std::vector<double>& mask) {
  std::ifstream f(path);
  if (!f) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
  std::map<std::string, int> res, atom;
  for (int t = 0; t < 21; ++t) res[grad::af2loss::AF2T_RESNAMES[t]] = t;
  for (int k = 0; k < 37; ++k) atom[grad::af2loss::AF2T_ATOM37_NAMES[k]] = k;
  std::string line, lastKey; char lastChain = 0; int chainIdx = -1, offset = 0;
  while (std::getline(f, line)) {
    if (line.compare(0, 4, "ATOM") != 0 || line.size() < 54) continue;
    if (line[16] != ' ' && line[16] != 'A') continue;
    std::string rn = line.substr(17, 3), an = line.substr(12, 4);
    an.erase(0, an.find_first_not_of(' ')); an.erase(an.find_last_not_of(' ') + 1);
    if (!res.count(rn) || rn == "UNK") continue;
    const char chain = line[21];
    const std::string key = line.substr(21, 6);
    const int num = std::stoi(line.substr(22, 4));
    if (key != lastKey) {
      if (chain != lastChain) { ++chainIdx; offset = chainIdx * 200; lastChain = chain; }
      aa.push_back(res[rn]); ri.push_back(num + offset);
      pos.resize(aa.size() * 111, 0); mask.resize(aa.size() * 37, 0);
      lastKey = key;
    }
    if (!atom.count(an)) continue;
    const size_t i = aa.size() - 1; const int k = atom[an];
    for (int c = 0; c < 3; ++c) pos[i * 111 + k * 3 + c] = std::stod(line.substr(30 + 8 * c, 8));
    mask[i * 37 + k] = 1;
  }
}

static void perturbFrame(double* r, double angle, double shift, std::mt19937_64& g) {
  std::normal_distribution<double> N(0, 1);
  double ax[3] = {N(g), N(g), N(g)}, n = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
  for (double& v : ax) v /= n;
  const double th = angle * N(g), c = std::cos(th), s = std::sin(th), C = 1 - c;
  const double Q[9] = {c + ax[0] * ax[0] * C, ax[0] * ax[1] * C - ax[2] * s, ax[0] * ax[2] * C + ax[1] * s,
                       ax[1] * ax[0] * C + ax[2] * s, c + ax[1] * ax[1] * C, ax[1] * ax[2] * C - ax[0] * s,
                       ax[2] * ax[0] * C - ax[1] * s, ax[2] * ax[1] * C + ax[0] * s, c + ax[2] * ax[2] * C};
  double R[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      R[i * 3 + j] = Q[i * 3] * r[j] + Q[i * 3 + 1] * r[3 + j] + Q[i * 3 + 2] * r[6 + j];
  std::copy(R, R + 9, r);
  for (int k = 0; k < 3; ++k) r[9 + k] += shift * N(g);
}

struct CaseData {
  int L = 0, NL = 8, S = 16;
  grad::af2loss::Truth T;
  std::vector<double> traj, sc, x14, ang, un, dg, msa, pl, rs, pae, bert;
  std::vector<int> tm;

  grad::af2loss::Pred pred() const {
    grad::af2loss::Pred P;
    P.L = L; P.layers = NL; P.msaRows = S;
    P.traj = traj.data(); P.scFrames = sc.data(); P.pos14 = x14.data();
    P.angles = ang.data(); P.unnormAngles = un.data();
    P.distogram = dg.data(); P.maskedMsa = msa.data(); P.trueMsa = tm.data(); P.bertMask = bert.data();
    P.plddt = pl.data(); P.resolved = rs.data(); P.pae = pae.data();
    return P;
  }
};

static CaseData buildCase(const std::vector<int>& baseAa, const std::vector<double>& baseRi,
                          const std::vector<double>& basePos, const std::vector<double>& baseMask,
                          int L, int NL, int S, double clamped, uint64_t seed) {
  CaseData C;
  C.L = L; C.NL = NL; C.S = S;
  const int baseL = (int)baseAa.size();
  std::vector<int> aa(L);
  std::vector<double> ri(L), pos37((size_t)L * 111), mask37((size_t)L * 37);
  for (int i = 0; i < L; ++i) {
    const int src = i % baseL;
    const int tile = i / baseL;
    aa[i] = baseAa[src];
    ri[i] = baseRi[src] + tile * 2000.0;
    for (int k = 0; k < 37; ++k) {
      mask37[(size_t)i * 37 + k] = baseMask[(size_t)src * 37 + k];
      pos37[(size_t)i * 111 + k * 3 + 0] = basePos[(size_t)src * 111 + k * 3 + 0] + tile * 42.0;
      pos37[(size_t)i * 111 + k * 3 + 1] = basePos[(size_t)src * 111 + k * 3 + 1];
      pos37[(size_t)i * 111 + k * 3 + 2] = basePos[(size_t)src * 111 + k * 3 + 2];
    }
  }
  C.T = grad::af2loss::makeTruth(L, aa, ri, pos37, mask37, 2.0);
  C.T.useClampedFape = clamped;

  // Verify makeTruth parity too!
  const auto Tref = ref::makeTruth(L, aa, ri, pos37, mask37, 2.0);
  checkVec("makeTruth", "gtFrames", C.T.gtFrames, Tref.gtFrames);
  checkVec("makeTruth", "altFrames", C.T.altFrames, Tref.altFrames);
  checkVec("makeTruth", "frameExists", C.T.frameExists, Tref.frameExists);
  checkVec("makeTruth", "pos14", C.T.pos14, Tref.pos14);
  checkVec("makeTruth", "altPos14", C.T.altPos14, Tref.altPos14);
  checkVec("makeTruth", "chi", C.T.chi, Tref.chi);
  checkVec("makeTruth", "pseudoBeta", C.T.pseudoBeta, Tref.pseudoBeta);

  std::mt19937_64 g(seed);
  std::normal_distribution<double> N(0, 1);
  std::uniform_real_distribution<double> U(0, 1);
  const size_t nLay = NL > 0 ? (size_t)NL : 0;
  C.traj.assign(nLay * L * 12, 0.0);
  C.sc.assign((size_t)L * 96, 0.0);
  C.x14.assign((size_t)L * 42, 0.0);
  C.ang.assign(nLay * L * 14, 0.0);
  C.un.assign(nLay * L * 14, 0.0);
  for (int l = 0; l < NL; ++l)
    for (int i = 0; i < L; ++i) {
      double* r = &C.traj[((size_t)l * L + i) * 12];
      std::copy(&C.T.gtFrames[(size_t)i * 96], &C.T.gtFrames[(size_t)i * 96] + 12, r);
      const double f = 1.0 - (double)l / NL;
      perturbFrame(r, 0.6 * f, l == 0 ? 9.0 : 4.0 * f + 0.3, g);
    }
  for (int i = 0; i < L; ++i) {
    bool amb = false;
    for (int k = 0; k < 14; ++k) amb |= C.T.ambiguous14[i * 14 + k] > 0;
    const bool useAlt = amb && U(g) < 0.5;
    for (int k = 0; k < 14; ++k)
      for (int c = 0; c < 3; ++c) {
        const double base = useAlt ? C.T.altPos14[(size_t)i * 42 + k * 3 + c] : C.T.pos14[(size_t)i * 42 + k * 3 + c];
        const double ca = C.T.pos37[(size_t)i * 111 + 3 + c];
        C.x14[(size_t)i * 42 + k * 3 + c] =
            C.T.atomExists14[i * 14 + k] * ((C.T.exists14[i * 14 + k] > 0 ? base : ca + 1.5 * N(g)) + 0.4 * N(g));
      }
    for (int q = 0; q < 8; ++q) {
      double* r = &C.sc[(size_t)i * 96 + q * 12];
      std::copy(&C.T.gtFrames[(size_t)i * 96 + q * 12], &C.T.gtFrames[(size_t)i * 96 + q * 12] + 12, r);
      perturbFrame(r, 0.3, 0.6, g);
    }
  }
  for (int l = 0; l < NL; ++l)
    for (int i = 0; i < L; ++i)
      for (int k = 0; k < 7; ++k) {
        double s = 0, c = 1;
        if (k >= 3) { s = C.T.chi[(size_t)i * 8 + (k - 3) * 2]; c = C.T.chi[(size_t)i * 8 + (k - 3) * 2 + 1]; }
        const double th = std::atan2(s, c) + 0.8 * N(g) + (k >= 3 && U(g) < 0.2 ? 3.14159265358979 : 0);
        const size_t o = ((size_t)l * L + i) * 14 + k * 2;
        C.ang[o] = std::sin(th); C.ang[o + 1] = std::cos(th);
        const double nm = 0.5 + U(g);
        C.un[o] = nm * C.ang[o]; C.un[o + 1] = nm * C.ang[o + 1];
      }
  auto randn = [&](size_t n) { std::vector<double> v(n); for (auto& e : v) e = 2 * N(g); return v; };
  C.dg = randn((size_t)L * L * 64);
  C.msa = randn((size_t)S * L * 23);
  C.pl = randn((size_t)L * 50);
  C.rs = randn((size_t)L * 37);
  C.pae = randn((size_t)L * L * 64);
  C.bert.resize((size_t)S * L);
  C.tm.resize((size_t)S * L);
  for (size_t r = 0; r < C.tm.size(); ++r) {
    C.tm[r] = (int)(U(g) * 23) % 23;
    C.bert[r] = U(g) < 0.15 ? 1.0 : 0.0;
  }
  return C;
}

static void runAdversarialUnitTests() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. softmaxXent edge cases: ties, large offsets, +Inf, -Inf, NaN, scale==0, -0.0 accumulation, in-place g==logits, K=70
  {
    std::mt19937_64 rng(99);
    std::normal_distribution<double> N(0, 5);
    for (int K : {1, 2, 23, 50, 64, 70}) {
      for (int tc = 0; tc < 8; ++tc) {
        std::vector<double> lg(K, 0.0);
        for (int k = 0; k < K; ++k) lg[k] = N(rng);
        if (tc == 1) std::fill(lg.begin(), lg.end(), 0x1p50);
        if (tc == 2) lg[0] = qnan;
        if (tc == 3 && K > 1) lg[K - 1] = qnan;
        if (tc == 4) lg[0] = inf;
        if (tc == 5) lg[0] = -inf;
        const int label = K > 1 ? (tc % K) : 0;
        const double scale = (tc == 6) ? 0.0 : ((tc == 7) ? -0.5 : 1.75);
        std::vector<double> gOpt(K, -0.0), gRef(K, -0.0);
        const double lOpt = grad::af2loss::softmaxXent(lg.data(), K, label, scale, gOpt.data());
        const double lRef = ref::softmaxXent(lg.data(), K, label, scale, gRef.data());
        checkScalar("softmaxXent", "loss", lOpt, lRef);
        checkVec("softmaxXent", "grad", gOpt, gRef);
      }
    }
    // In-place g == logits check
    std::vector<double> lgOpt = {1.2, -0.4, 3.1, 0.7}, lgRef = lgOpt;
    checkScalar("softmaxXent_inplace", "loss",
                grad::af2loss::softmaxXent(lgOpt.data(), 4, 2, 0.5, lgOpt.data()),
                ref::softmaxXent(lgRef.data(), 4, 2, 0.5, lgRef.data()));
    checkVec("softmaxXent_inplace", "grad", lgOpt, lgRef);
  }

  // 2. Distogram & PAE exact break boundary +/- 1 ULP tests + masked NaNs + dirty/-0.0 reused Grads
  {
    const int L = 20;
    std::vector<int> aa(L, 3);  // ASP (has ambiguous sidechains too!)
    aa[0] = 7;                  // GLY
    aa[1] = 20;                 // UNK
    aa[2] = -3;                 // negative aatype
    std::vector<double> ri(L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 1.0);
    mask37[1 * 37 + 1] = 0.0;   // mask out residue 1 CA
    mask37[1 * 37 + 3] = 0.0;   // mask out residue 1 CB
    for (int i = 0; i < L; ++i) {
      ri[i] = i;
      // Place CB/CA near exact distogram break boundaries (2.3125 .. 21.6875) and PAE boundaries (0.5 * k)
      const double br = (i < 10) ? (2.3125 + (21.6875 - 2.3125) * (i * 6) / 62.0) : (31.0 * ((i - 10) * 6) / 62.0);
      const double d = (i % 3 == 0) ? br : ((i % 3 == 1) ? std::nextafter(br, 0.0) : std::nextafter(br, 100.0));
      pos37[(size_t)i * 111 + 0 * 3 + 0] = d;
      pos37[(size_t)i * 111 + 0 * 3 + 1] = 1.4;
      pos37[(size_t)i * 111 + 1 * 3 + 0] = d;
      pos37[(size_t)i * 111 + 2 * 3 + 0] = d + 1.5;
      pos37[(size_t)i * 111 + 3 * 3 + 0] = d;
      for (int k = 4; k < 37; ++k) pos37[(size_t)i * 111 + k * 3 + 0] = d + 0.1 * k;
    }
    auto C = buildCase(aa, ri, pos37, mask37, L, 4, 8, 0.7, 123);
    // Put NaN in masked distogram row (residue 1)
    C.dg[(1 * L + 0) * 64 + 3] = qnan;
    grad::af2loss::Weights W; W.pae = 0.1;
    grad::af2loss::Grads dirty;
    dirty.distogram.assign((size_t)L * L * 64, -0.0);
    dirty.distogram[7] = 999.0;
    dirty.pae.assign((size_t)L * L * 64, 42.0);
    dirty.maskedMsa.assign((size_t)8 * L * 23, -123.0);
    dirty.plddt.assign((size_t)L * 50, -0.0);
    dirty.resolved.assign((size_t)L * 37, 77.0);
    auto P = C.pred();
    verifyFullLoss("exact_breaks_and_dirty_grads", C.T, P, W, &dirty);

    // Also test W.pae == 0.0 (monomer default) and resolution-filtered (T.resolution = 0)
    W.pae = 0.0;
    verifyFullLoss("exact_breaks_pae_weight_zero", C.T, P, W, &dirty);
    C.T.resolution = 0.0;
    C.pl[0] = qnan; C.rs[0] = qnan; C.pae[0] = qnan;
    verifyFullLoss("resolution_filtered_nan_heads", C.T, P, W, &dirty);
  }

  // 3. lddtCa adversarial tests: exact 15.0 +/- 1 ULP, fractional mask37, sparse 50,000 A HashCSR, extreme 1e12, NaN
  for (int tc = 0; tc < 4; ++tc) {
    const int L = 64;
    std::vector<int> aa(L, 0);
    std::vector<double> ri(L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 1.0);
    const double d15Exact = std::sqrt(225.0 - 1e-10);
    for (int i = 0; i < L; ++i) {
      ri[i] = i;
      double x = i * 3.5;
      if (i == 1) x = std::nextafter(d15Exact, 0.0);
      if (i == 2) x = d15Exact;
      if (i == 3) x = std::nextafter(d15Exact, 100.0);
      if (tc == 1) x += (i / 8) * 10000.0;  // HashCSR sparse boxes
      if (tc == 2 && i == 10) x = 1e12;      // extreme coordinate fallback
      pos37[(size_t)i * 111 + 3 + 0] = x;
      if (tc == 0 && (i % 5 == 0)) mask37[(size_t)i * 37 + 1] = 0.37;  // fractional mask!
    }
    auto T = grad::af2loss::makeTruth(L, aa, ri, pos37, mask37, 2.0);
    std::vector<double> x14((size_t)L * 42, 0.0);
    for (int i = 0; i < L; ++i) x14[(size_t)i * 42 + 3 + 0] = pos37[(size_t)i * 111 + 3 + 0] + 0.25 * (i % 7);
    if (tc == 3) {
      T.mask37[5 * 37 + 1] = 0.0;
      x14[5 * 42 + 3 + 0] = qnan;  // NaN in masked CA!
    }
    const auto lOpt = grad::af2loss::lddtCa(T, x14.data());
    const auto lRef = ref::lddtCa(T, x14.data());
    checkVec("lddtCa_adversarial", "lddt", lOpt, lRef);
  }

  // 4. fape clamped +Inf safety (cl == true must NOT compute 0 * Inf = NaN!) & custom altPos14 in optimalRenaming
  {
    const int nF = 12, nP = 19;
    std::vector<double> F(nF * 12, 0.0), Ft(nF * 12, 0.0), fm(nF, 1.0);
    std::vector<double> X(nP * 3, 0.0), Xt(nP * 3, 0.0), pm(nP, 1.0);
    for (int f = 0; f < nF; ++f) {
      F[f * 12 + 0] = F[f * 12 + 4] = F[f * 12 + 8] = 1.0;
      Ft[f * 12 + 0] = Ft[f * 12 + 4] = Ft[f * 12 + 8] = 1.0;
      F[f * 12 + 9] = 0.5 * f;
    }
    for (int p = 0; p < nP; ++p) { X[p * 3] = 0.4 * p; Xt[p * 3] = 0.35 * p; }
    X[3 * 3 + 0] = inf;   // clamped out when clamp = 10!
    pm[7] = 0.0; X[7 * 3 + 0] = qnan;  // masked out NaN!
    std::vector<double> dFOpt(nF * 12, -0.0), dFRef(nF * 12, -0.0);
    std::vector<double> dXOpt(nP * 3, -0.0), dXRef(nP * 3, -0.0);
    const double vOpt = grad::af2loss::fape(nF, F.data(), Ft.data(), fm.data(), nP, X.data(), Xt.data(), pm.data(),
                                            10.0, 10.0, 0.5, dFOpt.data(), dXOpt.data());
    const double vRef = ref::fape(nF, F.data(), Ft.data(), fm.data(), nP, X.data(), Xt.data(), pm.data(),
                                  10.0, 10.0, 0.5, dFRef.data(), dXRef.data());
    checkScalar("fape_clamped_inf", "val", vOpt, vRef);
    checkVec("fape_clamped_inf", "dF", dFOpt, dFRef);
    checkVec("fape_clamped_inf", "dX", dXOpt, dXRef);
  }
  {
    const int L = 16;
    std::vector<int> aa(L, 13);  // PHE (4 ambiguous atoms: CD1/CD2, CE1/CE2)
    std::vector<double> ri(L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 1.0);
    std::mt19937_64 rng(321);
    std::normal_distribution<double> N(0, 3);
    for (double& v : pos37) v = N(rng);
    for (int i = 0; i < L; ++i) ri[i] = i;
    auto T = grad::af2loss::makeTruth(L, aa, ri, pos37, mask37, 2.0);
    // Perturb an unambiguous atom in T.altPos14 so altPos14 != pos14 fallback is also tested
    T.altPos14[0 * 42 + 1 * 3 + 0] += 1.25;
    std::vector<double> x14 = T.altPos14;
    for (double& v : x14) v += 0.15 * N(rng);
    checkVec("optimalRenaming_custom_alt", "alt",
             grad::af2loss::optimalRenaming(T, x14.data()),
             ref::optimalRenaming(T, x14.data()));
  }
}

static double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  std::string pdb5caj = "fixtures/5caj-crystal.pdb";
  std::string pdb1brs = "fixtures/1brs-crystal.pdb";
  bool doBench = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strncmp(argv[i], "--pdb=", 6)) pdb5caj = argv[i] + 6;
    else if (!std::strncmp(argv[i], "--pdb2=", 7)) pdb1brs = argv[i] + 7;
    else if (!std::strcmp(argv[i], "--bench")) doBench = true;
  }

  runAdversarialUnitTests();

  std::vector<int> aa5, aa1;
  std::vector<double> ri5, pos5, mask5, ri1, pos1, mask1;
  readPdb(pdb5caj, aa5, ri5, pos5, mask5);
  readPdb(pdb1brs, aa1, ri1, pos1, mask1);

  // 0-ULP parity across N = 128, 256, 512, 768 and clamped = 0.0, 0.9, 1.0
  for (int L : {128, 256, 512, 768}) {
    for (double cl : {0.0, 0.9, 1.0}) {
      auto C = buildCase(L == 256 ? aa1 : aa5, L == 256 ? ri1 : ri5, L == 256 ? pos1 : pos5,
                         L == 256 ? mask1 : mask5, L, 8, 16, cl, 1000 + L + (int)(cl * 10));
      grad::af2loss::Weights W; W.pae = 0.1;
      auto P = C.pred();
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "full_L%d_clamp%.1f", L, cl);
      verifyFullLoss(lbl, C.T, P, W);
    }
  }

  if (gMismatches > 0) {
    std::fprintf(stderr, "FAILED af2loss_perf_parity_test (%llu mismatches out of %llu checks)\n",
                 (unsigned long long)gMismatches, (unsigned long long)gChecks);
    return 1;
  }
  std::printf("0-ULP PARITY OK: 0 mismatches across %llu bit-exact IEEE-754 checks\n",
              (unsigned long long)gChecks);

  if (doBench) {
    std::printf("\nPaired ABBA CPU Benchmark (NL=8, msaRows=16, useClampedFape=0.9, all heads active, W.pae=0.1):\n");
    std::printf("%-8s %12s %12s %12s\n", "Length", "base (ms)", "cand (ms)", "Speedup");
    for (int L : {128, 256, 512, 768}) {
      auto C = buildCase(aa5, ri5, pos5, mask5, L, 8, 16, 0.9, 42 + L);
      auto P = C.pred();
      grad::af2loss::Weights W; W.pae = 0.1;
      grad::af2loss::Grads gBase, gCand;

      // Warmup both
      (void)ref::af2Loss(C.T, P, W, gBase);
      (void)grad::af2loss::af2Loss(C.T, P, W, gCand);
      checkVec("bench_parity", "G.distogram", gCand.distogram, gBase.distogram);
      checkVec("bench_parity", "G.pae", gCand.pae, gBase.pae);
      checkVec("bench_parity", "G.pos14", gCand.pos14, gBase.pos14);
      checkVec("bench_parity", "G.traj", gCand.traj, gBase.traj);

      const int rounds = (L <= 256) ? 7 : 5;
      std::vector<double> basePairs, candPairs;
      basePairs.reserve((size_t)rounds);
      candPairs.reserve((size_t)rounds);

      auto timeBase = [&]() {
        auto t0 = std::chrono::steady_clock::now();
        volatile double sink = ref::af2Loss(C.T, P, W, gBase).total;
        (void)sink;
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
      };
      auto timeCand = [&]() {
        auto t0 = std::chrono::steady_clock::now();
        volatile double sink = grad::af2loss::af2Loss(C.T, P, W, gCand).total;
        (void)sink;
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
      };

      for (int r = 0; r < rounds; ++r) {
        const double a1 = timeBase();
        const double b1 = timeCand();
        const double b2 = timeCand();
        const double a2 = timeBase();
        basePairs.push_back(0.5 * (a1 + a2));
        candPairs.push_back(0.5 * (b1 + b2));
      }
      const double medBase = medianOf(basePairs);
      const double medCand = medianOf(candPairs);
      std::printf("N=%-6d %12.3f %12.3f %11.2fx\n", L, medBase, medCand, medBase / medCand);
    }

    std::printf("\nPaired ABBA CPU Benchmark — Monomer Default Weights (W.pae=0.0, all heads present):\n");
    std::printf("%-8s %12s %12s %12s\n", "Length", "base (ms)", "cand (ms)", "Speedup");
    for (int L : {128, 256, 512, 768}) {
      auto C = buildCase(aa5, ri5, pos5, mask5, L, 8, 16, 0.9, 99 + L);
      auto P = C.pred();
      grad::af2loss::Weights W;  // default W.pae = 0.0
      grad::af2loss::Grads gBase, gCand;
      (void)ref::af2Loss(C.T, P, W, gBase);
      (void)grad::af2loss::af2Loss(C.T, P, W, gCand);
      checkVec("bench_monomer_parity", "G.pae", gCand.pae, gBase.pae);
      const int rounds = (L <= 256) ? 7 : 5;
      std::vector<double> basePairs, candPairs;
      for (int r = 0; r < rounds; ++r) {
        auto runOne = [&](bool isCand) {
          auto t0 = std::chrono::steady_clock::now();
          volatile double sink = isCand ? grad::af2loss::af2Loss(C.T, P, W, gCand).total
                                        : ref::af2Loss(C.T, P, W, gBase).total;
          (void)sink;
          return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const double a1 = runOne(false), b1 = runOne(true), b2 = runOne(true), a2 = runOne(false);
        basePairs.push_back(0.5 * (a1 + a2));
        candPairs.push_back(0.5 * (b1 + b2));
      }
      const double medBase = medianOf(basePairs), medCand = medianOf(candPairs);
      std::printf("N=%-6d %12.3f %12.3f %11.2fx\n", L, medBase, medCand, medBase / medCand);
    }

    std::printf("\nPaired ABBA CPU Benchmark — Structure Module + lDDT (FAPE + Renaming + Chi + Violation + lddtCa):\n");
    std::printf("%-8s %12s %12s %12s\n", "Length", "base (ms)", "cand (ms)", "Speedup");
    for (int L : {128, 256, 512, 768}) {
      auto C = buildCase(aa5, ri5, pos5, mask5, L, 8, 16, 0.9, 199 + L);
      auto P = C.pred();
      P.distogram = P.maskedMsa = P.plddt = P.resolved = P.pae = nullptr;
      grad::af2loss::Weights W;
      grad::af2loss::Grads gBase, gCand;
      (void)ref::af2Loss(C.T, P, W, gBase);
      (void)grad::af2loss::af2Loss(C.T, P, W, gCand);
      const int rounds = 7;
      std::vector<double> basePairs, candPairs;
      for (int r = 0; r < rounds; ++r) {
        auto runOne = [&](bool isCand) {
          auto t0 = std::chrono::steady_clock::now();
          volatile double sink = isCand ? grad::af2loss::af2Loss(C.T, P, W, gCand).total
                                        : ref::af2Loss(C.T, P, W, gBase).total;
          (void)sink;
          return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const double a1 = runOne(false), b1 = runOne(true), b2 = runOne(true), a2 = runOne(false);
        basePairs.push_back(0.5 * (a1 + a2));
        candPairs.push_back(0.5 * (b1 + b2));
      }
      const double medBase = medianOf(basePairs), medCand = medianOf(candPairs);
      std::printf("N=%-6d %12.3f %12.3f %11.2fx\n", L, medBase, medCand, medBase / medCand);
    }

    if (gMismatches > 0) return 1;
  }

  std::puts("PASS af2loss_perf_parity_test");
  return 0;
}
