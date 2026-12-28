// Differential 0-ULP parity, adversarial edge-case, and performance benchmark suite for grad/pxloss.h.
#include "pxloss.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// Verbatim baseline px::{resolve, subset, loss, frames, paeLoss} from origin/faster (87a8f991) for exact 0-ULP verification.
namespace ref_px {

using px::Bonds;
using px::Frames;
using px::Value;

template <class F, class I>
inline Bonds resolve(const std::string& path, int n, int dense, const F* exists, const I* names, const I* asym, const I* ri,
                     Bonds* permutation = nullptr) {
  std::map<std::tuple<int, int, std::string>, int> slot;
  for (int t = 0; t < n; ++t)
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * dense + k;
      if (!(exists[i] > 0)) continue;
      std::string nm; for (int q = 0; q < 4; ++q) { const int ch = (int)names[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
      slot[{(int)asym[t], (int)ri[t], nm}] = (int)i;
    }
  std::ifstream f(path);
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
      exit(1);
    }
    const auto p = slot.find({c1, r1, a1}), q = slot.find({c2, r2, a2});
    if (p == slot.end() || q == slot.end()) exit(1);
    if (permutation) permutation->push_back({p->second, q->second});
    if (!permOnly) out.push_back({p->second, q->second});
  }
  return out;
}

inline Frames frames(const of3::Layout& L, const int* names, const float* refPos, const float* refMask, const int* uid) {
  const int n = L.n, D = L.dense;
  Frames F; F.f.assign(n, {-1, -1, -1}); F.has.assign(n, 0); F.centre.assign(n, -1);
  std::map<int, std::vector<int>> space;
  for (size_t i = 0; i < L.atoms(); ++i) if (L.exists[i]) space[uid[i]].push_back((int)i);
  for (int t = 0; t < n; ++t) {
    if (!L.atomized[t]) {
      auto slot = [&](const char* want) {
        for (int k = 0; k < D; ++k) {
          const size_t i = (size_t)t * D + k;
          if (!L.exists[i]) continue;
          std::string nm; for (int q = 0; q < 4; ++q) { const int ch = names[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
          if (nm == want) return (int)i;
        }
        return -1;
      };
      const bool prot = L.protein[t];
      F.centre[t] = slot(prot ? "CA" : "C1'");
      const std::array<int, 3> fr = prot ? std::array<int, 3>{slot("N"), slot("CA"), slot("C")} : std::array<int, 3>{slot("C1'"), slot("C3'"), slot("C4'")};
      if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[t] = fr; F.has[t] = 1; }
      continue;
    }
    const int b = L.start[t]; F.centre[t] = b;
    if (b < 0) continue;
    const auto& g = space[uid[b]];
    F.f[t] = {-1, b, -1};
    auto finitePos = [&](size_t i) {
      const float* p = refPos + i * 3;
      return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    };
    if (g.size() < 3 || !finitePos(b)) continue;
    std::vector<std::pair<double, int>> d;
    for (int i : g) {
      if (!finitePos(i)) continue;
      double s2 = 0;
      for (int q = 0; q < 3; ++q) { const double e = (double)refPos[i * 3 + q] - refPos[b * 3 + q]; s2 += e * e; }
      d.push_back({s2, i});
    }
    if (d.size() < 3) continue;
    std::partial_sort(d.begin(), d.begin() + 3, d.end());
    const std::array<int, 3> fr = {d[1].second, b, d[2].second};
    F.f[t] = fr;
    if (!(refMask[fr[0]] > 0 && refMask[fr[1]] > 0 && refMask[fr[2]] > 0)) continue;
    double u[3], v[3], uu = 0, vv = 0, uv = 0;
    for (int q = 0; q < 3; ++q) {
      u[q] = (double)refPos[fr[1] * 3 + q] - refPos[fr[0] * 3 + q]; v[q] = (double)refPos[fr[2] * 3 + q] - refPos[fr[1] * 3 + q];
      uu += u[q] * u[q]; vv += v[q] * v[q]; uv += u[q] * v[q];
    }
    if (std::sqrt(uu) < 1e-8 || std::sqrt(vv) < 1e-8) continue;
    const double th = std::acos(std::max(-1.0, std::min(1.0, uv / (std::sqrt(uu) * std::sqrt(vv))))) * 180 / M_PI;
    if (th <= 25 || th >= 155) continue;
    F.has[t] = 1;
  }
  return F;
}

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
  std::vector<char> fi(n, 0), tj(n, 0);
  for (int t = 0; t < n; ++t) {
    fi[t] = (size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] &&
            usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2]);
    tj[t] = (size_t)t < F.centre.size() && usable(F.centre[t]);
  }
  double cnt = 0;
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += fi[i] && tj[j];
  const double den = 1e-6 + cnt;
  std::vector<double> bound2(K + 1);
  for (int k = 0; k <= K; ++k) { const double b = 32.0 * k / K; bound2[k] = b * b; }
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    if (!fi[i]) continue;
    for (int j = 0; j < n; ++j) {
      if (!tj[j]) continue;
      double a[3], b[3];
      of3::inFrame(x, F.f[i], &x[(size_t)F.centre[j] * 3], a); of3::inFrame(xt, F.f[i], &xt[(size_t)F.centre[j] * 3], b);
      const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
      int bin = 0; for (int k = 0; k <= K; ++k) bin += e2 > bound2[k];
      bin = std::min(std::max(bin, 1), K) - 1;
      const size_t ij = (size_t)i * n + j;
      sum += of3::crossEntropy(logits + ij * K, K, bin, scale / den, g ? g + ij * K : nullptr);
    }
  }
  return sum / den;
}

}  // namespace ref_px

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

struct PxCase {
  of3::Layout L;
  std::vector<float> existsF, refPos, refMask;
  std::vector<int> names, asym, ri, uid, isDna, isRna, isLig, isMod;
  std::vector<double> xt, x, gm;
};

static PxCase buildPxCase(uint64_t seed, int nChains, int resPerChain, int nLigands, int ligAtoms, int dense = 8) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  PxCase C;
  const int nTok = nChains * resPerChain + nLigands * ligAtoms;
  C.existsF.assign((size_t)nTok * dense, 0.0f);
  C.refPos.assign((size_t)nTok * dense * 3, 0.0f);
  C.refMask.assign((size_t)nTok * dense, 0.0f);
  C.names.assign((size_t)nTok * dense * 4, 0);
  C.asym.resize((size_t)nTok);
  C.ri.resize((size_t)nTok);
  C.uid.assign((size_t)nTok * dense, -1);
  C.isDna.assign((size_t)nTok, 0);
  C.isRna.assign((size_t)nTok, 0);
  C.isLig.assign((size_t)nTok, 0);
  C.isMod.assign((size_t)nTok, 0);
  C.xt.assign((size_t)nTok * dense * 3, 0.0);
  C.x.assign((size_t)nTok * dense * 3, 0.0);
  C.gm.assign((size_t)nTok * dense, 0.0);

  int t = 0, nextUid = 0;
  for (int c = 0; c < nChains; ++c) {
    const bool nuc = (c % 3 == 1);
    for (int r = 0; r < resPerChain; ++r, ++t) {
      C.asym[(size_t)t] = c;
      C.ri[(size_t)t] = r + 1;
      C.isRna[(size_t)t] = nuc ? 1 : 0;
      const int u = nextUid++;
      const double bx = c * 13.0 + 8.0 * std::cos(0.36 * r);
      const double by = 8.0 * std::sin(0.36 * r);
      const double bz = 0.44 * r;
      const bool res = U(rng) > 0.07;
      for (int s = 0; s < 5; ++s) {
        const size_t sl = (size_t)t * dense + (size_t)s;
        C.existsF[sl] = 1.0f;
        C.refMask[sl] = 1.0f;
        C.uid[sl] = u;
        const char* pNm = nuc ? ((s == 0) ? "C1'" : (s == 1) ? "C3'" : (s == 2) ? "C4'" : (s == 3) ? "C4" : "N9")
                              : ((s == 0) ? "N" : (s == 1) ? "CA" : (s == 2) ? "C" : (s == 3) ? "O" : "CB");
        setSlotName(C.names, sl, pNm);
        C.refPos[sl * 3 + 0] = (float)(1.4 * std::cos(s * 1.15));
        C.refPos[sl * 3 + 1] = (float)(1.4 * std::sin(s * 1.15));
        C.refPos[sl * 3 + 2] = (float)(0.35 * s);
        C.xt[sl * 3 + 0] = bx + C.refPos[sl * 3 + 0];
        C.xt[sl * 3 + 1] = by + C.refPos[sl * 3 + 1];
        C.xt[sl * 3 + 2] = bz + C.refPos[sl * 3 + 2];
        C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.35 * N(rng);
        C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.35 * N(rng);
        C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.35 * N(rng);
        C.gm[sl] = res ? 1.0 : 0.0;
      }
    }
  }
  for (int l = 0; l < nLigands; ++l) {
    const int u = nextUid++;
    for (int a = 0; a < ligAtoms; ++a, ++t) {
      C.asym[(size_t)t] = 100 + l;
      C.ri[(size_t)t] = 1;
      C.isLig[(size_t)t] = 1;
      const size_t sl = (size_t)t * dense;
      C.existsF[sl] = 1.0f;
      C.refMask[sl] = (U(rng) > 0.03) ? 1.0f : 0.0f;
      C.uid[sl] = u;
      std::string nm = "C" + std::to_string(a % 99);
      setSlotName(C.names, sl, nm.c_str());
      C.refPos[sl * 3 + 0] = (float)(2.1 * std::cos(a * 0.85));
      C.refPos[sl * 3 + 1] = (float)(2.1 * std::sin(a * 0.85));
      C.refPos[sl * 3 + 2] = (float)(0.4 * a);
      C.xt[sl * 3 + 0] = 6.0 * l + C.refPos[sl * 3 + 0];
      C.xt[sl * 3 + 1] = 3.0 + C.refPos[sl * 3 + 1];
      C.xt[sl * 3 + 2] = 2.0 + C.refPos[sl * 3 + 2];
      C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.3 * N(rng);
      C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.3 * N(rng);
      C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.3 * N(rng);
      C.gm[sl] = U(rng) > 0.06 ? 1.0 : 0.0;
    }
  }
  C.L = of3::makeLayout(nTok, dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(),
                        C.isLig.data(), C.isMod.data(), C.asym.data(), nullptr);
  return C;
}

static void checkTiedFrames() {
  const float pos[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int n : {0, 1, 2, 4}) {
    of3::Layout L;
    L.n = n; L.dense = 1; L.exists.assign(n, 1); L.atomized.assign(n, 1);
    for (int t = 0; t < n; ++t) L.start.push_back(t);
    std::vector<int> uid(n, -17), names(4 * n, 0);
    std::vector<float> mask(n, 1.f);
    for (int masked = 0; masked < 2; ++masked) {
      if (masked && n > 1) mask[1] = 0;
      const auto ref = ref_px::frames(L, names.data(), pos, mask.data(), uid.data());
      const auto got = px::frames(L, names.data(), pos, mask.data(), uid.data());
      if (got.f != ref.f || got.has != ref.has || got.centre != ref.centre) std::abort();
      // Select tied indices first, then apply the mask. A fourth point cannot replace index 1.
      if (n == 4 && (got.f[0] != std::array<int, 3>{1, 0, 2} || got.has[0] != !masked)) std::abort();
    }
  }
}

int main(int argc, char** argv) {
  checkTiedFrames();
  std::printf("Testing px::resolve, px::frames, and px::paeLoss 0-ULP parity across 80 randomized complexes...\n");
  {
    auto C = buildPxCase(101, 2, 16, 2, 8, 8);
    const char* bpath = "/tmp/pxloss_test_bonds.txt";
    {
      std::ofstream out(bpath);
      out << "0 1 CA 100 1 C0\n";
      out << "#perm 1 2 C1' 101 1 C1\n";
      out << "# ignored comment\n";
    }
    px::Bonds permRef, permNew;
    const auto bRef = ref_px::resolve(bpath, C.L.n, C.L.dense, C.existsF.data(), C.names.data(), C.asym.data(), C.ri.data(), &permRef);
    const auto bNew = px::resolve(bpath, C.L.n, C.L.dense, C.existsF.data(), C.names.data(), C.asym.data(), C.ri.data(), &permNew);
    assert(bRef == bNew && permRef == permNew);
  }

  for (int i = 0; i < 80; ++i) {
    const int nCh = 1 + (i % 4);
    const int res = 8 + (i % 32);
    const int nLig = i % 4;
    auto C = buildPxCase(4000 + (uint64_t)i, nCh, res, nLig, 10, 8);
    if (i % 10 == 0) C.refPos[0] = std::numeric_limits<float>::quiet_NaN();
    const auto fRef = ref_px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data());
    const auto fNew = px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data());
    assert(fRef.f == fNew.f && fRef.has == fNew.has && fRef.centre == fNew.centre);

    const int K = 64;
    std::mt19937_64 rng(8000 + (uint64_t)i);
    std::uniform_real_distribution<float> U(-1.5f, 1.5f);
    std::vector<float> logits((size_t)C.L.n * C.L.n * K);
    for (float& v : logits) v = U(rng);
    std::vector<double> gRef(logits.size(), 0.0), gNew(logits.size(), 0.0);
    const double lRef = ref_px::paeLoss(fRef, C.L.n, C.x, C.xt, C.gm, logits.data(), K, 0.85, gRef.data());
    const double lNew = px::paeLoss(fNew, C.L.n, C.x, C.xt, C.gm, logits.data(), K, 0.85, gNew.data());
    assertBitDouble(lNew, lRef, "px::paeLoss");
    assertBitVec(gNew, gRef, "px::paeGrad");
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  std::printf("=== Protenix PAE & Frame Loss Benchmark (px::frames & px::paeLoss) ===\n");
  std::printf("%-52s | %10s | %10s | %8s\n", "Function & Workload", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-----------------------------------------------------+------------+------------+---------\n");

  for (int nRes : {96, 144, 192}) {  // 4 chains -> 384 + 64 = 448t, 640t, 832t
    auto C = buildPxCase(7070, 4, nRes, 4, 16, 8);
    const auto F = px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data());
    const int K = 64;
    std::vector<float> lg((size_t)C.L.n * C.L.n * K, 0.1f);
    std::vector<double> gr(lg.size());

    double fRefMs = 1e18, fOptMs = 1e18, pRefMs = 1e18, pOptMs = 1e18;
    double sink = 0;
    for (int tr = 0; tr < 3; ++tr) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < 40; ++r) sink += (double)ref_px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data()).f.size();
      fRefMs = std::min(fRefMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 40.0);

      const auto t1 = std::chrono::steady_clock::now();
      for (int r = 0; r < 40; ++r) sink += (double)px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data()).f.size();
      fOptMs = std::min(fOptMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 40.0);

      const auto t2 = std::chrono::steady_clock::now();
      for (int r = 0; r < 3; ++r) sink += ref_px::paeLoss(F, C.L.n, C.x, C.xt, C.gm, lg.data(), K, 1.0, gr.data());
      pRefMs = std::min(pRefMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() / 3.0);

      const auto t3 = std::chrono::steady_clock::now();
      for (int r = 0; r < 3; ++r) sink += px::paeLoss(F, C.L.n, C.x, C.xt, C.gm, lg.data(), K, 1.0, gr.data());
      pOptMs = std::min(pOptMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count() / 3.0);
    }
    if (sink == 1e99) std::puts("");
    char lbl1[128], lbl2[128];
    std::snprintf(lbl1, sizeof(lbl1), "px::frames  (%dt tetramer + 4 ligands)", C.L.n);
    std::snprintf(lbl2, sizeof(lbl2), "px::paeLoss (%dx%d x 64)", C.L.n, C.L.n);
    std::printf("%-52s | %10.3f | %10.3f | %7.2fx\n", lbl1, fRefMs, fOptMs, fRefMs / fOptMs);
    std::printf("%-52s | %10.3f | %10.3f | %7.2fx\n", lbl2, pRefMs, pOptMs, pRefMs / pOptMs);
  }
  return 0;
}
