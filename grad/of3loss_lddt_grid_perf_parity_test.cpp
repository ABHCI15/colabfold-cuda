// Standalone differential parity (all 4 IEEE rounding modes), edge-case stress,
// and warm benchmark test for SoA + runtime SIMD LDDT/diffusion/pLDDT grids in grad/of3loss.h.
//
// Build & run:
//   g++ -std=c++20 -O3 -pthread -Wall -Wextra -Igrad grad/of3loss_lddt_grid_perf_parity_test.cpp -o /tmp/of3_lddt_grid_test
//   /tmp/of3_lddt_grid_test                      # parity vs scalar oracle across all 4 rounding modes
//   /tmp/of3_lddt_grid_test --ref-digest <hex>   # fail non-zero if FNV-1a bit-pattern digest differs
//   /tmp/of3_lddt_grid_test --dump <path>        # write raw uint64 bit patterns for unpatched vs patched binary comparison
//   /tmp/of3_lddt_grid_test --bench              # warm benchmark at crop=384 (3,072 atoms) and crop=768 (6,144 atoms)
// To compare against a checkout preceding #2046, copy only this file next
// to its grad/of3loss.h. Add -DOF3_GRID_TEST_PARENT=1 to that build only.
// Use -ffp-contract=off in both builds for a strict scalar baseline.
// The candidate additionally checks its FMA detector in each rounding mode.
#include "of3loss.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

uint64_t bitsOf(double v) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

bool sameBits(double a, double b) noexcept {
  if (std::isnan(a) && std::isnan(b)) return true;
  return bitsOf(a) == bitsOf(b);
}

struct Digest {
  uint64_t h = 14695981039346656037ULL;
  std::vector<uint64_t>* dump = nullptr;

  void addU64(uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    if (dump) dump->push_back(v);
  }
  void addDouble(double v) {
    addU64(std::isnan(v) ? 0x7ff8000000000000ULL : bitsOf(v));
  }
  void addVec(const std::vector<double>& v) {
    for (double x : v) addDouble(x);
  }
};

// Direct O(M^2) scalar reference oracles matching grad/of3loss.h baseline equations.
of3::Diffusion refDiffusionLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                const std::vector<double>& gm, double t, const of3::DiffusionWeights& W,
                                std::vector<double>* dx, double scale,
                                const std::vector<double>* lossAtom = nullptr) {
  of3::Diffusion D;
  const size_t A = L.atoms();
  if (A == 0) return D;
  if (!std::isfinite(t) || !(t > 0) || !std::isfinite(W.sigmaData) || !(W.sigmaData > 0) || !std::isfinite(scale)) {
    return D;
  }
  const double wt = (t * t + W.sigmaData * W.sigmaData) / ((t * W.sigmaData) * (t * W.sigmaData));
  if (!std::isfinite(wt)) return D;
  std::vector<double> w(A, 0), m(A, 0);
  std::vector<size_t> live;
  live.reserve(A);
  for (size_t i = 0; i < A && i < L.exists.size(); ++i) {
    if (!L.exists[i]) continue;
    const size_t tk = i / (size_t)L.dense;
    w[i] = 1 + W.dna * (tk < L.dna.size() ? L.dna[tk] : 0)
             + W.rna * (tk < L.rna.size() ? L.rna[tk] : 0)
             + W.ligand * (tk < L.ligand.size() ? L.ligand[tk] : 0);
    m[i] = i < gm.size() && gm[i] > 0 && of3::finiteXYZ(xt, (int)i) && of3::finiteXYZ(x, (int)i);
    if (m[i] && (!lossAtom || (i < lossAtom->size() && (*lossAtom)[i] > 0))) live.push_back(i);
  }
  {
    std::vector<double> wa(A);
    for (size_t i = 0; i < A; ++i) wa[i] = w[i] * m[i];
    double R[3][3], tr[3];
    of3::weightedAlign(xt, x, wa, R, tr);
    const double cnt = (double)live.size();
    for (size_t i : live) {
      for (int p = 0; p < 3; ++p) {
        double al = tr[p];
        for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + (size_t)c];
        const double e = x[i * 3 + (size_t)p] - al;
        D.mse += e * e * w[i] / 3.0 / (cnt + of3::EPS);
        if (dx) (*dx)[i * 3 + (size_t)p] += scale * wt * W.mse * 2 * e * w[i] / 3.0 / (cnt + of3::EPS);
      }
    }
  }
  const double sh = W.rf3Lddt ? 1e-6 : 0.0;
  double num = 0, den = 0;
  struct T { size_t l, m; double g; };
  std::vector<T> terms;
  for (size_t l : live) {
    const int tl = (int)(l / (size_t)L.dense);
    const bool nuc = L.nucleotide(tl);
    for (size_t mm : live) {
      if (l == mm) continue;
      const int tm = (int)(mm / (size_t)L.dense);
      if (W.rf3Lddt && tl == tm) continue;
      const double cut = (W.rf3Lddt ? L.nucleotide(std::min(tl, tm)) : nuc) ? 30.0 : 15.0;
      const double dg = of3::dist(xt, l, mm);
      if (!(dg < cut)) continue;
      const double dp = of3::dist(x, l, mm);
      const double diff = dp - dg + sh;
      const double del = std::fabs(diff);
      double e = 0.0, de = 0.0;
      of3::detail::evalLddt4(del, e, de);
      num += e;
      den += 1.0;
      if (dx) terms.push_back({l, mm, de * (diff > 0 ? 1 : -1) / dp});
    }
  }
  const double denEps = den + of3::EPS;
  D.lddt = 1 - num / denEps;
  if (dx) {
    for (const auto& T_ : terms) {
      for (int p = 0; p < 3; ++p) {
        const double g = -scale * W.lddt * T_.g * (x[T_.l * 3 + (size_t)p] - x[T_.m * 3 + (size_t)p]) / denEps;
        (*dx)[T_.l * 3 + (size_t)p] += g;
        (*dx)[T_.m * 3 + (size_t)p] -= g;
      }
    }
  }
  D.total = wt * (W.mse * D.mse + W.bond * D.bond) + W.lddt * D.lddt;
  return D;
}

double refLddt(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
               const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i) {
    if (L.exists[i] && gm[i] > 0 && of3::finiteXYZ(xt, (int)i) && of3::finiteXYZ(x, (int)i)) live.push_back(i);
  }
  double num = 0, den = 0;
  for (size_t l : live) {
    for (size_t m : live) {
      if (l == m) continue;
      const double dg = of3::dist(xt, l, m);
      if (!(dg < (L.nucleotide((int)(m / (size_t)L.dense)) ? 30.0 : 15.0))) continue;
      const double d = std::fabs(of3::dist(x, l, m) - dg);
      num += 0.25 * ((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
      den += 1.0;
    }
  }
  return den > 0 ? num / den : 0.0;
}

template <class R>
double refPlddtLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                    const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0 || !logits) return 0;
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i) {
    if (L.exists[i] && gm[i] > 0 && of3::finiteXYZ(xt, (int)i) && of3::finiteXYZ(x, (int)i)) live.push_back(i);
  }
  if (live.empty()) return 0;
  std::vector<std::pair<size_t, bool>> refs;
  for (int t = 0; t < L.n && t < (int)L.atomized.size() && t < (int)L.lddtRep.size(); ++t) {
    const int r = L.lddtRep[t];
    if (!L.atomized[t] && r >= 0 && (size_t)r < gm.size() && gm[r] > 0 &&
        of3::finiteXYZ(xt, r) && of3::finiteXYZ(x, r)) {
      refs.push_back({(size_t)r, L.nucleotide(t)});
    }
  }
  const double denLive = of3::den32((double)live.size());
  const double sc = scale / denLive;
  const double sum = of3::rowsInParallel(live.size(), [&](size_t k0, size_t k1) {
    double part = 0;
    for (size_t k = k0; k < k1; ++k) {
      const size_t l = live[k];
      double acc = 0, cnt = 0;
      for (auto [mm, nuc] : refs) {
        if (mm == l) continue;
        const double dg = of3::dist(xt, l, mm);
        if (!(dg < (nuc ? 30.0 : 15.0))) continue;
        const double d = std::fabs(dg - of3::dist(x, l, mm));
        acc += 0.25 * ((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
        cnt += 1.0;
      }
      const double lddtVal = acc / of3::den32(cnt);
      const int bin = of3::nearestBin(lddtVal, 0, 1, K);
      if (bin < 0) continue;
      part += of3::crossEntropy(logits + L.headRow(l) * K, K, bin, sc, g ? g + L.headRow(l) * K : nullptr);
    }
    return part;
  });
  return sum / denLive;
}

struct TestCase {
  std::string name;
  of3::Layout L;
  std::vector<double> x, xt, gm, lossAtom;
  std::vector<float> plogitsF;
  std::vector<double> plogitsD;
  bool useLossAtom = false;
};

TestCase makeMixedCase(const char* name, int nTok, int dense, uint64_t seed,
                       bool withDna, bool withRna, bool withLig, bool edgeStress) {
  TestCase tc;
  tc.name = name;
  std::vector<float> exists((size_t)nTok * (size_t)dense, 0.0f);
  std::vector<int> names((size_t)nTok * (size_t)dense * 4, 0);
  std::vector<int> isDna((size_t)nTok, 0), isRna((size_t)nTok, 0), isLig((size_t)nTok, 0), isMod((size_t)nTok, 0);
  std::vector<int> asym((size_t)nTok, 1);
  auto putName = [&](int t, int a, const char* s) {
    const size_t idx = (size_t)t * (size_t)dense + (size_t)a;
    exists[idx] = 1.0f;
    for (int q = 0; q < 4 && s[q]; ++q) names[idx * 4 + (size_t)q] = (int)(unsigned char)s[q] - 32;
  };
  const char* protNames[8] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"};
  const char* nucNames[8] = {"P", "O5'", "C5'", "C4'", "C3'", "C1'", "N9", "C4"};
  for (int t = 0; t < nTok; ++t) {
    asym[(size_t)t] = 1 + (t % 3);
    if (withLig && t % 17 == 16) {
      isLig[(size_t)t] = 1;
      putName(t, 0, "C1");
    } else if (withDna && t % 11 == 3) {
      isDna[(size_t)t] = 1;
      for (int a = 0; a < dense; ++a) putName(t, a, nucNames[a % 8]);
    } else if (withRna && t % 9 == 2) {
      isRna[(size_t)t] = 1;
      for (int a = 0; a < dense; ++a) putName(t, a, nucNames[a % 8]);
    } else {
      for (int a = 0; a < dense; ++a) putName(t, a, protNames[a % 8]);
    }
  }
  tc.L = of3::makeLayout(nTok, dense, exists.data(), names.data(), isDna.data(), isRna.data(),
                         isLig.data(), isMod.data(), asym.data(), nullptr);
  const size_t A = tc.L.atoms();
  tc.x.assign(A * 3, 0.0);
  tc.xt.assign(A * 3, 0.0);
  tc.gm.assign(A, 0.0);
  tc.lossAtom.assign(A, 1.0);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uNoise(-2.6, 2.6);
  std::uniform_real_distribution<double> uJit(-0.4, 0.4);
  const double side = std::cbrt((double)nTok * (double)dense / 0.085);
  const int gridN = std::max(1, (int)std::ceil(std::cbrt((double)nTok)));
  const double step = side / (double)gridN;
  for (int t = 0; t < nTok; ++t) {
    const double cx = (t % gridN) * step - side * 0.5;
    const double cy = ((t / gridN) % gridN) * step - side * 0.5;
    const double cz = (t / (gridN * gridN)) * step - side * 0.5;
    for (int a = 0; a < dense; ++a) {
      const size_t idx = (size_t)t * (size_t)dense + (size_t)a;
      if (!tc.L.exists[idx]) continue;
      tc.gm[idx] = (edgeStress && (idx % 29 == 7)) ? 0.0 : 1.0;
      tc.xt[idx * 3 + 0] = cx + (a & 3) * 1.15 + uJit(rng);
      tc.xt[idx * 3 + 1] = cy + ((a >> 2) & 1) * 1.35 + uJit(rng);
      tc.xt[idx * 3 + 2] = cz + (a & 1) * 1.25 + uJit(rng);
      tc.x[idx * 3 + 0] = tc.xt[idx * 3 + 0] + uNoise(rng);
      tc.x[idx * 3 + 1] = tc.xt[idx * 3 + 1] + uNoise(rng);
      tc.x[idx * 3 + 2] = tc.xt[idx * 3 + 2] + uNoise(rng);
    }
  }
  if (edgeStress && A >= 32) {
    // Plant exact cutoff (15 A / 30 A), voxel boundary (15.0625 A = 241/16), threshold (0.5/1/2/4 A),
    // coincident (0 A), non-finite, and subnormal perturbation edge cases.
    tc.xt[0] = 0.0; tc.xt[1] = 0.0; tc.xt[2] = 0.0;
    tc.xt[3] = 15.0; tc.xt[4] = 0.0; tc.xt[5] = 0.0;
    tc.xt[6] = std::nextafter(15.0, 0.0); tc.xt[7] = 0.0; tc.xt[8] = 0.0;
    tc.xt[9] = 15.0625; tc.xt[10] = -15.0625; tc.xt[11] = 0.0;
    tc.xt[12] = 30.0; tc.xt[13] = 0.0; tc.xt[14] = 0.0;
    tc.xt[15] = std::nextafter(30.0, 0.0); tc.xt[16] = 0.0; tc.xt[17] = 0.0;
    tc.xt[18] = 0.0; tc.xt[19] = 0.0; tc.xt[20] = 0.0;  // exact zero distance to atom 0
    tc.x[0] = 0.0; tc.x[1] = 0.0; tc.x[2] = 0.0;
    tc.x[3] = 15.5; tc.x[4] = 0.0; tc.x[5] = 0.0;        // |dp - dg| ~ 0.5
    tc.x[6] = 14.0; tc.x[7] = 0.0; tc.x[8] = 0.0;        // |dp - dg| ~ 1.0
    tc.x[9] = 17.0625; tc.x[10] = -15.0625; tc.x[11] = 0.0;
    tc.x[12] = 26.0; tc.x[13] = 0.0; tc.x[14] = 0.0;     // |dp - dg| ~ 4.0
    tc.x[15] = 30.0 + 0x1p-1050; tc.x[16] = 0.0; tc.x[17] = 0.0;  // subnormal offset
    tc.x[18] = 0.0; tc.x[19] = 0.0; tc.x[20] = 0.0;
    // Plant a non-finite coordinate on one atom so finiteXYZ skips it cleanly.
    const size_t bad = A - 1;
    tc.xt[bad * 3] = std::numeric_limits<double>::quiet_NaN();
    tc.lossAtom[1] = 0.0;
    tc.useLossAtom = true;
  }
  std::uniform_real_distribution<double> uLogit(-4.0, 4.0);
  tc.plogitsF.resize(A * 50);
  tc.plogitsD.resize(A * 50);
  for (size_t i = 0; i < A * 50; ++i) {
    const double v = uLogit(rng);
    tc.plogitsF[i] = (float)v;
    tc.plogitsD[i] = v;
  }
  return tc;
}

uint64_t verifyCase(const TestCase& tc, bool checkOracle, bool isFallbackCase, Digest& dig) {
  uint64_t diffs = 0;
  const size_t A = tc.L.atoms();
  const std::vector<double>* lossAtomPtr = tc.useLossAtom ? &tc.lossAtom : nullptr;
  // Under -mfma with -ffp-contract=fast, GCC can contract the untouched M<64 scalar fallback
  // differently from refDiffusionLoss by 1-2 ULPs (identical on unpatched baseline); grid cases
  // and --dump/--ref-digest cross-binary comparisons remain strictly 0-ULP in all build flags.
#if defined(OF3_GRID_TEST_PARENT) && OF3_GRID_TEST_PARENT
  (void)isFallbackCase;
  const bool strictFallbackOracle = true;
#else
  const bool strictFallbackOracle = !(isFallbackCase && of3::detail::distSq3UsesFma());
#endif
  auto matches = [&](double ref, double got) {
    return sameBits(ref, got) || (!strictFallbackOracle && std::isfinite(ref) &&
                                std::isfinite(got) && std::fabs(ref - got) <= 1e-13);
  };

  for (bool rf3 : {false, true}) {
    of3::DiffusionWeights W{};
    W.rf3Lddt = rf3;

    // 1a) diffusionLoss with non-zero initial dx
    std::vector<double> dxOpt(A * 3, 0.125), dxRef(A * 3, 0.125);
    const of3::Diffusion dOpt = of3::diffusionLoss(tc.L, tc.x, tc.xt, tc.gm, 1.3, W, &dxOpt, 0.75, {}, lossAtomPtr);
    dig.addDouble(dOpt.mse);
    dig.addDouble(dOpt.bond);
    dig.addDouble(dOpt.lddt);
    dig.addDouble(dOpt.total);
    dig.addVec(dxOpt);
    if (checkOracle) {
      const of3::Diffusion dRef = refDiffusionLoss(tc.L, tc.x, tc.xt, tc.gm, 1.3, W, &dxRef, 0.75, lossAtomPtr);
      // A matching total cannot compensate for different components.
      if (!matches(dRef.mse, dOpt.mse) || !matches(dRef.bond, dOpt.bond) ||
          !matches(dRef.lddt, dOpt.lddt) || !matches(dRef.total, dOpt.total)) {
        ++diffs;
        std::fprintf(stderr, "DIFF diffusionLoss(%s, rf3=%d) scalar: ref=%.17g opt=%.17g\n",
                     tc.name.c_str(), (int)rf3, dRef.total, dOpt.total);
      }
      for (size_t i = 0; i < dxOpt.size(); ++i) {
        if (!sameBits(dxRef[i], dxOpt[i])) {
          const uint64_t aBits = bitsOf(dxRef[i]), bBits = bitsOf(dxOpt[i]);
          const uint64_t ulp = aBits > bBits ? (aBits - bBits) : (bBits - aBits);
          if (strictFallbackOracle || !std::isfinite(dxRef[i]) || !std::isfinite(dxOpt[i]) || ulp > 4u) {
            if (diffs < 10) {
              std::fprintf(stderr, "DIFF diffusionLoss(%s, rf3=%d) dx[%zu]: ref=%.17g opt=%.17g\n",
                           tc.name.c_str(), (int)rf3, i, dxRef[i], dxOpt[i]);
            }
            ++diffs;
          }
        }
      }
    }

    // 1b) diffusionLoss without dx
    const of3::Diffusion dNoDxOpt = of3::diffusionLoss(tc.L, tc.x, tc.xt, tc.gm, 1.3, W, nullptr, 0.75, {}, lossAtomPtr);
    dig.addDouble(dNoDxOpt.lddt);
    dig.addDouble(dNoDxOpt.total);
    if (checkOracle) {
      if (!sameBits(dOpt.lddt, dNoDxOpt.lddt) || !sameBits(dOpt.total, dNoDxOpt.total)) {
        ++diffs;
        std::fprintf(stderr, "DIFF diffusionLoss(%s, rf3=%d) noDx mismatch\n", tc.name.c_str(), (int)rf3);
      }
    }
  }

  // 2) lddt
  const double lOpt = of3::lddt(tc.L, tc.x, tc.xt, tc.gm);
  dig.addDouble(lOpt);
  if (checkOracle) {
    const double lRef = refLddt(tc.L, tc.x, tc.xt, tc.gm);
    if (!sameBits(lRef, lOpt)) {
      ++diffs;
      std::fprintf(stderr, "DIFF lddt(%s): ref=%.17g opt=%.17g\n", tc.name.c_str(), lRef, lOpt);
    }
  }

  // 3a) plddtLoss (float logits + grad)
  std::vector<double> gOptF(A * 50, -0.0625), gRefF(A * 50, -0.0625);
  const double pOptF = of3::plddtLoss(tc.L, tc.x, tc.xt, tc.gm, tc.plogitsF.data(), 50, 0.5, gOptF.data());
  dig.addDouble(pOptF);
  dig.addVec(gOptF);
  if (checkOracle) {
    const double pRefF = refPlddtLoss(tc.L, tc.x, tc.xt, tc.gm, tc.plogitsF.data(), 50, 0.5, gRefF.data());
    if (!sameBits(pRefF, pOptF)) {
      ++diffs;
      std::fprintf(stderr, "DIFF plddtLoss<float>(%s): ref=%.17g opt=%.17g\n", tc.name.c_str(), pRefF, pOptF);
    }
    for (size_t i = 0; i < gOptF.size(); ++i) {
      if (!sameBits(gRefF[i], gOptF[i])) {
        if (diffs < 10) {
          std::fprintf(stderr, "DIFF plddtLoss<float>(%s) g[%zu]: ref=%.17g opt=%.17g\n",
                       tc.name.c_str(), i, gRefF[i], gOptF[i]);
        }
        ++diffs;
      }
    }
  }

  // 3b) plddtLoss (double logits, no grad)
  const double pOptD = of3::plddtLoss(tc.L, tc.x, tc.xt, tc.gm, tc.plogitsD.data(), 50, 0.5, nullptr);
  dig.addDouble(pOptD);
  if (checkOracle) {
    const double pRefD = refPlddtLoss(tc.L, tc.x, tc.xt, tc.gm, tc.plogitsD.data(), 50, 0.5, nullptr);
    if (!sameBits(pRefD, pOptD)) {
      ++diffs;
      std::fprintf(stderr, "DIFF plddtLoss<double>(%s): ref=%.17g opt=%.17g\n", tc.name.c_str(), pRefD, pOptD);
    }
  }
  return diffs;
}

template <class F>
double medianMs(F&& fn, int reps = 5) {
  fn();  // warm up
  std::vector<double> ts;
  ts.reserve((size_t)reps);
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

int runBench() {
  for (int crop : {384, 768}) {
    for (bool withNuc : {false, true}) {
      TestCase tc = makeMixedCase("bench", crop, 8, 20261501ULL + (uint64_t)crop + (withNuc ? 1000ULL : 0ULL),
                                  withNuc, withNuc, false, false);
      const size_t A = tc.L.atoms();
      std::vector<double> dx(A * 3, 0.0);
      std::vector<double> pg(A * 50, 0.0);
      of3::DiffusionWeights W{};
      of3::DiffusionWeights Wrf3{};
      Wrf3.rf3Lddt = true;
      Digest dig;

      const double diffMs = medianMs([&] {
        std::fill(dx.begin(), dx.end(), 0.0);
        auto d = of3::diffusionLoss(tc.L, tc.x, tc.xt, tc.gm, 1.0, W, &dx, 1.0);
        dig.addDouble(d.total);
      });
      dig.addVec(dx);

      const double diffNoDxMs = medianMs([&] {
        auto d = of3::diffusionLoss(tc.L, tc.x, tc.xt, tc.gm, 1.0, W, nullptr, 1.0);
        dig.addDouble(d.total);
      });

      const double diffRf3Ms = medianMs([&] {
        std::fill(dx.begin(), dx.end(), 0.0);
        auto d = of3::diffusionLoss(tc.L, tc.x, tc.xt, tc.gm, 1.0, Wrf3, &dx, 1.0);
        dig.addDouble(d.total);
      });
      dig.addVec(dx);

      const double lddtMs = medianMs([&] {
        const double v = of3::lddt(tc.L, tc.x, tc.xt, tc.gm);
        dig.addDouble(v);
      });

      const double plddtMs = medianMs([&] {
        std::fill(pg.begin(), pg.end(), 0.0);
        const double v = of3::plddtLoss(tc.L, tc.x, tc.xt, tc.gm, tc.plogitsF.data(), 50, 1.0, pg.data());
        dig.addDouble(v);
      });
      dig.addVec(pg);

      std::printf("BENCH crop=%d nuc=%d atoms=%zu diff=%.3fms diffNoDx=%.3fms diffRf3=%.3fms lddt=%.3fms plddt=%.3fms digest=%016llx\n",
                  crop, (int)withNuc, A, diffMs, diffNoDxMs, diffRf3Ms, lddtMs, plddtMs, (unsigned long long)dig.h);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dumpPath;
  std::string refDigestHex;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      return runBench();
    } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      dumpPath = argv[++i];
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigestHex = argv[++i];
    }
  }

  std::vector<TestCase> oracleCases;
  oracleCases.push_back(makeMixedCase("small_fallback_10x5", 10, 5, 101, true, true, true, true));
  oracleCases.push_back(makeMixedCase("grid_prot_35x5", 35, 5, 202, false, false, false, true));
  oracleCases.push_back(makeMixedCase("grid_mixed_48x6", 48, 6, 303, true, true, true, true));
  oracleCases.push_back(makeMixedCase("grid_tail_67x7", 67, 7, 404, true, false, true, true));
  oracleCases.push_back(makeMixedCase("grid_allnuc_40x4", 40, 4, 505, true, true, false, false));

  // Realistic crop=384 case (3,072 atoms) verified via exact binary dump/digest across unpatched vs patched builds.
  TestCase crop384 = makeMixedCase("crop384_mixed", 384, 8, 606, true, true, true, false);

  std::vector<uint64_t> dumpBuf;
  Digest dig;
  if (!dumpPath.empty()) dig.dump = &dumpBuf;

  const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_TOWARDZERO", "FE_UPWARD", "FE_DOWNWARD"};
  uint64_t totalDiffs = 0;

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeNames[mi]);
      return 1;
    }
    uint64_t modeDiffs = 0;
#if !defined(OF3_GRID_TEST_PARENT) || !OF3_GRID_TEST_PARENT
    if (of3::detail::probeDistSq3UsesFma() != of3::detail::distSq3UsesFma()) {
      std::fprintf(stderr, "DIFF FMA detection in %s disagrees with cached result\n", modeNames[mi]);
      ++modeDiffs;
    }
#endif
    for (size_t ci = 0; ci < oracleCases.size(); ++ci) {
      modeDiffs += verifyCase(oracleCases[ci], true, ci == 0, dig);
    }
    // Also exercise crop=384 under every rounding mode into the digest/dump.
    modeDiffs += verifyCase(crop384, false, false, dig);
    std::printf("MODE %-14s diffs=%llu\n", modeNames[mi], (unsigned long long)modeDiffs);
    totalDiffs += modeDiffs;
  }
  std::fesetround(FE_TONEAREST);

  if (!dumpPath.empty()) {
    FILE* f = std::fopen(dumpPath.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "FAIL: cannot open dump file %s\n", dumpPath.c_str());
      return 1;
    }
    const size_t wrote = std::fwrite(dumpBuf.data(), sizeof(uint64_t), dumpBuf.size(), f);
    std::fclose(f);
    if (wrote != dumpBuf.size()) {
      std::fprintf(stderr, "FAIL: short write to %s\n", dumpPath.c_str());
      return 1;
    }
    std::printf("DUMPED %zu uint64 words to %s\n", dumpBuf.size(), dumpPath.c_str());
  }

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)dig.h);
  std::printf("DIFFS=%llu DIGEST=%s\n", (unsigned long long)totalDiffs, hexBuf);
  if (!refDigestHex.empty() && refDigestHex != hexBuf) {
    std::fprintf(stderr, "FAIL: digest mismatch expected=%s got=%s\n", refDigestHex.c_str(), hexBuf);
    return 1;
  }
  return totalDiffs == 0 ? 0 : 1;
}
