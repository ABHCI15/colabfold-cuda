// Standalone 0-ULP bit-exact parity, rounding-mode, edge-case, and benchmark suite
// for b2::diffusionLoss (grad/boltz2loss.h).
//
// Compile & run:
//   g++ -O3 -std=c++17 -pthread -Wall -Wextra -Igrad grad/boltz2loss_diffusion_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Igrad grad/boltz2loss_diffusion_perf_parity_test.cpp -o /tmp/t_nat && /tmp/t_nat
//   g++ -O2 -g -std=c++17 -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -Igrad grad/boltz2loss_diffusion_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan

#include "boltz2loss.h"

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

void setSlotName(std::vector<int>& names, size_t sl, const char* s) {
  const size_t len = std::strlen(s);
  const size_t lim = len < 4 ? len : 4;
  for (size_t q = 0; q < lim; ++q) names[sl * 4 + q] = (int)(unsigned char)s[q] - 32;
}

void fnvMix(uint64_t& h, const void* p, size_t n) noexcept {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

void fnvMixDouble(uint64_t& h, double v) noexcept {
  if (std::isnan(v)) {
    const uint64_t q = 0x7ff8000000000000ULL;
    fnvMix(h, &q, sizeof(q));
  } else {
    fnvMix(h, &v, sizeof(v));
  }
}

struct DiffCase {
  std::string name;
  of3::Layout L;
  b2::Layout B;
  std::vector<float> existsF;
  std::vector<int> names, aatype, isMod, asym, isDna, isRna, isLig;
  std::vector<double> xt, x, gm;
  double sigma = 4.0;
  double scale = 1.3;
  bool testNoDx = true;
};

void finalizeLayout(DiffCase& C, int nTok, int dense) {
  C.L = of3::makeLayout(nTok, dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(),
                        C.isLig.data(), C.isMod.data(), C.asym.data(), nullptr);
  C.B = b2::makeLayout(C.L, C.names.data(), C.aatype.data(), C.isMod.data());
}

void allocCase(DiffCase& C, int nTok, int dense) {
  const size_t A = (size_t)nTok * (size_t)dense;
  C.existsF.assign(A, 0.0f);
  C.names.assign(A * 4, 0);
  C.aatype.assign((size_t)nTok, 0);
  C.isMod.assign((size_t)nTok, 0);
  C.asym.assign((size_t)nTok, 1);
  C.isDna.assign((size_t)nTok, 0);
  C.isRna.assign((size_t)nTok, 0);
  C.isLig.assign((size_t)nTok, 0);
  C.xt.assign(A * 3, 0.0);
  C.x.assign(A * 3, 0.0);
  C.gm.assign(A, 0.0);
}

// Build realistic globular protein / mixed protein+DNA+RNA+ligand structure with `nRes * 5 + nLig` live atoms.
void buildGlobularCase(DiffCase& C, const char* name, int nRes, bool mixedNuc, int nLig,
                       double radScale, uint64_t seed) {
  C.name = name;
  const int dense = 8;
  const int nTok = nRes + nLig;
  allocCase(C, nTok, dense);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const double rad = radScale * std::cbrt(std::max(1.0, (double)nRes / 400.0));
  for (int r = 0; r < nRes; ++r) {
    const bool dna = mixedNuc && (r % 6 == 2);
    const bool rna = mixedNuc && (r % 6 == 5);
    const bool nuc = dna || rna;
    C.asym[(size_t)r] = dna ? 2 : rna ? 3 : 1;
    C.isDna[(size_t)r] = dna ? 1 : 0;
    C.isRna[(size_t)r] = rna ? 1 : 0;
    C.aatype[(size_t)r] = nuc ? (21 + (r % 5)) : (r % 20);
    const double t = (double)r;
    const double bx = rad * std::sin(t * 0.17) * std::cos(t * 0.031);
    const double by = rad * std::sin(t * 0.17) * std::sin(t * 0.031);
    const double bz = rad * std::cos(t * 0.17);
    const bool resolved = (U(rng) > 0.04);
    for (int s = 0; s < 5; ++s) {
      const size_t sl = (size_t)r * (size_t)dense + (size_t)s;
      C.existsF[sl] = 1.0f;
      const char* nm = nuc ? ((s == 0) ? "C1'" : (s == 1) ? "C3'" : (s == 2) ? "C4'" : (s == 3) ? "C4" : "C2")
                           : ((s == 0) ? "N" : (s == 1) ? "CA" : (s == 2) ? "C" : (s == 3) ? "O" : "CB");
      setSlotName(C.names, sl, nm);
      C.xt[sl * 3 + 0] = bx + 1.35 * std::cos(s * 1.15);
      C.xt[sl * 3 + 1] = by + 1.35 * std::sin(s * 1.15);
      C.xt[sl * 3 + 2] = bz + 0.38 * s;
      C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.85 * N(rng);
      C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.85 * N(rng);
      C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.85 * N(rng);
      C.gm[sl] = resolved ? 1.0 : 0.0;
    }
  }
  for (int l = 0; l < nLig; ++l) {
    const int tok = nRes + l;
    C.asym[(size_t)tok] = 100 + (l / 8);
    C.isLig[(size_t)tok] = 1;
    const size_t sl = (size_t)tok * (size_t)dense;
    C.existsF[sl] = 1.0f;
    setSlotName(C.names, sl, "C1");
    C.xt[sl * 3 + 0] = 4.0 * std::cos(l * 0.7);
    C.xt[sl * 3 + 1] = 4.0 * std::sin(l * 0.7);
    C.xt[sl * 3 + 2] = -3.0 + 0.4 * l;
    C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.6 * N(rng);
    C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.6 * N(rng);
    C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.6 * N(rng);
    C.gm[sl] = 1.0;
  }
  finalizeLayout(C, nTok, dense);
}

// Adversarial boundary case in grid mode (M >= 64):
// - exact 15 A and 30 A cutoffs (+-1 ULP and exact)
// - dp == 0 (exact -1e-6 cancellation) and dp == dg (zero subgradient) mixed inside 8-hit batches
// - huge predicted displacement (dp = +Inf, del ~ 708.5 subnormal sigmoid)
// - NaN / Inf in xt (excluded from buckets) and in x (propagated through SIMD hit eval)
void buildAdversarialBoundaryCase(DiffCase& C, bool includeNonFiniteX) {
  C.name = includeNonFiniteX ? "adversarial_nan_inf_x" : "adversarial_boundaries";
  const int nTok = 96;
  const int dense = 1;
  allocCase(C, nTok, dense);
  std::mt19937_64 rng(includeNonFiniteX ? 9091 : 9090);
  std::uniform_real_distribution<double> U(-2.0, 2.0);

  for (int i = 0; i < nTok; ++i) {
    C.existsF[(size_t)i] = 1.0f;
    C.gm[(size_t)i] = 1.0;
    setSlotName(C.names, (size_t)i, "CA");
    C.asym[(size_t)i] = 1;
    // Spread baseline atoms far apart so special pairs are isolated unless grouped.
    C.xt[(size_t)i * 3 + 0] = 0.0;
    C.xt[(size_t)i * 3 + 1] = 200.0 * i;
    C.xt[(size_t)i * 3 + 2] = 0.0;
    C.x[(size_t)i * 3 + 0] = C.xt[(size_t)i * 3 + 0] + U(rng);
    C.x[(size_t)i * 3 + 1] = C.xt[(size_t)i * 3 + 1] + U(rng);
    C.x[(size_t)i * 3 + 2] = C.xt[(size_t)i * 3 + 2] + U(rng);
  }

  // Group 0..11: exact 15 A and 30 A boundary pairs (below, exact, above).
  for (int p = 0; p < 6; ++p) {
    const int a = 2 * p, b = 2 * p + 1;
    const double cut = (p < 3) ? 15.0 : 30.0;
    const double d = (p % 3 == 0) ? std::nextafter(cut, 0.0)
                   : (p % 3 == 1) ? cut
                                  : std::nextafter(cut, cut + 10.0);
    if (p >= 3) {
      C.isDna[(size_t)a] = 1;
      C.isRna[(size_t)b] = 1;
    }
    C.xt[(size_t)a * 3 + 0] = -0.03125;
    C.xt[(size_t)b * 3 + 0] = d - 0.03125;
    C.xt[(size_t)b * 3 + 1] = C.xt[(size_t)a * 3 + 1];
    C.x[(size_t)a * 3 + 0] = 0.0;
    C.x[(size_t)a * 3 + 1] = 0.0;
    C.x[(size_t)a * 3 + 2] = 0.0;
    C.x[(size_t)b * 3 + 0] = d + 0.1 * (p - 2);
    C.x[(size_t)b * 3 + 1] = 0.25;
    C.x[(size_t)b * 3 + 2] = -0.15;
  }

  // Group 20..35: dense 16-atom cluster (all within 15 A) exercising partial grad masks:
  // - atom 21: dp == 0 relative to atom 20 (x[20] - x[21] + 1e-6 == 0)
  // - atom 22: dp == dg relative to atom 20
  // - atom 23: del ~ 708.5 (near exp overflow / subnormal sigmoid)
  // - atom 24: huge predicted coordinate 1e200 -> dp == +Inf
  for (int i = 20; i < 36; ++i) {
    C.xt[(size_t)i * 3 + 0] = 500.0 + 0.7 * (i - 20);
    C.xt[(size_t)i * 3 + 1] = 500.0;
    C.xt[(size_t)i * 3 + 2] = 500.0;
    C.x[(size_t)i * 3 + 0] = C.xt[(size_t)i * 3 + 0] + 0.3 * ((i % 5) - 2);
    C.x[(size_t)i * 3 + 1] = C.xt[(size_t)i * 3 + 1] + 0.2 * ((i % 3) - 1);
    C.x[(size_t)i * 3 + 2] = C.xt[(size_t)i * 3 + 2];
  }
  constexpr double eps = 1e-6;
  // Make atom 20 -> atom 21 have exact dp == 0.
  C.x[20 * 3 + 0] = 500.0 - eps; C.x[20 * 3 + 1] = 500.0 - eps; C.x[20 * 3 + 2] = 500.0 - eps;
  C.x[21 * 3 + 0] = 500.0;       C.x[21 * 3 + 1] = 500.0;       C.x[21 * 3 + 2] = 500.0;
  // Make atom 20 -> atom 22 have exact dp == dg (dg = 1.4 along x).
  const double dg20_22 = C.xt[22 * 3 + 0] - C.xt[20 * 3 + 0];
  C.x[22 * 3 + 0] = C.x[20 * 3 + 0] + dg20_22 + eps;
  C.x[22 * 3 + 1] = C.x[20 * 3 + 1] + eps;
  C.x[22 * 3 + 2] = C.x[20 * 3 + 2] + eps;
  // Make atom 20 -> atom 23 have del ~ 708.5 (subnormal sigmoid / Ziv boundary).
  C.x[23 * 3 + 0] = C.x[20 * 3 + 0] + 710.6;
  C.x[23 * 3 + 1] = C.x[20 * 3 + 1];
  C.x[23 * 3 + 2] = C.x[20 * 3 + 2];
  // Make atom 24 have huge finite predicted coordinate (overflows dp2 to +Inf).
  C.x[24 * 3 + 0] = 1e200;

  // Group 40..42: non-finite xt (NaN, +Inf, -Inf) — must be excluded cleanly from voxel grid.
  C.xt[40 * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
  C.xt[41 * 3 + 1] = std::numeric_limits<double>::infinity();
  C.xt[42 * 3 + 2] = -std::numeric_limits<double>::infinity();

  // Optional non-finite x inside the dense cluster (tests NaN/Inf propagation in SIMD hit eval).
  if (includeNonFiniteX) {
    C.x[25 * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
    C.x[26 * 3 + 1] = std::numeric_limits<double>::infinity();
    C.x[27 * 3 + 2] = -std::numeric_limits<double>::infinity();
  }

  finalizeLayout(C, nTok, dense);
}

// Sparse M = 8320 (> 8192) case to exercise the multi-pass radix-sort path in sortDiffHits quickly (even under ASan).
void buildLargeSparseCase(DiffCase& C) {
  C.name = "sparse_m8320_radix";
  const int nTok = 8320;
  const int dense = 1;
  allocCase(C, nTok, dense);
  std::mt19937_64 rng(7777);
  std::normal_distribution<double> N(0.0, 0.4);
  for (int i = 0; i < nTok; ++i) {
    C.existsF[(size_t)i] = 1.0f;
    C.gm[(size_t)i] = 1.0;
    C.isRna[(size_t)i] = (i % 17 == 0) ? 1 : 0;
    setSlotName(C.names, (size_t)i, "CA");
    // Place atoms along a loose helix spanning > 1000 A so each atom has ~20-100 hits across >1 neighbor buckets.
    const double ang = 0.25 * i;
    C.xt[(size_t)i * 3 + 0] = 12.0 * std::cos(ang);
    C.xt[(size_t)i * 3 + 1] = 12.0 * std::sin(ang);
    C.xt[(size_t)i * 3 + 2] = 0.42 * i;
    C.x[(size_t)i * 3 + 0] = C.xt[(size_t)i * 3 + 0] + N(rng);
    C.x[(size_t)i * 3 + 1] = C.xt[(size_t)i * 3 + 1] + N(rng);
    C.x[(size_t)i * 3 + 2] = C.xt[(size_t)i * 3 + 2] + N(rng);
  }
  finalizeLayout(C, nTok, dense);
}

// Verbatim scalar reference (matching pre-SIMD scalar b2::diffusionLoss arithmetic and ordering).
b2::Diffusion refDiffusionLoss(const b2::Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double sigma, const b2::DiffusionWeights& W,
                               std::vector<double>* dx, double scale) {
  b2::Diffusion D;
  if (!B.L || B.L->n <= 0 || B.L->dense <= 0) {
    if (B.L && B.L->n == 0 && B.L->dense > 0) {
      D.lddt = 1.0;
      D.total = D.lddt;
    }
    return D;
  }
  const of3::Layout& L = *B.L;
  const size_t A = L.atoms();
  const size_t nValid = std::min({A, L.exists.size(), gm.size(), x.size() / 3, xt.size() / 3});
  const double lw = (sigma * sigma + W.sigmaData * W.sigmaData) / ((sigma * W.sigmaData) * (sigma * W.sigmaData));
  std::vector<double> wa(nValid, 0.0);
  std::vector<size_t> live;
  live.reserve(nValid);
  double sw = 0.0;
  for (size_t i = 0; i < nValid; ++i) {
    if (!L.exists[i] || !(gm[i] > 0)) continue;
    const int tk = (int)(i / (size_t)L.dense);
    wa[i] = 1 + W.dna * L.dna[tk] + W.rna * L.rna[tk] + W.ligand * L.ligand[tk];
    sw += wa[i];
    live.push_back(i);
  }
  {
    double R[3][3], tr[3];
    of3::weightedAlign(xt, x, wa, R, tr);
    const double den = 3 * sw + 1e-5;
    for (size_t i : live) {
      for (int p = 0; p < 3; ++p) {
        double al = tr[p];
        for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + (size_t)c];
        const double e = x[i * 3 + (size_t)p] - al;
        D.mse += wa[i] * e * e / den;
        if (dx && i * 3 + (size_t)p < dx->size()) (*dx)[i * 3 + (size_t)p] += scale * W.mse * lw * 2 * wa[i] * e / den;
      }
    }
  }
  const size_t M = live.size();
  struct Term { size_t l, m; double u[3]; };
  std::vector<Term> terms;
  double num = 0.0, cnt = 0.0;
  for (size_t a = 0; a < M; ++a) {
    const size_t l = live[a];
    if (!std::isfinite(xt[l * 3]) || !std::isfinite(xt[l * 3 + 1]) || !std::isfinite(xt[l * 3 + 2])) continue;
    const double cut = L.nucleotide((int)(l / (size_t)L.dense)) ? 30.0 : 15.0;
    const double cut2 = cut * cut;
    for (size_t b = 0; b < M; ++b) {
      if (a == b) continue;
      const size_t m = live[b];
      if (!std::isfinite(xt[m * 3]) || !std::isfinite(xt[m * 3 + 1]) || !std::isfinite(xt[m * 3 + 2])) continue;
      const double d0 = xt[l * 3 + 0] - xt[m * 3 + 0];
      const double d1 = xt[l * 3 + 1] - xt[m * 3 + 1];
      const double d2 = xt[l * 3 + 2] - xt[m * 3 + 2];
      double sq = 0.0;
      sq += d0 * d0;
      sq += d1 * d1;
      sq += d2 * d2;
      if (!(sq <= cut2)) continue;
      const double dg = std::sqrt(sq);
      if (!(dg < cut)) continue;
      const double v0 = x[l * 3 + 0] - x[m * 3 + 0] + 1e-6;
      const double v1 = x[l * 3 + 1] - x[m * 3 + 1] + 1e-6;
      const double v2 = x[l * 3 + 2] - x[m * 3 + 2] + 1e-6;
      double dp2 = 0.0;
      dp2 += v0 * v0;
      dp2 += v1 * v1;
      dp2 += v2 * v2;
      const double dp = std::sqrt(dp2);
      const double del = std::fabs(dg - dp);
      const double cs[4] = {0.5, 1.0, 2.0, 4.0};
      double e = 0.0, de = 0.0;
      for (int q = 0; q < 4; ++q) {
        const double s = 1.0 / (1.0 + std::exp(-(cs[q] - del)));
        e += s / 4.0;
        de -= s * (1.0 - s) / 4.0;
      }
      num += e;
      cnt += 1.0;
      if (dx && dp != 0.0 && dp != dg) {
        const double g0 = de * (dp > dg ? 1.0 : -1.0);
        terms.push_back({l, m, {-scale * g0 * v0 / dp, -scale * g0 * v1 / dp, -scale * g0 * v2 / dp}});
      }
    }
  }
  const double denLddt = cnt + 1e-5;
  D.lddt = 1.0 - num / denLddt;
  if (dx) {
    for (const auto& t : terms) {
      for (int p = 0; p < 3; ++p) {
        const double g = t.u[p] / denLddt;
        if (t.l * 3 + (size_t)p < dx->size()) (*dx)[t.l * 3 + (size_t)p] += g;
        if (t.m * 3 + (size_t)p < dx->size()) (*dx)[t.m * 3 + (size_t)p] -= g;
      }
    }
  }
  D.total = W.mse * lw * D.mse + D.lddt;
  return D;
}

#ifndef B2_DIFF_HAS_SIMD_DISPATCH
bool localTuContractsFma() noexcept {
  volatile double a = 0x1.0000000000001p+0;
  volatile double c = -(1.0 + 0x1p-51);
  const double av = a, cv = c;
  return (av * av + cv) == 0x1p-104;
}
#endif

struct DispatchInfo {
  int mode = 0;
  const char* name = "base";
  bool fma = false;
};

DispatchInfo activeDispatchInfo() noexcept {
  DispatchInfo info;
#ifdef B2_DIFF_HAS_SIMD_DISPATCH
  info.mode = b2::detail::diffSimdMode();
  info.name = b2::detail::diffSimdName(info.mode);
  info.fma = b2::detail::diffTuContractsFma();
#else
  info.mode = 0;
  info.name = "base";
  info.fma = localTuContractsFma();
#endif
  return info;
}

bool parseSimdTierArg(const char* s, int& outTier) noexcept {
  if (std::strcmp(s, "scalar") == 0 || std::strcmp(s, "0") == 0) { outTier = 0; return true; }
  if (std::strcmp(s, "avx2") == 0 || std::strcmp(s, "1") == 0) { outTier = 1; return true; }
  if (std::strcmp(s, "avx512") == 0 || std::strcmp(s, "2") == 0) { outTier = 2; return true; }
  if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "-1") == 0) { outTier = -1; return true; }
  return false;
}

bool bitsEqual(double a, double b) noexcept {
  if (std::memcmp(&a, &b, sizeof(double)) == 0) return true;
  return std::isnan(a) && std::isnan(b);
}

int runBench(int M, bool mixed, int reps) {
  const int nRes = M / 5;
  DiffCase C;
  buildGlobularCase(C, mixed ? "bench_mixed" : "bench_prot", nRes, mixed, 0, 18.0, 4242);
  b2::DiffusionWeights W;
  std::vector<double> dx(C.xt.size(), 0.0);

  // Warmup
  for (int w = 0; w < 2; ++w) {
    std::fill(dx.begin(), dx.end(), 0.0);
    (void)b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, &dx, 1.0);
    (void)b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, nullptr, 1.0);
  }

  using Clk = std::chrono::steady_clock;
  std::vector<double> dxMs, noDxMs;
  uint64_t digest = 14695981039346656037ULL;
  for (int r = 0; r < reps; ++r) {
    std::fill(dx.begin(), dx.end(), 0.0);
    const auto t0 = Clk::now();
    const auto d = b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, &dx, 1.0);
    const auto t1 = Clk::now();
    dxMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (r == 0) {
      fnvMixDouble(digest, d.mse);
      fnvMixDouble(digest, d.lddt);
      fnvMixDouble(digest, d.total);
      for (double v : dx) fnvMixDouble(digest, v);
    }
  }
  for (int r = 0; r < reps; ++r) {
    const auto t0 = Clk::now();
    const auto d = b2::diffusionLoss(C.B, C.x, C.xt, C.gm, 4.0, W, nullptr, 1.0);
    const auto t1 = Clk::now();
    noDxMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (r == 0) {
      fnvMixDouble(digest, d.mse);
      fnvMixDouble(digest, d.lddt);
      fnvMixDouble(digest, d.total);
    }
  }
  std::sort(dxMs.begin(), dxMs.end());
  std::sort(noDxMs.begin(), noDxMs.end());
  const double medDx = dxMs[dxMs.size() / 2];
  const double medNoDx = noDxMs[noDxMs.size() / 2];
  const DispatchInfo di = activeDispatchInfo();
  std::printf("BENCH M=%d kind=%s dispatch=%s mode=%d fma=%s dx_ms=%.4f nodx_ms=%.4f DIGEST=0x%016llx\n",
              M, mixed ? "mixed" : "prot", di.name, di.mode, di.fma ? "yes" : "no",
              medDx, medNoDx, (unsigned long long)digest);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dumpPath, comparePath, refDigestHex;
  bool doBench = false;
  int benchM = 2000, benchReps = 5;
  bool benchMixed = false;
  bool hasForceSimd = false;
  int forceSimdTier = -1;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      dumpPath = argv[++i];
    } else if (std::strcmp(argv[i], "--compare") == 0 && i + 1 < argc) {
      comparePath = argv[++i];
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigestHex = argv[++i];
    } else if (std::strcmp(argv[i], "--force-simd") == 0 && i + 1 < argc) {
      if (!parseSimdTierArg(argv[++i], forceSimdTier)) {
        std::fprintf(stderr, "FAIL: invalid --force-simd value '%s' (expected 0|1|2|-1|scalar|avx2|avx512|auto)\n",
                     argv[i]);
        return 1;
      }
      hasForceSimd = true;
    } else if (std::strncmp(argv[i], "--force-simd=", 13) == 0) {
      if (!parseSimdTierArg(argv[i] + 13, forceSimdTier)) {
        std::fprintf(stderr, "FAIL: invalid --force-simd value '%s' (expected 0|1|2|-1|scalar|avx2|avx512|auto)\n",
                     argv[i] + 13);
        return 1;
      }
      hasForceSimd = true;
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') benchM = std::atoi(argv[++i]);
      if (i + 1 < argc && argv[i + 1][0] != '-') benchMixed = (std::strcmp(argv[++i], "mixed") == 0);
      if (i + 1 < argc && argv[i + 1][0] != '-') benchReps = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--skip-bench") == 0) {
      doBench = false;
    }
  }
  if (hasForceSimd) {
#ifdef B2_DIFF_HAS_SIMD_DISPATCH
    b2::detail::setDiffSimdTierCap(forceSimdTier);
#else
    std::fprintf(stderr, "FAIL: --force-simd is not supported by this header build\n");
    return 1;
#endif
  }
  if (doBench) return runBench(benchM, benchMixed, benchReps);

  // Build test cases in final vector storage so B.L pointers remain valid.
  constexpr int kNumCases = 7;
  std::vector<DiffCase> cases(kNumCases);
  buildGlobularCase(cases[0], "prot_lig_15A", 60, false, 24, 15.0, 1001);
  buildGlobularCase(cases[1], "mixed_prot_dna_rna_lig", 80, true, 16, 17.0, 1002);
  buildGlobularCase(cases[2], "pure_nuc_30A", 50, true, 0, 14.0, 1003);
  for (int r = 0; r < 50; ++r) {
    cases[2].isRna[(size_t)r] = (r % 2 == 0) ? 1 : 0;
    cases[2].isDna[(size_t)r] = (r % 2 == 1) ? 1 : 0;
  }
  finalizeLayout(cases[2], 50, 8);
  buildAdversarialBoundaryCase(cases[3], false);
  buildAdversarialBoundaryCase(cases[4], true);
  buildGlobularCase(cases[5], "small_non_grid", 6, true, 2, 10.0, 1006);
  buildLargeSparseCase(cases[6]);

  struct RoundInfo { int mode; const char* name; };
  const RoundInfo modes[4] = {
      {FE_TONEAREST, "FE_TONEAREST"},
      {FE_UPWARD, "FE_UPWARD"},
      {FE_DOWNWARD, "FE_DOWNWARD"},
      {FE_TOWARDZERO, "FE_TOWARDZERO"},
  };

  std::vector<double> allVals;
  allVals.reserve(250000);
  uint64_t digest = 14695981039346656037ULL;
  size_t refDiffs = 0;

  const int savedRound = std::fegetround();
  const b2::DiffusionWeights W;

  for (const auto& rm : modes) {
    if (std::fesetround(rm.mode) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", rm.name);
      return 1;
    }
#if defined(__GNUC__)
    asm volatile("" ::: "memory");
#endif
    for (int ci = 0; ci < kNumCases; ++ci) {
      const auto& C = cases[(size_t)ci];
      // 1) +dx path
      std::vector<double> dxGot(C.xt.size(), 0.125);
      const auto dGot = b2::diffusionLoss(C.B, C.x, C.xt, C.gm, C.sigma, W, &dxGot, C.scale);
      allVals.push_back(dGot.mse);
      allVals.push_back(dGot.lddt);
      allVals.push_back(dGot.total);
      fnvMixDouble(digest, dGot.mse);
      fnvMixDouble(digest, dGot.lddt);
      fnvMixDouble(digest, dGot.total);
      for (double v : dxGot) {
        allVals.push_back(v);
        fnvMixDouble(digest, v);
      }

      // 2) noDx path
      if (C.testNoDx) {
        const auto dNo = b2::diffusionLoss(C.B, C.x, C.xt, C.gm, C.sigma, W, nullptr, C.scale);
        allVals.push_back(dNo.mse);
        allVals.push_back(dNo.lddt);
        allVals.push_back(dNo.total);
        fnvMixDouble(digest, dNo.mse);
        fnvMixDouble(digest, dNo.lddt);
        fnvMixDouble(digest, dNo.total);
        if (!bitsEqual(dNo.mse, dGot.mse) || !bitsEqual(dNo.lddt, dGot.lddt) || !bitsEqual(dNo.total, dGot.total)) {
          ++refDiffs;
          std::fprintf(stderr, "FAIL [%s/%s] noDx != +dx: lddt %.17g vs %.17g\n",
                       rm.name, C.name.c_str(), dNo.lddt, dGot.lddt);
        }
      }

      // 3) Check against verbatim scalar reference on all cases except O(M^2) M=8320 (checked via unpatched binary too).
      if (ci < 6) {
        std::vector<double> dxRef(C.xt.size(), 0.125);
        const auto dRef = refDiffusionLoss(C.B, C.x, C.xt, C.gm, C.sigma, W, &dxRef, C.scale);
        auto chk = [&](double got, double want, const char* what, size_t idx) {
          if (!bitsEqual(got, want)) {
            if (refDiffs < 16) {
              std::fprintf(stderr, "DIFF [%s/%s] %s[%zu]: got=%.17g want=%.17g\n",
                           rm.name, C.name.c_str(), what, idx, got, want);
            }
            ++refDiffs;
          }
        };
        chk(dGot.mse, dRef.mse, "mse", 0);
        chk(dGot.lddt, dRef.lddt, "lddt", 0);
        chk(dGot.total, dRef.total, "total", 0);
        for (size_t k = 0; k < dxGot.size(); ++k) chk(dxGot[k], dxRef[k], "dx", k);
      }
    }
  }
  std::fesetround(savedRound);

  if (!dumpPath.empty()) {
    std::FILE* f = std::fopen(dumpPath.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "FAIL: cannot open dump file %s\n", dumpPath.c_str());
      return 1;
    }
    const uint64_t n = (uint64_t)allVals.size();
    const bool ok = (std::fwrite(&n, sizeof(n), 1, f) == 1) &&
                    (std::fwrite(allVals.data(), sizeof(double), allVals.size(), f) == allVals.size());
    std::fclose(f);
    if (!ok) {
      std::fprintf(stderr, "FAIL: short write to %s\n", dumpPath.c_str());
      return 1;
    }
  }

  size_t cmpDiffs = 0;
  if (!comparePath.empty()) {
    std::FILE* f = std::fopen(comparePath.c_str(), "rb");
    if (!f) {
      std::fprintf(stderr, "FAIL: cannot open compare file %s\n", comparePath.c_str());
      return 1;
    }
    uint64_t n = 0;
    if (std::fread(&n, sizeof(n), 1, f) != 1 || n != (uint64_t)allVals.size()) {
      std::fprintf(stderr, "FAIL: compare size mismatch (file=%llu, got=%zu)\n",
                   (unsigned long long)n, allVals.size());
      std::fclose(f);
      return 1;
    }
    std::vector<double> refVals(allVals.size());
    if (std::fread(refVals.data(), sizeof(double), refVals.size(), f) != refVals.size()) {
      std::fprintf(stderr, "FAIL: short read from %s\n", comparePath.c_str());
      std::fclose(f);
      return 1;
    }
    std::fclose(f);
    for (size_t i = 0; i < allVals.size(); ++i) {
      if (!bitsEqual(allVals[i], refVals[i])) {
        if (cmpDiffs < 16) {
          std::fprintf(stderr, "CMP_DIFF[%zu]: got=%.17g ref=%.17g\n", i, allVals[i], refVals[i]);
        }
        ++cmpDiffs;
      }
    }
  }

  bool digestMismatch = false;
  if (!refDigestHex.empty()) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", (unsigned long long)digest);
    if (refDigestHex != buf) {
      std::fprintf(stderr, "FAIL: digest mismatch got=%s want=%s\n", buf, refDigestHex.c_str());
      digestMismatch = true;
    }
  }

  const size_t totalDiffs = refDiffs + cmpDiffs;
  const DispatchInfo di = activeDispatchInfo();
  std::printf("VALUES=%zu REF_DIFFS=%zu CMP_DIFFS=%zu DIFFS=%zu DIGEST=0x%016llx dispatch=%s mode=%d fma=%s\n",
              allVals.size(), refDiffs, cmpDiffs, totalDiffs, (unsigned long long)digest,
              di.name, di.mode, di.fma ? "yes" : "no");
  if (totalDiffs != 0 || digestMismatch) {
    std::printf("FAIL boltz2loss_diffusion_perf_parity_test\n");
    return 1;
  }
  std::printf("PASS boltz2loss_diffusion_perf_parity_test\n");
  return 0;
}
