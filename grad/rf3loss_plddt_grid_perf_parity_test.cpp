// Standalone 0-ULP parity, 4-rounding-mode, boundary/NaN/Inf/tail-length, and warm-ABBA benchmark
// suite for grad/rf3loss.h rf3::plddtLoss float32 spatial-grid SIMD dispatch (AVX-512F / AVX2 / scalar).
//
// Usage:
//   ./test [--ref-digest <16-hex>] [--bench] [--bench-only] [--iters <N>] [--atoms <M>]
#include "rf3loss.h"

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

static uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

static uint64_t canonDoubleBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

static void mixDouble(uint64_t& h, double v) noexcept {
  h = fnvMix(h, canonDoubleBits(v));
}

static void mixVec(uint64_t& h, const std::vector<double>& v) noexcept {
  for (double x : v) mixDouble(h, x);
}

struct PlddtCase {
  of3::Layout L;
  std::vector<double> x, xt, gm;
  std::vector<float> logitsF;
  std::vector<double> logitsD;
};

static PlddtCase makeGlobularCase(uint64_t seed, int nRes, int dense, int K = 50, double density = 0.10) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(-2.0, 2.0);
  PlddtCase C;
  C.L.n = nRes;
  C.L.dense = dense;
  const size_t A = (size_t)nRes * (size_t)dense;
  C.L.exists.assign(A, 1);
  C.L.start.resize((size_t)nRes);
  C.L.rep.resize((size_t)nRes);
  C.L.lddtRep.resize((size_t)nRes);
  C.L.protein.assign((size_t)nRes, 1);
  C.L.dna.assign((size_t)nRes, 0);
  C.L.rna.assign((size_t)nRes, 0);
  C.L.ligand.assign((size_t)nRes, 0);
  C.L.atomized.assign((size_t)nRes, 0);
  C.L.asym.assign((size_t)nRes, 1);
  C.x.resize(A * 3);
  C.xt.resize(A * 3);
  C.gm.assign(A, 1.0);
  C.logitsF.resize(A * (size_t)K);
  C.logitsD.resize(A * (size_t)K);
  const double V = (double)std::max<size_t>(A, 1) / density;
  const double R = std::cbrt(3.0 * V / (4.0 * 3.141592653589793));
  for (int t = 0; t < nRes; ++t) {
    C.L.start[(size_t)t] = t * dense;
    C.L.rep[(size_t)t] = t * dense;
    C.L.lddtRep[(size_t)t] = t * dense;
    const double u = ((double)t + 0.5) / (double)std::max(nRes, 1);
    const double rad = R * std::cbrt(u);
    const double phi = std::acos(1.0 - 2.0 * std::fmod(t * 0.61803398875, 1.0));
    const double th = 2.0 * 3.141592653589793 * std::fmod(t * 0.7548776662, 1.0);
    const double bx = rad * std::sin(phi) * std::cos(th);
    const double by = rad * std::sin(phi) * std::sin(th);
    const double bz = rad * std::cos(phi);
    for (int s = 0; s < dense; ++s) {
      const size_t sl = (size_t)t * (size_t)dense + (size_t)s;
      C.xt[sl * 3 + 0] = bx + 1.4 * std::cos(s * 1.1);
      C.xt[sl * 3 + 1] = by + 1.4 * std::sin(s * 1.1);
      C.xt[sl * 3 + 2] = bz + 0.5 * s;
      C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.85 * N(rng);
      C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.85 * N(rng);
      C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.85 * N(rng);
    }
  }
  for (size_t i = 0; i < A * (size_t)K; ++i) {
    const double v = U(rng);
    C.logitsD[i] = v;
    C.logitsF[i] = (float)v;
  }
  return C;
}

// Construct a case with >= 64 atoms (entering the spatial grid) containing isolated pairs right at:
// - prev(15.0f), 15.0f, next(15.0f) (including FE_UPWARD boundary where prev(15.0f)^2 == prev(225.0f))
// - 3D diagonal triples straddling 225.0f where FMA vs non-FMA differs by 1 ULP
// - exact delta thresholds prev/exact/next for {0.5f, 1.0f, 2.0f, 4.0f}
// - NaN, +Inf, -Inf, -0.0 in predicted coords (x) paired with finite truth coords (xt)
// - NaN and +Inf in truth coords (xt)
static PlddtCase makeBoundaryAndAdversarialCase(int extraAtoms) {
  const int nTok = 96 + extraAtoms;
  PlddtCase C;
  C.L.n = nTok;
  C.L.dense = 1;
  C.L.exists.assign((size_t)nTok, 1);
  C.L.start.resize((size_t)nTok);
  C.L.rep.resize((size_t)nTok);
  C.L.lddtRep.resize((size_t)nTok);
  C.L.protein.assign((size_t)nTok, 1);
  C.L.dna.assign((size_t)nTok, 0);
  C.L.rna.assign((size_t)nTok, 0);
  C.L.ligand.assign((size_t)nTok, 0);
  C.L.atomized.assign((size_t)nTok, 0);
  C.L.asym.assign((size_t)nTok, 1);
  C.xt.assign((size_t)nTok * 3, 0.0);
  C.x.assign((size_t)nTok * 3, 0.0);
  C.gm.assign((size_t)nTok, 1.0);
  C.logitsF.assign((size_t)nTok * 50, 0.0f);
  C.logitsD.assign((size_t)nTok * 50, 0.0);
  for (int t = 0; t < nTok; ++t) {
    C.L.start[(size_t)t] = t;
    C.L.rep[(size_t)t] = t;
    C.L.lddtRep[(size_t)t] = t;
    // Place each token far apart by default (100 A along Y) so pairs we place are isolated.
    C.xt[(size_t)t * 3 + 1] = 100.0 * (double)t;
    C.x[(size_t)t * 3 + 1] = 100.0 * (double)t;
    for (int k = 0; k < 50; ++k) {
      const float v = -1.2f + 0.05f * (float)((t * 7 + k) % 49);
      C.logitsF[(size_t)t * 50 + (size_t)k] = v;
      C.logitsD[(size_t)t * 50 + (size_t)k] = (double)v;
    }
  }

  int cur = 0;
  auto addPair = [&](float tx0, float ty0, float tz0, float tx1, float ty1, float tz1,
                     float px0, float py0, float pz0, float px1, float py1, float pz1) {
    const double oy = 200.0 * (double)cur;
    const size_t a = (size_t)cur;
    const size_t b = (size_t)(cur + 1);
    cur += 2;
    C.xt[a * 3 + 0] = (double)tx0; C.xt[a * 3 + 1] = oy + (double)ty0; C.xt[a * 3 + 2] = (double)tz0;
    C.xt[b * 3 + 0] = (double)tx1; C.xt[b * 3 + 1] = oy + (double)ty1; C.xt[b * 3 + 2] = (double)tz1;
    C.x[a * 3 + 0] = (double)px0;  C.x[a * 3 + 1] = oy + (double)py0;  C.x[a * 3 + 2] = (double)pz0;
    C.x[b * 3 + 0] = (double)px1;  C.x[b * 3 + 1] = oy + (double)py1;  C.x[b * 3 + 2] = (double)pz1;
  };

  // 1. Cutoff boundaries around 15.0f (both same-voxel and cross-voxel)
  const float n15 = std::nextafter(15.0f, 0.0f);
  const float p15 = std::nextafter(15.0f, 16.0f);
  addPair(0.0f, 0.0f, 0.0f, n15, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, n15, 0.0f, 0.0f);
  addPair(0.0f, 0.0f, 0.0f, 15.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 15.0f, 0.0f, 0.0f);
  addPair(0.0f, 0.0f, 0.0f, p15, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, p15, 0.0f, 0.0f);
  addPair(-0.03125f, 0.0f, 0.0f, n15 - 0.03125f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, n15, 0.0f, 0.0f);

  // 2. 3D diagonal FMA-sensitive triples right on sqrt(225.0f) = 15.0f
  const float s1 = 10.0f + 0x1p-11f;
  const float s2 = 10.0f - 0x1p-11f;
  const float s3 = 5.0f;
  addPair(0.0f, 0.0f, 0.0f, s1, s2, s3, 0.0f, 0.0f, 0.0f, s1, s2, s3);
  addPair(0.0f, 0.0f, 0.0f, std::nextafter(s1, 0.0f), s2, s3, 0.0f, 0.0f, 0.0f, s1, s2, s3);
  addPair(0.0f, 0.0f, 0.0f, s2, s1, s3, 0.0f, 0.0f, 0.0f, s2, s1, s3);
  addPair(0.0f, 0.0f, 0.0f, 11.0f, 8.0f, std::sqrt(40.0f), 0.0f, 0.0f, 0.0f, 11.0f, 8.0f, std::sqrt(40.0f));

  // 3. Exact delta threshold boundaries at 0.5f, 1.0f, 2.0f, 4.0f (prev, exact, next)
  for (float thr : {0.5f, 1.0f, 2.0f, 4.0f}) {
    for (float d : {std::nextafter(thr, 0.0f), thr, std::nextafter(thr, 8.0f)}) {
      const float dg = 6.0f;
      const float dp = dg + d;
      addPair(0.0f, 0.0f, 0.0f, dg, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, dp, 0.0f, 0.0f);
    }
  }

  // 4. NaN / +Inf / -Inf / -0.0 in predicted coords paired with finite truth within 15 A
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  addPair(0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, qnan, 0.0f, 0.0f);
  addPair(0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, pinf, 0.0f, 0.0f);
  addPair(0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -pinf, 0.0f, 0.0f);
  addPair(0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, -0.0f, 0.0f, 0.0f, 5.0f, -0.0f, 0.0f);

  // 5. Dense single-voxel cluster of remaining atoms (hits full 16/8-wide loops + arbitrary tail lengths 1..15)
  const int clStart = cur;
  for (int i = clStart; i < nTok; ++i) {
    const int k = i - clStart;
    C.xt[(size_t)i * 3 + 0] = 500.0 + 0.6 * (double)(k % 17);
    C.xt[(size_t)i * 3 + 1] = 500.0 + 0.55 * (double)((k / 17) % 13);
    C.xt[(size_t)i * 3 + 2] = 500.0 + 0.7 * (double)((k * 3) % 11);
    C.x[(size_t)i * 3 + 0] = C.xt[(size_t)i * 3 + 0] + 0.4 * std::sin((double)k * 1.7);
    C.x[(size_t)i * 3 + 1] = C.xt[(size_t)i * 3 + 1] + 0.9 * std::cos((double)k * 2.3);
    C.x[(size_t)i * 3 + 2] = C.xt[(size_t)i * 3 + 2] + 1.8 * std::sin((double)k * 0.9);
  }
  // Inject a couple of non-finite truth coords in the dense cluster as well
  if (clStart + 2 < nTok) {
    C.xt[(size_t)(clStart + 1) * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
    C.xt[(size_t)(clStart + 2) * 3 + 2] = std::numeric_limits<double>::infinity();
  }
  return C;
}

static uint64_t runAllParityCases(bool includeLarge) {
  uint64_t h = 14695981039346656037ULL;
  const int prevRound = std::fegetround();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};

  // Prebuild reusable cases once so all rounding modes and SIMD overrides run on identical data.
  PlddtCase cEmpty;
  cEmpty.L.n = 0; cEmpty.L.dense = 1;

  PlddtCase cSingleTok = makeGlobularCase(101, 1, 12, 50);
  PlddtCase cSmall63 = makeGlobularCase(102, 9, 7, 50);    // M=63 (< 64 -> !gridSafe)
  PlddtCase cGrid64 = makeGlobularCase(103, 16, 4, 50);    // M=64 (gridSafe)
  PlddtCase cMed512 = makeGlobularCase(104, 64, 8, 50);    // M=512
  std::vector<PlddtCase> cTails;
  for (int tail = 0; tail < 16; ++tail) {
    cTails.push_back(makeBoundaryAndAdversarialCase(tail));
  }
  PlddtCase cHuge2048 = includeLarge ? makeGlobularCase(2048, 256, 8, 50) : PlddtCase{};
  PlddtCase cHuge4096 = includeLarge ? makeGlobularCase(4096, 512, 8, 50) : PlddtCase{};

  auto evalOne = [&](const PlddtCase& C, int K, bool useDoubleLogits, bool withGrad) {
    std::vector<double> g;
    double* gPtr = nullptr;
    if (withGrad) {
      g.assign((size_t)C.L.atoms() * (size_t)K, 0.125);
      gPtr = g.data();
    }
    double loss = 0.0;
    if (useDoubleLogits) {
      loss = rf3::plddtLoss(C.L, C.x, C.xt, C.gm, C.logitsD.data(), K, 1.25, gPtr);
    } else {
      loss = rf3::plddtLoss(C.L, C.x, C.xt, C.gm, C.logitsF.data(), K, 1.25, gPtr);
    }
    mixDouble(h, loss);
    if (withGrad) mixVec(h, g);
  };

  for (int rm : modes) {
    if (std::fesetround(rm) != 0) continue;
    evalOne(cEmpty, 50, false, false);
    evalOne(cSingleTok, 50, false, true);
    evalOne(cSmall63, 50, false, true);
    evalOne(cGrid64, 50, false, true);
    evalOne(cGrid64, 50, true, false);
    evalOne(cMed512, 50, false, true);
    evalOne(cMed512, 32, false, true);  // non-50 K path
    for (const auto& ct : cTails) {
      evalOne(ct, 50, false, true);
    }
    if (includeLarge) {
      evalOne(cHuge2048, 50, false, true);
      evalOne(cHuge4096, 50, false, false);
    }
  }
  std::fesetround(prevRound);
  return h;
}

static void runBench(int M, int iters) {
  const int dense = 8;
  const int nRes = M / dense;
  PlddtCase C = makeGlobularCase(7777 + (uint64_t)M, nRes, dense, 50);
  std::vector<double> g(C.logitsF.size(), 0.0);
  volatile double sink = rf3::plddtLoss(C.L, C.x, C.xt, C.gm, C.logitsF.data(), 50, 1.0, g.data());
  std::vector<double> times;
  times.reserve((size_t)iters);
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    sink = sink + rf3::plddtLoss(C.L, C.x, C.xt, C.gm, C.logitsF.data(), 50, 1.0, g.data());
    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(times.begin(), times.end());
  std::printf("BENCH M=%d median=%.4f ms min=%.4f ms (iters=%d sink=%.6f)\n",
              M, times[times.size() / 2], times[0], iters, (double)sink);
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  bool benchOnly = false;
  int benchAtoms = 0;
  int benchIters = 9;
  int forceSimd = -1;
  std::string expectedDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--bench-only") == 0) { doBench = true; benchOnly = true; }
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
    else if (std::strcmp(argv[i], "--atoms") == 0 && i + 1 < argc) benchAtoms = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) benchIters = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--force-simd") == 0 && i + 1 < argc) forceSimd = std::atoi(argv[++i]);
  }

#ifdef RF3_PLDDT_GRID_SIMD_DISPATCH
  if (forceSimd >= 0) rf3::detail::plddtGridSimdOverride() = forceSimd;
#else
  (void)forceSimd;
#endif

  if (!benchOnly) {
    size_t diffs = 0;
    const uint64_t digestAuto = runAllParityCases(/*includeLarge=*/true);

#ifdef RF3_PLDDT_GRID_SIMD_DISPATCH
    if (forceSimd < 0) {
      // Cross-check forced AVX2 and forced scalar against auto dispatch across all 4 rounding modes!
      rf3::detail::plddtGridSimdOverride() = 1;
      const uint64_t digestAvx2 = runAllParityCases(/*includeLarge=*/true);
      if (digestAvx2 != digestAuto) {
        std::fprintf(stderr, "DIFF auto vs forced-AVX2: %016llx != %016llx\n",
                     (unsigned long long)digestAuto, (unsigned long long)digestAvx2);
        ++diffs;
      }
      rf3::detail::plddtGridSimdOverride() = 0;
      const uint64_t digestScalar = runAllParityCases(/*includeLarge=*/true);
      if (digestScalar != digestAuto) {
        std::fprintf(stderr, "DIFF auto vs forced-scalar: %016llx != %016llx\n",
                     (unsigned long long)digestAuto, (unsigned long long)digestScalar);
        ++diffs;
      }
      rf3::detail::plddtGridSimdOverride() = -1;
    }
#endif

    char hexBuf[32];
    std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)digestAuto);
    std::printf("DIFFS=%zu DIGEST=%s\n", diffs, hexBuf);
    if (diffs != 0) return 1;
    if (!expectedDigest.empty() && expectedDigest != hexBuf) {
      std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
      return 1;
    }
  }

  if (doBench) {
    if (benchAtoms > 0) {
      runBench(benchAtoms, benchIters);
    } else {
      runBench(2000, benchIters);
      runBench(4000, benchIters);
    }
  }
  return 0;
}
