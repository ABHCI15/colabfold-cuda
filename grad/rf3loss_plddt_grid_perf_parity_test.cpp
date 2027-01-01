// Standalone & two-TU host-split 0-ULP parity, 4-rounding-mode, boundary/NaN/Inf/tail-length,
// full-buffer (returned loss + gradient buffer, float & double/GRAD_F64), and warm-ABBA benchmark
// suite for grad/rf3loss.h rf3::plddtLoss float32 spatial-grid SIMD dispatch (AVX-512F / AVX2 / scalar).
//
// Usage:
//   ./test [--ref-digest <16-hex>] [--ref-f64-digest <16-hex>] [--force-simd <-1|0|1|2>]
//          [--bench] [--bench-only] [--iters <N>] [--atoms <M>]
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

static const char* buildModeName() noexcept {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  return "host-split";
#else
  return "header-only";
#endif
}

static const char* precModeName() noexcept {
#ifdef GRAD_F64
  return "f64";
#else
  return "f32";
#endif
}

static int activeGridMode() noexcept {
#ifdef RF3_PLDDT_GRID_DISPATCH_QUERY
  return rf3::detail::plddtGridActiveMode();
#else
  return 0;
#endif
}

static int hwGridMode() noexcept {
#ifdef RF3_PLDDT_GRID_DISPATCH_QUERY
  return rf3::detail::plddtGridHwMode();
#else
  return 0;
#endif
}

static const char* activeGridTierName() noexcept {
#ifdef RF3_PLDDT_GRID_DISPATCH_QUERY
  return rf3::detail::plddtGridDispatchName();
#else
  return "baseline";
#endif
}

static const char* reqGridTierName(int req) noexcept {
  if (req < 0) return "auto";
  if (req == 0) return "scalar";
  if (req == 1) return "AVX2";
  if (req == 2) return "AVX-512F";
  return "unknown";
}

static bool parseStrictInt(const char* s, int& out) noexcept {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || v < -1000000L || v > 1000000L) return false;
  out = (int)v;
  return true;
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
  if (clStart + 2 < nTok) {
    C.xt[(size_t)(clStart + 1) * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
    C.xt[(size_t)(clStart + 2) * 3 + 2] = std::numeric_limits<double>::infinity();
  }
  return C;
}

struct ParitySnapshot {
  uint64_t digest = 0;       // Exact original digest over float + mixed cases (matches Batch 68 reference).
  uint64_t f64Digest = 0;    // Full-buffer GRAD_F64 (double logits + full gradient buffer) digest across 4 rounding modes.
  std::vector<uint64_t> lossBits;
  std::vector<uint64_t> gradBits;
};

struct ParityCases {
  PlddtCase cEmpty;
  PlddtCase cSingleTok;
  PlddtCase cSmall63;
  PlddtCase cGrid64;
  PlddtCase cMed512;
  std::vector<PlddtCase> cTails;
  PlddtCase cHuge2048;
  PlddtCase cHuge4096;

  explicit ParityCases(bool includeLarge) {
    cEmpty.L.n = 0;
    cEmpty.L.dense = 1;
    cSingleTok = makeGlobularCase(101, 1, 12, 50);
    cSmall63 = makeGlobularCase(102, 9, 7, 50);    // M=63 (< 64 -> !gridSafe)
    cGrid64 = makeGlobularCase(103, 16, 4, 50);    // M=64 (gridSafe)
    cMed512 = makeGlobularCase(104, 64, 8, 50);    // M=512
    for (int tail = 0; tail < 16; ++tail) {
      cTails.push_back(makeBoundaryAndAdversarialCase(tail));
    }
    if (includeLarge) {
      cHuge2048 = makeGlobularCase(2048, 256, 8, 50);
      cHuge4096 = makeGlobularCase(4096, 512, 8, 50);
    }
  }
};

static ParitySnapshot runAllParityCases(const ParityCases& P, bool includeLarge) {
  ParitySnapshot S;
  uint64_t h = 14695981039346656037ULL;
  uint64_t h64 = 14695981039346656037ULL;
  const int prevRound = std::fegetround();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};

  auto evalOne = [&](const PlddtCase& C, int K, bool useDoubleLogits, bool withGrad, uint64_t& hDst) {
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
    mixDouble(hDst, loss);
    S.lossBits.push_back(canonDoubleBits(loss));
    if (withGrad) {
      mixVec(hDst, g);
      const size_t base = S.gradBits.size();
      S.gradBits.resize(base + g.size());
      for (size_t i = 0; i < g.size(); ++i) S.gradBits[base + i] = canonDoubleBits(g[i]);
    }
  };

  for (int rm : modes) {
    if (std::fesetround(rm) != 0) continue;
    // Original core parity set (preserves exact Batch 68 DIGEST continuity).
    evalOne(P.cEmpty, 50, false, false, h);
    evalOne(P.cSingleTok, 50, false, true, h);
    evalOne(P.cSmall63, 50, false, true, h);
    evalOne(P.cGrid64, 50, false, true, h);
    evalOne(P.cGrid64, 50, true, false, h);
    evalOne(P.cMed512, 50, false, true, h);
    evalOne(P.cMed512, 32, false, true, h);  // non-50 K path
    for (const auto& ct : P.cTails) {
      evalOne(ct, 50, false, true, h);
    }
    if (includeLarge) {
      evalOne(P.cHuge2048, 50, false, true, h);
      evalOne(P.cHuge4096, 50, false, false, h);
    }

    // Explicit full-buffer GRAD_F64 (double logits + full gradient output buffer) parity set.
    evalOne(P.cSmall63, 50, true, true, h64);
    evalOne(P.cGrid64, 50, true, true, h64);
    evalOne(P.cMed512, 50, true, true, h64);
    evalOne(P.cTails[0], 50, true, true, h64);
    evalOne(P.cTails[15], 50, true, true, h64);
    if (includeLarge) {
      evalOne(P.cHuge2048, 50, true, true, h64);
    }
  }
  std::fesetround(prevRound);
  S.digest = h;
  S.f64Digest = h64;
  return S;
}

#ifdef RF3_PLDDT_GRID_SIMD_DISPATCH
static void compareSnapshots(const char* label, const ParitySnapshot& ref, const ParitySnapshot& got,
                             size_t& lossDiffs, size_t& gradDiffs) {
  if (ref.lossBits.size() != got.lossBits.size() || ref.gradBits.size() != got.gradBits.size()) {
    std::fprintf(stderr, "SIZE MISMATCH (%s): losses %zu vs %zu, grads %zu vs %zu\n",
                 label, ref.lossBits.size(), got.lossBits.size(), ref.gradBits.size(), got.gradBits.size());
    ++lossDiffs;
    ++gradDiffs;
    return;
  }
  size_t ld = 0, gd = 0;
  for (size_t i = 0; i < ref.lossBits.size(); ++i) {
    if (ref.lossBits[i] != got.lossBits[i]) {
      if (ld < 4) {
        std::fprintf(stderr, "LOSS DIFF (%s) idx=%zu: %016llx != %016llx\n",
                     label, i, (unsigned long long)ref.lossBits[i], (unsigned long long)got.lossBits[i]);
      }
      ++ld;
    }
  }
  for (size_t i = 0; i < ref.gradBits.size(); ++i) {
    if (ref.gradBits[i] != got.gradBits[i]) {
      if (gd < 4) {
        std::fprintf(stderr, "GRAD DIFF (%s) idx=%zu: %016llx != %016llx\n",
                     label, i, (unsigned long long)ref.gradBits[i], (unsigned long long)got.gradBits[i]);
      }
      ++gd;
    }
  }
  lossDiffs += ld;
  gradDiffs += gd;
}
#endif

static void runBench(int M, int iters) {
  const int dense = 8;
  const int nRes = M / dense;
  PlddtCase C = makeGlobularCase(7777 + (uint64_t)M, nRes, dense, 50);
  std::vector<double> g(C.logitsF.size(), 0.0);
  auto callOnce = [&]() -> double {
#ifdef GRAD_F64
    return rf3::plddtLoss(C.L, C.x, C.xt, C.gm, C.logitsD.data(), 50, 1.0, g.data());
#else
    return rf3::plddtLoss(C.L, C.x, C.xt, C.gm, C.logitsF.data(), 50, 1.0, g.data());
#endif
  };
  volatile double sink = callOnce();
  std::vector<double> times;
  times.reserve((size_t)iters);
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    sink = sink + callOnce();
    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(times.begin(), times.end());
  std::printf("BENCH M=%d tier=%s mode=%d hw=%d build=%s prec=%s median=%.4f ms min=%.4f ms (iters=%d sink=%.6f)\n",
              M, activeGridTierName(), activeGridMode(), hwGridMode(), buildModeName(), precModeName(),
              times[times.size() / 2], times[0], iters, (double)sink);
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  bool benchOnly = false;
  int benchAtoms = 0;
  int benchIters = 9;
  int forceSimd = -1;
  std::string expectedDigest;
  std::string expectedF64Digest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--bench-only") == 0) { doBench = true; benchOnly = true; }
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
    else if (std::strcmp(argv[i], "--ref-f64-digest") == 0 && i + 1 < argc) expectedF64Digest = argv[++i];
    else if (std::strcmp(argv[i], "--atoms") == 0 && i + 1 < argc) benchAtoms = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) benchIters = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--force-simd") == 0) {
      if (i + 1 >= argc || !parseStrictInt(argv[i + 1], forceSimd) || forceSimd < -1) {
        std::fprintf(stderr, "INVALID: --force-simd requires an integer in {-1, 0, 1, 2}\n");
        return 2;
      }
      ++i;
    }
  }

#ifdef RF3_PLDDT_GRID_SIMD_DISPATCH
  if (forceSimd >= 0) {
    rf3::detail::plddtGridSimdOverride() = forceSimd;
#ifdef RF3_PLDDT_GRID_DISPATCH_QUERY
    const int active = activeGridMode();
    const int hw = hwGridMode();
    if (active != forceSimd) {
      std::fprintf(stderr, "UNSUPPORTED: requested --force-simd %d (%s) unavailable on this build/CPU (active=%d tier=%s hw=%d build=%s)\n",
                   forceSimd, reqGridTierName(forceSimd), active, activeGridTierName(), hw, buildModeName());
      return 2;
    }
#endif
  }
#else
  if (forceSimd > 0) {
    std::fprintf(stderr, "UNSUPPORTED: requested --force-simd %d (%s) on baseline header without SIMD dispatch\n",
                 forceSimd, reqGridTierName(forceSimd));
    return 2;
  }
#endif

  if (!benchOnly) {
    size_t lossDiffs = 0;
    size_t gradDiffs = 0;
    const ParityCases cases(/*includeLarge=*/true);
    const int autoMode = activeGridMode();
    const int hwMode = hwGridMode();
    const char* autoTier = activeGridTierName();
    const ParitySnapshot snapAuto = runAllParityCases(cases, /*includeLarge=*/true);

#ifdef RF3_PLDDT_GRID_SIMD_DISPATCH
    if (forceSimd < 0) {
      // Unconditionally report every dispatch tier (AVX-512F, AVX2, scalar): cross-check all
      // executable tiers element-by-element against auto and explicitly mark unavailable tiers.
      for (int reqMode : {2, 1, 0}) {
        rf3::detail::plddtGridSimdOverride() = reqMode;
        const int gotMode = activeGridMode();
        const char* gotTier = activeGridTierName();
        if (gotMode != reqMode) {
          std::printf("TIER_CHECK req=%s req_mode=%d status=UNAVAILABLE active_tier=%s active_mode=%d hw=%d build=%s\n",
                      reqGridTierName(reqMode), reqMode, gotTier, gotMode, hwMode, buildModeName());
          continue;
        }
        if (reqMode == autoMode) {
          std::printf("TIER_CHECK req=%s req_mode=%d status=VERIFIED tier=%s mode=%d hw=%d vs=%s LOSS_DIFFS=0 GRAD_DIFFS=0 DIGEST=%016llx F64_DIGEST=%016llx\n",
                      reqGridTierName(reqMode), reqMode, gotTier, gotMode, hwMode, autoTier,
                      (unsigned long long)snapAuto.digest, (unsigned long long)snapAuto.f64Digest);
          continue;
        }
        const ParitySnapshot snapTier = runAllParityCases(cases, /*includeLarge=*/true);
        size_t ld = 0, gd = 0;
        const char* label = (reqMode == 1) ? "auto vs forced-AVX2" :
                            (reqMode == 2) ? "auto vs forced-AVX-512F" : "auto vs forced-scalar";
        compareSnapshots(label, snapAuto, snapTier, ld, gd);
        std::printf("TIER_CHECK req=%s req_mode=%d status=VERIFIED tier=%s mode=%d hw=%d vs=%s LOSS_DIFFS=%zu GRAD_DIFFS=%zu DIGEST=%016llx F64_DIGEST=%016llx\n",
                    reqGridTierName(reqMode), reqMode, gotTier, gotMode, hwMode, autoTier, ld, gd,
                    (unsigned long long)snapTier.digest, (unsigned long long)snapTier.f64Digest);
        lossDiffs += ld;
        gradDiffs += gd;
      }
      rf3::detail::plddtGridSimdOverride() = -1;
    }
#endif

    const size_t totalDiffs = lossDiffs + gradDiffs;
    char hexBuf[32];
    char hexF64Buf[32];
    std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)snapAuto.digest);
    std::snprintf(hexF64Buf, sizeof(hexF64Buf), "%016llx", (unsigned long long)snapAuto.f64Digest);
    std::printf("DIFFS=%zu LOSS_DIFFS=%zu GRAD_DIFFS=%zu LOSS_COUNT=%zu GRAD_ELEMS=%zu REQ=%s TIER=%s MODE=%d HW=%d BUILD=%s PREC=%s DIGEST=%s F64_DIGEST=%s\n",
                totalDiffs, lossDiffs, gradDiffs, snapAuto.lossBits.size(), snapAuto.gradBits.size(),
                reqGridTierName(forceSimd), autoTier, autoMode, hwMode, buildModeName(), precModeName(), hexBuf, hexF64Buf);
    if (totalDiffs != 0) return 1;
    if (!expectedDigest.empty() && expectedDigest != hexBuf) {
      std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
      return 1;
    }
    if (!expectedF64Digest.empty() && expectedF64Digest != hexF64Buf) {
      std::fprintf(stderr, "REF F64 DIGEST MISMATCH: got=%s expected=%s\n", hexF64Buf, expectedF64Digest.c_str());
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
