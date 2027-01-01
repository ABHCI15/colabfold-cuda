// Standalone 0-ULP bit-exact parity + warm benchmark driver for ClashSpatialGrid SoA,
// violationLoss, and lddtCa runtime AVX-512F/AVX2 SIMD kernels in grad/af2loss.h.
// Compiles cleanly against both unpatched and patched grad/af2loss.h.
#include <algorithm>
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
#include "af2loss.h"

namespace {

using namespace grad::af2loss;

struct Fnv64 {
  uint64_t h = 14695981039346656037ULL;
  void updateBytes(const void* ptr, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
      h ^= (uint64_t)p[i];
      h *= 1099511628211ULL;
    }
  }
  void updateDouble(double v) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    if (std::isnan(v)) bits = 0x7ff8000000000000ULL;
    updateBytes(&bits, sizeof(bits));
  }
  void updateVec(const std::vector<double>& v) noexcept {
    const uint64_t n = (uint64_t)v.size();
    updateBytes(&n, sizeof(n));
    for (double x : v) updateDouble(x);
  }
};

struct ProteinCase {
  std::string name;
  Truth T;
  std::vector<double> x14;
  double scale = 1.0;
  bool withGrad = true;
  bool dirtyNegZeroDx = false;
};

static void buildGlobularProtein(int L, uint64_t seed, double noiseStd, double spacingScale,
                                 Truth& T, std::vector<double>& x14) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::vector<int> aa((size_t)L);
  std::vector<double> ri((size_t)L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 0.0);
  const double R = spacingScale * 2.55 * std::cbrt((double)std::max(1, L));
  for (int i = 0; i < L; ++i) {
    aa[(size_t)i] = (int)(rng() % 20);
    ri[(size_t)i] = (double)i;
    const double t = (double)i;
    const double z = R * (2.0 * (double)i / (double)std::max(1, L) - 1.0) * 0.88;
    const double rShell = std::sqrt(std::max(1.5, R * R - z * z));
    const double r = rShell * (0.28 + 0.72 * std::fabs(std::sin(t * 0.19 + 0.3)));
    const double phi = t * 0.71;
    const double cx = r * std::cos(phi);
    const double cy = r * std::sin(phi);
    const double cz = z;
    for (int k = 0; k < 37; ++k) {
      if (AF2T_ATOM37_MASK[aa[(size_t)i] * 37 + k] > 0) {
        mask37[(size_t)i * 37 + k] = 1.0;
        const double ang = k * 0.87 + 0.13 * (i & 7);
        const double rad = (k < 4) ? 1.35 : (1.55 + 0.28 * (k % 7));
        pos37[(size_t)i * 111 + k * 3 + 0] = cx + rad * std::cos(ang);
        pos37[(size_t)i * 111 + k * 3 + 1] = cy + rad * std::sin(ang);
        pos37[(size_t)i * 111 + k * 3 + 2] = cz + 0.75 * std::sin(ang * 1.6);
      }
    }
  }
  T = makeTruth(L, aa, ri, pos37, mask37, 2.0);
  x14.assign((size_t)L * 42, 0.0);
  for (int i = 0; i < L; ++i) {
    for (int k = 0; k < 14; ++k) {
      for (int c = 0; c < 3; ++c) {
        const size_t o = (size_t)i * 42 + (size_t)k * 3 + (size_t)c;
        x14[o] = T.atomExists14[(size_t)i * 14 + k] * (T.pos14[o] + noiseStd * N(rng));
      }
    }
  }
}

static std::vector<ProteinCase> makeParityCases() {
  std::vector<ProteinCase> cases;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. Empty, single, fallback boundaries, and SIMD tail sizes (AVX2 4-wide & AVX-512 8-wide tails).
  for (int L : {0, 1, 2, 16, 17, 47, 48, 49, 51, 55, 57, 63, 64, 65, 71, 129, 257}) {
    ProteinCase c;
    c.name = "size_" + std::to_string(L);
    buildGlobularProtein(L, 1000ULL + (uint64_t)L * 37ULL, 0.55, 0.92, c.T, c.x14);
    c.scale = 1.25;
    c.withGrad = true;
    c.dirtyNegZeroDx = (L % 2 == 1);
    cases.push_back(std::move(c));
  }

  // 2. No-grad violationLoss path.
  {
    ProteinCase c;
    c.name = "nograd_192";
    buildGlobularProtein(192, 202701ULL, 0.65, 0.85, c.T, c.x14);
    c.scale = 0.0;
    c.withGrad = false;
    cases.push_back(std::move(c));
  }

  // 3. Exact boundary distances (+/- 1 ULP around 15.0 A, lDDT 0.5/1/2/4 A, clash rCut, C-N & Cys SG-SG).
  {
    const int L = 80;
    std::vector<int> aa(L, 4);  // CYS (has SG at AF2T_CYS_SG14!)
    for (int i = 0; i < L; ++i) {
      if (i % 3 == 1) aa[i] = 14;  // PRO
      if (i % 3 == 2) aa[i] = 7;   // GLY
    }
    std::vector<double> ri(L), pos37((size_t)L * 111, 0.0), mask37((size_t)L * 37, 1.0);
    const double d15 = std::sqrt(225.0 - 1e-10);
    for (int i = 0; i < L; ++i) {
      ri[i] = (double)i;
      double x = 0.0;
      if (i == 1) x = std::nextafter(d15, 0.0);
      else if (i == 2) x = d15;
      else if (i == 3) x = std::nextafter(d15, 100.0);
      else if (i == 4) x = 1.90;  // tight clash near VDW cutoff
      else if (i == 5) x = std::nextafter(2.0 * AF2T_VDW37[1] - 1.5, 0.0);
      else if (i == 6) x = 2.0 * AF2T_VDW37[1] - 1.5;
      else if (i == 7) x = std::nextafter(2.0 * AF2T_VDW37[1] - 1.5, 100.0);
      else x = 2.4 * (double)(i % 16) + 0.1 * (double)(i / 16);
      const double y = 1.7 * (double)((i / 16) % 5);
      const double z = 0.9 * (double)(i % 7);
      for (int k = 0; k < 37; ++k) {
        pos37[(size_t)i * 111 + k * 3 + 0] = x + 0.22 * (k % 5);
        pos37[(size_t)i * 111 + k * 3 + 1] = y + 0.19 * (k % 4);
        pos37[(size_t)i * 111 + k * 3 + 2] = z + 0.17 * (k % 3);
      }
      pos37[(size_t)i * 111 + 3 + 0] = x;
      pos37[(size_t)i * 111 + 3 + 1] = (i < 8) ? 0.0 : y;
      pos37[(size_t)i * 111 + 3 + 2] = (i < 8) ? 0.0 : z;
    }
    ProteinCase c;
    c.name = "exact_boundaries_80";
    c.T = makeTruth(L, aa, ri, pos37, mask37, 2.0);
    c.x14 = c.T.pos14;
    // Perturb CA distances to hit exact 0.5, 1.0, 2.0, 4.0 +/- 1 ULP thresholds in lddtCa.
    const double ths[4] = {0.5, 1.0, 2.0, 4.0};
    for (int t = 0; t < 4; ++t) {
      const int idx = 10 + t * 3;
      c.x14[(size_t)idx * 42 + 3] += std::nextafter(ths[t], 0.0);
      c.x14[(size_t)(idx + 1) * 42 + 3] += ths[t];
      c.x14[(size_t)(idx + 2) * 42 + 3] += std::nextafter(ths[t], 100.0);
    }
    c.dirtyNegZeroDx = true;
    cases.push_back(std::move(c));
  }

  // 4. Sparse 50,000 A HashCSR boxes (triggers HashCSR in both violationLoss and lddtCa).
  {
    ProteinCase c;
    c.name = "sparse_hashcsr_96";
    buildGlobularProtein(96, 30303ULL, 0.5, 0.85, c.T, c.x14);
    for (int i = 0; i < 96; ++i) {
      const double shift = (double)(i / 24) * 20000.0;
      for (int k = 0; k < 37; ++k) c.T.pos37[(size_t)i * 111 + k * 3 + 0] += shift;
      for (int k = 0; k < 14; ++k) {
        c.T.pos14[(size_t)i * 42 + k * 3 + 0] += shift;
        c.x14[(size_t)i * 42 + k * 3 + 0] += shift;
      }
    }
    cases.push_back(std::move(c));
  }

  // 5. Fractional mask37 (non-binary lddtCa path) + partial zeros.
  {
    ProteinCase c;
    c.name = "fractional_mask_72";
    buildGlobularProtein(72, 40404ULL, 0.5, 0.9, c.T, c.x14);
    for (int i = 0; i < 72; ++i) {
      if (i % 5 == 0) c.T.mask37[(size_t)i * 37 + 1] = 0.37;
      if (i % 7 == 0) c.T.mask37[(size_t)i * 37 + 1] = 0.0;
      if (i % 11 == 0) c.T.mask37[(size_t)i * 37 + 1] = -0.0;
    }
    cases.push_back(std::move(c));
  }

  // 6. All-masked CA & zero-clash wide spacing.
  {
    ProteinCase c;
    c.name = "all_masked_zero_clash_64";
    buildGlobularProtein(64, 50505ULL, 0.1, 8.0, c.T, c.x14);
    for (int i = 0; i < 64; ++i) c.T.mask37[(size_t)i * 37 + 1] = 0.0;
    c.dirtyNegZeroDx = true;
    cases.push_back(std::move(c));
  }

  // 7. Heavy dense clash (exercises flat chunkDx scatter fallback path when maxWorkerHits*4 >= L*14).
  {
    ProteinCase c;
    c.name = "heavy_clash_72";
    buildGlobularProtein(72, 60606ULL, 0.3, 0.22, c.T, c.x14);
    cases.push_back(std::move(c));
  }

  // 8. NaN / Inf / extreme coordinates (active and masked-out).
  {
    ProteinCase c;
    c.name = "nan_inf_active_64";
    buildGlobularProtein(64, 70707ULL, 0.4, 0.9, c.T, c.x14);
    c.x14[10 * 42 + 3] = qnan;
    c.x14[20 * 42 + 4] = inf;
    c.T.pos37[30 * 111 + 5] = -inf;
    cases.push_back(std::move(c));
  }
  {
    ProteinCase c;
    c.name = "nan_masked_and_huge_pca_64";
    buildGlobularProtein(64, 80808ULL, 0.4, 0.9, c.T, c.x14);
    // NaN on a masked-out atom14 slot (must NOT corrupt grid path!)
    for (int i = 0; i < 64; ++i) {
      for (int a = 0; a < 14; ++a) {
        if (c.T.atomExists14[(size_t)i * 14 + a] == 0.0) {
          c.x14[(size_t)i * 42 + a * 3] = qnan;
          break;
        }
      }
    }
    // Huge finite pCa (overflows sp to +Inf in lddtCa while staying in gridOk path!)
    c.x14[5 * 42 + 3] = 1e200;
    cases.push_back(std::move(c));
  }
  {
    ProteinCase c;
    c.name = "extreme_coord_1e12_64";
    buildGlobularProtein(64, 90909ULL, 0.4, 0.9, c.T, c.x14);
    c.x14[12 * 42 + 3] = 1e12;
    c.T.pos37[12 * 111 + 3] = 1e12;
    cases.push_back(std::move(c));
  }

  return cases;
}

static uint64_t evalSuiteDigest(const std::vector<ProteinCase>& cases, int roundMode) {
  if (std::fesetround(roundMode) != 0) {
    std::fprintf(stderr, "fesetround(%d) failed\n", roundMode);
    std::exit(2);
  }
  Fnv64 h;
  for (const auto& c : cases) {
    Terms terms;
    std::vector<double> dx;
    if (c.withGrad) {
      dx.assign((size_t)c.T.L * 42, c.dirtyNegZeroDx ? -0.0 : 0.0);
    }
    const double v = violationLoss(c.T, c.x14.data(), c.scale, c.withGrad ? dx.data() : nullptr, terms);
    const auto ld = lddtCa(c.T, c.x14.data());
    h.updateDouble(v);
    h.updateDouble(terms.violation);
    h.updateDouble(terms.bondCN);
    h.updateDouble(terms.angleCACN);
    h.updateDouble(terms.angleCNCA);
    h.updateDouble(terms.clash);
    h.updateDouble(terms.within);
    h.updateVec(dx);
    h.updateVec(ld);
  }
  std::fesetround(FE_TONEAREST);
  return h.h;
}

static int parseOverrideArg(const char* s) {
  if (std::strcmp(s, "auto") == 0) return -1;
  if (std::strcmp(s, "scalar") == 0) return 0;
  if (std::strcmp(s, "avx2") == 0) return 1;
  if (std::strcmp(s, "avx512") == 0) return 2;
  std::fprintf(stderr, "Unknown --override=%s\n", s);
  std::exit(2);
}

static const char* currentDispatchTier() noexcept {
#if defined(AF2LOSS_CLASH_SIMD_DISPATCH_API)
  return detail::clashGridDispatchTier();
#else
  return "scalar";
#endif
}

static void setSimdOverride(int ov) noexcept {
#if defined(AF2LOSS_CLASH_SIMD_DISPATCH_API)
  detail::clashGridSimdOverride() = ov;
#else
  (void)ov;
#endif
}

static void runBench(int ov) {
  setSimdOverride(ov);
  const char* tier = currentDispatchTier();
  for (int L : {512, 1024, 2048}) {
    Truth T;
    std::vector<double> x14;
    buildGlobularProtein(L, 555000ULL + (uint64_t)L, 0.45, 0.95, T, x14);
    std::vector<double> dx((size_t)L * 42, 0.0);
    Terms terms;
    // Warmup
    violationLoss(T, x14.data(), 1.0, dx.data(), terms);
    auto ld = lddtCa(T, x14.data());

    const int reps = (L <= 512) ? 30 : (L <= 1024 ? 15 : 8);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      std::fill(dx.begin(), dx.end(), 0.0);
      violationLoss(T, x14.data(), 1.0, dx.data(), terms);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double vGradMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      violationLoss(T, x14.data(), 0.0, nullptr, terms);
    }
    auto t3 = std::chrono::steady_clock::now();
    const double vNoGradMs = std::chrono::duration<double, std::milli>(t3 - t2).count() / reps;

    auto t4 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      ld = lddtCa(T, x14.data());
    }
    auto t5 = std::chrono::steady_clock::now();
    const double lddtMs = std::chrono::duration<double, std::milli>(t5 - t4).count() / reps;

    Fnv64 h;
    std::fill(dx.begin(), dx.end(), 0.0);
    violationLoss(T, x14.data(), 1.0, dx.data(), terms);
    ld = lddtCa(T, x14.data());
    h.updateDouble(terms.violation);
    h.updateDouble(terms.clash);
    h.updateDouble(terms.within);
    h.updateVec(dx);
    h.updateVec(ld);

    std::printf("BENCH tier=%s L=%d viol_grad_ms=%.4f viol_nograd_ms=%.4f lddt_ms=%.4f total_ms=%.4f digest=%016llx\n",
                tier, L, vGradMs, vNoGradMs, lddtMs, vGradMs + lddtMs, (unsigned long long)h.h);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  int ov = -1;
  bool hasExplicitOv = false;
  (void)hasExplicitOv;
  std::string refDigestHex;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
    } else if (std::strcmp(argv[i], "--override") == 0 && i + 1 < argc) {
      ov = parseOverrideArg(argv[++i]);
      hasExplicitOv = true;
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigestHex = argv[++i];
    } else {
      std::fprintf(stderr, "Usage: %s [--bench] [--override auto|avx512|avx2|scalar] [--ref-digest <hex>]\n", argv[0]);
      return 2;
    }
  }

  if (doBench) {
    runBench(ov);
    return 0;
  }

  const auto cases = makeParityCases();
  const int rModes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* rNames[4] = {"NEAREST", "UPWARD", "DOWNWARD", "TOWARDZERO"};
  (void)rNames;

  auto runAllModes = [&](int overrideMode, uint64_t outModeHashes[4]) -> uint64_t {
    setSimdOverride(overrideMode);
    Fnv64 comb;
    for (int m = 0; m < 4; ++m) {
      outModeHashes[m] = evalSuiteDigest(cases, rModes[m]);
      comb.updateBytes(&outModeHashes[m], sizeof(uint64_t));
    }
    return comb.h;
  };

  uint64_t modeHashes[4] = {0};
  const uint64_t combined = runAllModes(ov, modeHashes);
  const char* activeTier = currentDispatchTier();

  std::printf("PARITY tier=%s override=%d NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx DIGEST_ALL=%016llx\n",
              activeTier, ov,
              (unsigned long long)modeHashes[0],
              (unsigned long long)modeHashes[1],
              (unsigned long long)modeHashes[2],
              (unsigned long long)modeHashes[3],
              (unsigned long long)combined);

  size_t diffs = 0;
  if (!refDigestHex.empty()) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)combined);
    if (refDigestHex != buf) {
      std::fprintf(stderr, "REF_DIGEST MISMATCH: got %s expected %s\n", buf, refDigestHex.c_str());
      ++diffs;
    }
  }

#if defined(AF2LOSS_CLASH_SIMD_DISPATCH_API)
  // When invoked standalone without explicit override, also cross-check auto vs scalar, AVX2, and AVX-512F!
  if (!hasExplicitOv) {
    for (int testOv : {0, 1, 2}) {
      uint64_t otherModes[4] = {0};
      const uint64_t otherAll = runAllModes(testOv, otherModes);
      const char* otherTier = currentDispatchTier();
      std::printf("PARITY tier=%s override=%d NEAREST=%016llx UPWARD=%016llx DOWNWARD=%016llx TOWARDZERO=%016llx DIGEST_ALL=%016llx\n",
                  otherTier, testOv,
                  (unsigned long long)otherModes[0],
                  (unsigned long long)otherModes[1],
                  (unsigned long long)otherModes[2],
                  (unsigned long long)otherModes[3],
                  (unsigned long long)otherAll);
      for (int m = 0; m < 4; ++m) {
        if (otherModes[m] != modeHashes[m]) {
          std::fprintf(stderr, "INTERNAL DIFF tier=%s override=%d mode=%s: got %016llx vs auto %016llx\n",
                       otherTier, testOv, rNames[m], (unsigned long long)otherModes[m], (unsigned long long)modeHashes[m]);
          ++diffs;
        }
      }
      if (otherAll != combined) ++diffs;
    }
    setSimdOverride(-1);
  }
#endif

  std::printf("DIFFS=%zu\n", diffs);
  return diffs == 0 ? 0 : 1;
}
