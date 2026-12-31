// Standalone 0-ULP differential parity (all 4 IEEE rounding modes) + warm benchmark for runtime SIMD in grad/pxloss.h.
// Build:
//   g++ -std=c++20 -O3 -pthread -Wall -Wextra -Igrad grad/pxloss_runtime_simd_perf_parity_test.cpp -o /tmp/px_simd_test
#include "pxloss.h"

#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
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

template <class R>
double refCrossEntropy(const R* lg, int K, int bin, double scale, double* g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  double other = 0;
  for (int k = 0; k < K; ++k) if (k != bin) other += std::exp((double)lg[k] - mx);
  const double target = (double)lg[bin] - mx;
  const double z = (target == 0 ? 1.0 : std::exp(target)) + other;
  if (g) {
    for (int k = 0; k < K; ++k) {
      const double ek = (k == bin) ? -other : std::exp((double)lg[k] - mx);
      g[k] += scale * (ek / z);
    }
  }
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

template <class R>
uint64_t testMode(int mode, const char* modeName) {
  if (std::fesetround(mode) != 0) {
    std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeName);
    return 1;
  }
  std::mt19937_64 rng(0x9a11b2c3ULL ^ (uint64_t)(mode + 31));
  std::uniform_real_distribution<double> uLogit(-12.0, 12.0);
  uint64_t diffs = 0;

  const int Ks[] = {1, 2, 4, 7, 8, 15, 16, 32, 50, 64, 65, 127, 128};
  for (int K : Ks) {
    for (int trial = 0; trial < 40; ++trial) {
      std::vector<R> lg((size_t)K);
      for (int k = 0; k < K; ++k) lg[(size_t)k] = (R)uLogit(rng);
      if (trial == 0 && K >= 4) {
        lg[0] = (R)(-0.0);
        lg[1] = (R)(+0.0);
        lg[2] = (R)(-800.0);
        lg[3] = (R)(800.0);
      } else if (trial == 1 && K >= 4) {
        lg[0] = std::numeric_limits<R>::quiet_NaN();
      } else if (trial == 2 && K >= 4) {
        lg[K / 2] = std::numeric_limits<R>::quiet_NaN();
      } else if (trial == 3 && K >= 4) {
        lg[0] = std::numeric_limits<R>::infinity();
        lg[1] = -std::numeric_limits<R>::infinity();
      }
      const int bin = trial % K;
      const double scale = (trial % 3 == 0) ? 0.37 : -1.25;
      std::vector<double> gRef((size_t)K, 0.25), gOpt((size_t)K, 0.25);
      const double vRef = refCrossEntropy(lg.data(), K, bin, scale, gRef.data());
      const double vOpt = px::detail::crossEntropyFast(lg.data(), K, bin, scale, gOpt.data());
      if (!sameBits(vRef, vOpt)) ++diffs;
      for (int k = 0; k < K; ++k) {
        if (!sameBits(gRef[(size_t)k], gOpt[(size_t)k])) ++diffs;
      }
    }
  }
  return diffs;
}

}  // namespace

int main(int argc, char** argv) {
  const bool benchOnly = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  if (!benchOnly) {
    const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
    const char* names[4] = {"FE_TONEAREST", "FE_TOWARDZERO", "FE_UPWARD", "FE_DOWNWARD"};
    uint64_t totalDiffs = 0;
    for (int i = 0; i < 4; ++i) {
      const uint64_t df = testMode<float>(modes[i], names[i]);
      const uint64_t dd = testMode<double>(modes[i], names[i]);
      std::printf("MODE %-14s float_ce=%llu double_ce=%llu\n",
                  names[i], (unsigned long long)df, (unsigned long long)dd);
      totalDiffs += df + dd;
    }
    std::fesetround(FE_TONEAREST);
    // Cover complete vectors, partial tails and both sides of the 64-bin mask boundary.
    for (const int K : {4, 8, 16, 63, 64, 65, 72, 128}) {
      std::vector<double> logits(K, 0.0);
      logits[1] = -0x1.1p-600;
      logits[K - 1] = -0x1.1p-300;
      std::feclearexcept(FE_ALL_EXCEPT);
      volatile double ref = refCrossEntropy(logits.data(), K, 0, 1.0, nullptr);
      const int referenceFlags = std::fetestexcept(FE_UNDERFLOW | FE_INVALID);
      std::feclearexcept(FE_ALL_EXCEPT);
      volatile double opt = px::detail::crossEntropyFast(logits.data(), K, 0, 1.0, nullptr);
      const int optimizedFlags = std::fetestexcept(FE_UNDERFLOW | FE_INVALID);
      if (!sameBits(ref, opt) || referenceFlags != optimizedFlags) {
        ++totalDiffs;
        std::fprintf(stderr, "Tiny shifts K=%d flags ref=%d opt=%d\n", K, referenceFlags, optimizedFlags);
      }
    }
#ifndef PX_UNPATCHED_TEST
    std::printf("DIFFS=%llu (hwSimdMode=%d)\n", (unsigned long long)totalDiffs, px::detail::hwSimdMode());
#else
    std::printf("DIFFS=%llu (unpatched)\n", (unsigned long long)totalDiffs);
#endif
    if (totalDiffs != 0) return 1;
    return 0;
  }

  // Warm benchmark for px::paeLoss at N=448, K=64 (with gradient).
  const int N = 448, D = 3, K = 64;
  std::vector<float> exists((size_t)N * (size_t)D, 1.0f);
  std::vector<int> names((size_t)N * (size_t)D * 4, 0);
  std::vector<int> zero((size_t)N, 0), asym((size_t)N, 1);
  auto putName = [&](int t, int a, const char* s) {
    const size_t idx = (size_t)t * (size_t)D + (size_t)a;
    for (int q = 0; q < 4 && s[q]; ++q) names[idx * 4 + (size_t)q] = (int)(unsigned char)s[q] - 32;
  };
  for (int t = 0; t < N; ++t) {
    putName(t, 0, "N");
    putName(t, 1, "CA");
    putName(t, 2, "C");
  }
  of3::Layout L = of3::makeLayout(N, D, exists.data(), names.data(), zero.data(), zero.data(), zero.data(),
                                  zero.data(), asym.data(), nullptr);
  const size_t A = L.atoms();
  std::vector<float> refPos(A * 3, 0.0f), refMask(A, 1.0f);
  std::vector<int> uid(A, 1);
  px::Frames F = px::frames(L, names.data(), refPos.data(), refMask.data(), uid.data());
  std::vector<double> x(A * 3, 0.0), xt(A * 3, 0.0), gm(A, 1.0);
  std::mt19937_64 rng(99);
  std::uniform_real_distribution<double> uNoise(-0.4, 0.4);
  for (int t = 0; t < N; ++t) {
    const double bx = (t % 20) * 3.8, by = (t / 20) * 3.8;
    const double pts[3][3] = {{bx, by, 0.0}, {bx + 1.46, by, 0.0}, {bx + 2.0, by + 1.4, 0.0}};
    for (int a = 0; a < 3; ++a) {
      const size_t idx = (size_t)t * (size_t)D + (size_t)a;
      for (int p = 0; p < 3; ++p) {
        xt[idx * 3 + (size_t)p] = pts[a][p];
        x[idx * 3 + (size_t)p] = pts[a][p] + uNoise(rng);
      }
    }
  }
  std::uniform_real_distribution<float> uL(-4.0f, 4.0f);
  std::vector<float> logits((size_t)N * (size_t)N * (size_t)K);
  for (auto& v : logits) v = uL(rng);
  std::vector<double> g((size_t)N * (size_t)N * (size_t)K, 0.0);

  px::paeLoss(F, N, x, xt, gm, logits.data(), K, 1.0, g.data());  // warmup
  std::fill(g.begin(), g.end(), 0.0);
  const auto t0 = std::chrono::steady_clock::now();
  const double v = px::paeLoss(F, N, x, xt, gm, logits.data(), K, 1.0, g.data());
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("BENCH pae448=%.3fms checksum=%.12f\n", ms, v);
  return 0;
}
