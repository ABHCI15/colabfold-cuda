// Standalone 0-ULP differential parity (all 4 IEEE rounding modes) + warm benchmark for runtime SIMD in grad/of3loss.h.
// Build:
//   g++ -std=c++20 -O3 -pthread -Wall -Wextra -Igrad grad/of3loss_runtime_simd_perf_parity_test.cpp -o /tmp/of3_simd_test
#include "of3loss.h"

#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

void refEvalLddt4(double del, double& eOut, double& deOut) noexcept {
  double e = 0.0, de = 0.0;
  for (double c : {0.5, 1.0, 2.0, 4.0}) {
    const double s = 1.0 / (1.0 + std::exp(-(c - del)));
    e += s / 4.0;
    de -= s * (1.0 - s) / 4.0;
  }
  eOut = e;
  deOut = de;
}

template <class R>
uint64_t testCrossEntropyMode(int mode, const char* modeName) {
  if (std::fesetround(mode) != 0) {
    std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeName);
    return 1;
  }
  std::mt19937_64 rng(0x5eed1234ULL ^ (uint64_t)(mode + 17));
  std::uniform_real_distribution<double> uLogit(-12.0, 12.0);
  uint64_t diffs = 0;

  const int Ks[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 31, 32, 50, 63, 64, 65, 127, 128, 129};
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
        lg[0] = (R)1e-18;
        lg[1] = (R)(-1e-18);
        lg[2] = (R)708.5;
        lg[3] = (R)(-708.5);
      } else if (trial == 4 && K >= 4) {
        lg[0] = std::numeric_limits<R>::infinity();
        lg[1] = -std::numeric_limits<R>::infinity();
      }
      const int bin = trial % K;
      const double scale = (trial % 3 == 0) ? 0.37 : -1.25;
      std::vector<double> gRef((size_t)K, 0.25), gOpt((size_t)K, 0.25);
      const double vRef = refCrossEntropy(lg.data(), K, bin, scale, gRef.data());
      const double vOpt = of3::crossEntropy(lg.data(), K, bin, scale, gOpt.data());
      if (!sameBits(vRef, vOpt)) ++diffs;
      for (int k = 0; k < K; ++k) {
        if (!sameBits(gRef[(size_t)k], gOpt[(size_t)k])) ++diffs;
      }
    }
  }
  return diffs;
}

#ifndef OF3_BENCH_ONLY
uint64_t testLddtBatchMode(int mode, const char* modeName) {
  if (std::fesetround(mode) != 0) {
    std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeName);
    return 1;
  }
  std::mt19937_64 rng(0x1dd74567ULL ^ (uint64_t)(mode + 91));
  std::uniform_real_distribution<double> uDel(0.0, 12.0);
  std::vector<double> dels = {
      0.0, -0.0, 0.5, 1.0, 2.0, 4.0, 1e-16, 1e-20, 700.0, 710.0, 1e6,
      std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(),
  };
  for (int i = 0; i < 4096; ++i) dels.push_back(uDel(rng));
  std::vector<double> eOpt(dels.size()), deOpt(dels.size());
  of3::detail::evalLddt4Batch(dels.data(), dels.size(), eOpt.data(), deOpt.data(), of3::detail::hwSimdExpMode());
  uint64_t diffs = 0;
  for (size_t i = 0; i < dels.size(); ++i) {
    double eRef = 0, deRef = 0;
    refEvalLddt4(dels[i], eRef, deRef);
    if (!sameBits(eRef, eOpt[i]) || !sameBits(deRef, deOpt[i])) ++diffs;
  }
  return diffs;
}
#endif

of3::Layout makeBenchLayout(int nTok, int dense, std::vector<double>& x, std::vector<double>& xt, std::vector<double>& gm) {
  std::vector<float> exists((size_t)nTok * (size_t)dense, 0.0f);
  std::vector<int> names((size_t)nTok * (size_t)dense * 4, 0);
  std::vector<int> isDna((size_t)nTok, 0), isRna((size_t)nTok, 0), isLig((size_t)nTok, 0), isMod((size_t)nTok, 0);
  std::vector<int> asym((size_t)nTok, 1);
  auto putName = [&](int t, int a, const char* s) {
    const size_t idx = (size_t)t * (size_t)dense + (size_t)a;
    exists[idx] = 1.0f;
    for (int q = 0; q < 4 && s[q]; ++q) names[idx * 4 + (size_t)q] = (int)(unsigned char)s[q] - 32;
  };
  for (int t = 0; t < nTok; ++t) {
    putName(t, 0, "N");
    putName(t, 1, "CA");
    putName(t, 2, "C");
    putName(t, 3, "CB");
    putName(t, 4, "O");
  }
  of3::Layout L = of3::makeLayout(nTok, dense, exists.data(), names.data(), isDna.data(), isRna.data(), isLig.data(),
                                  isMod.data(), asym.data(), nullptr);
  const size_t A = L.atoms();
  x.assign(A * 3, 0.0);
  xt.assign(A * 3, 0.0);
  gm.assign(A, 0.0);
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> uNoise(-0.6, 0.6);
  for (int t = 0; t < nTok; ++t) {
    const double cx = (t % 16) * 3.8;
    const double cy = ((t / 16) % 16) * 3.8;
    const double cz = (t / 256) * 3.8;
    for (int a = 0; a < 5; ++a) {
      const size_t idx = (size_t)t * (size_t)dense + (size_t)a;
      gm[idx] = 1.0;
      xt[idx * 3 + 0] = cx + a * 0.6;
      xt[idx * 3 + 1] = cy + (a & 1) * 0.8;
      xt[idx * 3 + 2] = cz + (a & 2) * 0.5;
      x[idx * 3 + 0] = xt[idx * 3 + 0] + uNoise(rng);
      x[idx * 3 + 1] = xt[idx * 3 + 1] + uNoise(rng);
      x[idx * 3 + 2] = xt[idx * 3 + 2] + uNoise(rng);
    }
  }
  return L;
}

}  // namespace

int main(int argc, char** argv) {
  const bool benchOnly = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
#ifndef OF3_BENCH_ONLY
  if (!benchOnly) {
    const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
    const char* names[4] = {"FE_TONEAREST", "FE_TOWARDZERO", "FE_UPWARD", "FE_DOWNWARD"};
    uint64_t totalDiffs = 0;
    for (int i = 0; i < 4; ++i) {
      const uint64_t df = testCrossEntropyMode<float>(modes[i], names[i]);
      const uint64_t dd = testCrossEntropyMode<double>(modes[i], names[i]);
      const uint64_t dl = testLddtBatchMode(modes[i], names[i]);
      std::printf("MODE %-14s float_ce=%llu double_ce=%llu lddt4=%llu\n",
                  names[i], (unsigned long long)df, (unsigned long long)dd, (unsigned long long)dl);
      totalDiffs += df + dd + dl;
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
      volatile double opt = of3::crossEntropy(logits.data(), K, 0, 1.0, nullptr);
      const int optimizedFlags = std::fetestexcept(FE_UNDERFLOW | FE_INVALID);
      if (!sameBits(ref, opt) || referenceFlags != optimizedFlags) {
        ++totalDiffs;
        std::fprintf(stderr, "Tiny shifts K=%d flags ref=%d opt=%d\n", K, referenceFlags, optimizedFlags);
      }
    }
    // Direct AVX2 and AVX-512 parity across ordinary + subnormal edge range [706, 716] (incl. 708.325)
    // under FE_TONEAREST (catches both AVX2 Ziv regressions and portable -O3 FMA contraction diffs).
    // (Non-default rounding modes are verified via the public evalLddt4Batch / crossEntropy dispatchers above.)
    {
      std::fesetround(FE_TONEAREST);
      constexpr size_t NE = 10001;
      std::vector<double> dels(NE), eAvx2(NE), deAvx2(NE), eAvx512(NE), deAvx512(NE);
      for (size_t i = 0; i < NE; ++i) dels[i] = 706.0 + (double)i * 0.001;
      dels[NE - 1] = 708.325;
      {
#if OF3_ZIV_EXP_OK && !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__)))
        if (of3::detail::hwSimdExpMode() >= 1) {
          of3::detail::evalLddt4BatchAvx2(dels.data(), NE, eAvx2.data(), deAvx2.data());
          for (size_t i = 0; i < NE; ++i) {
            double er = 0.0, der = 0.0;
            of3::detail::evalLddt4(dels[i], er, der);
            if (!sameBits(eAvx2[i], er) || !sameBits(deAvx2[i], der)) ++totalDiffs;
          }
          std::mt19937_64 g2(42);
          std::uniform_real_distribution<double> u2(-350.0, 350.0);
          for (int K : {4, 5, 7, 16, 64, 128}) {
            double x[128], ex[128];
            for (int k = 0; k < K; ++k) x[k] = u2(g2);
            const double mx = of3::detail::fillExpAvx2Fma(x, K, ex);
            double mxRef = x[0];
            for (int k = 1; k < K; ++k) mxRef = std::max(mxRef, x[k]);
            if (!sameBits(mx, mxRef)) ++totalDiffs;
            for (int k = 0; k < K; ++k) if (!sameBits(ex[k], std::exp(x[k] - mxRef))) ++totalDiffs;
          }
        }
#endif
#if OF3_ZIV_EXP_OK && !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
        if (of3::detail::hwSimdExpMode() >= 2) {
          of3::detail::evalLddt4BatchAvx512(dels.data(), NE, eAvx512.data(), deAvx512.data());
          for (size_t i = 0; i < NE; ++i) {
            double er = 0.0, der = 0.0;
            of3::detail::evalLddt4(dels[i], er, der);
            if (!sameBits(eAvx512[i], er) || !sameBits(deAvx512[i], der)) ++totalDiffs;
          }
        }
#endif
      }
    }

  std::printf("DIFFS=%llu (hwSimdExpMode=%d)\n", (unsigned long long)totalDiffs, of3::detail::hwSimdExpMode());
    if (totalDiffs != 0) return 1;
    return 0;
  }
#else
  (void)benchOnly;
#endif

  // Warm benchmark matching realistic AF3/OF3 sizes (N=384 tokens, 5 atoms/tok = 1920 live atoms, K=64).
  const int N = 384, D = 5, K = 64;
  std::vector<double> x, xt, gm;
  of3::Layout L = makeBenchLayout(N, D, x, xt, gm);
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<float> uL(-4.0f, 4.0f);
  std::vector<float> logits((size_t)N * (size_t)N * (size_t)K);
  for (auto& v : logits) v = uL(rng);
  std::vector<double> g((size_t)N * (size_t)N * (size_t)K, 0.0);
  std::vector<double> dx(L.atoms() * 3, 0.0);
  of3::DiffusionWeights W{};

  auto msOf = [](auto fn) {
    fn();  // warmup
    const auto t0 = std::chrono::steady_clock::now();
    const double v = fn();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return std::pair<double, double>{ms, v};
  };

  auto [diffMs, diffVal] = msOf([&] {
    std::fill(dx.begin(), dx.end(), 0.0);
    return of3::diffusionLoss(L, x, xt, gm, 1.0, W, &dx, 1.0).total;
  });
  auto [distMs, distVal] = msOf([&] {
    std::fill(g.begin(), g.end(), 0.0);
    return of3::distogramLoss(L, xt, gm, logits.data(), K, 1.0, g.data());
  });
  auto [pdeMs, pdeVal] = msOf([&] {
    std::fill(g.begin(), g.end(), 0.0);
    return of3::pdeLoss(L, x, xt, gm, logits.data(), K, 1.0, g.data());
  });
  auto [paeMs, paeVal] = msOf([&] {
    std::fill(g.begin(), g.end(), 0.0);
    return of3::paeLoss(L, x, xt, gm, logits.data(), K, 1.0, g.data());
  });
  std::printf("BENCH diff=%.3fms dist=%.3fms pde=%.3fms pae=%.3fms total=%.3fms checksum=%.12f\n",
              diffMs, distMs, pdeMs, paeMs, diffMs + distMs + pdeMs + paeMs,
              diffVal + distVal + pdeVal + paeVal);
  return 0;
}
