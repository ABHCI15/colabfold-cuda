// Pure-CPU bit-exact parity (all 4 IEEE-754 rounding modes) and warm ABBA benchmark
// for grad/boltz2_bfactor_head.h (Boltz2Recipe::trunkSingleHead B-factor head).
//
// Compile & run:
//   g++ -std=c++20 -O3 -Igrad grad/boltz2_bfactor_head_perf_parity_test.cpp -lm -o bfactor_test && ./bfactor_test
#include "boltz2_bfactor_head.h"

#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__clang__) || defined(_MSC_VER)
#pragma STDC FENV_ACCESS ON
#endif

namespace {

template <class T>
size_t countBitDiffs(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return a.size() + b.size() + 1;
  size_t diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++diffs;
  }
  return diffs;
}

template <class R>
size_t verifyShape(int n, int Cs, int bfBins, uint64_t seed, bool sparseGl) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-2.5, 2.5);
  std::vector<R> s((size_t)n * (size_t)Cs);
  std::vector<R> w((size_t)bfBins * (size_t)Cs);
  std::vector<R> b((size_t)bfBins);
  std::vector<double> gl((size_t)n * (size_t)bfBins);
  for (auto& v : s) v = (R)dist(rng);
  for (auto& v : w) v = (R)dist(rng);
  for (auto& v : b) v = (R)dist(rng);
  for (size_t i = 0; i < gl.size(); ++i) {
    if (sparseGl && (rng() % 3 == 0)) gl[i] = 0.0;
    else gl[i] = dist(rng) * 1e-3;
  }
  // Inject edge values (0, -0, subnormal, large)
  if (!s.empty()) s[0] = (R)-0.0;
  if (w.size() > 1) w[1] = (R)1e-20;
  if (gl.size() > 2) gl[2] = -0.0;

  std::vector<double> lgRef((size_t)n * (size_t)bfBins, 0.0);
  std::vector<double> lgOpt((size_t)n * (size_t)bfBins, 0.0);
  b2::bfactor_detail::forwardScalar(n, Cs, bfBins, s.data(), w.data(), b.data(), lgRef.data());
  b2::bfactorLinearForward(n, Cs, bfBins, s.data(), w.data(), b.data(), lgOpt.data());
  size_t diffs = countBitDiffs(lgRef, lgOpt);

  std::vector<double> dsRef((size_t)n * (size_t)Cs, 0.0), dsOpt((size_t)n * (size_t)Cs, 0.0);
  std::vector<double> gwRef((size_t)bfBins * (size_t)Cs, 0.0), gwOpt((size_t)bfBins * (size_t)Cs, 0.0);
  std::vector<double> gbRef((size_t)bfBins, 0.0), gbOpt((size_t)bfBins, 0.0);
  b2::bfactor_detail::backwardScalar(n, Cs, bfBins, s.data(), w.data(), gl.data(), dsRef.data(), gwRef.data(), gbRef.data());
  b2::bfactorLinearBackward(n, Cs, bfBins, s.data(), w.data(), gl.data(), dsOpt.data(), gwOpt.data(), gbOpt.data());
  diffs += countBitDiffs(dsRef, dsOpt) + countBitDiffs(gwRef, gwOpt) + countBitDiffs(gbRef, gbOpt);

#if B2_BFACTOR_X86_AVX2 && !defined(__CUDACC__)
  if (Cs >= 4 && bfBins >= 4 && b2::bfactor_detail::cpuHasAvx2()) {
    std::vector<double> lg2((size_t)n * (size_t)bfBins, 0.0);
    std::vector<double> ds2((size_t)n * (size_t)Cs, 0.0);
    std::vector<double> gw2((size_t)bfBins * (size_t)Cs, 0.0);
    std::vector<double> gb2((size_t)bfBins, 0.0);
    b2::bfactor_detail::forwardAvx2(n, Cs, bfBins, s.data(), w.data(), b.data(), lg2.data());
    b2::bfactor_detail::backwardAvx2(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds2.data(), gw2.data(), gb2.data());
    diffs += countBitDiffs(lgRef, lg2) + countBitDiffs(dsRef, ds2) + countBitDiffs(gwRef, gw2) + countBitDiffs(gbRef, gb2);
  }
#endif
#if B2_BFACTOR_X86_AVX512 && !defined(__CUDACC__)
  if (Cs >= 8 && bfBins >= 8 && b2::bfactor_detail::cpuHasAvx512F()) {
    std::vector<double> lg5((size_t)n * (size_t)bfBins, 0.0);
    std::vector<double> ds5((size_t)n * (size_t)Cs, 0.0);
    std::vector<double> gw5((size_t)bfBins * (size_t)Cs, 0.0);
    std::vector<double> gb5((size_t)bfBins, 0.0);
    b2::bfactor_detail::forwardAvx512(n, Cs, bfBins, s.data(), w.data(), b.data(), lg5.data());
    b2::bfactor_detail::backwardAvx512(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds5.data(), gw5.data(), gb5.data());
    diffs += countBitDiffs(lgRef, lg5) + countBitDiffs(dsRef, ds5) + countBitDiffs(gwRef, gw5) + countBitDiffs(gbRef, gb5);
  }
#endif
  return diffs;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t m = v.size();
  return (m & 1) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
  }

  const int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"TONEAREST", "DOWNWARD", "UPWARD", "TOWARDZERO"};
  const int shapes[][3] = {
      {1, 1, 1}, {3, 5, 3}, {5, 9, 7}, {7, 15, 13}, {9, 17, 19},
      {16, 32, 32}, {19, 37, 29}, {64, 128, 64},
      // Both wrappers choose AVX2 for these dimensions even with AVX-512F.
      {4, 4, 4}, {5, 5, 5},
  };

  size_t totalDiffs = 0;
  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0 || std::fegetround() != modes[mi]) {
      std::fprintf(stderr, "FAIL: cannot select rounding mode %s\n", modeNames[mi]);
      return 2;
    }
    size_t modeDiffs = 0;
    uint64_t seed = 0x12345678ULL + (uint64_t)mi * 997ULL;
    for (const auto& sh : shapes) {
      modeDiffs += verifyShape<float>(sh[0], sh[1], sh[2], seed++, false);
      modeDiffs += verifyShape<float>(sh[0], sh[1], sh[2], seed++, true);
      modeDiffs += verifyShape<double>(sh[0], sh[1], sh[2], seed++, true);
    }
    // Keep the existing per-shape seeds stable and cover dense double gradients too.
    for (const auto& sh : shapes)
      modeDiffs += verifyShape<double>(sh[0], sh[1], sh[2], seed++, false);
    if (modeDiffs != 0) {
      std::fprintf(stderr, "FAIL: mode %s had %zu bit diffs\n", modeNames[mi], modeDiffs);
      return 1;
    }
    totalDiffs += modeDiffs;
  }
  if (std::fesetround(FE_TONEAREST) != 0) {
    std::fprintf(stderr, "FAIL: cannot restore nearest rounding\n");
    return 2;
  }
  std::printf("PARITY DIFFS=%zu (all 4 rounding modes)\n", totalDiffs);

  if (doBench) {
    const int n = 384, Cs = 384, bfBins = 64;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<float> s((size_t)n * (size_t)Cs), w((size_t)bfBins * (size_t)Cs), b((size_t)bfBins);
    std::vector<double> gl((size_t)n * (size_t)bfBins);
    for (auto& v : s) v = (float)dist(rng);
    for (auto& v : w) v = (float)dist(rng);
    for (auto& v : b) v = (float)dist(rng);
    for (auto& v : gl) v = dist(rng) * 1e-3;

    std::vector<double> lg((size_t)n * (size_t)bfBins), ds((size_t)n * (size_t)Cs);
    std::vector<double> gw((size_t)bfBins * (size_t)Cs), gb((size_t)bfBins);

    auto runScalar = [&]() -> double {
      std::fill(ds.begin(), ds.end(), 0.0);
      std::fill(gw.begin(), gw.end(), 0.0);
      std::fill(gb.begin(), gb.end(), 0.0);
      auto t0 = std::chrono::steady_clock::now();
      b2::bfactor_detail::forwardScalar(n, Cs, bfBins, s.data(), w.data(), b.data(), lg.data());
      b2::bfactor_detail::backwardScalar(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds.data(), gw.data(), gb.data());
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    auto runOpt = [&]() -> double {
      std::fill(ds.begin(), ds.end(), 0.0);
      std::fill(gw.begin(), gw.end(), 0.0);
      std::fill(gb.begin(), gb.end(), 0.0);
      auto t0 = std::chrono::steady_clock::now();
      b2::bfactorLinearForward(n, Cs, bfBins, s.data(), w.data(), b.data(), lg.data());
      b2::bfactorLinearBackward(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds.data(), gw.data(), gb.data());
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Warmup
    for (int i = 0; i < 3; ++i) { (void)runScalar(); (void)runOpt(); }
    // Warm ABBA x 9 rounds
    std::vector<double> scMs, optMs;
    for (int r = 0; r < 9; ++r) {
      scMs.push_back(runScalar());
      optMs.push_back(runOpt());
      optMs.push_back(runOpt());
      scMs.push_back(runScalar());
    }
    const double medSc = median(scMs);
    const double medOpt = median(optMs);
    std::printf("ABBA (n=%d, Cs=%d, bfBins=%d): scalar=%.3f ms  opt=%.3f ms  speedup=%.2fx\n",
                n, Cs, bfBins, medSc, medOpt, medSc / medOpt);
  }
  return 0;
}
