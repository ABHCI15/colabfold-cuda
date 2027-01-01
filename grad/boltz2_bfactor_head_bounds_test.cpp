// Standalone pure-CPU bounds regression tests for grad/boltz2_bfactor_head.h.
#include "boltz2_bfactor_head.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

template <class R>
void testNegativeDimsNoOpAndNoPointerOverflow() {
  constexpr double kSent = -9876.5;
  std::vector<R> s(8, (R)1.25);
  std::vector<R> w(8, (R)2.5);
  std::vector<R> b(8, (R)3.75);
  std::vector<double> lg(16, kSent);
  std::vector<double> gl(16, 0.5);
  std::vector<double> ds(8, kSent);
  std::vector<double> gw(8, kSent);
  std::vector<double> gb(8, kSent);

  const int badShapes[][3] = {
      {2, -1, 4},
      {2, -8, 1},
      {2, std::numeric_limits<int>::min(), 4},
      {-1, 4, 4},
      {0, 4, 4},
      {2, 4, 0},
      {2, 4, -4},
  };

  for (const auto& sh : badShapes) {
    const int n = sh[0], Cs = sh[1], bfBins = sh[2];
    b2::bfactorLinearForward(n, Cs, bfBins, s.data(), w.data(), b.data(), lg.data());
    b2::bfactor_detail::forwardScalar(n, Cs, bfBins, s.data(), w.data(), b.data(), lg.data());
    b2::bfactorLinearBackward(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds.data(), gw.data(), gb.data());
    b2::bfactor_detail::backwardScalar(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds.data(), gw.data(), gb.data());
#if B2_BFACTOR_X86_AVX2 && !defined(__CUDACC__)
    if (b2::bfactor_detail::cpuHasAvx2()) {
      b2::bfactor_detail::forwardAvx2(n, Cs, bfBins, s.data(), w.data(), b.data(), lg.data());
      b2::bfactor_detail::backwardAvx2(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds.data(), gw.data(), gb.data());
    }
#endif
#if B2_BFACTOR_X86_AVX512 && !defined(__CUDACC__)
    if (b2::bfactor_detail::cpuHasAvx512F()) {
      b2::bfactor_detail::forwardAvx512(n, Cs, bfBins, s.data(), w.data(), b.data(), lg.data());
      b2::bfactor_detail::backwardAvx512(n, Cs, bfBins, s.data(), w.data(), gl.data(), ds.data(), gw.data(), gb.data());
    }
#endif
    for (double v : lg) REQ(v == kSent, "forward mutated lgData on invalid dimensions");
    for (double v : ds) REQ(v == kSent, "backward mutated dsData on invalid dimensions");
    for (double v : gw) REQ(v == kSent, "backward mutated gWData on invalid dimensions");
    for (double v : gb) REQ(v == kSent, "backward mutated gBData on invalid dimensions");
  }
}

template <class R>
void testZeroChannelBiasCopyAndAccumulationPreserved() {
  const int n = 3;
  const int Cs = 0;
  const int bfBins = 5;
  std::vector<R> b = {(R)1.0, (R)-2.5, (R)3.25, (R)0.0, (R)4.5};
  std::vector<double> lg((size_t)n * (size_t)bfBins, -1.0);

  // Cs == 0 is valid: forward copies bias into every row, backward accumulates gl into gBData.
  b2::bfactorLinearForward<R>(n, Cs, bfBins, nullptr, nullptr, b.data(), lg.data());
  for (int t = 0; t < n; ++t) {
    for (int k = 0; k < bfBins; ++k) {
      REQ(lg[(size_t)t * (size_t)bfBins + (size_t)k] == (double)b[(size_t)k],
          "Cs == 0 forward must copy bias to every output row");
    }
  }

  std::vector<double> gl = {
      1.0, 0.0, 2.0, -0.5, 0.25,
      0.5, 1.5, 0.0,  0.0, 0.75,
      0.0, 0.0, 0.0,  0.0, 0.0,
  };
  std::vector<double> gb((size_t)bfBins, 10.0);
  b2::bfactorLinearBackward<R>(n, Cs, bfBins, nullptr, nullptr, gl.data(), nullptr, nullptr, gb.data());
  const double expectedGb[5] = {11.5, 11.5, 12.0, 9.5, 11.0};
  for (int k = 0; k < bfBins; ++k) {
    REQ(gb[(size_t)k] == expectedGb[k], "Cs == 0 backward must accumulate gl into gBData");
  }
}

}  // namespace

int main() {
  testNegativeDimsNoOpAndNoPointerOverflow<float>();
  testNegativeDimsNoOpAndNoPointerOverflow<double>();
  testZeroChannelBiasCopyAndAccumulationPreserved<float>();
  testZeroChannelBiasCopyAndAccumulationPreserved<double>();
  std::printf("boltz2_bfactor_head_bounds_test: PASS\n");
  return 0;
}
