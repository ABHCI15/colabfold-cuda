// Bit-exact 0-ULP regression test for runtime-dispatched Ziv-guarded SIMD exp(double) in grad/af2loss.h.
// Verifies Overwrite=true/false and g==nullptr across K=1..131, adversarial NaN/Inf/-0.0/midpoint inputs,
// all 4 IEEE-754 rounding modes (FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO), and direct AVX2+FMA parity, including the second chunk.
#include "af2loss.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static double refSoftmax(const double* logits, int K, int label, double scale, double* g, bool overwrite) {
  if (K <= 0) return 0.0;
  if (!logits || label < 0 || label >= K) {
    if (overwrite && g) std::fill_n(g, K, 0.0);
    return 0.0;
  }
  int peak = 0;
  double mx = logits[0];
  for (int k = 1; k < K; ++k) if (logits[k] > mx) { mx = logits[k]; peak = k; }
  double tail = 0.0;
  for (int k = 0; k < peak; ++k) tail += std::exp(logits[k] - mx);
  for (int k = peak + 1; k < K; ++k) tail += std::exp(logits[k] - mx);
  const double logZ = std::log1p(tail);
  if (g) {
    if (overwrite && K <= 64 && scale == 0.0 && !std::signbit(scale) && std::isfinite(mx) && std::isfinite(logZ)) {
      std::fill_n(g, K, 0.0);
      return (mx - logits[label]) + logZ;
    }
    for (int k = 0; k < K; ++k) {
      const double logp = (logits[k] - mx) - logZ;
      const double v = scale * (k == label ? std::expm1(logp) : std::exp(logp));
      if (overwrite) g[k] = 0.0 + v; else g[k] += v;
    }
  }
  return (mx - logits[label]) + logZ;
}

static double initialGrad(int k) { return k % 2 ? -0.0 : 0.25; }

static bool bitEq(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint64_t ua, ub;
  std::memcpy(&ua, &a, 8);
  std::memcpy(&ub, &b, 8);
  return ua == ub;
}

int main() {
  using namespace grad::af2loss::detail;
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* mnames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
  std::mt19937_64 rng(20261231ULL);
  std::normal_distribution<double> nd(0.0, 5.0);
  std::uniform_real_distribution<double> ud(-800.0, 800.0);

  const int Ks[] = {1, 3, 4, 7, 8, 15, 16, 23, 31, 32, 50, 63, 64, 65, 128, 131};
  uint64_t diffs = 0, checks = 0;
  unsigned long long refFused = 0, candFused = 0, gradDiffs = 0, shortDiffs = 0;
  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "fesetround failed for %s\n", mnames[mi]);
      return 2;
    }
    for (int K : Ks) {
      std::vector<double> lg(K), gRef(K), gCand(K);
      for (int trial = 0; trial < 40; ++trial) {
        for (int k = 0; k < K; ++k) {
          if (trial == 0) lg[k] = nd(rng);
          else if (trial == 1) lg[k] = ud(rng);
          else if (trial == 2) lg[k] = (k % 5 == 0) ? -0.0 : ((k % 5 == 1) ? 0.0 : ((k % 5 == 2) ? -1e-20 : ((k % 5 == 3) ? -708.0 : -709.0)));
          else if (trial == 3) lg[k] = (k == 0) ? std::numeric_limits<double>::quiet_NaN() : nd(rng);
          else if (trial == 4) lg[k] = (k == K / 2) ? std::numeric_limits<double>::infinity() : nd(rng);
          else if (trial == 5) lg[k] = (k == K / 2) ? -std::numeric_limits<double>::infinity() : nd(rng);
          else if (trial == 6) lg[k] = -1.0;
          else if (trial == 7) lg[k] = (k % 2 == 0) ? 0.0 : -0x1p-54;
          else lg[k] = nd(rng) * (trial % 3 == 0 ? 100.0 : 1.0);
        }
        const int lbl = (int)(rng() % (uint64_t)K);
        const double sc = (trial % 7 == 0) ? 0.0 : ((trial % 7 == 1) ? -0.0 : ((trial % 7 == 2) ? -0.125 : 0.375));
        for (bool ov : {true, false}) {
          for (int k = 0; k < K; ++k) gRef[k] = gCand[k] = initialGrad(k);
          double rRef = refSoftmax(lg.data(), K, lbl, sc, gRef.data(), ov);
          double rCand = ov ? softmaxXentCore<true>(lg.data(), K, lbl, sc, gCand.data())
                            : softmaxXentCore<false>(lg.data(), K, lbl, sc, gCand.data());
          ++checks;
          if (!bitEq(rRef, rCand)) {
            if (diffs < 10) std::fprintf(stderr, "LOSS DIFF mode=%s K=%d trial=%d ov=%d\n", mnames[mi], K, trial, (int)ov);
            ++diffs;
          }
          for (int k = 0; k < K; ++k) {
            ++checks;
            if (!bitEq(gRef[k], gCand[k])) {
              ++gradDiffs;
              if (K < 16) ++shortDiffs;
              // Diagnose only after a bit mismatch, without relaxing the comparison.
              // A scalar row can also differ when just one loop contracts a multiply-add.
              if (!ov && std::isfinite(gRef[k]) && std::isfinite(gCand[k])) {
                std::vector<double> unit(K);
                refSoftmax(lg.data(), K, lbl, 1.0, unit.data(), true);
                const volatile double product = sc * unit[k];
                const double split = initialGrad(k) + product;
                const double fused = std::fma(sc, unit[k], initialGrad(k));
                if (!bitEq(split, fused)) {
                  if (bitEq(gRef[k], fused) && bitEq(gCand[k], split)) ++refFused;
                  if (bitEq(gCand[k], fused) && bitEq(gRef[k], split)) ++candFused;
                }
              }
              if (diffs < 10)
                std::fprintf(stderr, "GRAD DIFF mode=%s K=%d trial=%d ov=%d k=%d ref=%a cand=%a\n",
                             mnames[mi], K, trial, (int)ov, k, gRef[k], gCand[k]);
              ++diffs;
            }
          }
          double rRefN = refSoftmax(lg.data(), K, lbl, sc, nullptr, ov);
          double rCandN = ov ? softmaxXentCore<true>(lg.data(), K, lbl, sc, nullptr)
                             : softmaxXentCore<false>(lg.data(), K, lbl, sc, nullptr);
          ++checks;
          if (!bitEq(rRefN, rCandN)) ++diffs;
        }
      }
    }
  }
  std::fesetround(FE_TONEAREST);

  // Exercise the AVX2 candidate directly even on machines that normally
  // choose AVX-512. Cover the bit-63 fallback and the second 64-wide block.
  const uint64_t rowDiffs = diffs;
  bool checkedAvx2 = false;
#if AF2LOSS_ZIV_AVX2
  if (cpuHasZivAvx2()) {
    checkedAvx2 = true;
    double xs[128], ex[128], shifted[128];
    constexpr int sizes[] = {16, 63, 64, 65, 68, 95, 127, 128};
    for (int blk = 0; blk < 2048; ++blk) {
      const int n = sizes[blk % 8];
      for (int k = 0; k < n; ++k) xs[k] = -std::fabs(nd(rng));
      xs[0] = 0.0;
      xs[1] = -0x1p-500;
      if (n >= 64) xs[63] = -745.0;
      if (n > 64) xs[64] = -709.0;
      if (n >= 128) xs[127] = -std::numeric_limits<double>::infinity();
      expShiftRowAvx2<false>(xs, n, 0.0, nullptr, ex);
      for (int k = 0; k < n; ++k) {
        ++checks;
        if (!bitEq(std::exp(xs[k]), ex[k])) ++diffs;
      }
      expShiftRowAvx2<true>(xs, n, 0.5, shifted, ex);
      for (int k = 0; k < n; ++k) {
        ++checks;
        if (!bitEq(xs[k] - 0.5, shifted[k]) || !bitEq(std::exp(xs[k] - 0.5), ex[k])) ++diffs;
      }
    }
  }
#endif
  if (diffs != 0) {
    std::fprintf(stderr, "FAIL af2loss_softmax_simd_test: %llu diffs, grad=%llu (K<16=%llu), "
                         "matches fma only on ref=%llu or cand=%llu, directAvx2=%d directDiffs=%llu\n",
                 (unsigned long long)diffs, gradDiffs, shortDiffs, refFused, candFused, (int)checkedAvx2,
                 (unsigned long long)(diffs - rowDiffs));
    return 1;
  }
  std::printf("af2loss_softmax_simd_test: ok (directAvx2=%d, 0 diffs across %llu checks)\n", (int)checkedAvx2, (unsigned long long)checks);
  return 0;
}
