// Standalone CPU regression for non-finite coordinate, NaN bin, K<=0, and OOB index guards in grad/of3loss.h.
// g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread grad/of3loss_nan_bin_test.cpp -o /tmp/of3loss_nan_bin_test && /tmp/of3loss_nan_bin_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "of3loss.h"

static void setName(std::vector<int>& names, int slot, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[(size_t)slot * 4 + q] = (int)s[q] - 32;
}

int main() {
  int failures = 0;
  const double nanv = std::numeric_limits<double>::quiet_NaN();
  const double infv = std::numeric_limits<double>::infinity();

  // 1. nearestBin must return -1 on NaN and K <= 0, while preserving finite and +/-Inf boundaries.
  {
    if (of3::nearestBin(nanv, 0.0, 32.0, 64) != -1 ||
        of3::nearestBin(nanv, 0.0, 32.0, 1) != -1 ||
        of3::nearestBin(1.0, 0.0, 32.0, 0) != -1 ||
        of3::nearestBin(1.0, 0.0, 32.0, -5) != -1 ||
        of3::nearestBin(infv, 0.0, 32.0, 64) != 63 ||
        of3::nearestBin(-infv, 0.0, 32.0, 64) != 0 ||
        of3::nearestBin(0.25, 0.0, 32.0, 64) != 0) {
      std::fprintf(stderr, "FAIL nearestBin: nan64=%d nan1=%d k0=%d\n",
                   of3::nearestBin(nanv, 0.0, 32.0, 64),
                   of3::nearestBin(nanv, 0.0, 32.0, 1),
                   of3::nearestBin(1.0, 0.0, 32.0, 0));
      ++failures;
    }
  }

  // At 2^53 the spacing of doubles is 2. The offset w/2 rounds away,
  // and centres 17 through 47 all round to the same interior double.
  {
    const double lo = 9007199254740992.0;
    const int k = of3::nearestBin(lo + 2, lo, lo + 4, 64);
    if (k != 17) {
      std::fprintf(stderr, "FAIL nearestBin collapsed centres got %d, expected 17\n", k);
      ++failures;
    }
  }

  // 2. Two protein tokens (N, CA, C, CB each). Token 0 is finite; token 1 has NaN/Inf on CB (rep) or CA.
  //    distogramLoss, pdeLoss, paeLoss, and plddtLoss must exclude non-finite atoms and emit zero gradients for them.
  {
    const int n = 2, D = 4, K = 64;
    std::vector<float> exists(n * D, 1.0f);
    std::vector<int> names(n * D * 4, 0), zero(n, 0), asym = {0, 0};
    for (int t = 0; t < n; ++t) {
      setName(names, t * D + 0, "N");
      setName(names, t * D + 1, "CA");
      setName(names, t * D + 2, "C");
      setName(names, t * D + 3, "CB");
    }
    const auto L = of3::makeLayout(n, D, exists.data(), names.data(), zero.data(), zero.data(),
                                   zero.data(), nullptr, asym.data(), nullptr);
    const std::vector<double> xyz = {
        // Token 0: N, CA, C, CB
        0.0, 1.4, 0.0,   0.0, 0.0, 0.0,   1.5, 0.0, 0.0,   0.0, 0.0, 1.5,
        // Token 1: N, CA, C, CB
        4.0, 1.4, 0.0,   4.0, 0.0, 0.0,   5.5, 0.0, 0.0,   4.0, 0.0, 1.5,
    };
    const std::vector<double> gm(n * D, 1.0);
    const std::vector<double> logits(n * n * K, 0.0);

    // distogramLoss: corrupt token 1's CB (slot 7) with NaN -> only pair (0,0) survives (cnt = 1).
    {
      auto xt = xyz;
      xt[7 * 3 + 0] = nanv;
      std::vector<double> g(logits.size(), 0.0);
      const double loss = of3::distogramLoss(L, xt, gm, logits.data(), K, 1.0, g.data());
      const double want = std::log((double)K) / of3::den32(1.0);
      bool ok = std::abs(loss - want) < 1e-12;
      for (int ij = 1; ij < 4; ++ij)
        for (int k = 0; k < K; ++k) ok &= (g[(size_t)ij * K + k] == 0.0);
      if (!ok) {
        std::fprintf(stderr, "FAIL distogramLoss_nan_rep: loss=%.12g want=%.12g g[1,0]=%.12g\n",
                     loss, want, g[K]);
        ++failures;
      }
      if (of3::distogramLoss(L, xt, gm, logits.data(), 0, 1.0, g.data()) != 0.0) {
        std::fprintf(stderr, "FAIL distogramLoss_k0\n");
        ++failures;
      }
    }

    // pdeLoss: corrupt predicted x at token 1's CB (slot 7) with NaN and +Inf -> only pair (0,0) survives.
    for (double bad : {nanv, infv}) {
      auto x = xyz;
      x[7 * 3 + 1] = bad;
      std::vector<double> g(logits.size(), 0.0);
      const double loss = of3::pdeLoss(L, x, xyz, gm, logits.data(), K, 1.0, g.data());
      const double want = std::log((double)K) / of3::den32(1.0);
      bool ok = std::abs(loss - want) < 1e-12;
      for (int ij = 1; ij < 4; ++ij)
        for (int k = 0; k < K; ++k) ok &= (g[(size_t)ij * K + k] == 0.0);
      if (!ok) {
        std::fprintf(stderr, "FAIL pdeLoss_nonfinite_pred(bad=%g): loss=%.12g want=%.12g g[1,0]=%.12g\n",
                     bad, loss, want, g[K]);
        ++failures;
      }
      if (of3::pdeLoss(L, x, xyz, gm, logits.data(), 0, 1.0, g.data()) != 0.0) {
        std::fprintf(stderr, "FAIL pdeLoss_k0\n");
        ++failures;
      }
    }

    // paeLoss: both frames (N, CA, C) valid, but token 1's CB (rep target, slot 7) is NaN in x or +Inf in xt ->
    // pairs (0,1) and (1,1) must be excluded (cnt = 2: pairs (0,0) and (1,0)).
    for (int which = 0; which < 2; ++which) {
      auto x = xyz, xt = xyz;
      if (which == 0) x[7 * 3 + 2] = nanv;
      else xt[7 * 3 + 2] = infv;
      std::vector<double> g(logits.size(), 0.0);
      const double loss = of3::paeLoss(L, x, xt, gm, logits.data(), K, 1.0, g.data());
      const double want = 2.0 * std::log((double)K) / (2.0 + of3::EPS);
      bool ok = std::abs(loss - want) < 1e-12;
      for (int ij : {1, 3})
        for (int k = 0; k < K; ++k) ok &= (g[(size_t)ij * K + k] == 0.0);
      if (!ok) {
        std::fprintf(stderr, "FAIL paeLoss_nonfinite_rep(which=%d): loss=%.12g want=%.12g g[0,1,0]=%.12g\n",
                     which, loss, want, g[K]);
        ++failures;
      }
      if (of3::paeLoss(L, x, xt, gm, logits.data(), 0, 1.0, g.data()) != 0.0) {
        std::fprintf(stderr, "FAIL paeLoss_k0\n");
        ++failures;
      }
    }

    // plddtLoss: corrupt slot 7 with NaN -> slot 7 must emit zero gradient and other 7 slots stay finite.
    {
      const int KP = 50;
      auto x = xyz;
      x[7 * 3 + 0] = nanv;
      const std::vector<double> plLogits(n * D * KP, 0.0);
      std::vector<double> g(plLogits.size(), 0.0);
      const double loss = of3::plddtLoss(L, x, xyz, gm, plLogits.data(), KP, 1.0, g.data());
      const double want = 7.0 * std::log((double)KP) / of3::den32(7.0);
      bool ok = std::abs(loss - want) < 1e-12;
      for (int k = 0; k < KP; ++k) ok &= (g[(size_t)7 * KP + k] == 0.0);
      if (!ok) {
        std::fprintf(stderr, "FAIL plddtLoss_nan: loss=%.12g want=%.12g g[7,0]=%.12g\n", loss, want, g[7 * KP]);
        ++failures;
      }
      if (of3::plddtLoss(L, x, xyz, gm, plLogits.data(), 0, 1.0, g.data()) != 0.0) {
        std::fprintf(stderr, "FAIL plddtLoss_k0\n");
        ++failures;
      }
    }

    // diffusionLoss & lddt: resolved (gm == 1) atom with NaN must not poison MSE, smooth LDDT, or finite dx.
    {
      auto x = xyz, xt = xyz;
      x[7 * 3 + 0] = nanv;
      xt[0] += 0.1;
      std::vector<double> dx(x.size(), 0.0);
      of3::DiffusionWeights W;
      const auto D0 = of3::diffusionLoss(L, x, xt, gm, 1.0, W, &dx);
      const double sc = of3::lddt(L, x, xt, gm);
      bool ok = std::isfinite(D0.mse) && std::isfinite(D0.lddt) && std::isfinite(D0.total) && std::isfinite(sc);
      for (double v : dx) ok &= std::isfinite(v);
      ok &= (dx[7 * 3 + 0] == 0.0 && dx[7 * 3 + 1] == 0.0 && dx[7 * 3 + 2] == 0.0);
      if (!ok) {
        std::fprintf(stderr, "FAIL diffusion_nan_resolved: mse=%g lddt=%g total=%g sc=%g\n",
                     D0.mse, D0.lddt, D0.total, sc);
        ++failures;
      }
    }

    // 3. crossEntropy K <= 0 / out-of-range bin and OOB / truncated coordinate and mask arrays must not trigger ASan OOB reads.
    {
      const double lg[2] = {0.0, 0.0};
      double gc[2] = {0.0, 0.0};
      if (of3::crossEntropy(lg, 0, 0, 1.0, gc) != 0.0 ||
          of3::crossEntropy(lg, 2, -1, 1.0, gc) != 0.0 ||
          of3::crossEntropy(lg, 2, 2, 1.0, gc) != 0.0 ||
          gc[0] != 0.0 || gc[1] != 0.0) {
        std::fprintf(stderr, "FAIL crossEntropy_bounds\n");
        ++failures;
      }
      auto xShort = xyz;
      xShort.pop_back();
      std::vector<double> g(logits.size(), 0.0);
      const double loss = of3::pdeLoss(L, xShort, xyz, gm, logits.data(), K, 1.0, g.data());
      if (!std::isfinite(loss)) {
        std::fprintf(stderr, "FAIL pdeLoss_truncated_xyz: loss=%g\n", loss);
        ++failures;
      }
      of3::Layout emptyL;
      emptyL.n = -1;
      emptyL.dense = 4;
      if (emptyL.atoms() != 0 || of3::distogramLoss(emptyL, xyz, gm, logits.data(), K, 1.0, g.data()) != 0.0) {
        std::fprintf(stderr, "FAIL negative_layout\n");
        ++failures;
      }
    }
  }

  if (failures) return 1;
  std::puts("PASS of3loss_nan_bin_test");
  return 0;
}
