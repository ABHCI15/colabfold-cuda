// CPU regression for Protenix PAE atom validity, index bounds, and K/n/logits guards in px::paeLoss.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "pxloss.h"

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  bool ok = true;

  // Token 0 has a valid right-handed frame (atoms 0, 1, 2); token 1 has no frame.
  // Both tokens have centres (atoms 1 and 3). Prediction and truth coincide on valid pairs,
  // so uniform logits give log(K) per live pair and target bin 0.
  px::Frames F;
  F.has = {1, 0};
  F.f = {{0, 1, 2}, {-1, -1, -1}};
  F.centre = {1, 3};
  const std::vector<double> xyz = {0, 1, 0,  0, 0, 0,  1, 0, 0,  0, 0, 2};
  std::vector<double> x = xyz, xt = xyz, gm(4, 1.0);
  const int K = 64;
  const std::vector<double> logits(4 * K, 0.0);

  auto pae = [&](const char* name, int nTokens, int pairs) {
    std::vector<double> g((size_t)nTokens * nTokens * K, 0.0);
    const std::vector<double> lg((size_t)nTokens * nTokens * K, 0.0);
    const double loss = px::paeLoss(F, nTokens, x, xt, gm, lg.data(), K, 1.0, g.data());
    const double den = pairs + 1e-6, want = pairs * std::log(double(K)) / den;
    bool pass = std::abs(loss - want) < 1e-12;
    for (int p = 0; p < nTokens * nTokens; ++p) for (int k = 0; k < K; ++k) {
      const double grad = (1.0 / K - (k == 0)) / den;
      pass &= p < pairs ? std::abs(g[(size_t)p * K + k] - grad) < 1e-12 : g[(size_t)p * K + k] == 0.0;
    }
    if (!pass) {
      std::fprintf(stderr, "FAIL %s: loss=%.12g expected=%.12g, bin-zero grads=%.12g %.12g\n",
                   name, loss, want, g[0], g[K]);
      ok = false;
    }
  };

  pae("finite pairs", 2, 2);

  // Non-finite frame or target coordinates must be excluded rather than mapping to bin 0.
  xt[1] = nan;
  pae("NaN truth frame", 2, 0);
  xt = xyz; x[8] = -inf;
  pae("infinite predicted frame", 2, 0);
  x = xyz; xt[11] = inf;
  pae("infinite truth target", 2, 1);
  xt = xyz; x[9] = nan;
  pae("NaN predicted target", 2, 1);

  // Out-of-bounds frame/centre slots and incomplete coordinate triples must be treated as missing.
  x = xyz; xt = xyz;
  F.f[0][2] = 4;
  pae("one-past frame slot", 2, 0);
  F.f[0][2] = -1;
  pae("negative frame slot", 2, 0);
  F.f[0][2] = 2; F.centre[1] = 4;
  pae("one-past centre slot", 2, 1);
  F.centre[1] = 3; x.pop_back();
  pae("partial prediction triple", 2, 1);
  x = xyz; xt.pop_back();
  pae("partial truth triple", 2, 1);
  xt = xyz;
  pae("short Frames vectors relative to n", 3, 2);

  // Non-positive K, non-positive n, or null logits must return 0 without indexing logits/grad.
  {
    std::vector<double> g(logits.size(), 7.0);
    const double l0 = px::paeLoss(F, 2, x, xt, gm, logits.data(), 0, 1.0, g.data());
    const double lneg = px::paeLoss(F, 2, x, xt, gm, logits.data(), -4, 1.0, g.data());
    const double ln0 = px::paeLoss(F, 0, x, xt, gm, logits.data(), K, 1.0, g.data());
    const double lnneg = px::paeLoss(F, -2, x, xt, gm, logits.data(), K, 1.0, g.data());
    const double lnull = px::paeLoss(F, 2, x, xt, gm, (const double*)nullptr, K, 1.0, g.data());
    bool untouched = true;
    for (double v : g) untouched &= (v == 7.0);
    if (l0 != 0.0 || lneg != 0.0 || ln0 != 0.0 || lnneg != 0.0 || lnull != 0.0 || !untouched) {
      std::fprintf(stderr, "FAIL invalid K/n/logits guards: %g %g %g %g %g untouched=%d\n",
                   l0, lneg, ln0, lnneg, lnull, (int)untouched);
      ok = false;
    }
  }

  if (!ok) return 1;
  std::puts("PASS pxloss_pae_validity_test");
  return 0;
}
