// Regression test for pxperm::kabsch / alignedRmsd extreme finite coordinate scales.
#include "protenixperm.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
  // 4 non-coplanar points rotated +90 deg about Z: (x, y, z) -> (-y, x, z)
  const std::vector<pxperm::V3> base = {{1.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {0.0, 0.0, 3.0}, {1.0, 1.0, 1.0}};
  const double Rtrue[3][3] = {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}};
  const std::vector<double> w(4, 1.0);

  for (double sc : {1e155, 1e-160}) {
    std::vector<pxperm::V3> a(4), b(4);
    for (size_t i = 0; i < 4; ++i) {
      a[i] = {base[i][0] * sc, base[i][1] * sc, base[i][2] * sc};
      b[i] = {-a[i][1], a[i][0], a[i][2]};
    }
    const auto r = pxperm::kabsch(a, b, w);
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) {
      if (!std::isfinite(r.R[p][q]) || std::fabs(r.R[p][q] - Rtrue[p][q]) > 1e-12)
        throw std::runtime_error("kabsch failed to recover exact 90-deg rotation at extreme scale");
    }
    const double rmsd = pxperm::alignedRmsd(a, b, w, 1e-8);
    if (!std::isfinite(rmsd)) throw std::runtime_error("alignedRmsd returned non-finite");
    if (sc < 1.0 && std::fabs(rmsd - 1e-4) > 1e-12)
      throw std::runtime_error("alignedRmsd failed to align at small scale");
    if (sc > 1.0 && rmsd > 1e-12 * sc + 1e-3)
      throw std::runtime_error("alignedRmsd residual too large at large scale");
  }
  // The RMS is representable even if every squared residual rounds to
  // zero or infinity. A zero epsilon makes the underflow case observable.
  for (double scale : {1e-200, 1e200}) {
    const std::vector<pxperm::V3> a(2, pxperm::V3{0, 0, 0});
    const std::vector<pxperm::V3> b{{scale, 0, 0}, {-scale, 0, 0}};
    const double rmsd = pxperm::alignedRmsd(a, b, {1, 1}, 0);
    if (!std::isfinite(rmsd) || std::fabs(rmsd / scale - 1.0) > 1e-12)
      throw std::runtime_error("incorrect extreme residual");
  }
  // Each weight is finite, but multiplying it by a coordinate overflows.
  for (double weight : {1e200, 1e308}) {
    auto a = base, b = base;
    for (size_t i = 0; i < a.size(); ++i) {
      for (double& x : a[i]) x *= 1e150;
      b[i] = {-a[i][1], a[i][0], a[i][2]};
    }
    const std::vector<double> weights(a.size(), weight);
    const auto fit = pxperm::kabsch(a, b, weights);
    const double rmsd = pxperm::alignedRmsd(a, b, weights, 0.0);
    if (!std::isfinite(rmsd) || rmsd > 1e138 || !(std::fabs(fit.R[0][1] + 1) < 1e-12))
      throw std::runtime_error("weighted centroids overflowed");
  }
  std::puts("protenixperm_scale_robustness_test: ok");
  return 0;
}
