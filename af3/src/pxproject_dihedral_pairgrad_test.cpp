// Regression tests for dihedralBoltz scale overflow/NaN and pairGradient / pairGradientFlat /
// planarGradient validation & transactionality in af3/src/pxproject.cuh.
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer af3/src/pxproject_dihedral_pairgrad_test.cpp -o /tmp/pxproject_dihedral_pairgrad_test && /tmp/pxproject_dihedral_pairgrad_test

#include <algorithm>
#include "pxproject.cuh"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace lf::pxproject;

static int fail(const char* what) {
  std::fprintf(stderr, "FAIL pxproject_dihedral_pairgrad_test: %s\n", what);
  return 1;
}

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. dihedralBoltz scale invariance at extreme scales (1e40, 1e80, 1e-100):
  //    Before the fix, na2 * nb2 overflowed to +inf at 1e40 (yielding cosine=0 -> phi=+pi/2
  //    instead of ~0.0 on a cis geometry), and na2/nb2 overflowed to +inf at 1e80 (yielding NaN).
  {
    // Cis planar quadruple: true dihedral is 0 rad (clamped acos(1 - 1e-8) ~ 1.414e-4).
    const double cisBase[4][3] = {
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {1.0, 1.0, 0.0},
    };
    const DihedralG cisRef = dihedralBoltz(cisBase[0], cisBase[1], cisBase[2], cisBase[3]);
    if (!std::isfinite(cisRef.phi) || std::fabs(cisRef.phi) > 1e-3)
      return fail("dihedralBoltz reference cis phi unexpected");

    for (double scale : {1e-100, 1e-26, 1e-24, 1e24, 2e24, 1e40, 1e80}) {
      double pts[4][3];
      for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 3; ++c) pts[a][c] = cisBase[a][c] * scale;
      const DihedralG d = dihedralBoltz(pts[0], pts[1], pts[2], pts[3]);
      if (!std::isfinite(d.phi) || std::fabs(d.phi - cisRef.phi) > 1e-12)
        return fail("dihedralBoltz cis phi drifted or became NaN at extreme scale");
      for (int k = 0; k < 12; ++k) {
        if (!std::isfinite(d.g[k]))
          return fail("dihedralBoltz cis gradient became non-finite at extreme scale");
        const double want = cisRef.g[k] / scale;
        if (std::fabs(d.g[k] - want) > 1e-12 * (std::fabs(want) + 1e-300))
          return fail("dihedralBoltz cis gradient scaling mismatch");
      }
    }

    // Twisted non-zero dihedral quadruple: check exact phi and 1/scale gradient invariance.
    const double twistBase[4][3] = {
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {1.0, 0.6, 0.8},
    };
    const DihedralG twistRef = dihedralBoltz(twistBase[0], twistBase[1], twistBase[2], twistBase[3]);
    if (!std::isfinite(twistRef.phi) || std::fabs(twistRef.phi) < 0.5)
      return fail("dihedralBoltz reference twisted phi unexpected");

    for (double scale : {1e-100, 1e-26, 1e-24, 1e24, 2e24, 1e40, 1e80}) {
      double pts[4][3];
      for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 3; ++c) pts[a][c] = twistBase[a][c] * scale;
      const DihedralG d = dihedralBoltz(pts[0], pts[1], pts[2], pts[3]);
      if (!std::isfinite(d.phi) || std::fabs(d.phi - twistRef.phi) > 1e-12)
        return fail("dihedralBoltz twisted phi drifted or became NaN at extreme scale");
      for (int k = 0; k < 12; ++k) {
        if (!std::isfinite(d.g[k]))
          return fail("dihedralBoltz twisted gradient became non-finite at extreme scale");
        const double want = twistRef.g[k] / scale;
        if (std::fabs(d.g[k] - want) > 1e-12 * (std::fabs(want) + 1e-300))
          return fail("dihedralBoltz twisted gradient scaling mismatch");
      }
    }

    // A large parallel component leaves both cross products ordinary. Without the
    // difference bound, dot(rij, rkj) overflows even with squared norms 1, 4 and 4.
    const double parallel[4][3] = {
      {std::numeric_limits<double>::max(), 0.5, 0.0},
      {0.0, 0.0, 0.0},
      {2.0, 0.0, 0.0},
      {2.0, 0.0, 1.0},
    };
    const DihedralG wide = dihedralBoltz(parallel[0], parallel[1], parallel[2], parallel[3]);
    if (!std::isfinite(wide.phi)) return fail("dihedralBoltz non-finite angle for mixed scales");
    for (double v : wide.g)
      if (!std::isfinite(v)) return fail("dihedralBoltz non-finite derivative for mixed scales");

    // Null pointer and NaN/Inf inputs return zeroed DihedralG cleanly.
    const DihedralG nullD = dihedralBoltz(nullptr, twistBase[1], twistBase[2], twistBase[3]);
    if (nullD.phi != 0.0) return fail("dihedralBoltz null input non-zero phi");
    const double nanPt[3] = {nan, 0.0, 0.0};
    const DihedralG nanD = dihedralBoltz(nanPt, twistBase[1], twistBase[2], twistBase[3]);
    if (nanD.phi != 0.0) return fail("dihedralBoltz NaN input non-zero phi");
    for (int k = 0; k < 12; ++k)
      if (nullD.g[k] != 0.0 || nanD.g[k] != 0.0)
        return fail("dihedralBoltz invalid input non-zero gradient");
  }

  // 2. pairGradient and pairGradientFlat: null checks, non-finite weight, negative indices,
  //    invalid PairBound (NaN / +inf lower / -inf upper), and transactionality on late failure.
  {
    const float x[12] = {0.f, 0.f, 0.f,  3.f, 0.f, 0.f,  0.f, 0.f, 0.f,  3.f, 0.f, 0.f};
    const double upd[12] = {};
    const std::vector<PairBound> oneValid = {{0, 1, 1, 1.0, 2.0}};

    // Empty pairs with finite weight succeeds even with null buffers; non-finite weight fails.
    if (!pairGradient({}, nullptr, nullptr, nullptr, 0.5))
      return fail("pairGradient rejected empty pairs with finite weight");
    if (!pairGradientFlat({}, nullptr, nullptr, nullptr, 0.5))
      return fail("pairGradientFlat rejected empty pairs with finite weight");
    if (pairGradient({}, nullptr, nullptr, nullptr, nan) ||
        pairGradient({}, nullptr, nullptr, nullptr, inf))
      return fail("pairGradient accepted non-finite weight on empty pairs");
    if (pairGradientFlat({}, nullptr, nullptr, nullptr, nan) ||
        pairGradientFlat({}, nullptr, nullptr, nullptr, -inf))
      return fail("pairGradientFlat accepted non-finite weight on empty pairs");

    double grad[12] = {7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // Null pointers with non-empty pairs must return false.
    if (pairGradient(oneValid, nullptr, upd, grad, 0.5) ||
        pairGradient(oneValid, x, nullptr, grad, 0.5) ||
        pairGradient(oneValid, x, upd, nullptr, 0.5))
      return fail("pairGradient accepted null buffer");
    if (pairGradientFlat(oneValid, nullptr, upd, grad, 0.5) ||
        pairGradientFlat(oneValid, x, nullptr, grad, 0.5) ||
        pairGradientFlat(oneValid, x, upd, nullptr, 0.5))
      return fail("pairGradientFlat accepted null buffer");

    // Non-finite weight must return false without mutating grad.
    if (pairGradient(oneValid, x, upd, grad, nan) || pairGradient(oneValid, x, upd, grad, inf))
      return fail("pairGradient accepted non-finite weight");
    if (pairGradientFlat(oneValid, x, upd, grad, nan) || pairGradientFlat(oneValid, x, upd, grad, -inf))
      return fail("pairGradientFlat accepted non-finite weight");
    if (grad[0] != 7.0 || grad[3] != 0.0)
      return fail("grad mutated on non-finite weight");

    // Negative indices and invalid PairBound must return false without mutating grad.
    const std::vector<std::vector<PairBound>> badLists = {
      {{0, 1, 1, 1.0, 2.0}, {-1, 1, 1, 1.0, 2.0}},
      {{0, 1, 1, 1.0, 2.0}, {0, -2, 1, 1.0, 2.0}},
      {{0, 1, 1, 1.0, 2.0}, {2, 3, 1, nan, 2.0}},
      {{0, 1, 1, 1.0, 2.0}, {2, 3, 1, 1.0, nan}},
      {{0, 1, 1, 1.0, 2.0}, {2, 3, 1, inf, inf}},
      {{0, 1, 1, 1.0, 2.0}, {2, 3, 1, -inf, -inf}},
    };
    for (const auto& bad : badLists) {
      grad[0] = 7.0; grad[3] = 0.0;
      if (pairGradient(bad, x, upd, grad, 0.5))
        return fail("pairGradient accepted invalid pair list");
      if (grad[0] != 7.0 || grad[3] != 0.0)
        return fail("pairGradient partially mutated grad before rejecting bad pair");
      if (pairGradientFlat(bad, x, upd, grad, 0.5))
        return fail("pairGradientFlat accepted invalid pair list");
      if (grad[0] != 7.0 || grad[3] != 0.0)
        return fail("pairGradientFlat partially mutated grad before rejecting bad pair");
    }

    // Late coordinate NaN on pair 1 must roll back pair 0 (transactional grad).
    const float xLateNan[12] = {0.f, 0.f, 0.f,  3.f, 0.f, 0.f,  0.f, 0.f, 0.f,  static_cast<float>(nan), 0.f, 0.f};
    const std::vector<PairBound> twoPairs = {{0, 1, 1, 1.0, 2.0}, {2, 3, 1, 1.0, 2.0}};
    grad[0] = 7.0; grad[3] = 0.0;
    if (pairGradient(twoPairs, xLateNan, upd, grad, 0.5))
      return fail("pairGradient accepted NaN coordinate on second pair");
    if (grad[0] != 7.0 || grad[3] != 0.0)
      return fail("pairGradient mutated pair 0 grad despite pair 1 NaN failure");
    if (pairGradientFlat(twoPairs, xLateNan, upd, grad, 0.5))
      return fail("pairGradientFlat accepted NaN coordinate on second pair");
    if (grad[0] != 7.0 || grad[3] != 0.0)
      return fail("pairGradientFlat mutated pair 0 grad despite pair 1 NaN failure");

    // Overflowing grad accumulation on pair 1 must roll back pair 0.
    double ovfGrad[12] = {7.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                          std::numeric_limits<double>::max(), 0.0, 0.0, 0.0, 0.0, 0.0};
    const float xPush[12] = {0.f, 0.f, 0.f,  3.f, 0.f, 0.f,  3.f, 0.f, 0.f,  0.f, 0.f, 0.f};
    if (pairGradient(twoPairs, xPush, upd, ovfGrad, 1e308))
      return fail("pairGradient accepted overflowing grad accumulation");
    if (ovfGrad[0] != 7.0 || ovfGrad[3] != 0.0)
      return fail("pairGradient mutated grad on overflow failure");
    if (pairGradientFlat(twoPairs, xPush, upd, ovfGrad, 1e308))
      return fail("pairGradientFlat accepted overflowing grad accumulation");
    if (ovfGrad[0] != 7.0 || ovfGrad[3] != 0.0)
      return fail("pairGradientFlat mutated grad on overflow failure");

    // Two updates of the same endpoints precede a late overflow. A forward
    // rollback would leave the first update visible. Include both directions.
    const std::vector<PairBound> repeated = {
      {0, 1, 1, 1.0, 2.0}, {1, 0, 1, 1.0, 2.0}, {2, 3, 1, 1.0, 2.0}};
    for (auto fn : {pairGradient, pairGradientFlat}) {
      double before[12] = {7.0, -0.0, 4.0, -8.0, 6.0, 9.0,
                           std::numeric_limits<double>::max(), 2.0, 3.0, 4.0, 5.0, 6.0};
      double actual[12];
      std::copy(before, before + 12, actual);
      if (fn(repeated, xPush, upd, actual, 5e307))
        return fail("pair gradient accepted repeated-endpoint overflow");
      for (int c = 0; c < 12; ++c)
        if (actual[c] != before[c] || std::signbit(actual[c]) != std::signbit(before[c]))
          return fail("pair gradient did not roll back repeated endpoints in reverse");

      // Preserve the original update values even when the destination aliases them.
      double separate[12] = {}, shared[12] = {};
      if (!fn(repeated, xPush, upd, separate, 0.5) || !fn(repeated, xPush, shared, shared, 0.5))
        return fail("pair gradient rejected finite repeated endpoints");
      for (int c = 0; c < 12; ++c)
        if (separate[c] != shared[c]) return fail("pair gradient reused a changed update");
    }
  }

  // 3. planarGradient: null checks, negative atom index, non-finite buffer/weight/coords,
  //    and transactional rollback across its two impropers.
  {
    const float twisted[18] = {
      +0.918414f, -1.150049f, +0.188144f,
      -1.015496f, +0.976308f, -0.097019f,
      -1.668994f, -1.284370f, -0.389346f,
      +2.835350f, +0.101604f, -0.158684f,
      +1.973421f, +0.849379f, -0.474818f,
      +1.924140f, -0.933125f, -0.107349f,
    };
    const int six[6] = {0, 1, 2, 3, 4, 5};
    const int badSix[6] = {0, 1, 2, 3, -1, 5};
    const double upd[18] = {};
    double grad[18] = {};
    grad[0] = 3.5;

    if (planarGradient(nullptr, twisted, upd, 0.2618, 1.0, grad) != -1 ||
        planarGradient(six, nullptr, upd, 0.2618, 1.0, grad) != -1 ||
        planarGradient(six, twisted, nullptr, 0.2618, 1.0, grad) != -1 ||
        planarGradient(six, twisted, upd, 0.2618, 1.0, nullptr) != -1)
      return fail("planarGradient accepted null pointer");
    if (planarGradient(badSix, twisted, upd, 0.2618, 1.0, grad) != -1)
      return fail("planarGradient accepted negative atom index");
    if (planarGradient(six, twisted, upd, nan, 1.0, grad) != -1 ||
        planarGradient(six, twisted, upd, inf, 1.0, grad) != -1)
      return fail("planarGradient accepted non-finite buffer");
    if (planarGradient(six, twisted, upd, 0.2618, nan, grad) != -1 ||
        planarGradient(six, twisted, upd, 0.2618, inf, grad) != -1)
      return fail("planarGradient accepted non-finite weight");
    if (grad[0] != 3.5)
      return fail("planarGradient mutated grad on validation failure");

    // NaN on atom 4 (only used by improper 1, after improper 0 would fire) must fail without
    // mutating grad from improper 0.
    float lateNan[18];
    for (int i = 0; i < 18; ++i) lateNan[i] = twisted[i];
    lateNan[4 * 3] = static_cast<float>(nan);
    if (planarGradient(six, lateNan, upd, 0.2618, 1.0, grad) != -1)
      return fail("planarGradient accepted NaN coordinate on second improper");
    if (grad[0] != 3.5 || grad[3] != 0.0)
      return fail("planarGradient mutated grad from improper 0 despite improper 1 NaN");
  }

  std::printf("PASS pxproject_dihedral_pairgrad_test\n");
  return 0;
}
