// Standalone pure-CPU regression tests for:
//   1. grad/rf3sym.h (rf3sym::residues): short exists mask batched vs sequential parity
//   2. grad/of3loss.h (of3::weightedAlign): mixed-scale and extreme-scale alignment / centroid stability
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "of3loss.h"
#include "rf3sym.h"

static bool testRf3SymShortExists() {
  // 1a. Two groups sharing slot 3 >= exists.size() (no ragged row) must not be batched together.
  {
    const std::vector<std::vector<int>> a = {{1, 3}, {3, 1}};
    const std::vector<std::vector<int>> b = {{2, 3}, {3, 2}};
    const std::vector<std::vector<std::vector<int>>> gs = {a, b};
    const std::vector<char> shortExists = {1, 1, 1};
    const std::vector<double> x = {0, 0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0};
    std::vector<double> xtBatch = {0, 0, 0, 3, 0, 0, 2, 0, 0, 1, 0, 0};
    std::vector<double> gmBatch = {1, 1, 1, 1};
    std::vector<double> xtSeq = xtBatch;
    std::vector<double> gmSeq = gmBatch;
    rf3sym::residues(gs, shortExists, x, xtBatch, gmBatch);
    rf3sym::residues({a}, shortExists, x, xtSeq, gmSeq);
    rf3sym::residues({b}, shortExists, x, xtSeq, gmSeq);
    if (xtBatch != xtSeq || gmBatch != gmSeq ||
        xtBatch[3] != 1.0 || xtBatch[6] != 3.0 || xtBatch[9] != 2.0) {
      std::fprintf(stderr,
                   "FAIL rf3sym_short_exists (1a): got=(%g,%g,%g) seq=(%g,%g,%g)\n",
                   xtBatch[3], xtBatch[6], xtBatch[9], xtSeq[3], xtSeq[6], xtSeq[9]);
      return false;
    }
  }

  // 1b. Same scenario with ragged candidate row {1} (matches review witness).
  {
    const std::vector<std::vector<int>> a = {{1, 3}, {3, 1}};
    const std::vector<std::vector<int>> b = {{2, 3}, {3, 2}, {1}};
    const std::vector<std::vector<std::vector<int>>> gs = {a, b};
    const std::vector<char> shortExists = {1, 1, 1};
    const std::vector<double> x = {0, 0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0};
    std::vector<double> xtBatch = {0, 0, 0, 3, 0, 0, 2, 0, 0, 1, 0, 0};
    std::vector<double> gmBatch = {1, 1, 1, 1};
    std::vector<double> xtSeq = xtBatch;
    std::vector<double> gmSeq = gmBatch;
    rf3sym::residues(gs, shortExists, x, xtBatch, gmBatch);
    rf3sym::residues({a}, shortExists, x, xtSeq, gmSeq);
    rf3sym::residues({b}, shortExists, x, xtSeq, gmSeq);
    if (xtBatch != xtSeq || gmBatch != gmSeq ||
        xtBatch[3] != 1.0 || xtBatch[6] != 3.0 || xtBatch[9] != 2.0) {
      std::fprintf(stderr,
                   "FAIL rf3sym_short_exists (1b): got=(%g,%g,%g) seq=(%g,%g,%g)\n",
                   xtBatch[3], xtBatch[6], xtBatch[9], xtSeq[3], xtSeq[6], xtSeq[9]);
      return false;
    }
  }

  // 1c. Overlap on slot 4 >= exists.size()=3 with mask mutation (gm[4]=0 -> swapped into slot 1).
  {
    const std::vector<std::vector<int>> a = {{1, 4}, {4, 1}};
    const std::vector<std::vector<int>> b = {{2, 4}, {4, 2}};
    const std::vector<std::vector<std::vector<int>>> gs = {a, b};
    const std::vector<char> shortExists = {1, 1, 1};
    const std::vector<double> x = {0, 0, 0, 1, 0, 0, 4, 0, 0, 10, 0, 0, 2, 0, 0};
    std::vector<double> xtBatch = {0, 0, 0, 4, 0, 0, 2, 0, 0, 10, 0, 0, 1, 0, 0};
    std::vector<double> gmBatch = {1, 1, 1, 1, 1};
    std::vector<double> xtSeq = xtBatch;
    std::vector<double> gmSeq = gmBatch;
    rf3sym::residues(gs, shortExists, x, xtBatch, gmBatch);
    rf3sym::residues({a}, shortExists, x, xtSeq, gmSeq);
    rf3sym::residues({b}, shortExists, x, xtSeq, gmSeq);
    if (xtBatch != xtSeq || gmBatch != gmSeq) {
      std::fprintf(stderr,
                   "FAIL rf3sym_short_exists (1c): got=(%g,%g,%g) seq=(%g,%g,%g)\n",
                   xtBatch[3], xtBatch[6], xtBatch[12], xtSeq[3], xtSeq[6], xtSeq[12]);
      return false;
    }
  }
  return true;
}

static bool testOf3WeightedAlignMixedScale() {
  // 90 deg rotation around Z: (x, y, z) -> (-y, x, z).
  const double Rtrue[3][3] = {
      {0.0, -1.0, 0.0},
      {1.0,  0.0, 0.0},
      {0.0,  0.0, 1.0},
  };
  const std::vector<double> base = {
      1.0, 0.0, 0.0,
      0.0, 2.0, 0.0,
      0.0, 0.0, 3.0,
     -1.0, -1.0, -1.0,
  };
  const std::vector<double> w = {1.0, 5.0, 10.0, 2.0};

  // 2a. Uniform extreme scales (1e-160, 1e-8, 1.0, 1e160).
  for (double sc : {1e-160, 1e-8, 1.0, 1e160}) {
    std::vector<double> a(base.size()), b(base.size());
    for (size_t i = 0; i < 4; ++i) {
      const double ax = base[i * 3 + 0] * sc;
      const double ay = base[i * 3 + 1] * sc;
      const double az = base[i * 3 + 2] * sc;
      a[i * 3 + 0] = ax; a[i * 3 + 1] = ay; a[i * 3 + 2] = az;
      b[i * 3 + 0] = Rtrue[0][0] * ax + Rtrue[0][1] * ay + Rtrue[0][2] * az;
      b[i * 3 + 1] = Rtrue[1][0] * ax + Rtrue[1][1] * ay + Rtrue[1][2] * az;
      b[i * 3 + 2] = Rtrue[2][0] * ax + Rtrue[2][1] * ay + Rtrue[2][2] * az;
    }
    double R[3][3] = {{0}}, t[3] = {0};
    of3::weightedAlign(a, b, w, R, t);
    double maxErr = 0.0;
    for (int p = 0; p < 3; ++p) {
      if (!std::isfinite(t[p])) {
        std::fprintf(stderr, "FAIL of3_weighted_align_mixed (uniform sc=%g): non-finite t[%d]=%g\n", sc, p, t[p]);
        return false;
      }
      for (int q = 0; q < 3; ++q) {
        if (!std::isfinite(R[p][q])) {
          std::fprintf(stderr, "FAIL of3_weighted_align_mixed (uniform sc=%g): non-finite R[%d][%d]=%g\n", sc, p, q, R[p][q]);
          return false;
        }
        maxErr = std::max(maxErr, std::fabs(R[p][q] - Rtrue[p][q]));
      }
    }
    if (maxErr > 1e-11) {
      std::fprintf(stderr, "FAIL of3_weighted_align_mixed (uniform sc=%g): maxErr=%.3e R[1][0]=%.6g\n",
                   sc, maxErr, R[1][0]);
      return false;
    }
  }

  // 2b. Mixed-scale: 4 high-weight (u=2^520) XY atoms at +-2^-20 rotated 90 deg + 2 tiny-weight (v=2^-580) Z outliers at +-2^530.
  {
    const double s = std::ldexp(1.0, -20);
    const double h = std::ldexp(1.0, 530);
    const double u = std::ldexp(1.0, 520);
    const double v = std::ldexp(1.0, -580);
    const std::vector<double> p = {
        s, 0.0, 0.0,
       -s, 0.0, 0.0,
        0.0, s, 0.0,
        0.0, -s, 0.0,
        0.0, 0.0, h,
        0.0, 0.0, -h,
    };
    std::vector<double> q = p;
    for (size_t i = 0; i < p.size(); i += 3) { q[i] = -p[i + 1]; q[i + 1] = p[i]; }
    double R[3][3] = {{0}}, t[3] = {0};
    of3::weightedAlign(p, q, {u, u, u, u, v, v}, R, t);
    double maxErr = 0.0;
    for (int r = 0; r < 3; ++r) {
      if (!std::isfinite(t[r])) {
        std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2b): non-finite t[%d]=%g\n", r, t[r]);
        return false;
      }
      for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(R[r][c])) {
          std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2b): non-finite R[%d][%d]=%g\n", r, c, R[r][c]);
          return false;
        }
        maxErr = std::max(maxErr, std::fabs(R[r][c] - Rtrue[r][c]));
      }
    }
    if (maxErr > 1e-11) {
      std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2b): maxErr=%.3e R[1][0]=%.6g\n", maxErr, R[1][0]);
      return false;
    }

    // 2c. Centroid overflow: all six weights at u=2^520 with z=+-h=2^530 (w*z = 2^1050 > DBL_MAX).
    of3::weightedAlign(p, p, std::vector<double>(6, u), R, t);
    for (int r = 0; r < 3; ++r) {
      if (!std::isfinite(t[r])) {
        std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2c centroid overflow): non-finite t[%d]=%g\n", r, t[r]);
        return false;
      }
      for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(R[r][c]) || std::fabs(R[r][c] - (r == c ? 1.0 : 0.0)) > 1e-11) {
          std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2c centroid overflow): R[%d][%d]=%g\n", r, c, R[r][c]);
          return false;
        }
      }
    }
  }

  // 2d. Extreme mixed-scale with shifted centroid: u=2^1000 at x~2^-296 +- 2^-300 (u*s^2 = 2^400)
  //     + subnormal-weight outlier v=2^-1070 at z=+-2^735 (v*h^2 = 2^400, s/h = 2^-1035).
  {
    const double s = std::ldexp(1.0, -300);
    const double shift = std::ldexp(1.0, -296);
    const double h = std::ldexp(1.0, 735);
    const double u = std::ldexp(1.0, 1000);
    const double v = std::ldexp(1.0, -1070);
    const std::vector<double> a = {
        shift + s, 0.0, 0.0,
        shift - s, 0.0, 0.0,
        shift, s, 0.0,
        shift, -s, 0.0,
        0.0, 0.0, h,
        0.0, 0.0, -h,
    };
    std::vector<double> b(a.size());
    for (size_t i = 0; i < a.size(); i += 3) {
      b[i + 0] = -a[i + 1];
      b[i + 1] = a[i + 0];
      b[i + 2] = a[i + 2];
    }
    double R[3][3] = {{0}}, t[3] = {0};
    of3::weightedAlign(a, b, {u, u, u, u, v, v}, R, t);
    double maxErr = 0.0;
    for (int r = 0; r < 3; ++r) {
      if (!std::isfinite(t[r])) {
        std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2d): non-finite t[%d]=%g\n", r, t[r]);
        return false;
      }
      for (int c = 0; c < 3; ++c) {
        maxErr = std::max(maxErr, std::fabs(R[r][c] - Rtrue[r][c]));
      }
    }
    if (maxErr > 1e-11 || std::fabs(t[0]) > shift * 1e-9 || std::fabs(t[1]) > shift * 1e-9) {
      std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2d): maxErr=%.3e t=(%.3e,%.3e,%.3e)\n",
                   maxErr, t[0], t[1], t[2]);
      return false;
    }
  }

  // 2e. Degenerate zero-origin, zero-weight, and non-finite weight inputs cleanly return identity R and finite t.
  {
    const std::vector<double> a0 = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const std::vector<double> b0 = {4.0, 6.0, 8.0, 4.0, 6.0, 8.0};
    double R[3][3] = {{0}}, t[3] = {0};
    of3::weightedAlign(a0, b0, {1.0, 1.0}, R, t);
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q)
        if (R[p][q] != (p == q ? 1.0 : 0.0)) return false;
    if (!(std::fabs(t[0] - 4.0) < 1e-6 && std::fabs(t[1] - 6.0) < 1e-6 && std::fabs(t[2] - 8.0) < 1e-6))
      return false;

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    of3::weightedAlign(b0, b0, {0.0, 0.0}, R, t);
    for (int p = 0; p < 3; ++p)
      if (t[p] != 0.0 || R[p][p] != 1.0) return false;
    of3::weightedAlign(b0, b0, {inf, nan}, R, t);
    for (int p = 0; p < 3; ++p)
      if (t[p] != 0.0 || R[p][p] != 1.0) return false;
  }

  // 2f. Centroid ldexp rounding overflow at DBL_MAX (N = 1000, w = 1e20):
  //     running sum caScaled[0] can round up to denomScaled so ldexp(1.0, 1024) == +Inf.
  {
    constexpr size_t N = 1000;
    const double dmax = std::numeric_limits<double>::max();
    std::vector<double> aMax(N * 3, 0.0), bZero(N * 3, 0.0);
    for (size_t i = 0; i < N; ++i) aMax[i * 3] = dmax;
    const std::vector<double> wBig(N, 1e20);

    // Identical DBL_MAX clouds: exact finite t = (0, 0, 0) and R = I.
    double R[3][3] = {{0}}, t[3] = {0};
    of3::weightedAlign(aMax, aMax, wBig, R, t);
    for (int p = 0; p < 3; ++p) {
      if (!std::isfinite(t[p]) || t[p] != 0.0) {
        std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2f identical DBL_MAX): t[%d]=%g\n", p, t[p]);
        return false;
      }
      for (int q = 0; q < 3; ++q) {
        if (!std::isfinite(R[p][q]) || R[p][q] != (p == q ? 1.0 : 0.0)) {
          std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2f identical DBL_MAX): R[%d][%d]=%g\n", p, q, R[p][q]);
          return false;
        }
      }
    }

    // DBL_MAX cloud onto zero cloud: finite t = (-DBL_MAX, 0, 0) and R = I (0 NaN/Inf).
    of3::weightedAlign(aMax, bZero, wBig, R, t);
    for (int p = 0; p < 3; ++p) {
      if (!std::isfinite(t[p])) {
        std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2f DBL_MAX->0): non-finite t[%d]=%g\n", p, t[p]);
        return false;
      }
      for (int q = 0; q < 3; ++q) {
        if (!std::isfinite(R[p][q]) || R[p][q] != (p == q ? 1.0 : 0.0)) {
          std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2f DBL_MAX->0): R[%d][%d]=%g\n", p, q, R[p][q]);
          return false;
        }
      }
    }
    if (t[0] != -dmax || t[1] != 0.0 || t[2] != 0.0) {
      std::fprintf(stderr, "FAIL of3_weighted_align_mixed (2f DBL_MAX->0): t=(%g,%g,%g)\n", t[0], t[1], t[2]);
      return false;
    }
  }

  // 2g. Six centred offsets, rotated by (cos, sin) = (3/5, 4/5). The first
  // subtraction for t[0] reaches 284.8*u before cancellation, but t[0] is 208*u.
  {
    const double u = std::ldexp(1.0, 1016);
    std::vector<double> a, b;
    for (int axis = 0; axis < 3; ++axis) for (int sign = -1; sign <= 1; sign += 2) {
      const int x = axis == 0 ? sign : 0, y = axis == 1 ? sign : 0, z = axis == 2 ? sign : 0;
      a.insert(a.end(), {(-128 + 5*x)*u, (-96 + 5*y)*u, 5*z*u});
      b.insert(b.end(), {(208 + 3*x - 4*y)*u, (4*x + 3*y)*u, 5*z*u});
    }
    double R[3][3] = {}, t[3] = {};
    of3::weightedAlign(a, b, std::vector<double>(6, std::ldexp(1.0, 30)), R, t);
    const double want[3] = {208, 160, 0};
    for (int p = 0; p < 3; ++p) {
      if (!std::isfinite(t[p]) || std::fabs(t[p] / u - want[p]) > 1e-10) {
        std::fprintf(stderr, "FAIL translation after cancellation (2g) t[%d]/u=%g\n", p, t[p] / u);
        return false;
      }
    }
  }

  return true;
}

int main(int argc, char** argv) {
  const std::string which = argc > 1 ? argv[1] : "all";
  int failed = 0;
  bool ran = false;
  if (which == "all" || which == "rf3sym_short_exists") {
    ran = true;
    if (!testRf3SymShortExists()) ++failed;
  }
  if (which == "all" || which == "of3_weighted_align_mixed") {
    ran = true;
    if (!testOf3WeightedAlignMixedScale()) ++failed;
  }
  if (!ran) {
    std::fprintf(stderr, "Unknown case: %s\n", which.c_str());
    return 2;
  }
  if (failed) return 1;
  std::printf("PASS grad_short_exists_mixed_scale_test (%s)\n", which.c_str());
  return 0;
}
