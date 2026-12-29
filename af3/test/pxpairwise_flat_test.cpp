// Boltz-2's PoseBustersPotential over the component distance bounds: the buffers it applies to each
// class of pair, and its flat-bottom derivative.
//
// Every expected number below came from genuine Boltz-2 2.2.1 run on the same input
// (boltz/model/potentials/potentials.py PoseBustersPotential.compute_args and
// FlatBottomPotential.compute_function), not from re-deriving the formula here.
#include <cstdio>
#include <cmath>
#include <vector>
#include "../src/pxproject.cuh"

using namespace lf::pxproject;

static int fail(const char* what, double got, double want) {
  std::printf("pxpairwise_flat_test: %s got %.9f want %.9f\n", what, got, want);
  return 1;
}

int main() {
  // ---- the buffers, one pair of each class -------------------------------------------------
  // Carbon 1.7, carbon 1.7, nitrogen 1.6, oxygen 1.55 (Boltz's const.vdw_radii), so the cutoffs
  // 0.35 + the pair's mean radius are 2.05, 2.00, 1.975 and 2.00.
  const int i4[4] = {0, 0, 0, 1}, j4[4] = {1, 2, 3, 2};
  const double rad[4] = {1.7, 1.7, 1.6, 1.55};
  const double lb[4] = {1.30, 2.30, 3.00, 1.45};
  const double ub[4] = {1.60, 2.90, 4.00, 1.75};
  const int bond[4] = {1, 0, 0, 1}, angle[4] = {0, 1, 0, 1};
  const double wantLo[4] = {1.137499928, 2.012500048, 2.699999809, 1.268750072};
  const double wantUp[4] = {1.800000072, 3.262500048, INFINITY,    1.968750000};

  std::vector<PairBound> four;
  for (int k = 0; k < 4; ++k) {
    const double limit = 0.35 + 0.5 * (rad[i4[k]] + rad[j4[k]]);
    // the shipped parameters: get_potentials(), physical_guidance_update=True
    const PairBound p = pairBound(i4[k], j4[k], lb[k], ub[k], bond[k] != 0, angle[k] != 0, (float)limit,
                                  0.125, 0.125, 0.10);
    if (std::fabs(p.lower - wantLo[k]) > 1e-6) return fail("lower", p.lower, wantLo[k]);
    if (std::isfinite(wantUp[k])) {
      if (std::fabs(p.upper - wantUp[k]) > 1e-6) return fail("upper", p.upper, wantUp[k]);
    } else if (std::isfinite(p.upper)) {
      return fail("upper should be unbounded", p.upper, wantUp[k]);
    }
    four.push_back(p);
  }

  // ---- the derivative, including the interval the VDW clamp inverts ---------------------------
  // Two iodines (1.98 each, cutoff 2.33) bonded, with a lower bound already above that cutoff:
  // Boltz clamps the upper bound down past the lower one and the interval crosses. A distance
  // inside the inversion is below the lower bound and above the upper one at once, and Boltz
  // writes the two branches as separate statements with the positive one last, so +1 stands.
  const double lo = 2.6250, hi = 2.4500;
  const double at[6]   = {2.00, 2.40, 2.50, 2.62, 3.00, 4.00};
  const double want[6] = {+1.0, +1.0, -1.0, -1.0, -1.0, -1.0};   // Boltz's dE/dx of the first atom
  for (int k = 0; k < 6; ++k) {
    const std::vector<PairBound> one{{0, 1, 1, lo, hi}};
    const float x[6] = {0.f, 0.f, 0.f, (float)at[k], 0.f, 0.f};
    std::vector<double> upd(6, 0.0), grad(6, 0.0);
    if (!pairGradientFlat(one, x, upd.data(), grad.data(), 1.0))
      return fail("crossed interval reported non-finite", at[k], 0);
    if (std::fabs(grad[0] - want[k]) > 1e-12) return fail("crossed derivative", grad[0], want[k]);
    if (std::fabs(grad[3] + want[k]) > 1e-12) return fail("crossed derivative, other atom", grad[3], -want[k]);
  }

  // Inside the interval nothing is added, and the force does not grow with the excursion: that is
  // what separates this from the quadratic term Protenix uses over the same pairs.
  {
    const std::vector<PairBound> one{{0, 1, 1, 2.0, 3.0}};
    for (double d : {2.5, 2.0, 3.0}) {
      const float x[6] = {0.f, 0.f, 0.f, (float)d, 0.f, 0.f};
      std::vector<double> upd(6, 0.0), grad(6, 0.0);
      pairGradientFlat(one, x, upd.data(), grad.data(), 1.0);
      if (grad[0] != 0.0) return fail("inside the interval", grad[0], 0.0);
    }
    double far = 0, near = 0;
    for (double d : {3.5, 30.0}) {
      const float x[6] = {0.f, 0.f, 0.f, (float)d, 0.f, 0.f};
      std::vector<double> upd(6, 0.0), grad(6, 0.0);
      pairGradientFlat(one, x, upd.data(), grad.data(), 1.0);
      (d > 10 ? far : near) = grad[0];
    }
    if (std::fabs(far - near) > 1e-12) return fail("force grew with the excursion", far, near);
  }

  // The weight scales it, as the sampler applies the model's 0.01.
  {
    const std::vector<PairBound> one{{0, 1, 1, 2.0, 3.0}};
    const float x[6] = {0.f, 0.f, 0.f, 4.f, 0.f, 0.f};
    std::vector<double> upd(6, 0.0), g1(6, 0.0), g2(6, 0.0);
    pairGradientFlat(one, x, upd.data(), g1.data(), 1.0);
    pairGradientFlat(one, x, upd.data(), g2.data(), 0.01);
    if (std::fabs(g2[0] - 0.01 * g1[0]) > 1e-15) return fail("weight", g2[0], 0.01 * g1[0]);
  }

  std::printf("pxpairwise_flat_test: ok\n");
  return 0;
}
