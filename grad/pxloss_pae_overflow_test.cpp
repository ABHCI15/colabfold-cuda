// Standalone CPU regression for finite-coordinate frame overflow and NaN PAE error binning
// in grad/pxloss.h (Of3FrameBasis::isFinite and px::paeLoss).
#include <cmath>
#include <cstdio>
#include <vector>
#include "pxloss.h"

int main() {
  bool ok = true;
  const int K = 64;

  // 1. Finite frame coordinates whose edge vector overflows double (+/-1e308) produce
  //    NaN basis vectors in Of3FrameBasis::make. That frame must be excluded rather than
  //    mapping every target pair to bin 0.
  {
    px::Frames F;
    F.has = {1, 0};
    F.f = {{0, 1, 2}, {-1, -1, -1}};
    F.centre = {1, 3};
    std::vector<double> x = {
        1e308, 0.0, 0.0,
        -1e308, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 2.0,
    };
    std::vector<double> xt = {
        0.0, 1.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 0.0, 2.0,
    };
    std::vector<double> gm(4, 1.0);
    std::vector<double> logits((size_t)4 * K, 0.0);
    std::vector<double> g((size_t)4 * K, 0.0);

    const double loss = px::paeLoss(F, 2, x, xt, gm, logits.data(), K, 1.0, g.data());
    bool zeroGrad = true;
    for (double v : g) zeroGrad &= (v == 0.0);
    if (loss != 0.0 || !zeroGrad) {
      std::fprintf(stderr, "FAIL overflowed frame basis: loss=%.12g g0=%.12g\n", loss, g[0]);
      ok = false;
    }
  }

  // 2. Finite orthonormal frame + finite target whose difference overflows double (+/-1e308)
  //    produces NaN inside apply() (0 * Inf). That pair must be excluded rather than binned to 0,
  //    while the well-conditioned pair (0, 0) still contributes cleanly.
  {
    px::Frames F;
    F.has = {1, 0};
    F.f = {{0, 1, 2}, {-1, -1, -1}};
    F.centre = {1, 3};
    std::vector<double> x = {
        -1e308, 1.0, 0.0,
        -1e308, 0.0, 0.0,
        -1e308 + 1e292, 0.0, 0.0,
        1e308, 0.0, 0.0,
    };
    // Make frame 0 cleanly finite around (-1e308, 0, 0) using exact representable offsets.
    x = {
        -1e308, 1e293, 0.0,
        -1e308, 0.0, 0.0,
        -1e308 + 1e293, 0.0, 0.0,
        1e308, 0.0, 0.0,
    };
    std::vector<double> xt = {
        0.0, 1.0, 0.0,
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 0.0, 2.0,
    };
    std::vector<double> gm(4, 1.0);
    std::vector<double> logits((size_t)4 * K, 0.0);
    std::vector<double> g((size_t)4 * K, 0.0);

    // Frame 0 basis in x has e1/e2/e3 finite? Verify explicitly; if x frame overflows, test stays valid,
    // so place frame 0 cleanly at (-1e308, 0, 0) with unit basis via a small shift? No, 1e293^2 overflows double.
    // Instead put frame 0 at (-1e308, 0, 0)? Wait: w1^2 overflows if |w1| > 1.34e154.
    // Put frame 0 at (-1e308, 0, 0) with atoms at (-1e308, 1, 0) and (-1e308, 0, 1) -> w1=(0,1,0), w2=(0,0,1)!
    x = {
        -1e308, 1.0, 0.0,
        -1e308, 0.0, 0.0,
        -1e308, 0.0, 1.0,
        1e308, 0.0, 0.0,
    };
    xt = {
        0.0, 1.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 2.0,
    };
    const auto bp = px::detail::Of3FrameBasis::make(x, F.f[0]);
    const auto bt = px::detail::Of3FrameBasis::make(xt, F.f[0]);
    auto basisFinite = [](const px::detail::Of3FrameBasis& B) {
      for (int p = 0; p < 3; ++p)
        if (!std::isfinite(B.e1[p]) || !std::isfinite(B.e2[p]) || !std::isfinite(B.e3[p]) || !std::isfinite(B.o[p]))
          return false;
      return true;
    };
    if (!basisFinite(bp) || !basisFinite(bt)) {
      std::fprintf(stderr, "FAIL test setup: expected finite bases\n");
      return 1;
    }

    const double loss = px::paeLoss(F, 2, x, xt, gm, logits.data(), K, 1.0, g.data());
    // Pair (0,0) has exact error 0 -> bin 0; pair (0,1) has d0=+Inf and e1[0]=0 -> 0*Inf=NaN -> excluded.
    const double den = 1.0 + 1e-6;
    const double wantLoss = std::log((double)K) / den;
    bool pair01Zero = true;
    for (int k = 0; k < K; ++k) pair01Zero &= (g[(size_t)K + k] == 0.0);
    if (!(std::fabs(loss - wantLoss) < 1e-12) || !pair01Zero) {
      std::fprintf(stderr, "FAIL extreme target NaN pair: loss=%.12g want=%.12g pair01_g0=%.12g\n",
                   loss, wantLoss, g[K]);
      ok = false;
    }
  }

  if (!ok) return 1;
  std::puts("PASS pxloss_pae_overflow_test");
  return 0;
}
