// Regression cases for large finite coordinates and scaled frame norms.
#include "rf3loss.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  // A unit transverse component must survive the common 1e200 scale.
  {
    const double a[] = {1e200, 1.0, 0.0}, origin[] = {0.0, 0.0, 0.0}, b[] = {1e200, 0.0, 0.0};
    double frame[3][3];
    rf3::rigidFrom3(a, origin, b, frame);
    if (!(std::fabs(frame[2][2] - 1.0 / (1.0 + 1e-4)) < 1e-12))
      throw std::runtime_error("scaled orthogonal norm underflowed");
  }

  // 1. pdeLoss on finite large coords (1e200 vs 2e200) must score bin 63, NOT bin 0 (Inf-Inf=NaN)
  {
    of3::Layout L;
    L.n = 2; L.dense = 1;
    L.start = {0, 1}; L.atomized = {1, 1}; L.protein = {0, 0}; L.exists = {1, 1};
    L.dna = {0, 0}; L.rna = {0, 0}; L.ligand = {1, 1}; L.asym = {0, 0};
    L.rep = {0, 1}; L.lddtRep = {0, 1}; L.frame = {{0, 0, 0}, {1, 1, 1}};
    std::vector<double> xt = {0.0, 0.0, 0.0, 1e200, 0.0, 0.0};
    std::vector<double> x  = {0.0, 0.0, 0.0, 2e200, 0.0, 0.0};
    std::vector<double> gm = {1.0, 1.0};
    // Make logits strongly favor bin 0 on off-diagonal pairs (0,1) and (1,0):
    // if bin==0, loss is near 0; if bin==63, loss is ~10.0.
    std::vector<float> logits(2 * 2 * 64, 0.0f);
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
      logits[(i * 2 + j) * 64 + 0] = 10.0f;
    }
    std::vector<double> g(logits.size(), 0.0);
    const double loss = rf3::pdeLoss(L, x, xt, gm, logits.data(), 64, 1.0, g.data());
    // Pairs (0,0) and (1,1) have err=0 (bin 0, loss ~0); pairs (0,1) and (1,0) have err=1e200 (bin 63, loss ~10).
    // Mean loss must be ~5.0, NOT ~0.0!
    if (!(loss > 4.0)) throw std::runtime_error("pdeLoss silently mapped 1e200 distance error to bin 0");
    // Off-diagonal grad at bin 63 must be negative (true bin!)
    if (!(g[(0 * 2 + 1) * 64 + 63] < -0.1)) throw std::runtime_error("pdeLoss grad did not target bin 63");
  }
  // 2. paeLoss on finite large coords (1e200) must also hit bin 63, not NaN -> bin 0
  {
    rf3::Frames F;
    F.f = {{0, 1, 2}, {3, 4, 5}};
    F.has = {1, 1};
    F.ca = {1, 4};
    std::vector<double> xt = {0, 1e200, 0,  0, 0, 0,  1e200, 0, 0,  1e200, 1e200, 0,  1e200, 0, 0,  2e200, 0, 0};
    std::vector<double> x  = {0, 1e200, 0,  0, 0, 0,  1e200, 0, 0,  2e200, 1e200, 0,  2e200, 0, 0,  3e200, 0, 0};
    std::vector<double> gm(6, 1.0);
    std::vector<float> logits(2 * 2 * 64, 0.0f);
    for (int p = 0; p < 4; ++p) logits[p * 64 + 0] = 10.0f;
    std::vector<double> g(logits.size(), 0.0);
    const double loss = rf3::paeLoss(F, 2, x, xt, gm, logits.data(), 64, 1.0, g.data());
    if (!(loss > 4.0)) throw std::runtime_error("paeLoss silently mapped 1e200 frame error to bin 0");
  }
  std::puts("rf3loss_scale_test: ok");
  return 0;
}
