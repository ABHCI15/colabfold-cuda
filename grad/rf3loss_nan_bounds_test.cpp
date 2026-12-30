// Standalone ASan/UBSan regression test for grad/rf3loss.h:
// 1) Non-finite xt/x exclusion (preventing NaN-to-bin-0 corruption) in distogramLoss & pdeLoss
// 2) Short x/xt/gm/exists buffer clamping in distogramLoss, pdeLoss, plddtLoss, resolvedLoss
// 3) Generic non-float/non-double numeric logit instantiation (int32_t) in crossEntropyFast.
// Build:
//   g++ -std=c++17 -O2 -march=native -pthread -Wall -Wextra -Igrad grad/rf3loss_nan_bounds_test.cpp -o /tmp/rf3loss_nan_bounds_test && /tmp/rf3loss_nan_bounds_test
//   g++ -std=c++17 -O1 -g -pthread -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Igrad grad/rf3loss_nan_bounds_test.cpp -o /tmp/rf3loss_nan_bounds_asan && /tmp/rf3loss_nan_bounds_asan
#include "rf3loss.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

of3::Layout makeTwoTokenLayout() {
  of3::Layout L;
  L.n = 2;
  L.dense = 1;
  L.start = {0, 1};
  L.rep = {0, 1};
  L.protein = {1, 1};
  L.dna = {0, 0};
  L.rna = {0, 0};
  L.ligand = {0, 0};
  L.asym = {0, 0};
  L.exists = {1, 1};
  return L;
}

}  // namespace

int main() {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();

  // 1. distogramLoss: token 1 has NaN/Inf in xt -> only (0,0) may contribute; pair grads with token 1 must be 0.
  for (double bad : {qnan, pinf}) {
    const of3::Layout L = makeTwoTokenLayout();
    std::vector<double> xt = {0.0, 0.0, 0.0, bad, 0.0, 0.0};
    std::vector<double> gm = {1.0, 1.0};
    std::vector<float> logits(2 * 2 * 65, 0.0f);
    std::vector<double> grad(logits.size(), 0.0);
    const double loss = rf3::distogramLoss(L, xt, gm, logits.data(), 65, 1.0, grad.data());
    const double expect = std::log(65.0) / (1.0 + 1e-4);
    assert(std::fabs(loss - expect) < 1e-12);
    // Pairs (0,1), (1,0), (1,1) must have strictly zero gradient.
    for (size_t idx = 65; idx < grad.size(); ++idx) assert(grad[idx] == 0.0);
  }

  // 2. pdeLoss: token 1 has NaN in x or xt -> only (0,0) contributes.
  for (int which = 0; which < 2; ++which) {
    const of3::Layout L = makeTwoTokenLayout();
    std::vector<double> x = {0.0, 0.0, 0.0, which == 0 ? qnan : 5.0, 0.0, 0.0};
    std::vector<double> xt = {0.0, 0.0, 0.0, which == 1 ? pinf : 5.0, 0.0, 0.0};
    std::vector<double> gm = {1.0, 1.0};
    std::vector<float> logits(2 * 2 * 64, 0.0f);
    std::vector<double> grad(logits.size(), 0.0);
    const double loss = rf3::pdeLoss(L, x, xt, gm, logits.data(), 64, 1.0, grad.data());
    const double expect = std::log(64.0) / (1.0 + 1e-6);
    assert(std::fabs(loss - expect) < 1e-12);
    for (size_t idx = 64; idx < grad.size(); ++idx) assert(grad[idx] == 0.0);
  }

  // 3. Truncated buffers across distogramLoss, pdeLoss, plddtLoss, resolvedLoss must not OOB-read.
  {
    const of3::Layout L = makeTwoTokenLayout();
    std::vector<double> xShort = {0.0, 0.0, 0.0};
    std::vector<double> xtShort = {0.0, 0.0, 0.0};
    std::vector<double> gmShort = {1.0};
    std::vector<float> dgLg(2 * 2 * 65, 0.0f);
    std::vector<float> pdeLg(2 * 2 * 64, 0.0f);
    std::vector<float> plLg(2 * 50, 0.0f);
    std::vector<float> resLg(2 * 2, 0.0f);
    (void)rf3::distogramLoss(L, xtShort, gmShort, dgLg.data(), 65, 1.0, nullptr);
    (void)rf3::pdeLoss(L, xShort, xtShort, gmShort, pdeLg.data(), 64, 1.0, nullptr);
    (void)rf3::plddtLoss(L, xShort, xtShort, gmShort, plLg.data(), 50, 1.0, nullptr);
    (void)rf3::resolvedLoss(L, gmShort, resLg.data(), 1.0, nullptr);
  }

  // 4. Generic numeric logit type (int32_t) must compile and match of3::crossEntropy bit-for-bit.
  {
    const of3::Layout L = makeTwoTokenLayout();
    std::vector<double> x = {0.0, 0.0, 0.0, 5.0, 0.0, 0.0};
    std::vector<double> xt = {0.0, 0.0, 0.0, 5.0, 0.0, 0.0};
    std::vector<double> gm = {1.0, 1.0};
    std::vector<int32_t> dgI(2 * 2 * 65, 0);
    std::vector<double> dgD(2 * 2 * 65, 0.0);
    for (size_t i = 0; i < dgI.size(); ++i) { dgI[i] = (int32_t)(i % 5) - 2; dgD[i] = (double)dgI[i]; }
    const double lI = rf3::distogramLoss(L, xt, gm, dgI.data(), 65, 1.0, nullptr);
    const double lD = rf3::distogramLoss(L, xt, gm, dgD.data(), 65, 1.0, nullptr);
    assert(std::fabs(lI - lD) < 1e-12);

    std::vector<int32_t> pdeI(2 * 2 * 64, 1);
    std::vector<double> pdeD(2 * 2 * 64, 1.0);
    assert(std::fabs(rf3::pdeLoss(L, x, xt, gm, pdeI.data(), 64, 1.0, nullptr) -
                     rf3::pdeLoss(L, x, xt, gm, pdeD.data(), 64, 1.0, nullptr)) < 1e-12);

    std::vector<int32_t> plI(2 * 50, 0);
    std::vector<double> plD(2 * 50, 0.0);
    assert(std::fabs(rf3::plddtLoss(L, x, xt, gm, plI.data(), 50, 1.0, nullptr) -
                     rf3::plddtLoss(L, x, xt, gm, plD.data(), 50, 1.0, nullptr)) < 1e-12);
  }

  std::printf("PASS rf3loss_nan_bounds_test\n");
  return 0;
}
