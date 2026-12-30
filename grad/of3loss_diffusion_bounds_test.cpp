// Standalone ASan/UBSan regression test for grad/of3loss.h:
// 1) detail::packSlotName4 range guard (ch < 0 || ch > 95) & makeLayout null/overflow guards
// 2) Layout::headRow(i) bounds & negative row validation
// 3) diffusionLoss invalid t/sigmaData/scale/wt guards + undersized dx strong exception guarantee
// 4) distogramLoss, plddtLoss, pdeLoss, paeLoss, resolvedLoss null-logits early return.
#include "of3loss.h"

#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

template <class Ex, class Fn>
void expectThrows(Fn&& fn, const char* msg) {
  try {
    (void)fn();
  } catch (const Ex&) {
    return;
  } catch (...) {
    std::fprintf(stderr, "FAIL (wrong exception type): %s\n", msg);
    ++gFailed;
    return;
  }
  std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
  ++gFailed;
}

void setName(std::vector<int>& names, size_t slot, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[slot * 4 + (size_t)q] = (int)s[q] - 32;
}

}  // namespace

int main() {
  const double nanv = std::numeric_limits<double>::quiet_NaN();
  const double infv = std::numeric_limits<double>::infinity();

  // 1. detail::packSlotName4 range checks & makeLayout out-of-range names / null pointers.
  {
    int len = -99;
    const int validCA[4] = {'C' - 32, 'A' - 32, 0, 0};
    check(of3::detail::packSlotName4(validCA, len) == of3::detail::packLit4("CA") && len == 2,
          "packSlotName4 valid CA");

    const int wrapCA[4] = {256 + ('C' - 32), 'A' - 32, 0, 0};
    check(of3::detail::packSlotName4(wrapCA, len) == 0u && len == -1,
          "packSlotName4 rejects ch > 95 (mod-256 wrap)");

    const int ovfCh[4] = {INT_MAX, 0, 0, 0};
    check(of3::detail::packSlotName4(ovfCh, len) == 0u && len == -1,
          "packSlotName4 rejects INT_MAX without signed overflow");

    const int negCh[4] = {-1, 'C' - 32, 'A' - 32, 0};
    check(of3::detail::packSlotName4(negCh, len) == 0u && len == -1,
          "packSlotName4 rejects ch < 0");

    // makeLayout with wrapped/negative/INT_MAX atom names must not falsely match backbone atoms.
    const int n = 1, D = 4;
    std::vector<float> exists = {1.f, 1.f, 1.f, 1.f};
    std::vector<int> badNames(n * D * 4, 0), zeros(n, 0), asym = {0};
    badNames[0 * 4 + 0] = 256 + ('N' - 32);
    badNames[1 * 4 + 0] = 256 + ('C' - 32);
    badNames[1 * 4 + 1] = 'A' - 32;
    badNames[2 * 4 + 0] = -1;
    badNames[2 * 4 + 1] = 'C' - 32;
    badNames[3 * 4 + 0] = INT_MAX;
    const of3::Layout Lbad = of3::makeLayout(n, D, exists.data(), badNames.data(), zeros.data(), zeros.data(),
                                             zeros.data(), nullptr, asym.data(), nullptr);
    check(Lbad.rep[0] == -1 && Lbad.lddtRep[0] == -1 && Lbad.frame[0] == std::array<int, 3>{-1, -1, -1},
          "makeLayout ignores out-of-range wrapped/negative/INT_MAX atom names");

    // makeLayout null pointer guards.
    expectThrows<std::invalid_argument>([&] {
      return of3::makeLayout(1, 2, nullptr, badNames.data(), nullptr, nullptr, nullptr, nullptr, asym.data(), nullptr);
    }, "makeLayout rejects null exists");
    expectThrows<std::invalid_argument>([&] {
      return of3::makeLayout(1, 2, exists.data(), nullptr, nullptr, nullptr, nullptr, nullptr, asym.data(), nullptr);
    }, "makeLayout rejects null names");
    expectThrows<std::invalid_argument>([&] {
      return of3::makeLayout(1, 2, exists.data(), badNames.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }, "makeLayout rejects null asym");

    // Empty layout with null pointers still returns empty Layout cleanly.
    const of3::Layout Lempty = of3::makeLayout(0, 4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    check(Lempty.atoms() == 0 && Lempty.exists.empty(), "makeLayout empty layout allows null pointers");
  }

  // 2. Layout::headRow(i) bounds and negative-row validation.
  {
    of3::Layout L;
    check(L.headRow(5) == 5u, "headRow identity when headRows is empty");

    L.headRows = {3, -1, 7};
    check(L.headRow(0) == 3u && L.headRow(2) == 7u, "headRow valid entries");
    expectThrows<std::out_of_range>([&] { return L.headRow(1); }, "headRow rejects negative row");
    expectThrows<std::out_of_range>([&] { return L.headRow(3); }, "headRow rejects index == size");
    expectThrows<std::out_of_range>([&] { return L.headRow(99); }, "headRow rejects large OOB index");
  }

  // 3. diffusionLoss invalid t / sigmaData / scale / non-finite wt guards & undersized dx strong exception guarantee.
  {
    const int n = 2, D = 4;
    std::vector<float> exists(n * D, 1.0f);
    std::vector<int> names(n * D * 4, 0), zeros(n, 0), asym = {0, 0};
    for (int t = 0; t < n; ++t) {
      setName(names, (size_t)t * D + 0, "N");
      setName(names, (size_t)t * D + 1, "CA");
      setName(names, (size_t)t * D + 2, "C");
      setName(names, (size_t)t * D + 3, "CB");
    }
    const of3::Layout L = of3::makeLayout(n, D, exists.data(), names.data(), zeros.data(), zeros.data(),
                                          zeros.data(), nullptr, asym.data(), nullptr);
    const std::vector<double> x = {
        0.0, 1.4, 0.0,   0.0, 0.0, 0.0,   1.5, 0.0, 0.0,   0.0, 0.0, 1.5,
        4.0, 1.4, 0.0,   4.2, 0.0, 0.0,   5.5, 0.1, 0.0,   4.0, 0.0, 1.7,
    };
    const std::vector<double> xt = {
        0.0, 1.4, 0.0,   0.0, 0.0, 0.0,   1.5, 0.0, 0.0,   0.0, 0.0, 1.5,
        4.0, 1.4, 0.0,   4.0, 0.0, 0.0,   5.5, 0.0, 0.0,   4.0, 0.0, 1.5,
    };
    const std::vector<double> gm(n * D, 1.0);

    // Invalid t, sigmaData, scale, and overflowed wt must return zero Diffusion without NaN or modifying dx.
    struct BadParam { double t, sd, scale; const char* label; };
    const BadParam bads[] = {
        {0.0, 16.0, 1.0, "t == 0"},
        {-1.0, 16.0, 1.0, "t < 0"},
        {nanv, 16.0, 1.0, "t == NaN"},
        {infv, 16.0, 1.0, "t == +Inf"},
        {1.0, 0.0, 1.0, "sigmaData == 0"},
        {1.0, -16.0, 1.0, "sigmaData < 0"},
        {1.0, nanv, 1.0, "sigmaData == NaN"},
        {1.0, infv, 1.0, "sigmaData == +Inf"},
        {1.0, 16.0, nanv, "scale == NaN"},
        {1.0, 16.0, infv, "scale == +Inf"},
        {1e-200, 16.0, 1.0, "wt overflows to +Inf"},
    };
    for (const auto& bp : bads) {
      of3::DiffusionWeights W;
      W.sigmaData = bp.sd;
      std::vector<double> dx(x.size(), 5.0);
      const of3::Diffusion d = of3::diffusionLoss(L, x, xt, gm, bp.t, W, &dx, bp.scale);
      bool ok = (d.mse == 0.0 && d.bond == 0.0 && d.lddt == 0.0 && d.total == 0.0);
      for (double v : dx) ok &= (v == 5.0);
      check(ok, bp.label);
    }

    // Undersized dx must throw std::invalid_argument BEFORE any writes to dx (strong exception guarantee).
    {
      of3::DiffusionWeights W;
      std::vector<double> dxShort(9, 7.0);  // only 3 atoms instead of 8
      expectThrows<std::invalid_argument>([&] {
        return of3::diffusionLoss(L, x, xt, gm, 1.0, W, &dxShort, 1.0);
      }, "diffusionLoss rejects undersized dx");
      bool untouched = true;
      for (double v : dxShort) untouched &= (v == 7.0);
      check(untouched, "diffusionLoss leaves undersized dx untouched on throw");
    }

    // Valid positive control.
    {
      of3::DiffusionWeights W;
      std::vector<double> dx(x.size(), 0.0);
      const of3::Diffusion d = of3::diffusionLoss(L, x, xt, gm, 1.0, W, &dx, 1.0);
      check(std::isfinite(d.mse) && std::isfinite(d.lddt) && std::isfinite(d.total) && d.total > 0.0,
            "diffusionLoss valid positive control");
      bool anyNonZero = false;
      for (double v : dx) {
        check(std::isfinite(v), "diffusionLoss dx finite");
        if (v != 0.0) anyNonZero = true;
      }
      check(anyNonZero, "diffusionLoss valid positive control emits non-zero gradients");
    }

    // 4. Confidence & distogram heads must return 0 early on null logits without touching g.
    {
      const int K = 64, KP = 50;
      std::vector<double> gPair((size_t)n * n * K, 3.0);
      std::vector<double> gPl((size_t)n * D * KP, 3.0);
      std::vector<double> gRes((size_t)n * D * 2, 3.0);
      const double* nullLogits = nullptr;

      check(of3::distogramLoss(L, xt, gm, nullLogits, K, 1.0, gPair.data()) == 0.0,
            "distogramLoss returns 0 on null logits");
      check(of3::plddtLoss(L, x, xt, gm, nullLogits, KP, 1.0, gPl.data()) == 0.0,
            "plddtLoss returns 0 on null logits");
      check(of3::pdeLoss(L, x, xt, gm, nullLogits, K, 1.0, gPair.data()) == 0.0,
            "pdeLoss returns 0 on null logits");
      check(of3::paeLoss(L, x, xt, gm, nullLogits, K, 1.0, gPair.data()) == 0.0,
            "paeLoss returns 0 on null logits");
      check(of3::resolvedLoss(L, gm, nullLogits, 1.0, gRes.data()) == 0.0,
            "resolvedLoss returns 0 on null logits");

      bool untouched = true;
      for (double v : gPair) untouched &= (v == 3.0);
      for (double v : gPl) untouched &= (v == 3.0);
      for (double v : gRes) untouched &= (v == 3.0);
      check(untouched, "null-logits early returns leave gradient buffers untouched");

      // Positive controls with non-null uniform logits.
      std::vector<double> lgPair((size_t)n * n * K, 0.0);
      std::vector<double> lgPl((size_t)n * D * KP, 0.0);
      std::vector<double> lgRes((size_t)n * D * 2, 0.0);
      check(of3::distogramLoss(L, xt, gm, lgPair.data(), K, 1.0, nullptr) > 0.0, "distogramLoss positive control");
      check(of3::plddtLoss(L, x, xt, gm, lgPl.data(), KP, 1.0, nullptr) > 0.0, "plddtLoss positive control");
      check(of3::pdeLoss(L, x, xt, gm, lgPair.data(), K, 1.0, nullptr) > 0.0, "pdeLoss positive control");
      check(of3::paeLoss(L, x, xt, gm, lgPair.data(), K, 1.0, nullptr) > 0.0, "paeLoss positive control");
      check(of3::resolvedLoss(L, gm, lgRes.data(), 1.0, nullptr) > 0.0, "resolvedLoss positive control");
    }
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "of3loss_diffusion_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("PASS of3loss_diffusion_bounds_test");
  return 0;
}
