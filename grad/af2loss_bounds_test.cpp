// Standalone CPU regression for null logits in softmaxXentCore, negative nP in fape,
// and negative T.L in lddtCa (grad/af2loss.h).
#include <cmath>
#include <cstdio>
#include <vector>
#include "af2loss.h"

int main() {
  using namespace grad::af2loss;
  bool ok = true;

  // 1. Null logits with K > 0 and valid label must return 0 without dereferencing logits.
  {
    std::vector<double> gAdd(8, 3.0);
    const double lAdd = softmaxXent(nullptr, 8, 2, 1.0, gAdd.data());
    bool addOk = (lAdd == 0.0);
    for (double v : gAdd) addOk &= (v == 3.0);
    if (!addOk) {
      std::fprintf(stderr, "FAIL softmaxXent(nullptr): loss=%g g0=%g\n", lAdd, gAdd[0]);
      ok = false;
    }

    std::vector<double> gOvr(8, 5.0);
    const double lOvr = detail::softmaxXentCore<true>(nullptr, 8, 2, 1.0, gOvr.data());
    bool ovrOk = (lOvr == 0.0);
    for (double v : gOvr) ovrOk &= (v == 0.0);
    if (!ovrOk) {
      std::fprintf(stderr, "FAIL softmaxXentCore<true>(nullptr): loss=%g g0=%g\n", lOvr, gOvr[0]);
      ok = false;
    }
  }

  // 2. Negative nP with non-null dX and nF > 0 must not wrap (size_t)nP * 3 in fape.
  {
    const double F[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    const double fm[1] = {1.0};
    double dF[12] = {0.0};
    double dX[3] = {7.0, 8.0, 9.0};
    const double loss = fape(1, F, F, fm, -4, nullptr, nullptr, nullptr, 10.0, 10.0, 1.0, dF, dX);
    if (loss != 0.0 || dX[0] != 7.0 || dX[1] != 8.0 || dX[2] != 9.0) {
      std::fprintf(stderr, "FAIL fape(nP=-4): loss=%g dX=%g,%g,%g\n", loss, dX[0], dX[1], dX[2]);
      ok = false;
    }
  }

  // 3. Negative T.L in lddtCa must return empty without wrapping std::vector<double> out(L).
  {
    Truth T{};
    T.L = -3;
    const auto out = lddtCa(T, nullptr);
    if (!out.empty()) {
      std::fprintf(stderr, "FAIL lddtCa(L=-3): size=%zu\n", out.size());
      ok = false;
    }
  }

  if (!ok) return 1;
  std::puts("PASS af2loss_bounds_test");
  return 0;
}
