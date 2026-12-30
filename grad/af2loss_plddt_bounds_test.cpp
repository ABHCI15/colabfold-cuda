// Offline regression test for grad/af2loss.h pLDDT bin clamping and softmaxXent bounds:
//   1. Non-finite / negative lddtCa (e.g. from a NaN or negative mask37 entry on another
//      residue) must not cast NaN to INT_MIN and index P.plddt[i*50 + INT_MIN].
//   2. softmaxXentCore / softmaxXent must fail-safe (return 0, zero Overwrite grad) when
//      K <= 0 or label is outside [0, K), instead of reading logits[label] out of bounds.
//
// CPU-only:
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -pthread -Igrad grad/af2loss_plddt_bounds_test.cpp -o /tmp/af2loss_plddt_bounds_test && /tmp/af2loss_plddt_bounds_test
#include "af2loss.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

void testDirectSoftmaxBounds() {
  std::vector<double> logits(50, 0.25);
  std::vector<double> grad(50, 1.0);
  check(grad::af2loss::softmaxXent(logits.data(), 50, -1, 1.0, grad.data()) == 0.0,
        "softmaxXent label=-1 returns 0");
  check(grad::af2loss::softmaxXent(logits.data(), 50, 50, 1.0, grad.data()) == 0.0,
        "softmaxXent label=K returns 0");
  check(grad::af2loss::softmaxXent(nullptr, 0, 0, 1.0, nullptr) == 0.0,
        "softmaxXent K=0 returns 0");
  std::vector<double> gOv(50, 9.0);
  check(grad::af2loss::detail::softmaxXentCore<true>(logits.data(), 50, -5, 1.0, gOv.data()) == 0.0,
        "softmaxXentCore<Overwrite> out-of-range returns 0");
  bool allZero = true;
  for (double v : gOv) if (v != 0.0) allZero = false;
  check(allZero, "softmaxXentCore<Overwrite> out-of-range zeros grad");
}

void testAf2LossPlddtNanAndNegativeMask() {
  const int L = 2;
  std::vector<int> aatype = {0, 0};  // ALA, ALA
  std::vector<double> residueIndex = {0.0, 1.0};
  std::vector<double> pos37((size_t)L * 37 * 3, 0.0);
  std::vector<double> mask37((size_t)L * 37, 0.0);
  // Place valid CA atoms 4 A apart.
  pos37[0 * 37 * 3 + 1 * 3 + 0] = 0.0;
  pos37[1 * 37 * 3 + 1 * 3 + 0] = 4.0;
  mask37[0 * 37 + 1] = 1.0;
  mask37[1 * 37 + 1] = 1.0;

  std::vector<double> pos14((size_t)L * 14 * 3, 0.0);
  pos14[0 * 14 * 3 + 1 * 3 + 0] = 0.0;
  pos14[1 * 14 * 3 + 1 * 3 + 0] = 4.0;
  std::vector<double> scFrames((size_t)L * 8 * 12, 0.0);
  for (int i = 0; i < L * 8; ++i) {
    scFrames[(size_t)i * 12 + 0] = 1.0;
    scFrames[(size_t)i * 12 + 4] = 1.0;
    scFrames[(size_t)i * 12 + 8] = 1.0;
  }
  std::vector<double> plddt((size_t)L * 50, 0.0);

  auto makePred = [&]() {
    grad::af2loss::Pred P;
    P.L = L;
    P.layers = 0;
    P.scFrames = scFrames.data();
    P.pos14 = pos14.data();
    P.plddt = plddt.data();
    return P;
  };

  // Case 1: residue 1 CA mask is quiet_NaN -> out.lddtCa[0] becomes NaN; unpatched casts
  //         floor(NaN * 50) to INT_MIN and crashes with heap-buffer-overflow on P.plddt.
  {
    auto T = grad::af2loss::makeTruth(L, aatype, residueIndex, pos37, mask37, 1.5);
    T.mask37[1 * 37 + 1] = std::numeric_limits<double>::quiet_NaN();
    auto P = makePred();
    grad::af2loss::Weights W;
    W.structure = 0.0;
    W.violation = 0.0;
    grad::af2loss::Grads G;
    auto terms = grad::af2loss::af2Loss(T, P, W, G);
    check(G.plddt.size() == (size_t)L * 50, "NaN mask: G.plddt sized cleanly without OOB");
    (void)terms;
  }

  // Case 2: negative mask yields negative lddtCa -> must clamp bin to 0 (not negative index).
  {
    auto T = grad::af2loss::makeTruth(L, aatype, residueIndex, pos37, mask37, 1.5);
    T.mask37[1 * 37 + 1] = -2.0;
    auto P = makePred();
    grad::af2loss::Weights W;
    W.structure = 0.0;
    W.violation = 0.0;
    grad::af2loss::Grads G;
    auto terms = grad::af2loss::af2Loss(T, P, W, G);
    check(G.plddt.size() == (size_t)L * 50, "negative mask: G.plddt sized cleanly without OOB");
    (void)terms;
  }

  // Case 3: normal valid inputs produce exact finite pLDDT loss (~ln(50) for zero logits).
  {
    auto T = grad::af2loss::makeTruth(L, aatype, residueIndex, pos37, mask37, 1.5);
    auto P = makePred();
    grad::af2loss::Weights W;
    W.structure = 0.0;
    W.violation = 0.0;
    grad::af2loss::Grads G;
    auto terms = grad::af2loss::af2Loss(T, P, W, G);
    check(std::isfinite(terms.plddt) && std::fabs(terms.plddt - std::log(50.0)) < 1e-6,
          "normal inputs: exact pLDDT cross-entropy preserved");
  }
}

}  // namespace

int main() {
  testDirectSoftmaxBounds();
  testAf2LossPlddtNanAndNegativeMask();
  if (gFail) {
    std::fprintf(stderr, "FAILED (%d checks)\n", gFail);
    return 1;
  }
  std::printf("PASS af2loss_plddt_bounds_test\n");
  return 0;
}
