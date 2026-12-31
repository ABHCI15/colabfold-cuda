// Standalone CPU regression for entry-point bounds checks in grad/af2loss.h:
// makeTruth, violationLoss, optimalRenaming, and af2Loss.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "af2loss.h"

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL af2loss_entry_bounds_test: %s\n", msg);
    ++failCount;
  }
}

template <class Fn>
void expectInvalidArg(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL af2loss_entry_bounds_test (%s): wrong exception: %s\n", msg, e.what());
    ++failCount;
    return;
  }
  std::fprintf(stderr, "FAIL af2loss_entry_bounds_test (%s): expected std::invalid_argument\n", msg);
  ++failCount;
}

}  // namespace

int main() {
  using namespace grad::af2loss;

  // 1. makeTruth rejects negative L and undersized parallel vectors; accepts L == 0.
  {
    std::vector<int> aa = {0, 1};
    std::vector<double> ri = {0.0, 1.0};
    std::vector<double> pos37(2 * 111, 0.0);
    std::vector<double> mask37(2 * 37, 0.0);

    expectInvalidArg([&]() { (void)makeTruth(-1, aa, ri, pos37, mask37, 2.0); }, "makeTruth negative L");
    expectInvalidArg([&]() {
      std::vector<int> shortAa = {0};
      (void)makeTruth(2, shortAa, ri, pos37, mask37, 2.0);
    }, "makeTruth short aatype");
    expectInvalidArg([&]() {
      std::vector<double> shortRi = {0.0};
      (void)makeTruth(2, aa, shortRi, pos37, mask37, 2.0);
    }, "makeTruth short residueIndex");
    expectInvalidArg([&]() {
      std::vector<double> shortPos(111, 0.0);
      (void)makeTruth(2, aa, ri, shortPos, mask37, 2.0);
    }, "makeTruth short pos37");
    expectInvalidArg([&]() {
      std::vector<double> shortMask(37, 0.0);
      (void)makeTruth(2, aa, ri, pos37, shortMask, 2.0);
    }, "makeTruth short mask37");

    Truth empty = makeTruth(0, {}, {}, {}, {}, 1.5);
    check(empty.L == 0 && empty.aatype.empty() && empty.pos14.empty() && empty.resolution == 1.5,
          "makeTruth(L=0) returns empty Truth");
  }

  // 2. violationLoss handles L <= 0 or null x safely and rejects undersized Truth buffers.
  {
    double dummyX[42] = {};
    Terms out;

    Truth neg{};
    neg.L = -3;
    check(violationLoss(neg, dummyX, 1.0, nullptr, out) == 0.0, "violationLoss(L=-3) returns 0");

    Truth zero{};
    zero.L = 0;
    check(violationLoss(zero, dummyX, 1.0, nullptr, out) == 0.0, "violationLoss(L=0) returns 0");

    Truth valid = makeTruth(1, {0}, {0.0}, std::vector<double>(111, 0.0), std::vector<double>(37, 0.0), 2.0);
    check(violationLoss(valid, nullptr, 1.0, nullptr, out) == 0.0, "violationLoss(x=nullptr) returns 0");

    Truth shortEx = valid;
    shortEx.atomExists14.resize(5);
    expectInvalidArg([&]() { (void)violationLoss(shortEx, dummyX, 1.0, nullptr, out); },
                     "violationLoss short atomExists14");

    Truth shortRi = valid;
    shortRi.residueIndex.clear();
    expectInvalidArg([&]() { (void)violationLoss(shortRi, dummyX, 1.0, nullptr, out); },
                     "violationLoss short residueIndex");

    Truth shortAa = valid;
    shortAa.aatype.clear();
    expectInvalidArg([&]() { (void)violationLoss(shortAa, dummyX, 1.0, nullptr, out); },
                     "violationLoss short aatype");
  }

  // 3. optimalRenaming handles L <= 0 or null x safely and rejects undersized Truth buffers.
  {
    double dummyX[42] = {};
    Truth neg{};
    neg.L = -4;
    check(optimalRenaming(neg, dummyX).empty(), "optimalRenaming(L=-4) returns empty");

    Truth zero{};
    zero.L = 0;
    check(optimalRenaming(zero, dummyX).empty(), "optimalRenaming(L=0) returns empty");

    Truth valid = makeTruth(1, {3}, {0.0}, std::vector<double>(111, 0.0), std::vector<double>(37, 0.0), 2.0);
    check(optimalRenaming(valid, nullptr).empty(), "optimalRenaming(x=nullptr) returns empty");

    Truth shortAmb = valid;
    shortAmb.ambiguous14.clear();
    expectInvalidArg([&]() { (void)optimalRenaming(shortAmb, dummyX); }, "optimalRenaming short ambiguous14");
  }

  // 4. af2Loss handles L <= 0 without wrapping (size_t)L into huge allocations.
  {
    Pred P{};
    P.layers = 2;
    Weights W{};
    Grads G;
    G.pos14.assign(10, 1.0);

    Truth neg{};
    neg.L = -2;
    Terms tNeg = af2Loss(neg, P, W, G);
    check(tNeg.total == 0.0 && G.pos14.empty() && G.traj.empty() && G.scFrames.empty(),
          "af2Loss(L=-2) returns zero Terms and clears Grads");

    G.pos14.assign(10, 1.0);
    Truth zero{};
    zero.L = 0;
    Terms tZero = af2Loss(zero, P, W, G);
    check(tZero.total == 0.0 && G.pos14.empty() && G.traj.empty(),
          "af2Loss(L=0) returns zero Terms and clears Grads");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::puts("PASS af2loss_entry_bounds_test");
  return 0;
}
