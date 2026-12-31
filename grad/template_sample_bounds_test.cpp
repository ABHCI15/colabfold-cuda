// Standalone CPU regression for bounds and repeat validation in grad/template_sample.h.
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

struct Example {
  int n = 0;
  std::vector<int> asym;
  struct Slot {
    double repeat = 0;
    std::vector<int> aatype, bin, fidx;
    std::vector<float> pb, uv, bb, fval;
    bool geo = false;
    int K = 0;
  };
  std::vector<Slot> slots;
  int templates = 0;
  int featureWidth = 0;
};

#include "template_sample.h"

namespace {

int failCount = 0;

template <class Fn>
void expectInvalidArg(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL template_sample_bounds_test (%s): wrong exception: %s\n", msg, e.what());
    ++failCount;
    return;
  }
  std::fprintf(stderr, "FAIL template_sample_bounds_test (%s): expected std::invalid_argument\n", msg);
  ++failCount;
}

Example::Slot makeRealSlot(int n) {
  const size_t nn = (size_t)n * (size_t)n;
  Example::Slot s;
  s.repeat = 1;
  s.geo = true;
  s.aatype.assign((size_t)n, 5);
  s.bin.assign(nn, 1);
  s.pb.assign(nn, 1.0f);
  s.bb.assign(nn, 1.0f);
  s.uv.assign(nn * 3, 0.5f);
  return s;
}

}  // namespace

int main() {
  std::mt19937_64 rng(7);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. Out-of-range draw() indices in fused and non-fused paths must throw instead of OOB write/read.
  for (int badIdx : {-1, 2, 100}) {
    auto badDraw = [badIdx](int, int, std::mt19937_64&) { return std::vector<int>{badIdx}; };

    Example fused;
    fused.n = 2;
    fused.asym = {0, 0};
    fused.featureWidth = 108;
    fused.slots.push_back(makeRealSlot(2));
    fused.slots.push_back(makeRealSlot(2));
    expectInvalidArg([&]() { sampleTemplates(fused, rng, badDraw); }, "fused bad draw index");

    Example plain;
    plain.n = 2;
    plain.asym = {0, 0};
    plain.featureWidth = 0;
    plain.slots.push_back(makeRealSlot(2));
    plain.slots.push_back(makeRealSlot(2));
    expectInvalidArg([&]() { sampleTemplates(plain, rng, badDraw); }, "non-fused bad draw index");
  }

  // 2. Negative e.n and short parallel arrays (asym, aatype, bin, pb, bb, uv) must throw.
  {
    Example neg;
    neg.n = -2;
    neg.slots.push_back(makeRealSlot(2));
    expectInvalidArg([&]() { sampleTemplates(neg, rng, firstFour); }, "negative e.n");

    Example shortAsym;
    shortAsym.n = 3;
    shortAsym.asym = {0, 0};
    shortAsym.slots.push_back(makeRealSlot(3));
    expectInvalidArg([&]() { sampleTemplates(shortAsym, rng, firstFour); }, "short asym");

    auto checkShortSlot = [&](auto mutate, const char* label) {
      Example e;
      e.n = 2;
      e.asym = {0, 0};
      e.slots.push_back(makeRealSlot(2));
      mutate(e.slots[0]);
      expectInvalidArg([&]() { sampleTemplates(e, rng, firstFour); }, label);
    };
    checkShortSlot([](Example::Slot& s) { s.pb.resize(2); }, "short pb");
    checkShortSlot([](Example::Slot& s) { s.bb.resize(2); }, "short bb");
    checkShortSlot([](Example::Slot& s) { s.aatype.resize(1); }, "short aatype");
    checkShortSlot([](Example::Slot& s) { s.bin.resize(2); }, "short bin");
    checkShortSlot([](Example::Slot& s) { s.uv.resize(5); }, "short uv");
  }

  // 3. Invalid repeat values (NaN, +/-Inf, negative, > INT_MAX) must throw instead of std::lround UB.
  for (double badRep : {nan, inf, -inf, -1.0, 3e9}) {
    for (int fw : {0, 108}) {
      Example e;
      e.n = 2;
      e.asym = {0, 0};
      e.featureWidth = fw;
      e.slots.push_back(makeRealSlot(2));
      e.slots[0].repeat = badRep;
      expectInvalidArg([&]() { sampleTemplates(e, rng, firstFour); }, "invalid repeat");
    }
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::puts("PASS template_sample_bounds_test");
  return 0;
}
