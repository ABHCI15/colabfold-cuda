// Pure-CPU regression test for sampleTemplates() and moreThanFourSlots() (grad/template_sample.h / grad/train_core.cuh).
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Igrad grad/train_core_sample_templates_test.cpp -o /tmp/train_core_sample_templates_test && /tmp/train_core_sample_templates_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <unordered_map>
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

#ifdef SAMPLE_TEMPLATES_HEADER
#include SAMPLE_TEMPLATES_HEADER
#else
#include "template_sample.h"
#endif

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL train_core_sample_templates_test: %s\n", msg);
    ++failCount;
  }
}

int sumRepeats(const Example& e) {
  int total = 0;
  for (const auto& s : e.slots) total += (int)std::lround(s.repeat);
  return total;
}

Example::Slot makeRealSlot(int n, int chainTokLo, int chainTokHi, int aaCode) {
  const size_t nn = (size_t)n * (size_t)n;
  Example::Slot s;
  s.repeat = 1;
  s.geo = true;
  s.aatype.assign((size_t)n, 21);
  s.bin.assign(nn, -1);
  s.pb.assign(nn, 0.0f);
  s.uv.assign(nn * 3, 0.0f);
  s.bb.assign(nn, 0.0f);
  for (int t = chainTokLo; t < chainTokHi; ++t) {
    s.aatype[(size_t)t] = aaCode;
    s.pb[(size_t)t * (size_t)n + (size_t)t] = 1.0f;
    s.bb[(size_t)t * (size_t)n + (size_t)t] = 1.0f;
    s.bin[(size_t)t * (size_t)n + (size_t)t] = aaCode % 39;
    s.uv[((size_t)t * (size_t)n + (size_t)t) * 3 + 0] = 1.0f;
  }
  return s;
}

Example::Slot makePadSlot(int n, int repeat) {
  Example::Slot s;
  s.repeat = repeat;
  s.geo = false;
  s.aatype.assign((size_t)n, 21);
  return s;
}

}  // namespace

int main() {
  std::mt19937_64 rng(12345);

  // 1. Non-fused 20-slot example with real geometry: sampleTemplates truncates to 4 slots AND updates e.templates = 4.
  {
    Example e;
    e.n = 4;
    e.asym = {0, 0, 1, 1};
    e.featureWidth = 0;
    for (int k = 0; k < 20; ++k) e.slots.push_back(makeRealSlot(e.n, 0, 4, k % 20));
    e.templates = 20;

    check(moreThanFourSlots(e), "20 real slots should satisfy moreThanFourSlots");
    sampleTemplates(e, rng, firstFour);
    check(sumRepeats(e) == 4, "any==true 20-slot draw should produce 4 total repeats");
    check(e.templates == 4, "any==true 20-slot draw must update e.templates from 20 to 4");
  }

  // 2. Non-fused 20-slot example (6 real + 14 pad) drawing only 2 templates: 2 real + 2 pad -> e.templates = 4.
  {
    Example e;
    e.n = 4;
    e.asym = {0, 0, 1, 1};
    e.featureWidth = 0;
    for (int k = 0; k < 6; ++k) e.slots.push_back(makeRealSlot(e.n, 0, 2, k));
    e.slots.push_back(makePadSlot(e.n, 14));
    e.templates = 20;

    auto drawTwo = [](int l, int, std::mt19937_64&) {
      std::vector<int> p;
      for (int i = 0; i < std::min(l, 2); ++i) p.push_back(i);
      return p;
    };
    sampleTemplates(e, rng, drawTwo);
    check(sumRepeats(e) == 4, "any==true partial draw from 20 slots should sum to 4 repeats (2 real + 2 pad)");
    check(e.templates == 4, "any==true partial draw from 20 slots must update e.templates from 20 to 4");
  }

  // 3. Non-fused 20-slot example with NO chain templates (!any): truncates to 4 padding slots AND updates e.templates = 4.
  {
    Example e;
    e.n = 4;
    e.asym = {0, 0, 1, 1};
    e.featureWidth = 0;
    e.slots.push_back(makePadSlot(e.n, 20));
    e.templates = 20;

    check(moreThanFourSlots(e), "20 padding slots must satisfy moreThanFourSlots");
    sampleTemplates(e, rng, firstFour);
    check(e.slots.size() == 1 && !e.slots[0].geo && std::lround(e.slots[0].repeat) == 4,
          "!any 20-slot truncation should collapse to 1 padding slot with repeat=4");
    check(e.templates == 4, "!any 20-slot truncation must update e.templates from 20 to 4");
  }

  // 4. Non-fused 20-slot example where real slots exist in e.slots, but cropped chain has zero pb/bb (!any):
  // still collapses to 4 padding slots AND updates e.templates = 4.
  {
    Example e;
    e.n = 4;
    e.asym = {0, 0, 1, 1};
    e.featureWidth = 0;
    for (int k = 0; k < 20; ++k) e.slots.push_back(makeRealSlot(e.n, 0, 0, 0));  // geo==true, zero pb/bb on all tokens
    e.templates = 20;

    sampleTemplates(e, rng, firstFour);
    check(sumRepeats(e) == 4, "!any zero-mask 20-slot truncation should sum to 4 repeats");
    check(e.templates == 4, "!any zero-mask 20-slot truncation must update e.templates from 20 to 4");
  }

  // 5. moreThanFourSlots() must count padding slots alongside real slots (e.g. 2 real + 18 pad = 20 > 4).
  {
    Example e;
    e.n = 4;
    e.asym = {0, 0, 1, 1};
    e.featureWidth = 0;
    e.slots.push_back(makeRealSlot(e.n, 0, 4, 1));
    e.slots.push_back(makeRealSlot(e.n, 0, 4, 2));
    e.slots.push_back(makePadSlot(e.n, 18));
    e.templates = 20;

    check(moreThanFourSlots(e), "2 real + 18 padding slots must satisfy moreThanFourSlots");
    sampleTemplates(e, rng, firstFour);
    check(sumRepeats(e) == 4, "2 real + 18 pad truncated by firstFour should sum to 4");
    check(e.templates == 4, "2 real + 18 pad truncated by firstFour must set e.templates = 4");
  }

  // 6. Boundary checks: <= 4 slots (real + padding) must NOT trigger moreThanFourSlots; small total preserved.
  {
    Example e;
    e.n = 3;
    e.asym = {0, 0, 0};
    e.featureWidth = 0;
    e.slots.push_back(makeRealSlot(e.n, 0, 3, 5));
    e.slots.push_back(makeRealSlot(e.n, 0, 3, 6));
    e.slots.push_back(makePadSlot(e.n, 2));
    e.templates = 4;

    check(!moreThanFourSlots(e), "2 real + 2 pad (=4) must not trigger moreThanFourSlots");
    sampleTemplates(e, rng, firstFour);
    check(sumRepeats(e) == 4 && e.templates == 4, "4-slot entry should stay at 4");
  }
  {
    Example e;
    e.n = 3;
    e.asym = {0, 0, 0};
    e.featureWidth = 0;
    e.slots.push_back(makeRealSlot(e.n, 0, 3, 5));
    e.slots.push_back(makeRealSlot(e.n, 0, 3, 6));
    e.templates = 2;

    check(!moreThanFourSlots(e), "2 real slots must not trigger moreThanFourSlots");
    sampleTemplates(e, rng, firstFour);
    check(sumRepeats(e) == 2 && e.templates == 2, "2-slot entry should keep e.templates = 2");
  }

  // 7. Fused path (featureWidth > 0) positive control.
  {
    Example e;
    e.n = 2;
    e.asym = {0, 0};
    e.featureWidth = 108;
    for (int k = 0; k < 6; ++k) {
      Example::Slot s;
      s.geo = true;
      s.repeat = 1;
      e.slots.push_back(std::move(s));
    }
    e.slots.push_back(makePadSlot(e.n, 2));
    e.templates = 8;

    auto drawTwo = [](int l, int, std::mt19937_64&) {
      std::vector<int> p;
      for (int i = 0; i < std::min(l, 2); ++i) p.push_back(i);
      return p;
    };
    sampleTemplates(e, rng, drawTwo);
    check(e.templates == 4 && sumRepeats(e) == 4, "fused draw of 2/6 real + 2 pad should set e.templates = 4");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::printf("PASS train_core_sample_templates_test\n");
  return 0;
}
