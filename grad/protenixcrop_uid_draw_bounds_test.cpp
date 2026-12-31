// Standalone pure-CPU regression tests for pxcrop::tokens() uid bounds and pxcrop::crop() draw/cropSize bounds (grad/protenixcrop.h).
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread
//       -I grad grad/protenixcrop_uid_draw_bounds_test.cpp -o /tmp/protenixcrop_uid_draw_bounds_test && /tmp/protenixcrop_uid_draw_bounds_test
#include "protenixcrop.h"

#include <climits>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

template <class Ex, class Fn>
void expectThrows(Fn&& fn, const char* msg) {
  try {
    fn();
  } catch (const Ex&) {
    return;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << msg << " (wrong exception: " << e.what() << ")\n";
    ++gFails;
    return;
  }
  std::cerr << "FAIL: " << msg << " (did not throw)\n";
  ++gFails;
}

void testTokensUidBounds() {
  const int asym[2] = {0, 1};
  const int uid[2] = {10, 20};
  const std::vector<char> ex2 = {1, 1};
  // Deliberately oversized xt and gm so previously c=5 passed gm/xt checks and OOB-read uid[5]!
  const std::vector<double> xtLarge(30, 0.0);
  const std::vector<double> gmLarge(10, 1.0);

  expectThrows<std::out_of_range>([&] {
    (void)pxcrop::tokens(2, 1, asym, {0, 5}, ex2, uid, xtLarge, gmLarge);
  }, "centre >= n * dense must throw out_of_range before reading uid[c]");

  expectThrows<std::out_of_range>([&] {
    (void)pxcrop::tokens(2, 0, asym, {0, -1}, {}, uid, xtLarge, gmLarge);
  }, "dense == 0 with non-negative centre must throw out_of_range");

  // Positive control: dense == 0 with all centre[t] < 0 must still succeed cleanly.
  const auto ok0 = pxcrop::tokens(2, 0, asym, {-1, -1}, {}, uid, {}, {});
  check(ok0.size() == 2 && ok0[0].atoms == 0 && ok0[1].atoms == 0,
        "dense == 0 with centre < 0 succeeds");
}

void testCropNegativeSizeAndIntMin() {
  const std::vector<pxcrop::Token> tok = {
      {0, {0.f, 0.f, 0.f}, true, 0, 2},
      {1, {2.f, 0.f, 0.f}, true, 1, 2},
  };
  for (int method : {0, 1, 2}) {
    pxcrop::Draws D;
    D.choice = [method](const std::vector<double>&) { return method; };
    D.randint = [](int lo, int) { return lo; };
    D.randperm = [](int m) { std::vector<int> p(m); for (int i = 0; i < m; ++i) p[i] = i; return p; };
    expectThrows<std::invalid_argument>([&] {
      (void)pxcrop::crop(tok, -1, {0}, D);
    }, "cropSize == -1 must throw invalid_argument");
    expectThrows<std::invalid_argument>([&] {
      (void)pxcrop::crop(tok, INT_MIN, {0}, D);
    }, "cropSize == INT_MIN must throw invalid_argument without signed overflow");
  }
}

void testContiguousDrawBounds() {
  const std::vector<pxcrop::Token> tok = {
      {0, {0.f, 0.f, 0.f}, true, 0, 2},
      {0, {1.f, 0.f, 0.f}, true, 1, 2},
      {1, {2.f, 0.f, 0.f}, true, 2, 2},
  };

  // Bad randperm index (< 0 and >= nChains)
  for (int badIdx : {-1, 2}) {
    pxcrop::Draws D;
    D.choice = [](const std::vector<double>&) { return 0; };
    D.randint = [](int lo, int) { return lo; };
    D.randperm = [badIdx](int) { return std::vector<int>{badIdx, 0}; };
    expectThrows<std::out_of_range>([&] {
      (void)pxcrop::crop(tok, 2, {0}, D);
    }, "out-of-range randperm chain index must throw out_of_range");
  }

  // Bad size0 (< lo and > hi)
  for (int badDelta : {-1, 1}) {
    pxcrop::Draws D;
    D.choice = [](const std::vector<double>&) { return 0; };
    D.randint = [badDelta](int lo, int hi) { return badDelta < 0 ? lo - 1 : hi; };
    D.randperm = [](int m) { std::vector<int> p(m); for (int i = 0; i < m; ++i) p[i] = i; return p; };
    expectThrows<std::out_of_range>([&] {
      (void)pxcrop::crop(tok, 2, {0}, D);
    }, "out-of-range contiguous size0 must throw out_of_range");
  }

  // Bad start0 (< 0 and > L - size0)
  for (int badMode : {0, 1}) {
    pxcrop::Draws D;
    D.choice = [](const std::vector<double>&) { return 0; };
    int call = 0;
    D.randint = [badMode, call](int lo, int hi) mutable {
      if (call++ == 0) return lo;  // valid size0
      return badMode == 0 ? -1 : hi;  // invalid start0
    };
    D.randperm = [](int m) { std::vector<int> p(m); for (int i = 0; i < m; ++i) p[i] = i; return p; };
    expectThrows<std::out_of_range>([&] {
      (void)pxcrop::crop(tok, 2, {0}, D);
    }, "out-of-range contiguous start0 must throw out_of_range");
  }
}

void testSpatialAndInterfaceDrawBounds() {
  const std::vector<pxcrop::Token> closeTwoChains = {
      {0, {0.f, 0.f, 0.f}, true, 0, 2},
      {1, {2.f, 0.f, 0.f}, true, 1, 2},
  };
  const std::vector<pxcrop::Token> farTwoChains = {
      {0, {0.f, 0.f, 0.f}, true, 0, 2},
      {1, {100.f, 0.f, 0.f}, true, 1, 2},
  };

  for (int bad : {-1, 99}) {
    // Method 1: SpatialCropping (line 776)
    {
      pxcrop::Draws D;
      D.choice = [](const std::vector<double>&) { return 1; };
      D.randint = [bad](int, int) { return bad; };
      D.randperm = [](int m) { return std::vector<int>(m, 0); };
      expectThrows<std::out_of_range>([&] {
        (void)pxcrop::crop(closeTwoChains, 1, {0}, D);
      }, "out-of-range spatial reference draw must throw out_of_range");
    }
    // Method 2 fallback (single refChain, no interface -> line 1081)
    {
      pxcrop::Draws D;
      D.choice = [](const std::vector<double>&) { return 2; };
      D.randint = [bad](int, int) { return bad; };
      D.randperm = [](int m) { return std::vector<int>(m, 0); };
      expectThrows<std::out_of_range>([&] {
        (void)pxcrop::crop(farTwoChains, 1, {0}, D);
      }, "out-of-range interface fallback draw must throw out_of_range");
    }
    // Method 2 interface hit (line 1084)
    {
      pxcrop::Draws D;
      D.choice = [](const std::vector<double>&) { return 2; };
      D.randint = [bad](int, int) { return bad; };
      D.randperm = [](int m) { return std::vector<int>(m, 0); };
      expectThrows<std::out_of_range>([&] {
        (void)pxcrop::crop(closeTwoChains, 1, {0}, D);
      }, "out-of-range interface token draw must throw out_of_range");
    }
  }

  // Positive control: valid draws across all 3 methods succeed cleanly.
  for (int method : {0, 1, 2}) {
    pxcrop::Draws D;
    D.choice = [method](const std::vector<double>&) { return method; };
    D.randint = [](int lo, int) { return lo; };
    D.randperm = [](int m) { std::vector<int> p(m); for (int i = 0; i < m; ++i) p[i] = i; return p; };
    const auto c = pxcrop::crop(closeTwoChains, 2, {0}, D);
    check(c.keep == std::vector<int>({0, 1}), "valid crop succeeds for all methods");
  }
}

}  // namespace

int main() {
  testTokensUidBounds();
  testCropNegativeSizeAndIntMin();
  testContiguousDrawBounds();
  testSpatialAndInterfaceDrawBounds();
  if (gFails) {
    std::cerr << "protenixcrop_uid_draw_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "PASS protenixcrop_uid_draw_bounds_test\n";
  return 0;
}
