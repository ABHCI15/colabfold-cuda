// Standalone pure-CPU regression tests for all 4 draw() call sites in b2crop::crop() (grad/boltz2crop.h).
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread
//       -I grad grad/boltz2crop_draw_bounds_test.cpp -o /tmp/boltz2crop_draw_bounds_test && /tmp/boltz2crop_draw_bounds_test
#include "boltz2crop.h"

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

b2crop::Entry makeTwoChainEntry(bool withIface) {
  b2crop::Entry E;
  E.tok = {
      {0, 0, {0.0, 0.0, 0.0}, true, 1},
      {0, 1, {3.8, 0.0, 0.0}, true, 1},
      {1, 0, {5.0, 0.0, 0.0}, true, 1},
      {1, 1, {8.8, 0.0, 0.0}, true, 1},
  };
  E.chains = {0, 1};
  if (withIface) E.ifaces = {{0, 1}};
  return E;
}

void testSite1NeighbourhoodDraw() {
  const auto E = makeTwoChainEntry(false);
  for (int bad : {-1, 999}) {
    expectThrows<std::out_of_range>([&] {
      (void)b2crop::crop(E, 4, 16, [bad](int) { return bad; }, 0);
    }, "site 1 (neighbourhood draw) out-of-range must throw out_of_range");
  }
}

void testSite2PickFromDraw() {
  const auto E = makeTwoChainEntry(false);
  for (int bad : {-1, 999}) {
    // Call 0 = neighbourhood (valid 0), Call 1 = pickFrom(chain 0 tokens) (bad)
    int call = 0;
    expectThrows<std::out_of_range>([&] {
      (void)b2crop::crop(E, 4, 16, [&](int) { return call++ == 0 ? 0 : bad; }, 0);
    }, "site 2 (pickFrom draw) out-of-range must throw out_of_range");
  }
  // Also test pickFrom(cand) inside pickInterface when explicit iface is passed
  for (int bad : {-1, 999}) {
    int call = 0;
    expectThrows<std::out_of_range>([&] {
      (void)b2crop::crop(E, 4, 16, [&](int) { return call++ == 0 ? 0 : bad; }, -1, {0, 1});
    }, "site 2b (pickInterface -> pickFrom(cand)) out-of-range must throw out_of_range");
  }
}

void testSite3IfacesDraw() {
  const auto E = makeTwoChainEntry(true);
  for (int bad : {-1, 999}) {
    // Call 0 = neighbourhood (valid 0), Call 1 = ifaces[draw(ifaces.size())] (bad)
    int call = 0;
    expectThrows<std::out_of_range>([&] {
      (void)b2crop::crop(E, 4, 16, [&](int) { return call++ == 0 ? 0 : bad; });
    }, "site 3 (ifaces draw) out-of-range must throw out_of_range");
  }
}

void testSite4ChainsDraw() {
  const auto E = makeTwoChainEntry(false);
  for (int bad : {-1, 999}) {
    // Call 0 = neighbourhood (valid 0), Call 1 = chains[draw(chains.size())] (bad)
    int call = 0;
    expectThrows<std::out_of_range>([&] {
      (void)b2crop::crop(E, 4, 16, [&](int) { return call++ == 0 ? 0 : bad; });
    }, "site 4 (chains draw) out-of-range must throw out_of_range");
  }
}

void testValidDrawCallOrderPreserved() {
  // Verify exact RNG call count and arguments on valid inputs across all 3 modes (explicit chain, ifaces, chains).
  {
    const auto E = makeTwoChainEntry(true);
    std::vector<int> limits;
    auto kept = b2crop::crop(E, 4, 16, [&](int lim) { limits.push_back(lim); return 0; }, -1, {-1, -1}, 0, 4);
    check(kept.size() == 4, "valid iface crop returns 4 tokens");
    // Call 0: nSizes=3 (0,2,4); Call 1: ifaces.size()=1; Call 2: cand.size()=4
    check(limits == std::vector<int>({3, 1, 4}), "iface mode preserves exact draw() call count and limits");
  }
  {
    const auto E = makeTwoChainEntry(false);
    std::vector<int> limits;
    auto kept = b2crop::crop(E, 4, 16, [&](int lim) { limits.push_back(lim); return 0; }, -1, {-1, -1}, 0, 4);
    check(kept.size() == 4, "valid chain crop returns 4 tokens");
    // Call 0: nSizes=3; Call 1: chains.size()=2; Call 2: chain0 tokens=2
    check(limits == std::vector<int>({3, 2, 2}), "chain mode preserves exact draw() call count and limits");
  }
}

}  // namespace

int main() {
  testSite1NeighbourhoodDraw();
  testSite2PickFromDraw();
  testSite3IfacesDraw();
  testSite4ChainsDraw();
  testValidDrawCallOrderPreserved();
  if (gFails) {
    std::cerr << "boltz2crop_draw_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "PASS boltz2crop_draw_bounds_test\n";
  return 0;
}
