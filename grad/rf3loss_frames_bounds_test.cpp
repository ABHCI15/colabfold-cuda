// Regression test for rf3::frames, rf3::atomFrames bounds/null validation and packSlotName4 char-wrap guard.
#include "rf3loss.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template <class Ex, class Fn>
void expectThrow(const char* name, Fn&& fn) {
  try { fn(); } catch (const Ex&) { return; }
  throw std::runtime_error(std::string(name) + ": expected exception");
}
}  // namespace

int main() {
  // 1. rf3::frames with null names, out-of-range char > 95 / < 0 wrap, negative dense/n, short vectors
  {
    of3::Layout L;
    L.n = 1;
    L.dense = 3;
    L.atomized = {0};
    L.start = {0};
    L.protein = {1};
    L.exists = {1, 1, 1};
    expectThrow<std::invalid_argument>("frames null names", [&] { (void)rf3::frames(L, nullptr, {}); });

    const int namesWrap[12] = {
        'N' - 32, 0, 0, 0,
        256 + ('C' - 32), 'A' - 32, 0, 0,
        'C' - 32, 0, 0, 0
    };
    auto Fw = rf3::frames(L, namesWrap, {});
    if (Fw.ca[0] != -1 || Fw.has[0] != 0)
      throw std::runtime_error("rf3::frames corrupted char > 95 aliased CA");

    const int namesNeg[12] = {
        'N' - 32, 0, 0, 0,
        -5, 'C' - 32, 'A' - 32, 0,
        'C' - 32, 0, 0, 0
    };
    auto Fn = rf3::frames(L, namesNeg, {});
    if (Fn.ca[0] != -1 || Fn.has[0] != 0)
      throw std::runtime_error("rf3::frames negative char was ignored and aliased CA");

    const int namesOk[12] = {
        'N' - 32, 0, 0, 0,
        'C' - 32, 'A' - 32, 0, 0,
        'C' - 32, 0, 0, 0
    };
    auto Fok = rf3::frames(L, namesOk, {});
    if (Fok.ca[0] != 1 || Fok.has[0] != 1)
      throw std::runtime_error("rf3::frames valid N/CA/C frame failed");

    L.dense = -1;
    expectThrow<std::invalid_argument>("frames neg dense", [&] { (void)rf3::frames(L, namesOk, {}); });
    L.dense = 3;
    L.n = -1;
    expectThrow<std::invalid_argument>("frames neg n", [&] { (void)rf3::frames(L, namesOk, {}); });
    L.n = 2;
    expectThrow<std::invalid_argument>("frames short vectors", [&] { (void)rf3::frames(L, namesOk, {}); });
  }
  // 2. rf3::atomFrames with negative dense, null token metadata, and null predMask/element
  {
    expectThrow<std::invalid_argument>("atomFrames neg dense", [&] {
      (void)rf3::atomFrames(1, -1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    });
    expectThrow<std::invalid_argument>("atomFrames null metadata", [&] {
      (void)rf3::atomFrames(1, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    });
    int lig[1] = {1}, mod[1] = {0}, asym[1] = {0};
    expectThrow<std::invalid_argument>("atomFrames null predMask", [&] {
      (void)rf3::atomFrames(1, 1, nullptr, nullptr, asym, lig, mod, nullptr);
    });
    float pm[1] = {1.0f};
    expectThrow<std::invalid_argument>("atomFrames null element", [&] {
      (void)rf3::atomFrames(1, 1, pm, nullptr, asym, lig, mod, nullptr);
    });
  }
  std::puts("rf3loss_frames_bounds_test: ok");
  return 0;
}
