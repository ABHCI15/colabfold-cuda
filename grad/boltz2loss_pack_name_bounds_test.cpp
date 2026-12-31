// Regression test for b2::detail::packSlotName4 out-of-range char wrap aliasing in b2::makeLayout.
#include "boltz2loss.h"
#include <cstdio>
#include <stdexcept>

int main() {
  // Out-of-range char 256 + ('C' - 32) must NOT wrap mod 256 and alias 'C' / "CA".
  {
    of3::Layout L;
    L.n = 1;
    L.dense = 3;
    L.start = {0};
    L.ligand = {0};
    L.asym = {0};
    L.protein = {1};
    L.exists = {1, 1, 1};
    const int names[12] = {
        'N' - 32, 0, 0, 0,
        256 + ('C' - 32), 'A' - 32, 0, 0,
        'C' - 32, 0, 0, 0
    };
    auto B = b2::makeLayout(L, names, nullptr, nullptr);
    if (B.center[0] != -1 || B.hasFrame[0] != 0)
      throw std::runtime_error("out-of-range char > 95 aliased CA in b2::makeLayout");
  }
  // Negative encoded char must also not be silently ignored to alias a shorter atom name ("CA").
  {
    of3::Layout L;
    L.n = 1;
    L.dense = 3;
    L.start = {0};
    L.ligand = {0};
    L.asym = {0};
    L.protein = {1};
    L.exists = {1, 1, 1};
    const int names[12] = {
        'N' - 32, 0, 0, 0,
        -5, 'C' - 32, 'A' - 32, 0,
        'C' - 32, 0, 0, 0
    };
    auto B = b2::makeLayout(L, names, nullptr, nullptr);
    if (B.center[0] != -1 || B.hasFrame[0] != 0)
      throw std::runtime_error("negative char was ignored and aliased CA in b2::makeLayout");
  }
  // Valid protein N/CA/C smoke check still matches normally.
  {
    of3::Layout L;
    L.n = 1;
    L.dense = 3;
    L.start = {0};
    L.ligand = {0};
    L.asym = {0};
    L.protein = {1};
    L.exists = {1, 1, 1};
    const int names[12] = {
        'N' - 32, 0, 0, 0,
        'C' - 32, 'A' - 32, 0, 0,
        'C' - 32, 0, 0, 0
    };
    auto B = b2::makeLayout(L, names, nullptr, nullptr);
    if (B.center[0] != 1 || B.hasFrame[0] != 1)
      throw std::runtime_error("valid N/CA/C frame failed in b2::makeLayout");
  }
  std::puts("boltz2loss_pack_name_bounds_test: ok");
  return 0;
}
