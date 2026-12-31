// Standalone ASan/UBSan regression test for grad/pxloss.h:
// 1) detail::packSlotName4 range guard (ch < 0 || ch > 95 -> lenOut = -1, no mod-256 wrap or signed overflow)
// 2) px::frames null-names guard for non-atomized tokens + out-of-range atom name rejection
// 3) px::resolve negative n/dense, null-pointer guards, and out-of-range atom name skipping.
#include "pxloss.h"

#include <climits>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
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
  // 1. detail::packSlotName4 valid and out-of-range character codes.
  {
    int len = -99;
    const int validCA[4] = {'C' - 32, 'A' - 32, 0, 0};
    const uint32_t uCA = px::detail::packSlotName4(validCA, len);
    check(len == 2 && uCA == px::detail::packLit4("CA"), "packSlotName4 valid CA");

    const int emptyName[4] = {0, 0, 0, 0};
    const uint32_t uEmpty = px::detail::packSlotName4(emptyName, len);
    check(len == 0 && uEmpty == 0u, "packSlotName4 empty name");

    const int wrapCA[4] = {256 + ('C' - 32), 'A' - 32, 0, 0};
    const uint32_t uWrap = px::detail::packSlotName4(wrapCA, len);
    check(len == -1 && uWrap == 0u, "packSlotName4 rejects ch > 95 (mod-256 wrap)");

    const int overflowName[4] = {INT_MAX, 0, 0, 0};
    const uint32_t uOvf = px::detail::packSlotName4(overflowName, len);
    check(len == -1 && uOvf == 0u, "packSlotName4 rejects INT_MAX without signed overflow");

    const int negName[4] = {-1, 'C' - 32, 'A' - 32, 0};
    const uint32_t uNeg = px::detail::packSlotName4(negName, len);
    check(len == -1 && uNeg == 0u, "packSlotName4 rejects negative ch");

    const int minName[4] = {INT_MIN, 0, 0, 0};
    const uint32_t uMin = px::detail::packSlotName4(minName, len);
    check(len == -1 && uMin == 0u, "packSlotName4 rejects INT_MIN");
  }

  // 2. px::frames null names guard and out-of-range atom name rejection.
  {
    of3::Layout L;
    L.n = 1;
    L.dense = 3;
    L.exists = {1, 1, 1};
    L.protein = {1};
    L.dna = {0};
    L.rna = {0};
    L.ligand = {0};
    L.atomized = {0};
    L.start = {0};

    expectThrows<std::invalid_argument>([&] {
      return px::frames(L, nullptr, nullptr, nullptr, nullptr);
    }, "px::frames throws invalid_argument when non-atomized token has names == nullptr");

    // Corrupt atom names with ch > 95 (wrap to N/CA/C), ch = INT_MAX, and ch < 0 must not match backbone atoms.
    std::vector<int> badNames(12, 0);
    badNames[0] = 256 + ('N' - 32);
    badNames[4] = 256 + ('C' - 32);
    badNames[5] = 'A' - 32;
    badNames[8] = -1;
    badNames[9] = 'C' - 32;
    const px::Frames fBad = px::frames(L, badNames.data(), nullptr, nullptr, nullptr);
    check(fBad.has[0] == 0 && fBad.centre[0] == -1, "px::frames ignores wrapped/negative atom names");

    std::vector<int> ovfNames(12, 0);
    ovfNames[0] = INT_MAX;
    const px::Frames fOvf = px::frames(L, ovfNames.data(), nullptr, nullptr, nullptr);
    check(fOvf.has[0] == 0 && fOvf.centre[0] == -1, "px::frames ignores INT_MAX atom name without UB");

    // Positive control: valid N, CA, C protein residue still produces a valid frame.
    std::vector<int> okNames(12, 0);
    setName(okNames, 0, "N");
    setName(okNames, 1, "CA");
    setName(okNames, 2, "C");
    const px::Frames fOk = px::frames(L, okNames.data(), nullptr, nullptr, nullptr);
    check(fOk.has[0] == 1 && fOk.centre[0] == 1 && fOk.f[0] == std::array<int, 3>{0, 1, 2},
          "px::frames valid protein positive control");

    // Positive control: all-atomized layout does not require names pointer.
    of3::Layout La;
    La.n = 3;
    La.dense = 1;
    La.exists = {1, 1, 1};
    La.protein = {0, 0, 0};
    La.atomized = {1, 1, 1};
    La.start = {0, 1, 2};
    const float refPos[9] = {0.f, 0.f, 0.f,  3.f, 0.f, 0.f,  0.f, 4.f, 0.f};
    const float refMask[3] = {1.f, 1.f, 1.f};
    const int uid[3] = {7, 7, 7};
    const px::Frames fAtom = px::frames(La, nullptr, refPos, refMask, uid);
    check(fAtom.has[0] == 1 && fAtom.has[1] == 1 && fAtom.has[2] == 1,
          "px::frames all-atomized layout succeeds with names == nullptr");
  }

  // 3. px::resolve negative dimensions, null pointers, and out-of-range atom name skipping.
  {
    const std::string bondPath =
        "/tmp/pxloss_name_null_guards_test_" + std::to_string((long long)getpid()) + ".txt";
    {
      std::ofstream f(bondPath);
      f << "1 10 CA 1 10 CB\n";
    }

    const std::vector<float> exists = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<int> names(5 * 4, 0);
    // Slot 0: valid CA; Slot 1: wrapped CA (ch > 95); Slot 2: valid CB;
    // Slot 3: negative ch + CB; Slot 4: INT_MAX.
    setName(names, 0, "CA");
    names[1 * 4 + 0] = 256 + ('C' - 32);
    names[1 * 4 + 1] = 'A' - 32;
    setName(names, 2, "CB");
    names[3 * 4 + 0] = -5;
    names[3 * 4 + 1] = 'C' - 32;
    names[3 * 4 + 2] = 'B' - 32;
    names[4 * 4 + 0] = INT_MAX;
    const std::vector<int> asym = {1}, ri = {10};

    expectThrows<std::invalid_argument>([&] {
      return px::resolve(bondPath, -1, 5, exists.data(), names.data(), asym.data(), ri.data());
    }, "px::resolve rejects n < 0");
    expectThrows<std::invalid_argument>([&] {
      return px::resolve(bondPath, 1, -5, exists.data(), names.data(), asym.data(), ri.data());
    }, "px::resolve rejects dense < 0");
    expectThrows<std::invalid_argument>([&] {
      return px::resolve(bondPath, 1, 5, (const float*)nullptr, names.data(), asym.data(), ri.data());
    }, "px::resolve rejects null exists");
    expectThrows<std::invalid_argument>([&] {
      return px::resolve(bondPath, 1, 5, exists.data(), (const int*)nullptr, asym.data(), ri.data());
    }, "px::resolve rejects null names");
    expectThrows<std::invalid_argument>([&] {
      return px::resolve(bondPath, 1, 5, exists.data(), names.data(), (const int*)nullptr, ri.data());
    }, "px::resolve rejects null asym");
    expectThrows<std::invalid_argument>([&] {
      return px::resolve(bondPath, 1, 5, exists.data(), names.data(), asym.data(), (const int*)nullptr);
    }, "px::resolve rejects null ri");

    // Corrupt slots 1, 3, 4 must be skipped rather than overwriting valid slots 0 ("CA") and 2 ("CB").
    const px::Bonds resolved = px::resolve(bondPath, 1, 5, exists.data(), names.data(), asym.data(), ri.data());
    check(resolved.size() == 1 && resolved[0][0] == 0 && resolved[0][1] == 2,
          "px::resolve skips out-of-range atom name slots and preserves valid slots {0, 2}");

    // Empty bonds file with n == 0, dense == 0 and null pointers succeeds cleanly.
    const std::string emptyPath =
        "/tmp/pxloss_name_null_guards_empty_" + std::to_string((long long)getpid()) + ".txt";
    {
      std::ofstream f(emptyPath);
    }
    const px::Bonds emptyResolved =
        px::resolve(emptyPath, 0, 0, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (const int*)nullptr);
    check(emptyResolved.empty(), "px::resolve empty layout with empty bond file succeeds");

    std::remove(bondPath.c_str());
    std::remove(emptyPath.c_str());
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "pxloss_name_null_guards_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("PASS pxloss_name_null_guards_test");
  return 0;
}
