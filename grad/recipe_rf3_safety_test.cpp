/* Regression tests for safety & correctness guards in grad/recipe_rf3.h:
 *   1. Rf3Recipe::isFrameAtom() signed int32 overflow (INT_MAX + 32) and
 *      modulo-256 wraparound aliasing (302 -> 'N').
 *   2. Rf3Recipe::prepare() NaN pLDDT masking on monomer distillation entries.
 *   3. Rf3Recipe::prepare(), cycleRows(), mirrorProb(), and atomizeDraw() bounds.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off -D_USE_MATH_DEFINES -pthread \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Igrad \
 *     grad/recipe_rf3_safety_test.cpp -o /tmp/rrf3_s && /tmp/rrf3_s
 */
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "of3loss.h"
#include "of3perm.h"
#include "rf3sym.h"

namespace g {
using real = float;
namespace af3 { struct ConfidenceHead { int PB = 50, NB = 64; }; }
}  // namespace g

struct Example {
  int n = 0, P = 0, dense = 0;
  double resolution = 2.0, weight = 1.0;
  std::string set = "pdb", input = "test", chiralsPath = "c";
  std::vector<int> asym, keyAsym, ri, aatype, isDna, isRna, isLigand, isMod, idNames, names, refElement, preferred, msaCode;
  std::vector<float> msaDel, msaMask, predMask, bonds;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm, bf;
  of3::PermInput perm;
  size_t atoms() const { return (size_t)n * (size_t)dense; }
};
struct ParamStub { std::string name; size_t n = 0; const g::real* w = nullptr; };
enum { cudaMemcpyDeviceToHost = 0 };
inline int cudaMemcpy(void*, const void*, size_t, int) { return 0; }
#define GK(x) (void)(x)
struct ParamSetStub { std::vector<ParamStub*> all; };
struct OptStub { std::vector<int> frozen; };
struct OptimizerSetup { ParamSetStub ps; mutable OptStub opt; };
struct Dev {};
struct Sampler {};
struct Losses {
  double total = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, mse = 0, bond = 0, lddt = 0;
};
struct CropWeights { double a = 0, b = 0, c = 0; };

inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, CropWeights, std::mt19937_64&, std::string&, int* = nullptr) { return {}; }

#include "recipe_rf3.h"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Rf3Recipe::isFrameAtom() signed int32 overflow & mod-256 wraparound aliasing
  {
    const int qMax[4] = {INT_MAX, 0, 0, 0};
    require(!Rf3Recipe::isFrameAtom(qMax, false), "INT_MAX must not overflow or match frame atom");

    const int qAlias[4] = {256 + ('N' - 32), 0, 0, 0};
    require(!Rf3Recipe::isFrameAtom(qAlias, false), "302 must not wrap mod-256 to alias 'N'");

    const int qNeg[4] = {-1, 'N' - 32, 0, 0};
    require(!Rf3Recipe::isFrameAtom(qNeg, false), "negative encoded char must return false");

    // Controls: genuine protein & nucleic frame atoms still match.
    const int qN[4] = {'N' - 32, 0, 0, 0};
    const int qCA[4] = {'C' - 32, 'A' - 32, 0, 0};
    const int qC1p[4] = {'C' - 32, '1' - 32, '\'' - 32, 0};
    require(Rf3Recipe::isFrameAtom(qN, false), "valid N matches");
    require(Rf3Recipe::isFrameAtom(qCA, false), "valid CA matches");
    require(Rf3Recipe::isFrameAtom(qC1p, true), "valid C1' matches");
  }
  std::printf("PASS Rf3Recipe::isFrameAtom overflow & aliasing guard\n");

  // 2. Rf3Recipe::prepare() NaN pLDDT on monomer distillation must mask atom (not stay resolved)
  {
    Rf3Recipe R;
    Example e;
    e.chiralsPath = "c";
    e.set = "monomer";
    e.n = 5;
    e.dense = 1;
    e.keyAsym = {1, 1, 1, 1, 1};
    e.ri = {1, 2, 3, 4, 5};
    e.isLigand = e.isDna = e.isRna = {0, 0, 0, 0, 0};
    e.predMask = {1.f, 1.f, 1.f, 1.f, 1.f};
    e.idNames = {'N' - 32, 0, 0, 0,  'N' - 32, 0, 0, 0,  'N' - 32, 0, 0, 0,
                 'N' - 32, 0, 0, 0,  'N' - 32, 0, 0, 0};
    e.gm = {1.0, 1.0, 1.0, 1.0, 1.0};
    e.bf = {std::numeric_limits<double>::quiet_NaN(), 90.0, 90.0, 90.0, 90.0};
    const bool kept = R.prepare(e);
    require(kept && e.gm[0] == 0.0 && e.gm[1] == 1.0,
            "monomer NaN pLDDT must be masked to gm[0] == 0.0 while >= 70 stays resolved");
  }
  std::printf("PASS Rf3Recipe::prepare NaN pLDDT masking\n");

  // 3. Bounds & negative-dimension guards in prepare(), cycleRows(), mirrorProb(), atomizeDraw()
  {
    Rf3Recipe R;
    std::mt19937_64 gen(42);
    auto expectBadArg = [](auto&& fn, const char* msg) {
      bool caught = false;
      try { fn(); } catch (const std::invalid_argument&) { caught = true; }
      require(caught, msg);
    };

    Example eNeg; eNeg.P = 4;
    require(R.cycleRows(eNeg, gen, -1).empty(), "cycleRows(S=-1) must return empty without length_error");
    eNeg.P = -2;
    require(R.cycleRows(eNeg, gen, 2).empty(), "cycleRows(P=-2) must return empty without length_error");

    Example eShortDna; eShortDna.n = 2; eShortDna.isDna = {0}; eShortDna.isRna = {0, 0};
    expectBadArg([&] { (void)R.mirrorProb(eShortDna); }, "mirrorProb short isDna must throw");

    Example eShortAt; eShortAt.n = 2; eShortAt.aatype = {0};
    expectBadArg([&] { (void)R.atomizeDraw(eShortAt, gen); }, "atomizeDraw short aatype must throw");

    Example eShortBf;
    eShortBf.chiralsPath = "c"; eShortBf.set = "monomer"; eShortBf.n = 4; eShortBf.dense = 1;
    eShortBf.gm = {1, 1, 1, 1};
    expectBadArg([&] { (void)R.prepare(eShortBf); }, "prepare empty bf on monomer must throw, not deref null");

    Example eNegDense;
    eNegDense.chiralsPath = "c"; eNegDense.n = 2; eNegDense.dense = -1;
    expectBadArg([&] { (void)R.prepare(eNegDense); }, "prepare negative dense must throw");
  }
  std::printf("PASS Rf3Recipe prepare/cycleRows/mirrorProb/atomizeDraw bounds\n");
  return 0;
}
