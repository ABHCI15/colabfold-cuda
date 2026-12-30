/* Regression tests for safety & bounds guards in grad/recipe_of3.h:
 *   1. templateDraw() negative l guard (no uniform_int_distribution UB / wraparound)
 *      and diffusionLoss() nSamples <= 0 division-by-zero guard.
 *   2. msaStep() negative dimension and buffer-size validation (no null-offset UB / OOB).
 *   3. begin(), lddtMask(), and optimizer() vector bounds checks.
 *
 * Compile & run:
 *   c++ -std=c++17 -O1 -Wall -Wextra -Werror -ffp-contract=off \
 *     -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE \
 *     -fsanitize=undefined -fno-sanitize-recover=all -Igrad \
 *     grad/recipe_of3_safety_test.cpp -o /tmp/ro3_s && /tmp/ro3_s
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct Example {
  int n = 0, P = 0, dense = 0;
  double resolution = 2.0, weight = 1.0;
  std::string set = "pdb";
  std::vector<int> asym, isDna, isRna, isLigand, msaCode;
  std::vector<float> msaDel, msaMask;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm;
  size_t atoms() const { return (size_t)n * (size_t)dense; }
};
struct ParamStub { std::string name; };
struct ParamSetStub { std::vector<ParamStub*> all; };
struct OptStub { std::vector<int> frozen; };
struct OptimizerSetup { ParamSetStub ps; mutable OptStub opt; };
struct Dev {};
struct Sampler {};
struct Losses {
  double total = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, mse = 0, bond = 0, lddt = 0;
};
struct CropWeights { double a = 0, b = 0, c = 0; };
namespace g {
using real = float;
namespace af3 { struct ConfidenceHead { int PB = 50, NB = 64; }; }
}  // namespace g
namespace of3 {
struct Layout {};
struct PermInput {};
struct DiffusionWeights { double mse = 4, bond = 0, lddt = 4, dna = 5, rna = 5, ligand = 10, sigmaData = 16; bool rf3Lddt = false; };
struct DiffOut { double mse = 0, bond = 0, lddt = 0, total = 0; };
inline void permuteTruth(const PermInput&, const std::vector<int>&, const std::vector<double>&, std::vector<double>&, std::vector<double>&, void*, bool) {}
inline double distogramLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
inline double plddtLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
inline double pdeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
inline double paeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
inline double resolvedLoss(const Layout&, const std::vector<double>&, const g::real*, double, double*) { return 0; }
inline DiffOut diffusionLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, double, const DiffusionWeights&, std::vector<double>*, double, const std::function<double(double, std::vector<double>*)>&, const std::vector<double>*) { return {}; }
}  // namespace of3
inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, CropWeights, std::mt19937_64&, std::string&) { return {}; }

#include "recipe_of3.h"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class F>
void expectInvalidArg(F&& fn, const char* msg) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  require(false, msg);
}

}  // namespace

int main() {
  Of3Recipe R;
  std::mt19937_64 gen(42);

  // 1. templateDraw() negative l & diffusionLoss() nSamples <= 0
  {
    require(R.templateDraw(-1, 10, gen).empty(), "templateDraw(l=-1) must return empty without UB/length_error");
    require(R.templateDraw(0, 10, gen).empty(), "templateDraw(l=0) must return empty");

    Of3Recipe::Ex x;
    Example e;
    of3::Layout lay;
    Losses L;
    std::vector<double> xp, dx;
    expectInvalidArg([&] { R.diffusionLoss(x, e, lay, xp, 1.0, dx, 0, {}, L); },
                     "diffusionLoss(nSamples=0) must throw");
    expectInvalidArg([&] { R.diffusionLoss(x, e, lay, xp, 1.0, dx, -4, {}, L); },
                     "diffusionLoss(nSamples=-4) must throw");
  }
  std::printf("PASS Of3Recipe templateDraw & diffusionLoss guards\n");

  // 2. msaStep() negative dimensions & short MSA buffers (prevents null-offset UB and OOB)
  {
    Example eNeg; eNeg.n = -1; eNeg.P = 1;
    expectInvalidArg([&] { R.msaStep(eNeg, gen); }, "msaStep negative e.n must throw");

    Example eShortPaired; eShortPaired.n = 1; eShortPaired.P = 4; eShortPaired.asym = {0}; eShortPaired.msaPaired = {1};
    expectInvalidArg([&] { R.msaStep(eShortPaired, gen); }, "msaStep short msaPaired must throw");

    Example eEmptyMask; eEmptyMask.n = 2; eEmptyMask.P = 2; eEmptyMask.asym = {0, 0}; eEmptyMask.msaPaired = {1, 0};
    expectInvalidArg([&] { R.msaStep(eEmptyMask, gen); }, "msaStep empty msaMask must throw without null-offset UB");

    Example eShortDel; eShortDel.n = 1; eShortDel.P = 2; eShortDel.asym = {0}; eShortDel.msaPaired = {1, 0};
    eShortDel.msaCode = {0, 0}; eShortDel.msaMask = {1.f, 1.f}; eShortDel.msaDel = {0.f};
    expectInvalidArg([&] { R.msaStep(eShortDel, gen); }, "msaStep short msaDel must throw");
  }
  std::printf("PASS Of3Recipe::msaStep bounds\n");

  // 3. begin(), lddtMask(), and optimizer() vector bounds checks
  {
    Example full, eBad;
    full.set = "disordered";
    eBad.n = 2; eBad.dense = 1; eBad.isDna = {0}; eBad.isRna = {0, 0}; eBad.isLigand = {0, 0};
    of3::Layout lay;
    expectInvalidArg([&] { (void)R.begin(full, eBad, lay, gen, false); }, "begin short isDna must throw");

    Of3Recipe::Ex xShort; xShort.lossAtom = {1.0};
    Example eGm; eGm.gm = {1.0, 1.0, 1.0};
    expectInvalidArg([&] { (void)R.lddtMask(xShort, eGm); }, "lddtMask short lossAtom must throw");

    Of3Recipe R3; R3.stage = "finetune3";
    ParamStub p0{"trunk.w"};
    OptimizerSetup os; os.ps.all = {&p0};
    expectInvalidArg([&] { (void)R3.optimizer(os); }, "optimizer short frozen must throw");
  }
  std::printf("PASS Of3Recipe begin/lddtMask/optimizer bounds\n");
  return 0;
}
