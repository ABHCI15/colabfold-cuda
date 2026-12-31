/* Regression tests for bounds & null-pointer guards in grad/recipe_rf3.h:
 *   1. Rf3Recipe::optimizer(): short frozen vector and null parameter pointers.
 *   2. Rf3Recipe::confidenceTruth(): short predMask and negative n/dense.
 *   3. Rf3Recipe::heldDigest(): null os and null parameter / weight pointers.
 *   4. Valid positive controls for optimizer(), confidenceTruth(), and heldDigest().
 *
 * Compile & run:
 *   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all \
 *     -Igrad grad/recipe_rf3_bounds_test.cpp -o /tmp/recipe_rf3_bounds_test && /tmp/recipe_rf3_bounds_test
 */
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
inline int cudaMemcpy(void* dst, const void* src, size_t n, int) {
  if (n > 0) std::memcpy(dst, src, n);
  return 0;
}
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

template <typename Fn>
void expectInvalidArg(Fn&& fn, const char* msg) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  require(caught, msg);
}

void testOptimizerShortFrozen() {
  Rf3Recipe R;
  require(R.arg("--stage=confidence"), "arg --stage=confidence");
  require(R.configure("rosettafold3", false), "configure rosettafold3 confidence");

  const g::real w0[2] = {1.0f, 2.0f};
  const g::real w1[2] = {3.0f, 4.0f};
  ParamStub p0{"confidence.head", 2, w0};
  ParamStub p1{"trunk.weight", 2, w1};
  OptimizerSetup o;
  o.ps.all = {&p0, &p1};
  o.opt.frozen = {0};  // shorter than o.ps.all.size() == 2

  expectInvalidArg([&] { (void)R.optimizer(o); }, "optimizer short frozen must throw invalid_argument");
  require(o.opt.frozen.size() == 1 && o.opt.frozen[0] == 0, "optimizer short frozen must not mutate frozen");
  std::printf("PASS optimizer-short-frozen\n");
}

void testOptimizerNullParam() {
  Rf3Recipe R;
  require(R.arg("--stage=confidence"), "arg --stage=confidence");
  require(R.configure("rosettafold3", false), "configure rosettafold3 confidence");

  const g::real w0[1] = {1.0f};
  ParamStub p0{"trunk.weight", 1, w0};
  OptimizerSetup o;
  o.ps.all = {&p0, nullptr};
  o.opt.frozen = {0, 0};

  expectInvalidArg([&] { (void)R.optimizer(o); }, "optimizer null param pointer must throw invalid_argument");
  require(o.opt.frozen[0] == 0 && o.opt.frozen[1] == 0, "optimizer null param must not partially freeze");
  std::printf("PASS optimizer-null-param\n");
}

void testConfidenceTruthShortPredMask() {
  Rf3Recipe R;
  Of3Recipe::Ex ex;
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::mt19937_64 gen(7);

  Example eShort;
  eShort.n = 2;
  eShort.dense = 2;
  eShort.predMask = {1.0f};  // shorter than e.atoms() == 4
  expectInvalidArg([&] { R.confidenceTruth(ex, P, keep, xp, eShort, gen); },
                   "confidenceTruth short predMask must throw invalid_argument");

  Example eNegN;
  eNegN.n = -1;
  eNegN.dense = 2;
  expectInvalidArg([&] { R.confidenceTruth(ex, P, keep, xp, eNegN, gen); },
                   "confidenceTruth negative e.n must throw invalid_argument");

  Example eNegDense;
  eNegDense.n = 2;
  eNegDense.dense = -1;
  expectInvalidArg([&] { R.confidenceTruth(ex, P, keep, xp, eNegDense, gen); },
                   "confidenceTruth negative e.dense must throw invalid_argument");

  std::printf("PASS confidence-truth-bounds\n");
}

void testHeldDigestNulls() {
  // 1. os == nullptr
  {
    Rf3Recipe R;
    expectInvalidArg([&] { (void)R.heldDigest(); }, "heldDigest with null os must throw invalid_argument");
  }
  // 2. null parameter pointer in os->ps.all
  {
    Rf3Recipe R;
    OptimizerSetup o;
    o.ps.all = {nullptr};
    require(R.optimizer(o), "structure-stage optimizer sets os");
    expectInvalidArg([&] { (void)R.heldDigest(); }, "heldDigest with null param pointer must throw invalid_argument");
  }
  // 3. non-empty parameter with null weight pointer
  {
    Rf3Recipe R;
    ParamStub pNullW{"trunk.weight", 4, nullptr};
    OptimizerSetup o;
    o.ps.all = {&pNullW};
    require(R.optimizer(o), "structure-stage optimizer sets os");
    expectInvalidArg([&] { (void)R.heldDigest(); }, "heldDigest with null weight pointer must throw invalid_argument");
  }
  std::printf("PASS held-digest-nulls\n");
}

void testValidControls() {
  Rf3Recipe R;
  require(R.arg("--stage=confidence"), "arg --stage=confidence");
  require(R.configure("rosettafold3", false), "configure rosettafold3 confidence");

  g::real wConf[2] = {1.0f, 2.0f};
  g::real wTrunk[2] = {3.0f, 4.0f};
  ParamStub pConf{"confidence.head", 2, wConf};
  ParamStub pTrunk{"trunk.weight", 2, wTrunk};
  ParamStub pEmpty{"trunk.empty", 0, nullptr};
  OptimizerSetup o;
  o.ps.all = {&pConf, &pTrunk, &pEmpty};
  o.opt.frozen = {0, 0, 0};

  require(R.optimizer(o), "valid confidence optimizer succeeds");
  require(o.opt.frozen[0] == 0 && o.opt.frozen[1] == 1 && o.opt.frozen[2] == 1,
          "only non-confidence params frozen");

  const uint64_t h0 = R.heldDigest();
  wConf[0] = 99.0f;  // confidence param is not held
  require(R.heldDigest() == h0, "changing confidence head weight must not change heldDigest");
  wTrunk[0] = 42.0f;  // held param changed
  require(R.heldDigest() != h0, "changing held trunk weight must change heldDigest");

  Of3Recipe::Ex ex;
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::mt19937_64 gen(7);
  Example eOk;
  eOk.n = 2;
  eOk.dense = 2;
  eOk.predMask = {1.0f, 0.0f, 1.0f, 1.0f};
  R.confidenceTruth(ex, P, keep, xp, eOk, gen);

  std::printf("PASS valid-controls\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  auto run = [&](const char* name, void (*fn)()) {
    if (only.empty() || only == name) fn();
  };
  run("optimizer-short-frozen", testOptimizerShortFrozen);
  run("optimizer-null-param", testOptimizerNullParam);
  run("confidence-truth-short-predmask", testConfidenceTruthShortPredMask);
  run("held-digest-nulls", testHeldDigestNulls);
  run("valid-controls", testValidControls);
  std::printf("recipe_rf3_bounds_test: ok\n");
  return 0;
}
