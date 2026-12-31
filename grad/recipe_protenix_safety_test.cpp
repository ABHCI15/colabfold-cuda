// Pure-CPU regression tests for safety & bounds guards in grad/recipe_protenix.h:
//   1. cycleRows() negative/zero e.P and S guard (no uniform_int_distribution UB / length_error).
//   2. templateDraw() negative/zero l guard (no size_t wraparound).
//   3. lineWeight() copies <= 0 division-by-zero guard.
//   4. cropTokens() negative n and short Layout/Example buffer guards.
#include "of3loss.h"
#include "of3perm.h"

#include <algorithm>
#include <array>
#include <cmath>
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

namespace g {
using real = float;
namespace af3 {
struct ConfidenceHead {
  int PB = 50, NB = 64;
};
}  // namespace af3
}  // namespace g

struct Dev {};
struct Sampler {};
struct ParamStub {
  std::string name;
};
struct ParamSetStub {
  std::vector<ParamStub*> all;
};
struct OptStub {
  std::vector<char> frozen;
};
struct OptimizerSetup {
  ParamSetStub& ps;
  OptStub& opt;
};
struct CropWeights {
  double contiguous = 0.2, spatial = 0.4, interface = 0.4;
};
struct Losses {
  double total = 0, diffusion = 0, mse = 0, bond = 0, lddt = 0, distogram = 0;
  double plddt = 0, pde = 0, pae = 0, resolved = 0;
};
struct Example {
  std::string input = "test", set = "pdb";
  int n = 0, dense = 4, P = 0;
  double resolution = 2.0, weight = 1.0, copies = 1.0;
  bool ion = false;
  std::vector<int> preferred;
  std::vector<int> asym, uid, names, isDna, isRna, isLigand;
  std::vector<int> msaCode;
  std::vector<float> msaDel, msaMask;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm;
  std::vector<float> refPos, refMask;
  std::vector<std::array<int, 2>> atomBonds;
  size_t atoms() const { return (size_t)n * (size_t)dense; }
};

inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, CropWeights, std::mt19937_64&, std::string&) { return {}; }

#include "recipe_protenix.h"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

template <class Fn>
void expectInvalidArg(Fn&& fn, const char* label) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << label << ": expected std::invalid_argument, got: " << e.what() << "\n";
    std::exit(1);
  }
  std::cerr << "FAIL: " << label << ": expected std::invalid_argument, succeeded\n";
  std::exit(1);
}

}  // namespace

int main() {
  ProtenixRecipe R;
  std::mt19937_64 gen(2026);

  // 1. cycleRows with P <= 0 or S <= 0 must return {} cleanly.
  {
    Example e; e.P = 4;
    require(R.cycleRows(e, gen, -1).empty(), "cycleRows(S=-1) must return empty");
    require(R.cycleRows(e, gen, 0).empty(), "cycleRows(S=0) must return empty");
    e.P = 0;
    require(R.cycleRows(e, gen, 4).empty(), "cycleRows(P=0) must return empty");
    e.P = -5;
    require(R.cycleRows(e, gen, 4).empty(), "cycleRows(P=-5) must return empty");
    e.P = 4;
    const auto rows = R.cycleRows(e, gen, 2);
    require(!rows.empty() && rows.size() <= 2, "cycleRows baseline");
  }

  // 2. templateDraw with l <= 0 must return {} cleanly.
  {
    require(R.templateDraw(-1, 0, gen).empty(), "templateDraw(-1) must return empty");
    require(R.templateDraw(-100, 0, gen).empty(), "templateDraw(-100) must return empty");
    require(R.templateDraw(0, 0, gen).empty(), "templateDraw(0) must return empty");
    require(R.templateDraw(6, 0, gen).size() == 4, "templateDraw(6) baseline");
  }

  // 3. lineWeight with copies <= 0 must throw std::invalid_argument (not return +inf/NaN).
  {
    Example e; e.ion = false; e.weight = 1.0; e.copies = 0.0;
    expectInvalidArg([&] { (void)R.lineWeight(e); }, "lineWeight copies=0");
    e.copies = -2.0;
    expectInvalidArg([&] { (void)R.lineWeight(e); }, "lineWeight copies=-2");
    e.ion = true; e.copies = 0.0;
    require(R.lineWeight(e) == 0.0, "lineWeight ion=true returns 0");
    e.ion = false; e.weight = 6.0; e.copies = 3.0;
    require(R.lineWeight(e) == 2.0, "lineWeight baseline");
  }

  // 4. cropTokens with negative n or short Layout/Example arrays must throw std::invalid_argument.
  {
    Example e; e.n = -1;
    of3::Layout L;
    std::string strat;
    expectInvalidArg([&] { (void)R.cropTokens(e, L, 16, gen, strat); }, "cropTokens negative n");

    Example e2; e2.n = 2; e2.dense = 1;
    e2.asym = {0};  // too short
    e2.uid = {0, 1};
    of3::Layout L2;
    L2.atomized = {0, 0}; L2.start = {0, 0}; L2.lddtRep = {0, 0}; L2.exists = {1, 1};
    expectInvalidArg([&] { (void)R.cropTokens(e2, L2, 16, gen, strat); }, "cropTokens short asym");

    Example e3; e3.n = 2; e3.dense = 1;
    e3.asym = {0, 0}; e3.uid = {0, 1};
    of3::Layout L3;
    L3.atomized = {0};  // too short
    L3.start = {0, 0}; L3.lddtRep = {0, 0}; L3.exists = {1, 1};
    expectInvalidArg([&] { (void)R.cropTokens(e3, L3, 16, gen, strat); }, "cropTokens short atomized");
  }

    // 5. dense > 1 short-uid regression (base.uid is per-atom n * dense, not per-token n)
  {
    Example base;
    base.n = 2; base.dense = 24;
    base.asym = {0, 0};
    base.uid.assign(2, 0);  // too short: needs 2 * 24 = 48
    of3::Layout L;
    L.atomized.assign(2, 0); L.start = {0, 24}; L.lddtRep = {0, 24};
    L.exists.assign(48, 1);
    base.xt.assign(48 * 3, 0.0); base.gm.assign(48, 1.0);
    std::string strat;
    expectInvalidArg([&] { (void)R.cropTokens(base, L, 2, gen, strat); }, "cropTokens dense=24 short uid");
    base.dense = -1;
    expectInvalidArg([&] { (void)R.cropTokens(base, L, 2, gen, strat); }, "cropTokens negative dense");
    base.dense = 24;
    base.uid.assign(48, 0);
    L.lddtRep = {0, 48};  // out-of-range centre index
    expectInvalidArg([&] { (void)R.cropTokens(base, L, 2, gen, strat); }, "cropTokens OOB centre");
  }

  std::printf("recipe_protenix_safety_test: ok\n");
  return 0;
}
