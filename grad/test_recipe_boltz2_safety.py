"""Pure-CPU regression test for safety & bounds guards in grad/recipe_boltz2.h.

Strips CUDA-only kernel syntax (boltz2contact.cuh include and <<<...>>> launches) into a temporary
header copy and compiles the real Boltz2Recipe host methods with g++ -std=c++17 (ASan+UBSan).
Run from repository root: python3 grad/test_recipe_boltz2_safety.py
"""
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
HEADER = REPO / "grad" / "recipe_boltz2.h"

DRIVER_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <memory>
#include <vector>

#define __global__
struct Dim3Stub { unsigned x = 0; };
static Dim3Stub blockIdx, blockDim, threadIdx;
static int STREAM = 0;
constexpr int cudaMemcpyHostToDevice = 0;
constexpr int cudaMemcpyDeviceToHost = 1;
inline int cudaMemsetAsync(void*, int, size_t, int) { return 0; }
inline int cudaMemcpyAsync(void*, const void*, size_t, int, int) { return 0; }
inline int cudaMemcpy(void*, const void*, size_t, int) { return 0; }
inline int cudaStreamSynchronize(int) { return 0; }
#define GK(x) (void)(x)

struct MetaStub {
  bool has(const std::string&) const { return false; }
  double meta(const std::string&) const { return 0.0; }
  bool flag(const std::string&) const { return false; }
};
static MetaStub M;

struct Example {
  int n = 0, P = 0, dense = 0, profW = 33;
  double resolution = 2.0, weight = 1.0;
  std::string set = "pdb", method = "other", input = "test";
  std::vector<int> asym, ri, aatype, isDna, isRna, isLigand, isMod, preferred, msaCode;
  std::vector<int> names;
  std::vector<float> msaDel, msaMask, profile, delMean;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm, bf;
  std::vector<int> bfMask;
  size_t atoms() const { return (size_t)n * (size_t)dense; }
};
static bool gKeepMsaRowsEntered = false;
// Mirrors grad/train_core.cuh:995-1007 (reads source vectors before swapping outputs).
inline void keepMsaRows(Example& e, const std::vector<int>& rows) {
  gKeepMsaRowsEntered = true;
  const int n = e.n;
  std::vector<int> code(rows.size() * (size_t)n);
  std::vector<float> del(rows.size() * (size_t)n), mask(rows.size() * (size_t)n);
  std::vector<char> pr(rows.size());
  std::vector<unsigned char> cell(e.msaPairedCell.empty() ? 0 : rows.size() * (size_t)n);
  for (size_t k = 0; k < rows.size(); ++k) {
    pr[k] = e.msaPaired[(size_t)rows[k]];
    if (n > 0) {
      std::copy_n(&e.msaCode[(size_t)rows[k] * (size_t)n], n, &code[k * (size_t)n]);
      std::copy_n(&e.msaDel[(size_t)rows[k] * (size_t)n], n, &del[k * (size_t)n]);
      std::copy_n(&e.msaMask[(size_t)rows[k] * (size_t)n], n, &mask[k * (size_t)n]);
      if (!cell.empty()) std::copy_n(&e.msaPairedCell[(size_t)rows[k] * (size_t)n], n, &cell[k * (size_t)n]);
    }
  }
  e.msaCode.swap(code); e.msaDel.swap(del); e.msaMask.swap(mask);
  e.msaPaired.swap(pr); e.msaPairedCell.swap(cell);
  e.P = (int)rows.size();
}

namespace g {
using real = float;
inline int blocks(size_t) { return 1; }
struct Param { std::string name; size_t n = 0; real* w = nullptr; real* g = nullptr; };
struct ContactConditioning {
  int C = 1;
  Param unspecified, unselected, W, b;
  template <class Fn> void each(const std::string& pfx, Fn&& fn) {
    fn(pfx + "u", unspecified, 1); fn(pfx + "s", unselected, 1); fn(pfx + "W", W, 1); fn(pfx + "b", b, 1);
  }
};
struct ContactInput { template <class T> void upload(const T&) {} };
struct Scratch {};
template <class Fn> inline void forEachParam(ContactConditioning&, const std::string&, Fn&&) {}
struct ArenaStub {
  real* get(size_t) { return nullptr; }
  real* zeros(size_t) { return nullptr; }
};
static ArenaStub ARENA;
inline void contactForward(const ContactConditioning&, const ContactInput&, real*) {}
inline void contactBackward(const ContactConditioning&, const ContactInput&, const real*) {}
inline std::vector<real> host(const real*, size_t n) { return std::vector<real>(n, 0.f); }
inline void add(real*, const real*, size_t) {}
namespace af3 {
struct ConfidenceHead { int PB = 50, NB = 64, dense = 1; };
struct Model { ContactConditioning trunkCond, confCond; };
}  // namespace af3
}  // namespace g
inline g::real* dzeros(size_t) { return nullptr; }
inline void dfree(void*) {}
struct BundleParamStub { std::string name; size_t n = 0; g::real* w = nullptr; g::real* g = nullptr; };
struct BundleMapStub {
  std::vector<BundleParamStub> params;
  int index(const std::string& nm) const { for (size_t i = 0; i < params.size(); ++i) if (params[i].name == nm) return (int)i; return -1; }
};
struct ParamSetStub { std::vector<g::Param*> all; };
struct OptStub {
  std::vector<int> frozen;
  std::vector<double> decay;
  void setDecay(const std::vector<float>&) {}
};
struct OptimizerSetup {
  BundleMapStub bm;
  ParamSetStub ps;
  mutable OptStub opt;
  std::vector<int> confSource;
  bool hasResolved = true;
  int bfBins = 0;
  int Cs = 1;
  g::af3::Model* model = nullptr;
};
struct Dev {
  g::real* s = nullptr;
  g::real* z = nullptr;
  int n = 0;
  int cS = 0;
  int cZ = 0;
  std::shared_ptr<void> recipeData;
  g::real* zeros(size_t) { return nullptr; }
};
struct Sampler {
  std::vector<double> sigmas;
  double sigmaData = 16.0, sMin = 0.0, noiseScale = 1.0, stepScale = 1.0;
  bool realign = false, tail = false;
  const double* drawScales = nullptr;
  int nDraw = 0;
};
struct Losses {
  double total = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, bfactor = 0, mse = 0, lddt = 0;
};

#include "recipe_boltz2_host.inc"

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
  Boltz2Recipe R;
  std::mt19937_64 gen(12345);

  // 1. templateDraw with negative l must return {} cleanly (no uniform_int_distribution UB / length_error).
  R.useTemplates = true;
  for (int i = 0; i < 32; ++i) {
    std::mt19937_64 g1(100u + (unsigned)i);
    require(R.templateDraw(-1, 0, g1).empty(), "templateDraw(-1) must return empty");
    require(R.templateDraw(-50, 0, g1).empty(), "templateDraw(-50) must return empty");
    require(R.templateDraw(0, 0, g1).empty(), "templateDraw(0) must return empty");
  }

  // 2. cycleRows with negative S or negative e.P must return {} cleanly.
  {
    Example e; e.P = 4;
    require(R.cycleRows(e, gen, -1).empty(), "cycleRows(S=-1) must return empty");
    require(R.cycleRows(e, gen, 0).empty(), "cycleRows(S=0) must return empty");
    e.P = -3;
    require(R.cycleRows(e, gen, 4).empty(), "cycleRows(P=-3) must return empty");
    e.P = 4;
    require(R.cycleRows(e, gen, 2) == (std::vector<int>{0, 1}), "cycleRows baseline");
  }

  // 3. diffusionLoss with nSamples <= 0 must throw std::invalid_argument (not produce inf/NaN).
  {
    Boltz2Recipe::Ex ex{};
    Example e{};
    of3::Layout lay{};
    std::vector<double> xp, dx;
    Losses L{};
    expectInvalidArg([&] { R.diffusionLoss(ex, e, lay, xp, 1.0, dx, 0, {}, L); }, "diffusionLoss nSamples=0");
    expectInvalidArg([&] { R.diffusionLoss(ex, e, lay, xp, 1.0, dx, -2, {}, L); }, "diffusionLoss nSamples=-2");
  }

  // 4. msaStep negative dimensions and short source buffers must throw BEFORE keepMsaRows is entered.
  {
    auto makeValid = [](int P, int n, int W, bool withCell = false) {
      Example e;
      e.P = P; e.n = n; e.profW = W;
      e.msaPaired.assign((size_t)P, 0);
      e.msaCode.assign((size_t)P * (size_t)n, 0);
      e.msaDel.assign((size_t)P * (size_t)n, 1.f);
      e.msaMask.assign((size_t)P * (size_t)n, 1.f);
      if (withCell) e.msaPairedCell.assign((size_t)P * (size_t)n, 1);
      e.profile.assign((size_t)n * (size_t)W, 0.f);
      e.delMean.assign((size_t)n, 0.f);
      return e;
    };
    auto expectBeforeGather = [&](Example e, const char* label) {
      gKeepMsaRowsEntered = false;
      expectInvalidArg([&] { R.msaStep(e, gen); }, label);
      require(!gKeepMsaRowsEntered, label);
    };

    { Example e = makeValid(2, 3, 4); e.P = -1; expectBeforeGather(e, "msaStep negative P"); }
    { Example e = makeValid(2, 3, 4); e.n = -2; expectBeforeGather(e, "msaStep negative n"); }
    { Example e = makeValid(2, 3, 4); e.profW = -1; expectBeforeGather(e, "msaStep negative profW"); }
    { Example e = makeValid(4, 3, 4); e.msaPaired.resize(2); expectBeforeGather(e, "msaStep short msaPaired"); }
    { Example e = makeValid(4, 3, 4); e.msaCode.resize(5); expectBeforeGather(e, "msaStep short msaCode"); }
    { Example e = makeValid(4, 3, 4); e.msaDel.resize(5); expectBeforeGather(e, "msaStep short msaDel"); }
    { Example e = makeValid(4, 3, 4); e.msaMask.resize(5); expectBeforeGather(e, "msaStep short msaMask"); }
    { Example e = makeValid(4, 3, 4, true); e.msaPairedCell.resize(5); expectBeforeGather(e, "msaStep short msaPairedCell"); }
    { Example e = makeValid(4, 3, 4); e.delMean.resize(2); expectBeforeGather(e, "msaStep short delMean"); }
    { Example e = makeValid(4, 3, 4); e.profile.resize(10); expectBeforeGather(e, "msaStep short profile"); }
    // n == 0: short msaPaired still rejected before keepMsaRows; valid msaPaired succeeds cleanly.
    { Example e; e.P = 3; e.n = 0; e.profW = 4; e.msaPaired.resize(1); expectBeforeGather(e, "msaStep n=0 short msaPaired"); }
    {
      Example e; e.P = 3; e.n = 0; e.profW = 4; e.msaPaired.assign(3, 1);
      gKeepMsaRowsEntered = false;
      R.msaStep(e, gen);
      require(gKeepMsaRowsEntered && e.P >= 1 && e.P <= 3, "msaStep n=0 baseline");
    }
    {
      Example valid = makeValid(2, 2, 4, true);
      valid.msaCode = {0, 1, 0, 2};
      valid.msaDel = {0.f, 2.f, 2.f, 0.f};
      gKeepMsaRowsEntered = false;
      R.msaStep(valid, gen);
      require(gKeepMsaRowsEntered && valid.P >= 1 && std::isfinite(valid.delMean[0]), "msaStep baseline");
    }
  }

  // 5. optimizer confidence stage with short confSource/frozen must throw std::invalid_argument.
  {
    Boltz2Recipe rc;
    rc.confidence = true;
    rc.structure = false;
    g::Param p0{"trunk.w", 4, nullptr, nullptr};
    OptimizerSetup os;
    os.ps.all = {&p0};
    os.bm.params.push_back({"bfactor_head.0.weight", 4, nullptr, nullptr});
    os.bm.params.push_back({"bfactor_head.0.bias", 4, nullptr, nullptr});
    os.opt.decay.assign(1, 0.0);
    os.opt.frozen.clear();
    os.confSource = {0};
    os.bm.params[0].name = "bfactor_module.bfactor.weight";
    os.bm.params[1].name = "bfactor_module.bfactor.bias";
    rc.condOpt.pocketProp = 0.0; rc.condOpt.contactProp = 0.0;
    expectInvalidArg([&] { (void)rc.optimizer(os); }, "optimizer short frozen");
  }

  std::printf("recipe_boltz2_safety_test: ok\n");
  return 0;
}
"""


def strip_cuda(src: str) -> str:
    out = src.replace('#include "boltz2contact.cuh"', "// stripped boltz2contact.cuh for host test")
    out = re.sub(r"(\w+)\s*<<<[^;]+>>>\s*\(([^;]*)\);", r"(void)\1;", out)
    return out


def main():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        print("no C++ compiler found", file=sys.stderr)
        return 2
    flags = shlex.split(
        os.environ.get(
            "CXXFLAGS",
            "-std=c++17 -O1 -g -Wall -Wextra -ffp-contract=off -D_GLIBCXX_ASSERTIONS "
            "-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all",
        )
    )
    with tempfile.TemporaryDirectory(prefix="recipe_boltz2_safety_") as tmp:
        td = Path(tmp)
        (td / "recipe_boltz2_host.inc").write_text(strip_cuda(HEADER.read_text(encoding="utf-8")), encoding="utf-8")
        driver = td / "driver.cpp"
        driver.write_text(DRIVER_CPP, encoding="utf-8")
        exe = td / "test_bin"
        cmd = [cxx, *flags, f"-I{td}", f"-I{REPO / 'grad'}", str(driver), "-lm", "-o", str(exe)]
        b = subprocess.run(cmd)
        if b.returncode != 0:
            return b.returncode
        r = subprocess.run([str(exe)])
        return r.returncode


if __name__ == "__main__":
    sys.exit(main())
