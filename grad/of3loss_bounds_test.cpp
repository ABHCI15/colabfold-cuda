// Standalone ASan/UBSan regression test for host bounds guards in grad/of3loss.h
// (Layout::nucleotide, diffusionLoss dna/rna/ligand/bondTok/exists bounds, and inFrame atom bounds).
#include "of3loss.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int gFailed = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFailed;
  }
}

}  // namespace

int main() {
  // 1. Layout::nucleotide: negative and out-of-range token indices must return false without OOB read.
  {
    of3::Layout L;
    L.n = 4;
    L.dna = {0, 1};
    L.rna = {1};
    check(L.nucleotide(0), "token 0 is RNA");
    check(L.nucleotide(1), "token 1 is DNA");
    check(!L.nucleotide(-1), "negative token returns false");
    check(!L.nucleotide(2), "token past dna/rna sizes returns false");
    check(!L.nucleotide(99), "large OOB token returns false");
  }

  // 2. diffusionLoss: short dna/rna/ligand vectors and short bondTok/exists vectors must not OOB read.
  {
    of3::Layout L;
    L.n = 4;
    L.dense = 2;
    L.exists = {1, 1, 1, 1, 1, 1};  // shorter than n * dense (8)
    L.dna = {0, 1};                 // shorter than n (4)
    L.rna = {0};                    // shorter than n (4)
    L.ligand = {1, 0};              // shorter than n (4); token 0 is ligand, tokens 1..3 non-ligand
    L.bondTok = {0, 1, 1};          // shorter than n * n (16)

    std::vector<double> x = {
        0, 0, 0,  1, 0, 0,
        3, 0, 0,  4, 0, 0,
        6, 0, 0,  7, 0, 0,
        9, 0, 0, 10, 0, 0,
    };
    std::vector<double> xt = {
        0, 0, 0,  1.2, 0, 0,
        3.1, 0, 0,  4, 0, 0,
        6, 0.2, 0,  7, 0, 0,
        9, 0, 0, 10, 0, 0,
    };
    std::vector<double> gm(8, 1.0);
    std::vector<double> dx(24, 0.0);
    of3::DiffusionWeights W;
    W.bond = 1.0;

    const of3::Diffusion d = of3::diffusionLoss(L, x, xt, gm, 1.0, W, &dx, 1.0);
    check(std::isfinite(d.mse) && std::isfinite(d.bond) && std::isfinite(d.lddt) && std::isfinite(d.total),
          "diffusionLoss short vectors yield finite losses");
    check(d.bond > 0.0, "diffusionLoss valid bonded pair still contributes bond loss");
  }

  // 3. inFrame: out-of-range frame atom indices (>= x.size() / 3) must zero out without OOB read.
  {
    std::vector<double> x = {
        0, 0, 0,
        1, 0, 0,
        0, 1, 0,
    };  // 3 atoms (indices 0, 1, 2)
    const double pt[3] = {1.0, 2.0, 3.0};

    // Valid frame positive control
    double okOut[3] = {0, 0, 0};
    of3::inFrame(x, {0, 1, 2}, pt, okOut);
    check(std::isfinite(okOut[0]) && std::isfinite(okOut[1]) && std::isfinite(okOut[2]) &&
              (okOut[0] != 0.0 || okOut[1] != 0.0 || okOut[2] != 0.0),
          "inFrame valid positive control");

    // Out-of-bounds in each of f[0], f[1], f[2]
    for (const std::array<int, 3>& badF : {std::array<int, 3>{3, 1, 2},
                                           std::array<int, 3>{0, 3, 2},
                                           std::array<int, 3>{0, 1, 3},
                                           std::array<int, 3>{-1, 1, 2}}) {
      double out[3] = {9.0, 9.0, 9.0};
      of3::inFrame(x, badF, pt, out);
      check(out[0] == 0.0 && out[1] == 0.0 && out[2] == 0.0, "inFrame OOB/negative frame zeroes out");
    }

    // Truncated x (8 doubles => only 2 complete atoms, so atom 2 is OOB)
    std::vector<double> truncX(8, 0.0);
    double truncOut[3] = {9.0, 9.0, 9.0};
    of3::inFrame(truncX, {0, 1, 2}, pt, truncOut);
    check(truncOut[0] == 0.0 && truncOut[1] == 0.0 && truncOut[2] == 0.0,
          "inFrame truncated x zeroes out");
  }

  if (gFailed != 0) {
    std::fprintf(stderr, "of3loss_bounds_test: %d check(s) failed\n", gFailed);
    return 1;
  }
  std::puts("of3loss_bounds_test passed");
  return 0;
}
