// Standalone pure-CPU regression tests for Wave 7A fixes in of3loss.h, boltz2loss.h, boltz2sym.h, and rf3sym.h.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "of3loss.h"
#include "boltz2loss.h"
#include "boltz2sym.h"
#include "rf3sym.h"

static bool near(double a, double b, double tol, const char* label) {
  if (!(std::fabs(a - b) <= tol)) {
    fprintf(stderr, "FAIL %s: got %.17g want %.17g (diff %.3e > %.3e)\n", label, a, b, std::fabs(a - b), tol);
    return false;
  }
  return true;
}

static bool testOf3Loss() {
  of3::Layout L;
  L.n = 2;
  L.dense = 1;
  L.exists = {1, 1};
  L.protein = {1, 0};
  L.dna = {0, 0};
  L.rna = {0, 0};
  L.ligand = {0, 1};
  L.atomized = {0, 1};
  L.asym = {0, 1};
  L.start = {0, 1};
  L.rep = {0, 1};
  L.lddtRep = {0, -1};
  L.bondTok = {0, 0, 1, 0};  // ligand token 1 bonded to polymer token 0

  const std::vector<double> xt = {0, 0, 0, 1, 0, 0};
  const std::vector<double> gm = {1, 1};

  // Negative frame indices must not read out of bounds in of3::inFrame / b2::inFrame.
  {
    const double pt[3] = {1.0, 2.0, 3.0};
    double out[3] = {9.0, 9.0, 9.0};
    of3::inFrame(xt, {-1, 0, 1}, pt, out);
    if (out[0] != 0.0 || out[1] != 0.0 || out[2] != 0.0) return false;
    out[0] = out[1] = out[2] = 9.0;
    b2::inFrame(xt, {0, -1, 1}, 0, out);
    if (out[0] != 0.0 || out[1] != 0.0 || out[2] != 0.0) return false;
    out[0] = out[1] = out[2] = 9.0;
    b2::inFrame(xt, {0, 0, 1}, -1, out);
    if (out[0] != 0.0 || out[1] != 0.0 || out[2] != 0.0) return false;
  }

  // OpenFold3 main (PR #282): direct smooth_lddt_loss ratio sum(c*e)/(sum(c)+EPS) and float32 bond count den32.
  {
    of3::Layout L3 = L;
    L3.n = 3;
    L3.exists = {1, 1, 1};
    L3.protein = {1, 1, 1};
    L3.dna = {0, 0, 0};
    L3.rna = {0, 0, 0};
    L3.ligand = {0, 0, 0};
    L3.atomized = {0, 0, 0};
    L3.asym = {0, 0, 0};
    L3.start = {0, 1, 2};
    L3.rep = {0, 1, 2};
    L3.lddtRep = {0, 1, 2};
    L3.bondTok.clear();
    const std::vector<double> xt3 = {0, 0, 0, 1, 0, 0, 100, 0, 0};
    const std::vector<double> x3 = {0, 0, 0, 2, 0, 0, 100, 0, 0};
    const std::vector<double> gm3 = {1, 1, 1};
    of3::DiffusionWeights Wof3;
    Wof3.mse = 0; Wof3.bond = 0; Wof3.lddt = 1;
    std::vector<double> dxOf3(9, 0.0);
    auto Dof3 = of3::diffusionLoss(L3, x3, xt3, gm3, 16.0, Wof3, &dxOf3);

    const double dg = std::sqrt(1.0 + of3::EPS), dp = std::sqrt(4.0 + of3::EPS), del = std::fabs(dp - dg);
    double e = 0, de = 0;
    for (double c : {0.5, 1.0, 2.0, 4.0}) {
      const double s = 1.0 / (1.0 + std::exp(-(c - del)));
      e += 0.25 * s;
      de -= 0.25 * s * (1.0 - s);
    }
    const double wantOf3 = 1.0 - (2.0 * e) / (2.0 + of3::EPS);
    if (!near(Dof3.lddt, wantOf3, 1e-15, "OpenFold3 main direct-ratio lddt")) return false;
    const double wantGrad = -2.0 * (de / dp) * 2.0 / (2.0 + of3::EPS);
    if (!near(dxOf3[3], wantGrad, 1e-15, "OpenFold3 main direct-ratio grad")) return false;
  }

  {
    const std::vector<double> x = {0, 0, 0, 2, 0, 0};
    of3::DiffusionWeights W;
    W.mse = 0; W.bond = 1; W.lddt = 0;
    auto D = of3::diffusionLoss(L, x, xt, gm, 16.0, W, nullptr);
    const double dp = std::sqrt(4.0 + of3::EPS), dg = std::sqrt(1.0 + of3::EPS);
    const double want = (dp - dg) * (dp - dg) / of3::den32(1.0);
    if (!near(D.bond, want, 1e-15, "OpenFold3 main den32 bond denominator")) return false;
  }

  // b2::diffusionLoss must propagate NaN/invalid sigma or sigmaData (never mask lw to 0).
  {
    b2::Layout B;
    B.L = &L;
    B.n = L.n;
    B.dense = L.dense;
    const std::vector<double> x = {0, 0, 0, 2, 0, 0};
    b2::DiffusionWeights W;
    std::vector<double> dx(6, 0.0);
    const auto dNanSigma = b2::diffusionLoss(B, x, xt, gm, std::nan(""), W, &dx);
    if (std::isfinite(dNanSigma.total) || !std::isnan(dNanSigma.total)) {
      fprintf(stderr, "FAIL b2::diffusionLoss masked NaN sigma: total=%.17g\n", dNanSigma.total);
      return false;
    }
    b2::DiffusionWeights wNan = W;
    wNan.sigmaData = std::nan("");
    const auto dNanSd = b2::diffusionLoss(B, x, xt, gm, 4.0, wNan, nullptr);
    if (std::isfinite(dNanSd.total) || !std::isnan(dNanSd.total)) {
      fprintf(stderr, "FAIL b2::diffusionLoss masked NaN sigmaData: total=%.17g\n", dNanSd.total);
      return false;
    }
    const auto dZeroSigma = b2::diffusionLoss(B, x, xt, gm, 0.0, W, nullptr);
    if (std::isfinite(dZeroSigma.total)) {
      fprintf(stderr, "FAIL b2::diffusionLoss masked zero sigma: total=%.17g\n", dZeroSigma.total);
      return false;
    }
  }
  return true;
}

static bool testSymGuards() {
  // W7G-12: boltz2sym must handle empty and ragged perms without OOB reads.
  {
    of3::PermInput P;
    P.n = 1; P.dense = 2; P.ent = {1}; P.sym = {0}; P.asym = {0};
    P.molTok = {0}; P.ri = {0}; P.centre = {0}; P.ligand = {1};
    P.name = {"C1", "C2"};
    P.xt = {0, 0, 0, 1, 0, 0};
    P.gm = {1, 1};
    std::vector<int> keep = {0};
    std::vector<std::string> standard = {""};
    std::vector<double> xp = P.xt, xtOut, gmOut;
    std::mt19937_64 rng(1);

    P.perms[{0, 0}] = {};
    b2::symmetryTruth(P, keep, xp, standard, rng, xtOut, gmOut);
    if (gmOut.size() != 2 || gmOut[0] != 1.0 || gmOut[1] != 1.0) return false;

    P.perms[{0, 0}] = {{"C1", "C2"}, {"C2"}};
    b2::symmetryTruth(P, keep, xp, standard, rng, xtOut, gmOut);
    if (gmOut.size() != 2 || gmOut[0] != 1.0 || gmOut[1] != 1.0) return false;
  }

  // W7G-13: rf3sym must handle empty subunits, ragged perms, and ragged residue groups without OOB reads.
  {
    of3::PermInput P0;
    P0.n = 0; P0.dense = 2;
    std::vector<int> keep0;
    std::vector<double> x0, xt0, gm0;
    rf3sym::subunits(P0, keep0, x0, xt0, gm0);

    of3::PermInput P;
    P.n = 1; P.dense = 2; P.ent = {1}; P.sym = {0}; P.asym = {0};
    P.molTok = {0}; P.ri = {0}; P.centre = {0}; P.ligand = {1};
    P.name = {"C1", "C2"};
    P.xt = {0, 0, 0, 1, 0, 0};
    P.gm = {1, 1};
    P.perms[{0, 0}] = {{"C1"}, {"C1", "C2"}};
    auto gs = rf3sym::groups(P, {0});
    if (!gs.empty()) { fprintf(stderr, "FAIL W7G-13 ragged long perms produced groups\n"); return false; }

    P.perms[{0, 0}] = {{"C1", "C2"}, {"C2"}};
    gs = rf3sym::groups(P, {0});
    if (!gs.empty()) { fprintf(stderr, "FAIL W7G-13 ragged short perms produced groups\n"); return false; }

    // Direct call to rf3sym::residues with ragged rows must skip ragged rows without OOB reads.
    std::vector<std::vector<std::vector<int>>> raggedGs = {
        {{0, 1}, {1}, {1, 0}},
        {},
        {{}},
    };
    std::vector<char> exists = {1, 1, 1};
    std::vector<double> x = {0, 0, 0, 2, 0, 0, 5, 0, 0};
    std::vector<double> xt = {2, 0, 0, 0, 0, 0, 5, 0, 0};
    std::vector<double> gm = {1, 1, 1};
    rf3sym::residues(raggedGs, exists, x, xt, gm);
    if (!near(xt[0], 0.0, 1e-15, "W7G-13 ragged residues swap xt[0]") ||
        !near(xt[3], 2.0, 1e-15, "W7G-13 ragged residues swap xt[3]"))
      return false;
  }
  return true;
}

int main() {
  if (!testOf3Loss()) return 1;
  if (!testSymGuards()) return 1;
  printf("PASS of3loss_sym_w7_test\n");
  return 0;
}
