// Regression tests for bounds checking, chain-ID compaction, and transactional
// initialization in af3/src/pxproject.cuh.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "../src/pxproject.cuh"

using namespace lf::pxproject;

static int fail(const char* what) {
  std::fprintf(stderr, "pxproject_bounds_test: FAIL %s\n", what);
  return 1;
}

int main() {
  // 1. projectChirality must reject negative/out-of-range atom indices, null pointers,
  // and centres > INT_MAX without out-of-bounds memory access or int truncation.
  {
    const double coords[12] = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, 1.0,
    };
    const int validQuad[4] = {0, 1, 2, 3};
    const int negQuad[4] = {-1, 1, 2, 3};
    const int oobQuad[4] = {0, 1, 2, 4};
    const double orient[1] = {1.0};
    double delta[12] = {};

    if (projectChirality(coords, 4, negQuad, orient, 1, 0.5, delta) != -1)
      return fail("projectChirality accepted negative atom index");
    if (projectChirality(coords, 4, oobQuad, orient, 1, 0.5, delta) != -1)
      return fail("projectChirality accepted out-of-range atom index");
    if (projectChirality(nullptr, 4, validQuad, orient, 1, 0.5, delta) != -1)
      return fail("projectChirality accepted null coords");
    if (projectChirality(coords, 4, nullptr, orient, 1, 0.5, delta) != -1)
      return fail("projectChirality accepted null quad");
    if (projectChirality(coords, 4, validQuad, nullptr, 1, 0.5, delta) != -1)
      return fail("projectChirality accepted null orient");
    if (projectChirality(coords, 4, validQuad, orient, 1, 0.5, nullptr) != -1)
      return fail("projectChirality accepted null delta");
    if (projectChirality(nullptr, 0, nullptr, nullptr, 0, 0.5, nullptr) != 0)
      return fail("projectChirality rejected zero centres");
    const size_t tooMany = (size_t)std::numeric_limits<int>::max() + 1;
    if (projectChirality(coords, 4, validQuad, orient, tooMany, 0.5, delta) != -1)
      return fail("projectChirality accepted centres > INT_MAX");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double badOrient[1] = {nan};
    if (projectChirality(coords, 4, validQuad, badOrient, 1, 0.5, delta) != -1)
      return fail("projectChirality accepted NaN orient");
    if (projectChirality(coords, 4, validQuad, orient, 1, nan, delta) != -1)
      return fail("projectChirality accepted NaN buffer");
    if (projectChirality(coords, 4, validQuad, orient, 1, 0.5, delta, -1e-8) != -1 ||
        projectChirality(coords, 4, validQuad, orient, 1, 0.5, delta, inf) != -1)
      return fail("projectChirality accepted invalid eps");
    // Transactional on non-finite accumulated delta: initial values stay untouched.
    const double flipOrient[1] = {-1.0};
    double dirtyDelta[12] = {1.0, 2.0, 3.0, nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (projectChirality(coords, 4, validQuad, flipOrient, 1, 0.5, dirtyDelta) != -1)
      return fail("projectChirality accepted non-finite staged delta");
    if (dirtyDelta[0] != 1.0 || dirtyDelta[1] != 2.0 || dirtyDelta[2] != 3.0)
      return fail("projectChirality partially mutated delta on non-finite failure");
  }

  // 2. rescaleChains with negative chainOf on a touched atom alongside a valid chain.
  // Before the fix, (size_t)chainOf[a] wrapped to SIZE_MAX and wrote out of bounds.
  {
    const double coords[12] = {
      0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, 1.0,
    };
    const int quad[4] = {0, 1, 2, 3};
    const int chainOf[4] = {-1, 0, 0, 0};
    double delta[12] = {
      0.2, 0.0, 0.0,
      0.5, 0.0, 0.0,
      0.0, 0.5, 0.0,
      0.0, 0.0, 0.5,
    };
    if (!rescaleChains(coords, 4, quad, 1, chainOf, delta))
      return fail("rescaleChains failed on valid negative-chain mix");
    // Atom 0 had negative chain ID and must stay untouched; chain 0 atoms stay finite.
    if (delta[0] != 0.2 || delta[1] != 0.0 || delta[2] != 0.0)
      return fail("negative chainOf atom modified");
    for (double v : delta)
      if (!std::isfinite(v)) return fail("non-finite delta after negative chainOf");

    // Out-of-range atom index in rescaleChains must fail cleanly without mutating delta.
    const int badQuad[4] = {0, 1, 2, 4};
    double oobDelta[12] = {0.2, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
    if (rescaleChains(coords, 4, badQuad, 1, chainOf, oobDelta))
      return fail("rescaleChains accepted out-of-range atom index");
    if (oobDelta[3] != 0.5)
      return fail("rescaleChains mutated delta on out-of-range atom index");

    // Exact centroid and radius-of-gyration preservation, plus translation stability under
    // large coordinate AND delta offsets (1e9) and transactional failure on NaN.
    const double shift = 1e9;
    double shiftedCoords[12];
    for (int i = 0; i < 12; ++i) shiftedCoords[i] = coords[i] + shift;
    double dBase[12] = {0.2, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
    double dShifted[12] = {0.2, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
    double dBigDelta[12] = {0.2, 0.0, 0.0, 0.5 + shift, shift, shift, shift, 0.5 + shift, shift, shift, shift, 0.5 + shift};
    if (!rescaleChains(coords, 4, quad, 1, chainOf, dBase) ||
        !rescaleChains(shiftedCoords, 4, quad, 1, chainOf, dShifted) ||
        !rescaleChains(shiftedCoords, 4, quad, 1, chainOf, dBigDelta))
      return fail("rescaleChains failed on shifted coordinates/deltas");
    double origC[3] = {}, newC[3] = {}, origRg = 0.0, newRg = 0.0;
    for (int a = 1; a < 4; ++a)
      for (int c = 0; c < 3; ++c) {
        origC[c] += coords[a * 3 + c] / 3.0;
        newC[c] += (coords[a * 3 + c] + dBase[a * 3 + c]) / 3.0;
      }
    for (int c = 0; c < 3; ++c)
      if (std::fabs(origC[c] - newC[c]) > 1e-12)
        return fail("rescaleChains did not preserve chain centroid");
    for (int a = 1; a < 4; ++a)
      for (int c = 0; c < 3; ++c) {
        const double u = coords[a * 3 + c] - origC[c];
        const double v = (coords[a * 3 + c] + dBase[a * 3 + c]) - newC[c];
        origRg += u * u / 3.0;
        newRg += v * v / 3.0;
      }
    if (std::fabs(origRg - newRg) > 1e-12)
      return fail("rescaleChains did not preserve chain radius of gyration");
    for (int i = 0; i < 12; ++i)
      if (std::fabs(dBase[i] - dShifted[i]) > 1e-6 || std::fabs(dBase[i] - dBigDelta[i]) > 1e-6)
        return fail("rescaleChains lost precision under 1e9 coordinate/delta translation");

    // Collapsed chain (all moved atoms coincide -> nRg clamped at 1e-12): stays finite at original centroid.
    double collapseDelta[12] = {0.2, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0};
    if (!rescaleChains(coords, 4, quad, 1, chainOf, collapseDelta))
      return fail("rescaleChains failed on collapsed chain");
    for (int a = 1; a < 4; ++a)
      for (int c = 0; c < 3; ++c)
        if (std::fabs((coords[a * 3 + c] + collapseDelta[a * 3 + c]) - origC[c]) > 1e-12)
          return fail("rescaleChains collapsed chain did not land on original centroid");

    double badDelta[12] = {0.2, 0.0, 0.0, 0.5, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.5, 0.0, 0.0, 0.0, 0.5};
    if (rescaleChains(coords, 4, quad, 1, chainOf, badDelta))
      return fail("rescaleChains accepted NaN delta");
    if (badDelta[3] != 0.5)
      return fail("rescaleChains mutated delta on NaN failure");
  }

  // 3. rescaleChains with INT_MAX and sparse chain IDs must neither overflow signed int
  // nor allocate gigabytes for a 2-chain table, and must match dense chain IDs bit-for-bit.
  {
    const double coords[24] = {
      0.0, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0,
      2.0, 0.0, 0.0,  3.0, 0.0, 0.0,  2.0, 1.0, 0.0,  2.0, 0.0, 1.0,
    };
    const int quad[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int denseChain[8] = {0, 0, 0, 0, 1, 1, 1, 1};
    const int sparseChain[8] = {100000000, 100000000, 100000000, 100000000,
                                std::numeric_limits<int>::max(), std::numeric_limits<int>::max(),
                                std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
    double deltaDense[24], deltaSparse[24];
    for (int i = 0; i < 24; ++i) {
      const int atom = i / 3;
      const double scale = (atom < 4 ? 0.25 : -0.15) * (atom % 4 + 1);
      deltaDense[i] = deltaSparse[i] = scale * ((i % 3) + 1);
    }
    if (!rescaleChains(coords, 8, quad, 2, denseChain, deltaDense) ||
        !rescaleChains(coords, 8, quad, 2, sparseChain, deltaSparse))
      return fail("rescaleChains failed on dense/sparse chain IDs");
    bool moved = false;
    for (int i = 0; i < 24; ++i) {
      if (deltaDense[i] != deltaSparse[i]) return fail("sparse/INT_MAX chain rescale mismatch");
      if (std::fabs(deltaDense[i]) > 1e-6) moved = true;
    }
    if (!moved) return fail("rescaleChains test did not produce non-trivial per-chain delta");
  }

  // 3b. projectChiralityPasses must reject null pointers, zero atoms, and atoms * 3 overflow.
  {
    const double coords[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    const int quad[4] = {0, 1, 2, 3};
    const double orient[1] = {1.0};
    const int chainOf[4] = {0, 0, 0, 0};
    double delta[12] = {};
    if (projectChiralityPasses(nullptr, 4, quad, orient, 1, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted null coords");
    if (projectChiralityPasses(coords, 4, nullptr, orient, 1, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted null quad");
    if (projectChiralityPasses(coords, 4, quad, nullptr, 1, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted null orient");
    if (projectChiralityPasses(coords, 4, quad, orient, 1, chainOf, 0.5, nullptr) != -1)
      return fail("projectChiralityPasses accepted null delta");
    if (projectChiralityPasses(coords, 0, quad, orient, 1, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted zero atoms with centres > 0");
    const size_t wrapAtoms = std::numeric_limits<size_t>::max() / 3 + 2;
    if (projectChiralityPasses(coords, wrapAtoms, quad, orient, 1, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted atoms * 3 overflow");
    const size_t tooManyCentres = (size_t)std::numeric_limits<int>::max() + 1;
    if (projectChiralityPasses(coords, 4, quad, orient, tooManyCentres, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted centres > INT_MAX");
    if (projectChiralityPasses(coords, 4, quad, orient, std::numeric_limits<size_t>::max() / 4, chainOf, 0.5, delta) != -1)
      return fail("projectChiralityPasses accepted centres == SIZE_MAX / 4");
    if (projectChiralityPasses(coords, 4, quad, orient, 1, chainOf, std::numeric_limits<double>::quiet_NaN(), delta) != -1)
      return fail("projectChiralityPasses accepted NaN buffer");
    if (projectChiralityPasses(coords, 4, quad, orient, 1, chainOf, std::numeric_limits<double>::infinity(), delta) != -1)
      return fail("projectChiralityPasses accepted Inf buffer");
    if (projectChiralityPasses(coords, 4, quad, orient, 1, nullptr, 0.5, delta, 1, 1, true) < 0)
      return fail("projectChiralityPasses rejected valid null chainOf");
    // Transactional failure on non-finite coords+delta.
    double txDelta[12] = {0.25, 0.0, 0.0, std::numeric_limits<double>::infinity(), 0, 0, 0, 0, 0, 0, 0, 0};
    if (projectChiralityPasses(coords, 4, quad, orient, 1, chainOf, 0.5, txDelta, 2, 2, true) != -1)
      return fail("projectChiralityPasses accepted non-finite delta");
    if (txDelta[0] != 0.25)
      return fail("projectChiralityPasses mutated delta on failure");

    // NaN in an unreferenced padding atom (slot 4) must not reject or corrupt chirality projection.
    const double padNan = std::numeric_limits<double>::quiet_NaN();
    const double padCoords[15] = {0, 0, 0,  1, 0, 0,  0, 1, 0,  0, 0, 1,  padNan, padNan, padNan};
    const int padChain[5] = {0, 0, 0, 0, 0};
    const double flipOrient[1] = {-1.0};
    double padDelta[15] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, padNan, 7.0, 8.0};
    if (projectChiralityPasses(padCoords, 5, quad, flipOrient, 1, padChain, 0.5, padDelta, 1, 2, true) < 0)
      return fail("projectChiralityPasses rejected NaN in unreferenced padding atom");
    if (!std::isnan(padDelta[12]) || padDelta[13] != 7.0 || padDelta[14] != 8.0)
      return fail("projectChiralityPasses modified unreferenced padding atom delta");
  }

  // 4. pairGroups must independently reject high, negative, zero, and > INT_MAX atom counts without OOB,
  //    and report success/failure via optional bool* ok.
  {
    bool ok = true;
    std::vector<PairBound> high = {{0, 5, 1, 1.0, 2.0}};
    if (!pairGroups(4, high, 1, &ok).empty() || ok)
      return fail("pairGroups accepted out-of-range high atom index");
    std::vector<PairBound> neg = {{-1, 0, 1, 1.0, 2.0}};
    if (!pairGroups(4, neg, 1, &ok).empty() || ok)
      return fail("pairGroups accepted negative atom index");
    if (!pairGroups(0, high, 1, &ok).empty() || ok)
      return fail("pairGroups accepted zero atoms with active pairs");
    if (!pairGroups((size_t)std::numeric_limits<int>::max() + 1, high, 1, &ok).empty() || ok)
      return fail("pairGroups accepted atoms > INT_MAX");
    // Empty active set must report ok == true.
    std::vector<PairBound> clashOnly = {{0, 1, 0, 1.0, 2.0}};
    if (!pairGroups(4, clashOnly, 1, &ok).empty() || !ok)
      return fail("pairGroups failed to report ok=true for inactive pairs");
  }

  // 5. projectPairsMasked must return -1 on bad indices, null pointers, NaN, or unsatisfiable inf bounds,
  // leave step untouched on multi-block validation failure, and accept valid infinite / crossed bounds.
  {
    const double coords[6] = {0.0, 0.0, 0.0, 3.0, 0.0, 0.0};
    double step[6] = {};
    PairGroups valid = {{{0, 1}, {{0, 1, 1, 1.0, 2.0}}}};
    if (projectPairsMasked(nullptr, valid, step, 2) != -1)
      return fail("projectPairsMasked accepted null coords");
    if (projectPairsMasked(coords, valid, nullptr, 2) != -1)
      return fail("projectPairsMasked accepted null step");
    PairGroups badLocal = {{{0, 1}, {{0, 2, 1, 1.0, 2.0}}}};
    if (projectPairsMasked(coords, badLocal, step, 2) != -1)
      return fail("projectPairsMasked accepted out-of-range local pair index");
    PairGroups badNegLocal = {{{0, 1}, {{-1, 1, 1, 1.0, 2.0}}}};
    if (projectPairsMasked(coords, badNegLocal, step, 2) != -1)
      return fail("projectPairsMasked accepted negative local pair index");
    PairGroups badNegAtom = {{{-1, 1}, {{0, 1, 1, 1.0, 2.0}}}};
    if (projectPairsMasked(coords, badNegAtom, step, 2) != -1)
      return fail("projectPairsMasked accepted negative global atom id");
    PairGroups oobAtom = {{{0, 2}, {{0, 1, 1, 1.0, 2.0}}}};
    if (projectPairsMasked(coords, oobAtom, step, 2) != -1)
      return fail("projectPairsMasked accepted global atom id >= atoms");
    if (projectPairsMasked(coords, valid, step, std::numeric_limits<size_t>::max() / 3 + 2) != -1)
      return fail("projectPairsMasked accepted overflowing atoms count");
    // NaN in step on an untouched satisfied block must not reject an active block.
    {
      const double c4[12] = {0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 10.0, 0.0, 0.0, 11.5, 0.0, 0.0};
      double s4[12] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                       std::numeric_limits<double>::quiet_NaN(), 5.0, 6.0, 0.0, 0.0, 0.0};
      PairGroups twoBlocks = {
          {{0, 1}, {{0, 1, 1, 1.0, 2.0}}},   // violated
          {{2, 3}, {{0, 1, 1, 1.0, 2.0}}},   // satisfied
      };
      if (projectPairsMasked(c4, twoBlocks, s4, 4) != 1)
        return fail("projectPairsMasked rejected NaN in untouched satisfied block");
      if (!std::isnan(s4[6]) || s4[7] != 5.0 || s4[8] != 6.0)
        return fail("projectPairsMasked mutated untouched satisfied block step");
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    PairGroups badNanLo = {{{0, 1}, {{0, 1, 1, nan, 2.0}}}};
    if (projectPairsMasked(coords, badNanLo, step, 2) != -1)
      return fail("projectPairsMasked accepted NaN lower bound");
    PairGroups badNanHi = {{{0, 1}, {{0, 1, 1, 1.0, nan}}}};
    if (projectPairsMasked(coords, badNanHi, step, 2) != -1)
      return fail("projectPairsMasked accepted NaN upper bound");
    PairGroups badPosInfLo = {{{0, 1}, {{0, 1, 1, inf, inf}}}};
    if (projectPairsMasked(coords, badPosInfLo, step, 2) != -1)
      return fail("projectPairsMasked accepted +inf lower bound");
    PairGroups badNegInfHi = {{{0, 1}, {{0, 1, 1, -inf, -inf}}}};
    if (projectPairsMasked(coords, badNegInfHi, step, 2) != -1)
      return fail("projectPairsMasked accepted -inf upper bound");

    // Multi-block: invalid second block must fail before first block mutates step.
    double multiStep[6] = {};
    PairGroups multiBad = {
      {{0, 1}, {{0, 1, 1, 1.0, 2.0}}},
      {{0, 1}, {{0, 1, 1, nan, 2.0}}},
    };
    if (projectPairsMasked(coords, multiBad, multiStep, 2) != -1)
      return fail("projectPairsMasked accepted invalid second block");
    for (int i = 0; i < 6; ++i)
      if (multiStep[i] != 0.0) return fail("projectPairsMasked mutated step before rejecting invalid block");

    // Late-failure rollback: block 0 solves a violated row, block 1 fails on NaN coordinate -> step stays intact.
    const double lateCoords[12] = {0.0, 0.0, 0.0,  3.0, 0.0, 0.0,  0.0, 0.0, 0.0,  nan, 0.0, 0.0};
    double lateStep[12] = {1.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    PairGroups lateBad = {
      {{0, 1}, {{0, 1, 1, 1.0, 2.0}}},
      {{2, 3}, {{0, 1, 1, 1.0, 2.0}}},
    };
    if (projectPairsMasked(lateCoords, lateBad, lateStep, 4) != -1)
      return fail("projectPairsMasked accepted NaN coordinate in second block");
    if (lateStep[0] != 1.25 || lateStep[3] != 0.0)
      return fail("projectPairsMasked did not roll back first block on late-block NaN failure");

    // Valid one-sided/two-sided infinite bounds and crossed finite bounds must succeed.
    double okStep[6] = {};
    PairGroups negInfLo = {{{0, 1}, {{0, 1, 1, -inf, 2.0}}}};
    if (projectPairsMasked(coords, negInfLo, okStep, 2) != 1 || !(okStep[0] > 0.0 && okStep[3] < 0.0))
      return fail("projectPairsMasked failed on valid (-inf, hi] bound");
    std::fill(okStep, okStep + 6, 0.0);
    PairGroups posInfHi = {{{0, 1}, {{0, 1, 1, 4.0, inf}}}};
    if (projectPairsMasked(coords, posInfHi, okStep, 2) != 1 || !(okStep[0] < 0.0 && okStep[3] > 0.0))
      return fail("projectPairsMasked failed on valid [lo, +inf) bound");
    std::fill(okStep, okStep + 6, 0.0);
    PairGroups bothInf = {{{0, 1}, {{0, 1, 1, -inf, inf}}}};
    if (projectPairsMasked(coords, bothInf, okStep, 2) != 0)
      return fail("projectPairsMasked failed on valid (-inf, +inf) bound");
    std::fill(okStep, okStep + 6, 0.0);
    PairGroups crossed = {{{0, 1}, {{0, 1, 1, 4.0, 2.0}}}};
    if (projectPairsMasked(coords, crossed, okStep, 2) != 1)
      return fail("projectPairsMasked failed on crossed finite bounds");
  }

  // 6. Layout::init must be transactional (including populated angles/bonds) and Layout::project/apply
  // must reject null buffers when non-empty.
  {
    const int asym[2] = {0, 1};
    const std::vector<PairBound> pairs = {
      {0, 1, 1, 1.0, 1.6},
      {0, 2, 2, 2.0, 2.8},
    };
    Layout layout;
    if (!layout.init({0, 1, 2, 3}, 4, asym, 2, pairs))
      return fail("valid Layout::init with pairs failed");
    const std::vector<int> savedSlot = layout.slot;
    const std::vector<int> savedQuad = layout.quad;
    const std::vector<int> savedChain = layout.chain;
    const size_t savedAngles = layout.angles.size();
    const size_t savedBonds = layout.bonds.size();
    if (savedAngles == 0 || savedBonds == 0)
      return fail("expected populated angles and bonds");

    // Out-of-range token slot (8 / 4 == 2 >= tokens) must fail without mutating layout.
    if (layout.init({0, 1, 2, 8}, 4, asym, 2, pairs))
      return fail("out-of-range Layout::init succeeded");
    if (layout.slot != savedSlot || layout.quad != savedQuad || layout.chain != savedChain ||
        layout.angles.size() != savedAngles || layout.bonds.size() != savedBonds)
      return fail("failed Layout::init corrupted existing Layout");

    // Negative active PairBound endpoint must fail without mutating layout.
    const std::vector<PairBound> badPairs = {{-1, 1, 1, 1.0, 1.6}};
    if (layout.init({0, 1, 2, 3}, 4, asym, 2, badPairs))
      return fail("negative PairBound Layout::init succeeded");
    if (layout.slot != savedSlot || layout.quad != savedQuad || layout.chain != savedChain ||
        layout.angles.size() != savedAngles || layout.bonds.size() != savedBonds)
      return fail("failed negative-pair Layout::init corrupted existing Layout");

    // Invalid state bits and NaN pair bounds must fail Layout::init without mutating layout.
    const std::vector<PairBound> badState = {{0, 1, 4, 1.0, 1.6}};
    if (layout.init({0, 1, 2, 3}, 4, asym, 2, badState))
      return fail("invalid state-bit PairBound Layout::init succeeded");
    const std::vector<PairBound> nanPairs = {{0, 1, 1, std::numeric_limits<double>::quiet_NaN(), 1.6}};
    if (layout.init({0, 1, 2, 3}, 4, asym, 2, nanPairs))
      return fail("NaN PairBound Layout::init succeeded");
    if (layout.slot != savedSlot || layout.quad != savedQuad || layout.chain != savedChain ||
        layout.angles.size() != savedAngles || layout.bonds.size() != savedBonds)
      return fail("failed state/NaN Layout::init corrupted existing Layout");

    const std::vector<double> sign = {1.0};
    double dummyCoords[12] = {};
    double dummyDelta[12] = {};
    std::vector<double> coordsBuf, deltaBuf;
    if (layout.project(nullptr, sign, 0.5, dummyDelta))
      return fail("Layout::project accepted null coords");
    if (layout.project(dummyCoords, sign, 0.5, nullptr))
      return fail("Layout::project accepted null delta");
    if (layout.project(dummyCoords, sign, std::numeric_limits<double>::quiet_NaN(), dummyDelta))
      return fail("Layout::project accepted NaN buffer");
    if (layout.apply(nullptr, sign, 0.5, coordsBuf, deltaBuf))
      return fail("Layout::apply accepted null x");

    // Re-init with empty pairs must clear previously populated angles/bonds, and chirality-only
    // Layout::project must still reject null buffers.
    if (!layout.init({0, 1, 2, 3}, 4, asym, 2, {}))
      return fail("chirality-only Layout::init failed");
    if (!layout.angles.empty() || !layout.bonds.empty())
      return fail("Layout::init with empty pairs did not clear angles/bonds");
    if (layout.project(nullptr, sign, 0.5, dummyDelta))
      return fail("chirality-only Layout::project accepted null coords");
    if (layout.project(dummyCoords, sign, 0.5, nullptr))
      return fail("chirality-only Layout::project accepted null delta");

    Layout fresh;
    if (fresh.init({-1, 1, 2, 3}, 4, asym, 2, pairs))
      return fail("negative slot Layout::init succeeded");
    if (!fresh.slot.empty() || !fresh.quad.empty() || !fresh.chain.empty() ||
        !fresh.angles.empty() || !fresh.bonds.empty())
      return fail("failed Layout::init left fresh Layout partially populated");

    // Layout::init compacts sparse/INT_MAX external asym chain IDs to dense 0..chains-1.
    const int sparseAsym[2] = {100000, std::numeric_limits<int>::max()};
    if (!fresh.init({0, 1, 4, 5}, 4, sparseAsym, 2))
      return fail("Layout::init failed on sparse/INT_MAX asym IDs");
    if (fresh.chain != std::vector<int>{0, 0, 1, 1})
      return fail("Layout::init did not compact external chain IDs");
  }

  std::printf("pxproject_bounds_test: ok\n");
  return 0;
}
