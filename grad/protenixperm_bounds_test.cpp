// Standalone ASan/UBSan regression test for grad/protenixperm.h bounds guards:
// 1) Negative P.dense unsigned wrap guard
// 2) Truncated xp / P.xt / P.gm / P.name coordinate & metadata buffer bounds guards
// 3) Valid 2-copy homomer positive control.
// Build:
//   g++ -std=c++17 -O2 -march=native -Wall -Wextra -Werror -Igrad grad/protenixperm_bounds_test.cpp -o /tmp/pxperm_bounds && /tmp/pxperm_bounds
//   g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -march=native -Igrad grad/protenixperm_bounds_test.cpp -o /tmp/pxperm_bounds_asan && /tmp/pxperm_bounds_asan
#include "protenixperm.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
};

Case makeHomomerComplex(int nCopies) {
  Case c;
  const int nAnchor = 4;
  const int nCopyTok = 4;
  const int D = 1;
  const int N = nAnchor + nCopies * nCopyTok;
  c.P.n = N;
  c.P.dense = D;
  c.P.asym.resize(N);
  c.P.ent.resize(N);
  c.P.sym.assign(N, 0);
  c.P.molTok.resize(N);
  c.P.ri.resize(N);
  c.P.ligand.assign(N, 0);
  c.P.centre.resize(N);
  c.P.name.assign((size_t)N * D, "CA");
  c.P.xt.assign((size_t)N * D * 3, 0.0);
  c.P.gm.assign((size_t)N * D, 1.0);
  c.keep.resize(N);
  c.xp.assign((size_t)N * D * 3, 0.0);

  const double aPts[4][3] = {{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}};
  for (int i = 0; i < nAnchor; ++i) {
    c.P.asym[i] = 1;
    c.P.ent[i] = 1;
    c.P.molTok[i] = i;
    c.P.ri[i] = i + 1;
    c.P.centre[i] = i;
    c.keep[i] = i;
    for (int d = 0; d < 3; ++d) {
      c.P.xt[(size_t)i * 3 + d] = aPts[i][d];
      c.xp[(size_t)i * 3 + d] = aPts[i][d];
    }
  }

  for (int k = 0; k < nCopies; ++k) {
    const int asym = 10 + k;
    const int targetCopy = (k + 1) % nCopies;
    for (int j = 0; j < nCopyTok; ++j) {
      const int idx = nAnchor + k * nCopyTok + j;
      c.P.asym[idx] = asym;
      c.P.ent[idx] = 2;
      c.P.molTok[idx] = j;
      c.P.ri[idx] = j + 1;
      c.P.centre[idx] = idx;
      c.keep[idx] = idx;
      const double tx = 50.0 * (k + 1) + aPts[j][0];
      const double ty = 10.0 + aPts[j][1];
      const double tz = aPts[j][2];
      c.P.xt[(size_t)idx * 3 + 0] = tx;
      c.P.xt[(size_t)idx * 3 + 1] = ty;
      c.P.xt[(size_t)idx * 3 + 2] = tz;
      const double px = 50.0 * (targetCopy + 1) + aPts[j][0];
      c.xp[(size_t)idx * 3 + 0] = px;
      c.xp[(size_t)idx * 3 + 1] = ty;
      c.xp[(size_t)idx * 3 + 2] = tz;
    }
  }
  return c;
}

}  // namespace

int main() {
  auto pickZero = [](int) { return 0; };

  // 1. Negative P.dense must not wrap (size_t)D into std::bad_alloc / ASan allocator failure.
  {
    Case c = makeHomomerComplex(2);
    c.P.dense = -1;
    std::vector<double> xtOut, gmOut;
    (void)pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
    assert(xtOut.empty() && gmOut.empty());
  }

  // 2. Truncated xp / P.xt / P.gm / P.name buffers must not heap-OOB-read under ASan.
  {
    Case c = makeHomomerComplex(2);
    c.xp.resize(6);  // only 2 atoms instead of 12
    std::vector<double> xtOut, gmOut;
    (void)pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
  }
  {
    Case c = makeHomomerComplex(2);
    c.P.name.resize(4);
    c.P.xt.resize(12);
    c.P.gm.resize(4);
    std::vector<double> xtOut, gmOut;
    (void)pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
  }

  // 3. Positive control: valid 2-copy homomer still swaps chains 10 <-> 11 cleanly.
  {
    Case c = makeHomomerComplex(2);
    std::vector<double> xtOut, gmOut;
    const pxperm::Report r = pxperm::permuteTruth(c.P, c.keep, c.xp, xtOut, gmOut, pickZero, false);
    assert(r.symmetric && !r.failed && r.permuted);
    assert(r.permutedRmsd < 2e-4);
    assert(r.match.at(10) == 11 && r.match.at(11) == 10);
  }

  std::printf("PASS protenixperm_bounds_test\n");
  return 0;
}
