// #1293. Batching must be equivalent to processing each overlapping group in order.
#include <cstdio>
#include <vector>
#include "rf3sym.h"

static bool testRf3SymShortExists() {
  // 1a. Two groups sharing slot 3 >= exists.size() (no ragged row) must not be batched together.
  {
    const std::vector<std::vector<int>> a = {{1, 3}, {3, 1}};
    const std::vector<std::vector<int>> b = {{2, 3}, {3, 2}};
    const std::vector<std::vector<std::vector<int>>> gs = {a, b};
    const std::vector<char> shortExists = {1, 1, 1};
    const std::vector<double> x = {0, 0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0};
    std::vector<double> xtBatch = {0, 0, 0, 3, 0, 0, 2, 0, 0, 1, 0, 0};
    std::vector<double> gmBatch = {1, 1, 1, 1};
    std::vector<double> xtSeq = xtBatch;
    std::vector<double> gmSeq = gmBatch;
    rf3sym::residues(gs, shortExists, x, xtBatch, gmBatch);
    rf3sym::residues({a}, shortExists, x, xtSeq, gmSeq);
    rf3sym::residues({b}, shortExists, x, xtSeq, gmSeq);
    if (xtBatch != xtSeq || gmBatch != gmSeq ||
        xtBatch[3] != 1.0 || xtBatch[6] != 3.0 || xtBatch[9] != 2.0) {
      std::fprintf(stderr,
                   "FAIL rf3sym_short_exists (1a): got=(%g,%g,%g) seq=(%g,%g,%g)\n",
                   xtBatch[3], xtBatch[6], xtBatch[9], xtSeq[3], xtSeq[6], xtSeq[9]);
      return false;
    }
  }

  // 1b. Same scenario with ragged candidate row {1} (matches review witness).
  {
    const std::vector<std::vector<int>> a = {{1, 3}, {3, 1}};
    const std::vector<std::vector<int>> b = {{2, 3}, {3, 2}, {1}};
    const std::vector<std::vector<std::vector<int>>> gs = {a, b};
    const std::vector<char> shortExists = {1, 1, 1};
    const std::vector<double> x = {0, 0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0};
    std::vector<double> xtBatch = {0, 0, 0, 3, 0, 0, 2, 0, 0, 1, 0, 0};
    std::vector<double> gmBatch = {1, 1, 1, 1};
    std::vector<double> xtSeq = xtBatch;
    std::vector<double> gmSeq = gmBatch;
    rf3sym::residues(gs, shortExists, x, xtBatch, gmBatch);
    rf3sym::residues({a}, shortExists, x, xtSeq, gmSeq);
    rf3sym::residues({b}, shortExists, x, xtSeq, gmSeq);
    if (xtBatch != xtSeq || gmBatch != gmSeq ||
        xtBatch[3] != 1.0 || xtBatch[6] != 3.0 || xtBatch[9] != 2.0) {
      std::fprintf(stderr,
                   "FAIL rf3sym_short_exists (1b): got=(%g,%g,%g) seq=(%g,%g,%g)\n",
                   xtBatch[3], xtBatch[6], xtBatch[9], xtSeq[3], xtSeq[6], xtSeq[9]);
      return false;
    }
  }

  // 1c. Overlap on slot 4 >= exists.size()=3 with mask mutation (gm[4]=0 -> swapped into slot 1).
  {
    const std::vector<std::vector<int>> a = {{1, 4}, {4, 1}};
    const std::vector<std::vector<int>> b = {{2, 4}, {4, 2}};
    const std::vector<std::vector<std::vector<int>>> gs = {a, b};
    const std::vector<char> shortExists = {1, 1, 1};
    const std::vector<double> x = {0, 0, 0, 1, 0, 0, 4, 0, 0, 10, 0, 0, 2, 0, 0};
    std::vector<double> xtBatch = {0, 0, 0, 4, 0, 0, 2, 0, 0, 10, 0, 0, 1, 0, 0};
    std::vector<double> gmBatch = {1, 1, 1, 1, 1};
    std::vector<double> xtSeq = xtBatch;
    std::vector<double> gmSeq = gmBatch;
    rf3sym::residues(gs, shortExists, x, xtBatch, gmBatch);
    rf3sym::residues({a}, shortExists, x, xtSeq, gmSeq);
    rf3sym::residues({b}, shortExists, x, xtSeq, gmSeq);
    if (xtBatch != xtSeq || gmBatch != gmSeq) {
      std::fprintf(stderr,
                   "FAIL rf3sym_short_exists (1c): got=(%g,%g,%g) seq=(%g,%g,%g)\n",
                   xtBatch[3], xtBatch[6], xtBatch[12], xtSeq[3], xtSeq[6], xtSeq[12]);
      return false;
    }
  }
  return true;
}

int main() {
  if (!testRf3SymShortExists()) return 1;
  std::puts("PASS rf3sym_short_exists_test");
  return 0;
}
