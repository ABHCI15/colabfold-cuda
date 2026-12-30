// c++ -std=c++17 -O2 tests/bench_hopper_sample_test.cpp -o /tmp/bench-hopper-sample && /tmp/bench-hopper-sample
#include "../af3/bench_hopper_sample.h"
#include <cstdio>
#include <set>

int main() {
  for (int n : {1, 16, 63, 192, 384, 512}) {
    for (int heads : {4, 16}) for (int rows : {1, 3, 4}) {
      for (int t = 64; t < n * heads && t < 1024; ++t) {
        if (bench::hopperSweepRowHead(t, n, heads, rows).first != std::size_t(t * 2654435761u) % rows) return 1;
      }
      // At a fixed sweep position, successive sweeps visit every available row/head pair.
      for (int position : {0, n - 1}) {
        std::set<std::pair<std::size_t, int>> visited;
        for (int sweep = 64; sweep < 64 + heads * rows; ++sweep) {
          auto sample = bench::hopperSweepRowHead(sweep * n + position, n, heads, rows);
          if (sample.first >= std::size_t(rows) || sample.second < 0 || sample.second >= heads) return 1;
          visited.insert(sample);
        }
        if (visited.size() != std::size_t(rows * heads)) return 1;
      }
    }
  }
  int gridHits = 0, tokenHits = 0;
  std::set<std::size_t> gridRows;
  for (int t = 0; t < 64; ++t) gridRows.insert(std::size_t(t * 2654435761u) % 512);
  for (int t = 64; t < 1024; ++t) {
    gridRows.insert(bench::hopperSweepRowHead(t, 192, 4, 512).first);
    const auto [row, gridHead] = bench::hopperSweepRowHead(t, 192, 4, 4);
    gridHits += row % 4 != std::size_t(gridHead);
    const int query = (t * 40503) % 512;
    const int tokenHead = bench::hopperSweepRowHead(t, 512, 16, 1).second;
    tokenHits += query < 448 && query % 16 == (7 * tokenHead + 1) % 16;
  }
  if (gridRows.size() != 512 || gridHits == 0 || tokenHits == 0) {
    std::fprintf(stderr, "missed Hopper reference coordinate class: grid=%d token=%d\n", gridHits, tokenHits);
    return 1;
  }
}
