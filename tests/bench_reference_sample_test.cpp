// c++ -std=c++17 -O2 tests/bench_reference_sample_test.cpp -o /tmp/bench-reference-sample && /tmp/bench-reference-sample
#include "../af3/bench_reference_sample.h"
#include <algorithm>
#include <cstdio>
#include <set>
#include <tuple>

int main() {
  constexpr int samples = 512;
  for (int n : {1, 2, 3, 16, 63, 64, 191, 192, 384, 511, 512, 513, 1024, 4096}) {
    for (int heads : {4, 16}) {
      for (std::size_t rows : {1, 2, 5, 256}) {
        std::set<std::tuple<std::size_t, int, int>> visited;
        std::set<int> queries;
        const int count = int(std::min<std::size_t>(samples, rows * n * heads));
        for (int t = 0; t < count; ++t) {
          const auto [r, q, h] = bench::referenceSample(t, n, heads, rows);
          if (r >= rows || q < 0 || q >= n || h < 0 || h >= heads) return 1;
          visited.emplace(r, q, h);
          queries.insert(q);
          if ((n == 512 && heads == 16 && rows == 5) || (n == 1024 && heads == 4 && rows == 256)) {
            if (r != std::size_t(t * 2654435761u) % rows || q != (t * 40503) % n || h != t % heads)
              return 1;
          }
        }
        if (visited.size() != std::size_t(count) || queries.size() != std::size_t(std::min(count, n))) {
          std::fprintf(stderr, "n=%d heads=%d rows=%zu: %zu distinct samples, %zu queries\n",
                       n, heads, rows, visited.size(), queries.size());
          return 1;
        }
      }
    }
  }
}
