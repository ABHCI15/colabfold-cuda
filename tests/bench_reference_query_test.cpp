// c++ -std=c++17 -O2 tests/bench_reference_query_test.cpp -o /tmp/bench-reference-query && /tmp/bench-reference-query
#include "../af3/bench_reference_query.h"
#include <cstdio>
#include <vector>

int main() {
  for (int n : {1, 16, 23, 63, 64, 69, 191, 192, 384, 512, 587, 960, 1024, 1537, 1761}) {
    std::vector<bool> seen(n);
    // The Hopper benchmarks enter their general query sweep at sample 64.
    for (int t = 64; t < 64 + n; ++t) {
      const int q = bench::referenceQuery(t, n);
      if (q < 0 || q >= n || seen[q]) {
        std::fprintf(stderr, "n=%d sample=%d query=%d\n", n, t, q);
        return 1;
      }
      seen[q] = true;
      if (bench::referenceQuery(t + n, n) != q) return 1;
      if (std::gcd(n, 40503) == 1 && q != (t * 40503) % n) return 1;
    }
  }
}
