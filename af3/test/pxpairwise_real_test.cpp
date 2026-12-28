// Yo Akiyama's #966 fixture (b965a3ff). The last 1512 triples are Protenix's
// correction after ONE angle pass followed by ONE bond pass at the moved
// coordinates. The bounds in the file already include the radius limits.
// Pass af3/test/fixtures/pxpairwise_atp_nag.txt as the sole argument.
#include "../src/pxproject.cuh"
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  using namespace lf::pxproject;
  if (argc != 2) {
    std::fprintf(stderr, "usage: pxpairwise_real_test <case.txt>\n");
    return 2;
  }
  std::ifstream in(argv[1]);
  size_t n, m;
  if (!(in >> n >> m) || n != 1512 || m != 570) return 2;
  std::vector<double> coords(3*n), want(3*n), got(3*n, 0.);
  for (double& x : coords) if (!(in >> x) || !std::isfinite(x)) return 2;
  std::vector<PairBound> pairs;
  size_t counts[4] = {};
  for (size_t k = 0; k < m; ++k) {
    int i, j, bond, angle;
    double lo;
    std::string upper;
    if (!(in >> i >> j >> lo >> upper >> bond >> angle) || i == j ||
        (size_t)i >= n || (size_t)j >= n || (unsigned)bond > 1 || (unsigned)angle > 1) return 2;
    const int state = bond | (angle << 1);
    char* end = nullptr;
    const double hi = std::strtod(upper.c_str(), &end);
    if (end == upper.c_str() || *end || !std::isfinite(lo) || lo > hi ||
        (state ? !std::isfinite(hi) : hi != std::numeric_limits<double>::infinity())) return 2;
    ++counts[state];
    pairs.push_back({i, j, state, lo, hi});
  }
  for (double& x : want) if (!(in >> x) || !std::isfinite(x)) return 2;
  std::string extra;
  if (in >> extra || counts[0] != 449 || counts[1] != 48 || counts[2] != 73 || counts[3]) return 2;

  // Only 46 dense slots participate. No chirality terms or chain rescaling.
  Layout layout;
  std::vector<int> chain(n / 24, 0);
  if (!layout.init({}, 24, chain.data(), chain.size(), pairs) || layout.slot.size() != 46) return 3;
  std::vector<double> at(3*layout.slot.size()), delta(at.size(), 0.);
  for (size_t k = 0; k < at.size(); ++k) at[k] = coords[3*layout.slot[k/3] + k%3];
  if (!layout.project(at.data(), {}, 0., delta.data(), 1, 1)) return 4;
  for (size_t k = 0; k < at.size(); ++k) got[3*layout.slot[k/3] + k%3] = delta[k];

  // Check all coordinates, including the slots that should stay put.
  double worst = 0.;
  size_t where = 0;
  for (size_t k = 0; k < got.size(); ++k) {
    if (!std::isfinite(got[k])) return 5;
    const double err = std::fabs(got[k] - want[k]);
    if (err > worst) { worst = err; where = k; }
  }
  std::printf("%zu slots, %zu pairs, max absolute error %.12g at slot %zu axis %zu (got %.17g, want %.17g)\n",
              n, m, worst, where/3, where%3, got[where], want[where]);
  return worst < 1e-9 ? 0 : 1;
}
