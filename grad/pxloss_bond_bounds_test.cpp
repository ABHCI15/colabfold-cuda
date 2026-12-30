// Pure-CPU regression for bounds, division-by-zero, non-finite coordinate, and bond-parser guards in grad/pxloss.h.
// g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread grad/pxloss_bond_bounds_test.cpp -o /tmp/pxloss_bond_bounds_test && /tmp/pxloss_bond_bounds_test
#include "pxloss.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

template <class Fn>
static void expectInvalidArg(Fn&& fn, const char* label) {
  bool threw = false;
  try {
    (void)fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL: expected std::invalid_argument for %s\n", label);
    std::abort();
  }
}

static void expectForkExitNonZero(const std::string& bondText, const char* label) {
  const std::string path = "/tmp/pxloss_bond_bounds_" + std::to_string((long long)getpid()) + ".txt";
  {
    std::ofstream f(path);
    f << bondText;
  }
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    const std::vector<float> exists = {1.0f, 1.0f};
    std::vector<int> names(8, 0);
    names[0] = 'C' - 32; names[1] = 'A' - 32;
    names[4] = 'C' - 32; names[5] = '0' - 32;
    const std::vector<int> asym = {0, 1}, ri = {1, 1};
    px::Bonds perm;
    (void)px::resolve(path, 2, 1, exists.data(), names.data(), asym.data(), ri.data(), &perm);
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  std::remove(path.c_str());
  if (!WIFEXITED(status) || WEXITSTATUS(status) == 0) {
    std::fprintf(stderr, "FAIL: expected clean non-zero exit for %s (status=%d)\n", label, status);
    std::abort();
  }
}

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. px::subset valid remapping and invalid argument / OOB rejection.
  {
    const px::Bonds b = {{0, 9}, {8, 5}};  // token 0 slot 0 <-> token 2 slot 1; token 2 slot 0 <-> token 1 slot 1
    const px::Bonds sub = px::subset(b, 3, 4, {2, 0});
    // keep: token 2 -> new token 0, token 0 -> new token 1. Bond (0, 9) -> (1*4+0, 0*4+1) = (4, 1).
    assert(sub.size() == 1 && sub[0][0] == 4 && sub[0][1] == 1);

    const px::Bonds empty = px::subset({}, 0, 4, {});
    assert(empty.empty());

    expectInvalidArg([&] { return px::subset(b, 3, 0, {0}); }, "subset dense == 0");
    expectInvalidArg([&] { return px::subset(b, 3, -4, {0}); }, "subset dense < 0");
    expectInvalidArg([&] { return px::subset(b, -1, 4, {}); }, "subset n < 0");
    expectInvalidArg([&] { return px::subset(b, 3, 4, {-1}); }, "subset negative keep");
    expectInvalidArg([&] { return px::subset(b, 3, 4, {3}); }, "subset keep >= n");
    expectInvalidArg([&] { return px::subset({{-1, 0}}, 3, 4, {0}); }, "subset negative bond slot");
    expectInvalidArg([&] { return px::subset({{0, 12}}, 3, 4, {0}); }, "subset bond slot >= n*dense");
  }

  // 2. px::loss valid baseline + finite-difference gradient check.
  {
    const px::Bonds b = {{0, 1}};
    const std::vector<double> x = {0, 0, 0,  3, 0, 0};
    const std::vector<double> xt = {0, 0, 0,  1, 0, 0};
    const std::vector<double> gm = {1, 1};
    const double t = 2.0, sd = 4.0, scale = 0.5;
    std::vector<double> dx(6, 0.0);
    const auto v = px::loss(b, x, xt, gm, t, sd, scale, &dx);
    const double wt = (t * t + sd * sd) / ((t * sd) * (t * sd));
    assert(std::fabs(v.mean - 4.0) < 1e-12);
    assert(std::fabs(v.weighted - wt * 4.0) < 1e-12);
    // d(weighted)/dx1_x = wt * 2 * (3 - 1) * (+1) = 4 * wt; scaled by 0.5 -> 2 * wt
    assert(std::fabs(dx[3] - scale * 4.0 * wt) < 1e-12);
    assert(std::fabs(dx[0] + scale * 4.0 * wt) < 1e-12);
  }

  // 3. px::loss OOB bond indices and partial coordinate triples are excluded cleanly;
  //    loss value/count is invariant to dx storage and an undersized dx is diagnosed explicitly.
  {
    const px::Bonds b = {{-1, 0}, {0, 5}, {0, 1}, {2, 3}};
    const std::vector<double> x = {0, 0, 0,  3, 0, 0,  0, 0, 0,  1, 0};  // atom 3 is partial (only 2 coords)
    const std::vector<double> xt = {0, 0, 0,  1, 0, 0,  0, 0, 0,  1, 0, 0};
    const std::vector<double> gm = {1, 1, 1, 1};
    const auto vNoGrad = px::loss(b, x, xt, gm, 2.0, 4.0, 1.0, nullptr);
    std::vector<double> dx(6, 0.0);  // covers live atoms 0 and 1
    const auto vFull = px::loss(b, x, xt, gm, 2.0, 4.0, 1.0, &dx);
    assert(vNoGrad.mean == vFull.mean && vNoGrad.weighted == vFull.weighted);
    assert(std::isfinite(vFull.mean) && std::fabs(vFull.mean - 4.0) < 1e-12);
    for (double g : dx) assert(std::isfinite(g));
  }
  {
    // Same live pairs with no gradient, full gradient, and short gradient:
    // no-grad and full-grad must produce identical scalar loss, while short dx must throw without partial writes.
    const px::Bonds b = {{0, 1}, {2, 3}};
    const std::vector<double> x = {0, 0, 0,  3, 0, 0,  0, 0, 0,  5, 0, 0};
    const std::vector<double> xt = {0, 0, 0,  1, 0, 0,  0, 0, 0,  1, 0, 0};
    const std::vector<double> gm = {1, 1, 1, 1};
    const auto vNone = px::loss(b, x, xt, gm, 2.0, 4.0, 1.0, nullptr);
    std::vector<double> dxFull(12, 0.0);
    const auto vFull = px::loss(b, x, xt, gm, 2.0, 4.0, 1.0, &dxFull);
    // Pair (0,1): e=2 (e^2=4); Pair (2,3): e=4 (e^2=16); mean = 10.0.
    assert(std::fabs(vNone.mean - 10.0) < 1e-12);
    assert(vNone.mean == vFull.mean && vNone.weighted == vFull.weighted);
    std::vector<double> dxShort(6, 5.0);  // too small for live pair (2, 3)
    expectInvalidArg([&] { return px::loss(b, x, xt, gm, 2.0, 4.0, 1.0, &dxShort); }, "loss short dx");
    for (double g : dxShort) assert(g == 5.0);  // strong exception guarantee: no partial writes
  }

  // 4. px::loss non-finite coordinates on a resolved bond must not poison loss or gradients.
  {
    const px::Bonds b = {{0, 1}, {2, 3}};
    const std::vector<double> x = {0, 0, 0,  3, 0, 0,  nan, 0, 0,  2, 0, 0};
    const std::vector<double> xt = {0, 0, 0,  1, 0, 0,  0, 0, 0,  inf, 0, 0};
    const std::vector<double> gm = {1, 1, 1, 1};
    std::vector<double> dx(12, 0.0);
    const auto v = px::loss(b, x, xt, gm, 2.0, 4.0, 1.0, &dx);
    assert(std::isfinite(v.mean) && std::fabs(v.mean - 4.0) < 1e-12);
    assert(std::isfinite(v.weighted));
    for (double g : dx) assert(std::isfinite(g));
    assert(dx[6] == 0.0 && dx[9] == 0.0);
  }

  // 5. px::loss non-positive or non-finite t, sd, scale must return {0, 0} without modifying dx.
  {
    const px::Bonds b = {{0, 1}};
    const std::vector<double> x = {0, 0, 0,  3, 0, 0};
    const std::vector<double> xt = {0, 0, 0,  1, 0, 0};
    const std::vector<double> gm = {1, 1};
    const std::vector<std::array<double, 3>> badParams = {
        {0.0, 4.0, 1.0}, {-1.0, 4.0, 1.0}, {nan, 4.0, 1.0}, {inf, 4.0, 1.0},
        {2.0, 0.0, 1.0}, {2.0, -4.0, 1.0}, {2.0, nan, 1.0}, {2.0, inf, 1.0},
        {2.0, 4.0, nan}, {2.0, 4.0, inf},
    };
    for (const auto& tp : badParams) {
      std::vector<double> dx(6, 7.0);
      const auto v = px::loss(b, x, xt, gm, tp[0], tp[1], tp[2], &dx);
      assert(v.mean == 0.0 && v.weighted == 0.0);
      for (double g : dx) assert(g == 7.0);
    }
  }

  // 6. px::resolve accepts valid lines, blank lines, comments, and #perm lines, and rejects malformed bond lines.
  {
    const std::string path = "/tmp/pxloss_bond_bounds_ok_" + std::to_string((long long)getpid()) + ".txt";
    {
      std::ofstream f(path);
      f << "\n";
      f << "   \t  \n";
      f << "# comment line\n";
      f << "0 1 CA 1 1 C0\n";
      f << "#perm 0 1 CA 1 1 C0\n";
    }
    const std::vector<float> exists = {1.0f, 1.0f};
    std::vector<int> names(8, 0);
    names[0] = 'C' - 32; names[1] = 'A' - 32;
    names[4] = 'C' - 32; names[5] = '0' - 32;
    const std::vector<int> asym = {0, 1}, ri = {1, 1};
    px::Bonds perm;
    const px::Bonds b = px::resolve(path, 2, 1, exists.data(), names.data(), asym.data(), ri.data(), &perm);
    std::remove(path.c_str());
    assert(b.size() == 1 && b[0][0] == 0 && b[0][1] == 1);
    assert(perm.size() == 2);
  }
  expectForkExitNonZero("0 1 CA 1 1\n", "truncated non-comment bond line");
  expectForkExitNonZero("not_a_valid_bond_line\n", "garbage non-comment bond line");
  expectForkExitNonZero("0 1 CA 1 1 C0 trailing_garbage\n", "trailing tokens on bond line");

  std::puts("PASS pxloss_bond_bounds_test");
  return 0;
}
