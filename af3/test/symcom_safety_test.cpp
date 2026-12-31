#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "../src/symcom.cuh"

static int check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL symcom_safety_test: %s\n", msg);
    return 1;
  }
  return 0;
}

int main() {
  int err = 0;

  // 1. Negative chains and out-of-range live slots in centroids / scatter
  {
    std::vector<int> chainOf = {0, 1};
    std::vector<float> x = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
    std::vector<double> upd(6, 0.0), com, gcom(6, 1.0), grad(6, 0.0);
    std::vector<int> count;

    lf::symcom::centroids({-1, 0, 99}, chainOf, x.data(), upd.data(), -3, com, count);
    err |= check(com.empty() && count.empty(), "negative chains clears outputs");

    lf::symcom::centroids({-1, 0, 1, 99}, chainOf, x.data(), upd.data(), 2, com, count);
    err |= check(count.size() == 2 && count[0] == 1 && count[1] == 1, "OOB live slots ignored in centroids");

    lf::symcom::scatter({-1, 0, 1, 99}, chainOf, gcom, 2, grad.data());
    err |= check(grad[0] == 1.0 && grad[3] == 1.0, "OOB live slots ignored in scatter");

    // Short gcom must not OOB-read
    std::vector<double> shortGcom = {2.0};
    lf::symcom::scatter({0, 1}, chainOf, shortGcom, 2, grad.data());
    err |= check(grad[0] == 1.0, "short gcom rejected in scatter");
  }

  // 2. gradient bounds and non-finite checks
  {
    const std::vector<double> com = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    std::vector<double> gcom;

    err |= check(!lf::symcom::gradient({0, 1}, {1}, com, 2, 3.0, 1.0, gcom), "a/b length mismatch rejected");
    err |= check(!lf::symcom::gradient({-1}, {0}, com, 2, 3.0, 1.0, gcom), "negative a[k] rejected");
    err |= check(!lf::symcom::gradient({0}, {5}, com, 2, 3.0, 1.0, gcom), "out-of-range b[k] rejected");
    err |= check(!lf::symcom::gradient({0}, {1}, {0.0, 0.0}, 2, 3.0, 1.0, gcom), "short com rejected");
    err |= check(!lf::symcom::gradient({0}, {1}, com, -1, 3.0, 1.0, gcom), "negative chains rejected");
    err |= check(!lf::symcom::gradient({0}, {1}, com, 2, 3.0, std::numeric_limits<double>::quiet_NaN(), gcom),
                 "NaN weight rejected");
    err |= check(!lf::symcom::gradient({0}, {1}, com, 2, 3.0, std::numeric_limits<double>::infinity(), gcom),
                 "Inf weight rejected");
    err |= check(!lf::symcom::gradient({0}, {1}, com, 2, std::numeric_limits<double>::quiet_NaN(), 1.0, gcom),
                 "NaN buffer rejected");

    // Valid call still succeeds
    err |= check(lf::symcom::gradient({0}, {1}, com, 2, 3.0, 1.0, gcom), "valid gradient passes");
    err |= check(std::fabs(gcom[0] - 1.0) < 1e-12 && std::fabs(gcom[3] + 1.0) < 1e-12, "valid gradient values");
  }

  if (err == 0) std::printf("PASS symcom_safety_test\n");
  return err;
}
