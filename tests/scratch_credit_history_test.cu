// nvcc -std=c++17 -Iaf3/src tests/scratch_credit_history_test.cu -o /tmp/scratch-credit-history
#include "common.cuh"
#include <cstdio>

int main() {
  // The first decision has already been made. Re-asking at the same size
  // exercises only the host bookkeeping, without querying device memory.
  auto& plan = LEVERS["grid.chain"];
  plan.decided = plan.taken = true;
  plan.reserved = 128;
  SHARED_SLOT["grid.a"] = SHARED_SLOT["grid.b"] = 0;
  int backing = 0;
  SCRATCH["slot.0"] = {&backing, 64};

  lever("grid.chain", 128, {{"grid.a", 12}, {"grid.b", 10}});
  for (int block = 0; block < 64; ++block)
    lever("grid.chain", 128, {{"grid.b", 40}, {"grid.a", 32}});
  if (plan.held.size() != 2 || othersReserved("other") != 116) {
    std::fputs("repeated requests must retain two logical names and credit the shared slot once\n", stderr);
    return 1;
  }

  SHARED_SLOT.erase("grid.b");
  int second = 0;
  SCRATCH["grid.b"] = {&second, 32};
  if (othersReserved("other") != 106) {
    std::fputs("separate backings must each receive their first recorded credit\n", stderr);
    return 1;
  }
  std::puts("PASS bounded scratch credit history");
  return 0;
}
