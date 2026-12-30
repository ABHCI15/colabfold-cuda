// Offline regression test for grad/boltz2sym.h:
//   1. WorkerPool floating-point environment propagation (std::fesetround): persistent helper
//      threads must adopt the caller's fenv_t on every dispatch.
//   2. WorkerPool exception safety: throwing in either a helper worker or the caller thread must
//      not call std::terminate() or leave dangling curFn references (stack UAF), and the pool
//      must remain reusable afterward.
//   3. AVX-512F FMA contraction parity under baseline -O3 (!defined(__FMA__)): scanSoARangeAvx512,
//      scoreTileFullAvx512, and scorePointVsExtAvx512 must match unfused scalar distSq3 at 0 ULP.
//
// CPU-only:
//   g++ -std=c++17 -O3 -Wall -Wextra -pthread -Igrad grad/boltz2sym_pool_fma_test.cpp -o /tmp/b2sym_test && /tmp/b2sym_test
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -pthread -Igrad grad/boltz2sym_pool_fma_test.cpp -o /tmp/b2sym_asan && /tmp/b2sym_asan
#include "boltz2sym.h"

#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFail;
  }
}

void testFenvPropagation() {
  std::fesetround(FE_TONEAREST);
  // Warm up persistent helper threads under FE_TONEAREST.
  std::atomic<int> seen{0};
  b2::detail::parallelRun(64, [&](size_t) { seen.fetch_add(1, std::memory_order_relaxed); });
  check(seen.load() == 64, "fenv warmup ran all 64 tasks");

  // Switch caller to FE_UPWARD and verify every task observes FE_UPWARD.
  if (std::fesetround(FE_UPWARD) == 0) {
    std::atomic<int> mismatch{0};
    b2::detail::parallelRun(256, [&](size_t) {
      if (std::fegetround() != FE_UPWARD) mismatch.fetch_add(1, std::memory_order_relaxed);
    });
    check(mismatch.load() == 0, "all workers observe FE_UPWARD after pool warmup");
    std::fesetround(FE_TONEAREST);
  }

  // Verify every task observes FE_TONEAREST again.
  {
    std::atomic<int> mismatch{0};
    b2::detail::parallelRun(256, [&](size_t) {
      if (std::fegetround() != FE_TONEAREST) mismatch.fetch_add(1, std::memory_order_relaxed);
    });
    check(mismatch.load() == 0, "all workers observe FE_TONEAREST after restore");
  }
}

void testExceptionSafety() {
  // 2a. Caller thread throws on task 0 while workers execute other tasks.
  bool caughtCaller = false;
  try {
    b2::detail::parallelRun(64, [&](size_t i) {
      if (i == 0) throw std::runtime_error("caller-boom");
      volatile int sink = 0;
      for (int k = 0; k < 2000; ++k) sink += k;
    });
  } catch (const std::runtime_error& e) {
    caughtCaller = (std::string(e.what()) == "caller-boom");
  }
  check(caughtCaller, "caller exception caught cleanly without UAF/deadlock");

  // 2b. Helper thread throws on a late task while caller is still running.
  bool caughtWorker = false;
  try {
    b2::detail::parallelRun(64, [&](size_t i) {
      if (i == 63) throw std::runtime_error("worker-boom");
      volatile int sink = 0;
      for (int k = 0; k < 1000; ++k) sink += k;
    });
  } catch (const std::runtime_error& e) {
    caughtWorker = (std::string(e.what()) == "worker-boom");
  }
  check(caughtWorker, "worker exception caught cleanly without std::terminate");

  // 2c. Pool stays healthy for subsequent work.
  std::atomic<int> sum{0};
  b2::detail::parallelRun(64, [&](size_t i) { sum.fetch_add((int)i, std::memory_order_relaxed); });
  check(sum.load() == 63 * 64 / 2, "pool remains reusable after exceptions");
}

void testAvx512FmaParity() {
#if defined(B2_HAVE_X86_SIMD_TARGET) && !defined(__FMA__) && !defined(__AVX512F__)
  if (b2::detail::cpuSimdLevel() < 2) return;
  // Find a concrete triple (dx, dy, dz) where unfused (dx*dx + dy*dy) + dz*dz < 225.0
  // while fused fma(dz, dz, fma(dy, dy, dx*dx)) == 225.0.
  double bx = 0.0, by = 0.0, bz = 0.0;
  bool found = false;
  for (int k = 1; k < 100000 && !found; ++k) {
    const double dx = 7.0 + k * 1e-6;
    const double dy = 8.0 + k * 1.3e-6;
    const double rem = 225.0 - (dx * dx + dy * dy);
    if (rem <= 0.0) continue;
    const double dz0 = std::sqrt(rem);
    for (int step = -4; step <= 4; ++step) {
      double dz = dz0;
      for (int s = 0; s < std::abs(step); ++s) dz = std::nextafter(dz, step > 0 ? 1e9 : 0.0);
      const double unfused = b2::detail::distSq3(0.0, 0.0, 0.0, dx, dy, dz);
      const double fused = std::fma(dz, dz, std::fma(dy, dy, dx * dx));
      if (unfused < 225.0 && !(fused < 225.0)) {
        bx = dx; by = dy; bz = dz;
        found = true;
        break;
      }
    }
  }
  check(found, "constructed FMA vs unfused 15A boundary witness");
  if (!found) return;

  // Test scanSoARangeAvx512: 8 identical witness points must all be emitted (matching distSq3).
  alignas(64) double tx[8], ty[8], tz[8];
  uint32_t ids[8];
  for (int i = 0; i < 8; ++i) { tx[i] = bx; ty[i] = by; tz[i] = bz; ids[i] = (uint32_t)i; }
  int scalarHits = 0;
  for (int i = 0; i < 8; ++i) {
    const double d2 = b2::detail::distSq3(0.0, 0.0, 0.0, tx[i], ty[i], tz[i]);
    if (d2 < 225.0 && std::sqrt(d2) < 15.0) ++scalarHits;
  }
  int avx512Hits = 0;
  b2::detail::scanSoARangeAvx512(0.0, 0.0, 0.0, tx, ty, tz, ids, 0, 8,
                                 [&](uint32_t, double) { ++avx512Hits; });
  check(avx512Hits == scalarHits, "scanSoARangeAvx512 matches unfused scalar distSq3");

  // Test scorePointVsExtAvx512 at the exact hi2 = nextafter(225.0, 0.0) band boundary.
  const double unf = b2::detail::distSq3(0.0, 0.0, 0.0, bx, by, bz);
  alignas(64) double dt[8], hi2[8], lo2[8];
  for (int i = 0; i < 8; ++i) {
    dt[i] = std::sqrt(unf);
    hi2[i] = unf;  // unfused <= hi2 passes; fused (225.0) > hi2 fails!
    lo2[i] = 0.0;
  }
  b2::detail::LddtAcc accAvx512{};
  b2::detail::scorePointVsExtAvx512(0.0, 0.0, 0.0, tx, ty, tz, dt, hi2, lo2, 0, 8, accAvx512);
  b2::detail::LddtAcc accAvx2{};
  b2::detail::scorePointVsExtAvx2(0.0, 0.0, 0.0, tx, ty, tz, dt, hi2, lo2, 0, 8, accAvx2);
  check(accAvx512.q == accAvx2.q && accAvx512.c == accAvx2.c && accAvx512.q == 32,
        "scorePointVsExtAvx512 matches AVX2/scalar at FMA boundary");

  // Test scoreTileFullAvx512 on the same witness.
  b2::detail::PairTile tile{};
  for (uint32_t i = 0; i < 8; ++i) {
    tile.i1[i] = 0; tile.i2[i] = i;
    tile.dt[i] = dt[i]; tile.hi2[i] = hi2[i]; tile.lo2[i] = lo2[i];
  }
  tile.n = 8;
  double p1x[1] = {0.0}, p1y[1] = {0.0}, p1z[1] = {0.0};
  b2::detail::LddtAcc t512{}, t2{};
  b2::detail::scoreTileFullAvx512(tile, p1x, p1y, p1z, tx, ty, tz, t512);
  b2::detail::scoreTileFullAvx2(tile, p1x, p1y, p1z, tx, ty, tz, t2);
  check(t512.q == t2.q && t512.c == t2.c && t512.q == 32,
        "scoreTileFullAvx512 matches AVX2/scalar at FMA boundary");
#endif
}

}  // namespace

int main() {
  testFenvPropagation();
  testExceptionSafety();
  testAvx512FmaParity();
  if (gFail) {
    std::fprintf(stderr, "FAILED (%d checks)\n", gFail);
    return 1;
  }
  std::printf("PASS boltz2sym_pool_fma_test\n");
  return 0;
}
