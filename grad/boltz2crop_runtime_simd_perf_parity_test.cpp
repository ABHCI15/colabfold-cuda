// Standalone 0-ULP bit-exact parity, IEEE-754 rounding-mode, boundary-strip,
// non-finite/extreme-scale, and warm benchmark suite for grad/boltz2crop.h
// runtime x86_64 AVX2/AVX-512F dispatch.
//
// Compile & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I grad grad/boltz2crop_runtime_simd_perf_parity_test.cpp -o /tmp/b2crop_rsimd_test
//   /tmp/b2crop_rsimd_test [--bench] [--ref-digest <16-hex>]
#include "boltz2crop.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

static inline uint64_t fnvMix64(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ull;
  return h;
}

static inline uint64_t doubleBits(double x) noexcept {
  uint64_t b = 0;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

struct ComplexFixture {
  int n = 0;
  int dense = 8;
  std::vector<int> asym, res, center;
  std::vector<char> exists;
  std::vector<double> xt, gm;
};

static ComplexFixture buildComplex(uint64_t seed, int nChains, int resPerChain, int nLigands) {
  ComplexFixture f;
  f.dense = 8;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  const size_t estTok = (size_t)nChains * (size_t)resPerChain + (size_t)nLigands * 14u;
  f.asym.reserve(estTok);
  f.res.reserve(estTok);
  f.center.reserve(estTok);
  f.exists.reserve(estTok * (size_t)f.dense);
  f.xt.reserve(estTok * (size_t)f.dense * 3u);
  f.gm.reserve(estTok * (size_t)f.dense);

  for (int c = 0; c < nChains; ++c) {
    const double cx = (c % 3) * 11.5;
    const double cy = ((c / 3) % 3) * 11.5;
    const double cz = (c / 9) * 11.5;
    for (int r = 0; r < resPerChain; ++r) {
      const int t = (int)f.asym.size();
      f.asym.push_back(c);
      f.res.push_back(r);
      f.center.push_back(t * f.dense);
      const size_t base = (size_t)t * (size_t)f.dense;
      f.exists.resize(base + (size_t)f.dense, 0);
      f.xt.resize((base + (size_t)f.dense) * 3u, 0.0);
      f.gm.resize(base + (size_t)f.dense, 0.0);
      const double px = cx + 8.5 * std::cos(0.38 * r) + 0.3 * N(rng);
      const double py = cy + 8.5 * std::sin(0.38 * r) + 0.3 * N(rng);
      const double pz = cz + 0.42 * r + 0.3 * N(rng);
      for (int s = 0; s < 7; ++s) {
        const size_t sl = base + (size_t)s;
        f.exists[sl] = 1;
        f.xt[sl * 3u + 0u] = px + 1.1 * std::cos((double)s);
        f.xt[sl * 3u + 1u] = py + 1.1 * std::sin((double)s);
        f.xt[sl * 3u + 2u] = pz + 0.3 * (double)s;
        f.gm[sl] = 1.0;
      }
    }
  }
  for (int l = 0; l < nLigands; ++l) {
    for (int a = 0; a < 14; ++a) {
      const int t = (int)f.asym.size();
      f.asym.push_back(100 + l);
      f.res.push_back(0);
      f.center.push_back(t * f.dense);
      const size_t base = (size_t)t * (size_t)f.dense;
      f.exists.resize(base + (size_t)f.dense, 0);
      f.xt.resize((base + (size_t)f.dense) * 3u, 0.0);
      f.gm.resize(base + (size_t)f.dense, 0.0);
      f.exists[base] = 1;
      f.xt[base * 3u + 0u] = (l % 3) * 10.5 + 1.3 * std::cos((double)a);
      f.xt[base * 3u + 1u] = ((l / 3) % 3) * 10.5 + 1.3 * std::sin((double)a);
      f.xt[base * 3u + 2u] = 5.0 + 0.25 * (double)a;
      f.gm[base] = 1.0;
    }
  }
  f.n = (int)f.asym.size();
  return f;
}

static uint64_t hashEntry(uint64_t h, const b2crop::Entry& E) noexcept {
  h = fnvMix64(h, E.tok.size());
  for (const auto& t : E.tok) {
    h = fnvMix64(h, (uint64_t)(uint32_t)t.asym);
    h = fnvMix64(h, (uint64_t)(uint32_t)t.res);
    h = fnvMix64(h, doubleBits(t.c[0]));
    h = fnvMix64(h, doubleBits(t.c[1]));
    h = fnvMix64(h, doubleBits(t.c[2]));
    h = fnvMix64(h, (uint64_t)t.resolved);
    h = fnvMix64(h, (uint64_t)(uint32_t)t.atoms);
  }
  h = fnvMix64(h, E.chains.size());
  for (int c : E.chains) h = fnvMix64(h, (uint64_t)(uint32_t)c);
  h = fnvMix64(h, E.ifaces.size());
  for (const auto& p : E.ifaces) {
    h = fnvMix64(h, (uint64_t)(uint32_t)p.first);
    h = fnvMix64(h, (uint64_t)(uint32_t)p.second);
  }
  return h;
}

static uint64_t hashIntVec(uint64_t h, const std::vector<int>& v) noexcept {
  h = fnvMix64(h, v.size());
  for (int x : v) h = fnvMix64(h, (uint64_t)(uint32_t)x);
  return h;
}

// Exercise every hot path and boundary condition under the currently active IEEE-754 rounding mode.
static uint64_t runParitySuiteForCurrentRounding(const char* rname) {
  uint64_t h = 14695981039346656037ull;

  // 1. Direct hasContactSoA across all lane offsets 0..17, exact 5 A boundary, and FMA witness w1.
  {
    volatile double w1x = 0x1.039d9a5128204p+2;
    volatile double w1y = 0x1.e4fdbc8002122p+0;
    volatile double w1z = 0x1.1cf26d2f83007p+1;
    const std::array<double, 3> w1 = {w1x, w1y, w1z};
    const std::array<double, 3> zero = {0.0, 0.0, 0.0};
    const bool expectW1 = b2crop::detail::squaredDistance(w1, zero, 0) <= 25.0;

    for (int n2 = 1; n2 <= 19; ++n2) {
      for (int pos = 0; pos < n2; ++pos) {
        std::vector<double> cx(1 + (size_t)n2, 100.0);
        std::vector<double> cy(1 + (size_t)n2, 0.0);
        std::vector<double> cz(1 + (size_t)n2, 0.0);
        cx[0] = 0.0;
        cx[1 + (size_t)pos] = w1[0];
        cy[1 + (size_t)pos] = w1[1];
        cz[1 + (size_t)pos] = w1[2];
        const bool got = b2crop::detail::hasContactSoA(cx.data(), cy.data(), cz.data(), 0, 1, 1, 1 + n2, 25.0, 0);
        if (got != expectW1) {
          std::fprintf(stderr, "FAIL [%s] hasContactSoA w1 n2=%d pos=%d got=%d expected=%d\n",
                       rname, n2, pos, (int)got, (int)expectW1);
          std::exit(1);
        }
        h = fnvMix64(h, (uint64_t)got);
      }
    }

    // Exact 5.0 A, 5.0 - 1 ULP, 5.0 + 1 ULP across padded vector lanes.
    const double d5m = std::nextafter(5.0, 0.0);
    const double d5p = std::nextafter(5.0, 10.0);
    for (double probe : {d5m, 5.0, d5p}) {
      for (int pad = 0; pad <= 17; ++pad) {
        std::vector<std::array<double, 3>> pts;
        std::vector<int> ch;
        pts.push_back({0.0, 0.0, 0.0});
        ch.push_back(0);
        for (int k = 0; k < pad; ++k) {
          pts.push_back({50.0 + 0.1 * k, 0.0, 0.0});
          ch.push_back(1);
        }
        pts.push_back({probe, 0.0, 0.0});
        ch.push_back(1);
        const auto ifc = b2crop::interfaces(pts, ch, 5.0);
        const bool expectHit = b2crop::detail::squaredDistance({0.0, 0.0, 0.0}, {probe, 0.0, 0.0}, 0) <= 25.0;
        if ((!ifc.empty()) != expectHit) {
          std::fprintf(stderr, "FAIL [%s] interfaces 5A boundary probe=%a pad=%d\n", rname, probe, pad);
          std::exit(1);
        }
        h = fnvMix64(h, ifc.size());
      }
    }
  }

  // 2. pickInterface 15 A and 20 A boundary strips (including 1-ULP strips below 225.0 and 400.0)
  //    on both dense-grid (na*nb > 1024 compact) and hash-grid (na*nb > 1024 wide span) paths.
  {
    const double s15_lo = std::sqrt(224.999999999998);
    const double s15_in1 = std::nextafter(15.0, 0.0);
    const double s15_in2 = std::nextafter(s15_in1, 0.0);
    const double s15_eq = 15.0;
    const double s15_hi = std::nextafter(15.0, 20.0);
    const double s20_lo = std::sqrt(399.999999999998);
    const double s20_in1 = std::nextafter(20.0, 0.0);
    const double s20_in2 = std::nextafter(s20_in1, 0.0);
    const double s20_eq = 20.0;
    const double s20_hi = std::nextafter(20.0, 30.0);

    const double probes[] = {s15_lo, s15_in2, s15_in1, s15_eq, s15_hi, s20_lo, s20_in2, s20_in1, s20_eq, s20_hi};

    for (bool wideHash : {false, true}) {
      for (size_t pi = 0; pi < sizeof(probes) / sizeof(probes[0]); ++pi) {
        const double gap = probes[pi];
        b2crop::Entry E;
        E.chains = {0, 1};
        E.ifaces = {{0, 1}};
        // 40 tokens in chain 0 and 40 tokens in chain 1 -> na*nb = 1600 > 1024 (exercises voxel + SIMD checkBucket).
        // Place most tokens far away (> 30 A), and place exact strip-boundary pairs at varying bucket lane positions.
        for (int i = 0; i < 40; ++i) {
          const double x = (i < 12) ? (double)i * 0.15 : (wideHash ? (30000.0 + (double)i * 100.0) : (200.0 + (double)i * 2.0));
          E.tok.push_back({0, i, {x, 0.0, 0.0}, true, 4});
        }
        for (int j = 0; j < 40; ++j) {
          if (j < 13) {
            // Same 20 A voxel, varying offsets so SIMD lanes 0..7 + masked tail all see boundary distances.
            const double y = (j == 7 || j == 11) ? gap : (gap + 0.05 * (double)(j + 1));
            E.tok.push_back({1, j, {0.15 * (double)(j % 12), y, 0.0}, true, 4});
          } else {
            const double x = wideHash ? (-30000.0 - (double)j * 100.0) : (500.0 + (double)j * 2.0);
            E.tok.push_back({1, j, {x, 100.0, 0.0}, true, 4});
          }
        }
        // Record draw limits (exposes exact cand.size()) and kept tokens across multiple deterministic picks.
        for (int pick = 0; pick < 5; ++pick) {
          std::vector<int> limits;
          auto draw = [&](int lim) -> int {
            limits.push_back(lim);
            return (pick * 7 + (int)limits.size()) % lim;
          };
          try {
            auto kept = b2crop::crop(E, 24, 200, draw, -1, {0, 1}, 0, 4);
            h = fnvMix64(h, 1ull);
            h = hashIntVec(h, limits);
            h = hashIntVec(h, kept);
          } catch (const std::runtime_error&) {
            h = fnvMix64(h, 0xdeadbeefull);
            h = hashIntVec(h, limits);
          }
        }
      }
    }

    // 3D diagonal strip pairs whose d2 falls strictly inside [224.999999999999, 225.0] and [399.999999999999, 400.0].
    {
      b2crop::Entry E;
      E.chains = {0, 1};
      E.ifaces = {{0, 1}};
      const double c15 = std::sqrt(225.0 / 3.0);
      const double c20 = std::sqrt(400.0 / 3.0);
      for (int i = 0; i < 36; ++i) E.tok.push_back({0, i, {0.0, 0.0, (double)i * 0.02}, true, 3});
      for (int j = 0; j < 36; ++j) {
        const double base = (j < 18) ? c15 : c20;
        const double off = std::nextafter(base, (j % 3 == 0) ? 0.0 : (j % 3 == 1 ? base : 100.0));
        E.tok.push_back({1, j, {off, off, off + (double)(j % 5) * 0.0000001}, true, 3});
      }
      for (int seed = 0; seed < 8; ++seed) {
        std::mt19937_64 rng(9000 + (uint64_t)seed);
        std::vector<int> limits;
        auto draw = [&](int lim) -> int {
          limits.push_back(lim);
          return (int)(rng() % (uint64_t)lim);
        };
        auto kept = b2crop::crop(E, 30, 200, draw, -1, {0, 1}, 0, 8);
        h = hashIntVec(h, limits);
        h = hashIntVec(h, kept);
      }
    }
  }

  // 3. crop() distance pass: NaN / Inf / subnormal / overflow / -0.0 across every SIMD lane 0..7 + tail.
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Extreme finite scales mixed inside 8-wide SIMD blocks (must match scalar dist() exactly without overflow/underflow).
    const double scales[] = {0.0, -0.0, 0x1p-1070, 0x1p-600, 0x1p-512, 0x1p-511, 1.0, 12.345, 0x1p510, 0x1p511, 0x1p600, 0x1p1021};
    for (int lane = 0; lane < 9; ++lane) {
      b2crop::Entry E;
      E.chains = {0};
      E.tok.push_back({0, 0, {0.0, 0.0, 0.0}, true, 1});
      for (int i = 1; i < 20; ++i) {
        const double v = (i == lane + 1) ? scales[(size_t)(lane % (int)(sizeof(scales) / sizeof(scales[0])))] : (double)i * 1.5;
        E.tok.push_back({0, i, {v, (i == lane + 1) ? v * 0.5 : 0.25 * (double)i, 0.0}, true, 1});
      }
      auto kept = b2crop::crop(E, 10, 100, [](int) { return 0; }, 0, {-1, -1}, 0, 0);
      h = hashIntVec(h, kept);
    }

    // NaN or +/-Inf placed at every lane position 1..17 (must ALWAYS throw runtime_error).
    for (double bad : {nan, inf, -inf}) {
      for (int badIdx = 1; badIdx <= 17; ++badIdx) {
        for (int coord = 0; coord < 3; ++coord) {
          b2crop::Entry E;
          E.chains = {0};
          for (int i = 0; i < 20; ++i) {
            std::array<double, 3> p = {(double)i * 2.0, (double)i * 0.5, 0.0};
            if (i == badIdx) p[(size_t)coord] = bad;
            E.tok.push_back({0, i, p, true, 1});
          }
          bool threw = false;
          try {
            (void)b2crop::crop(E, 10, 100, [](int) { return 0; }, 0, {-1, -1}, 0, 0);
          } catch (const std::runtime_error&) {
            threw = true;
          }
          if (!threw) {
            std::fprintf(stderr, "FAIL [%s] crop did not throw for non-finite coord at idx=%d axis=%d\n",
                         rname, badIdx, coord);
            std::exit(1);
          }
          h = fnvMix64(h, 0x1234ull + (uint64_t)badIdx * 3u + (uint64_t)coord);
        }
      }
    }
  }

  // 4. Multi-chain complexes: C <= 64 (dense Pass 1 + Pass 2), C > 64 (70 chains), hash-grid fallback,
  //    and extreme cutoff (e != 0).
  {
    // C = 70 chains (exercises !useMask64 && densePairs path).
    std::vector<std::array<double, 3>> pts;
    std::vector<int> ch;
    for (int c = 0; c < 70; ++c) {
      for (int k = 0; k < 10; ++k) {
        pts.push_back({(double)c * 3.5 + 0.2 * (double)k, 0.5 * (double)k, 0.0});
        ch.push_back(c);
      }
    }
    const auto ifc70 = b2crop::interfaces(pts, ch, 5.0);
    h = fnvMix64(h, ifc70.size());
    for (const auto& p : ifc70) {
      h = fnvMix64(h, (uint64_t)(uint32_t)p.first);
      h = fnvMix64(h, (uint64_t)(uint32_t)p.second);
    }

    // Wide coordinates forcing !useDenseGrid hash fallback in interfacesCore.
    std::vector<std::array<double, 3>> wpts = {
        {0.0, 0.0, 0.0}, {4.5, 0.0, 0.0}, {50000.0, 0.0, 0.0}, {50004.9, 0.0, 0.0}, {50005.1, 0.0, 0.0}};
    std::vector<int> wch = {0, 1, 2, 3, 4};
    const auto ifcWide = b2crop::interfaces(wpts, wch, 5.0);
    h = fnvMix64(h, ifcWide.size());
    for (const auto& p : ifcWide) {
      h = fnvMix64(h, (uint64_t)(uint32_t)p.first);
      h = fnvMix64(h, (uint64_t)(uint32_t)p.second);
    }

    // Extreme scale cutoff (e != 0).
    for (double s : {0x1p-600, 0x1p600}) {
      const auto ifcExt = b2crop::interfaces({{0, 0, 0}, {s, 0, 0}, {s, s * 0.5, 0}}, {0, 1, 2}, s);
      h = fnvMix64(h, ifcExt.size());
      for (const auto& p : ifcExt) {
        h = fnvMix64(h, (uint64_t)(uint32_t)p.first);
        h = fnvMix64(h, (uint64_t)(uint32_t)p.second);
      }
    }
  }

  // 5. Realistic Tetramer & Octamer entry + interfaces + crop (both interface & chain queries).
  {
    struct Cfg { uint64_t seed; int nc, rpc, nl, cropTok; };
    const Cfg cfgs[] = {
        {4242, 4, 384, 4, 384},
        {4243, 8, 256, 6, 384},
    };
    for (const auto& cfg : cfgs) {
      const auto fx = buildComplex(cfg.seed, cfg.nc, cfg.rpc, cfg.nl);
      const auto E = b2crop::entry(fx.n, fx.dense, fx.asym.data(), fx.res.data(), fx.center, fx.exists, fx.xt, fx.gm);
      h = hashEntry(h, E);
      std::mt19937_64 rng(cfg.seed + 1000u);
      auto draw = [&](int lim) -> int { return (int)(rng() % (uint64_t)lim); };
      for (int rep = 0; rep < 8; ++rep) {
        const auto keptAuto = b2crop::crop(E, cfg.cropTok, cfg.cropTok * 8, draw);
        h = hashIntVec(h, keptAuto);
        if (!E.ifaces.empty()) {
          const auto keptIface = b2crop::crop(E, cfg.cropTok, cfg.cropTok * 8, draw, -1, E.ifaces[(size_t)rep % E.ifaces.size()]);
          h = hashIntVec(h, keptIface);
        }
        const auto keptChain = b2crop::crop(E, cfg.cropTok, cfg.cropTok * 8, draw, E.chains[(size_t)rep % E.chains.size()], {-1, -1});
        h = hashIntVec(h, keptChain);
      }
    }
  }

  return h;
}

static void runBench() {
  struct Cfg {
    const char* name;
    int nc, rpc, nl, cropTok, eReps, cReps;
  };
  const Cfg cfgs[] = {
      {"Tetramer", 4, 384, 4, 384, 40, 200},
      {"Octamer", 8, 512, 6, 512, 20, 120},
      {"12-mer", 12, 640, 8, 768, 12, 80},
  };
  uint64_t digest = 14695981039346656037ull;
  for (const auto& c : cfgs) {
    const auto f = buildComplex(4242, c.nc, c.rpc, c.nl);
    auto E = b2crop::entry(f.n, f.dense, f.asym.data(), f.res.data(), f.center, f.exists, f.xt, f.gm);
    for (int w = 0; w < 2; ++w) {
      auto ew = b2crop::entry(f.n, f.dense, f.asym.data(), f.res.data(), f.center, f.exists, f.xt, f.gm);
      digest = fnvMix64(digest, ew.ifaces.size());
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < c.eReps; ++r) {
      auto e2 = b2crop::entry(f.n, f.dense, f.asym.data(), f.res.data(), f.center, f.exists, f.xt, f.gm);
      digest = fnvMix64(digest, e2.ifaces.size());
    }
    const double msEntry = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / c.eReps;

    std::vector<std::pair<int, int>> protIfaces;
    for (const auto& p : E.ifaces) {
      if (p.first < 100 && p.second < 100) protIfaces.push_back(p);
    }
    std::mt19937_64 rng1(12345), rng2(54321);
    auto d1 = [&](int k) { return (int)(rng1() % (uint64_t)k); };
    auto d2 = [&](int k) { return (int)(rng2() % (uint64_t)k); };
    for (int w = 0; w < 5; ++w) (void)b2crop::crop(E, c.cropTok, c.cropTok * 8, d1, -1, protIfaces[0]);

    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < c.cReps; ++r) {
      auto k = b2crop::crop(E, c.cropTok, c.cropTok * 8, d1, -1, protIfaces[(size_t)r % protIfaces.size()]);
      for (int v : k) digest = fnvMix64(digest, (uint64_t)(uint32_t)v);
    }
    const double msCropIface = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / c.cReps;

    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < c.cReps; ++r) {
      auto k = b2crop::crop(E, c.cropTok, c.cropTok * 8, d2, E.chains[(size_t)r % (size_t)c.nc], {-1, -1});
      for (int v : k) digest = fnvMix64(digest, (uint64_t)(uint32_t)v);
    }
    const double msCropChain = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / c.cReps;

    std::printf("BENCH %s entry=%.4f crop_iface=%.4f crop_chain=%.4f\n", c.name, msEntry, msCropIface, msCropChain);
  }
  std::printf("BENCH_DIGEST=%016llx\n", (unsigned long long)digest);
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  std::string refDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigest = argv[++i];
    }
  }

  struct RMode {
    int mode;
    const char* name;
  };
  const RMode modes[] = {
      {FE_TONEAREST, "FE_TONEAREST"},
      {FE_UPWARD, "FE_UPWARD"},
      {FE_DOWNWARD, "FE_DOWNWARD"},
      {FE_TOWARDZERO, "FE_TOWARDZERO"},
  };

  const int savedMode = std::fegetround();
  uint64_t overall = 14695981039346656037ull;
  for (const auto& rm : modes) {
    if (std::fesetround(rm.mode) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", rm.name);
      return 1;
    }
    const uint64_t d = runParitySuiteForCurrentRounding(rm.name);
    std::printf("ROUND %s DIGEST=%016llx\n", rm.name, (unsigned long long)d);
    overall = fnvMix64(overall, d);
  }
  std::fesetround(savedMode);

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)overall);
  std::printf("OVERALL_DIGEST=%s\n", hexBuf);

  if (!refDigest.empty() && refDigest != hexBuf) {
    std::fprintf(stderr, "FAIL: digest mismatch vs --ref-digest (got %s, expected %s)\n", hexBuf, refDigest.c_str());
    return 1;
  }

  if (doBench) runBench();
  std::printf("PASS boltz2crop_runtime_simd_perf_parity_test\n");
  return 0;
}
