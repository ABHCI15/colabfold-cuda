// Standalone 0-ULP bit-exact parity (all 4 IEEE rounding modes) and throughput benchmark
// for runtime-dispatched x86-64 AVX-512F / AVX2 optimizations in grad/protenixperm.h.
//
// Build & self-test (header-only):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Igrad grad/protenixperm_simd_perf_parity_test.cpp -o /tmp/pxperm_simd_test && /tmp/pxperm_simd_test
// Two-TU host-split build (matching grad/run_gates.sh):
//   g++ -std=c++17 -O2 -DLF_GRAD_PX_PERM_HOST=1 -Igrad -c grad/protenixperm_host.cpp -o /tmp/pxperm_host.o
//   g++ -std=c++17 -O2 -DLF_GRAD_PX_PERM_HOST=1 -Igrad grad/protenixperm_simd_perf_parity_test.cpp /tmp/pxperm_host.o -o /tmp/pxperm_simd_split
// Differential 0-ULP verification against an unpatched build:
//   /tmp/unpatched_bin --dump /tmp/ref.bin && /tmp/patched_bin --verify /tmp/ref.bin
// Optional tier cap (CPU feature checks remain enforced):
//   /tmp/patched_bin --force-simd scalar|avx2-nofma|avx2|avx512|auto --verify /tmp/ref.bin
// Benchmark mode (prints actual active dispatch tier in every row):
//   /tmp/patched_bin [--force-simd <tier>] --bench
#include "protenixperm.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

const char* currentDispatchTier() {
#if defined(PXPERM_HAS_DISPATCH_API)
  return pxperm::activeDispatchTier();
#else
  return "baseline";
#endif
}

bool parseSimdCap(const char* s, int& outCap) {
  if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "-1") == 0) { outCap = -1; return true; }
  if (std::strcmp(s, "scalar") == 0 || std::strcmp(s, "0") == 0) { outCap = 0; return true; }
  if (std::strcmp(s, "avx2") == 0 || std::strcmp(s, "avx2+fma") == 0 || std::strcmp(s, "1") == 0) { outCap = 1; return true; }
  if (std::strcmp(s, "avx512") == 0 || std::strcmp(s, "avx512f") == 0 || std::strcmp(s, "2") == 0) { outCap = 2; return true; }
  if (std::strcmp(s, "avx2-nofma") == 0 || std::strcmp(s, "3") == 0) { outCap = 3; return true; }
  return false;
}

uint64_t dblBits(double x) {
  if (std::isnan(x)) return 0x7ff8000000000000ULL;  // canonicalize quiet NaN payload
  uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

struct BitWriter {
  std::vector<uint8_t> buf;
  void u32(uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
  }
  void i32(int32_t v) { u32((uint32_t)v); }
  void u64(uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 8);
  }
  void dbl(double x) { u64(dblBits(x)); }
  void str(const std::string& s) {
    u32((uint32_t)s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  }
  void report(const pxperm::Report& r, const std::vector<double>& xt, const std::vector<double>& gm) {
    u32((uint32_t)r.symmetric | ((uint32_t)r.failed << 1) | ((uint32_t)r.permuted << 2) | ((uint32_t)r.reverted << 3));
    i32(r.anchorPred);
    u32((uint32_t)r.anchorCandidates.size());
    for (int v : r.anchorCandidates) i32(v);
    u32((uint32_t)r.match.size());
    for (const auto& kv : r.match) { i32(kv.first); i32(kv.second); }
    dbl(r.permutedRmsd);
    dbl(r.unpermutedRmsd);
    i32(r.residuesWithSymmetry);
    i32(r.residuesPermuted);
    str(r.text);
    u32((uint32_t)xt.size());
    for (double v : xt) dbl(v);
    u32((uint32_t)gm.size());
    for (double v : gm) dbl(v);
  }
};

struct ComplexSpec {
  struct Group { int copies, len, atomsPerTok; bool ligand; };
  std::vector<Group> groups;
  int cropSize;
  bool spatial;
  bool addBonds;
  double unresolvedRate = 0.04;
};

void buildComplex(const ComplexSpec& spec, uint64_t seed, of3::PermInput& P,
                  std::vector<int>& keep, std::vector<double>& xp) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const int D = 14;
  int totalToks = 0;
  for (const auto& g : spec.groups) totalToks += g.copies * g.len;
  P = of3::PermInput{};
  P.n = totalToks;
  P.dense = D;
  P.ent.resize(totalToks);
  P.sym.resize(totalToks);
  P.asym.resize(totalToks);
  P.keyAsym.resize(totalToks);
  P.molTok.resize(totalToks);
  P.ri.resize(totalToks);
  P.ligand.resize(totalToks);
  P.centre.resize(totalToks, -1);
  P.name.assign((size_t)totalToks * D, "");
  P.xt.assign((size_t)totalToks * D * 3, 0.0);
  P.gm.assign((size_t)totalToks * D, 0.0);

  int tok = 0;
  int asymId = (seed & 1) ? -50 : 1;
  std::vector<std::vector<int>> groupCopyStarts(spec.groups.size());

  for (size_t gi = 0; gi < spec.groups.size(); ++gi) {
    const auto& g = spec.groups[gi];
    std::vector<std::array<double, 3>> baseWalk(g.len);
    double cx = 0, cy = 0, cz = 0;
    for (int r = 0; r < g.len; ++r) {
      cx += 3.8 * N(rng); cy += 3.8 * N(rng); cz += 3.8 * N(rng);
      baseWalk[r] = {cx, cy, cz};
    }
    for (int c = 0; c < g.copies; ++c) {
      groupCopyStarts[gi].push_back(tok);
      const int curAsym = asymId;
      const int curKeyAsym = curAsym + 1000;
      asymId += 1 + (int)(rng() % 3);
      const double ang = 0.61 * (c + 1) + 0.37 * gi;
      const double ca = std::cos(ang), sa = std::sin(ang);
      const double ox = 35.0 * (c % 8) + 17.0 * gi, oy = 35.0 * (c / 8), oz = 19.0 * (c % 5);

      for (int r = 0; r < g.len; ++r) {
        const int t = tok++;
        P.ent[t] = (int)gi * 3 - 2;
        P.sym[t] = c;
        P.asym[t] = curAsym;
        P.keyAsym[t] = curKeyAsym;
        P.molTok[t] = r;
        P.ri[t] = r + 1;
        P.ligand[t] = g.ligand ? 1 : 0;
        P.centre[t] = t * D;

        const double bx = baseWalk[r][0], by = baseWalk[r][1], bz = baseWalk[r][2];
        const double tx = ca * bx - sa * by + ox;
        const double ty = sa * bx + ca * by + oy;
        const double tz = bz + oz;

        static const char* ANAMES[14] = {
            "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "OD1", "OD2"
        };
        const int na = std::min(D, std::max(4, g.atomsPerTok));
        for (int s = 0; s < na; ++s) {
          const size_t slot = (size_t)t * D + s;
          P.name[slot] = ANAMES[s];
          P.xt[slot * 3 + 0] = tx + 1.2 * (s - 2) + 0.15 * std::sin(r + s);
          P.xt[slot * 3 + 1] = ty + 0.9 * ((s * 3) % 5) - 1.1;
          P.xt[slot * 3 + 2] = tz + 0.8 * ((s * 7) % 4) - 0.7;
          P.gm[slot] = (U(rng) > spec.unresolvedRate || s == 0) ? 1.0 : 0.0;
        }
        if (na >= 10 && (r % 3 == 0)) {
          P.perms[{curKeyAsym, r + 1}] = {
              {"CD1", "CD2", "CE1", "CE2"},
              {"CD2", "CD1", "CE2", "CE1"},
          };
        } else if (na >= 14 && (r % 4 == 1)) {
          P.perms[{curKeyAsym, r + 1}] = {
              {"OD1", "OD2"},
              {"OD2", "OD1"},
          };
        }
      }
    }
  }

  if (spec.addBonds && spec.groups.size() >= 2 && spec.groups[0].copies == spec.groups[1].copies) {
    for (int c = 0; c < spec.groups[0].copies; ++c) {
      P.bonds.push_back({groupCopyStarts[0][c] * D + 0, groupCopyStarts[1][c] * D + 0});
    }
  }

  const int m = std::min(totalToks, spec.cropSize);
  if (m == totalToks) {
    keep.resize(totalToks);
    for (int i = 0; i < totalToks; ++i) keep[i] = i;
  } else if (spec.spatial) {
    const int anchor = (int)(rng() % totalToks);
    const double ax = P.xt[(size_t)anchor * D * 3 + 0];
    const double ay = P.xt[(size_t)anchor * D * 3 + 1];
    const double az = P.xt[(size_t)anchor * D * 3 + 2];
    std::vector<std::pair<double, int>> dists(totalToks);
    for (int t = 0; t < totalToks; ++t) {
      const double dx = P.xt[(size_t)t * D * 3 + 0] - ax;
      const double dy = P.xt[(size_t)t * D * 3 + 1] - ay;
      const double dz = P.xt[(size_t)t * D * 3 + 2] - az;
      dists[t] = {dx * dx + dy * dy + dz * dz, t};
    }
    std::nth_element(dists.begin(), dists.begin() + m, dists.end());
    keep.resize(m);
    for (int i = 0; i < m; ++i) keep[i] = dists[i].second;
    std::sort(keep.begin(), keep.end());
  } else {
    std::vector<int> all(totalToks);
    for (int i = 0; i < totalToks; ++i) all[i] = i;
    std::shuffle(all.begin(), all.end(), rng);
    keep.assign(all.begin(), all.begin() + m);
    std::sort(keep.begin(), keep.end());
  }

  std::map<int, int> copyPermTokDelta;
  for (size_t gi = 0; gi < spec.groups.size(); ++gi) {
    const int C = spec.groups[gi].copies;
    std::vector<int> perm(C);
    for (int c = 0; c < C; ++c) perm[c] = c;
    if (!spec.addBonds || gi == 0) {
      std::shuffle(perm.begin(), perm.end(), rng);
    } else if (gi == 1 && spec.groups[0].copies == C) {
      for (int c = 0; c < C; ++c) {
        const int src0 = groupCopyStarts[0][c];
        const int dst0 = src0 + copyPermTokDelta[P.asym[src0]];
        int dstCopy = 0;
        for (int q = 0; q < C; ++q) if (groupCopyStarts[0][q] == dst0) dstCopy = q;
        perm[c] = dstCopy;
      }
    }
    for (int c = 0; c < C; ++c) {
      const int srcStart = groupCopyStarts[gi][c];
      const int dstStart = groupCopyStarts[gi][perm[c]];
      copyPermTokDelta[P.asym[srcStart]] = dstStart - srcStart;
    }
  }

  const double noise = (seed % 7 == 0) ? 12.0 : 0.35;
  const double th = 0.93, ct = std::cos(th), st = std::sin(th);
  xp.assign((size_t)m * D * 3, 0.0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const int ts = t + copyPermTokDelta[P.asym[t]];
    const bool flipSym = ((k + seed) & 1) != 0;
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (P.name[slot].empty()) continue;
      int ss = s;
      if (flipSym) {
        if (s == 6 && !P.name[(size_t)ts * D + 7].empty()) ss = 7;
        else if (s == 7) ss = 6;
        else if (s == 8 && !P.name[(size_t)ts * D + 9].empty()) ss = 9;
        else if (s == 9) ss = 8;
      }
      const size_t srcSlot = (size_t)ts * D + ss;
      const double vx = P.xt[srcSlot * 3 + 0] + noise * N(rng);
      const double vy = P.xt[srcSlot * 3 + 1] + noise * N(rng);
      const double vz = P.xt[srcSlot * 3 + 2] + noise * N(rng);
      xp[((size_t)k * D + s) * 3 + 0] = ct * vx - st * vy + 11.0;
      xp[((size_t)k * D + s) * 3 + 1] = st * vx + ct * vy - 7.0;
      xp[((size_t)k * D + s) * 3 + 2] = vz + 4.5;
    }
  }
}

struct ParityCase {
  std::string name;
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  uint64_t seed;
  bool spatial;
};

std::vector<ParityCase> buildParitySuite() {
  std::vector<ParityCase> cases;
  auto addSpec = [&](const char* name, const ComplexSpec& spec, uint64_t seed) {
    ParityCase pc;
    pc.name = name;
    pc.seed = seed;
    pc.spatial = spec.spatial;
    buildComplex(spec, seed, pc.P, pc.keep, pc.xp);
    cases.push_back(std::move(pc));
  };

  addSpec("tiny_homodimer_40", {{{2, 16, 10, false}, {2, 4, 6, true}}, 40, false, false, 0.03}, 99);
  addSpec("homotetramer_384", {{{4, 120, 10, false}}, 256, false, false, 0.04}, 101);
  addSpec("hetero_12mer_384", {{{6, 90, 10, false}, {6, 60, 12, false}}, 300, false, false, 0.05}, 102);
  addSpec("proteasome_spatial", {{{8, 80, 10, false}, {8, 70, 10, false}}, 320, true, false, 0.04}, 103);
  addSpec("capsid_32copy", {{{32, 32, 10, false}}, 256, false, false, 0.03}, 104);
  addSpec("bonded_16copy_lig", {{{16, 20, 10, false}, {16, 2, 6, true}}, 224, false, true, 0.04}, 105);
  addSpec("all_resolved_homodimer", {{{2, 160, 14, false}}, 320, false, false, 0.0}, 106);
  addSpec("half_unresolved_8mer", {{{8, 30, 12, false}}, 192, false, false, 0.50}, 107);
  addSpec("reverted_high_noise", {{{4, 40, 10, false}}, 160, false, false, 0.04}, 700);
  addSpec("asymmetric_only", {{{1, 90, 12, false}, {1, 50, 10, false}}, 140, false, false, 0.04}, 109);

  // Exact ties & 1e-11 near-ties (exercises float32 -> float64 -> exact fallback chain)
  {
    ParityCase pc;
    pc.name = "exact_and_near_tie_16copy";
    pc.seed = 31415;
    pc.spatial = false;
    buildComplex({{{16, 16, 10, false}}, 256, false, false, 0.0}, 31415, pc.P, pc.keep, pc.xp);
    const int D = pc.P.dense;
    for (int r = 0; r < 16; ++r) {
      for (int s = 0; s < D; ++s) {
        for (int q = 0; q < 3; ++q) {
          pc.P.xt[((3 * 16 + r) * D + s) * 3 + q] = pc.P.xt[((2 * 16 + r) * D + s) * 3 + q];
          pc.P.xt[((5 * 16 + r) * D + s) * 3 + q] = pc.P.xt[((4 * 16 + r) * D + s) * 3 + q] + (q == 0 ? 1e-11 : 0.0);
          pc.P.xt[((7 * 16 + r) * D + s) * 3 + q] = pc.P.xt[((6 * 16 + r) * D + s) * 3 + q] + (q == 1 ? 1e-5 : 0.0);
        }
      }
    }
    cases.push_back(std::move(pc));
  }

  // Negative asym IDs + masked NaN + large coords (>1e6, bypasses float32 prefilter)
  {
    ParityCase pc;
    pc.name = "neg_asym_masked_nan_large_coords";
    pc.seed = 2025;
    pc.spatial = false;
    buildComplex({{{12, 16, 12, false}}, 192, false, false, 0.08}, 2025, pc.P, pc.keep, pc.xp);
    for (int& a : pc.P.asym) a = -100 - a;
    for (double& v : pc.P.xt) v *= 1e7;
    for (double& v : pc.xp) v *= 1e7;
    pc.P.gm[0 * pc.P.dense + 5] = 0.0;
    pc.P.xt[(0 * pc.P.dense + 5) * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
    cases.push_back(std::move(pc));
  }

  // Mixed-entity asym (single asym spanning two raw entities)
  {
    ParityCase pc;
    pc.name = "mixed_entity_asym";
    pc.seed = 2222;
    pc.spatial = false;
    buildComplex({{{2, 8, 8, false}, {2, 8, 8, false}}, 32, false, false, 0.0}, 2222, pc.P, pc.keep, pc.xp);
    pc.P.asym[16] = pc.P.asym[0];
    cases.push_back(std::move(pc));
  }

  // Large 40-atom symmetric ligand with >7-char atom names
  {
    ParityCase pc;
    pc.name = "large_40atom_ligand";
    pc.seed = 9876;
    pc.spatial = false;
    const int D = 4;
    auto& P = pc.P;
    P.n = 48; P.dense = D;
    P.ent.resize(P.n); P.sym.assign(P.n, 0); P.asym.resize(P.n); P.keyAsym.resize(P.n);
    P.molTok.resize(P.n); P.ri.resize(P.n); P.ligand.resize(P.n); P.centre.resize(P.n);
    P.name.assign((size_t)P.n * D, "");
    P.xt.assign((size_t)P.n * D * 3, 0.0);
    P.gm.assign((size_t)P.n * D, 0.0);
    pc.xp.assign((size_t)P.n * D * 3, 0.0);
    std::mt19937_64 rng(9876);
    std::normal_distribution<double> N(0, 1);
    for (int t = 0; t < 8; ++t) {
      P.ent[t] = 0; P.asym[t] = 1; P.keyAsym[t] = 1; P.molTok[t] = t; P.ri[t] = t + 1;
      P.ligand[t] = 0; P.centre[t] = t * D; P.name[t * D] = "CA"; P.gm[t * D] = 1.0;
      for (int q = 0; q < 3; ++q) {
        P.xt[t * D * 3 + q] = (t + 1) * (q + 2) + N(rng);
        pc.xp[t * D * 3 + q] = P.xt[t * D * 3 + q];
      }
    }
    std::vector<std::string> baseNames(40);
    for (int i = 0; i < 40; ++i) {
      const int t = 8 + i;
      P.ent[t] = 1; P.asym[t] = 2; P.keyAsym[t] = 2; P.molTok[t] = i; P.ri[t] = 1;
      P.ligand[t] = 1; P.centre[t] = t * D;
      baseNames[i] = "ATOM_LONG_" + std::to_string(i);
      P.name[t * D] = baseNames[i];
      P.gm[t * D] = 1.0;
      P.xt[t * D * 3 + 0] = 20.0 + 3.0 * std::cos(i * 0.3);
      P.xt[t * D * 3 + 1] = 3.0 * std::sin(i * 0.3);
      P.xt[t * D * 3 + 2] = 0.5 * (i % 5);
    }
    std::vector<std::vector<std::string>> rows;
    rows.push_back(baseNames);
    for (int rot = 1; rot <= 7; ++rot) {
      std::vector<std::string> r = baseNames;
      std::rotate(r.begin(), r.begin() + rot, r.end());
      rows.push_back(std::move(r));
    }
    P.perms[{2, 1}] = std::move(rows);
    for (int i = 0; i < 40; ++i) {
      const int t = 8 + i, ts = 8 + ((i + 5) % 40);
      for (int q = 0; q < 3; ++q) pc.xp[t * D * 3 + q] = P.xt[ts * D * 3 + q] + 0.05 * N(rng);
    }
    pc.keep.resize(P.n);
    for (int i = 0; i < P.n; ++i) pc.keep[i] = i;
    cases.push_back(std::move(pc));
  }

  // Sparse huge molToks (exercises non-dense labelTokTab fallback)
  {
    ParityCase pc;
    pc.name = "sparse_huge_molToks";
    pc.seed = 4040;
    pc.spatial = false;
    buildComplex({{{4, 10, 8, false}}, 40, false, false, 0.0}, 4040, pc.P, pc.keep, pc.xp);
    for (int t = 0; t < pc.P.n; ++t) pc.P.molTok[t] *= 100000;
    cases.push_back(std::move(pc));
  }

  // Randomized multi-chain / multi-ligand complexes
  for (int i = 0; i < 24; ++i) {
    std::mt19937_64 r(70000 + i);
    const int nGroups = 1 + (int)(r() % 3);
    ComplexSpec spec;
    for (int g = 0; g < nGroups; ++g) {
      const bool lig = (g == nGroups - 1) && (r() % 2 == 0);
      const int copies = 2 + (int)(r() % (lig ? 12 : 10));
      const int len = lig ? (1 + (int)(r() % 4)) : (6 + (int)(r() % 24));
      const int atoms = lig ? 6 : (8 + (int)(r() % 7));
      spec.groups.push_back({copies, len, atoms, lig});
    }
    if (spec.groups.size() >= 2 && (i % 3 == 0)) {
      spec.groups[1].copies = spec.groups[0].copies;
      spec.addBonds = true;
    } else {
      spec.addBonds = false;
    }
    spec.cropSize = 48 + (int)(r() % 180);
    spec.spatial = (i & 1) != 0;
    spec.unresolvedRate = (i % 5 == 0) ? 0.0 : ((i % 5 == 1) ? 0.35 : 0.05);
    char nm[64];
    std::snprintf(nm, sizeof(nm), "rand_%02d_%s", i, spec.spatial ? "sp" : "cg");
    addSpec(nm, spec, 80000 + i);
  }
  return cases;
}

void runAllRoundingModes(BitWriter& out) {
  const auto cases = buildParitySuite();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const int origRound = std::fegetround();

  for (int mi = 0; mi < 4; ++mi) {
    std::fesetround(modes[mi]);
    out.i32(mi);

    // Direct kabsch + alignedRmsd tests (various sizes including SIMD + tail + extreme scales)
    for (size_t nPts : {size_t(4), size_t(7), size_t(8), size_t(13), size_t(64), size_t(259)}) {
      std::mt19937_64 rng(55500 + nPts + (size_t)mi * 17);
      std::normal_distribution<double> N(0.0, 10.0);
      std::vector<pxperm::V3> a(nPts), b(nPts);
      std::vector<double> w(nPts);
      for (size_t i = 0; i < nPts; ++i) {
        a[i] = {N(rng), N(rng), N(rng)};
        b[i] = {-a[i][1] + 3.5 + 0.2 * N(rng), a[i][0] - 2.1 + 0.2 * N(rng), a[i][2] + 7.7 + 0.2 * N(rng)};
        w[i] = (i % 11 == 3) ? 0.0 : (0.5 + (double)(i % 5) * 0.25);
      }
      const pxperm::Rigid r = pxperm::kabsch(a, b, w);
      for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) out.dbl(r.R[p][q]);
      for (int p = 0; p < 3; ++p) out.dbl(r.t[p]);
      const double rms = pxperm::alignedRmsd(a, b, w, 1e-8);
      out.dbl(rms);
    }

    // Full permuteTruth suite
    for (const auto& pc : cases) {
      std::mt19937_64 gen(pc.seed + (uint64_t)mi * 997);
      std::vector<double> xt, gm;
      std::string txt;
      const pxperm::Report r = pxperm::permuteTruth(pc.P, pc.keep, pc.xp, xt, gm, gen, pc.spatial, &txt);
      out.report(r, xt, gm);
      out.str(txt);
    }
  }
  std::fesetround(origRound);
}

void runBench() {
  struct BenchCase { const char* name; ComplexSpec spec; int reps; };
  const std::vector<BenchCase> benches = {
      {"tiny_homodimer_40_crop40", {{{2, 16, 10, false}, {2, 4, 6, true}}, 40, false, false, 0.03}, 400},
      {"homotetramer_1200_crop384", {{{4, 300, 10, false}}, 384, false, false, 0.04}, 60},
      {"hetero_12mer_3000_crop384", {{{6, 320, 10, false}, {6, 180, 10, false}}, 384, false, false, 0.04}, 50},
      {"proteasome_24mer_5400_crop640", {{{12, 240, 10, false}, {12, 210, 10, false}}, 640, true, false, 0.04}, 50},
      {"capsid_64copy_5120_crop512", {{{64, 80, 10, false}}, 512, false, false, 0.04}, 25},
      {"large_crop_768_12mer", {{{6, 400, 12, false}, {6, 200, 12, false}}, 768, false, false, 0.04}, 35},
      {"bonded_64_ligands_crop512", {{{32, 80, 10, false}, {32, 4, 8, true}}, 512, false, true, 0.04}, 30},
      {"homodimer_full_1024", {{{2, 512, 12, false}}, 1024, false, false, 0.04}, 40},
      {"capsid_120copy_9600_crop768", {{{120, 80, 10, false}}, 768, false, false, 0.04}, 12},
  };
  const char* tier = currentDispatchTier();
  double sink = 0.0;
  for (const auto& bc : benches) {
    of3::PermInput P;
    std::vector<int> keep;
    std::vector<double> xp;
    buildComplex(bc.spec, 424242, P, keep, xp);
    std::vector<double> xt, gm;
    // Warmup
    for (int r = 0; r < 5; ++r) {
      std::mt19937_64 g(12345 + r);
      const auto rep = pxperm::permuteTruth(P, keep, xp, xt, gm, g, bc.spec.spatial);
      sink += rep.residuesPermuted + (xt.empty() ? 0.0 : xt[0]);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < bc.reps; ++r) {
      std::mt19937_64 g(12345 + r);
      const auto rep = pxperm::permuteTruth(P, keep, xp, xt, gm, g, bc.spec.spatial);
      sink += rep.residuesPermuted + (xt.empty() ? 0.0 : xt[0]);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / bc.reps;
    std::printf("BENCH %s %.6f dispatch=%s\n", bc.name, ms, tier);
  }
  if (sink == 1e300) std::printf("sink=%g\n", sink);
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "self";
  std::string path;
  bool hasForceCap = false;
  int forceCap = -1;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      mode = "dump";
      path = argv[++i];
    } else if (std::strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
      mode = "verify";
      path = argv[++i];
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      mode = "bench";
    } else if (std::strcmp(argv[i], "--force-simd") == 0 && i + 1 < argc) {
      if (!parseSimdCap(argv[++i], forceCap)) {
        std::fprintf(stderr, "invalid --force-simd value: %s\n", argv[i]);
        return 2;
      }
      hasForceCap = true;
    } else if (std::strncmp(argv[i], "--force-simd=", 13) == 0) {
      if (!parseSimdCap(argv[i] + 13, forceCap)) {
        std::fprintf(stderr, "invalid --force-simd value: %s\n", argv[i] + 13);
        return 2;
      }
      hasForceCap = true;
    } else if (std::strncmp(argv[i], "--tier=", 7) == 0) {
      if (!parseSimdCap(argv[i] + 7, forceCap)) {
        std::fprintf(stderr, "invalid --tier value: %s\n", argv[i] + 7);
        return 2;
      }
      hasForceCap = true;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 2;
    }
  }

  if (hasForceCap) {
#if defined(PXPERM_HAS_DISPATCH_API)
    pxperm::setSimdTierCap(forceCap);
#else
    (void)forceCap;
#endif
  }

  if (mode == "dump") {
    BitWriter w;
    runAllRoundingModes(w);
    std::ofstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s for write\n", path.c_str()); return 2; }
    f.write(reinterpret_cast<const char*>(w.buf.data()), (std::streamsize)w.buf.size());
    std::printf("DUMPED %zu bytes (dispatch=%s)\n", w.buf.size(), currentDispatchTier());
    return 0;
  }
  if (mode == "verify") {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s for read\n", path.c_str()); return 2; }
    std::vector<uint8_t> ref((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    BitWriter w;
    runAllRoundingModes(w);
    size_t diffs = 0;
    if (ref.size() != w.buf.size()) {
      std::fprintf(stderr, "SIZE MISMATCH: ref=%zu cur=%zu\n", ref.size(), w.buf.size());
      diffs = (ref.size() > w.buf.size()) ? (ref.size() - w.buf.size()) : (w.buf.size() - ref.size());
    }
    const size_t n = std::min(ref.size(), w.buf.size());
    size_t firstDiff = n;
    for (size_t i = 0; i < n; ++i) {
      if (ref[i] != w.buf[i]) {
        if (firstDiff == n) firstDiff = i;
        ++diffs;
      }
    }
    std::printf("DIFFS=%zu (compared %zu bytes across 4 IEEE rounding modes, dispatch=%s)\n",
                diffs, w.buf.size(), currentDispatchTier());
    if (diffs != 0) {
      std::fprintf(stderr, "FIRST DIFF at byte %zu\n", firstDiff);
      return 1;
    }
    return 0;
  }
  if (mode == "bench") {
    runBench();
    return 0;
  }

  // Standalone self-test: verify determinism and cross-tier 0-ULP agreement across all supported tiers.
#if defined(PXPERM_HAS_DISPATCH_API)
  if (!hasForceCap) {
    pxperm::setSimdTierCap(0);
    BitWriter refScalar;
    runAllRoundingModes(refScalar);
    std::string verifiedTiers = currentDispatchTier();
    for (int cap : {3, 1, 2}) {
      pxperm::setSimdTierCap(cap);
      const char* t = currentDispatchTier();
      if (std::strcmp(t, "scalar") == 0) continue;
      if (verifiedTiers.find(t) != std::string::npos) continue;
      BitWriter w;
      runAllRoundingModes(w);
      if (w.buf != refScalar.buf) {
        std::fprintf(stderr, "FAIL cross-tier mismatch: dispatch=%s vs scalar\n", t);
        return 1;
      }
      verifiedTiers += ",";
      verifiedTiers += t;
    }
    pxperm::setSimdTierCap(-1);
    std::printf("PASS protenixperm_simd_perf_parity_test (%zu bytes x 4 IEEE rounding modes, tiers=[%s], active=%s)\n",
                refScalar.buf.size(), verifiedTiers.c_str(), currentDispatchTier());
    return 0;
  }
#endif
  BitWriter w1, w2;
  runAllRoundingModes(w1);
  runAllRoundingModes(w2);
  if (w1.buf != w2.buf) {
    std::fprintf(stderr, "FAIL non-deterministic output across identical runs (dispatch=%s)\n", currentDispatchTier());
    return 1;
  }
  std::printf("PASS protenixperm_simd_perf_parity_test (%zu deterministic bytes across 4 IEEE rounding modes, dispatch=%s)\n",
              w1.buf.size(), currentDispatchTier());
  return 0;
}
