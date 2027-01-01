// Two-TU host-split 0-ULP parity (all 4 IEEE-754 rounding modes) and dispatch-tier
// benchmark for grad/boltz2sym.h + grad/boltz2sym_host.cpp.
//
// Single-TU header-only build (run_gates.sh default):
//   g++ -std=c++17 -O2 -pthread -I. -Igrad grad/boltz2sym_host_tu_parity_test.cpp -o /tmp/b2sym_tu
// Two-TU host-split build (float or -DGRAD_F64):
//   g++ -std=c++17 -O2 -DLF_GRAD_B2_SYM_HOST=1 -I. -Igrad -c grad/boltz2sym_host.cpp -o /tmp/b2sym_host.o
//   g++ -std=c++17 -O2 -DLF_GRAD_B2_SYM_HOST=1 -I. -Igrad grad/boltz2sym_host_tu_parity_test.cpp /tmp/b2sym_host.o -pthread -o /tmp/b2sym_tu
#ifdef TEST_SIMULATE_CUDACC
#include "of3perm.h"
#define __CUDACC__ 1
#include "boltz2sym.h"
#undef __CUDACC__
#else
#include "boltz2sym.h"
#endif

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#ifdef GRAD_F64
static constexpr const char* kPrecisionLabel = "f64";
#else
static constexpr const char* kPrecisionLabel = "f32";
#endif

const char* activeSimdTier() noexcept {
#ifdef TEST_UNPATCHED_BASE
#if defined(TEST_SIMULATE_CUDACC) || defined(__CUDACC__)
  return "scalar";
#elif defined(B2_HAVE_X86_SIMD_TARGET)
  const int lvl = b2::detail::cpuSimdLevel();
  return lvl >= 2 ? "AVX-512F" : (lvl == 1 ? "AVX2" : "scalar");
#else
  return "scalar";
#endif
#else
  return b2::detail::simdTier();
#endif
}

uint64_t canonBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

struct SymCase {
  of3::PermInput P;
  std::vector<int> keep;
  std::vector<double> xp;
  std::vector<std::string> standard;
};

// Build a homomultimer + symmetric ligand case exercising BOTH Stage-1 chain swaps
// (SIMD scanSoARange / scoreTileFull) and Stage-2 atom swaps (standard residues + ligand perms).
SymCase buildSymCase(uint64_t seed, int nChains, int resPerChain, int nLigAtoms, bool dropLastChain) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uNoise(-0.9, 0.9);
  const int D = 10;
  const int nProt = nChains * resPerChain;
  const int nTok = nProt + nLigAtoms;
  SymCase C;
  C.P.n = nTok;
  C.P.dense = D;
  C.P.ent.assign((size_t)nTok, 0);
  C.P.sym.assign((size_t)nTok, 0);
  C.P.asym.assign((size_t)nTok, 0);
  C.P.keyAsym.assign((size_t)nTok, 0);
  C.P.molTok.assign((size_t)nTok, 0);
  C.P.ri.assign((size_t)nTok, 0);
  C.P.ligand.assign((size_t)nTok, 0);
  C.P.centre.assign((size_t)nTok, 0);
  C.P.name.assign((size_t)nTok * (size_t)D, "");
  C.P.xt.assign((size_t)nTok * (size_t)D * 3u, 0.0);
  C.P.gm.assign((size_t)nTok * (size_t)D, 0.0);

  static const char* aspNames[8] = {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"};
  static const char* pheNames[9] = {"N", "CA", "C", "O", "CB", "CD1", "CD2", "CE1", "CE2"};

  // Place identical-entity chains in a compact bundle so many pairs lie within 15 A.
  for (int c = 0; c < nChains; ++c) {
    const double ang = 2.0 * 3.14159265358979323846 * (double)c / (double)nChains;
    const double ox = 6.5 * std::cos(ang), oy = 6.5 * std::sin(ang), oz = 0.8 * (double)(c % 2);
    for (int r = 0; r < resPerChain; ++r) {
      const int t = c * resPerChain + r;
      C.P.ent[(size_t)t] = 0;
      C.P.asym[(size_t)t] = c + 1;
      C.P.keyAsym[(size_t)t] = c + 1;
      C.P.ri[(size_t)t] = r + 1;
      C.P.centre[(size_t)t] = t * D + 1;
      const bool isAsp = (r % 4 == 0);
      const bool isPhe = (r % 4 == 1);
      const int nAt = isPhe ? 9 : (isAsp ? 8 : 5);
      const double rx = ox + 2.6 * std::cos(0.42 * (double)r + ang);
      const double ry = oy + 2.6 * std::sin(0.42 * (double)r + ang);
      const double rz = oz + 1.15 * (double)r;
      for (int s = 0; s < nAt; ++s) {
        const size_t sl = (size_t)t * (size_t)D + (size_t)s;
        C.P.name[sl] = isPhe ? pheNames[s] : aspNames[s];
        C.P.xt[sl * 3u + 0u] = rx + 0.55 * (double)(s % 3) - 0.5;
        C.P.xt[sl * 3u + 1u] = ry + 0.55 * (double)(s / 3) - 0.5;
        C.P.xt[sl * 3u + 2u] = rz + 0.35 * std::sin((double)s);
        C.P.gm[sl] = (r == 2 && s == 7) ? 0.0 : 1.0;
      }
    }
  }

  // Symmetric ligand ring sharing (keyAsym = nChains + 1, ri = 1).
  if (nLigAtoms > 0) {
    std::vector<std::string> refNames;
    refNames.reserve((size_t)nLigAtoms);
    for (int a = 0; a < nLigAtoms; ++a) {
      const int t = nProt + a;
      C.P.ent[(size_t)t] = 1;
      C.P.asym[(size_t)t] = nChains + 1;
      C.P.keyAsym[(size_t)t] = nChains + 1;
      C.P.ri[(size_t)t] = 1;
      C.P.ligand[(size_t)t] = 1;
      C.P.centre[(size_t)t] = t * D;
      const size_t sl = (size_t)t * (size_t)D;
      const std::string nm = "L" + std::to_string(a + 1);
      C.P.name[sl] = nm;
      refNames.push_back(nm);
      const double phi = 2.0 * 3.14159265358979323846 * (double)a / (double)nLigAtoms;
      C.P.xt[sl * 3u + 0u] = 2.2 * std::cos(phi);
      C.P.xt[sl * 3u + 1u] = 2.2 * std::sin(phi);
      C.P.xt[sl * 3u + 2u] = 3.0 + 0.4 * (double)(a % 2);
      C.P.gm[sl] = 1.0;
    }
    std::vector<std::vector<std::string>> perms;
    perms.push_back(refNames);
    for (int rot = 1; rot < nLigAtoms; ++rot) {
      std::vector<std::string> p((size_t)nLigAtoms);
      for (int a = 0; a < nLigAtoms; ++a) p[(size_t)a] = refNames[(size_t)((a + rot) % nLigAtoms)];
      perms.push_back(std::move(p));
    }
    C.P.perms[{nChains + 1, 1}] = std::move(perms);
  }

  const int keepChains = dropLastChain && nChains > 1 ? (nChains - 1) : nChains;
  for (int c = 0; c < keepChains; ++c) {
    for (int r = 0; r < resPerChain; ++r) {
      const int t = c * resPerChain + r;
      C.keep.push_back(t);
      const int aat = (r % 4 == 0) ? 3 : ((r % 4 == 1) ? 13 : 0);  // ASP, PHE, ALA
      C.standard.push_back(b2::standardName(aat, false, false, false));
    }
  }
  for (int a = 0; a < nLigAtoms; ++a) {
    C.keep.push_back(nProt + a);
    C.standard.push_back(b2::standardName(0, false, true, false));
  }

  const size_t m = C.keep.size();
  C.xp.assign(m * (size_t)D * 3u, 0.0);
  // Build prediction with cyclic chain permutation + ASP/PHE atom flips + ligand rotation.
  for (size_t k = 0; k < m; ++k) {
    const int t = C.keep[k];
    int srcT = t;
    if (t < nProt) {
      const int c = t / resPerChain;
      const int r = t % resPerChain;
      srcT = ((c + 1) % nChains) * resPerChain + r;
    } else if (nLigAtoms > 0) {
      srcT = nProt + ((t - nProt + 2) % nLigAtoms);
    }
    for (int s = 0; s < D; ++s) {
      const size_t dst = (k * (size_t)D + (size_t)s) * 3u;
      int srcS = s;
      if (t < nProt) {
        const int r = t % resPerChain;
        if (r % 4 == 0 && (s == 6 || s == 7)) srcS = (s == 6 ? 7 : 6);          // ASP OD1<->OD2
        else if (r % 4 == 1 && (s == 5 || s == 6)) srcS = (s == 5 ? 6 : 5);     // PHE CD1<->CD2
        else if (r % 4 == 1 && (s == 7 || s == 8)) srcS = (s == 7 ? 8 : 7);     // PHE CE1<->CE2
      }
      const size_t src = ((size_t)srcT * (size_t)D + (size_t)srcS) * 3u;
      for (int q = 0; q < 3; ++q) C.xp[dst + (size_t)q] = C.P.xt[src + (size_t)q] + uNoise(rng) * 0.25;
    }
  }
  return C;
}

void appendReportAndBufs(std::vector<uint64_t>& out, const b2::SymReport& rep,
                         const std::vector<double>& xtOut, const std::vector<double>& gmOut) {
  out.push_back((uint64_t)(uint32_t)rep.combos);
  out.push_back((uint64_t)(uint32_t)rep.chosen);
  out.push_back(canonBits(rep.lddt));
  out.push_back((uint64_t)(uint32_t)rep.atomSwaps);
  out.push_back((uint64_t)xtOut.size());
  out.push_back((uint64_t)gmOut.size());
  for (double v : xtOut) out.push_back(canonBits(v));
  for (double v : gmOut) out.push_back(canonBits(v));
}

}  // namespace

int main(int argc, char** argv) {
  bool benchMode = false;
  std::string dumpPath, comparePath, refDigestHex;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) benchMode = true;
    else if (std::strcmp(argv[i], "--dump-out") == 0 && i + 1 < argc) dumpPath = argv[++i];
    else if (std::strcmp(argv[i], "--compare-out") == 0 && i + 1 < argc) comparePath = argv[++i];
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) refDigestHex = argv[++i];
  }

  if (benchMode) {
    std::fesetround(FE_TONEAREST);
    // 4-chain homomultimer (24 combos, ~2400 crop atoms) + symmetric ligand: heavy Stage-1 & Stage-2 SIMD.
    const SymCase C = buildSymCase(0x25b2cafeULL, 4, 88, 12, false);
    std::vector<double> xtOut, gmOut;
    {
      std::mt19937_64 g0(42);
      (void)b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, g0, xtOut, gmOut);
    }
    constexpr int kReps = 5;
    b2::SymReport lastRep;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kReps; ++rep) {
      std::mt19937_64 g(42);
      lastRep = b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, g, xtOut, gmOut);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)kReps;
    uint64_t h = 14695981039346656037ULL;
    h = fnvMix(h, (uint64_t)(uint32_t)lastRep.chosen);
    h = fnvMix(h, canonBits(lastRep.lddt));
    h = fnvMix(h, (uint64_t)(uint32_t)lastRep.atomSwaps);
    for (size_t i = 0; i < xtOut.size(); i += 7) h = fnvMix(h, canonBits(xtOut[i]));
    for (size_t i = 0; i < gmOut.size(); i += 7) h = fnvMix(h, canonBits(gmOut[i]));
    std::printf("BENCH precision=%s tier=%s ms=%.3f digest=%016llx\n",
                kPrecisionLabel, activeSimdTier(), ms, (unsigned long long)h);
    return 0;
  }

  // Test across all 4 IEEE-754 rounding modes (full crop, partial crop, and high-combo homohexamer).
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
  std::vector<uint64_t> recorded;
  uint64_t sanityDiffs = 0;

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeNames[mi]);
      return 1;
    }
    for (int ci = 0; ci < 3; ++ci) {
      const SymCase C = (ci == 0) ? buildSymCase(0x5101ULL + (uint64_t)mi, 3, 20, 6, false)
                      : (ci == 1) ? buildSymCase(0x5202ULL + (uint64_t)mi, 3, 18, 6, true)
                                  : buildSymCase(0x5303ULL + (uint64_t)mi, 5, 10, 4, false);
      std::mt19937_64 g1(100u + (uint64_t)ci), g2(100u + (uint64_t)ci);
      std::vector<double> xt1, gm1, xt2, gm2;
      const b2::SymReport r1 = b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, g1, xt1, gm1);
      const b2::SymReport r2 = b2::symmetryTruth(C.P, C.keep, C.xp, C.standard, g2, xt2, gm2);
      if (r1.combos <= 0 || r1.chosen < 0 || !(r1.lddt > 0.5) || r1.atomSwaps <= 0) ++sanityDiffs;
      if (r1.combos != r2.combos || r1.chosen != r2.chosen || canonBits(r1.lddt) != canonBits(r2.lddt) ||
          r1.atomSwaps != r2.atomSwaps || xt1.size() != xt2.size() || gm1.size() != gm2.size()) {
        ++sanityDiffs;
      } else {
        for (size_t i = 0; i < xt1.size(); ++i) if (canonBits(xt1[i]) != canonBits(xt2[i])) ++sanityDiffs;
        for (size_t i = 0; i < gm1.size(); ++i) if (canonBits(gm1[i]) != canonBits(gm2[i])) ++sanityDiffs;
      }
      appendReportAndBufs(recorded, r1, xt1, gm1);
    }
    std::printf("MODE %-14s precision=%s tier=%s sanity_diffs=%llu\n",
                modeNames[mi], kPrecisionLabel, activeSimdTier(), (unsigned long long)sanityDiffs);
  }
  std::fesetround(FE_TONEAREST);

  uint64_t digest = 14695981039346656037ULL;
  for (uint64_t w : recorded) digest = fnvMix(digest, w);

  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    if (!out) { std::fprintf(stderr, "FAIL: cannot write %s\n", dumpPath.c_str()); return 1; }
    out.write((const char*)recorded.data(), (std::streamsize)(recorded.size() * sizeof(uint64_t)));
  }

  uint64_t extDiffs = 0;
  if (!comparePath.empty()) {
    std::ifstream in(comparePath, std::ios::binary);
    if (!in) { std::fprintf(stderr, "FAIL: cannot read %s\n", comparePath.c_str()); return 1; }
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    in.seekg(0, std::ios::beg);
    if (sz != (std::streamoff)(recorded.size() * sizeof(uint64_t))) {
      std::fprintf(stderr, "FAIL: size mismatch (%lld vs %zu)\n", (long long)sz, recorded.size() * sizeof(uint64_t));
      return 1;
    }
    std::vector<uint64_t> refWords(recorded.size());
    in.read((char*)refWords.data(), sz);
    for (size_t i = 0; i < recorded.size(); ++i) {
      if (recorded[i] != refWords[i]) ++extDiffs;
    }
  }

  if (!refDigestHex.empty()) {
    char got[32];
    std::snprintf(got, sizeof(got), "%016llx", (unsigned long long)digest);
    if (refDigestHex != got) {
      std::fprintf(stderr, "FAIL: digest mismatch got=%s want=%s\n", got, refDigestHex.c_str());
      return 1;
    }
  }

  const uint64_t totalDiffs = sanityDiffs + extDiffs;
  std::printf("SUMMARY precision=%s tier=%s words=%zu DIFFS=%llu digest=%016llx %s\n",
              kPrecisionLabel, activeSimdTier(), recorded.size(),
              (unsigned long long)totalDiffs, (unsigned long long)digest,
              totalDiffs == 0 ? "PASS" : "FAIL");
  return totalDiffs == 0 ? 0 : 1;
}
