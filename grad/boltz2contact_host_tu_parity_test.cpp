// Two-TU host-split 0-ULP parity (all 4 IEEE-754 rounding modes) and dispatch-tier
// benchmark for grad/boltz2contact.h + grad/boltz2contact_host.cpp.
//
// Single-TU header-only build (run_gates.sh default):
//   g++ -std=c++17 -O2 -pthread -I. -Igrad grad/boltz2contact_host_tu_parity_test.cpp -o /tmp/b2contact_tu
// Two-TU host-split build (float or -DGRAD_F64):
//   g++ -std=c++17 -O2 -DLF_GRAD_B2_CONTACT_HOST=1 -I. -Igrad -c grad/boltz2contact_host.cpp -o /tmp/b2contact_host.o
//   g++ -std=c++17 -O2 -DLF_GRAD_B2_CONTACT_HOST=1 -I. -Igrad grad/boltz2contact_host_tu_parity_test.cpp /tmp/b2contact_host.o -pthread -o /tmp/b2contact_tu
#ifdef TEST_SIMULATE_CUDACC
#define __CUDACC__ 1
#include "boltz2contact.h"
#undef __CUDACC__
#else
#include "boltz2contact.h"
#endif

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
#elif defined(B2C_X86_RUNTIME_SIMD) && B2C_X86_RUNTIME_SIMD
  const int lvl = b2contact::detail::b2cSimdLevel();
  return lvl >= 2 ? "AVX-512F" : (lvl == 1 ? "AVX2" : "scalar");
#elif defined(__AVX512F__) && !defined(__CUDACC__)
  return "AVX-512F";
#elif defined(__AVX2__) && !defined(__CUDACC__)
  return "AVX2";
#else
  return "scalar";
#endif
#else
  return b2contact::detail::simdTier();
#endif
}

uint32_t canonBitsF32(float v) noexcept {
  if (std::isnan(v)) return 0x7fc00000u;
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

// Build tokens via b2contact::tokens(...) so BOTH b2contact::tokens and b2contact::sample are tested across TUs.
std::vector<b2contact::Token> buildTokensViaApi(int nChains, int tokPerChain, int dense, uint64_t seed, bool withNan) {
  const int n = nChains * tokPerChain;
  std::vector<int> asym((size_t)n), res((size_t)n), mol((size_t)n), center((size_t)n);
  std::vector<char> exists((size_t)n * (size_t)dense, 0);
  std::vector<double> xt((size_t)n * (size_t)dense * 3u, 0.0);
  std::vector<double> gm((size_t)n * (size_t)dense, 0.0);

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uOff(-2.0, 2.0);
  for (int c = 0; c < nChains; ++c) {
    const bool isLig = (nChains > 1 && c == nChains - 1);
    const double ang0 = 2.0 * 3.14159265358979323846 * (double)c / (double)nChains;
    const double rChain = isLig ? 3.5 : 8.5;
    for (int r = 0; r < tokPerChain; ++r) {
      const int t = c * tokPerChain + r;
      asym[(size_t)t] = c + 1;
      res[(size_t)t] = r + 1;
      mol[(size_t)t] = isLig ? b2contact::NONPOLYMER : b2contact::PROTEIN;
      const int nAt = isLig ? std::min(dense, 12) : std::min(dense, 10);
      const size_t base = (size_t)t * (size_t)dense;
      center[(size_t)t] = (int)base;
      const double cx = rChain * std::cos(ang0 + 0.14 * (double)r);
      const double cy = rChain * std::sin(ang0 + 0.14 * (double)r);
      const double cz = 1.6 * (double)r - 0.8 * (double)tokPerChain;
      for (int s = 0; s < nAt; ++s) {
        exists[base + (size_t)s] = 1;
        gm[base + (size_t)s] = (r == 5 && s == nAt - 1) ? 0.0 : 1.0;
        xt[(base + (size_t)s) * 3u + 0u] = cx + uOff(rng);
        xt[(base + (size_t)s) * 3u + 1u] = cy + uOff(rng);
        xt[(base + (size_t)s) * 3u + 2u] = cz + uOff(rng);
      }
      if (withNan && c == 0 && r == 1) {
        xt[base * 3u] = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
  return b2contact::tokens(n, dense, asym.data(), res.data(), mol.data(), center, exists, xt, gm);
}

// Independent pure-scalar reference implementation of b2contact::sample.
b2contact::Conditioning refSample(const std::vector<b2contact::Token>& T, const b2contact::Options& o,
                                  const b2contact::Rng& r) {
  const int n = (int)T.size();
  b2contact::Conditioning C;
  C.n = n;
  C.cls.assign((size_t)n * (size_t)n, (int)b2contact::UNSELECTED);
  C.thr.assign((size_t)n * (size_t)n, 0.0f);
  bool any = false;
  auto sampleD = [&] {
    const double u = r.random();
    const double ratio = o.cutoffMax / o.cutoffMin;
    if (std::isfinite(ratio)) return o.cutoffMin * std::pow(ratio, u);
    return std::exp(std::log(o.cutoffMin) + u * (std::log(o.cutoffMax) - std::log(o.cutoffMin)));
  };
  if (o.pocketProp > 0) {
    std::vector<int> binders = b2contact::uniqueAsym(T, b2contact::NONPOLYMER);
    if (binders.empty() && !o.onlyLigandBinderPocket) binders = b2contact::uniqueAsym(T);
    while (r.random() < o.pocketProp) {
      if (binders.empty()) break;
      const int pocketAsym = binders[(size_t)r.pick((int)binders.size())];
      binders.erase(std::find(binders.begin(), binders.end(), pocketAsym));
      const double cutoff = sampleD();
      const auto bx = b2contact::chainAtoms(T, pocketAsym);
      std::vector<int> pocketIdx;
      for (int i = 0; i < n; ++i) {
        const auto& t = T[(size_t)i];
        if (t.mol == b2contact::NONPOLYMER || t.asym == pocketAsym || !t.resolved) continue;
        if (t.atoms.empty() || bx.empty()) throw std::runtime_error("empty");
        float m = INFINITY;
        bool hasNan = false;
        for (const auto& a : t.atoms) {
          for (const auto& b : bx) {
            const float d = b2contact::dist32(a, b);
            if (std::isnan(d)) { hasNan = true; break; }
            if (d < m) m = d;
          }
          if (hasNan) break;
        }
        if (!hasNan && (double)m < cutoff) pocketIdx.push_back(i);
      }
      if (pocketIdx.empty()) continue;
      if (o.geometricP > 0) {
        const long g = r.geometric(o.geometricP);
        const int count = (int)pocketIdx.size();
        const int k = (g >= (long)count - 1) ? count : (int)(g + 1);
        const auto picked = r.sample(count, k);
        std::vector<int> sub;
        for (int s : picked) sub.push_back(pocketIdx[(size_t)s]);
        std::sort(sub.begin(), sub.end());
        pocketIdx = std::move(sub);
      }
      const float fcut = (float)cutoff;
      for (int i = 0; i < n; ++i) {
        if (T[(size_t)i].asym != pocketAsym) continue;
        for (int j : pocketIdx) {
          C.cls[(size_t)i * (size_t)n + (size_t)j] = b2contact::BINDER_POCKET;
          C.thr[(size_t)i * (size_t)n + (size_t)j] = fcut;
          C.cls[(size_t)j * (size_t)n + (size_t)i] = b2contact::POCKET_BINDER;
          C.thr[(size_t)j * (size_t)n + (size_t)i] = fcut;
          any = true;
        }
      }
    }
  }
  if (o.contactProp > 0) {
    const auto chains = o.onlyPPContact ? b2contact::uniqueAsym(T, b2contact::PROTEIN) : b2contact::uniqueAsym(T);
    while (r.random() < o.contactProp) {
      const double cutoff = sampleD();
      if (chains.size() > 1) {
        const int chain = chains[(size_t)r.pick((int)chains.size())];
        const auto cx = b2contact::chainAtoms(T, chain);
        std::vector<int> others;
        for (int other : chains) {
          if (other == chain) continue;
          for (int i = 0; i < n; ++i) {
            if (T[(size_t)i].asym != other || T[(size_t)i].atoms.empty()) continue;
            if (b2contact::within64(cx, T[(size_t)i].atoms, cutoff)) { others.push_back(other); break; }
          }
        }
        if (others.empty()) continue;
        const int other = others[(size_t)r.pick((int)others.size())];
        std::vector<std::pair<int, int>> pairs;
        for (int a = 0; a < n; ++a) {
          if (T[(size_t)a].asym != chain || T[(size_t)a].atoms.empty()) continue;
          for (int b = 0; b < n; ++b) {
            if (T[(size_t)b].asym != other || T[(size_t)b].atoms.empty()) continue;
            if (b2contact::within64(T[(size_t)a].atoms, T[(size_t)b].atoms, cutoff)) pairs.push_back({a, b});
          }
        }
        const auto p = pairs[(size_t)r.pick((int)pairs.size())];
        C.cls[(size_t)p.first * (size_t)n + (size_t)p.second] = b2contact::CONTACT;
        C.cls[(size_t)p.second * (size_t)n + (size_t)p.first] = b2contact::CONTACT;
        any = true;
      } else if (!o.onlyPPContact) {
        std::vector<std::pair<int, int>> pairs;
        for (int a = 0; a < n; ++a) {
          if (T[(size_t)a].atoms.empty()) continue;
          for (int b = 0; b < n; ++b) {
            if (T[(size_t)b].atoms.empty()) continue;
            if (std::llabs((long long)T[(size_t)a].res - (long long)T[(size_t)b].res) <= 8) continue;
            if (b2contact::within64(T[(size_t)a].atoms, T[(size_t)b].atoms, cutoff)) pairs.push_back({a, b});
          }
        }
        if (!pairs.empty()) {
          const auto p = pairs[(size_t)r.pick((int)pairs.size())];
          C.cls[(size_t)p.first * (size_t)n + (size_t)p.second] = b2contact::CONTACT;
          C.cls[(size_t)p.second * (size_t)n + (size_t)p.first] = b2contact::CONTACT;
          any = true;
        }
      }
    }
  }
  if (!any) {
    C.cls.assign((size_t)n * (size_t)n, (int)b2contact::UNSPECIFIED);
    C.thr.assign((size_t)n * (size_t)n, 0.0f);
  }
  return C;
}

void appendCond(std::vector<uint64_t>& out, const b2contact::Conditioning& C) {
  out.push_back((uint64_t)(uint32_t)C.n);
  out.push_back((uint64_t)(C.conditioned() ? 1u : 0u));
  for (int c : C.cls) out.push_back((uint64_t)(uint32_t)c);
  for (float t : C.thr) out.push_back((uint64_t)canonBitsF32(t));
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
    // Representative 4-chain (3 protein + 1 multi-atom ligand, 160 tok/chain, 16 atoms/tok) workload
    // with high pocket & contact probabilities so sweepFindHit + within32/64 SIMD loops dominate.
    const auto T = buildTokensViaApi(4, 160, 16, 0x25b3cafeULL, false);
    b2contact::Options opt;
    opt.pocketProp = 0.85;
    opt.contactProp = 0.85;
    opt.cutoffMin = 6.0;
    opt.cutoffMax = 18.0;
    opt.geometricP = 0.3;
    {
      std::mt19937_64 g0(77);
      auto r0 = b2contact::engineRng(g0);
      (void)b2contact::sample(T, opt, r0);
    }
    constexpr int kReps = 12;
    uint64_t h = 14695981039346656037ULL;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kReps; ++rep) {
      std::mt19937_64 g(1000u + (uint64_t)rep);
      auto r = b2contact::engineRng(g);
      const auto C = b2contact::sample(T, opt, r);
      h = fnvMix(h, (uint64_t)(C.conditioned() ? 1u : 0u));
      for (size_t i = 0; i < C.cls.size(); i += 19) h = fnvMix(h, (uint64_t)(uint32_t)C.cls[i]);
      for (size_t i = 0; i < C.thr.size(); i += 19) h = fnvMix(h, (uint64_t)canonBitsF32(C.thr[i]));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)kReps;
    std::printf("BENCH precision=%s tier=%s ms=%.3f digest=%016llx\n",
                kPrecisionLabel, activeSimdTier(), ms, (unsigned long long)h);
    return 0;
  }

  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
  std::vector<uint64_t> recorded;
  uint64_t internalDiffs = 0;

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeNames[mi]);
      return 1;
    }
    uint64_t modeDiffs = 0;
    for (int ci = 0; ci < 3; ++ci) {
      const auto T = (ci == 0) ? buildTokensViaApi(4, 24, 14, 0x6101ULL + (uint64_t)mi, false)
                   : (ci == 1) ? buildTokensViaApi(1, 36, 12, 0x6202ULL + (uint64_t)mi, false)
                               : buildTokensViaApi(3, 18, 12, 0x6303ULL + (uint64_t)mi, true);
      b2contact::Options opt;
      opt.pocketProp = 0.75;
      opt.contactProp = 0.75;
      opt.cutoffMin = 4.0;
      opt.cutoffMax = 20.0;
      opt.geometricP = (ci == 1) ? 0.0 : 0.3;
      opt.onlyLigandBinderPocket = (ci == 2);
      opt.onlyPPContact = (ci == 2);

      std::mt19937_64 gOpt(300u + (uint64_t)mi * 17u + (uint64_t)ci);
      std::mt19937_64 gRef(300u + (uint64_t)mi * 17u + (uint64_t)ci);
      auto rOpt = b2contact::engineRng(gOpt);
      auto rRef = b2contact::engineRng(gRef);
      const b2contact::Conditioning got = b2contact::sample(T, opt, rOpt);
      const b2contact::Conditioning want = refSample(T, opt, rRef);
      if (got.n != want.n || got.conditioned() != want.conditioned() ||
          got.cls.size() != want.cls.size() || got.thr.size() != want.thr.size()) {
        ++modeDiffs;
      } else {
        for (size_t i = 0; i < got.cls.size(); ++i) if (got.cls[i] != want.cls[i]) ++modeDiffs;
        for (size_t i = 0; i < got.thr.size(); ++i) {
          if (canonBitsF32(got.thr[i]) != canonBitsF32(want.thr[i])) ++modeDiffs;
        }
      }
      appendCond(recorded, got);
    }
    internalDiffs += modeDiffs;
    std::printf("MODE %-14s precision=%s tier=%s internal_diffs=%llu\n",
                modeNames[mi], kPrecisionLabel, activeSimdTier(), (unsigned long long)modeDiffs);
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

  const uint64_t totalDiffs = internalDiffs + extDiffs;
  std::printf("SUMMARY precision=%s tier=%s words=%zu DIFFS=%llu digest=%016llx %s\n",
              kPrecisionLabel, activeSimdTier(), recorded.size(),
              (unsigned long long)totalDiffs, (unsigned long long)digest,
              totalDiffs == 0 ? "PASS" : "FAIL");
  return totalDiffs == 0 ? 0 : 1;
}
