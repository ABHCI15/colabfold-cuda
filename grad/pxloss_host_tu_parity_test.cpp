// Two-TU host-split 0-ULP parity (all 4 IEEE-754 rounding modes) and dispatch-tier
// benchmark for grad/pxloss.h + grad/pxloss_host.cpp.
//
// Single-TU header-only build (run_gates.sh default):
//   g++ -std=c++17 -O2 -pthread -I. -Igrad grad/pxloss_host_tu_parity_test.cpp -o /tmp/pxloss_tu
// Two-TU host-split build (float or -DGRAD_F64 double):
//   g++ -std=c++17 -O2 -DLF_GRAD_PX_LOSS_HOST=1 -I. -Igrad -c grad/pxloss_host.cpp -o /tmp/pxloss_host.o
//   g++ -std=c++17 -O2 -DLF_GRAD_PX_LOSS_HOST=1 -I. -Igrad grad/pxloss_host_tu_parity_test.cpp /tmp/pxloss_host.o -pthread -o /tmp/pxloss_tu
#ifdef TEST_SIMULATE_CUDACC
#include "of3loss.h"
#define __CUDACC__ 1
#include "pxloss.h"
#undef __CUDACC__
#else
#include "pxloss.h"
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
#ifdef __linux__
#include <unistd.h>
#endif

namespace {

#ifdef GRAD_F64
using ActiveReal = double;
static constexpr const char* kPrecisionLabel = "f64";
#else
using ActiveReal = float;
static constexpr const char* kPrecisionLabel = "f32";
#endif

const char* activeSimdTier() noexcept {
#ifdef TEST_UNPATCHED_BASE
#if defined(TEST_SIMULATE_CUDACC) || defined(__CUDACC__)
  return "scalar";
#elif defined(__AVX512F__)
  return "AVX-512F";
#elif defined(PX_X86_RUNTIME_AVX512) && PX_X86_RUNTIME_AVX512
  return __builtin_cpu_supports("avx512f") ? "AVX-512F" :
         (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? "AVX2" : "scalar";
#elif defined(__AVX2__) && defined(__FMA__)
  return "AVX2";
#elif defined(PX_X86_RUNTIME_AVX2) && PX_X86_RUNTIME_AVX2
  return (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? "AVX2" : "scalar";
#else
  return "scalar";
#endif
#else
  return px::detail::simdTier();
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

void packName4(const char* s, int* dst) noexcept {
  for (int q = 0; q < 4; ++q) dst[q] = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) dst[q] = (int)(unsigned char)s[q] - 32;
}

struct PaeCase {
  of3::Layout L;
  int n = 0;
  int dense = 4;
  int K = 64;
  std::vector<int> names;
  std::vector<float> refPos;
  std::vector<float> refMask;
  std::vector<int> uid;
  std::vector<float> existsF;
  std::vector<double> existsD;
  std::vector<int> asym;
  std::vector<int> ri;
  std::vector<double> x;
  std::vector<double> xt;
  std::vector<double> gm;
  std::vector<float> logitsF;
  std::vector<double> logitsD;
};

PaeCase buildCase(int n, int K, uint64_t seed, bool withEdgeLogits) {
  PaeCase C;
  C.n = n;
  C.dense = 4;
  C.K = K;
  const size_t A = (size_t)n * (size_t)C.dense;
  C.L.n = n;
  C.L.dense = C.dense;
  C.L.exists.assign(A, 0);
  C.L.atomized.assign((size_t)n, 0);
  C.L.protein.assign((size_t)n, 0);
  C.L.start.assign((size_t)n, -1);
  C.names.assign(A * 4u, 0);
  C.refPos.assign(A * 3u, 0.0f);
  C.refMask.assign(A, 1.0f);
  C.uid.assign(A, 0);
  C.existsF.assign(A, 0.0f);
  C.existsD.assign(A, 0.0);
  C.asym.assign((size_t)n, 1);
  C.ri.assign((size_t)n, 0);
  C.x.assign(A * 3u, 0.0);
  C.xt.assign(A * 3u, 0.0);
  C.gm.assign(A, 1.0);

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uPert(-1.5, 1.5);
  std::uniform_real_distribution<double> uLogit(-10.0, 10.0);

  const int nProt = std::max(4, n - 4);
  for (int t = 0; t < n; ++t) {
    C.ri[(size_t)t] = t + 1;
    const double cx = (double)(t % 16) * 3.8;
    const double cy = (double)(t / 16) * 4.2;
    const double cz = std::sin((double)t * 0.35) * 5.0;
    if (t < nProt) {
      C.asym[(size_t)t] = 1;
      const bool isProt = (t % 5 != 4);
      C.L.protein[(size_t)t] = isProt ? 1 : 0;
      const char* nms[3] = {isProt ? "N" : "C1'", isProt ? "CA" : "C3'", isProt ? "C" : "C4'"};
      const double off[3][3] = {{-1.2, 0.3, -0.2}, {0.0, 0.0, 0.0}, {1.3, 0.4, 0.1}};
      for (int s = 0; s < 3; ++s) {
        const size_t idx = (size_t)t * (size_t)C.dense + (size_t)s;
        C.L.exists[idx] = 1;
        C.existsF[idx] = 1.0f;
        C.existsD[idx] = 1.0;
        C.uid[idx] = t + 1;
        packName4(nms[s], &C.names[idx * 4u]);
        for (int q = 0; q < 3; ++q) {
          C.refPos[idx * 3u + (size_t)q] = (float)(off[s][q]);
          C.xt[idx * 3u + (size_t)q] = (q == 0 ? cx : (q == 1 ? cy : cz)) + off[s][q];
          C.x[idx * 3u + (size_t)q] = C.xt[idx * 3u + (size_t)q] + uPert(rng);
        }
      }
      if (t == 2) C.gm[(size_t)t * (size_t)C.dense + 1u] = 0.0;  // unresolved CA
    } else {
      // Atomized ligand sharing one reference space (uid = 10000).
      C.asym[(size_t)t] = 2;
      C.L.atomized[(size_t)t] = 1;
      const size_t idx = (size_t)t * (size_t)C.dense;
      C.L.start[(size_t)t] = (int)idx;
      C.L.exists[idx] = 1;
      C.existsF[idx] = 1.0f;
      C.existsD[idx] = 1.0;
      C.uid[idx] = 10000;
      const int k = t - nProt;
      char nm[4] = {'C', (char)('1' + (k % 9)), '\0', '\0'};
      packName4(nm, &C.names[idx * 4u]);
      const double rx = 1.5 * std::cos(1.3 * (double)k);
      const double ry = 1.5 * std::sin(1.3 * (double)k);
      const double rz = 0.8 * (double)(k % 3);
      C.refPos[idx * 3u + 0u] = (float)rx;
      C.refPos[idx * 3u + 1u] = (float)ry;
      C.refPos[idx * 3u + 2u] = (float)rz;
      C.xt[idx * 3u + 0u] = cx + rx;
      C.xt[idx * 3u + 1u] = cy + ry;
      C.xt[idx * 3u + 2u] = cz + rz;
      C.x[idx * 3u + 0u] = C.xt[idx * 3u + 0u] + uPert(rng);
      C.x[idx * 3u + 1u] = C.xt[idx * 3u + 1u] + uPert(rng);
      C.x[idx * 3u + 2u] = C.xt[idx * 3u + 2u] + uPert(rng);
    }
  }

  const size_t nLog = (size_t)n * (size_t)n * (size_t)K;
  C.logitsF.resize(nLog);
  C.logitsD.resize(nLog);
  for (size_t i = 0; i < nLog; ++i) {
    const double v = uLogit(rng);
    C.logitsD[i] = v;
    C.logitsF[i] = (float)v;
  }
  if (withEdgeLogits && n >= 4 && K >= 8) {
    // Inject extreme shifts, -0.0/+0.0, tiny shifts, +/-Inf, and NaN rows.
    const size_t r0 = 0;
    C.logitsD[r0 + 0] = -0.0; C.logitsF[r0 + 0] = -0.0f;
    C.logitsD[r0 + 1] = +0.0; C.logitsF[r0 + 1] = +0.0f;
    C.logitsD[r0 + 2] = -800.0; C.logitsF[r0 + 2] = -800.0f;
    C.logitsD[r0 + 3] = 800.0; C.logitsF[r0 + 3] = 800.0f;
    const size_t r1 = (size_t)K;
    for (int k = 0; k < K; ++k) { C.logitsD[r1 + (size_t)k] = 0.0; C.logitsF[r1 + (size_t)k] = 0.0f; }
    C.logitsD[r1 + 1] = -0x1.1p-600;
    C.logitsD[r1 + (size_t)(K - 1)] = -0x1.1p-300;
    const size_t r2 = (size_t)K * 2u;
    C.logitsD[r2 + 0] = std::numeric_limits<double>::quiet_NaN();
    C.logitsF[r2 + 0] = std::numeric_limits<float>::quiet_NaN();
    const size_t r3 = (size_t)K * 3u;
    C.logitsD[r3 + 0] = std::numeric_limits<double>::infinity();
    C.logitsF[r3 + 0] = std::numeric_limits<float>::infinity();
    C.logitsD[r3 + 1] = -std::numeric_limits<double>::infinity();
    C.logitsF[r3 + 1] = -std::numeric_limits<float>::infinity();
  }
  return C;
}

// Independent scalar reference for px::paeLoss (pure std::exp / std::sqrt, no SIMD).
template <class R>
double refPaeLoss(const px::Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                  const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  auto finiteXYZ = [](const std::vector<double>& xyz, size_t atom) {
    if (atom >= xyz.size() / 3u) return false;
    const size_t i = atom * 3u;
    return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
  };
  auto usable = [&](int atom) {
    return atom >= 0 && (size_t)atom < gm.size() && gm[(size_t)atom] > 0 &&
           finiteXYZ(xt, (size_t)atom) && finiteXYZ(x, (size_t)atom);
  };
  struct Basis {
    double e1[3], e2[3], e3[3], o[3];
    static Basis make(const std::vector<double>& pos, const std::array<int, 3>& f) {
      Basis B{};
      double w1[3], w2[3], n1 = of3::EPS, n2 = of3::EPS;
      for (int p = 0; p < 3; ++p) {
        B.o[p] = pos[(size_t)f[1] * 3u + (size_t)p];
        w1[p] = pos[(size_t)f[0] * 3u + (size_t)p] - B.o[p];
        w2[p] = pos[(size_t)f[2] * 3u + (size_t)p] - B.o[p];
        n1 += w1[p] * w1[p];
        n2 += w2[p] * w2[p];
      }
      n1 = std::sqrt(n1);
      n2 = std::sqrt(n2);
      double a = of3::EPS, b = of3::EPS;
      for (int p = 0; p < 3; ++p) {
        w1[p] /= n1; w2[p] /= n2;
        B.e1[p] = w1[p] + w2[p];
        B.e2[p] = w2[p] - w1[p];
        a += B.e1[p] * B.e1[p];
        b += B.e2[p] * B.e2[p];
      }
      a = std::sqrt(a); b = std::sqrt(b);
      for (int p = 0; p < 3; ++p) { B.e1[p] /= a; B.e2[p] /= b; }
      B.e3[0] = B.e1[1] * B.e2[2] - B.e1[2] * B.e2[1];
      B.e3[1] = B.e1[2] * B.e2[0] - B.e1[0] * B.e2[2];
      B.e3[2] = B.e1[0] * B.e2[1] - B.e1[1] * B.e2[0];
      return B;
    }
    bool finite() const {
      for (int p = 0; p < 3; ++p) {
        if (!std::isfinite(e1[p]) || !std::isfinite(e2[p]) || !std::isfinite(e3[p]) || !std::isfinite(o[p]))
          return false;
      }
      return true;
    }
    void apply(const double* pt, double out[3]) const {
      const double d0 = pt[0] - o[0], d1 = pt[1] - o[1], d2 = pt[2] - o[2];
      out[0] = e1[0] * d0 + e1[1] * d1 + e1[2] * d2;
      out[1] = e2[0] * d0 + e2[1] * d1 + e2[2] * d2;
      out[2] = e3[0] * d0 + e3[1] * d1 + e3[2] * d2;
    }
  };
  std::vector<int> fiIdx, tjIdx;
  std::vector<Basis> bpList, btList;
  for (int t = 0; t < n; ++t) {
    if (F.has[(size_t)t] && usable(F.f[(size_t)t][0]) && usable(F.f[(size_t)t][1]) && usable(F.f[(size_t)t][2])) {
      auto bp = Basis::make(x, F.f[(size_t)t]);
      auto bt = Basis::make(xt, F.f[(size_t)t]);
      if (bp.finite() && bt.finite()) { fiIdx.push_back(t); bpList.push_back(bp); btList.push_back(bt); }
    }
    if (usable(F.centre[(size_t)t])) tjIdx.push_back(t);
  }
  if (fiIdx.empty() || tjIdx.empty()) return 0.0;
  std::vector<double> bound2((size_t)K + 1u);
  for (int k = 0; k <= K; ++k) { const double b = 32.0 * k / K; bound2[(size_t)k] = b * b; }
  const double den = 1e-6 + (double)(fiIdx.size() * tjIdx.size());
  const double sc = scale / den;
  double sum = 0.0;
  for (size_t u = 0; u < fiIdx.size(); ++u) {
    const int i = fiIdx[u];
    for (size_t v = 0; v < tjIdx.size(); ++v) {
      const int j = tjIdx[v];
      double a[3], b[3];
      bpList[u].apply(&x[(size_t)F.centre[(size_t)j] * 3u], a);
      btList[u].apply(&xt[(size_t)F.centre[(size_t)j] * 3u], b);
      const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
      int bb = 0;
      for (int k = 0; k <= K; ++k) if (e2 > bound2[(size_t)k]) ++bb;
      const int bin = std::max(1, std::min(K, bb)) - 1;
      const size_t ij = (size_t)i * (size_t)n + (size_t)j;
      const R* lg = logits + ij * (size_t)K;
      double mx = (double)lg[0];
      for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
      double other = 0.0;
      for (int k = 0; k < K; ++k) if (k != bin) other += std::exp((double)lg[k] - mx);
      const double target = (double)lg[bin] - mx;
      const double z = std::exp(target) + other;
      if (g) {
        double* gp = g + ij * (size_t)K;
        for (int k = 0; k < K; ++k) {
          const double ek = (k == bin) ? -other : std::exp((double)lg[k] - mx);
          gp[k] += sc * (ek / z);
        }
      }
      sum += (target == 0.0 ? std::log1p(other) : std::log(z) - target);
    }
  }
  return sum / den;
}

void appendU64(std::vector<uint64_t>& out, uint64_t v) { out.push_back(v); }
void appendDouble(std::vector<uint64_t>& out, double v) { out.push_back(canonBits(v)); }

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
    const PaeCase C = buildCase(224, 64, 0x25b1cafeULL, false);
    const px::Frames F = px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data());
    std::vector<ActiveReal> logits(C.logitsD.size());
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = (ActiveReal)C.logitsD[i];
    std::vector<double> g(logits.size(), 0.0);

    // Warmup
    volatile double sink = px::paeLoss(F, C.n, C.x, C.xt, C.gm, logits.data(), C.K, 1.0, g.data());
    (void)sink;

    constexpr int kReps = 5;
    std::fill(g.begin(), g.end(), 0.0);
    const auto t0 = std::chrono::steady_clock::now();
    double lastV = 0.0;
    for (int rep = 0; rep < kReps; ++rep) {
      lastV = px::paeLoss(F, C.n, C.x, C.xt, C.gm, logits.data(), C.K, 0.2, g.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)kReps;
    uint64_t h = 14695981039346656037ULL;
    h = fnvMix(h, canonBits(lastV));
    for (size_t i = 0; i < g.size(); i += 17) h = fnvMix(h, canonBits(g[i]));
    std::printf("BENCH precision=%s tier=%s ms=%.3f digest=%016llx\n",
                kPrecisionLabel, activeSimdTier(), ms, (unsigned long long)h);
    return 0;
  }

  // Exercise every split entry point: resolve<float,int>, resolve<double,int>, subset, loss, frames, paeLoss<float/double>.
  std::vector<uint64_t> recorded;
  uint64_t internalDiffs = 0;

  // Test resolve<float, int>, resolve<double, int>, subset, loss.
  {
    const PaeCase C = buildCase(12, 64, 0x1001ULL, false);
    std::string bPath = "/tmp/pxloss_host_tu_bonds_";
#ifdef __linux__
    bPath += std::to_string((long)getpid());
#else
    bPath += "0";
#endif
    bPath += ".txt";
    {
      std::ofstream bf(bPath, std::ios::binary);
      bf << "1 1 CA 2 9 C1\n#perm 1 2 CA 2 10 C2\n";
    }
    px::Bonds permF, permD;
    const px::Bonds bF = px::resolve(bPath, C.n, C.dense, C.existsF.data(), C.names.data(), C.asym.data(), C.ri.data(), &permF);
    const px::Bonds bD = px::resolve(bPath, C.n, C.dense, C.existsD.data(), C.names.data(), C.asym.data(), C.ri.data(), &permD);
    std::remove(bPath.c_str());
    if (bF != bD || permF != permD || bF.size() != 1 || permF.size() != 2) ++internalDiffs;

    const std::vector<int> keep = {0, 1, 8, 9};
    const px::Bonds sub = px::subset(bF, C.n, C.dense, keep);
    if (sub.size() != 1) ++internalDiffs;
    appendU64(recorded, (uint64_t)bF.size());
    appendU64(recorded, (uint64_t)sub[0][0]);
    appendU64(recorded, (uint64_t)sub[0][1]);

    std::vector<double> dx(C.x.size(), 0.25);
    const px::Value bv = px::loss(bF, C.x, C.xt, C.gm, 2.5, 16.0, 0.75, &dx);
    appendDouble(recorded, bv.mean);
    appendDouble(recorded, bv.weighted);
    for (double v : dx) appendDouble(recorded, v);
  }

  // Test paeLoss<float> and paeLoss<double> across all 4 IEEE-754 rounding modes (both single-thread and multi-thread).
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
  const std::array<std::pair<int, int>, 3> shapes = {{{12, 64}, {10, 17}, {48, 64}}};

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeNames[mi]);
      return 1;
    }
    uint64_t modeDiffs = 0;
    for (size_t si = 0; si < shapes.size(); ++si) {
      const int n = shapes[si].first;
      const int K = shapes[si].second;
      const PaeCase C = buildCase(n, K, 0x7700ULL + (uint64_t)mi * 31ULL + (uint64_t)si, si == 0);
      const px::Frames F = px::frames(C.L, C.names.data(), C.refPos.data(), C.refMask.data(), C.uid.data());

      // Float32 logits
      std::vector<double> gOptF(C.logitsF.size(), 0.125), gRefF(C.logitsF.size(), 0.125);
      const double vOptF = px::paeLoss(F, C.n, C.x, C.xt, C.gm, C.logitsF.data(), C.K, 0.85, gOptF.data());
      const double vRefF = refPaeLoss(F, C.n, C.x, C.xt, C.gm, C.logitsF.data(), C.K, 0.85, gRefF.data());
      if (canonBits(vOptF) != canonBits(vRefF)) ++modeDiffs;
      appendDouble(recorded, vOptF);
      for (size_t i = 0; i < gOptF.size(); ++i) {
        if (canonBits(gOptF[i]) != canonBits(gRefF[i])) ++modeDiffs;
        appendDouble(recorded, gOptF[i]);
      }

      // Float64 logits
      std::vector<double> gOptD(C.logitsD.size(), -0.25), gRefD(C.logitsD.size(), -0.25);
      const double vOptD = px::paeLoss(F, C.n, C.x, C.xt, C.gm, C.logitsD.data(), C.K, -1.15, gOptD.data());
      const double vRefD = refPaeLoss(F, C.n, C.x, C.xt, C.gm, C.logitsD.data(), C.K, -1.15, gRefD.data());
      if (canonBits(vOptD) != canonBits(vRefD)) ++modeDiffs;
      appendDouble(recorded, vOptD);
      for (size_t i = 0; i < gOptD.size(); ++i) {
        if (canonBits(gOptD[i]) != canonBits(gRefD[i])) ++modeDiffs;
        appendDouble(recorded, gOptD[i]);
      }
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
