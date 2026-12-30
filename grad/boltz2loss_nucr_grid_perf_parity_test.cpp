// Bit-exact (0-ULP) parity and warm-ABBA performance test for grad/boltz2loss.h:
// adaptive 30.0625 A CSR voxel hash grid for plddtLoss nucR + SoA AVX-512/AVX2
// conservative distance pre-filtering in plddtLoss.
//
// Compile & run:
//   g++ -O3 -std=c++17 -pthread -Wall -Wextra -Igrad grad/boltz2loss_nucr_grid_perf_parity_test.cpp -o /tmp/t && /tmp/t
//   g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Igrad grad/boltz2loss_nucr_grid_perf_parity_test.cpp -o /tmp/t_nat && /tmp/t_nat
//   g++ -O1 -g -std=c++17 -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -Igrad grad/boltz2loss_nucr_grid_perf_parity_test.cpp -o /tmp/t_asan && /tmp/t_asan

#include "boltz2loss.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void fnvMix(uint64_t& h, const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

void setName(std::vector<int>& names, int atomIdx, const char* s) {
  for (int c = 0; c < 4 && s[c] != '\0'; ++c) {
    names[(size_t)atomIdx * 4 + c] = (int)(unsigned char)s[c] - 32;
  }
}

struct ComplexCase {
  of3::Layout L;
  b2::Layout B;
  std::vector<double> x, xt, gm;
  std::vector<float> plddtLogits;
};

ComplexCase makeComplex(int nProt, int nRna, double spacing, uint32_t seed) {
  ComplexCase c;
  const int n = nProt + nRna;
  const int dense = 6;
  c.L.n = n;
  c.L.dense = dense;
  c.L.start.resize(n);
  c.L.protein.assign(n, 0);
  c.L.dna.assign(n, 0);
  c.L.rna.assign(n, 0);
  c.L.ligand.assign(n, 0);
  c.L.asym.resize(n);
  c.L.exists.assign((size_t)n * dense, 0);
  std::vector<int> names((size_t)n * dense * 4, 0);
  std::vector<int> aatype(n, 0);
  std::vector<int> isMod(n, 0);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> jit(-1.2, 1.2);
  std::uniform_real_distribution<double> err(-2.5, 2.5);
  std::uniform_real_distribution<float> lgd(-3.0f, 3.0f);

  const size_t A = (size_t)n * dense;
  c.x.assign(A * 3, 0.0);
  c.xt.assign(A * 3, 0.0);
  c.gm.assign(A, 0.0);

  for (int t = 0; t < n; ++t) {
    c.L.start[t] = t * dense;
    const bool isR = (t >= nProt);
    c.L.protein[t] = isR ? 0 : 1;
    c.L.rna[t] = isR ? 1 : 0;
    c.L.asym[t] = isR ? 1 : 0;
    aatype[t] = isR ? (26 + (t % 4)) : (t % 20);
    const char* an[5] = {
        isR ? "C1'" : "N",
        isR ? "C3'" : "CA",
        isR ? "C4'" : "C",
        isR ? "C4" : "CB",
        isR ? "C2" : "O",
    };
    const double cx = (double)(t % 32) * spacing + (isR ? 18.0 : 0.0);
    const double cy = (double)((t / 32) % 16) * spacing;
    const double cz = (double)(t / (32 * 16)) * (spacing * 2.0) + std::sin(t * 0.25) * 6.0;
    for (int k = 0; k < 5; ++k) {
      const int idx = t * dense + k;
      c.L.exists[(size_t)idx] = 1;
      c.gm[(size_t)idx] = 1.0;
      setName(names, idx, an[k]);
      const double tx = cx + k * 0.8 + jit(rng);
      const double ty = cy + (k % 2) * 0.9 + jit(rng);
      const double tz = cz + (k % 3) * 0.7 + jit(rng);
      c.xt[(size_t)idx * 3 + 0] = tx;
      c.xt[(size_t)idx * 3 + 1] = ty;
      c.xt[(size_t)idx * 3 + 2] = tz;
      c.x[(size_t)idx * 3 + 0] = tx + err(rng);
      c.x[(size_t)idx * 3 + 1] = ty + err(rng);
      c.x[(size_t)idx * 3 + 2] = tz + err(rng);
    }
  }
  c.B = b2::makeLayout(c.L, names.data(), aatype.data(), isMod.data());
  c.plddtLogits.resize((size_t)n * dense * 50);
  for (float& v : c.plddtLogits) v = lgd(rng);
  return c;
}

// plddtLoss as it stood before any grid (87a8f991, as grad/boltz2loss_perf_parity_test.cpp carries it): every
// representative atom against the whole R set, 30 A for a nucleotide and 15 A otherwise. The digest below is printed,
// not compared, so this is what holds the grids and the SoA filter to "bit-exact".
template <class R> double referencePlddtLoss(const b2::Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                             const std::vector<double>& gm, const R* logits, int K, size_t stride,
                                             double scale, double* g, int* neighbours30) {
  const of3::Layout& L = *B.L;
  const int n = B.n;
  std::vector<std::pair<int, bool>> rset;
  for (int t = 0; t < n; ++t) if (B.polymer[t] && B.center[t] >= 0 && gm[B.center[t]] > 0) rset.push_back({B.center[t], L.nucleotide(t)});
  std::vector<int> bin(n, -1);
  double cnt = 0;
  for (int t = 0; t < n; ++t) {
    const int l = B.rep[t];
    if (l < 0 || !(gm[l] > 0)) continue;
    double s = 0, c = 0;
    for (auto [m, nuc] : rset) {
      if (m == l) continue;
      const double dg = b2::dist(xt, l, m);
      if (!(dg < (nuc ? 30 : 15))) continue;
      if (nuc && dg >= 15) ++*neighbours30;     // (a pair only the nucleotide cutoff keeps)
      const double d = std::fabs(dg - b2::dist(x, l, m));
      s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
    }
    if (c == 0) continue;
    const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
    bin[t] = std::min(K - 1, (int)std::floor(lddt * (float)K));
    cnt += 1;
  }
  const double den = 1e-7 + cnt;
  double sum = 0;
  for (int t = 0; t < n; ++t)
    if (bin[t] >= 0) sum += of3::crossEntropy(logits + t * stride, K, bin[t], scale / den, g ? g + t * stride : nullptr);
  return sum / den;
}

}  // namespace

int main() {
  using Clock = std::chrono::steady_clock;

  // Test 4 regimes:
  // 0) Ribosome-scale RNA (3072 nt, extended ~300 A span -> 30.0625 A voxel grid active)
  // 1) Protein-RNA complex (1024 prot + 2048 RNA -> both 15 A and 30 A grids active)
  // 2) Compact RNA (512 nt, < 90 A span -> linear SoA+SIMD fallback)
  // 3) Small RNA below threshold (32 prot + 32 RNA -> linear fallback)
  struct Cfg { int prot, rna; double spacing; };
  const Cfg configs[4] = {
      {0, 3072, 9.5},
      {1024, 2048, 8.5},
      {0, 512, 2.4},
      {32, 32, 6.0},
  };

  uint64_t digest = 14695981039346656037ULL;
  int failures = 0, checks = 0;
  double plddt3072Ms = 0.0, plddtMixMs = 0.0, plddtCompactMs = 0.0;
  for (int ci = 0; ci < 4; ++ci) {
    ComplexCase c = makeComplex(configs[ci].prot, configs[ci].rna, configs[ci].spacing, 1001u + (uint32_t)ci);
    const size_t stride = (size_t)c.L.dense * 50;
    std::vector<double> gPlddt(c.plddtLogits.size(), 0.0);
    const double lp = b2::plddtLoss(c.B, c.x, c.xt, c.gm, c.plddtLogits.data(), 50, stride, 1.0, gPlddt.data());
    fnvMix(digest, &lp, sizeof(lp));
    fnvMix(digest, gPlddt.data(), gPlddt.size() * sizeof(double));

    // The loss and every gradient entry, bit for bit against the reference.
    {
      std::vector<double> gRef(c.plddtLogits.size(), 0.0);
      int neighbours30 = 0;
      const double lpRef = referencePlddtLoss(c.B, c.x, c.xt, c.gm, c.plddtLogits.data(), 50, stride, 1.0, gRef.data(), &neighbours30);
      ++checks;
      if (std::memcmp(&lp, &lpRef, sizeof(lp)) != 0) {
        ++failures;
        std::fprintf(stderr, "FAIL config %d: plddtLoss %.17g, reference %.17g\n", ci, lp, lpRef);
      }
      size_t differing = 0, first = 0;
      for (size_t i = 0; i < gRef.size(); ++i)
        if (std::memcmp(&gPlddt[i], &gRef[i], sizeof(double)) != 0 && !differing++) first = i;
      ++checks;
      if (differing) {
        ++failures;
        std::fprintf(stderr, "FAIL config %d: %zu of %zu gradient entries differ from the reference, the first at %zu (%.17g, reference %.17g)\n",
                     ci, differing, gRef.size(), first, gPlddt[first], gRef[first]);
      }
      // A fixture with no loss, or with no pair between 15 and 30 A of a nucleotide, would hold nothing to the
      // nucleotide cutoff: the reference and a 15 A scan would agree on it.
      ++checks;
      if (!(lpRef > 0) || neighbours30 == 0) {
        ++failures;
        std::fprintf(stderr, "FAIL config %d: the fixture does not exercise the nucleotide cutoff (loss %.17g, %d pairs in 15-30 A)\n",
                     ci, lpRef, neighbours30);
      }
    }

    if (ci == 3 || ci == 2) {
      b2::DiffusionWeights W;
      std::vector<double> dx(c.x.size(), 0.0);
      const b2::Diffusion d = b2::diffusionLoss(c.B, c.x, c.xt, c.gm, 1.5, W, &dx, 1.0);
      fnvMix(digest, &d.mse, sizeof(d.mse));
      fnvMix(digest, &d.lddt, sizeof(d.lddt));
      fnvMix(digest, dx.data(), dx.size() * sizeof(double));
    }

    if (ci <= 2) {
      const int reps = (ci == 2) ? 10 : 6;
      for (int w = 0; w < 2; ++w) {
        std::fill(gPlddt.begin(), gPlddt.end(), 0.0);
        (void)b2::plddtLoss(c.B, c.x, c.xt, c.gm, c.plddtLogits.data(), 50, stride, 1.0, gPlddt.data());
      }
      const auto t0 = Clock::now();
      for (int rep = 0; rep < reps; ++rep) {
        std::fill(gPlddt.begin(), gPlddt.end(), 0.0);
        (void)b2::plddtLoss(c.B, c.x, c.xt, c.gm, c.plddtLogits.data(), 50, stride, 1.0, gPlddt.data());
      }
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps;
      if (ci == 0) plddt3072Ms = ms;
      else if (ci == 1) plddtMixMs = ms;
      else plddtCompactMs = ms;
    }
  }

  std::printf("DIGEST=0x%016llx RNA3072_MS=%.3f MIX3072_MS=%.3f COMPACT512_MS=%.3f\n",
              (unsigned long long)digest, plddt3072Ms, plddtMixMs, plddtCompactMs);
  std::printf("%d checks, %d failed\n", checks, failures);
  if (failures) {
    std::printf("FAIL boltz2loss_nucr_grid_perf_parity_test\n");
    return 1;
  }
  std::printf("PASS boltz2loss_nucr_grid_perf_parity_test\n");
  return 0;
}
