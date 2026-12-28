// Standalone sm_120a / sm_121a verification & micro-benchmark for C=256 single-pass zero-scratch mx8wide12
// (Protenix-2 C=256 I=1024 and Chai-1 C=256 I=512).
//
// RTX PRO 6000 / RTX 5090 example. For GB10 use sm_121a with a toolkit that supports it.
//   nvcc -std=c++17 -O3 -arch=sm_120a -DLF_GLU256_80=1 -DLF_MXFP8_WIDE_SM12=1 -DLF_MXFP8_WIDE256_SM12=1 \
//     -Iaf3/src af3/test_mx8wide256_sm12.cu af3/src/glu256_80_tu.cu af3/src/mx8wide12_tu.cu -o test-mx8wide256
//   ./test-mx8wide256
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "pair16.h"
#include "glu256_80.h"
#include "mx8wide12.h"

static_assert(!LF_PAIR_FP16, "This fixture compares BF16 pair buffers");

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static double relRmsBf16(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref,
                         size_t first, size_t end) {
  double num = 0.0, den = 0.0;
  for (size_t i = first; i < end; ++i) {
    double d = (double)__bfloat162float(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

static std::vector<double> cpuRef(const std::vector<__nv_bfloat16>& x,
                                  const std::vector<__nv_bfloat16>& dst0,
                                  const std::vector<float>& lnS, const std::vector<float>& lnO,
                                  const std::vector<half>& W1, const std::vector<half>& W2,
                                  size_t rows, int C, int I) {
  std::vector<double> out(rows * C, 0.0);
  for (size_t r = 0; r < rows; ++r) {
    double mean = 0.0;
    for (int c = 0; c < C; ++c) mean += (double)__bfloat162float(x[r * C + c]);
    mean /= C;
    double var = 0.0;
    for (int c = 0; c < C; ++c) { double d = (double)__bfloat162float(x[r * C + c]) - mean; var += d * d; }
    double inv = (var == 0.0) ? 0.0 : 1.0 / std::sqrt(var / C + 1e-5);
    std::vector<double> xn(C);
    for (int c = 0; c < C; ++c) xn[c] = ((double)__bfloat162float(x[r * C + c]) - mean) * inv * lnS[c] + lnO[c];
    std::vector<double> h(I, 0.0);
    for (int j = 0; j < I; ++j) {
      double a = 0.0, b = 0.0;
      for (int c = 0; c < C; ++c) {
        a += xn[c] * (double)__half2float(W1[(size_t)c * (2 * I) + j]);
        b += xn[c] * (double)__half2float(W1[(size_t)c * (2 * I) + I + j]);
      }
      double silu = a / (1.0 + std::exp(-a));
      h[j] = silu * b;
    }
    for (int c = 0; c < C; ++c) {
      double acc = (double)__bfloat162float(dst0[r * C + c]);
      for (int j = 0; j < I; ++j) acc += h[j] * (double)__half2float(W2[(size_t)j * C + c]);
      out[r * C + c] = acc;
    }
  }
  return out;
}

static bool testCase(const char* name, int I, bool inPlace, size_t rows = 257) {
  constexpr int C = 256;
  const size_t live = rows * C, total = live + 64 * C;
  std::mt19937 rng(inPlace ? 42 + I : 99 + I);
  std::normal_distribution<float> dist(0.f, 0.6f);

  std::vector<__nv_bfloat16> hx(total), hdst0(total);
  std::vector<float> hS(C), hO(C);
  std::vector<half> hW1((size_t)C * 2 * I), hW2((size_t)I * C);
  for (auto& v : hx) v = __float2bfloat16(dist(rng));
  for (auto& v : hdst0) v = __float2bfloat16(dist(rng));
  // Poison one extra tile. Any unmasked nonfinite read should trip ovf.
  std::fill(hx.begin() + live, hx.end(), __float2bfloat16(NAN));
  std::fill(hdst0.begin() + live, hdst0.end(), __float2bfloat16(NAN));
  for (int c = 0; c < C; ++c) { hS[c] = 1.f + 0.1f * dist(rng); hO[c] = 0.05f * dist(rng); }
  const float s1 = 1.f / std::sqrt((float)C), s2 = 1.f / std::sqrt((float)I);
  for (auto& v : hW1) v = __float2half(dist(rng) * s1);
  for (auto& v : hW2) v = __float2half(dist(rng) * s2);

  const auto ref = cpuRef(hx, inPlace ? hx : hdst0, hS, hO, hW1, hW2, rows, C, I);

  __nv_bfloat16 *dx = nullptr, *ddst = nullptr;
  float *dS = nullptr, *dO = nullptr;
  half *dW1 = nullptr, *dW2 = nullptr;
  uint8_t *w1_8 = nullptr, *w2_8 = nullptr;
  uint4* sf1 = nullptr; uint32_t* sf2 = nullptr;
  unsigned* dovf = nullptr;

  CK(cudaMalloc(&dx, total * sizeof(*dx)));
  CK(cudaMalloc(&ddst, total * sizeof(*dx)));
  CK(cudaMalloc(&dS, C * 4)); CK(cudaMalloc(&dO, C * 4));
  CK(cudaMalloc(&dW1, (size_t)C * 2 * I * 2)); CK(cudaMalloc(&dW2, (size_t)I * C * 2));
  CK(cudaMalloc(&w1_8, mx8w12::w1Bytes1P(C, I)));
  CK(cudaMalloc(&sf1, mx8w12::sf1Count1P(C, I) * sizeof(uint4)));
  CK(cudaMalloc(&w2_8, mx8w12::w2Bytes1P(C, I)));
  CK(cudaMalloc(&sf2, mx8w12::sf2Count1P(C, I) * sizeof(uint32_t)));
  CK(cudaMalloc(&dovf, sizeof(unsigned)));

  CK(cudaMemcpy(dx, hx.data(), total * sizeof(*dx), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ddst, hdst0.data(), total * sizeof(*dx), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dS, hS.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dO, hO.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW1, hW1.data(), (size_t)C * 2 * I * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2, hW2.data(), (size_t)I * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(dovf, 0, sizeof(unsigned)));

  mx8w12::pack1P(dW1, dW2, w1_8, sf1, w2_8, sf2, C, I, dovf, 0);
  __nv_bfloat16* dstPtr = inPlace ? dx : ddst;
  const bool launched = mx8w12::launch1P(reinterpret_cast<const float*>(dx), reinterpret_cast<float*>(dstPtr),
                                         dS, dO, w1_8, sf1, w2_8, sf2, rows, C, I, dovf, 0);
  CK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> got(total);
  unsigned ovf = 99;
  CK(cudaMemcpy(got.data(), dstPtr, total * sizeof(*dx), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&ovf, dovf, sizeof(unsigned), cudaMemcpyDeviceToHost));
  const double err = relRmsBf16(got, ref, 0, live);
  double worst = 0.0;
  size_t at = 0;
  for (size_t r = 0; r < rows; ++r) {
    const double e = relRmsBf16(got, ref, r * C, (r + 1) * C);
    if (!std::isfinite(e) || e > worst) { worst = e; at = r; }
    if (!std::isfinite(e)) break;
  }
  const auto& initial = inPlace ? hx : hdst0;
  const bool guard = std::memcmp(got.data() + live, initial.data() + live,
                                 (total - live) * sizeof(*dx)) == 0;
  const bool ok = launched && ovf == 0 && guard && err < 0.03 && worst < 0.05;
  printf("  %-26s (I=%4d, rows=%zu, %s): relRMS=%.4e worst[%zu]=%.4e guard=%d ovf=%u  %s\n",
         name, I, rows, inPlace ? "in-place " : "out-place", err, at, worst, (int)guard, ovf, ok ? "PASS" : "FAIL");

  CK(cudaFree(dx)); CK(cudaFree(ddst)); CK(cudaFree(dS)); CK(cudaFree(dO));
  CK(cudaFree(dW1)); CK(cudaFree(dW2)); CK(cudaFree(w1_8)); CK(cudaFree(sf1));
  CK(cudaFree(w2_8)); CK(cudaFree(sf2)); CK(cudaFree(dovf));
  return ok;
}

static bool testOvfTraps() {
  constexpr int C = 256, I = 512;
  constexpr size_t rows = 128;
  std::vector<__nv_bfloat16> hx(rows * C, __float2bfloat16(0.5f));
  std::vector<float> hS(C, 1.f), hO(C, 0.f);
  std::vector<half> hW1((size_t)C * 2 * I, __float2half(0.01f)), hW2((size_t)I * C, __float2half(0.01f));

  __nv_bfloat16 *dx = nullptr, *ddst = nullptr;
  float *dS = nullptr, *dO = nullptr;
  half *dW1 = nullptr, *dW2 = nullptr;
  uint8_t *w1_8 = nullptr, *w2_8 = nullptr;
  uint4* sf1 = nullptr; uint32_t* sf2 = nullptr;
  unsigned* dovf = nullptr;
  CK(cudaMalloc(&dx, rows * C * 2)); CK(cudaMalloc(&ddst, rows * C * 2));
  CK(cudaMalloc(&dS, C * 4)); CK(cudaMalloc(&dO, C * 4));
  CK(cudaMalloc(&dW1, hW1.size() * 2)); CK(cudaMalloc(&dW2, hW2.size() * 2));
  CK(cudaMalloc(&w1_8, mx8w12::w1Bytes1P(C, I))); CK(cudaMalloc(&sf1, mx8w12::sf1Count1P(C, I) * sizeof(uint4)));
  CK(cudaMalloc(&w2_8, mx8w12::w2Bytes1P(C, I))); CK(cudaMalloc(&sf2, mx8w12::sf2Count1P(C, I) * sizeof(uint32_t)));
  CK(cudaMalloc(&dovf, sizeof(unsigned)));

  CK(cudaMemcpy(dS, hS.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dO, hO.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW1, hW1.data(), hW1.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2, hW2.data(), hW2.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(dovf, 0, sizeof(unsigned)));
  mx8w12::pack1P(dW1, dW2, w1_8, sf1, w2_8, sf2, C, I, dovf, 0);
  CK(cudaDeviceSynchronize());

  auto checkTrap = [&](const char* label, const std::vector<__nv_bfloat16>& vx, const std::vector<__nv_bfloat16>& vd) {
    CK(cudaMemcpy(dx, vx.data(), rows * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddst, vd.data(), rows * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dovf, 0, sizeof(unsigned)));
    if (!mx8w12::launch1P(reinterpret_cast<const float*>(dx), reinterpret_cast<float*>(ddst),
                     dS, dO, w1_8, sf1, w2_8, sf2, rows, C, I, dovf, 0)) return false;
    CK(cudaDeviceSynchronize());
    unsigned ovf = 0;
    CK(cudaMemcpy(&ovf, dovf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    printf("  trap %-22s: ovf=%u  %s\n", label, ovf, ovf == 1 ? "PASS" : "FAIL");
    return ovf == 1;
  };

  bool ok = true;
  { auto vx = hx; vx[13 * C + 7] = __float2bfloat16(NAN); ok &= checkTrap("NaN in x", vx, hx); }
  { auto vx = hx; vx[5 * C + 3] = __float2bfloat16(1e20f); vx[5 * C + 4] = __float2bfloat16(-1e20f); ok &= checkTrap("var == +Inf in LN", vx, hx); }
  { auto vd = hx; vd[9 * C + 1] = __float2bfloat16(INFINITY); ok &= checkTrap("Inf in residual dst", hx, vd); }
  {
    auto wbad = hW2; wbad[17] = __float2half(NAN);
    CK(cudaMemcpy(dW2, wbad.data(), wbad.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dovf, 0, sizeof(unsigned)));
    mx8w12::pack1P(dW1, dW2, w1_8, sf1, w2_8, sf2, C, I, dovf, 0);
    CK(cudaDeviceSynchronize());
    unsigned ovf = 0;
    CK(cudaMemcpy(&ovf, dovf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    printf("  trap %-22s: ovf=%u  %s\n", "NaN in W2 pack1P", ovf, ovf == 1 ? "PASS" : "FAIL");
    ok &= (ovf == 1);
  }

  CK(cudaFree(dx)); CK(cudaFree(ddst)); CK(cudaFree(dS)); CK(cudaFree(dO));
  CK(cudaFree(dW1)); CK(cudaFree(dW2)); CK(cudaFree(w1_8)); CK(cudaFree(sf1));
  CK(cudaFree(w2_8)); CK(cudaFree(sf2)); CK(cudaFree(dovf));
  return ok;
}

static void benchShape(const char* label, int I) {
  constexpr int C = 256;
  printf("\n=== Benchmark: %s (C=%d, I=%d) ===\n", label, C, I);
  printf("%-6s | %10s | %10s | %8s\n", "L", "glu256(ms)", "mx8w1P(ms)", "speedup");
  printf("-------+------------+------------+---------\n");

  const size_t maxRows = 1400ull * 1400ull;
  __nv_bfloat16 *dx = nullptr, *ddst = nullptr;
  float *dS = nullptr, *dO = nullptr;
  half *dW1 = nullptr, *dW2 = nullptr;
  __nv_bfloat16* dW2b = nullptr;
  uint16_t* gPack = nullptr;
  uint8_t *w1_8 = nullptr, *w2_8 = nullptr;
  uint4* sf1 = nullptr; uint32_t* sf2 = nullptr;
  unsigned* dovf = nullptr;

  CK(cudaMalloc(&dx, maxRows * C * 2)); CK(cudaMalloc(&ddst, maxRows * C * 2));
  CK(cudaMalloc(&dS, C * 4)); CK(cudaMalloc(&dO, C * 4));
  CK(cudaMalloc(&dW1, (size_t)C * 2 * I * 2)); CK(cudaMalloc(&dW2, (size_t)I * C * 2));
  CK(cudaMalloc(&dW2b, (size_t)I * C * 2));
  CK(cudaMalloc(&gPack, glu256_80::packedBytes(I)));
  CK(cudaMalloc(&w1_8, mx8w12::w1Bytes1P(C, I))); CK(cudaMalloc(&sf1, mx8w12::sf1Count1P(C, I) * sizeof(uint4)));
  CK(cudaMalloc(&w2_8, mx8w12::w2Bytes1P(C, I))); CK(cudaMalloc(&sf2, mx8w12::sf2Count1P(C, I) * sizeof(uint32_t)));
  CK(cudaMalloc(&dovf, sizeof(unsigned)));

  // Tile the same seeded nonconstant batch into the input, outside the timing window.
  std::mt19937 rng(2026 + I);
  std::normal_distribution<float> dist(0.f, 0.6f);
  const size_t batch = 4096;
  std::vector<__nv_bfloat16> x(batch * C);
  for (auto& v : x) v = __float2bfloat16(dist(rng));
  for (size_t r = 0; r < maxRows; r += batch)
    CK(cudaMemcpy(dx + r * C, x.data(), std::min(batch, maxRows - r) * C * sizeof(*dx), cudaMemcpyHostToDevice));
  std::vector<float> ones(C, 1.f), zeros(C, 0.f);
  CK(cudaMemcpy(dS, ones.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dO, zeros.data(), C * 4, cudaMemcpyHostToDevice));
  std::vector<half> w1((size_t)C * 2 * I), w2((size_t)I * C);
  std::vector<__nv_bfloat16> w2b(w2.size());
  for (auto& v : w1) v = __float2half(dist(rng) / std::sqrt((float)C));
  for (size_t j = 0; j < w2.size(); ++j) {
    w2b[j] = __float2bfloat16(dist(rng) / std::sqrt((float)I));
    w2[j] = __float2half(__bfloat162float(w2b[j]));
  }
  CK(cudaMemcpy(dW1, w1.data(), w1.size() * sizeof(*dW1), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2, w2.data(), w2.size() * sizeof(*dW2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2b, w2b.data(), w2b.size() * sizeof(*dW2b), cudaMemcpyHostToDevice));
  CK(cudaMemset(dovf, 0, sizeof(unsigned)));

  glu256_80::pack(dW1, dW2b, gPack, I, 0);
  mx8w12::pack1P(dW1, dW2, w1_8, sf1, w2_8, sf2, C, I, dovf, 0);
  CK(cudaDeviceSynchronize());

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int L : {80, 127, 257, 400, 600, 800, 1000, 1200, 1400}) {
    const size_t rows = (size_t)L * L;
    auto timeFn = [&](auto&& fn) {
      CK(cudaMemcpy(ddst, dx, rows * C * sizeof(*dx), cudaMemcpyDeviceToDevice));
      auto run = [&]() {
        if (!fn()) { fprintf(stderr, "Launch declined for L=%d I=%d\n", L, I); exit(1); }
      };
      for (int w = 0; w < 3; ++w) run();
      CK(cudaDeviceSynchronize());
      std::vector<float> ms;
      for (int it = 0; it < 9; ++it) {
        CK(cudaEventRecord(e0));
        run();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t = 0.f; CK(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
      }
      std::sort(ms.begin(), ms.end());
      return ms[ms.size() / 2];
    };
    auto glu = [&]() { return glu256_80::launch(reinterpret_cast<const float*>(dx),
        reinterpret_cast<float*>(ddst), dS, dO, gPack, rows, I, 0); };
    auto mx = [&]() { return mx8w12::launch1P(reinterpret_cast<const float*>(dx),
        reinterpret_cast<float*>(ddst), dS, dO, w1_8, sf1, w2_8, sf2, rows, C, I, dovf, 0); };
    const float tG1 = timeFn(glu), tM1 = timeFn(mx);
    const float tM2 = timeFn(mx), tG2 = timeFn(glu);
    unsigned ovf = 0;
    CK(cudaMemcpy(&ovf, dovf, sizeof(ovf), cudaMemcpyDeviceToHost));
    if (ovf) { fprintf(stderr, "MX overflow for L=%d I=%d\n", L, I); exit(1); }
    const float tG = 0.5f * (tG1 + tG2), tM = 0.5f * (tM1 + tM2);
    printf("%-6d | %10.4f | %10.4f | %7.3fx\n", L, tG, tM, tG / tM);
  }
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  CK(cudaFree(dx)); CK(cudaFree(ddst)); CK(cudaFree(dS)); CK(cudaFree(dO));
  CK(cudaFree(dW1)); CK(cudaFree(dW2)); CK(cudaFree(dW2b)); CK(cudaFree(gPack));
  CK(cudaFree(w1_8)); CK(cudaFree(sf1)); CK(cudaFree(w2_8)); CK(cudaFree(sf2)); CK(cudaFree(dovf));
}

int main() {
  cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, 0));
  printf("Device: %s (cc %d.%d, SMs=%d, L2=%.1f MiB)\n", p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1048576.0);
  if (!mx8w12::ready() || !glu256_80::ready()) {
    printf("mx8w12 or glu256_80 not ready on this device: SKIP\n");
    return 77;  // conventional skip status
  }
  bool ok = true;
  printf("\n=== Kernel and layout checks ===\n");
  ok &= testCase("one hidden tile",        64, true,   1);
  ok &= testCase("short final block",     128, false, 63);
  ok &= testCase("exact block",           192, true,  64);
  ok &= testCase("two blocks",            192, false, 65);
  for (size_t rows : {size_t(257), size_t(320), size_t(383)}) {
    ok &= testCase("Protenix-2 in-place",  1024, true, rows);
    ok &= testCase("Protenix-2 out-place", 1024, false, rows);
    ok &= testCase("Chai-1 in-place",       512, true, rows);
    ok &= testCase("Chai-1 out-place",      512, false, rows);
  }
  printf("\n=== Non-Finite / Overflow Trap Checks ===\n");
  ok &= testOvfTraps();
  if (!ok) { printf("FAIL\n"); return 1; }
  benchShape("Protenix-2", 1024);
  benchShape("Chai-1", 512);
  printf("\nPASS\n");
  return 0;
}
