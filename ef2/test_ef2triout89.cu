// Standalone verification test for ef2triout89 (LF_EF2_TRIOUT89=1).
// Checks: FP32 reference accuracy across odd/aligned sizes, OOB canaries, subnormal scale guards,
// FP32 subnormal 1e-38 & |w| > 65504 weight packing, finite-input variance overflow -> NaN propagation,
// non-finite/overflow traps, and clean teardown for compute-sanitizer memcheck & racecheck.
#define LF_EF2_TRIOUT89 1
#include "src/ef2triout89.h"
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static float sigmRef(float x) { return 1.0f / (1.0f + expf(-x)); }

static void testTriOut(int L, uint32_t seed) {
  constexpr int C = 256;
  const int Lp = (L + 15) / 16 * 16;
  const size_t plane = (size_t)Lp * Lp;
  const size_t pairs = (size_t)L * L;
  const size_t guard = 256;

  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::uniform_real_distribution<float> ud(0.5f, 1.5f);

  std::vector<float> hWout(C * C), hSc(C), hOf(C);
  for (int i = 0; i < C * C; ++i) hWout[i] = nd(rng) * 0.1f;
  for (int c = 0; c < C; ++c) { hSc[c] = ud(rng); hOf[c] = nd(rng) * 0.1f; }

  std::vector<__nv_bfloat16> hProd((size_t)C * plane), hPair(pairs * C + guard);
  std::vector<float> hProdF((size_t)C * plane), hPair0(pairs * C);
  std::vector<__nv_fp8_e4m3> hT2(plane * C);
  for (size_t i = 0; i < (size_t)C * plane; ++i) { float v = nd(rng); hProd[i] = __float2bfloat16(v); hProdF[i] = __bfloat162float(hProd[i]); }
  for (size_t i = 0; i < plane * C; ++i) { hT2[i] = __nv_fp8_e4m3(nd(rng)); }
  for (size_t i = 0; i < pairs * C; ++i) { float v = nd(rng); hPair[i] = __float2bfloat16(v); hPair0[i] = __bfloat162float(hPair[i]); }
  const __nv_bfloat16 canary = __float2bfloat16(77.5f);
  for (size_t i = 0; i < guard; ++i) hPair[pairs * C + i] = canary;

  float *dWout = nullptr, *dColInv = nullptr, *dSc = nullptr, *dOf = nullptr;
  uint8_t* dW8 = nullptr;
  __nv_bfloat16 *dProd = nullptr, *dPair = nullptr; __nv_fp8_e4m3* dT2 = nullptr; unsigned* dOvf = nullptr;
  CK(cudaMalloc(&dWout, C * C * sizeof(float)));
  CK(cudaMalloc(&dW8, C * C));
  CK(cudaMalloc(&dColInv, C * sizeof(float)));
  CK(cudaMalloc(&dSc, C * sizeof(float)));
  CK(cudaMalloc(&dOf, C * sizeof(float)));
  CK(cudaMalloc(&dProd, (size_t)C * plane * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&dT2, plane * C));
  CK(cudaMalloc(&dPair, (pairs * C + guard) * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&dOvf, sizeof(unsigned)));

  CK(cudaMemcpy(dWout, hWout.data(), C * C * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSc, hSc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dOf, hOf.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dProd, hProd.data(), (size_t)C * plane * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dT2, hT2.data(), plane * C, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPair, hPair.data(), (pairs * C + guard) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CK(cudaMemset(dOvf, 0, sizeof(unsigned)));

  ef2triout89::packWout(dWout, dW8, dColInv, dOvf, 0);
  ef2triout89::RectDesc rd{};
  if (!ef2triout89::launch(dW8, dColInv, dProd, dSc, dOf, dT2, dPair, L, Lp, rd, dOvf, 0)) {
    fprintf(stderr, "triOut89 launch failed\n"); exit(1);
  }
  CK(cudaDeviceSynchronize());

  unsigned hOvf = 0;
  CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
  std::vector<__nv_bfloat16> hOut(pairs * C + guard);
  CK(cudaMemcpy(hOut.data(), dPair, (pairs * C + guard) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  for (size_t i = 0; i < guard; ++i) {
    if (memcmp(&hOut[pairs * C + i], &canary, sizeof(canary)) != 0) {
      fprintf(stderr, "triOut89 OOB canary corrupted at L=%d idx=%zu\n", L, i); exit(1);
    }
  }
  if (hOvf != 0) { fprintf(stderr, "triOut89 unexpected ovf=%u at L=%d\n", hOvf, L); exit(1); }

  double err2 = 0.0, ref2 = 0.0;
  for (int i = 0; i < L; ++i) {
    for (int j = 0; j < L; ++j) {
      const size_t row = (size_t)i * Lp + j;
      const size_t pe = (size_t)i * L + j;
      double sum = 0.0;
      for (int c = 0; c < C; ++c) sum += hProdF[(size_t)c * plane + row];
      double mean = sum / C, var = 0.0;
      for (int c = 0; c < C; ++c) { double d = hProdF[(size_t)c * plane + row] - mean; var += d * d; }
      float inv = 1.0f / sqrtf((float)(var / C) + 1e-5f);
      float cn[C];
      for (int c = 0; c < C; ++c) cn[c] = ((hProdF[(size_t)c * plane + row] - (float)mean) * inv) * hSc[c] + hOf[c];
      for (int n = 0; n < C; ++n) {
        float acc = 0.f;
        for (int c = 0; c < C; ++c) acc += cn[c] * hWout[c * C + n];
        float g = float(hT2[row * C + n]);
        float ref = hPair0[pe * C + n] + acc * sigmRef(g);
        float got = __bfloat162float(hOut[pe * C + n]);
        double diff = got - ref;
        err2 += diff * diff;
        ref2 += (double)ref * ref;
      }
    }
  }
  double relL2 = sqrt(err2 / ref2);
  printf("triOut89 L=%d (Lp=%d): relL2=%.5f ovf=%u guard=OK\n", L, Lp, relL2, hOvf);
  if (relL2 > 0.04) { fprintf(stderr, "triOut89 relL2 too high: %.5f\n", relL2); exit(1); }

  // Subnormal FP32 1e-38f Wout & 1e-40f cnScale guard test (must stay finite, ovf=0, non-zero colInv)
  {
    std::vector<float> tinySc(C, 1e-40f), zeroOf(C, 0.f);
    std::vector<float> tinyW(C * C, 1e-38f);
    CK(cudaMemcpy(dSc, tinySc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dOf, zeroOf.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWout, tinyW.data(), C * C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), pairs * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2triout89::packWout(dWout, dW8, dColInv, dOvf, 0);
    ef2triout89::launch(dW8, dColInv, dProd, dSc, dOf, dT2, dPair, L, Lp, rd, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dPair, pairs * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> hColInv(C);
    CK(cudaMemcpy(hColInv.data(), dColInv, C * sizeof(float), cudaMemcpyDeviceToHost));
    if (hOvf != 0) { fprintf(stderr, "triOut89 subnormal guard unexpectedly set ovf=%u\n", hOvf); exit(1); }
    for (int c = 0; c < C; ++c) {
      if (!(hColInv[c] > 0.f && std::isfinite(hColInv[c]))) {
        fprintf(stderr, "triOut89 FP32 subnormal 1e-38 colInv invalid at c=%d: %g\n", c, hColInv[c]); exit(1);
      }
    }
    for (size_t i = 0; i < pairs * C; ++i) {
      if (!std::isfinite(__bfloat162float(hOut[i]))) {
        fprintf(stderr, "triOut89 subnormal guard produced non-finite output at idx=%zu\n", i); exit(1);
      }
    }
  }

  // |w| > 65504 FP32 Wout packing test (previously overflowed FP16 Fh() to +Inf and falsely tripped ovf)
  {
    std::vector<float> bigW = hWout;
    bigW[0] = 100000.f;
    bigW[(C - 1) * C + (C - 1)] = -120000.f;
    CK(cudaMemcpy(dSc, hSc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dOf, hOf.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWout, bigW.data(), C * C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), pairs * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2triout89::packWout(dWout, dW8, dColInv, dOvf, 0);
    ef2triout89::launch(dW8, dColInv, dProd, dSc, dOf, dT2, dPair, L, Lp, rd, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dPair, pairs * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> hColInv(C);
    CK(cudaMemcpy(hColInv.data(), dColInv, C * sizeof(float), cudaMemcpyDeviceToHost));
    if (hOvf != 0) { fprintf(stderr, "triOut89 |w|>65504 FP32 Wout unexpectedly set ovf=%u\n", hOvf); exit(1); }
    if (!std::isfinite(hColInv[0]) || fabsf(hColInv[0] - 100000.f / 448.f) > 1e-2f) {
      fprintf(stderr, "triOut89 |w|>65504 colInv[0] mismatch: %g\n", hColInv[0]); exit(1);
    }
    if (!std::isfinite(hColInv[C - 1]) || fabsf(hColInv[C - 1] - 120000.f / 448.f) > 1e-2f) {
      fprintf(stderr, "triOut89 |w|>65504 colInv[C-1] mismatch: %g\n", hColInv[C - 1]); exit(1);
    }
    for (size_t i = 0; i < pairs * C; ++i) {
      if (!std::isfinite(__bfloat162float(hOut[i]))) {
        fprintf(stderr, "triOut89 |w|>65504 produced non-finite output at idx=%zu\n", i); exit(1);
      }
    }
    CK(cudaMemcpy(dWout, hWout.data(), C * C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), pairs * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ef2triout89::packWout(dWout, dW8, dColInv, nullptr, 0);
  }

  // Finite-input centerNorm variance overflow trap: prod(row=0) = [+1e20, -1e20, 0, ...] -> var=+Inf must write NaN & ovf=1
  {
    std::vector<__nv_bfloat16> prodOvf = hProd;
    for (int c = 0; c < C; ++c) prodOvf[(size_t)c * plane + 0] = __float2bfloat16(0.f);
    prodOvf[(size_t)0 * plane + 0] = __float2bfloat16(1e20f);
    prodOvf[(size_t)1 * plane + 0] = __float2bfloat16(-1e20f);
    CK(cudaMemcpy(dProd, prodOvf.data(), (size_t)C * plane * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), pairs * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2triout89::launch(dW8, dColInv, dProd, dSc, dOf, dT2, dPair, L, Lp, rd, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dPair, C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "triOut89 trap(finite var=+Inf) failed to set ovf\n"); exit(1); }
    for (int c = 0; c < C; ++c) {
      if (!std::isnan(__bfloat162float(hOut[c]))) {
        fprintf(stderr, "triOut89 trap(finite var=+Inf) wrote non-NaN %g at c=%d\n", __bfloat162float(hOut[c]), c); exit(1);
      }
    }
    CK(cudaMemcpy(dProd, hProd.data(), (size_t)C * plane * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), pairs * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }

  // Safety traps: (1) prod NaN, (2) Wout NaN via poisoned colInv
  {
    __nv_bfloat16 nanBf = __float2bfloat16(NAN);
    CK(cudaMemcpy(dProd, &nanBf, sizeof(nanBf), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2triout89::launch(dW8, dColInv, dProd, dSc, dOf, dT2, dPair, L, Lp, rd, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "triOut89 trap(prod NaN) FAILED\n"); exit(1); }
    CK(cudaMemcpy(dProd, hProd.data(), sizeof(nanBf), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), pairs * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }
  {
    float nanF = NAN;
    CK(cudaMemcpy(dWout, &nanF, sizeof(nanF), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2triout89::packWout(dWout, dW8, dColInv, nullptr, 0);
    ef2triout89::launch(dW8, dColInv, dProd, dSc, dOf, dT2, dPair, L, Lp, rd, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "triOut89 trap(Wout NaN via poisoned colInv) FAILED\n"); exit(1); }
  }

  CK(cudaFree(dWout)); CK(cudaFree(dW8)); CK(cudaFree(dColInv)); CK(cudaFree(dSc)); CK(cudaFree(dOf));
  CK(cudaFree(dProd)); CK(cudaFree(dT2)); CK(cudaFree(dPair)); CK(cudaFree(dOvf));
}

int main() {
  if (!ef2triout89::ready()) { fprintf(stderr, "ef2triout89::ready() returned false!\n"); return 1; }
  printf("ef2triout89::ready() probe PASSED on sm_89\n");

  testTriOut(17, 101);
  testTriOut(32, 102);
  testTriOut(65, 103);

  printf("ALL ef2triout89 unit & trap tests PASSED!\n");
  return 0;
}
