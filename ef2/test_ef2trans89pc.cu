// Standalone verification test for ef2trans89pc (LF_EF2_TRANS89_PC=1).
// Checks: FP32 reference accuracy across odd/aligned sizes, OOB canaries, subnormal scale guards,
// FP32 subnormal 1e-38 & |w| > 65504 weight packing, finite-input variance overflow -> NaN propagation,
// non-finite/overflow traps, and clean teardown for compute-sanitizer memcheck & racecheck.
#define LF_EF2_TRANS89_PC 1
#include "src/ef2trans89pc.h"
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static float siluRef(float x) { return x / (1.0f + expf(-x)); }

static void testTrans89Pc(size_t P, int I, uint32_t seed) {
  constexpr int C = 256;
  const size_t guard = 256;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.4f);
  std::uniform_real_distribution<float> ud(0.5f, 1.5f);

  std::vector<float> hW1((size_t)C * 2 * I), hW2((size_t)I * C), hSc(C), hOf(C);
  for (size_t i = 0; i < hW1.size(); ++i) hW1[i] = nd(rng) * 0.1f;
  for (size_t i = 0; i < hW2.size(); ++i) hW2[i] = nd(rng) * 0.1f;
  for (int c = 0; c < C; ++c) { hSc[c] = ud(rng); hOf[c] = nd(rng) * 0.1f; }

  std::vector<__nv_bfloat16> hPair(P * C + guard);
  std::vector<float> hPair0(P * C);
  for (size_t i = 0; i < P * C; ++i) { float v = nd(rng); hPair[i] = __float2bfloat16(v); hPair0[i] = __bfloat162float(hPair[i]); }
  const __nv_bfloat16 canary = __float2bfloat16(88.5f);
  for (size_t i = 0; i < guard; ++i) hPair[P * C + i] = canary;

  float *dW1 = nullptr, *dW2 = nullptr; uint8_t *dW1_8 = nullptr, *dW2_8 = nullptr;
  float *dW1Inv = nullptr, *dW2Inv = nullptr, *dSc = nullptr, *dOf = nullptr;
  __nv_bfloat16* dPair = nullptr; unsigned* dOvf = nullptr;
  CK(cudaMalloc(&dW1, hW1.size() * sizeof(float)));
  CK(cudaMalloc(&dW2, hW2.size() * sizeof(float)));
  CK(cudaMalloc(&dW1_8, ef2tr89pc::w1Bytes(I)));
  CK(cudaMalloc(&dW1Inv, ef2tr89pc::w1InvCount(I) * sizeof(float)));
  CK(cudaMalloc(&dW2_8, ef2tr89pc::w2Bytes(I)));
  CK(cudaMalloc(&dW2Inv, ef2tr89pc::w2InvCount() * sizeof(float)));
  CK(cudaMalloc(&dSc, C * sizeof(float)));
  CK(cudaMalloc(&dOf, C * sizeof(float)));
  CK(cudaMalloc(&dPair, (P * C + guard) * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&dOvf, sizeof(unsigned)));

  CK(cudaMemcpy(dW1, hW1.data(), hW1.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2, hW2.data(), hW2.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSc, hSc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dOf, hOf.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPair, hPair.data(), (P * C + guard) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CK(cudaMemset(dOvf, 0, sizeof(unsigned)));

  ef2tr89pc::packWeights(dW1, dW2, dW1_8, dW1Inv, dW2_8, dW2Inv, I, dOvf, 0);
  if (!ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0)) {
    fprintf(stderr, "trans89pc launch failed\n"); exit(1);
  }
  CK(cudaDeviceSynchronize());

  unsigned hOvf = 0;
  CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
  std::vector<__nv_bfloat16> hOut(P * C + guard);
  CK(cudaMemcpy(hOut.data(), dPair, (P * C + guard) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  for (size_t i = 0; i < guard; ++i) {
    if (memcmp(&hOut[P * C + i], &canary, sizeof(canary)) != 0) {
      fprintf(stderr, "trans89pc OOB canary corrupted at P=%zu idx=%zu\n", P, i); exit(1);
    }
  }
  if (hOvf != 0) { fprintf(stderr, "trans89pc unexpected ovf=%u at P=%zu\n", hOvf, P); exit(1); }

  double err2 = 0.0, ref2 = 0.0;
  std::vector<float> h(I);
  for (size_t r = 0; r < P; ++r) {
    double sum = 0.0;
    for (int c = 0; c < C; ++c) sum += hPair0[r * C + c];
    double mean = sum / C, var = 0.0;
    for (int c = 0; c < C; ++c) { double d = hPair0[r * C + c] - mean; var += d * d; }
    float inv = 1.0f / sqrtf((float)(var / C) + 1e-5f);
    float xn[C];
    for (int c = 0; c < C; ++c) xn[c] = ((hPair0[r * C + c] - (float)mean) * inv) * hSc[c] + hOf[c];
    for (int k = 0; k < I; ++k) {
      float a = 0.f, b = 0.f;
      for (int c = 0; c < C; ++c) {
        a += xn[c] * hW1[(size_t)c * 2 * I + k];
        b += xn[c] * hW1[(size_t)c * 2 * I + I + k];
      }
      h[k] = siluRef(a) * b;
    }
    for (int c = 0; c < C; ++c) {
      float acc = 0.f;
      for (int k = 0; k < I; ++k) acc += h[k] * hW2[(size_t)k * C + c];
      float ref = hPair0[r * C + c] + acc;
      float got = __bfloat162float(hOut[r * C + c]);
      double diff = got - ref;
      err2 += diff * diff;
      ref2 += (double)ref * ref;
    }
  }
  double relL2 = sqrt(err2 / ref2);
  printf("trans89pc P=%zu I=%d: relL2=%.5f ovf=%u guard=OK\n", P, I, relL2, hOvf);
  if (relL2 > 0.06) { fprintf(stderr, "trans89pc relL2 too high: %.5f\n", relL2); exit(1); }

  // Subnormal FP32 1e-38f weight & 1e-40f LN scale guard test (must stay finite, ovf=0, non-zero packed W2 inv)
  {
    std::vector<float> tinySc(C, 1e-40f), zeroOf(C, 0.f);
    std::vector<float> tinyW1(hW1.size(), 1e-38f), tinyW2(hW2.size(), 1e-38f);
    CK(cudaMemcpy(dSc, tinySc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dOf, zeroOf.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW1, tinyW1.data(), hW1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW2, tinyW2.data(), hW2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::packWeights(dW1, dW2, dW1_8, dW1Inv, dW2_8, dW2Inv, I, dOvf, 0);
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dPair, P * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> hW2Inv(C);
    CK(cudaMemcpy(hW2Inv.data(), dW2Inv, C * sizeof(float), cudaMemcpyDeviceToHost));
    if (hOvf != 0) { fprintf(stderr, "trans89pc subnormal guard unexpectedly set ovf=%u\n", hOvf); exit(1); }
    for (int c = 0; c < C; ++c) {
      if (!(hW2Inv[c] > 0.f && std::isfinite(hW2Inv[c]))) {
        fprintf(stderr, "trans89pc FP32 subnormal 1e-38 W2 inv invalid at c=%d: %g\n", c, hW2Inv[c]); exit(1);
      }
    }
    for (size_t i = 0; i < P * C; ++i) {
      if (!std::isfinite(__bfloat162float(hOut[i]))) {
        fprintf(stderr, "trans89pc subnormal guard produced non-finite output at idx=%zu\n", i); exit(1);
      }
    }
  }

  // |w| > 65504 FP32 W2 packing test (previously overflowed FP16 Fh() to +Inf and falsely tripped ovf)
  {
    std::vector<float> bigW2 = hW2;
    bigW2[0] = 100000.f;
    bigW2[(size_t)(I - 1) * C + (C - 1)] = -120000.f;
    CK(cudaMemcpy(dSc, hSc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dOf, hOf.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW1, hW1.data(), hW1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW2, bigW2.data(), bigW2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::packWeights(dW1, dW2, dW1_8, dW1Inv, dW2_8, dW2Inv, I, dOvf, 0);
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dPair, P * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> hW2Inv(C);
    CK(cudaMemcpy(hW2Inv.data(), dW2Inv, C * sizeof(float), cudaMemcpyDeviceToHost));
    if (hOvf != 0) { fprintf(stderr, "trans89pc |w|>65504 FP32 W2 unexpectedly set ovf=%u\n", hOvf); exit(1); }
    if (!std::isfinite(hW2Inv[0]) || fabsf(hW2Inv[0] - 100000.f / 448.f) > 1e-2f) {
      fprintf(stderr, "trans89pc |w|>65504 W2 inv[0] mismatch: %g\n", hW2Inv[0]); exit(1);
    }
    if (!std::isfinite(hW2Inv[C - 1]) || fabsf(hW2Inv[C - 1] - 120000.f / 448.f) > 1e-2f) {
      fprintf(stderr, "trans89pc |w|>65504 W2 inv[C-1] mismatch: %g\n", hW2Inv[C - 1]); exit(1);
    }
    for (size_t i = 0; i < P * C; ++i) {
      if (!std::isfinite(__bfloat162float(hOut[i]))) {
        fprintf(stderr, "trans89pc |w|>65504 produced non-finite output at idx=%zu\n", i); exit(1);
      }
    }
    CK(cudaMemcpy(dW2, hW2.data(), hW2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ef2tr89pc::packWeights(dW1, dW2, dW1_8, dW1Inv, dW2_8, dW2Inv, I, nullptr, 0);
  }

  // Finite-input LN variance overflow trap: [+1e20, -1e20, 0, ...] -> qv=+Inf must write NaN (NOT finite of0) AND set ovf=1
  {
    std::vector<__nv_bfloat16> ovfRow(C, __float2bfloat16(0.f));
    ovfRow[0] = __float2bfloat16(1e20f);
    ovfRow[1] = __float2bfloat16(-1e20f);
    CK(cudaMemcpy(dPair, ovfRow.data(), C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hOut.data(), dPair, C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "trans89pc trap(finite qv=+Inf) failed to set ovf\n"); exit(1); }
    for (int c = 0; c < C; ++c) {
      if (!std::isnan(__bfloat162float(hOut[c]))) {
        fprintf(stderr, "trans89pc trap(finite qv=+Inf) wrote non-NaN %g at c=%d\n", __bfloat162float(hOut[c]), c); exit(1);
      }
    }
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }

  // Safety traps: (1) pair tail row NaN, (2) lnScale Inf, (3) W1 NaN, (4) W2 Inf
  {
    __nv_bfloat16 nanBf = __float2bfloat16(NAN);
    CK(cudaMemcpy(dPair + (P - 1) * C + 7, &nanBf, sizeof(nanBf), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "trans89pc trap(pair tail NaN) FAILED\n"); exit(1); }
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }
  {
    float infF = INFINITY;
    CK(cudaMemcpy(dSc + 3, &infF, sizeof(infF), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "trans89pc trap(lnScale Inf) FAILED\n"); exit(1); }
    CK(cudaMemcpy(dSc, hSc.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }
  {
    float nanF = NAN;
    CK(cudaMemcpy(dW1 + 5, &nanF, sizeof(nanF), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::packWeights(dW1, dW2, dW1_8, dW1Inv, dW2_8, dW2Inv, I, nullptr, 0);
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "trans89pc trap(W1 NaN via poisoned inv) FAILED\n"); exit(1); }
    CK(cudaMemcpy(dW1, hW1.data(), hW1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair, hPair.data(), P * C * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }
  {
    float infF = INFINITY;
    CK(cudaMemcpy(dW2 + 9, &infF, sizeof(infF), cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf, 0, sizeof(unsigned)));
    ef2tr89pc::packWeights(dW1, dW2, dW1_8, dW1Inv, dW2_8, dW2Inv, I, nullptr, 0);
    ef2tr89pc::launch(dPair, dSc, dOf, dW1_8, dW1Inv, dW2_8, dW2Inv, P, I, dOvf, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&hOvf, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (!hOvf) { fprintf(stderr, "trans89pc trap(W2 Inf via poisoned inv) FAILED\n"); exit(1); }
  }

  CK(cudaFree(dW1)); CK(cudaFree(dW2)); CK(cudaFree(dW1_8)); CK(cudaFree(dW1Inv));
  CK(cudaFree(dW2_8)); CK(cudaFree(dW2Inv)); CK(cudaFree(dSc)); CK(cudaFree(dOf));
  CK(cudaFree(dPair)); CK(cudaFree(dOvf));
}

int main() {
  if (!ef2tr89pc::ready()) { fprintf(stderr, "ef2tr89pc::ready() returned false!\n"); return 1; }
  printf("ef2tr89pc::ready() probe PASSED on sm_89\n");

  testTrans89Pc(1,   64,   201);
  testTrans89Pc(17,  128,  202);
  testTrans89Pc(64,  1024, 203);
  testTrans89Pc(139, 1024, 204);

  printf("ALL ef2trans89pc unit & trap tests PASSED!\n");
  return 0;
}
