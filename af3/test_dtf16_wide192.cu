// Standalone raw-tensor parity + negative-contract harness for dtf16_12 wide-192 tiles
// (96x192 ST=2 2-CTA and 128x192 ST=2 1-CTA) vs cublasGemmEx(CUBLAS_COMPUTE_32F).
// Build & run (sm_120a, >=170 SMs):
//   nvcc -O3 -arch=sm_120a -DLF_DT_F16_WIDE192_SM12=1 -Iaf3/src af3/test_dtf16_wide192.cu af3/src/dtf16_12_tu.cu -lcublas -o /tmp/test_dtf16_wide192
//   /tmp/test_dtf16_wide192
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include "dtf16_12.h"

int main() {
  if (!dtf16_12::ready()) { fprintf(stderr, "dtf16_12::ready() failed\n"); return 1; }
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.f, 0.5f);
  cublasHandle_t H;
  if (cublasCreate(&H) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }

  struct Case { int M, N, K, ldy; float alpha; };
  const Case cases[] = {
    {3969, 1536, 768, 3072, 1.f},
    {4000, 1536, 768, 3072, 1.f},
    {4001, 1536, 768, 3072, 2.f},
    {4512, 1536, 768, 3072, 1.f},
    {4513, 1536, 768, 3072, 1.f},
    {5000, 1536, 768, 3072, 1.f},
    {5003, 1536, 768, 3072, 0.5f},
    {6015, 1536, 768, 3072, 1.f},
    {6016, 1536, 768, 3072, 1.f},
    {4000, 1536, 768, 1536, 1.f},
    {4000, 2304, 768, 2304, 1.f},
    {5400, 1152, 768, 1152, 1.f},
    {8064,  768, 768,  768, 1.f},
  };
  int fail = 0;
  for (const auto& c : cases) {
    std::vector<half> hX((size_t)c.M * c.K), hW((size_t)c.K * c.ldy), hWt((size_t)c.N * c.K);
    for (auto& v : hX) v = __float2half(dist(rng));
    for (auto& v : hW) v = __float2half(dist(rng));
    for (int n = 0; n < c.N; ++n)
      for (int k = 0; k < c.K; ++k)
        hWt[(size_t)n * c.K + k] = hW[(size_t)k * c.ldy + n];
    half *X = nullptr, *W = nullptr, *Wt = nullptr, *Y1 = nullptr, *Y2 = nullptr;
    const size_t yElems = (size_t)c.M * c.ldy;
    cudaMalloc(&X, hX.size() * 2); cudaMalloc(&W, hW.size() * 2); cudaMalloc(&Wt, hWt.size() * 2);
    cudaMalloc(&Y1, yElems * 2); cudaMalloc(&Y2, yElems * 2);
    cudaMemcpy(X, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(W, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(Wt, hWt.data(), hWt.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(Y1, 0x5A, yElems * 2);
    cudaMemset(Y2, 0x5A, yElems * 2);

    const float zero = 0.f;
    const cublasStatus_t cs = cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, c.N, c.M, c.K, &c.alpha, W, CUDA_R_16F, c.ldy,
                                           X, CUDA_R_16F, c.K, &zero, Y1, CUDA_R_16F, c.ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    const bool ok = (cs == CUBLAS_STATUS_SUCCESS) && dtf16_12::launchGemm(X, Wt, Y2, c.M, c.N, c.K, c.ldy, c.alpha, 0);
    cudaDeviceSynchronize();
    if (!ok || cudaGetLastError() != cudaSuccess) {
      printf("FAIL launch M=%d N=%d\n", c.M, c.N); ++fail;
    } else {
      std::vector<half> r1(yElems), r2(yElems);
      cudaMemcpy(r1.data(), Y1, yElems * 2, cudaMemcpyDeviceToHost);
      cudaMemcpy(r2.data(), Y2, yElems * 2, cudaMemcpyDeviceToHost);
      float maxAbs = 0.f, maxRel = 0.f;
      int oobDiff = 0;
      for (int m = 0; m < c.M; ++m) {
        for (int n = 0; n < c.N; ++n) {
          const float a = __half2float(r1[(size_t)m * c.ldy + n]);
          const float b = __half2float(r2[(size_t)m * c.ldy + n]);
          const float d = fabsf(a - b);
          if (d > maxAbs) maxAbs = d;
          const float rel = d / fmaxf(fabsf(a), 1.f);
          if (rel > maxRel) maxRel = rel;
        }
        for (int n = c.N; n < c.ldy; ++n) {
          uint16_t a = 0, b = 0;
          memcpy(&a, &r1[(size_t)m * c.ldy + n], 2);
          memcpy(&b, &r2[(size_t)m * c.ldy + n], 2);
          if (a != b) ++oobDiff;
        }
      }
      const bool pass = (maxAbs <= 0.032f && maxRel <= 0.002f && oobDiff == 0);
      printf("%s M=%4d N=%4d K=%3d ldy=%4d a=%.1f : maxAbs=%.5f maxRel=%.6f oob=%d\n",
             pass ? "PASS" : "FAIL", c.M, c.N, c.K, c.ldy, c.alpha, maxAbs, maxRel, oobDiff);
      if (!pass) ++fail;
    }
    cudaFree(X); cudaFree(W); cudaFree(Wt); cudaFree(Y1); cudaFree(Y2);
  }

  // Negative alignment/contract checks
  half* buf = nullptr;
  cudaMalloc(&buf, 4096);
  const bool neg1 = !dtf16_12::launchGemm(buf + 1, buf, buf, 4000, 1536, 768, 3072, 1.f, 0);
  const bool neg2 = !dtf16_12::launchGemm(buf, buf, buf, 4000, 1536, 768, 1535, 1.f, 0);
  const bool neg3 = !dtf16_12::launchGemm(buf, buf, buf, 4000, 1536, 767, 3072, 1.f, 0);
  printf("NEG: align=%d ldy=%d k=%d\n", neg1, neg2, neg3);
  if (!neg1 || !neg2 || !neg3) ++fail;
  cudaFree(buf);
  cublasDestroy(H);
  return fail ? 1 : 0;
}
