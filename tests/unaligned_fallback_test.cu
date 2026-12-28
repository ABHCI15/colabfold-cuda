// nvcc -std=c++17 -O2 -arch=sm_86 -Ief2/src -Iaf3/src tests/unaligned_fallback_test.cu -lcublas -lcublasLt -o /tmp/opencode/unaligned_fallback_test && /tmp/opencode/unaligned_fallback_test
// Regression test for quarter-grid elementwise scalar fallbacks (ef2/src/ops.cuh and
// af3/src/elementwise.cuh) when launched with a quarter-size grid and misaligned pointers.
#include "ops.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static float refSwiglu(float a, float b) {
  return (a / (1.f + std::exp(-a))) * b;
}

static float refSigmoid(float x) {
  return 1.f / (1.f + std::exp(-x));
}

template <class TY>
static void testSwiglu(size_t rows, int F, size_t hShift, size_t gShift) {
  const size_t n = rows * (size_t)F;
  std::vector<float> hHost(hShift + rows * 2 * (size_t)F, 0.f);
  for (size_t i = 0; i < rows * 2 * (size_t)F; ++i) {
    hHost[hShift + i] = std::sin(0.13f * (float)(i + 1)) * 1.7f - 0.3f;
  }
  float* hDev = nullptr;
  TY* gDev = nullptr;
  CK(cudaMalloc(&hDev, std::max<size_t>(1, hHost.size()) * sizeof(float)));
  CK(cudaMalloc(&gDev, std::max<size_t>(1, gShift + n) * sizeof(TY)));
  CK(cudaMemcpy(hDev, hHost.data(), hHost.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemset(gDev, 0xA5, std::max<size_t>(1, gShift + n) * sizeof(TY)));

  const size_t gridN = (F & 3) == 0 ? rows * (size_t)(F >> 2) : n;
  swigluK<TY><<<std::max<unsigned>(1u, blocks(gridN)), 256, 0, STREAM>>>(hDev + hShift, gDev + gShift, rows, F);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(STREAM));

  std::vector<TY> gHost(n);
  if (n) CK(cudaMemcpy(gHost.data(), gDev + gShift, n * sizeof(TY), cudaMemcpyDeviceToHost));
  const float tol = std::is_same_v<TY, half> ? 2e-3f : 1e-5f;
  for (size_t r = 0; r < rows; ++r) {
    for (int c = 0; c < F; ++c) {
      const float a = hHost[hShift + r * 2 * (size_t)F + (size_t)c];
      const float b = hHost[hShift + r * 2 * (size_t)F + (size_t)F + (size_t)c];
      const float expected = refSwiglu(a, b);
      float got;
      if constexpr (std::is_same_v<TY, half>) { got = __half2float(gHost[r * (size_t)F + (size_t)c]); }
      else { got = gHost[r * (size_t)F + (size_t)c]; }
      assert(std::isfinite(got));
      if (std::fabs(got - expected) > tol) {
        std::fprintf(stderr, "swigluK mismatch at r=%zu c=%d (F=%d hShift=%zu gShift=%zu): got=%g expected=%g\n",
                     r, c, F, hShift, gShift, got, expected);
        assert(false);
      }
    }
  }
  CK(cudaFree(hDev));
  CK(cudaFree(gDev));
}

static void testElementwiseUnaligned(size_t rows, int C, int ld, size_t shift) {
  const size_t n = rows * (size_t)C;
  const size_t gLen = rows * (size_t)ld;
  const size_t gridN = (C & 3) == 0 ? rows * (size_t)(C >> 2) : n;
  const unsigned gBlocks = std::max<unsigned>(1u, blocks(gridN));

  std::vector<float> yHost(shift + n, 0.f), xHost(shift + n, 0.f), bHost(shift + C, 0.f);
  std::vector<float> outHost(shift + n, 0.f), gateHost(shift + gLen, 0.f);
  std::vector<half> gateHalfHost(shift + gLen, __float2half(0.f));
  for (size_t i = 0; i < n; ++i) {
    yHost[shift + i] = std::cos(0.07f * (float)(i + 1));
    xHost[shift + i] = std::sin(0.11f * (float)(i + 1));
    outHost[shift + i] = std::sin(0.17f * (float)(i + 1)) * 0.8f;
  }
  for (int c = 0; c < C; ++c) bHost[shift + c] = 0.25f * std::cos(0.19f * (float)(c + 1));
  for (size_t i = 0; i < gLen; ++i) {
    float v = std::sin(0.05f * (float)(i + 1)) * 1.3f;
    gateHost[shift + i] = v;
    gateHalfHost[shift + i] = __float2half(v);
  }

  float *yDev = nullptr, *xDev = nullptr, *bDev = nullptr, *outDev = nullptr, *gateDev = nullptr;
  half* gateHalfDev = nullptr;
  CK(cudaMalloc(&yDev, yHost.size() * sizeof(float)));
  CK(cudaMalloc(&xDev, xHost.size() * sizeof(float)));
  CK(cudaMalloc(&bDev, bHost.size() * sizeof(float)));
  CK(cudaMalloc(&outDev, outHost.size() * sizeof(float)));
  CK(cudaMalloc(&gateDev, gateHost.size() * sizeof(float)));
  CK(cudaMalloc(&gateHalfDev, gateHalfHost.size() * sizeof(half)));

  CK(cudaMemcpy(yDev, yHost.data(), yHost.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(xDev, xHost.data(), xHost.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(bDev, bHost.data(), bHost.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(outDev, outHost.data(), outHost.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(gateDev, gateHost.data(), gateHost.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(gateHalfDev, gateHalfHost.data(), gateHalfHost.size() * sizeof(half), cudaMemcpyHostToDevice));

  // addK with quarter grid and unaligned pointers
  addK<<<gBlocks, 256, 0, STREAM>>>(yDev + shift, xDev + shift, n);
  // addBiasK with quarter grid and unaligned pointers
  addBiasK<<<gBlocks, 256, 0, STREAM>>>(yDev + shift, bDev + shift, rows, C);
  // gateMulAddK with quarter grid and unaligned pointers
  gateMulAddK<<<gBlocks, 256, 0, STREAM>>>(yDev + shift, outDev + shift, gateDev + shift, n, nullptr, bDev + shift, C, ld);
  // gateMulAddHK with quarter grid and unaligned pointers
  gateMulAddHK<<<gBlocks, 256, 0, STREAM>>>(yDev + shift, outDev + shift, gateHalfDev + shift, rows, C, ld);
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(STREAM));

  std::vector<float> got(n);
  CK(cudaMemcpy(got.data(), yDev + shift, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (size_t r = 0; r < rows; ++r) {
    for (int c = 0; c < C; ++c) {
      const size_t i = r * (size_t)C + (size_t)c;
      const size_t gi = r * (size_t)ld + (size_t)c;
      float expected = yHost[shift + i] + xHost[shift + i] + bHost[shift + c];
      expected += outHost[shift + i] * refSigmoid(gateHost[shift + gi] + bHost[shift + c]);
      expected += outHost[shift + i] * refSigmoid(__half2float(gateHalfHost[shift + gi]));
      assert(std::isfinite(got[i]));
      if (std::fabs(got[i] - expected) > 1e-4f) {
        std::fprintf(stderr, "elementwise mismatch at r=%zu c=%d: got=%g expected=%g\n", r, c, got[i], expected);
        assert(false);
      }
    }
  }

  CK(cudaFree(yDev));
  CK(cudaFree(xDev));
  CK(cudaFree(bDev));
  CK(cudaFree(outDev));
  CK(cudaFree(gateDev));
  CK(cudaFree(gateHalfDev));
}

int main() {
  // Multi-block quarter grids where elements beyond gridDim.x * blockDim.x were skipped before the fix.
  testSwiglu<float>(37, 256, 0, 0);
  testSwiglu<float>(37, 256, 1, 0);
  testSwiglu<float>(37, 256, 0, 1);
  testSwiglu<float>(37, 256, 3, 2);
  testSwiglu<float>(19, 1024, 1, 1);
  testSwiglu<float>(13, 15, 0, 0);
  testSwiglu<float>(0, 256, 1, 1);

  testSwiglu<half>(37, 256, 0, 0);
  testSwiglu<half>(37, 256, 1, 0);
  testSwiglu<half>(37, 256, 0, 1);
  testSwiglu<half>(19, 1024, 2, 3);
  testSwiglu<half>(13, 15, 0, 1);

  testElementwiseUnaligned(37, 256, 260, 0);
  testElementwiseUnaligned(37, 256, 260, 1);
  testElementwiseUnaligned(19, 384, 384, 3);

  std::puts("unaligned_fallback_test: ok");
  return 0;
}
