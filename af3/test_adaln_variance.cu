// Ampere AdaLN, on both sides of the variance overflow retry. Build for sm_80 even on Ada because
// the vector kernel has no sm_89 body.
// nvcc -std=c++17 -O1 -lineinfo -arch=sm_80 af3/test_adaln_variance.cu -lcublas -lcublasLt -ldl -o /tmp/test_adaln
// compute-sanitizer --tool racecheck --error-exitcode 1 /tmp/test_adaln
#include <algorithm>
#include "src/trunk.cuh"
#include "src/diffusion.cuh"

int main() {
  constexpr int C = 768, rows = 7, n = rows * C;
  float *act, *sc;
  half *zero, *one, *out;
  int8_t* q;
  CK(cudaMallocManaged(&act, n * sizeof(float)));
  CK(cudaMallocManaged(&sc, rows * sizeof(float)));
  CK(cudaMallocManaged(&zero, n * sizeof(half)));
  CK(cudaMallocManaged(&one, n * sizeof(half)));
  CK(cudaMallocManaged(&out, n * sizeof(half)));
  CK(cudaMallocManaged(&q, n));

  // Move (+x, -x) through the three warps. At 2^63 the sum of squares is 2^127,
  // at 2^64 it overflows. The last row adds two finite 2^127 warp sums,
  // overflowing only across warps and giving a different row scale.
  for (int i = 0; i < n; ++i) {
    zero[i] = __float2half(0.f);
    one[i] = __float2half(1.f);
  }
  for (bool samples : {false, true}) {
    for (int r = 0; r < 6; ++r) {
      const int j = r * C + 256 * (r % 3);
      std::fill_n(act + r * C, C, 0.f);
      act[j] = r < 3 ? 0x1p63f : 0x1p64f;
      act[j + 1] = -act[j];
    }
    std::fill_n(act + 6 * C, C, 0.f);
    for (int j : {0, 256}) {
      act[6 * C + j] = 0x1p63f;
      act[6 * C + j + 1] = -0x1p63f;
    }
    CK(cudaMemset(out, 0xff, n * sizeof(half)));
    CK(cudaMemset(q, 0x80, n));
    CK(cudaMemset(sc, 0, rows * sizeof(float)));
    if (samples)
      gatedAddAdaLnSamples80I8K<true, false, true><<<dim3(1, rows), 96>>>(act, zero, zero, C, one, zero, C,
          q, sc, rows, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out);
    else
      gatedAddAdaLnVec80I8K<true, false, true><<<rows, 96>>>(act, zero, zero, C, one, zero, C,
          q, sc, rows, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < n; ++i) {
      const int r = i / C, c = i % C;
      const bool active = r == 6 ? c < 512 : c / 256 == r % 3;
      const int sign = active ? (c % 256 == 0) - (c % 256 == 1) : 0;
      const float peak = sqrtf(C / (r == 6 ? 4.f : 2.f));
      if (__half2float(out[i]) != sign * __half2float(__float2half(peak)) || q[i] != sign * 127 ||
          !(fabsf(sc[r] * 127.f - peak) < 1e-5f)) {
        fprintf(stderr, "%s row %d channel %d: half %g, int8 %d, scale %g\n",
                samples ? "samples" : "vec", r, i % C, __half2float(out[i]), int(q[i]), sc[r]);
        return 1;
      }
    }
  }
  CK(cudaFree(act)); CK(cudaFree(sc)); CK(cudaFree(zero)); CK(cudaFree(one)); CK(cudaFree(out)); CK(cudaFree(q));
  puts("AdaLN variance outputs passed");
}
