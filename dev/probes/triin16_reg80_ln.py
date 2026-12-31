"""Emit a standalone comparison of the actual #1901 LayerNorm and both baseline kernels.

From the repository root on an A100, with a matching CUDA toolkit:
  python3 dev/probes/triin16_reg80_ln.py > /tmp/reg80-ln.cu
  nvcc -std=c++17 -arch=sm_80 --use_fast_math -Iaf3/src /tmp/reg80-ln.cu -o /tmp/reg80-ln
  /tmp/reg80-ln
Repeat with -DLF_PAIR_FP16=1 for the other input format. No weights or model driver.
"""
from pathlib import Path

src = Path(__file__).resolve().parents[2] / 'af3' / 'src'


def section(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a)]


def kernel(path, name):
    text = (src / path).read_text()
    start = text.rindex('\ntemplate <', 0, text.index('\n' + name + '('))
    return text[start:text.index('\n}\n#else\n;\n#endif', start)] + '\n}\n#else\n;\n#endif\n'


print(r'''
#include "pair16.h"
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <type_traits>

#define LF_OWN(part) 1
template<class T>
__device__ __forceinline__ float pairLd(const float* p, size_t i) {
  return p1f(reinterpret_cast<const T*>(p)[i]);
}
__device__ __forceinline__ float2 ld2f(const P16* p) {
  return p2f(*reinterpret_cast<const P162*>(p));
}
''')
print(kernel('triingemm.cuh', 'lnPlaneK'))
print(kernel('widegemm80.cuh', 'lnPlaneRectK'))
fused = (src / 'triin16_reg80_tu.cu').read_text()
print(section(fused, '#if LF_PAIR_FP16\n__device__', '#endif  // __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890'))
print(r'''
template<int C>
__global__ void fusedRows(const P16* x, const float* scales, const float* offsets,
                          half* out, int n, int np) {
  __shared__ __align__(16) half scratch[16 * C];
  const int lane = threadIdx.x;
  const unsigned first = blockIdx.x * 16u;
  const GridRow0 start = makeGridRow0(first, np);
  lnWarp16Pair<C>(x, scales, offsets, scratch, lane, [&](int r) -> size_t {
    unsigned i, j;
    gridRowIJ(start, r, np, i, j);
    return i < n && j < n ? (size_t)i * n + j : ~(size_t)0;
  });
  __syncwarp();
  for (int k = lane; k < 16 * C; k += 32) {
    const int r = k / C, c = k % C;
    out[first * C + k] = scratch[(c >> 5) * 512 + sw32(r, c & 31)];
  }
}

#define GPU(op) do { cudaError_t err = (op); if (err != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(err)); exit(2); } } while (0)

static unsigned bits(half value) {
  uint16_t word;
  static_assert(sizeof(word) == sizeof(value));
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

template<int C>
static int compare(int n) {
  constexpr int np = 16, rows = np * np;
  P16* x;
  half *ref, *got;
  float *sc, *of;
  GPU(cudaMallocManaged(&x, n * n * C * sizeof(P16)));
  GPU(cudaMallocManaged(&ref, rows * C * sizeof(half)));
  GPU(cudaMallocManaged(&got, rows * C * sizeof(half)));
  GPU(cudaMallocManaged(&sc, C * sizeof(float)));
  GPU(cudaMallocManaged(&of, C * sizeof(float)));
  for (int c = 0; c < C; ++c) {
    // Magnify the mean of row zero enough to survive the half store in channel 5.
    sc[c] = c == 5 ? 32768.f : (c % 7 + 1) * 0.25f;
    of[c] = c == 5 ? 0.f : (c % 13 - 6) * 0.125f;
  }
  for (int r = 0; r < n * n; ++r) {
    for (int c = 0; c < C; ++c) {
      float v = ((r * 31 + c * 17 + r * c * 5) % 251 - 125) / 32.f;
      if (r == 0) v = c == 0 ? 4096.f : c == 64 ? 0x1p-12f : c == 128 ? -4096.f : 0.f;
      if (r == 1) v = -2.f;
      if (r == 2) v = c == C - 1 ? 1.f : 0.f;
      x[r * C + c] = f1p(v);
    }
  }
  GPU(cudaMemset(ref, 0x55, rows * C * sizeof(half)));
  GPU(cudaMemset(got, 0xaa, rows * C * sizeof(half)));
  if constexpr (C == 448) {
    lnPlaneRectK<C, P16, false><<<rows / 8, 256>>>(x, ref, n, np, sc, of, 0, rows, 0, 0, 0);
  } else {
    lnPlaneK<C, P16, false><<<rows / 8, 256>>>(reinterpret_cast<const float*>(x), ref, n, np, sc, of);
  }
  GPU(cudaGetLastError());
  fusedRows<C><<<rows / 16, 32>>>(x, sc, of, got, n, np);
  GPU(cudaGetLastError());
  GPU(cudaDeviceSynchronize());
  int bad = 0;
  for (int i = 0; i < rows * C; ++i) {
    const unsigned a = bits(ref[i]), b = bits(got[i]);
    if (a != b && bad++ < 3)
      fprintf(stderr, "C=%d n=%d row=%d channel=%d ref=%04x got=%04x\n", C, n, i/C, i%C, a, b);
  }
  printf("C=%d n=%d FP16=%d differences=%d/%d first mean marker=%g\n",
         C, n, LF_PAIR_FP16, bad, rows*C, (double)__half2float(ref[5]));
  GPU(cudaFree(of)); GPU(cudaFree(sc)); GPU(cudaFree(got)); GPU(cudaFree(ref)); GPU(cudaFree(x));
  return bad;
}

int main() {
  int bad = 0;
  for (int n : {13, 16}) {
    bad += compare<384>(n);
    bad += compare<448>(n);
    bad += compare<512>(n);
  }
  return bad ? 1 : 0;
}
''')
