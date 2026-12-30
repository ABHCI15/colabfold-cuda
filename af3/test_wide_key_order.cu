// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_80 af3/test_wide_key_order.cu \
//   af3/src/sparsegrid80_tu.cu af3/src/sparsegrid80_s32_tu.cu -o /tmp/test-wide-key-order
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
namespace sg = sparsegrid80;
constexpr int heads = 4, rows = 3, width = heads * sg::D_HEAD, guard = 16;
static_assert(sg::BK == 8);

void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

template<class T> T* allocate(size_t n) {
  T* p;
  check(cudaMallocManaged(&p, n * sizeof(T)));
  return p;
}

// Every query bit contributes to the eight-key rotation. A single flipped
// query bit changes the pattern even when the wrong row is 8 or 16 away.
int biasPhase(int q, int h) {
  return ((q ^ (q >> 3) ^ (q >> 6) ^ (q >> 9)) + h) & 7;
}

template<class T> void test(int n, bool transpose) {
  const size_t words = size_t(rows) * n * width;
  half* input = allocate<half>(4 * words);
  half* bias = allocate<half>(size_t(heads) * n * n);
  T* storage = allocate<T>(words + 2 * guard);
  T* out = storage + guard;
  auto* meta = allocate<unsigned char>(sg::metaBytesWide(n, rows, heads));
  auto* overflow = allocate<unsigned>(1);

  std::fill_n(input, 4 * words, half(0.f));
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < n; ++k)
      for (int c = 0; c < width; ++c)
        input[((size_t(r) * n + k) * 4 + 2) * width + c] = half(float((c & 7) == ((k + r) & 7)));

  // Rotate one high weight through all eight key positions. Every full block
  // has the same pattern, so its physical index and the selector tie order cancel.
  for (int h = 0; h < heads; ++h)
    for (int q = 0; q < n; ++q)
      for (int k = 0; k < n; ++k) {
        const int offset = (k - biasPhase(q, h)) & 7;
        bias[(size_t(h) * n + q) * n + k] = half(offset == 0 ? 0.f : offset >= 6 ? -2.f : -1.f);
      }

  *overflow = 0;
  std::fill_n(storage, words + 2 * guard, T(2.f));
  if (!sg::launchWide<T>(input, bias, n, out, n, heads, rows, 1.f, transpose, meta, overflow, nullptr)) {
    std::fprintf(stderr, "fixed WIDE declined N=%d\n", n);
    std::exit(1);
  }
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  if (*overflow) {
    std::fprintf(stderr, "fixed WIDE overflow at N=%d\n", n);
    std::exit(1);
  }
  for (int i = 0; i < guard; ++i) {
    if (float(storage[i]) != 2.f || float(out[words + i]) != 2.f) {
      std::fprintf(stderr, "output guard changed at N=%d\n", n);
      std::exit(1);
    }
  }
  // Weights in each block are 4,2,2,2,2,2,1,1 and the gate is 1/2.
  // Moving the high weight in just one of 24 blocks changes its channel by at least 1/384.
  for (int r = 0; r < rows; ++r)
    for (int q = 0; q < n; ++q)
      for (int c = 0; c < width; ++c) {
        const int offset = (c - r - biasPhase(q, c / sg::D_HEAD)) & 7;
        const float want = offset == 0 ? 0.125f : offset >= 6 ? 0.03125f : 0.0625f;
        const size_t pos = transpose ? size_t(q) * rows + r : size_t(r) * n + q;
        const float got = float(out[pos * width + c]);
        if (!(std::abs(got - want) <= 1.f / 1024.f)) {
          std::fprintf(stderr, "N=%d tr=%d r=%d q=%d c=%d got=%g expected=%g\n",
                       n, int(transpose), r, q, c, got, want);
          std::exit(1);
        }
      }
  check(cudaFree(overflow));
  check(cudaFree(meta));
  check(cudaFree(storage));
  check(cudaFree(bias));
  check(cudaFree(input));
}
}  // namespace

int main() {
  if (!sg::wideReady()) {
    std::fprintf(stderr, "requires fixed WIDE\n");
    return 1;
  }
  for (int n : {608, 1544}) {
    test<half>(n, false);
    test<__nv_bfloat16>(n, true);
  }
  std::puts("fixed WIDE within-block key order passed");
}
