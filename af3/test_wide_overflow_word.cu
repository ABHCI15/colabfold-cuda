// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_80 af3/test_wide_overflow_word.cu \
//   af3/src/sparsegrid80_tu.cu af3/src/sparsegrid80_s32_tu.cu -o /tmp/test-wide-overflow-word
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
namespace sg = sparsegrid80;

void check(cudaError_t error) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(1);
  }
}

template<class T> T* allocate(size_t count) {
  T* ptr;
  check(cudaMallocManaged(&ptr, count * sizeof(T)));
  return ptr;
}

template<class T> void run(int n, bool transpose) {
  constexpr int rows = 3, heads = 4, width = heads * sg::D_HEAD, guard = 16;
  const auto count = size_t(rows) * n * width;
  const int stride = (n + sg::BK - 1) / sg::BK * sg::BK;
  auto* input = allocate<half>(4 * count);
  auto* bias = allocate<half>(size_t(heads) * n * stride);
  auto* buffer = allocate<T>(count + 2 * guard);
  auto* meta = allocate<unsigned char>(sg::metaBytesWide(n, rows, heads));
  auto* overflow = allocate<unsigned>(1);
  std::fill_n(input, 4 * count, half(0.f));
  std::fill_n(bias, size_t(heads) * n * stride, half(0.f));
  for (size_t pos = 0; pos < size_t(rows) * n; ++pos)
    std::fill_n(input + pos * 4 * width + 2 * width, width, half(1.f));
  const auto replay = [&](int marked, unsigned flag, size_t prefix) {
    std::fill_n(buffer, count + 2 * guard, T(-8.f));
    T* output = buffer + prefix;
    if (!sg::launchWide<T>(input, bias, stride, output, n, heads, rows, 1.f, transpose,
                           meta, overflow, nullptr)) {
      std::fprintf(stderr, "fixed WIDE declined N=%d\n", n);
      std::exit(1);
    }
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (*overflow != flag) {
      std::fprintf(stderr, "N=%d tr=%d marked=%d flag=%u expected=%u\n",
                   n, int(transpose), marked, *overflow, flag);
      std::exit(1);
    }
    // All live V values are one. Exactly one marked gate can change sigmoid(0) = 1/2.
    for (size_t i = 0; i < count + 2 * guard; ++i) {
      const float value = float(buffer[i]);
      const bool isGuard = i < prefix || i >= prefix + count;
      const bool isMarked = marked >= 0 && i == prefix + size_t(marked);
      if (isMarked ? !std::isnan(value) : value != (isGuard ? -8.f : 0.5f)) {
        std::fprintf(stderr, "N=%d tr=%d marked=%d index=%zu value=%g\n",
                     n, int(transpose), marked, i, value);
        std::exit(1);
      }
    }
  };
  // The last uint4 of head 3 belongs to lane 31 at q % 16 == 7 or 15.
  // N617 and N1537 exercise the first and second row store of that lane.
  const int r = rows - 1, q = n - 2;
  for (int word = 0; word < 8; ++word) {
    const int c = width - 8 + word;
    const int at = (transpose ? q * rows + r : r * n + q) * width + c;
    half& gate = input[((size_t(r) * n + q) * 4 + 3) * width + c];
    gate = half(NAN);
    *overflow = 0;
    replay(at, 1, guard);
    if (word == 7) {
      // The fixed launcher accepts 16-byte alignment. Check both phases modulo 32.
      *overflow = 0;
      replay(at, 1, guard / 2);
    }
    gate = half(0.f);
  }
  replay(-1, 1, guard);
  *overflow = 0;
  replay(-1, 0, guard);
  check(cudaFree(overflow));
  check(cudaFree(meta));
  check(cudaFree(buffer));
  check(cudaFree(bias));
  check(cudaFree(input));
}
}  // namespace

int main() {
  if (!sg::wideReady()) {
    std::fprintf(stderr, "requires fixed WIDE on SM80\n");
    return 1;
  }
  for (int n : {617, 1537}) {
    run<half>(n, false);
    run<__nv_bfloat16>(n, true);
  }
  std::puts("fixed WIDE single-word overflow passed");
}
