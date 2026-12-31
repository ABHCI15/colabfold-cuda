// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_80 af3/test_wide_value_gather.cu \
//   af3/src/sparsegrid80_tu.cu af3/src/sparsegrid80_s32_tu.cu -o /tmp/test-wide-value-gather
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
namespace sg = sparsegrid80;
constexpr int rows = 3, heads = 4, width = heads * sg::D_HEAD, guard = 16;

// Each 16-byte V load contains eight halfs. Ternary digits distinguish every
// physical key within that load. A one-count change is visible even in BF16.
constexpr int places[] = {1, 3, 9, 27, 81, 243, 729, 2187};
static_assert(sg::MAX_NK_BLK * sg::BK <= 3 * places[7]);

int placeFor(int row, int channel) {
  return places[(channel + channel / 8 + row) % 8];
}

// A head-specific power of two preserves the FP16 and BF16 key tags.
int valueScale(int channel) {
  return 1 << (channel / sg::D_HEAD);
}

// Each full period of this digit sums to zero. Only the -1 and +1 runs
// in its final partial period contribute to the sum over [0, end).
int digitSumBefore(int end, int place) {
  const int rem = end % (3 * place);
  return std::max(0, rem - 2 * place) - std::min(rem, place);
}

int firstKey(int n, int keep, int head, int query) {
  const int windows = (n - keep) / sg::BK + 1;
  return sg::BK * ((11 * (query / sg::WIDE_QB) + 13 * head) % windows);
}

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

template<class T> T* allocate(size_t count) {
  T* p;
  check(cudaMallocManaged(&p, count * sizeof(T)));
  return p;
}

template<class T> void test(int n, bool transpose) {
  const int keep = sg::wideKKeep(n);
  const size_t words = size_t(rows) * n * width;
  half* input = allocate<half>(4 * words);
  half* bias = allocate<half>(size_t(heads) * n * n);
  T* buffer = allocate<T>(words + 2 * guard);
  auto* meta = allocate<unsigned char>(sg::metaBytesWide(n, rows, heads));
  auto* overflow = allocate<unsigned>(1);

  std::fill_n(input, 4 * words, half(0.f));
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < n; ++k)
      for (int c = 0; c < width; ++c) {
        const int digit = k / placeFor(r, c) % 3 - 1;
        input[((size_t(r) * n + k) * 4 + 2) * width + c] = half(float(valueScale(c) * digit));
      }

  // Exactly one budget of whole blocks wins. Its physical address changes
  // by query tile and head. All selected logits are zero and sigmoid(0) = 1/2.
  std::fill_n(bias, size_t(heads) * n * n, half(-16.f));
  for (int h = 0; h < heads; ++h)
    for (int q = 0; q < n; ++q)
      std::fill_n(bias + (size_t(h) * n + q) * n + firstKey(n, keep, h, q), keep, half(0.f));

  std::fill_n(buffer, words + 2 * guard, T(2.f));
  *overflow = 0;
  T* out = buffer + guard;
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
    if (float(buffer[i]) != 2.f || float(out[words + i]) != 2.f) {
      std::fprintf(stderr, "fixed WIDE output guard changed at N=%d\n", n);
      std::exit(1);
    }
  }

  for (int r = 0; r < rows; ++r)
    for (int q = 0; q < n; ++q)
      for (int c = 0; c < width; ++c) {
        const int start = firstKey(n, keep, c / sg::D_HEAD, q);
        const int place = placeFor(r, c);
        const int sum = digitSumBefore(start + keep, place) - digitSumBefore(start, place);
        const float want = float(T(0.5f * valueScale(c) * sum / keep));
        const size_t pos = transpose ? size_t(q) * rows + r : size_t(r) * n + q;
        const float got = float(out[pos * width + c]);
        if (got != want) {
          std::fprintf(stderr, "N=%d tr=%d row=%d q=%d c=%d got=%g expected=%g\n",
                       n, int(transpose), r, q, c, got, want);
          std::exit(1);
        }
      }

  check(cudaFree(overflow));
  check(cudaFree(meta));
  check(cudaFree(buffer));
  check(cudaFree(bias));
  check(cudaFree(input));
}
}  // namespace

int main() {
  if (!sg::wideReady()) {
    std::fprintf(stderr, "requires fixed WIDE\n");
    return 1;
  }
  for (int n : {1400, 1544}) {
    test<half>(n, false);
    test<__nv_bfloat16>(n, true);
  }
  std::puts("fixed WIDE physical V gather passed");
}
