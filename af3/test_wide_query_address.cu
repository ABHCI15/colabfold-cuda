// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_80 af3/test_wide_query_address.cu \
//   af3/src/sparsegrid80_tu.cu af3/src/sparsegrid80_s32_tu.cu -o /tmp/test-wide-query-address
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {
namespace sg = sparsegrid80;
constexpr int rows = 3, heads = 4, width = heads * sg::D_HEAD, guard = 16;
static_assert(sg::D_HEAD == 32 && sg::BK == 8);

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
  const int stride = (n + sg::BK - 1) / sg::BK * sg::BK;
  const size_t words = size_t(rows) * n * width;
  half* input = allocate<half>(4 * words);
  half* bias = allocate<half>(size_t(heads) * n * stride);
  std::fill_n(bias, size_t(heads) * n * stride, half(0.f));
  T* buffer = allocate<T>(words + 2 * guard);
  T* out = buffer + guard;
  auto* meta = allocate<unsigned char>(sg::metaBytesWide(n, rows, heads));
  auto* overflow = allocate<unsigned>(1);

  // Three base-32 digits identify every (row, query, head) in these shapes.
  // A digit selects one Q channel. Two overlapping 3-bit slices identify that
  // channel using the eight possible key positions within every full block.
  // In two more forwards each 16-byte Q fragment encodes its own index and
  // one byte of the position ID. The four signed tags cancel in a correct
  // read. Substituting one other fragment breaks the even/odd key tie.
  for (int digit = 0; digit < 5; ++digit) {
    const bool fragmentTag = digit >= 3;
    for (int shift = 0; shift <= (fragmentTag ? 0 : 2); shift += 2) {
      std::fill_n(input, 4 * words, half(0.f));
      for (int pos = 0; pos < rows * n; ++pos) {
        for (int h = 0; h < heads; ++h) {
          half* q = input + size_t(pos) * 4 * width + h * sg::D_HEAD;
          const int key = (pos % n) & 7;
          if (fragmentTag) {
            const int tag = ((pos * heads + h) >> (8 * (digit - 3))) & 255;
            // Zero K in the partial block to give it zero rounded weight.
            const bool fullBlock = pos % n < n - n % sg::BK;
            for (int frag = 0; frag < 4; ++frag) {
              const int d = frag * 8;
              // Both the tag and the fragment offsets sum to zero under +--+.
              const int sign = frag == 0 || frag == 3 ? 1 : -1;
              q[d] = half(float(tag + 256 * frag));
              q[d + 1] = half(8.f);
              if (fullBlock) {
                q[width + d] = half(float((key & 1) ? sign : -sign));
                q[width + d + 1] = half(1.f);
              }
            }
            for (int d = 0; d < sg::D_HEAD; ++d)
              q[2 * width + d] = half(float((d & 1) == (key & 1)));
            continue;
          }
          const int channel = ((pos * heads + h) >> (5 * digit)) & 31;
          q[channel] = half(32.f);
          for (int d = 0; d < sg::D_HEAD; ++d) {
            q[width + d] = half(float(((d >> shift) & 7) == key));
            q[2 * width + d] = half(float((d & 7) == key));
          }
        }
      }
      // Winning keys score 32. The fixed half exponent path rounds the
      // zero-score keys' weights to zero, including a suppressed tail.
      *overflow = 0;
      std::fill_n(buffer, words + 2 * guard, T(-3.f));
      // ln(2) makes the kernel's half(scale * log2(e)) exactly one for the signed tags.
      const float scale = fragmentTag ? 0.6931471805599453f : 1.f;
      if (!sg::launchWide<T>(input, bias, stride, out, n, heads, rows, scale, transpose,
                             meta, overflow, nullptr)) {
        std::fprintf(stderr, "fixed WIDE declined N=%d\n", n);
        std::exit(1);
      }
      check(cudaGetLastError());
      check(cudaDeviceSynchronize());
      if (*overflow != 0) {
        std::fprintf(stderr, "overflow N=%d digit=%d shift=%d\n", n, digit, shift);
        std::exit(1);
      }
      for (int i = 0; i < guard; ++i) {
        if (float(buffer[i]) != -3.f || float(out[words + i]) != -3.f) {
          std::fprintf(stderr, "output guard changed N=%d\n", n);
          std::exit(1);
        }
      }
      for (int r = 0; r < rows; ++r) {
        for (int q = 0; q < n; ++q) {
          const size_t pos = transpose ? size_t(q) * rows + r : size_t(r) * n + q;
          for (int c = 0; c < width; ++c) {
            const int id = (r * n + q) * heads + c / sg::D_HEAD;
            const int winner = (id >> (5 * digit + shift)) & 7;
            // Two equal key-parity classes in the fragment passes. All gates are zero.
            const float want = fragmentTag ? 0.25f : ((c & 7) == winner ? 0.5f : 0.f);
            const float got = float(out[pos * width + c]);
            if (got != want) {
              std::fprintf(stderr, "N=%d tr=%d digit=%d shift=%d r=%d q=%d c=%d got=%g want=%g\n",
                           n, int(transpose), digit, shift, r, q, c, got, want);
              std::exit(1);
            }
          }
        }
      }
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
    std::fprintf(stderr, "requires fixed WIDE on SM80\n");
    return 1;
  }
  for (int n : {633, 1537}) {
    test<half>(n, false);
    test<__nv_bfloat16>(n, true);
  }
  std::puts("fixed WIDE query addresses passed");
}
