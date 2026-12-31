// Synthetic TN products. No model, job or weights required.
// nvcc -O2 -std=c++17 -arch=sm_120a af3/test_ofold_tri_nv4_batch.cu -lcublasLt -o test_ofold_tri_nv4_batch
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120900
// Supply the host services used by the production plan. This is a single
// translation unit with no other GPU work and no graph capture.
static cudaStream_t STREAM = nullptr;
static bool capturingNow() { return false; }
static std::vector<std::function<void()>> FORGET_HOOKS;
static cudaError_t keptMalloc(uint8_t** p, size_t n) { return cudaMalloc(p, n); }
static cudaError_t lfFree(void* p) { return cudaFree(p); }
static void checked(cudaError_t status, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(status));
    std::exit(1);
  }
}
#define CK(expr) checked((expr), __LINE__)
#define LF_TLS thread_local
#define LF_OFOLD_OWN(part) 1
#include "src/ofold_tri_nv4.cuh"

namespace {
namespace nv = ofo::trinv4;
constexpr int planes = 128;

template <class T> struct Buffer {
  T* p = nullptr;
  explicit Buffer(size_t count) { CK(cudaMalloc(&p, count * sizeof(T))); }
  ~Buffer() { CK(cudaFree(p)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

// E2M1 0x2 represents 1.0. Plane h of the tagged operand has h+1
// nonzero bytes per row. Its dot product with all ones is exactly 2(h+1).
// Unlike a random tolerance check, a half-plane offset is visible for
// every plane after the first. A second pair of cases tags the scale grid.
bool check(int n, bool tagA, bool tagScales) {
  const size_t elems = size_t(n) * n;
  const size_t bytes = elems / 2;
  const size_t sf = nv::sfSize(n, n);
  // Zero guard planes also give a diagnostic result if a library steps
  // through the data in bytes instead of logical elements.
  Buffer<uint8_t> a(2 * planes * bytes), b(2 * planes * bytes);
  Buffer<uint8_t> sa(2 * planes * sf), sb(2 * planes * sf);
  Buffer<__nv_bfloat16> c(planes * elems), one(elems);
  std::vector<uint8_t> tags(2 * planes * bytes);
  std::vector<uint8_t> scalesA(2 * planes * sf), scalesB(2 * planes * sf);
  float expected[planes];
  for (int h = 0; h < planes; ++h) {
    for (int row = 0; row < n; ++row)
      std::fill_n(tags.data() + h * bytes + size_t(row) * (n / 2), h + 1, uint8_t(0x22));
    const bool halfA = tagScales && (h & 1);
    const bool doubleB = tagScales && (h & 2);
    // Positive E4M3 scales 0.5, 1.0, 2.0. All expected results are
    // representable in BF16, including the largest plane.
    std::fill_n(scalesA.data() + h * sf, sf, uint8_t(halfA ? 0x30 : 0x38));
    std::fill_n(scalesB.data() + h * sf, sf, uint8_t(doubleB ? 0x40 : 0x38));
    expected[h] = 2.f * (h + 1) * (halfA ? 0.5f : 1.f) * (doubleB ? 2.f : 1.f);
  }
  CK(cudaMemcpy(tagA ? a.p : b.p, tags.data(), tags.size(), cudaMemcpyHostToDevice));
  uint8_t* other = tagA ? b.p : a.p;
  CK(cudaMemset(other, 0x22, planes * bytes));
  CK(cudaMemset(other + planes * bytes, 0, planes * bytes));
  CK(cudaMemcpy(sa.p, scalesA.data(), scalesA.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sb.p, scalesB.data(), scalesB.size(), cudaMemcpyHostToDevice));
  CK(cudaMemset(c.p, 0, planes * elems * sizeof(*c.p)));
  auto multiply = [&](int h, int count, __nv_bfloat16* dst) {
    const auto status = nv::runGemmStatus(n, n, n, count, a.p + h * bytes, sa.p + h * sf,
                                          b.p + h * bytes, sb.p + h * sf, dst, CUDA_R_16BF);
    if (status != CUBLAS_STATUS_SUCCESS) {
      std::fprintf(stderr, "n=%d h=%d batch=%d cuBLASLt status=%d\n", n, h, count, int(status));
      std::exit(1);
    }
  };
  std::vector<__nv_bfloat16> host(elems);
  auto matches = [&](int h, const __nv_bfloat16* p, const char* kind) {
    CK(cudaMemcpy(host.data(), p, elems * sizeof(*p), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < elems; ++i) {
      const float got = __bfloat162float(host[i]);
      if (got != expected[h]) {
        std::fprintf(stderr, "%s n=%d tag=%c scales=%d h=%d i=%zu got=%g expected=%g\n",
                     kind, n, tagA ? 'A' : 'B', int(tagScales), h, i, got, expected[h]);
        return false;
      }
    }
    return true;
  };
  for (int h : {0, 1, 63, 64, 65, planes - 1}) {
    CK(cudaMemset(one.p, 0, elems * sizeof(*one.p)));
    multiply(h, 1, one.p);
    if (!matches(h, one.p, "single")) return false;
  }
  multiply(0, planes, c.p);
  for (int h = 0; h < planes; ++h)
    if (!matches(h, c.p + h * elems, "batched")) return false;
  return true;
}
}  // namespace

int main() {
  int device = 0;
  CK(cudaGetDevice(&device));
  cudaDeviceProp props{};
  CK(cudaGetDeviceProperties(&props, device));
  if (props.major != 12 || props.minor != 0) {
    std::fprintf(stderr, "SKIP: requires sm_120a\n");
    return 77;
  }
  if (!nv::st().ready()) {
    std::fprintf(stderr, "NV4 gate unavailable on sm_120. Check the sm_120a binary.\n");
    return 1;
  }
  bool ok = true;
  for (int n : {448, 512})
    for (bool tagScales : {false, true})
      for (bool tagA : {true, false})
        ok &= check(n, tagA, tagScales);
  nv::st().forget();
  if (ok) std::puts("NV4 TN: all 128 planes matched for both operands, unit and tagged scales");
  return ok ? 0 : 1;
}
#else
int main() {
  std::fprintf(stderr, "SKIP: requires cuBLAS 12.9 or later\n");
  return 77;
}
#endif
