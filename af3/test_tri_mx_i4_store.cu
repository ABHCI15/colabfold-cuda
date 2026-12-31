// Odd-stride BF16 stores in the INT4 zero-channel epilogue (#1972, SYNERGY).
// Standalone on sm_80..sm_88. No model weights or quantization inputs.
#include <cstdio>
#include <cstdlib>
#include <vector>
#define LF_TRI_MX_I4 1
#define LF_TRI_MX_I4_M0 1
#define LF_TRI_MX_I4_STANDALONE 1
#include "src/trimul_mx_rhad64_i4.cuh"

static void check(cudaError_t err, int line) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(err));
    std::exit(1);
  }
}
#define OK(x) check((x), __LINE__)

static bool exercise(int n, int stride, int shift) {
  namespace tri = trimul_mx_rhad64_i4;
  constexpr int C = 3;
  constexpr size_t guard = 64;
  const size_t offset = guard + shift;
  const size_t body = size_t(C) * n * stride;
  std::vector<uint16_t> host(offset + body + guard);
  const size_t bytes = host.size() * sizeof(uint16_t);
  __nv_bfloat16* base = nullptr;
  uint8_t* dead = nullptr;
  OK(cudaMalloc(&base, bytes));
  OK(cudaMalloc(&dead, C));
  OK(cudaMemset(base, 0xa5, bytes));
  OK(cudaMemset(dead, 1, C));
  const int tiles = (n + tri::BM - 1) / tri::BM;
  const int kpad = (n + tri::BK - 1) / tri::BK * tri::BK;
  // Every channel exits before the first input access. Pass null inputs to
  // ensure the test cannot silently take the live contraction path.
  tri::triMxI4_128x128_2st_256K<<<dim3(tiles * tiles, C), 256, tri::SMEM_BYTES>>>(
      nullptr, nullptr, nullptr, nullptr, base + offset, nullptr,
      C, n, stride, tiles * tri::BM, kpad, 1.f, dead, nullptr);
  OK(cudaGetLastError());
  OK(cudaMemcpy(host.data(), base, bytes, cudaMemcpyDeviceToHost));
  OK(cudaFree(dead));
  OK(cudaFree(base));
  for (size_t i = 0; i < host.size(); ++i) {
    const bool valid = i >= offset && i < offset + body && (i - offset) % stride < size_t(n);
    const uint16_t expected = valid ? 0 : 0xa5a5;
    if (host[i] != expected) {
      std::fprintf(stderr, "n=%d stride=%d shift=%d element %zu: got %04x expected %04x\n",
                   n, stride, shift, i, unsigned(host[i]), unsigned(expected));
      return false;
    }
  }
  return true;
}

int main() {
  int device = 0;
  cudaDeviceProp prop{};
  OK(cudaGetDevice(&device));
  OK(cudaGetDeviceProperties(&prop, device));
  if (prop.major != 8 || prop.minor >= 9) {
    std::puts("SKIP: need sm_80 through sm_88");
    return 77;
  }
  OK(cudaFuncSetAttribute(trimul_mx_rhad64_i4::triMxI4_128x128_2st_256K,
                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                          int(trimul_mx_rhad64_i4::SMEM_BYTES)));
  if (!exercise(256, 256, 0) || !exercise(257, 257, 0) || !exercise(257, 258, 0) ||
      !exercise(258, 259, 0) || !exercise(258, 258, 1) || !exercise(385, 385, 1)) return 1;
  std::puts("OK: 6 layouts, 3 channels each, zeros and padding exact");
  return 0;
}
