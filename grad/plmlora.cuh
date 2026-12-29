// LoRA on one projection, or on slices of a packed projection (Q/K/V or gate/up).
// Each slice has its own A and B, in the (out, in) layout of a PEFT adapter.
#pragma once
#include "ops.cuh"

namespace grad::plm {

#ifndef GRAD_F64
// BF16 inputs, float accumulator and output. Shared with the frozen linear.
inline void product(cublasOperation_t a, cublasOperation_t b, int M, int N, int K,
                    const bf* x, int ldx, const bf* y, int ldy, real* out, float beta = 0) {
  const float one = 1;
  GB(cublasGemmEx(BLAS, a, b, M, N, K, &one, x, CUDA_R_16BF, ldx, y, CUDA_R_16BF, ldy,
                   &beta, out, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#endif

struct Lora {
  Param a, b;                          // [count, rank, K], [count, width, rank]
  int rank = 0, width = 0, count = 0;
  int start = 0, stride = 0;           // output columns, e.g. 0 and 2 C for Q and V
  real scale = 1;
  float dropout = 0;
  unsigned id = 0;
  std::vector<std::string> names;

  // A packed linear has at most three equal slices, so any ordered subset has a constant stride.
  void add(const std::string& name, int col, int n, int K) {
    if (!count) { start = col; width = stride = n; }
    if (count == 1) stride = col - start;
    ++count;
    a.n += (size_t)rank * K;
    b.n += (size_t)rank * n;
    names.push_back(name);
  }
  // Fold B A into the original float32 matrices only on export, after training and checkpointing.
  void merge(Linear& l) const {
    for (int i = 0; i < count; ++i) {
      const real one = 1;
      GB(xgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, l.K, width, rank, &scale, a.w + i * rank * l.K, l.K,
               b.w + i * rank * width, rank, &one, l.w.w + (size_t)(start + i * stride) * l.K, l.K));
    }
  }
};

// Save only the small intermediate Z = X A^T. For multiple adapters on the same
// input, fuse A into one projection and batch the strided products with B.
// With dropout each adapter sees an independent mask and gets its own input product.
struct LoraSave {
  real* z = nullptr;
  unsigned long long seed = 0;

  template<class T>
  const T* masked(const T* x, const unsigned char* keep, int rows, int K, float rate) const {
    if (!keep || !rows || !K) return x;
    const size_t n = (size_t)rows * K;
#ifndef GRAD_F64
    if constexpr (sizeof(T) == 2) {
      bf* dst = bfGet(n);
      if (K % 8 == 0 && !(((uintptr_t)x | (uintptr_t)dst) & 15) && !((uintptr_t)keep & 7))
        dropCopyBf8K<<<blocks(n / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(x),
            reinterpret_cast<uint4*>(dst), keep, 1, rows, K, true, rate);
      else
        dropCopyBfK<<<blocks(n), 256, 0, STREAM>>>(x, dst, keep, 1, rows, K, true, rate);
      return dst;
    } else
#endif
    {
      real* dst = ARENA.get(n);
      GK(cudaMemcpyAsync(dst, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      dropK<<<blocks(n), 256, 0, STREAM>>>(dst, keep, 1, rows, K, true, rate);
      return dst;
    }
  }

  // The BF16 path reuses the rounded input of the base projection for both products.
  template<class T>
  static void project(bool backward, const T* x, const real* w, real* out, int rows, int K, int R) {
#ifndef GRAD_F64
    if constexpr (sizeof(T) == 2) {
      if (backward)
        product(CUBLAS_OP_N, CUBLAS_OP_T, K, R, rows, x, K, toBf(w, (size_t)rows * R), R, out, 1);
      else
        product(CUBLAS_OP_T, CUBLAS_OP_N, R, rows, K, toBf(w, (size_t)K * R), K, x, K, out);
    } else
#endif
    {
      if (backward) mmAT(w, x, out, rows, R, K);
      else mmBT(x, w, out, rows, R, K);
    }
  }

  template<class T>
  void forward(const Lora& l, const T* x, real* y, int rows, int K, int N, unsigned long long draw) {
    seed = l.dropout ? draw : 0;      // zero at evaluation
    const int r = l.rank, R = seed ? r : r * l.count;
    const int step = seed ? rows * r : r;
    for (int i = 0; i < (seed ? l.count : 1); ++i) {
      Scratch scratch;
      const auto* keep = seed ? dropTable(1, rows, K, true, l.dropout, dropMix(seed ^ (l.id + i))) : nullptr;
      project(false, masked(x, keep, rows, K, l.dropout), l.a.w + i * r * K, z + i * step, rows, K, R);
    }
    const real one = 1;
    GB(xgemmB(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, l.width, rows, r, &l.scale, l.b.w, r, r * l.width,
              z, R, step, &one, y + l.start, N, l.stride, l.count));
  }

  template<class T>
  void backward(const Lora& l, const T* x, const real* dy, real* dx, int rows, int K, int N) const {
    Scratch scratch;
    const int r = l.rank, R = seed ? r : r * l.count;
    const int step = seed ? rows * r : r;
    const real one = 1, zero = 0;
    real* dz = ARENA.get((size_t)rows * r * l.count);
    GB(xgemmB(BLAS, CUBLAS_OP_N, CUBLAS_OP_T, r, l.width, rows, &l.scale, z, R, step, dy + l.start,
              N, l.stride, &one, l.b.g, r, r * l.width, l.count));
    GB(xgemmB(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, r, rows, l.width, &l.scale, l.b.w, r, r * l.width,
              dy + l.start, N, l.stride, &zero, dz, R, step, l.count));
    for (int i = 0; i < (seed ? l.count : 1); ++i) {
      Scratch part;
      const auto* keep = seed ? dropTable(1, rows, K, true, l.dropout, dropMix(seed ^ (l.id + i))) : nullptr;
      project(true, masked(x, keep, rows, K, l.dropout), dz + i * step, l.a.g + i * r * K, rows, K, R);
      real* d = seed ? ARENA.get((size_t)rows * K) : dx;
      mm(dz + i * step, l.a.w + i * r * K, d, rows, R, K, seed ? 0 : 1);
      if (seed) residAdd(dx, {dx, keep, true, l.dropout}, d, 1, rows, K);
    }
  }
};

}  // namespace grad::plm
