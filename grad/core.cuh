// grad: the shared reverse-mode core every model's TRAINING path is built on - parameters with gradients,
// a per-block activation arena, and the GEMMs a Linear's forward and two backward products need.
//
// Kept apart from every inference port on purpose: nothing under af2, af3, ef2 ... includes this,
// so a forward fold compiles and runs exactly as before. A training graph is its own graph, held to the JAX
// reference's jax.grad (grad/oracle_*.py) and, through that, to the inference port's forward.
//
// Memory: a stack keeps each block's INPUT only and the backward replays one block's forward (with its saves)
// immediately before that block's backward - AF2's own use_remat - so what is held is one block's activations plus
// N block inputs, never N blocks of activations. Arena::reset() between blocks returns the saves.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
#include <nvtx3/nvToolsExt.h>

#ifndef LF_GRAD_GEMM80
#define LF_GRAD_GEMM80 0
#endif

namespace grad {
// grad's relative-position kernels take linear inputs. Refuse an explicit period before
// building their inputs so a comparison against the wrapped forward pass cannot look valid.
template<class ModelType>
inline void requireLinearPositions(const ModelType& model, const char* name) {
  if (model.has("batch.features.cyclicPeriod") || model.has("sbatch.features.cyclicPeriod") ||
      model.has("cyclic_period") || model.has("ofold.cyclic_period")) {
    std::fprintf(stderr, "grad/%s: cyclic chains are unsupported in the gradient relative-position kernels\n", name);
    std::exit(1);
  }
}

// an NVTX range for nsys (nsys stats -r nvtx_gpu_proj_sum): free when no profiler is attached
struct Range { explicit Range(const char* n) { nvtxRangePushA(n); } ~Range() { nvtxRangePop(); } };


// The whole library is written on `real`: float32 for training and for the oracle gates, float64 under
// -DGRAD_F64 for the reference-free gradient check (gradcheck.cuh), where a central difference is exact to ~1e-8.
#ifdef GRAD_F64
typedef double real;
#else
typedef float real;
#endif
// BF16: float32 storage, every float GEMM on the bf16 tensor cores (cuBLAS rounds the operands, float32
// accumulation) and the flash attention on bf16 mma - the precision a bf16 training run computes in. Off by default.
inline bool BF16 = false;
inline cublasStatus_t xgemm(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k,
                            const float* al, const float* A, int la, const float* B, int lb, const float* be, float* C, int lc) {
  if (BF16)
    return cublasGemmEx(h, a, b, m, n, k, al, A, CUDA_R_32F, la, B, CUDA_R_32F, lb, be, C, CUDA_R_32F, lc,
                        CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return cublasSgemm(h, a, b, m, n, k, al, A, la, B, lb, be, C, lc);
}
inline cublasStatus_t xgemm(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k,
                            const double* al, const double* A, int la, const double* B, int lb, const double* be, double* C, int lc) {
  return cublasDgemm(h, a, b, m, n, k, al, A, la, B, lb, be, C, lc);
}
inline cublasStatus_t xgemmB(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const float* al,
                             const float* A, int la, long long sa, const float* B, int lb, long long sb, const float* be,
                             float* C, int lc, long long sc, int count) {
  if (BF16)
    return cublasGemmStridedBatchedEx(h, a, b, m, n, k, al, A, CUDA_R_32F, la, sa, B, CUDA_R_32F, lb, sb, be, C,
                                      CUDA_R_32F, lc, sc, count, CUBLAS_COMPUTE_32F_FAST_16BF,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return cublasSgemmStridedBatched(h, a, b, m, n, k, al, A, la, sa, B, lb, sb, be, C, lc, sc, count);
}
inline cublasStatus_t xgemmB(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const double* al,
                             const double* A, int la, long long sa, const double* B, int lb, long long sb, const double* be,
                             double* C, int lc, long long sc, int count) {
  return cublasDgemmStridedBatched(h, a, b, m, n, k, al, A, la, sa, B, lb, sb, be, C, lc, sc, count);
}

#define GK(x)                                                                                              \
  do {                                                                                                     \
    cudaError_t e_ = (x);                                                                                  \
    if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
  } while (0)
#define GB(x)                                                                                              \
  do {                                                                                                     \
    cublasStatus_t s_ = (x);                                                                               \
    if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s:%d cublas %d\n", __FILE__, __LINE__, (int)s_); exit(1); } \
  } while (0)

inline cudaStream_t STREAM = 0;
// An implicit stream is resolved in the caller's CUDA compilation unit. Give
// the separately compiled BLAS libraries the same stream explicitly.
inline cudaStream_t blasStream() {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
  if (!STREAM) return cudaStreamPerThread;
#endif
  return STREAM;
}
inline cublasHandle_t BLAS = nullptr;
// TF32 in the GEMMs: off for the gates (plain float32 against a float64 reference), on for a training run.
inline bool TF32 = false;

inline void init() {
  if (BLAS) return;
  GB(cublasCreate(&BLAS));
  GB(cublasSetStream(BLAS, blasStream()));
  GB(cublasSetMathMode(BLAS, TF32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
  // the stream-ordered pool keeps what it has handed out (by default it gives it back at every synchronisation, and
  // the next cudaMallocAsync of the same bytes goes to the driver again: 0.9 ms on AF2's block forward)
  int dev; GK(cudaGetDevice(&dev));
  cudaMemPool_t pool; GK(cudaDeviceGetDefaultMemPool(&pool, dev));
  uint64_t keepAll = UINT64_MAX;
  GK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keepAll));
}
inline void setBf16(bool on) { BF16 = on; }
// DETERMINISTIC: every gradient bitwise the same run to run and process to process. The flash backward accumulates dQ
// and the attention-bias gradients in fixed point (an integer sum is the same in any order) where it otherwise uses
// float atomics, and gemmEx takes cuBLASLt's first heuristic algorithm instead of timing its candidates (a timed pick
// can differ between processes, and with it the order of a GEMM's sums). Off by default: the float atomics are faster.
// (Parameter gradients that are float atomics - the LayerNorms' scale and offset, the bias column sums - still differ
// in the last bits; with frozen weights, allocParamFrozen, there are none.)
inline bool DETERMINISTIC = false;
inline void setDeterministic(bool on) { DETERMINISTIC = on; }
inline void setTf32(bool on) {
  TF32 = on;
  if (BLAS) GB(cublasSetMathMode(BLAS, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));
}

inline unsigned blocks(size_t n, int t = 256) { return (unsigned)((n + t - 1) / t); }

// ---------------------------------------------------------------- device memory
// The arena holds one block's saves and scratch; reset() between blocks. Chunks are kept, so after the first
// block nothing is allocated again.
// growable(): one contiguous range of virtual addresses instead, physical memory mapped onto its end as the high-water
// mark rises - a stack that never fragments, so what it holds is its peak. (Chunks fragment: a request larger than a
// chunk's tail skips it, and after a rewind the next pattern of sizes skips others - 13 GB held for a 9.1 GB peak in
// train-of3's 384-token step.) The driver's virtual memory calls come through the runtime's entry points, so nothing
// links libcuda.
struct VmCalls {
  CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  CUresult (*create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  CUresult (*access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
  CUresult (*granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  CUresult (*unmap)(CUdeviceptr, size_t);
  CUresult (*release)(CUmemGenericAllocationHandle);
};
inline const VmCalls& vmCalls() {
  static VmCalls c = [] {
    VmCalls v{};
    auto get = [](const char* name, void** fn) {
      cudaDriverEntryPointQueryResult q;
      GK(cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q));
      if (q != cudaDriverEntryPointSuccess || !*fn) { fprintf(stderr, "the driver has no %s\n", name); exit(1); }
    };
    get("cuMemAddressReserve", (void**)&v.reserve); get("cuMemCreate", (void**)&v.create); get("cuMemMap", (void**)&v.map);
    get("cuMemSetAccess", (void**)&v.access); get("cuMemGetAllocationGranularity", (void**)&v.granularity);
    get("cuMemUnmap", (void**)&v.unmap); get("cuMemRelease", (void**)&v.release);
    return v;
  }();
  return c;
}
#define GV(x)                                                                                              \
  do {                                                                                                     \
    CUresult r_ = (x);                                                                                     \
    if (r_ != CUDA_SUCCESS) { fprintf(stderr, "%s:%d %s (driver %d)\n", __FILE__, __LINE__, r_ == CUDA_ERROR_OUT_OF_MEMORY ? "out of memory" : "virtual memory call failed", (int)r_); exit(1); } \
  } while (0)
struct Arena {
  std::vector<std::pair<char*, size_t>> chunks;
  size_t chunk = 0, at = 0, used = 0, high = 0;
  // growable(): base .. base + reserved addressed, base .. base + mapped backed
  char* base = nullptr;
  size_t reserved = 0, mapped = 0, step = 0;
  // `high` is reset by memPhase() and saved/restored by the chunk planner, so a late read of it can miss an
  // earlier peak: `lifeHigh` is the run's maximum and nothing resets it. Only ever read for reporting.
  size_t lifeHigh = 0;
  CUmemAllocationProp prop{};
  void growable() {
    if (base || !chunks.empty()) { fprintf(stderr, "Arena::growable: the arena is already in use\n"); exit(1); }
    int dev; GK(cudaGetDevice(&dev));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = dev;
    size_t gran; GV(vmCalls().granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    size_t freeB, total; GK(cudaMemGetInfo(&freeB, &total));
    step = ((size_t)64 << 20) / gran * gran;           // (mapped 64 MiB at a time)
    reserved = (total + step - 1) / step * step;       // (more addresses than the device has memory)
    CUdeviceptr p; GV(vmCalls().reserve(&p, reserved, 0, 0, 0));
    base = (char*)p;
  }
  void mapTo(size_t end) {
    if (end > reserved) { fprintf(stderr, "Arena: %zu bytes asked of a %zu-byte reservation\n", end, reserved); exit(1); }
    const size_t want = (end + step - 1) / step * step;
    if (want <= mapped) return;
    const size_t bytes = want - mapped;
    CUmemGenericAllocationHandle h; GV(vmCalls().create(&h, bytes, &prop, 0));
    GV(vmCalls().map((CUdeviceptr)(base + mapped), bytes, 0, h, 0));
    CUmemAccessDesc acc{}; acc.location = prop.location; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    GV(vmCalls().access((CUdeviceptr)(base + mapped), bytes, &acc, 1));
    mapped = want;
  }
  real* get(size_t n) {
    size_t bytes = (n * sizeof(real) + 255) & ~(size_t)255;
    if (base) {
      mapTo(at + bytes);
      real* p = (real*)(base + at);
      at += bytes; used += bytes; high = std::max(high, used); lifeHigh = std::max(lifeHigh, used);
      return p;
    }
    while (chunk < chunks.size() && at + bytes > chunks[chunk].second) { ++chunk; at = 0; }
    if (chunk == chunks.size()) {
      size_t size = std::max(bytes, (size_t)256 << 20);
      char* p; GK(cudaMalloc(&p, size));
      chunks.push_back({p, size});
      at = 0;
    }
    real* p = (real*)(chunks[chunk].first + at);
    at += bytes; used += bytes; high = std::max(high, used); lifeHigh = std::max(lifeHigh, used);
    return p;
  }
  real* zeros(size_t n) { real* p = get(n); GK(cudaMemsetAsync(p, 0, n * sizeof(real), STREAM)); return p; }
  void reset() { chunk = 0; at = 0; used = 0; }
  struct Mark { size_t chunk, at, used; };
  Mark mark() const { return {chunk, at, used}; }
  void rewind(const Mark& m) { chunk = m.chunk; at = m.at; used = m.used; }
  size_t held() const { size_t s = mapped; for (auto& c : chunks) s += c.second; return s; }
  void release() {
    GK(cudaStreamSynchronize(STREAM));
    if (base) { reset(); return; }   // (a growable arena keeps its mapping: its peak is what the next step needs)
    for (auto& c : chunks) GK(cudaFree(c.first));
    chunks.clear(); reset();
  }
};
inline Arena ARENA;

// DETERMINISTIC's other half: an activation gradient scattered by atomics (an atom's into its token, a key's into its
// query) summed in fixed point - 2^40, gradients to 8e6 resolved to 1e-12 - then added into the gradient once, so the
// sum is the same in any order. FixedSum(g, n) is a no-op unless DETERMINISTIC; a kernel adds through addFx(p, f, v)
// with f = sum.at(p) (null when off: a float atomic, as before).
constexpr double FIXED_GRAD = 1099511627776.0;
__device__ __forceinline__ void addFx(real* p, unsigned long long* f, real v) {
  if (f) atomicAdd(f, (unsigned long long)__double2ll_rn((double)v * FIXED_GRAD));
  else atomicAdd(p, v);
}
#ifdef GRAD_F64
// (a float32-only kernel - colSum4K - still compiles under -DGRAD_F64, where real is double)
__device__ __forceinline__ void addFx(float* p, unsigned long long* f, float v) {
  if (f) atomicAdd(f, (unsigned long long)__double2ll_rn((double)v * FIXED_GRAD));
  else atomicAdd(p, v);
}
#endif
__global__ void addFromFixedK(real* g, const unsigned long long* f, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && f[i]) g[i] += (real)((double)(long long)f[i] / FIXED_GRAD);
}
struct FixedSum {
  real* g = nullptr; unsigned long long* f = nullptr; size_t n = 0;
  FixedSum(real* g_, size_t n_) : g(g_), n(n_) {
    if (!DETERMINISTIC || !g || !n) return;
    f = reinterpret_cast<unsigned long long*>(ARENA.get((n * 8 + sizeof(real) - 1) / sizeof(real)));
    GK(cudaMemsetAsync(f, 0, n * 8, STREAM));
  }
  unsigned long long* fx() const { return f; }
  void finish() const { if (f) addFromFixedK<<<(unsigned)((n + 255) / 256), 256, 0, STREAM>>>(g, f, n); }
};

// The same for a kernel that adds into several parameters' gradients (an embedder's tables, a feature's weights):
// FxScope registers each target's fixed-point copy in a device table - set by a one-thread kernel whose arguments
// travel by value, so a CUDA graph captures it too - and the kernel adds through addFxT(p, v), which finds p's
// range there (a float atomic when the table is empty: DETERMINISTIC off, or p not in it).
constexpr int FX_SLOTS = 8;
struct FxTable { real* base[FX_SLOTS]; size_t n[FX_SLOTS]; unsigned long long* f[FX_SLOTS]; int count; };
__device__ FxTable FX_TABLE;
__global__ void setFxTableK(FxTable t) { FX_TABLE = t; }
__device__ __forceinline__ void addFxT(real* p, real v) {
  const int c = FX_TABLE.count;
  for (int i = 0; i < c; ++i) {
    real* b = FX_TABLE.base[i];
    if (p >= b && p < b + FX_TABLE.n[i]) {
      atomicAdd(FX_TABLE.f[i] + (p - b), (unsigned long long)__double2ll_rn((double)v * FIXED_GRAD));
      return;
    }
  }
  atomicAdd(p, v);
}
struct FxScope {
  std::vector<FixedSum> sums;
  bool on = false;
  explicit FxScope(std::initializer_list<std::pair<real*, size_t>> targets) {
    if (!DETERMINISTIC) return;
    FxTable t{};
    for (auto [g, n] : targets) {
      if (!g || !n) continue;
      if (t.count == FX_SLOTS) { fprintf(stderr, "FxScope: more than %d targets\n", FX_SLOTS); exit(1); }
      sums.emplace_back(g, n);
      t.base[t.count] = g; t.n[t.count] = n; t.f[t.count] = sums.back().fx(); ++t.count;
    }
    setFxTableK<<<1, 1, 0, STREAM>>>(t);
    on = true;
  }
  void finish() {
    if (!on) return;
    setFxTableK<<<1, 1, 0, STREAM>>>(FxTable{});
    for (auto& s : sums) s.finish();
    on = false;
  }
  ~FxScope() { finish(); }
};
// Scratch for the rest of a scope: everything ARENA hands out after this is returned when it ends. A module's
// backward runs in one, so only the saves and the running gradients outlive it.
struct Scratch {
  Arena::Mark m = ARENA.mark();
  ~Scratch() { ARENA.rewind(m); }
};

// A trainable tensor: float32 value and gradient, both persistent. AdamW's moments live with the optimizer.
struct Param {
  std::string name;
  real* w = nullptr;
  real* g = nullptr;
  size_t n = 0;
  int fanIn = 0;      // a linear weight's input width (set where the module knows it; 0 elsewhere) - what an initialiser scales by
};
struct Params {
  std::vector<Param*> all;
  void add(Param& p) { all.push_back(&p); }
  void zeroGrad() { for (auto* p : all) if (p->g) GK(cudaMemsetAsync(p->g, 0, p->n * sizeof(real), STREAM)); }
  size_t count() const { size_t s = 0; for (auto* p : all) s += p->n; return s; }
};
inline void allocParam(Param& p, const std::string& name, size_t n) {
  p.name = name; p.n = n;
  GK(cudaMalloc(&p.w, n * sizeof(real)));
  GK(cudaMalloc(&p.g, n * sizeof(real)));
  GK(cudaMemset(p.g, 0, n * sizeof(real)));
}
// FROZEN WEIGHTS: a parameter with no gradient (g null). Every weight-gradient kernel skips a null gradient - the
// weight GEMMs (mmAT, mmATBf, the attention's and the triangle's fused q/k/v and projection GEMMs), the bias column
// sums and the LayerNorms' scale and offset - so a backward through frozen weights computes its input gradients alone,
// the same values as with gradients on, with none of the parameter-gradient work or buffers: what a design loop
// (a sequence's gradient through a trained model) wants.
inline void allocParamFrozen(Param& p, const std::string& name, size_t n) {
  p.name = name; p.n = n; p.g = nullptr;
  GK(cudaMalloc(&p.w, n * sizeof(real)));
}
inline void freezeParams(Params& ps) {   // (drop the gradients of parameters already allocated)
  for (auto* p : ps.all) if (p->g) { GK(cudaFree(p->g)); p->g = nullptr; }
}

// ---------------------------------------------------------------- row-major GEMMs on cuBLAS's column-major
// y[M,N] = x[M,K] w[K,N] (+ beta y)
inline void mm(const real* x, const real* w, real* y, int M, int K, int N, real beta = 0.f, real alpha = 1.f) {
  GB(xgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, w, N, x, K, &beta, y, N));
}
// dx[M,K] (+)= dy[M,N] w[K,N]^T
inline void mmBT(const real* dy, const real* w, real* dx, int M, int K, int N, real beta = 0.f, real alpha = 1.f) {
  GB(xgemm(BLAS, CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, &alpha, w, N, dy, N, &beta, dx, K));
}
// dw[K,N] (+)= x[M,K]^T dy[M,N]. A weight gradient is a tall reduction into a small output (65,536 pair rows into
// 128 x 128), which cuBLAS gives one CTA a 128 x 128 tile and does not split: 0.43 ms where the arithmetic is 0.03.
// Where the output has too few tiles to fill the device, M is cut into equal chunks (one strided-batched GEMM into
// partials) and the partials summed - in a fixed order, so it is as deterministic as the single GEMM.
__global__ void sumPartialsK(real* dw, const real* p, int parts, size_t n, real alpha, real beta) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  real s = 0;
  for (int k = 0; k < parts; ++k) s += p[k * n + i];
  dw[i] = beta == 0 ? alpha * s : beta * dw[i] + alpha * s;
}
inline void mmAT(const real* x, const real* dy, real* dw, int M, int K, int N, real beta = 1.f, real alpha = 1.f) {
  if (!dw) return;   // (a frozen parameter: no gradient)
  // measured on the A100 (grad/README.md): only TF32 with a one-tile output gains - 65,536 x 128 x 128 0.42 ms
  // -> 0.07 at 32 chunks - while pedantic float32's strided-batched kernels are 10-50x slower than its single GEMM
  // and a larger output already fills the device
  const bool oneTile = K <= 128 && N <= 128 && (size_t)K * N >= 8192;
  const int splits = TF32 && oneTile ? std::min(32, M / 2048) : 1;
  if (splits <= 1) {
    GB(xgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha, dy, N, x, K, &beta, dw, N));
    return;
  }
  Scratch scratch;
  const int c = M / splits, rest = M - c * splits;
  const size_t n = (size_t)K * N;
  real* p = ARENA.get(n * splits);
  const real one = 1, zero = 0;
  GB(xgemmB(BLAS, CUBLAS_OP_N, CUBLAS_OP_T, N, K, c, &one, dy, N, (long long)c * N, x, K, (long long)c * K, &zero, p,
            N, (long long)n, splits));
  if (rest)
    GB(xgemm(BLAS, CUBLAS_OP_N, CUBLAS_OP_T, N, K, rest, &one, dy + (size_t)c * splits * N, N,
             x + (size_t)c * splits * K, K, &one, p, N));
  sumPartialsK<<<blocks(n), 256, 0, STREAM>>>(dw, p, splits, n, alpha, beta);
}
// batched over `count` matrices at fixed strides: C_b = op(A_b) op(B_b), all row-major
// (row-major C = A B is column-major C^T = B^T A^T)
inline void bmm(bool ta, bool tb, int M, int N, int K, const real* A, long long sa, const real* B, long long sb,
                real* C, long long sc, int count, real beta = 0.f, real alpha = 1.f) {
  int lda = ta ? M : K, ldb = tb ? K : N;
  GB(xgemmB(BLAS, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha,
                               B, ldb, sb, A, lda, sa, &beta, C, N, sc, count));
}

// ---------------------------------------------------------------- small elementwise kernels
__global__ void addK(real* y, const real* x, size_t n) {           // y += x
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] += x[t];
}
inline void add(real* y, const real* x, size_t n) { if (n) addK<<<blocks(n), 256, 0, STREAM>>>(y, x, n); }
// y = a + b, out of place: a residual link in three passes where a copy and then an add were five
__global__ void add3K(real* __restrict__ y, const real* __restrict__ a, const real* __restrict__ b, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = a[t] + b[t];
}
__global__ void add3V4K(float4* __restrict__ y, const float4* __restrict__ a, const float4* __restrict__ b, size_t n4) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n4) { const float4 u = a[t], v = b[t]; y[t] = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w); }
}
inline void add3(real* y, const real* a, const real* b, size_t n) {
  if (!n) return;
  if (sizeof(real) == 4 && n % 4 == 0 && !(((uintptr_t)y | (uintptr_t)a | (uintptr_t)b) & 15))
    add3V4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(a),
                                               reinterpret_cast<const float4*>(b), n / 4);
  else add3K<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n);
}

__global__ void biasK(real* y, const real* b, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) y[t] += b[t % C];
}
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
__global__ void biasAdd4Pow2K(float4* __restrict__ y, const float4* __restrict__ b, size_t rows, int C4, int logC4) {
  const int c4 = threadIdx.x & (C4 - 1);
  const int rInBlk = threadIdx.x >> logC4;
  const int rowsPerBlk = blockDim.x >> logC4;
  const size_t r = (size_t)blockIdx.x * rowsPerBlk + rInBlk;
  if (r >= rows) return;
  const size_t idx = r * (size_t)C4 + c4;
  const float4 v = y[idx], bv = b[c4];
  y[idx] = make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w);
}
__global__ void biasAdd4K(float4* __restrict__ y, const float4* __restrict__ b, size_t rows, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const int c4 = (int)(t % (size_t)C4);
  const float4 v = y[t], bv = b[c4];
  y[t] = make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w);
}
__global__ void addBiasResid4Pow2K(float4* out, const float4* __restrict__ base,
                                   const float4* upd, const float4* __restrict__ b,
                                   size_t rows, int C4, int logC4) {
  const int c4 = threadIdx.x & (C4 - 1);
  const int rInBlk = threadIdx.x >> logC4;
  const int rowsPerBlk = blockDim.x >> logC4;
  const size_t r = (size_t)blockIdx.x * rowsPerBlk + rInBlk;
  if (r >= rows) return;
  const size_t idx = r * (size_t)C4 + c4;
  const float4 a = base[idx], u = upd[idx], bv = b[c4];
  out[idx] = make_float4(a.x + (u.x + bv.x), a.y + (u.y + bv.y), a.z + (u.z + bv.z), a.w + (u.w + bv.w));
}
inline int pow2Log(int v) {
  int l = 0;
  while ((1 << l) < v) ++l;
  return (1 << l) == v ? l : -1;
}
inline void biasAddFloat(float* y, const float* b, size_t rows, int C) {
  if (!rows || !C) return;
  if (C % 4 == 0 && !(((uintptr_t)y | (uintptr_t)b) & 15)) {
    const int C4 = C / 4;
    const int logC4 = C4 <= 256 ? pow2Log(C4) : -1;
    if (logC4 >= 0) {
      const int rowsPerBlk = 256 >> logC4;
      biasAdd4Pow2K<<<blocks(rows, rowsPerBlk), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(b), rows, C4, logC4);
    } else {
      biasAdd4K<<<blocks(rows * (size_t)C4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(b), rows, C4);
    }
    return;
  }
  biasK<<<blocks(rows * (size_t)C), 256, 0, STREAM>>>(y, b, rows, C);
}
inline bool addBiasResidFloat(float* out, const float* base, const float* upd, const float* b, size_t rows, int C) {
  if (!rows || !C) return true;
  if (C % 4 == 0 && !(((uintptr_t)out | (uintptr_t)base | (uintptr_t)upd | (uintptr_t)b) & 15)) {
    const int C4 = C / 4;
    const int logC4 = C4 <= 256 ? pow2Log(C4) : -1;
    if (logC4 >= 0) {
      const int rowsPerBlk = 256 >> logC4;
      addBiasResid4Pow2K<<<blocks(rows, rowsPerBlk), 256, 0, STREAM>>>(
          reinterpret_cast<float4*>(out), reinterpret_cast<const float4*>(base),
          reinterpret_cast<const float4*>(upd), reinterpret_cast<const float4*>(b), rows, C4, logC4);
      return true;
    }
  }
  return false;
}
#endif
// g[c] += sum over rows of d[r, c]; a block a column tile, rows strided, one atomic a column a block
__global__ void colSumK(real* g, const real* d, size_t rows, int C, int ld, unsigned long long* fx = nullptr) {
  int c = blockIdx.x * 32 + threadIdx.x;
  if (c >= C) return;
  real s = 0;
  for (size_t r = blockIdx.y * blockDim.y + threadIdx.y; r < rows; r += (size_t)gridDim.y * blockDim.y) s += d[r * ld + c];
  addFx(&g[c], fx ? fx + c : nullptr, s);
}
// the same four columns a thread (float4 loads) where C allows: a block 32 x 4 = 128 columns by 8 row lanes, the
// row lanes summed in shared memory and one atomic a column a block (atomics from every thread onto 128 addresses
// were 5.6 ms of a 23 ms backward)
__global__ void colSum4K(float* g, const float* d, size_t rows, int C, int ld, unsigned long long* fx = nullptr) {
  __shared__ float4 part[8][32];
  int c = (blockIdx.x * 32 + threadIdx.x) * 4;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c < C)
    for (size_t r = blockIdx.y * blockDim.y + threadIdx.y; r < rows; r += (size_t)gridDim.y * blockDim.y) {
      float4 v = *reinterpret_cast<const float4*>(d + r * ld + c);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
  part[threadIdx.y][threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.y || c >= C) return;
  for (int y = 1; y < 8; ++y) { float4 v = part[y][threadIdx.x]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
  addFx(&g[c], fx ? fx + c : nullptr, s.x); addFx(&g[c + 1], fx ? fx + c + 1 : nullptr, s.y);
  addFx(&g[c + 2], fx ? fx + c + 2 : nullptr, s.z); addFx(&g[c + 3], fx ? fx + c + 3 : nullptr, s.w);
}
// (d at row stride ld: a column block of a wider matrix)
inline void colSum(real* g, const real* d, size_t rows, int C, int ld = 0) {
  if (!rows || !g) return;
  if (!ld) ld = C;
  if (sizeof(real) == 4 && C % 4 == 0 && ld % 4 == 0 && ((uintptr_t)d & 15) == 0) {
    const int C4 = C / 4;
    const unsigned xb = (C4 + 31) / 32;
    dim3 b(32, 8), gr(xb, (unsigned)std::min<size_t>((rows + 7) / 8, std::max(1u, 432 / xb)));
    const FixedSum fs(g, C);
    colSum4K<<<gr, b, 0, STREAM>>>((float*)g, (const float*)d, rows, C, ld, fs.fx());
    fs.finish();
    return;
  }
  dim3 b(32, 8), gr((C + 31) / 32, (unsigned)std::min<size_t>((rows + 7) / 8, 256));
  const FixedSum fs(g, C);
  colSumK<<<gr, b, 0, STREAM>>>(g, d, rows, C, ld, fs.fx());
  fs.finish();
}

// ---------------------------------------------------------------- a Linear: y = x W + b, W [K, N] haiku's layout
// W is [K, N] (in, out: haiku's layout), or [N, K] with `trans` (AF3's transpose_weights, torch's (out, in))
struct Linear {
  Param w, b;
  int K = 0, N = 0;
  bool hasBias = true, trans = false;
  void forward(const real* x, real* y, size_t rows, real beta = 0) const {
    if (trans) mmBT(x, w.w, y, (int)rows, N, K, beta);
    else mm(x, w.w, y, (int)rows, K, N, beta);
    if (hasBias) biasK<<<blocks(rows * N), 256, 0, STREAM>>>(y, b.w, rows, N);
  }
  // dW += x^T dy, db += colsum dy; dx (+)= dy W^T when dx is not null
  void backward(const real* x, const real* dy, real* dx, size_t rows, bool accumulate = false) {
    if (trans) mmAT(dy, x, w.g, (int)rows, N, K, 1.f);
    else mmAT(x, dy, w.g, (int)rows, K, N, 1.f);
    if (hasBias) colSum(b.g, dy, rows, N);
    if (dx) {
      if (trans) mm(dy, w.w, dx, (int)rows, N, K, accumulate ? 1.f : 0.f);
      else mmBT(dy, w.w, dx, (int)rows, K, N, accumulate ? 1.f : 0.f);
    }
  }
};

#ifndef GRAD_F64
// ---------------------------------------------------------------- bf16 storage (BF16 mode)
// Where a module keeps its large activations in bf16 - half the bytes of every read and write, which is most of what
// a pair-track GEMM (an inner width of 128) and every elementwise pass cost - its GEMMs take bf16 operands and
// accumulate in float: what a bf16 run's autocast computes. Parameters and their gradients stay float.
typedef __nv_bfloat16 bf;
template <class T> constexpr cudaDataType dtype() { return sizeof(T) == 2 ? CUDA_R_16BF : CUDA_R_32F; }
__global__ void toBfK(const float* __restrict__ x, __nv_bfloat162* __restrict__ y, size_t n2) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n2) { const float2 v = reinterpret_cast<const float2*>(x)[i]; y[i] = __floats2bfloat162_rn(v.x, v.y); }
}
#if LF_GRAD_GEMM80
__global__ void toBf8K(const float4* __restrict__ x, uint4* __restrict__ y, size_t n8) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const float4 a = x[2 * i], b = x[2 * i + 1];
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(a.x, a.y);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(a.z, a.w);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(b.x, b.y);
  const __nv_bfloat162 r3 = __floats2bfloat162_rn(b.z, b.w);
  uint4 o;
  o.x = *reinterpret_cast<const uint32_t*>(&r0);
  o.y = *reinterpret_cast<const uint32_t*>(&r1);
  o.z = *reinterpret_cast<const uint32_t*>(&r2);
  o.w = *reinterpret_cast<const uint32_t*>(&r3);
  y[i] = o;
}
#endif
__global__ void toBfTailK(const float* x, bf* y, size_t n) { if (n & 1) y[n - 1] = __float2bfloat16(x[n - 1]); }
inline void toBf(const float* x, bf* y, size_t n) {   // (x 8-byte aligned)
#if LF_GRAD_GEMM80
  if (n >= 8 && (n % 8 == 0) && !(((uintptr_t)x | (uintptr_t)y) & 15)) {
    toBf8K<<<blocks(n / 8), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint4*>(y), n / 8);
    return;
  }
#endif
  if (n / 2) toBfK<<<blocks(n / 2), 256, 0, STREAM>>>(x, reinterpret_cast<__nv_bfloat162*>(y), n / 2);
  if (n & 1) toBfTailK<<<1, 1, 0, STREAM>>>(x, y, n);
}
inline bf* bfGet(size_t n) { return reinterpret_cast<bf*>(ARENA.get((n + 1) / 2)); }
inline bf* toBf(const float* x, size_t n) { bf* y = bfGet(n); toBf(x, y, n); return y; }
inline bf* bfZeros(size_t n) { bf* y = bfGet(n); GK(cudaMemsetAsync(y, 0, n * 2, STREAM)); return y; }
inline cublasLtHandle_t LT = nullptr;
constexpr size_t LT_WS = 32u << 20;
inline void* ltWorkspace() {
  static void* ws = nullptr;
  if (!LT) { GB(cublasLtCreate(&LT)); GK(cudaMalloc(&ws, LT_WS)); }
  return ws;
}
// Unconditional stream-capture check (handles STREAM == 0 under --default-stream per-thread, matching flash_tc5.cuh).
inline bool ltStreamCapturing() {
  cudaStreamCaptureStatus capSt = cudaStreamCaptureStatusNone;
  GK(cudaStreamIsCapturing(STREAM, &capSt));
  if (capSt == cudaStreamCaptureStatusInvalidated) GK(cudaErrorStreamCaptureInvalidated);
  return capSt == cudaStreamCaptureStatusActive;
}
#if LF_GRAD_GEMM80
struct LtPlan { cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; };
struct LtPlanKey {
  int opA, opB, m, n, k, tA, la, tB, lb, tC, lc;
  long long sa, sb, sc;
  int batch, flags, alignBits;
  bool operator==(const LtPlanKey& o) const {
    return opA == o.opA && opB == o.opB && m == o.m && n == o.n && k == o.k && tA == o.tA && la == o.la &&
           tB == o.tB && lb == o.lb && tC == o.tC && lc == o.lc && sa == o.sa && sb == o.sb && sc == o.sc &&
           batch == o.batch && flags == o.flags && alignBits == o.alignBits;
  }
};
struct LtPlanKeyHash {
  size_t operator()(const LtPlanKey& k) const {
    auto mix = [](size_t h, size_t v) { return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2)); };
    size_t h = 0;
    h = mix(h, (size_t)k.opA); h = mix(h, (size_t)k.opB);
    h = mix(h, (size_t)k.m); h = mix(h, (size_t)k.n); h = mix(h, (size_t)k.k);
    h = mix(h, (size_t)k.tA); h = mix(h, (size_t)k.la);
    h = mix(h, (size_t)k.tB); h = mix(h, (size_t)k.lb);
    h = mix(h, (size_t)k.tC); h = mix(h, (size_t)k.lc);
    h = mix(h, (size_t)k.sa); h = mix(h, (size_t)k.sb); h = mix(h, (size_t)k.sc);
    h = mix(h, (size_t)k.batch); h = mix(h, (size_t)k.flags); h = mix(h, (size_t)k.alignBits);
    return h;
  }
};
inline uint32_t ltAlignBytes(const void* p, size_t byteStride = 0) {
  // The second matrix can be less aligned than the base of a strided batch.
  const uintptr_t u = (uintptr_t)p | byteStride;
  return (u & 15) == 0 ? 16u : (u & 7) == 0 ? 8u : (u & 3) == 0 ? 4u : 2u;
}
inline int ltAlgoAttr(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  int val = 0; size_t sz = 0;
  return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &val, sizeof(val), &sz) == CUBLAS_STATUS_SUCCESS ? val : 0;
}
// Shared cuBLASLt multi-stage sm_80 heuristic + selective AlgoGetIds autotuner for gemmEx, ltLinear, and bmmBf.
// Uses a 2-stage batched-sync tournament (2 GPU syncs total vs O(N) syncs) and skips AlgoGetIds on tall-K weight
// gradients (where split-K heuristics already win), cutting cold stack48 autotune time ~80x while keeping 100% of
// steady-state multi-stage sm_80 GEMM/BMM/epilogue wins. 100% capture-safe and deterministic when DETERMINISTIC=true.
inline bool ltSelectAlgo(cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t ma, cublasLtMatrixLayout_t mb,
                         cublasLtMatrixLayout_t mc, int m, int n, int k, cudaDataType tA, cudaDataType tB,
                         cudaDataType tC, uint32_t alA, uint32_t alB, uint32_t alC, uint32_t alD,
                         const void* A, const void* B, const void* C_in, void* C_out, float beta,
                         size_t outBytes, bool hasEpilogue, cublasLtMatmulAlgo_t& outAlgo) {
  const bool capturing = ltStreamCapturing();
  if (capturing && !LT) return false;
  void* ws = ltWorkspace();
  cublasLtMatmulPreference_t pr = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pr) != CUBLAS_STATUS_SUCCESS) { (void)cudaGetLastError(); return false; }
  const bool prefOk =
      cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &LT_WS, sizeof LT_WS) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alA, 4) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alB, 4) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alC, 4) == CUBLAS_STATUS_SUCCESS &&
      cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alD, 4) == CUBLAS_STATUS_SUCCESS;
  cublasLtMatmulHeuristicResult_t h[16]; int nh = 0;
  const cublasStatus_t hSt = prefOk ? cublasLtMatmulAlgoGetHeuristic(LT, d, ma, mb, mc, mc, pr, 16, h, &nh)
                                    : CUBLAS_STATUS_INTERNAL_ERROR;
  cublasLtMatmulPreferenceDestroy(pr);
  if (hSt != CUBLAS_STATUS_SUCCESS || nh <= 0) { (void)cudaGetLastError(); return false; }
  int good = 0;
  for (int i = 0; i < nh; ++i)
    if (h[i].state == CUBLAS_STATUS_SUCCESS && h[i].workspaceSize <= LT_WS) h[good++] = h[i];
  if (!good) return false;
  nh = good;
  outAlgo = h[0].algo;  // Also the fallback if allocating a tuning buffer fails.
  if (DETERMINISTIC || capturing) return true;

  std::vector<cublasLtMatmulAlgo_t> cands;
  cands.reserve(24);
  std::vector<std::tuple<int, int, int, int, int, int, int>> seen;
  seen.reserve(24);
  auto pushCand = [&](const cublasLtMatmulAlgo_t& al) -> bool {
    auto sig = std::make_tuple(
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_ID),
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_TILE_ID),
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_STAGES_ID),
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
        ltAlgoAttr(al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME));
    for (const auto& s : seen) if (s == sig) return false;
    seen.push_back(sig);
    cands.push_back(al);
    return true;
  };
  for (int i = 0; i < nh; ++i) pushCand(h[i].algo);

  const bool tallK = (long long)k > 4ll * (long long)std::max(m, n);
  const int h0Stages = ltAlgoAttr(h[0].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
  const bool needAugment = !tallK && (hasEpilogue || h0Stages == CUBLASLT_MATMUL_STAGES_32x1 || nh < 2);
  if (needAugment && cands.size() < 16) {
    int algoIds[64]; int nIds = 0;
    if (cublasLtMatmulAlgoGetIds(LT, CUBLAS_COMPUTE_32F, CUDA_R_32F, tA, tB, tC, tC, 64, algoIds, &nIds) == CUBLAS_STATUS_SUCCESS) {
      auto wantTile = [](int t) {
        return t == CUBLASLT_MATMUL_TILE_128x128 || t == CUBLASLT_MATMUL_TILE_128x64 ||
               t == CUBLASLT_MATMUL_TILE_64x128 || t == CUBLASLT_MATMUL_TILE_256x128 ||
               t == CUBLASLT_MATMUL_TILE_128x256;
      };
      auto wantStage = [](int st) {
        return st == CUBLASLT_MATMUL_STAGES_32x5 || st == CUBLASLT_MATMUL_STAGES_32x6 ||
               st == CUBLASLT_MATMUL_STAGES_64x3 || st == CUBLASLT_MATMUL_STAGES_64x4;
      };
      // Manually initialized candidates did not go through the pointer preferences.
      // AlgoCheck sees descriptors only. Ask for all four minimum alignments.
      auto aligned = [](const cublasLtMatmulAlgo_t& al, cublasLtMatmulAlgoCapAttributes_t attr, uint32_t have) {
        uint32_t need = 0;
        size_t written = 0;
        return cublasLtMatmulAlgoCapGetAttribute(&al, attr, &need, sizeof need, &written) == CUBLAS_STATUS_SUCCESS &&
               written == sizeof need && need <= have;
      };
      auto readIds = [](const cublasLtMatmulAlgo_t& al, cublasLtMatmulAlgoCapAttributes_t attr, std::vector<uint32_t>& ids) {
        size_t bytes = 0, written = 0;
        if (cublasLtMatmulAlgoCapGetAttribute(&al, attr, nullptr, 0, &bytes) != CUBLAS_STATUS_SUCCESS ||
            !bytes || bytes % sizeof(uint32_t)) return false;
        ids.resize(bytes / sizeof(uint32_t));
        return cublasLtMatmulAlgoCapGetAttribute(&al, attr, ids.data(), bytes, &written) == CUBLAS_STATUS_SUCCESS &&
               written == bytes;
      };
      std::vector<uint32_t> tiles, stages;
      int added = 0;
      for (int ii = 0; ii < nIds && added < 8 && cands.size() < 16; ++ii) {
        cublasLtMatmulAlgo_t al;
        if (cublasLtMatmulAlgoInit(LT, CUBLAS_COMPUTE_32F, CUDA_R_32F, tA, tB, tC, tC, algoIds[ii], &al) != CUBLAS_STATUS_SUCCESS) continue;
        if (!aligned(al, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, alA) ||
            !aligned(al, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES, alB) ||
            !aligned(al, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, alC) ||
            !aligned(al, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES, alD)) continue;
        if (!readIds(al, CUBLASLT_ALGO_CAP_TILE_IDS, tiles) ||
            !readIds(al, CUBLASLT_ALGO_CAP_STAGES_IDS, stages)) continue;
        for (uint32_t tile : tiles) {
          if (added >= 8 || cands.size() >= 16) break;
          if (!wantTile(tile)) continue;
          if (cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile) != CUBLAS_STATUS_SUCCESS)
            continue;
          for (uint32_t stage : stages) {
            if (added >= 8 || cands.size() >= 16) break;
            if (!wantStage(stage)) continue;
            if (cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof stage) != CUBLAS_STATUS_SUCCESS)
              continue;
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(LT, d, ma, mb, mc, mc, &al, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= LT_WS) {
              if (pushCand(al)) ++added;
            }
          }
        }
      }
    }
  }
  const size_t nc = cands.size();
  if (nc <= 1 || outBytes == 0) { outAlgo = cands[0]; return true; }

  // Tuning scratch is optional. The heuristic already has the caller's output buffer.
  if (outBytes > size_t(-1) - 16) return true;
  char* sc = nullptr;
  const cudaError_t alloc = cudaMallocAsync(&sc, outBytes + 16, STREAM);
  if (alloc == cudaErrorMemoryAllocation || alloc == cudaErrorNotSupported) {
    (void)cudaGetLastError();
    return true;
  }
  GK(alloc);
  void* tc = sc + ((uintptr_t)C_out % 16);
  GK(cudaMemsetAsync(sc, 0, outBytes + 16, STREAM));
  const void* srcC = (C_in && C_in != C_out && beta != 0.f) ? C_in : tc;
  const float one = 1.f;
  // Pass 1: 1 warmup + screen all candidates back-to-back with 1 GPU sync.
  if (cublasLtMatmul(LT, d, &one, A, ma, B, mb, &beta, srcC, mc, tc, mc, &cands[0], ws, LT_WS, blasStream()) != CUBLAS_STATUS_SUCCESS)
    (void)cudaGetLastError();
  std::vector<cudaEvent_t> ev(2 * nc);
  for (size_t i = 0; i < 2 * nc; ++i) GK(cudaEventCreate(&ev[i]));
  std::vector<size_t> okIdx;
  okIdx.reserve(nc);
  for (size_t i = 0; i < nc; ++i) {
    GK(cudaEventRecord(ev[2 * i], STREAM));
    const cublasStatus_t st = cublasLtMatmul(LT, d, &one, A, ma, B, mb, &beta, srcC, mc, tc, mc, &cands[i], ws, LT_WS, blasStream());
    GK(cudaEventRecord(ev[2 * i + 1], STREAM));
    if (st == CUBLAS_STATUS_SUCCESS) okIdx.push_back(i);
    else (void)cudaGetLastError();
  }
  size_t choice = nc;
  if (!okIdx.empty()) {
    GK(cudaEventSynchronize(ev[2 * okIdx.back() + 1]));
    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(okIdx.size());
    for (size_t idx : okIdx) {
      float ms = INFINITY;
      GK(cudaEventElapsedTime(&ms, ev[2 * idx], ev[2 * idx + 1]));
      scored.push_back({ms, idx});
    }
    std::sort(scored.begin(), scored.end());
    choice = scored[0].second;
    // Pass 2: verify top-3 fastest candidates with 2 back-to-back timed runs and 1 GPU sync.
    const size_t nTop = std::min<size_t>(3, scored.size());
    if (nTop > 1) {
      cudaEvent_t ev2[12];
      bool valid[3] = {true, true, true};
      for (size_t i = 0; i < 4 * nTop; ++i) GK(cudaEventCreate(&ev2[i]));
      for (size_t ti = 0; ti < nTop; ++ti) {
        const size_t idx = scored[ti].second;
        for (int r = 0; r < 2; ++r) {
          GK(cudaEventRecord(ev2[4 * ti + 2 * r], STREAM));
          const cublasStatus_t st2 = cublasLtMatmul(LT, d, &one, A, ma, B, mb, &beta, srcC, mc, tc, mc, &cands[idx], ws, LT_WS, blasStream());
          GK(cudaEventRecord(ev2[4 * ti + 2 * r + 1], STREAM));
          if (st2 != CUBLAS_STATUS_SUCCESS) {
            valid[ti] = false;
            (void)cudaGetLastError();
          }
        }
      }
      GK(cudaEventSynchronize(ev2[4 * nTop - 1]));
      // A failed launch can have a near-zero event interval. If every finalist
      // fails, prefer the next successful first-pass candidate, if available.
      choice = nTop < scored.size() ? scored[nTop].second : nc;
      float best = INFINITY;
      for (size_t ti = 0; ti < nTop; ++ti) {
        if (!valid[ti]) continue;
        float t0 = INFINITY, t1 = INFINITY;
        GK(cudaEventElapsedTime(&t0, ev2[4 * ti], ev2[4 * ti + 1]));
        GK(cudaEventElapsedTime(&t1, ev2[4 * ti + 2], ev2[4 * ti + 3]));
        const float mn = std::min(t0, t1);
        if (mn < best) { best = mn; choice = scored[ti].second; }
      }
      for (size_t i = 0; i < 4 * nTop; ++i) GK(cudaEventDestroy(ev2[i]));
    }
  }
  for (size_t i = 0; i < 2 * nc; ++i) GK(cudaEventDestroy(ev[i]));
  GK(cudaFreeAsync(sc, STREAM));
  if (choice == nc) return false;
  outAlgo = cands[choice];
  return true;
}
#endif
template <class T>
__global__ void gemmScaleCK(const T* src, T* dst, int m, int n, int lc, float beta) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)m * (size_t)n;
  if (idx >= total) return;
  const size_t off = (idx / (size_t)m) * (size_t)lc + (idx % (size_t)m);
  if constexpr (std::is_same_v<T, float>) {
    dst[off] = src[off] * beta;
  } else if constexpr (std::is_same_v<T, bf>) {
    dst[off] = __float2bfloat16(__bfloat162float(src[off]) * beta);
  } else {
    dst[off] = __float2half(__half2float(src[off]) * beta);
  }
}

// cublasGemmEx's contract (column-major, alpha 1, float compute) on cuBLASLt, the algorithm TIMED: the first call of
// each shape runs cuBLASLt's 16 best-ranked candidates on a scratch output and keeps the fastest. cuBLAS's own pick
// for a bf16 output is often an sm_75-style s1688 kernel with one pipeline stage - 186 us against 95 for the
// timed choice on the OPM's 65,536 x 1,024 x 128 backward.
inline void gemmEx(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const void* A, cudaDataType tA,
                   int la, const void* B, cudaDataType tB, int lb, float beta, void* C, cudaDataType tC, int lc,
                   const void* C_in = nullptr) {
  if (m < 0 || n < 0 || k < 0) {
    fprintf(stderr, "gemmEx: negative dimension (%d, %d, %d)\n", m, n, k);
    exit(1);
  }
  if (m == 0 || n == 0) return;
  if (lc < m) {
    fprintf(stderr, "gemmEx: leading dimension lc=%d smaller than m=%d\n", lc, m);
    exit(1);
  }
  const void* srcC = (C_in && beta != 0.f) ? C_in : C;
  // For in-place backends, initialize only the logical columns. Padding can
  // contain another view's live elements, even between two adjacent columns.
  auto copyInput = [&](size_t bytes) {
    if (srcC == C) return;
    if (lc == m) {
      GK(cudaMemcpyAsync(C, srcC, (size_t)m * (size_t)n * bytes, cudaMemcpyDeviceToDevice, STREAM));
    } else {
      GK(cudaMemcpy2DAsync(C, (size_t)lc * bytes, srcC, (size_t)lc * bytes, (size_t)m * bytes,
                           (size_t)n, cudaMemcpyDeviceToDevice, STREAM));
    }
  };
  if (k == 0) {
    size_t es = 0;
    if (tC == CUDA_R_32F) es = 4;
    else if (tC == CUDA_R_16BF || tC == CUDA_R_16F) es = 2;
    else {
      fprintf(stderr, "gemmEx k=0: unsupported output dtype %d\n", (int)tC);
      exit(1);
    }
    if (beta == 0.f) {
      if (lc == m) {
        GK(cudaMemsetAsync(C, 0, (size_t)m * (size_t)n * es, STREAM));
      } else {
        GK(cudaMemset2DAsync(C, (size_t)lc * es, 0, (size_t)m * es, (size_t)n, STREAM));
      }
      return;
    }
    if (beta == 1.f) {
      copyInput(es);
      return;
    }
    const unsigned gr = blocks((size_t)m * (size_t)n);
    if (tC == CUDA_R_32F) {
      gemmScaleCK<float><<<gr, 256, 0, STREAM>>>(static_cast<const float*>(srcC), static_cast<float*>(C), m, n, lc, beta);
    } else if (tC == CUDA_R_16BF) {
      gemmScaleCK<bf><<<gr, 256, 0, STREAM>>>(static_cast<const bf*>(srcC), static_cast<bf*>(C), m, n, lc, beta);
    } else {
      gemmScaleCK<__half><<<gr, 256, 0, STREAM>>>(static_cast<const __half*>(srcC), static_cast<__half*>(C), m, n, lc, beta);
    }
    return;
  }
#if LF_GRAD_GEMM80
  static std::unordered_map<LtPlanKey, LtPlan, LtPlanKeyHash> plans;
  const size_t es = tC == CUDA_R_32F ? 4 : 2;
  const size_t outBytes = ((size_t)lc * (size_t)(n > 0 ? n - 1 : 0) + (size_t)m) * es;
  const bool capturing = ltStreamCapturing();
  if (!capturing || LT) {
    void* ws = ltWorkspace();
    const uint32_t alA = ltAlignBytes(A), alB = ltAlignBytes(B), alC = ltAlignBytes(srcC), alD = ltAlignBytes(C);
    const int flags = (beta != 0.f ? 1 : 0) | (DETERMINISTIC ? 2 : 0) | ((srcC != C) ? 4 : 0);
    const int alignBits = (int)(alA | (alB << 5) | (alC << 10) | (alD << 15));
    const LtPlanKey key{(int)a, (int)b, m, n, k, (int)tA, la, (int)tB, lb, (int)tC, lc, 0, 0, 0, 1, flags, alignBits};
    auto it = plans.find(key);
    if (it == plans.end()) {
      LtPlan p{};
      GB(cublasLtMatmulDescCreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &a, sizeof a));
      GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &b, sizeof b));
      GB(cublasLtMatrixLayoutCreate(&p.a, tA, a == CUBLAS_OP_N ? m : k, a == CUBLAS_OP_N ? k : m, la));
      GB(cublasLtMatrixLayoutCreate(&p.b, tB, b == CUBLAS_OP_N ? k : n, b == CUBLAS_OP_N ? n : k, lb));
      GB(cublasLtMatrixLayoutCreate(&p.c, tC, m, n, lc));
      if (ltSelectAlgo(p.d, p.a, p.b, p.c, m, n, k, tA, tB, tC, alA, alB, alC, alD, A, B, srcC, C, beta, outBytes, false, p.algo)) {
        it = plans.emplace(key, p).first;
      } else {
        cublasLtMatrixLayoutDestroy(p.a); cublasLtMatrixLayoutDestroy(p.b); cublasLtMatrixLayoutDestroy(p.c); cublasLtMatmulDescDestroy(p.d);
      }
    }
    if (it != plans.end()) {
      LtPlan& p = it->second;
      const float one = 1.f;
      const cublasStatus_t st = cublasLtMatmul(LT, p.d, &one, A, p.a, B, p.b, &beta, srcC, p.c, C, p.c, &p.algo, ws, LT_WS, blasStream());
      if (st == CUBLAS_STATUS_SUCCESS) return;
      fprintf(stderr, "gemmEx %d x %d x %d: cublasLt %d\n", m, n, k, (int)st); exit(1);
    }
  }
  copyInput(es);
  const float one = 1.f;
  GB(cublasGemmEx(BLAS, a, b, m, n, k, &one, A, tA, la, B, tB, lb, &beta, C, tC, lc,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#else
  copyInput(tC == CUDA_R_32F ? 4 : 2);
  struct Plan { cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; };
  using Key = std::array<long long, 16>;
  static std::map<Key, Plan> plans;
  void* ws = ltWorkspace();
  auto align = [](const void* p) { const uintptr_t u = (uintptr_t)p; return u % 16 == 0 ? 16 : u % 8 == 0 ? 8 : u % 4 == 0 ? 4 : 2; };
  const Key key{a, b, m, n, k, tA, la, tB, lb, tC, lc, beta != 0.f, align(A), align(B), align(C), DETERMINISTIC};
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan p;
    GB(cublasLtMatmulDescCreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &a, sizeof a));
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &b, sizeof b));
    GB(cublasLtMatrixLayoutCreate(&p.a, tA, a == CUBLAS_OP_N ? m : k, a == CUBLAS_OP_N ? k : m, la));
    GB(cublasLtMatrixLayoutCreate(&p.b, tB, b == CUBLAS_OP_N ? k : n, b == CUBLAS_OP_N ? n : k, lb));
    GB(cublasLtMatrixLayoutCreate(&p.c, tC, m, n, lc));
    cublasLtMatmulPreference_t pr;
    GB(cublasLtMatmulPreferenceCreate(&pr));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &LT_WS, sizeof LT_WS));
    const uint32_t al[3] = {(uint32_t)align(A), (uint32_t)align(B), (uint32_t)align(C)};
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al[0], 4));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al[1], 4));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al[2], 4));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al[2], 4));
    cublasLtMatmulHeuristicResult_t h[16]; int nh = 0;
    GB(cublasLtMatmulAlgoGetHeuristic(LT, p.d, p.a, p.b, p.c, p.c, pr, 16, h, &nh));
    cublasLtMatmulPreferenceDestroy(pr);
    if (!nh) { fprintf(stderr, "gemmEx: no cuBLASLt algorithm for %d x %d x %d\n", m, n, k); exit(1); }
    p.algo = h[0].algo;
    if (nh > 1 && !DETERMINISTIC && !ltStreamCapturing()) {   // time them on a scratch C (offset as C is, for its alignment): two rounds, the minimum
      const size_t es = tC == CUDA_R_32F ? 4 : 2, bytes = ((size_t)lc * (size_t)(n > 0 ? n - 1 : 0) + (size_t)m) * es + 16;
      char* sc; GK(cudaMallocAsync(&sc, bytes, STREAM));
      void* tc = sc + ((uintptr_t)C % 16);
      GK(cudaMemsetAsync(sc, 0, bytes, STREAM));
      cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
      const float one = 1.f;
      float best = INFINITY;
      for (int round = 0; round < 2; ++round)
        for (int i = 0; i < nh; ++i) {
          cudaEventRecord(e0, STREAM);
          const cublasStatus_t st = cublasLtMatmul(LT, p.d, &one, A, p.a, B, p.b, &beta, tc, p.c, tc, p.c, &h[i].algo, ws, LT_WS, blasStream());
          cudaEventRecord(e1, STREAM);
          GK(cudaEventSynchronize(e1));
          float t; cudaEventElapsedTime(&t, e0, e1);
          if (st == CUBLAS_STATUS_SUCCESS && round == 1 && t < best) { best = t; p.algo = h[i].algo; }
        }
      cudaEventDestroy(e0); cudaEventDestroy(e1);
      GK(cudaFreeAsync(sc, STREAM));
    }
    it = plans.emplace(key, p).first;
  }
  Plan& p = it->second;
  const float one = 1.f;
  const cublasStatus_t st = cublasLtMatmul(LT, p.d, &one, A, p.a, B, p.b, &beta, C, p.c, C, p.c, &p.algo, ws, LT_WS, blasStream());
  if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "gemmEx %d x %d x %d: cublasLt %d\n", m, n, k, (int)st); exit(1); }
#endif
}
#if LF_GRAD_GEMM80
// Out-of-place residual accumulation: y = base + x W (or y = base + x W^T), zero memcpy/dropAdd4K.
template <class Y> inline void mmBfAdd(const bf* x, const bf* w, const Y* base, Y* y, int M, int K, int N) {
  gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, w, CUDA_R_16BF, N, x, CUDA_R_16BF, K, 1.f, y, dtype<Y>(), N, base);
}
template <class Y> inline void mmBTBfAdd(const bf* x, const bf* w, const Y* base, Y* y, int M, int K, int N) {
  gemmEx(CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, w, CUDA_R_16BF, N, x, CUDA_R_16BF, N, 1.f, y, dtype<Y>(), K, base);
}
#endif
// mm, mmBT, mmAT on bf16 operands (row-major, as above); y and dx float or bf16, dw float
template <class Y> inline void mmBf(const bf* x, const bf* w, Y* y, int M, int K, int N, float beta = 0) {
  gemmEx(CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, w, CUDA_R_16BF, N, x, CUDA_R_16BF, K, beta, y, dtype<Y>(), N);
}
template <class Y> inline void mmBTBf(const bf* dy, const bf* w, Y* dx, int M, int K, int N, float beta = 0) {
  gemmEx(CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, w, CUDA_R_16BF, N, dy, CUDA_R_16BF, N, beta, dx, dtype<Y>(), K);
}
// (a weight gradient's tall reduction into a few output tiles: cuBLAS's own pick ran 147,456 pair rows into 128 x 256
// as two CTAs, 0.8 ms a call, so it was cut into row chunks summed in a fixed order; gemmEx's timed cuBLASLt choice
// splits K itself, its partials reduced in a workspace - 2.99 ms of GEMMs in AF2's backward against 3.11)
inline void mmATBf(const bf* x, const bf* dy, float* dw, int M, int K, int N, float beta = 1) {
  if (!dw) return;   // (a frozen parameter: no gradient)
  gemmEx(CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, dy, CUDA_R_16BF, N, x, CUDA_R_16BF, K, beta, dw, CUDA_R_32F, N);
}
template <class Y>
__global__ void ltBiasEpiK(Y* y, const Y* bias, int M, int N, float beta, bool relu) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)M * (size_t)N;
  if (idx >= total) return;
  const int c = (int)(idx % (size_t)N);
  float v = 0.f;
  if (bias) {
    if constexpr (std::is_same_v<Y, bf>) { v = __bfloat162float(bias[c]); } else { v = bias[c]; }
  }
  if (beta != 0.f) {
    float prev = 0.f;
    if constexpr (std::is_same_v<Y, bf>) { prev = __bfloat162float(y[idx]); } else { prev = y[idx]; }
    v += beta * prev;
  }
  if (relu && v < 0.f) v = 0.f;
  if constexpr (std::is_same_v<Y, bf>) { y[idx] = __float2bfloat16(v); } else { y[idx] = v; }
}
// y[M, N] = x[M, K] W + b, (relu), on cuBLASLt with the bias - and the relu - in the GEMM's epilogue (bindcraft2's
// lt.cuh): W [K, N], or [N, K] with trans; bf16 operands, y bf16 (then the bias must be bf16: cuBLASLt has no
// float bias for a bf16 output) or float. Plans are cached by shape; one workspace serves every call.
template <class Y>
inline void ltLinear(const bf* x, const bf* w, bool trans, const void* bias, bool relu, Y* y, int M, int K, int N,
                     float beta) {
  if (M < 0 || K < 0 || N < 0) {
    fprintf(stderr, "ltLinear: negative dimension (%d, %d, %d)\n", M, K, N);
    exit(1);
  }
  if (M == 0 || N == 0) return;
  if (K == 0) {
    ltBiasEpiK<Y><<<blocks((size_t)M * (size_t)N), 256, 0, STREAM>>>(y, static_cast<const Y*>(bias), M, N, beta, relu);
    return;
  }
  // Lt's alignment preferences describe A/B/C/D only. A plan key cannot
  // stop a candidate from loading the epilogue bias with a vector load.
  // Keep its aligned copy alive through both selection and the real matmul.
  Scratch biasScratch;
  if ((uintptr_t)bias & 15u) {
    const size_t bytes = (size_t)N * sizeof(Y);  // BIAS_DATA_TYPE is dtype<Y>()
    void* aligned = ARENA.get((bytes + sizeof(real) - 1) / sizeof(real));
    GK(cudaMemcpyAsync(aligned, bias, bytes, cudaMemcpyDeviceToDevice, STREAM));
    bias = aligned;
  }
#if LF_GRAD_GEMM80
  static std::unordered_map<LtPlanKey, LtPlan, LtPlanKeyHash> plans;
  const bool capturing = ltStreamCapturing();
  if (capturing && !LT) { fprintf(stderr, "ltLinear: cuBLASLt handle uninitialized during stream capture\n"); exit(1); }
  void* ws = ltWorkspace();
  const cublasOperation_t ta = trans ? CUBLAS_OP_T : CUBLAS_OP_N;
  const uint32_t alA = ltAlignBytes(w), alB = ltAlignBytes(x), alC = ltAlignBytes(y), alBias = ltAlignBytes(bias);
  const int flags = (relu ? 1 : 0) | (beta != 0.f ? 2 : 0) | (DETERMINISTIC ? 4 : 0) | 8;
  const int alignBits = (int)(alA | (alB << 5) | (alC << 10) | (alBias << 15));
  const LtPlanKey key{(int)ta, (int)CUBLAS_OP_N, N, M, K, CUDA_R_16BF, trans ? K : N, CUDA_R_16BF, K, (int)dtype<Y>(), N, 0, 0, 0, 1, flags, alignBits};
  auto it = plans.find(key);
  if (it == plans.end()) {
    LtPlan p{};
    GB(cublasLtMatmulDescCreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    const cublasLtEpilogue_t ep = relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep));
    const cudaDataType bt = dtype<Y>();
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt));
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
    GB(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, trans ? K : N, trans ? N : K, trans ? K : N));
    GB(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K));
    GB(cublasLtMatrixLayoutCreate(&p.c, dtype<Y>(), N, M, N));
    const size_t outBytes = (size_t)N * (size_t)M * sizeof(Y);
    if (!ltSelectAlgo(p.d, p.a, p.b, p.c, N, M, K, CUDA_R_16BF, CUDA_R_16BF, dtype<Y>(), alA, alB, alC, alC, w, x, y, y, beta, outBytes, true, p.algo)) {
      cublasLtMatrixLayoutDestroy(p.a); cublasLtMatrixLayoutDestroy(p.b); cublasLtMatrixLayoutDestroy(p.c); cublasLtMatmulDescDestroy(p.d);
      fprintf(stderr, "ltLinear: no algorithm for %d x %d x %d\n", M, K, N); exit(1);
    }
    it = plans.emplace(key, p).first;
  }
  LtPlan& p = it->second;
  GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
  const float one = 1.f;
  const cublasStatus_t st = cublasLtMatmul(LT, p.d, &one, w, p.a, x, p.b, &beta, y, p.c, y, p.c, &p.algo, ws, LT_WS, blasStream());
  if (st != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "ltLinear %d x %d x %d trans %d relu %d out %zu beta %g: cublas %d (x %p w %p y %p b %p)\n", M, K, N,
            trans, relu, sizeof(Y), beta, (int)st, (const void*)x, (const void*)w, (void*)y, bias);
    exit(1);
  }
#else
  struct Plan { cublasLtMatmulDesc_t d; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; };
  static std::map<std::tuple<int, int, int, bool, bool, int, uint32_t, uint32_t, uint32_t>, Plan> plans;
  void* ws = ltWorkspace();
  constexpr size_t WS = LT_WS;
  auto align = [](const void* p) -> uint32_t {
    const uintptr_t u = (uintptr_t)p;
    return (u & 15) == 0 ? 16u : (u & 7) == 0 ? 8u : (u & 3) == 0 ? 4u : 2u;
  };
  const uint32_t alA = align(w), alB = align(x), alC = align(y);
  const auto key = std::make_tuple(M, K, N, trans, relu, (int)sizeof(Y), alA, alB, alC);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan p;
    GB(cublasLtMatmulDescCreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = trans ? CUBLAS_OP_T : CUBLAS_OP_N;
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    const cublasLtEpilogue_t ep = relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS;
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep));
    const cudaDataType bt = dtype<Y>();
    GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt));
    // column-major: y^T [N, M] = op(W)^T [N, K] x^T [K, M]
    GB(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, trans ? K : N, trans ? N : K, trans ? K : N));
    GB(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K));
    GB(cublasLtMatrixLayoutCreate(&p.c, dtype<Y>(), N, M, N));
    cublasLtMatmulPreference_t pr;
    GB(cublasLtMatmulPreferenceCreate(&pr));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &WS, sizeof WS));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &alA, 4));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &alB, 4));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &alC, 4));
    GB(cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &alC, 4));
    cublasLtMatmulHeuristicResult_t h; int n = 0;
    GB(cublasLtMatmulAlgoGetHeuristic(LT, p.d, p.a, p.b, p.c, p.c, pr, 1, &h, &n));
    cublasLtMatmulPreferenceDestroy(pr);
    if (!n) { fprintf(stderr, "ltLinear: no algorithm for %d x %d x %d\n", M, K, N); exit(1); }
    p.algo = h.algo;
    it = plans.emplace(key, p).first;
  }
  Plan& p = it->second;
  GB(cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
  const float one = 1.f;
  const cublasStatus_t st = cublasLtMatmul(LT, p.d, &one, w, p.a, x, p.b, &beta, y, p.c, y, p.c, &p.algo, ws, WS, blasStream());
  if (st != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "ltLinear %d x %d x %d trans %d relu %d out %zu beta %g: cublas %d (x %p w %p y %p b %p)\n", M, K, N,
            trans, relu, sizeof(Y), beta, (int)st, (const void*)x, (const void*)w, (void*)y, bias);
    exit(1);
  }
#endif
}
// up to four Linears on one input packed side by side: W [K, sum N] bf16 (each role [N, K] when transposed, [K, N]
// otherwise) and its bias (zero where a role has none); back: dW [K, sum N] (float) added into each role's gradient
struct Pack4 { const float* w[4]; float* g[4]; bool trans[4]; int off[5]; int n; };
#if LF_GRAD_GEMM80
__global__ void packLin80K(Pack4 p, __nv_bfloat16* __restrict__ W, const float* __restrict__ dW, int K, bool back) {
  const int Nt = p.n == 1 ? p.off[1] : p.n == 2 ? p.off[2] : p.n == 3 ? p.off[3] : p.off[4];
  const int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  const int k = (int)blockIdx.y;
  if (col >= Nt || k >= K) return;
  const int r = (int)(col >= p.off[1]) + (int)(col >= p.off[2]) + (int)(col >= p.off[3]);
  const int off0 = r == 0 ? p.off[0] : r == 1 ? p.off[1] : r == 2 ? p.off[2] : p.off[3];
  const int off1 = r == 0 ? p.off[1] : r == 1 ? p.off[2] : r == 2 ? p.off[3] : p.off[4];
  const bool tr  = r == 0 ? p.trans[0] : r == 1 ? p.trans[1] : r == 2 ? p.trans[2] : p.trans[3];
  const int j = col - off0, N = off1 - off0;
  const size_t i = (size_t)k * Nt + col;
  const size_t at = tr ? (size_t)j * K + k : (size_t)k * N + j;
  if (back) {
    float* gp = r == 0 ? p.g[0] : r == 1 ? p.g[1] : r == 2 ? p.g[2] : p.g[3];
    if (gp) gp[at] += dW[i];
  } else {
    const float* wp = r == 0 ? p.w[0] : r == 1 ? p.w[1] : r == 2 ? p.w[2] : p.w[3];
    W[i] = __float2bfloat16(wp[at]);
  }
}
#endif
__global__ void packLinK(Pack4 p, bf* W, const float* dW, int K, bool back) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt);
  int r = 0;
  while (col >= p.off[r + 1]) ++r;
  const int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  const size_t at = p.trans[r] ? (size_t)j * K + k : (size_t)k * N + j;
  if (back) {
    if (p.g[r]) p.g[r][at] += dW[i];
  } else W[i] = __float2bfloat16(p.w[r][at]);
}
__global__ void packBiasK(Pack4 p, const float* b0, const float* b1, const float* b2, const float* b3, bf* B) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= p.off[p.n]) return;
  int r = 0;
  while (c >= p.off[r + 1]) ++r;
  const float* b = r == 0 ? b0 : r == 1 ? b1 : r == 2 ? b2 : b3;
  B[c] = __float2bfloat16(b ? b[c - p.off[r]] : 0.f);
}
inline Pack4 pack4(const Linear* const* L, int n) {
  Pack4 p{};
  p.n = n;
  for (int r = 0; r < n; ++r) { p.w[r] = L[r]->w.w; p.g[r] = L[r]->w.g; p.trans[r] = L[r]->trans; p.off[r + 1] = p.off[r] + L[r]->N; }
#if LF_GRAD_GEMM80
  for (int r = n + 1; r < 5; ++r) p.off[r] = INT_MAX;
#endif
  return p;
}
// the packed weight (and bias, null when no role has one)
inline bf* packLinears(const Linear* const* L, int n, bf** bias) {
  const Pack4 p = pack4(L, n);
  const int K = L[0]->K, Nt = p.off[n];
  bf* W = bfGet((size_t)K * Nt);
#if LF_GRAD_GEMM80
  if (n <= 4 && K > 0 && K <= 65535 && Nt > 0) {
    dim3 gr((unsigned)((Nt + 255) / 256), (unsigned)K);
    packLin80K<<<gr, 256, 0, STREAM>>>(p, W, nullptr, K, false);
  } else
#endif
  packLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, false);
  if (!bias) return W;
  bool any = false;
  for (int r = 0; r < n; ++r) any |= L[r]->hasBias;
  *bias = nullptr;
  if (any) {
    *bias = bfGet(Nt);
    const float* b[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int r = 0; r < n; ++r) if (L[r]->hasBias) b[r] = L[r]->b.w;
    packBiasK<<<blocks(Nt), 256, 0, STREAM>>>(p, b[0], b[1], b[2], b[3], *bias);
  }
  return W;
}
inline void unpackLinearGrads(const Linear* const* L, int n, const float* dW) {
  const Pack4 p = pack4(L, n);
#if LF_GRAD_GEMM80
  if (n <= 4 && L[0]->K > 0 && L[0]->K <= 65535 && p.off[n] > 0) {
    dim3 gr((unsigned)((p.off[n] + 255) / 256), (unsigned)L[0]->K);
    packLin80K<<<gr, 256, 0, STREAM>>>(p, nullptr, dW, L[0]->K, true);
    return;
  }
#endif
  packLinK<<<blocks((size_t)L[0]->K * p.off[n]), 256, 0, STREAM>>>(p, nullptr, dW, L[0]->K, true);
}

// Linear on bf16 operands; a bf16 output's bias in the GEMM's epilogue (ltLinear), a float one's added after
// (biasAddK), its gradient summed in float (colSumBf: ops.cuh)
template <class Y> __global__ void biasAddK(Y* y, const float* b, size_t rows, int C);
inline void colSumBf(float* g, const bf* d, size_t rows, int C, int ld);
template <class Y>
inline void linearFwdBf(const Linear& l, const bf* x, Y* y, size_t rows, float beta = 0, bool relu = false, bool skipBias = false) {
  {
    Scratch scratch;
    const bf* w = toBf(l.w.w, (size_t)l.K * l.N);
    if (sizeof(Y) == 2 && ((!skipBias && l.hasBias) || relu)) {   // (a float output's float bias: cuBLASLt plans it, then refuses it)
      ltLinear(x, w, l.trans, (!skipBias && l.hasBias) ? toBf(l.b.w, l.N) : bfZeros(l.N), relu, y, (int)rows, l.K, l.N, beta);
      return;
    }
    if (l.trans) mmBTBf(x, w, y, (int)rows, l.N, l.K, beta);
    else mmBf(x, w, y, (int)rows, l.K, l.N, beta);
  }
  if (!skipBias && l.hasBias) {
#if LF_GRAD_GEMM80
    if constexpr (sizeof(Y) == 4) {
      biasAddFloat(y, l.b.w, rows, l.N);
    } else {
      biasAddK<<<blocks(rows * l.N), 256, 0, STREAM>>>(y, l.b.w, rows, l.N);
    }
#else
    biasAddK<<<blocks(rows * l.N), 256, 0, STREAM>>>(y, l.b.w, rows, l.N);
#endif
  }
  if (relu) { fprintf(stderr, "linearFwdBf: relu on a float output\n"); exit(1); }
}
#if LF_GRAD_GEMM80
template <class Y>
inline void linearFwdBfAdd(const Linear& l, const bf* x, const Y* base, Y* y, size_t rows) {
  Scratch scratch;
  const bf* w = toBf(l.w.w, (size_t)l.K * l.N);
  if (l.trans) mmBTBfAdd(x, w, base, y, (int)rows, l.N, l.K);
  else mmBfAdd(x, w, base, y, (int)rows, l.K, l.N);
}

// Runtime sm_80 (A100/A30) hardware AND loaded PTX version in [80, 89) check, keyed per device ID
// (multi-GPU / T4 sm_75 binary / Hopper-Blackwell portability, thread-safe, 100% capture-safe).
inline int gemm80DeviceCc(int dev) {
  static std::array<std::atomic<int>, 64> ccCache{};  // 0 = uninit, >0 = cc, -1 = error
  if (dev >= 0 && dev < (int)ccCache.size()) {
    const int cached = ccCache[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0 ? cached : 0;
  }
  int maj = 0, min = 0, cc = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
    cc = maj * 10 + min;
  } else {
    (void)cudaGetLastError();
  }
  if (dev >= 0 && dev < (int)ccCache.size()) ccCache[dev].store(cc > 0 ? cc : -1, std::memory_order_release);
  return cc;
}
template <int SLOT>
inline bool gemm80CanRunSm80Slot(const void* fn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  // Restrict to sm_80 (A100/A30) — the measured targets whose 164 KB SMEM / 108-SM wave constants apply.
  if (gemm80DeviceCc(dev) != 80) return false;
  static std::array<std::atomic<int8_t>, 64> ready{};  // 0 = uninit, 1 = ok, -1 = no
  static std::mutex mu;
  if (dev < (int)ready.size()) {
    const int8_t st = ready[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;
  }
  std::lock_guard<std::mutex> lock(mu);
  if (dev < (int)ready.size()) {
    const int8_t st = ready[dev].load(std::memory_order_relaxed);
    if (st != 0) return st > 0;
  }
  cudaFuncAttributes attr{};
  bool ok = false;
  if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess) ok = attr.ptxVersion >= 80 && attr.ptxVersion < 89;
  else (void)cudaGetLastError();
  if (dev < (int)ready.size()) ready[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
inline thread_local int GEMM80_LAST_MM128 = 0;

// Flat POD parameters for unified K=128, N=128 epilogue-fused BF16 mma.sync GEMM (48 KB static SMEM, XOR-swizzled).
struct Mm128Epi80Params {
  const __nv_bfloat16* A;
  const __nv_bfloat16* W;
  const float* bias;
  const __nv_bfloat16* gs;
  __nv_bfloat16* po;
  const float* base;
  float* out;
  const unsigned char* keep;
  size_t rows;
  int dimA;
  int dimB;
  int gsStride;
  int perRow;
  int tilesPerCta;
  float invKeep;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void g80Cp16(void* d, const void* s, bool on) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(d);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(a), "l"(s), "r"(on ? 16 : 0) : "memory");
}
__device__ __forceinline__ void g80CpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void g80CpWait0()  { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void g80Ld4(uint32_t* r, const uint16_t* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void g80LdT2(uint32_t& b0, uint32_t& b1, const uint16_t* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
}
__device__ __forceinline__ void g80Mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Unified K=128, N=128 BF16 mma.sync GEMM with fused epilogue:
//   MODE 0: TriOutGateResid (po = bf(A@W+bias), out = base + drop(po * gs))
//   MODE 1: GridOutResid    (out[dst] = base[dst] + drop(A@W+bias), optional 2D transpose SWAP)
// Exact 48 KB static SMEM (32 KB Ws + 16 KB union{As, stg}), XOR-swizzled (0 bank conflicts),
// 1 barrier for all K=128, 78-80 regs, 0 B spills, 3 CTAs/SM on sm_80 (164 KB), 2 CTAs/SM on sm_86 (100 KB).
template <bool TRANS, int MODE, bool SWAP>
__global__ void __launch_bounds__(256, 3)
mm128x128Epi80K(Mm128Epi80Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64;
  __shared__ __align__(16) uint16_t Ws[128 * 128];
  __shared__ __align__(16) union {
    uint16_t As[64 * 128];
    float    stgF[32 * 128];
  } u;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;

  const uint16_t* Wp = reinterpret_cast<const uint16_t*>(p.W);
  const uint16_t* Ap = reinterpret_cast<const uint16_t*>(p.A);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 4, c8 = idx & 15;
    g80Cp16(Ws + r * 128 + ((c8 ^ (r & 7)) << 3), Wp + (size_t)r * 128 + (c8 << 3), true);
  }
  g80CpCommit();
  g80CpWait0();
  __syncthreads();

  float bv[4] = {0.f, 0.f, 0.f, 0.f};
  if constexpr (MODE != 0) {
    if (p.bias) {
      const float4 b4 = *reinterpret_cast<const float4*>(p.bias + lane * 4);
      bv[0] = b4.x; bv[1] = b4.y; bv[2] = b4.z; bv[3] = b4.w;
    }
  }

  const size_t nTiles = (p.rows + BM - 1) / BM;
  const size_t tStart = (size_t)blockIdx.x * (size_t)p.tilesPerCta;
  const size_t tEnd = (tStart + (size_t)p.tilesPerCta < nTiles) ? (tStart + (size_t)p.tilesPerCta) : nTiles;

  for (size_t ti = tStart; ti < tEnd; ++ti) {
    const size_t r0 = ti * BM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 4, c8 = idx & 15;
      const size_t gr = r0 + (size_t)r;
      g80Cp16(u.As + r * 128 + ((c8 ^ (r & 7)) << 3),
              Ap + (gr < p.rows ? gr : (p.rows - 1)) * 128 + (c8 << 3), gr < p.rows);
    }
    g80CpCommit();
    g80CpWait0();
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    const int aRow = wm * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int aC8Base = lane >> 4;
    const int bRowT = (lane & 7) + (lane >> 4) * 8;
    const int bC8Half = (lane >> 3) & 1;

#pragma unroll
    for (int k = 0; k < 128; k += 16) {
      uint32_t af[4];
      const int aC8 = (k >> 3) + aC8Base;
      g80Ld4(af, u.As + aRow * 128 + ((aC8 ^ (aRow & 7)) << 3));
      if constexpr (TRANS) {
        const int bC8 = (k >> 3) + bC8Half;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int wRow = wn * 64 + np * 16 + bRowT;
          uint32_t bf4[4];
          g80Ld4(bf4, Ws + wRow * 128 + ((bC8 ^ (wRow & 7)) << 3));
          g80Mma16(acc[2 * np],     af, bf4[0], bf4[1]);
          g80Mma16(acc[2 * np + 1], af, bf4[2], bf4[3]);
        }
      } else {
        const int wRow = k + (lane & 15);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int wC8 = (wn * 8) + j;
          uint32_t b0, b1;
          g80LdT2(b0, b1, Ws + wRow * 128 + ((wC8 ^ (wRow & 7)) << 3));
          g80Mma16(acc[j], af, b0, b1);
        }
      }
    }
    __syncthreads();

    if constexpr (MODE == 0) {
      const int rA = wm * 16 + g, rB = rA + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c = wn * 64 + j * 8 + 2 * t;
        const int c8 = c >> 3, cl = c & 7;
        // Match base linearFwdBf(Y=bf) -> ltLinear(bias=toBf(l.b.w)): round bias to BF16 before adding.
        const float b0 = p.bias ? __bfloat162float(__float2bfloat16(p.bias[c])) : 0.f;
        const float b1 = p.bias ? __bfloat162float(__float2bfloat16(p.bias[c + 1])) : 0.f;
        const __nv_bfloat162 r0v = __floats2bfloat162_rn(acc[j][0] + b0, acc[j][1] + b1);
        const __nv_bfloat162 r1v = __floats2bfloat162_rn(acc[j][2] + b0, acc[j][3] + b1);
        *reinterpret_cast<uint32_t*>(u.As + rA * 128 + ((c8 ^ (rA & 7)) << 3) + cl) = *reinterpret_cast<const uint32_t*>(&r0v);
        *reinterpret_cast<uint32_t*>(u.As + rB * 128 + ((c8 ^ (rB & 7)) << 3) + cl) = *reinterpret_cast<const uint32_t*>(&r1v);
      }
      __syncthreads();
      const int c0 = lane * 4, c8 = c0 >> 3, cl = c0 & 7;
      for (int j = warp; j < BM; j += 8) {
        const size_t r = r0 + (size_t)j;
        if (r >= p.rows) break;
        const uint2 pv = *reinterpret_cast<const uint2*>(u.As + j * 128 + ((c8 ^ (j & 7)) << 3) + cl);
        *reinterpret_cast<uint2*>(p.po + r * 128 + c0) = pv;
        const uint2 gv = *reinterpret_cast<const uint2*>(p.gs + r * (size_t)p.gsStride + c0);
        const uint32_t pw[2] = {pv.x, pv.y}, gw[2] = {gv.x, gv.y};
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t x = pw[i >> 1], y = gw[i >> 1];
          v[i] = __uint_as_float(i & 1 ? x & 0xffff0000u : x << 16) *
                 __uint_as_float(i & 1 ? y & 0xffff0000u : y << 16);
        }
        if (p.keep) {
          const size_t keepRow = p.perRow ? (r % (size_t)p.dimB) : (r / (size_t)p.dimB);
          const unsigned kw = *reinterpret_cast<const unsigned*>(p.keep + keepRow * 128 + c0);
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = ((kw >> (8 * i)) & 0xff) == 0 ? 0.f : v[i] * p.invKeep;
        }
        if (p.base) {
          const float4 b4 = *reinterpret_cast<const float4*>(p.base + r * 128 + c0);
          *reinterpret_cast<float4*>(p.out + r * 128 + c0) =
              make_float4(b4.x + v[0], b4.y + v[1], b4.z + v[2], b4.w + v[3]);
        } else {
          *reinterpret_cast<float4*>(p.out + r * 128 + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
      }
      if (ti + 1 < tEnd) __syncthreads();
    } else {
      const int c0 = lane * 4;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if ((wm >> 1) == half) {
          const int rb0 = (wm & 1) * 16 + g, rb1 = rb0 + 8;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int c = wn * 64 + j * 8 + 2 * t;
            const int c4 = c >> 2, cl = c & 3;
            *reinterpret_cast<float2*>(u.stgF + rb0 * 128 + ((c4 ^ (rb0 & 7)) << 2) + cl) = make_float2(acc[j][0], acc[j][1]);
            *reinterpret_cast<float2*>(u.stgF + rb1 * 128 + ((c4 ^ (rb1 & 7)) << 2) + cl) = make_float2(acc[j][2], acc[j][3]);
          }
        }
        __syncthreads();
        const size_t rHalf = r0 + (size_t)(half * 32);
        int curA = 0, curB = 0;
        if constexpr (SWAP) {
          const size_t rFirst = rHalf + (size_t)warp;
          if (rFirst < p.rows) {
            curA = (int)(rFirst / (size_t)p.dimB);
            curB = (int)(rFirst - (size_t)curA * (size_t)p.dimB);
          }
        }
        for (int j = warp; j < 32; j += 8) {
          const size_t r = rHalf + (size_t)j;
          if (r >= p.rows) break;
          const float4 v4 = *reinterpret_cast<const float4*>(u.stgF + j * 128 + ((lane ^ (j & 7)) << 2));
          float v[4] = {v4.x + bv[0], v4.y + bv[1], v4.z + bv[2], v4.w + bv[3]};
          size_t dstR = r;
          if constexpr (SWAP) {
            dstR = (size_t)curB * (size_t)p.dimA + (size_t)curA;
            if (p.keep) {
              const size_t keepRow = p.perRow ? (size_t)curA : (size_t)curB;
              const unsigned kw = *reinterpret_cast<const unsigned*>(p.keep + keepRow * 128 + c0);
#pragma unroll
              for (int i = 0; i < 4; ++i) v[i] = ((kw >> (8 * i)) & 0xff) == 0 ? 0.f : v[i] * p.invKeep;
            }
            curB += 8;
            while (curB >= p.dimB) { curB -= p.dimB; ++curA; }
          } else {
            if (p.keep) {
              const size_t keepRow = p.perRow ? (r % (size_t)p.dimB) : (r / (size_t)p.dimB);
              const unsigned kw = *reinterpret_cast<const unsigned*>(p.keep + keepRow * 128 + c0);
#pragma unroll
              for (int i = 0; i < 4; ++i) v[i] = ((kw >> (8 * i)) & 0xff) == 0 ? 0.f : v[i] * p.invKeep;
            }
          }
          if (p.base) {
            const float4 b4 = *reinterpret_cast<const float4*>(p.base + dstR * 128 + c0);
            *reinterpret_cast<float4*>(p.out + dstR * 128 + c0) =
                make_float4(b4.x + v[0], b4.y + v[1], b4.z + v[2], b4.w + v[3]);
          } else {
            *reinterpret_cast<float4*>(p.out + dstR * 128 + c0) = make_float4(v[0], v[1], v[2], v[3]);
          }
        }
        if (half == 0 || ti + 1 < tEnd) __syncthreads();
      }
    }
  }
#endif
}

inline bool mm128TriOutGateResid80(const Linear& l, const bf* cn, const bf* gs, int gsStride, bf* po,
                                   const float* base, float* out, const unsigned char* keep,
                                   int dimA, int dimB, bool perRow, float rate) {
  const size_t rows = (size_t)dimA * (size_t)dimB;
  if (l.K != 128 || l.N != 128 || !rows || (gsStride & 7) || (keep && rate >= 1.f)) return false;
  if (((uintptr_t)cn | (uintptr_t)gs | (uintptr_t)po | (uintptr_t)out) & 15) return false;
  if ((base && ((uintptr_t)base & 15)) || (l.hasBias && ((uintptr_t)l.b.w & 15)) || (keep && ((uintptr_t)keep & 3))) return false;
  const bool canRun = l.trans
      ? gemm80CanRunSm80Slot<0>(reinterpret_cast<const void*>(mm128x128Epi80K<true, 0, false>))
      : gemm80CanRunSm80Slot<1>(reinterpret_cast<const void*>(mm128x128Epi80K<false, 0, false>));
  if (!canRun) return false;
  Scratch sc;
  const bf* W = toBf(l.w.w, (size_t)128 * 128);
  if ((uintptr_t)W & 15) return false;
  const size_t nTiles = (rows + 63) / 64;
  const int tpc = nTiles >= 2592 ? 4 : nTiles >= 1296 ? 2 : 1;
  const unsigned gr = (unsigned)((nTiles + (size_t)tpc - 1) / (size_t)tpc);
  Mm128Epi80Params p{cn, W, l.hasBias ? l.b.w : nullptr, gs, po, base, out, keep, rows, dimA, dimB, gsStride,
                     perRow ? 1 : 0, tpc, keep ? 1.f / (1.f - rate) : 1.f};
  if (l.trans) mm128x128Epi80K<true,  0, false><<<gr, 256, 0, STREAM>>>(p);
  else         mm128x128Epi80K<false, 0, false><<<gr, 256, 0, STREAM>>>(p);
  GEMM80_LAST_MM128 = 1;
  return true;
}

inline bool mm128GridOutResid80(const bf* og, const float* wFloat, bool trans, const float* bias,
                                const float* base, float* out, const unsigned char* keep,
                                int dimA, int dimB, bool swap, bool perRow, float rate) {
  const size_t rows = (size_t)dimA * (size_t)dimB;
  if (!rows || (keep && rate >= 1.f)) return false;
  if (((uintptr_t)og | (uintptr_t)out) & 15) return false;
  if ((base && ((uintptr_t)base & 15)) || (bias && ((uintptr_t)bias & 15)) || (keep && ((uintptr_t)keep & 3))) return false;
  const bool canRun = trans
      ? (swap ? gemm80CanRunSm80Slot<2>(reinterpret_cast<const void*>(mm128x128Epi80K<true, 1, true>))
              : gemm80CanRunSm80Slot<3>(reinterpret_cast<const void*>(mm128x128Epi80K<true, 1, false>)))
      : (swap ? gemm80CanRunSm80Slot<4>(reinterpret_cast<const void*>(mm128x128Epi80K<false, 1, true>))
              : gemm80CanRunSm80Slot<5>(reinterpret_cast<const void*>(mm128x128Epi80K<false, 1, false>)));
  if (!canRun) return false;
  Scratch sc;
  const bf* W = toBf(wFloat, (size_t)128 * 128);
  if ((uintptr_t)W & 15) return false;
  const size_t nTiles = (rows + 63) / 64;
  const int tpc = nTiles >= 2592 ? 4 : nTiles >= 1296 ? 2 : 1;
  const unsigned gr = (unsigned)((nTiles + (size_t)tpc - 1) / (size_t)tpc);
  Mm128Epi80Params p{og, W, bias, nullptr, nullptr, base, out, keep, rows, dimA, dimB, 0,
                     perRow ? 1 : 0, tpc, keep ? 1.f / (1.f - rate) : 1.f};
  if (trans) {
    if (swap) mm128x128Epi80K<true,  1, true> <<<gr, 256, 0, STREAM>>>(p);
    else      mm128x128Epi80K<true,  1, false><<<gr, 256, 0, STREAM>>>(p);
  } else {
    if (swap) mm128x128Epi80K<false, 1, true> <<<gr, 256, 0, STREAM>>>(p);
    else      mm128x128Epi80K<false, 1, false><<<gr, 256, 0, STREAM>>>(p);
  }
  GEMM80_LAST_MM128 = 2;
  return true;
}
#endif
template <class DX>
inline void linearBwdBf(Linear& l, const bf* x, const bf* dy, DX* dx, size_t rows, bool accumulate = false) {
  if (l.trans) mmATBf(dy, x, l.w.g, (int)rows, l.N, l.K);
  else mmATBf(x, dy, l.w.g, (int)rows, l.K, l.N);
  if (l.hasBias) colSumBf(l.b.g, dy, rows, l.N, l.N);
  if (!dx) return;
  Scratch scratch;
  const bf* w = toBf(l.w.w, (size_t)l.K * l.N);
  if (l.trans) mmBf(dy, w, dx, (int)rows, l.N, l.K, accumulate ? 1.f : 0.f);
  else mmBTBf(dy, w, dx, (int)rows, l.K, l.N, accumulate ? 1.f : 0.f);
}
#endif

// ---------------------------------------------------------------- a device dot product, in double
__global__ void dotK(const real* a, const real* b, size_t n, double* out) {
  double s = 0;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x)
    s += (double)a[t] * b[t];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, s);
}
inline double dot(const real* a, const real* b, size_t n) {
  static double* acc = nullptr;
  if (!acc) GK(cudaMalloc(&acc, 8));
  GK(cudaMemsetAsync(acc, 0, 8, STREAM));
  dotK<<<(unsigned)std::min<size_t>(blocks(n), 1024), 256, 0, STREAM>>>(a, b, n, acc);
  double h; GK(cudaMemcpyAsync(&h, acc, 8, cudaMemcpyDeviceToHost, STREAM));
  GK(cudaStreamSynchronize(STREAM));
  return h;
}
__global__ void axpyR(real* y, const real* x, real a, size_t n) {     // y += a x
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] += a * x[t];
}

// ---------------------------------------------------------------- comparisons for the gates
template <class A, class B> inline double relRms(const std::vector<A>& a, const std::vector<B>& b) {
  if (a.size() != b.size()) return NAN;
  double num = 0, den = 0;
  bool different = false;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    if (!std::isfinite(x) || !std::isfinite(y)) {
      fprintf(stderr, "relRms: non-finite input at %zu (%g, %g)\n", i, x, y);
      return NAN;
    }
    const double d = x - y;
    different |= x != y;  // a nonzero difference can square to zero
    num += d * d; den += y * y;
  }
  if (!std::isfinite(num) || !std::isfinite(den)) return NAN;
  if (den == 0) return different ? INFINITY : 0.0;
  const double ratio = num / den;
  return std::isfinite(ratio) ? std::sqrt(ratio) : NAN;
}
inline std::vector<real> host(const real* d, size_t n) {
  std::vector<real> h(n);
  GK(cudaMemcpyAsync(h.data(), d, n * sizeof(real), cudaMemcpyDeviceToHost, STREAM));
  GK(cudaStreamSynchronize(STREAM));
  return h;
}

}  // namespace grad
