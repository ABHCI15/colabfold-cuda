// Separate translation unit for the all-byte token attention (tokw8.cuh).
#include "tu_common.cuh"

static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline void lfExit(int c) { exit(c); }
static inline bool hopperKernels() { return true; }
inline bool shortTail(int sms) {
  static const int forced = -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}

namespace tc5a {
inline lf_tu::TmaEncodeFn encoder() { return lf_tu::tmaEncoder(); }
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

template <class K, class... Args>
static inline void pdlLaunch(K kernel, dim3 grid, dim3 block, size_t smem, Args&&... args) {
  lf_tu::launchPdl(kernel, grid, block, smem, gStream, gPdl, std::forward<Args>(args)...);
}

#ifndef LF_TOKW8_E5
#define LF_TOKW8_E5 1
#endif
#include "flash90_kern.cuh"
#define LF_TOKW8_TU 1
#include "tokw8.cuh"
