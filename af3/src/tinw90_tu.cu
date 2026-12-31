// Separate translation unit for Hopper wide-pair triangle-input kernels (tinw90.cuh).
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
static inline bool hopperKernels() { return true; }
static inline bool fp8TriHopper() { return false; }
static inline bool fp8Asked90() { return false; }
static __device__ __forceinline__ float sigmH(float v) {
  float th;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v));
  return fmaf(0.5f, th, 0.5f);
}

template <class K>
static inline void smemAttrNamed(K fn, size_t bytes, const char* name) {
  bool r = false;
  lf_tu::setSmemOnce(fn, r, bytes, name);
}

namespace tc5a {
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

#define LF_TINW90_TU 1
#include "tinw90.cuh"
#if LF_TOUTW16_TIN16
#include "touttin16_90.cuh"
#endif

namespace tinw90 {

#if LF_TOUTW16_TIN16
void tu_runToutTin16(int C, const __nv_bfloat16* prod, const float* gammaOut, const float* betaOut,
                     const half* wOutKMajor, __nv_bfloat16* pair,
                     const half* wIn, const float* lnScIn, const float* lnOfIn, const float* mask,
                     __nv_bfloat16* aIn, __nv_bfloat16* bIn, half* t2,
                     int n, int np, int Kout, int productsOut, int liveIn, unsigned* pvOvf, cudaStream_t stream) {
  gStream = stream;
  if (C == 320) launchToutTin16<320>(prod, gammaOut, betaOut, wOutKMajor, pair, wIn, lnScIn, lnOfIn, mask, aIn, bIn, t2, n, np, Kout, productsOut, liveIn, pvOvf);
#if (LF_TOUTW16_384 & 1)
  else if (C == 384) launchToutTin16<384>(prod, gammaOut, betaOut, wOutKMajor, pair, wIn, lnScIn, lnOfIn, mask, aIn, bIn, t2, n, np, Kout, productsOut, liveIn, pvOvf);
#endif
  else if (C == 448) launchToutTin16<448>(prod, gammaOut, betaOut, wOutKMajor, pair, wIn, lnScIn, lnOfIn, mask, aIn, bIn, t2, n, np, Kout, productsOut, liveIn, pvOvf);
  else {
    fprintf(stderr, "tinw90::tu_runToutTin16: unsupported width %d\n", C);
    exit(1);
  }
}
#endif

void tu_run16(int C, const half* x, const half* w, const float* mask, void* a, void* b, half* t2, int n, int np, bool tr,
              const __nv_bfloat16* pairBf, const float* lnSc, const float* lnOf, int live, bool t2b, unsigned* pvOvf, cudaStream_t stream) {
  gStream = stream;
  if (C == 320) run16<320>(x, w, mask, a, b, t2, n, np, tr, pairBf, lnSc, lnOf, live, t2b, pvOvf);
  else if (C == 384) run16<384>(x, w, mask, a, b, t2, n, np, tr, pairBf, lnSc, lnOf, live, t2b, pvOvf);
#if LF_TINW90_F16_C512
  else if (C == 512) run16<512>(x, w, mask, a, b, t2, n, np, tr, pairBf, lnSc, lnOf, live, t2b, pvOvf);
#endif
  else if (C == 448) run16<448>(x, w, mask, a, b, t2, n, np, tr, pairBf, lnSc, lnOf, live, t2b, pvOvf);
  else {
    fprintf(stderr, "tinw90::tu_run16: unsupported width %d (LF_TINW90_F16_C512=%d)\n", C, LF_TINW90_F16_C512);
    exit(1);
  }
}

}  // namespace tinw90
