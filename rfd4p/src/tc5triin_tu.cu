// RFD4P triangle input, C=384 and H=256. Each cluster shares K64 activation
// slices across four plane tiles or the final three linear tiles.
#include "tc5triin.h"

#if LF_TC5_RFD4P_TRIIN
#include <cuda.h>
#include <climits>
#include <cstdint>

namespace rfd4p::tc5triin {
namespace {

constexpr int Threads = 192, Slice = 64 * 64 * 2;
constexpr int W = 2 * Slice, Exchange = W + 2 * Slice, Bars = Exchange + 8192;
constexpr int Bytes = Bars + 128;
static_assert(Bytes <= 49152);
struct Params {
  CUtensorMap mx, mw;
  Input in;
  const float2* uv;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TRIIN_NATIVE 1
#define LF_TRIIN_CLUSTER __cluster_dims__(2, 1, 1)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ uint64_t desc(uint32_t base) {
  // SW128, K-major. Each eight-row swizzle pattern starts on a KiB boundary.
  return ((base >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

__device__ __forceinline__ void init(uint64_t* m, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(count) : "memory");
}
__device__ __forceinline__ void expect(uint64_t* m, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(sa(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void waitFor(uint64_t* m, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;"
               " @!p bra W; }" :: "r"(sa(m)), "r"(phase) : "memory");
}
__device__ __forceinline__ uint32_t even(uint64_t* m) {
  uint32_t a;
  asm("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(a) : "r"(sa(m)));
  return a;
}
__device__ __forceinline__ void commitBoth(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void epiSync() { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }

// Both destinations are local. Both byte completions go to rank zero.
__device__ __forceinline__ void load2D(unsigned char* dst, const CUtensorMap* map, int k, int row, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];"
               :: "r"(sa(dst)), "l"(map), "r"(k), "r"(row), "r"(even(m)) : "memory");
}

__device__ __forceinline__ void mma(uint32_t d, uint32_t x, uint32_t w, bool accumulate) {
  constexpr uint32_t id = (8u << 24) | (16u << 17) | (1u << 4);  // M128 N128, f16 x f16 -> f32
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;"
               " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(d), "l"(desc(x)), "l"(desc(w)), "r"(id), "r"((unsigned)accumulate) : "memory");
}
__device__ __forceinline__ void read8(uint32_t addr, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                 "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void readWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

__device__ __forceinline__ bool pairOf(const Input& p, unsigned q, size_t& r) {
  if (q >= p.pairs) return false;
  if (!p.gnp) { r = q; return true; }
  const unsigned i = q / p.gnp, j = q - i * p.gnp;
  r = (size_t)i * p.gn + j;
  return i < p.gn && j < p.gn;
}

__device__ __forceinline__ void gather(const Input& p, unsigned row0, int k, unsigned char* dst) {
  const unsigned lane = threadIdx.x & 31, chunk = lane & 7;
#pragma unroll 1
  for (unsigned row = lane >> 3; row < 64; row += 4) {
    size_t r;
    const bool valid = pairOf(p, row0 + row, r);
    const unsigned off = row * 128 + (chunk ^ (row & 7)) * 16;
    const uint4 v = valid ? *reinterpret_cast<const uint4*>(p.x + r * 384 + k * 64 + chunk * 8)
                          : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(dst + off) = v;
  }
}

__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

template<bool RAW>
__device__ __forceinline__ void fix(float (&v)[8], const float2* uv, int col, float2 s) {
  if constexpr (RAW) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 c = uv[col + i];
      v[i] = (v[i] - s.x * c.x) * s.y + c.y;
    }
  }
}

// Layout B gives warp 0/1 the first 64 columns and warp 2/3 the second.
// Each pair of warps transposes 16 channels of each plane, 64 rows at a time.
template<bool RAW>
__device__ __forceinline__ void planes(const Params& p, unsigned row0, int t, uint32_t d,
                                       float2 s, float mask, half* buf) {
  const int row = threadIdx.x & 63, side = threadIdx.x >> 6;
  const int channel = t * 32 + side * 16;
  half* a = buf + side * 2048;
  half* b = a + 1024;
#pragma unroll 1
  for (int j = 0; j < 32; j += 8) {
    float v[8], g[8];
    read8(d + j, v);
    read8(d + j + 32, g);
    readWait();
    fix<RAW>(v, p.uv, channel * 4 + j, s);
    fix<RAW>(g, p.uv, channel * 4 + j + 32, s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int slot = (j / 2 + i) * 64 + row;
      a[slot] = __float2half(v[2*i] * sigmH(g[2*i]) * mask);
      b[slot] = __float2half(v[2*i+1] * sigmH(g[2*i+1]) * mask);
    }
  }
  epiSync();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int ch = i * 8 + (row >> 3), r8 = (row & 7) * 8;
    const unsigned q = row0 + r8;
    if (q < p.in.cs) {
      const size_t at = (channel + ch) * p.in.cs + q;
      *reinterpret_cast<uint4*>(p.in.a + at) = *reinterpret_cast<uint4*>(a + ch * 64 + r8);
      *reinterpret_cast<uint4*>(p.in.b + at) = *reinterpret_cast<uint4*>(b + ch * 64 + r8);
    }
  }
}

// Undo the K-major packer's 4x4 half2 permutation. Each warp exchanges
// four vectors per row so adjacent lanes write a contiguous 32-half strip.
template<bool RAW>
__device__ __forceinline__ void linear(const Params& p, unsigned row0, int t, uint32_t d,
                                       float2 s, uint32_t* buf) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int col = t * 128 + (warp >> 1) * 64;
  uint32_t* tmp = buf + warp * 512;
#pragma unroll 1
  for (int group = 0; group < 64; group += 32) {
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      float v[8];
      read8(d + group + j * 8, v);
      readWait();
      fix<RAW>(v, p.uv, col + group + j * 8, s);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t h;
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(v[2*i+1]), "f"(v[2*i]));
        tmp[j * 128 + i * 32 + (lane ^ (i * 8))] = h;
      }
    }
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int row = u * 8 + (lane >> 2), vec = lane & 3;
      const unsigned q = row0 + (warp & 1) * 32 + row;
      if (q < p.in.pairs) {
        const uint32_t* src = tmp + vec * 32 + (row ^ (vec * 8));
        half* dst = p.in.t2 + (size_t)q * 384 + (col - 1024 + group + vec * 8);
        *reinterpret_cast<uint4*>(dst) = make_uint4(src[0], src[128], src[256], src[384]);
      }
    }
    __syncwarp();
  }
}
#else
#define LF_TRIIN_NATIVE 0
#define LF_TRIIN_CLUSTER
#endif

// Keep both entry points visible in the generic PTX pass.
template<bool RAW>
__global__ void __launch_bounds__(Threads) LF_TRIIN_CLUSTER
triInK(const __grid_constant__ Params p) {
#if LF_TRIIN_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* xFull = reinterpret_cast<uint64_t*>(sm + Bars);
  uint64_t *xFree = xFull + 2, *wFull = xFree + 2, *wFree = wFull + 2, *done = wFree + 2;
  uint32_t* base = reinterpret_cast<uint32_t*>(done + 1);
  const int tid = threadIdx.x, warp = tid >> 5, rank = blockIdx.x & 1;
  const int first = (blockIdx.x / 2 % 3) * 4, count = first == 8 ? 3 : 4;
  const unsigned row0 = (blockIdx.x / 6 * 2 + rank) * 64u;
  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;"
                 :: "r"(sa(base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    init(done, 1);
    for (int i = 0; i < 2; ++i) {
      init(xFull + i, p.in.gnp ? 2 : 1); init(xFree + i, 1);
      init(wFull + i, 1); init(wFree + i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  before();
  __syncthreads();
  clusterSync();
  after();
  const uint32_t tm = *base;
  // Both ranks produce operands even when the last rank has no valid rows.
  // X advances once per K64, W once per tile within K64.
  if (warp == 4) {
    const int lane = tid & 31;
#pragma unroll 1
    for (int k = 0; k < 6; ++k) {
      const int xs = k & 1;
      unsigned char* x = sm + xs * Slice;
      if (k >= 2) waitFor(xFree + xs, ((k >> 1) - 1) & 1);
      if (p.in.gnp) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        gather(p.in, row0, k, x);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane)
          asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                       :: "r"(even(xFull + xs)) : "memory");
      } else if (!lane) {
        if (!rank) expect(xFull + xs, 2 * Slice);
        load2D(x, &p.mx, k * 64, row0, xFull + xs);
      }
      if (!lane) {
#pragma unroll 1
        for (int i = 0; i < count; ++i) {
          const int seq = k * count + i, ws = seq & 1;
          if (seq >= 2) waitFor(wFree + ws, ((seq >> 1) - 1) & 1);
          if (!rank) expect(wFull + ws, 2 * Slice);
          load2D(sm + W + ws * Slice, &p.mw, k * 64, (first + i) * 128 + rank * 64, wFull + ws);
        }
      }
      __syncwarp();
    }
  } else if (tid == 160 && !rank) {
#pragma unroll 1
    for (int k = 0; k < 6; ++k) {
      const int xs = k & 1;
      waitFor(xFull + xs, (k >> 1) & 1);
#pragma unroll 1
      for (int i = 0; i < count; ++i) {
        const int seq = k * count + i, ws = seq & 1;
        waitFor(wFull + ws, (seq >> 1) & 1);
        after();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          mma(tm + i * 64, sa(sm) + xs * Slice + j * 32,
              sa(sm) + W + ws * Slice + j * 32, k + j != 0);
        if (seq + 2 < 6 * count) commitBoth(wFree + ws);
      }
      if (k < 4) commitBoth(xFree + xs);
    }
    commitBoth(done);
  } else if (warp < 4) {
    size_t r;
    const bool valid = pairOf(p.in, row0 + (tid & 63), r);
    const float mask = valid ? (p.in.mask ? p.in.mask[r] : 1.f) : 0.f;
    float2 s = make_float2(0.f, 0.f);
    if constexpr (RAW) if (valid) s = p.in.stats[r];
    waitFor(done, 0);
    after();
#pragma unroll 1
    for (int i = 0; i < count; ++i) {
      const int t = first + i;
      const uint32_t d = tm + i * 64 + ((warp * 32u) << 16);
      if (t < 8) planes<RAW>(p, row0, t, d, s, mask, reinterpret_cast<half*>(sm + Exchange));
      else linear<RAW>(p, row0, t, d, s, reinterpret_cast<uint32_t*>(sm + Exchange));
      // All four warps finish reading the exchange before the next tile.
      epiSync();
    }
  }
  before();
  __syncthreads();
  clusterSync();
  if (warp == 5) {
    after();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(tm) : "memory");
  }
#else
  (void)p;
#endif
}

using Encode = decltype(&cuTensorMapEncodeTiled);
thread_local Encode encode = nullptr;
thread_local int device = -1;

bool ok(cudaError_t error) {
  if (error == cudaSuccess) return true;
  (void)cudaGetLastError();
  return false;
}

template<bool RAW>
bool configure(int maxOpt) {
  cudaFuncAttributes a{};
  return ok(cudaFuncGetAttributes(&a, triInK<RAW>)) && a.binaryVersion == 100 && a.ptxVersion >= 100 &&
         a.numRegs > 4 && a.maxThreadsPerBlock >= Threads && a.sharedSizeBytes <= (size_t)(maxOpt - Bytes) &&
         ok(cudaFuncSetAttribute(triInK<RAW>, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
}

bool map2D(CUtensorMap* map, const half* ptr, size_t rows) {
  const cuuint64_t dims[] = {384, rows}, stride[] = {768};
  const cuuint32_t box[] = {64, 64}, step[] = {1, 1};
  return encode(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(ptr), dims, stride, box, step,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

}  // namespace

bool ready(const Input& p, cudaStream_t stream) {
  if (!p.x || !p.a || !p.b || !p.t2 || !p.pairs || p.cs < p.pairs || p.cs > INT_MAX || (p.cs & 7) ||
      (((uintptr_t)p.x | (uintptr_t)p.a | (uintptr_t)p.b | (uintptr_t)p.t2) & 15) ||
      ((uintptr_t)p.mask & 3) || ((uintptr_t)p.stats & 7)) return false;
  if (p.gnp && (!p.gn || p.gn > p.gnp || (size_t)p.gnp * p.gnp != p.pairs)) return false;

  cudaStreamCaptureStatus capture{};
  int dev;
  if (!ok(cudaStreamIsCapturing(stream, &capture)) || capture == cudaStreamCaptureStatusInvalidated ||
      !ok(cudaGetDevice(&dev)) || dev < 0) return false;
  if (dev == device && encode) return true;
  if (capture != cudaStreamCaptureStatusNone) return false;

  int major, minor, cluster, sms, maxOpt;
  auto attr = [&](int& value, cudaDeviceAttr a) { return ok(cudaDeviceGetAttribute(&value, a, dev)); };
  if (!attr(major, cudaDevAttrComputeCapabilityMajor) || !attr(minor, cudaDevAttrComputeCapabilityMinor) ||
      major != 10 || minor != 0 || !attr(cluster, cudaDevAttrClusterLaunch) || !cluster ||
      !attr(sms, cudaDevAttrMultiProcessorCount) || sms < 2 ||
      !attr(maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin) || maxOpt < Bytes ||
      !configure<false>(maxOpt) || !configure<true>(maxOpt)) return false;
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult query{};
#if CUDART_VERSION >= 12050
  const auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &query);
#else
  const auto e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &query);
#endif
  if (!ok(e) || query != cudaDriverEntryPointSuccess || !ptr) return false;
  device = dev;
  encode = reinterpret_cast<Encode>(ptr);
  return true;
}

bool launch(const Input& p, const half* w, const float2* uv, cudaStream_t stream, cudaError_t& status) {
  if (!w || ((uintptr_t)w & 15) || (p.stats && !uv) || ((uintptr_t)uv & 7) || !ready(p, stream)) return false;
  Params args{};
  args.in = p;
  args.uv = uv;
  if (!map2D(&args.mw, w, 1408) || (!p.gnp && !map2D(&args.mx, p.x, p.pairs))) return false;
  const unsigned blocks = (unsigned)((p.pairs + 127) / 128) * 6;
  if (p.stats) triInK<true><<<blocks, Threads, Bytes, stream>>>(args);
  else triInK<false><<<blocks, Threads, Bytes, stream>>>(args);
  status = cudaGetLastError();
  return true;
}

}  // namespace rfd4p::tc5triin
#endif
