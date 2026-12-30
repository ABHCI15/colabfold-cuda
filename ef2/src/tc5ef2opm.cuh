// One 128-pair cluster. Rank r supplies 64 rows of P and 128 columns of W.
// The two ranks each update all 256 channels of their own 64 rows.
#pragma once
#include "../../af3/src/kshard.h"
#include "tc5ef2opm.h"

#if LF_TC5_EF2_OPM
#include <climits>
#include <cstdint>

namespace tc5ef2opm {
namespace {
using B16 = __nv_bfloat16;
constexpr int Threads = 320, Stages = 3;
constexpr int Box = 64 * 64 * 2, Slot = 3 * Box;  // P, W low, W high
constexpr int Exchange = Stages * Slot, Bars = Exchange + 8 * 2048;
constexpr int Bytes = Bars + 128;
static_assert(Bytes <= 232448);
struct Params {
  CUtensorMap w;
  const half* P;
  const float *bias, *count;
  const B16* base;
  B16* pair;
  unsigned rows, T;
  float scale;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_EF2_OPM_NATIVE 1
#define LF_EF2_OPM_CLUSTER __cluster_dims__(2, 1, 1)
constexpr int Steps = 1024 / 64;
__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ uint32_t even(uint64_t* m) {
  uint32_t a;
  asm("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(a) : "r"(sa(m)));
  return a;
}
__device__ __forceinline__ void init(uint64_t* m, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(count) : "memory");
}
__device__ __forceinline__ void waitFor(uint64_t* m, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;"
               " @!p bra W; }" :: "r"(sa(m)), "r"(phase & 1) : "memory");
}
__device__ __forceinline__ void commitBoth(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// Four lanes per pair. Two 32-half runs, one for each c in this K64.
// Resolve j wrapping once, including when several i rows share a CTA.
__device__ __forceinline__ void gather(const Params& p, unsigned row0, unsigned char* sm,
                                       uint64_t* full, uint64_t* empty) {
  const unsigned tid = threadIdx.x, row = tid >> 2, v = tid & 3;
  const bool valid = row0 + row < p.rows;
  const unsigned q = valid ? row0 + row : 0, i = q / p.T, j = q - i * p.T;
  const size_t start = ((size_t)i * 32 * p.T + j) * 32 + v * 8;
  const size_t stride = (size_t)p.T * 32;
#pragma unroll 1
  for (int t = 0; t < Steps + Stages - 1; ++t) {
    if (t < Steps) {
      const int s = t % Stages;
      if (t >= Stages) waitFor(empty + s, t / Stages - 1);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const half* src = p.P + start + (2 * t + h) * stride;
        const unsigned off = row * 128 + ((v + 4 * h) ^ (row & 7)) * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sa(sm + s * Slot + off)), "l"(src), "r"(valid ? 16 : 0) : "memory");
      }
      asm volatile("cp.async.commit_group; cp.async.wait_group %0;" :: "n"(Stages - 1) : "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    if (t >= Stages - 1) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (!(tid & 31)) {
        const int ready = (t - (Stages - 1)) % Stages;
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                     :: "r"(even(full + ready)) : "memory");
      }
    }
  }
}

// The four local SW128 boxes across the cluster complete on rank zero.
__device__ __forceinline__ void weights(const CUtensorMap* w, int rank, unsigned char* sm,
                                        uint64_t* full, uint64_t* empty) {
#pragma unroll 1
  for (int t = 0; t < Steps; ++t) {
    const int s = t % Stages;
    if (t >= Stages) waitFor(empty + s, t / Stages - 1);
    if (!rank)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "r"(sa(full + s)), "r"(4 * Box) : "memory");
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                   "[%0], [%1, {%2, %3}], [%4];"
                   :: "r"(sa(sm + s * Slot + (1 + h) * Box)), "l"(w), "r"(rank * 128 + h * 64),
                      "r"(t * 64), "r"(even(full + s)) : "memory");
    }
  }
}

// SW128 with an eight-row stride. W is N-major, the next 64 columns
// start one box later. Both leading and stride offsets use 16-byte units.
__device__ __forceinline__ uint64_t desc(uint32_t addr, uint64_t leading) {
  return (addr >> 4) | (leading << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void project(uint32_t tm, uint32_t slot, int t) {
  constexpr uint32_t id = (8u << 24) | (32u << 17) | (1u << 16) | (1u << 4);  // M128 N256, B transposed, FP32
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint64_t a = desc(slot + k * 32, 1);
    const uint64_t b = desc(slot + Box + k * 2048, Box / 16);
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
                 " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(tm), "l"(a), "l"(b), "r"(id), "r"(t | k) : "memory");
  }
}

struct alignas(16) Halves { __half2 v[4]; };

// Each lane reads one TMEM row. Narrow at the original X boundary and
// exchange within the warp so four lanes update a contiguous 32-channel strip.
__device__ __forceinline__ void narrow(uint32_t addr, Halves* tile, int lane) {
  float a[32];
#define OPM_OUT4(i) "=f"(a[i]), "=f"(a[i+1]), "=f"(a[i+2]), "=f"(a[i+3])
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               " tcgen05.wait::ld.sync.aligned;"
               : OPM_OUT4(0), OPM_OUT4(4), OPM_OUT4(8), OPM_OUT4(12),
                 OPM_OUT4(16), OPM_OUT4(20), OPM_OUT4(24), OPM_OUT4(28) : "r"(addr) : "memory");
#undef OPM_OUT4
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    Halves x;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.v[i] = __floats2half2_rn(a[v * 8 + 2 * i], a[v * 8 + 2 * i + 1]);
    tile[lane * 4 + (v ^ ((lane >> 2) & 3))] = x;
  }
  __syncwarp();
}

__device__ __forceinline__ void update(const Params& p, unsigned row0, uint32_t tm, Halves* tile) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, v = lane & 3;
  // Layout B. Warps 0/1 own columns 0..127, warps 2/3 own 128..255.
  // The second warpgroup reads the upper 64 TMEM columns of each half.
  const uint32_t src = tm + ((warp & 3) << 21) + (warp >> 2) * 64;
  const int col = ((warp >> 1) & 1) * 128 + (warp >> 2) * 64 + v * 8;
  const unsigned first = row0 + (warp & 1) * 32 + (lane >> 2);
  float inv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned q = first + i * 8;
    inv[i] = q < p.rows ? 1.f / fmaxf(p.count[q], 1.f) : 0.f;
  }
#pragma unroll 1
  for (int j = 0; j < 64; j += 32) {
    float bias[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) bias[u] = p.bias[col + j + u];
    narrow(src + j, tile, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned q = first + i * 8;
      if (q < p.rows) {
        const int r = (lane >> 2) + i * 8;
        const Halves x = tile[r * 4 + (v ^ ((r >> 2) & 3))];
        const size_t offset = (size_t)q * 256 + col + j;
        // One owner per vector. An ordinary load also handles base == pair.
        const uint4 old = *reinterpret_cast<const uint4*>(p.base + offset);
        unsigned z[4] = {old.x, old.y, old.z, old.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float2 a = __half22float2(x.v[u]);
          const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z[u]));
          const auto y = __floats2bfloat162_rn(b.x + (a.x * p.scale + bias[2 * u]) * inv[i],
                                               b.y + (a.y * p.scale + bias[2 * u + 1]) * inv[i]);
          z[u] = *reinterpret_cast<const unsigned*>(&y);
        }
        *reinterpret_cast<uint4*>(p.pair + offset) = make_uint4(z[0], z[1], z[2], z[3]);
      }
    }
    __syncwarp();
  }
}
#else
#define LF_EF2_OPM_NATIVE 0
#define LF_EF2_OPM_CLUSTER
#endif

__global__ void __launch_bounds__(Threads) LF_EF2_OPM_CLUSTER
projectK(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_EF2_OPM_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + Bars);
  uint64_t *empty = full + Stages, *done = empty + Stages;
  uint32_t* allocation = reinterpret_cast<uint32_t*>(done + 1);
  const int tid = threadIdx.x, warp = tid >> 5, rank = blockIdx.x & 1;
  const unsigned row0 = blockIdx.x * 64u;
  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;"
                 :: "r"(sa(allocation)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (!tid) {
    for (int s = 0; s < Stages; ++s) {
      init(full + s, 2 * 8 + 1);  // eight gather warps per rank and one TMA expectation
      init(empty + s, 1);
    }
    init(done, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta; tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  after();
  const uint32_t tm = *allocation;
  // A fully padded rank still supplies W and zero rows, drains TMEM and frees it.
  if (warp < 8) {
    gather(p, row0, sm, full, empty);
    waitFor(done, 0);
    after();
    update(p, row0, tm, reinterpret_cast<Halves*>(sm + Exchange + warp * 2048));
  } else if (tid == 256) {
    weights(&p.w, rank, sm, full, empty);
  } else if (tid == 288 && !rank) {
#pragma unroll 1
    for (int t = 0; t < Steps; ++t) {
      const int s = t % Stages;
      waitFor(full + s, t / Stages);
      after();
      project(tm, sa(sm + s * Slot), t);
      if (t + Stages < Steps) commitBoth(empty + s);
    }
    commitBoth(done);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  if (warp == 9) {
    after();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(tm) : "memory");
  }
#else
  (void)p;
#endif
}
#else
;
#endif

#undef LF_EF2_OPM_NATIVE
#undef LF_EF2_OPM_CLUSTER

// Only an optional probe can decline. The caller checks earlier work before prepare.
bool probe(cudaError_t status) {
  if (status == cudaSuccess) return true;
  if (cudaPeekAtLastError() == status) (void)cudaGetLastError();
  return false;
}

bool configure(int dev, const half* w, CUtensorMap& map) {
  int major, minor, clusters, sms, limit;
  auto attr = [&](int& x, cudaDeviceAttr a) { return probe(cudaDeviceGetAttribute(&x, a, dev)); };
  if (!attr(major, cudaDevAttrComputeCapabilityMajor) || major != 10 ||
      !attr(minor, cudaDevAttrComputeCapabilityMinor) || minor != 0 ||
      !attr(clusters, cudaDevAttrClusterLaunch) || !clusters ||
      !attr(sms, cudaDevAttrMultiProcessorCount) || sms < 2 ||
      !attr(limit, cudaDevAttrMaxSharedMemoryPerBlockOptin) || limit < Bytes) return false;
  cudaFuncAttributes a{};
  if (!probe(cudaFuncGetAttributes(&a, projectK)) || a.binaryVersion != 100 || a.ptxVersion < 100 ||
      a.numRegs <= 4 || a.maxThreadsPerBlock < Threads ||
      a.requiredClusterWidth != 2 || a.requiredClusterHeight != 1 || a.requiredClusterDepth != 1 ||
      a.sharedSizeBytes > (size_t)(limit - Bytes) ||
      !probe(cudaFuncSetAttribute(projectK, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes))) return false;

  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult query{};
#if CUDART_VERSION >= 12050
  const auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &query);
#else
  const auto rc = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &query);
#endif
  if (!probe(rc) || query != cudaDriverEntryPointSuccess || !ptr) return false;
  const auto encode = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(ptr);
  const cuuint64_t dims[] = {256, 1024}, stride[] = {512};
  const cuuint32_t box[] = {64, 64}, step[] = {1, 1};
  return encode(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(w), dims, stride, box, step,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
}  // namespace

const CUtensorMap* prepare(Cache& cache, const half* P, const half* W, const float* bias, const float* count,
                           const B16* base, B16* pair, int S, int T, int C, int Hh, int Bi, cudaStream_t stream) {
  if (S <= 0 || T <= 0 || C != 256 || Hh != 32 || Bi <= 0 || Bi > T || (size_t)Bi * T > INT_MAX ||
      !P || !W || !bias || !count || !base || !pair ||
      (((uintptr_t)P | (uintptr_t)W | (uintptr_t)base | (uintptr_t)pair) & 15) ||
      (((uintptr_t)bias | (uintptr_t)count) & 3)) return nullptr;

  cudaStreamCaptureStatus capture{};
  int dev;
  if (!probe(cudaStreamIsCapturing(stream, &capture)) || capture == cudaStreamCaptureStatusInvalidated ||
      !probe(cudaGetDevice(&dev)) || dev < 0) return nullptr;
  const auto key = std::make_tuple(dev, stream, W);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capture != cudaStreamCaptureStatusNone) return nullptr;
  CUtensorMap map{};
  if (!configure(dev, W, map)) return nullptr;
  return &cache.emplace(key, map).first->second;
}

cudaError_t launch(const CUtensorMap& w, const half* P, const float* bias, const float* count,
                   const B16* base, B16* pair, int bi, int T, float scale, cudaStream_t stream) {
  const unsigned rows = (unsigned)bi * T;
  const Params p{w, P, bias, count, base, pair, rows, (unsigned)T, scale};
  projectK<<<2 * ((rows + 127) / 128), Threads, Bytes, stream>>>(p);
  return cudaGetLastError();
}
}  // namespace tc5ef2opm
#endif
