// A cluster keeps W[128][256] resident while it walks 128-row MSA tiles.
// Each CTA supplies 64 rows of X and 128 columns of W, and stores 64 full rows.
#pragma once
#include "../../af3/src/kshard.h"
#include "tc5ef2pwa.h"

#if LF_TC5_EF2_PWA_HERE
#include "../../af3/src/tc5optional.cuh"
#include <climits>
#include <map>
#include <tuple>

namespace tc5ef2pwa {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_PWA_NATIVE 1
#define LF_PWA_CLUSTER __cluster_dims__(2, 1, 1)
struct Barriers {
  uint64_t full[2], done[2], empty[2];
  uint32_t allocation;
};
static_assert(sizeof(Barriers) <= Bytes - Control);

__device__ __forceinline__ uint32_t sa(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void waitFor(uint64_t* b, unsigned phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;"
               " @!p bra W; }" :: "r"(sa(b)), "r"(phase & 1) : "memory");
}
__device__ __forceinline__ void after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  after();
}
// One arrival per warp at the even CTA, after the last store to X or load from TMEM.
__device__ __forceinline__ void publish(uint64_t* b, int lane) {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (!lane)
    asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %0, 0;"
                 " mbarrier.arrive.release.cluster.shared::cluster.b64 _, [a]; }" :: "r"(sa(b)) : "memory");
}

// SW128, two 64-column boxes of 128 rows. Four aligned vectors per thread.
__device__ __forceinline__ void weights(unsigned char* sm, const half* W, int rank) {
#pragma unroll
  for (int i = 0; i < 2048; i += Threads) {
    const int q = i + threadIdx.x, k = q / 16, v = q & 15;
    const int dst = (v >> 3) * (2 * Box) + k * 128 + ((v & 7) ^ (k & 7)) * 16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(sa(sm + dst)), "l"(W + k * 256 + rank * 128 + v * 8) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

// layerNormVK<128, B16, half>: four contiguous channels per lane, FP16 before MMA.
__device__ __forceinline__ uint2 norm(uint2 raw, float4 sc, float4 of) {
  const auto* x = reinterpret_cast<const __nv_bfloat16*>(&raw);
  const float2 a = ld2f(x), b = ld2f(x + 2);
  float v[4] = {a.x, a.y, b.x, b.y}, sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += v[i];
#pragma unroll
  for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(~0u, sum, i);
  const float mean = sum / 128;
  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { v[i] -= mean; var += v[i] * v[i]; }
#pragma unroll
  for (int i = 16; i; i >>= 1) var += __shfl_xor_sync(~0u, var, i);
  const float inv = rsqrtf(var / 128 + 1e-5f);
  return make_uint2(emuU32(__floats2half2_rn(v[0] * inv * sc.x + of.x, v[1] * inv * sc.y + of.y)),
                    emuU32(__floats2half2_rn(v[2] * inv * sc.z + of.z, v[3] * inv * sc.w + of.w)));
}

// Eight-row SW128 stride, 16-byte units. B is MN-major, with its next
// 64 columns 16 KiB away. A is K-major, in two 8 KiB boxes.
__device__ __forceinline__ uint64_t desc(uint32_t addr, uint64_t leading) {
  return (addr >> 4) | (leading << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void project(uint32_t tm, uint32_t x, uint32_t w, uint64_t* done) {
  constexpr uint32_t id = (8u << 24) | (32u << 17) | (1u << 16) | (1u << 4);  // M128 N256, transpose B, FP32
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint64_t a = desc(x + (k >> 2) * Box + (k & 3) * 32, 1);
    const uint64_t b = desc(w + k * 2048, 2 * Box / 16);
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
                 " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(tm), "l"(a), "l"(b), "r"(id), "r"(k) : "memory");
  }
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(done)), "h"((uint16_t)3) : "memory");
}

// Layout B splits N across two 64-lane halves of TMEM. Warps 4..7
// take the second 64 columns in each half. Exchange 32x16 strips so
// adjacent lanes store a whole 32-byte sector, even on a partial tile.
__device__ __forceinline__ void store(half* vg, unsigned rows, unsigned row0, uint32_t tm,
                                      uint4* tmp, int warp, int lane) {
  const uint32_t src = tm + ((warp & 3) << 21) + (warp >> 2) * 64;
  const int col = ((warp >> 1) & 1) * 128 + (warp >> 2) * 64 + (lane & 1) * 8;
#pragma unroll 1
  for (int j = 0; j < 64; j += 16) {
    float a[16];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 " tcgen05.wait::ld.sync.aligned;"
                 : "=f"(a[0]), "=f"(a[1]), "=f"(a[2]), "=f"(a[3]), "=f"(a[4]), "=f"(a[5]), "=f"(a[6]), "=f"(a[7]),
                   "=f"(a[8]), "=f"(a[9]), "=f"(a[10]), "=f"(a[11]), "=f"(a[12]), "=f"(a[13]), "=f"(a[14]), "=f"(a[15])
                 : "r"(src + j) : "memory");
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      uint32_t z[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) z[i] = emuU32(__floats2half2_rn(a[8*v + 2*i], a[8*v + 2*i + 1]));
      tmp[lane * 2 + (v ^ ((lane >> 2) & 1))] = make_uint4(z[0], z[1], z[2], z[3]);
    }
    __syncwarp();
#pragma unroll
    for (int r = lane >> 1; r < 32; r += 16) {
      const unsigned row = row0 + (warp & 1) * 32 + r;
      if (row < rows)
        *reinterpret_cast<uint4*>(vg + (size_t)row * 256 + col + j) = tmp[r * 2 + ((lane & 1) ^ ((r >> 2) & 1))];
    }
    __syncwarp();
  }
}
#else
#define LF_PWA_NATIVE 0
#define LF_PWA_CLUSTER
#endif

__global__ void __launch_bounds__(Threads, 2) LF_PWA_CLUSTER
projectK(const __grid_constant__ Buffers p, unsigned rows, unsigned tiles)
#if LF_OWN(0)
{
#if LF_PWA_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  auto& b = *reinterpret_cast<Barriers*>(sm + Control);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x & 1;
  weights(sm, p.W, rank);
  if (warp == 8) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;"
                 :: "r"(sa(&b.allocation)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (!tid) {
    for (int s = 0; s < 2; ++s) {
      init(b.full + s, 16);
      init(b.done + s, 1);
      init(b.empty + s, 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("cp.async.wait_group 0; fence.proxy.async.shared::cta;" ::: "memory");
  clusterSync();
  const uint32_t base = b.allocation;
  const unsigned first = blockIdx.x >> 1, stride = gridDim.x >> 1;
  if (warp >= 8) {
    const float4 sc = __ldg(reinterpret_cast<const float4*>(p.scale) + lane);
    const float4 of = __ldg(reinterpret_cast<const float4*>(p.offset) + lane);
#pragma unroll 1
    for (unsigned tile = first, t = 0; tile < tiles; tile += stride, ++t) {
      const unsigned s = t & 1, phase = t >> 1;
      unsigned char* x = sm + X + s * (2 * Box);
      // The previous MMA releases X independently of the readers of its result.
      if (phase) waitFor(b.done + s, phase - 1);
#pragma unroll 2
      for (int r = warp - 8; r < 64; r += 8) {
        const unsigned row = tile * 128 + rank * 64 + r;
        const int off = (lane >> 4) * Box + r * 128 + (((lane & 15) * 8) ^ ((r & 7) * 16));
        uint2 y = make_uint2(0, 0);
        if (row < rows) y = norm(__ldg(reinterpret_cast<const uint2*>(p.m) + (size_t)row * 32 + lane), sc, of);
        *reinterpret_cast<uint2*>(x + off) = y;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      publish(b.full + s, lane);
      if (tid == 256 && !rank) {
        waitFor(b.full + s, phase);
        if (phase) waitFor(b.empty + s, phase - 1);
        after();
        project(base + s * 128, sa(x), sa(sm), b.done + s);
      }
    }
  } else {
    auto* tmp = reinterpret_cast<uint4*>(sm + Exchange + warp * 1024);
#pragma unroll 1
    for (unsigned tile = first, t = 0; tile < tiles; tile += stride, ++t) {
      const unsigned s = t & 1;
      waitFor(b.done + s, t >> 1);
      after();
      store(p.vg, rows, tile * 128 + rank * 64, base + s * 128, tmp, warp, lane);
      if (tile + 2 * stride < tiles) publish(b.empty + s, lane);
    }
  }
  // Even a fully padded rank participates in all phases and the collective free.
  clusterSync();
  if (warp == 8)
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(base) : "memory");
#else
  (void)p; (void)rows; (void)tiles;
#endif
}
#else
;
#endif
#undef LF_PWA_NATIVE
#undef LF_PWA_CLUSTER

inline unsigned configure(int dev) {
  int major, minor, cluster, sms, limit;
  auto attr = [&](int& v, cudaDeviceAttr id) { return tc5opt::probe(cudaDeviceGetAttribute(&v, id, dev)); };
  if (!attr(major, cudaDevAttrComputeCapabilityMajor) || major != 10 ||
      !attr(minor, cudaDevAttrComputeCapabilityMinor) || minor != 0 ||
      !attr(cluster, cudaDevAttrClusterLaunch) || !cluster ||
      !attr(sms, cudaDevAttrMultiProcessorCount) || sms < 2 ||
      !attr(limit, cudaDevAttrMaxSharedMemoryPerBlockOptin) || limit < Bytes) return 0;
  cudaFuncAttributes a{};
  if (!tc5opt::probe(cudaFuncGetAttributes(&a, projectK)) || a.binaryVersion != 100 || a.ptxVersion < 100 ||
      a.numRegs <= 4 || a.maxThreadsPerBlock < Threads ||
      a.requiredClusterWidth != 2 || a.requiredClusterHeight != 1 || a.requiredClusterDepth != 1 ||
      a.sharedSizeBytes > (size_t)(limit - Bytes) ||
      !tc5opt::probe(cudaFuncSetAttribute(projectK, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes))) return 0;
  return (unsigned)sms / 2;
}

// Zero selects the existing projection for all chunks. Cache only the
// cluster cap, never the weights or the address of a scratch buffer.
inline unsigned prepare(const Buffers& p, bool hopper, int S, int T, int Sc, int Cm, int Wd, int heads, int d,
                        cudaStream_t stream) {
  if (hopper || S <= 0 || T <= 0 || Sc <= 0 || Sc > S || (size_t)Sc * T > INT_MAX ||
      Cm != 128 || Wd != 128 || heads != 8 || d != 16 ||
      !p.m || !p.scale || !p.offset || !p.W || !p.vg ||
      (((uintptr_t)p.m | (uintptr_t)p.scale | (uintptr_t)p.offset | (uintptr_t)p.W | (uintptr_t)p.vg) & 15) ||
      cudaPeekAtLastError() != cudaSuccess) return 0;
  int dev;
  cudaStreamCaptureStatus capture{};
  if (!tc5opt::probe(cudaStreamIsCapturing(stream, &capture)) || capture == cudaStreamCaptureStatusInvalidated ||
      !tc5opt::probe(cudaGetDevice(&dev)) || dev < 0) return 0;
  static LF_TLS std::map<std::tuple<int, cudaStream_t, const half*>, unsigned> cache;
  const auto key = std::make_tuple(dev, stream, p.W);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capture != cudaStreamCaptureStatusNone) return 0;
  const unsigned cap = configure(dev);
  if (!cap) return 0;
  static LF_TLS const bool hooked = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hooked;
  return cache.emplace(key, cap).first->second;
}

inline cudaError_t launch(Buffers p, size_t at, unsigned rows, unsigned cap, cudaStream_t stream) {
  const unsigned tiles = (rows + 127) / 128;
  p.m += at;
  projectK<<<2 * std::min(tiles, cap), Threads, Bytes, stream>>>(p, rows, tiles);
  return cudaPeekAtLastError();
}
}  // namespace tc5ef2pwa
#endif
