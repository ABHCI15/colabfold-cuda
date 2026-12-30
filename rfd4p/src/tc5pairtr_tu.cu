// One cluster owns 128 pairs. Each CTA keeps its 64 rows of X and H in SW128
// shared memory and supplies 64 output channels of each weight tile.
#include "tc5pairtr.h"

#if LF_TC5_RFD4P_PAIRTR
#include <climits>

namespace rfd4p::tc5pairtr {
namespace {

constexpr int Threads = 192, Slice = 64 * 128;
constexpr int H = 3 * Slice, W1 = H + 2 * Slice, W2 = W1 + 6 * Slice, Bars = W2 + 6 * Slice;
struct Stage { uint64_t full, done; };
struct State {
  Stage up[2], down[2];
  uint64_t hidden[2];
  uint32_t base;
};
constexpr int Bytes = Bars + 128;
static_assert(sizeof(State) <= 128 && Bytes <= 232448);
struct Params { Maps weights; Input in; };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_PAIRTR_NATIVE 1
#define LF_PAIRTR_CLUSTER __cluster_dims__(2, 1, 1)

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
               " @!p bra W; }" :: "r"(sa(m)), "r"(phase) : "memory");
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
__device__ __forceinline__ void proxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// W1 [768][384] walks three K slices, W2 [384][768] three N tiles.
// The six local copies (three per CTA) complete one transaction on rank 0.
__device__ __forceinline__ void loadWeights(Stage& stage, unsigned char* dst, const CUtensorMap* map,
                                            int rank, int t, bool up) {
  if (t >= 2) waitFor(&stage.done, ((t >> 1) - 1) & 1);
  if (!rank)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(sa(&stage.full)), "r"(6 * Slice) : "memory");
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int k = (up ? i : t) * 128, row = (up ? t : i) * 128 + rank * 64;
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sa(dst + i * Slice)), "l"(map), "r"(k), "r"(row), "r"(even(&stage.full)) : "memory");
  }
}

__device__ __forceinline__ uint64_t desc(uint32_t a) {
  // K-major, SW128, eight rows per 1024-byte pattern.
  return ((a >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void product(uint32_t d, uint32_t a, uint32_t b, bool accumulate) {
  // M128 N128 K32, both type fields zero (E4M3), FP32 accumulator.
  constexpr uint32_t id = (8u << 24) | (16u << 17) | (1u << 4);
#pragma unroll
  for (int j = 0; j < 128; j += 32) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0;"
                 " tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(desc(a + j)), "l"(desc(b + j)), "r"(id),
                    "r"((unsigned)(accumulate || j)) : "memory");
  }
}

// Layout B splits N over the two 64-lane halves of each CTA's TMEM.
// Two up slots [0,128) and three persistent down tiles [128,320).
__device__ __forceinline__ void issue(State& s, uint32_t sm, uint32_t tm) {
  // U0 U1 D0 U2 D1 ... U5 D4 D5. D(t) waits for both CTAs to finish
  // reading U(t), so U(t+2) can safely reuse the same TMEM columns.
#pragma unroll 1
  for (int step = 0; step <= 6; ++step) {
    if (step < 6) {
      const int b = step & 1;
      waitFor(&s.up[b].full, (step >> 1) & 1);
      after();
#pragma unroll
      for (int k = 0; k < 3; ++k)
        product(tm + b * 64, sm + k * Slice, sm + W1 + (3 * b + k) * Slice, k != 0);
      commitBoth(&s.up[b].done);
    }
    if (step) {
      const int t = step - 1, b = t & 1;
      waitFor(&s.hidden[b], (t >> 1) & 1);
      waitFor(&s.down[b].full, (t >> 1) & 1);
      after();
#pragma unroll
      for (int n = 0; n < 3; ++n)
        product(tm + 128 + n * 64, sm + H + b * Slice, sm + W2 + (3 * b + n) * Slice, t != 0);
      commitBoth(&s.down[b].done);
    }
  }
}

__device__ __forceinline__ void read16(uint32_t d, float (&v)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                 "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(d) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ uint16_t pack(float lo, float hi) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
  return pair;
}

__device__ __forceinline__ int sw(int row, int vec) {
  return row * 128 + ((vec ^ (row & 7)) * 16);
}

__device__ __forceinline__ void stageX(const Input& p, unsigned row0, unsigned char* sm) {
  // X can move between calls without rebuilding either weight map.
#pragma unroll
  for (int i = 0; i < 12; ++i) {
    const int q = threadIdx.x + 128 * i, row = q / 24, vec = q % 24;
    const size_t r = row0 + row;
    const uint4 v = r < p.rows ? *reinterpret_cast<const uint4*>(p.x + r * 384 + vec * 16)
                               : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(sm + (vec / 8) * Slice + sw(row, vec & 7)) = v;
  }
}

__device__ __forceinline__ void activate(const Input& p, uint32_t d, unsigned char* h, int t) {
  const int row = threadIdx.x & 63, side = threadIdx.x >> 6;
#pragma unroll
  for (int j = 0; j < 64; j += 16) {
    float v[16];
    read16(d + j, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float x = __fmul_rn(v[i], p.up);
      if (p.b1) x += __bfloat162float(p.b1[t * 128 + side * 64 + j + i]);
      v[i] = fmaxf(0.f, x) * p.hScale;
    }
    uint32_t u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      u[i] = pack(v[4*i], v[4*i+1]) | ((uint32_t)pack(v[4*i+2], v[4*i+3]) << 16);
    *reinterpret_cast<uint4*>(h + sw(row, side * 4 + j / 16)) = make_uint4(u[0], u[1], u[2], u[3]);
  }
}

__device__ __forceinline__ void residual(const Input& p, uint32_t d, size_t r) {
  const bool live = r < p.rows && (!p.mask || p.mask[r] != 0.f);
  const int side = threadIdx.x >> 6;
  struct alignas(16) Vec { half h[8]; };
#pragma unroll 1
  for (int j = 0; j < 192; j += 16) {
    float v[16];
    read16(d + j, v);  // warp-uniform, including the final partial tile
    if (live) {
#pragma unroll
      for (int k = 0; k < 16; k += 8) {
        const int col = (j / 64) * 128 + side * 64 + j % 64 + k;
        Vec* z = reinterpret_cast<Vec*>(p.z + r * 384 + col);
        Vec a = *z;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          // Lt includes C before the bias for beta=1. With beta=0 the
          // separate masked add consumes FP16, even with a null mask.
          const float prev = __half2float(a.h[i]);
          float out = __fmul_rn(v[k + i], p.down);
          if (p.allLive) out += prev;
          if (p.b2) out += __half2float(p.b2[col + i]);
          if (!p.allLive) out = prev + __half2float(__float2half_rn(out));
          a.h[i] = __float2half_rn(out);
        }
        *z = a;
      }
    }
  }
}
#else
#define LF_PAIRTR_NATIVE 0
#define LF_PAIRTR_CLUSTER
#endif

// Keep a matching entry in the generic PTX pass of a multi-arch build.
__global__ void __launch_bounds__(Threads) LF_PAIRTR_CLUSTER
pairTrK(const __grid_constant__ Params p) {
#if LF_PAIRTR_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  State& s = *reinterpret_cast<State*>(sm + Bars);
  const int tid = threadIdx.x, warp = tid >> 5, rank = blockIdx.x & 1;
  const unsigned row0 = blockIdx.x * 64u;
  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;"
                 :: "r"(sa(&s.base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (tid == 128) {
    for (int b = 0; b < 2; ++b) {
      init(&s.up[b].full, 1); init(&s.up[b].done, 1);
      init(&s.down[b].full, 1); init(&s.down[b].done, 1);
      init(&s.hidden[b], 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (warp < 4) stageX(p.in, row0, sm);
  proxy();
  before();
  __syncthreads();
  clusterSync();
  after();
  const uint32_t tm = s.base;
  if (tid == 128) {
#pragma unroll 1
    for (int t = 0; t < 6; ++t) {
      const int b = t & 1;
      loadWeights(s.up[b], sm + W1 + b * 3 * Slice, &p.weights.w1, rank, t, true);
      loadWeights(s.down[b], sm + W2 + b * 3 * Slice, &p.weights.w2, rank, t, false);
    }
  } else if (tid == 160 && !rank) {
    issue(s, sa(sm), tm);
  } else if (warp < 4) {
    const uint32_t d = tm + ((warp * 32u) << 16);
#pragma unroll 1
    for (int t = 0; t < 6; ++t) {
      const int b = t & 1;
      waitFor(&s.up[b].done, (t >> 1) & 1);
      if (t >= 2) waitFor(&s.down[b].done, ((t >> 1) - 1) & 1);
      after();
      activate(p.in, d + b * 64, sm + H + b * Slice, t);
      proxy();
      before();
      asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
      if (!tid)
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                     :: "r"(even(&s.hidden[b])) : "memory");
    }
    // Each slot has completed three phases (0, 1, 0).
    waitFor(&s.down[0].done, 0);
    waitFor(&s.down[1].done, 0);
    after();
    residual(p.in, d + 128, row0 + (tid & 63));
  }
  before();
  __syncthreads();
  clusterSync();
  if (warp == 5) {
    after();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#else
  (void)p;
#endif
}

// The caller checks the pending error before any optional runtime probes.
bool probe(cudaError_t rc) {
  if (rc == cudaSuccess) return true;
  if (cudaPeekAtLastError() == rc) (void)cudaGetLastError();
  return false;
}

bool prepare(Maps& maps, int dev, const void* w1, const void* w2) {
  int major, minor, cluster, sms, optin;
  auto attr = [&](int& v, cudaDeviceAttr key) { return probe(cudaDeviceGetAttribute(&v, key, dev)); };
  if (!attr(major, cudaDevAttrComputeCapabilityMajor) || !attr(minor, cudaDevAttrComputeCapabilityMinor) ||
      major != 10 || minor != 0 || !attr(cluster, cudaDevAttrClusterLaunch) || !cluster ||
      !attr(sms, cudaDevAttrMultiProcessorCount) || sms < 2 ||
      !attr(optin, cudaDevAttrMaxSharedMemoryPerBlockOptin) || optin < Bytes) return false;
  cudaFuncAttributes a{};
  if (!probe(cudaFuncGetAttributes(&a, pairTrK)) || a.binaryVersion != 100 || a.ptxVersion < 100 ||
      a.numRegs <= 4 || a.maxThreadsPerBlock < Threads ||
      a.requiredClusterWidth != 2 || a.requiredClusterHeight != 1 || a.requiredClusterDepth != 1 ||
      a.sharedSizeBytes > (size_t)(optin - Bytes) ||
      !probe(cudaFuncSetAttribute(pairTrK, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes))) return false;

  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult query{};
#if CUDART_VERSION >= 12050
  const auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &query);
#else
  const auto rc = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &query);
#endif
  if (!probe(rc) || query != cudaDriverEntryPointSuccess || !ptr) return false;
  auto encode = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(ptr);
  auto map = [&](CUtensorMap& m, const void* w, cuuint64_t k, cuuint64_t n) {
    const cuuint64_t dims[] = {k, n}, stride[] = {k};
    const cuuint32_t box[] = {128, 64}, step[] = {1, 1};
    return encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(w), dims, stride, box, step,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  return map(maps.w1, w1, 384, 768) && map(maps.w2, w2, 768, 384);
}

}  // namespace

bool launch(Cache& cache, const Input& in, int P, int hidden, const void* w1, const void* w2,
            cudaStream_t stream, cudaError_t& status) {
  if (P != 384 || hidden != 768 || in.rows <= 64 || in.rows > INT_MAX ||
      !in.x || !in.z || !w1 || !w2 ||
      (((uintptr_t)in.x | (uintptr_t)in.z | (uintptr_t)w1 | (uintptr_t)w2) & 15) ||
      (((uintptr_t)in.b1 | (uintptr_t)in.b2) & 1) || ((uintptr_t)in.mask & 3)) return false;

  cudaStreamCaptureStatus capture{};
  int dev;
  if (!probe(cudaStreamIsCapturing(stream, &capture)) || capture == cudaStreamCaptureStatusInvalidated ||
      !probe(cudaGetDevice(&dev)) || dev < 0) return false;
  const auto key = std::make_tuple(dev, (uintptr_t)stream, (uintptr_t)w1, (uintptr_t)w2);
  auto it = cache.find(key);
  if (it == cache.end()) {
    Maps maps{};
    if (capture != cudaStreamCaptureStatusNone || !prepare(maps, dev, w1, w2)) return false;
    it = cache.emplace(key, maps).first;
  }
  const unsigned blocks = (unsigned)((in.rows + 127) / 128) * 2;
  const Params p{it->second, in};
  pairTrK<<<blocks, Threads, Bytes, stream>>>(p);
  status = cudaGetLastError();
  return true;
}

}  // namespace rfd4p::tc5pairtr
#endif
