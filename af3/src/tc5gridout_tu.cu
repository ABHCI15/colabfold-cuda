// Persistent 256-row clusters. Each CTA retains half of W in shared memory while
// three stages of gathered rows stream through the tensor core in K=64 steps.
#if defined(LF_TC5_GRIDOUT_WIDE) && LF_TC5_GRIDOUT_WIDE
#include "tc5gridout.h"

namespace tc5gridout {
namespace {

constexpr int Threads = 320, Stages = 3;
template <int C> struct Tile {
  static constexpr int K = C / 64, Strips = (C + 127) / 128;
  static constexpr int X = K * Strips * 8192;     // W: one SW128 64x64 box per K step and strip
  static constexpr int Epi = X + Stages * 16384;
  static constexpr int Bar = Epi + 8 * 4096;      // private 32x32 FP32 exchange per epilogue warp
  static constexpr int Bytes = Bar + 256;
  static_assert(Bytes <= 232448);
};

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
constexpr int Slots = 4;
__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void wait(uint64_t* b, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
               "@!p bra W; }" :: "r"(sa(b)), "r"(phase & 1) : "memory");
}
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void after()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// Both local TMA boxes complete against one transaction count on the even CTA.
__device__ __forceinline__ void load(void* dst, const CUtensorMap* m, int x, int y, uint64_t* b) {
  asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %4, 0; "
               "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [a]; }"
               :: "r"(sa(dst)), "l"((uint64_t)m), "r"(x), "r"(y), "r"(sa(b)) : "memory");
}
__device__ __forceinline__ void commit(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(b)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void releaseSlot(uint64_t* b) {
  asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %0, 0; "
               "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [a]; }" :: "r"(sa(b)) : "memory");
}

__device__ __forceinline__ uint64_t desc(uint32_t addr) {
  // SW128, 16-byte leading offset, 1024-byte stride, descriptor version 1.
  return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | ((addr >> 4) & 0x3fff);
}
template <bool Half>
__device__ __forceinline__ void product(uint32_t d, uint32_t x, uint32_t w, int cols, bool add) {
  // M=256, FP32 D, K-major X and MN-major W. Bits 7 and 10 select BF16 for both operands.
  const uint32_t id = (16u << 24) | ((unsigned)(cols / 8) << 17) | (1u << 16) |
                      (Half ? 0u : (1u << 7) | (1u << 10)) | (1u << 4);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
                 "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(desc(x + j * 32)), "l"(desc(w + j * 2048)), "r"(id), "r"((int)(add || j)) : "memory");
  }
}

__device__ __forceinline__ size_t pairRow(const Params& p, unsigned q) {
  if (p.layout == 0) return (size_t)p.first * p.n + q;
  if (p.layout == 1) {
    const unsigned col = q / p.rows;
    return (size_t)col * p.n + p.first + (q - col * p.rows);
  }
  const unsigned row = q / p.n;
  return (size_t)(q - row * p.n) * p.n + p.first + row;
}

__device__ __forceinline__ uint32_t add2(uint32_t old, float a, float b, float x, float y) {
  const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old));
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"((v.x + a) + x), "f"((v.y + b) + y));
  return r;
}

// A tensor-memory lane holds one row. Exchange float4s within the warp so
// four adjacent lanes load and store 32 contiguous BF16 channels of a row.
__device__ __forceinline__ void exchange(uint32_t addr, float4* tmp, int lane) {
  float4 a[8];
#define GO4(i) "=f"(a[i].x), "=f"(a[i].y), "=f"(a[i].z), "=f"(a[i].w)
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : GO4(0), GO4(1), GO4(2), GO4(3), GO4(4), GO4(5), GO4(6), GO4(7) : "r"(addr) : "memory");
#undef GO4
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) tmp[lane * 8 + (i ^ (lane & 7))] = a[i];
  __syncwarp();
}

template <int C>
__device__ __forceinline__ void epilogue(const Params& p, unsigned start, uint32_t tm, float4* tmp,
                                         int t, uint64_t* full, uint64_t* freeSlot) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = (warp & 3) * 32, halfStrip = (warp >> 2) * 64;
  const unsigned q = start + row + (lane >> 2);
  size_t offset[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    offset[i] = pairRow(p, q + i * 8) * C + (lane & 3) * 8;
#pragma unroll 1
  for (int s = 0; s < Tile<C>::Strips; ++s) {
    const int seq = t * Tile<C>::Strips + s, slot = seq % Slots;
    const int base = s * 128 + halfStrip;
    const uint32_t src = tm + slot * 128 + (row << 16) + halfStrip;
    wait(full + slot, seq / Slots);
    after();
    if (base < C) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = base + 32 * u;
        const int b = c + (lane & 3) * 8;
        const float4 zero = make_float4(0, 0, 0, 0);
        const float4 b0 = p.bias ? *reinterpret_cast<const float4*>(p.bias + b) : zero;
        const float4 b1 = p.bias ? *reinterpret_cast<const float4*>(p.bias + b + 4) : zero;
        uint4 residual[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (q + i * 8 < p.count)
            residual[i] = *reinterpret_cast<const uint4*>(p.pair + offset[i] + c);
        exchange(src + u * 32, tmp, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (q + i * 8 < p.count) {
            const int r = (lane >> 2) + i * 8;
            const int ix = r * 8 + (((lane & 3) * 2) ^ (r & 7));
            const float4 a = tmp[ix], h = tmp[ix ^ 1];
            const uint4 v = residual[i];
            *reinterpret_cast<uint4*>(p.pair + offset[i] + c) =
                make_uint4(add2(v.x, a.x, a.y, b0.x, b0.y), add2(v.y, a.z, a.w, b0.z, b0.w),
                           add2(v.z, h.x, h.y, b1.x, b1.y), add2(v.w, h.z, h.w, b1.z, b1.w));
          }
        }
        __syncwarp();
      }
    }
    // Warps 0-7 in each CTA release once per slot, even for empty rows or an
    // unused half-strip. Warp 8 loads data and warp 9 handles tensor operations.
    before();
    __syncwarp();
    if (!lane) releaseSlot(freeSlot + slot);
  }
}
#endif

// A generic compute_100 image contains only an unbounded return stub. Probe
// the selected kernel's native launch bound before warming either mirror.
template <int C, bool Half>
__global__ void
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__launch_bounds__(Threads, 1)
#endif
gridOutK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  using L = Tile<C>;
  extern __shared__ __align__(1024) unsigned char sm[];
  auto* wFull = reinterpret_cast<uint64_t*>(sm + L::Bar);
  auto *xFull = wFull + 1, *xFree = xFull + Stages, *dFull = xFree + Stages, *dFree = dFull + Slots;
  uint32_t* tmem = reinterpret_cast<uint32_t*>(dFree + Slots);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cluster = blockIdx.x >> 1, step = gridDim.x >> 1;
  const int tiles = (p.count + 255u) / 256u;
  const int mine = (tiles - cluster + step - 1) / step;
  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(tmem)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (!tid) {
    init(wFull, 1);
    for (int i = 0; i < Stages; ++i) { init(xFull + i, 1); init(xFree + i, 1); }
    for (int i = 0; i < Slots; ++i) { init(dFull + i, 1); init(dFree + i, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  before();
  __syncthreads();
  clusterSync();
  after();
  const uint32_t tm = *tmem;
  if (warp == 8 && !lane) {
    if (!rank) expect(wFull, 2 * L::X);
    for (int k = 0; k < L::K; ++k) {
#pragma unroll
      for (int s = 0; s < L::Strips; ++s) {
        const int halfCols = (s * 128 + 128 > C) ? 32 : 64;
        load(sm + (k * L::Strips + s) * 8192, &p.w, 128 * s + halfCols * rank, 64 * k, wFull);
      }
    }
    for (int t = 0; t < mine; ++t) {
      const int q = (cluster + t * step) * 256 + rank * 128;
      for (int k = 0; k < L::K; ++k) {
        const int seq = t * L::K + k, st = seq % Stages;
        if (seq >= Stages) wait(xFree + st, seq / Stages - 1);
        if (!rank) expect(xFull + st, 32768);
        load(sm + L::X + st * 16384, &p.x, k * 64, q, xFull + st);
      }
    }
  } else if (warp == 9 && !rank && !lane) {
    wait(wFull, 0);
    for (int t = 0; t < mine; ++t) {
#pragma unroll
      for (int s = 0; s < L::Strips; ++s) {
        const int ds = t * L::Strips + s;
        if (ds >= Slots) wait(dFree + ds % Slots, ds / Slots - 1);
      }
#pragma unroll 1
      for (int k = 0; k < L::K; ++k) {
        const int seq = t * L::K + k, st = seq % Stages;
        wait(xFull + st, seq / Stages);
        after();
#pragma unroll
        for (int s = 0; s < L::Strips; ++s) {
          const int slot = (t * L::Strips + s) % Slots;
          product<Half>(tm + slot * 128, sa(sm) + L::X + st * 16384, sa(sm) + (k * L::Strips + s) * 8192,
                        s * 128 + 128 > C ? 64 : 128, k != 0);
        }
        commit(xFree + st);
      }
#pragma unroll
      for (int s = 0; s < L::Strips; ++s) commit(dFull + (t * L::Strips + s) % Slots);
    }
  } else if (warp < 8) {
    auto* tmp = reinterpret_cast<float4*>(sm + L::Epi + warp * 4096);
    for (int t = 0; t < mine; ++t)
      epilogue<C>(p, (cluster + t * step) * 256 + rank * 128, tm, tmp, t, dFull, dFree);
  }
  before();
  __syncthreads();
  clusterSync();
  if (warp == 9) {
    after();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#endif
}

using Kernel = void (*)(Params);
Kernel selectKernel(int width, bool halfInput, int& bytes) {
  switch (width) {
    case 256: bytes = Tile<256>::Bytes; return halfInput ? gridOutK<256, true> : gridOutK<256, false>;
    case 320: bytes = Tile<320>::Bytes; return halfInput ? gridOutK<320, true> : gridOutK<320, false>;
    case 384: bytes = Tile<384>::Bytes; return halfInput ? gridOutK<384, true> : gridOutK<384, false>;
    default: return nullptr;
  }
}
}  // namespace

int configure(int width, bool halfInput) {
  int bytes, dev, sms, clusters;
  Kernel kernel = selectKernel(width, halfInput, bytes);
  cudaFuncAttributes a{};
  if (!kernel || cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 2 ||
      cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, dev) != cudaSuccess || !clusters ||
      cudaFuncGetAttributes(&a, kernel) != cudaSuccess || a.binaryVersion != 100 ||
      a.maxThreadsPerBlock != Threads || a.numRegs <= 4 ||
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return sms / 2;
}

cudaError_t launch(const Params& p, int width, bool halfInput, int clusters, cudaStream_t stream) {
  int bytes;
  Kernel kernel = selectKernel(width, halfInput, bytes);
  if (!kernel) return cudaErrorInvalidValue;
  const int tiles = (p.count + 255u) / 256u;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2 * (tiles < clusters ? tiles : clusters));
  cfg.blockDim = dim3(Threads);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = stream;
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim = {2, 1, 1};
  cfg.attrs = &a;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, p);
}
}  // namespace tc5gridout
#endif
