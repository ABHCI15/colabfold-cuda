// One 2-CTA cluster per [256 rows, 128 gate/value pairs]. The independent DOWN
// GEMM consumes the ordinary row-major half result. No split K or second weight.
#include "tc5diffup.h"

#if LF_TC5_DIFF_UP
namespace tc5diffup {
namespace {
constexpr int Threads = 320, Stages = 6, Steps = K / TileK;
constexpr int Panel = 128 * TileK * sizeof(half);
constexpr int Output = 2 * Stages * Panel, Bars = Output + 2 * Panel;
constexpr int Bytes = Bars + 128;
static_assert(Steps == 2 * Stages && Bytes <= 227 * 1024);

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define DIFFUP_BOUND(n) __launch_bounds__(n, 1)
#else
// A generic PTX JIT can report binaryVersion 100 too. Give the actual stubs
// distinct maxntid values so the host can reject them without running a probe.
#define DIFFUP_BOUND(n) __launch_bounds__(1)
#endif

// Transpose [K, gate | value] to [group, branch, 128, K], one 32x32 square per CTA.
__global__ void DIFFUP_BOUND(256) packK(const half* w, half* dst) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ half tile[32][33];
  const int x = threadIdx.x & 31, y = threadIdx.x >> 5;
  const int r = blockIdx.x * 32, k = blockIdx.y * 32;
  const int col = (r / 256) * Pairs + ((r / Pairs) & 1) * Hidden + r % Pairs;
#pragma unroll
  for (int i = 0; i < 32; i += 8) tile[y + i][x] = w[(k + y + i) * (2 * Hidden) + col + x];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) dst[(r + y + i) * K + k + x] = tile[x][y + i];
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define DU_DEV __device__ __forceinline__
DU_DEV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DU_DEV void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DU_DEV void waitFor(uint64_t* m, int phase) {
  asm volatile("{ .reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
               "@!p bra L; }" :: "r"(sa(m)), "r"(phase) : "memory");
}
DU_DEV void loadPanel(void* dst, const CUtensorMap* map, int k, int row, uint64_t* full) {
  // Each rank loads into its own SMEM. Both signal the even rank's transaction barrier.
  asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %5, 0; "
               "cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3, %4}], [a]; }"
               :: "r"(sa(dst)), "l"(map), "r"(k), "r"(row), "r"(0), "r"(sa(full)) : "memory");
}
DU_DEV void storePanel(const CUtensorMap* map, const void* src, int col, int row) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"(map), "r"(sa(src)), "r"(col), "r"(row), "r"(0) : "memory");
}
DU_DEV void commitBoth(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
DU_DEV uint64_t desc(uint32_t addr) {
  // K-major SW128, 16-byte leading offset, 8 rows (1024 bytes) between groups.
  return ((addr >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
DU_DEV void mma(uint32_t tm, uint32_t a, uint32_t b, bool accumulate) {
  constexpr uint32_t id = (1u << 4) | ((256u / 8) << 17) | ((TileM / 16u) << 24);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
               "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(tm), "l"(desc(a)), "l"(desc(b)), "r"(id), "r"((int)accumulate) : "memory");
}
DU_DEV void read16(uint32_t addr, float* f) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=f"(f[4]), "=f"(f[5]), "=f"(f[6]), "=f"(f[7]),
                 "=f"(f[8]), "=f"(f[9]), "=f"(f[10]), "=f"(f[11]), "=f"(f[12]), "=f"(f[13]), "=f"(f[14]), "=f"(f[15])
               : "r"(addr));
}
// Match common.cuh sigmH and pairtrack.cuh swigluK<half, false, 1536>.
// Both branches pass through the original half GEMM output boundary first.
DU_DEV float swiglu(float gate, float value) {
  const float2 gv = __half22float2(__floats2half2_rn(gate, value));
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * gv.x));
  return gv.x * fmaf(0.5f, t, 0.5f) * gv.y;
}
DU_DEV void epilogue(uint32_t tm, unsigned char* out, int tid) {
  // Two warp groups read the same 128 TMEM lanes at disjoint column offsets.
  const int row = tid & 127, halfTile = tid >> 7;
  const uint32_t start = tm + ((row & ~31u) << 16) + 64 * halfTile;
  unsigned char* dst = out + halfTile * Panel + 128 * row;
#pragma unroll 1
  for (int i = 0; i < 4; ++i) {
    float g[16], v[16];
    read16(start + 16 * i, g);
    read16(start + 16 * i + Pairs, v);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t bits[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int u = 8 * j + 2 * q;
        const float a = swiglu(g[u], v[u]), b = swiglu(g[u + 1], v[u + 1]);
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits[q]) : "f"(b), "f"(a));
      }
      const int vec = (2 * i + j) ^ (row & 7);
      reinterpret_cast<uint4*>(dst)[vec] = make_uint4(bits[0], bits[1], bits[2], bits[3]);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
#undef DU_DEV
#endif

__global__ void DIFFUP_BOUND(Threads)
upK(const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap w,
    const __grid_constant__ CUtensorMap y) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + Bars);
  uint64_t* empty = full + Stages;
  uint64_t* done = empty + Stages;
  uint32_t* base = reinterpret_cast<uint32_t*>(done + 1);
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rank = blockIdx.x & 1, tile = blockIdx.x >> 1;
  const int row = (tile / Groups) * TileM + 128 * rank, group = tile % Groups;
  if (warp == 9) {
    // The same warp on both ranks owns one 256-column allocation through the final cluster sync.
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;"
                 "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" :: "r"(sa(base)) : "memory");
  }
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 2 * Stages + 1; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(full + i)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  const uint32_t tm = *base;

  if (tid == 256) {
    // Refill each slot once, only after both operands have been consumed.
#pragma unroll
    for (int k = 0; k < Steps; ++k) {
      const int s = k % Stages;
      if (k >= Stages) waitFor(empty + s, 0);
      if (rank == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(sa(full + s)), "r"(4 * Panel) : "memory");
      unsigned char* a = sm + 2 * s * Panel;
      loadPanel(a, &x, k * TileK, row, full + s);
      loadPanel(a + Panel, &w, k * TileK, group * 256 + rank * Pairs, full + s);
    }
  } else if (tid == 288 && rank == 0) {
#pragma unroll
    for (int k = 0; k < Steps; ++k) {
      const int s = k % Stages;
      waitFor(full + s, k / Stages);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t a = sa(sm) + 2 * s * Panel + 32 * j;
        mma(tm, a, a + Panel, k != 0 || j != 0);
      }
      if (k < Stages) commitBoth(empty + s);
    }
    commitBoth(done);
  } else if (warp < 8) {
    waitFor(done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    epilogue(tm, sm + Output, tid);
  }

  // Even a completely padded second rank participates through the last TMEM read.
  // X and Y maps end at krows: TMA zero-fills loads and discards out-of-range stores.
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  clusterSync();
  if (warp == 9) {
    asm volatile("tcgen05.fence::after_thread_sync;"
                 "tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(tm) : "memory");
  }
  if (tid == 0) {
    storePanel(&y, sm + Output, group * Pairs, row);
    storePanel(&y, sm + Output + Panel, group * Pairs + 64, row);
    asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;" ::: "memory");
  }
#endif
}
#undef DIFFUP_BOUND
}  // namespace

bool configure() {
  int device = 0, clusters = 0;
  cudaFuncAttributes up{}, packAttr{};
  // Preflight the entry point before using tc5a::encoder(), whose lookup is fatal on failure.
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult query{};
  const bool ok = cudaGetDevice(&device) == cudaSuccess &&
      cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, device) == cudaSuccess && clusters &&
      cudaFuncGetAttributes(&up, upK) == cudaSuccess && up.binaryVersion == 100 && up.maxThreadsPerBlock == Threads &&
      cudaFuncGetAttributes(&packAttr, packK) == cudaSuccess && packAttr.maxThreadsPerBlock == 256 &&
      cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &query) == cudaSuccess &&
      query == cudaDriverEntryPointSuccess && fn &&
      cudaFuncSetAttribute(upK, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes) == cudaSuccess;
  if (!ok) (void)cudaGetLastError();
  return ok;
}

cudaError_t pack(const half* w, half* dst, cudaStream_t stream) {
  packK<<<dim3(2 * Hidden / 32, K / 32), 256, 0, stream>>>(w, dst);
  return cudaGetLastError();
}

cudaError_t launch(const CUtensorMap& x, const CUtensorMap& w, const CUtensorMap& y,
                   int rows, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {2, 1, 1};
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2 * Groups * (1 + (rows - 1) / TileM));
  cfg.blockDim = dim3(Threads);
  cfg.dynamicSmemBytes = Bytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, upK, x, w, y);
}
}  // namespace tc5diffup
#endif
