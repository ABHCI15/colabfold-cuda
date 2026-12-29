// One 8 x 8 residue tile. The 64 x 1024 half product stays in the CTA.
#include "tc5af2opm.h"

#if LF_TC5_AF2_OPM && (!defined(LF_AF2_OPM_ADA) || LF_AF2_OPM_ADA)
#include <cstdint>
#include <cmath>
#include <cuda_bf16.h>

namespace tc5af2opm {
namespace {
using F8 = __nv_fp8_e4m3;
constexpr int panelBytes = 64 * 1024 * sizeof(half);
constexpr int smemBytes = panelBytes + 2 * 64 * 128 * sizeof(half);
struct Control {
  uint64_t done[2];
  uint32_t base;
};
static_assert(smemBytes + 1024 <= 227 * 1024);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void waitStage(Control& ctl, int t) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;"
               " @!p bra W; }" :: "r"(sa(ctl.done + (t & 1))), "r"((t >> 1) & 1), "r"(0x989680u) : "memory");
}

// SW64 K-major, 16-byte leading offset, eight 64-byte rows per stride.
// Each operand starts on a swizzle boundary. The second K32 starts 32 bytes in.
__device__ __forceinline__ uint64_t desc(uint32_t addr) {
  return (addr >> 4) | (1ull << 16) | (32ull << 32) | (1ull << 46) | (4ull << 61);
}

__device__ __forceinline__ void contract(uint32_t dst, uint64_t a, uint64_t b, int accumulate) {
  constexpr uint32_t id = (1u << 4) | (16u << 17) | (8u << 24);  // FP32, N=128, M=128
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
               " tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }"
               :: "r"(dst), "l"(a), "l"(b), "r"(id), "r"(accumulate) : "memory");
}

__device__ __forceinline__ void stageInputs(unsigned char* sm, const F8* a, const F8* b,
                                            int i0, int j0, int L, int Sp, int t) {
  const int tid = threadIdx.x, v = tid & 3, k = t * 64 + v * 16;
  unsigned char* stage = sm + (t & 1) * 32768;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const F8* src = side ? b : a;
    const int start = side ? j0 : i0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = (tid >> 2) + r * 64, global = start * 32 + row;
      const bool valid = global < L * 32 && k < Sp;
      const F8* from = valid ? src + (size_t)global * Sp + k : src;
      unsigned char* to = stage + (side * 256 + row) * 64 + (v ^ ((row >> 1) & 3)) * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(sa(to)), "l"(from), "r"(valid ? 16 : 0) : "memory");
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void read32(uint32_t addr, uint32_t* x) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               " tcgen05.wait::ld.sync.aligned;"
               : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]),
                 "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15]),
                 "=r"(x[16]), "=r"(x[17]), "=r"(x[18]), "=r"(x[19]), "=r"(x[20]), "=r"(x[21]), "=r"(x[22]), "=r"(x[23]),
                 "=r"(x[24]), "=r"(x[25]), "=r"(x[26]), "=r"(x[27]), "=r"(x[28]), "=r"(x[29]), "=r"(x[30]), "=r"(x[31])
               : "r"(addr) : "memory");
}

// Permute the eight 16-byte vectors of each 64-half chunk, both across
// channels for the TMEM scatter and across pair rows for ldmatrix.
__device__ __forceinline__ int panelAt(int row, int k) {
  return row * 1024 + (k ^ (((row ^ (k >> 6)) & 7) << 3));
}
__device__ __forceinline__ int weightAt(int k, int n) {
  return k * 128 + (n ^ ((k & 7) << 3));
}
__device__ __forceinline__ void stageWeights(half* buf, const half* w, int t) {
  const int tid = threadIdx.x, col = (tid & 15) * 8;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int k = (tid >> 4) + r * 16;
    half* dst = buf + (t & 1) * 8192 + weightAt(k, col);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(sa(dst)), "l"(w + (t * 64 + k) * 128 + col) : "memory");
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void project(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

__global__ void __launch_bounds__(256) fusedOpmK(const F8* a, const F8* b, const half* w,
    const float* bias, const float* norm, __nv_bfloat162* pair, int L, int Sp, float down, float up, float invNorm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ Control ctl;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int i0 = blockIdx.y * 8, j0 = blockIdx.x * 8;
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                 :: "r"(sa(&ctl.base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < 2; ++s)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(ctl.done + s)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  const int tiles = (Sp + 63) / 64;
  stageInputs(sm, a, b, i0, j0, L, Sp, 0);
#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint64_t d = desc(sa(sm + (t & 1) * 32768));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (t * 64 + h * 32 < Sp) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            // Descriptor offsets in 16-byte units. Each half of A or B spans 8 KiB.
            contract(ctl.base + q * 128, d + (q >> 1) * 512 + h * 2,
                     d + 1024 + (q & 1) * 512 + h * 2, t | h);
          }
        }
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                   :: "r"(sa(ctl.done + (t & 1))) : "memory");
    }
    // Only wait for the older tile. Load t+1 into its slot while t executes.
    if (t) waitStage(ctl, t - 1);
    if (t + 1 < tiles) stageInputs(sm, a, b, i0, j0, L, Sp, t + 1);
  }
  waitStage(ctl, tiles - 1);
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  // Both input slots are drained. Their first 64 KiB now belong to the panel.
  half* panel = reinterpret_cast<half*>(sm);
  half* weights = reinterpret_cast<half*>(sm + panelBytes);
  stageWeights(weights, w, 0);
  const uint32_t tm = ctl.base;
  const uint32_t src = tm + ((warp & 3) << 21) + (warp >> 2) * 256;
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    // Warp i reads TMEM lanes (i % 4)*32+c. A read covers all 32 e.
    uint32_t x[32];
    read32(src + j * 32, x);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      uint32_t u[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int e = v * 8 + p * 2;
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(u[p])
            : "f"(__uint_as_float(x[e + 1]) * down), "f"(__uint_as_float(x[e]) * down));
      }
      const uint4 pack = make_uint4(u[0], u[1], u[2], u[3]);
      *reinterpret_cast<uint4*>(panel + panelAt(warp * 8 + j, lane * 32 + v * 8)) = pack;
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }

  // 2 x 4 warps, each computing 32 pairs by 32 output channels.
  const int row0 = (warp >> 2) * 32, col0 = (warp & 3) * 32;
  float acc[2][4][4] = {};
#pragma unroll 1
  for (int t = 0; t < 16; ++t) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    // All warps must finish reading t-1 before any warp fills that slot with t+1.
    __syncthreads();
    if (t < 15) stageWeights(weights, w, t + 1);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t ar[2][4], br[2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int r = row0 + m * 16 + (lane & 15), k = t * 64 + h * 16 + (lane >> 4) * 8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(ar[m][0]), "=r"(ar[m][1]), "=r"(ar[m][2]), "=r"(ar[m][3])
                     : "r"(sa(panel + panelAt(r, k))) : "memory");
      }
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int k = h * 16 + (lane & 15), c = col0 + n * 16 + (lane >> 4) * 8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(br[n][0]), "=r"(br[n][1]), "=r"(br[n][2]), "=r"(br[n][3])
                     : "r"(sa(weights + (t & 1) * 8192 + weightAt(k, c))) : "memory");
      }
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n) project(acc[m][n], ar[m], br[n >> 1] + (n & 1) * 2);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int i = i0 + row0 / 8 + r, j = j0 + (lane >> 2);
    if (i < L && j < L) {
      const size_t ij = (size_t)i * L + j;
      const float inv = norm ? 1.f / (1e-3f + norm[ij]) : invNorm;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int c = col0 + n * 8 + (lane & 3) * 2;
        const float2 bc = *reinterpret_cast<const float2*>(bias + c);
        const float* y = acc[r >> 1][n] + (r & 1) * 2;
        auto& dst = pair[ij * 64 + c / 2];
        const float2 old = __bfloat1622float2(dst);
        dst = __floats2bfloat162_rn(old.x + (bc.x + up * y[0]) * inv, old.y + (bc.y + up * y[1]) * inv);
      }
    }
  }
#endif
}
}  // namespace

bool configure(int dev) {
  int major, minor;
  cudaFuncAttributes a{};
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (major * 10 + minor != 100) return false;
  // Plain compute_100 PTX can JIT with both versions equal to 100. Only
  // the native body has the static barriers and TMEM allocation result.
  if (cudaFuncGetAttributes(&a, fusedOpmK) != cudaSuccess || a.binaryVersion != 100 ||
      a.ptxVersion != 100 || a.sharedSizeBytes < sizeof(Control) || a.numRegs <= 4 ||
      cudaFuncSetAttribute(fusedOpmK, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launch(const F8* a, const F8* b, const half* w, const float* bias, const float* norm,
            float* pair, int L, int S, int Sp, cudaStream_t stream) {
  int k = 0;
  while ((64 << k) < S) ++k;
  const float down = ldexpf(1.f, -k), up = ldexpf(1.f, k);
  const unsigned tiles = (L + 7) / 8;
  fusedOpmK<<<dim3(tiles, tiles), 256, smemBytes, stream>>>(
      a, b, w, bias, norm, reinterpret_cast<__nv_bfloat162*>(pair), L, Sp, down, up, 1.f / (1e-3f + (float)S));
}
}  // namespace tc5af2opm
#endif
