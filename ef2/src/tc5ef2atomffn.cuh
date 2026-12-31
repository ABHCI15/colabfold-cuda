// One cluster per 128 atoms. Rank r supplies 64 rows of A and 64 columns
// of B, including on a tail where the rank has no live atoms.
#pragma once
#include "../../af3/src/kshard.h"
#include "tc5ef2atomffn.h"

#if LF_TC5_EF2_ATOM_FFN_HERE
namespace tc5ef2atomffn {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_AFFN_NATIVE 1
#define LF_AFFN_CLUSTER __cluster_dims__(2, 1, 1)

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("fence.proxy.async.shared::cta; tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;"
               " tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void commit(uint32_t done) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(done), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void wait(uint32_t done, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;"
               " @!p bra W; } tcgen05.fence::after_thread_sync;" :: "r"(done), "r"(phase & 1) : "memory");
}

// SW128 in 16-byte vectors. Each row of a box contains eight vectors.
__device__ __forceinline__ int sw(int r, int v) { return r * 8 + (v ^ (r & 7)); }
__device__ __forceinline__ void copy(uint32_t dst, const half* src, bool live = true) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
}
__device__ __forceinline__ void inputs(const Params& p, uint32_t x, uint32_t att, int rank, int row0) {
  const int t = threadIdx.x, v = t & 7;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = (t >> 3) + 32 * i, r = k & 63, row = row0 + r;
    const bool live = row < p.rows;
    const half* src = live ? p.ctx + (size_t)row * 128 + (i >> 1) * 64 + v * 8 : p.ctx;
    copy(x + (i >> 1) * Box + 16 * sw(r, v), src, live);
    copy(att + 16 * sw(k, v), p.att + k * 128 + rank * 64 + v * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void prefetch(const Params& p, uint32_t w, int rank, int c) {
  const int t = threadIdx.x, v = t & 7;
  // W_up[K,2H] -> [K,32 gates | 32 values] on each rank.
  const size_t h = (size_t)c * 64, H = p.hidden;
  const size_t col = h + rank * 32 + (v & 3) * 8 + (v >> 2) * H;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = (t >> 3) + 32 * i;
    copy(w + 16 * sw(k, v), p.up + k * (2 * H) + col);
    if (i < 2)
      copy(w + 2 * Box + 16 * sw(k, v), p.down + (h + k) * 128 + rank * 64 + v * 8);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint64_t desc(uint32_t addr) {
  return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | ((addr >> 4) & 0x3fff);
}
template<int K>
__device__ __forceinline__ void product(uint32_t d, uint32_t a, uint32_t b, bool accumulate) {
  // M=N=128, K-major A, MN-major B, FP16 inputs and FP32 accumulation.
  constexpr uint32_t id = (8u << 24) | (16u << 17) | (1u << 16) | (1u << 4);
#pragma unroll
  for (int k = 0; k < K; k += 16) {
    const uint64_t da = desc(a + (k / 64) * Box + (k % 64) * 2);
    const uint64_t db = desc(b + k * 128);
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
                 " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(da), "l"(db), "r"(id), "r"((int)(accumulate || k)) : "memory");
  }
}

__device__ __forceinline__ void read16(uint32_t src, float* v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                 "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(src) : "memory");
}
struct alignas(16) Half8 { __half2 pair[4]; };
struct alignas(8) Half4 { __half2 lo, hi; };
__device__ __forceinline__ float4 expand(Half4 v) {
  const auto a = __half22float2(v.lo), b = __half22float2(v.hi);
  return make_float4(a.x, a.y, b.x, b.y);
}

// Layout B: warps 0/1 and 2/3 see opposite halves of N for the same
// rows. Warps 4..7 take the other 32 columns in each half. Exchange
// through X at the two FP16 output boundaries of the dH path.
__device__ __forceinline__ void exchange(uint32_t src, unsigned char* x, int warp, int r) {
  float v[32];
  read16(src, v);
  read16(src + 16, v + 16);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  auto* slab = reinterpret_cast<Half8*>(x + ((warp >> 1) & 1) * Box);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    Half8 h;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      h.pair[k] = __floats2half2_rn(v[j * 8 + 2 * k], v[j * 8 + 2 * k + 1]);
    slab[sw(r, (warp >> 2) * 4 + j)] = h;
  }
  __syncthreads();
}

__device__ __forceinline__ void swiglu(uint32_t src, unsigned char* g, int warp, int r) {
  float a[16], b[16];
  read16(src, a);
  read16(src + 32, b);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    Half8 h;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = 8 * j + 2 * k;
      // swigluRowsH8K consumes the half output of ltGemm, including the value.
      const float2 u = __half22float2(__floats2half2_rn(a[i], a[i + 1]));
      const float2 v = __half22float2(__floats2half2_rn(b[i], b[i + 1]));
      h.pair[k] = __floats2half2_rn(u.x * sigmH(u.x) * v.x, u.y * sigmH(u.y) * v.y);
    }
    const int col = ((warp >> 1) & 1) * 4 + (warp >> 2) * 2 + j;
    reinterpret_cast<Half8*>(g)[sw(r, col)] = h;
  }
}

// One warp per row, four consecutive channels per lane as in rmsModulateK.
// Each lane reads and then replaces exactly its own four halves of X.
template<bool Final>
__device__ __forceinline__ void residual(const Params& p, unsigned char* x, int row0, int warp, int lane,
                                         float4 (&mid)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = warp + 8 * i, row = row0 + r;
    const int idx = (lane >> 4) * (Box / 8) + 2 * sw(r, (lane & 15) >> 1) + (lane & 1);
    auto& tile = reinterpret_cast<Half4*>(x)[idx];
    if (row < p.rows) {
      const int mrow = p.rows == p.period ? row : row % p.period;
      const auto* m = reinterpret_cast<const Half4*>(p.mod + (size_t)mrow * 768) + lane;
      auto& out = reinterpret_cast<float4*>(p.x + (size_t)row * 128)[lane];
      float4 v = Final ? mid[i] : out;
      const float4 d = expand(tile), gate = expand(m[(Final ? 5 : 2) * 32]);
      v.x += gate.x * d.x; v.y += gate.y * d.y; v.z += gate.z * d.z; v.w += gate.w * d.w;
      if constexpr (Final) {
        out = v;
      } else {
        mid[i] = v;
        float s = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float inv = rsqrtf(s * (1.f / 128.f) + RMS_EPS);
        const float4 sc = expand(m[4 * 32]), sh = expand(m[3 * 32]);
        tile = Half4{__floats2half2_rn(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y),
                     __floats2half2_rn(v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w)};
      }
    } else if constexpr (!Final) {
      tile = Half4{__floats2half2_rn(0.f, 0.f), __floats2half2_rn(0.f, 0.f)};
    }
  }
}
#else
#define LF_AFFN_NATIVE 0
#define LF_AFFN_CLUSTER
#endif

__global__ void __launch_bounds__(Threads, 2) LF_AFFN_CLUSTER
atomFfnK(Params p)
#if LF_OWN(0)
{
#if LF_AFFN_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, rank = blockIdx.x & 1;
  const int row0 = (int)blockIdx.x * 64, r = (warp & 1) * 32 + lane;
  const int chunks = p.hidden / 64;
  const uint32_t x = sa(sm + X), w = sa(sm + W), done = sa(sm + Control);
  auto* alloc = reinterpret_cast<uint32_t*>(sm + Control + 8);
  const bool leader = !rank && !t;
  if (!t) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; fence.mbarrier_init.release.cluster;"
                 :: "r"(done) : "memory");
  }
  if (!warp) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 128;"
                 " tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" :: "r"(sa(alloc)) : "memory");
  }
  // Stage 1 starts as attnOut. The first up/down pair can arrive during projection.
  inputs(p, x, w + Stage, rank, row0);
  prefetch(p, w, rank, 0);
  asm volatile("cp.async.wait_group 1;" ::: "memory");
  clusterSync();
  const uint32_t tm = *alloc, strip = tm + ((warp & 3) << 21);
  if (leader) {
    product<128>(tm, x, w + Stage, false);
    commit(done);
  }
  wait(done, 0);
  exchange(strip + (warp >> 2) * 32, sm + X, warp, r);
  float4 mid[8];
  residual<false>(p, sm + X, row0, warp, lane, mid);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  clusterSync();
  if (leader) {
    product<128>(tm, x, w, false);
    commit(done);
  }
  // Each completion covers down(c-1) and up(c). Only then may the two
  // ranks reuse stage (c-1)%2 and G. TMEM [64,128) accumulates all K.
#pragma unroll 1
  for (int c = 0; c < chunks; ++c) {
    wait(done, c + 1);
    const bool more = c + 1 < chunks;
    const uint32_t next = w + ((c + 1) & 1) * Stage;
    if (more) prefetch(p, next, rank, c + 1);
    swiglu(strip + (warp >> 2) * 16, sm + G, warp, r);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    clusterSync();
    if (leader) {
      product<64>(tm + 64, sa(sm + G), w + (c & 1) * Stage + 2 * Box, c != 0);
      if (more) product<128>(tm, x, next, false);
      commit(done);
    }
  }
  wait(done, chunks + 1);
  exchange(strip + 64 + (warp >> 2) * 32, sm + X, warp, r);
  residual<true>(p, sm + X, row0, warp, lane, mid);
  clusterSync();
  if (!warp)
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 128;" :: "r"(tm) : "memory");
#else
  (void)p;
#endif
}
#else
;
#endif

// Keep the host dispatch together with its kernel accessor so the
// short kernel parts can omit all four host bodies.
inline const void* kernel() { return reinterpret_cast<const void*>(atomFfnK); }

inline bool configure(int dev) {
  int major, minor, cluster, sms, limit;
  auto attr = [&](int& v, cudaDeviceAttr key) { return cudaDeviceGetAttribute(&v, key, dev) == cudaSuccess; };
  cudaFuncAttributes a{};
  return attr(major, cudaDevAttrComputeCapabilityMajor) && major == 10 &&
         attr(minor, cudaDevAttrComputeCapabilityMinor) && minor == 0 && !hopperKernels() &&
         attr(cluster, cudaDevAttrClusterLaunch) && cluster &&
         attr(sms, cudaDevAttrMultiProcessorCount) && sms >= 2 &&
         attr(limit, cudaDevAttrMaxSharedMemoryPerBlockOptin) && limit >= Bytes &&
         cudaFuncGetAttributes(&a, kernel()) == cudaSuccess && a.binaryVersion == 100 &&
         a.ptxVersion >= 100 && a.numRegs > 4 && a.maxThreadsPerBlock >= Threads &&
         a.requiredClusterWidth == 2 && a.requiredClusterHeight == 1 && a.requiredClusterDepth == 1 &&
         a.sharedSizeBytes <= (size_t)(limit - Bytes) &&
         cudaFuncSetAttribute(kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes) == cudaSuccess;
}

inline bool prepare(Params& p, float* x, const float* mod, const std::string& block, int C, int H, int A1, int S) {
  if (C != 128 || H < 64 || (H & 63) || A1 <= 0 || S <= 0 || (size_t)S * A1 > INT_MAX ||
      !x || !mod || ((uintptr_t)x & 15) || ((uintptr_t)mod & 7) || cudaPeekAtLastError() != cudaSuccess) return false;
  cudaStreamCaptureStatus cap{};
  int dev;
  if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess ||
      (cap != cudaStreamCaptureStatusNone && cap != cudaStreamCaptureStatusActive) ||
      cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  static LF_TLS int configured = -1;
  static LF_TLS bool hooked = false;
  if (configured != dev) {
    if (cap != cudaStreamCaptureStatusNone || !configure(dev)) return false;
    if (!hooked) {
      FORGET_HOOKS.push_back([] { configured = -1; });
      hooked = true;
    }
    configured = dev;
  }
  // Use the same row-major mirrors as ltGemm. No device pack or persistent
  // weight pointers. In capture all three mirrors must already exist.
  const auto base = "f/" + block;
  auto weight = [&](const char* name, size_t n) -> const half* {
    const auto key = base + name;
    if (!hasW(key) || lenW(key) != n || (cap != cudaStreamCaptureStatusNone && !WH.count(key))) return nullptr;
    return Wh(key);
  };
  const half *att = weight("attnOut", 128 * 128), *up = weight("ffnUp", 256ull * H),
             *down = weight("ffnDown", 128ull * H);
  if (!att || !up || !down || (((uintptr_t)att | (uintptr_t)up | (uintptr_t)down) & 15)) return false;
  p = {x, nullptr, reinterpret_cast<const half*>(mod), att, up, down, S * A1, A1, H};
  return true;
}

inline bool launch(Params p, const half* ctx) {
  if (!ctx || ((uintptr_t)ctx & 15) || cudaPeekAtLastError() != cudaSuccess) return false;
  p.ctx = ctx;
  void* args[] = {&p};
  const unsigned clusters = ((unsigned)p.rows + 127) / 128;
  // A submitted in-place update must never fall through to a second add.
  CK(cudaLaunchKernel(kernel(), dim3(2 * clusters), dim3(Threads), args, Bytes, STREAM));
  return true;
}
#undef LF_AFFN_NATIVE
#undef LF_AFFN_CLUSTER
}  // namespace tc5ef2atomffn
#endif
