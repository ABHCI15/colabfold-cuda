// One CTA owns all 768 channels of its rows. W^T X^T puts the short row
// tile on the flexible N axis of tcgen05, with six independent M=128 panels.
#include "tc5_flags.h"
#if LF_TC5_DIFF16
#include "tc5diff16.h"
#include <cuda_bf16.h>
#include <cstdint>

namespace tc5diff16 {
namespace {
constexpr int C = 768, Stages = 4, Threads = 512;
template<int R> constexpr int stageBytes = (C + R) * 64; // K32, swizzle 64B

// [K,768] -> [K/32,3,2,128,32]. Adjacent channels in separate panels
// let the same TMEM lane pack a half2 without a cross-lane exchange.
__global__ void __launch_bounds__(256) packK(const half* w, half* dst) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint16_t tile[32][33];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int k = blockIdx.y * 32, c = blockIdx.x * 32;
#pragma unroll
  for (int i = warp; i < 32; i += 8)
    tile[i][lane] = __half_as_ushort(w[(k + i) * C + c + lane]);
  __syncthreads();
#pragma unroll
  for (int i = warp; i < 32; i += 8) {
    const int ch = c + i;
    const int row = (ch & ~255) + (ch & 1) * 128 + ((ch & 255) >> 1);
    dst[k * C + row * 32 + lane] = __ushort_as_half(tile[lane][i]);
  }
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define D5_INLINE __device__ __forceinline__
D5_INLINE uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
D5_INLINE void waitPhase(uint64_t* bar, int phase) {
  asm volatile("{ .reg .pred p; L: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra L; }"
               :: "r"(sa(bar)), "r"(phase & 1) : "memory");
}
D5_INLINE void load3(void* dst, const CUtensorMap* map, int k, int r, int p, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"(map), "r"(k), "r"(r), "r"(p), "r"(sa(bar)) : "memory");
}
D5_INLINE uint64_t desc(const void* p) {
  // K-major SW64, 16-byte units, 512 bytes between consecutive eight-row groups.
  return ((sa(p) >> 4) & 0x3fff) | (1ull << 16) | (32ull << 32) | (1ull << 46) | (4ull << 61);
}
D5_INLINE void syncTile() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

D5_INLINE float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
D5_INLINE half2 sigmH2(half2 x) {
  const half2 h = __float2half2_rn(0.5f);
  const half2 u = __hmul2(x, h);
  uint32_t t;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(*reinterpret_cast<const uint32_t*>(&u)));
  return __hfma2(*reinterpret_cast<const half2*>(&t), h, h);
}
D5_INLINE uint32_t rounded(half2 h, bool drop) {
  const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
  if (drop && __hblt2(__habs2(h), __float2half2_rn(64512.f)))
    return (u + 0x00030003u + ((u >> 3) & 0x00010001u)) & 0xfff8fff8u;
  return u;
}

// One warp per row. Use the same groups of four, adjacent pairs, then
// XOR 16..2 as gatedAddAdaLnW32K (equivalently VecK's three 32x8 trees).
D5_INLINE void finishRow(const Args& a, const half* y, int row, ulonglong2 off) {
  const int lane = threadIdx.x & 31;
  const size_t token = (unsigned)row % (unsigned)a.period;
  const size_t g = off.y + token * a.ldg + lane * 4;
  const size_t s = off.x + token * a.lds + lane * 4;
  const size_t base = (size_t)row * C + lane * 4;
  float4 v[6];
  float sum[3], sq[3];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    const int col = h * 128;
    const uint2 z = *reinterpret_cast<const uint2*>(a.gate + g + col);
    const uint2 u = *reinterpret_cast<const uint2*>(y + lane * 4 + col);
    float4 x;
    if (a.act16) {
      const uint2 b = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(a.act) + base + col);
      x = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                      __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
    } else {
      x = *reinterpret_cast<const float4*>(static_cast<const float*>(a.act) + base + col);
    }
    float* f = reinterpret_cast<float*>(&x);
    if (a.a2) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const half2 hg = sigmH2(reinterpret_cast<const half2*>(&z)[j]);
        const float2 d = __half22float2(__hmul2(reinterpret_cast<const half2*>(&u)[j], hg));
        f[2*j] += d.x;
        f[2*j+1] += d.y;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float gv = __half2float(reinterpret_cast<const half*>(&z)[j]);
        const float gate = a.tanhGate ? sigmH(gv) : 1.f / (1.f + __expf(-gv));
        f[j] += __half2float(reinterpret_cast<const half*>(&u)[j]) * gate;
      }
    }
    if (a.act16) {
      auto* p = static_cast<__nv_bfloat16*>(a.act) + base + col;
      const __nv_bfloat162 lo = __floats2bfloat162_rn(x.x, x.y), hi = __floats2bfloat162_rn(x.z, x.w);
      *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                                               *reinterpret_cast<const uint32_t*>(&hi));
    } else {
      *reinterpret_cast<float4*>(static_cast<float*>(a.act) + base + col) = x;
    }
    // W8 uses this FP32 update for both statistics and normalization, even
    // when the BF16 store loses the update. Only TokW8K A2 narrows it below.
    v[h] = x;
    float t = x.x + x.y + x.z + x.w;
    float q = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    t += __shfl_xor_sync(~0u, t, 1);
    q += __shfl_xor_sync(~0u, q, 1);
    if (h & 1) { sum[h/2] += t; sq[h/2] += q; }
    else       { sum[h/2] = t;  sq[h/2] = q; }
  }
#pragma unroll
  for (int d = 16; d > 1; d >>= 1) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      sum[i] += __shfl_xor_sync(~0u, sum[i], d);
      sq[i] += __shfl_xor_sync(~0u, sq[i], d);
    }
  }
  const float mean = (sum[0] + sum[1] + sum[2]) * (1.f / C);
  const float inv = rsqrtf(fmaxf((sq[0] + sq[1] + sq[2]) * (1.f / C) - mean * mean, 0.f)
                           + (a.raw ? 0.1f : 1e-5f));
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    const uint2 sc = *reinterpret_cast<const uint2*>(a.scale + s + h * 128);
    const uint2 sh = *reinterpret_cast<const uint2*>(a.shift + s + h * 128);
    const float* f = reinterpret_cast<const float*>(&v[h]);
    uint2 result;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const half2 scale = reinterpret_cast<const half2*>(&sc)[j];
      const half2 bias = reinterpret_cast<const half2*>(&sh)[j];
      half2 o;
      if (a.a2) {
        const half2 x = __floats2half2_rn(f[2*j], f[2*j+1]);
        const half2 d = __hadd2(x, __float2half2_rn(-mean));
        o = __hfma2(d, __hmul2(sigmH2(scale), __float2half2_rn(inv)), bias);
      } else {
        const float2 m = __half22float2(scale), b = __half22float2(bias);
        o = __floats2half2_rn((a.raw ? m.x : sigmH(m.x)) * ((f[2*j] - mean) * inv) + b.x,
                              (a.raw ? m.y : sigmH(m.y)) * ((f[2*j+1] - mean) * inv) + b.y);
      }
      reinterpret_cast<uint32_t*>(&result)[j] = rounded(o, a.drop);
    }
    *reinterpret_cast<uint2*>(a.out + base + h * 128) = result;
  }
}
#undef D5_INLINE
#endif

template<int R>
__global__ void __launch_bounds__(Threads, 1)
fusedK(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mw, const __grid_constant__ Args a) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int cols = R <= 16 ? 128 : R <= 32 ? 256 : 512;
  constexpr int bytes = stageBytes<R>;
  constexpr uint32_t id = (1u << 4) | ((R / 8) << 17) | (8u << 24); // 128 x R x 16, F32
  static_assert(R % 16 == 0 && 6 * R <= cols && R * C * 2 <= Stages * bytes);
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ uint64_t full[Stages], done[Stages];
  __shared__ uint32_t addr;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int row0 = blockIdx.x * R, steps = a.K / 32;
  if (warp == 1) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(sa(&addr)), "n"(cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (!tid) {
#pragma unroll
    for (int b = 0; b < Stages; ++b) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(full + b)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(done + b)) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  syncTile();
  const uint32_t tm = addr;
  if (tid == 0) {
#pragma unroll 1
    for (int t = 0; t < steps; ++t) {
      const int b = t % Stages;
      if (t >= Stages) waitPhase(done + b, t / Stages - 1);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "r"(sa(full + b)), "r"(bytes) : "memory");
      load3(sm + b * bytes, &mw, 0, 0, t * 6, full + b);
      load3(sm + b * bytes + C * 64, &mx, t * 32, row0, 0, full + b);
    }
    // Both K values have a whole number of ring turns. Drain every slot
    // before using any of its bytes for the register-to-row transpose.
#pragma unroll
    for (int b = 0; b < Stages; ++b) waitPhase(done + b, steps / Stages - 1);
  } else if (tid == 32) {
#pragma unroll 1
    for (int t = 0; t < steps; ++t) {
      const int b = t % Stages;
      waitPhase(full + b, t / Stages);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint64_t w = desc(sm + b * bytes), x = desc(sm + b * bytes + C * 64);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int p = 0; p < 6; ++p)
          asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                       "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, acc; }"
                       :: "r"(tm + p * R), "l"(w + p * 512 + k * 2), "l"(x + k * 2),
                          "r"(id), "r"(t | k) : "memory");
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                   :: "r"(sa(done + b)) : "memory");
    }
  }
  syncTile();
  half* y = reinterpret_cast<half*>(sm);
  // Warp w reads its own 32 TMEM lanes and four rows per warp group.
  // Round at the same boundary as the original half-output GEMM.
#pragma unroll 1
  for (int r = (warp >> 2) * 4; r < R; r += 16) {
    const uint32_t src = tm + ((warp & 3) << 21) + r;
    float f[6][4];
#pragma unroll
    for (int p = 0; p < 6; ++p)
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(f[p][0]), "=f"(f[p][1]), "=f"(f[p][2]), "=f"(f[p][3]) : "r"(src + p * R) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int h = 0; h < 3; ++h) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        reinterpret_cast<half2*>(y)[(r + i) * (C / 2) + h * 128 + (tid & 127)] =
            __floats2half2_rn(f[2*h][i] * a.alpha, f[2*h+1][i] * a.alpha);
    }
  }
  syncTile();
  if (warp == 1)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tm), "n"(cols) : "memory");
  const ulonglong2 off = *reinterpret_cast<const ulonglong2*>(a.offsets);
#pragma unroll 1
  for (int r = warp; r < R; r += 16)
    if (row0 + r < a.rows) finishRow(a, y + r * C, row0 + r, off);
#endif
}

template<class Fn>
bool native(Fn fn, int threads, int bytes) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) { cudaGetLastError(); return false; }
  // Generic compute_100 can report both versions as 100. Only the real
  // kernels have barrier/transpose storage and more than four registers.
  if (attr.binaryVersion != 100 || attr.ptxVersion != 100 || attr.maxThreadsPerBlock != threads ||
      attr.numRegs <= 4 || !attr.sharedSizeBytes) return false;
  if (bytes && cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}
}  // namespace

bool configure() {
  return native(packK, 256, 0) && native(fusedK<16>, Threads, Stages * stageBytes<16>) &&
         native(fusedK<32>, Threads, Stages * stageBytes<32>) && native(fusedK<48>, Threads, Stages * stageBytes<48>);
}
void pack(const half* w, half* dst, int K, cudaStream_t stream) {
  packK<<<dim3(C / 32, K / 32), 256, 0, stream>>>(w, dst);
}
void launch(const CUtensorMap& x, const CUtensorMap& w, int tile, Args a, cudaStream_t stream) {
  const int grid = (a.rows + tile - 1) / tile;
  if (tile == 16) fusedK<16><<<grid, Threads, Stages * stageBytes<16>, stream>>>(x, w, a);
  else if (tile == 32) fusedK<32><<<grid, Threads, Stages * stageBytes<32>, stream>>>(x, w, a);
  else fusedK<48><<<grid, Threads, Stages * stageBytes<48>, stream>>>(x, w, a);
}
}  // namespace tc5diff16
#endif
