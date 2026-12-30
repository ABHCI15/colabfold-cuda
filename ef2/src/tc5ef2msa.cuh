// One 128-row cluster, with the same K order and rounding points as the
// 16-column transition. The only global stores update the BF16 rows.
#pragma once
#include "../../af3/src/kshard.h"
#include "tc5ef2msa.h"

#if LF_TC5_EF2_MSA_TRANS
#include <cuda_fp16.h>

namespace tc5ef2msa {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
constexpr int X = 0, Weight = 16384, Gated = Weight + 2 * Stage, Control = Gated + 8192;
static_assert(Control + 128 == Bytes && (Control & 1023) == 0);
struct Barriers {
  uint64_t xReady, full[2], empty[2], up[2], gated, down;
  uint32_t tm;
};
static_assert(sizeof(Barriers) <= 128);

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void wait(uint64_t* b, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
               "@!p bra W; }" :: "r"(sa(b)), "r"(phase & 1) : "memory");
}
__device__ __forceinline__ void before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  before();
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  after();
}
// The four consumer warps on each rank publish X or H to the even CTA.
__device__ __forceinline__ void publish(uint64_t* b, int lane) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  before();
  __syncwarp();
  if (!lane)
    asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %0, 0; "
                 "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [a]; }" :: "r"(sa(b)) : "memory");
}
__device__ __forceinline__ void load(void* dst, const CUtensorMap* map, int col, int row, uint64_t* b) {
  asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %4, 0; "
               "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [a]; }"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(col), "r"(row), "r"(sa(b)) : "memory");
}
__device__ __forceinline__ void commit(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(b)), "h"((uint16_t)3) : "memory");
}

// Both the TMA producer and the MMA issuer visit these stages in order.
// Preload the next up product while the consumers form this chunk's H.
template<class Up, class Down>
__device__ __forceinline__ void schedule(int chunks, Up up, Down down) {
  up(0);
  for (int c = 0; c < chunks; ++c) {
    if (c + 1 < chunks) up(c + 1);
    down(c);
  }
}

__device__ __forceinline__ uint64_t desc(uint32_t addr, bool narrow = false) {
  // MN-major SW64 has two 32-column atoms separated by 1024 bytes.
  // SW128 uses one atom. Stride is eight rows in either layout.
  const uint64_t layout = narrow ? (4ull << 61) | (32ull << 32) | (64ull << 16)
                                 : (2ull << 61) | (64ull << 32) | (1ull << 16);
  return layout | (1ull << 46) | ((addr >> 4) & 0x3fffu);
}
template<bool Up>
__device__ __forceinline__ void product(uint32_t d, uint32_t a, uint32_t b, bool acc) {
  // M=N=128, FP32 D, K-major A, MN-major B, FP16 inputs.
  constexpr uint32_t id = (8u << 24) | (16u << 17) | (1u << 16) | (1u << 4);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
               "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(d), "l"(desc(a)), "l"(desc(b, Up)), "r"(id), "r"((int)acc) : "memory");
}

__device__ __forceinline__ void read16(uint32_t src, float* v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                 "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(src) : "memory");
}
__device__ __forceinline__ void readWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// Four strided channels per lane, as in lnRowsToShared<128> on sm_100a.
__device__ __forceinline__ void normalize(const Params& p, half* x, int row0, int warp, int lane) {
  float scale[4], offset[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    scale[i] = p.scale[lane + 32 * i];
    offset[i] = p.offset[lane + 32 * i];
  }
#pragma unroll 2
  for (int r = warp; r < 64; r += 4) {
    const int row = row0 + r;
    float v[4], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = row < p.rows ? __bfloat162float(p.m[(size_t)row * 128 + lane + 32 * i]) : 0.f;
      sum += v[i];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum / 128.f;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { float d = v[i] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(q / 128.f + 1e-5f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = (i >> 1) * 4096 + r * 64 + ((lane + (i & 1) * 32) ^ ((r & 7) * 8));
      x[idx] = __float2half_rn((v[i] - mean) * inv * scale[i] + offset[i]);
    }
  }
}
__device__ __forceinline__ float gate(float a, float b) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a));
  return a * fmaf(0.5f, t, 0.5f) * b;
}
__device__ __forceinline__ void swiglu(uint32_t d, unsigned char* h, int r, int halfN) {
#pragma unroll 1
  for (int part = 0; part < 2; ++part) {
    float a[16], b[16];
    read16(d + 16 * part, a);
    read16(d + 32 + 16 * part, b);
    readWait();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t w[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = j * 8 + k * 2;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(w[k]) : "f"(gate(a[i], b[i])), "f"(gate(a[i+1], b[i+1])));
      }
      const int group = (4 * halfN + 2 * part + j) ^ (r & 7);
      reinterpret_cast<uint4*>(h)[8 * r + group] = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
}

// Exchange each warp's 32x32 FP32 strip in its own 4 KiB of the retired X.
// Eight lanes update one contiguous 32-channel segment at a time.
__device__ __forceinline__ void residual(const Params& p, uint32_t d, float4* tmp, int row0, int lane, int halfN) {
#pragma unroll 1
  for (int part = 0; part < 2; ++part) {
    float v[32];
    read16(d + 32 * part, v);
    read16(d + 32 * part + 16, v + 16);
    readWait();
#pragma unroll
    for (int j = 0; j < 8; ++j)
      tmp[8 * lane + (j ^ (lane & 7))] = make_float4(v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]);
    __syncwarp();
#pragma unroll 2
    for (int r = lane >> 3; r < 32; r += 4) {
      const int row = row0 + r, col = (lane & 7) * 4;
      if (row < p.rows) {
        const float4 a = tmp[r * 8 + ((lane & 7) ^ (r & 7))];
        auto* ptr = reinterpret_cast<__nv_bfloat162*>(p.m + (size_t)row * 128 + halfN * 64 + part * 32 + col);
        const float2 lo = __bfloat1622float2(ptr[0]), hi = __bfloat1622float2(ptr[1]);
        ptr[0] = __floats2bfloat162_rn(lo.x + a.x, lo.y + a.y);
        ptr[1] = __floats2bfloat162_rn(hi.x + a.z, hi.y + a.w);
      }
    }
    __syncwarp();
  }
}
#endif

__global__ void
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__launch_bounds__(Threads, 3)
#endif
transition(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  auto& b = *reinterpret_cast<Barriers*>(sm + Control);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, row0 = (int)blockIdx.x * 64, chunks = p.width / 64;
  if (warp == 5) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(sa(&b.tm)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (!tid) {
    init(&b.xReady, 8);
    init(&b.gated, 8);
    init(&b.down, 1);
    for (int i = 0; i < 2; ++i) { init(b.full+i, 1); init(b.empty+i, 1); init(b.up+i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  clusterSync();
  const uint32_t tm = b.tm;

  if (warp == 4 && !lane) {
    int seq = 0;
    auto acquire = [&]() {
      const int s = seq & 1;
      if (seq >= 2) wait(b.empty + s, (seq >> 1) - 1);
      if (!rank)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 4096;" :: "r"(sa(b.full + s)) : "memory");
      ++seq;
      return s;
    };
    auto up = [&](int c) {
      const int n = c * 64 + rank * 32;
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        const int s = acquire();
        unsigned char* dst = sm + Weight + s * Stage;
        load(dst, &p.weights.up, n, k * 16, b.full + s);
        load(dst + Stage / 2, &p.weights.up, p.width + n, k * 16, b.full + s);
      }
    };
    auto down = [&](int c) {
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        const int s = acquire();
        load(sm + Weight + s * Stage, &p.weights.down, rank * 64, c * 64 + k * 16, b.full + s);
      }
    };
    schedule(chunks, up, down);
  } else if (warp == 5 && !lane && !rank) {
    const uint32_t base = sa(sm);
    int seq = 0;
    auto acquire = [&]() {
      const int s = seq & 1;
      wait(b.full + s, seq >> 1);
      after();
      ++seq;
      return s;
    };
    auto up = [&](int c) {
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        const int s = acquire();
        const uint32_t x = base + X + (k / 4) * 8192 + (k % 4) * 32;
        product<true>(tm + (c & 1) * 64, x, base + Weight + s * Stage, k != 0);
        commit(b.empty + s);
      }
      commit(b.up + (c & 1));
    };
    auto down = [&](int c) {
      // All eight warps have finished reading D1[c%2] before up(c+2).
      wait(&b.gated, c);
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        const int s = acquire();
        product<false>(tm + 128, base + Gated + k * 32, base + Weight + s * Stage, c || k);
        // Only the final two K steps have no subsequent producer.
        if (c + 1 < chunks || k < 2) commit(b.empty + s);
      }
      commit(&b.down);
    };
    wait(&b.xReady, 0);
    schedule(chunks, up, down);
  } else if (warp < 4) {
    // Even an entirely padded odd rank supplies weights and all releases.
    normalize(p, reinterpret_cast<half*>(sm + X), row0, warp, lane);
    publish(&b.xReady, lane);
    // In Layout B, warps 0/1 and 2/3 cover the same rows in opposite
    // halves of N. Each half holds 32 gates followed by their 32 values.
    const uint32_t d = tm + ((uint32_t)(warp * 32) << 16);
    const int r = (warp & 1) * 32, halfN = warp >> 1;
    for (int c = 0; c < chunks; ++c) {
      wait(b.up + (c & 1), c >> 1);
      if (c) wait(&b.down, c - 1);
      after();
      swiglu(d + (c & 1) * 64, sm + Gated, r + lane, halfN);
      publish(&b.gated, lane);
    }
    wait(&b.down, chunks - 1);
    after();
    residual(p, d + 128, reinterpret_cast<float4*>(sm + X + warp * 4096), row0 + r, lane, halfN);
  }

  clusterSync();
  if (warp == 5)
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(tm) : "memory");
#else
  (void)p;
#endif
}
#else
;
#endif

inline const void* kernel() { return reinterpret_cast<const void*>(transition); }
}  // namespace tc5ef2msa
#endif
