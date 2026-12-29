// B200 AF2 triangle, K=128. One persistent pair of CTAs owns 256 rows.
// The rank selects the left/right half of N in the resident K-major weights.
#include "tc5af2tri.h"
#if LF_TC5_AF2_TRI
#include <algorithm>
#include <array>
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#include "../../af3/src/ln8.cuh"
#endif

namespace tc5af2tri {
namespace {

constexpr int Threads = 320;
struct Control {
  uint64_t weights, raw[2], rawFree, stored[2];
  uint64_t aFull[2], aFree[2], dFull[2], dFree[2];
  uint32_t tm;
};
struct In {
  // Five half-weights, two normalized tiles and two 64-channel store buffers.
  static constexpr int A = 81920, Store = A + 65536, Bias = Store + 32768;
  static constexpr int Bytes = Bias + 640 * 4;
};
struct Out {
  // One half-weight, a normalized tile, product and two pair/gate buffers.
  static constexpr int A = 16384, Raw = A + 32768, Pair = Raw + 32768;
  static constexpr int Gate = Pair + 65536, Bias = Gate + 65536;
  static constexpr int Bytes = Bias + 128 * 4;
};
static_assert(In::Bytes + 1024 <= 232448 && Out::Bytes + 1024 <= 232448);

// [P_a, G_a, P_b, G_b, gating_linear, output_projection][channel][K].
// pg and its FP32 biases use interleaveTriK's 2*c+side order. wl and wo
// are untiled PH slices. The copy preserves all FP16 bits.
__global__ void packK(const half* pg, const half* wl, const half* wo, half* dst) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  int i = blockIdx.x * 256 + threadIdx.x;
  int g = i >> 14, c = (i >> 7) & 127, k = i & 127;
  dst[i] = g < 4 ? pg[k * 512 + (g & 1) * 256 + 2 * c + (g >> 1)]
                 : (g == 4 ? wl : wo)[k * 128 + c];
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
// Same two-CTA descriptor and barrier protocol as the AF2 pair transition.
constexpr uint32_t SW128 = 2u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWaitLocal(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void barWaitCluster(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(su(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void lnSync()      { asm volatile("barrier.cta.sync 2, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void arriveEvenRel(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(su(m)) : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(su(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(su(m)) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(su(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulkCommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulkWaitRead() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulkWait() {
  asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mma2F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc) : "memory");
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(su(m)), "h"((uint16_t)3) : "memory");
}
#define R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : R32_OUT(r) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef R32_OUT

__device__ __forceinline__ float sigmoid(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

// Element offset in two SW128 slabs of 128 rows by 64 channels.
__device__ __forceinline__ int sw(int r, int c) {
  return (c >> 6) * 8192 + r * 64 + ((c & 63) ^ ((r & 7) << 3));
}
__device__ __forceinline__ size_t pairRow(int q, int n, int np) {
  int i = q / np, j = q - i * np;
  return i < n && j < n ? (size_t)i * n + j : SIZE_MAX;
}

// triangleOutK<BIAS> adds lane + 32*k in order, then XOR 16,8,4,2,1.
// Read two adjacent BF16 rows together from the transposed TMA tile.
__device__ __forceinline__ void center(const B16* raw, half* a, const float* scale,
                                       const float* offset, int warp, int lane) {
  float sc[4], of[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    sc[k] = scale[lane + 32 * k];
    of[k] = offset[lane + 32 * k];
  }
#pragma unroll 2
  for (int row = 2 * warp; row < 128; row += 8) {
    float2 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
      v[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(raw + sw(lane + 32 * k, row)));
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float x[4], s = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[k] = e ? v[k].y : v[k].x;
        s += x[k];
      }
      for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(~0u, s, d);
      const float mean = s / 128;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[k] -= mean;
        q += x[k] * x[k];
      }
      for (int d = 16; d; d >>= 1) q += __shfl_xor_sync(~0u, q, d);
      const float inv = rsqrtf(q / 128 + 1e-5f);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        a[sw(row + e, lane + 32 * k)] = __float2half_rn(x[k] * inv * sc[k] + of[k]);
    }
  }
}

template<int N>
__device__ __forceinline__ void project(uint32_t dst, uint32_t a, uint32_t w) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t col = (k & 3) * 32;
    mma2F16(dst, sdesc(a + (k >> 2) * 16384 + col, 16, 1024, SW128),
            sdesc(w + (k >> 2) * (N * 64) + col, 16, 1024, SW128), idesc(256, N), k != 0);
  }
}

// For AB, the low 128 TMEM columns hold the projection, the high 128
// its gate. Multiplication by the mask comes last, even on padded rows.
__device__ __forceinline__ void emitIn(const Params& p, unsigned char* sm, const float* bias,
                                       int base, int g, uint32_t d) {
  int r = threadIdx.x;
  const float mask = pairRow(base + r, p.n, p.np) == SIZE_MAX ? 0.f : 1.f;
  for (int h = 0; h < 2; ++h) {
    unsigned char* buf = sm + In::Store + h * 16384;
    if (r == 0) bulkWaitRead<1>();
    epiSync();
#pragma unroll 1
    for (int j = 0; j < 64; j += 32) {
      uint32_t x[32], y[32];
      const int c = 64 * h + j;
      ld32(d + c, x);
      if (g < 2) ld32(d + c + 128, y);
      ldWait();
      if (g < 2) {
#pragma unroll
        for (int k = 0; k < 32; ++k) {
          const int u = 2 * (c + k) + g;
          const float z = __uint_as_float(x[k]) + bias[u];
          const float b = __uint_as_float(y[k]) + bias[256 + u];
          reinterpret_cast<B16*>(buf)[(j + k) * 128 + r] = __float2bfloat16_rn(z * sigmoid(b) * mask);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 32; k += 2) {
          const float u = __uint_as_float(x[k]) + bias[512 + c + k];
          const float v = __uint_as_float(x[k + 1]) + bias[513 + c + k];
          *reinterpret_cast<uint32_t*>(buf + 2 * sw(r, j + k)) = f16x2(u, v);
        }
      }
    }
    fenceProxy();
    epiSync();
    if (r == 0) {
      if (g < 2) tmaStore3(g ? &p.b : &p.a, buf, base, 64 * h, 0);
      else tmaStore3(&p.gate, buf, 64 * h, base, 0);
      bulkCommit();
    }
  }
}

__device__ __forceinline__ void emitOut(unsigned char* pair, const unsigned char* gate,
                                        const float* bias, uint32_t d) {
#pragma unroll 1
  for (int c = 0; c < 128; c += 32) {
    uint32_t x[32];
    ld32(d + c, x);
    ldWait();
#pragma unroll
    for (int k = 0; k < 32; k += 2) {
      const int at = 2 * sw(threadIdx.x, c + k);
      auto* dst = reinterpret_cast<__nv_bfloat162*>(pair + at);
      const float2 f = __bfloat1622float2(*dst);
      const float2 v = __half22float2(*reinterpret_cast<const half2*>(gate + at));
      *dst = __floats2bfloat162_rn(f.x + (__uint_as_float(x[k]) + bias[c + k]) * sigmoid(v.x),
                                  f.y + (__uint_as_float(x[k + 1]) + bias[c + k + 1]) * sigmoid(v.y));
    }
  }
}
#endif

template<bool Output>
__global__ void __launch_bounds__(Threads, 1) triangleK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ Control ctl;
  constexpr int Columns = Output ? 256 : 512;
  constexpr int Steps = Output ? 1 : 3;
  constexpr int A = Output ? Out::A : In::A;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, clusters = gridDim.x >> 1;
  const int nb = (p.n + 127) / 128;
  const int tiles = Output ? p.n * nb : (p.np * p.np + 127) / 128;
  const int rounds = ((tiles + 1) / 2 - cid + clusters - 1) / clusters;
  auto tile = [&](int t) { return 2 * (cid + t * clusters) + rank; };

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(su(&ctl.tm)), "n"(Columns) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    barInit(&ctl.weights, 1);
    barInit(&ctl.rawFree, 1);
    for (int i = 0; i < 2; ++i) {
      barInit(ctl.raw + i, 1);
      barInit(ctl.stored + i, 1);
      barInit(ctl.aFull + i, 2);
      barInit(ctl.aFree + i, 1);
      barInit(ctl.dFull + i, 1);
      barInit(ctl.dFree + i, 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    barExpect(&ctl.weights, A);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // A and B each take a full projection on rank 0, a full gate on
      // rank 1. For N=128 each CTA supplies 64 columns of the weight.
      if constexpr (!Output) {
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            tma3(sm + g * 32768 + h * 16384 + j * 8192, &p.weights,
                 64 * h, 64 * j, 2 * g + rank, &ctl.weights);
      }
      tma3(sm + A - 16384 + h * 8192, &p.weights, 64 * h, 64 * rank, Output ? 5 : 4, &ctl.weights);
    }
    barWaitLocal(&ctl.weights, 0);
  }
  float* bias = reinterpret_cast<float*>(sm + (Output ? Out::Bias : In::Bias));
  for (int i = tid; i < (Output ? 128 : 640); i += Threads) bias[i] = p.bias[i];
  fenceProxy();
  fenceBefore();
  __syncthreads();
  clusterSync();
  fenceAfter();
  const uint32_t tm = ctl.tm;
  // rawFree protects the single product buffer. stored[b] delays the next
  // raw[b] transaction until both LayerNorm and the epilogue have waited.
  if (warp == 8) {
    if constexpr (Output) {
      if (lane == 0) {
        for (int t = 0; t < rounds; ++t) {
          int i = tile(t) / nb, j = tile(t) % nb * 128, b = t & 1;
          if (t) barWaitLocal(&ctl.rawFree, (t - 1) & 1);
          if (t >= 2) barWaitLocal(ctl.stored + b, ((t - 2) >> 1) & 1);
          barExpect(ctl.raw + b, 3 * 32768);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            tma3(sm + Out::Raw + h * 16384, &p.product, j + h * 64, i, 0, ctl.raw + b);
            tma3(sm + Out::Pair + b * 32768 + h * 16384, &p.pair, h * 64, j, i, ctl.raw + b);
            tma3(sm + Out::Gate + b * 32768 + h * 16384, &p.gate, h * 64, j, i, ctl.raw + b);
          }
        }
      }
    }
  } else if (warp == 9) {
    // Only the even CTA issues MMAs. A is released after its final
    // consumer. TMEM slots alternate by product, independently of A.
    if (rank == 0 && lane == 0) {
      for (int t = 0; t < rounds; ++t) {
        const int ab = Output ? 0 : (t & 1);
        barWaitCluster(ctl.aFull + ab, Output ? (t & 1) : ((t >> 1) & 1));
        const uint32_t a = su(sm) + A + ab * 32768;
#pragma unroll
        for (int g = 0; g < Steps; ++g) {
          const int seq = t * Steps + g, b = seq & 1;
          if (seq >= 2) barWaitCluster(ctl.dFree + b, ((seq - 2) >> 1) & 1);
          fenceAfter();
          const uint32_t d = tm + b * (Columns / 2);
          if (!Output && g < 2) project<256>(d, a, su(sm) + g * 32768);
          else project<128>(d, a, su(sm) + A - 16384);
          commit2(ctl.dFull + b);
        }
        // Both ranks wait on reuse. A final multicast would have no
        // waiter to keep the peer barrier alive until the arrival.
        if (t + (Output ? 1 : 2) < rounds) commit2(ctl.aFree + ab);
      }
    }
  } else if (warp >= 4) {
    for (int t = 0; t < rounds; ++t) {
      const int ab = Output ? 0 : (t & 1);
      half* dst = reinterpret_cast<half*>(sm + A + ab * 32768);
      if constexpr (Output) {
        barWaitLocal(ctl.raw + (t & 1), (t >> 1) & 1);
        if (t) barWaitCluster(ctl.aFree, (t - 1) & 1);
        center(reinterpret_cast<const B16*>(sm + Out::Raw), dst, p.scale, p.offset, warp - 4, lane);
      } else {
        if (t >= 2) barWaitCluster(ctl.aFree + ab, ((t - 2) >> 1) & 1);
        // ln8Group folds the same XOR tree as lnRowsToShared. An invalid
        // row normalizes zeros, so t2 still sees the affine offset and bias.
        ln8Group<32, 4>(p.x, [&](int r) { return pairRow(tile(t) * 128 + r, p.n, p.np); },
            p.scale, p.offset, warp - 4, lane, [&](int r, int c, float4 v) {
              *reinterpret_cast<uint2*>(dst + sw(r, c)) = make_uint2(f16x2(v.x, v.y), f16x2(v.z, v.w));
            });
      }
      fenceProxy();
      lnSync();
      if (tid == 128) {
        if constexpr (Output) barArrive(&ctl.rawFree);
        arriveEvenRel(ctl.aFull + ab);
      }
    }
  } else {
    const uint32_t lanes = (uint32_t)(warp * 32) << 16;
    for (int t = 0; t < rounds; ++t) {
#pragma unroll 1
      for (int g = 0; g < Steps; ++g) {
        int seq = t * Steps + g, b = seq & 1;
        barWaitCluster(ctl.dFull + b, (seq >> 1) & 1);
        fenceAfter();
        const uint32_t d = tm + lanes + b * (Columns / 2);
        if constexpr (Output) {
          // dFull covers the MMA. Acquire the residual and gate TMA loads here.
          barWaitLocal(ctl.raw + b, (t >> 1) & 1);
          unsigned char* pp = sm + Out::Pair + b * 32768;
          emitOut(pp, sm + Out::Gate + b * 32768, bias, d);
          fenceProxy();
          epiSync();
          if (tid == 0) {
            if (tile(t) < tiles) {
              int i = tile(t) / nb, j = tile(t) % nb * 128;
              tmaStore3(&p.pair, pp, 0, j, i);
              tmaStore3(&p.pair, pp + 16384, 64, j, i);
              bulkCommit();
              bulkWaitRead<0>();
            }
            barArrive(ctl.stored + b);
          }
        } else if (tile(t) < tiles) {
          emitIn(p, sm, bias, tile(t) * 128, g, d);
        }
        // Even an entirely out-of-range partner releases every D slot.
        fenceBefore();
        epiSync();
        if (tid == 0) arriveEvenRel(ctl.dFree + b);
      }
    }
    if (tid == 0) bulkWait<0>();
  }
  fenceBefore();
  __syncthreads();
  clusterSync();
  if (warp == 9) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                 :: "r"(tm), "n"(Columns) : "memory");
  }
#else
  (void)p;
#endif
}

template<bool Output>
bool setup(int limit) {
  constexpr int bytes = Output ? Out::Bytes : In::Bytes;
  cudaFuncAttributes attr{};
  if (!probeOk(cudaFuncGetAttributes(&attr, triangleK<Output>)) ||
      attr.binaryVersion != 100 || attr.ptxVersion != 100 || attr.numRegs <= 4 ||
      attr.maxThreadsPerBlock < Threads || attr.sharedSizeBytes < sizeof(Control) ||
      bytes + attr.sharedSizeBytes > (size_t)limit) return false;
  return probeOk(cudaFuncSetAttribute(triangleK<Output>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}
}  // namespace

bool probe(int dev, Device& d) {
  int major, minor, cluster, limit;
  if (cudaPeekAtLastError() != cudaSuccess ||
      !probeOk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev)) ||
      major != 10 || minor != 0 ||
      !probeOk(cudaDeviceGetAttribute(&cluster, cudaDevAttrClusterLaunch, dev)) || !cluster ||
      !probeOk(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev)) || d.sms < 2 ||
      !probeOk(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      !setup<false>(limit) || !setup<true>(limit)) return false;
  cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
  if (!probeOk(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &d.encode, 12000, cudaEnableDefault, &q)))
    return false;
#else
  if (!probeOk(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &d.encode, cudaEnableDefault, &q)))
    return false;
#endif
  return q == cudaDriverEntryPointSuccess && d.encode;
}

cudaError_t pack(const half* pg, const half* wl, const half* wo, half* dst, cudaStream_t stream) {
  packK<<<384, 256, 0, stream>>>(pg, wl, wo, dst);
  return cudaPeekAtLastError();
}

bool maps(const Device& d, Params& in, Params& out, const half* w, B16* pair,
          B16* a, B16* b, half* gate, B16* prod, int n, int np) {
  using Encode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
      const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
      CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  auto encode = reinterpret_cast<Encode>(d.encode);
  auto map = [&](CUtensorMap& m, CUtensorMapDataType type, const void* ptr,
                 std::array<cuuint64_t, 3> dims, std::array<cuuint64_t, 2> pitch,
                 std::array<cuuint32_t, 3> box, CUtensorMapSwizzle swizzle) {
    const cuuint32_t unit[3] = {1, 1, 1};
    return encode(&m, type, 3, const_cast<void*>(ptr), dims.data(), pitch.data(), box.data(), unit,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  constexpr auto bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, fp = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_128B, plain = CU_TENSOR_MAP_SWIZZLE_NONE;
  const cuuint64_t l = n, pad = np, rows = pad * pad;
  in.n = out.n = n;
  in.np = out.np = np;
  in.x = pair;
  // Input stores cover the entire padded plane, with hardware clipping at
  // the final partial tile. Output tiles are clipped to the real square.
  if (!map(in.weights, fp, w, {128, 128, 6}, {256, 32768}, {64, 64, 1}, sw)) return false;
  out.weights = in.weights;
  return map(in.a, bf, a, {rows, 128, 1}, {rows * 2, rows * 256}, {128, 64, 1}, plain) &&
         map(in.b, bf, b, {rows, 128, 1}, {rows * 2, rows * 256}, {128, 64, 1}, plain) &&
         map(in.gate, fp, gate, {128, rows, 1}, {256, rows * 256}, {64, 128, 1}, sw) &&
         map(out.product, bf, prod, {l, l, 128}, {pad * 2, rows * 2}, {64, 1, 128}, sw) &&
         map(out.gate, fp, gate, {128, l, l}, {256, pad * 256}, {64, 128, 1}, sw) &&
         map(out.pair, bf, pair, {128, l, l}, {256, l * 256}, {64, 128, 1}, sw);
}

cudaError_t launch(bool output, const Params& p, int sms, cudaStream_t stream) {
  const int tiles = output ? p.n * ((p.n + 127) / 128) : (p.np * p.np + 127) / 128;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cfg.stream = stream;
  cfg.blockDim = dim3(Threads);
  cfg.gridDim = dim3(2 * std::min((tiles + 1) / 2, sms / 2));
  cfg.dynamicSmemBytes = output ? Out::Bytes : In::Bytes;
  return output ? cudaLaunchKernelEx(&cfg, triangleK<true>, p) : cudaLaunchKernelEx(&cfg, triangleK<false>, p);
}
}  // namespace tc5af2tri
#endif
