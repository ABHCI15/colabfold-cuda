// Two CTAs keep 256 normalized rows on chip while streaming the four projections.
#include "tc5gridwide.h"

#if LF_TC5_GRID_WIDE && !LF_PAIR_FP16
#include <cuda_bf16.h>
#include <type_traits>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) && __CUDA_ARCH__ == 1000
#define LF_GRID_WIDE_NATIVE 1
#else
#define LF_GRID_WIDE_NATIVE 0
#endif

namespace tc5gridwide {
namespace {

constexpr int Threads = 320;
constexpr int StageBytes = 128 * 64 * 2;
template<int C> struct Layout {
  static constexpr int Stages = C == 256 ? 7 : C == 320 ? 6 : 5;
  static constexpr int W = 128 * C * 2;
  static constexpr int Epi = W + Stages * StageBytes;
  static constexpr int Gate = Epi + 8 * 32 * 64 * 2;
  static constexpr int Bar = Gate + C * 4;
  static constexpr int Bytes = Bar + 256;
  static_assert(Bytes <= 232448 && (W % 1024) == 0 && (Bar % 16) == 0);
};

// qkvgWeight(..., true) transposes Q, K and G into [K,N]. Here we want
// [N,K] for TMA, so only V and the unpadded head projection need transposing.
__global__ void packK(const half* q, const half* k, const half* v, const half* g, const half* b,
                      half* dst, int C) {
#if LF_GRID_WIDE_NATIVE
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = i / C, x = i % C, h = col - 4 * C;
  if (col < C) dst[i] = q[i];
  else if (col < 2 * C) dst[i] = k[i - C * C];
  else if (col < 3 * C) dst[i] = v[x * C + col - 2 * C];
  else if (col < 4 * C) dst[i] = g[i - 3 * C * C];
  else if (h < 16) dst[i] = h < C / 32 ? b[x * (C / 32) + h] : __float2half(0.f);
#endif
}

#if LF_GRID_WIDE_NATIVE
__device__ __forceinline__ unsigned smAddr(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void init(uint64_t* m, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smAddr(m)), "r"(count) : "memory");
}
__device__ __forceinline__ void waitPhase(uint64_t* m, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;"
               " @!p bra W; }" :: "r"(smAddr(m)), "r"(phase) : "memory");
}
__device__ __forceinline__ void arriveLeader(uint64_t* m) {
  asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %0, 0;"
               " mbarrier.arrive.release.cluster.shared::cluster.b64 _, [a]; }"
               :: "r"(smAddr(m)) : "memory");
}
__device__ __forceinline__ void commitBoth(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(smAddr(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void beforeSync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void afterSync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// Both ranks land a local box and credit the same transaction count on rank zero.
__device__ __forceinline__ void loadW(void* dst, const CUtensorMap* map, int k, int col, uint64_t* full) {
  asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %4, 0;"
               " cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3}], [a]; }"
               :: "r"(smAddr(dst)), "l"(map), "r"(k), "r"(col), "r"(smAddr(full)) : "memory");
}

__device__ __forceinline__ uint64_t desc(unsigned addr) {
  // K-major SW128, leading offset 16 B, stride 1024 B.
  return ((addr >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

__device__ __forceinline__ void mma(unsigned d, unsigned a, unsigned w, int cols, int acc) {
  const unsigned id = (1u << 4) | ((cols >> 3) << 17) | (16u << 24);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
               " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(d), "l"(desc(a)), "l"(desc(w)), "r"(id), "r"(acc) : "memory");
}

__device__ __forceinline__ void read32(unsigned addr, float* dst) {
  auto* x = reinterpret_cast<unsigned*>(dst);
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32"
               " {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]),
                 "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]), "=r"(x[14]), "=r"(x[15]),
                 "=r"(x[16]), "=r"(x[17]), "=r"(x[18]), "=r"(x[19]), "=r"(x[20]), "=r"(x[21]), "=r"(x[22]), "=r"(x[23]),
                 "=r"(x[24]), "=r"(x[25]), "=r"(x[26]), "=r"(x[27]), "=r"(x[28]), "=r"(x[29]), "=r"(x[30]), "=r"(x[31])
               : "r"(addr) : "memory");
}

// SW128 index in half elements. A is a sequence of [128,64] tiles.
__device__ __forceinline__ int sw(int r, int c) {
  return (c >> 6) * 8192 + r * 64 + ((c & 63) ^ ((r & 7) * 8));
}

template<int C>
__device__ __forceinline__ void normalize(const Args& p, unsigned start, half* a, int warp, int lane) {
  // Match lnNormHeadsK's lane assignments and FP32 moment reduction, including
  // the scalar C=320 path. The second pass applies the affine and rounds once.
  constexpr int K = C / 32, V = C == 256 ? 8 : C == 384 ? 4 : 1;
  using Vec = std::conditional_t<V == 8, uint4, uint2>;
  float scale[K], offset[K];
#pragma unroll
  for (int t = 0; t < K; ++t) {
    const int c = (lane + 32 * (t / V)) * V + t % V;
    scale[t] = p.scale[c];
    offset[t] = p.offset[c];
  }
#pragma unroll 2
  for (int r = warp; r < 128; r += 8) {
    const unsigned q = start + r, n = p.n;
    const bool live = q < p.end;
    const unsigned src = p.tr ? (q % n) * n + q / n : q;
    const auto* row = static_cast<const __nv_bfloat16*>(p.pair) + (live ? (size_t)src * C : 0);
    float x[K], s = 0.f, ss = 0.f;
#pragma unroll
    for (int t = 0; t < K; t += V) {
      const int c = (lane + 32 * (t / V)) * V;
      if constexpr (V == 1) {
        x[t] = live ? __bfloat162float(row[c]) : 0.f;
        s += x[t];
        ss += x[t] * x[t];
      } else {
        const Vec z = live ? *reinterpret_cast<const Vec*>(row + c) : Vec{};
#pragma unroll
        for (int j = 0; j < V; j += 2) {
          const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&z)[j / 2]);
          x[t + j] = f.x;
          x[t + j + 1] = f.y;
          s += f.x + f.y;
          ss += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      s += __shfl_xor_sync(~0u, s, d);
      ss += __shfl_xor_sync(~0u, ss, d);
    }
    const float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int t = 0; t < K; t += V) {
      const int c = (lane + 32 * (t / V)) * V;
      if constexpr (V == 1) {
        a[sw(r, c)] = live ? __float2half_rn((x[t] - mean) * inv * scale[t] + offset[t]) : __float2half(0.f);
      } else {
        Vec v{};
#pragma unroll
        for (int j = 0; j < V; j += 2) {
          const int i = t + j;
          reinterpret_cast<half2*>(&v)[j / 2] = __floats2half2_rn(
              (x[i] - mean) * inv * scale[i] + offset[i],
              (x[i + 1] - mean) * inv * scale[i + 1] + offset[i + 1]);
        }
        *reinterpret_cast<Vec*>(a + sw(r, c)) = live ? v : Vec{};
      }
    }
  }
}

// One warp owns 32 rows of a 64-column slice. Transpose the store order
// through warp-private SMEM so eight adjacent lanes write a whole cache line.
template<int C>
__device__ __forceinline__ void store64(const Args& p, unsigned row, int col, unsigned tm,
                                       half* tile, const float* gate, int lane) {
  float x[64];
  read32(tm, x);
  read32(tm + 32, x + 32);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  const bool add = p.gate && col >= 3 * C;
#pragma unroll
  for (int j = 0; j < 64; j += 8) {
    uint4 v;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      half2 h = __floats2half2_rn(x[j + i], x[j + i + 1]);
      // launchAddGateBias reads back the already rounded GEMM result.
      if (add) {
        const int k = col - 3 * C + j + i;
        const float2 f = __half22float2(h);
        h = __floats2half2_rn(f.x + gate[k], f.y + gate[k + 1]);
      }
      reinterpret_cast<half2*>(&v)[i / 2] = h;
    }
    *reinterpret_cast<uint4*>(tile + sw(lane, j)) = v;
  }
  __syncwarp();
#pragma unroll
  for (int r = lane / 8; r < 32; r += 4) {
    const int c = (lane & 7) * 8;
    if (row + r < p.writeEnd) {
      half* dst = p.out + (size_t)(row + r - p.begin) * (4 * C) + col + c;
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tile + sw(r, c));
    }
  }
  __syncwarp();
}

template<int C>
__device__ __forceinline__ void storeBias(const Args& p, unsigned q, unsigned tm) {
  float x[32];
  read32(tm, x);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  if (q >= p.end) return;
  const unsigned n = p.n, i = q / n, j = q % n;
  const bool flip = p.tr != p.swap;
  const unsigned a = flip ? j : i, b = flip ? i : j;
#pragma unroll
  for (int h = 0; h < C / 32; ++h) {
    half* dst = p.bias + ((size_t)h * n + a) * p.stride;
    dst[b] = __float2half_rn(1.4426950408889634074f * x[h]);
    if (b + 1 == n)
      for (int k = p.n; k < p.stride; ++k) dst[k] = __float2half(0.f);
  }
}
#endif

template<int C>
__global__
#if LF_GRID_WIDE_NATIVE
__launch_bounds__(Threads, 1)
#endif
void gridWideK(const __grid_constant__ Maps maps, const __grid_constant__ Args p) {
#if LF_GRID_WIDE_NATIVE
  using L = Layout<C>;
  constexpr int S = L::Stages, K = C / 64;
  extern __shared__ __align__(1024) unsigned char sm[];
  auto* gate = reinterpret_cast<float*>(sm + L::Gate);
  auto* ready = reinterpret_cast<uint64_t*>(sm + L::Bar);
  auto *loaded = ready + 1, *used = loaded + S, *done = used + S, *freeD = done + 2;
  auto* base = reinterpret_cast<unsigned*>(freeD + 2);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x & 1;
  const unsigned first = p.begin + (blockIdx.x >> 1) * 256u, start = first + rank * 128;
  // A cluster straddling writeEnd runs the same strips on both ranks.
  // Whole clusters beyond it in chunk zero only need the small bias product.
  const int strips = first < p.writeEnd ? K : 0;
  const int groups = strips + int(p.bias != nullptr);

  if (warp == 9) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smAddr(base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (!tid) {
    init(ready, 16);
#pragma unroll
    for (int i = 0; i < S; ++i) { init(loaded + i, 1); init(used + i, 1); }
#pragma unroll
    for (int i = 0; i < 2; ++i) { init(done + i, 1); init(freeD + i, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (p.gate && strips)
    for (int i = tid; i < C; i += Threads) gate[i] = p.gate[i];
  beforeSync();
  __syncthreads();
  clusterSync();
  afterSync();
  const unsigned tm = *base;

  if (warp == 8 && !lane) {
    for (int g = 0; g < groups; ++g) {
      const bool small = g == strips;
      // Bias takes 16 columns on rank zero. Rank one's box is zero-filled
      // beyond the map, with the same completion byte count.
      const int col = small ? 16 * rank : 256 * g + 128 * rank;
      const unsigned bytes = 2 * (small ? 16 : 128) * 64 * sizeof(half);
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int seq = g * K + k, slot = seq % S;
        if (seq >= S) waitPhase(used + slot, (seq / S - 1) & 1);
        if (!rank)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                       :: "r"(smAddr(loaded + slot)), "r"(bytes) : "memory");
        loadW(sm + L::W + slot * StageBytes, small ? &maps.bias : &maps.proj, 64 * k, col, loaded + slot);
      }
    }
  } else if (warp == 9 && !rank && !lane) {
    waitPhase(ready, 0);
    afterSync();
    for (int g = 0; g < groups; ++g) {
      const int d = g & 1;
      if (g >= 2) waitPhase(freeD + d, (g / 2 - 1) & 1);
      const int cols = g == strips ? 32 : 256;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int seq = g * K + k, slot = seq % S;
        waitPhase(loaded + slot, (seq / S) & 1);
        afterSync();
#pragma unroll
        for (int j = 0; j < 4; ++j)
          mma(tm + 256 * d, smAddr(sm) + k * StageBytes + 32 * j,
              smAddr(sm) + L::W + slot * StageBytes + 32 * j, cols, k + j);
        commitBoth(used + slot);
      }
      commitBoth(done + d);
    }
  } else if (warp < 8) {
    normalize<C>(p, start, reinterpret_cast<half*>(sm), warp, lane);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (!lane) arriveLeader(ready);
    const int r = (warp & 3) * 32;
    const unsigned addr = tm + (unsigned(r) << 16);
    half* tile = reinterpret_cast<half*>(sm + L::Epi) + warp * 32 * 64;
    for (int g = 0; g < strips; ++g) {
      const int d = g & 1;
      waitPhase(done + d, (g / 2) & 1);
      afterSync();
#pragma unroll 1
      for (int c = (warp >> 2) * 128; c < (warp / 4 + 1) * 128; c += 64)
        store64<C>(p, start + r, 256 * g + c, addr + 256 * d + c, tile, gate, lane);
      beforeSync();
      __syncwarp();
      // TMEM reads have completed. No global output needs publishing to the issuer.
      if (!lane)
        asm volatile("{ .reg .b32 a; mapa.shared::cluster.u32 a, %0, 0;"
                     " mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [a]; }"
                     :: "r"(smAddr(freeD + d)) : "memory");
    }
    if (p.bias && warp < 4) {
      waitPhase(done + (strips & 1), (strips / 2) & 1);
      afterSync();
      storeBias<C>(p, start + r + lane, addr + 256 * (strips & 1));
    }
  }
  beforeSync();
  __syncthreads();
  clusterSync();
  if (warp == 9) {
    afterSync();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#endif
}

template<int C> bool probeWidth() {
  cudaFuncAttributes attr{};
  // A compute_100 JIT stub can report BOTH versions as 100. Only the
  // architecture-specific body has the 320-thread bound and live registers.
  return cudaFuncGetAttributes(&attr, gridWideK<C>) == cudaSuccess &&
         attr.binaryVersion == 100 && attr.ptxVersion == 100 &&
         attr.maxThreadsPerBlock == Threads && attr.numRegs > 4 && !attr.localSizeBytes &&
         cudaFuncSetAttribute(gridWideK<C>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              Layout<C>::Bytes) == cudaSuccess;
}

template<int C> cudaError_t run(const Maps& maps, Args args, cudaStream_t stream) {
  if (args.end <= args.begin) return cudaSuccess;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(2 * ((args.end - args.begin + 255u) / 256u));
  cfg.blockDim = dim3(Threads);
  cfg.dynamicSmemBytes = Layout<C>::Bytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, gridWideK<C>, maps, args);
}

}  // namespace

bool probe(int C) {
  int dev, maj, min, clusters, sms;
  const bool ok = cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj == 10 &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && min == 0 &&
      cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, dev) == cudaSuccess && clusters &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms >= 2 &&
      (C == 256 ? probeWidth<256>() : C == 320 ? probeWidth<320>() : C == 384 && probeWidth<384>());
  if (!ok) (void)cudaGetLastError();
  return ok;
}

cudaError_t pack(const half* q, const half* k, const half* v, const half* g, const half* b,
                 half* dst, int C, cudaStream_t stream) {
  packK<<<((4 * C + 16) * C + 255) / 256, 256, 0, stream>>>(q, k, v, g, b, dst, C);
  return cudaGetLastError();
}

cudaError_t launch(int C, const Maps& maps, Args args, cudaStream_t stream) {
  switch (C) {
    case 256: return run<256>(maps, args, stream);
    case 320: return run<320>(maps, args, stream);
    case 384: return run<384>(maps, args, stream);
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace tc5gridwide
#endif
