// One 128-row atom tile per CTA. All inputs and outputs use the ordinary
// atom.cuh layout. Only TMA and the shared-memory stores permute elements.
#include "tc5atom.h"

#if LF_TC5_ATOM
namespace tc5atom {
namespace {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
constexpr int bound = threads;
#else
constexpr int bound = 1;  // also distinguishes JIT-compiled compute_100
#endif

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ uint32_t addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void syncTile() {
  asm volatile("fence.proxy.async.shared::cta; tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// Each barrier has one producer and one phase. The allocating warp also
// releases all 512 columns, after every warp's last TMEM read.
template<int Count>
__device__ __forceinline__ uint32_t begin(uint64_t* bar) {
  uint32_t* base = reinterpret_cast<uint32_t*>(bar + Count);
  if (threadIdx.x < Count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(addr(bar + threadIdx.x)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(addr(base)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  syncTile();
  return *base;
}
__device__ __forceinline__ void release(uint32_t tm) {
  syncTile();
  if (threadIdx.x < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
}
__device__ __forceinline__ void wait(uint64_t* bar) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0, 0x989680; @!p bra W; }"
               :: "r"(addr(bar)) : "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void complete(uint64_t* bar) {
  if (threadIdx.x == 0)
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(addr(bar)) : "memory");
  wait(bar);
}

__device__ __forceinline__ void loadWeight(half* dst, const CUtensorMap* map, int n, int k, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(addr(bar)) : "memory");
#pragma unroll
  for (int j = 0; j < 2; ++j)
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(addr(dst + j * tile / 2)), "l"((uint64_t)map), "r"(n + 64 * j), "r"(k), "r"(0), "r"(addr(bar)) : "memory");
}

// A is K-major, B is MN-major ([K,N] with N contiguous). B's next slab
// starts 128 rows of 128 bytes later. Both advance 8 rows per 1024 bytes.
__device__ __forceinline__ uint64_t desc(const half* p, uint32_t leading) {
  return (addr(p) >> 4) | ((uint64_t)(leading >> 4) << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void product(uint32_t d, const half* a, const half* b, uint64_t* loaded, bool add = false) {
  wait(loaded);
  constexpr uint32_t id = (1u << 4) | (1u << 16) | (16u << 17) | (8u << 24);
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint64_t da = desc(a + (step >> 2) * (tile / 2) + (step & 3) * 16, 16);
    const uint64_t db = desc(b + step * 16 * 64, 16384);
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(d), "l"(da), "l"(db), "r"(id), "r"(int(add || step)) : "memory");
  }
}

// Four warpgroups split N into 32-column stripes. Each lane owns a row.
__device__ __forceinline__ uint32_t stripe(uint32_t tm) {
  return tm + ((threadIdx.x & 96) << 16) + (threadIdx.x >> 7) * 32;
}
__device__ __forceinline__ void read16(uint32_t src, float* v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                 "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(src));
}
__device__ __forceinline__ void readWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
  uint32_t x;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(x) : "f"(b), "f"(a));
  return x;
}
__device__ __forceinline__ uint2 halves(float4 v) { return make_uint2(pack(v.x, v.y), pack(v.z, v.w)); }
__device__ __forceinline__ float4 floats(uint2 u) {
  float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store16(half* s, int offset, const float* v) {
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
    int j = sw<64>(threadIdx.x & 127, (threadIdx.x >> 7) * 32 + offset + i);
    *reinterpret_cast<uint4*>(s + j) = make_uint4(pack(v[i], v[i+1]), pack(v[i+2], v[i+3]),
                                                  pack(v[i+4], v[i+5]), pack(v[i+6], v[i+7]));
  }
}
__device__ __forceinline__ void halfTile(half* s, uint32_t tm) {
  float v[32];
  read16(stripe(tm), v);
  read16(stripe(tm) + 16, v + 16);
  readWait();
  store16(s, 0, v);
  store16(s, 16, v + 16);
}
__device__ __forceinline__ float4 addGate(float4 x, float4 y, const float* g) {
  const float4 a = *reinterpret_cast<const float4*>(g);
  return make_float4(x.x + y.x * a.x, x.y + y.y * a.y, x.z + y.z * a.z, x.w + y.w * a.w);
}
__device__ __forceinline__ float4 maskRow(float4 x, const float* mask, int r) {
  if (!mask) return x;
  float m = mask[r];
  return make_float4(x.x * m, x.y * m, x.z * m, x.w * m);
}
__device__ __forceinline__ float4 normalize(float4 x, bool raw) {
  float s = (x.x + x.y) + (x.z + x.w);
#pragma unroll
  for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(~0u, s, d);
  float m = s * (1.f / 128.f);
  x.x -= m; x.y -= m; x.z -= m; x.w -= m;
  float q = (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
#pragma unroll
  for (int d = 16; d; d >>= 1) q += __shfl_xor_sync(~0u, q, d);
  float inv = rsqrtf(q * (1.f / 128.f) + (raw ? 0.1f : 1e-5f));
  return make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
}
__device__ __forceinline__ float4 affine(float4 x, const float* scale, const float* shift) {
  return addGate(*reinterpret_cast<const float4*>(shift), x, scale);
}
__device__ __forceinline__ uint2 load4h(const half* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void qkvInput(const QkvArgs& p, half* xq, half* xk, int r, int c) {
  const int row = blockIdx.x * 128 + r;
  uint2 q{}, k{};
  if (row < p.rows) {
    const size_t i = (size_t)row * 128 + c;
    if (p.pre) {
      q = load4h(p.xq + i);
      k = load4h(p.xk + i);
    } else {
      int pr = (unsigned)row % (unsigned)p.period;
      const size_t j = (size_t)pr * 128 + c;
      float4 v = *reinterpret_cast<float4*>(p.act + i);
      if (p.prevAtt) v = addGate(v, floats(load4h(p.prevAtt + i)), p.prevAttGate + j);
      if (p.prevY) v = addGate(v, floats(load4h(p.prevY + i)), p.prevGate + j);
      if (p.prevAtt || p.prevY) {
        v = maskRow(v, p.mask, pr);
        *reinterpret_cast<float4*>(p.act + i) = v;
      }
      float4 n = normalize(v, p.raw);
      float4 f = affine(n, p.qs + j, p.qh + j);
      q = halves(f);
      if (p.chained) n = normalize(f, p.raw);  // before rounding the queries
      k = halves(affine(n, p.ks + j, p.kh + j));
    }
  }
  *reinterpret_cast<uint2*>(xq + sw<64>(r, c)) = q;
  *reinterpret_cast<uint2*>(xk + sw<64>(r, c)) = k;
}
#endif

__global__ void __launch_bounds__(bound, 1)
atomQkv(const __grid_constant__ QkvArgs p, const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap g,
        const __grid_constant__ CUtensorMap k, const __grid_constant__ CUtensorMap v) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) half s[];
  half* w = s + 2 * tile;
  uint64_t* bar = reinterpret_cast<uint64_t*>(s + 6 * tile);
  const uint32_t tm = begin<5>(bar);
  const int t = threadIdx.x;
  if (t == 0) {
    loadWeight(w, &q, 0, 0, bar);
    loadWeight(w + tile, &g, 0, 0, bar + 1);
    loadWeight(w + 2 * tile, &k, 0, 0, bar + 2);
    loadWeight(w + 3 * tile, &v, 0, 0, bar + 3);
  }
#pragma unroll 2
  for (int r = t / 32; r < 128; r += threads / 32) qkvInput(p, s, s + tile, r, (t & 31) * 4);
  syncTile();
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) product(tm + i * 128, s + (i / 2) * tile, w + i * tile, bar + i);
  }
  complete(bar + 4);
  // The weights are dead. Reuse their slots for coalesced [q|g] and [k|v] stores.
#pragma unroll 1
  for (int i = 0; i < 4; ++i) halfTile(w + i * tile, tm + i * 128);
  release(tm);
#pragma unroll
  for (int j = t; j < 4 * tile / 8; j += threads) {
    int r = j / 16 % 128, c = (j % 16) * 8, i = j / (tile / 8);
    int row = blockIdx.x * 128 + r;
    if (row < p.rows) {
      half* dst = (i < 2 ? p.qg : p.kv) + (size_t)row * 256 + (i & 1) * 128 + c;
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(w + i * tile + sw<64>(r, c));
    }
  }
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ void ffnInput(const FfnArgs& p, half* x, const half* att, float* residual, int r, int c) {
  const int row = blockIdx.x * 128 + r;
  uint2 tn{};
  if (row < p.rows) {
    const int pr = (unsigned)row % (unsigned)p.period;
    const size_t i = (size_t)row * 128 + c, j = (size_t)pr * 128 + c;
    float4 v = *reinterpret_cast<float4*>(p.act + i);
    uint2 y{};
    if (p.tr2 || p.attOut || !p.noRes || !p.out)
      y = load4h(p.tr2 ? att + sw<64>(r, c) : p.y + i);
    if (p.attOut) *reinterpret_cast<uint2*>(p.attOut + i) = y;
    // NO_RES normalizes the block input. For deferred NO_RES leave act
    // untouched, returning both terms for the next block or decoder.
    float4 input = v;
    if (!p.noRes || !p.out) v = addGate(v, floats(y), p.gate + j);
    if (!p.noRes) input = v;
    if (!p.out) *reinterpret_cast<float4*>(residual + sw<32>(r, c)) = v;
    else if (!p.noRes) *reinterpret_cast<float4*>(p.act + i) = v;
    tn = halves(affine(normalize(input, p.raw), p.scale + j, p.shift + j));
  }
  *reinterpret_cast<uint2*>(x + sw<64>(r, c)) = tn;
}

// Same sigmoid and multiplication order as sigmH and atomFfnK.
__device__ __forceinline__ float swiglu(float a, float b) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * a));
  return a * fmaf(0.5f, t, 0.5f) * b;
}
template<bool Up>
__device__ __forceinline__ void gatedTile(half* dst, uint32_t tm) {
#pragma unroll 1
  for (int k = 0; k < 32; k += 16) {
    float a[16], b[16], u[16];
    read16(stripe(tm) + k, a);
    read16(stripe(tm) + k + 128, b);
    if constexpr (Up) read16(stripe(tm) + k + 256, u);
    readWait();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      a[j] = swiglu(a[j], b[j]);
      if constexpr (Up) a[j] *= u[j];
    }
    store16(dst, k, a);
  }
}
__device__ __forceinline__ void outputTile(float* dst, uint32_t tm) {
#pragma unroll
  for (int k = 0; k < 32; k += 16) {
    float a[16];
    read16(stripe(tm) + k, a);
    readWait();
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
      int i = sw<32>(threadIdx.x & 127, (threadIdx.x >> 7) * 32 + k + j);
      *reinterpret_cast<float4*>(dst + i) = make_float4(a[j], a[j+1], a[j+2], a[j+3]);
    }
  }
}
__device__ __forceinline__ void ffnOutput(const FfnArgs& p, const float* result, const float* residual, int r, int c) {
  int row = blockIdx.x * 128 + r;
  if (row >= p.rows) return;
  const size_t i = (size_t)row * 128 + c;
  const int local = sw<32>(r, c);
  float4 y = *reinterpret_cast<const float4*>(result + local);
  if (p.out) {
    *reinterpret_cast<uint2*>(p.out + i) = halves(y);
    return;
  }
  const int pr = (unsigned)row % (unsigned)p.period;
  if (p.roundOut) y = floats(halves(y));  // fold exactly the value that would have been deferred
  float4 v = *reinterpret_cast<const float4*>(residual + local);
  v = maskRow(addGate(v, y, p.tg + (size_t)pr * 128 + c), p.mask, pr);
  *reinterpret_cast<float4*>(p.act + i) = v;
  if (p.act16Out) *reinterpret_cast<uint2*>(p.act16Out + i) = halves(v);
}
#endif

template<bool Up>
__global__ void __launch_bounds__(bound, 1)
atomFfn(const __grid_constant__ FfnArgs p, const __grid_constant__ CUtensorMap tr,
        const __grid_constant__ CUtensorMap wide, const __grid_constant__ CUtensorMap down) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) half s[];
  // Seven 32 KiB slots. The third weight slot alternates U and W2 for
  // Boltz-2. The final two slots hold the FP32 gated residual across W1/W2.
  half *x = s, *h = x + tile, *a = h + tile, *b = a + tile, *aux = b + tile;
  float* residual = reinterpret_cast<float*>(aux + tile);
  uint64_t* bar = reinterpret_cast<uint64_t*>(s + 7 * tile);
  uint64_t *trReady = bar, *aReady = bar + 1, *bReady = bar + 3, *uReady = bar + 5,
           *dReady = bar + 7, *done = bar + 9;
  const uint32_t tm = begin<14>(bar);
  const int t = threadIdx.x;
  if (t == 0) {
    if (p.tr2) loadWeight(h, &tr, 0, 0, trReady);
    loadWeight(a, &wide, 0, 0, aReady);
    loadWeight(b, &wide, 256, 0, bReady);
    if constexpr (Up) loadWeight(aux, &wide, 512, 0, uReady);
    else loadWeight(aux, &down, 0, 0, dReady);
  }
  if (p.tr2) {
#pragma unroll
    for (int j = t; j < tile / 8; j += threads) {
      int r = j / 16, c = (j & 15) * 8, row = blockIdx.x * 128 + r;
      uint4 z{};
      if (row < p.rows) z = *reinterpret_cast<const uint4*>(p.y + (size_t)row * 128 + c);
      *reinterpret_cast<uint4*>(x + sw<64>(r, c)) = z;
    }
    syncTile();
    if (t == 0) product(tm, x, h, trReady);
    complete(done);
    halfTile(h, tm);
    syncTile();
  }
#pragma unroll 2
  for (int r = t / 32; r < 128; r += threads / 32) ffnInput(p, x, h, residual, r, (t & 31) * 4);
  syncTile();

  // TMEM [a | b | u | sum]. Keep the down-projection accumulator live
  // across both 128-column chunks. Prefetch the next a,b during SwiGLU.
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (t == 0) {
      product(tm, x, a, aReady + j);
      product(tm + 128, x, b, bReady + j);
      if constexpr (Up) product(tm + 256, x, aux, uReady + j);
    }
    complete(done + 1 + 2 * j);
    if (t == 0) {
      if constexpr (Up) loadWeight(aux, &down, 0, j * 128, dReady + j);
      if (!j) {
        loadWeight(a, &wide, 128, 0, aReady + 1);
        loadWeight(b, &wide, 384, 0, bReady + 1);
      }
    }
    gatedTile<Up>(h, tm);
    syncTile();
    if (t == 0) product(tm + 384, h, aux, dReady + j, j != 0);
    complete(done + 2 + 2 * j);
    if (!j && t == 0) {
      if constexpr (Up) loadWeight(aux, &wide, 640, 0, uReady + 1);
      else loadWeight(aux, &down, 0, 128, dReady + 1);
    }
  }
  // x and h are free after the final down product.
  float* result = reinterpret_cast<float*>(x);
  outputTile(result, tm + 384);
  release(tm);
#pragma unroll 2
  for (int r = t / 32; r < 128; r += threads / 32) ffnOutput(p, result, residual, r, (t & 31) * 4);
#endif
}

template<class Kernel>
bool configure(Kernel k, Path path) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.binaryVersion != 100 || a.maxThreadsPerBlock != threads || a.numRegs <= 4) return false;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem(path)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}
}  // namespace

bool prepare(Path path) {
  if (path == Qkv) return configure(atomQkv, path);
  if (path == FfnUp) return configure(atomFfn<true>, path);
  return configure(atomFfn<false>, path);
}

void launchQkv(QkvArgs p, CUtensorMap q, CUtensorMap g, CUtensorMap k, CUtensorMap v, cudaStream_t stream) {
  atomQkv<<<(p.rows + 127) / 128, threads, smem(Qkv), stream>>>(p, q, g, k, v);
}
void launchFfn(FfnArgs p, CUtensorMap tr, CUtensorMap w1, CUtensorMap w2, bool up, cudaStream_t stream) {
  int blocks = (p.rows + 127) / 128;
  if (up) atomFfn<true><<<blocks, threads, smem(FfnUp), stream>>>(p, tr, w1, w2);
  else atomFfn<false><<<blocks, threads, smem(Ffn), stream>>>(p, tr, w1, w2);
}

}  // namespace tc5atom
#endif
