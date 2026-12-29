// AF3 MSA projections. No device code when disabled. A plain compute_100
// image contains only stubs, distinguished by the native launch bound.
#include "tc5msa.h"
#if LF_TC5_MSA & 3
#include <set>
#include "pair16.h"

namespace tc5msa {
namespace {
constexpr int Tile = 128 * 64 * 2;      // one K64 atom in bytes
constexpr int Control = 64;
#if LF_TC5_MSA & 1
constexpr int OpmBytes = 4 * Tile + Control;
#endif
#if LF_TC5_MSA & 2
constexpr int VgBytes = 10 * Tile + Control, OutBytes = 12 * Tile + Control;
#endif

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define MSA_NATIVE __launch_bounds__(256)
#define MSA_DEV __device__ __forceinline__
MSA_DEV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MSA_DEV void before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
MSA_DEV void after()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
MSA_DEV void proxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

struct Sync {
  uint64_t full[2], done[2];
  uint32_t tm;
};
static_assert(sizeof(Sync) <= Control);

template<int Cols> MSA_DEV uint32_t init(Sync* s) {
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(sa(&s->tm)), "n"(Cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (!threadIdx.x) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(s->full + i)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(s->done + i)) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  proxy(); before(); __syncthreads(); after();
  return s->tm;
}

template<int Cols> MSA_DEV void release(uint32_t tm) {
  before(); __syncthreads(); after();
  if (threadIdx.x < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tm), "n"(Cols) : "memory");
}

MSA_DEV void expectBytes(uint64_t* m, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
}
MSA_DEV void waitFor(uint64_t* m, unsigned phase = 0) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2; @!p bra W; }"
               :: "r"(sa(m)), "r"(phase), "r"(0x989680u) : "memory");
}
MSA_DEV void commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory");
}
MSA_DEV void loadW(void* dst, const CUtensorMap* w, int k, int col, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(sa(dst)), "l"((uint64_t)w), "r"(k), "r"(col), "r"(sa(m)) : "memory");
}

// Both operands K-major, SW128B, eight rows per 1024-byte stride.
// Offsets within a K64 atom advance 32 bytes per K16 instruction.
MSA_DEV uint64_t desc(const void* p) {
  return (sa(p) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
template<int N> MSA_DEV void mma64(uint32_t tm, const void* a, const void* b, bool accumulate) {
  constexpr unsigned id = (1u << 4) | ((N / 8u) << 17) | (8u << 24);
  const uint64_t da = desc(a), db = desc(b);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
                 :: "r"(tm), "l"(da + i * 2), "l"(db + i * 2), "r"(id), "r"((unsigned)(accumulate || i)) : "memory");
}

// Each group of four warps reads all 128 lanes, at disjoint column offsets.
MSA_DEV void read32(uint32_t tm, float* x) {
  const uint32_t addr = tm + ((threadIdx.x & 96u) << 16);
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7]),
                 "=f"(x[8]), "=f"(x[9]), "=f"(x[10]), "=f"(x[11]), "=f"(x[12]), "=f"(x[13]), "=f"(x[14]), "=f"(x[15]),
                 "=f"(x[16]), "=f"(x[17]), "=f"(x[18]), "=f"(x[19]), "=f"(x[20]), "=f"(x[21]), "=f"(x[22]), "=f"(x[23]),
                 "=f"(x[24]), "=f"(x[25]), "=f"(x[26]), "=f"(x[27]), "=f"(x[28]), "=f"(x[29]), "=f"(x[30]), "=f"(x[31])
               : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Reuse dead input storage for a warp-private, swizzled 32x32 transpose.
// Eight lanes now touch adjacent float4s of one row.
template<class Store> MSA_DEV void scatter(uint32_t tm, unsigned char* sm, Store store) {
  const int tid = threadIdx.x, lane = tid & 31, col = (tid >> 7) * 64;
  float4* tile = reinterpret_cast<float4*>(sm) + (tid >> 5) * 256;
#pragma unroll 1
  for (int chunk = 0; chunk < 64; chunk += 32) {
    float x[32];
    read32(tm + col + chunk, x);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      tile[lane * 8 + (j ^ (lane & 7))] = make_float4(x[4*j], x[4*j+1], x[4*j+2], x[4*j+3]);
    __syncwarp();
#pragma unroll 4
    for (int i = 0; i < 8; ++i) {
      const int r = i * 4 + (lane >> 3), q = lane & 7;
      store((tid & 96) + r, col + chunk + q * 4, tile[r * 8 + (q ^ (r & 7))]);
    }
    __syncwarp();
  }
}

MSA_DEV void add4(float4* p, float4 v) {
  const float4 a = *p;
  *p = make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
}
#else
#define MSA_NATIVE
#endif

// Lossless [K,N] -> [N,K]. All admitted dimensions are multiples of 32.
__global__ void MSA_NATIVE packK(const half* w, half* t, int K, int N) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ unsigned short a[32][33];
  const int u = threadIdx.x & 31, v = threadIdx.x >> 5;
  const int k = blockIdx.y * 32, n = blockIdx.x * 32;
#pragma unroll
  for (int i = 0; i < 32; i += 8)
    a[v+i][u] = reinterpret_cast<const unsigned short*>(w)[(k+v+i)*N + n+u];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8)
    reinterpret_cast<unsigned short*>(t)[(n+v+i)*K + k+u] = a[u][v+i];
#endif
}

#if LF_TC5_MSA & 1
__global__ void MSA_NATIVE opmK(bool p16, int C, const half* __restrict__ P, const __grid_constant__ CUtensorMap w,
                                const float* __restrict__ bias, const float* __restrict__ norm,
                                float* __restrict__ pair, float* __restrict__ keep, int i0,
                                unsigned rows, int n, float up, bool biasAfter) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  Sync* s = reinterpret_cast<Sync*>(sm + 4 * Tile);
  const int tid = threadIdx.x, r = tid >> 2, e = (tid & 3) * 8;
  const int groups = (C + 127) >> 7, col = (blockIdx.x % groups) * 128;
  const unsigned row = (blockIdx.x / groups) * 128;
  const uint32_t tm = init<128>(s);
  size_t src[2];
#pragma unroll
  for (int a = 0; a < 2; ++a) {
    const unsigned q = row + r + a * 64;
    const unsigned i = q / (unsigned)n, j = q - i * n;
    src[a] = q < rows ? ((size_t)i * 32 * n + j) * 32 + e : 0;
  }
  auto issue = [&](int k) {
    const int b = k & 1;
    unsigned char* base = sm + b * 2 * Tile;
    if (!tid) {
      expectBytes(s->full + b, Tile);
      loadW(base + Tile, &w, k * 64, col, s->full + b);
    }
    // Two discontiguous 32-channel rows make one K64 atom.
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int off = (r + 64 * a) * 64 + ((e + h * 32) ^ ((r & 7) * 8));
        const half* p = P + src[a] + (size_t)(2 * k + h) * n * 32;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sa(base + 2 * off)), "l"(p), "r"(row + r + 64 * a < rows ? 16 : 0) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  issue(0);
#pragma unroll 1
  for (int k = 0; k < 16; ++k) {
    const int b = k & 1;
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    proxy(); __syncthreads();
    if (!tid) {
      waitFor(s->full + b, (k >> 1) & 1);
      after();
      const unsigned char* a = sm + b * 2 * Tile;
      mma64<128>(tm, a, a + Tile, k != 0);
      commit(s->done + b);
    }
    // Only the preceding tile has to drain. Fill its slot alongside this MMA.
    if (k) waitFor(s->done + (b ^ 1), ((k - 1) >> 1) & 1);
    if (k != 15) issue(k + 1);
  }
  waitFor(s->done + 1, 1);
  after();
  scatter(tm, sm, [&](int r0, int c, float4 x) {
    const int f = col + c;
    if (row + r0 >= rows || f >= C) return;
    const size_t ij = (size_t)i0 * n + row + r0, at = ij * C + f;
    const float nv = norm[ij];
    const float4 b = *reinterpret_cast<const float4*>(bias + f);
    auto project = [&](float y, float z) {
      return biasAfter ? up * y / fmaxf(nv, 1.f) + z : (z + up * y) / (1.e-3f + nv);
    };
    const float4 v = make_float4(project(x.x,b.x), project(x.y,b.y), project(x.z,b.z), project(x.w,b.w));
    if (keep) *reinterpret_cast<float4*>(keep + at) = v;
    if (p16) {
      P162* p = reinterpret_cast<P162*>(pair) + at / 2;
      const float2 lo = p2f(p[0]), hi = p2f(p[1]);
      p[0] = f2p(lo.x + v.x, lo.y + v.y);
      p[1] = f2p(hi.x + v.z, hi.y + v.w);
    } else add4(reinterpret_cast<float4*>(pair + at), v);
  });
  release<128>(tm);
#endif
}
#endif

#if LF_TC5_MSA & 2
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
MSA_DEV void loadAct(void* dst, const CUtensorMap* map, int x, int y, int z, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(x), "r"(y), "r"(z), "r"(sa(m)) : "memory");
}
MSA_DEV float sigmoid(float x) {  // common.cuh sigmH
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
#endif

// One position, 128 sequences. Keep ln and both complete [256,128]
// transposes resident. TMEM columns 0..255 hold V, 256..511 hold gate.
__global__ void MSA_NATIVE vgK(const __grid_constant__ CUtensorMap ln, const __grid_constant__ CUtensorMap v,
                               const __grid_constant__ CUtensorMap g, half* __restrict__ vh, half* __restrict__ gate,
                               int sc, int n, int ldw) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const int tid = threadIdx.x, j = blockIdx.x, s0 = blockIdx.y * 128;
  if (j >= n) {
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        const int seq = s0 + (tid >> 2) + 64 * a;
        if (seq < sc)
          reinterpret_cast<uint4*>(vh)[(((size_t)h * ldw + j) * sc + seq) * 4 + (tid & 3)] = make_uint4(0,0,0,0);
      }
    }
    return;
  }
  extern __shared__ __align__(1024) unsigned char sm[];
  Sync* s = reinterpret_cast<Sync*>(sm + 10 * Tile);
  const uint32_t tm = init<512>(s);
  if (!tid) {
    expectBytes(s->full, 10 * Tile);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      loadAct(sm + k * Tile, &ln, k * 64, j, s0, s->full);
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        loadW(sm + (2 + k * 2 + b) * Tile, &v, k * 64, b * 128, s->full);
        loadW(sm + (6 + k * 2 + b) * Tile, &g, k * 64, b * 128, s->full);
      }
    }
    waitFor(s->full);
    after();
#pragma unroll
    for (int b = 0; b < 2; ++b) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
        mma64<256>(tm + b * 256, sm + k * Tile, sm + (2 + b * 4 + k * 2) * Tile, k != 0);
    }
    commit(s->done);
  }
  waitFor(s->done);
  after();
  const int lane = tid & 31, which = tid >> 7;
  uint4* tile = reinterpret_cast<uint4*>(sm) + (tid >> 5) * 128;
#pragma unroll 1
  for (int h = 0; h < 8; ++h) {
    float x[32];
    read32(tm + which * 256 + h * 32, x);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint4 y;
      half2* p = reinterpret_cast<half2*>(&y);
#pragma unroll
      for (int i = 0; i < 4; ++i) p[i] = __floats2half2_rn(x[q * 8 + i * 2], x[q * 8 + i * 2 + 1]);
      tile[lane * 4 + (q ^ ((lane >> 1) & 3))] = y;
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = i * 8 + (lane >> 2), seq = s0 + (tid & 96) + r, q = lane & 3;
      if (seq < sc) {
        half* dst = which ? gate + ((size_t)seq * n + j) * 256 + h * 32
                          : vh + (((size_t)h * ldw + j) * sc + seq) * 32;
        reinterpret_cast<uint4*>(dst)[q] = tile[r * 4 + (q ^ ((r >> 1) & 3))];
      }
    }
    __syncwarp();
  }
  release<512>(tm);
#endif
}

// oh is [8,n,sc,32] (unpadded n). Convert its SW64 atoms to the
// SW128 K64 layout in the gate buffer, rounding once before the MMA.
__global__ void MSA_NATIVE outK(const __grid_constant__ CUtensorMap oh, const __grid_constant__ CUtensorMap gate,
                                const __grid_constant__ CUtensorMap w, float* __restrict__ msa, int sc, int n) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  Sync* s = reinterpret_cast<Sync*>(sm + 12 * Tile);
  const int tid = threadIdx.x, j = blockIdx.x, s0 = blockIdx.y * 128;
  const uint32_t tm = init<128>(s);
  if (!tid) {
    expectBytes(s->full, 12 * Tile);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      loadAct(sm + k * Tile, &gate, k * 64, j, s0, s->full);
      loadW(sm + (4 + k) * Tile, &w, k * 64, 0, s->full);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        loadAct(sm + (8 + k) * Tile + i * (Tile / 2), &oh, 0, s0, (k * 2 + i) * n + j, s->full);
    }
  }
  waitFor(s->full);
  uint4* g = reinterpret_cast<uint4*>(sm);
  const uint4* o = reinterpret_cast<const uint4*>(sm + 8 * Tile);
#pragma unroll 2
  for (int p = 0; p < 16; ++p) {
    const int r = (tid >> 3) + (p & 3) * 32, q = tid & 7, k = p >> 2;
    const int ga = k * 1024 + r * 8 + (q ^ (r & 7));
    const int oa = (k * 2 + (q >> 2)) * 512 + r * 4 + ((q & 3) ^ ((r >> 1) & 3));
    const uint4 gv = g[ga], ov = o[oa];
    uint4 y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 a = __half22float2(reinterpret_cast<const half2*>(&ov)[i]);
      const float2 b = __half22float2(reinterpret_cast<const half2*>(&gv)[i]);
      reinterpret_cast<half2*>(&y)[i] = __floats2half2_rn(a.x * sigmoid(b.x), a.y * sigmoid(b.y));
    }
    g[ga] = y;
  }
  proxy(); __syncthreads();
  if (!tid) {
    after();
#pragma unroll
    for (int k = 0; k < 4; ++k) mma64<128>(tm, sm + k * Tile, sm + (4 + k) * Tile, k != 0);
    commit(s->done);
  }
  waitFor(s->done);
  after();
  scatter(tm, sm, [&](int r, int c, float4 x) {
    if (s0 + r < sc) add4(reinterpret_cast<float4*>(msa + ((size_t)(s0 + r) * n + j) * 128 + c), x);
  });
  release<128>(tm);
#endif
}
#endif
#undef MSA_NATIVE
#undef MSA_DEV

template<class Kernel>
bool native(Kernel f, int bytes, size_t limit) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, f) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  // A driver JIT of the generic PTX can report binaryVersion 100 too.
  if (a.binaryVersion != 100 || a.ptxVersion != 100 || a.maxThreadsPerBlock != 256 ||
      a.numRegs <= 4 || bytes + a.sharedSizeBytes > limit) return false;
  if (bytes > a.maxDynamicSharedSizeBytes &&
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}
}  // namespace

bool configure(int device, bool capture) {
  static thread_local std::set<int> configured;
  if (configured.count(device)) return true;
  if (capture) return false;
  int major = 0, minor = 0, optin = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const size_t limit = optin > 0 ? (size_t)optin : 0;
  if (major != 10 || minor != 0 || !native(packK, 0, limit)) return false;
#if LF_TC5_MSA & 1
  if (!native(opmK, OpmBytes, limit)) return false;
#endif
#if LF_TC5_MSA & 2
  if (!native(vgK, VgBytes, limit) || !native(outK, OutBytes, limit)) return false;
#endif
  configured.insert(device);
  return true;
}

void pack(const half* w, half* t, int K, int N, cudaStream_t stream) {
  packK<<<dim3(N / 32, K / 32), 256, 0, stream>>>(w, t, K, N);
}

#if LF_TC5_MSA & 1
void opm(bool p16, int C, const half* P, const CUtensorMap& w, const float* bias, const float* norm,
         float* pair, float* keep, int i0, int bi, int n, float up, bool biasAfter, cudaStream_t stream) {
  const size_t rows = (size_t)bi * n;
  const unsigned blocks = (unsigned)(((rows + 127) / 128) * ((C + 127) / 128));
  opmK<<<blocks, 256, OpmBytes, stream>>>(p16, C, P, w, bias, norm, pair, keep, i0, (unsigned)rows, n, up, biasAfter);
}
#endif
#if LF_TC5_MSA & 2
void vg(const CUtensorMap& ln, const CUtensorMap& v, const CUtensorMap& g, half* vh, half* gate,
        int sc, int n, int ldw, cudaStream_t stream) {
  vgK<<<dim3(ldw, (sc + 127) / 128), 256, VgBytes, stream>>>(ln, v, g, vh, gate, sc, n, ldw);
}
void out(const CUtensorMap& oh, const CUtensorMap& gate, const CUtensorMap& w, float* msa,
         int sc, int n, cudaStream_t stream) {
  outK<<<dim3(n, (sc + 127) / 128), 256, OutBytes, stream>>>(oh, gate, w, msa, sc, n);
}
#endif
}  // namespace tc5msa
#endif  // LF_TC5_MSA & 3
