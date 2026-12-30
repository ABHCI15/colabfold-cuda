// C=128 BF16 pair, FP16 operands, FP32 sums. Only the two-CTA issuer
// (rank 0) does MMA. Both ranks allocate, drain their own 128 rows and free.
#include "tc5pair2cta.h"

#if LF_TC5_PAIR128_2CTA
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) && __CUDA_ARCH__ == 1000
#define LF_P2_NATIVE 1
#define LF_P2_BOUNDS(N) __launch_bounds__(N, 1) __cluster_dims__(2, 1, 1)
#else
#define LF_P2_NATIVE 0
#define LF_P2_BOUNDS(N)
#endif

namespace tc5pair2cta {
struct TransLayout {
  static constexpr int A = 0, W = 32768, STEP = 49152, H = W + 3*STEP, OUT = H + 16384,
                       LN = OUT + 32768, BAR = LN + 1024, BYTES = BAR + 256;
};
template<bool Tri> struct OutLayout {
  static constexpr int A = 0, PAIR = 32768, GATE = 65536, STEP = Tri ? 98304 : 65536,
                       W = 2*STEP, OB = W + 32768, LN = OB + 512,
                       BAR = LN + (Tri ? 1024 : 0), BYTES = BAR + 256;
};
static_assert(TransLayout::BYTES <= 232448 && OutLayout<true>::BYTES <= 232448 && OutLayout<false>::BYTES <= 232448);

#if LF_P2_NATIVE
constexpr int TM = 128, C = 128;
constexpr uint32_t SW128 = 2;

__device__ __forceinline__ uint32_t sa(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fffULL) |
         ((uint64_t)((lbo >> 4) & 0x3fffULL) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fffULL) << 32) |
         (1ULL << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ uint32_t swOff(int r, int c, int rows) {
  return (uint32_t)((c >> 3) * rows * 128 + r * 128 + (((c & 7) ^ (r & 7)) << 4));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArriveCta(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void barExpectCta(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWaitCluster(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void arriveEvenRelease(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(sa(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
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
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
#define LF_P2_R32(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : LF_P2_R32(r) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef LF_P2_R32

__device__ __forceinline__ float sigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
// Both ranks receive the same bytes and local completion at the same offsets.
__device__ __forceinline__ void tma3mc(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)), "h"((uint16_t)3) : "memory");
}

// A multicast lands at identical offsets in both CTAs. The B descriptor is
// also common, but B[0:64] must come from rank 0 and B[64:128] from rank 1.
// On rank 1 fold each atom's upper 8 KiB onto its lower half. A 64-row
// displacement preserves SW128. No second global fetch, no duplicated N.
template<int Atoms>
__device__ __forceinline__ void upperHalf(unsigned char* w, int tid) {
#pragma unroll
  for (int a = 0; a < Atoms; ++a) {
    uint4* v = reinterpret_cast<uint4*>(w + a*16384);
#pragma unroll
    for (int j = 0; j < 512; j += 128) v[j + tid] = v[512 + j + tid];
  }
}
__device__ __forceinline__ void alloc2(uint32_t* t) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(sa(t)) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void finish2(uint32_t tm, bool issuerWarp) {
  fenceBefore();
  __syncthreads();
  clusterSync();
  if (issuerWarp) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(tm) : "memory");
  }
}
template<int Steps>
__device__ __forceinline__ void product(uint32_t d, uint32_t a, uint32_t w, bool acc = false) {
#pragma unroll
  for (int s = 0; s < Steps; ++s) {
    const uint32_t off = (s >> 2)*16384 + (s & 3)*32;
    mma2F16(d, sdesc(a + off, 16, 1024, SW128), sdesc(w + off, 16, 1024, SW128),
            idesc(256, 128), acc || s > 0);
  }
}
__device__ __forceinline__ void storeTile(const CUtensorMap* map, const unsigned char* tile, int j, int i) {
  tmaStore3(map, tile, 0, j, i);
  tmaStore3(map, tile + 16384, 64, j, i);
  bulkCommit();
}
__device__ __forceinline__ void loadTile(unsigned char* tile, const CUtensorMap* map, int j, int i, uint64_t* bar) {
  tma3(tile, map, 0, j, i, bar);
  tma3(tile + 16384, map, 64, j, i, bar);
}
__device__ __forceinline__ int iterations(int tiles) {
  return ((tiles + 1)/2 - int(blockIdx.x/2) + int(gridDim.x/2) - 1) / int(gridDim.x/2);
}

#if LF_TC5_PAIR128_2CTA & 1
// Keep ptc::QuadLn's two independent sums, XOR order and rounding.
struct QuadLn {
  float sc[32], of[32];
  __device__ __forceinline__ void init(const float* lnS, int lane) {
    const int q = lane & 3;
#pragma unroll
    for (int i = 0; i < 32; ++i) { sc[i] = lnS[32 * q + i]; of[i] = lnS[C + 32 * q + i]; }
  }
  // rows warpIdx*8 + (lane>>2), stepping 8*nWarps, of the tile at R (128 rows)
  __device__ __forceinline__ void run(unsigned char* R, int warpIdx, int nWarps, int lane) const {
    const int q = lane & 3;
    for (int r = warpIdx * 8 + (lane >> 2); r < TM; r += 8 * nWarps) {
      float v[32];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 w = *reinterpret_cast<const uint4*>(R + swOff(r, 4 * q + j, TM));
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(&w.x)[e])); v[8 * j + 2 * e] = f.x; v[8 * j + 2 * e + 1] = f.y; }
      }
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) { s0 += v[i]; s1 += v[i + 1]; }
      float sum = s0 + s1;
      sum += __shfl_xor_sync(~0u, sum, 1); sum += __shfl_xor_sync(~0u, sum, 2);
      const float mean = sum / C;
      float q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) { const float d0 = v[i] - mean, d1 = v[i + 1] - mean; q0 += d0 * d0; q1 += d1 * d1; }
      float qd = q0 + q1;
      qd += __shfl_xor_sync(~0u, qd, 1); qd += __shfl_xor_sync(~0u, qd, 2);
      const float inv = rsqrtf(qd / C + 1e-5f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint4 w;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 8 * j + 2 * e;
          (&w.x)[e] = f16x2((v[i] - mean) * inv * sc[i] + of[i], (v[i + 1] - mean) * inv * sc[i + 1] + of[i + 1]);
        }
        *reinterpret_cast<uint4*>(R + swOff(r, 4 * q + j, TM)) = w;
      }
    }
  }
};
#endif
#endif  // LF_P2_NATIVE

#if LF_TC5_PAIR128_2CTA & 1
__global__ void LF_P2_BOUNDS(320)
transTc2Cta(const __grid_constant__ Maps m, const __nv_bfloat16* x, const float* scale, const float* offset, int rows) {
#if LF_P2_NATIVE
  using L = TransLayout;
  extern __shared__ __align__(1024) unsigned char sm[];
  auto* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *xFull = bar, *aFull = bar+1, *aFree = bar+2, *wFull = bar+3, *wReady = bar+6, *wFree = bar+9,
           *d1Full = bar+12, *d1Free = bar+13, *hFull = bar+14, *hFree = bar+15, *d2Full = bar+16, *d2Free = bar+17;
  auto* tmem = reinterpret_cast<uint32_t*>(bar+18);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x & 1;
  const int mine = iterations((rows+127)/128);
  auto row0 = [&](int k) { return (int)(blockIdx.x + k*gridDim.x)*128; };
  if (warp == 8) alloc2(tmem);
  if (!tid) {
    barInit(xFull, 1); barInit(aFull, 8); barInit(aFree, 1);
    for (int b = 0; b < 3; ++b) {
      barInit(wFull+b, 1); barInit(wReady+b, 4); barInit(wFree+b, 1);
    }
    barInit(d1Full, 1); barInit(d1Free, 8); barInit(hFull, 8); barInit(hFree, 1);
    barInit(d2Full, 1); barInit(d2Free, 8);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  if (tid < C) { lnS[tid] = scale[tid]; lnS[C+tid] = offset[tid]; }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  const uint32_t tm = *tmem, base = sa(sm);
  if (warp == 9) {
    if (!lane) {
      for (int k = 0; k < mine; ++k) {
        if (k) barWaitCluster(aFree, (k-1)&1);
        barExpectCta(xFull, 32768);
        loadTile(sm + L::A, &m.a, row0(k), 0, xFull);
#pragma unroll 1
        for (int p = 0; p < 8; ++p) {
          const int c = 8*k+p, b = c%3;
          if (c >= 3) barWaitCluster(wFree+b, (c/3-1)&1);
          barExpectCta(wFull+b, L::STEP);
          unsigned char* w = sm + L::W + b*L::STEP;
          if (!rank) {
            tma3mc(w, &m.w, 0, 0, p, wFull+b);
            tma3mc(w+16384, &m.w, 64, 0, p, wFull+b);
          } else {
            tma3mc(w+32768, &m.aux, 0, 0, p, wFull+b);
          }
        }
      }
    }
  } else if (warp < 4) {
    QuadLn ln;
    ln.init(lnS, lane);
    for (int k = 0; k < mine; ++k) {
      barWaitCluster(xFull, k&1);
      ln.run(sm + L::A, warp, 4, lane);
      fenceProxy(); __syncwarp();
      if (!lane) arriveEvenRelease(aFull);
      // Overlap the rank-1 B placement with earlier chunks' MMAs.
      if (rank) {
#pragma unroll 1
        for (int p = 0; p < 8; ++p) {
          const int c = 8*k+p, b = c%3;
          barWaitCluster(wFull+b, (c/3)&1);
          upperHalf<3>(sm + L::W + b*L::STEP, tid);
          fenceProxy(); __syncwarp();
          if (!lane) arriveEvenRelease(wReady+b);
        }
      }
    }
  } else if (warp == 8) {
    if (!rank && !lane) {
      auto gemm1 = [&](int c) {
        const int b = c%3;
        barWaitCluster(wFull+b, (c/3)&1);
        barWaitCluster(wReady+b, (c/3)&1);
        if (c) barWaitCluster(d1Free, (c-1)&1);
        fenceAfter();
        product<8>(tm, base+L::A, base+L::W+b*L::STEP);
        commit2(d1Full);
      };
      for (int k = 0; k < mine; ++k) {
        barWaitCluster(aFull, k&1);
        gemm1(8*k);
#pragma unroll 1
        for (int p = 0; p < 8; ++p) {
          // Issue the next projection under SwiGLU, in the same K order
          // as transTc<1>. The last GEMM1 releases A for the next tile.
          const int c = 8*k+p, b = c%3;
          if (p < 7) gemm1(c+1);
          if (p == 6 && k+1 < mine) commit2(aFree);
          barWaitCluster(hFull, c&1);
          if (!p && k) barWaitCluster(d2Free, (k-1)&1);
          fenceAfter();
          product<4>(tm+128, base+L::H, base+L::W+b*L::STEP+32768, p != 0);
          if (c+1 < 8*mine) commit2(hFree);
          if (c+3 < 8*mine) commit2(wFree+b);
        }
        commit2(d2Full);
      }
    }
  } else {
    const int r = tid-128;
    const uint32_t d = tm + ((uint32_t)(r & ~31) << 16);
    for (int k = 0; k < mine; ++k) {
#pragma unroll 1
      for (int p = 0; p < 8; ++p) {
        const int c = 8*k+p;
        barWaitCluster(d1Full, c&1);
        fenceAfter();
        uint32_t h[32];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t a[32], v[32];
          ld32(d + 32*u, a); ld32(d + 64 + 32*u, v);
          ldWait();
          if (u == 1) {
            fenceBefore(); __syncwarp();
            if (!lane && c+1 < 8*mine) arriveEvenRelease(d1Free);
          }
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float l = __uint_as_float(a[2*i]), hi = __uint_as_float(a[2*i+1]);
            h[16*u+i] = f16x2(l * sigmH(l) * __uint_as_float(v[2*i]), hi * sigmH(hi) * __uint_as_float(v[2*i+1]));
          }
        }
        if (c) barWaitCluster(hFree, (c-1)&1);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          *reinterpret_cast<uint4*>(sm + L::H + swOff(r, j, TM)) = make_uint4(h[4*j], h[4*j+1], h[4*j+2], h[4*j+3]);
        fenceProxy(); __syncwarp();
        if (!lane) arriveEvenRelease(hFull);
      }
      barWaitCluster(d2Full, k&1);
      fenceAfter();
      if (tid == 128 && k) bulkWaitRead<0>();
      epiSync();
      const size_t row = row0(k)+r;
#pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        uint32_t y[32];
        ld32(d + 128 + 32*u, y);
        ldWait();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint4 v = row < (size_t)rows ? *reinterpret_cast<const uint4*>(x + row*C + 32*u + 8*j) : make_uint4(0,0,0,0);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(&v.x)[e]));
            const int i = 8*j + 2*e;
            const auto o = __floats2bfloat162_rn(f.x + __uint_as_float(y[i]), f.y + __uint_as_float(y[i+1]));
            (&v.x)[e] = *reinterpret_cast<const uint32_t*>(&o);
          }
          *reinterpret_cast<uint4*>(sm + L::OUT + swOff(r, 4*u+j, TM)) = v;
        }
      }
      fenceBefore(); __syncwarp();
      if (!lane && k+1 < mine) arriveEvenRelease(d2Free);
      fenceProxy(); epiSync();
      if (tid == 128) storeTile(&m.a, sm + L::OUT, row0(k), 0);
    }
    if (tid == 128) bulkWait<0>();
  }
  finish2(tm, warp == 8);
#endif
}
#endif

#if LF_TC5_PAIR128_2CTA & 6
#if LF_P2_NATIVE
#if LF_TC5_PAIR128_2CTA & 2
// One thread per row, then an in-place transpose after all 128 columns
// have been read. Preserve the original centre norm's even/odd chains.
__device__ __forceinline__ void center(unsigned char* S, const float* lnS, int r) {
  uint32_t v[64];
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int c = 0; c < C; c += 2) {
    const unsigned short lo = *reinterpret_cast<const unsigned short*>(S + c * 256 + r * 2),
                         hi = *reinterpret_cast<const unsigned short*>(S + (c + 1) * 256 + r * 2);
    v[c >> 1] = lo | (uint32_t)hi << 16;
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[c >> 1]));
    s0 += f.x; s1 += f.y;
  }
  const float mean = (s0 + s1) / C;
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int c = 0; c < 64; ++c) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[c]));
    q0 += (f.x - mean) * (f.x - mean); q1 += (f.y - mean) * (f.y - mean);
  }
  const float inv = rsqrtf((q0 + q1) / C + 1e-5f);
  asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    uint4 w;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[4 * c + e]));
      const int ch = 8 * c + 2 * e;
      (&w.x)[e] = f16x2((f.x - mean) * inv * lnS[ch] + lnS[C + ch], (f.y - mean) * inv * lnS[ch + 1] + lnS[C + ch + 1]);
    }
    *reinterpret_cast<uint4*>(S + swOff(r, c, TM)) = w;
  }
}
#endif

// No norm for grid. Both local activation and residual loads can complete
// directly on rank 0's single, cluster-wide transaction barrier.
__device__ __forceinline__ void tma3_2cta(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  uint32_t b0;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(b0) : "r"(sa(m)));
  asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(b0) : "memory");
}

// gridOutTc adds bias last for whole rows. A partial range normally goes
// through gridOutK, which adds any bias to the projection before the pair.
__device__ __forceinline__ float gridResidual(float x, float a, float bias, bool partial, bool biased) {
  if (partial) return x + (biased ? __fadd_rn(a, bias) : a);
  return __fadd_rn(x, a) + bias;
}

template<bool Tri>
__device__ __forceinline__ void output(unsigned char* sm, const Maps& m, const float* scale, const float* offset,
                                       const float* ob, int n, int first, int head, int count, bool partial = false) {
  using L = OutLayout<Tri>;
  auto* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *wFull = bar, *ldFull = bar+1, *aFull = bar+3, *bufFree = bar+5, *dFull = bar+7, *dFree = bar+9;
  auto* tmem = reinterpret_cast<uint32_t*>(bar+11);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x & 1;
  const int nb = (n+127)/128, mine = iterations(count*nb);
  if (warp == 1) alloc2(tmem);
  if (!tid) {
    barInit(wFull, 1);
    for (int b = 0; b < 2; ++b) {
      barInit(ldFull+b, 1); barInit(aFull+b, Tri ? 8 : 1);
      barInit(bufFree+b, 1); barInit(dFull+b, 1); barInit(dFree+b, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float* obS = reinterpret_cast<float*>(sm + L::OB);
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  if (tid < C) {
    obS[tid] = ob ? ob[tid] : 0.f;
    if constexpr (Tri) { lnS[tid] = scale[tid]; lnS[C+tid] = offset[tid]; }
  }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  // Once per persistent cluster. Each rank supplies one K atom to both.
  if (!tid) {
    barExpectCta(wFull, 32768);
    tma3mc(sm + L::W + rank*16384, &m.w, 64*rank, 0, 0, wFull);
  }
  barWaitCluster(wFull, 0);
  if (rank && tid < 128) upperHalf<2>(sm + L::W, tid);
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  const uint32_t tm = *tmem, base = sa(sm);
  // The odd partner walks every phase. i=n is outside the logical TMA
  // extents even when the physical product and gate have padded strides.
  auto locate = [&](int k, int& i, int& j) {
    const int tile = blockIdx.x + k*gridDim.x;
    const int a = tile/nb;
    i = a < count ? first+a : n;
    j = (tile%nb)*128 + (a == 0 ? head : 0);
  };
  auto pairMap = [&](int i) { return !Tri && i == first+count-1 ? &m.last : &m.pair; };
  if (warp == 0) {
    if (!lane) {
      for (int k = 0; k < mine; ++k) {
        int i, j;
        locate(k, i, j);
        const int b = k&1;
        if (k >= 2) barWaitCluster(bufFree+b, ((k-2)/2)&1);
        unsigned char* s = sm + b*L::STEP;
        if constexpr (Tri) {
          barExpectCta(ldFull+b, L::STEP);
          tma3(s + L::A, &m.a, j, i, 0, ldFull+b);
          loadTile(s + L::GATE, &m.aux, j, i, ldFull+b);
          loadTile(s + L::PAIR, &m.pair, j, i, ldFull+b);
        } else {
          if (!rank) barExpectCta(aFull+b, 2*L::STEP);
          const int q = i < n ? (i-first)*n + j-head : 0;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            tma3_2cta(s + L::A + u*16384, &m.a, 64*u, q, i == n, aFull+b);
            tma3_2cta(s + L::PAIR + u*16384, pairMap(i), 64*u, j, i, aFull+b);
          }
        }
      }
    }
  } else if (warp == 1) {
    if (!rank && !lane) {
      for (int k = 0; k < mine; ++k) {
        const int b = k&1;
        barWaitCluster(aFull+b, (k/2)&1);
        if (k >= 2) barWaitCluster(dFree+b, ((k-2)/2)&1);
        fenceAfter();
        product<8>(tm+128*b, base+b*L::STEP, base+L::W);
        commit2(dFull+b);
      }
    }
  } else if (Tri && warp < 6) {
#if LF_TC5_PAIR128_2CTA & 2
    for (int k = 0; k < mine; ++k) {
      const int b = k&1;
      barWaitCluster(ldFull+b, (k/2)&1);
      center(sm + b*L::STEP, lnS, tid-64);
      fenceProxy(); __syncwarp();
      if (!lane) arriveEvenRelease(aFull+b);
    }
#endif
  } else {
    const int r = (warp&3)*32+lane;
    const uint32_t d = tm + ((uint32_t)(r & ~31) << 16);
    const bool writer = tid == (Tri ? 192 : 64);
    for (int k = 0; k < mine; ++k) {
      const int b = k&1;
      barWaitCluster(dFull+b, (k/2)&1);
      fenceAfter();
      unsigned char* s = sm + b*L::STEP;
#pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        uint32_t y[32];
        ld32(d+128*b+32*u, y);
        ldWait();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const unsigned off = swOff(r, 4*u+j, TM);
          auto* pp = reinterpret_cast<uint4*>(s + L::PAIR + off);
          uint4 v = *pp;
          uint4 g;
          if constexpr (Tri) g = *reinterpret_cast<const uint4*>(s + L::GATE + off);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int l = 8*j + 2*e, ch = 32*u+l;
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(&v.x)[e]));
            const float a = __uint_as_float(y[l]), z = __uint_as_float(y[l+1]);
            __nv_bfloat162 o;
            if constexpr (Tri) {
              const float2 gate = __half22float2(*reinterpret_cast<const half2*>(&(&g.x)[e]));
              o = __floats2bfloat162_rn(f.x + (a + obS[ch]) * sigmH(gate.x),
                                        f.y + (z + obS[ch+1]) * sigmH(gate.y));
            } else {
              o = __floats2bfloat162_rn(gridResidual(f.x, a, obS[ch], partial, ob != nullptr),
                                        gridResidual(f.y, z, obS[ch+1], partial, ob != nullptr));
            }
            (&v.x)[e] = *reinterpret_cast<const uint32_t*>(&o);
          }
          *pp = v;
        }
      }
      fenceBefore(); __syncwarp();
      if (!lane && k+2 < mine) arriveEvenRelease(dFree+b);
      fenceProxy(); epiSync();
      if (writer) {
        int i, j;
        locate(k, i, j);
        storeTile(pairMap(i), s + L::PAIR, j, i);
        bulkWaitRead<0>();
        if (k+2 < mine) barArriveCta(bufFree+b);
      }
    }
    if (writer) bulkWait<0>();
  }
  finish2(tm, warp == 1);
}
#endif
#endif

#if LF_TC5_PAIR128_2CTA & 2
__global__ void LF_P2_BOUNDS(320)
triOutTc2Cta(const __grid_constant__ Maps m, const float* scale, const float* offset, const float* ob, int n) {
#if LF_P2_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  output<true>(sm, m, scale, offset, ob, n, 0, 0, n);
#endif
}
#endif
#if LF_TC5_PAIR128_2CTA & 4
__global__ void LF_P2_BOUNDS(192)
gridOutTc2Cta(const __grid_constant__ Maps m, const float* ob, int n, int first, int head, int count, bool partial) {
#if LF_P2_NATIVE
  extern __shared__ __align__(1024) unsigned char sm[];
  output<false>(sm, m, nullptr, nullptr, ob, n, first, head, count, partial);
#endif
}
#endif

// Only the real kernel has both the static cluster and the launch bound.
// A generic compute_100 ret stub can also report binaryVersion == 100.
template<class K>
static bool native(K kernel, int threads, int bytes) {
  cudaFuncAttributes a{};
  return cudaFuncGetAttributes(&a, kernel) == cudaSuccess && a.binaryVersion == 100 &&
         a.numRegs > 4 && a.maxThreadsPerBlock == threads && a.requiredClusterWidth == 2 &&
         a.requiredClusterHeight == 1 && a.requiredClusterDepth == 1 &&
         cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
}
int configure(Op op, int device) {
  int major = 0, minor = 0, sms = 0, clusters = 0;
  bool ok = false;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major == 10 &&
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess && minor == 0 &&
      cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, device) == cudaSuccess && clusters &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sms >= 2) {
#if LF_TC5_PAIR128_2CTA & 1
    if (op == Transition) ok = native(transTc2Cta, 320, TransLayout::BYTES);
#endif
#if LF_TC5_PAIR128_2CTA & 2
    if (op == Triangle) ok = native(triOutTc2Cta, 320, OutLayout<true>::BYTES);
#endif
#if LF_TC5_PAIR128_2CTA & 4
    if (op == Grid) ok = native(gridOutTc2Cta, 192, OutLayout<false>::BYTES);
#endif
  }
  if (!ok) (void)cudaGetLastError();
  return ok ? sms : 0;
}
cudaError_t launch(Op op, const Plan& plan, const void* x, const float* scale, const float* offset,
                   const float* bias, int n, int first, int head, int count, cudaStream_t stream, bool partial) {
  // Never fall through to a second residual update after submitting work.
  switch (op) {
#if LF_TC5_PAIR128_2CTA & 1
    case Transition:
      transTc2Cta<<<plan.blocks, 320, TransLayout::BYTES, stream>>>(plan.maps, static_cast<const __nv_bfloat16*>(x), scale, offset, count);
      break;
#endif
#if LF_TC5_PAIR128_2CTA & 2
    case Triangle:
      triOutTc2Cta<<<plan.blocks, 320, OutLayout<true>::BYTES, stream>>>(plan.maps, scale, offset, bias, n);
      break;
#endif
#if LF_TC5_PAIR128_2CTA & 4
    case Grid:
      gridOutTc2Cta<<<plan.blocks, 192, OutLayout<false>::BYTES, stream>>>(plan.maps, bias, n, first, head, count, partial);
      break;
#endif
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
}  // namespace tc5pair2cta
#endif
