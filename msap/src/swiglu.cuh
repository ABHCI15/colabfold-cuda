// gated = SwiGLU(xn W1) in one kernel: a GEMM whose tile holds a block of the gate's columns and the same block of the
// value's, the gate applied in registers and only the gated f16 rows stored - the [rows][2I] widening never reaches
// memory. Shaped as cuBLAS's own kernel for this GEMM (Nsight Compute: 128 x 128 x 32, 4 warps of 64 x 64, 5 stages,
// 2 blocks an SM, the tensor pipe 72% busy): 4 warps of 64 rows x (32 gate + 32 value) columns, K in steps of 32 through
// a 5-stage cp.async pipeline, the stages XOR-swizzled rather than padded (80 KB a block), the next k step's fragments
// loaded while this one's MMAs issue.
// xn [rows][C] f16 (C a multiple of 8; the K tail zero-filled), W1i: W1 [C][2I] re-laid by swigluInterleave - each
// 64-column block of the gate followed by the same block of the value - and gated [rows][I] f16 (I a multiple of 64)
#pragma once
#include "../../af3/src/kshard.h"
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#ifndef LF_MSAP_SG464
#define LF_MSAP_SG464 1
#endif
#ifndef LF_MSAP_SWIGLU_OPT
#define LF_MSAP_SWIGLU_OPT 1
#endif
#if LF_MSAP_SWIGLU_OPT
#include <cuda.h>
#endif

constexpr int SG_BM = 128, SG_BN = 64, SG_KT = 32, SG_NTH = 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int SG_STAGES = 4;      // (a T4 allows a block only 64 KB)
#else
constexpr int SG_STAGES = 5;
#endif
constexpr int SG_ACH = SG_KT / 8, SG_BCH = 2 * SG_BN / 8;          // 16-byte chunks a row: A 4, B 16
constexpr size_t SG_STAGE = (size_t)(SG_BM * SG_KT + SG_KT * 2 * SG_BN) * 2;
inline size_t sgSmem() { return (ccOf() < 80 ? 4 : 5) * SG_STAGE; }
// A tile [128][32]: 4 chunks a row, chunk ^ ((row >> 1) & 3) - eight ldmatrix rows at one chunk land in 8 banks groups
__device__ __forceinline__ int sgA(int r, int c) { return r * SG_KT + ((((c >> 3) ^ (r >> 1)) & 3) << 3) + (c & 7); }
// B tile [32][128]: 16 chunks a row, chunk ^ (row & 7)
__device__ __forceinline__ int sgB(int r, int c) { return r * 2 * SG_BN + ((((c >> 3) ^ r) & 7) | ((c >> 3) & 8)) * 8 + (c & 7); }

// Full row tiles in the 464 -> 2 x 1856 transition have a fixed copy schedule,
// fourteen whole K tiles and one half tile. Keep the last zero MMA and the gate as is.
constexpr int SG_C = 464, SG_I = 1856;
template <bool Full, int STAGES = 0>
__global__ void __launch_bounds__(SG_NTH, 2) swigluUpK(const half* __restrict__ xn, const half* __restrict__ W1i,
                                                        half* __restrict__ gated, int rows, int width, int inner)
#if LF_OWN(4)
{
  constexpr int S = STAGES > 0 ? STAGES : SG_STAGES;
  static_assert(S >= 2, "STAGES must be >= 2");
  const int C = Full ? SG_C : width, I = Full ? SG_I : inner;
  extern __shared__ __align__(16) unsigned char smem[];
  auto As = [&](int s) { return (half*)(smem + s * SG_STAGE); };
  auto Bs = [&](int s) { return As(s) + SG_BM * SG_KT; };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp & 1, wn = warp >> 1;
  const int row0 = blockIdx.y * SG_BM, n0 = blockIdx.x * SG_BN;        // n0: the gate's column (W1i's block 2 n0)
  const int tiles = (C + SG_KT - 1) / SG_KT;
  // every per-thread offset once: the copies' sources and swizzled destinations, the fragments' swizzled addresses -
  // recomputed inside the loop they were most of the kernel's instructions (5.5 a tensor-core one)
  const int AIT = SG_BM * SG_ACH / SG_NTH, BIT = SG_KT * SG_BCH / SG_NTH;
  int aDst[AIT], bDst[BIT], aCol[AIT], bRow[BIT]; const half* aSrc[AIT]; bool aRow[AIT];
#pragma unroll
  for (int it = 0; it < AIT; ++it) {
    const int q = it * SG_NTH + threadIdx.x, r = q / SG_ACH, c = (q % SG_ACH) * 8;
    aDst[it] = sgA(r, c); aCol[it] = c; aRow[it] = Full || row0 + r < rows;
    aSrc[it] = xn + (size_t)(aRow[it] ? row0 + r : 0) * C + c;
  }
  const half* bSrc0 = W1i + (size_t)2 * n0;
  int bOffs[BIT];
#pragma unroll
  for (int it = 0; it < BIT; ++it) {
    const int q = it * SG_NTH + threadIdx.x, r = q / SG_BCH, c = (q % SG_BCH) * 8;
    bDst[it] = sgB(r, c); bRow[it] = r; bOffs[it] = r * 2 * I + c;
  }
  auto issue = [&](int t, int st) {
    const int k0 = t * SG_KT;
    half *a = As(st), *b = Bs(st);
    const bool tail = k0 + SG_KT > C;
    if constexpr (Full) {
      // Each copy advances by 32 A rows or 8 B rows. Neither changes the XOR swizzle.
      // All four A copies share a column. Only the first two B copies survive the
      // half tile. Redirect zero-fill sources to live chunks before forming pointers.
      constexpr int DA = SG_NTH / SG_ACH, DB = SG_NTH / SG_BCH;
      static_assert(SG_C % SG_KT == SG_KT / 2 && DA % 8 == 0 && DB % 8 == 0 && BIT == 4);
      const bool liveA = !tail || aCol[0] < SG_KT / 2;
      const half* ax = aSrc[0] + (liveA ? k0 : 0);
      const half* bx = bSrc0 + bOffs[0] + k0 * (2 * SG_I);
#pragma unroll
      for (int it = 0; it < AIT; ++it)
        cpAsync16(a + aDst[0] + it * DA * SG_KT, ax + it * DA * SG_C, liveA);
#pragma unroll
      for (int it = 0; it < BIT; ++it) {
        const bool liveB = !tail || it < BIT / 2;
        const int src = (liveB ? it : it - BIT / 2) * DB * (2 * SG_I);
        cpAsync16(b + bDst[0] + it * DB * (2 * SG_BN), bx + src, liveB);
      }
    } else {
#pragma unroll
      for (int it = 0; it < AIT; ++it) {
        const bool ok = aRow[it] && (!tail || k0 + aCol[it] < C);
        cpAsync16(a + aDst[it], ok ? aSrc[it] + k0 : xn, ok);
      }
      const half* bk = bSrc0 + (size_t)k0 * 2 * I;
#pragma unroll
      for (int it = 0; it < BIT; ++it) {
        const bool ok = !tail || k0 + bRow[it] < C;
        cpAsync16(b + bDst[it], ok ? bk + bOffs[it] : W1i, ok);
      }
    }
    cpCommit();
  };
  // a warp: rows wm 64 .. +64 (4 m16 tiles), the gate's columns wn 32 .. +32 (4 n8 tiles) and the value's the same
  float acc[4][4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 2; ++v)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][v][e] = 0.f;
#pragma unroll
  for (int t = 0; t < S - 1; ++t) { if (t < tiles) issue(t, t); else cpCommit(); }
  int aFr[2][4], bFr[2][2][2];                                           // [ks][m16]; [ks][gate/value][n16], halves
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) aFr[ks][mt] = sgA(wm * 64 + mt * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8);
    const int k = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
    for (int v = 0; v < 2; ++v)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) bFr[ks][v][n2] = SG_BM * SG_KT + sgB(k, v * SG_BN + wn * 32 + n2 * 16 + (lane >> 4) * 8);
  }
  uint32_t fa[2][4][4], fb[2][2][2][4];                                  // [buf][m16][4]; [buf][gate/value][n16][4]
  auto load = [&](const half* stage, int ks, int buf) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) ldsm4(fa[buf][mt], stage + aFr[ks][mt]);
#pragma unroll
    for (int v = 0; v < 2; ++v)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) ldsm4t(fb[buf][v][n2], stage + bFr[ks][v][n2]);
  };
  int st = 0, nst = S - 1;
#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    cpWait<S - 2>();
    __syncthreads();
    if (t + S - 1 < tiles) issue(t + S - 1, nst); else cpCommit();
    nst = nst + 1 == S ? 0 : nst + 1;
    const half* stage = As(st);
    st = st + 1 == S ? 0 : st + 1;
    load(stage, 0, 0);
#pragma unroll
    for (int ks = 0; ks < SG_KT / 16; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < SG_KT / 16) load(stage, ks + 1, cur ^ 1);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int v = 0; v < 2; ++v)
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) {
            mma16816(acc[mt][2 * n2][v], fa[cur][mt], fb[cur][v][n2][0], fb[cur][v][n2][1]);
            mma16816(acc[mt][2 * n2 + 1][v], fa[cur][mt], fb[cur][v][n2][2], fb[cur][v][n2][3]);
          }
    }
  }
  cpWait<0>();
  __syncthreads();                                      // (the stages are free: the gated tile goes through them)
  constexpr int LDO = SG_BN + 8;
  half* out = (half*)smem;
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int r = wm * 64 + mt * 16 + g, c = wn * 32 + nt * 8 + tig * 2;
      auto gate = [&](int e) { float x = acc[mt][nt][0][e]; return x * sigmH(x) * acc[mt][nt][1][e]; };   // (sigmH: tanh.approx, as ef2's transitions)
      *reinterpret_cast<uint32_t*>(out + r * LDO + c) = pack2(gate(0), gate(1));
      *reinterpret_cast<uint32_t*>(out + (r + 8) * LDO + c) = pack2(gate(2), gate(3));
    }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < SG_BM * SG_BN / 8 / SG_NTH; ++it) {
    // The full tile writes eight vectors per thread at a fixed row stride.
    constexpr int V = SG_BN / 8;
    int r, c;
    if constexpr (Full) {
      r = threadIdx.x / V + it * (SG_NTH / V);
      c = threadIdx.x % V * 8;
    } else {
      const int q = it * SG_NTH + threadIdx.x;
      r = q / V; c = (q % V) * 8;
    }
    if (Full || row0 + r < rows)
      *reinterpret_cast<uint4*>(gated + (size_t)(row0 + r) * I + n0 + c) = *reinterpret_cast<const uint4*>(out + r * LDO + c);
  }
}
#else
;
#endif
// W1 [C][2I] (the gate's I columns, then the value's) -> [C][2I] in 64-column blocks: gate block j, value block j, ...
__global__ void swigluInterleaveK(const half* W1, half* out, int C, int I)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * I) return;
  const int k = (int)(t / (2 * I)), col = (int)(t % (2 * I)), blk = col / (2 * SG_BN), w = col % (2 * SG_BN);
  out[t] = W1[(size_t)k * 2 * I + (w < SG_BN ? 0 : I) + blk * SG_BN + (w % SG_BN)];
}
#else
;
#endif
#if LF_MSAP_SWIGLU_OPT
namespace swiglu_opt {

// B200 (sm_100a) persistent TMA 2D (SW128) + tcgen05 (BM=128, BN=128, MN=256) SwiGLU with double-buffered TMEM
// and coalesced SMEM-staged uint4 epilogue; bit-exact with stock swigluUpK.
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeFn tmaEncoder() {
  static const EncodeFn fn = []() -> EncodeFn {
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t err = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (err == cudaSuccess && p && q == cudaDriverEntryPointSuccess) return reinterpret_cast<EncodeFn>(p);
    cudaGetLastError();
    return nullptr;
  }();
  return fn;
}

inline bool makeMap2F16(CUtensorMap& m, const half* p, uint64_t d0, uint64_t d1, uint32_t b0, uint32_t b1) {
  EncodeFn fn = tmaEncoder();
  if (!fn) return false;
  const cuuint64_t dims[2] = { d0, d1 }, strides[1] = { d0 * 2 };
  const cuuint32_t box[2] = { b0, b1 }, es[2] = { 1, 1 };
  return fn(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(p), dims, strides, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__host__ __device__ constexpr uint32_t idescF16(int M, int N, bool bMN) {
  return (1u << 4) | ((uint32_t)bMN << 16) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
constexpr uint32_t SW128 = 2;
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = SW128) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
__device__ __forceinline__ void mma(uint32_t c, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(c), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit(uint64_t* m) { asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory"); }
__device__ __forceinline__ void barInit(uint64_t* m, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory"); }
__device__ __forceinline__ void barArrive(uint64_t* m) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory"); }
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void barWaitS(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void ld32nw(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#endif

constexpr int TMA_TS = 4;
constexpr size_t TMA_SMEM = (size_t)TMA_TS * (128 * 64 + 64 * 256) * 2 + 8192 + 1024;

__global__ void __launch_bounds__(192, 1)
swigluTmaK(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
           half* __restrict__ gated, int rows, int C, int I)
#if LF_OWN(5)
{
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int BM = 128, BN = 128, MN = 256, KT = 64, TS = TMA_TS, AB = 2, GM = 8;
  constexpr uint32_t A_BYTES = 128 * KT * 2, B_BOX = 64 * KT * 2, B_BYTES = 4 * B_BOX, STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr size_t EPI_OFF = (size_t)TS * STAGE_BYTES, EPI_BYTES = 8192;
  static_assert(TMA_SMEM >= EPI_OFF + EPI_BYTES + (2 * TS + 2 * AB) * sizeof(uint64_t), "SMEM barrier overflow");

  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* stFull = reinterpret_cast<uint64_t*>(sm + EPI_OFF + EPI_BYTES);
  uint64_t *stFree = stFull + TS, *accFull = stFree + TS, *accFree = accFull + AB;
  __shared__ uint32_t tmBase;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned nx = (unsigned)(((size_t)I + BN - 1) / BN), ny = (unsigned)(((size_t)rows + BM - 1) / BM);
  const unsigned items = nx * ny;
  const int tiles = (int)(((size_t)C + KT - 1) / KT);
  const unsigned mine = items > blockIdx.x ? (items - blockIdx.x + gridDim.x - 1) / gridDim.x : 0u;

  auto decode = [&](unsigned k, int& bx, int& by) {
    const unsigned linear = blockIdx.x + k * gridDim.x;
    const unsigned groupSize = (unsigned)GM * nx, gid = linear / groupSize, firstM = gid * (unsigned)GM;
    const unsigned gm = min((unsigned)GM, ny - firstM), within = linear % groupSize;
    by = (int)(firstM + (within % gm));
    bx = (int)(within / gm);
  };

  if (warp == 4) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { barInit(stFull + s, 1); barInit(stFree + s, 1); }
    for (int i = 0; i < AB; ++i) { barInit(accFull + i, 1); barInit(accFree + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fenceBefore();
  __syncthreads();
  fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);

  if (warp == 5) {
    if (lane == 0) {
      int t = 0;
      for (unsigned k = 0; k < mine; ++k) {
        int bx, by; decode(k, bx, by);
        const int row0 = by * BM, col0 = bx * MN;
        for (int j = 0; j < tiles; ++j, ++t) {
          const int s = t % TS, k0 = j * KT;
          if (t >= TS) barWaitS(stFree + s, ((t - TS) / TS) & 1);
          unsigned char* st = sm + (size_t)s * STAGE_BYTES;
          barExpect(stFull + s, STAGE_BYTES);
          tma2(st, &mapA, k0, row0, stFull + s);
#pragma unroll
          for (int p = 0; p < 4; ++p) tma2(st + A_BYTES + p * B_BOX, &mapB, col0 + p * 64, k0, stFull + s);
        }
      }
    }
  } else if (warp == 4) {
    if (lane == 0) {
      constexpr uint32_t ID = idescF16(128, MN, true);
      int t = 0;
      for (unsigned k = 0; k < mine; ++k) {
        const int kb = (int)(k & 1u);
        if (k >= (unsigned)AB) { barWaitS(accFree + kb, (int)(((k - (unsigned)AB) / (unsigned)AB) & 1u)); fenceAfter(); }
        for (int j = 0; j < tiles; ++j, ++t) {
          const int s = t % TS;
          barWaitS(stFull + s, (t / TS) & 1);
          fenceAfter();
          const uint32_t st = base + s * STAGE_BYTES;
          const uint64_t dA = sdesc(st, 16, 1024, SW128);
          const uint64_t dB = sdesc(st + A_BYTES, B_BOX, 1024, SW128);
          const uint32_t dst = tm + kb * MN;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            mma(dst, dA + (kk * 32 >> 4), dB + (kk * 2048 >> 4), ID, j > 0 || kk > 0);
          commit(stFree + s);
        }
        commit(accFull + kb);
      }
    }
  } else {
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16;
    uint4* epiWarp = reinterpret_cast<uint4*>(sm + EPI_OFF + (size_t)warp * 2048);
    const int sw4 = lane & 3, r8 = lane >> 2, c4 = lane & 3;
    for (unsigned k = 0; k < mine; ++k) {
      int bx, by; decode(k, bx, by);
      const int row0 = by * BM, n0 = bx * BN, kb = (int)(k & 1u);
      barWaitS(accFull + kb, (int)((k >> 1) & 1u));
      fenceAfter();
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const uint32_t baseCol = tm + kb * MN + cc * 128 + lane0;
        const int col0 = n0 + cc * 64;
        uint32_t g0[32], v0[32];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          ld32nw(baseCol + h * 32, g0);
          ld32nw(baseCol + 64 + h * 32, v0);
          ldWait();
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint32_t w[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int u = c * 8 + e * 2;
              const float x0 = __uint_as_float(g0[u]), x1 = __uint_as_float(g0[u + 1]);
              const float y0 = __uint_as_float(v0[u]), y1 = __uint_as_float(v0[u + 1]);
              w[e] = pack2(x0 * sigmH(x0) * y0, x1 * sigmH(x1) * y1);
            }
            epiWarp[lane * 4 + (c ^ sw4)] = make_uint4(w[0], w[1], w[2], w[3]);
          }
          __syncwarp();
          if (col0 < I) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              const int rl = it * 8 + r8, gr = row0 + warp * 32 + rl;
              if (gr < rows)
                *reinterpret_cast<uint4*>(gated + (size_t)gr * I + col0 + h * 32 + c4 * 8) = epiWarp[rl * 4 + (c4 ^ (rl & 3))];
            }
          }
          __syncwarp();
        }
      }
      fenceBefore();
      __syncwarp();
      if (lane == 0) barArrive(accFree + kb);
    }
  }
  fenceBefore();
  __syncthreads();
  if (warp == 4) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#endif
}
#else
;
#endif

// Graph-safe, thread-safe, per-device capability cache (zero stream-0 work or allocations).
struct DevInfo {
  int8_t tmaState = 0;   // 0: uninit, 1: ok, -1: unavailable
  int sms = 0;
  int optin = 0;         // >0 when queried, -1 on error
};

inline DevInfo devInfo() {
  static std::mutex mu;
  static std::array<DevInfo, 64> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { cudaGetLastError(); return {-1, 0, -1}; }
  std::lock_guard<std::mutex> hold(mu);
  DevInfo cur = dev < (int)cache.size() ? cache[dev] : DevInfo{};
  if (cur.tmaState == 0) {
    int major = 0;
    cudaFuncAttributes fa{};
    if (cudaDeviceGetAttribute(&cur.optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
      cudaGetLastError();
      cur.optin = -1;
    }
    const bool ok = cur.optin > 0 && (size_t)cur.optin >= TMA_SMEM &&
                    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    major == 10 && tmaEncoder() != nullptr &&
                    cudaDeviceGetAttribute(&cur.sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                    cur.sms > 0 &&
                    cudaFuncGetAttributes(&fa, swigluTmaK) == cudaSuccess &&
                    fa.binaryVersion >= 100 && fa.sharedSizeBytes > 0 &&
                    cudaFuncSetAttribute(swigluTmaK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TMA_SMEM) == cudaSuccess;
    if (!ok) cudaGetLastError();
    cur.tmaState = ok ? 1 : -1;
    if (dev < (int)cache.size()) cache[dev] = cur;
  }
  return cur;
}

inline bool tmaReady(int& smsOut) {
  const DevInfo d = devInfo();
  if (d.tmaState <= 0) return false;
  smsOut = d.sms;
  return true;
}

inline bool use3Stages() {
  const int optin = devInfo().optin;
  return optin > 0 && (size_t)optin >= 6 * SG_STAGE && (size_t)optin < 10 * SG_STAGE;
}

inline bool launchTma(const half* xn, const half* W1i, half* gated, size_t rows, int C, int I) {
  if (rows == 0 || rows > (size_t)INT_MAX || C <= 0 || I <= 0 || (uint64_t)I * 2 > (uint64_t)INT_MAX ||
      (C & 7) != 0 || (I & 63) != 0) return false;
  if ((((uintptr_t)xn) & 15) != 0 || (((uintptr_t)W1i) & 15) != 0 || (((uintptr_t)gated) & 15) != 0) return false;
  int sms = 0;
  if (!tmaReady(sms)) return false;
  CUtensorMap mapA{}, mapB{};
  if (!makeMap2F16(mapA, xn, (uint64_t)C, (uint64_t)rows, 64, 128)) return false;
  if (!makeMap2F16(mapB, W1i, (uint64_t)I * 2, (uint64_t)C, 64, 64)) return false;
  const size_t nx = ((size_t)I + 127) / 128, ny = (rows + 127) / 128, items = nx * ny;
  if (items == 0 || (size_t)sms >= (size_t)INT_MAX || items > (size_t)INT_MAX - (size_t)sms) return false;
  const unsigned grid = (unsigned)(items < (size_t)sms ? items : (size_t)sms);
  swigluTmaK<<<grid, 192, TMA_SMEM, STREAM>>>(mapA, mapB, gated, (int)rows, C, I);
  return true;
}

}  // namespace swiglu_opt
#endif


template <bool Full, int STAGES = 0>
inline void sgEnsureSmemAttr(size_t bytes) {
  static std::mutex mu;
  static std::array<uint8_t, 64> done{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { cudaGetLastError(); smemAttr((swigluUpK<Full, STAGES>), (int)bytes); return; }
  std::lock_guard<std::mutex> hold(mu);
  if (dev < (int)done.size() && done[dev]) return;
  smemAttr((swigluUpK<Full, STAGES>), (int)bytes);
  if (dev < (int)done.size()) done[dev] = 1;
}

inline void swigluUp(const half* xn, const half* W1i, half* g, size_t rows, int C, int I) {
  if (rows == 0 || C <= 0 || I <= 0) return;
  if (rows > (size_t)INT_MAX) { fprintf(stderr, "swigluUp: rows %zu exceeds INT_MAX\n", rows); std::abort(); }
  const dim3 grid(I / SG_BN, (unsigned)((rows + SG_BM - 1) / SG_BM));
#if LF_MSAP_SWIGLU_OPT
  if (swiglu_opt::launchTma(xn, W1i, g, rows, C, I)) return;
  if (swiglu_opt::use3Stages()) {
    constexpr size_t s3 = 3 * SG_STAGE;
#if LF_MSAP_SG464
    if (C == SG_C && I == SG_I && rows % SG_BM == 0) {
      sgEnsureSmemAttr<true, 3>(s3);
      swigluUpK<true, 3><<<grid, SG_NTH, s3, STREAM>>>(xn, W1i, g, (int)rows, C, I);
      return;
    }
#endif
    sgEnsureSmemAttr<false, 3>(s3);
    swigluUpK<false, 3><<<grid, SG_NTH, s3, STREAM>>>(xn, W1i, g, (int)rows, C, I);
    return;
  }
#endif
  const size_t sm = sgSmem();
#if LF_MSAP_SG464
  if (C == SG_C && I == SG_I && rows % SG_BM == 0) {
    sgEnsureSmemAttr<true, 0>(sm);
    swigluUpK<true, 0><<<grid, SG_NTH, sm, STREAM>>>(xn, W1i, g, (int)rows, C, I);
    return;
  }
#endif
  sgEnsureSmemAttr<false, 0>(sm);
  swigluUpK<false, 0><<<grid, SG_NTH, sm, STREAM>>>(xn, W1i, g, (int)rows, C, I);
}
