// atomatt90_s5.cuh - Hopper (sm_90a) bit-exact, zero-spill multi-sample Atom 32x128 windowed attention.
// Two zero-spill kernels selected by wave-quantization-aware sChunk = chooseAtomWin6SChunk(subsets, ns, smCount):
//   1. atomAttWin6S1NoSpillK: S=1, 5 CTAs/SM, 94 regs, 32.1 KiB SMEM, 0 B stack, 0 STL/LDL spills.
//   2. atomAttWin6MultiShmK:  S=sChunk (2, 3, 5), 6 CTAs/SM (792 slots on H100 = 1 wave up to L=1584),
//                             80 regs, 36.1 KiB SMEM (sKV[16K] + sB[16K] via 8x STS/LDS.128 + sOut[4K]),
//                             0 B stack, 0 STL/LDL spills, tail-sorted grid dim3(2, subsets, ceil(ns / sChunk)).
// Exact same m64n128k16 QK^T, ex2.approx.f16x2 softmax, m64n64k16 PV, and stmatrix epilogue as atomAttWin6K.
// Opt-out: --define=LF_ATOM_WIN6_S5=0 compiles this path out completely.
#pragma once

#ifndef LF_ATOM_WIN6_S5
#define LF_ATOM_WIN6_S5 1
#endif

#if LF_ATOM_WIN6_S5

#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace atomatt90 {

struct WinS5Params {
  CUtensorMap mKv;  // [256][live rows][ns] f16, box {64, 128, 1}, SW128, L2_128B.
  const half* qg;
  const float* qBias;
  const half* plH;
  half* out;
  unsigned* ovf;
  int subsets, ns, sChunk, kBase, kLo, kHi;
  float scale, outScale;
};

constexpr int WIN6_S1_SMEM    = 32768 + 64;             // sK(16K) + sV(16K) + 2 bars.
constexpr int WIN6_MULTI_SMEM = 16384 * 2 + 4096 + 64;  // sKV(16K) + sB(16K) + sOut(4K) + 2 bars = 36.1 KiB.

// Wave-quantization-aware balanced-group dispatch for Hopper (smCount = 132 -> M = 792 slots at 6 CTAs/SM):
//   - sChunk = 1 (atomAttWin6S1NoSpillK) when S=1 fits in <= 1 wave at 5 CTAs/SM (L <= 260 at ns=5).
//   - For G=2 (3+2) vs G=1 (5) at B = 2*subsets blocks, queued 2-sample tail blocks fit behind a 2-sample
//     wave iff 2B - M <= M - B <=> B <= (2/3)M = 4*smCount (528 on H100), so G=1 activates strictly above
//     4*smCount: [1,2,2,3,3,5,5] on Bench7 ns=5 and balanced on ns=2..16.
inline int chooseAtomWin6SChunk(int subsets, int ns, int smCount) {
  if (ns <= 1) return 1;
  const int pairs = 2 * subsets, slots5 = 5 * smCount, slots6 = 6 * smCount;
  if (pairs * ns <= slots5) return 1;
  if ((pairs > 4 * smCount && pairs <= slots6) || pairs >= (slots6 * 5) / 3)
    return ns <= 8 ? ns : (ns + 1) / 2;
  if (pairs >= (slots6 * 4) / 9) { int c = (ns + 1) / 2; return c > 2 ? c : 2; }
  { int c = (ns + 2) / 3; return c > 2 ? c : 2; }
}

#if defined(LF_ATOM90_TU)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_ATOMATT90_S5_SM90 1
#else
#define LF_ATOMATT90_S5_SM90 0
#endif

#if LF_ATOMATT90_S5_SM90
__device__ __forceinline__ void s5_tmaLoad3D(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su(dst)), "l"(map), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
#endif

// S=1, 5 CTAs/SM, 94 regs, 0 B stack / 0 spills.
__global__ void __launch_bounds__(128, 5) atomAttWin6S1NoSpillK(const __grid_constant__ WinS5Params p) {
#if LF_ATOMATT90_S5_SM90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = (int)blockIdx.y, ss = p.subsets - 1 - (int)blockIdx.z, hBase = (int)blockIdx.x * 2, h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  const bool topH = wiw < 2;
  uint8_t *sK = smem, *sV = sK + 16384;
  uint64_t *bK = reinterpret_cast<uint64_t*>(smem + 32768), *bV = bK + 1;
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  auto asU32 = [](__half2 v) -> uint32_t { uint32_t r; memcpy(&r, &v, 4); return r; };
  auto sg2 = [](uint32_t u) -> uint32_t {
    uint32_t a, t, r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(u), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(a));
    asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
    return r;
  };
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  uint32_t d[32];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { const uint2 u = __ldg(pl2 + nt * 32); d[2 * nt] = u.x; d[2 * nt + 1] = u.y; }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, 16384); s5_tmaLoad3D(sK, &p.mKv, bK, hBase * 32, ks, sample);
    barExpect(bV, 16384); s5_tmaLoad3D(sV, &p.mKv, bV, 128 + hBase * 32, ks, sample);
  }
  const half* qrow = p.qg + (size_t)i0 * 256 + h * 32 + tig * 2;
  const float qs = p.scale * LOG2E;
  uint32_t qa[2][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 qb = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + tig * 2 + (k2 * 2 + j) * 8)) : make_float2(0.f, 0.f);
      const float2 fa = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + k2 * 16 + j * 8)));
      const float2 fb = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + 8 * 256 + k2 * 16 + j * 8)));
      qa[k2][j * 2]     = pack2((fa.x + qb.x) * qs, (fa.y + qb.y) * qs);
      qa[k2][j * 2 + 1] = pack2((fb.x + qb.x) * qs, (fb.y + qb.y) * qs);
    }
  }
  barWait(bK, 0);
  const uint64_t dk = desc128(su(sK));
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_qk_rs_m64n128k16_h16(d, topH ? qa[0][0] : 0u, topH ? qa[0][1] : 0u, topH ? qa[0][2] : 0u, topH ? qa[0][3] : 0u, dk + 0ull);
  mma_qk_rs_m64n128k16_h16(d, topH ? qa[1][0] : 0u, topH ? qa[1][1] : 0u, topH ? qa[1][2] : 0u, topH ? qa[1][3] : 0u, dk + 2ull);
  mma_qk_rs_m64n128k16_h16(d, topH ? 0u : qa[0][0], topH ? 0u : qa[0][1], topH ? 0u : qa[0][2], topH ? 0u : qa[0][3], dk + 4ull);
  mma_qk_rs_m64n128k16_h16(d, topH ? 0u : qa[1][0], topH ? 0u : qa[1][1], topH ? 0u : qa[1][2], topH ? 0u : qa[1][3], dk + 6ull);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  if (topH && tig == 0) {
    asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n" :: "l"(qrow + 128), "l"(qrow + 8 * 256 + 128));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
  __half2 x0 = toH2(d[0]), x1 = toH2(d[1]);
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) { x0 = __hmax2_nan(x0, toH2(d[2 * nt])); x1 = __hmax2_nan(x1, toH2(d[2 * nt + 1])); }
  __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
  both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
  bool bad = ((asU32(both) & 0x7c00u) == 0x7c00u) || ((asU32(both) & 0x7c000000u) == 0x7c000000u);
  const __half2 m0 = __low2half2(both), m1 = __high2half2(both);
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(asU32(__hsub2(toH2(d[4 * t + i]), (i & 1) ? m1 : m0))));
      d[4 * t + i] = r;
    }
    const float2 f0 = __half22float2(__hadd2(toH2(d[4 * t]), toH2(d[4 * t + 2])));
    const float2 f1 = __half22float2(__hadd2(toH2(d[4 * t + 1]), toH2(d[4 * t + 3])));
    l0 += f0.x + f0.y; l1 += f1.x + f1.y;
  }
  barWait(bV, 0);
  const uint64_t dv = desc128(su(sV));
  uint32_t o[16];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  mma_pv_dense_m64n64k16_h16<0>(o, d[0], d[1], d[2], d[3], dv);
#pragma unroll
  for (int t = 1; t < 8; ++t) mma_pv_dense_m64n64k16_h16<1>(o, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dv + (uint64_t)t * 128ull);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  uint32_t ga[4], gb[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    ga[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 128 + et * 8));
    gb[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 8 * 256 + 128 + et * 8));
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));
  uint32_t lo[4], hi[4];
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const uint32_t ux = topH ? o[2 * et] : o[8 + 2 * et], uy = topH ? o[2 * et + 1] : o[8 + 2 * et + 1];
    bad = bad || (ux & 0x7c00u) == 0x7c00u || (ux & 0x7c000000u) == 0x7c000000u || (uy & 0x7c00u) == 0x7c00u || (uy & 0x7c000000u) == 0x7c000000u;
    const float2 fx = __half22float2(toH2(ux)), fy = __half22float2(toH2(uy));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(fx.x * inv0, fx.y * inv0)), "r"(sg2(ga[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(fy.x * inv1, fy.y * inv1)), "r"(sg2(gb[et])));
  }
  if (bad && p.ovf) atomicExch(p.ovf, 1u);
  uint8_t* sOut = sK + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#else
  (void)p;
#endif
}

// Multi-sample (sChunk = 2, 3, 5), 6 CTAs/SM, 80 regs, 0 B stack / 0 spills, 36.1 KiB SMEM.
// Grid: dim3(2, subsets, ceil(ns / sChunk)) so full groups launch before the lighter tail group.
__global__ void __launch_bounds__(128, 6) atomAttWin6MultiShmK(const __grid_constant__ WinS5Params p) {
#if LF_ATOMATT90_S5_SM90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sStart = (int)blockIdx.z * p.sChunk;
  if (sStart >= p.ns) return;
  const int sEnd   = min(sStart + p.sChunk, p.ns);
  const int nS     = sEnd - sStart;
  const int ss     = p.subsets - 1 - (int)blockIdx.y;
  const int hBase  = (int)blockIdx.x * 2;
  const int h      = hBase + (wiw >> 1);
  const bool topH  = wiw < 2;
  const int ks     = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);

  uint8_t*  sKV  = smem;                                    // [0 .. 16384): alternates K(s) and V(s).
  uint4*    sB4  = reinterpret_cast<uint4*>(smem + 16384);  // [16384 .. 32768): 16 KiB pair bias (8x STS/LDS.128).
  uint8_t*  sOut = smem + 32768 + wiw * 1024;               // [32768 .. 36864).
  uint64_t* bK   = reinterpret_cast<uint64_t*>(smem + 36864);
  uint64_t* bV   = bK + 1;

  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  auto asU32 = [](__half2 v) -> uint32_t { uint32_t r; memcpy(&r, &v, 4); return r; };
  auto sg2 = [](uint32_t u) -> uint32_t {
    uint32_t a, t, r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(u), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(a));
    asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
    return r;
  };

  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
  uint4* sbLane = sB4 + tid;
  uint32_t d[32];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint2 u0 = __ldg(pl2 + (2 * q) * 32);
    const uint2 u1 = __ldg(pl2 + (2 * q + 1) * 32);
    d[4 * q + 0] = u0.x; d[4 * q + 1] = u0.y;
    d[4 * q + 2] = u1.x; d[4 * q + 3] = u1.y;
    if (nS > 1) sbLane[q * 128] = make_uint4(u0.x, u0.y, u1.x, u1.y);
  }

  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();

  if (tid == 0) {
    barExpect(bK, 16384); s5_tmaLoad3D(sKV, &p.mKv, bK, hBase * 32, ks, sStart);
  }

  const float qs = p.scale * LOG2E;
  const uint32_t rowLocal = (uint32_t)((wiw & 1) * 16 + g);
  bool anyBad = false;

  for (int idx = 0; idx < nS; ++idx) {
    const int sample = sStart + idx;
    const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + rowLocal;
    const half* qrow = p.qg + (size_t)i0 * 256 + h * 32 + tig * 2;

    if (idx > 0) {
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const uint4 v = sbLane[q * 128];
        d[4 * q + 0] = v.x; d[4 * q + 1] = v.y;
        d[4 * q + 2] = v.z; d[4 * q + 3] = v.w;
      }
    }

    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 qb = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * 32 + tig * 2 + (k2 * 2 + j) * 8)) : make_float2(0.f, 0.f);
        const float2 fa = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + k2 * 16 + j * 8)));
        const float2 fb = __half22float2(__ldg(reinterpret_cast<const __half2*>(qrow + 8 * 256 + k2 * 16 + j * 8)));
        qa[k2][j * 2]     = pack2((fa.x + qb.x) * qs, (fa.y + qb.y) * qs);
        qa[k2][j * 2 + 1] = pack2((fb.x + qb.x) * qs, (fb.y + qb.y) * qs);
      }
    }

    barWait(bK, (uint32_t)(idx & 1));
    const uint64_t dkv = desc128(su(sKV));
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma_qk_rs_m64n128k16_h16(d, topH ? qa[0][0] : 0u, topH ? qa[0][1] : 0u, topH ? qa[0][2] : 0u, topH ? qa[0][3] : 0u, dkv + 0ull);
    mma_qk_rs_m64n128k16_h16(d, topH ? qa[1][0] : 0u, topH ? qa[1][1] : 0u, topH ? qa[1][2] : 0u, topH ? qa[1][3] : 0u, dkv + 2ull);
    mma_qk_rs_m64n128k16_h16(d, topH ? 0u : qa[0][0], topH ? 0u : qa[0][1], topH ? 0u : qa[0][2], topH ? 0u : qa[0][3], dkv + 4ull);
    mma_qk_rs_m64n128k16_h16(d, topH ? 0u : qa[1][0], topH ? 0u : qa[1][1], topH ? 0u : qa[1][2], topH ? 0u : qa[1][3], dkv + 6ull);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (topH && tig == 0) {
      asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n" :: "l"(qrow + 128), "l"(qrow + 8 * 256 + 128));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]));

    __syncthreads();
    if (tid == 0) {
      barExpect(bV, 16384); s5_tmaLoad3D(sKV, &p.mKv, bV, 128 + hBase * 32, ks, sample);
    }

    __half2 x0 = toH2(d[0]), x1 = toH2(d[1]);
#pragma unroll
    for (int nt = 1; nt < 16; ++nt) { x0 = __hmax2_nan(x0, toH2(d[2 * nt])); x1 = __hmax2_nan(x1, toH2(d[2 * nt + 1])); }
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    anyBad = anyBad || ((asU32(both) & 0x7c00u) == 0x7c00u) || ((asU32(both) & 0x7c000000u) == 0x7c000000u);
    const __half2 m0 = __low2half2(both), m1 = __high2half2(both);
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(asU32(__hsub2(toH2(d[4 * t + i]), (i & 1) ? m1 : m0))));
        d[4 * t + i] = r;
      }
      const float2 f0 = __half22float2(__hadd2(toH2(d[4 * t]), toH2(d[4 * t + 2])));
      const float2 f1 = __half22float2(__hadd2(toH2(d[4 * t + 1]), toH2(d[4 * t + 3])));
      l0 += f0.x + f0.y; l1 += f1.x + f1.y;
    }

    barWait(bV, (uint32_t)(idx & 1));
    uint32_t o[16];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma_pv_dense_m64n64k16_h16<0>(o, d[0], d[1], d[2], d[3], dkv);
#pragma unroll
    for (int t = 1; t < 8; ++t) mma_pv_dense_m64n64k16_h16<1>(o, d[4 * t], d[4 * t + 1], d[4 * t + 2], d[4 * t + 3], dkv + (uint64_t)t * 128ull);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    uint32_t ga[4], gb[4];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      ga[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 128 + et * 8));
      gb[et] = __ldg(reinterpret_cast<const uint32_t*>(qrow + 8 * 256 + 128 + et * 8));
    }
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = fdividef(p.outScale, l0), inv1 = fdividef(p.outScale, l1);
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(o[i]));

    if (idx + 1 < nS) {
      __syncthreads();
      if (tid == 0) {
        barExpect(bK, 16384); s5_tmaLoad3D(sKV, &p.mKv, bK, hBase * 32, ks, sample + 1);
      }
    }

    uint32_t lo[4], hi[4];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const uint32_t ux = topH ? o[2 * et] : o[8 + 2 * et], uy = topH ? o[2 * et + 1] : o[8 + 2 * et + 1];
      anyBad = anyBad || (ux & 0x7c00u) == 0x7c00u || (ux & 0x7c000000u) == 0x7c000000u || (uy & 0x7c00u) == 0x7c00u || (uy & 0x7c000000u) == 0x7c000000u;
      const float2 fx = __half22float2(toH2(ux)), fy = __half22float2(toH2(uy));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(fx.x * inv0, fx.y * inv0)), "r"(sg2(ga[et])));
      asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(fy.x * inv1, fy.y * inv1)), "r"(sg2(gb[et])));
    }
    const uint32_t smOut = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(smOut), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(smOut + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
    __syncwarp();
    const uint8_t* rpOut = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
    *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rpOut);
    *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rpOut + 512);
  }
  if (anyBad && p.ovf) atomicExch(p.ovf, 1u);
#else
  (void)p;
#endif
}
#endif  // LF_ATOM90_TU

}  // namespace atomatt90

#endif  // LF_ATOM_WIN6_S5
