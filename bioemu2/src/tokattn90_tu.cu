// Standalone TU for BioEmu-2 exact dense Hopper (sm_90a) token attention (H=16, D=48).
// Default-OFF (LF_BE2_DENSE90=0); compiles as an empty stub when disabled and on non-sm_90a archs.
#include "tokattn90.h"

#if LF_BE2_DENSE90
#include <cuda.h>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace be2_tok90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_BE2_DENSE90_DEV 1
#else
#define LF_BE2_DENSE90_DEV 0
#endif

namespace {

constexpr int D = HD;
constexpr float LOG2E_F = 1.44269504088896340736f;

// Flat POD kernel parameter block (no inheritance; identical layout across GCC and nvcc).
struct Params {
  CUtensorMap mq48;        // qkvg f16 [S][T][4*Wd]: box {48, 64, 1}, SW128 (K and V)
  CUtensorMap mg;          // qkvg f16 [S][T][4*Wd]: box {48, 64, 1}, SW_NONE (Q and G)
  CUtensorMap mb;          // bias16 f16 [H][T][stride]: box {64, 64, 1}, SW128 (unused when hasBias == 0)
  half* out;               // [S][T][Wd]
  const float* qBias;      // [Wd] (may be nullptr)
  const int* keyMask;      // [T]  (may be nullptr)
  int T;
  int heads;
  int samples;
  int hasBias;
  float scale;             // rsqrtf(48.f) * LOG2E
  int pad0;
};
static_assert(std::is_standard_layout_v<Params> && std::is_trivially_copyable_v<Params>,
              "be2_tok90::Params must remain flat POD");
static_assert(alignof(Params) >= alignof(CUtensorMap) && sizeof(Params) <= 4096,
              "be2_tok90::Params alignment and parameter-space budget");

#if LF_BE2_DENSE90_DEV
static __global__ void __launch_bounds__(32) tokAttn90ProbeK() {}
#else
static __global__ void tokAttn90ProbeK() {}
#endif

#if LF_BE2_DENSE90_DEV

#define BE2_D90_DEVI static __device__ __forceinline__

BE2_D90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

BE2_D90_DEVI __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
BE2_D90_DEVI uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

BE2_D90_DEVI uint32_t pack2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return asU32(h);
}

// NaN-preserving FP16 range clamp matching be2::clampHalf.
BE2_D90_DEVI float clampHalf(float a) {
  return a < -65504.f ? -65504.f : (a > 65504.f ? 65504.f : a);
}

BE2_D90_DEVI float fastSigm(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * x));
  return fmaf(0.5f, th, 0.5f);
}

BE2_D90_DEVI uint32_t ex2h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}

BE2_D90_DEVI void barInit(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(count) : "memory");
}

BE2_D90_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(su(b)) : "memory");
}

BE2_D90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}

BE2_D90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0u;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
  }
}

BE2_D90_DEVI void readsDone() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncwarp();
}

BE2_D90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

BE2_D90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

BE2_D90_DEVI void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
BE2_D90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
BE2_D90_DEVI void wgWait0()  { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
BE2_D90_DEVI void wgWait1()  { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

template <int N>
BE2_D90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    asm volatile("" : "+f"(a[i]) :: "memory");
  }
}

template <int N>
BE2_D90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    asm volatile("" : "+r"(a[i]) :: "memory");
  }
}

// 128B-swizzled shared memory descriptor for {48, 64} (padded to 64x64 f16, 1024B-aligned).
BE2_D90_DEVI uint64_t desc128Tok(uint32_t a) {
  return ((uint64_t)1 << 62) | ((uint64_t)(1024 >> 4) << 32) | ((a >> 4) & 0x3fffu);
}

// S[64 x 64, f32] += A[64 x 16, f16 regs] * B[16 x 64, f16 K-major SMEM] (imm-trans-b = 0).
BE2_D90_DEVI void mmaS_F(float (&d)[32], const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
        "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
        "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

// O[64 x 48, f32] += P[64 x 16, f16 regs] * V[16 x 48, f16 N-major SMEM] (imm-trans-b = 1).
BE2_D90_DEVI void mmaO48_F(float (&o0)[16], float (&o1)[8], const uint32_t* a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
      "{%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
      : "+f"(o0[0]),  "+f"(o0[1]),  "+f"(o0[2]),  "+f"(o0[3]),
        "+f"(o0[4]),  "+f"(o0[5]),  "+f"(o0[6]),  "+f"(o0[7]),
        "+f"(o0[8]),  "+f"(o0[9]),  "+f"(o0[10]), "+f"(o0[11]),
        "+f"(o0[12]), "+f"(o0[13]), "+f"(o0[14]), "+f"(o0[15]),
        "+f"(o1[0]),  "+f"(o1[1]),  "+f"(o1[2]),  "+f"(o1[3]),
        "+f"(o1[4]),  "+f"(o1[5]),  "+f"(o1[6]),  "+f"(o1[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

// Warp-uniform 64-bit liveness mask for key tile [k0, k0 + 64).
BE2_D90_DEVI uint64_t loadTileLiveMask(const int* __restrict__ keyMask, int k0, int T, int lane) {
  if (!keyMask) {
    const int rem = T - k0;
    return (rem >= BK) ? ~0ull : ((rem > 0) ? ((1ull << rem) - 1ull) : 0ull);
  }
  const int j0 = k0 + lane;
  const int j1 = k0 + 32 + lane;
  const uint32_t lo = __ballot_sync(~0u, (j0 < T) && (__ldg(keyMask + j0) != 0));
  const uint32_t hi = __ballot_sync(~0u, (j1 < T) && (__ldg(keyMask + j1) != 0));
  return ((uint64_t)hi << 32) | (uint64_t)lo;
}

// Zero masked rows of a 64x64 f16 SW128 V tile in SMEM (128 bytes/row; swizzle stays within row).
// Must be called by all 128 threads of WG 0 (tid in 0..127), followed by fence.proxy.async + barrier.
BE2_D90_DEVI void zeroMaskedVRowsWG0(uint8_t* vPtr, uint64_t liveMask, int tid128) {
  uint4* v4 = reinterpret_cast<uint4*>(vPtr);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int idx = m * 128 + tid128;
    const int row = idx >> 3;
    if (!((liveMask >> row) & 1ull)) {
      v4[idx] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

// Post-QK masking + exact FP32 online max/rescale + FP16x2 probability weights P[16].
BE2_D90_DEVI void maskSoftmaxToP(float (&S)[32], uint32_t (&P)[16], uint64_t liveMask, int tig,
                                 bool firstTile, float& mx0, float& mx1,
                                 float (&o0)[16], float (&o1)[8], float& l0, float& l1) {
  if (liveMask != ~0ull) {
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int kl = nb * 8 + tig * 2;
      if (!((liveMask >> kl) & 1ull)) {
        S[4 * nb + 0] = -INFINITY;
        S[4 * nb + 2] = -INFINITY;
      }
      if (!((liveMask >> (kl + 1)) & 1ull)) {
        S[4 * nb + 1] = -INFINITY;
        S[4 * nb + 3] = -INFINITY;
      }
    }
  }
  float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    t0 = fmaxf(t0, fmaxf(S[4 * nb + 0], S[4 * nb + 1]));
    t1 = fmaxf(t1, fmaxf(S[4 * nb + 2], S[4 * nb + 3]));
  }
  t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
  t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
  t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
  t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));

  if (firstTile) {
    mx0 = t0;
    mx1 = t1;
  } else {
    const float n0 = fmaxf(mx0, t0);
    const float n1 = fmaxf(mx1, t1);
    if (__any_sync(~0u, (n0 > mx0) || (n1 > mx1))) {
      const float c0 = (n0 == -INFINITY || mx0 == -INFINITY) ? 0.f : exp2f(mx0 - n0);
      const float c1 = (n1 == -INFINITY || mx1 == -INFINITY) ? 0.f : exp2f(mx1 - n1);
      mx0 = n0;
      mx1 = n1;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        o0[4 * et + 0] *= c0; o0[4 * et + 1] *= c0;
        o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1;
      }
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        o1[4 * et + 0] *= c0; o1[4 * et + 1] *= c0;
        o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1;
      }
      l0 *= c0;
      l1 *= c1;
    }
  }

  // Guard mx == -INFINITY so masked keys produce -INFINITY - 0 = -INFINITY -> 0.0h (never -inf - -inf = NaN),
  // while a live NaN score still produces NaN - 0 = NaN -> propagates NaN cleanly.
  const float sub0 = (mx0 == -INFINITY) ? 0.f : mx0;
  const float sub1 = (mx1 == -INFINITY) ? 0.f : mx1;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int nb0 = 2 * kk;
    const int nb1 = nb0 + 1;
    P[4 * kk + 0] = ex2h2(pack2(S[4 * nb0 + 0] - sub0, S[4 * nb0 + 1] - sub0));
    P[4 * kk + 1] = ex2h2(pack2(S[4 * nb0 + 2] - sub1, S[4 * nb0 + 3] - sub1));
    P[4 * kk + 2] = ex2h2(pack2(S[4 * nb1 + 0] - sub0, S[4 * nb1 + 1] - sub0));
    P[4 * kk + 3] = ex2h2(pack2(S[4 * nb1 + 2] - sub1, S[4 * nb1 + 3] - sub1));
  }
}

// Issue 4x m64n48k16 PV WGMMAs and accumulate FP32 row sums l0, l1.
BE2_D90_DEVI void issuePVAndSumL(uint32_t (&P)[16], uint64_t dv128,
                                 float (&o0)[16], float (&o1)[8], float& l0, float& l1) {
  __half2 a[4], b[4];
  fenceR(P);
  fenceF(o0);
  fenceF(o1);
  wgFence();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint32_t* z = P + 4 * kk;
    mmaO48_F(o0, o1, z, dv128 + (uint64_t)(kk * 128));
    a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
    b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
  }
  wgCommit();
  const float2 fa0 = __half22float2(__hadd2(a[0], a[1]));
  const float2 fa1 = __half22float2(__hadd2(a[2], a[3]));
  const float2 fb0 = __half22float2(__hadd2(b[0], b[1]));
  const float2 fb1 = __half22float2(__hadd2(b[2], b[3]));
  l0 += (fa0.x + fa0.y) + (fa1.x + fa1.y);
  l1 += (fb0.x + fb0.y) + (fb1.x + fb1.y);
}

#endif  // LF_BE2_DENSE90_DEV

// ============================================================================
// Form 1 (R=1): BQ=64, BK=64, 160 threads, NST=4, MB=2, pipelined PV(t) + QK(t+1)
// Grid: dim3(samples, QT, heads) -- sample fastest so samples share bias16 in L2.
// ============================================================================
#if LF_BE2_DENSE90_DEV
__global__ void __launch_bounds__(LayR1::THREADS, 2)
tokAttn90R1K(const __grid_constant__ Params p)
#else
__global__ void tokAttn90R1K(const __grid_constant__ Params p)
#endif
{
#if LF_BE2_DENSE90_DEV
  using L = LayR1;
  constexpr int NST = L::NST;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* vFull = full + NST;
  uint64_t* empty = vFull + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;

  const int tid = threadIdx.x;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int lane = tid & 31;
  const int n = p.T;
  const int tiles = (n + BK - 1) / BK;
  const int Wd = p.heads * D;
  const int smp = (int)blockIdx.x;
  const int qg = (int)blockIdx.y;
  const int h = (int)blockIdx.z;
  const uint32_t bkBytes = p.hasBias ? (uint32_t)(BIAS_B + KV_B) : (uint32_t)KV_B;
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;

  float2 qbb[6];
  if (wg == 0) {
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4)
                       : make_float2(0.f, 0.f);
    }
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n"
                 :: "l"(&p.mg), "l"(&p.mq48));
    if (p.hasBias) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mb));
    }
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      barInit(full + s, 1u);
      barInit(vFull + s, 1u);
      barInit(empty + s, 4u);
    }
    barInit(qFull + 0, 1u);
    barInit(qFull + 1, 1u);
    barInit(qEmpty, 4u);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  // ---- Producer warp (wg == 1, 32 threads) ----
  if (wg == 1) {
    if (lane == 0) {
      barExpect(qFull + 0, (uint32_t)KV_B);
      tma3(su(smem) + L::QGS, &p.mg, qFull + 0, h * D, qg * BQ, smp);
    }
    __syncwarp();
    uint32_t u = 0u, ph = 0u;
    int s = 0;
    bool gateIssued = false;
    for (int t = 0; t < tiles; ++t) {
      const uint64_t liveMask = loadTileLiveMask(p.keyMask, t * BK, n, lane);
      if (liveMask == 0ull) continue;
      if (lane == 0) {
        if (u >= (uint32_t)NST) barWait(empty + s, ph ^ 1u);
        const uint32_t st = su(smem) + (uint32_t)s * L::STAGE;
        barExpect(full + s, bkBytes);
        if (p.hasBias) {
          tma3(st, &p.mb, full + s, t * BK, qg * BQ, h);
        }
        tma3(st + BIAS_B, &p.mq48, full + s, Wd + h * D, t * BK, smp);
        barExpect(vFull + s, (uint32_t)KV_B);
        tma3(st + BIAS_B + KV_B128, &p.mq48, vFull + s, 2 * Wd + h * D, t * BK, smp);
        if (u == (uint32_t)(NST - 1)) {
          barWait(qEmpty, 0u);
          barExpect(qFull + 1, (uint32_t)KV_B);
          tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg * BQ, smp);
          gateIssued = true;
        }
      }
      __syncwarp();
      ++u;
      if (++s == NST) { s = 0; ph ^= 1u; }
    }
    if (lane == 0 && !gateIssued) {
      barWait(qEmpty, 0u);
      barExpect(qFull + 1, (uint32_t)KV_B);
      tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg * BQ, smp);
    }
    return;
  }

  // ---- Consumer warpgroup (wg == 0, 128 threads) ----
  const float qs = p.scale;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int bkb = lane >> 4;
  const int q0 = qg * BQ;
  const uint32_t bOff[4] = {
    biasSwizzleByteOffset(brow, 0, bkb),
    biasSwizzleByteOffset(brow, 2, bkb),
    biasSwizzleByteOffset(brow, 4, bkb),
    biasSwizzleByteOffset(brow, 6, bkb),
  };
  const uint64_t kDesc0 = desc128Tok(su(smem) + (uint32_t)BIAS_B);
  const uint64_t vDesc0 = desc128Tok(su(smem) + (uint32_t)(BIAS_B + KV_B128));

  barWait(qFull + 0, 0u);
  const uint32_t qSu = su(smem) + (uint32_t)L::QGS;
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2(clampHalf((f.x + qb.x) * qs), clampHalf((f.y + qb.y) * qs));
    };
    qa[ks][0] = sc2(r4[0], qb0);
    qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1);
    qa[ks][3] = sc2(r4[3], qb1);
  }
  readsDone();
  if (lane == 0) barArrive(qEmpty);

  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  float mx0 = -INFINITY, mx1 = -INFINITY;

  auto loadBiasAndQK = [&](float (&S)[32], uint32_t st) {
    if (p.hasBias) {
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, st + bOff[nb >> 1]);
        const float2 f0 = __half22float2(asH2(r4[0]));
        const float2 f1 = __half22float2(asH2(r4[1]));
        const float2 f2 = __half22float2(asH2(r4[2]));
        const float2 f3 = __half22float2(asH2(r4[3]));
        S[4 * nb + 0] = f0.x;       S[4 * nb + 1] = f0.y;
        S[4 * nb + 2] = f1.x;       S[4 * nb + 3] = f1.y;
        S[4 * (nb + 1) + 0] = f2.x; S[4 * (nb + 1) + 1] = f2.y;
        S[4 * (nb + 1) + 2] = f3.x; S[4 * (nb + 1) + 3] = f3.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) S[i] = 0.f;
    }
    fenceF(S);
    wgFence();
    const uint64_t dk = kDesc0 + (uint64_t)((st - su(smem)) >> 4);
    mmaS_F(S, qa[0], dk);
    mmaS_F(S, qa[1], dk + 2ull);
    mmaS_F(S, qa[2], dk + 4ull);
    wgCommit();
  };

  auto prepareV = [&](int s, uint32_t ph, uint64_t liveMask) {
    barWait(vFull + s, ph);
    if (liveMask != ~0ull) {
      zeroMaskedVRowsWG0(smem + (size_t)s * L::STAGE + BIAS_B + KV_B128, liveMask, tid);
      asm volatile("bar.sync 1, 128;\n" ::: "memory");
    }
  };

  // Find first live key tile (skipping all-masked tiles identically to the producer).
  int tCur = 0;
  uint64_t liveCur = 0ull;
  while (tCur < tiles) {
    liveCur = loadTileLiveMask(p.keyMask, tCur * BK, n, lane);
    if (liveCur != 0ull) break;
    ++tCur;
  }

  bool pvInFlight = false;
  if (tCur < tiles) {
    int sCur = 0;
    uint32_t phCur = 0u;
    barWait(full + sCur, phCur);
    uint32_t stCur = su(smem);
    uint32_t Pcur[16];
    {
      float S0[32];
      loadBiasAndQK(S0, stCur);
      wgWait0();
      fenceF(S0);
      maskSoftmaxToP(S0, Pcur, liveCur, tig, true, mx0, mx1, o0, o1, l0, l1);
    }

    for (;;) {
      prepareV(sCur, phCur, liveCur);
      const uint64_t dvCur = vDesc0 + (uint64_t)((stCur - su(smem)) >> 4);
      issuePVAndSumL(Pcur, dvCur, o0, o1, l0, l1);

      // Scan for next live tile.
      int tNxt = tCur + 1;
      uint64_t liveNxt = 0ull;
      while (tNxt < tiles) {
        liveNxt = loadTileLiveMask(p.keyMask, tNxt * BK, n, lane);
        if (liveNxt != 0ull) break;
        ++tNxt;
      }
      if (tNxt >= tiles) {
        pvInFlight = true;
        break;
      }

      const int sNxt = (sCur + 1 == NST) ? 0 : (sCur + 1);
      const uint32_t phNxt = (sCur + 1 == NST) ? (phCur ^ 1u) : phCur;
      const uint32_t stNxt = su(smem) + (uint32_t)sNxt * L::STAGE;
      barWait(full + sNxt, phNxt);
      float Snxt[32];
      loadBiasAndQK(Snxt, stNxt);

      // Wait for PV(tCur) before releasing stage sCur and rescaling o0/o1 in softmax(tNxt).
      wgWait1();
      fenceF(o0);
      fenceF(o1);
      readsDone();
      if (lane == 0) barArrive(empty + sCur);

      wgWait0();
      fenceF(Snxt);
      maskSoftmaxToP(Snxt, Pcur, liveNxt, tig, false, mx0, mx1, o0, o1, l0, l1);
      tCur = tNxt;
      liveCur = liveNxt;
      sCur = sNxt;
      phCur = phNxt;
      stCur = stNxt;
    }
  }

  // Overlap row-sum reduction and Gate TMA wait/ldmatrix with the final PV WGMMA.
  l0 += __shfl_xor_sync(~0u, l0, 1);
  l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1);
  l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = !(l0 <= 0.f) ? (1.f / l0) : 0.f;
  const float inv1 = !(l1 <= 0.f) ? (1.f / l1) : 0.f;

  uint32_t ga[6], gb[6];
  barWait(qFull + 1, 0u);
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks]     = r4[0];
    gb[2 * ks]     = r4[1];
    ga[2 * ks + 1] = r4[2];
    gb[2 * ks + 1] = r4[3];
  }
  if (pvInFlight) {
    wgWait0();
    fenceF(o0);
    fenceF(o1);
  }
  __syncwarp();

  half* Ys = reinterpret_cast<half*>(smem + L::QGS) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et]));
    const float2 b = __half22float2(asH2(gb[et]));
    const float* op = (et < 4) ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    const int ex = epilogueSwizzleCol(e, g);
    *reinterpret_cast<half2*>(Ys + g * D + ex) =
        __floats2half2_rn(clampHalf((op[0] * inv0) * fastSigm(a.x)),
                          clampHalf((op[1] * inv0) * fastSigm(a.y)));
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) =
        __floats2half2_rn(clampHalf((op[2] * inv1) * fastSigm(b.x)),
                          clampHalf((op[3] * inv1) * fastSigm(b.y)));
  }
  __syncwarp();

#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    const int uu = kk * 32 + lane;
    const int r = uu / 6, c = (uu - r * 6) * 8;
    const int i = q0 + warp * 16 + r;
    if (i < n) {
      *reinterpret_cast<uint4*>(p.out + ((size_t)smp * (size_t)n + (size_t)i) * (size_t)Wd + (size_t)h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * D + epilogueSwizzleCol(c, r));
    }
  }
#else
  (void)p;
#endif
}

// ============================================================================
// Form 2 (R=2): BQ=128, BK=64, 384 threads (setmaxnreg 24/104 within 384*80 CTA pool), NST=3, MB=2
// Two 64-query consumer WGs share K and V TMA tiles (halving K/V traffic).
// Grid: dim3(samples, ceil(QT/2), heads) -- sample fastest for L2 bias16 reuse.
// ============================================================================
#if LF_BE2_DENSE90_DEV
__global__ void __launch_bounds__(LayR2::THREADS, 2)
tokAttn90R2K(const __grid_constant__ Params p)
#else
__global__ void tokAttn90R2K(const __grid_constant__ Params p)
#endif
{
#if LF_BE2_DENSE90_DEV
  using L = LayR2;
  constexpr int R = L::R;
  constexpr int NST = L::NST;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* vFull = full + NST;
  uint64_t* empty = vFull + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;

  const int tid = threadIdx.x;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int lane = tid & 31;
  const int n = p.T;
  const int tiles = (n + BK - 1) / BK;
  const int Wd = p.heads * D;
  const int smp = (int)blockIdx.x;
  const int qg0 = 2 * (int)blockIdx.y;
  const int h = (int)blockIdx.z;
  const bool live1 = (qg0 + 1) * BQ < n;
  const int nWg = live1 ? 2 : 1;
  const uint32_t bkBytes = (p.hasBias ? (uint32_t)(nWg * BIAS_B) : 0u) + (uint32_t)KV_B;
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n"
                 :: "l"(&p.mg), "l"(&p.mq48));
    if (p.hasBias) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mb));
    }
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      barInit(full + s, 1u);
      barInit(vFull + s, 1u);
      barInit(empty + s, (uint32_t)(4 * nWg));
    }
    barInit(qFull + 0, 1u);
    barInit(qFull + 1, 1u);
    barInit(qEmpty, (uint32_t)(4 * nWg));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  // ---- Producer warpgroup (wg == 2, 128 threads, setmaxnreg.dec 24) ----
  if (wg == R) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (((tid >> 5) & 3) != 0) return;
    if (lane == 0) {
      barExpect(qFull + 0, (uint32_t)(nWg * KV_B));
      tma3(su(smem) + L::QGS, &p.mg, qFull + 0, h * D, qg0 * BQ, smp);
      if (live1) {
        tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull + 0, h * D, (qg0 + 1) * BQ, smp);
      }
    }
    __syncwarp();
    uint32_t u = 0u, ph = 0u;
    int s = 0;
    bool gateIssued = false;
    for (int t = 0; t < tiles; ++t) {
      const uint64_t liveMask = loadTileLiveMask(p.keyMask, t * BK, n, lane);
      if (liveMask == 0ull) continue;
      if (lane == 0) {
        if (u >= (uint32_t)NST) barWait(empty + s, ph ^ 1u);
        const uint32_t st = su(smem) + (uint32_t)s * L::STAGE;
        barExpect(full + s, bkBytes);
        if (p.hasBias) {
          tma3(st, &p.mb, full + s, t * BK, qg0 * BQ, h);
          if (live1) {
            tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
          }
        }
        tma3(st + R * BIAS_B, &p.mq48, full + s, Wd + h * D, t * BK, smp);
        barExpect(vFull + s, (uint32_t)KV_B);
        tma3(st + R * BIAS_B + KV_B128, &p.mq48, vFull + s, 2 * Wd + h * D, t * BK, smp);
        if (u == (uint32_t)(NST - 1)) {
          barWait(qEmpty, 0u);
          barExpect(qFull + 1, (uint32_t)(nWg * KV_B));
          tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ, smp);
          if (live1) {
            tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, smp);
          }
          gateIssued = true;
        }
      }
      __syncwarp();
      ++u;
      if (++s == NST) { s = 0; ph ^= 1u; }
    }
    if (lane == 0 && !gateIssued) {
      barWait(qEmpty, 0u);
      barExpect(qFull + 1, (uint32_t)(nWg * KV_B));
      tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ, smp);
      if (live1) {
        tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, smp);
      }
    }
    return;
  }

  // Tail Q-group when QT is odd: wg == 1 releases registers and exits cleanly.
  if (wg == 1 && !live1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    return;
  }

  // ---- Active consumer warpgroup(s) (wg in {0, 1}, setmaxnreg.inc 104 within 384*80 CTA pool) ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4)
                     : make_float2(0.f, 0.f);
  }

  const float qs = p.scale;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int bkb = lane >> 4;
  const int q0 = (qg0 + wg) * BQ;
  const uint32_t bOff[4] = {
    biasSwizzleByteOffset(brow, 0, bkb),
    biasSwizzleByteOffset(brow, 2, bkb),
    biasSwizzleByteOffset(brow, 4, bkb),
    biasSwizzleByteOffset(brow, 6, bkb),
  };
  const uint64_t kDesc0 = desc128Tok(su(smem) + (uint32_t)(R * BIAS_B));
  const uint64_t vDesc0 = desc128Tok(su(smem) + (uint32_t)(R * BIAS_B + KV_B128));

  barWait(qFull + 0, 0u);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2(clampHalf((f.x + qb.x) * qs), clampHalf((f.y + qb.y) * qs));
    };
    qa[ks][0] = sc2(r4[0], qb0);
    qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1);
    qa[ks][3] = sc2(r4[3], qb1);
  }
  readsDone();
  if (lane == 0) barArrive(qEmpty);

  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  float mx0 = -INFINITY, mx1 = -INFINITY;

  int s = 0;
  uint32_t ph = 0u;
  bool firstTile = true;
  for (int t = 0; t < tiles; ++t) {
    const uint64_t liveMask = loadTileLiveMask(p.keyMask, t * BK, n, lane);
    if (liveMask == 0ull) continue;

    barWait(full + s, ph);
    const uint32_t stOff = (uint32_t)s * (uint32_t)L::STAGE;
    const uint32_t bS = su(smem) + stOff + (uint32_t)(wg * BIAS_B);

    float S[32];
    if (p.hasBias) {
#pragma unroll
      for (int nb = 0; nb < 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + bOff[nb >> 1]);
        const float2 f0 = __half22float2(asH2(r4[0]));
        const float2 f1 = __half22float2(asH2(r4[1]));
        const float2 f2 = __half22float2(asH2(r4[2]));
        const float2 f3 = __half22float2(asH2(r4[3]));
        S[4 * nb + 0] = f0.x;       S[4 * nb + 1] = f0.y;
        S[4 * nb + 2] = f1.x;       S[4 * nb + 3] = f1.y;
        S[4 * (nb + 1) + 0] = f2.x; S[4 * (nb + 1) + 1] = f2.y;
        S[4 * (nb + 1) + 2] = f3.x; S[4 * (nb + 1) + 3] = f3.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) S[i] = 0.f;
    }
    fenceF(S);
    wgFence();
    const uint64_t dk = kDesc0 + (uint64_t)(stOff >> 4);
    mmaS_F(S, qa[0], dk);
    mmaS_F(S, qa[1], dk + 2ull);
    mmaS_F(S, qa[2], dk + 4ull);
    wgCommit();
    wgWait0();
    fenceF(S);

    uint32_t P[16];
    maskSoftmaxToP(S, P, liveMask, tig, firstTile, mx0, mx1, o0, o1, l0, l1);
    firstTile = false;

    barWait(vFull + s, ph);
    if (liveMask != ~0ull) {
      if (wg == 0) {
        zeroMaskedVRowsWG0(smem + stOff + R * BIAS_B + KV_B128, liveMask, tid);
      }
      if (live1) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
      } else {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
      }
    }

    const uint64_t dv = vDesc0 + (uint64_t)(stOff >> 4);
    issuePVAndSumL(P, dv, o0, o1, l0, l1);
    wgWait0();
    fenceF(o0);
    fenceF(o1);
    readsDone();
    if (lane == 0) barArrive(empty + s);

    if (++s == NST) { s = 0; ph ^= 1u; }
  }

  l0 += __shfl_xor_sync(~0u, l0, 1);
  l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1);
  l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = !(l0 <= 0.f) ? (1.f / l0) : 0.f;
  const float inv1 = !(l1 <= 0.f) ? (1.f / l1) : 0.f;

  uint32_t ga[6], gb[6];
  barWait(qFull + 1, 0u);
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks]     = r4[0];
    gb[2 * ks]     = r4[1];
    ga[2 * ks + 1] = r4[2];
    gb[2 * ks + 1] = r4[3];
  }
  __syncwarp();

  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et]));
    const float2 b = __half22float2(asH2(gb[et]));
    const float* op = (et < 4) ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    const int ex = epilogueSwizzleCol(e, g);
    *reinterpret_cast<half2*>(Ys + g * D + ex) =
        __floats2half2_rn(clampHalf((op[0] * inv0) * fastSigm(a.x)),
                          clampHalf((op[1] * inv0) * fastSigm(a.y)));
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) =
        __floats2half2_rn(clampHalf((op[2] * inv1) * fastSigm(b.x)),
                          clampHalf((op[3] * inv1) * fastSigm(b.y)));
  }
  __syncwarp();

#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    const int uu = kk * 32 + lane;
    const int r = uu / 6, c = (uu - r * 6) * 8;
    const int i = q0 + warp * 16 + r;
    if (i < n) {
      *reinterpret_cast<uint4*>(p.out + ((size_t)smp * (size_t)n + (size_t)i) * (size_t)Wd + (size_t)h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * D + epilogueSwizzleCol(c, r));
    }
  }
#else
  (void)p;
#endif
}

// ============================================================================
// Host setup, TMA encoding, CUDA-graph-capture safety, and dispatch tracing
// ============================================================================

using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                 const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion,
                                 CUtensorMapFloatOOBfill);

TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<TmaEncodeFn>(p);
  }();
  return fn;
}

bool encodeMap3(CUtensorMap& m, CUtensorMapDataType dt, const void* ptr,
                std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                std::array<uint32_t, 3> box, CUtensorMapSwizzle sw,
                CUtensorMapL2promotion l2p) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn) return false;
  const cuuint64_t cDims[3] = { (cuuint64_t)dims[0], (cuuint64_t)dims[1], (cuuint64_t)dims[2] };
  const cuuint64_t cStrides[2] = { (cuuint64_t)strides[0], (cuuint64_t)strides[1] };
  const cuuint32_t cBox[3] = { (cuuint32_t)box[0], (cuuint32_t)box[1], (cuuint32_t)box[2] };
  const cuuint32_t es[3] = { 1u, 1u, 1u };
  const CUresult r = fn(&m, dt, 3u, const_cast<void*>(ptr), cDims, cStrides,
                        cBox, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

constexpr uint8_t BIT_INIT = 1u << 0;
constexpr uint8_t BIT_R1   = 1u << 1;
constexpr uint8_t BIT_R2   = 1u << 2;

struct DeviceInfo {
  std::atomic<uint8_t> mask{0u};
  std::atomic<int> sms{0};
};
DeviceInfo gDevInfo[64];

bool streamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  const cudaError_t e = cudaStreamIsCapturing(stream, &st);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return st != cudaStreamCaptureStatusNone;
}

template <class K>
bool probeAndSetSmem(K fn, size_t smemBytes, int maxOptin) {
  if (maxOptin < 0 || (size_t)maxOptin < smemBytes) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (a.numRegs <= 4 || a.binaryVersion != 90) return false;
  if ((size_t)maxOptin < smemBytes + a.sharedSizeBytes) return false;
  if ((size_t)a.maxDynamicSharedSizeBytes < smemBytes) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

uint8_t initDeviceMask(int& smsOut, bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    smsOut = 0;
    return 0u;
  }
  uint8_t m = gDevInfo[dev].mask.load(std::memory_order_acquire);
  if (m & BIT_INIT) {
    smsOut = gDevInfo[dev].sms.load(std::memory_order_relaxed);
    return m;
  }
  // Never call cudaFuncSetAttribute / driver probes for the first time during CUDA graph capture.
  if (capturing) {
    smsOut = 0;
    return 0u;
  }

  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  m = gDevInfo[dev].mask.load(std::memory_order_relaxed);
  if (m & BIT_INIT) {
    smsOut = gDevInfo[dev].sms.load(std::memory_order_relaxed);
    return m;
  }

  uint8_t bits = BIT_INIT;
  int major = 0, minor = 0, sms = 0, maxOptin = 0;
  const bool attrsOk =
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess;
  if (!attrsOk) {
    (void)cudaGetLastError();
    gDevInfo[dev].sms.store(0, std::memory_order_relaxed);
    gDevInfo[dev].mask.store(bits, std::memory_order_release);
    smsOut = 0;
    return bits;
  }
  gDevInfo[dev].sms.store(sms, std::memory_order_relaxed);
  smsOut = sms;

  // Strictly Hopper sm_90a (compute capability 9.0 + sm_90a probe + TMA encoder).
  if (major == 9 && minor == 0 && resolveTmaEncoder() != nullptr) {
    cudaFuncAttributes pa{};
    if (cudaFuncGetAttributes(&pa, tokAttn90ProbeK) == cudaSuccess &&
        pa.maxThreadsPerBlock == 32 && pa.binaryVersion == 90) {
      if (probeAndSetSmem(tokAttn90R1K, (size_t)LayR1::BYTES, maxOptin)) bits |= BIT_R1;
      if (probeAndSetSmem(tokAttn90R2K, (size_t)LayR2::BYTES, maxOptin)) bits |= BIT_R2;
    } else {
      (void)cudaGetLastError();
    }
  }
  gDevInfo[dev].mask.store(bits, std::memory_order_release);
  return bits;
}

bool traceEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("BE2_DENSE90_TRACE");
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }();
  return on;
}

int envFormOverride() {
  static const int ov = [] {
    const char* v = std::getenv("BE2_DENSE90_FORM");
    if (!v || v[0] == '\0') return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    return 0;
  }();
  return ov;
}

std::mutex gTraceMu;
TraceStats gTrace{};

struct TraceExitPrinter {
  ~TraceExitPrinter() {
    if (!traceEnabled()) return;
    std::lock_guard<std::mutex> lock(gTraceMu);
    if (gTrace.dispatches == 0) return;
    std::fprintf(stderr,
                 "[be2_dense90] summary dispatches=%llu r1=%llu r2=%llu last_form=R%d T=%d S=%d H=%d D=%d\n",
                 (unsigned long long)gTrace.dispatches,
                 (unsigned long long)gTrace.r1Dispatches,
                 (unsigned long long)gTrace.r2Dispatches,
                 gTrace.lastForm, gTrace.lastT, gTrace.lastS, gTrace.lastH, D);
  }
};

void recordDispatch(int form, int T, int S, int H) {
  static TraceExitPrinter printer;
  (void)printer;
  std::lock_guard<std::mutex> lock(gTraceMu);
  const bool changed = (gTrace.dispatches == 0) ||
                       (gTrace.lastForm != form) ||
                       (gTrace.lastT != T) ||
                       (gTrace.lastS != S) ||
                       (gTrace.lastH != H);
  ++gTrace.dispatches;
  if (form == 1) ++gTrace.r1Dispatches;
  else ++gTrace.r2Dispatches;
  gTrace.lastForm = form;
  gTrace.lastT = T;
  gTrace.lastS = S;
  gTrace.lastH = H;
  if (traceEnabled() && changed) {
    std::fprintf(stderr,
                 "[be2_dense90] dispatch #%llu form=R%d T=%d S=%d H=%d D=%d\n",
                 (unsigned long long)gTrace.dispatches, form, T, S, H, D);
  }
}

}  // namespace

bool enabled() {
  static const bool on = [] {
    const char* v = std::getenv("BE2_DENSE90");
    return !v || v[0] == '\0' || std::strcmp(v, "0") != 0;
  }();
  return on;
}

bool ready(bool capturing) {
  if (!enabled()) return false;
  int sms = 0;
  const uint8_t m = initDeviceMask(sms, capturing);
  return (m & (BIT_R1 | BIT_R2)) != 0u;
}

TraceStats traceStats() {
  std::lock_guard<std::mutex> lock(gTraceMu);
  return gTrace;
}

void resetTraceStats() {
  std::lock_guard<std::mutex> lock(gTraceMu);
  gTrace = TraceStats{};
}

bool launchToken48(const half* qkvg, const float* qBias, const half* bias16, int biasStride,
                   const int* keyMask, half* out, int T, int H, int S, bool capturing,
                   cudaStream_t stream, int formOverride) {
  if (!enabled()) return false;
  if (!qkvg || !out) return false;
  if (T <= 0 || H <= 0 || H > 65535 || S <= 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)out) & 15u) != 0u) return false;
  if (qBias && (((uintptr_t)qBias) & 7u) != 0u) return false;
  if (bias16) {
    if (biasStride < T || (biasStride & 7) != 0) return false;
    if ((((uintptr_t)bias16) & 15u) != 0u) return false;
  }

  const bool isCap = capturing || streamIsCapturing(stream);
  int sms = 0;
  const uint8_t mask = initDeviceMask(sms, isCap);
  if ((mask & (BIT_R1 | BIT_R2)) == 0u) return false;

  const int ov = (formOverride != 0) ? formOverride : envFormOverride();
  int form = selectForm(T, H, S, sms, ov);
  if (form == 2 && !(mask & BIT_R2)) form = 1;
  if (form == 1 && !(mask & BIT_R1)) form = (mask & BIT_R2) ? 2 : 0;
  if (form == 0) return false;

  const int qt = (T + BQ - 1) / BQ;
  const int qGroups = (form == 2) ? ((qt + 1) / 2) : qt;
  if (qGroups <= 0 || qGroups > 65535) return false;

  const uint64_t W = (uint64_t)H * (uint64_t)D;
  const uint64_t pitch = 4ull * W;
  const std::array<uint64_t, 3> qkvDims = { pitch, (uint64_t)T, (uint64_t)S };
  const std::array<uint64_t, 2> qkvStrides = { pitch * 2ull, (uint64_t)T * pitch * 2ull };
  const CUtensorMapL2promotion l2p = (T <= 1024) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                 : CU_TENSOR_MAP_L2_PROMOTION_NONE;

  Params p{};
  if (!encodeMap3(p.mq48, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, qkvDims, qkvStrides,
                  { (uint32_t)D, (uint32_t)BK, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, l2p)) {
    return false;
  }
  if (!encodeMap3(p.mg, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, qkvDims, qkvStrides,
                  { (uint32_t)D, (uint32_t)BQ, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p)) {
    return false;
  }
  if (bias16) {
    const std::array<uint64_t, 3> bDims = { (uint64_t)biasStride, (uint64_t)T, (uint64_t)H };
    const std::array<uint64_t, 2> bStrides = { (uint64_t)biasStride * 2ull,
                                               (uint64_t)T * (uint64_t)biasStride * 2ull };
    if (!encodeMap3(p.mb, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias16, bDims, bStrides,
                    { (uint32_t)BK, (uint32_t)BQ, 1u }, CU_TENSOR_MAP_SWIZZLE_128B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
      return false;
    }
    p.hasBias = 1;
  } else {
    p.hasBias = 0;
  }
  p.out = out;
  p.qBias = qBias;
  p.keyMask = keyMask;
  p.T = T;
  p.heads = H;
  p.samples = S;
  p.scale = (1.f / std::sqrt(48.f)) * LOG2E_F;
  p.pad0 = 0;

  // L2-friendly grid order: sample fastest so all S samples share bias16 in L2.
  const dim3 grid((unsigned)S, (unsigned)qGroups, (unsigned)H);
  if (form == 2) {
    tokAttn90R2K<<<grid, LayR2::THREADS, (size_t)LayR2::BYTES, stream>>>(p);
  } else {
    tokAttn90R1K<<<grid, LayR1::THREADS, (size_t)LayR1::BYTES, stream>>>(p);
  }
  recordDispatch(form, T, S, H);
  return true;
}

}  // namespace be2_tok90
#endif
