// triin16_reg80_tu.cu - Standalone sm_80 translation unit for exact 16-bit register-fused
// Triangle Multiplication Input (triIn16RegFused80K<384, 448, 512>).
//
// Strictly guarded on __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890 so sm_75, sm_89, sm_90a,
// sm_100, and sm_120a compile cleanly as tiny stubs (0 B spills, <= 4 regs) rejected by ready().
// All __global__ template arguments spell explicit concrete types (CUDA 12.8 cudafe++ safe).
#include "triin16_reg80.h"
#if LF_TRIIN16_REG80
#include "pair16.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace triin16_reg80 {
namespace {

enum : size_t {
  STAGE64_32_BYTES = 4096,  // 64 cols * 32 k * 2 B
  EPI4K_BYTES      = 4096   // 4 warps * 2(a,b) * 16 ch * 16 rows * 2 B
};

template <int C, int STAGES, bool REUSE_EPI>
__host__ __device__ constexpr size_t kernelSmem() {
  constexpr size_t xs1 = (size_t)64 * (size_t)C * sizeof(half);
  constexpr size_t sb  = (size_t)STAGES * STAGE64_32_BYTES;
  constexpr size_t epi = REUSE_EPI ? (size_t)0u : (size_t)EPI4K_BYTES;
  return xs1 + sb + epi;
}

static_assert(kernelSmem<384, 4, false>() == smemBytes(384), "C=384 SMEM mismatch");
static_assert(kernelSmem<448, 4, false>() == smemBytes(448), "C=448 SMEM mismatch");
static_assert(kernelSmem<512, 4, true>()  == smemBytes(512), "C=512 SMEM mismatch");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890

__device__ __forceinline__ int perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

__device__ __forceinline__ uint32_t smAddr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Matches common.cuh sigmH (tanh.approx.f32 preserves NaN propagation).
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

#if LF_PAIR_FP16
__device__ __forceinline__ float2 ld2fPair(const half* p) {
  return __half22float2(*reinterpret_cast<const half2*>(p));
}
#else
__device__ __forceinline__ float2 ld2fPair(const __nv_bfloat16* p) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
#endif

// 64-byte row swizzle (32 halves/row, 8-half = 16 B chunks): conflict-free for cp.async.cg and ldsm4.
__device__ __forceinline__ int sw32(int row, int c8) {
  return row * 32 + (c8 ^ (((row >> 1) & 3) << 3));
}

struct GridRow0 { unsigned i0, j0; };

__device__ __forceinline__ GridRow0 makeGridRow0(size_t row0, unsigned np) {
  const unsigned u = (unsigned)row0, i = u / np;
  return {i, u - i * np};
}

__device__ __forceinline__ void gridRowIJ(GridRow0 g, unsigned off, unsigned np, unsigned& oi, unsigned& oj) {
  unsigned j = g.j0 + off, i = g.i0;
  if (np >= 128u) {
    if (j >= np) { j -= np; ++i; }
  } else {
    const unsigned w = j / np;
    i += w; j -= w * np;
  }
  oi = i; oj = j;
}

// Exact 2-pass FP32 LN of 16 warp rows into swizzled [KC32][16][32] half at myX (16*C*2 B).
// The row mapping returns ~0 for padding, whose normalized value is the offset.
template <int C, class PairT, class RowFn>
__device__ __forceinline__ void lnWarp16Pair(const PairT* __restrict__ pair,
                                             const float* __restrict__ sc,
                                             const float* __restrict__ of,
                                             half* __restrict__ myX,
                                             int lane, RowFn rowFn) {
  if constexpr (C % 256 == 0) {
    constexpr int V8 = C / 256;
    constexpr int B = 2;
    float sv[V8 * 8], ov[V8 * 8];
#pragma unroll
    for (int it = 0; it < V8; ++it) {
      const int ch = (lane + 32 * it) * 8, b = it * 8;
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch + 4));
      sv[b + 0] = s0.x; sv[b + 1] = s0.y; sv[b + 2] = s0.z; sv[b + 3] = s0.w;
      sv[b + 4] = s1.x; sv[b + 5] = s1.y; sv[b + 6] = s1.z; sv[b + 7] = s1.w;
      ov[b + 0] = o0.x; ov[b + 1] = o0.y; ov[b + 2] = o0.z; ov[b + 3] = o0.w;
      ov[b + 4] = o1.x; ov[b + 5] = o1.y; ov[b + 6] = o1.z; ov[b + 7] = o1.w;
    }
#pragma unroll 1
    for (int rr = 0; rr < 16; rr += B) {
      uint4 w[B][V8];
      bool real[B];
#pragma unroll
      for (int bi = 0; bi < B; ++bi) {
        const size_t sr = rowFn(rr + bi);
        real[bi] = (sr != ~(size_t)0);
        const PairT* xp = pair + (real[bi] ? sr * (size_t)C : 0);
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          w[bi][it] = real[bi] ? __ldg(reinterpret_cast<const uint4*>(xp + (lane + 32 * it) * 8))
                               : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int bi = 0; bi < B; ++bi) {
        const int rl = rr + bi;
        float v[V8 * 8], s = 0.f;
        if (real[bi]) {
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const PairT* h = reinterpret_cast<const PairT*>(&w[bi][it]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = ld2fPair(h + 2 * e);
              v[it * 8 + 2 * e]     = f.x;
              v[it * 8 + 2 * e + 1] = f.y;
              s += f.x + f.y;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < V8 * 8; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / (float)C);
        float qd = 0.f;
#pragma unroll
        for (int k = 0; k < V8 * 8; ++k) { const float d = v[k] - mean; qd += d * d; }
        for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
        const bool finMean = ((__float_as_uint(mean) & 0x7f800000u) < 0x7f800000u);
        const float inv = (qd == 0.f && finMean) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          const int ch = (lane + 32 * it) * 8, b = it * 8;
          uint4 o4;
          half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            oh[e] = __floats2half2_rn(
                __fmaf_rn((v[b + 2 * e]     - mean) * inv, sv[b + 2 * e],     ov[b + 2 * e]),
                __fmaf_rn((v[b + 2 * e + 1] - mean) * inv, sv[b + 2 * e + 1], ov[b + 2 * e + 1]));
          }
          const int kc = ch >> 5, c8 = ch & 24;
          *reinterpret_cast<uint4*>(myX + (size_t)kc * 512 + sw32(rl, c8)) = o4;
        }
      }
    }
  } else {
    // Keep the same lane grouping and sum order as the unfused producers.
    // lnPlaneK<384> adds pairs from three 4-wide loads. lnPlaneRectK<448>
    // sums each 8-wide load separately. Only 24 lanes have a second load.
    static_assert(C == 384 || C == 448);
    constexpr int V = C == 384 ? 4 : 8, N = C / V, I = (N + 31) / 32;
    using Vec = std::conditional_t<V == 4, uint2, uint4>;
#pragma unroll 1
    for (int rl = 0; rl < 16; ++rl) {
      const size_t sr = rowFn(rl);
      const bool real = sr != ~(size_t)0;
      float v[I][V] = {}, s = 0.f;
#pragma unroll
      for (int it = 0; it < I; ++it) {
        const int chunk = lane + 32 * it;
        if (real && chunk < N) {
          const Vec w = __ldg(reinterpret_cast<const Vec*>(pair + sr * C) + chunk);
          const PairT* h = reinterpret_cast<const PairT*>(&w);
          float part = 0.f;
#pragma unroll
          for (int e = 0; e < V; e += 2) {
            const float2 f = ld2fPair(h + e);
            v[it][e] = f.x; v[it][e + 1] = f.y;
            if constexpr (C == 384) s += f.x + f.y;
            else part += f.x + f.y;
          }
          if constexpr (C == 448) s += part;
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = C == 448 ? __fdiv_rn(s, (float)C) : s / (float)C;
      float qd = 0.f;
#pragma unroll
      for (int it = 0; it < I; ++it) {
        if (lane + 32 * it < N) {
#pragma unroll
          for (int e = 0; e < V; ++e) {
            const float d = v[it][e] - mean;
            qd += d * d;
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (C == 448 && qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd / (float)C + 1e-5f);
#pragma unroll
      for (int it = 0; it < I; ++it) {
        const int ch = (lane + 32 * it) * V;
        if (ch < C) {
          Vec packed;
          half2* dst = reinterpret_cast<half2*>(&packed);
#pragma unroll
          for (int e = 0; e < V; e += 4) {
            const float4 scale = __ldg(reinterpret_cast<const float4*>(sc + ch + e));
            const float4 bias = __ldg(reinterpret_cast<const float4*>(of + ch + e));
            auto norm = [&](float x, float a, float b) {
              const float z = (x - mean) * inv;
              if constexpr (C == 448) return real ? fmaf(z, a, b) : b;
              else return z * a + b;
            };
            dst[e / 2] = __floats2half2_rn(norm(v[it][e], scale.x, bias.x), norm(v[it][e + 1], scale.y, bias.y));
            dst[e / 2 + 1] = __floats2half2_rn(norm(v[it][e + 2], scale.z, bias.z),
                                               norm(v[it][e + 3], scale.w, bias.w));
          }
          *reinterpret_cast<Vec*>(myX + (size_t)(ch >> 5) * 512 + sw32(rl, ch & 31)) = packed;
        }
      }
    }
  }
}

#endif  // __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890

// Packs Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> [NT64][KC32][64 cols][32 k] half (exact 5*C^2 halves).
//   - t in [0, C/16): cl 0..31 = Wp[k, t*32 + cl], cl 32..63 = Wgate[k, t*32 + (cl - 32)]
//   - t in [C/16, 5*C/64): cl 0..63 = Wgl[k, (t - C/16)*64 + perm32(cl)] (zero-SMEM uint4 t2 epilogue)
template <int C>
__global__ void packTriIn16Reg80K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                                  const half* __restrict__ Wgl, half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int KC32 = C / 32, NAB64 = C / 16, NT64 = NAB64 + C / 64;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)NT64 * (size_t)C * 64;
  if (e >= tot) return;
  const int kl = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int cl = (int)(r1 & 63);
  const size_t r2 = r1 >> 6;
  const int kc = (int)(r2 % (size_t)KC32);
  const int t  = (int)(r2 / (size_t)KC32);
  const int k  = kc * 32 + kl;
  half v;
  if (t < NAB64) {
    const int srcCol = t * 32 + (cl & 31);
    v = ((cl & 32) ? Wgate : Wp)[(size_t)k * (size_t)(2 * C) + (size_t)srcCol];
  } else {
    const int srcCol = (t - NAB64) * 64 + perm32(cl);
    v = Wgl[(size_t)k * (size_t)C + (size_t)srcCol];
  }
  out[e] = v;
#else
  (void)Wp; (void)Wgate; (void)Wgl; (void)out;
  __trap();
#endif
}

// 4-warp BM=128 BN=64 BK=32 ST=4 Hybrid Reg+SMEM HMMA.16816.F32 fused Triangle Input:
//   - C=384, 448: REUSE_EPI=false (V1: continuous cross-tile cp.async ring, 4 KB dedicated epi, 0 epi BAR)
//   - C=512:      REUSE_EPI=true  (V3: sB epilogue reuse, ST=4 in 80 KB SMEM -> 2 CTAs/SM on 164 KB sm_80)
template <int C, int STAGES, bool REUSE_EPI>
__global__ void __launch_bounds__(128, 2)
triIn16RegFused80K(
#if LF_PAIR_FP16
                   const half* __restrict__ pair,
#else
                   const __nv_bfloat16* __restrict__ pair,
#endif
                   const float* __restrict__ mask,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const half* __restrict__ packedW,
                   __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
                   half* __restrict__ t2, int n, int np, size_t cs, int products) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  static_assert(C == 384 || C == 448 || C == 512, "C in {384, 448, 512}");
  constexpr int KS = C / 16, KC32 = C / 32;
  constexpr int NAB64 = C / 16, NT2 = C / 64;
  constexpr size_t WARP_X  = (size_t)16 * (size_t)C * sizeof(half);
  constexpr size_t W_OFF   = (size_t)64 * (size_t)C * sizeof(half);
  constexpr size_t ST_B    = STAGE64_32_BYTES;
  constexpr size_t EPI_OFF = REUSE_EPI ? W_OFF : (W_OFF + (size_t)STAGES * ST_B);

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = smAddr(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * (size_t)np;
  const size_t row0 = (size_t)blockIdx.x * 128;
  if (row0 >= pp) return;

  const unsigned nu = (unsigned)n, npu = (unsigned)np;
  const GridRow0 g0 = makeGridRow0(row0, npu);

  auto srcOf = [&](unsigned off) -> size_t {
    if (row0 + (size_t)off >= pp) return ~(size_t)0;
    unsigned iq, jq;
    gridRowIJ(g0, off, npu, iq, jq);
    return (iq < nu && jq < nu) ? ((size_t)iq * nu + jq) : ~(size_t)0;
  };

  // Preload 4 per-thread row masks into registers (0 B SMEM; padding rows strictly 0.f).
  float msk[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const size_t sr0 = srcOf((unsigned)(warp * 32 + mt * 16 + g));
    const size_t sr1 = srcOf((unsigned)(warp * 32 + mt * 16 + g + 8));
    msk[mt][0] = (sr0 != ~(size_t)0) ? (mask ? __ldg(mask + sr0) : 1.f) : 0.f;
    msk[mt][1] = (sr1 != ~(size_t)0) ? (mask ? __ldg(mask + sr1) : 1.f) : 0.f;
  }

  // Phase 1: Fused 2-pass FP32 LN. mt=0 -> register xa[KS][4]; mt=1 -> resident swizzled myX.
  uint32_t xa[KS][4];
  half* myX = reinterpret_cast<half*>(smem + (size_t)warp * WARP_X);
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLd0 = (uint32_t)(sw32(lane & 15, (lane >> 4) * 8) * 2);

  lnWarp16Pair<C>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    return srcOf((unsigned)(warp * 32 + rl));
  });
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < KC32; ++kc) {
    const uint32_t base = myXBase + (uint32_t)(kc * 1024);
    ldsm4(xa[kc * 2],     base + aLd0);
    ldsm4(xa[kc * 2 + 1], base + (aLd0 ^ 32u));
  }
  __syncwarp();
  lnWarp16Pair<C>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    return srcOf((unsigned)(warp * 32 + 16 + rl));
  });
  __syncwarp();

  // Phase 2: BN=64 HMMA.16816.F32 GEMM (3.20 HMMA/LDSM, 0 LDGSTS(A)).
  const uint32_t dB0 = (uint32_t)(sw32(tid >> 2, (tid & 3) * 8) * 2);
  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC8 = ((lane >> 3) & 1) * 8;
  const uint32_t ldB0 = (uint32_t)(sw32(bRow0, bC8) * 2);
  const uint32_t ldB1 = ldB0 ^ 32u;

  const int liveAb = (products + 15) / 16;
  const int totalTiles = liveAb + NT2;
  auto tileOf = [&](int ti) { return (ti < liveAb) ? ti : (NAB64 + (ti - liveAb)); };

  auto runSlice32 = [&](uint32_t stB, int kc32, float (&acc)[2][8][4]) {
    const int ks0 = kc32 * 2, ks1 = kc32 * 2 + 1;
    uint32_t af1_0[4], af1_1[4];
    const uint32_t xSlice = myXBase + (uint32_t)(kc32 * 1024);
    ldsm4(af1_0, xSlice + aLd0);
    ldsm4(af1_1, xSlice + (aLd0 ^ 32u));
    uint32_t bf[2][4];
    ldsm4(bf[0], stB + ldB0);
    ldsm4(bf[1], stB + ldB0 + 1024u);
    auto mmaPair = [&](int ks, int j0, const uint32_t (&breg)[4], const uint32_t (&a1)[4]) {
      mma16816(acc[0][j0],     xa[ks], breg[0], breg[1]);
      mma16816(acc[0][j0 + 1], xa[ks], breg[2], breg[3]);
      mma16816(acc[1][j0],     a1,     breg[0], breg[1]);
      mma16816(acc[1][j0 + 1], a1,     breg[2], breg[3]);
    };
    mmaPair(ks0, 0, bf[0], af1_0);
    ldsm4(bf[0], stB + ldB0 + 2048u);
    mmaPair(ks0, 2, bf[1], af1_0);
    ldsm4(bf[1], stB + ldB0 + 3072u);
    mmaPair(ks0, 4, bf[0], af1_0);
    ldsm4(bf[0], stB + ldB1);
    mmaPair(ks0, 6, bf[1], af1_0);
    ldsm4(bf[1], stB + ldB1 + 1024u);
    mmaPair(ks1, 0, bf[0], af1_1);
    ldsm4(bf[0], stB + ldB1 + 2048u);
    mmaPair(ks1, 2, bf[1], af1_1);
    ldsm4(bf[1], stB + ldB1 + 3072u);
    mmaPair(ks1, 4, bf[0], af1_1);
    mmaPair(ks1, 6, bf[1], af1_1);
  };

  auto emitEpilogue = [&](int ti, int t, float (&acc)[2][8][4]) {
    if (ti < liveAb) {
      __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + EPI_OFF) + (size_t)warp * 512;
      __nv_bfloat16* Tb = Ta + 256;
      const int sChl = lane >> 1, sR8 = (lane & 1) * 8;
      const int chOut = t * 16 + sChl;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const float m0 = msk[mt][0], m1 = msk[mt][1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int chl = j * 4 + tig;
          Ta[chl * 16 + g]     = __float2bfloat16(acc[mt][j][0] * sigmH(acc[mt][j + 4][0]) * m0);
          Tb[chl * 16 + g]     = __float2bfloat16(acc[mt][j][1] * sigmH(acc[mt][j + 4][1]) * m0);
          Ta[chl * 16 + g + 8] = __float2bfloat16(acc[mt][j][2] * sigmH(acc[mt][j + 4][2]) * m1);
          Tb[chl * 16 + g + 8] = __float2bfloat16(acc[mt][j][3] * sigmH(acc[mt][j + 4][3]) * m1);
        }
        __syncwarp();
        const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + sR8);
        if (q < cs && chOut < products) {
          const size_t at = (size_t)chOut * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + sChl * 16 + sR8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + sChl * 16 + sR8);
        }
        if (mt == 0) __syncwarp();
      }
    } else {
      const int cBase = (t - NAB64) * 64;
      const int c0 = cBase + tig * 8, c1 = cBase + 32 + tig * 8;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const size_t qA = row0 + (size_t)(warp * 32 + mt * 16 + g);
        const size_t qB = qA + 8;
        if (qA < pp) {
          uint4 o0, o1;
          half2* h0 = reinterpret_cast<half2*>(&o0);
          half2* h1 = reinterpret_cast<half2*>(&o1);
          h0[0] = __floats2half2_rn(acc[mt][0][0], acc[mt][0][1]);
          h0[1] = __floats2half2_rn(acc[mt][1][0], acc[mt][1][1]);
          h0[2] = __floats2half2_rn(acc[mt][2][0], acc[mt][2][1]);
          h0[3] = __floats2half2_rn(acc[mt][3][0], acc[mt][3][1]);
          h1[0] = __floats2half2_rn(acc[mt][4][0], acc[mt][4][1]);
          h1[1] = __floats2half2_rn(acc[mt][5][0], acc[mt][5][1]);
          h1[2] = __floats2half2_rn(acc[mt][6][0], acc[mt][6][1]);
          h1[3] = __floats2half2_rn(acc[mt][7][0], acc[mt][7][1]);
          *reinterpret_cast<uint4*>(t2 + qA * (size_t)C + c0) = o0;
          *reinterpret_cast<uint4*>(t2 + qA * (size_t)C + c1) = o1;
        }
        if (qB < pp) {
          uint4 o0, o1;
          half2* h0 = reinterpret_cast<half2*>(&o0);
          half2* h1 = reinterpret_cast<half2*>(&o1);
          h0[0] = __floats2half2_rn(acc[mt][0][2], acc[mt][0][3]);
          h0[1] = __floats2half2_rn(acc[mt][1][2], acc[mt][1][3]);
          h0[2] = __floats2half2_rn(acc[mt][2][2], acc[mt][2][3]);
          h0[3] = __floats2half2_rn(acc[mt][3][2], acc[mt][3][3]);
          h1[0] = __floats2half2_rn(acc[mt][4][2], acc[mt][4][3]);
          h1[1] = __floats2half2_rn(acc[mt][5][2], acc[mt][5][3]);
          h1[2] = __floats2half2_rn(acc[mt][6][2], acc[mt][6][3]);
          h1[3] = __floats2half2_rn(acc[mt][7][2], acc[mt][7][3]);
          *reinterpret_cast<uint4*>(t2 + qB * (size_t)C + c0) = o0;
          *reinterpret_cast<uint4*>(t2 + qB * (size_t)C + c1) = o1;
        }
      }
    }
  };

  if constexpr (!REUSE_EPI) {
    // V1 (C=384, 448): continuous cross-tile cp.async ring, 0 epilogue BAR.SYNC.
    auto issuePtr = [&](const half* tilePtr, int kc, int slot, bool ok) {
      const uint32_t dst = smBase + (uint32_t)(W_OFF + (size_t)slot * ST_B) + dB0;
      const half* src = (ok ? tilePtr + (size_t)kc * 2048 : packedW) + tid * 8;
      cp16(dst,         src,        ok);
      cp16(dst + 2048u, src + 1024, ok);
      cpCommit();
    };
    const half* tilePtr0 = (totalTiles > 0) ? (packedW + (size_t)tileOf(0) * (size_t)(64 * C)) : packedW;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issuePtr(tilePtr0, s, s, totalTiles > 0);

    int slotBase = 0;
    for (int ti = 0; ti < totalTiles; ++ti) {
      const int tCur = tileOf(ti);
      const bool hasNext = (ti + 1 < totalTiles);
      const half* curPtr  = packedW + (size_t)tCur * (size_t)(64 * C);
      const half* nextPtr = hasNext ? (packedW + (size_t)tileOf(ti + 1) * (size_t)(64 * C)) : packedW;
      float acc[2][8][4] = {};
#pragma unroll
      for (int kc = 0; kc < KC32; ++kc) {
        cpWait<STAGES - 2>();
        __syncthreads();
        const int pSlot = (slotBase + kc + STAGES - 1) % STAGES;
        if (kc + STAGES - 1 < KC32) {
          issuePtr(curPtr, kc + STAGES - 1, pSlot, true);
        } else {
          issuePtr(nextPtr, kc + STAGES - 1 - KC32, pSlot, hasNext);
        }
        const uint32_t stB = smBase + (uint32_t)(W_OFF + (size_t)((slotBase + kc) % STAGES) * ST_B);
        runSlice32(stB, kc, acc);
      }
      slotBase = (slotBase + KC32) % STAGES;
      emitEpilogue(ti, tCur, acc);
    }
    cpWait<0>();
  } else {
    // V3 (C=512): per-tile ST=4 cp.async with sB reused for Ta/Tb (0 B dedicated epilogue SMEM).
    auto issueStage = [&](int t, int kc, int slot) {
      const uint32_t dst = smBase + (uint32_t)(W_OFF + (size_t)slot * ST_B) + dB0;
      const half* src = packedW + ((size_t)t * KC32 + kc) * 2048 + tid * 8;
      cp16(dst,         src,        true);
      cp16(dst + 2048u, src + 1024, true);
      cpCommit();
    };
    for (int ti = 0; ti < totalTiles; ++ti) {
      const int t = tileOf(ti);
      float acc[2][8][4] = {};
#pragma unroll
      for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KC32) issueStage(t, s, s);
        else cpCommit();
      }
#pragma unroll
      for (int kc = 0; kc < KC32; ++kc) {
        cpWait<STAGES - 2>();
        __syncthreads();
        if (kc + STAGES - 1 < KC32) issueStage(t, kc + STAGES - 1, (kc + STAGES - 1) % STAGES);
        else cpCommit();
        const uint32_t stB = smBase + (uint32_t)(W_OFF + (size_t)(kc % STAGES) * ST_B);
        runSlice32(stB, kc, acc);
      }
      cpWait<0>();
      if (ti < liveAb) __syncthreads();
      emitEpilogue(ti, t, acc);
      if (ti + 1 < totalTiles) __syncthreads();
    }
  }
#else
  (void)pair; (void)mask; (void)sc; (void)of; (void)packedW; (void)a; (void)b; (void)t2;
  (void)n; (void)np; (void)cs; (void)products;
  __trap();
#endif
}

constexpr int MAX_DEVS = 64;
std::atomic<int> gReady[MAX_DEVS][3];
std::mutex gReadyMu;

inline int widthIdx(int C) {
  return (C == 384) ? 0 : (C == 448) ? 1 : (C == 512) ? 2 : -1;
}

template <int C, int STAGES, bool REUSE_EPI>
bool probeOne(int dev, int cc, cudaError_t& status) {
  constexpr size_t smem = kernelSmem<C, STAGES, REUSE_EPI>();
  int maxOptin = 0, maxPerSm = 0;
  status = cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (status != cudaSuccess) return false;
  status = cudaDeviceGetAttribute(&maxPerSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  if (status != cudaSuccess) return false;
  if ((size_t)maxOptin < smem || (size_t)maxPerSm < (size_t)2 * (smem + (size_t)1024u)) return false;

  auto okKernel = [cc, &status](const void* fn) -> bool {
    cudaFuncAttributes a{};
    status = cudaFuncGetAttributes(&a, fn);
    if (status != cudaSuccess) return false;
    return a.ptxVersion >= 80 && a.ptxVersion < 89 &&
           a.binaryVersion >= 80 && a.binaryVersion <= cc &&
           a.numRegs > 4;
  };
  const void* packFn = reinterpret_cast<const void*>(packTriIn16Reg80K<C>);
  const void* fuseFn = reinterpret_cast<const void*>(triIn16RegFused80K<C, STAGES, REUSE_EPI>);
  if (!okKernel(packFn) || !okKernel(fuseFn)) return false;
  status = cudaFuncSetAttribute(fuseFn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  return status == cudaSuccess;
}

}  // namespace

cudaError_t ready(int C, int cc, cudaStream_t stream, bool& available) {
  available = false;
  const int wi = widthIdx(C);
  if (wi < 0 || cc < 80 || cc >= 89) return cudaSuccess;
  int dev = -1;
  cudaError_t status = cudaGetDevice(&dev);
  if (status != cudaSuccess) return status;
  if (dev < 0 || dev >= MAX_DEVS) return cudaSuccess;
  auto cached = [&]() {
    const int cur = gReady[dev][wi].load(std::memory_order_acquire);
    available = cur > 0;
    return cur != 0;
  };
  if (cached()) return cudaSuccess;

  // prepareModel warms all eligible widths before capture. Never mutate
  // attributes or publish a negative readiness decision on a capture miss.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  status = cudaStreamIsCapturing(stream, &capture);
  if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone) return status;
  std::lock_guard<std::mutex> lk(gReadyMu);
  if (cached()) return cudaSuccess;
  status = cudaPeekAtLastError();
  if (status != cudaSuccess) return status;
  switch (C) {
    case 384: available = probeOne<384, 4, false>(dev, cc, status); break;
    case 448: available = probeOne<448, 4, false>(dev, cc, status); break;
    case 512: available = probeOne<512, 4, true>(dev, cc, status); break;
    default: break;
  }
  // Mixed-architecture builds may have no usable image. Preserve every
  // other error for the driver, and do not make a transient failure sticky.
  if (status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction) {
    if (cudaPeekAtLastError() == status) (void)cudaGetLastError();
    available = false;
  } else if (status != cudaSuccess) return status;
  gReady[dev][wi].store(available ? 1 : -1, std::memory_order_release);
  return cudaSuccess;
}

void pack(int C, const half* Wp, const half* Wgate, const half* Wgl,
          half* out, cudaStream_t stream) {
  const size_t nel = packedElems(C);
  const unsigned nb = (unsigned)((nel + 255u) / 256u);
  switch (C) {
    case 384: packTriIn16Reg80K<384><<<nb, 256, 0, stream>>>(Wp, Wgate, Wgl, out); break;
    case 448: packTriIn16Reg80K<448><<<nb, 256, 0, stream>>>(Wp, Wgate, Wgl, out); break;
    case 512: packTriIn16Reg80K<512><<<nb, 256, 0, stream>>>(Wp, Wgate, Wgl, out); break;
    default:  break;
  }
}

void launch(int C, const void* pair, const float* mask,
            const float* sc, const float* of, const half* packedW,
            __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
            int n, int np, size_t cs, int products, cudaStream_t stream) {
  const size_t pp = (size_t)np * (size_t)np;
  const unsigned grid = (unsigned)((pp + 127u) / 128u);
#if LF_PAIR_FP16
  const half* pTyped = reinterpret_cast<const half*>(pair);
#else
  const __nv_bfloat16* pTyped = reinterpret_cast<const __nv_bfloat16*>(pair);
#endif
  switch (C) {
    case 384:
      triIn16RegFused80K<384, 4, false><<<grid, 128, kernelSmem<384, 4, false>(), stream>>>(
          pTyped, mask, sc, of, packedW, a, b, t2, n, np, cs, products);
      break;
    case 448:
      triIn16RegFused80K<448, 4, false><<<grid, 128, kernelSmem<448, 4, false>(), stream>>>(
          pTyped, mask, sc, of, packedW, a, b, t2, n, np, cs, products);
      break;
    case 512:
      triIn16RegFused80K<512, 4, true><<<grid, 128, kernelSmem<512, 4, true>(), stream>>>(
          pTyped, mask, sc, of, packedW, a, b, t2, n, np, cs, products);
      break;
    default:
      break;
  }
}

}  // namespace triin16_reg80
#endif  // LF_TRIIN16_REG80
