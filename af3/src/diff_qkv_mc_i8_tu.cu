// diff_qkv_mc_i8_tu.cu - Standalone TU for Evolved Per-Sample Mean-Centered
// Rademacher-Had256 INT8 Diffusion QKVg Projection (LF_DIFF_QKV_MC_I8, sm_80/86/89).
//
// Formal spec: af3/src/bean/diff_qkv_mc_i8.bean (beanc 0.5.3 verified).
// Properties:
//   - Default OFF (LF_DIFF_QKV_MC_I8=0), --approx + --fp8 gated, 0 runtime env vars.
//   - 100% full-compute (zero skipped tokens/channels), S=1 == S=5 exact (per-sample mu_s).
//   - Row-isolated NaN/Inf propagation: non-finite elements excluded from mu_s while setting
//     sX[r] = NAN so exact NaN propagates to row r without poisoning clean rows.
//   - Nonfinite half outputs flag a retry, including overflow on conversion.
//   - ST=4 (64 KB SMEM, 2 CTAs/SM) on sm_80 (164 KB), ST=3 (48 KB SMEM, 2 CTAs/SM) on sm_86/89.

#include "diff_qkv_mc_i8.h"

#include <cmath>
#include <cstdint>
#include <climits>

#ifndef LF_DIFF_QKV_MC_I8_MIN_N
#define LF_DIFF_QKV_MC_I8_MIN_N 256
#endif
// Fewer samples do not pay for the per-sample means: on an L40S one sample costs OpenBind-0's diffusion +16% at 400 tokens and
// +4% at 1,000, five samples save 10% at 1,000.
#ifndef LF_DIFF_QKV_MC_I8_MIN_NS
#define LF_DIFF_QKV_MC_I8_MIN_NS 5
#endif
// An A100 stays on its own kernels: its diffusion was 8 to 14% slower at 400 to 1,400 tokens. (An RTX 3090's was 8% faster at
// 1,334, CuBeans.)
#ifndef LF_DIFF_QKV_MC_I8_SM80
#define LF_DIFF_QKV_MC_I8_SM80 0
#endif

namespace diff_qkv_mc_i8 {

static constexpr int kCIn = 768;

static inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

#if LF_DIFF_QKV_MC_I8

__device__ __host__ constexpr uint32_t rsign_bit(int k) {
  uint32_t x = (uint32_t)k * 0x9e3779b1u ^ 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x & 1u;
}

__device__ __forceinline__ float rsign256(int k) {
  return rsign_bit(k) ? -1.0f : 1.0f;
}

struct RSignTable {
  uint8_t b[96];
  constexpr RSignTable() : b{} {
    for (int g = 0; g < 96; ++g) {
      uint8_t m = 0;
      for (int i = 0; i < 8; ++i) {
        m |= static_cast<uint8_t>(rsign_bit(g * 8 + i) << i);
      }
      b[g] = m;
    }
  }
};
__device__ __constant__ RSignTable kRSignTbl = RSignTable();

__device__ __forceinline__ float apply_sign_bit(float v, uint32_t bit) {
  return __int_as_float(__float_as_int(v) ^ (bit << 31));
}

// Exact 256-point Walsh-Hadamard transform across all 32 warp lanes (8 floats/lane = 256).
// All 32 lanes participate unconditionally (never deadlocks on partial tails!).
__device__ __forceinline__ void had256_32t(float v[8], int lane) {
  // Local 8-point WHT (3 stages)
  #pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
    v[i] = a0 + b0;
    v[i + 2] = a0 - b0;
    v[i + 1] = a1 + b1;
    v[i + 3] = a1 - b1;
  }
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = v[j], b = v[j + 4];
    v[j] = a + b;
    v[j + 4] = a - b;
  }
  // 32-lane warp WHT (5 stages -> 2^8 = 256, scale 1/16 = 0.0625f)
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const bool hi = (lane & off) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, v[i], off);
      v[i] = hi ? (p - v[i]) : (v[i] + p);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] *= 0.0625f;
  }
}

__device__ __forceinline__ int8_t f2s8(float v) {
  int r = __float2int_rn(v);
  r = max(-127, min(127, r));
  return static_cast<int8_t>(r);
}

__device__ __forceinline__ uint32_t pack4_s8(int8_t a, int8_t b, int8_t c, int8_t d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

// Offline weight packer: W_half[768, ldW] (cols 0..N_out) -> RHad256 per-col INT8 [N_out, 768].
// Grid: ((N_out + 7) / 8), Block: 256 (8 warps = 8 output cols/CTA).
__global__ void __launch_bounds__(256)
pack_w_rhad256_i8_k(const half* __restrict__ W_half, int ldW, int N_out,
                    int8_t* __restrict__ W8, float* __restrict__ sW) {
  const int n = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
  const int lane = (int)threadIdx.x & 31;
  const bool valid = (n < N_out);

  float buf[3][8];
  float colMax = 0.0f;
  int nf = 0;

  #pragma unroll
  for (int st = 0; st < 3; ++st) {
    const int k0 = st * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val = valid ? (__half2float(W_half[(size_t)(k0 + i) * (size_t)ldW + (size_t)n]) * rsign256(k0 + i)) : 0.0f;
      if (valid && !isfinite(val)) nf = 1;
      v[i] = val;
    }
    had256_32t(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (valid && !isfinite(v[i])) nf = 1;
      buf[st][i] = v[i];
      colMax = fmaxf(colMax, fabsf(v[i]));
    }
  }

  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    colMax = fmaxf(colMax, __shfl_xor_sync(0xffffffffu, colMax, off));
    nf |= __shfl_xor_sync(0xffffffffu, nf, off);
  }

  if (valid) {
    const float sc  = nf ? NAN : (colMax * (1.0f / 127.0f));
    const float inv = (colMax > 1e-30f && !nf) ? (127.0f / colMax) : 0.0f;
    #pragma unroll
    for (int st = 0; st < 3; ++st) {
      const int k0 = st * 256 + lane * 8;
      uint32_t* dst = reinterpret_cast<uint32_t*>(W8 + (size_t)n * (size_t)kCIn + (size_t)k0);
      dst[0] = pack4_s8(f2s8(buf[st][0] * inv), f2s8(buf[st][1] * inv),
                        f2s8(buf[st][2] * inv), f2s8(buf[st][3] * inv));
      dst[1] = pack4_s8(f2s8(buf[st][4] * inv), f2s8(buf[st][5] * inv),
                        f2s8(buf[st][6] * inv), f2s8(buf[st][7] * inv));
    }
    if (lane == 0) {
      sW[n] = sc;
    }
  }
}

// Kernel 1: Per-sample mean mu[s, 768] (100% independent per sample -> S=1 == S=5 exact).
// Excludes non-finite elements from mu so a NaN in row r never poisons clean rows r' != r
// (row r still gets sX[r] = NAN in quant_x_mc_rhad256_i8_k).
// Grid: (24, ns), Block: 256 (64 row-groups x 4 uint4 chunks = 32 channels/CTA).
__global__ void __launch_bounds__(256)
mean_per_sample_k(const half* __restrict__ X, int nTok, float* __restrict__ muOut) {
  const int cBlk  = (int)blockIdx.x;
  const int s     = (int)blockIdx.y;
  const int tx    = (int)threadIdx.x;
  const int vIdx  = tx & 3;
  const int rGrp  = tx >> 2;
  const int warp  = tx >> 5;
  const int lane  = tx & 31;
  const int cBase = cBlk * 32 + vIdx * 8;
  const half* xS  = X + (size_t)s * (size_t)nTok * (size_t)kCIn;
  const bool vecOk = ((((uintptr_t)X) & 15u) == 0u);

  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int   cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int t = rGrp; t < nTok; t += 64) {
    if (vecOk) {
      const uint4 u = *reinterpret_cast<const uint4*>(xS + (size_t)t * (size_t)kCIn + (size_t)cBase);
      const half2* h2 = reinterpret_cast<const half2*>(&u);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        if (isfinite(f.x)) { sum[2 * j] += f.x; ++cnt[2 * j]; }
        if (isfinite(f.y)) { sum[2 * j + 1] += f.y; ++cnt[2 * j + 1]; }
      }
    } else {
      const half* row = xS + (size_t)t * (size_t)kCIn + (size_t)cBase;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = __half2float(row[i]);
        if (isfinite(v)) { sum[i] += v; ++cnt[i]; }
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
      sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], off);
      cnt[i] += __shfl_xor_sync(0xffffffffu, cnt[i], off);
    }
  }

  __shared__ float smS[8][32];
  __shared__ int   smC[8][32];
  if (lane < 4) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      smS[warp][vIdx * 8 + i] = sum[i];
      smC[warp][vIdx * 8 + i] = cnt[i];
    }
  }
  __syncthreads();

  if (tx < 32) {
    float totS = 0.0f;
    int   totC = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      totS += smS[w][tx];
      totC += smC[w][tx];
    }
    muOut[(size_t)s * (size_t)kCIn + (size_t)(cBlk * 32 + tx)] =
        (totC > 0) ? (totS / (float)totC) : 0.0f;
  }
}

// Kernel 2: Exact FP32 rank-1 common-mode bias bMu[s, n] = sum_k mu[s, k] * W_half[k, n].
// Reads W_half once across up to 5 samples (5x less DRAM traffic, exact S=1 == S=5 order).
// Grid: ((N_out + 15) / 16, (ns + 4) / 5), Block: 256 (32 k-groups x 8 half2 pairs = 16 cols/CTA).
__global__ void __launch_bounds__(256)
mean_bias_gemv_k(const float* __restrict__ mu, const half* __restrict__ W_half,
                 int ldW, int ns, int N_out, float* __restrict__ bMuOut) {
  const int nBlk  = (int)blockIdx.x;
  const int s0    = (int)blockIdx.y * 5;
  const int sCnt  = min(5, ns - s0);
  const int tx    = (int)threadIdx.x;
  const int warp  = tx >> 5;
  const int lane  = tx & 31;
  const int nPair = tx & 7;
  const int kGrp  = tx >> 3;
  const int n0    = nBlk * 16 + nPair * 2;

  __shared__ float smMu[5][kCIn];
  for (int si = 0; si < sCnt; ++si) {
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
      smMu[si][tx + u * 256] = mu[(size_t)(s0 + si) * (size_t)kCIn + (size_t)(tx + u * 256)];
    }
  }
  __syncthreads();

  float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  const bool vec2Ok = ((ldW & 1) == 0) && ((((uintptr_t)W_half) & 3u) == 0u) && (n0 + 1 < N_out);
  const int kStart = kGrp * 24;
  if (vec2Ok) {
    #pragma unroll 4
    for (int k = kStart; k < kStart + 24; ++k) {
      const float2 w = __half22float2(*reinterpret_cast<const half2*>(
          W_half + (size_t)k * (size_t)ldW + (size_t)n0));
      #pragma unroll
      for (int si = 0; si < 5; ++si) {
        if (si < sCnt) {
          const float m = smMu[si][k];
          acc0[si] = fmaf(m, w.x, acc0[si]);
          acc1[si] = fmaf(m, w.y, acc1[si]);
        }
      }
    }
  } else if (n0 < N_out) {
    const bool has1 = (n0 + 1 < N_out);
    for (int k = kStart; k < kStart + 24; ++k) {
      const float w0 = __half2float(W_half[(size_t)k * (size_t)ldW + (size_t)n0]);
      const float w1 = has1 ? __half2float(W_half[(size_t)k * (size_t)ldW + (size_t)(n0 + 1)]) : 0.0f;
      #pragma unroll
      for (int si = 0; si < 5; ++si) {
        if (si < sCnt) {
          const float m = smMu[si][k];
          acc0[si] = fmaf(m, w0, acc0[si]);
          acc1[si] = fmaf(m, w1, acc1[si]);
        }
      }
    }
  }

  #pragma unroll
  for (int si = 0; si < 5; ++si) {
    acc0[si] += __shfl_xor_sync(0xffffffffu, acc0[si], 8);
    acc0[si] += __shfl_xor_sync(0xffffffffu, acc0[si], 16);
    acc1[si] += __shfl_xor_sync(0xffffffffu, acc1[si], 8);
    acc1[si] += __shfl_xor_sync(0xffffffffu, acc1[si], 16);
  }

  __shared__ float smAcc[8][5][16];
  if (lane < 8) {
    #pragma unroll
    for (int si = 0; si < 5; ++si) {
      smAcc[warp][si][nPair * 2]     = acc0[si];
      smAcc[warp][si][nPair * 2 + 1] = acc1[si];
    }
  }
  __syncthreads();

  if (tx < sCnt * 16) {
    const int si   = tx >> 4;
    const int nLoc = tx & 15;
    const int gn   = nBlk * 16 + nLoc;
    if (gn < N_out) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        tot += smAcc[w][si][nLoc];
      }
      bMuOut[(size_t)(s0 + si) * (size_t)N_out + (size_t)gn] = tot;
    }
  }
}

// Kernel 3: Centered RHad256 per-row INT8 activation quantizer (1 warp/row, uint4/float4/uint2).
// Grid: ((nTok + 7) / 8, ns), Block: 256 (8 warps = 8 rows/CTA, zero r/nTok div).
__global__ void __launch_bounds__(256)
quant_x_mc_rhad256_i8_k(const half* __restrict__ X, const float* __restrict__ mu,
                        int nTok, int8_t* __restrict__ X8, float* __restrict__ sX) {
  const int s     = (int)blockIdx.y;
  const int t     = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
  const int lane  = (int)threadIdx.x & 31;
  const bool valid = (t < nTok);
  const int r     = s * nTok + t;
  const bool vecOk = valid && ((((uintptr_t)X) & 15u) == 0u);

  float buf[3][8];
  float rowMax = 0.0f;
  int nf = 0;

  #pragma unroll
  for (int st = 0; st < 3; ++st) {
    const int k0 = st * 256 + lane * 8;
    const uint32_t sMask = kRSignTbl.b[st * 32 + lane];
    float v[8];
    if (vecOk) {
      const uint4 u = *reinterpret_cast<const uint4*>(X + (size_t)r * (size_t)kCIn + (size_t)k0);
      const half2* h2 = reinterpret_cast<const half2*>(&u);
      const float4 m0 = *reinterpret_cast<const float4*>(mu + (size_t)s * (size_t)kCIn + (size_t)k0);
      const float4 m1 = *reinterpret_cast<const float4*>(mu + (size_t)s * (size_t)kCIn + (size_t)(k0 + 4));
      const float mu8[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        const float a = apply_sign_bit(f.x - mu8[2 * j],     (sMask >> (2 * j))     & 1u);
        const float b = apply_sign_bit(f.y - mu8[2 * j + 1], (sMask >> (2 * j + 1)) & 1u);
        if (!isfinite(a) || !isfinite(b)) nf = 1;
        v[2 * j] = a;
        v[2 * j + 1] = b;
      }
    } else if (valid) {
      const half* xr = X + (size_t)r * (size_t)kCIn + (size_t)k0;
      const float* muS = mu + (size_t)s * (size_t)kCIn + (size_t)k0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = apply_sign_bit(__half2float(xr[i]) - muS[i], (sMask >> i) & 1u);
        if (!isfinite(a)) nf = 1;
        v[i] = a;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = 0.0f;
      }
    }

    had256_32t(v, lane);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (valid && !isfinite(v[i])) nf = 1;
      buf[st][i] = v[i];
      rowMax = fmaxf(rowMax, fabsf(v[i]));
    }
  }

  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    rowMax = fmaxf(rowMax, __shfl_xor_sync(0xffffffffu, rowMax, off));
    nf |= __shfl_xor_sync(0xffffffffu, nf, off);
  }

  if (valid) {
    const float sc  = nf ? NAN : (rowMax * (1.0f / 127.0f));
    const float inv = (rowMax > 1e-30f && !nf) ? (127.0f / rowMax) : 0.0f;
    #pragma unroll
    for (int st = 0; st < 3; ++st) {
      const int k0 = st * 256 + lane * 8;
      const uint2 packed = make_uint2(
          pack4_s8(f2s8(buf[st][0] * inv), f2s8(buf[st][1] * inv),
                   f2s8(buf[st][2] * inv), f2s8(buf[st][3] * inv)),
          pack4_s8(f2s8(buf[st][4] * inv), f2s8(buf[st][5] * inv),
                   f2s8(buf[st][6] * inv), f2s8(buf[st][7] * inv)));
      *reinterpret_cast<uint2*>(X8 + (size_t)r * (size_t)kCIn + (size_t)k0) = packed;
    }
    if (lane == 0) {
      sX[r] = sc;
    }
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cpAsync16(void* smemPtr, const void* globPtr, bool pred) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smemPtr));
  if (pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(globPtr) : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(addr), "l"(globPtr) : "memory");
  }
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma_s8_16832(int& d0, int& d1, int& d2, int& d3,
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
  );
}

// Inspect the stored half, including overflow caused by the conversion itself.
// As in diffi8, exponent 31 carries into that half's sign bit.
__device__ __forceinline__ half2 watchHalf(half2 v, uint32_t& bad) {
  const uint32_t bits = (uint32_t)__half_as_ushort(__low2half(v)) |
                        ((uint32_t)__half_as_ushort(__high2half(v)) << 16);
  bad |= (bits & 0x7c007c00u) + 0x04000400u;
  return v;
}
__device__ __forceinline__ half watchHalf(half v, uint32_t& bad) {
  bad |= (__half_as_ushort(v) & 0x7c00u) + 0x0400u;
  return v;
}
#endif

// Kernel 4: Multi-stage cp.async XOR-swizzled 128x128 INT8 IMMA GEMM + exact FP32 bMu epilogue.
// ST=3 (49,152 B -> 2 CTAs/SM on sm_86/89), ST=4 (65,536 B -> 2 CTAs/SM on sm_80 A100).
// 128 registers, 0 B stack frame, 0 B spills across sm_75/80/86/89/90!
template <int ST>
__global__ void __launch_bounds__(256, 2)
gemm_mc_rhad256_128x128_k(const int8_t* __restrict__ X8,
                          const float* __restrict__ sX,
                          const int8_t* __restrict__ W8,
                          const float* __restrict__ sW,
                          const float* __restrict__ bMu,
                          half* __restrict__ Y,
                          int rows, int nTok, int N_out, int ldY, unsigned* ovf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // L2-friendly 8-tile M-swizzle across N tiles
  const int gridM = (int)gridDim.y;
  const int gridN = (int)gridDim.x;
  const int lin   = (int)blockIdx.y * gridN + (int)blockIdx.x;
  const int grpM  = 8;
  const int grpSz = grpM * gridN;
  const int grpId = lin / grpSz;
  const int mBase = grpId * grpM;
  const int mSpan = min(grpM, gridM - mBase);
  const int inGrp = lin - grpId * grpSz;
  const int tileN = inGrp / mSpan;
  const int tileM = mBase + (inGrp - tileN * mSpan);

  const int bm = tileM * 128;
  const int bn = tileN * 128;
  const int tx = (int)threadIdx.x;
  const int warp = tx >> 5;
  const int lane = tx & 31;
  const int wm = (warp >> 1) * 32;
  const int wn = (warp & 1) * 64;
  const int gRow = lane >> 2;
  const int gCol = lane & 3;

  extern __shared__ __align__(16) uint32_t smDyn[];
  uint32_t (*smX)[128][16] = reinterpret_cast<uint32_t(*)[128][16]>(smDyn);
  uint32_t (*smW)[128][16] = reinterpret_cast<uint32_t(*)[128][16]>(smDyn + ST * 128 * 16);

  int d[2][8][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        d[mi][ni][r] = 0;
      }
    }
  }

  auto issue = [&](int st64, int buf) {
    const int kOff = st64 * 64;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tx + u * 256;
      const int r   = idx >> 2;
      const int c   = idx & 3;
      const int sw  = c ^ ((r >> 1) & 3);
      const int gm  = bm + r;
      const int gn  = bn + r;
      cpAsync16(&smX[buf][r][sw * 4], X8 + (size_t)(gm < rows ? gm : 0) * (size_t)kCIn + (size_t)(kOff + c * 16), gm < rows);
      cpAsync16(&smW[buf][r][sw * 4], W8 + (size_t)(gn < N_out ? gn : 0) * (size_t)kCIn + (size_t)(kOff + c * 16), gn < N_out);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  #pragma unroll
  for (int p = 0; p < ST - 1; ++p) {
    issue(p, p);
  }

  const int ldRowA = lane & 15;
  const int ldChkA = (lane >> 4) & 1;
  const int ldRowB = ((lane >> 4) << 3) + (lane & 7);
  const int ldChkB = (lane >> 3) & 1;

  #pragma unroll 1
  for (int st64 = 0; st64 < 12; ++st64) {
    if (st64 + (ST - 1) < 12) {
      issue(st64 + (ST - 1), (st64 + (ST - 1)) % ST);
    }
    if constexpr (ST == 4) {
      if (st64 + 3 < 12) {
        asm volatile("cp.async.wait_group 3;\n" ::: "memory");
      } else if (st64 + 2 < 12) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      } else if (st64 + 1 < 12) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
    } else {
      if (st64 + 2 < 12) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      } else if (st64 + 1 < 12) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
    }
    __syncthreads();

    const int cur = st64 % ST;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      uint32_t ra[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int rL = wm + mi * 16 + ldRowA;
        ldsm4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &smX[cur][rL][((sub * 2 + ldChkA) ^ ((rL >> 1) & 3)) * 4]);
      }
      #pragma unroll
      for (int np2 = 0; np2 < 4; ++np2) {
        const int rn = wn + np2 * 16 + ldRowB;
        uint32_t rb0, rb1, rb2, rb3;
        ldsm4(rb0, rb1, rb2, rb3, &smW[cur][rn][((sub * 2 + ldChkB) ^ ((rn >> 1) & 3)) * 4]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          mma_s8_16832(d[mi][np2 * 2][0],     d[mi][np2 * 2][1],     d[mi][np2 * 2][2],     d[mi][np2 * 2][3],
                       ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb0, rb1);
          mma_s8_16832(d[mi][np2 * 2 + 1][0], d[mi][np2 * 2 + 1][1], d[mi][np2 * 2 + 1][2], d[mi][np2 * 2 + 1][3],
                       ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb2, rb3);
        }
      }
    }
    __syncthreads();
  }

  uint32_t bad = 0;
  const bool vec2Ok = ((ldY & 1) == 0) && ((((uintptr_t)Y) & 3u) == 0u);
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + wm + mi * 16 + gRow;
    const int r1 = r0 + 8;
    const float sx0 = (r0 < rows) ? sX[r0] : 0.0f;
    const float sx1 = (r1 < rows) ? sX[r1] : 0.0f;
    const float* bm0 = bMu + (size_t)(r0 < rows ? (r0 / nTok) : 0) * (size_t)N_out;
    const float* bm1 = bMu + (size_t)(r1 < rows ? (r1 / nTok) : 0) * (size_t)N_out;
    half* y0 = Y + (size_t)(r0 < rows ? r0 : 0) * (size_t)ldY;
    half* y1 = Y + (size_t)(r1 < rows ? r1 : 0) * (size_t)ldY;

    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = bn + wn + ni * 8 + gCol * 2;
      const float w0 = (c0 < N_out) ? sW[c0] : 0.0f;
      const float w1 = (c0 + 1 < N_out) ? sW[c0 + 1] : 0.0f;
      if (vec2Ok && c0 + 1 < N_out) {
        if (r0 < rows) {
          *reinterpret_cast<half2*>(y0 + c0) = watchHalf(__floats2half2_rn(
              (float)d[mi][ni][0] * (sx0 * w0) + bm0[c0],
              (float)d[mi][ni][1] * (sx0 * w1) + bm0[c0 + 1]), bad);
        }
        if (r1 < rows) {
          *reinterpret_cast<half2*>(y1 + c0) = watchHalf(__floats2half2_rn(
              (float)d[mi][ni][2] * (sx1 * w0) + bm1[c0],
              (float)d[mi][ni][3] * (sx1 * w1) + bm1[c0 + 1]), bad);
        }
      } else {
        if (r0 < rows) {
          if (c0 < N_out)     y0[c0]     = watchHalf(__float2half((float)d[mi][ni][0] * (sx0 * w0) + bm0[c0]), bad);
          if (c0 + 1 < N_out) y0[c0 + 1] = watchHalf(__float2half((float)d[mi][ni][1] * (sx0 * w1) + bm0[c0 + 1]), bad);
        }
        if (r1 < rows) {
          if (c0 < N_out)     y1[c0]     = watchHalf(__float2half((float)d[mi][ni][2] * (sx1 * w0) + bm1[c0]), bad);
          if (c0 + 1 < N_out) y1[c0 + 1] = watchHalf(__float2half((float)d[mi][ni][3] * (sx1 * w1) + bm1[c0 + 1]), bad);
        }
      }
    }
  }
  if (bad & 0x80008000u) atomicExch(ovf, 1u);
#else
  (void)X8; (void)sX; (void)W8; (void)sW; (void)bMu; (void)Y;
  (void)rows; (void)nTok; (void)N_out; (void)ldY; (void)ovf;
#endif
}

static bool useSt4(int cc) {
  return cc == 80 || cc == 87;
}

#endif  // LF_DIFF_QKV_MC_I8

int activeMode() {
  return LF_DIFF_QKV_MC_I8;
}

bool ready(int cc) {
#if LF_DIFF_QKV_MC_I8
  cudaFuncAttributes attr{};
  if (useSt4(cc)) {
    if (cudaFuncGetAttributes(&attr, gemm_mc_rhad256_128x128_k<4>) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (attr.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(gemm_mc_rhad256_128x128_k<4>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return true;
  }
  if (cudaFuncGetAttributes(&attr, gemm_mc_rhad256_128x128_k<3>) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion < 80) return false;
  if (cudaFuncSetAttribute(gemm_mc_rhad256_128x128_k<3>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
#else
  (void)cc;
  return false;
#endif
}

bool eligible(int cc, int ns, int nTok, int C, int N_out, int ldW, int ldY) {
#if LF_DIFF_QKV_MC_I8
  if (cc != 86 && cc != 87 && cc != 89 && !(cc == 80 && LF_DIFF_QKV_MC_I8_SM80)) return false;
  if (ns < 1 || ns < LF_DIFF_QKV_MC_I8_MIN_NS || ns > 65535 || nTok < 1 || nTok < LF_DIFF_QKV_MC_I8_MIN_N) return false;
  // Both the sample grid and the grouped tile grid must fit. The latter
  // also flattens its CTAs into a signed int in the kernel.
  const size_t rows = (size_t)ns * nTok;
  if (rows > 65535u * 128u || N_out > INT_MAX - 127) return false;
  if (C != kCIn) return false;
  if (N_out < 64 || (N_out & 63) != 0) return false;
  if (((rows + 127) / 128) * ((N_out + 127) / 128) > INT_MAX) return false;
  if (ldW < N_out || ldY < N_out) return false;
  return true;
#else
  (void)cc; (void)ns; (void)nTok; (void)C; (void)N_out; (void)ldW; (void)ldY;
  return false;
#endif
}

size_t packedWeightBytes(int C, int N_out) {
  return align256((size_t)N_out * (size_t)C);
}

size_t packedScaleBytes(int N_out) {
  return align256((size_t)N_out * sizeof(float));
}

size_t scratchBytes(int ns, int nTok, int C, int N_out) {
  const size_t rows = (size_t)ns * (size_t)nTok;
  const size_t x8B  = align256(rows * (size_t)C);
  const size_t sxB  = align256(rows * sizeof(float));
  const size_t muB  = align256((size_t)ns * (size_t)C * sizeof(float));
  const size_t bmB  = align256((size_t)ns * (size_t)N_out * sizeof(float));
  return x8B + sxB + muB + bmB;
}

void packWeight(const half* wHalf, int ldW, int C, int N_out,
                int8_t* w8, float* sW, cudaStream_t stream) {
#if LF_DIFF_QKV_MC_I8
  (void)C;
  pack_w_rhad256_i8_k<<<(unsigned)((N_out + 7) / 8), 256, 0, stream>>>(wHalf, ldW, N_out, w8, sW);
#else
  (void)wHalf; (void)ldW; (void)C; (void)N_out; (void)w8; (void)sW; (void)stream;
#endif
}

void run(int cc, const half* X, const half* wHalf, int ldW,
         const int8_t* w8, const float* sW,
         half* Y, int ldY, int ns, int nTok, int C, int N_out,
         unsigned char* work, unsigned* ovf, cudaStream_t stream) {
#if LF_DIFF_QKV_MC_I8
  const int rows = ns * nTok;
  const size_t x8B = align256((size_t)rows * (size_t)C);
  const size_t sxB = align256((size_t)rows * sizeof(float));
  const size_t muB = align256((size_t)ns * (size_t)C * sizeof(float));

  unsigned char* ptr = work;
  int8_t* x8  = reinterpret_cast<int8_t*>(ptr); ptr += x8B;
  float*  sX  = reinterpret_cast<float*>(ptr);  ptr += sxB;
  float*  mu  = reinterpret_cast<float*>(ptr);  ptr += muB;
  float*  bMu = reinterpret_cast<float*>(ptr);

  mean_per_sample_k<<<dim3(24u, (unsigned)ns), 256, 0, stream>>>(X, nTok, mu);
  mean_bias_gemv_k<<<dim3((unsigned)((N_out + 15) / 16), (unsigned)((ns + 4) / 5)), 256, 0, stream>>>(
      mu, wHalf, ldW, ns, N_out, bMu);
  quant_x_mc_rhad256_i8_k<<<dim3((unsigned)((nTok + 7) / 8), (unsigned)ns), 256, 0, stream>>>(
      X, mu, nTok, x8, sX);

  const dim3 gGrid((unsigned)((N_out + 127) / 128), (unsigned)((rows + 127) / 128));
  if (useSt4(cc)) {
    gemm_mc_rhad256_128x128_k<4><<<gGrid, 256, 65536, stream>>>(x8, sX, w8, sW, bMu, Y, rows, nTok, N_out, ldY, ovf);
  } else {
    gemm_mc_rhad256_128x128_k<3><<<gGrid, 256, 49152, stream>>>(x8, sX, w8, sW, bMu, Y, rows, nTok, N_out, ldY, ovf);
  }
#else
  (void)cc; (void)X; (void)wHalf; (void)ldW; (void)w8; (void)sW;
  (void)Y; (void)ldY; (void)ns; (void)nTok; (void)C; (void)N_out; (void)work; (void)ovf; (void)stream;
#endif
}

}  // namespace diff_qkv_mc_i8
