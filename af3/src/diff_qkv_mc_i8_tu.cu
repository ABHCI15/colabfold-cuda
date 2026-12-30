// diff_qkv_mc_i8_tu.cu - Standalone TU for CuBeans-Evolved Zero-MC Weight-L2-Balanced
// Rademacher-Had256 INT8 Diffusion QKVg Projection (LF_DIFF_QKV_MC_I8, sm_80/86/87/89).
//
// Formal spec: af3/src/bean/diff_qkv_mc_i8.bean (beanc 0.5.3 verified).
// Discovered by unshackled Stage-1 CuBeans PT-EMC evolution (1,607 evals on 50 real OpenBind-0
// 1sx3 + 2e7z ATP+Mg2+ Q,K dumps):
//   - Offline unit-L2 input-channel balancing: wL2[k] = ||W[k, 0..N_out)||_2,
//       W_bal[k, n] = W[k, n] * (rsign(k) / wL2[k]),  xScale[k] = wL2[k] * rsign(k),
//       W_rot[n, :] = W_bal[:, n]^T @ H_256, quantized with 4.5*RMS clip (min(maxAbs, 4.5*rms)).
//   - Online: ZERO mean-centering (eliminates meanSampleK + muWProjK + bMu completely!),
//       1-pass zero-SMEM warp WHT256 quantizer + ST=4 (sm_80/87) / ST=3 (sm_86/89) IMMA.16832.S8 GEMM.
//   - Cuts ATP+Mg2+ ligand error -15.2% vs prior protein-mean centering while unlocking S=1 and sm_80!
//   - Default OFF (LF_DIFF_QKV_MC_I8=0), --approx + --fp8 gated, 0 runtime env vars, S=1 == S=5 bit-exact.

#include "diff_qkv_mc_i8.h"

#include <climits>
#include <cmath>
#include <cstdint>

#ifndef LF_DIFF_QKV_MC_I8_MIN_N
#define LF_DIFF_QKV_MC_I8_MIN_N 256
#endif
// Zero mean-centering overhead -> wins at S=1 (1.45-1.81x) and S=5 (1.75-1.82x)!
#ifndef LF_DIFF_QKV_MC_I8_MIN_NS
#define LF_DIFF_QKV_MC_I8_MIN_NS 1
#endif
// Zero mean-centering overhead -> wins on sm_80 A100 as well as sm_86/sm_87/sm_89!
#ifndef LF_DIFF_QKV_MC_I8_SM80
#define LF_DIFF_QKV_MC_I8_SM80 1
#endif

namespace diff_qkv_mc_i8 {

static constexpr int kCIn = 768;

static inline size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

#if LF_DIFF_QKV_MC_I8

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
#define QKV_WRHT_DEV 1
#else
#define QKV_WRHT_DEV 0
#endif

namespace {

#if QKV_WRHT_DEV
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

// Exact 256-point Walsh-Hadamard transform across all 32 warp lanes (8 floats/lane = 256).
// All 32 lanes participate unconditionally (never deadlocks on partial tails!).
__device__ __forceinline__ void had256_32t(float v[8], int lane) {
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

// Offline Kernel 0: Compute per-input-channel L2 norm of W[768, N_out] -> xScale[k] = wL2[k] * rsign256(k).
// Grid: 768 (1 CTA per input channel k, 256 threads), runs ONCE at model load!
__global__ void __launch_bounds__(256)
compute_w_l2_k(const half* __restrict__ W_half, int ldW, int N_out, float* __restrict__ xScaleOut) {
#if QKV_WRHT_DEV
  const int k = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const half* wRow = W_half + (size_t)k * (size_t)ldW;

  float sumSq = 0.0f;
  int nf = 0;
  for (int n = tid; n < N_out; n += 256) {
    const float v = __half2float(wRow[n]);
    if (!isfinite(v)) nf = 1;
    sumSq = fmaf(v, v, sumSq);
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    sumSq += __shfl_xor_sync(0xffffffffu, sumSq, off);
    nf |= __shfl_xor_sync(0xffffffffu, nf, off);
  }
  __shared__ float smS[8];
  __shared__ int smNf[8];
  if (lane == 0) {
    smS[warp] = sumSq;
    smNf[warp] = nf;
  }
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    int anyNf = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot += smS[w];
      anyNf |= smNf[w];
    }
    const float l2 = fmaxf(1e-5f, sqrtf(tot));
    xScaleOut[k] = (anyNf || !isfinite(l2)) ? NAN : (l2 * rsign256(k));
  }
#else
  (void)W_half; (void)ldW; (void)N_out; (void)xScaleOut;
  __trap();
#endif
}

// Offline Kernel 1: Unit-L2-balanced RHad256 weight packer with 4.5*RMS clip (runs ONCE at load!).
// Grid: ((N_out + 7) / 8), Block: 256 (8 warps = 8 output cols/CTA).
__global__ void __launch_bounds__(256)
pack_w_wrhad256_i8_k(const half* __restrict__ W_half, int ldW, int N_out,
                     const float* __restrict__ xScale,
                     int8_t* __restrict__ W8, float* __restrict__ sW) {
#if QKV_WRHT_DEV
  const int n = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
  const int lane = (int)threadIdx.x & 31;
  const bool valid = (n < N_out);

  float buf[3][8];
  float colMax = 0.0f;
  float colSumSq = 0.0f;
  int nf = 0;

  #pragma unroll
  for (int st = 0; st < 3; ++st) {
    const int k0 = st * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float xs = xScale[k0 + i];
      const float wv = valid ? __half2float(W_half[(size_t)(k0 + i) * (size_t)ldW + (size_t)n]) : 0.0f;
      // Dividing by xScale[k] = wL2[k] * rsign(k) applies BOTH 1/wL2[k] and rsign(k) exactly!
      const float val = valid ? (wv / xs) : 0.0f;
      if (valid && (!isfinite(xs) || !isfinite(val))) nf = 1;
      v[i] = val;
    }
    had256_32t(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (valid && !isfinite(v[i])) nf = 1;
      buf[st][i] = v[i];
      colMax = fmaxf(colMax, fabsf(v[i]));
      colSumSq = fmaf(v[i], v[i], colSumSq);
    }
  }

  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    colMax = fmaxf(colMax, __shfl_xor_sync(0xffffffffu, colMax, off));
    colSumSq += __shfl_xor_sync(0xffffffffu, colSumSq, off);
    nf |= __shfl_xor_sync(0xffffffffu, nf, off);
  }

  if (valid) {
    const float rms = sqrtf(colSumSq * (1.0f / (float)kCIn));
    const float clip = fminf(colMax, 4.5f * rms);
    const float sc  = nf ? NAN : (clip * (1.0f / 127.0f));
    const float inv = (clip > 1e-30f && !nf) ? (127.0f / clip) : 0.0f;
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
#else
  (void)W_half; (void)ldW; (void)N_out; (void)xScale; (void)W8; (void)sW;
  __trap();
#endif
}

// Online Kernel 1: Zero-MC Weight-L2-Balanced RHad256 per-row INT8 quantizer (1 warp/row, 0 B SMEM!).
// Grid: ((rows + 7) / 8), Block: 256 (8 warps = 8 rows/CTA). S=1 == S=5 0-byte exact!
__global__ void __launch_bounds__(256)
quant_x_wrhad256_i8_k(const half* __restrict__ X, const float* __restrict__ xScale,
                      int rows, int8_t* __restrict__ X8, float* __restrict__ sX) {
#if QKV_WRHT_DEV
  const int r     = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
  const int lane  = (int)threadIdx.x & 31;
  const bool valid = (r < rows);
  const bool vecOk = valid && ((((uintptr_t)X) & 15u) == 0u);

  float buf[3][8];
  float rowMax = 0.0f;
  int nf = 0;

  #pragma unroll
  for (int st = 0; st < 3; ++st) {
    const int k0 = st * 256 + lane * 8;
    float v[8];
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(xScale + k0));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(xScale + k0 + 4));
    const float sc8[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    if (vecOk) {
      const uint4 u = *reinterpret_cast<const uint4*>(X + (size_t)r * (size_t)kCIn + (size_t)k0);
      const half2* h2 = reinterpret_cast<const half2*>(&u);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        const float a = f.x * sc8[2 * j];
        const float b = f.y * sc8[2 * j + 1];
        if (!isfinite(a) || !isfinite(b)) nf = 1;
        v[2 * j] = a;
        v[2 * j + 1] = b;
      }
    } else if (valid) {
      const half* xr = X + (size_t)r * (size_t)kCIn + (size_t)k0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __half2float(xr[i]) * sc8[i];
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
#else
  (void)X; (void)xScale; (void)rows; (void)X8; (void)sX;
  __trap();
#endif
}

// Online Kernel 2: Multi-stage cp.async XOR-swizzled 128x128 INT8 IMMA GEMM (zero bMu epilogue!).
// ST=3 (49,152 B -> 2 CTAs/SM on sm_86/89), ST=4 (65,536 B -> 2 CTAs/SM on sm_80 A100).
template <int ST>
__global__ void __launch_bounds__(256, 2)
gemm_wrhad256_128x128_k(const int8_t* __restrict__ X8,
                        const float* __restrict__ sX,
                        const int8_t* __restrict__ W8,
                        const float* __restrict__ sW,
                        half* __restrict__ Y,
                        int rows, int N_out, int ldY, unsigned* ovf) {
#if QKV_WRHT_DEV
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
              (float)d[mi][ni][0] * (sx0 * w0),
              (float)d[mi][ni][1] * (sx0 * w1)), bad);
        }
        if (r1 < rows) {
          *reinterpret_cast<half2*>(y1 + c0) = watchHalf(__floats2half2_rn(
              (float)d[mi][ni][2] * (sx1 * w0),
              (float)d[mi][ni][3] * (sx1 * w1)), bad);
        }
      } else {
        if (r0 < rows) {
          if (c0 < N_out)     y0[c0]     = watchHalf(__float2half((float)d[mi][ni][0] * (sx0 * w0)), bad);
          if (c0 + 1 < N_out) y0[c0 + 1] = watchHalf(__float2half((float)d[mi][ni][1] * (sx0 * w1)), bad);
        }
        if (r1 < rows) {
          if (c0 < N_out)     y1[c0]     = watchHalf(__float2half((float)d[mi][ni][2] * (sx1 * w0)), bad);
          if (c0 + 1 < N_out) y1[c0 + 1] = watchHalf(__float2half((float)d[mi][ni][3] * (sx1 * w1)), bad);
        }
      }
    }
  }
  if (bad & 0x80008000u) atomicExch(ovf, 1u);
#else
  (void)X8; (void)sX; (void)W8; (void)sW; (void)Y;
  (void)rows; (void)N_out; (void)ldY; (void)ovf;
  __trap();
#endif
}

static bool useSt4(int cc) {
  return cc == 80 || cc == 87;
}

static inline size_t swFloatsAligned(int N_out) {
  return align256((size_t)N_out * sizeof(float)) / sizeof(float);
}

}  // namespace

#endif  // LF_DIFF_QKV_MC_I8

int activeMode() {
  return LF_DIFF_QKV_MC_I8;
}

bool ready(int cc) {
#if LF_DIFF_QKV_MC_I8
  if (!(cc == 80 || cc == 86 || cc == 87 || cc == 89)) return false;
  auto okKernel = [](const void* fn) -> bool {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) return false;
    return attr.ptxVersion >= 80 && attr.ptxVersion < 90 &&
           attr.binaryVersion >= 80 && attr.binaryVersion < 90 &&
           attr.numRegs > 4;
  };
  if (!okKernel(reinterpret_cast<const void*>(compute_w_l2_k)) ||
      !okKernel(reinterpret_cast<const void*>(pack_w_wrhad256_i8_k)) ||
      !okKernel(reinterpret_cast<const void*>(quant_x_wrhad256_i8_k))) {
    cudaGetLastError();
    return false;
  }
  if (useSt4(cc)) {
    if (!okKernel(reinterpret_cast<const void*>(gemm_wrhad256_128x128_k<4>)) ||
        cudaFuncSetAttribute(gemm_wrhad256_128x128_k<4>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return true;
  }
  if (!okKernel(reinterpret_cast<const void*>(gemm_wrhad256_128x128_k<3>)) ||
      cudaFuncSetAttribute(gemm_wrhad256_128x128_k<3>,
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
  const size_t rows = (size_t)ns * (size_t)nTok;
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
  return align256((size_t)N_out * sizeof(float)) + align256((size_t)kCIn * sizeof(float));
}

size_t scratchBytes(int ns, int nTok, int C, int N_out) {
  (void)N_out;
  const size_t rows = (size_t)ns * (size_t)nTok;
  const size_t x8B  = align256(rows * (size_t)C);
  const size_t sxB  = align256(rows * sizeof(float));
  return x8B + sxB;
}

void packWeight(const half* wHalf, int ldW, int C, int N_out,
                int8_t* w8, float* sW, cudaStream_t stream) {
#if LF_DIFF_QKV_MC_I8
  (void)C;
  float* xScale = sW + swFloatsAligned(N_out);
  compute_w_l2_k<<<(unsigned)kCIn, 256, 0, stream>>>(wHalf, ldW, N_out, xScale);
  pack_w_wrhad256_i8_k<<<(unsigned)((N_out + 7) / 8), 256, 0, stream>>>(wHalf, ldW, N_out, xScale, w8, sW);
#else
  (void)wHalf; (void)ldW; (void)C; (void)N_out; (void)w8; (void)sW; (void)stream;
#endif
}

void run(int cc, const half* X, const half* wHalf, int ldW,
         const int8_t* w8, const float* sW,
         half* Y, int ldY, int ns, int nTok, int C, int N_out,
         unsigned char* work, unsigned* ovf, cudaStream_t stream) {
#if LF_DIFF_QKV_MC_I8
  (void)wHalf; (void)ldW;
  const int rows = ns * nTok;
  const size_t x8B = align256((size_t)rows * (size_t)C);

  int8_t* x8 = reinterpret_cast<int8_t*>(work);
  float*  sX = reinterpret_cast<float*>(work + x8B);
  const float* xScale = sW + swFloatsAligned(N_out);

  quant_x_wrhad256_i8_k<<<(unsigned)((rows + 7) / 8), 256, 0, stream>>>(X, xScale, rows, x8, sX);

  const dim3 gGrid((unsigned)((N_out + 127) / 128), (unsigned)((rows + 127) / 128));
  if (useSt4(cc)) {
    gemm_wrhad256_128x128_k<4><<<gGrid, 256, 65536, stream>>>(x8, sX, w8, sW, Y, rows, N_out, ldY, ovf);
  } else {
    gemm_wrhad256_128x128_k<3><<<gGrid, 256, 49152, stream>>>(x8, sX, w8, sW, Y, rows, N_out, ldY, ovf);
  }
#else
  (void)cc; (void)X; (void)wHalf; (void)ldW; (void)w8; (void)sW;
  (void)Y; (void)ldY; (void)ns; (void)nTok; (void)C; (void)N_out; (void)work; (void)ovf; (void)stream;
#endif
}

}  // namespace diff_qkv_mc_i8
