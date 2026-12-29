// af2triout12_tu.cu - Separate TU for 4-CTA/SM NC=32 VST C=128 triangleOut (cf-af2).
//   - Native on sm_120/sm_121 and selected 8.x targets. Keep the 32-thread probe exclusive to sm_12x.
//   - Zero pointer aliasing hints (__restrict__), zero libcuda linkage, <= 128 regs, 0 B stack/spills on -O1 & -O2 --use_fast_math.
//   - Register-exchanged 32-column epilogue (VST) with AF2 output bias (ob) and both E4M3 (--fp8) & FP16 (--no-fp8) gates.
//   - Conflict-free 8-lane FP32 LayerNorm with warp-uniform in-place 0x1p-72f cold overflow guard (FTZ-free, NaN-preserving).
#include "af2triout12.h"
#if LF_AF2_TRIOUT12
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace af2triout12 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define AF2TRIOUT12_DEV 1
static __global__ void __launch_bounds__(32) af2TriOut12ProbeK() {}
#else
#if defined(__CUDA_ARCH__) && AF2TRIOUT12_8X_ARCH(__CUDA_ARCH__)
#define AF2TRIOUT12_DEV 1
#else
#define AF2TRIOUT12_DEV 0
#endif
static __global__ void af2TriOut12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

#if AF2TRIOUT12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t packB2(float a, float b) {
  const B162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float sigmH(float g) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void transpose4(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}
#ifndef LF_SWZ64_BANK_FIX
#define LF_SWZ64_BANK_FIX 0
#endif
__device__ __forceinline__ int stageSw32(int k, int c) {
#if LF_SWZ64_BANK_FIX
  return k * 32 + ((((c >> 3) ^ ((k >> 1) & 3)) << 3) | (c & 7));
#else
  return k * 32 + ((((c >> 3) ^ (k & 3)) << 3) | (c & 7));
#endif
}
#endif

template <class T2>
static __global__ void __launch_bounds__(128, 4)
af2TriOut12K(const B16* prod, const float* cnScale, const float* cnOffset,
             const half* Wout32, const T2* t2, B16* pair,
             int L, int Lp, const float* ob AF2TRIOUT12_FLAG(unsigned* overflow)) {
#if AF2TRIOUT12_DEV
#if LF_AF2_TRIOUT12_8X && __CUDA_ARCH__ < 890
  // No E4M3 gate on Ampere. Keep its entry a stub even in a mixed fatbin.
  if constexpr (std::is_same_v<T2, F8>) return;
#endif
  constexpr int C = 128, WARPS = 4, R = 64, NTH = 128, LDP = R + 8, KS = 8;
  constexpr size_t STAGE = (size_t)C * NC * 2;
  constexpr size_t PS = (size_t)C * LDP * 2;
  static_assert(2 * STAGE <= PS, "VST weight stages must fit inside Ps");

  extern __shared__ __align__(16) unsigned char smem[];
  B16* Ps = reinterpret_cast<B16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + PS);
  float* nsc  = stat + 2 * R;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  nsc[tid] = cnScale[tid];
  nsc[C + tid] = cnOffset[tid];

  const size_t plane = (size_t)Lp * (size_t)Lp, row0 = (size_t)blockIdx.x * R;
  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, i = u / (unsigned)Lp, j = u - i * (unsigned)Lp;
    return (i < (unsigned)L && j < (unsigned)L) ? ((size_t)i * (size_t)L + (size_t)j) : SIZE_MAX;
  };

#pragma unroll
  for (int t0 = 0; t0 < C * (R / 8); t0 += NTH) {
    const int t = t0 + tid, c = t >> 3, r = (t & 7) << 3;
    const size_t row = row0 + (size_t)r;
    cp16(Ps + c * LDP + r, prod + (size_t)c * plane + (row < plane ? row : 0), row < plane);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  constexpr int W = 8, G = 4;
  auto reduce = [&](float (&s)[G]) {
    s[0] += s[2]; s[1] += s[3];
    float v = s[0] + s[1];
#pragma unroll
    for (int d = W / 2; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d, W);
    return v;
  };

  for (int base = 0; base < R; base += 2 * WARPS * G) {
    const int r = base + 2 * (warp * G + (lane >> 3));
    uint32_t words[G][4];
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + ((lane & 7) + W * j + 32 * k) * LDP + r);

#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float sum[G] = {}, sq[G] = {};
      bool nfIn = false;
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float v = (float)reinterpret_cast<const B16*>(&words[j][k])[e];
          nfIn |= !isfinite(v);
          sum[j] += v;
        }
      float mean = reduce(sum) * (1.f / 128.f);
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float x = (float)reinterpret_cast<const B16*>(&words[j][k])[e] - mean;
          sq[j] += x * x;
        }
      float var = reduce(sq) * (1.f / 128.f);
      float inv = rsqrtf(var + 1e-5f);

      bool rowNf = nfIn;
#pragma unroll
      for (int d = W / 2; d; d >>= 1) rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, d, W) != 0);
      const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
      if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
        constexpr float S = 0x1p-72f;
        float ss[G] = {}, qs[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) ss[j] += (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S;
        const float mS = reduce(ss) * (1.f / 128.f);
#pragma unroll
        for (int j = 0; j < G; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float d = (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S - mS;
            qs[j] += d * d;
          }
        const float vS = reduce(qs) * (1.f / 128.f);
        if (needCold) {
          // Rescale the overflowing row in-place in SMEM (exact exponent shift for normal BF16)
          // so downstream nrm stays branch-free, FTZ-free, and immune to (v - mean) overflow.
#pragma unroll
          for (int j = 0; j < G; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float sv = (float)reinterpret_cast<const B16*>(&words[j][k])[e] * S;
              Ps[((lane & 7) + W * j + 32 * k) * LDP + r + e] = __float2bfloat16_rn(sv);
            }
          mean = mS;
          inv = (vS == 0.f) ? rsqrtf(1e-5f) : rsqrtf(vS);
        }
      }
      if ((lane & 7) == 0) {
        stat[r + e] = mean;
        stat[R + r + e] = inv;
      }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * nsc[k] + nsc[C + k];
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  const int k0 = tid >> 2, c0 = (tid & 3) << 3;
  const int sw0 = stageSw32(k0, c0);
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE); };
  auto issue = [&](int n, int st) {
    half* w = Ws(st) + sw0;
    const half* s = Wout32 + ((size_t)n * C + k0) * NC + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cp16(w + it * 32 * NC, s + (size_t)it * 32 * NC, true);
    cpCommit();
  };
  issue(0, 0);

#if AF2TRIOUT12_8X_ARCH(__CUDA_ARCH__)
  uint32_t bad = 0;
#endif
  using G8 = std::conditional_t<sizeof(T2) == 1, uint2, uint4>;
  B16* pr2[2];
  const T2* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + (size_t)(warp * 16 + g + 8 * h), pr = pairAt(row);
    live[h] = pr != SIZE_MAX;
    pr2[h] = pair + (live[h] ? pr : 0) * C + tig * 8;
    gr2[h] = t2   + (live[h] ? row : 0) * C + tig * 8;
  }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

  for (int n = 0; n < 4; ++n) {
    uint4 pw[2];
    G8 gw[2];
    const float4 ob0 = __ldg(reinterpret_cast<const float4*>(ob + n * NC + tig * 8));
    const float4 ob1 = __ldg(reinterpret_cast<const float4*>(ob + n * NC + tig * 8 + 4));
#pragma unroll
    for (int h = 0; h < 2; ++h) if (live[h]) {
      gw[h] = *reinterpret_cast<const G8*>(gr2[h] + n * NC);
      pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + n * NC);
    }
    cpWait<0>();
    __syncthreads();
    if (n + 1 < 4) issue(n + 1, (n & 1) ^ 1);
    const half* w = Ws(n & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw32(kl, cl));
#pragma unroll
    for (int s = 0; s < 2 * KS; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 2 * KS) {
        ldsm4t(fb[cur ^ 1], w + stageSw32(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      }
      mma16816(acc[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
    const float bArr[8] = { ob0.x, ob0.y, ob0.z, ob0.w, ob1.x, ob1.y, ob1.z, ob1.w };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        transpose4(ov[e], lane);
      }
      if (!live[h]) continue;
      const uint32_t ps[4] = { pw[h].x, pw[h].y, pw[h].z, pw[h].w };
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        float2 g2;
        if constexpr (sizeof(T2) == 1) {
          const uint32_t gwS = (s < 2) ? gw[h].x : gw[h].y;
          __nv_fp8x2_e4m3 e8;
          e8.__x = (__nv_fp8x2_storage_t)((gwS >> ((s & 1) * 16)) & 0xffffu);
          g2 = float2(e8);
        } else {
          const uint32_t gs[4] = { gw[h].x, gw[h].y, gw[h].z, gw[h].w };
          g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[s]));
        }
        float2 v = __bfloat1622float2(*reinterpret_cast<const B162*>(&ps[s]));
        const float o0 = __uint_as_float(ov[0][s]) + bArr[2 * s];
        const float o1 = __uint_as_float(ov[1][s]) + bArr[2 * s + 1];
        v.x += o0 * sigmH(g2.x);
        v.y += o1 * sigmH(g2.y);
        o[s] = packB2(v.x, v.y);
#if AF2TRIOUT12_8X_ARCH(__CUDA_ARCH__)
        // Each all-ones BF16 exponent carries into its sign bit, including
        // finite FP32 values that became infinity when rounded for the store.
        bad |= (o[s] & 0x7f807f80u) + 0x00800080u;
#endif
      }
      *reinterpret_cast<uint4*>(pr2[h] + n * NC) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
#if AF2TRIOUT12_8X_ARCH(__CUDA_ARCH__)
  if (__any_sync(~0u, (bad & 0x80008000u) != 0) && lane == 0 && overflow) atomicExch(overflow, 1u);
#endif
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wout32; (void)t2; (void)pair; (void)L; (void)Lp; (void)ob;
#endif
}

#if LF_AF2_TRIOUT12_8X
static bool probeOk(cudaError_t err) {
  if (err == cudaSuccess) return true;
  if ((err == cudaErrorInvalidValue || err == cudaErrorInvalidDeviceFunction ||
       err == cudaErrorNoKernelImageForDevice || err == cudaErrorNotSupported) &&
      cudaPeekAtLastError() == err) (void)cudaGetLastError();
  return false;
}

bool ready8x(int dev, int cc) {
  if (!AF2TRIOUT12_8X_ARCH(cc * 10) || cudaPeekAtLastError() != cudaSuccess) return false;
  int major, minor, limit;
  if (!probeOk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev)) ||
      major * 10 + minor != cc ||
      !probeOk(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      limit < (int)SMEM) return false;
  // The launch fits the ordinary dynamic limit. Check each loaded entry, including
  // its virtual architecture, without changing any function attributes.
  auto native = [&](auto kernel) {
    cudaFuncAttributes a{};
    return probeOk(cudaFuncGetAttributes(&a, kernel)) &&
           a.binaryVersion == cc && a.ptxVersion == cc && a.numRegs > 4 && a.numRegs <= 128 &&
           a.maxThreadsPerBlock >= 128 && a.maxDynamicSharedSizeBytes >= (int)SMEM &&
           a.sharedSizeBytes + SMEM <= (size_t)limit;
  };
  return native(af2TriOut12K<half>) && (cc != 89 || native(af2TriOut12K<F8>));
}
#endif

bool ready() {
  RelaxedCaptureGuard guard;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (major != 12 || (minor != 0 && minor != 1) || (size_t)maxSmem < SMEM) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, af2TriOut12ProbeK) != cudaSuccess || attr.maxThreadsPerBlock != 32) {
    cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2TriOut12K<F8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(af2TriOut12K<half>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

void launchF8(const B16* prod, const float* cnScale, const float* cnOffset,
              const half* Wout32, const F8* t2, B16* pair,
              int L, int Lp, const float* ob, cudaStream_t stream AF2TRIOUT12_FLAG(unsigned* overflow)) {
  const size_t plane = (size_t)Lp * (size_t)Lp;
  if (plane == 0) return;
  const unsigned grid = (unsigned)((plane + 63u) / 64u);
  af2TriOut12K<F8><<<grid, 128, SMEM, stream>>>(prod, cnScale, cnOffset, Wout32, t2, pair, L, Lp, ob AF2TRIOUT12_FLAG(overflow));
}

void launchF16(const B16* prod, const float* cnScale, const float* cnOffset,
               const half* Wout32, const half* t2, B16* pair,
               int L, int Lp, const float* ob, cudaStream_t stream AF2TRIOUT12_FLAG(unsigned* overflow)) {
  const size_t plane = (size_t)Lp * (size_t)Lp;
  if (plane == 0) return;
  const unsigned grid = (unsigned)((plane + 63u) / 64u);
  af2TriOut12K<half><<<grid, 128, SMEM, stream>>>(prod, cnScale, cnOffset, Wout32, t2, pair, L, Lp, ob AF2TRIOUT12_FLAG(overflow));
}

}  // namespace af2triout12
#endif
