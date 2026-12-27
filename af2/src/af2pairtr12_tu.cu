// af2pairtr12_tu.cu - Separate TU for Blackwell (sm_120 / sm_121) register-direct TMA C=128 ReLU+bias pair transition (cf-af2).
//   - Native on sm_120/sm_120a/sm_121/sm_121a; empty stub on sm_75..sm_100a.
//   - Zero pointer aliasing hints (__restrict__), zero libcuda linkage, 128 regs, 0 B stack/spills on -O1 & -O2 --use_fast_math.
//   - Register-direct E4M3 intermediate via 2 warp shuffles (zero Hs SMEM, zero sub-CTA barriers).
//   - Overflow-safe exact 4-lane-per-row FP32 LayerNorm (warp-uniform cold 0x1p-72f guard) + NaN-preserving ReLU.
#include "af2pairtr12.h"
#if LF_AF2_PAIRTR12
#include <cmath>
#include <cstdint>

namespace af2pairtr12 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define AF2PAIRTR12_DEV 1
static __global__ void __launch_bounds__(32) af2PairTr12ProbeK() {}
#else
#define AF2PAIRTR12_DEV 0
static __global__ void af2PairTr12ProbeK() {}
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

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

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    cudaGetLastError();
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    cudaGetLastError();
#endif
    return nullptr;
  }();
  return fn;
}

static bool encodeTma2d(CUtensorMap* out, const uint8_t* ptr, uint64_t dim0, uint64_t dim1,
                        uint32_t box0, uint32_t box1, CUtensorMapSwizzle sw) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn || !out || !ptr || ((uintptr_t)ptr & 15) != 0) return false;
  const cuuint64_t gDim[2] = { dim0, dim1 };
  const cuuint64_t gStr[1] = { dim0 };
  const cuuint32_t bDim[2] = { box0, box1 };
  const cuuint32_t eStr[2] = { 1u, 1u };
  return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<uint8_t*>(ptr),
            gDim, gStr, bDim, eStr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#if AF2PAIRTR12_DEV
constexpr float XN_SCALE  = 16.f;
constexpr float MID_SCALE = 8.f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#ifndef LF_AF2_SM12_MX8_UNIT_MMA
#define LF_AF2_SM12_MX8_UNIT_MMA 1
#endif
__device__ __forceinline__ void qmma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if LF_AF2_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  const uint32_t unit = 0x7F7Fu;
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
#else
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t packB2(float a, float b) {
  const B162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ int swx8(int r, int c) {
  return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}
__device__ __forceinline__ uint32_t packPA(uint32_t q0, uint32_t q1, int g, int tig) {
  const uint32_t mine = (tig & 1) ? q1 : q0;
  const uint32_t send = (tig & 1) ? q0 : q1;
  const uint32_t got  = __shfl_xor_sync(~0u, send, 1);
  const uint32_t p    = (tig & 1) ? (got | (mine << 16)) : (mine | (got << 16));
  const int src = (g << 2) | ((tig & 1) << 1) | (tig >> 1);
  return __shfl_sync(~0u, p, src);
}

// Exact 4-lane-per-row C=128 BF16 -> E4M3 LayerNorm (0-ULP identical to ln8Group) + warp-uniform cold 0x1p-72f guard.
__device__ __forceinline__ void ln8Safe16(const B16* x, size_t row0, size_t rows,
                                          const float* lnScale, const float* lnOffset,
                                          unsigned char* X8, int lane) {
  const int b = lane >> 2, t = (lane & 3) * 4;
  auto tree = [](float4* s) {
    float u[4] = { s[0].x + s[1].x, s[0].y + s[1].y, s[0].z + s[1].z, s[0].w + s[1].w };
#pragma unroll
    for (int o = 2; o; o >>= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) u[j] += __shfl_xor_sync(~0u, u[j], o);
    return (u[0] + u[2]) + (u[1] + u[3]);
  };
  for (int base = 0; base < 16; base += 8) {
    const int r = base + b;
    const size_t gr = row0 + (size_t)r;
    const B16* xp = (gr < rows) ? (x + gr * 128) : nullptr;
    float4 v[8];
    bool nfIn = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const uint2 w = xp ? *reinterpret_cast<const uint2*>(xp + c) : make_uint2(0u, 0u);
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const B162*>(&w.y));
      v[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
      nfIn |= !(isfinite(lo.x) && isfinite(lo.y) && isfinite(hi.x) && isfinite(hi.y));
    }
    float4 s[2] = { v[0], v[1] };
#pragma unroll
    for (int i = 2; i < 8; ++i) {
      float4& a = s[i & 1];
      a.x += v[i].x; a.y += v[i].y; a.z += v[i].z; a.w += v[i].w;
    }
    float mean = tree(s) * (1.f / 128.f);
    float4 q[2] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float4& a = q[i & 1];
      const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
      a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
    }
    const float var = tree(q) * (1.f / 128.f);
    const float inv = rsqrtf(var + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = t + (i & 1) * 16 + (i >> 1) * 32;
      const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + c));
      const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
      const float y0 = ((v[i].x - mean) * inv * sc.x + of.x) * XN_SCALE;
      const float y1 = ((v[i].y - mean) * inv * sc.y + of.y) * XN_SCALE;
      const float y2 = ((v[i].z - mean) * inv * sc.z + of.z) * XN_SCALE;
      const float y3 = ((v[i].w - mean) * inv * sc.w + of.w) * XN_SCALE;
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(X8 + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
    }
    bool rowNf = nfIn;
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 2) != 0);
    rowNf |= (__shfl_xor_sync(~0u, (int)rowNf, 1) != 0);
    const bool needCold = (!rowNf) && (!isfinite(mean) || !isfinite(var));
    if (__builtin_expect(__any_sync(~0u, needCold) != 0, 0)) {
      constexpr float S = 0x1p-72f;
      float4 ss[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = ss[i & 1];
        a.x += v[i].x * S; a.y += v[i].y * S; a.z += v[i].z * S; a.w += v[i].w * S;
      }
      const float mS = tree(ss) * (1.f / 128.f);
      float4 qs[2] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float4& a = qs[i & 1];
        const float d0 = v[i].x * S - mS, d1 = v[i].y * S - mS, d2 = v[i].z * S - mS, d3 = v[i].w * S - mS;
        a.x += d0 * d0; a.y += d1 * d1; a.z += d2 * d2; a.w += d3 * d3;
      }
      const float vS = tree(qs) * (1.f / 128.f);
      // Normalize directly in scaled space: both (v*S - mS) and invS stay strictly normal (no FTZ, no v-mean overflow).
      const float invS = (vS == 0.f) ? 0.f : rsqrtf(vS);
      if (needCold) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c = t + (i & 1) * 16 + (i >> 1) * 32;
          const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale + c));
          const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
          const float y0 = ((v[i].x * S - mS) * invS * sc.x + of.x) * XN_SCALE;
          const float y1 = ((v[i].y * S - mS) * invS * sc.y + of.y) * XN_SCALE;
          const float y2 = ((v[i].z * S - mS) * invS * sc.z + of.z) * XN_SCALE;
          const float y3 = ((v[i].w * S - mS) * invS * sc.w + of.w) * XN_SCALE;
          const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(y0, y1), __NV_SATFINITE, __NV_E4M3);
          const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(y2, y3), __NV_SATFINITE, __NV_E4M3);
          *reinterpret_cast<uint32_t*>(X8 + swx8(r, c)) = (lo & 0xFFFFu) | (hi << 16);
        }
      }
    }
  }
}
#endif

template <int NW, int MIN_BLKS, int NST>
static __global__ void __launch_bounds__(NW * 32, MIN_BLKS)
af2PairTr12K(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
             B16* x, const float* lnScale, const float* lnOffset,
             const float* b1, const float* b2, float s1, float s2, size_t rows, int I) {
#if AF2PAIRTR12_DEV
  constexpr int C = C_WIDTH, BM = 16 * NW, STG = NC * C * 2;  // 8192 B (4 KB W1 + 4 KB W2)
  static_assert((size_t)NW * 2048 <= (size_t)(NST - 1) * STG, "prologue Xw aliases stages 1..NST-1");
  static_assert((size_t)NW * 16 * 32 * 4 <= (size_t)NST * STG, "epilogue Ys fits in W ring");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (1024u - (s0 & 1023u)) & 1023u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(NST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int chunks = I / NC;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int j, int s) {
    const uint32_t d = sbase + (uint32_t)(s * STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)STG);
    tma2(d,        &tmW1, fb, 0,      j * NC);
    tma2(d + 4096, &tmW2, fb, j * NC, 0);
  };

  if (tid == 0 && chunks > 0) issue(0, 0);

  // Prologue LN -> per-warp 2 KB Xw aliased onto stages 1..NST-1 while stage 0 streams in via TMA.
  unsigned char* Xw = sg + STG + (size_t)warp * 2048;
  ln8Safe16(x, row0 + (size_t)warp * 16, rows, lnScale, lnOffset, Xw, lane);
  __syncwarp();

  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks)
    ldsm4(xa[ks], su(Xw) + (uint32_t)swx8(lane & 15, ks * 32 + (lane >> 4) * 16));
  fence_async_smem();
  __syncthreads();

  if (tid == 0) {
#pragma unroll
    for (int s = 1; s < NST; ++s) if (chunks > s) issue(s, s);
  }

  float acc[16][4];
#pragma unroll
  for (int e = 0; e < 16; ++e) acc[e][0] = acc[e][1] = acc[e][2] = acc[e][3] = 0.f;

  const int w1RowOff = (lane & 7) + ((lane >> 4) << 3);
  const int w1ChBit  = (lane >> 3) & 1;

  for (int j = 0; j < chunks; ++j) {
    const int s = (NST == 2) ? (j & 1) : (j % NST);
    const uint32_t ph = (NST == 2) ? (uint32_t)((j >> 1) & 1) : (uint32_t)((j / NST) & 1);
    if (tid == 0 && j >= 1 && j - 1 + NST < chunks) {
      const int ps = (NST == 2) ? ((j - 1) & 1) : ((j - 1) % NST);
      const uint32_t pph = (NST == 2) ? (uint32_t)(((j - 1) >> 1) & 1) : (uint32_t)(((j - 1) / NST) & 1);
      mb_wait(bars + 8 * (NST + ps), pph);
      issue(j - 1 + NST, ps);
    }
    mb_wait(bars + 8 * s, ph);
    const uint32_t w1s = sbase + (uint32_t)(s * STG);
    const uint32_t w2s = w1s + 4096u;

    float2 bf[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      bf[nt] = __ldg(reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2));

    // W1: 16 rows x 32 cols (double-buffered ldsm4 + 16 QMMAs)
    float ha[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) ha[nt][0] = ha[nt][1] = ha[nt][2] = ha[nt][3] = 0.f;
    uint32_t fb[2][4];
    ldsm4(fb[0], w1s + (uint32_t)(w1RowOff * 128 + ((w1ChBit ^ (w1RowOff & 7)) << 4)));
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int c16 = ks * 2 + w1ChBit;
      const int n1 = 16 + w1RowOff;
      ldsm4(fb[1], w1s + (uint32_t)(n1 * 128 + ((c16 ^ (n1 & 7)) << 4)));
      qmma8f(ha[0], xa[ks], fb[0][0], fb[0][1]);
      qmma8f(ha[1], xa[ks], fb[0][2], fb[0][3]);
      if (ks + 1 < 4) {
        const int cNext = (ks + 1) * 2 + w1ChBit;
        ldsm4(fb[0], w1s + (uint32_t)(w1RowOff * 128 + ((cNext ^ (w1RowOff & 7)) << 4)));
      }
      qmma8f(ha[2], xa[ks], fb[1][0], fb[1][1]);
      qmma8f(ha[3], xa[ks], fb[1][2], fb[1][3]);
    }

    // NaN-preserving ReLU + MID_SCALE -> E4M3 -> register-direct pa[4]
    uint32_t qLo[4], qHi[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float u0 = ha[nt][0] * s1 + bf[nt].x, u1 = ha[nt][1] * s1 + bf[nt].y;
      const float u2 = ha[nt][2] * s1 + bf[nt].x, u3 = ha[nt][3] * s1 + bf[nt].y;
      const float r0 = isnan(u0) ? u0 : fmaxf(u0, 0.f) * MID_SCALE;
      const float r1 = isnan(u1) ? u1 : fmaxf(u1, 0.f) * MID_SCALE;
      const float r2 = isnan(u2) ? u2 : fmaxf(u2, 0.f) * MID_SCALE;
      const float r3 = isnan(u3) ? u3 : fmaxf(u3, 0.f) * MID_SCALE;
      qLo[nt] = __nv_cvt_float2_to_fp8x2(make_float2(r0, r1), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
      qHi[nt] = __nv_cvt_float2_to_fp8x2(make_float2(r2, r3), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
    }
    uint32_t pa[4];
    pa[0] = packPA(qLo[0], qLo[1], g, tig);
    pa[1] = packPA(qHi[0], qHi[1], g, tig);
    pa[2] = packPA(qLo[2], qLo[3], g, tig);
    pa[3] = packPA(qHi[2], qHi[3], g, tig);

    // W2: 16 rows x 128 cols (double-buffered ldsm4 + 16 QMMAs)
    uint32_t vb[2][4];
    ldsm4(vb[0], w2s + (uint32_t)(w1RowOff * 32 + ((w1ChBit ^ ((w1RowOff >> 2) & 1)) << 4)));
#pragma unroll
    for (int et = 0; et < 16; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < 16) {
        const int nNext = (et + 2) * 8 + w1RowOff;
        ldsm4(vb[cur ^ 1], w2s + (uint32_t)(nNext * 32 + ((w1ChBit ^ ((nNext >> 2) & 1)) << 4)));
      }
      qmma8f(acc[et],     pa, vb[cur][0], vb[cur][1]);
      qmma8f(acc[et + 1], pa, vb[cur][2], vb[cur][3]);
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (NST + s));
  }

  // Epilogue: 32 cols/pass through XOR-swizzled SMEM + b2 + BF16 residual RMW
  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int colBase = q * 32;
    const float4 b2v = __ldg(reinterpret_cast<const float4*>(b2 + colBase + (lane & 7) * 4));
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + tig * 2) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const size_t row = row0 + (size_t)warp * 16 + (size_t)rl;
      if (row < rows) {
        const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
        uint2* dp = reinterpret_cast<uint2*>(x + row * 128 + colBase + cl);
        const uint2 cur = *dp;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
        const float v0 = f0.x + (a4.x * s2 + b2v.x), v1 = f0.y + (a4.y * s2 + b2v.y);
        const float v2 = f1.x + (a4.z * s2 + b2v.z), v3 = f1.y + (a4.w * s2 + b2v.w);
        *dp = make_uint2(packB2(v0, v1), packB2(v2, v3));
      }
    }
    __syncwarp();
  }
#else
  (void)tmW1; (void)tmW2; (void)x; (void)lnScale; (void)lnOffset;
  (void)b1; (void)b2; (void)s1; (void)s2; (void)rows; (void)I;
#endif
}

bool ready() {
  RelaxedCaptureGuard guard;
  if (!resolveTmaEncoder()) return false;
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
  if (cudaFuncGetAttributes(&attr, af2PairTr12ProbeK) != cudaSuccess || attr.maxThreadsPerBlock != 32) {
    cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2PairTr12K<8, 2, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

bool encodeMaps(const uint8_t* w1t, const uint8_t* w2t, int I, Maps& out) {
  if (!w1t || !w2t || I < NC || (I & (NC - 1)) != 0) return false;
  return encodeTma2d(&out.w1, w1t, (uint64_t)C_WIDTH, (uint64_t)I, (uint32_t)C_WIDTH, (uint32_t)NC, CU_TENSOR_MAP_SWIZZLE_128B) &&
         encodeTma2d(&out.w2, w2t, (uint64_t)I, (uint64_t)C_WIDTH, (uint32_t)NC, (uint32_t)C_WIDTH, CU_TENSOR_MAP_SWIZZLE_32B);
}

void launch(const Maps& m, __nv_bfloat16* x,
            const float* lnScale, const float* lnOffset,
            const float* b1, const float* b2,
            float s1, float s2, size_t rows, int I, cudaStream_t stream) {
  if (rows == 0) return;
  const unsigned grid = (unsigned)((rows + 127u) / 128u);
  af2PairTr12K<8, 2, 3><<<grid, 256, SMEM, stream>>>(m.w1, m.w2, x, lnScale, lnOffset, b1, b2, s1, s2, rows, I);
}

}  // namespace af2pairtr12
#endif
