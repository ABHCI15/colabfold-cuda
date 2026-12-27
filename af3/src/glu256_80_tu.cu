// glu256_80_tu.cu - Dedicated TU for non-Hopper single-kernel C=256 SwiGLU pair transition
// (sm_80 / sm_86 / sm_87 / sm_89 / sm_120 / sm_121; EXIT stubs on sm_75, sm_90a, sm_100a).
#include "glu256_80.h"
#if LF_GLU256_80
#include "pair16.h"
#include <type_traits>

namespace glu256_80 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ != 900 && __CUDA_ARCH__ != 1000
#define LF_GLU256_80_DEV 1
static __global__ void __launch_bounds__(32) glu256_80ProbeK() {}
#else
#define LF_GLU256_80_DEV 0
static __global__ void glu256_80ProbeK() {}
#endif

constexpr uint32_t STAGE_B = 24576u;        // 24 KB per shifted stage: W1a(8K) + W1b(8K) + W2(8K)
constexpr size_t   SMEM_B  = 2u * STAGE_B;  // 48 KB total dynamic shared memory

#if LF_GLU256_80_DEV
__device__ __forceinline__ uint32_t su32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mmaP16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_PAIR_FP16
  mmaF16(c, a, b0, b1);
#else
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ float silu_tanh(float x) {
  float h = 0.5f * x, t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return fmaf(h, t, h);
}
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t packP2(float a, float b) {
  P162 p = f2p(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ int sw256(int r, int k8) {
  return r * 256 + ((k8 ^ (r & 7)) << 3);
}
__device__ __forceinline__ int sw16(int r, int k8) {
  return r * 16 + ((k8 ^ ((r >> 2) & 1)) << 3);
}
#endif

// Pack W1 [256, 2*I] (half) and W2 [I, 256] (half -> P16) into the shifted unified-sw16 layout:
//   [0 .. 8192)               : W1a(0), W1b(0)                     (16 KB, half)
//   j = 1..nC-1 (12288 elts)  : W1a(j), W1b(j), W2(j-1)            (24 KB, half/half/P16)
//   tail (4096 elts)          : W2(nC-1)                           (8 KB, P16)
// Grid: (nC * 3) blocks x 256 threads.
__global__ void __launch_bounds__(256, 4)
packGlu256_80K(const half* __restrict__ W1, const half* __restrict__ W2, uint16_t* __restrict__ out, int I) {
#if LF_GLU256_80_DEV
  const int nC = I >> 4;
  const int b = (int)blockIdx.x;
  const int j = b / 3;
  const int part = b - j * 3;
  const int t = threadIdx.x;
  const size_t strideW1 = (size_t)(2 * I);

  if (part < 2) {
    const int h = t >> 4, ki = t & 15;
    const size_t baseOut = (j == 0) ? (size_t)part * 4096u
                                    : (size_t)8192u + (size_t)(j - 1) * 12288u + (size_t)part * 4096u;
    uint16_t* dst = out + baseOut;
    const size_t col = (size_t)part * (size_t)I + (size_t)(j * 16 + h);
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      half w = W1[(size_t)(ks * 16 + ki) * strideW1 + col];
      dst[ks * 256 + h * 16 + ki] = *reinterpret_cast<const uint16_t*>(&w);
    }
  } else {
    const int ci = t >> 4, h = t & 15;
    const size_t baseOut = (j + 1 < nC) ? ((size_t)16384u + (size_t)j * 12288u)
                                        : ((size_t)8192u + (size_t)(nC - 1) * 12288u);
    uint16_t* dst = out + baseOut;
    const size_t row = (size_t)(j * 16 + h);
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      half w = W2[row * 256u + (size_t)(q * 16 + ci)];
#if LF_PAIR_FP16
      dst[q * 256 + ci * 16 + h] = *reinterpret_cast<const uint16_t*>(&w);
#else
      __nv_bfloat16 bf = __float2bfloat16(__half2float(w));
      dst[q * 256 + ci * 16 + h] = *reinterpret_cast<const uint16_t*>(&bf);
#endif
    }
  }
#else
  (void)W1; (void)W2; (void)out; (void)I;
#endif
}

// Single-kernel C=256 SwiGLU pair transition (BM=128, 8 warps, 1 CTA/SM, 48 KB SMEM, 0 B spills).
// IMPORTANT: x and dst intentionally omit __restrict__ because dst == x (in-place) and dst != x
// (Chai-1 parallel residual) are both supported.
__global__ void __launch_bounds__(256, 1)
glu256_80K(const P16* x, const float* __restrict__ lnS, const float* __restrict__ lnO,
           const uint16_t* __restrict__ Wpk, P16* dst, size_t rows, int I) {
#if LF_GLU256_80_DEV
  extern __shared__ __align__(16) unsigned char sm_g256[];
  const uint32_t sb = su32(sm_g256);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t row0 = (size_t)blockIdx.x * 128u;
  if (row0 >= rows) return;

  const int row_cp = tid >> 1, k8_cp = tid & 1;
  const uint16_t* pW = Wpk + (size_t)row_cp * 16u + (size_t)k8_cp * 8u;
  const uint32_t dW = sb + 2u * (uint32_t)sw16(row_cp, k8_cp);
  const int nC = I >> 4;

  // Prefetch W1(0) (16 KB) into stage 0 [0..16 KB) overlapped with LayerNorm in [16..48 KB).
#pragma unroll
  for (int it = 0; it < 4; ++it) cp16_ca(dW + (uint32_t)it * 4096u, pW + it * 2048);
  cp_commit();
  pW += 8192;

  // Batched LDG.128 / STS.128 LayerNorm into 32 KB scratch (2 rounds x 64 rows -> xa[16][4]).
  uint32_t xa[16][4];
  {
    uint16_t* Xs = reinterpret_cast<uint16_t*>(sm_g256 + 16384);
    const float4 sLo = *reinterpret_cast<const float4*>(lnS + lane * 8);
    const float4 sHi = *reinterpret_cast<const float4*>(lnS + lane * 8 + 4);
    const float4 oLo = *reinterpret_cast<const float4*>(lnO + lane * 8);
    const float4 oHi = *reinterpret_cast<const float4*>(lnO + lane * 8 + 4);
    const int aR = lane & 15, aK8 = lane >> 4;
#pragma unroll 1
    for (int rd = 0; rd < 2; ++rd) {
      for (int base = 0; base < 8; base += 4) {
        uint4 raw[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          size_t gr = row0 + (size_t)rd * 64u + (size_t)(warp * 8 + base + b);
          raw[b] = (gr < rows) ? *reinterpret_cast<const uint4*>(x + gr * 256u + (size_t)(lane * 8))
                               : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          int lr = warp * 8 + base + b;
          float2 p0 = p2f(*reinterpret_cast<const P162*>(&raw[b].x));
          float2 p1 = p2f(*reinterpret_cast<const P162*>(&raw[b].y));
          float2 p2 = p2f(*reinterpret_cast<const P162*>(&raw[b].z));
          float2 p3 = p2f(*reinterpret_cast<const P162*>(&raw[b].w));
          float sum = (p0.x + p0.y + p1.x + p1.y) + (p2.x + p2.y + p3.x + p3.y);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
          float mean = sum * (1.f / 256.f);
          p0.x -= mean; p0.y -= mean; p1.x -= mean; p1.y -= mean;
          p2.x -= mean; p2.y -= mean; p3.x -= mean; p3.y -= mean;
          float var = (p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y)
                    + (p2.x * p2.x + p2.y * p2.y + p3.x * p3.x + p3.y * p3.y);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
          float inv = rsqrtf(var * (1.f / 256.f) + 1e-5f);
          uint4 out;
          out.x = packH2(fmaf(p0.x * inv, sLo.x, oLo.x), fmaf(p0.y * inv, sLo.y, oLo.y));
          out.y = packH2(fmaf(p1.x * inv, sLo.z, oLo.z), fmaf(p1.y * inv, sLo.w, oLo.w));
          out.z = packH2(fmaf(p2.x * inv, sHi.x, oHi.x), fmaf(p2.y * inv, sHi.y, oHi.y));
          out.w = packH2(fmaf(p3.x * inv, sHi.z, oHi.z), fmaf(p3.y * inv, sHi.w, oHi.w));
          *reinterpret_cast<uint4*>(Xs + sw256(lr, lane)) = out;
        }
      }
      __syncthreads();
      if ((warp >> 2) == rd) {
        int myR = (warp & 3) * 16 + aR;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) ldsm4(xa[ks], su32(Xs + sw256(myR, ks * 2 + aK8)));
      }
      __syncthreads();
    }
  }

  // Stage 1 [24..48 KB) is now free: prefetch shifted stage 1 [W1a(1), W1b(1), W2(0)] (or tail W2(0) if nC == 1).
  if (nC > 1) {
#pragma unroll
    for (int it = 0; it < 6; ++it) cp16_ca(dW + STAGE_B + (uint32_t)it * 4096u, pW + it * 2048);
    cp_commit();
    pW += 12288;
  } else {
#pragma unroll
    for (int it = 0; it < 2; ++it) cp16_ca(dW + STAGE_B + (uint32_t)it * 4096u, pW + it * 2048);
    cp_commit();
  }

  const int bRow = (lane & 7) + 8 * (lane >> 4), bK8 = (lane >> 3) & 1;
  const uint32_t wB = sb + 2u * (uint32_t)sw16(bRow, bK8);

  float acc[32][4];
#pragma unroll
  for (int j = 0; j < 32; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

  // Prologue: wait for W1(0) in stage 0 while stage 1 stays in flight.
  cp_wait<1>();
  __syncthreads();

  uint32_t pa[4];
  {
    float fa[2][4] = {{0}}, fb[2][4] = {{0}};
    uint32_t ba[4], bb[4];
    ldsm4(ba, wB);
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      ldsm4(bb, wB + 8192u + (uint32_t)ks * 512u);
      mmaF16(fa[0], xa[ks], ba[0], ba[1]); mmaF16(fa[1], xa[ks], ba[2], ba[3]);
      if (ks + 1 < 16) ldsm4(ba, wB + (uint32_t)(ks + 1) * 512u);
      mmaF16(fb[0], xa[ks], bb[0], bb[1]); mmaF16(fb[1], xa[ks], bb[2], bb[3]);
    }
    pa[0] = packP2(silu_tanh(fa[0][0]) * fb[0][0], silu_tanh(fa[0][1]) * fb[0][1]);
    pa[1] = packP2(silu_tanh(fa[0][2]) * fb[0][2], silu_tanh(fa[0][3]) * fb[0][3]);
    pa[2] = packP2(silu_tanh(fa[1][0]) * fb[1][0], silu_tanh(fa[1][1]) * fb[1][1]);
    pa[3] = packP2(silu_tanh(fa[1][2]) * fb[1][2], silu_tanh(fa[1][3]) * fb[1][3]);
  }

  // Shifted 2-stage software-pipelined body: W1(j) (4 FP16 HMMAs) + W2(j-1) (2 P16 HMMAs) grouped
  // to minimize TC mode switching, cp.async(j+1) hidden in ks=2..7, SiLU(j) overlapped with q=12..15.
  auto runShifted = [&](auto curOffTag, auto nxtOffTag, auto isLastTag) {
    constexpr uint32_t CUR = decltype(curOffTag)::value;
    constexpr uint32_t NXT = decltype(nxtOffTag)::value;
    constexpr bool IS_LAST = decltype(isLastTag)::value;

    cp_wait<0>();
    __syncthreads();

    float fa[2][4] = {{0}}, fb[2][4] = {{0}};
    uint32_t ba[4], bb[4], w2[4];
    ldsm4(ba, wB + CUR);
    ldsm4(w2, wB + CUR + 16384u);

    constexpr int CP_N = IS_LAST ? 2 : 6;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      ldsm4(bb, wB + CUR + 8192u + (uint32_t)ks * 512u);
      mmaF16(fa[0], xa[ks], ba[0], ba[1]);
      mmaF16(fa[1], xa[ks], ba[2], ba[3]);
      if (ks + 1 < 16) ldsm4(ba, wB + CUR + (uint32_t)(ks + 1) * 512u);
      mmaF16(fb[0], xa[ks], bb[0], bb[1]);
      mmaF16(fb[1], xa[ks], bb[2], bb[3]);
      if (ks < 12) {
        mmaP16(acc[2 * ks],     pa, w2[0], w2[1]);
        mmaP16(acc[2 * ks + 1], pa, w2[2], w2[3]);
        if (ks + 1 < 12) ldsm4(w2, wB + CUR + 16384u + (uint32_t)(ks + 1) * 512u);
      }
      if (ks >= 2 && ks < 2 + CP_N) {
        int it = ks - 2;
        cp16_ca(dW + NXT + (uint32_t)it * 4096u, pW + it * 2048);
        if (it + 1 == CP_N) {
          cp_commit();
          if constexpr (!IS_LAST) pW += 12288;
        }
      }
    }

    ldsm4(w2, wB + CUR + 16384u + 12u * 512u);
    float g0 = silu_tanh(fa[0][0]) * fb[0][0], g1 = silu_tanh(fa[0][1]) * fb[0][1];
    mmaP16(acc[24], pa, w2[0], w2[1]); mmaP16(acc[25], pa, w2[2], w2[3]);
    ldsm4(w2, wB + CUR + 16384u + 13u * 512u);
    float g2 = silu_tanh(fa[0][2]) * fb[0][2], g3 = silu_tanh(fa[0][3]) * fb[0][3];
    mmaP16(acc[26], pa, w2[0], w2[1]); mmaP16(acc[27], pa, w2[2], w2[3]);
    ldsm4(w2, wB + CUR + 16384u + 14u * 512u);
    float g4 = silu_tanh(fa[1][0]) * fb[1][0], g5 = silu_tanh(fa[1][1]) * fb[1][1];
    mmaP16(acc[28], pa, w2[0], w2[1]); mmaP16(acc[29], pa, w2[2], w2[3]);
    ldsm4(w2, wB + CUR + 16384u + 15u * 512u);
    float g6 = silu_tanh(fa[1][2]) * fb[1][2], g7 = silu_tanh(fa[1][3]) * fb[1][3];
    mmaP16(acc[30], pa, w2[0], w2[1]); mmaP16(acc[31], pa, w2[2], w2[3]);
    pa[0] = packP2(g0, g1); pa[1] = packP2(g2, g3);
    pa[2] = packP2(g4, g5); pa[3] = packP2(g6, g7);
  };

  using U0 = std::integral_constant<uint32_t, 0u>;
  using U1 = std::integral_constant<uint32_t, STAGE_B>;
  int j = 1;
  for (; j + 1 < nC; j += 2) {
    runShifted(U1{}, U0{}, std::false_type{});
    if (j + 2 < nC) runShifted(U0{}, U1{}, std::false_type{});
    else            runShifted(U0{}, U1{}, std::true_type{});
  }
  if (j < nC) runShifted(U1{}, U0{}, std::true_type{});

  // Drain tail W2(nC-1) from stage (nC & 1 ? 1 : 0).
  cp_wait<0>();
  __syncthreads();
  {
    const uint32_t pW2 = wB + ((nC & 1) ? STAGE_B : 0u);
    uint32_t w2[2][4];
    ldsm4(w2[0], pW2);
#pragma unroll
    for (int q = 0; q < 16; ++q) {
      int cur = q & 1;
      if (q + 1 < 16) ldsm4(w2[cur ^ 1], pW2 + (uint32_t)(q + 1) * 512u);
      mmaP16(acc[2 * q],     pa, w2[cur][0], w2[cur][1]);
      mmaP16(acc[2 * q + 1], pa, w2[cur][2], w2[cur][3]);
    }
  }

  // Exact FP32 residual epilogue (4 halves x 64 cols, batched 4 LDG.128 overlapped with STS.64).
  __syncthreads();
  constexpr int LDY = 68;
  float* Ys = reinterpret_cast<float*>(sm_g256) + warp * 16 * LDY;
  const int g = lane >> 2, tig = lane & 3, rl0 = lane >> 3, cl = (lane & 7) * 8;
#pragma unroll
  for (int hh = 0; hh < 4; ++hh) {
    const int cBase = hh * 64 + cl;
    uint4 dv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      size_t r = row0 + (size_t)warp * 16u + (size_t)(i * 4 + rl0);
      dv[i] = (r < rows) ? *reinterpret_cast<const uint4*>(dst + r * 256u + (size_t)cBase)
                         : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int e8 = 0; e8 < 8; ++e8) {
      int et = hh * 8 + e8, c8 = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c8)       = make_float2(acc[et][0], acc[et][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c8) = make_float2(acc[et][2], acc[et][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      size_t r = row0 + (size_t)warp * 16u + (size_t)(i * 4 + rl0);
      if (r < rows) {
        const float* yp = Ys + (i * 4 + rl0) * LDY + cl;
        float4 y0 = *reinterpret_cast<const float4*>(yp), y1 = *reinterpret_cast<const float4*>(yp + 4);
        float2 d0 = p2f(*reinterpret_cast<const P162*>(&dv[i].x));
        float2 d1 = p2f(*reinterpret_cast<const P162*>(&dv[i].y));
        float2 d2 = p2f(*reinterpret_cast<const P162*>(&dv[i].z));
        float2 d3 = p2f(*reinterpret_cast<const P162*>(&dv[i].w));
        uint4 ov;
        ov.x = packP2(d0.x + y0.x, d0.y + y0.y);
        ov.y = packP2(d1.x + y0.z, d1.y + y0.w);
        ov.z = packP2(d2.x + y1.x, d2.y + y1.y);
        ov.w = packP2(d3.x + y1.z, d3.y + y1.w);
        *reinterpret_cast<uint4*>(dst + r * 256u + (size_t)cBase) = ov;
      }
    }
    if (hh < 3) __syncwarp();
  }
#else
  (void)x; (void)lnS; (void)lnO; (void)Wpk; (void)dst; (void)rows; (void)I;
#endif
}

bool ready() {
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, glu256_80ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32 || p.ptxVersion < 80) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncGetAttributes(&a, glu256_80K) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(glu256_80K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_B) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

size_t packedBytes(int I) {
  return (size_t)(I >> 4) * (size_t)12288u * sizeof(uint16_t);
}

void pack(const half* W1, const half* W2, uint16_t* out, int I, cudaStream_t stream) {
  const int nC = I >> 4;
  packGlu256_80K<<<(unsigned)(nC * 3), 256, 0, stream>>>(W1, W2, out, I);
}

bool launch(const float* x, float* dst, const float* lnScale, const float* lnOffset,
            const uint16_t* Wpk, size_t rows, int I, cudaStream_t stream) {
  if (rows == 0 || I < 16 || (I & 15) != 0) return false;
  const unsigned grid = (unsigned)((rows + 127u) / 128u);
  glu256_80K<<<grid, 256, SMEM_B, stream>>>(
      reinterpret_cast<const P16*>(x), lnScale, lnOffset, Wpk, reinterpret_cast<P16*>(dst), rows, I);
  return true;
}

}  // namespace glu256_80
#endif
