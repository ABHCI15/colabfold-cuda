// triattn_ada_f32_tu.cu - Ada Lovelace (sm_89, CUDA 12.8+) exact-FP32-PV E4M3 D=32 grid attention (--approx).
// Dedicated TU: zero register-pressure leakage into af3.cu; empty stubs on all non-sm_89 archs & CUDA < 12.8.
#include "triattn_ada_f32.h"
#if LF_TRIATTN_ADA_F32
#include <cmath>
#include <type_traits>

namespace ada_f32 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define ADA_F32_DEV 1
#else
#define ADA_F32_DEV 0
#endif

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

#if ADA_F32_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float t0, t1;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(t0), "+f"(d2), "=f"(t1)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(t0), "f"(t1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) { uint32_t d; asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(x)); return d; }
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) { unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d; }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 x) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&x)); return u; }
__device__ __forceinline__ uint32_t pack2f(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ uint32_t pack2bf(float a, float b) { __nv_bfloat162 x = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ uint32_t maxU(uint32_t a, uint32_t b) { return asU32(__hmax2(asH2(a), asH2(b))); }
__device__ __forceinline__ float sigmF(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t half2ExpCarry(uint32_t u) { return (u & 0x7C007C00u) + 0x04000400u; }
__device__ __forceinline__ bool badBf2(uint32_t u) { return ((u & 0x7F80u) == 0x7F80u) || (((u >> 16) & 0x7F80u) == 0x7F80u); }
#endif

// Exact FP32-accum mma8f PV + exact FP32 mma8f_lsum + exact SFU ex2 + 0-ULP rescale skip + KITE ovf traps.
// Compact Q+Gate input [rows, n, 2*W], E4M3 K8 [rows, n, W], VT16 E4M3 Vt8 [rows, W, NK], direct or transposed BF16 out.
template <int WARPS, int MT, int RR, int MINB, bool TR_OUT>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8AdaF32K(const half* qg, const uint8_t* K8, const uint8_t* Vt8,
              const half* bias, int biasStride, __nv_bfloat16* out,
              int n, int NK, int heads, size_t rows, float scale, int sw, unsigned* pvOvf) {
#if ADA_F32_DEV
  constexpr int BK = 64, D = 32, BQ = WARPS * MT * 16, NTR = WARPS * 32, NT = WARPS * RR * 32;
  constexpr int KT = BK * 32, VT = 32 * BK, BSZ = BQ * BK * 2;
  constexpr int SB = BSZ + RR * (KT + VT);
  extern __shared__ __align__(16) uint8_t f8Sm[];
  const uint32_t sb = su(f8Sm);

  const int tid = (int)threadIdx.x, lane = tid & 31, rg = tid / NTR, tr = tid % NTR;
  const int wq = tr >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const size_t perHead = (rows + RR - 1) / RR;

  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq), left = ph - group * (unsigned)sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * (unsigned)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + (blockIdx.y / (unsigned)heads);
  }
  const int h = (int)(b / (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t row0 = (size_t)(b % (unsigned)perHead) * RR;
  const size_t rowIdx = row0 + (size_t)rg;
  const bool live = rowIdx < rows;
  const size_t rl = live ? rowIdx : (rows - 1);
  const int W = heads * D;
  const bool warpLive = q0 + wq * (MT * 16) < n;

  auto kOff = [](int key, int half16) -> uint32_t { return (uint32_t)(key * 32 + ((half16 ^ ((key >> 2) & 1)) << 4)); };
  auto vOff = [](int dim, int q16)    -> uint32_t { return (uint32_t)(dim * BK + ((q16 ^ ((dim >> 1) & 3)) << 4)); };
  auto bOff = [](int r, int c8)       -> uint32_t { return (uint32_t)(r * BK * 2 + ((c8 ^ (r & 7)) << 4)); };

  const uint8_t* K8H = K8 + h * 32;
  const uint8_t* Vt8H = Vt8 + (size_t)(h * 32) * NK;
  const half* biasH = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, uint32_t sOff, bool isTail) {
    const uint32_t ksOff = sOff + (uint32_t)(BSZ + rg * (KT + VT));
    const uint32_t vsOff = ksOff + (uint32_t)KT;
    constexpr int K_ITERS = (128 + NTR - 1) / NTR;
#pragma unroll
    for (int it = 0; it < K_ITERS; ++it) {
      const int u = tr + it * NTR;
      if (128 % NTR == 0 || u < 128) {
        const int kJj = u >> 1, kC = u & 1;
        const bool okK = !isTail || (j0 + kJj < n);
        cpAsync16(ksOff + kOff(kJj, kC), okK ? (K8H + (rl * n + (size_t)(j0 + kJj)) * (size_t)W + kC * 16) : K8H, okK);
        const int vDm = u >> 2, vC = u & 3;
        cpAsync16(vsOff + vOff(vDm, vC), Vt8H + (rl * W + (size_t)vDm) * (size_t)NK + j0 + vC * 16, true);
      }
    }
    constexpr int B_ITERS = (BQ * 8 + NT - 1) / NT;
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
      const int u = tid + it * NT;
      if ((BQ * 8) % NT == 0 || u < BQ * 8) {
        const int qi = u >> 3, c8 = u & 7, qr = q0 + qi;
        const bool ok = (qr < n) && (!isTail || (j0 + c8 * 8 < n));
        cpAsync16(sOff + bOff(qi, c8), ok ? (biasH + (size_t)qr * biasStride + j0 + c8 * 8) : biasH, ok);
      }
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  issue(0, sb, tiles == 1);

  uint32_t qa[MT][4];
  {
    const float qs = scale * LOG2E;
    const half* qBase = qg + (rl * (size_t)n) * (size_t)(2 * W) + h * 32;
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      const half* p = qBase + (size_t)qi * (size_t)(2 * W) + e;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(p));
      const float2 c = __half22float2(*reinterpret_cast<const half2*>(p + 2));
      return e4m3x2(pack2f(a.x * qs, a.y * qs)) | (e4m3x2(pack2f(c.x * qs, c.y * qs)) << 16);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t);      qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = q4(qb, 16 + 4 * t); qa[m][3] = q4(qb + 8, 16 + 4 * t);
    }
  }

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  float mx[MT][2];
  uint32_t scoreCarry = 0u;
#pragma unroll
  for (int m = 0; m < MT; ++m) mx[m][0] = mx[m][1] = -INFINITY;

  const uint32_t bRowOff = (uint32_t)(((lane & 7) + ((lane >> 3) & 1) * 8) * (BK * 2));
  const uint32_t kLane = (uint32_t)((((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4));

  for (int jb = 0; jb < tiles; ++jb) {
    const int j0 = jb * BK;
    const bool isLast = (jb == tiles - 1);
    const uint32_t sOff = sb + (uint32_t)((jb & 1) * SB);
    cpWait<0>(); __syncthreads();
    if (!isLast) issue(j0 + BK, sb + (uint32_t)(((jb + 1) & 1) * SB), jb + 2 >= tiles);
    if (!warpLive) continue;

    const uint32_t ksOff = sOff + (uint32_t)(BSZ + rg * (KT + VT)) + kLane;
    const uint32_t vsOff = sOff + (uint32_t)(BSZ + rg * (KT + VT) + KT);

    uint32_t pa[2][MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t sh[8][2];
      const uint32_t bmOff = sOff + (uint32_t)((wq * MT + m) * 16 * (BK * 2)) + bRowOff;
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t kb[4], r4[4];
        ldsm4(kb, ksOff + (uint32_t)(np * 512));
        const uint32_t bSw = (uint32_t)(((np * 2 + (lane >> 4)) ^ (lane & 7)) << 4);
        ldsm4(r4, bmOff + bSw);
        sh[np * 2][0] = r4[0]; sh[np * 2][1] = r4[1];
        sh[np * 2 + 1][0] = r4[2]; sh[np * 2 + 1][1] = r4[3];
        mma8h(sh[np * 2],     qa[m], kb[0], kb[1]);
        mma8h(sh[np * 2 + 1], qa[m], kb[2], kb[3]);
      }
      {
        const int i0s = q0 + (wq * MT + m) * 16 + g, i1s = i0s + 8;
        const uint32_t rowM0 = (live && i0s < n) ? 0x80008000u : 0u;
        const uint32_t rowM1 = (live && i1s < n) ? 0x80008000u : 0u;
        if (__builtin_expect(!isLast, 1)) {
          uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) { c0 |= half2ExpCarry(sh[nt][0]); c1 |= half2ExpCarry(sh[nt][1]); }
          scoreCarry |= (c0 & rowM0) | (c1 & rowM1);
        } else {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = j0 + nt * 8 + t * 2;
            const uint32_t km = ((jg < n) ? 0x00008000u : 0u) | ((jg + 1 < n) ? 0x80000000u : 0u);
            scoreCarry |= (half2ExpCarry(sh[nt][0]) & rowM0 & km) | (half2ExpCarry(sh[nt][1]) & rowM1 & km);
            if (jg >= n) { sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
      uint32_t x0 = sh[0][0], x1 = sh[0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = maxU(x0, sh[nt][0]); x1 = maxU(x1, sh[nt][1]); }
      const __half2 h0 = asH2(x0), h1 = asH2(x1);
      float t0 = fmaxf(__low2float(h0), __high2float(h0));
      float t1 = fmaxf(__low2float(h1), __high2float(h1));
      const bool needRescale = (jb == 0) || !(t0 <= mx[m][0]) || !(t1 <= mx[m][1]);
      if (__any_sync(~0u, needRescale)) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        const float n0 = __half2float(__float2half(fmaxf(mx[m][0], t0)));
        const float n1 = __half2float(__float2half(fmaxf(mx[m][1], t1)));
        const float c0 = exp2f(mx[m][0] - n0), c1 = exp2f(mx[m][1] - n1);
        mx[m][0] = n0; mx[m][1] = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[m][et][0] *= c0; o[m][et][1] *= c0; o[m][et][2] *= c1; o[m][et][3] *= c1; }
        lsum[m][0] *= c0; lsum[m][1] *= c1;
      }
      const __half2 hn0 = __float2half2_rn(mx[m][0] - 8.f);
      const __half2 hn1 = __float2half2_rn(mx[m][1] - 8.f);
      auto e = [&](int nt, int hr) -> uint32_t {
        return e4m3x2(ex2h2(asU32(__hsub2(asH2(sh[nt][hr]), hr ? hn1 : hn0))));
      };
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        pa[kt][m][0] = e(4 * kt, 0)     | (e(4 * kt + 1, 0) << 16);
        pa[kt][m][1] = e(4 * kt, 1)     | (e(4 * kt + 1, 1) << 16);
        pa[kt][m][2] = e(4 * kt + 2, 0) | (e(4 * kt + 3, 0) << 16);
        pa[kt][m][3] = e(4 * kt + 2, 1) | (e(4 * kt + 3, 1) << 16);
        mma8f_lsum(lsum[m][0], lsum[m][1], pa[kt][m], 0x38383838u, 0x38383838u);
      }
      asm volatile("" : "+r"(pa[0][m][0]), "+r"(pa[0][m][1]), "+r"(pa[0][m][2]), "+r"(pa[0][m][3]),
                        "+r"(pa[1][m][0]), "+r"(pa[1][m][1]), "+r"(pa[1][m][2]), "+r"(pa[1][m][3]));
    }
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        const int dim = et * 8 + (mi >> 1) * 8 + l7;
        ldsm4(vb, vsOff + vOff(dim, kt * 2 + (mi & 1)));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma8f(o[m][et],     pa[kt][m], vb[0], vb[1]);
          mma8f(o[m][et + 1], pa[kt][m], vb[2], vb[3]);
        }
      }
    }
  }

  __syncthreads();
  if (!live || !warpLive) return;
  uint8_t* Os = f8Sm + (size_t)(tid >> 5) * (16 * 64);
  bool ovfFlag = (scoreCarry != 0u);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float inv0 = 1.f / lsum[m][0], inv1 = 1.f / lsum[m][1];
    const int i0 = q0 + (wq * MT + m) * 16 + g, i1 = i0 + 8;
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + t * 2;
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(qg + ((rl * n + i0) * (size_t)(2 * W)) + (size_t)W + h * 32 + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(qg + ((rl * n + i1) * (size_t)(2 * W)) + (size_t)W + h * 32 + e) : half2{};
      const float2 fa = __half22float2(ga), fb = __half22float2(gb);
      const uint32_t z0 = pack2bf(o[m][et][0] * inv0 * sigmF(fa.x), o[m][et][1] * inv0 * sigmF(fa.y));
      const uint32_t z1 = pack2bf(o[m][et][2] * inv1 * sigmF(fb.x), o[m][et][3] * inv1 * sigmF(fb.y));
      if (i0 < n) ovfFlag |= badBf2(z0);
      if (i1 < n) ovfFlag |= badBf2(z1);
      *reinterpret_cast<uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + t * 4)       = z0;
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + t * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u >> 2, c = u & 3, q = q0 + (wq * MT + m) * 16 + r;
      if (q < n) {
        const size_t outIdx = TR_OUT ? ((size_t)q * rows + rl) : (rl * (size_t)n + (size_t)q);
        *reinterpret_cast<uint4*>(out + outIdx * (size_t)W + h * 32 + c * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      }
    }
    __syncwarp();
  }
  if (__builtin_expect(__any_sync(~0u, ovfFlag) != 0, 0) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)scale; (void)sw; (void)pvOvf;
#endif
}

bool ready() {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  RelaxedCaptureGuard cg;
  auto cfg = [](auto fn, size_t sm) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess || a.binaryVersion != 89 || a.ptxVersion < 89 || a.numRegs <= 4) return false;
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
           cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) == cudaSuccess;
  };
  if (!cfg(flash8AdaF32K<2, 2, 4, 2, false>, SMEM_SHORT) || !cfg(flash8AdaF32K<2, 2, 4, 2, true>, SMEM_SHORT) ||
      !cfg(flash8AdaF32K<4, 2, 4, 1, false>, SMEM_LONG)  || !cfg(flash8AdaF32K<4, 2, 4, 1, true>, SMEM_LONG)) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
#else
  return false;
#endif
}

void launchFlash8AdaF32(bool trOut,
                        const half* qg, const uint8_t* K8, const uint8_t* Vt8,
                        const half* bias, int biasStride, __nv_bfloat16* out,
                        int n, int NK, int heads, size_t rows, float scale,
                        int sw, unsigned* pvOvf, cudaStream_t stream) {
  auto go = [&](auto wTag, auto mTag, auto bTag, auto trTag) {
    constexpr int W = decltype(wTag)::value;
    constexpr int M = decltype(mTag)::value;
    constexpr int MB = decltype(bTag)::value;
    constexpr bool TR = decltype(trTag)::value;
    constexpr int RR = 4, BQ = W * M * 16;
    constexpr size_t SM = 2 * (size_t)(BQ * 64 * 2 + RR * 4096);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((rows + RR - 1) / RR) * (size_t)heads));
    flash8AdaF32K<W, M, RR, MB, TR><<<grid, W * RR * 32, SM, stream>>>(
        qg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, sw, pvOvf);
  };
  auto goTr = [&](auto wTag, auto mTag, auto bTag) {
    if (trOut) go(wTag, mTag, bTag, std::true_type{});
    else       go(wTag, mTag, bTag, std::false_type{});
  };
  if (n >= BQ_LONG_MIN_N)
    goTr(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
  else
    goTr(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
}

}  // namespace ada_f32
#endif
