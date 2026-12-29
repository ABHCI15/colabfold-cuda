// sm_80 (A100 / A30) fused BF16 training kernels for Pairformer / Evoformer (Wave-3 v3):
//   - gtFwdFused80K      : 2Mx4N warp-tiled fused LayerNorm + W1 + SwiGLU + W2 + coalesced float4 residual
//   - gtBwdChunk80K<DX>  : 2Mx4N warp-tiled chunked W1 recompute + dg + SwiGLU bwd + dxn (BF16-rounded) + FUSED lnBackward
//                          (deletes dxnC buffer and 5-8 lnBackward launches; FixedSum deterministic!)
//   - triProj80K         : BM=128 BK=32 cp.async TriMul fused projection (2 CTAs/SM)
//   - outGateDpoBf8K     : lightweight TriMul dpo = dout * og (defers dgl to chunked phase)
//   - triMergeDxLn80K    : 43 KB aliased-SMEM (3 CTAs/SM!) mega-fused TriMul mergeGateBwd + outGateBwd
//                          + dxn=dpre@W^T (batched LDSM, BF16-rounded) + FUSED lnBackward
//   - triMergeOutBwd80K  : sm_75-portable fallback for chunked TriMul dpre prep
//   - lnFwd128K          : single-pass bit-exact stride-32 LayerNorm forward for C=128 (non-transposed rows, inner==0)
//
// Guarded under LF_GRAD_FUSE80 (default 0) and per-device capture-safe sm_80 (cc == 80, ptxVersion == 80) +
// __CUDA_ARCH__ >= 800 checks (optional LF_GRAD_FUSE80_ALLOW_SM86=1 for sm_86 unit-test coverage).
#pragma once
#include <array>
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>

#ifndef LF_GRAD_FUSE80
#define LF_GRAD_FUSE80 0
#endif
#ifndef LF_GRAD_FUSE80_ALLOW_SM86
#define LF_GRAD_FUSE80_ALLOW_SM86 0
#endif

#if LF_GRAD_FUSE80 && !defined(GRAD_F64)

namespace grad {
namespace fuse80 {

// Thread-local dispatch trace for gates (zero runtime overhead on host; confirms each path fired).
enum SeenBits : unsigned {
  SEEN_GT_FWD         = 1u << 0,
  SEEN_GT_BWD_BF      = 1u << 1,
  SEEN_GT_BWD_F32     = 1u << 2,
  SEEN_TRI_PROJ       = 1u << 3,
  SEEN_TRI_MERGE_MEGA = 1u << 4,
  SEEN_TRI_MERGE_FALL = 1u << 5,
  SEEN_LN_FWD_128     = 1u << 6,
  SEEN_GRID_GATE8     = 1u << 7,
};
inline thread_local unsigned FUSE80_SEEN = 0;

// Per-device hardware & loaded-code check: strictly sm_80 (cc == 80, ptxVersion == 80) in production
// (A100/A30 are the measured 164 KB SMEM cards; gtBwdChunk80K at 76.3 KB drops to 1 CTA/SM on sm_86).
// Clears any sticky CUDA error so callers can cleanly fall back.
inline bool deviceOk(int dev, const void* fn, size_t needSmem = 0) {
  int maj = 0, min = 0, optin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int cc = maj * 10 + min;
#if LF_GRAD_FUSE80_ALLOW_SM86
  if (cc != 80 && cc != 86) return false;
#else
  if (cc != 80) return false;
#endif
  if ((size_t)optin < needSmem) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
#if LF_GRAD_FUSE80_ALLOW_SM86
  return attr.ptxVersion >= 80 && attr.ptxVersion < 89;
#else
  return attr.ptxVersion == 80;
#endif
}

template <class Fn>
inline bool prepKernel(int dev, Fn fn, size_t needSmem, bool setAttr) {
  if (!deviceOk(dev, reinterpret_cast<const void*>(fn), needSmem)) return false;
  if (setAttr && cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)needSmem) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

// Per-device, thread-safe, CUDA-graph-capture-safe initializer (returns 0 on failure or active capture while cold;
// otherwise 0x80u | init-result bitmask).
template <class InitFn>
inline uint8_t getState(std::mutex& mu, std::array<std::atomic<uint8_t>, 64>& cache,
                        cudaStream_t stream, InitFn&& initFn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    cudaGetLastError();
    return 0;
  }
  uint8_t st = dev < (int)cache.size() ? cache[dev].load(std::memory_order_acquire) : uint8_t(0);
  if (st & 0x80u) return st;
  std::lock_guard<std::mutex> hold(mu);
  st = dev < (int)cache.size() ? cache[dev].load(std::memory_order_relaxed) : uint8_t(0);
  if (st & 0x80u) return st;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  if (cs != cudaStreamCaptureStatusNone) return 0;
  st = (uint8_t)(0x80u | (initFn(dev) & 0x7fu));
  if (dev < (int)cache.size()) cache[dev].store(st, std::memory_order_release);
  return st;
}

__device__ __forceinline__ float bfr80(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float sig80(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t packBf2(float a, float b) {
  const __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint2 packBf4(const float* f) {
  return make_uint2(packBf2(f[0], f[1]), packBf2(f[2], f[3]));
}
__device__ __forceinline__ void unpackBf4(const uint2& v, float* f) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xffff0000u);
}
__device__ __forceinline__ void unpackBf8(const uint4& v, float* f) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i]     = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint4 packBf8(const float* f) {
  return make_uint4(packBf2(f[0], f[1]), packBf2(f[2], f[3]), packBf2(f[4], f[5]), packBf2(f[6], f[7]));
}
__device__ __forceinline__ void addFx80(float* p, unsigned long long* f, float v) {
  if (f) atomicAdd(f, (unsigned long long)__double2ll_rn((double)v * 1099511627776.0));
  else atomicAdd(p, v);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool p) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  const int n = p ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cpCommit80() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cpWait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void cpWait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ void ldA4(uint32_t* r, const uint16_t* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// Load [K=16, N=8] col-major from row-major SMEM [K][ld]
__device__ __forceinline__ void ldBT2(uint32_t& b0, uint32_t& b1, const uint16_t* s, int k, int n, int ld) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(s + (k + (threadIdx.x & 15)) * ld + n);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
}
// Load [K=16, N=8] col-major from row-major SMEM W[N][ld] (i.e. W^T without transpose!)
__device__ __forceinline__ void ldBN2(uint32_t& b0, uint32_t& b1, const uint16_t* s, int k, int n, int ld) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(
      s + (n + (threadIdx.x & 7)) * ld + k + ((threadIdx.x >> 3) & 1) * 8);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ---------------------------------------------------------------------------
// 1. Fused GatedTransition Forward v3 (C=128, F%32==0, no biases, non-trans W1/W2)
//    2 M-warps x 4 N-warps (2x B-operand reuse in BOTH W1 and W2 MMAs!),
//    fast-rcp sigmoid, coalesced float4 epilogue via SMEM,
//    SMEM = 49,664 B (48.5 KB), __launch_bounds__(256, 2) -> 3 CTAs/SM on 164 KB sm_80!
// ---------------------------------------------------------------------------
struct GtFwd80Params {
  const float* x;          // [rows, 128] FP32 input
  const float* lnG;        // [128] optional scale
  const float* lnB;        // [128] optional offset
  const __nv_bfloat16* W1; // [128, 2*F] BF16
  const __nv_bfloat16* W2; // [F, 128] BF16
  const float* residIn;    // [rows, 128] optional residual base (overrides beta*out)
  __nv_bfloat16* xb;       // [rows, 128] BF16 normalized input (saved for bwd)
  float* mean;             // [rows]
  float* rstd;             // [rows]
  float* out;              // [rows, 128] FP32 output
  size_t rows;
  int F;
  float eps;
  float beta;
};

__host__ __device__ constexpr size_t gtFwd80Smem() {
  return 2 * (64 * 136 + 2 * 64 * 72 + 64 * 40 + 32 * 136);  // 49,664 B (fits OutS[64][132]*4 = 33,792 B in epilogue)
}

__global__ void __launch_bounds__(256, 2) gtFwdFused80K(GtFwd80Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64, C = 128, LA = 136, LB1 = 72, LG = 40, LW2 = 136;
  extern __shared__ __align__(16) uint16_t sm[];
  uint16_t* As  = sm;                     // [64][136]
  uint16_t* W1s = As + BM * LA;           // [2][64][72]
  uint16_t* Gs  = W1s + 2 * 64 * LB1;     // [64][40]
  uint16_t* W2s = Gs + BM * LG;           // [32][136]

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp >> 2, wn = warp & 3;   // 2 M-warps (32 rows each) x 4 N-warps
  // Phase 1: Fused LayerNorm (8 warps, 8 rows per warp, float4 contiguous load!)
  {
    const size_t r0 = (size_t)blockIdx.x * BM;
    if (r0 >= p.rows) return;
    const float4 gv = p.lnG ? reinterpret_cast<const float4*>(p.lnG)[lane] : make_float4(1.f, 1.f, 1.f, 1.f);
    const float4 bv = p.lnB ? reinterpret_cast<const float4*>(p.lnB)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    for (int r = warp; r < BM; r += 8) {
      const size_t gr = r0 + (size_t)r;
      if (gr < p.rows) {
        const float4 xv = reinterpret_cast<const float4*>(p.x + gr * C)[lane];
        float s = xv.x + xv.y + xv.z + xv.w;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mu = s * (1.f / 128.f);
        const float d0 = xv.x - mu, d1 = xv.y - mu, d2 = xv.z - mu, d3 = xv.w - mu;
        float v = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
        const float rs = rsqrtf(v * (1.f / 128.f) + p.eps);
        if (lane == 0) { p.mean[gr] = mu; p.rstd[gr] = rs; }
        float yn[4] = {
            d0 * rs * gv.x + bv.x, d1 * rs * gv.y + bv.y,
            d2 * rs * gv.z + bv.z, d3 * rs * gv.w + bv.w};
        const uint2 yb = packBf4(yn);
        *reinterpret_cast<uint2*>(As + r * LA + lane * 4) = yb;
        *reinterpret_cast<uint2*>(p.xb + gr * C + lane * 4) = yb;
      } else {
        *reinterpret_cast<uint2*>(As + r * LA + lane * 4) = make_uint2(0u, 0u);
      }
    }
  }

  auto loadW1Half = [&](int st, int kBase, int f0) {
    uint16_t* dst = W1s + st * 64 * LB1;
    const uint16_t* W1p = reinterpret_cast<const uint16_t*>(p.W1);
    const int F = p.F, F2 = 2 * F;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int k = idx >> 3, c8 = idx & 7;
      const int col = (c8 < 4) ? (f0 + c8 * 8) : (F + f0 + (c8 - 4) * 8);
      cp16z(dst + k * LB1 + c8 * 8, W1p + (size_t)(kBase + k) * F2 + col, true);
    }
  };
  auto loadW2 = [&](int f0) {
    const uint16_t* W2p = reinterpret_cast<const uint16_t*>(p.W2);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int f = idx >> 4, c8 = idx & 15;
      cp16z(W2s + f * LW2 + c8 * 8, W2p + (size_t)(f0 + f) * C + c8 * 8, true);
    }
  };

  float outAcc[2][4][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      outAcc[m][j][0] = outAcc[m][j][1] = outAcc[m][j][2] = outAcc[m][j][3] = 0.f;

  // Prefetch f_tile=0, k=0..63
  loadW1Half(0, 0, 0);
  cpCommit80();

  for (int ft = 0; ft < (p.F >> 5); ++ft) {
    const int f0 = ft * 32;
    loadW1Half(1, 64, f0);
    cpCommit80();
    cpWait1();
    __syncthreads();

    float ha[2][4], hb[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      ha[m][0] = ha[m][1] = ha[m][2] = ha[m][3] = 0.f;
      hb[m][0] = hb[m][1] = hb[m][2] = hb[m][3] = 0.f;
    }

    // k = 0..63 from stage 0 (2x B-operand reuse, pipelined af0/af1 & b0/b1!)
    const uint16_t* B0 = W1s;
    const int aOff = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int aColBase = (lane >> 4) * 8;
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      uint32_t af0[4], af1[4], b0a, b1a, b0b, b1b;
      ldA4(af0, As + (wm * 32 + aOff) * LA + k + aColBase);
      ldA4(af1, As + (wm * 32 + 16 + aOff) * LA + k + aColBase);
      ldBT2(b0a, b1a, B0, k, wn * 8, LB1);
      ldBT2(b0b, b1b, B0, k, 32 + wn * 8, LB1);
      mma16(ha[0], af0, b0a, b1a); mma16(ha[1], af1, b0a, b1a);
      mma16(hb[0], af0, b0b, b1b); mma16(hb[1], af1, b0b, b1b);
    }

    // Prefetch W2 for this ft while waiting on stage 1
    loadW2(f0);
    cpCommit80();
    cpWait1();
    __syncthreads();

    // k = 64..127 from stage 1
    const uint16_t* B1 = W1s + 64 * LB1;
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      uint32_t af0[4], af1[4], b0a, b1a, b0b, b1b;
      ldA4(af0, As + (wm * 32 + aOff) * LA + (64 + k) + aColBase);
      ldA4(af1, As + (wm * 32 + 16 + aOff) * LA + (64 + k) + aColBase);
      ldBT2(b0a, b1a, B1, k, wn * 8, LB1);
      ldBT2(b0b, b1b, B1, k, 32 + wn * 8, LB1);
      mma16(ha[0], af0, b0a, b1a); mma16(ha[1], af1, b0a, b1a);
      mma16(hb[0], af0, b0b, b1b); mma16(hb[1], af1, b0b, b1b);
    }

    // Register SwiGLU -> store BF16 into Gs[64][40]
    const int g = lane >> 2, t = lane & 3;
    const int cG = wn * 8 + 2 * t;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wm * 32 + m * 16 + g + h * 8;
        const float a0 = bfr80(ha[m][2 * h]),     b0 = bfr80(hb[m][2 * h]);
        const float a1 = bfr80(ha[m][2 * h + 1]), b1 = bfr80(hb[m][2 * h + 1]);
        const float g0 = a0 / (1.f + __expf(-a0)) * b0;
        const float g1 = a1 / (1.f + __expf(-a1)) * b1;
        *reinterpret_cast<uint32_t*>(Gs + row * LG + cG) = packBf2(g0, g1);
      }
    }

    // Wait for W2 load; prefetch next ft's k=0..63 into stage 0!
    cpWait0();
    __syncthreads();
    if (ft + 1 < (p.F >> 5)) {
      loadW1Half(0, 0, f0 + 32);
      cpCommit80();
    }

    // W2 GEMM: outAcc[64, 128] += Gs[64, 32] @ W2s[32, 128] (2x B-operand reuse + batched LDSM!)
#pragma unroll
    for (int k = 0; k < 32; k += 16) {
      uint32_t gf0[4], gf1[4], b0[4], b1[4];
      ldA4(gf0, Gs + (wm * 32 + aOff) * LG + k + aColBase);
      ldA4(gf1, Gs + (wm * 32 + 16 + aOff) * LG + k + aColBase);
#pragma unroll
      for (int j = 0; j < 4; ++j) ldBT2(b0[j], b1[j], W2s, k, wn * 32 + j * 8, LW2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mma16(outAcc[0][j], gf0, b0[j], b1[j]);
        mma16(outAcc[1][j], gf1, b0[j], b1[j]);
      }
    }
    __syncthreads();
  }

  // Phase 3: Epilogue staged via dead SMEM -> coalesced float4 loads/stores!
  float* OutS = reinterpret_cast<float*>(sm);  // [64][132] = 33,792 B <= 49,664 B
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = wn * 32 + j * 8 + 2 * t;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wm * 32 + m * 16 + g + h * 8;
        *reinterpret_cast<float2*>(OutS + row * 132 + c) = make_float2(outAcc[m][j][2 * h], outAcc[m][j][2 * h + 1]);
      }
    }
  }
  __syncthreads();
  const size_t r0 = (size_t)blockIdx.x * BM;
  for (int r = warp; r < BM; r += 8) {
    const size_t gr = r0 + (size_t)r;
    if (gr < p.rows) {
      float4 v = reinterpret_cast<const float4*>(OutS + r * 132)[lane];
      if (p.residIn) {
        const float4 res = reinterpret_cast<const float4*>(p.residIn + gr * C)[lane];
        v.x += res.x; v.y += res.y; v.z += res.z; v.w += res.w;
      } else if (p.beta != 0.f) {
        const float4 res = reinterpret_cast<const float4*>(p.out + gr * C)[lane];
        v.x += p.beta * res.x; v.y += p.beta * res.y; v.z += p.beta * res.z; v.w += p.beta * res.w;
      }
      reinterpret_cast<float4*>(p.out + gr * C)[lane] = v;
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 2. Chunked Fused GatedTransition Backward v3 (C=128, F%32==0)
//    - 2 M-warps x 4 N-warps: 2x B-operand reuse on W1, W2, and W1^T (104 -> 88 LDSM!)
//    - fast-rcp sigmoid
//    - FUSED lnBackward epilogue (dx, dGamma, dBeta with FixedSum determinism!):
//      DELETES dxnC buffer and ALL chunked lnBackward launches!
//    - Optional dbCopy (written once on ft==0 from SMEM Ds, 0 extra global reads!)
//      for safe in-place dout==dx aliasing before mmATBf(gC, dbCopy, t2.w.g).
//    SMEM: 76,288 B (74.5 KB -> 2 CTAs/SM on 164 KB sm_80!)
// ---------------------------------------------------------------------------
template <class DX>
struct GtBwd80Params {
  const __nv_bfloat16* xb;       // [chunkRows, 128]
  const __nv_bfloat16* db;       // [chunkRows, 128]
  const __nv_bfloat16* W1;       // [128, 2*F]
  const __nv_bfloat16* W2;       // [F, 128]
  const float* lnX;              // [chunkRows, 128] FP32 input to LN
  const float* lnMean;           // [chunkRows]
  const float* lnRstd;           // [chunkRows]
  const float* lnG;              // [128] optional LN scale
  DX* dx;                        // [chunkRows, 128] running grad (accumulated!)
  float* lnDg;                   // [128] optional LN scale grad
  float* lnDb;                   // [128] optional LN offset grad
  unsigned long long* fxLnG;     // [128] optional FixedSum for lnDg
  unsigned long long* fxLnB;     // [128] optional FixedSum for lnDb
  __nv_bfloat16* dbCopy;         // [chunkRows, 128] optional copy of db (when db==dx && t2.w.g)
  __nv_bfloat16* gOut;           // [chunkRows, F] optional (null if t2 frozen)
  __nv_bfloat16* dhOut;          // [chunkRows, 2*F] optional (null if t1 frozen)
  size_t rows;
  int F;
};

__host__ __device__ constexpr size_t gtBwd80Smem() {
  return 2 * (64 * 136 + 64 * 136 + 128 * 72 + 64 * 72 + 32 * 136 + 64 * 40);  // 76,288 B
}

template <class DX>
__global__ void __launch_bounds__(256, 2) gtBwdChunk80K(GtBwd80Params<DX> p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64, C = 128, LA = 136, LW1 = 72, LDH = 72, LW2 = 136, LG = 40;
  extern __shared__ __align__(16) uint16_t sm[];
  uint16_t* As  = sm;                   // [64][136]  xb
  uint16_t* Ds  = As + BM * LA;         // [64][136]  db
  uint16_t* W1s = Ds + BM * LA;         // [128][72]  W1_lo[0..63] | W1_hi[64..127]
  uint16_t* Dhs = W1s + C * LW1;        // [64][72]   dha|dhb
  uint16_t* W2s = Dhs + BM * LDH;       // [32][136]  W2
  uint16_t* Gs  = W2s + 32 * LW2;       // [64][40]   gOut staging

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp >> 2, wn = warp & 3;   // 2 M-warps (32 rows each) x 4 N-warps
  const int g = lane >> 2, t = lane & 3;
  const int aOff = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int aColBase = (lane >> 4) * 8;
  const size_t r0 = (size_t)blockIdx.x * BM;
  if (r0 >= p.rows) return;

  const uint16_t* Xbp = reinterpret_cast<const uint16_t*>(p.xb);
  const uint16_t* Dbp = reinterpret_cast<const uint16_t*>(p.db);
  const uint16_t* W1p = reinterpret_cast<const uint16_t*>(p.W1);
  const uint16_t* W2p = reinterpret_cast<const uint16_t*>(p.W2);
  const int F = p.F, F2 = 2 * F, nF = F >> 5;

  auto loadW1Half = [&](int kBase, int f0) {
    uint16_t* dst = W1s + kBase * LW1;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int k = idx >> 3, c8 = idx & 7;
      const int col = (c8 < 4) ? (f0 + c8 * 8) : (F + f0 + (c8 - 4) * 8);
      cp16z(dst + k * LW1 + c8 * 8, W1p + (size_t)(kBase + k) * F2 + col, true);
    }
  };
  auto loadW2 = [&](int f0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int f = idx >> 4, c8 = idx & 15;
      cp16z(W2s + f * LW2 + c8 * 8, W2p + (size_t)(f0 + f) * C + c8 * 8, true);
    }
  };

  // Prologue Group A: As, Ds
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = threadIdx.x + it * 256;
    const int r = idx >> 4, c8 = idx & 15;
    const bool valid = r0 + (size_t)r < p.rows;
    cp16z(As + r * LA + c8 * 8, valid ? (Xbp + (r0 + (size_t)r) * C + c8 * 8) : Xbp, valid);
    cp16z(Ds + r * LA + c8 * 8, valid ? (Dbp + (r0 + (size_t)r) * C + c8 * 8) : Dbp, valid);
  }
  cpCommit80();

  // Prologue Group B: W2[0] and W1_lo[0]
  loadW2(0);
  loadW1Half(0, 0);
  cpCommit80();

  // dxnAcc[m=0..1][j=0..3]: j=0,1 => cols wn*16 + j*8 (0..63); j=2,3 => cols 64 + wn*16 + (j-2)*8 (64..127)
  float dxnAcc[2][4][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      dxnAcc[m][j][0] = dxnAcc[m][j][1] = dxnAcc[m][j][2] = dxnAcc[m][j][3] = 0.f;

  for (int ft = 0; ft < nF; ++ft) {
    const int f0 = ft * 32;
    loadW1Half(64, f0);
    cpCommit80();
    cpWait1();
    __syncthreads();

    // Save db into dbCopy once (ft==0) from hot SMEM Ds before epilogue updates aliased dx!
    if (ft == 0 && p.dbCopy) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int row = idx >> 4, c8 = (idx & 15) * 8;
        if (r0 + (size_t)row < p.rows) {
          *reinterpret_cast<uint4*>(p.dbCopy + (r0 + (size_t)row) * C + c8) =
              *reinterpret_cast<const uint4*>(Ds + row * LA + c8);
        }
      }
    }

    float ha[2][4], hb[2][4], dg[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      ha[m][0] = ha[m][1] = ha[m][2] = ha[m][3] = 0.f;
      hb[m][0] = hb[m][1] = hb[m][2] = hb[m][3] = 0.f;
      dg[m][0] = dg[m][1] = dg[m][2] = dg[m][3] = 0.f;
    }

    // K-half 0 (k = 0..63): overlapped with cp.async of W1_hi[ft], 2x B-operand reuse!
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      uint32_t af0[4], af1[4], df0[4], df1[4], b0a, b1a, b0b, b1b, b0w, b1w;
      ldA4(af0, As + (wm * 32 + aOff) * LA + k + aColBase);
      ldA4(af1, As + (wm * 32 + 16 + aOff) * LA + k + aColBase);
      ldA4(df0, Ds + (wm * 32 + aOff) * LA + k + aColBase);
      ldA4(df1, Ds + (wm * 32 + 16 + aOff) * LA + k + aColBase);
      ldBT2(b0a, b1a, W1s, k, wn * 8, LW1);
      ldBT2(b0b, b1b, W1s, k, 32 + wn * 8, LW1);
      ldBN2(b0w, b1w, W2s, k, wn * 8, LW2);
      mma16(ha[0], af0, b0a, b1a); mma16(ha[1], af1, b0a, b1a);
      mma16(hb[0], af0, b0b, b1b); mma16(hb[1], af1, b0b, b1b);
      mma16(dg[0], df0, b0w, b1w); mma16(dg[1], df1, b0w, b1w);
    }

    cpWait0();
    __syncthreads();

    // K-half 1 (k = 64..127)
#pragma unroll
    for (int k = 64; k < 128; k += 16) {
      uint32_t af0[4], af1[4], df0[4], df1[4], b0a, b1a, b0b, b1b, b0w, b1w;
      ldA4(af0, As + (wm * 32 + aOff) * LA + k + aColBase);
      ldA4(af1, As + (wm * 32 + 16 + aOff) * LA + k + aColBase);
      ldA4(df0, Ds + (wm * 32 + aOff) * LA + k + aColBase);
      ldA4(df1, Ds + (wm * 32 + 16 + aOff) * LA + k + aColBase);
      ldBT2(b0a, b1a, W1s, k, wn * 8, LW1);
      ldBT2(b0b, b1b, W1s, k, 32 + wn * 8, LW1);
      ldBN2(b0w, b1w, W2s, k, wn * 8, LW2);
      mma16(ha[0], af0, b0a, b1a); mma16(ha[1], af1, b0a, b1a);
      mma16(hb[0], af0, b0b, b1b); mma16(hb[1], af1, b0b, b1b);
      mma16(dg[0], df0, b0w, b1w); mma16(dg[1], df1, b0w, b1w);
    }

    // SwiGLU forward (Gs) + backward (Dhs) in registers
    const int cG = wn * 8 + 2 * t;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wm * 32 + m * 16 + g + h * 8;
        const float a0 = bfr80(ha[m][2 * h]),     b0 = bfr80(hb[m][2 * h]),     d0 = bfr80(dg[m][2 * h]);
        const float a1 = bfr80(ha[m][2 * h + 1]), b1 = bfr80(hb[m][2 * h + 1]), d1 = bfr80(dg[m][2 * h + 1]);
        const float e0 = 1.f + __expf(-a0), e1 = 1.f + __expf(-a1);
        const float s0 = 1.f / e0, s1 = 1.f / e1;
        const float dha0 = d0 * b0 * (s0 + a0 * s0 * (1.f - s0));
        const float dha1 = d1 * b1 * (s1 + a1 * s1 * (1.f - s1));
        const float dhb0 = d0 * a0 * s0;
        const float dhb1 = d1 * a1 * s1;
        *reinterpret_cast<uint32_t*>(Dhs + row * LDH + cG)      = packBf2(dha0, dha1);
        *reinterpret_cast<uint32_t*>(Dhs + row * LDH + 32 + cG) = packBf2(dhb0, dhb1);
        if (p.gOut) {
          *reinterpret_cast<uint32_t*>(Gs + row * LG + cG) = packBf2(a0 / e0 * b0, a1 / e1 * b1);
        }
      }
    }
    __syncthreads();

    // W2s is now dead -> prefetch next ft's W2[32, 128] immediately!
    if (ft + 1 < nF) {
      loadW2(f0 + 32);
      cpCommit80();
    }

    // Coalesced uint4 writes to gOut / dhOut (overlapped with dxnAcc MMAs!)
    if (p.gOut) {
      const int row = threadIdx.x >> 2, c8 = (threadIdx.x & 3) * 8;
      if (r0 + (size_t)row < p.rows) {
        *reinterpret_cast<uint4*>(p.gOut + (r0 + (size_t)row) * F + f0 + c8) =
            *reinterpret_cast<const uint4*>(Gs + row * LG + c8);
      }
    }
    if (p.dhOut) {
      const int row = threadIdx.x >> 2, c8 = (threadIdx.x & 3) * 8;
      if (r0 + (size_t)row < p.rows) {
        *reinterpret_cast<uint4*>(p.dhOut + (r0 + (size_t)row) * F2 + f0 + c8) =
            *reinterpret_cast<const uint4*>(Dhs + row * LDH + c8);
        *reinterpret_cast<uint4*>(p.dhOut + (r0 + (size_t)row) * F2 + F + f0 + c8) =
            *reinterpret_cast<const uint4*>(Dhs + row * LDH + 32 + c8);
      }
    }

    // dxnAcc[0..1][0..1] += Dhs @ W1s[0..63]^T (2x B-operand reuse!)
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      uint32_t dh0[4], dh1[4], b00, b10, b01, b11;
      ldA4(dh0, Dhs + (wm * 32 + aOff) * LDH + k + aColBase);
      ldA4(dh1, Dhs + (wm * 32 + 16 + aOff) * LDH + k + aColBase);
      ldBN2(b00, b10, W1s, k, wn * 16, LW1);
      ldBN2(b01, b11, W1s, k, wn * 16 + 8, LW1);
      mma16(dxnAcc[0][0], dh0, b00, b10); mma16(dxnAcc[1][0], dh1, b00, b10);
      mma16(dxnAcc[0][1], dh0, b01, b11); mma16(dxnAcc[1][1], dh1, b01, b11);
    }
    __syncthreads();

    // W1_lo is now dead -> prefetch next ft's W1_lo while dxnAcc[0..1][2..3] reads W1_hi!
    if (ft + 1 < nF) {
      loadW1Half(0, f0 + 32);
      cpCommit80();
    }

    // dxnAcc[0..1][2..3] += Dhs @ W1s[64..127]^T
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      uint32_t dh0[4], dh1[4], b00, b10, b01, b11;
      ldA4(dh0, Dhs + (wm * 32 + aOff) * LDH + k + aColBase);
      ldA4(dh1, Dhs + (wm * 32 + 16 + aOff) * LDH + k + aColBase);
      ldBN2(b00, b10, W1s, k, 64 + wn * 16, LW1);
      ldBN2(b01, b11, W1s, k, 64 + wn * 16 + 8, LW1);
      mma16(dxnAcc[0][2], dh0, b00, b10); mma16(dxnAcc[1][2], dh1, b00, b10);
      mma16(dxnAcc[0][3], dh0, b01, b11); mma16(dxnAcc[1][3], dh1, b01, b11);
    }
    __syncthreads();
  }

  // Fused LayerNorm Backward Epilogue (reads dxn from hot SMEM, ZERO dxnC HBM traffic!)
  float* DxnF = reinterpret_cast<float*>(sm);  // [64][132] = 33,792 B <= 76,288 B
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int cLo = wn * 16 + j * 8 + 2 * t;
      const int cHi = 64 + wn * 16 + j * 8 + 2 * t;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wm * 32 + m * 16 + g + h * 8;
        // Round dxn through BF16 before fused LN reduction, matching base's BF16 dxn boundary.
        *reinterpret_cast<float2*>(DxnF + row * 132 + cLo) =
            make_float2(bfr80(dxnAcc[m][j][2 * h]), bfr80(dxnAcc[m][j][2 * h + 1]));
        *reinterpret_cast<float2*>(DxnF + row * 132 + cHi) =
            make_float2(bfr80(dxnAcc[m][2 + j][2 * h]), bfr80(dxnAcc[m][2 + j][2 * h + 1]));
      }
    }
  }
  __syncthreads();

  const float4 gv = p.lnG ? reinterpret_cast<const float4*>(p.lnG)[lane] : make_float4(1.f, 1.f, 1.f, 1.f);
  const float gg[4] = {gv.x, gv.y, gv.z, gv.w};
  float pg[4] = {0.f, 0.f, 0.f, 0.f};
  float pb[4] = {0.f, 0.f, 0.f, 0.f};
  const bool dxAligned = !((uintptr_t)p.dx & (sizeof(DX) == 2 ? 7 : 15));

  for (int r = warp; r < BM; r += 8) {
    const size_t gr = r0 + (size_t)r;
    if (gr < p.rows) {
      const float4 xv = reinterpret_cast<const float4*>(p.lnX + gr * C)[lane];
      const float4 dv4 = reinterpret_cast<const float4*>(DxnF + r * 132)[lane];
      const float mu = p.lnMean[gr], rs = p.lnRstd[gr];
      const float xh[4] = {(xv.x - mu) * rs, (xv.y - mu) * rs, (xv.z - mu) * rs, (xv.w - mu) * rs};
      const float dv[4] = {dv4.x, dv4.y, dv4.z, dv4.w};
      float dh[4], s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        dh[k] = dv[k] * gg[k];
        s1 += dh[k];
        s2 += dh[k] * xh[k];
        pg[k] += dv[k] * xh[k];
        pb[k] += dv[k];
      }
      for (int o = 16; o; o >>= 1) {
        s1 += __shfl_xor_sync(~0u, s1, o);
        s2 += __shfl_xor_sync(~0u, s2, o);
      }
      s1 *= (1.f / 128.f);
      s2 *= (1.f / 128.f);
      float out[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) out[k] = rs * (dh[k] - s1 - xh[k] * s2);
      DX* dst = p.dx + gr * C + lane * 4;
      if constexpr (sizeof(DX) == 2) {
        if (dxAligned) {
          float cur[4];
          unpackBf4(*reinterpret_cast<const uint2*>(dst), cur);
#pragma unroll
          for (int k = 0; k < 4; ++k) cur[k] += out[k];
          *reinterpret_cast<uint2*>(dst) = packBf4(cur);
        } else {
#pragma unroll
          for (int k = 0; k < 4; ++k) dst[k] = __float2bfloat16(__bfloat162float(dst[k]) + out[k]);
        }
      } else {
        if (dxAligned) {
          float4 cur = *reinterpret_cast<const float4*>(dst);
          cur.x += out[0]; cur.y += out[1]; cur.z += out[2]; cur.w += out[3];
          *reinterpret_cast<float4*>(dst) = cur;
        } else {
#pragma unroll
          for (int k = 0; k < 4; ++k) dst[k] += out[k];
        }
      }
    }
  }
  if (p.lnDg || p.lnDb) {
    __syncthreads();
    float* sh = reinterpret_cast<float*>(sm);  // [8][256] = 8,192 B
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sh[warp * 256 + lane * 4 + k]       = pg[k];
      sh[warp * 256 + 128 + lane * 4 + k] = pb[k];
    }
    __syncthreads();
    if (threadIdx.x < 128) {
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        a += sh[w * 256 + threadIdx.x];
        b += sh[w * 256 + 128 + threadIdx.x];
      }
      if (p.lnDg) addFx80(p.lnDg + threadIdx.x, p.fxLnG ? p.fxLnG + threadIdx.x : nullptr, a);
      if (p.lnDb) addFx80(p.lnDb + threadIdx.x, p.fxLnB ? p.fxLnB + threadIdx.x : nullptr, b);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 3. Optimized TriMul Forward Projection: triProj80K (BM=128, BK=32 double-buf)
//    Halves W L2 reads, fast-rcp sigmoid, 62,976 B (2 CTAs/SM!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int planeOf80(int c, int C2, bool inter) {
  return inter ? (c & 1) * (C2 >> 1) + (c >> 1) : c;
}

struct TriProj80Params {
  const __nv_bfloat16* xn;   // [rows, 128]
  const __nv_bfloat16* W;    // [128, 2*I2 + C]
  const __nv_bfloat16* bias; // [2*I2 + C] optional
  const float* mask;         // [rows] optional
  __nv_bfloat16* ab;         // [I2, rows] channel-major
  __nv_bfloat16* gs;         // [rows, I2 + C] row-major
  size_t rows;
  int I2;
  int C;
  int inter;
};

__host__ __device__ constexpr size_t triProj80Smem() {
  // As[128][136] (34,816 B) + Bs[2][32][72] (9,216 B) + Ep max(32*136 + 128*40, 128*72)*2 (18,944 B) = 62,976 B
  return 2 * (128 * 136 + 2 * 32 * 72 + 32 * 136 + 128 * 40);
}

__global__ void __launch_bounds__(256, 2) triProj80K(TriProj80Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 128, KC = 128, BN = 64, BK = 32, LA = 136, LB = 72;
  extern __shared__ __align__(16) uint16_t sm[];
  uint16_t* As = sm;                       // [128][136]
  uint16_t* Bs = As + BM * LA;             // [2][32][72]
  uint16_t* Ep = Bs + 2 * BK * LB;         // union: pair => Ts[32][136] + GsP[128][40]; gate => GsO[128][72]
  uint16_t* Ts  = Ep;
  uint16_t* GsP = Ts + 32 * 136;
  uint16_t* GsO = Ep;

  const size_t r0 = (size_t)blockIdx.x * BM;
  if (r0 >= p.rows) return;
  const bool vec = ((p.rows & 7) == 0) && !((uintptr_t)p.ab & 15);
  const int I2 = p.I2, C = p.C, P = 2 * I2 + C, GS = I2 + C;
  const int nPair = I2 >> 5, nch = nPair + (C >> 6);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp >> 1, wn = warp & 1;   // 4 M-warps (32 rows each) x 2 N-warps (32 cols each)
  const int g = lane >> 2, t = lane & 3;

  const uint16_t* Xp = reinterpret_cast<const uint16_t*>(p.xn);
  const uint16_t* Wp = reinterpret_cast<const uint16_t*>(p.W);

  // Load As[128, 128] via cp.async (2048 uint4 -> 8 per thread)
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = threadIdx.x + it * 256;
    const int r = idx >> 4, c8 = idx & 15;
    const bool valid = r0 + (size_t)r < p.rows;
    cp16z(As + r * LA + c8 * 8, valid ? (Xp + (r0 + (size_t)r) * KC + c8 * 8) : Xp, valid);
  }

  auto loadBK = [&](int st, int k0, int ch) {
    const int k = threadIdx.x >> 3, c8 = threadIdx.x & 7;
    const int col = (ch < nPair)
                        ? (c8 < 4 ? 32 * ch + c8 * 8 : I2 + 32 * ch + (c8 - 4) * 8)
                        : (2 * I2 + (ch - nPair) * BN + c8 * 8);
    cp16z(Bs + st * BK * LB + k * LB + c8 * 8, Wp + (size_t)(k0 + k) * P + col, true);
  };

  loadBK(0, 0, 0);
  cpCommit80();

  float mk[4];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t r = r0 + (size_t)(wm * 32 + m * 16 + g + h * 8);
      mk[2 * m + h] = (p.mask && r < p.rows) ? p.mask[r] : 1.f;
    }
  }

  for (int ch = 0; ch < nch; ++ch) {
    const bool pair = ch < nPair;
    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int st = ks & 1;
      if (ks + 1 < 4) {
        loadBK(st ^ 1, (ks + 1) * BK, ch);
        cpCommit80();
        cpWait1();
      } else {
        if (ch + 1 < nch) {
          loadBK(0, 0, ch + 1);
          cpCommit80();
          cpWait1();
        } else {
          cpWait0();
        }
      }
      __syncthreads();
      const uint16_t* B = Bs + st * BK * LB;
      const int kBase = ks * BK;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        uint32_t af0[4], af1[4];
        const int aOff = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int aCol = kBase + kk + (lane >> 4) * 8;
        ldA4(af0, As + (wm * 32 + aOff) * LA + aCol);
        ldA4(af1, As + (wm * 32 + 16 + aOff) * LA + aCol);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = pair ? (j < 2 ? 16 * wn + 8 * j : 32 + 16 * wn + 8 * (j - 2)) : (32 * wn + 8 * j);
          uint32_t b0, b1;
          ldBT2(b0, b1, B, kk, col, LB);
          mma16(acc[0][j], af0, b0, b1);
          mma16(acc[1][j], af1, b0, b1);
        }
      }
      if (ks < 3) __syncthreads();
    }

    if (pair) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cl0 = 16 * wn + 8 * j + 2 * t;
        const int c0 = 32 * ch + cl0;
        const float bp0 = p.bias ? __bfloat162float(p.bias[c0]) : 0.f;
        const float bp1 = p.bias ? __bfloat162float(p.bias[c0 + 1]) : 0.f;
        const float bg0 = p.bias ? __bfloat162float(p.bias[I2 + c0]) : 0.f;
        const float bg1 = p.bias ? __bfloat162float(p.bias[I2 + c0 + 1]) : 0.f;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = wm * 32 + m * 16 + g + h * 8;
            const float mkv = mk[2 * m + h];
            const float pre0 = bfr80(acc[m][j][2 * h] + bp0);
            const float pre1 = bfr80(acc[m][j][2 * h + 1] + bp1);
            const float sgb0 = bfr80(sig80(bfr80(acc[m][j + 2][2 * h] + bg0)));
            const float sgb1 = bfr80(sig80(bfr80(acc[m][j + 2][2 * h + 1] + bg1)));
            *reinterpret_cast<uint32_t*>(GsP + row * 40 + cl0) = packBf2(sgb0, sgb1);
            reinterpret_cast<__nv_bfloat16*>(Ts)[cl0 * 136 + row]       = __float2bfloat16(pre0 * mkv * sgb0);
            reinterpret_cast<__nv_bfloat16*>(Ts)[(cl0 + 1) * 136 + row] = __float2bfloat16(pre1 * mkv * sgb1);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int cl = idx >> 4, row = (idx & 15) * 8;
        const size_t r = r0 + (size_t)row;
        __nv_bfloat16* dst = p.ab + (size_t)planeOf80(32 * ch + cl, I2, p.inter != 0) * p.rows + r;
        const uint16_t* src = Ts + cl * 136 + row;
        if (vec && r + 8 <= p.rows) {
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
        } else {
#pragma unroll 1
          for (int q = 0; q < 8 && r + (size_t)q < p.rows; ++q)
            dst[q] = reinterpret_cast<const __nv_bfloat16*>(src)[q];
        }
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int row = idx >> 2, c8 = (idx & 3) * 8;
        const size_t r = r0 + (size_t)row;
        if (r < p.rows) {
          *reinterpret_cast<uint4*>(p.gs + r * GS + 32 * ch + c8) =
              *reinterpret_cast<const uint4*>(GsP + row * 40 + c8);
        }
      }
    } else {
      const int nBase = (ch - nPair) * BN;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int cl0 = 32 * wn + 8 * j + 2 * t;
        const int n0 = nBase + cl0;
        const float bo0 = p.bias ? __bfloat162float(p.bias[2 * I2 + n0]) : 0.f;
        const float bo1 = p.bias ? __bfloat162float(p.bias[2 * I2 + n0 + 1]) : 0.f;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = wm * 32 + m * 16 + g + h * 8;
            const float v0 = bfr80(sig80(bfr80(acc[m][j][2 * h] + bo0)));
            const float v1 = bfr80(sig80(bfr80(acc[m][j][2 * h + 1] + bo1)));
            *reinterpret_cast<uint32_t*>(GsO + row * 72 + cl0) = packBf2(v0, v1);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int row = idx >> 3, c8 = (idx & 7) * 8;
        const size_t r = r0 + (size_t)row;
        if (r < p.rows) {
          *reinterpret_cast<uint4*>(p.gs + r * GS + I2 + nBase + c8) =
              *reinterpret_cast<const uint4*>(GsO + row * 72 + c8);
        }
      }
    }
    __syncthreads();
  }
#endif
}

// ---------------------------------------------------------------------------
// 4. Lightweight TriMul outGateDpoBf8K: dpo = dout * og (defers dgl to chunked phase!)
// ---------------------------------------------------------------------------
__global__ void outGateDpoBf8K(const uint4* __restrict__ dy, const uint4* __restrict__ og,
                               uint4* __restrict__ dpo, size_t rows, int C8, int G8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C8) return;
  const size_t r = t / (size_t)C8;
  const int c8 = (int)(t % (size_t)C8);
  const uint4 Y = dy[t], S = og[r * (size_t)G8 + c8];
  const uint32_t *yw = &Y.x, *sw = &S.x;
  uint32_t ow[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(yw + k));
    const float2 s = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sw + k));
    ow[k] = packBf2(y.x * s.x, y.y * s.y);
  }
  dpo[t] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// ---------------------------------------------------------------------------
// 5. Mega-Fused TriMul Phase-2 Backward: triMergeDxLn80K<HAS_BIAS, X_BF16>
//    Fuses ALL THREE of:
//      (a) triMergeOutBwd (dproj, dgate, dgl + optional bias grads + optional dpreC write for mmATBf)
//      (b) dxn = dpre @ W^T on Tensor Cores (2Mx4N, BK=32 cp.async double-buffered W^T)
//      (c) lnIn backward (dpair += dx, lnDg, lnDb with FixedSum determinism!)
//    DELETES mmBTBf, dxnC buffer, and all TriMul lnIn backward kernel launches!
//    Safe when dout == dpair (Step 4 finishes reading dout[gr] before Step 5 writes dpair[gr]).
//    SMEM: Tdab+Tab (16 KB, aliased with Ws1 = 10 KB) + DpreS[64][136] (17.4 KB) + Ws0[128][40] (10.2 KB)
//        = 44,032 B (43.0 KB -> 3 CTAs/SM on 164 KB sm_80!)
// ---------------------------------------------------------------------------
struct TriMergeDxLn80Params {
  const __nv_bfloat16* dab;   // [I2, totalRows] channel-major
  const __nv_bfloat16* ab;    // [I2, totalRows] channel-major
  const __nv_bfloat16* gs;    // [totalRows, I2 + C] row-major
  const float* mask;          // [totalRows] optional
  const __nv_bfloat16* dout;  // [totalRows, 128] row-major
  const __nv_bfloat16* po;    // [totalRows, 128] row-major
  const __nv_bfloat16* W;     // [128, 2*I2 + 128] row-major packed weights
  __nv_bfloat16* dpre;        // [chunkRows, 2*I2 + 128] optional chunk output (null if weights frozen!)
  const float* lnX;           // [totalRows, 128] FP32 input (when !X_BF16)
  const __nv_bfloat16* lnXb;  // [totalRows, 128] centred BF16 input (when X_BF16)
  const float* lnMean;        // [totalRows] (when !X_BF16)
  const float* lnRstd;        // [totalRows]
  const float* lnG;           // [128] optional LN scale
  __nv_bfloat16* dpair;       // [totalRows, 128] running pair grad (accumulated!)
  float* lnDg;                // [128] optional LN scale grad
  float* lnDb;                // [128] optional LN offset grad
  unsigned long long* fxLnG;
  unsigned long long* fxLnB;
  float* gProj;               // [I2] optional bias grad
  float* gGate;               // [I2] optional bias grad
  float* gGating;             // [128] optional bias grad
  unsigned long long* fxP;
  unsigned long long* fxG;
  unsigned long long* fxO;
  size_t rowBase;
  size_t chunkRows;
  size_t totalRows;
  int I2;
  int inter;
};

__host__ __device__ constexpr size_t triMergeDxLn80Smem() {
  // Tdab+Tab (16,384 B, aliased with Ws1 = 10,240 B!) + DpreS[64][136] (17,408 B) + Ws0[128][40] (10,240 B)
  // = 44,032 B (43.0 KB -> < 48 KB default SMEM, 3 CTAs/SM on A100/A30, 2 CTAs/SM on sm_86!)
  return 2 * (64 * 64 + 64 * 64 + 64 * 136 + 128 * 40);  // 44,032 B
}

template <bool HAS_BIAS, bool X_BF16>
__global__ void __launch_bounds__(256, 3) triMergeDxLn80K(TriMergeDxLn80Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BM = 64, C = 128, LD = 136, LW = 40;
  __shared__ __align__(16) uint16_t sm[64 * 64 + 64 * 64 + BM * LD + C * LW];  // 44,032 B (43.0 KB)
  uint16_t* Tdab  = sm;                          // [64][64]   8,192 B (XOR-swizzled)
  uint16_t* Tab   = Tdab + 64 * 64;              // [64][64]   8,192 B (XOR-swizzled)
  uint16_t* Ws1   = sm;                          // [128][40] 10,240 B (aliased onto Tdab+Tab AFTER DpreS/bias!)
  uint16_t* DpreS = Tab + 64 * 64;               // [64][136] 17,408 B (128 K-cols of dpre)
  uint16_t* Ws0   = DpreS + BM * LD;             // [128][40] 10,240 B

  const size_t localR0 = (size_t)blockIdx.x * BM;
  if (localR0 >= p.chunkRows) return;
  const size_t globalR0 = p.rowBase + localR0;
  const int I2 = p.I2, P = 2 * I2 + C, GS = I2 + C;
  const int nPair = I2 >> 6;  // 64 channels per pair tile (128 cols total: 64 dproj + 64 dgate)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp >> 2, wn = warp & 3;   // 2 M-warps (32 rows each) x 4 N-warps (32 cols of dxn each)
  const int g = lane >> 2, t = lane & 3;
  const int aOff = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int aColBase = (lane >> 4) * 8;
  const bool vecCm = ((p.totalRows & 7) == 0) && ((p.rowBase & 7) == 0) &&
                     !((uintptr_t)p.dab & 15) && !((uintptr_t)p.ab & 15);
  const uint16_t* Wp = reinterpret_cast<const uint16_t*>(p.W);

  auto loadW32 = [&](uint16_t* dst, int pCol0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int n = idx >> 2, k8 = (idx & 3) * 8;
      cp16z(dst + n * LW + k8, Wp + (size_t)n * P + pCol0 + k8, true);
    }
  };

  float dxnAcc[2][4][4];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      dxnAcc[m][j][0] = dxnAcc[m][j][1] = dxnAcc[m][j][2] = dxnAcc[m][j][3] = 0.f;

  // --- Pair tiles: 4 tiles for I=128 (each processes 64 dproj + 64 dgate = 128 K-cols) ---
  for (int ch = 0; ch < nPair; ++ch) {
    loadW32(Ws0, 64 * ch);
    cpCommit80();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int cl = idx >> 3, r8 = (idx & 7) * 8;
      const int r8s = r8 ^ ((cl & 7) << 3);
      const size_t gr = globalR0 + (size_t)r8;
      const size_t planeOff = (size_t)planeOf80(64 * ch + cl, I2, p.inter != 0) * p.totalRows + gr;
      if (vecCm && localR0 + (size_t)r8 + 8 <= p.chunkRows) {
        *reinterpret_cast<uint4*>(Tdab + cl * 64 + r8s) = *reinterpret_cast<const uint4*>(p.dab + planeOff);
        *reinterpret_cast<uint4*>(Tab  + cl * 64 + r8s) = *reinterpret_cast<const uint4*>(p.ab  + planeOff);
      } else {
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
          const bool ok = localR0 + (size_t)(r8 + q) < p.chunkRows;
          Tdab[cl * 64 + r8s + q] = ok ? reinterpret_cast<const uint16_t*>(p.dab)[planeOff + q] : 0;
          Tab [cl * 64 + r8s + q] = ok ? reinterpret_cast<const uint16_t*>(p.ab )[planeOff + q] : 0;
        }
      }
    }
    __syncthreads();

    const int c0 = (lane & 7) * 8;
    const int rInWarp = lane >> 3;  // 0..3
    float bp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float bg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int row = warp * 8 + it * 4 + rInWarp;
      if (localR0 + (size_t)row < p.chunkRows) {
        const size_t grRow = globalR0 + (size_t)row;
        const float mk = p.mask ? p.mask[grRow] : 1.f;
        float sg[8], dpv[8], dgv[8];
        unpackBf8(*reinterpret_cast<const uint4*>(p.gs + grRow * GS + 64 * ch + c0), sg);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          const int cl = c0 + q;
          const int rs = row ^ ((cl & 7) << 3);
          const float dv = __uint_as_float((uint32_t)Tdab[cl * 64 + rs] << 16);
          const float av = __uint_as_float((uint32_t)Tab [cl * 64 + rs] << 16);
          dpv[q] = dv * sg[q] * mk;
          dgv[q] = dv * av * (1.f - sg[q]);
        }
        const uint4 dpu = packBf8(dpv);
        const uint4 dgu = packBf8(dgv);
        *reinterpret_cast<uint4*>(DpreS + row * LD + c0)      = dpu;
        *reinterpret_cast<uint4*>(DpreS + row * LD + 64 + c0) = dgu;
        if (p.dpre) {
          *reinterpret_cast<uint4*>(p.dpre + (localR0 + (size_t)row) * P + 64 * ch + c0)      = dpu;
          *reinterpret_cast<uint4*>(p.dpre + (localR0 + (size_t)row) * P + I2 + 64 * ch + c0) = dgu;
        }
        if constexpr (HAS_BIAS) {
          if (p.gProj || p.gGate) {
            float fp[8], fg[8];
            unpackBf8(dpu, fp); unpackBf8(dgu, fg);
#pragma unroll
            for (int q = 0; q < 8; ++q) { bp[q] += fp[q]; bg[q] += fg[q]; }
          }
        }
      } else {
        *reinterpret_cast<uint4*>(DpreS + row * LD + c0)      = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(DpreS + row * LD + 64 + c0) = make_uint4(0u, 0u, 0u, 0u);
      }
    }

    if constexpr (HAS_BIAS) {
      if (p.gProj || p.gGate) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          bp[q] += __shfl_xor_sync(~0u, bp[q], 16); bp[q] += __shfl_xor_sync(~0u, bp[q], 8);
          bg[q] += __shfl_xor_sync(~0u, bg[q], 16); bg[q] += __shfl_xor_sync(~0u, bg[q], 8);
        }
        __syncthreads();
        float* bsh = reinterpret_cast<float*>(Tdab);  // 8 * 128 * 4 = 4,096 B <= 8,192 B
        if (lane < 8) {
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            bsh[warp * 128 + c0 + q]      = bp[q];
            bsh[warp * 128 + 64 + c0 + q] = bg[q];
          }
        }
        __syncthreads();
        if (threadIdx.x < 128) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) s += bsh[w * 128 + threadIdx.x];
          if (threadIdx.x < 64) {
            if (p.gProj) addFx80(p.gProj + 64 * ch + threadIdx.x, p.fxP ? p.fxP + 64 * ch + threadIdx.x : nullptr, s);
          } else {
            const int cc = threadIdx.x - 64;
            if (p.gGate) addFx80(p.gGate + 64 * ch + cc, p.fxG ? p.fxG + 64 * ch + cc : nullptr, s);
          }
        }
      }
    }

    // Wait for Ws0 AND ensure Tdab/Tab/bsh reads completed before Ws1 overwrites sm[0..10239]!
    cpWait0();
    __syncthreads();
    loadW32(Ws1, 64 * ch + 32);
    cpCommit80();

    // 4 K-slices of 32: batched b0[4], b1[4] LDSM -> 8 back-to-back HMMA (0 stalls!)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint16_t* B = (ks & 1) ? Ws1 : Ws0;
      const int dK = ks * 32;
#pragma unroll
      for (int kk = 0; kk < 32; kk += 16) {
        uint32_t af0[4], af1[4], b0[4], b1[4];
        ldA4(af0, DpreS + (wm * 32 + aOff) * LD + dK + kk + aColBase);
        ldA4(af1, DpreS + (wm * 32 + 16 + aOff) * LD + dK + kk + aColBase);
#pragma unroll
        for (int j = 0; j < 4; ++j) ldBN2(b0[j], b1[j], B, kk, wn * 32 + j * 8, LW);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          mma16(dxnAcc[0][j], af0, b0[j], b1[j]);
          mma16(dxnAcc[1][j], af1, b0[j], b1[j]);
        }
      }
      if (ks < 3) {
        cpWait0();
        __syncthreads();
        if (ks == 0) {
          loadW32(Ws0, I2 + 64 * ch);
          cpCommit80();
        } else if (ks == 1) {
          loadW32(Ws1, I2 + 64 * ch + 32);
          cpCommit80();
        }
      }
    }
    __syncthreads();
  }

  // --- Output gate tile: 128 cols at 2*I2 .. 2*I2 + 127 ---
  loadW32(Ws0, 2 * I2);
  cpCommit80();
  {
    const int c0 = (lane & 15) * 8;
    const int rInWarp = lane >> 4;  // 0..1
    float bo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int row = warp * 8 + it * 2 + rInWarp;
      if (localR0 + (size_t)row < p.chunkRows) {
        const size_t grRow = globalR0 + (size_t)row;
        float yv[8], pv[8], sv[8], gv[8];
        unpackBf8(*reinterpret_cast<const uint4*>(p.dout + grRow * C + c0), yv);
        unpackBf8(*reinterpret_cast<const uint4*>(p.po   + grRow * C + c0), pv);
        unpackBf8(*reinterpret_cast<const uint4*>(p.gs   + grRow * GS + I2 + c0), sv);
#pragma unroll
        for (int q = 0; q < 8; ++q) gv[q] = yv[q] * pv[q] * sv[q] * (1.f - sv[q]);
        const uint4 gu = packBf8(gv);
        *reinterpret_cast<uint4*>(DpreS + row * LD + c0) = gu;
        if (p.dpre) {
          *reinterpret_cast<uint4*>(p.dpre + (localR0 + (size_t)row) * P + 2 * I2 + c0) = gu;
        }
        if constexpr (HAS_BIAS) {
          if (p.gGating) {
            float fg[8];
            unpackBf8(gu, fg);
#pragma unroll
            for (int q = 0; q < 8; ++q) bo[q] += fg[q];
          }
        }
      } else {
        *reinterpret_cast<uint4*>(DpreS + row * LD + c0) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if constexpr (HAS_BIAS) {
      if (p.gGating) {
#pragma unroll
        for (int q = 0; q < 8; ++q) bo[q] += __shfl_xor_sync(~0u, bo[q], 16);
        float* bsh = reinterpret_cast<float*>(Tdab);
        if (lane < 16) {
#pragma unroll
          for (int q = 0; q < 8; ++q) bsh[warp * 128 + c0 + q] = bo[q];
        }
        __syncthreads();
        if (threadIdx.x < 128) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) s += bsh[w * 128 + threadIdx.x];
          addFx80(p.gGating + threadIdx.x, p.fxO ? p.fxO + threadIdx.x : nullptr, s);
        }
      }
    }
  }
  cpWait0();
  __syncthreads();
  loadW32(Ws1, 2 * I2 + 32);
  cpCommit80();

#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint16_t* B = (ks & 1) ? Ws1 : Ws0;
    const int dK = ks * 32;
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      uint32_t af0[4], af1[4], b0[4], b1[4];
      ldA4(af0, DpreS + (wm * 32 + aOff) * LD + dK + kk + aColBase);
      ldA4(af1, DpreS + (wm * 32 + 16 + aOff) * LD + dK + kk + aColBase);
#pragma unroll
      for (int j = 0; j < 4; ++j) ldBN2(b0[j], b1[j], B, kk, wn * 32 + j * 8, LW);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mma16(dxnAcc[0][j], af0, b0[j], b1[j]);
        mma16(dxnAcc[1][j], af1, b0[j], b1[j]);
      }
    }
    if (ks < 3) {
      cpWait0();
      __syncthreads();
      if (ks == 0) {
        loadW32(Ws0, 2 * I2 + 64);
        cpCommit80();
      } else if (ks == 1) {
        loadW32(Ws1, 2 * I2 + 96);
        cpCommit80();
      }
    }
  }
  __syncthreads();

  // --- Fused LayerNorm Backward Epilogue (reads dxn from hot SMEM, updates dpair in place!) ---
  float* DxnF = reinterpret_cast<float*>(sm);  // [64][132] = 33,792 B <= 44,032 B
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = wn * 32 + j * 8 + 2 * t;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = wm * 32 + m * 16 + g + h * 8;
        // Round dxn through BF16 before fused LN reduction, matching base's BF16 dxn boundary.
        *reinterpret_cast<float2*>(DxnF + row * 132 + c) =
            make_float2(bfr80(dxnAcc[m][j][2 * h]), bfr80(dxnAcc[m][j][2 * h + 1]));
      }
    }
  }
  __syncthreads();

  const float4 gv = p.lnG ? reinterpret_cast<const float4*>(p.lnG)[lane] : make_float4(1.f, 1.f, 1.f, 1.f);
  const float gg[4] = {gv.x, gv.y, gv.z, gv.w};
  float pg[4] = {0.f, 0.f, 0.f, 0.f};
  float pb[4] = {0.f, 0.f, 0.f, 0.f};

  for (int r = warp; r < BM; r += 8) {
    if (localR0 + (size_t)r < p.chunkRows) {
      const size_t gr = globalR0 + (size_t)r;
      const float rs = p.lnRstd[gr];
      float xh[4];
      if constexpr (X_BF16) {
        float xv[4];
        unpackBf4(*reinterpret_cast<const uint2*>(p.lnXb + gr * C + lane * 4), xv);
#pragma unroll
        for (int k = 0; k < 4; ++k) xh[k] = xv[k] * rs;
      } else {
        const float4 xv = reinterpret_cast<const float4*>(p.lnX + gr * C)[lane];
        const float mu = p.lnMean[gr];
        xh[0] = (xv.x - mu) * rs; xh[1] = (xv.y - mu) * rs;
        xh[2] = (xv.z - mu) * rs; xh[3] = (xv.w - mu) * rs;
      }
      const float4 dv4 = reinterpret_cast<const float4*>(DxnF + r * 132)[lane];
      const float dv[4] = {dv4.x, dv4.y, dv4.z, dv4.w};
      float dh[4], s1 = 0.f, s2 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        dh[k] = dv[k] * gg[k];
        s1 += dh[k];
        s2 += dh[k] * xh[k];
        pg[k] += dv[k] * xh[k];
        pb[k] += dv[k];
      }
      for (int o = 16; o; o >>= 1) {
        s1 += __shfl_xor_sync(~0u, s1, o);
        s2 += __shfl_xor_sync(~0u, s2, o);
      }
      s1 *= (1.f / 128.f);
      s2 *= (1.f / 128.f);
      float cur[4];
      __nv_bfloat16* dst = p.dpair + gr * C + lane * 4;
      unpackBf4(*reinterpret_cast<const uint2*>(dst), cur);
#pragma unroll
      for (int k = 0; k < 4; ++k) cur[k] += rs * (dh[k] - s1 - xh[k] * s2);
      *reinterpret_cast<uint2*>(dst) = packBf4(cur);
    }
  }
  if (p.lnDg || p.lnDb) {
    __syncthreads();
    float* sh = reinterpret_cast<float*>(sm);  // [8][256] = 8,192 B
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sh[warp * 256 + lane * 4 + k]       = pg[k];
      sh[warp * 256 + 128 + lane * 4 + k] = pb[k];
    }
    __syncthreads();
    if (threadIdx.x < 128) {
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        a += sh[w * 256 + threadIdx.x];
        b += sh[w * 256 + 128 + threadIdx.x];
      }
      if (p.lnDg) addFx80(p.lnDg + threadIdx.x, p.fxLnG ? p.fxLnG + threadIdx.x : nullptr, a);
      if (p.lnDb) addFx80(p.lnDb + threadIdx.x, p.fxLnB ? p.fxLnB + threadIdx.x : nullptr, b);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 6. Portable sm_75 fallback for Chunked Vectorized TriMul dpre Prep: triMergeOutBwd80K
// ---------------------------------------------------------------------------
struct TriMergeOutBwd80Params {
  const __nv_bfloat16* dab;
  const __nv_bfloat16* ab;
  const __nv_bfloat16* gs;
  const float* mask;
  const __nv_bfloat16* dout;
  const __nv_bfloat16* po;
  __nv_bfloat16* dpre;
  float* gProj;
  float* gGate;
  float* gGating;
  unsigned long long* fxP;
  unsigned long long* fxG;
  unsigned long long* fxO;
  size_t rowBase;
  size_t chunkRows;
  size_t totalRows;
  int I2;
  int inter;
};

template <bool HAS_BIAS>
__global__ void __launch_bounds__(256) triMergeOutBwd80K(TriMergeOutBwd80Params p) {
  constexpr int BM = 64, C = 128;
  __shared__ __align__(16) uint16_t Tdab[64][64];
  __shared__ __align__(16) uint16_t Tab[64][64];

  const size_t localR0 = (size_t)blockIdx.x * BM;
  if (localR0 >= p.chunkRows) return;
  const size_t globalR0 = p.rowBase + localR0;
  const int I2 = p.I2, P = 2 * I2 + C, GS = I2 + C;
  const int nPair = I2 >> 6;
  const int ch = (int)blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (ch < nPair) {
    const bool vecCm = ((p.totalRows & 7) == 0) && ((p.rowBase & 7) == 0) &&
                       !((uintptr_t)p.dab & 15) && !((uintptr_t)p.ab & 15);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = threadIdx.x + it * 256;
      const int cl = idx >> 3, r8 = (idx & 7) * 8;
      const int r8s = r8 ^ ((cl & 7) << 3);
      const size_t gr = globalR0 + (size_t)r8;
      const size_t planeOff = (size_t)planeOf80(64 * ch + cl, I2, p.inter != 0) * p.totalRows + gr;
      if (vecCm && localR0 + (size_t)r8 + 8 <= p.chunkRows) {
        *reinterpret_cast<uint4*>(&Tdab[cl][r8s]) = *reinterpret_cast<const uint4*>(p.dab + planeOff);
        *reinterpret_cast<uint4*>(&Tab [cl][r8s]) = *reinterpret_cast<const uint4*>(p.ab  + planeOff);
      } else {
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
          const bool ok = localR0 + (size_t)(r8 + q) < p.chunkRows;
          Tdab[cl][r8s + q] = ok ? reinterpret_cast<const uint16_t*>(p.dab)[planeOff + q] : 0;
          Tab [cl][r8s + q] = ok ? reinterpret_cast<const uint16_t*>(p.ab )[planeOff + q] : 0;
        }
      }
    }
    __syncthreads();

    const int c0 = (lane & 7) * 8;
    const int rInWarp = lane >> 3;
    float bp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float bg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int row = warp * 8 + it * 4 + rInWarp;
      if (localR0 + (size_t)row < p.chunkRows) {
        const size_t grRow = globalR0 + (size_t)row;
        const float mk = p.mask ? p.mask[grRow] : 1.f;
        float sg[8], dpv[8], dgv[8];
        unpackBf8(*reinterpret_cast<const uint4*>(p.gs + grRow * GS + 64 * ch + c0), sg);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          const int cl = c0 + q;
          const int rs = row ^ ((cl & 7) << 3);
          const float dv = __uint_as_float((uint32_t)Tdab[cl][rs] << 16);
          const float av = __uint_as_float((uint32_t)Tab [cl][rs] << 16);
          dpv[q] = dv * sg[q] * mk;
          dgv[q] = dv * av * (1.f - sg[q]);
        }
        const uint4 dpu = packBf8(dpv);
        const uint4 dgu = packBf8(dgv);
        *reinterpret_cast<uint4*>(p.dpre + (localR0 + (size_t)row) * P + 64 * ch + c0)      = dpu;
        *reinterpret_cast<uint4*>(p.dpre + (localR0 + (size_t)row) * P + I2 + 64 * ch + c0) = dgu;
        if constexpr (HAS_BIAS) {
          if (p.gProj || p.gGate) {
            float fp[8], fg[8];
            unpackBf8(dpu, fp); unpackBf8(dgu, fg);
#pragma unroll
            for (int q = 0; q < 8; ++q) { bp[q] += fp[q]; bg[q] += fg[q]; }
          }
        }
      }
    }
    if constexpr (HAS_BIAS) {
      if (p.gProj || p.gGate) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          bp[q] += __shfl_xor_sync(~0u, bp[q], 16); bp[q] += __shfl_xor_sync(~0u, bp[q], 8);
          bg[q] += __shfl_xor_sync(~0u, bg[q], 16); bg[q] += __shfl_xor_sync(~0u, bg[q], 8);
        }
        __syncthreads();
        float* bsh = reinterpret_cast<float*>(&Tdab[0][0]);
        if (lane < 8) {
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            bsh[warp * 128 + c0 + q]      = bp[q];
            bsh[warp * 128 + 64 + c0 + q] = bg[q];
          }
        }
        __syncthreads();
        if (threadIdx.x < 128) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) s += bsh[w * 128 + threadIdx.x];
          if (threadIdx.x < 64) {
            if (p.gProj) addFx80(p.gProj + 64 * ch + threadIdx.x, p.fxP ? p.fxP + 64 * ch + threadIdx.x : nullptr, s);
          } else {
            const int cc = threadIdx.x - 64;
            if (p.gGate) addFx80(p.gGate + 64 * ch + cc, p.fxG ? p.fxG + 64 * ch + cc : nullptr, s);
          }
        }
      }
    }
  } else {
    const int c0 = (lane & 15) * 8;
    const int rInWarp = lane >> 4;
    float bo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int row = warp * 8 + it * 2 + rInWarp;
      if (localR0 + (size_t)row < p.chunkRows) {
        const size_t grRow = globalR0 + (size_t)row;
        float yv[8], pv[8], sv[8], gv[8];
        unpackBf8(*reinterpret_cast<const uint4*>(p.dout + grRow * C + c0), yv);
        unpackBf8(*reinterpret_cast<const uint4*>(p.po   + grRow * C + c0), pv);
        unpackBf8(*reinterpret_cast<const uint4*>(p.gs   + grRow * GS + I2 + c0), sv);
#pragma unroll
        for (int q = 0; q < 8; ++q) gv[q] = yv[q] * pv[q] * sv[q] * (1.f - sv[q]);
        const uint4 gu = packBf8(gv);
        *reinterpret_cast<uint4*>(p.dpre + (localR0 + (size_t)row) * P + 2 * I2 + c0) = gu;
        if constexpr (HAS_BIAS) {
          if (p.gGating) {
            float fg[8];
            unpackBf8(gu, fg);
#pragma unroll
            for (int q = 0; q < 8; ++q) bo[q] += fg[q];
          }
        }
      }
    }
    if constexpr (HAS_BIAS) {
      if (p.gGating) {
#pragma unroll
        for (int q = 0; q < 8; ++q) bo[q] += __shfl_xor_sync(~0u, bo[q], 16);
        float* bsh = reinterpret_cast<float*>(&Tdab[0][0]);
        if (lane < 16) {
#pragma unroll
          for (int q = 0; q < 8; ++q) bsh[warp * 128 + c0 + q] = bo[q];
        }
        __syncthreads();
        if (threadIdx.x < 128) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) s += bsh[w * 128 + threadIdx.x];
          addFx80(p.gGating + threadIdx.x, p.fxO ? p.fxO + threadIdx.x : nullptr, s);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Single-pass Bit-Exact C=128 LayerNorm Forward (matches lnFwdK reduction order;
//    non-transposed rows only — callers with inner != 0 remain on lnFwdK!)
// ---------------------------------------------------------------------------
template <class X>
__device__ __forceinline__ float ld1Scalar(const X* p) {
  if constexpr (sizeof(X) == 4) return *p;
  else return __bfloat162float(*p);
}
template <class Y>
__device__ __forceinline__ void st1Scalar(Y* p, float v) {
  if constexpr (sizeof(Y) == 4) *p = v;
  else *p = __float2bfloat16(v);
}

template <class X, class Y>
__global__ void __launch_bounds__(256) lnFwd128K(const X* __restrict__ x, const float* __restrict__ g,
                                                 const float* __restrict__ b, Y* __restrict__ y,
                                                 float* __restrict__ mean, float* __restrict__ rstd,
                                                 size_t rows, float eps, __nv_bfloat16* __restrict__ xc) {
  const size_t r = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const X* xr = x + r * 128;
  float xv[4];
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    xv[k] = ld1Scalar(xr + lane + 32 * k);
    s += xv[k];
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mu = s / 128.f;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float d = xv[k] - mu;
    v += d * d;
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float rs = rsqrtf(v / 128.f + eps);
  if (lane == 0) { mean[r] = mu; rstd[r] = rs; }
  Y* yr = y + r * 128;
  __nv_bfloat16* xcr = xc ? (xc + r * 128) : nullptr;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = lane + 32 * k;
    const float gv = g ? g[c] : 1.f;
    const float bv = b ? b[c] : 0.f;
    st1Scalar(yr + c, (xv[k] - mu) * rs * gv + bv);
    if (xcr) xcr[c] = __float2bfloat16(xv[k] - mu);
  }
}

// Per-device, thread-safe, CUDA-capture-safe readiness helpers (all template types spelled explicitly for CUDA 12.8).
inline bool readyGt80(cudaStream_t stream) {
  static std::mutex mu;
  static std::array<std::atomic<uint8_t>, 64> cache{};
  const uint8_t st = getState(mu, cache, stream, [](int dev) -> uint8_t {
    const bool ok =
        prepKernel(dev, gtFwdFused80K, gtFwd80Smem(), true) &&
        prepKernel(dev, gtBwdChunk80K<__nv_bfloat16>, gtBwd80Smem(), true) &&
        prepKernel(dev, gtBwdChunk80K<float>, gtBwd80Smem(), true);
    return ok ? 1u : 0u;
  });
  return (st & 1u) != 0;
}

inline bool readyTriProj80(cudaStream_t stream) {
  static std::mutex mu;
  static std::array<std::atomic<uint8_t>, 64> cache{};
  const uint8_t st = getState(mu, cache, stream, [](int dev) -> uint8_t {
    return prepKernel(dev, triProj80K, triProj80Smem(), true) ? 1u : 0u;
  });
  return (st & 1u) != 0;
}

inline bool readyTriMergeDxLn80(cudaStream_t stream) {
  static std::mutex mu;
  static std::array<std::atomic<uint8_t>, 64> cache{};
  const uint8_t st = getState(mu, cache, stream, [](int dev) -> uint8_t {
    const bool ok =
        prepKernel(dev, triMergeDxLn80K<false, false>, triMergeDxLn80Smem(), false) &&
        prepKernel(dev, triMergeDxLn80K<false, true>,  triMergeDxLn80Smem(), false) &&
        prepKernel(dev, triMergeDxLn80K<true,  false>, triMergeDxLn80Smem(), false) &&
        prepKernel(dev, triMergeDxLn80K<true,  true>,  triMergeDxLn80Smem(), false);
    return ok ? 1u : 0u;
  });
  return (st & 1u) != 0;
}

}  // namespace fuse80
}  // namespace grad

#endif  // LF_GRAD_FUSE80 && !defined(GRAD_F64)
