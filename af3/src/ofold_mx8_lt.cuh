// ofold_mx8_lt.cuh - Blackwell (sm_120) cuBLASLt MXFP8 (VEC32_UE8M0, ws=0)
// for OFold OPM (S>=32) and fused triGatePerm+MXFP8 triMult (T>=1024). Default-OFF.
#pragma once
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>
#include "ofold_ops.cuh"

#ifndef LF_OFOLD_MX8_LT
#define LF_OFOLD_MX8_LT 0
#endif
#if LF_OFOLD_MX8_LT < 0 || LF_OFOLD_MX8_LT > 1
#error "LF_OFOLD_MX8_LT must be 0 or 1"
#endif

namespace ofo {
namespace mx8lt {

#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800

inline bool& userNoFp8() { static bool v = false; return v; }

inline int selectHeuristicAlgo(const cublasLtMatmulHeuristicResult_t* res, int got, size_t maxWs) {
  if (!res || got <= 0) return -1;
  for (int i = 0; i < got; ++i) {
    if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= maxWs) return i;
  }
  return -1;
}

template <class T>
struct TmpGuard {
  T* p = nullptr;
  explicit TmpGuard(size_t n = 0) : p(n ? tmp<T>(n) : nullptr) {}
  TmpGuard(const TmpGuard&) = delete;
  TmpGuard& operator=(const TmpGuard&) = delete;
  TmpGuard(TmpGuard&& o) noexcept : p(o.p) { o.p = nullptr; }
  TmpGuard& operator=(TmpGuard&& o) noexcept {
    if (this != &o) { reset(); p = o.p; o.p = nullptr; }
    return *this;
  }
  void reset(size_t n = 0) {
    if (p) { fr(p); p = nullptr; }
    if (n) p = tmp<T>(n);
  }
  ~TmpGuard() { reset(); }
  T* get() const { return p; }
  explicit operator bool() const { return p != nullptr; }
};

__device__ __forceinline__ float sigmFastMx(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  const uint32_t u = __float_as_uint(amax);
  if ((u & 0x7fffffffu) >= 0x7f800000u) return 0xFFu;
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : (code > 253 ? 253 : code));
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  return (code >= 1u && code <= 253u) ? __uint_as_float((254u - code) << 23) : 0.f;
}
__device__ __forceinline__ size_t sfOff128x4(int row, int kb, int nKb) {
  const int kTile = kb >> 2, rTile = row >> 7, rIn = row & 127, kIn = kb & 3;
  const int tilesPerRow = (nKb + 3) >> 2;
  return (size_t)(rTile * tilesPerRow + kTile) * 512u
       + (size_t)(rIn & 31) * 16u + (size_t)(rIn >> 5) * 4u + (size_t)kIn;
}

// Coalesced SMEM-tiled transpose + quantize [S, N] half (row stride ldn) -> [N, Sp] E4M3 + 128x4 ue8m0.
__global__ void __launch_bounds__(256)
quantSbyNToMx8128x4K(const half* __restrict__ X, uint8_t* __restrict__ Q, uint8_t* __restrict__ Sc,
                     int S, int N, int Sp, int ldn, int colOffset) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float sm[32][33];
  const int s0 = (int)blockIdx.y * 32;
  const int n0 = (int)blockIdx.x * 32;
  const int tid = (int)threadIdx.x;
  const int r = tid >> 3, c4 = (tid & 7) * 4;
  if (n0 + c4 < N) {
    const int sr = s0 + r;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (sr < S) {
      const half* p = X + (size_t)sr * (size_t)ldn + (size_t)(colOffset + n0 + c4);
      if (n0 + c4 + 4 <= N && (((uintptr_t)p & 7u) == 0u)) {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v = make_float4(a.x, a.y, b.x, b.y);
      } else {
        if (n0 + c4 + 0 < N) v.x = __half2float(p[0]);
        if (n0 + c4 + 1 < N) v.y = __half2float(p[1]);
        if (n0 + c4 + 2 < N) v.z = __half2float(p[2]);
        if (n0 + c4 + 3 < N) v.w = __half2float(p[3]);
      }
    }
    sm[r][c4] = v.x; sm[r][c4 + 1] = v.y; sm[r][c4 + 2] = v.z; sm[r][c4 + 3] = v.w;
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  const int nKb = Sp >> 5;
  const int kb = (int)blockIdx.y;
  for (int cc = warp; cc < 32; cc += 8) {
    const int nc = n0 + cc;
    if (nc >= N) continue;
    const float v = sm[lane][cc];
    float m = fabsf(v);
    if (!isfinite(v)) m = __int_as_float(0x7f800000);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint32_t code = ue8m0Of(m);
    uint8_t qb = 0u;
    if (code >= 1u && code <= 253u) {
      __nv_fp8_e4m3 q(v * ue8m0Inv(code));
      qb = *reinterpret_cast<const uint8_t*>(&q);
    } else if (code == 0xFFu) {
      qb = 0x7fu;
    }
    Q[(size_t)nc * (size_t)Sp + (size_t)(s0 + lane)] = qb;
    if (lane == 0) Sc[sfOff128x4(nc, kb, nKb)] = (uint8_t)code;
  }
}
#else
;
#endif

// Fused triGatePerm + MXFP8 E4M3 + 128x4 ue8m0 (outgoing: !transA && transB).
__global__ void __launch_bounds__(256)
triGatePermMx8OutK(uint8_t* __restrict__ aQ, uint8_t* __restrict__ aSc,
                   uint8_t* __restrict__ bQ, uint8_t* __restrict__ bSc,
                   const half* __restrict__ lr4, const float* __restrict__ mask2,
                   int r0, int nr, int T, int Tp, int Hm, size_t sOne) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smL[32][33];
  __shared__ float smR[32][33];
  __shared__ float mTile[32];
  const int kb = (int)blockIdx.x, c0 = kb * 32;
  const int dr = (int)blockIdx.y, r = r0 + dr;
  const int h0 = (int)blockIdx.z * 32, nKb = Tp >> 5;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t qMat = (size_t)Tp * (size_t)Tp;
  if (r >= T) {
    for (int dh = warp; dh < 32; dh += 8) {
      const int h = h0 + dh;
      aQ[(size_t)h * qMat + (size_t)r * (size_t)Tp + (size_t)(c0 + lane)] = 0u;
      bQ[(size_t)h * qMat + (size_t)r * (size_t)Tp + (size_t)(c0 + lane)] = 0u;
      if (lane == 0) {
        aSc[(size_t)h * sOne + sfOff128x4(r, kb, nKb)] = 0x7fu;
        bSc[(size_t)h * sOne + sfOff128x4(r, kb, nKb)] = 0x7fu;
      }
    }
    return;
  }
  if (tid < 32) {
    const int c = c0 + tid;
    mTile[tid] = (c < T) ? (mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f) : 0.f;
  }
  __syncthreads();
  const int dc = tid >> 3, h4 = (tid & 7) << 2, c = c0 + dc, hIn = h0 + h4;
  float lv[4] = {0.f, 0.f, 0.f, 0.f}, rv[4] = {0.f, 0.f, 0.f, 0.f};
  if (dr < nr && c < T && hIn + 4 <= Hm) {
    const size_t base = ((size_t)dr * (size_t)T + (size_t)c) * (size_t)(4 * Hm) + (size_t)hIn;
    const float m = mask2 ? mTile[dc] : 1.f;
    const uint2 uL  = *reinterpret_cast<const uint2*>(lr4 + base);
    const uint2 uLg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)Hm);
    const uint2 uR  = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(2 * Hm));
    const uint2 uRg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(3 * Hm));
    const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&uL.x));
    const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&uL.y));
    const float2 lg0 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.x));
    const float2 lg1 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.y));
    lv[0] = l0.x * sigmFastMx(lg0.x) * m; lv[1] = l0.y * sigmFastMx(lg0.y) * m;
    lv[2] = l1.x * sigmFastMx(lg1.x) * m; lv[3] = l1.y * sigmFastMx(lg1.y) * m;
    const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
    const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
    const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
    const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
    rv[0] = r0f.x * sigmFastMx(rg0.x) * m; rv[1] = r0f.y * sigmFastMx(rg0.y) * m;
    rv[2] = r1f.x * sigmFastMx(rg1.x) * m; rv[3] = r1f.y * sigmFastMx(rg1.y) * m;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) { smL[dc][h4 + i] = lv[i]; smR[dc][h4 + i] = rv[i]; }
  __syncthreads();
  for (int dh = warp; dh < 32; dh += 8) {
    const int h = h0 + dh;
    const float vl = smL[lane][dh], vr = smR[lane][dh];
    float ml = isfinite(vl) ? fabsf(vl) : __int_as_float(0x7f800000);
    float mr = isfinite(vr) ? fabsf(vr) : __int_as_float(0x7f800000);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, o));
      mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, o));
    }
    const uint32_t cl = ue8m0Of(ml), cr = ue8m0Of(mr);
    uint8_t ql = 0u, qr = 0u;
    if (cl >= 1u && cl <= 253u) { __nv_fp8_e4m3 q(vl * ue8m0Inv(cl)); ql = *reinterpret_cast<const uint8_t*>(&q); }
    else if (cl == 0xFFu) ql = 0x7fu;
    if (cr >= 1u && cr <= 253u) { __nv_fp8_e4m3 q(vr * ue8m0Inv(cr)); qr = *reinterpret_cast<const uint8_t*>(&q); }
    else if (cr == 0xFFu) qr = 0x7fu;
    const size_t dst = (size_t)h * qMat + (size_t)r * (size_t)Tp + (size_t)(c0 + lane);
    aQ[dst] = ql; bQ[dst] = qr;
    if (lane == 0) {
      const size_t off = (size_t)h * sOne + sfOff128x4(r, kb, nKb);
      aSc[off] = (uint8_t)cl; bSc[off] = (uint8_t)cr;
    }
  }
}
#else
;
#endif

// Fused triGatePerm + MXFP8 E4M3 + 128x4 ue8m0 (incoming: transA && !transB). Requires r0 % 32 == 0.
__global__ void __launch_bounds__(256)
triGatePermMx8InK(uint8_t* __restrict__ aQ, uint8_t* __restrict__ aSc,
                  uint8_t* __restrict__ bQ, uint8_t* __restrict__ bSc,
                  const half* __restrict__ lr4, const float* __restrict__ mask2,
                  int r0, int nr, int T, int Tp, int Hm, size_t sOne) 
#if LF_OFOLD_OWN(0)
{
  __shared__ float smL[4][32][33];
  __shared__ float smR[4][32][33];
  const int c0 = (int)blockIdx.x * 4, kb = (r0 >> 5) + (int)blockIdx.y, rb0 = kb * 32;
  const int h0 = (int)blockIdx.z * 32, nKb = Tp >> 5;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int dc = lane >> 3, h4 = (lane & 7) << 2, c = c0 + dc, hIn = h0 + h4;
  const size_t qMat = (size_t)Tp * (size_t)Tp;
#pragma unroll
  for (int ir = 0; ir < 4; ++ir) {
    const int drBlock = warp + ir * 8, r = rb0 + drBlock, drPage = r - r0;
    float lv[4] = {0.f, 0.f, 0.f, 0.f}, rv[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < T && drPage < nr && c < T && hIn + 4 <= Hm) {
      const float m = mask2 ? mask2[(size_t)r * (size_t)T + (size_t)c] : 1.f;
      const size_t base = ((size_t)drPage * (size_t)T + (size_t)c) * (size_t)(4 * Hm) + (size_t)hIn;
      const uint2 uL  = *reinterpret_cast<const uint2*>(lr4 + base);
      const uint2 uLg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)Hm);
      const uint2 uR  = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(2 * Hm));
      const uint2 uRg = *reinterpret_cast<const uint2*>(lr4 + base + (size_t)(3 * Hm));
      const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&uL.x));
      const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&uL.y));
      const float2 lg0 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.x));
      const float2 lg1 = __half22float2(*reinterpret_cast<const __half2*>(&uLg.y));
      lv[0] = l0.x * sigmFastMx(lg0.x) * m; lv[1] = l0.y * sigmFastMx(lg0.y) * m;
      lv[2] = l1.x * sigmFastMx(lg1.x) * m; lv[3] = l1.y * sigmFastMx(lg1.y) * m;
      const float2 r0f = __half22float2(*reinterpret_cast<const __half2*>(&uR.x));
      const float2 r1f = __half22float2(*reinterpret_cast<const __half2*>(&uR.y));
      const float2 rg0 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.x));
      const float2 rg1 = __half22float2(*reinterpret_cast<const __half2*>(&uRg.y));
      rv[0] = r0f.x * sigmFastMx(rg0.x) * m; rv[1] = r0f.y * sigmFastMx(rg0.y) * m;
      rv[2] = r1f.x * sigmFastMx(rg1.x) * m; rv[3] = r1f.y * sigmFastMx(rg1.y) * m;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { smL[dc][h4 + i][drBlock] = lv[i]; smR[dc][h4 + i][drBlock] = rv[i]; }
  }
  __syncthreads();
  for (int idx = warp; idx < 128; idx += 8) {
    const int odc = idx >> 5, odh = idx & 31, oc = c0 + odc, h = h0 + odh;
    const float vl = smL[odc][odh][lane], vr = smR[odc][odh][lane];
    float ml = isfinite(vl) ? fabsf(vl) : __int_as_float(0x7f800000);
    float mr = isfinite(vr) ? fabsf(vr) : __int_as_float(0x7f800000);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, o));
      mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, o));
    }
    const uint32_t cl = (oc < T) ? ue8m0Of(ml) : 0x7fu;
    const uint32_t cr = (oc < T) ? ue8m0Of(mr) : 0x7fu;
    uint8_t ql = 0u, qr = 0u;
    if (oc < T) {
      if (cl >= 1u && cl <= 253u) { __nv_fp8_e4m3 q(vl * ue8m0Inv(cl)); ql = *reinterpret_cast<const uint8_t*>(&q); }
      else if (cl == 0xFFu) ql = 0x7fu;
      if (cr >= 1u && cr <= 253u) { __nv_fp8_e4m3 q(vr * ue8m0Inv(cr)); qr = *reinterpret_cast<const uint8_t*>(&q); }
      else if (cr == 0xFFu) qr = 0x7fu;
    }
    const size_t dst = (size_t)h * qMat + (size_t)oc * (size_t)Tp + (size_t)(rb0 + lane);
    aQ[dst] = ql; bQ[dst] = qr;
    if (lane == 0) {
      const size_t off = (size_t)h * sOne + sfOff128x4(oc, kb, nKb);
      aSc[off] = (uint8_t)cl; bSc[off] = (uint8_t)cr;
    }
  }
}
#else
;
#endif

inline void launchTriGatePermMx8(uint8_t* aQ, uint8_t* aSc, uint8_t* bQ, uint8_t* bSc,
                                 const half* lr4, const float* mask2,
                                 int r0, int nr, int T, int Tp, int Hm, size_t sOne, bool outgoing) {
  const int nrGrid = (r0 + nr == T) ? (Tp - r0) : nr;
  if (outgoing) {
    triGatePermMx8OutK<<<dim3(Tp / 32, nrGrid, Hm / 32), 256, 0, STREAM>>>(aQ, aSc, bQ, bSc, lr4, mask2, r0, nr, T, Tp, Hm, sOne);
  } else {
    triGatePermMx8InK<<<dim3(Tp / 4, nrGrid / 32, Hm / 32), 256, 0, STREAM>>>(aQ, aSc, bQ, bSc, lr4, mask2, r0, nr, T, Tp, Hm, sOne);
  }
}

struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool ok = false;
  Plan() = default;
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;
  Plan(Plan&& o) noexcept : op(o.op), la(o.la), lb(o.lb), lc(o.lc), algo(o.algo), ok(o.ok) {
    o.op = nullptr; o.la = o.lb = o.lc = nullptr; o.ok = false;
  }
  Plan& operator=(Plan&& o) noexcept {
    if (this != &o) {
      destroy();
      op = o.op; la = o.la; lb = o.lb; lc = o.lc; algo = o.algo; ok = o.ok;
      o.op = nullptr; o.la = o.lb = o.lc = nullptr; o.ok = false;
    }
    return *this;
  }
  void destroy() {
    if (la) { cublasLtMatrixLayoutDestroy(la); la = nullptr; }
    if (lb) { cublasLtMatrixLayoutDestroy(lb); lb = nullptr; }
    if (lc) { cublasLtMatrixLayoutDestroy(lc); lc = nullptr; }
    if (op) { cublasLtMatmulDescDestroy(op); op = nullptr; }
    ok = false;
  }
  ~Plan() { destroy(); }
};

struct State {
  cublasLtHandle_t lt = nullptr;
  std::map<std::tuple<int, int, int, int, int>, Plan> plans;
  int boundDev = -1;
  int devOk = 0;
  bool hooked = false;
  // Cleared by FORGET_HOOKS while CUDA is live; intentionally no ~State() calling cublasLtDestroy
  // at thread/process exit to avoid teardown-order segfaults after driver/device reset.
  void clear() {
    plans.clear();
    if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    boundDev = -1;
    devOk = 0;
  }
  bool ready() {
    if (userNoFp8()) return false;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (dev != boundDev) {
      if (capturingNow()) return false;
      clear();
      boundDev = dev;
    }
    if (devOk != 0) return devOk > 0;
    if (capturingNow()) return false;
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, dev));
    if (!(pr.major == 12 && pr.minor == 0)) { devOk = -1; return false; }
    if (!hooked) {
      FORGET_HOOKS.push_back([this] { this->clear(); });
      hooked = true;
    }
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { lt = nullptr; devOk = -1; return false; }
    devOk = 1;
    return true;
  }
  bool ensurePlan(int m, int n, int kp, int batch, cudaDataType dt) {
    auto key = std::make_tuple(m, n, kp, batch, (int)dt);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok;
    if (capturingNow() || !lt) return false;
    TmpGuard<uint8_t> pA(256), pB(256);
    return getPlan(m, n, kp, batch, dt, pA.get(), pB.get()) != nullptr;
  }
  Plan* getPlan(int m, int n, int kp, int batch, cudaDataType dt, const uint8_t* sA, const uint8_t* sB) {
    auto key = std::make_tuple(m, n, kp, batch, (int)dt);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok ? &it->second : nullptr;
    if (capturingNow() || !sA || !sB || !lt) return nullptr;
    Plan pl;
    cublasOperation_t tT = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    const int sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &tT, sizeof(tT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, kp, m, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, kp, n, kp) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&pl.lc, dt, m, n, m) == CUBLAS_STATUS_SUCCESS) {
      bool bOk = true;
      if (batch > 1) {
        const int64_t sAOff = (int64_t)kp * m, sBOff = (int64_t)kp * n, sCOff = (int64_t)m * n;
        bOk = cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, 4) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.la, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sAOff, 8) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lb, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sBOff, 8) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutSetAttribute(pl.lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sCOff, 8) == CUBLAS_STATUS_SUCCESS;
      }
      if (bOk) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
          const size_t ws = 0;  // ws=0 keeps matmul CUDA-graph safe
          cublasLtMatmulHeuristicResult_t res[4];
          int got = 0;
          if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 4, res, &got) == CUBLAS_STATUS_SUCCESS) {
            const int pick = selectHeuristicAlgo(res, got, ws);
            if (pick >= 0) {
              pl.algo = res[pick].algo;
              pl.ok = true;
            }
          }
          cublasLtMatmulPreferenceDestroy(pref);
        }
      }
    }
    if (!pl.ok) pl.destroy();
    it = plans.emplace(key, std::move(pl)).first;
    return it->second.ok ? &it->second : nullptr;
  }
};

inline State& st() { static LF_TLS State s; return s; }

inline size_t sfSize(int rows, int kp) {
  const int kb = kp >> 5;
  return ((size_t)(rows + 127) / 128 * 128) * ((size_t)(kb + 3) / 4 * 4);
}

inline cublasStatus_t runGemmStatus(int m, int n, int kp, int batch, const uint8_t* A, const uint8_t* sA,
                                    const uint8_t* B, const uint8_t* sB, void* C, cudaDataType dt) {
  auto& s = st();
  if (!s.ready() || !sA || !sB) return CUBLAS_STATUS_NOT_SUPPORTED;
  Plan* pl = s.getPlan(m, n, kp, batch, dt, sA, sB);
  if (!pl) return CUBLAS_STATUS_NOT_SUPPORTED;
  const float one = 1.f, zero = 0.f;
  cublasStatus_t stAttr = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
  if (stAttr != CUBLAS_STATUS_SUCCESS) return stAttr;
  stAttr = cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
  if (stAttr != CUBLAS_STATUS_SUCCESS) return stAttr;
  return cublasLtMatmul(s.lt, pl->op, &one, A, pl->la, B, pl->lb, &zero, C, pl->lc, C, pl->lc,
                        &pl->algo, nullptr, 0, STREAM);
}

inline bool runGemm(int m, int n, int kp, int batch, const uint8_t* A, const uint8_t* sA,
                    const uint8_t* B, const uint8_t* sB, void* C, cudaDataType dt) {
  return runGemmStatus(m, n, kp, batch, A, sA, B, sB, C, dt) == CUBLAS_STATUS_SUCCESS;
}

inline cublasStatus_t opmGemmTNStatus(const half* lH, void* O, int mRows, int nCols, int S, int ldn, int i0K,
                                      const uint8_t* rQ, const uint8_t* rSc, int Sp,
                                      cudaDataType dtOut = CUDA_R_32F) {
  if (!st().ready() || (mRows & 15) != 0 || (nCols & 15) != 0 || !rQ || !rSc) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!st().ensurePlan(nCols, mRows, Sp, 1, dtOut)) return CUBLAS_STATUS_NOT_SUPPORTED;
  const size_t slBytes = sfSize(mRows, Sp);
  TmpGuard<uint8_t> lQ((size_t)mRows * (size_t)Sp);
  TmpGuard<uint8_t> lSc(slBytes);
  if (!lQ.p || !lSc.p) return CUBLAS_STATUS_ALLOC_FAILED;
  CK(cudaMemsetAsync(lSc.get(), 0, slBytes, STREAM));
  quantSbyNToMx8128x4K<<<dim3((mRows + 31) / 32, (S + 31) / 32), 256, 0, STREAM>>>(lH, lQ.get(), lSc.get(), S, mRows, Sp, ldn, i0K);
  return runGemmStatus(nCols, mRows, Sp, 1, rQ, rSc, lQ.get(), lSc.get(), O, dtOut);
}

inline bool opmGemmTN(const half* lH, float* O, int mRows, int nCols, int S, int ldn, int i0K,
                      const uint8_t* rQ, const uint8_t* rSc, int Sp) {
  return opmGemmTNStatus(lH, O, mRows, nCols, S, ldn, i0K, rQ, rSc, Sp, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
}

#endif  // LF_OFOLD_MX8_LT && CUBLAS_VERSION >= 120800

}  // namespace mx8lt
}  // namespace ofo
