// vjp_plan.cuh - Header-only batched FP32 (CUBLAS_PEDANTIC_MATH) VJP engine for BioEmu2.
// Implements:
//   LF_BE2_VJP_OPT=1    : M-batched execution, 2 syncs/chunk, zero dead adaLn tmp,
//                         fused float4 LN/adaLN/gatedAdd/SwiGLU, deterministic CSR gathers,
//                         recompute-P atomic-free attention (vjp_attn.cuh).
//   LF_BE2_VJP_JVP=1    : Mixed-mode 1D scalar-tt forward JVP (SigmaCut) with atomic-free
//                         per-particle per-block FP64 ttAcc[p * 256 + bx] (no cross-particle mixing).
//   LF_BE2_VJP_FACTOR=1 : Exact per-particle factored s_to_q_mixer forward & algebraic adjoint
//                         (zero weight copies, mu_a-subtracted, zero cross-particle collapse).
// Strictly header-only (grad/test_bioemu2den.cu includes vjp.cuh directly).
#pragma once
#include "../../af3/src/kshard.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>
#include <cublasLt.h>
#include <unordered_map>
#include "vjp_attn.cuh"

namespace be2vjp {

inline uint64_t VJP_JOB_EPOCH = 0;

// -------------------- 1. Deterministic Job Maps (Epoch-keyed CSR, no TOK_START req) --------------------
struct VjpMaps {
  uint64_t epoch = 0;
  int boundDev = -1;
  int T = 0, N = 0;
  bool ctrInjective = true;
  bool valid = false;
  int* atomRow = nullptr;      // [N] apad[i] ? tok[i] : T
  int* atomTok = nullptr;      // [N] apad[i] ? tok[i] : -1
  int* realRow = nullptr;      // [T + 1] 1..1, 0
  int* tokAtomOff = nullptr;   // [T + 1] CSR: real atoms i in token t (ascending i)
  int* tokAtomIdx = nullptr;   // [numRealAtoms]
  int* rowAtomOff = nullptr;   // [T + 2] CSR: atoms i with atomRow[i] == r (r in 0..T)
  int* rowAtomIdx = nullptr;   // [N]
  int* ctrTokOff = nullptr;    // [N + 1] CSR: tokens t with center[t] == i (ascending t)
  int* ctrTokIdx = nullptr;    // [T]
  int* ctrOfAtom = nullptr;    // [N] if ctrInjective: tok t or -1
  int* atomMask = nullptr;     // [N] copy of M.i("atom_mask")
  int* tokPad = nullptr;       // [T] copy of M.i("token_pad_mask")
  int* atomPad = nullptr;      // [N] copy of M.i("atom_pad_mask")
  int* ctrIdx = nullptr;       // [T] copy of M.i("token_center_atom_index")
  // Host-cached fourier weights/biases for sync-free exact cosf/FP64-sin staging
  int fourierF = 0;
  const float* fwPtr = nullptr;
  const float* fbPtr = nullptr;
  size_t mSegs = 0;
  std::vector<float> fw, fb;

  void clear() {
    int prevDev = -1;
    bool switched = false;
    if (boundDev >= 0 && cudaGetDevice(&prevDev) == cudaSuccess && prevDev != boundDev) {
      switched = (cudaSetDevice(boundDev) == cudaSuccess);
    }
    auto freep = [](int*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    freep(atomRow); freep(atomTok); freep(realRow);
    freep(tokAtomOff); freep(tokAtomIdx);
    freep(rowAtomOff); freep(rowAtomIdx);
    freep(ctrTokOff); freep(ctrTokIdx); freep(ctrOfAtom);
    freep(atomMask); freep(tokPad); freep(atomPad); freep(ctrIdx);
    if (switched && prevDev >= 0) (void)cudaSetDevice(prevDev);
    fw.clear(); fb.clear(); fourierF = 0; fwPtr = nullptr; fbPtr = nullptr; mSegs = 0;
    boundDev = -1;
    epoch = 0; T = 0; N = 0; ctrInjective = true; valid = false;
  }
  void ensure(int T_, int N_, const float* fwDev, const float* fbDev, int F) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) lfFailJob("BioEmu2 VJP: cudaGetDevice failed");
    if (valid && boundDev == dev && epoch == VJP_JOB_EPOCH && T == T_ && N == N_ && fourierF == F && fwPtr == fwDev && fbPtr == fbDev && mSegs == M.segs.size()) return;
    clear();
    boundDev = dev;
    T = T_; N = N_; epoch = VJP_JOB_EPOCH;
    const int* tok = M.i("token_idx_at_atom");
    const int* apad = M.i("atom_pad_mask");
    const int* tpad = M.i("token_pad_mask");
    const int* amask = M.i("atom_mask");
    const int* ctr = M.i("token_center_atom_index");

    std::vector<int> hAtomRow(N), hAtomTok(N), hRealRow(T + 1, 1);
    hRealRow[T] = 0;
    std::vector<std::vector<int>> ta(T), ra(T + 1), ct(N);
    for (int i = 0; i < N; ++i) {
      int r = apad[i] ? tok[i] : T;
      int tk = apad[i] ? tok[i] : -1;
      hAtomRow[i] = r;
      hAtomTok[i] = tk;
      if (r >= 0 && r <= T) ra[r].push_back(i);
      if (tk >= 0 && tk < T) ta[tk].push_back(i);
    }
    bool inj = true;
    std::vector<int> hCtrOfAtom(N, -1);
    for (int t = 0; t < T; ++t) {
      int c = ctr[t];
      if (c >= 0 && c < N) {
        ct[c].push_back(t);
        if (hCtrOfAtom[c] >= 0) inj = false;
        hCtrOfAtom[c] = t;
      }
    }
    auto packCSR = [](const std::vector<std::vector<int>>& lists, std::vector<int>& off, std::vector<int>& idx) {
      off.resize(lists.size() + 1);
      off[0] = 0;
      idx.clear();
      for (size_t i = 0; i < lists.size(); ++i) {
        for (int v : lists[i]) idx.push_back(v);
        off[i + 1] = (int)idx.size();
      }
    };
    std::vector<int> taOff, taIdx, raOff, raIdx, ctOff, ctIdx;
    packCSR(ta, taOff, taIdx);
    packCSR(ra, raOff, raIdx);
    packCSR(ct, ctOff, ctIdx);
    auto up = [](const std::vector<int>& v) -> int* {
      if (v.empty()) return nullptr;
      int* d = nullptr;
      CK(cudaMalloc(&d, v.size() * 4));
      CK(cudaMemcpyAsync(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice, STREAM));
      return d;
    };
    atomRow = up(hAtomRow);
    atomTok = up(hAtomTok);
    realRow = up(hRealRow);
    tokAtomOff = up(taOff);
    tokAtomIdx = up(taIdx);
    rowAtomOff = up(raOff);
    rowAtomIdx = up(raIdx);
    ctrTokOff = up(ctOff);
    ctrTokIdx = up(ctIdx);
    ctrOfAtom = up(hCtrOfAtom);
    atomMask = up(std::vector<int>(amask, amask + N));
    tokPad = up(std::vector<int>(tpad, tpad + T));
    atomPad = up(std::vector<int>(apad, apad + N));
    ctrIdx = up(std::vector<int>(ctr, ctr + T));
    ctrInjective = inj;
    fourierF = F; fwPtr = fwDev; fbPtr = fbDev; mSegs = M.segs.size();
    fw = download(fwDev, F);
    fb = download(fbDev, F);
    valid = true;
  }
};

inline VjpMaps VJP_MAPS;

inline void (*LT_CLEAR_HOOK)() = nullptr;
inline void resetJobPlans() {
  if (LT_CLEAR_HOOK) LT_CLEAR_HOOK();
  VJP_MAPS.clear();
  ++VJP_JOB_EPOCH;
}
struct VjpResetHookReg { VjpResetHookReg() { RESET_PLANS_HOOK = resetJobPlans; } };
inline VjpResetHookReg VJP_RESET_HOOK_REG;

// -------------------- 2. Optimized Batched Fused Kernels (Pure FP32) --------------------
static constexpr int TT_SLOTS = 256;

__device__ __forceinline__ float siluVal(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float siluGrad(float x) {
  float s = 1.f / (1.f + expf(-x));
  return s * (1.f + x * (1.f - s));
}

// Fast block-sum reduction into atomic-free double slot ttAcc[p * TT_SLOTS + bx]
template <int BLOCK>
__device__ __forceinline__ void blockAddTT(double* ttAcc, int p, double val) {
  __shared__ double s[BLOCK];
  s[threadIdx.x] = val;
  __syncthreads();
  for (int o = BLOCK >> 1; o; o >>= 1) {
    if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) ttAcc[(size_t)p * TT_SLOTS + blockIdx.x] += s[0];
}

__global__ void vjpMaskScaleFwdK(const float* __restrict__ x, float* __restrict__ y,
                                 const int* __restrict__ mask, float cIn, int M, int N)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)M * N * 3;
  if (t >= total) return;
  int a = (int)((t / 3) % N);
  y[t] = mask[a] ? x[t] * cIn : 0.f;
}
#else
;
#endif

__global__ void vjpMaskScaleBwdK(float* __restrict__ gx, const float* __restrict__ gr,
                                 const float* __restrict__ x, const int* __restrict__ mask,
                                 float cIn, double* __restrict__ cInDot, int N)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  size_t base = (size_t)p * N * 3;
  double acc = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N * 3; i += gridDim.x * blockDim.x) {
    if (mask[i / 3]) {
      float g = gr[base + i];
      gx[base + i] += g * cIn;
      acc += (double)g * x[base + i];
    }
  }
  blockAddTT<256>(cInDot, p, acc);
}
#else
;
#endif

__global__ void vjpDenOutFwdK(const float* __restrict__ x, const float* __restrict__ out,
                              float* __restrict__ den, float cSkip, float cOut, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  den[t] = x[t] * cSkip + out[t] * cOut;
}
#else
;
#endif

__global__ void vjpDenOutBwdK(const float* __restrict__ w, const float* __restrict__ x,
                              const float* __restrict__ out, float* __restrict__ gx,
                              float* __restrict__ gout, float cSkip, float cOut,
                              double* __restrict__ cSkipDot, double* __restrict__ cOutDot, int N3)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  size_t base = (size_t)p * N3;
  double ds = 0.0, dO = 0.0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N3; i += gridDim.x * blockDim.x) {
    float wi = w[base + i];
    gx[base + i] = wi * cSkip;
    gout[base + i] = wi * cOut;
    ds += (double)wi * x[base + i];
    dO += (double)wi * out[base + i];
  }
  __shared__ double ss[256], so[256];
  ss[threadIdx.x] = ds; so[threadIdx.x] = dO;
  __syncthreads();
  for (int o = 128; o; o >>= 1) {
    if (threadIdx.x < o) { ss[threadIdx.x] += ss[threadIdx.x + o]; so[threadIdx.x] += so[threadIdx.x + o]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    cSkipDot[(size_t)p * TT_SLOTS + blockIdx.x] += ss[0];
    cOutDot[(size_t)p * TT_SLOTS + blockIdx.x] += so[0];
  }
}
#else
;
#endif

__global__ void vjpAddF4K(const float* __restrict__ a, const float* __restrict__ b,
                          float* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n4 = n >> 2;
  if (t < n4) {
    float4 av = reinterpret_cast<const float4*>(a)[t];
    float4 bv = reinterpret_cast<const float4*>(b)[t];
    reinterpret_cast<float4*>(y)[t] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
  }
}
#else
;
#endif

__global__ void vjpAddBroadcastRowK(const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ y, const int* __restrict__ mask,
                                    int M, int R, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t total4 = (size_t)M * R * c4;
  if (t >= total4) return;
  int col4 = (int)(t % c4);
  size_t row = t / c4;
  int r = (int)(row % R);
  int p = (int)(row / R);
  float4 av = reinterpret_cast<const float4*>(a)[t];
  if (!mask || mask[r]) {
    float4 bv = reinterpret_cast<const float4*>(b)[(size_t)p * c4 + col4];
    av.x += bv.x; av.y += bv.y; av.z += bv.z; av.w += bv.w;
  }
  reinterpret_cast<float4*>(y)[t] = av;
}
#else
;
#endif

__global__ void vjpMaskRowsFwdK(const float* __restrict__ x, float* __restrict__ y,
                                const int* __restrict__ mask, int M, int R, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t total4 = (size_t)M * R * c4;
  if (t >= total4) return;
  int r = (int)((t / c4) % R);
  float4 v = mask[r] ? reinterpret_cast<const float4*>(x)[t] : make_float4(0.f, 0.f, 0.f, 0.f);
  reinterpret_cast<float4*>(y)[t] = v;
}
#else
;
#endif

__global__ void vjpMaskRowsBwdWriteK(float* __restrict__ gx, const float* __restrict__ gy,
                                     const int* __restrict__ mask, int M, int R, int C, bool acc)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t total4 = (size_t)M * R * c4;
  if (t >= total4) return;
  int r = (int)((t / c4) % R);
  if (mask[r]) {
    float4 gv = reinterpret_cast<const float4*>(gy)[t];
    if (acc) {
      float4 prev = reinterpret_cast<const float4*>(gx)[t];
      gv.x += prev.x; gv.y += prev.y; gv.z += prev.z; gv.w += prev.w;
    }
    reinterpret_cast<float4*>(gx)[t] = gv;
  } else if (!acc) {
    reinterpret_cast<float4*>(gx)[t] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
}
#else
;
#endif

__global__ void vjpColSumMaskedBwdK(float* __restrict__ gb, const float* __restrict__ gy,
                                    const int* __restrict__ mask, int R, int C, bool acc)
#if LF_OWN(0)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int p = (int)blockIdx.y;
  if (c >= C) return;
  double s = 0.0;
  size_t base = (size_t)p * R * C + c;
  for (int r = 0; r < R; ++r) {
    if (!mask || mask[r]) s += (double)gy[base + (size_t)r * C];
  }
  size_t out = (size_t)p * C + c;
  gb[out] = acc ? (gb[out] + (float)s) : (float)s;
}
#else
;
#endif

// Broadcast-add [M, R, C] += [R, C] (for static a0, q0) or [M, R, C] += [M, R, C]
__global__ void vjpAddStaticRowsK(const float* __restrict__ statR, const float* __restrict__ x,
                                  float* __restrict__ y, int M, int R, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t total4 = (size_t)M * R * c4;
  if (t >= total4) return;
  size_t rc4 = (size_t)R * c4;
  float4 sv = reinterpret_cast<const float4*>(statR)[t % rc4];
  float4 xv = reinterpret_cast<const float4*>(x)[t];
  reinterpret_cast<float4*>(y)[t] = make_float4(sv.x + xv.x, sv.y + xv.y, sv.z + xv.z, sv.w + xv.w);
}
#else
;
#endif

// Batched LayerNorm (warp-per-row, float4 when C%4==0)
__global__ void vjpLnFwdF4K(const float* __restrict__ x, float* __restrict__ y,
                            float* __restrict__ xhat, float* __restrict__ inv,
                            size_t rows, int C, const float* __restrict__ w, const float* __restrict__ b)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int c4 = C >> 2;
  const float4* xr = reinterpret_cast<const float4*>(x) + row * c4;
  float4* yr = reinterpret_cast<float4*>(y) + row * c4;
  float4* hr = xhat ? (reinterpret_cast<float4*>(xhat) + row * c4) : nullptr;
  float s = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xr[i];
    s += (v.x + v.y) + (v.z + v.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float var = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xr[i];
    float dx = v.x - mu, dy = v.y - mu, dz = v.z - mu, dw = v.w - mu;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
  const float iv = rsqrtf(var / (float)C + 1e-5f);
  if (lane == 0 && inv) inv[row] = iv;
  const float4* w4 = reinterpret_cast<const float4*>(w);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  for (int i = lane; i < c4; i += 32) {
    float4 v = xr[i];
    float4 h = make_float4((v.x - mu) * iv, (v.y - mu) * iv, (v.z - mu) * iv, (v.w - mu) * iv);
    if (hr) hr[i] = h;
    float4 wv = w4 ? __ldg(w4 + i) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 bv = b4 ? __ldg(b4 + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    yr[i] = make_float4(h.x * wv.x + bv.x, h.y * wv.y + bv.y, h.z * wv.z + bv.z, h.w * wv.w + bv.w);
  }
}
#else
;
#endif

__global__ void vjpLnBwdF4K(float* __restrict__ gx, const float* __restrict__ gy,
                            const float* __restrict__ xhat, const float* __restrict__ inv,
                            size_t rows, int C, const float* __restrict__ w, bool acc)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int c4 = C >> 2;
  const float4* gyr = reinterpret_cast<const float4*>(gy) + row * c4;
  const float4* hr = reinterpret_cast<const float4*>(xhat) + row * c4;
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float4* gxr = reinterpret_cast<float4*>(gx) + row * c4;
  float m1 = 0.f, m2 = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 gv = gyr[i];
    float4 hv = hr[i];
    float4 wv = w4 ? __ldg(w4 + i) : make_float4(1.f, 1.f, 1.f, 1.f);
    float gx0 = gv.x * wv.x, gx1 = gv.y * wv.y, gx2 = gv.z * wv.z, gx3 = gv.w * wv.w;
    m1 += (gx0 + gx1) + (gx2 + gx3);
    m2 += (gx0 * hv.x + gx1 * hv.y) + (gx2 * hv.z + gx3 * hv.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) {
    m1 += __shfl_xor_sync(0xffffffffu, m1, o);
    m2 += __shfl_xor_sync(0xffffffffu, m2, o);
  }
  m1 /= (float)C; m2 /= (float)C;
  const float iv = inv[row];
  for (int i = lane; i < c4; i += 32) {
    float4 gv = gyr[i];
    float4 hv = hr[i];
    float4 wv = w4 ? __ldg(w4 + i) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 dx = make_float4(
      iv * (gv.x * wv.x - m1 - hv.x * m2),
      iv * (gv.y * wv.y - m1 - hv.y * m2),
      iv * (gv.z * wv.z - m1 - hv.z * m2),
      iv * (gv.w * wv.w - m1 - hv.w * m2));
    if (acc) {
      float4 prev = gxr[i];
      dx.x += prev.x; dx.y += prev.y; dx.z += prev.z; dx.w += prev.w;
    }
    gxr[i] = dx;
  }
}
#else
;
#endif

// Forward-mode JVP LayerNorm for [val; tan] stacked rows (R rows val, R rows tan)
__global__ void vjpLnJvpF4K(const float* __restrict__ x, float* __restrict__ y,
                            int R, int C, const float* __restrict__ w, const float* __restrict__ b)
#if LF_OWN(0)
{
  int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (r >= R) return;
  const int c4 = C >> 2;
  const float4* xv = reinterpret_cast<const float4*>(x) + (size_t)r * c4;
  const float4* xd = xv + (size_t)R * c4;
  float4* yv = reinterpret_cast<float4*>(y) + (size_t)r * c4;
  float4* yd = yv + (size_t)R * c4;
  float sv = 0.f, sd = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xv[i], d = xd[i];
    sv += (v.x + v.y) + (v.z + v.w);
    sd += (d.x + d.y) + (d.z + d.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) {
    sv += __shfl_xor_sync(0xffffffffu, sv, o);
    sd += __shfl_xor_sync(0xffffffffu, sd, o);
  }
  const float mu = sv / (float)C;
  const float mud = sd / (float)C;
  float var = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xv[i];
    float dx = v.x - mu, dy = v.y - mu, dz = v.z - mu, dw = v.w - mu;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
  const float iv = rsqrtf(var / (float)C + 1e-5f);
  float hd = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xv[i], d = xd[i];
    hd += ((v.x - mu) * (d.x - mud) + (v.y - mu) * (d.y - mud))
        + ((v.z - mu) * (d.z - mud) + (v.w - mu) * (d.w - mud));
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) hd += __shfl_xor_sync(0xffffffffu, hd, o);
  const float coeff = (hd * iv) / (float)C;
  const float4* w4 = reinterpret_cast<const float4*>(w);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  for (int i = lane; i < c4; i += 32) {
    float4 v = xv[i], d = xd[i];
    float4 h = make_float4((v.x - mu) * iv, (v.y - mu) * iv, (v.z - mu) * iv, (v.w - mu) * iv);
    float4 hdot = make_float4(
      iv * ((d.x - mud) - h.x * coeff),
      iv * ((d.y - mud) - h.y * coeff),
      iv * ((d.z - mud) - h.z * coeff),
      iv * ((d.w - mud) - h.w * coeff));
    float4 wv = w4 ? __ldg(w4 + i) : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 bv = b4 ? __ldg(b4 + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    yv[i] = make_float4(h.x * wv.x + bv.x, h.y * wv.y + bv.y, h.z * wv.z + bv.z, h.w * wv.w + bv.w);
    yd[i] = make_float4(hdot.x * wv.x, hdot.y * wv.y, hdot.z * wv.z, hdot.w * wv.w);
  }
}
#else
;
#endif

__global__ void vjpSiluJvpF4K(const float* __restrict__ x, float* __restrict__ y, size_t halfN)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t h4 = halfN >> 2;
  if (t >= h4) return;
  float4 v = reinterpret_cast<const float4*>(x)[t];
  float4 d = reinterpret_cast<const float4*>(x)[h4 + t];
  reinterpret_cast<float4*>(y)[t] = make_float4(siluVal(v.x), siluVal(v.y), siluVal(v.z), siluVal(v.w));
  reinterpret_cast<float4*>(y)[h4 + t] = make_float4(d.x * siluGrad(v.x), d.y * siluGrad(v.y), d.z * siluGrad(v.z), d.w * siluGrad(v.w));
}
#else
;
#endif

__global__ void vjpSwigluJvpF4K(const float* __restrict__ u, const float* __restrict__ v,
                                float* __restrict__ out, size_t halfN)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t h4 = halfN >> 2;
  if (t >= h4) return;
  float4 uv = reinterpret_cast<const float4*>(u)[t];
  float4 ud = reinterpret_cast<const float4*>(u)[h4 + t];
  float4 vv = reinterpret_cast<const float4*>(v)[t];
  float4 vd = reinterpret_cast<const float4*>(v)[h4 + t];
  float s0 = siluVal(uv.x), s1 = siluVal(uv.y), s2 = siluVal(uv.z), s3 = siluVal(uv.w);
  float g0 = siluGrad(uv.x), g1 = siluGrad(uv.y), g2 = siluGrad(uv.z), g3 = siluGrad(uv.w);
  reinterpret_cast<float4*>(out)[t] = make_float4(s0 * vv.x, s1 * vv.y, s2 * vv.z, s3 * vv.w);
  reinterpret_cast<float4*>(out)[h4 + t] = make_float4(
    ud.x * g0 * vv.x + s0 * vd.x, ud.y * g1 * vv.y + s1 * vd.y,
    ud.z * g2 * vv.z + s2 * vd.z, ud.w * g3 * vv.w + s3 * vd.w);
}
#else
;
#endif

__global__ void vjpMaskAddJvpF4K(const float* __restrict__ x, const float* __restrict__ h,
                                 float* __restrict__ y, const int* __restrict__ mask,
                                 int R, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t rc4 = (size_t)R * c4;
  if (t >= rc4) return;
  int r = (int)(t / c4);
  float4 xv = reinterpret_cast<const float4*>(x)[t];
  float4 xd = reinterpret_cast<const float4*>(x)[rc4 + t];
  if (mask[r]) {
    float4 hv = reinterpret_cast<const float4*>(h)[t];
    float4 hd = reinterpret_cast<const float4*>(h)[rc4 + t];
    xv.x += hv.x; xv.y += hv.y; xv.z += hv.z; xv.w += hv.w;
    xd.x += hd.x; xd.y += hd.y; xd.z += hd.z; xd.w += hd.w;
  }
  reinterpret_cast<float4*>(y)[t] = xv;
  reinterpret_cast<float4*>(y)[rc4 + t] = xd;
}
#else
;
#endif

__global__ void vjpInitCondJvpK(const float* __restrict__ sc0, const float* __restrict__ fr,
                                float* __restrict__ out, int T, int Dt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int d4 = Dt >> 2;
  size_t n4 = (size_t)(T + 1) * d4;
  if (t >= n4) return;
  int r = (int)(t / d4), c4 = (int)(t - (size_t)r * d4);
  if (r < T) {
    float4 s = reinterpret_cast<const float4*>(sc0)[t];
    float4 fv = reinterpret_cast<const float4*>(fr)[c4];
    float4 fd = reinterpret_cast<const float4*>(fr)[d4 + c4];
    reinterpret_cast<float4*>(out)[t] = make_float4(s.x + fv.x, s.y + fv.y, s.z + fv.z, s.w + fv.w);
    reinterpret_cast<float4*>(out)[n4 + t] = fd;
  } else {
    reinterpret_cast<float4*>(out)[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(out)[n4 + t] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
}
#else
;
#endif

__global__ void vjpSliceTokJvpK(const float* __restrict__ cond, float* __restrict__ condTok, int T, int Dt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int d4 = Dt >> 2;
  size_t tc4 = (size_t)T * d4;
  size_t sc4 = (size_t)(T + 1) * d4;
  if (t >= tc4) return;
  reinterpret_cast<float4*>(condTok)[t] = reinterpret_cast<const float4*>(cond)[t];
  reinterpret_cast<float4*>(condTok)[tc4 + t] = reinterpret_cast<const float4*>(cond)[sc4 + t];
}
#else
;
#endif

// Fused LN + adaLN forward: reads cond directly via rowMap (or identity if rowMap==nullptr)
// When jvpShared==true: cond is [condR, ldc] shared across all M particles.
// When jvpShared==false: cond is [M, condR, ldc].
__global__ void vjpAdaLnFwdF4K(const float* __restrict__ x, const float* __restrict__ cond,
                               int condR, int ldc, int oa, int ob,
                               const int* __restrict__ rowMap, bool jvpShared,
                               float* __restrict__ y, float* __restrict__ xhat, float* __restrict__ inv,
                               int M, int R, int C)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)M * R) return;
  const int p = (int)(row / R), r = (int)(row - (size_t)p * R);
  const int cr = rowMap ? rowMap[r] : r;
  const size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * condR + cr);
  const int c4 = C >> 2;
  const float4* xr = reinterpret_cast<const float4*>(x) + row * c4;
  float4* yr = reinterpret_cast<float4*>(y) + row * c4;
  float4* hr = reinterpret_cast<float4*>(xhat) + row * c4;
  float s = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xr[i];
    s += (v.x + v.y) + (v.z + v.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / (float)C;
  float var = 0.f;
  for (int i = lane; i < c4; i += 32) {
    float4 v = xr[i];
    float dx = v.x - mu, dy = v.y - mu, dz = v.z - mu, dw = v.w - mu;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
  const float iv = rsqrtf(var / (float)C + 1e-5f);
  if (lane == 0) inv[row] = iv;
  const float4* a4 = reinterpret_cast<const float4*>(cond + cRow * ldc + oa);
  const float4* b4 = reinterpret_cast<const float4*>(cond + cRow * ldc + ob);
  for (int i = lane; i < c4; i += 32) {
    float4 v = xr[i];
    float4 h = make_float4((v.x - mu) * iv, (v.y - mu) * iv, (v.z - mu) * iv, (v.w - mu) * iv);
    hr[i] = h;
    float4 av = __ldg(a4 + i), bv = __ldg(b4 + i);
    yr[i] = make_float4(h.x * (1.f + av.x) + bv.x, h.y * (1.f + av.y) + bv.y,
                        h.z * (1.f + av.z) + bv.z, h.w * (1.f + av.w) + bv.w);
  }
}
#else
;
#endif

// Fused adaBack + lnBack (+ optional JVP ttAcc!). Zero gn DRAM!
// When jvpShared==true: condDot is [condR, ldc] at cond + condR*ldc.
__global__ void vjpAdaLnBwdF4K(float* __restrict__ gx, const float* __restrict__ gy,
                               const float* __restrict__ xhat, const float* __restrict__ inv,
                               const float* __restrict__ cond, int condR, int ldc, int oa, int ob,
                               const int* __restrict__ rowMap, bool jvpShared,
                               double* __restrict__ ttAcc, int M, int R, int C, bool accGx)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  int warpInBlk = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int warpsPerBlk = blockDim.x >> 5;
  const int c4 = C >> 2;
  double tsum = 0.0;
  for (int r = (int)blockIdx.x * warpsPerBlk + warpInBlk; r < R; r += (int)gridDim.x * warpsPerBlk) {
    float rtt = 0.f;
    size_t row = (size_t)p * R + r;
    int cr = rowMap ? rowMap[r] : r;
    size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * condR + cr);
    const float4* gyr = reinterpret_cast<const float4*>(gy) + row * c4;
    const float4* hr = reinterpret_cast<const float4*>(xhat) + row * c4;
    const float4* a4 = reinterpret_cast<const float4*>(cond + cRow * ldc + oa);
    const float4* ad4 = jvpShared ? reinterpret_cast<const float4*>(cond + ((size_t)condR + cRow) * ldc + oa) : nullptr;
    const float4* bd4 = jvpShared ? reinterpret_cast<const float4*>(cond + ((size_t)condR + cRow) * ldc + ob) : nullptr;
    float m1 = 0.f, m2 = 0.f;
    for (int i = lane; i < c4; i += 32) {
      float4 gv = gyr[i], hv = hr[i], av = __ldg(a4 + i);
      float g0 = gv.x * (1.f + av.x), g1 = gv.y * (1.f + av.y);
      float g2 = gv.z * (1.f + av.z), g3 = gv.w * (1.f + av.w);
      m1 += (g0 + g1) + (g2 + g3);
      m2 += (g0 * hv.x + g1 * hv.y) + (g2 * hv.z + g3 * hv.w);
      if (ttAcc) {
        float4 ad = __ldg(ad4 + i), bd = __ldg(bd4 + i);
        rtt += gv.x * fmaf(ad.x, hv.x, bd.x)
             + gv.y * fmaf(ad.y, hv.y, bd.y)
             + gv.z * fmaf(ad.z, hv.z, bd.z)
             + gv.w * fmaf(ad.w, hv.w, bd.w);
      }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
      m1 += __shfl_xor_sync(0xffffffffu, m1, o);
      m2 += __shfl_xor_sync(0xffffffffu, m2, o);
    }
    m1 /= (float)C; m2 /= (float)C;
    const float iv = inv[row];
    float4* gxr = reinterpret_cast<float4*>(gx) + row * c4;
    for (int i = lane; i < c4; i += 32) {
      float4 gv = gyr[i], hv = hr[i], av = __ldg(a4 + i);
      float4 dx = make_float4(
        iv * (gv.x * (1.f + av.x) - m1 - hv.x * m2),
        iv * (gv.y * (1.f + av.y) - m1 - hv.y * m2),
        iv * (gv.z * (1.f + av.z) - m1 - hv.z * m2),
        iv * (gv.w * (1.f + av.w) - m1 - hv.w * m2));
      if (accGx) {
        float4 prev = gxr[i];
        dx.x += prev.x; dx.y += prev.y; dx.z += prev.z; dx.w += prev.w;
      }
      gxr[i] = dx;
    }
    tsum += (double)rtt;
  }
  if (ttAcc) blockAddTT<256>(ttAcc, p, tsum);
}
#else
;
#endif

// Deterministic CSR cond gradient for JVP=0: 1 thread per (p, cr, col)
__global__ void vjpAdaCondBwdCsrK(float* __restrict__ gc, const float* __restrict__ gy,
                                  const float* __restrict__ xhat, const int* __restrict__ off,
                                  const int* __restrict__ idx, int condR, int ldc, int oa, int ob,
                                  int R, int C)
#if LF_OWN(0)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int p = (int)blockIdx.z;
  if (c >= C) return;
  for (int cr = (int)blockIdx.y; cr < condR; cr += (int)gridDim.y) {
    double sa = 0.0, sb = 0.0;
    if (off && idx) {
      for (int k = off[cr]; k < off[cr + 1]; ++k) {
        size_t row = (size_t)p * R + idx[k];
        float g = gy[row * C + c];
        sa += (double)g * xhat[row * C + c];
        sb += (double)g;
      }
    } else {
      size_t row = (size_t)p * R + cr;
      float g = gy[row * C + c];
      sa = (double)g * xhat[row * C + c];
      sb = (double)g;
    }
    size_t base = ((size_t)p * condR + cr) * ldc;
    gc[base + oa + c] += (float)sa;
    gc[base + ob + c] += (float)sb;
  }
}
#else
;
#endif

__global__ void vjpGatedAddFwdF4K(const float* __restrict__ x, const float* __restrict__ h,
                                  const float* __restrict__ cond, int condR, int ldc, int og,
                                  const int* __restrict__ rowMap, bool jvpShared,
                                  float* __restrict__ y, int M, int R, int C)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t total4 = (size_t)M * R * c4;
  if (row >= total4) return;
  int col4 = (int)(row % c4);
  size_t rIdx = row / c4;
  int p = (int)(rIdx / R), r = (int)(rIdx - (size_t)p * R);
  int cr = rowMap ? rowMap[r] : r;
  size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * condR + cr);
  float4 xv = reinterpret_cast<const float4*>(x)[row];
  float4 hv = reinterpret_cast<const float4*>(h)[row];
  float4 gv = __ldg(reinterpret_cast<const float4*>(cond + cRow * ldc + og) + col4);
  reinterpret_cast<float4*>(y)[row] = make_float4(xv.x + gv.x * hv.x, xv.y + gv.y * hv.y,
                                                  xv.z + gv.z * hv.z, xv.w + gv.w * hv.w);
}
#else
;
#endif

__global__ void vjpGatedAddBwdF4K(const float* __restrict__ gy, const float* __restrict__ h,
                                  const float* __restrict__ cond, int condR, int ldc, int og,
                                  const int* __restrict__ rowMap, bool jvpShared,
                                  float* __restrict__ gx, float* __restrict__ gh,
                                  double* __restrict__ ttAcc, int M, int R, int C, bool accGx)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  int c4 = C >> 2;
  size_t n4 = (size_t)R * c4;
  size_t pBase4 = (size_t)p * n4;
  float tsumF = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    int r = (int)(i / c4), col4 = (int)(i - (size_t)r * c4);
    int cr = rowMap ? rowMap[r] : r;
    size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * condR + cr);
    float4 gyv = reinterpret_cast<const float4*>(gy)[pBase4 + i];
    float4 gv = __ldg(reinterpret_cast<const float4*>(cond + cRow * ldc + og) + col4);
    if (gx) {
      float4 out = gyv;
      if (accGx) {
        float4 prev = reinterpret_cast<const float4*>(gx)[pBase4 + i];
        out.x += prev.x; out.y += prev.y; out.z += prev.z; out.w += prev.w;
      }
      reinterpret_cast<float4*>(gx)[pBase4 + i] = out;
    }
    if (gh) {
      reinterpret_cast<float4*>(gh)[pBase4 + i] = make_float4(gyv.x * gv.x, gyv.y * gv.y, gyv.z * gv.z, gyv.w * gv.w);
    }
    if (ttAcc) {
      float4 hv = reinterpret_cast<const float4*>(h)[pBase4 + i];
      float4 gd = __ldg(reinterpret_cast<const float4*>(cond + ((size_t)condR + cRow) * ldc + og) + col4);
      tsumF += (gyv.x * hv.x * gd.x + gyv.y * hv.y * gd.y)
             + (gyv.z * hv.z * gd.z + gyv.w * hv.w * gd.w);
    }
  }
  if (ttAcc) blockAddTT<256>(ttAcc, p, (double)tsumF);
}
#else
;
#endif

__global__ void vjpGateCondBwdCsrK(float* __restrict__ gc, const float* __restrict__ gy,
                                   const float* __restrict__ h, const int* __restrict__ off,
                                   const int* __restrict__ idx, int condR, int ldc, int og,
                                   int R, int C)
#if LF_OWN(0)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int p = (int)blockIdx.z;
  if (c >= C) return;
  for (int cr = (int)blockIdx.y; cr < condR; cr += (int)gridDim.y) {
    double s = 0.0;
    if (off && idx) {
      for (int k = off[cr]; k < off[cr + 1]; ++k) {
        size_t row = (size_t)p * R + idx[k];
        s += (double)gy[row * C + c] * h[row * C + c];
      }
    } else {
      size_t row = (size_t)p * R + cr;
      s = (double)gy[row * C + c] * h[row * C + c];
    }
    gc[((size_t)p * condR + cr) * ldc + og + c] += (float)s;
  }
}
#else
;
#endif

__global__ void vjpSwigluFwdF4K(const float* __restrict__ u, const float* __restrict__ v,
                                float* __restrict__ m, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (n >> 2)) return;
  float4 uv = reinterpret_cast<const float4*>(u)[t];
  float4 vv = reinterpret_cast<const float4*>(v)[t];
  reinterpret_cast<float4*>(m)[t] = make_float4(siluVal(uv.x) * vv.x, siluVal(uv.y) * vv.y,
                                                siluVal(uv.z) * vv.z, siluVal(uv.w) * vv.w);
}
#else
;
#endif

__global__ void vjpSwigluBwdF4K(const float* __restrict__ gm, const float* __restrict__ u,
                                const float* __restrict__ v, float* __restrict__ gu,
                                float* __restrict__ gv, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (n >> 2)) return;
  float4 mv = reinterpret_cast<const float4*>(gm)[t];
  float4 uv = reinterpret_cast<const float4*>(u)[t];
  float4 vv = reinterpret_cast<const float4*>(v)[t];
  float s0 = 1.f / (1.f + expf(-uv.x)), s1 = 1.f / (1.f + expf(-uv.y));
  float s2 = 1.f / (1.f + expf(-uv.z)), s3 = 1.f / (1.f + expf(-uv.w));
  reinterpret_cast<float4*>(gu)[t] = make_float4(
    mv.x * vv.x * s0 * (1.f + uv.x * (1.f - s0)),
    mv.y * vv.y * s1 * (1.f + uv.y * (1.f - s1)),
    mv.z * vv.z * s2 * (1.f + uv.z * (1.f - s2)),
    mv.w * vv.w * s3 * (1.f + uv.w * (1.f - s3)));
  reinterpret_cast<float4*>(gv)[t] = make_float4(
    mv.x * uv.x * s0, mv.y * uv.y * s1, mv.z * uv.z * s2, mv.w * uv.w * s3);
}
#else
;
#endif

__global__ void vjpSigMulFwdF4K(const float* __restrict__ gpre, const float* __restrict__ o,
                                float* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (n >> 2)) return;
  float4 g = reinterpret_cast<const float4*>(gpre)[t];
  float4 ov = reinterpret_cast<const float4*>(o)[t];
  reinterpret_cast<float4*>(y)[t] = make_float4(
    ov.x / (1.f + expf(-g.x)), ov.y / (1.f + expf(-g.y)),
    ov.z / (1.f + expf(-g.z)), ov.w / (1.f + expf(-g.w)));
}
#else
;
#endif

__global__ void vjpSigMulBwdF4K(const float* __restrict__ gy, const float* __restrict__ gpre,
                                const float* __restrict__ o, float* __restrict__ ggpre,
                                float* __restrict__ go, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (n >> 2)) return;
  float4 yv = reinterpret_cast<const float4*>(gy)[t];
  float4 g = reinterpret_cast<const float4*>(gpre)[t];
  float4 ov = reinterpret_cast<const float4*>(o)[t];
  float s0 = 1.f / (1.f + expf(-g.x)), s1 = 1.f / (1.f + expf(-g.y));
  float s2 = 1.f / (1.f + expf(-g.z)), s3 = 1.f / (1.f + expf(-g.w));
  reinterpret_cast<float4*>(go)[t] = make_float4(yv.x * s0, yv.y * s1, yv.z * s2, yv.w * s3);
  reinterpret_cast<float4*>(ggpre)[t] = make_float4(
    yv.x * ov.x * s0 * (1.f - s0), yv.y * ov.y * s1 * (1.f - s1),
    yv.z * ov.z * s2 * (1.f - s2), yv.w * ov.w * s3 * (1.f - s3));
}
#else
;
#endif

// Deterministic gather forward/backward (arbitrary index, -1 -> zero row)
__global__ void vjpGatherFwdK(const float* __restrict__ x, float* __restrict__ y,
                              const int* __restrict__ idx, int M, int srcR, int dstR, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)M * dstR * C;
  if (t >= total) return;
  int c = (int)(t % C);
  size_t row = t / C;
  int d = (int)(row % dstR), p = (int)(row / dstR);
  int s = idx[d];
  y[t] = (s >= 0) ? x[((size_t)p * srcR + s) * C + c] : 0.f;
}
#else
;
#endif

__global__ void vjpGatherCsrBwdK(float* __restrict__ gx, const float* __restrict__ gy,
                                 const int* __restrict__ off, const int* __restrict__ idx,
                                 int srcR, int dstR, int C, bool acc)
#if LF_OWN(0)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int p = (int)blockIdx.z;
  if (c >= C) return;
  for (int s = (int)blockIdx.y; s < srcR; s += (int)gridDim.y) {
    double sum = 0.0;
    for (int k = off[s]; k < off[s + 1]; ++k) {
      sum += (double)gy[((size_t)p * dstR + idx[k]) * C + c];
    }
    size_t o = ((size_t)p * srcR + s) * C + c;
    gx[o] = acc ? (gx[o] + (float)sum) : (float)sum;
  }
}
#else
;
#endif

// Concat [M, R, ca] + [M, R, cb] -> [M, R, ca+cb] and split backward
__global__ void vjpConcatGatherFwdK(const float* __restrict__ a, const int* __restrict__ aIdx, int aR,
                                    const float* __restrict__ b, float* __restrict__ y,
                                    int M, int R, int ca, int cb)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c = ca + cb;
  size_t total = (size_t)M * R * c;
  if (t >= total) return;
  int col = (int)(t % c);
  size_t row = t / c;
  int r = (int)(row % R), p = (int)(row / R);
  if (col < ca) {
    int s = aIdx[r];
    y[t] = (s >= 0) ? a[((size_t)p * aR + s) * ca + col] : 0.f;
  } else {
    y[t] = b[((size_t)p * R + r) * cb + (col - ca)];
  }
}
#else
;
#endif

__global__ void vjpSliceAccK(float* __restrict__ dst, const float* __restrict__ src,
                             int srcOff, int srcLd, int dstLd, int M, int R, int W, bool acc)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)M * R * W;
  if (t >= total) return;
  int c = (int)(t % W);
  size_t row = t / W;
  float v = src[row * srcLd + srcOff + c];
  size_t di = row * dstLd + c;
  dst[di] = acc ? (dst[di] + v) : v;
}
#else
;
#endif

__global__ void vjpGatherAddFwdF4K(const float* __restrict__ a, const float* __restrict__ b,
                                   const int* __restrict__ bIdx, float* __restrict__ y,
                                   int M, int R, int bR, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t total4 = (size_t)M * R * c4;
  if (t >= total4) return;
  int col4 = (int)(t % c4);
  size_t row = t / c4;
  int r = (int)(row % R), p = (int)(row / R);
  int s = bIdx[r];
  float4 av = reinterpret_cast<const float4*>(a)[t];
  if (s >= 0) {
    float4 bv = reinterpret_cast<const float4*>(b)[((size_t)p * bR + s) * c4 + col4];
    av.x += bv.x; av.y += bv.y; av.z += bv.z; av.w += bv.w;
  }
  reinterpret_cast<float4*>(y)[t] = av;
}
#else
;
#endif

__global__ void vjpTokenBiasTposeK(const float* __restrict__ proj, float* __restrict__ out,
                                   size_t P2, int H, size_t r0, size_t r)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= r * H) return;
  int h = (int)(t % H);
  size_t ij = r0 + t / H;
  out[(size_t)h * P2 + ij] = proj[t];
}
#else
;
#endif

// -------------------- 3. Exact Factored s_to_q_mixer Kernels (Pure FP32) --------------------
// Precompute mu_a, V_a per (p, t) for a[M, T, 768]
__global__ void vjpS2QTokStatsK(const float* __restrict__ a, float2* __restrict__ tokStats,
                                int M, int T)
#if LF_OWN(0)
{
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= M * T) return;
  const float4* ar = reinterpret_cast<const float4*>(a) + (size_t)row * 192;
  float s = 0.f;
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    float4 v = ar[i * 32 + lane];
    s += (v.x + v.y) + (v.z + v.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  float mu = s * (1.f / 768.f);
  float vv = 0.f;
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    float4 v = ar[i * 32 + lane];
    float dx = v.x - mu, dy = v.y - mu, dz = v.z - mu, dw = v.w - mu;
    vv += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) vv += __shfl_xor_sync(0xffffffffu, vv, o);
  if (lane == 0) tokStats[row] = make_float2(mu, vv);
}
#else
;
#endif

// Build aMod[p, t, e] = (1 + alpha[t, e]) * (a[p, t, e] - mu_a) for U = W_a * aMod
__global__ void vjpS2QPrepAModK(const float* __restrict__ a, const float2* __restrict__ tokStats,
                                const float* __restrict__ qc, int condR, int ldc, bool jvpShared,
                                float* __restrict__ aMod, int M, int T)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total4 = (size_t)M * T * 192;
  if (t >= total4) return;
  int col4 = (int)(t % 192);
  size_t row = t / 192;
  int p = (int)(row / T), tok = (int)(row - (size_t)p * T);
  size_t cRow = jvpShared ? (size_t)tok : ((size_t)p * condR + tok);
  float mu = tokStats[row].x;
  float4 av = reinterpret_cast<const float4*>(a)[t];
  float4 al = __ldg(reinterpret_cast<const float4*>(qc + cRow * ldc) + col4);
  reinterpret_cast<float4*>(aMod)[t] = make_float4(
    (1.f + al.x) * (av.x - mu), (1.f + al.y) * (av.y - mu),
    (1.f + al.z) * (av.z - mu), (1.f + al.w) * (av.w - mu));
}
#else
;
#endif

// Build qMod[p, i, 128] = (1 + alpha_q) * xhat_q + beta_q, plus save (inv_i, zeta_i) and xhat_q
__global__ void vjpS2QPrepQModK(const float* __restrict__ q, const float2* __restrict__ tokStats,
                                const int* __restrict__ atomTok, const int* __restrict__ atomPad,
                                const float* __restrict__ qc, int condR, int ldc, bool jvpShared,
                                float* __restrict__ qMod, float* __restrict__ xhatQ,
                                float2* __restrict__ atomIZ, int M, int N, int T)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)M * N) return;
  int p = (int)(row / N), i = (int)(row - (size_t)p * N);
  int pad = atomPad[i];
  int tok = pad ? atomTok[i] : 0;
  int cr = pad ? tok : T;
  size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * condR + cr);
  float4 qv = reinterpret_cast<const float4*>(q)[row * 32 + lane];
  float sq = (qv.x + qv.y) + (qv.z + qv.w);
  #pragma unroll
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  float2 st = pad ? tokStats[(size_t)p * T + tok] : make_float2(0.f, 0.f);
  float mu_a = st.x, V_a = st.y;
  float mean = (sq + (pad ? 768.f * mu_a : 0.f)) * (1.f / 896.f);
  float dx = qv.x - mean, dy = qv.y - mean, dz = qv.z - mean, dw = qv.w - mean;
  float vq = (dx * dx + dy * dy) + (dz * dz + dw * dw);
  #pragma unroll
  for (int o = 16; o; o >>= 1) vq += __shfl_xor_sync(0xffffffffu, vq, o);
  float dmu = pad ? (mu_a - mean) : (-mean);
  float var = vq + (pad ? (V_a + 768.f * dmu * dmu) : (768.f * mean * mean));
  float inv = rsqrtf(var * (1.f / 896.f) + 1e-5f);
  if (lane == 0) atomIZ[row] = make_float2(inv, inv * dmu);
  float4 xh = make_float4(dx * inv, dy * inv, dz * inv, dw * inv);
  reinterpret_cast<float4*>(xhatQ)[row * 32 + lane] = xh;
  float4 al = __ldg(reinterpret_cast<const float4*>(qc + cRow * ldc + 768) + lane);
  float4 be = __ldg(reinterpret_cast<const float4*>(qc + cRow * ldc + 896 + 768) + lane);
  reinterpret_cast<float4*>(qMod)[row * 32 + lane] = make_float4(
    (1.f + al.x) * xh.x + be.x, (1.f + al.y) * xh.y + be.y,
    (1.f + al.z) * xh.z + be.z, (1.f + al.w) * xh.w + be.w);
}
#else
;
#endif

// Build [1+alpha_a ; beta_a] (and their tangents when jvpShared==true) for V, B projections
__global__ void vjpS2QPrepVBInK(const float* __restrict__ qc, int condR, int ldc, int rows,
                                bool jvpShared, float* __restrict__ vbIn)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total4 = (size_t)rows * 192;
  if (t >= total4) return;
  int r = (int)(t / 192), col4 = (int)(t - (size_t)r * 192);
  const float4* qc4 = reinterpret_cast<const float4*>(qc + (size_t)r * ldc);
  float4 al = qc4[col4];
  float4 be = reinterpret_cast<const float4*>(qc + (size_t)r * ldc + 896)[col4];
  reinterpret_cast<float4*>(vbIn)[t] = make_float4(1.f + al.x, 1.f + al.y, 1.f + al.z, 1.f + al.w);
  reinterpret_cast<float4*>(vbIn)[total4 + t] = be;
  if (jvpShared) {
    float4 ald = reinterpret_cast<const float4*>(qc + ((size_t)condR + r) * ldc)[col4];
    float4 bed = reinterpret_cast<const float4*>(qc + ((size_t)condR + r) * ldc + 896)[col4];
    reinterpret_cast<float4*>(vbIn)[2 * total4 + t] = ald;
    reinterpret_cast<float4*>(vbIn)[3 * total4 + t] = bed;
  }
}
#else
;
#endif

// Combine Q1,U1,V1,B1 and Q2,U2,V2,B2 into h1, h2 (in-place over Q1, Q2!) and mid = silu(h1)*h2
__global__ void vjpS2QCombineSwigluFwdK(float* __restrict__ q1h1, float* __restrict__ q2h2,
                                        const float* __restrict__ u1, const float* __restrict__ u2,
                                        const float* __restrict__ vb1, const float* __restrict__ vb2,
                                        const float2* __restrict__ atomIZ,
                                        const int* __restrict__ atomTok, const int* __restrict__ atomPad,
                                        float* __restrict__ mid, int M, int N, int T, int I, bool jvpShared)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int i4 = I >> 2;
  size_t total4 = (size_t)M * N * i4;
  if (t >= total4) return;
  int col4 = (int)(t % i4);
  size_t row = t / i4;
  int p = (int)(row / N), i = (int)(row - (size_t)p * N);
  int pad = atomPad[i];
  int tok = pad ? atomTok[i] : 0;
  int cr = pad ? tok : T;
  int cR = T + 1;
  size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * cR + cr);
  size_t vbRows = jvpShared ? (size_t)cR : (size_t)M * cR;
  float2 iz = atomIZ[row];
  float inv = iz.x, zeta = iz.y;

  float4 v1 = __ldg(reinterpret_cast<const float4*>(vb1) + cRow * i4 + col4);
  float4 b1 = __ldg(reinterpret_cast<const float4*>(vb1) + (vbRows + cRow) * i4 + col4);
  float4 v2 = __ldg(reinterpret_cast<const float4*>(vb2) + cRow * i4 + col4);
  float4 b2 = __ldg(reinterpret_cast<const float4*>(vb2) + (vbRows + cRow) * i4 + col4);
  float4 h1 = reinterpret_cast<const float4*>(q1h1)[t];
  float4 h2 = reinterpret_cast<const float4*>(q2h2)[t];
  h1.x += zeta * v1.x + b1.x; h1.y += zeta * v1.y + b1.y; h1.z += zeta * v1.z + b1.z; h1.w += zeta * v1.w + b1.w;
  h2.x += zeta * v2.x + b2.x; h2.y += zeta * v2.y + b2.y; h2.z += zeta * v2.z + b2.z; h2.w += zeta * v2.w + b2.w;
  if (pad) {
    size_t uOff = ((size_t)p * T + tok) * i4 + col4;
    float4 uv1 = __ldg(reinterpret_cast<const float4*>(u1) + uOff);
    float4 uv2 = __ldg(reinterpret_cast<const float4*>(u2) + uOff);
    h1.x += inv * uv1.x; h1.y += inv * uv1.y; h1.z += inv * uv1.z; h1.w += inv * uv1.w;
    h2.x += inv * uv2.x; h2.y += inv * uv2.y; h2.z += inv * uv2.z; h2.w += inv * uv2.w;
  }
  reinterpret_cast<float4*>(q1h1)[t] = h1;
  reinterpret_cast<float4*>(q2h2)[t] = h2;
  reinterpret_cast<float4*>(mid)[t] = make_float4(siluVal(h1.x) * h2.x, siluVal(h1.y) * h2.y,
                                                  siluVal(h1.z) * h2.z, siluVal(h1.w) * h2.w);
}
#else
;
#endif

// Fused SwiGLU backward + factored LN dot scalars + JVP Vdot/Bdot (float inner dots, zero gh1/gh2 reread!)
__global__ void vjpS2QSwigluBwdDotsK(const float* __restrict__ gm, const float* __restrict__ h1,
                                      const float* __restrict__ h2, float* __restrict__ gh1,
                                      float* __restrict__ gh2, const float* __restrict__ u1,
                                      const float* __restrict__ u2, const float* __restrict__ vb1,
                                      const float* __restrict__ vb2, const float2* __restrict__ atomIZ,
                                      const int* __restrict__ atomTok, const int* __restrict__ atomPad,
                                      float2* __restrict__ atomDots, double* __restrict__ ttAcc,
                                      int M, int N, int T, int I, bool jvpShared)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  int warpInBlk = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int warpsPerBlk = blockDim.x >> 5;
  int i4 = I >> 2;
  int cR = T + 1;
  size_t vbRows = jvpShared ? (size_t)cR : (size_t)M * cR;
  double tsum = 0.0;
  for (int i = (int)blockIdx.x * warpsPerBlk + warpInBlk; i < N; i += (int)gridDim.x * warpsPerBlk) {
    size_t row = (size_t)p * N + i;
    int pad = atomPad[i];
    int tok = pad ? atomTok[i] : 0;
    int cr = pad ? tok : T;
    size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * cR + cr);
    float zeta = atomIZ[row].y;
    const float4* gmr = reinterpret_cast<const float4*>(gm) + row * i4;
    const float4* h1r = reinterpret_cast<const float4*>(h1) + row * i4;
    const float4* h2r = reinterpret_cast<const float4*>(h2) + row * i4;
    float4* g1r = reinterpret_cast<float4*>(gh1) + row * i4;
    float4* g2r = reinterpret_cast<float4*>(gh2) + row * i4;
    const float4* u1r = pad ? (reinterpret_cast<const float4*>(u1) + ((size_t)p * T + tok) * i4) : nullptr;
    const float4* u2r = pad ? (reinterpret_cast<const float4*>(u2) + ((size_t)p * T + tok) * i4) : nullptr;
    const float4* v1r = reinterpret_cast<const float4*>(vb1) + cRow * i4;
    const float4* v2r = reinterpret_cast<const float4*>(vb2) + cRow * i4;
    const float4* vd1r = jvpShared ? (v1r + 2 * vbRows * i4) : nullptr;
    const float4* bd1r = jvpShared ? (v1r + 3 * vbRows * i4) : nullptr;
    const float4* vd2r = jvpShared ? (v2r + 2 * vbRows * i4) : nullptr;
    const float4* bd2r = jvpShared ? (v2r + 3 * vbRows * i4) : nullptr;
    float dv = 0.f, du = 0.f, rtt = 0.f;
    for (int k = lane; k < i4; k += 32) {
      float4 mv = gmr[k], xv = h1r[k], yv = h2r[k];
      float s0 = 1.f / (1.f + expf(-xv.x)), s1 = 1.f / (1.f + expf(-xv.y));
      float s2 = 1.f / (1.f + expf(-xv.z)), s3 = 1.f / (1.f + expf(-xv.w));
      float4 g1 = make_float4(
        mv.x * yv.x * s0 * (1.f + xv.x * (1.f - s0)),
        mv.y * yv.y * s1 * (1.f + xv.y * (1.f - s1)),
        mv.z * yv.z * s2 * (1.f + xv.z * (1.f - s2)),
        mv.w * yv.w * s3 * (1.f + xv.w * (1.f - s3)));
      float4 g2 = make_float4(mv.x * xv.x * s0, mv.y * xv.y * s1, mv.z * xv.z * s2, mv.w * xv.w * s3);
      g1r[k] = g1;
      g2r[k] = g2;
      float4 v1 = __ldg(v1r + k), v2 = __ldg(v2r + k);
      dv += (g1.x * v1.x + g1.y * v1.y + g1.z * v1.z + g1.w * v1.w)
          + (g2.x * v2.x + g2.y * v2.y + g2.z * v2.z + g2.w * v2.w);
      if (pad) {
        float4 uu1 = __ldg(u1r + k), uu2 = __ldg(u2r + k);
        du += (g1.x * uu1.x + g1.y * uu1.y + g1.z * uu1.z + g1.w * uu1.w)
            + (g2.x * uu2.x + g2.y * uu2.y + g2.z * uu2.z + g2.w * uu2.w);
      }
      if (ttAcc) {
        float4 vd1 = __ldg(vd1r + k), bd1 = __ldg(bd1r + k);
        float4 vd2 = __ldg(vd2r + k), bd2 = __ldg(bd2r + k);
        rtt += g1.x * fmaf(zeta, vd1.x, bd1.x) + g1.y * fmaf(zeta, vd1.y, bd1.y)
             + g1.z * fmaf(zeta, vd1.z, bd1.z) + g1.w * fmaf(zeta, vd1.w, bd1.w)
             + g2.x * fmaf(zeta, vd2.x, bd2.x) + g2.y * fmaf(zeta, vd2.y, bd2.y)
             + g2.z * fmaf(zeta, vd2.z, bd2.z) + g2.w * fmaf(zeta, vd2.w, bd2.w);
      }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
      dv += __shfl_xor_sync(0xffffffffu, dv, o);
      du += __shfl_xor_sync(0xffffffffu, du, o);
    }
    if (lane == 0) atomDots[row] = make_float2(dv, du);
    tsum += (double)rtt;
  }
  if (ttAcc) blockAddTT<256>(ttAcc, p, tsum);
}
#else
;
#endif

// gU[p, t, c] = sum_{i in tokAtom[t]} inv_i * g[p, i, c] (deterministic ascending CSR)
__global__ void vjpS2QReduceGUK(const float* __restrict__ gh, const float2* __restrict__ atomIZ,
                                const int* __restrict__ off, const int* __restrict__ idx,
                                float* __restrict__ gU, int M, int N, int T, int I)
#if LF_OWN(0)
{
  int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  int p = (int)blockIdx.z;
  int i4 = I >> 2;
  if (c4 >= i4) return;
  for (int t = (int)blockIdx.y; t < T; t += (int)gridDim.y) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int k = off[t]; k < off[t + 1]; ++k) {
      int i = idx[k];
      size_t row = (size_t)p * N + i;
      float inv = atomIZ[row].x;
      float4 g = reinterpret_cast<const float4*>(gh)[row * i4 + c4];
      s0 = fmaf(inv, g.x, s0); s1 = fmaf(inv, g.y, s1);
      s2 = fmaf(inv, g.z, s2); s3 = fmaf(inv, g.w, s3);
    }
    reinterpret_cast<float4*>(gU)[((size_t)p * T + t) * i4 + c4] = make_float4(s0, s1, s2, s3);
  }
}
#else
;
#endif

// Exact factored LN backward for q + compute atom m1, m2 (+ q-side JVP ttAcc)
__global__ void vjpS2QAtomLnBwdK(float* __restrict__ gq, const float* __restrict__ gQ,
                                 const float* __restrict__ xhatQ, const float2* __restrict__ atomIZ,
                                 const float2* __restrict__ atomDots, float2* __restrict__ atomM12,
                                 const int* __restrict__ atomTok, const int* __restrict__ atomPad,
                                 const float* __restrict__ qc, int condR, int ldc, bool jvpShared,
                                 double* __restrict__ ttAcc, int M, int N, int T)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  int warpInBlk = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int warpsPerBlk = blockDim.x >> 5;
  double tsum = 0.0;
  for (int i = (int)blockIdx.x * warpsPerBlk + warpInBlk; i < N; i += (int)gridDim.x * warpsPerBlk) {
    size_t row = (size_t)p * N + i;
    int pad = atomPad[i];
    int cr = pad ? atomTok[i] : T;
    size_t cRow = jvpShared ? (size_t)cr : ((size_t)p * condR + cr);
    float2 iz = atomIZ[row];
    float inv = iz.x, zeta = iz.y;
    float2 dots = atomDots[row];
    float4 gqv = reinterpret_cast<const float4*>(gQ)[row * 32 + lane];
    float4 xhq = reinterpret_cast<const float4*>(xhatQ)[row * 32 + lane];
    float4 al = __ldg(reinterpret_cast<const float4*>(qc + cRow * ldc + 768) + lane);
    float4 gxh = make_float4(gqv.x * (1.f + al.x), gqv.y * (1.f + al.y), gqv.z * (1.f + al.z), gqv.w * (1.f + al.w));
    float sq1 = (gxh.x + gxh.y) + (gxh.z + gxh.w);
    float sq2 = (gxh.x * xhq.x + gxh.y * xhq.y) + (gxh.z * xhq.z + gxh.w * xhq.w);
    if (ttAcc) {
      float4 ad = __ldg(reinterpret_cast<const float4*>(qc + ((size_t)condR + cRow) * ldc + 768) + lane);
      float4 bd = __ldg(reinterpret_cast<const float4*>(qc + ((size_t)condR + cRow) * ldc + 896 + 768) + lane);
      float rtt = gqv.x * fmaf(ad.x, xhq.x, bd.x) + gqv.y * fmaf(ad.y, xhq.y, bd.y)
                + gqv.z * fmaf(ad.z, xhq.z, bd.z) + gqv.w * fmaf(ad.w, xhq.w, bd.w);
      tsum += (double)rtt;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
      sq1 += __shfl_xor_sync(0xffffffffu, sq1, o);
      sq2 += __shfl_xor_sync(0xffffffffu, sq2, o);
    }
    float m1 = (dots.x + sq1) * (1.f / 896.f);
    float m2 = ((pad ? inv * dots.y : 0.f) + zeta * dots.x + sq2) * (1.f / 896.f);
    if (lane == 0) atomM12[row] = make_float2(m1, m2);
    float4 prev = reinterpret_cast<const float4*>(gq)[row * 32 + lane];
    reinterpret_cast<float4*>(gq)[row * 32 + lane] = make_float4(
      prev.x + inv * (gxh.x - m1 - xhq.x * m2),
      prev.y + inv * (gxh.y - m1 - xhq.y * m2),
      prev.z + inv * (gxh.z - m1 - xhq.z * m2),
      prev.w + inv * (gxh.w - m1 - xhq.w * m2));
  }
  if (ttAcc) blockAddTT<256>(ttAcc, p, tsum);
}
#else
;
#endif

// Accumulate ga[p, t, e] += (1+alpha_t) * Y1[p,t,e] - C1[p,t] - C2[p,t]*(a - mu_a)
// and JVP ttAcc += <Y1[p,t], adot_t * (a - mu_a)>
__global__ void vjpS2QTokGaBwdK(float* __restrict__ ga, const float* __restrict__ a,
                                const float* __restrict__ Y1, const float2* __restrict__ tokStats,
                                const float2* __restrict__ atomIZ, const float2* __restrict__ atomM12,
                                const int* __restrict__ off, const int* __restrict__ idx,
                                const float* __restrict__ qc, int condR, int ldc, bool jvpShared,
                                double* __restrict__ ttAcc, int M, int N, int T)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  int warpInBlk = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int warpsPerBlk = blockDim.x >> 5;
  double tsum = 0.0;
  for (int t = (int)blockIdx.x * warpsPerBlk + warpInBlk; t < T; t += (int)gridDim.x * warpsPerBlk) {
    double c1 = 0.0, c2 = 0.0;
    if (lane == 0) {
      for (int k = off[t]; k < off[t + 1]; ++k) {
        size_t arow = (size_t)p * N + idx[k];
        float2 iz = atomIZ[arow], m12 = atomM12[arow];
        c1 += (double)iz.x * ((double)m12.x + (double)iz.y * m12.y);
        c2 += (double)iz.x * (double)iz.x * (double)m12.y;
      }
    }
    float fc1 = __shfl_sync(0xffffffffu, (float)c1, 0);
    float fc2 = __shfl_sync(0xffffffffu, (float)c2, 0);
    size_t trow = (size_t)p * T + t;
    float mu = tokStats[trow].x;
    size_t cRow = jvpShared ? (size_t)t : ((size_t)p * condR + t);
    const float4* a4 = reinterpret_cast<const float4*>(a) + trow * 192;
    const float4* y4 = reinterpret_cast<const float4*>(Y1) + trow * 192;
    float4* ga4 = reinterpret_cast<float4*>(ga) + trow * 192;
    const float4* al4 = reinterpret_cast<const float4*>(qc + cRow * ldc);
    const float4* ad4 = jvpShared ? reinterpret_cast<const float4*>(qc + ((size_t)condR + cRow) * ldc) : nullptr;
    for (int i = lane; i < 192; i += 32) {
      float4 av = a4[i], yv = y4[i], al = __ldg(al4 + i), prev = ga4[i];
      float dx = av.x - mu, dy = av.y - mu, dz = av.z - mu, dw = av.w - mu;
      ga4[i] = make_float4(
        prev.x + (1.f + al.x) * yv.x - fc1 - fc2 * dx,
        prev.y + (1.f + al.y) * yv.y - fc1 - fc2 * dy,
        prev.z + (1.f + al.z) * yv.z - fc1 - fc2 * dz,
        prev.w + (1.f + al.w) * yv.w - fc1 - fc2 * dw);
      if (ttAcc) {
        float4 ad = __ldg(ad4 + i);
        float rtt = (yv.x * ad.x * dx + yv.y * ad.y * dy) + (yv.z * ad.z * dz + yv.w * ad.w * dw);
        tsum += (double)rtt;
      }
    }
  }
  if (ttAcc) blockAddTT<256>(ttAcc, p, tsum);
}
#else
;
#endif

// Reconstruct LN output xh*w+b in registers to backprop through silu without saving cn
__global__ void vjpSiluFromLnBwdF4K(const float* __restrict__ gSil, const float* __restrict__ xh,
                                    const float* __restrict__ w, const float* __restrict__ b,
                                    float* __restrict__ gLn, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int c4 = C >> 2;
  size_t n4 = rows * c4;
  if (t >= n4) return;
  int col4 = (int)(t % c4);
  float4 g = reinterpret_cast<const float4*>(gSil)[t];
  float4 h = reinterpret_cast<const float4*>(xh)[t];
  float4 wv = w ? __ldg(reinterpret_cast<const float4*>(w) + col4) : make_float4(1.f, 1.f, 1.f, 1.f);
  float4 bv = b ? __ldg(reinterpret_cast<const float4*>(b) + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
  float x0 = h.x * wv.x + bv.x, x1 = h.y * wv.y + bv.y, x2 = h.z * wv.z + bv.z, x3 = h.w * wv.w + bv.w;
  reinterpret_cast<float4*>(gLn)[t] = make_float4(
    g.x * siluGrad(x0), g.y * siluGrad(x1), g.z * siluGrad(x2), g.w * siluGrad(x3));
}
#else
;
#endif
__global__ void vjpFourierDotK(const float* __restrict__ gFour, const float* __restrict__ dhy,
                               int F, double* __restrict__ ttDot)
#if LF_OWN(0)
{
  int p = (int)blockIdx.y;
  double acc = 0.0;
  for (int k = threadIdx.x; k < F; k += blockDim.x)
    acc += (double)gFour[(size_t)p * F + k] * (double)dhy[k];
  blockAddTT<256>(ttDot, p, acc);
}
#else
;
#endif
__global__ void vjpCopyTokToCondBwdK(float* __restrict__ gCond, const float* __restrict__ gCondTok,
                                     int M, int T, int Dt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int d4 = Dt >> 2;
  size_t tc4 = (size_t)T * d4;
  size_t n4 = (size_t)M * tc4;
  if (t >= n4) return;
  int p = (int)(t / tc4);
  size_t rem = t - (size_t)p * tc4;
  size_t dstIdx = (size_t)p * (T + 1) * d4 + rem;
  float4 a = reinterpret_cast<const float4*>(gCond)[dstIdx];
  float4 b = reinterpret_cast<const float4*>(gCondTok)[t];
  reinterpret_cast<float4*>(gCond)[dstIdx] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
#else
;
#endif

// Helper for batched plain FP32 GEMM (CUBLAS_PEDANTIC_MATH already held by caller)
// Deterministic pure-FP32 (CUBLAS_COMPUTE_32F_PEDANTIC) cublasLt planner:
// passes 32 MiB workspace and restricts reduction to COMPUTE_TYPE | NONE (zero atomic INPLACE races),
// selecting heuristic res[0] deterministically (zero runtime timing probe!).
struct LtFp32Key {
  int opA, opB, m, n, k, lda, ldb, ldc;
  bool operator==(const LtFp32Key& o) const {
    return opA == o.opA && opB == o.opB && m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};
struct LtFp32Hash {
  size_t operator()(const LtFp32Key& x) const {
    uint64_t h = (uint64_t)x.opA * 31u + (uint64_t)x.opB;
    for (int v : {x.m, x.n, x.k, x.lda, x.ldb, x.ldc}) h = (h * 1315423911u) ^ (uint64_t)(unsigned)v;
    return (size_t)h;
  }
};
struct LtFp32Plan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t wsBytes = 0;
  bool valid = false;
  void destroy() {
    if (lC) { (void)cublasLtMatrixLayoutDestroy(lC); lC = nullptr; }
    if (lB) { (void)cublasLtMatrixLayoutDestroy(lB); lB = nullptr; }
    if (lA) { (void)cublasLtMatrixLayoutDestroy(lA); lA = nullptr; }
    if (desc) { (void)cublasLtMatmulDescDestroy(desc); desc = nullptr; }
    valid = false;
  }
};
// Single-thread host contract (matches be2::H and be2vjp::ARENA).
struct LtFp32Cache {
  static constexpr size_t WS_MAX = 32u << 20;
  cublasLtHandle_t lt = nullptr;
  int boundDev = -1;
  uint64_t epoch = 0;
  int wsFailedDev = -1;
  uint64_t wsFailedEpoch = UINT64_MAX;
  void* ws = nullptr;
  std::unordered_map<LtFp32Key, LtFp32Plan, LtFp32Hash> plans;
  static bool capturingNow() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(STREAM, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
  }
  void clearPlans() {
    for (auto& kv : plans) kv.second.destroy();
    plans.clear();
  }
  void clearAll() {
    int prevDev = -1;
    bool switched = false;
    if (boundDev >= 0 && cudaGetDevice(&prevDev) == cudaSuccess && prevDev != boundDev) {
      switched = (cudaSetDevice(boundDev) == cudaSuccess);
    }
    clearPlans();
    if (ws) { (void)cudaFree(ws); ws = nullptr; }
    if (lt) { (void)cublasLtDestroy(lt); lt = nullptr; }
    if (switched && prevDev >= 0) (void)cudaSetDevice(prevDev);
    boundDev = -1;
    epoch = 0;
  }
  bool ready() {
    if (capturingNow()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (boundDev != dev || epoch != VJP_JOB_EPOCH) {
      if (boundDev != dev) clearAll();
      else clearPlans();
      boundDev = dev;
      epoch = VJP_JOB_EPOCH;
    }
    if (wsFailedDev == dev && wsFailedEpoch == VJP_JOB_EPOCH) return false;
    if (!lt) {
      if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { lt = nullptr; return false; }
    }
    if (!ws) {
      if (cudaMalloc(&ws, WS_MAX) != cudaSuccess) {
        (void)cudaGetLastError();
        ws = nullptr;
        wsFailedDev = dev;
        wsFailedEpoch = VJP_JOB_EPOCH;
        return false;
      }
    }
    return true;
  }
  bool run(cublasOperation_t opA, cublasOperation_t opB, int m, int n, int k,
           const float* A, int lda, const float* B, int ldb, float* C, int ldc,
           float alpha, float beta) {
    if (!ready()) return false;
    LtFp32Key key{(int)opA, (int)opB, m, n, k, lda, ldb, ldc};
    auto it = plans.find(key);
    if (it == plans.end()) {
      if (capturingNow()) return false;
      LtFp32Plan pl;
      cublasLtMatmulPreference_t pref = nullptr;
      bool ok = true;
      int ar = (opA == CUBLAS_OP_T) ? k : m, ac = (opA == CUBLAS_OP_T) ? m : k;
      int br = (opB == CUBLAS_OP_T) ? n : k, bc = (opB == CUBLAS_OP_T) ? k : n;
      uint32_t redMask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_NONE;
      size_t wsMax = WS_MAX;
      ok = ok && (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatrixLayoutCreate(&pl.lA, CUDA_R_32F, ar, ac, lda) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatrixLayoutCreate(&pl.lB, CUDA_R_32F, br, bc, ldb) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatrixLayoutCreate(&pl.lC, CUDA_R_32F, m, n, ldc) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsMax, sizeof(wsMax)) == CUBLAS_STATUS_SUCCESS);
      ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &redMask, sizeof(redMask)) == CUBLAS_STATUS_SUCCESS);
      cublasLtMatmulHeuristicResult_t hres[8];
      int got = 0;
      if (ok && cublasLtMatmulAlgoGetHeuristic(lt, pl.desc, pl.lA, pl.lB, pl.lC, pl.lC, pref, 8, hres, &got) == CUBLAS_STATUS_SUCCESS && got > 0) {
        if (hres[0].state == CUBLAS_STATUS_SUCCESS && hres[0].workspaceSize <= WS_MAX) {
          pl.algo = hres[0].algo;
          pl.wsBytes = hres[0].workspaceSize;
          pl.valid = true;
        }
      }
      if (pref) (void)cublasLtMatmulPreferenceDestroy(pref);
      if (!pl.valid) pl.destroy();
      it = plans.emplace(key, pl).first;
    }
    if (!it->second.valid) return false;
    cublasStatus_t st = cublasLtMatmul(lt, it->second.desc, &alpha, A, it->second.lA, B, it->second.lB,
                                       &beta, C, it->second.lC, C, it->second.lC, &it->second.algo,
                                       ws, WS_MAX, STREAM);
    return st == CUBLAS_STATUS_SUCCESS;
  }
};
// Singleton without ~LtFp32Cache() CUDA calls (destroyed explicitly in resetJobPlans while CUDA is live)
inline LtFp32Cache& ltFp32Cache() {
  static LtFp32Cache* c = new LtFp32Cache();
  return *c;
}
struct LtClearReg { LtClearReg() { LT_CLEAR_HOOK = [] { ltFp32Cache().clearAll(); }; } };
inline LtClearReg LT_CLEAR_REG;

inline void sgemmNN(const float* A, int lda, const float* B, int ldb, float* C, int ldc,
                    int m, int n, int k, float alpha = 1.f, float beta = 0.f, bool fast = false) {
  (void)fast;
  if (ltFp32Cache().run(CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, A, lda, B, ldb, C, ldc, alpha, beta)) return;
  CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc));
}
inline void sgemmTN(const float* A, int lda, const float* B, int ldb, float* C, int ldc,
                    int m, int n, int k, float alpha = 1.f, float beta = 0.f, bool fast = false) {
  (void)fast;
  if (ltFp32Cache().run(CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, A, lda, B, ldb, C, ldc, alpha, beta)) return;
  CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc));
}
inline void vjpLinear(const float* x, const float* W, const float* b, float* y, int rows, int in, int out, bool fast = false) {
  sgemmTN(W, in, x, in, y, out, out, rows, in, 1.f, 0.f, fast);
  if (b) addBiasRows(y, b, rows, out);
}
inline void vjpLinearBwd(const float* gy, const float* W, float* gx, int rows, int in, int out, bool acc = true, bool fast = false) {
  sgemmNN(W, in, gy, out, gx, in, in, rows, out, 1.f, acc ? 1.f : 0.f, fast);
}

inline unsigned gridTT(int R, int warpsPerBlk = 8) {
  return (unsigned)std::max(1, std::min(TT_SLOTS, (R + warpsPerBlk - 1) / warpsPerBlk));
}
inline unsigned gridTTF4(size_t n4) {
  return (unsigned)std::max<size_t>(1, std::min<size_t>(TT_SLOTS, (n4 + 255) / 256));
}
inline unsigned gridRowsY(int rows) {
  return (unsigned)std::max(1, std::min(rows, 65535));
}
inline int chooseMicrobatch(int maxMb, size_t freeBytes, size_t totalBytes,
                            size_t arenaHeldBytes, double estArenaPer, double estBatchBufPer = 0.0) {
  maxMb = std::max(1, maxMb);
  if (totalBytes == 0 || freeBytes == 0) return 1;
  const size_t reserveBytes = std::min<size_t>(totalBytes / 10, (size_t)512 << 20);
  const double rawFree = (freeBytes > reserveBytes) ? (double)(freeBytes - reserveBytes) : 0.0;
  const double totalCap = (double)totalBytes * 0.55;
  const double perArena = std::max(estArenaPer, 64e6);
  const double perBuf = std::max(0.0, estBatchBufPer);
  for (int m = maxMb; m >= 2; --m) {
    const double needArena = perArena * (double)m;
    const double needBuf = perBuf * (double)m;
    const double needExtra = std::max(0.0, needArena - (double)arenaHeldBytes) + needBuf;
    if (needArena + needBuf <= totalCap && needExtra <= rawFree) return m;
  }
  return 1;
}

inline void vjpTokenBiasExact(const float* z, const float* normW, const float* projZ, float* out, int T,
                              float* zn, float* proj, size_t chunk) {
  const size_t P2 = (size_t)T * T;
  for (size_t r0 = 0; r0 < P2; r0 += chunk) {
    size_t r = std::min(chunk, P2 - r0);
    vjpLnFwdF4K<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(z + r0 * 256, zn, nullptr, nullptr, r, 256, normW, nullptr);
    vjpLinear(zn, projZ, nullptr, proj, (int)r, 256, 16);
    vjpTokenBiasTposeK<<<blocks(r * 16), 256, 0, STREAM>>>(proj, out, P2, 16, r0, r);
  }
}

// -------------------- 4. Batched VJP Entry Point --------------------
using BatchSeedOf = std::function<void(int p, const float* den, float* gD, double& up)>;

struct BatchVjpResult {
  std::vector<float> den;   // [M * N * 3]
  std::vector<float> gx;    // [M * N * 3]
  std::vector<double> gs;   // [M]
  std::vector<double> u;    // [M]
  size_t bytes = 0;
};

template <bool USE_JVP, bool USE_FACTOR>
inline BatchVjpResult denoiseVjpBatchImpl(const Denoiser& d, const float* xDev, int M, double sigma,
                                          const float* wDev, const float* condDev, const BatchSeedOf& seedOf) {
  static_assert(!USE_FACTOR || USE_JVP, "LF_BE2_VJP_FACTOR requires LF_BE2_VJP_JVP");
  if (M <= 0) return {};
  if (M > 65535) lfFailJob("BioEmu2 VJP: microbatch exceeds CUDA grid limit " + std::to_string(M));
  if (d.layers <= 0 || d.layers > 16) lfFailJob("BioEmu2: invalid denoiser layer count " + std::to_string(d.layers));
  validateJobInputs(d.T, d.N);
  validateS2QMixerWeights(SM + "layers/coupling/s_to_q_mixer/", -1, d.layers - 1);
  ARENA.reset();
  PedanticGuard mathGuard;
  const int T = d.T, N = d.N, Ca = 128, Dt = 768, Dc = Dt + Ca, L = d.layers;
  const size_t N3 = (size_t)N * 3;
  const std::string sc = "single_conditioner/", af = "atom_feature_embedder/", ro = "readout/";
  const std::string Ls = "layers/", ab = "attention/attention_layer/pair_bias_attn/", tb = "attention/pair_bias_attn/";
  const std::string ap = Ls + "atom_block/transformer_layer/", tp = Ls + "token_block/", cp = Ls + "coupling/";
  const int F = dimP(SM + sc + "fourier_embed/proj/bias", 0);
  const int Hd = dimP(SM + ro + "q_to_hidden/weight", 0);
  const int I_sc0 = dimP(SM + sc + "transitions_0/fc1/weight", 0);
  const int I_sc1 = dimP(SM + sc + "transitions_1/fc1/weight", 0);
  const int I_atom = dimP(SM + ap + "transition/fc1/weight", 1);
  const int I_tok = dimP(SM + tp + "transition/fc1/weight", 1);
  const int I_s2q = dimP(SM + cp + "s_to_q_mixer/fc1/weight", 1);
  const int I_q2s = dimP(SM + cp + "q_to_s_mixer/fc1/weight", 1);
  if (((F | Hd | I_sc0 | I_sc1 | I_atom | I_tok | I_s2q | I_q2s) & 3) != 0)
    lfFailJob("BioEmu2 VJP: unaligned channel dimension");

  VJP_MAPS.ensure(T, N, pv(sc + "fourier_embed/proj/weight"), pv(sc + "fourier_embed/proj/bias"), F);
  const VjpMaps& mp = VJP_MAPS;

  const double sd = SIGMA_DATA;
  const double cInV = 1.0 / sqrt(sigma * sigma + sd * sd);
  const double cInD = -sigma / pow(sigma * sigma + sd * sd, 1.5);
  const double ttV = 0.25 * log(sigma / sd);
  const double ttD = 0.25 / sigma;
  const double cSkipV = sd * sd / (sigma * sigma + sd * sd);
  const double cSkipD = -2.0 * sigma * sd * sd / pow(sigma * sigma + sd * sd, 2);
  const double cOutV = sigma * sd / sqrt(sd * sd + sigma * sigma);
  const double cOutD = pow(sd, 3) / pow(sd * sd + sigma * sigma, 1.5);

  // Sync-free exact fourier embed + derivative staged from host-cached weights
  std::vector<float> hFour(2 * F);
  for (int k = 0; k < F; ++k) {
    hFour[k] = cosf(2.f * (float)M_PI * ((float)ttV * mp.fw[k] + mp.fb[k]));
    hFour[F + k] = (float)(-sin(2.0 * M_PI * (ttV * mp.fw[k] + mp.fb[k])) * 2.0 * M_PI * mp.fw[k]);
  }
  float* dFourRaw = ARENA.get(hFour.size());
  CK(cudaMemcpyAsync(dFourRaw, hFour.data(), hFour.size() * 4, cudaMemcpyHostToDevice, STREAM));

  // Per-particle FP64 reduction accumulators (atomic-free, deterministic ascending order)
  double* cInDot = (double*)ARENA.get((size_t)M * TT_SLOTS * 2);
  double* cSkipDot = (double*)ARENA.get((size_t)M * TT_SLOTS * 2);
  double* cOutDot = (double*)ARENA.get((size_t)M * TT_SLOTS * 2);
  double* ttAcc = (double*)ARENA.get((size_t)M * TT_SLOTS * 2);
  CK(cudaMemsetAsync(cInDot, 0, (size_t)M * TT_SLOTS * 8, STREAM));
  CK(cudaMemsetAsync(cSkipDot, 0, (size_t)M * TT_SLOTS * 8, STREAM));
  CK(cudaMemsetAsync(cOutDot, 0, (size_t)M * TT_SLOTS * 8, STREAM));
  if (ttAcc) CK(cudaMemsetAsync(ttAcc, 0, (size_t)M * TT_SLOTS * 8, STREAM));

  // ---------------- Forward: Conditioning ----------------
  float* cond = nullptr;
  float* condTok = nullptr;
  // For JVP=0, save conditioning backward state
  struct ScState { float *xhat[2], *inv[2], *u[2], *v[2], *m[2], *fr; float *fourN, *fourXh, *fourInv; };
  ScState scS{};
  if constexpr (USE_JVP) {
    // [val; tan] once for all M particles!
    float* fourN = ARENA.get((size_t)2 * F);
    vjpLnJvpF4K<<<(unsigned)((1 + 7) / 8), 256, 0, STREAM>>>(dFourRaw, fourN, 1, F,
                                                              pv(sc + "norm_fourier/weight"), pv(sc + "norm_fourier/bias"));
    float* fr = ARENA.get((size_t)2 * Dt);
    vjpLinear(fourN, pv(sc + "fourier_to_single/weight"), nullptr, fr, 2, F, Dt);
    float* s = ARENA.get((size_t)2 * (T + 1) * Dt);
    vjpInitCondJvpK<<<blocks((size_t)(T + 1) * (Dt >> 2)), 256, 0, STREAM>>>(d.sc0, fr, s, T, Dt);
    for (int i = 0; i < 2; ++i) {
      const std::string p = sc + "transitions_" + std::to_string(i) + "/";
      int Ii = (i == 0) ? I_sc0 : I_sc1;
      float* n = ARENA.get((size_t)2 * (T + 1) * Dt);
      vjpLnJvpF4K<<<(unsigned)((T + 1 + 7) / 8), 256, 0, STREAM>>>(s, n, T + 1, Dt, pv(p + "norm/weight"), pv(p + "norm/bias"));
      float* u = ARENA.get((size_t)2 * (T + 1) * Ii);
      float* v = ARENA.get((size_t)2 * (T + 1) * Ii);
      float* m = ARENA.get((size_t)2 * (T + 1) * Ii);
      vjpLinear(n, pv(p + "fc1/weight"), nullptr, u, 2 * (T + 1), Dt, Ii);
      vjpLinear(n, pv(p + "fc2/weight"), nullptr, v, 2 * (T + 1), Dt, Ii);
      vjpSwigluJvpF4K<<<blocks((size_t)(T + 1) * (Ii >> 2)), 256, 0, STREAM>>>(u, v, m, (size_t)(T + 1) * Ii);
      float* h = ARENA.get((size_t)2 * (T + 1) * Dt);
      vjpLinear(m, pv(p + "fc3/weight"), nullptr, h, 2 * (T + 1), Ii, Dt);
      float* sNext = ARENA.get((size_t)2 * (T + 1) * Dt);
      vjpMaskAddJvpF4K<<<blocks((size_t)(T + 1) * (Dt >> 2)), 256, 0, STREAM>>>(s, h, sNext, mp.realRow, T + 1, Dt);
      s = sNext;
    }
    cond = s;
    condTok = ARENA.get((size_t)2 * T * Dt);
    vjpSliceTokJvpK<<<blocks((size_t)T * (Dt >> 2)), 256, 0, STREAM>>>(cond, condTok, T, Dt);
  } else {
    // JVP=0: replicate single_conditioner per particle M (Wait: identical forward per p, independent bwd!)
    scS.fourN = ARENA.get((size_t)M * F);
    scS.fourXh = ARENA.get((size_t)M * F);
    scS.fourInv = ARENA.get((size_t)M);
    float* fourIn = ARENA.get((size_t)M * F);
    for (int p = 0; p < M; ++p)
      CK(cudaMemcpyAsync(fourIn + (size_t)p * F, dFourRaw, F * 4, cudaMemcpyDeviceToDevice, STREAM));
    vjpLnFwdF4K<<<(unsigned)((M + 7) / 8), 256, 0, STREAM>>>(fourIn, scS.fourN, scS.fourXh, scS.fourInv, M, F,
                                                              pv(sc + "norm_fourier/weight"), pv(sc + "norm_fourier/bias"));
    scS.fr = ARENA.get((size_t)M * Dt);
    vjpLinear(scS.fourN, pv(sc + "fourier_to_single/weight"), nullptr, scS.fr, M, F, Dt);
    float* sc0z = ARENA.get((size_t)(T + 1) * Dt);
    CK(cudaMemcpyAsync(sc0z, d.sc0, (size_t)T * Dt * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemsetAsync(sc0z + (size_t)T * Dt, 0, Dt * 4, STREAM));
    float* s0 = ARENA.get((size_t)M * (T + 1) * Dt);
    for (int p = 0; p < M; ++p)
      CK(cudaMemcpyAsync(s0 + (size_t)p * (T + 1) * Dt, sc0z, (size_t)(T + 1) * Dt * 4, cudaMemcpyDeviceToDevice, STREAM));
    float* sCur = ARENA.get((size_t)M * (T + 1) * Dt);
    vjpAddBroadcastRowK<<<blocks((size_t)M * (T + 1) * (Dt >> 2)), 256, 0, STREAM>>>(s0, scS.fr, sCur, mp.realRow, M, T + 1, Dt);
    for (int i = 0; i < 2; ++i) {
      const std::string p = sc + "transitions_" + std::to_string(i) + "/";
      int Ii = (i == 0) ? I_sc0 : I_sc1;
      scS.xhat[i] = ARENA.get((size_t)M * (T + 1) * Dt);
      scS.inv[i] = ARENA.get((size_t)M * (T + 1));
      float* n = ARENA.get((size_t)M * (T + 1) * Dt);
      vjpLnFwdF4K<<<(unsigned)((M * (T + 1) + 7) / 8), 256, 0, STREAM>>>(sCur, n, scS.xhat[i], scS.inv[i],
                                                                          (size_t)M * (T + 1), Dt,
                                                                          pv(p + "norm/weight"), pv(p + "norm/bias"));
      scS.u[i] = ARENA.get((size_t)M * (T + 1) * Ii);
      scS.v[i] = ARENA.get((size_t)M * (T + 1) * Ii);
      scS.m[i] = ARENA.get((size_t)M * (T + 1) * Ii);
      vjpLinear(n, pv(p + "fc1/weight"), nullptr, scS.u[i], M * (T + 1), Dt, Ii);
      vjpLinear(n, pv(p + "fc2/weight"), nullptr, scS.v[i], M * (T + 1), Dt, Ii);
      vjpSwigluFwdF4K<<<blocks((size_t)M * (T + 1) * (Ii >> 2)), 256, 0, STREAM>>>(
        scS.u[i], scS.v[i], scS.m[i], (size_t)M * (T + 1) * Ii);
      float* h = ARENA.get((size_t)M * (T + 1) * Dt);
      vjpLinear(scS.m[i], pv(p + "fc3/weight"), nullptr, h, M * (T + 1), Ii, Dt);
      float* sN = ARENA.get((size_t)M * (T + 1) * Dt);
      // Masked residual: sN = sCur + mask * h
      vjpMaskRowsFwdK<<<blocks((size_t)M * (T + 1) * (Dt >> 2)), 256, 0, STREAM>>>(h, sN, mp.realRow, M, T + 1, Dt);
      vjpAddF4K<<<blocks((size_t)M * (T + 1) * (Dt >> 2)), 256, 0, STREAM>>>(sCur, sN, sN, (size_t)M * (T + 1) * Dt);
      sCur = sN;
    }
    cond = sCur;
    condTok = ARENA.get((size_t)M * T * Dt);
    for (int p = 0; p < M; ++p)
      CK(cudaMemcpyAsync(condTok + (size_t)p * T * Dt, cond + (size_t)p * (T + 1) * Dt, (size_t)T * Dt * 4, cudaMemcpyDeviceToDevice, STREAM));
  }

  // ---------------- Forward: Atom / Token Initial States ----------------
  float* r = ARENA.get((size_t)M * N3);
  vjpMaskScaleFwdK<<<blocks((size_t)M * N3), 256, 0, STREAM>>>(xDev, r, mp.atomMask, (float)cInV, M, N);
  float* rq = ARENA.get((size_t)M * N * Ca);
  vjpLinear(r, pv(af + "r_to_q_trans/weight"), nullptr, rq, M * N, 3, Ca);
  float* q = ARENA.get((size_t)M * N * Ca);
  vjpAddStaticRowsK<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(d.q0, rq, q, M, N, Ca);
  if (d.dyn) {
    float* cq = ARENA.get((size_t)M * N * Ca);
    const float* srcC = condDev ? condDev : d.coordsCond;
    if (condDev) {
      vjpLinear(srcC, pv(af + "cond_to_q_trans/weight"), nullptr, cq, M * N, 3, Ca);
      scaleK<<<blocks((size_t)M * N * Ca), 256, 0, STREAM>>>(cq, cq, d.dynGate, (size_t)M * N * Ca);
      vjpAddF4K<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(q, cq, q, (size_t)M * N * Ca);
    } else {
      vjpLinear(srcC, pv(af + "cond_to_q_trans/weight"), nullptr, cq, N, 3, Ca);
      scaleK<<<blocks((size_t)N * Ca), 256, 0, STREAM>>>(cq, cq, d.dynGate, (size_t)N * Ca);
      vjpAddStaticRowsK<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(cq, q, q, M, N, Ca);
    }
  }
  float* rTok = ARENA.get((size_t)M * T * 3);
  vjpGatherFwdK<<<blocks((size_t)M * T * 3), 256, 0, STREAM>>>(r, rTok, mp.ctrIdx, M, N, T, 3);
  // mask by token_pad_mask
  for (int p = 0; p < M; ++p)
    maskRowsK<<<blocks((size_t)T * 3), 256, 0, STREAM>>>(rTok + (size_t)p * T * 3, rTok + (size_t)p * T * 3, mp.tokPad, T, 3);
  float* ra = ARENA.get((size_t)M * T * Dt);
  vjpLinear(rTok, pv("r_token_to_a/weight"), nullptr, ra, M * T, 3, Dt);
  float* a = ARENA.get((size_t)M * T * Dt);
  vjpAddStaticRowsK<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(d.a0, ra, a, M, T, Dt);

  // ---------------- Forward: L Layers ----------------
  struct LayerSave {
    // Conditioning projections (when JVP=1: [condR, w] + [condR, w] tan; when JVP=0: [M*condR, w] + LN state)
    float *condA, *condT, *qc, *scn;
    float *aNxh, *aNinv, *tNxh, *tNinv, *qCxh, *qCinv, *sCxh, *sCinv;
    // Atom attention + FFN
    float *a1Xh, *a1Inv, *aQkv, *aGpre, *aO, *aOg, *aAo;
    float2* aLse;
    float *a2Xh, *a2Inv, *aU, *aV, *aM, *aFfn;
    // Token attention + FFN
    float *t1Xh, *t1Inv, *tQkv, *tGpre, *tO, *tOg, *tAo;
    float2* tLse;
    float *t2Xh, *t2Inv, *tU, *tV, *tM, *tFfn;
    // Coupling q_to_s
    float *qsXh, *qsInv, *qsU, *qsV, *qsM, *qsOut;
    // Coupling s_to_q (standard OR factored)
    float *sqXh, *sqInv, *sqU, *sqV, *sqM, *sqOut;
    // Factored-only buffers
    float2 *tokStats, *atomIZ;
    float *aNext, *aMod, *qMod, *xhatQ, *u1, *u2, *vb1, *vb2, *h1, *h2;
  };
  std::vector<LayerSave> ls(L);

  const size_t Pn = (size_t)T * T, wb = (size_t)N * WK * 4, tbn = 16 * Pn;
  const size_t tbChunk = std::min<size_t>(Pn, (size_t)64 << 10);
  float* tbiasTmp = d.tbias ? nullptr : ARENA.get(tbn);
  float* tbZn = d.tbias ? nullptr : ARENA.get(tbChunk * 256);
  float* tbProj = d.tbias ? nullptr : ARENA.get(tbChunk * 16);

  auto runLayerCond = [&](const float* cInBuf, int cR, const std::string& pfx, const char* n0, const char* n2,
                          int l, int wOut, float*& xhOut, float*& invOut) -> float* {
    if constexpr (USE_JVP) {
      float* cn = ARENA.get((size_t)2 * cR * Dt);
      vjpLnJvpF4K<<<(unsigned)((cR + 7) / 8), 256, 0, STREAM>>>(cInBuf, cn, cR, Dt, lv(pfx + n0 + "/weight", l), lvOpt(pfx + n0 + "/bias", l));
      float* sil = ARENA.get((size_t)2 * cR * Dt);
      vjpSiluJvpF4K<<<blocks((size_t)cR * (Dt >> 2)), 256, 0, STREAM>>>(cn, sil, (size_t)cR * Dt);
      float* out = ARENA.get((size_t)2 * cR * wOut);
      vjpLinear(sil, lv(pfx + n2 + "/weight", l), nullptr, out, 2 * cR, Dt, wOut);
      const float* bias = lvOpt(pfx + n2 + "/bias", l);
      if (bias) addBiasRows(out, bias, cR, wOut);
      return out;
    } else {
      xhOut = ARENA.get((size_t)M * cR * Dt);
      invOut = ARENA.get((size_t)M * cR);
      float* cn = ARENA.get((size_t)M * cR * Dt);
      vjpLnFwdF4K<<<(unsigned)((M * cR + 7) / 8), 256, 0, STREAM>>>(cInBuf, cn, xhOut, invOut, (size_t)M * cR, Dt,
                                                                    lv(pfx + n0 + "/weight", l), lvOpt(pfx + n0 + "/bias", l));
      float* sil = ARENA.get((size_t)M * cR * Dt);
      siluFwdK<<<blocks((size_t)M * cR * Dt), 256, 0, STREAM>>>(cn, sil, (size_t)M * cR * Dt);
      float* out = ARENA.get((size_t)M * cR * wOut);
      vjpLinear(sil, lv(pfx + n2 + "/weight", l), lvOpt(pfx + n2 + "/bias", l), out, M * cR, Dt, wOut);
      return out;
    }
  };

  // Reusable forward-only scratch (never read in backward -> zero extra FLOPs!)
  float* fwdH  = ARENA.get((size_t)M * std::max({(size_t)N * Dc, (size_t)T * Dc, (size_t)N * Ca, (size_t)T * Dt}));
  float* fwdH2 = ARENA.get((size_t)M * std::max({(size_t)N * Ca, (size_t)T * Dt}));
  float* fwdM  = ARENA.get((size_t)M * std::max({(size_t)N * I_s2q, (size_t)N * I_atom, (size_t)T * I_tok, (size_t)T * I_q2s}));
  float* fwdIn = ARENA.get((size_t)M * std::max({(size_t)N * Dc, (size_t)T * Dc}));
  float* fwdAVB = ARENA.get(((size_t)M * T + (size_t)(USE_JVP ? 4 : 2) * (USE_JVP ? (size_t)(T + 1) : (size_t)M * (T + 1))) * Dt);
  float* fwdOg = ARENA.get((size_t)M * std::max((size_t)N * Ca, (size_t)T * Dt));

  for (int l = 0; l < L; ++l) {
    LayerSave& s = ls[l];
    s.condA = runLayerCond(cond, T + 1, ap, "cond_0", "cond_2", l, 6 * Ca, s.aNxh, s.aNinv);
    s.condT = runLayerCond(condTok, T, tp, "cond_0", "cond_2", l, 6 * Dt, s.tNxh, s.tNinv);
    s.qc = runLayerCond(cond, T + 1, cp, "q_coupling_cond_0", "q_coupling_cond_2", l, 2 * Dc + Ca, s.qCxh, s.qCinv);
    s.scn = runLayerCond(condTok, T, cp, "s_coupling_cond_0", "s_coupling_cond_2", l, 2 * Dc + Dt, s.sCxh, s.sCinv);

    // --- Atom attention block ---
    s.a1Xh = ARENA.get((size_t)M * N * Ca); s.a1Inv = ARENA.get((size_t)M * N);
    float* h = fwdH;
    vjpAdaLnFwdF4K<<<(unsigned)((M * N + 7) / 8), 256, 0, STREAM>>>(
      q, s.condA, T + 1, 6 * Ca, 0, Ca, mp.atomRow, USE_JVP, h, s.a1Xh, s.a1Inv, M, N, Ca);
    s.aQkv = ARENA.get((size_t)M * N * 3 * Ca);
    s.aGpre = ARENA.get((size_t)M * N * Ca);
    vjpLinear(h, lv(ap + ab + "proj_qkv/weight", l), nullptr, s.aQkv, M * N, Ca, 3 * Ca, true);
    vjpLinear(h, lv(ap + ab + "proj_g/weight", l), nullptr, s.aGpre, M * N, Ca, Ca, true);
    s.aO = ARENA.get((size_t)M * N * Ca);
    s.aLse = (float2*)ARENA.get((size_t)M * N * 4 * 2);
    BatchedAttnArgs aa{true, M, N, 4, 32, WK, d.wbias + wb * l, mp.atomPad, s.aQkv, lv(ap + ab + "proj_q_bias", l),
                       s.aO, s.aLse, nullptr, nullptr, nullptr};
    launchAttnFwd(aa, STREAM);
    s.aOg = fwdOg;
    vjpSigMulFwdF4K<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(s.aGpre, s.aO, s.aOg, (size_t)M * N * Ca);
    s.aAo = ARENA.get((size_t)M * N * Ca);
    vjpLinear(s.aOg, lv(ap + ab + "proj_o/weight", l), nullptr, s.aAo, M * N, Ca, Ca, true);
    float* qMid = fwdH2;
    vjpGatedAddFwdF4K<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(
      q, s.aAo, s.condA, T + 1, 6 * Ca, 2 * Ca, mp.atomRow, USE_JVP, qMid, M, N, Ca);

    // --- Atom SwiGLU block ---
    s.a2Xh = ARENA.get((size_t)M * N * Ca); s.a2Inv = ARENA.get((size_t)M * N);
    float* h2a = fwdH;
    vjpAdaLnFwdF4K<<<(unsigned)((M * N + 7) / 8), 256, 0, STREAM>>>(
      qMid, s.condA, T + 1, 6 * Ca, 3 * Ca, 4 * Ca, mp.atomRow, USE_JVP, h2a, s.a2Xh, s.a2Inv, M, N, Ca);
    s.aU = ARENA.get((size_t)M * N * I_atom); s.aV = ARENA.get((size_t)M * N * I_atom); s.aM = fwdM;
    vjpLinear(h2a, lv(ap + "transition/fc1/weight", l), nullptr, s.aU, M * N, Ca, I_atom, true);
    vjpLinear(h2a, lv(ap + "transition/fc2/weight", l), nullptr, s.aV, M * N, Ca, I_atom, true);
    vjpSwigluFwdF4K<<<blocks((size_t)M * N * (I_atom >> 2)), 256, 0, STREAM>>>(s.aU, s.aV, s.aM, (size_t)M * N * I_atom);
    s.aFfn = ARENA.get((size_t)M * N * Ca);
    vjpLinear(s.aM, lv(ap + "transition/fc3/weight", l), nullptr, s.aFfn, M * N, I_atom, Ca, true);
    float* qNext = ARENA.get((size_t)M * N * Ca);
    vjpGatedAddFwdF4K<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(
      qMid, s.aFfn, s.condA, T + 1, 6 * Ca, 5 * Ca, mp.atomRow, USE_JVP, qNext, M, N, Ca);

    // --- Token attention block ---
    const float* bias = d.tbias ? (d.tbias + tbn * l) : tbiasTmp;
    if (!d.tbias) vjpTokenBiasExact(d.z, PL(SM + tp + tb + "norm_z/weight", l), PL(SM + tp + tb + "proj_z/weight", l), tbiasTmp, T, tbZn, tbProj, tbChunk);
    s.t1Xh = ARENA.get((size_t)M * T * Dt); s.t1Inv = ARENA.get((size_t)M * T);
    float* ht = fwdH;
    vjpAdaLnFwdF4K<<<(unsigned)((M * T + 7) / 8), 256, 0, STREAM>>>(
      a, s.condT, T, 6 * Dt, 0, Dt, nullptr, USE_JVP, ht, s.t1Xh, s.t1Inv, M, T, Dt);
    s.tQkv = ARENA.get((size_t)M * T * 3 * Dt);
    s.tGpre = ARENA.get((size_t)M * T * Dt);
    vjpLinear(ht, lv(tp + tb + "proj_qkv/weight", l), nullptr, s.tQkv, M * T, Dt, 3 * Dt, true);
    vjpLinear(ht, lv(tp + tb + "proj_g/weight", l), nullptr, s.tGpre, M * T, Dt, Dt, true);
    s.tO = ARENA.get((size_t)M * T * Dt);
    s.tLse = (float2*)ARENA.get((size_t)M * T * 16 * 2);
    BatchedAttnArgs ta{false, M, T, 16, 48, T, bias, mp.tokPad, s.tQkv, lv(tp + tb + "proj_q_bias", l),
                       s.tO, s.tLse, nullptr, nullptr, nullptr};
    launchAttnFwd(ta, STREAM);
    s.tOg = fwdOg;
    vjpSigMulFwdF4K<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(s.tGpre, s.tO, s.tOg, (size_t)M * T * Dt);
    s.tAo = ARENA.get((size_t)M * T * Dt);
    vjpLinear(s.tOg, lv(tp + tb + "proj_o/weight", l), nullptr, s.tAo, M * T, Dt, Dt, true);
    float* aMid = fwdH2;
    vjpGatedAddFwdF4K<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(
      a, s.tAo, s.condT, T, 6 * Dt, 2 * Dt, nullptr, USE_JVP, aMid, M, T, Dt);

    // --- Token SwiGLU block ---
    s.t2Xh = ARENA.get((size_t)M * T * Dt); s.t2Inv = ARENA.get((size_t)M * T);
    float* h2t = fwdH;
    vjpAdaLnFwdF4K<<<(unsigned)((M * T + 7) / 8), 256, 0, STREAM>>>(
      aMid, s.condT, T, 6 * Dt, 3 * Dt, 4 * Dt, nullptr, USE_JVP, h2t, s.t2Xh, s.t2Inv, M, T, Dt);
    s.tU = ARENA.get((size_t)M * T * I_tok); s.tV = ARENA.get((size_t)M * T * I_tok); s.tM = fwdM;
    vjpLinear(h2t, lv(tp + "transition/fc1/weight", l), nullptr, s.tU, M * T, Dt, I_tok, true);
    vjpLinear(h2t, lv(tp + "transition/fc2/weight", l), nullptr, s.tV, M * T, Dt, I_tok, true);
    vjpSwigluFwdF4K<<<blocks((size_t)M * T * (I_tok >> 2)), 256, 0, STREAM>>>(s.tU, s.tV, s.tM, (size_t)M * T * I_tok);
    s.tFfn = ARENA.get((size_t)M * T * Dt);
    vjpLinear(s.tM, lv(tp + "transition/fc3/weight", l), nullptr, s.tFfn, M * T, I_tok, Dt, true);
    float* aNext = ARENA.get((size_t)M * T * Dt);
    vjpGatedAddFwdF4K<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(
      aMid, s.tFfn, s.condT, T, 6 * Dt, 5 * Dt, nullptr, USE_JVP, aNext, M, T, Dt);

    // --- Coupling: s_to_q_mixer ---
    const float* wS2Q1 = lv(cp + "s_to_q_mixer/fc1/weight", l);
    const float* wS2Q2 = lv(cp + "s_to_q_mixer/fc2/weight", l);
    const float* wS2Q3 = lv(cp + "s_to_q_mixer/fc3/weight", l);
    if constexpr (USE_FACTOR) {
      s.aNext = aNext;
      s.tokStats = (float2*)ARENA.get((size_t)M * T * 2);
      vjpS2QTokStatsK<<<(unsigned)((M * T + 7) / 8), 256, 0, STREAM>>>(aNext, s.tokStats, M, T);
      const int vbR = USE_JVP ? (T + 1) : M * (T + 1);
      const int vbMult = USE_JVP ? 4 : 2;
      const int avbRows = M * T + vbMult * vbR;
      s.aMod = fwdAVB;
      vjpS2QPrepAModK<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(aNext, s.tokStats, s.qc, T + 1, 2 * Dc + Ca, USE_JVP, s.aMod, M, T);
      s.qMod = fwdH;
      s.xhatQ = ARENA.get((size_t)M * N * Ca);
      s.atomIZ = (float2*)ARENA.get((size_t)M * N * 2);
      vjpS2QPrepQModK<<<(unsigned)((M * N + 7) / 8), 256, 0, STREAM>>>(
        qNext, s.tokStats, mp.atomTok, mp.atomPad, s.qc, T + 1, 2 * Dc + Ca, USE_JVP,
        s.qMod, s.xhatQ, s.atomIZ, M, N, T);
      float* vbIn = fwdAVB + (size_t)M * T * Dt;
      vjpS2QPrepVBInK<<<blocks((size_t)vbR * (Dt >> 2)), 256, 0, STREAM>>>(s.qc, T + 1, 2 * Dc + Ca, vbR, USE_JVP, vbIn);
      float* uv1 = ARENA.get((size_t)avbRows * I_s2q);
      float* uv2 = ARENA.get((size_t)avbRows * I_s2q);
      s.u1 = uv1; s.vb1 = uv1 + (size_t)M * T * I_s2q;
      s.u2 = uv2; s.vb2 = uv2 + (size_t)M * T * I_s2q;
      s.h1 = ARENA.get((size_t)M * N * I_s2q); s.h2 = ARENA.get((size_t)M * N * I_s2q);
      s.sqM = fwdM;
      // Zero weight copies + stacked [aMod; vbIn] -> 2 GEMMs instead of 4!
      sgemmTN(wS2Q1, Dc, fwdAVB, Dt, uv1, I_s2q, I_s2q, avbRows, Dt, 1.f, 0.f, true);
      sgemmTN(wS2Q2, Dc, fwdAVB, Dt, uv2, I_s2q, I_s2q, avbRows, Dt, 1.f, 0.f, true);
      sgemmTN(wS2Q1 + Dt, Dc, s.qMod, Ca, s.h1, I_s2q, I_s2q, M * N, Ca, 1.f, 0.f, true);
      sgemmTN(wS2Q2 + Dt, Dc, s.qMod, Ca, s.h2, I_s2q, I_s2q, M * N, Ca, 1.f, 0.f, true);
      vjpS2QCombineSwigluFwdK<<<blocks((size_t)M * N * (I_s2q >> 2)), 256, 0, STREAM>>>(
        s.h1, s.h2, s.u1, s.u2, s.vb1, s.vb2, s.atomIZ, mp.atomTok, mp.atomPad, s.sqM, M, N, T, I_s2q, USE_JVP);
      s.sqOut = ARENA.get((size_t)M * N * Ca);
      vjpLinear(s.sqM, wS2Q3, nullptr, s.sqOut, M * N, I_s2q, Ca, true);
    } else {
      float* sqIn = fwdIn;
      vjpConcatGatherFwdK<<<blocks((size_t)M * N * Dc), 256, 0, STREAM>>>(aNext, mp.atomTok, T, qNext, sqIn, M, N, Dt, Ca);
      s.sqXh = ARENA.get((size_t)M * N * Dc); s.sqInv = ARENA.get((size_t)M * N);
      float* sqH = fwdH;
      vjpAdaLnFwdF4K<<<(unsigned)((M * N + 7) / 8), 256, 0, STREAM>>>(
        sqIn, s.qc, T + 1, 2 * Dc + Ca, 0, Dc, mp.atomRow, USE_JVP, sqH, s.sqXh, s.sqInv, M, N, Dc);
      s.sqU = ARENA.get((size_t)M * N * I_s2q); s.sqV = ARENA.get((size_t)M * N * I_s2q); s.sqM = fwdM;
      vjpLinear(sqH, wS2Q1, nullptr, s.sqU, M * N, Dc, I_s2q, true);
      vjpLinear(sqH, wS2Q2, nullptr, s.sqV, M * N, Dc, I_s2q, true);
      vjpSwigluFwdF4K<<<blocks((size_t)M * N * (I_s2q >> 2)), 256, 0, STREAM>>>(s.sqU, s.sqV, s.sqM, (size_t)M * N * I_s2q);
      s.sqOut = ARENA.get((size_t)M * N * Ca);
      vjpLinear(s.sqM, wS2Q3, nullptr, s.sqOut, M * N, I_s2q, Ca, true);
    }

    // --- Coupling: q_to_s_mixer ---
    float* qsIn = fwdIn;
    vjpConcatGatherFwdK<<<blocks((size_t)M * T * Dc), 256, 0, STREAM>>>(qNext, mp.ctrIdx, N, aNext, qsIn, M, T, Ca, Dt);
    s.qsXh = ARENA.get((size_t)M * T * Dc); s.qsInv = ARENA.get((size_t)M * T);
    float* qsH = fwdH;
    vjpAdaLnFwdF4K<<<(unsigned)((M * T + 7) / 8), 256, 0, STREAM>>>(
      qsIn, s.scn, T, 2 * Dc + Dt, 0, Dc, nullptr, USE_JVP, qsH, s.qsXh, s.qsInv, M, T, Dc);
    s.qsU = ARENA.get((size_t)M * T * I_q2s); s.qsV = ARENA.get((size_t)M * T * I_q2s); s.qsM = fwdM;
    vjpLinear(qsH, lv(cp + "q_to_s_mixer/fc1/weight", l), nullptr, s.qsU, M * T, Dc, I_q2s, true);
    vjpLinear(qsH, lv(cp + "q_to_s_mixer/fc2/weight", l), nullptr, s.qsV, M * T, Dc, I_q2s, true);
    vjpSwigluFwdF4K<<<blocks((size_t)M * T * (I_q2s >> 2)), 256, 0, STREAM>>>(s.qsU, s.qsV, s.qsM, (size_t)M * T * I_q2s);
    s.qsOut = ARENA.get((size_t)M * T * Dt);
    vjpLinear(s.qsM, lv(cp + "q_to_s_mixer/fc3/weight", l), nullptr, s.qsOut, M * T, I_q2s, Dt, true);

    float* aOut = ARENA.get((size_t)M * T * Dt);
    float* qOut = ARENA.get((size_t)M * N * Ca);
    vjpGatedAddFwdF4K<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(
      aNext, s.qsOut, s.scn, T, 2 * Dc + Dt, 2 * Dc, nullptr, USE_JVP, aOut, M, T, Dt);
    vjpGatedAddFwdF4K<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(
      qNext, s.sqOut, s.qc, T + 1, 2 * Dc + Ca, 2 * Dc, mp.atomRow, USE_JVP, qOut, M, N, Ca);
    a = aOut; q = qOut;
  }

  // ---------------- Forward: Readout ----------------
  float* hq = ARENA.get((size_t)M * N * Hd);
  float* ha = ARENA.get((size_t)M * T * Hd);
  vjpLinear(q, pv(ro + "q_to_hidden/weight"), nullptr, hq, M * N, Ca, Hd);
  vjpLinear(a, pv(ro + "s_to_hidden/weight"), nullptr, ha, M * T, Dt, Hd);
  float* hRo = ARENA.get((size_t)M * N * Hd);
  vjpGatherAddFwdF4K<<<blocks((size_t)M * N * (Hd >> 2)), 256, 0, STREAM>>>(hq, ha, mp.atomTok, hRo, M, N, T, Hd);
  float* hRoN = ARENA.get((size_t)M * N * Hd);
  float* hRoXh = ARENA.get((size_t)M * N * Hd);
  float* hRoInv = ARENA.get((size_t)M * N);
  vjpLnFwdF4K<<<(unsigned)((M * N + 7) / 8), 256, 0, STREAM>>>(hRo, hRoN, hRoXh, hRoInv, (size_t)M * N, Hd, pv(ro + "to_out_0/weight"), nullptr);
  float* outRo = ARENA.get((size_t)M * N3);
  vjpLinear(hRoN, pv(ro + "to_out_1/weight"), nullptr, outRo, M * N, Hd, 3);
  float* denDev = ARENA.get((size_t)M * N3);
  vjpDenOutFwdK<<<blocks((size_t)M * N3), 256, 0, STREAM>>>(xDev, outRo, denDev, (float)cSkipV, (float)cOutV, (size_t)M * N3);

  BatchVjpResult res;
  res.den = download(denDev, (size_t)M * N3);   // SYNC #1 (only sync before bwd!)
  res.u.assign(M, 0.0);

  if (seedOf) {
    std::vector<float> hW((size_t)M * N3);
    for (int p = 0; p < M; ++p) {
      double up = 0.0;
      seedOf(p, res.den.data() + (size_t)p * N3, hW.data() + (size_t)p * N3, up);
      res.u[p] = up;
    }
    float* wBuf = ARENA.get((size_t)M * N3);
    CK(cudaMemcpyAsync(wBuf, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice, STREAM));
    wDev = wBuf;
  }

  if (wDev) {
    // ---------------- Backward: Readout ----------------
    float* gxDev = ARENA.get((size_t)M * N3);
    float* gOut = ARENA.get((size_t)M * N3);
    vjpDenOutBwdK<<<dim3(gridTTF4(N3), M), 256, 0, STREAM>>>(
      wDev, xDev, outRo, gxDev, gOut, (float)cSkipV, (float)cOutV, cSkipDot, cOutDot, (int)N3);
    float* gRoN = ARENA.get((size_t)M * N * Hd);
    vjpLinearBwd(gOut, pv(ro + "to_out_1/weight"), gRoN, M * N, Hd, 3, false);
    float* gRo = ARENA.get((size_t)M * N * Hd);
    vjpLnBwdF4K<<<(unsigned)((M * N + 7) / 8), 256, 0, STREAM>>>(gRo, gRoN, hRoXh, hRoInv, (size_t)M * N, Hd, pv(ro + "to_out_0/weight"), false);
    float* gq = ARENA.get((size_t)M * N * Ca);
    float* ga = ARENA.get((size_t)M * T * Dt);
    vjpLinearBwd(gRo, pv(ro + "q_to_hidden/weight"), gq, M * N, Ca, Hd, false);
    float* gHa = ARENA.get((size_t)M * T * Hd);
    vjpGatherCsrBwdK<<<dim3(blocks(Hd, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gHa, gRo, mp.tokAtomOff, mp.tokAtomIdx, T, N, Hd, false);
    vjpLinearBwd(gHa, pv(ro + "s_to_hidden/weight"), ga, M * T, Dt, Hd, false);

    // Conditioning gradients (only allocated & used when JVP=0)
    float* gCond = USE_JVP ? nullptr : ARENA.get((size_t)M * (T + 1) * Dt);
    float* gCondTok = USE_JVP ? nullptr : ARENA.get((size_t)M * T * Dt);
    if (!USE_JVP) {
      CK(cudaMemsetAsync(gCond, 0, (size_t)M * (T + 1) * Dt * 4, STREAM));
      CK(cudaMemsetAsync(gCondTok, 0, (size_t)M * T * Dt * 4, STREAM));
    }

    float* gCondTmp = USE_JVP ? nullptr : ARENA.get((size_t)M * (T + 1) * Dt);
    float* gCondSil = USE_JVP ? nullptr : ARENA.get((size_t)M * (T + 1) * Dt);
    auto bwdLayerCond = [&](const float* gOutC, float* gInC, int cR, const std::string& pfx,
                            const char* n0, const char* n2, int l, int wOut, const float* xh, const float* inv) {
      vjpLinearBwd(gOutC, lv(pfx + n2 + "/weight", l), gCondSil, M * cR, Dt, wOut, false);
      const float* w0 = lv(pfx + n0 + "/weight", l);
      const float* b0 = lvOpt(pfx + n0 + "/bias", l);
      vjpSiluFromLnBwdF4K<<<blocks((size_t)M * cR * (Dt >> 2)), 256, 0, STREAM>>>(gCondSil, xh, w0, b0, gCondTmp, (size_t)M * cR, Dt);
      vjpLnBwdF4K<<<(unsigned)((M * cR + 7) / 8), 256, 0, STREAM>>>(gInC, gCondTmp, xh, inv, (size_t)M * cR, Dt, w0, true);
    };

    // Dedicated scratch for per-layer reusable backward tensors (overwritten each layer!)
    float* gCondA = USE_JVP ? nullptr : ARENA.get((size_t)M * (T + 1) * 6 * Ca);
    float* gCondT = USE_JVP ? nullptr : ARENA.get((size_t)M * T * 6 * Dt);
    float* gQc = USE_JVP ? nullptr : ARENA.get((size_t)M * (T + 1) * (2 * Dc + Ca));
    float* gScn = USE_JVP ? nullptr : ARENA.get((size_t)M * T * (2 * Dc + Dt));
    float* gA = ARENA.get((size_t)M * T * Dt);
    float* gQ = ARENA.get((size_t)M * N * Ca);
    float* gQkvA = ARENA.get((size_t)M * N * 3 * Ca);
    float* gQkvT = ARENA.get((size_t)M * T * 3 * Dt);
    float* gGpreA = ARENA.get((size_t)M * N * Ca);
    float* gGpreT = ARENA.get((size_t)M * T * Dt);
    float* gOA = ARENA.get((size_t)M * N * Ca);
    float* gOT = ARENA.get((size_t)M * T * Dt);
    float* aDelta = ARENA.get((size_t)M * N * 4);
    float* tDelta = ARENA.get((size_t)M * T * 16);
    float* gUA = ARENA.get((size_t)M * N * I_atom);
    float* gVA = ARENA.get((size_t)M * N * I_atom);
    float* gUT = ARENA.get((size_t)M * T * I_tok);
    float* gVT = ARENA.get((size_t)M * T * I_tok);
    float* gSqM = ARENA.get((size_t)M * N * I_s2q);
    float* gQsM = ARENA.get((size_t)M * T * I_q2s);
    float* gSqU = ARENA.get((size_t)M * N * I_s2q);
    float* gSqV = ARENA.get((size_t)M * N * I_s2q);
    float* gQsU = ARENA.get((size_t)M * T * I_q2s);
    float* gQsV = ARENA.get((size_t)M * T * I_q2s);
    float* gQsIn = ARENA.get((size_t)M * T * Dc);
    float* gSqIn = USE_FACTOR ? nullptr : ARENA.get((size_t)M * N * Dc);
    float* gSqGU = USE_FACTOR ? ARENA.get((size_t)M * T * I_s2q) : nullptr;
    float* gSqY1 = USE_FACTOR ? ARENA.get((size_t)M * T * Dt) : nullptr;
    float* gSqGQ = USE_FACTOR ? ARENA.get((size_t)M * N * Ca) : nullptr;
    float2* gSqDots = USE_FACTOR ? (float2*)ARENA.get((size_t)M * N * 2) : nullptr;
    float2* gSqM12 = USE_FACTOR ? (float2*)ARENA.get((size_t)M * N * 2) : nullptr;
    size_t tmpRow = std::max({(size_t)N * I_s2q, (size_t)T * I_q2s, (size_t)N * Dc, (size_t)T * Dc, (size_t)N * 3 * Ca, (size_t)T * 3 * Dt, (size_t)N * Hd, (size_t)T * 3});
    float* gTmp = ARENA.get((size_t)M * tmpRow);

    // ---------------- Backward: L Layers in Reverse ----------------
    float* gQtoS = ARENA.get((size_t)M * T * Dt);
    float* gStoQ = ARENA.get((size_t)M * N * Ca);
    for (int l = L - 1; l >= 0; --l) {
      const LayerSave& s = ls[l];
      if (!USE_JVP) {
        CK(cudaMemsetAsync(gCondA, 0, (size_t)M * (T + 1) * 6 * Ca * 4, STREAM));
        CK(cudaMemsetAsync(gCondT, 0, (size_t)M * T * 6 * Dt * 4, STREAM));
        CK(cudaMemsetAsync(gQc, 0, (size_t)M * (T + 1) * (2 * Dc + Ca) * 4, STREAM));
        CK(cudaMemsetAsync(gScn, 0, (size_t)M * T * (2 * Dc + Dt) * 4, STREAM));
      }

      // 1. Gated add backward for coupling
      vjpGatedAddBwdF4K<<<dim3(gridTTF4((size_t)T * (Dt >> 2)), M), 256, 0, STREAM>>>(
        ga, s.qsOut, s.scn, T, 2 * Dc + Dt, 2 * Dc, nullptr, USE_JVP, nullptr, gQtoS, USE_JVP ? ttAcc : nullptr, M, T, Dt, false);
      vjpGatedAddBwdF4K<<<dim3(gridTTF4((size_t)N * (Ca >> 2)), M), 256, 0, STREAM>>>(
        gq, s.sqOut, s.qc, T + 1, 2 * Dc + Ca, 2 * Dc, mp.atomRow, USE_JVP, nullptr, gStoQ, USE_JVP ? ttAcc : nullptr, M, N, Ca, false);
      if (!USE_JVP) {
        vjpGateCondBwdCsrK<<<dim3(blocks(Dt, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gScn, ga, s.qsOut, nullptr, nullptr, T, 2 * Dc + Dt, 2 * Dc, T, Dt);
        vjpGateCondBwdCsrK<<<dim3(blocks(Ca, 256), gridRowsY(T + 1), M), 256, 0, STREAM>>>(gQc, gq, s.sqOut, mp.rowAtomOff, mp.rowAtomIdx, T + 1, 2 * Dc + Ca, 2 * Dc, N, Ca);
      }

      // 2. q_to_s_mixer backward -> accumulates into gq and ga
      vjpLinearBwd(gQtoS, lv(cp + "q_to_s_mixer/fc3/weight", l), gQsM, M * T, I_q2s, Dt, false, true);
      vjpSwigluBwdF4K<<<blocks((size_t)M * T * (I_q2s >> 2)), 256, 0, STREAM>>>(gQsM, s.qsU, s.qsV, gQsU, gQsV, (size_t)M * T * I_q2s);
      vjpLinearBwd(gQsU, lv(cp + "q_to_s_mixer/fc1/weight", l), gTmp, M * T, Dc, I_q2s, false, true);
      vjpLinearBwd(gQsV, lv(cp + "q_to_s_mixer/fc2/weight", l), gTmp, M * T, Dc, I_q2s, true, true);
      vjpAdaLnBwdF4K<<<dim3(gridTT(T), M), 256, 0, STREAM>>>(
        gQsIn, gTmp, s.qsXh, s.qsInv, s.scn, T, 2 * Dc + Dt, 0, Dc, nullptr, USE_JVP, USE_JVP ? ttAcc : nullptr, M, T, Dc, false);
      if (!USE_JVP) {
        vjpAdaCondBwdCsrK<<<dim3(blocks(Dc, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gScn, gTmp, s.qsXh, nullptr, nullptr, T, 2 * Dc + Dt, 0, Dc, T, Dc);
      }
      // Split gQsIn -> gq (via ctrTok CSR) and ga (direct)
      vjpSliceAccK<<<blocks((size_t)M * T * Dt), 256, 0, STREAM>>>(ga, gQsIn, Ca, Dc, Dt, M, T, Dt, true);
      vjpSliceAccK<<<blocks((size_t)M * T * Ca), 256, 0, STREAM>>>(gTmp, gQsIn, 0, Dc, Ca, M, T, Ca, false);
      vjpGatherCsrBwdK<<<dim3(blocks(Ca, 256), gridRowsY(N), M), 256, 0, STREAM>>>(gq, gTmp, mp.ctrTokOff, mp.ctrTokIdx, N, T, Ca, true);

      // 3. s_to_q_mixer backward -> accumulates into ga and gq
      const float* wS2Q1 = lv(cp + "s_to_q_mixer/fc1/weight", l);
      const float* wS2Q2 = lv(cp + "s_to_q_mixer/fc2/weight", l);
      const float* wS2Q3 = lv(cp + "s_to_q_mixer/fc3/weight", l);
      vjpLinearBwd(gStoQ, wS2Q3, gSqM, M * N, I_s2q, Ca, false, true);
      if constexpr (USE_FACTOR) {
        vjpS2QSwigluBwdDotsK<<<dim3(gridTT(N), M), 256, 0, STREAM>>>(
          gSqM, s.h1, s.h2, gSqU, gSqV, s.u1, s.u2, s.vb1, s.vb2, s.atomIZ, mp.atomTok, mp.atomPad,
          gSqDots, USE_JVP ? ttAcc : nullptr, M, N, T, I_s2q, USE_JVP);
        // Y1 = W1_a^T gU1 + W2_a^T gU2 (6x smaller than [M*N, 768]!)
        vjpS2QReduceGUK<<<dim3(blocks(I_s2q >> 2, 128), gridRowsY(T), M), 128, 0, STREAM>>>(gSqU, s.atomIZ, mp.tokAtomOff, mp.tokAtomIdx, gSqGU, M, N, T, I_s2q);
        sgemmNN(wS2Q1, Dc, gSqGU, I_s2q, gSqY1, Dt, Dt, M * T, I_s2q, 1.f, 0.f, true);
        vjpS2QReduceGUK<<<dim3(blocks(I_s2q >> 2, 128), gridRowsY(T), M), 128, 0, STREAM>>>(gSqV, s.atomIZ, mp.tokAtomOff, mp.tokAtomIdx, gSqGU, M, N, T, I_s2q);
        sgemmNN(wS2Q2, Dc, gSqGU, I_s2q, gSqY1, Dt, Dt, M * T, I_s2q, 1.f, 1.f, true);
        // gQ = W1_q^T gh1 + W2_q^T gh2
        sgemmNN(wS2Q1 + Dt, Dc, gSqU, I_s2q, gSqGQ, Ca, Ca, M * N, I_s2q, 1.f, 0.f, true);
        sgemmNN(wS2Q2 + Dt, Dc, gSqV, I_s2q, gSqGQ, Ca, Ca, M * N, I_s2q, 1.f, 1.f, true);
        // Atom q LN bwd + m1, m2 (+ q-side JVP)
        vjpS2QAtomLnBwdK<<<dim3(gridTT(N), M), 256, 0, STREAM>>>(
          gq, gSqGQ, s.xhatQ, s.atomIZ, gSqDots, gSqM12, mp.atomTok, mp.atomPad,
          s.qc, T + 1, 2 * Dc + Ca, USE_JVP, USE_JVP ? ttAcc : nullptr, M, N, T);
        // Token a bwd (+ a-side JVP)
        vjpS2QTokGaBwdK<<<dim3(gridTT(T), M), 256, 0, STREAM>>>(
          ga, s.aNext, gSqY1, s.tokStats, s.atomIZ, gSqM12, mp.tokAtomOff, mp.tokAtomIdx,
          s.qc, T + 1, 2 * Dc + Ca, USE_JVP, USE_JVP ? ttAcc : nullptr, M, N, T);
      } else {
        vjpSwigluBwdF4K<<<blocks((size_t)M * N * (I_s2q >> 2)), 256, 0, STREAM>>>(gSqM, s.sqU, s.sqV, gSqU, gSqV, (size_t)M * N * I_s2q);
        vjpLinearBwd(gSqU, wS2Q1, gTmp, M * N, Dc, I_s2q, false, true);
        vjpLinearBwd(gSqV, wS2Q2, gTmp, M * N, Dc, I_s2q, true, true);
        vjpAdaLnBwdF4K<<<dim3(gridTT(N), M), 256, 0, STREAM>>>(
          gSqIn, gTmp, s.sqXh, s.sqInv, s.qc, T + 1, 2 * Dc + Ca, 0, Dc, mp.atomRow, USE_JVP, USE_JVP ? ttAcc : nullptr, M, N, Dc, false);
        if (!USE_JVP) {
          vjpAdaCondBwdCsrK<<<dim3(blocks(Dc, 256), gridRowsY(T + 1), M), 256, 0, STREAM>>>(gQc, gTmp, s.sqXh, mp.rowAtomOff, mp.rowAtomIdx, T + 1, 2 * Dc + Ca, 0, Dc, N, Dc);
        }
        vjpSliceAccK<<<blocks((size_t)M * N * Ca), 256, 0, STREAM>>>(gq, gSqIn, Dt, Dc, Ca, M, N, Ca, true);
        vjpSliceAccK<<<blocks((size_t)M * N * Dt), 256, 0, STREAM>>>(gTmp, gSqIn, 0, Dc, Dt, M, N, Dt, false);
        vjpGatherCsrBwdK<<<dim3(blocks(Dt, 256), gridRowsY(T), M), 256, 0, STREAM>>>(ga, gTmp, mp.tokAtomOff, mp.tokAtomIdx, T, N, Dt, true);
      }

      // 4. Token SwiGLU backward
      vjpGatedAddBwdF4K<<<dim3(gridTTF4((size_t)T * (Dt >> 2)), M), 256, 0, STREAM>>>(
        ga, s.tFfn, s.condT, T, 6 * Dt, 5 * Dt, nullptr, USE_JVP, nullptr, gA, USE_JVP ? ttAcc : nullptr, M, T, Dt, false);
      if (!USE_JVP) {
        vjpGateCondBwdCsrK<<<dim3(blocks(Dt, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gCondT, ga, s.tFfn, nullptr, nullptr, T, 6 * Dt, 5 * Dt, T, Dt);
      }
      vjpLinearBwd(gA, lv(tp + "transition/fc3/weight", l), gUT, M * T, I_tok, Dt, false, true);
      vjpSwigluBwdF4K<<<blocks((size_t)M * T * (I_tok >> 2)), 256, 0, STREAM>>>(gUT, s.tU, s.tV, gUT, gVT, (size_t)M * T * I_tok);
      vjpLinearBwd(gUT, lv(tp + "transition/fc1/weight", l), gTmp, M * T, Dt, I_tok, false, true);
      vjpLinearBwd(gVT, lv(tp + "transition/fc2/weight", l), gTmp, M * T, Dt, I_tok, true, true);
      vjpAdaLnBwdF4K<<<dim3(gridTT(T), M), 256, 0, STREAM>>>(
        ga, gTmp, s.t2Xh, s.t2Inv, s.condT, T, 6 * Dt, 3 * Dt, 4 * Dt, nullptr, USE_JVP, USE_JVP ? ttAcc : nullptr, M, T, Dt, true);
      if (!USE_JVP) {
        vjpAdaCondBwdCsrK<<<dim3(blocks(Dt, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gCondT, gTmp, s.t2Xh, nullptr, nullptr, T, 6 * Dt, 3 * Dt, 4 * Dt, T, Dt);
      }

      // 5. Token Attention backward
      const float* bias = d.tbias ? (d.tbias + tbn * l) : tbiasTmp;
      if (!d.tbias) vjpTokenBiasExact(d.z, PL(SM + tp + tb + "norm_z/weight", l), PL(SM + tp + tb + "proj_z/weight", l), tbiasTmp, T, tbZn, tbProj, tbChunk);
      vjpGatedAddBwdF4K<<<dim3(gridTTF4((size_t)T * (Dt >> 2)), M), 256, 0, STREAM>>>(
        ga, s.tAo, s.condT, T, 6 * Dt, 2 * Dt, nullptr, USE_JVP, nullptr, gA, USE_JVP ? ttAcc : nullptr, M, T, Dt, false);
      if (!USE_JVP) {
        vjpGateCondBwdCsrK<<<dim3(blocks(Dt, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gCondT, ga, s.tAo, nullptr, nullptr, T, 6 * Dt, 2 * Dt, T, Dt);
      }
      vjpLinearBwd(gA, lv(tp + tb + "proj_o/weight", l), gTmp, M * T, Dt, Dt, false, true);
      vjpSigMulBwdF4K<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(gTmp, s.tGpre, s.tO, gGpreT, gOT, (size_t)M * T * Dt);
      // Zero Q slots of gQkvT (bwdQK uses += on Q, bwdKVK overwrites K/V!)
      CK(cudaMemsetAsync(gQkvT, 0, (size_t)M * T * 3 * Dt * 4, STREAM));
      BatchedAttnArgs ta{false, M, T, 16, 48, T, bias, mp.tokPad, s.tQkv, lv(tp + tb + "proj_q_bias", l),
                         s.tO, s.tLse, tDelta, gOT, gQkvT};
      launchAttnBwd(ta, STREAM);
      vjpLinearBwd(gQkvT, lv(tp + tb + "proj_qkv/weight", l), gTmp, M * T, Dt, 3 * Dt, false, true);
      vjpLinearBwd(gGpreT, lv(tp + tb + "proj_g/weight", l), gTmp, M * T, Dt, Dt, true, true);
      vjpAdaLnBwdF4K<<<dim3(gridTT(T), M), 256, 0, STREAM>>>(
        ga, gTmp, s.t1Xh, s.t1Inv, s.condT, T, 6 * Dt, 0, Dt, nullptr, USE_JVP, USE_JVP ? ttAcc : nullptr, M, T, Dt, true);
      if (!USE_JVP) {
        vjpAdaCondBwdCsrK<<<dim3(blocks(Dt, 256), gridRowsY(T), M), 256, 0, STREAM>>>(gCondT, gTmp, s.t1Xh, nullptr, nullptr, T, 6 * Dt, 0, Dt, T, Dt);
      }

      // 6. Atom SwiGLU backward
      vjpGatedAddBwdF4K<<<dim3(gridTTF4((size_t)N * (Ca >> 2)), M), 256, 0, STREAM>>>(
        gq, s.aFfn, s.condA, T + 1, 6 * Ca, 5 * Ca, mp.atomRow, USE_JVP, nullptr, gQ, USE_JVP ? ttAcc : nullptr, M, N, Ca, false);
      if (!USE_JVP) {
        vjpGateCondBwdCsrK<<<dim3(blocks(Ca, 256), gridRowsY(T + 1), M), 256, 0, STREAM>>>(gCondA, gq, s.aFfn, mp.rowAtomOff, mp.rowAtomIdx, T + 1, 6 * Ca, 5 * Ca, N, Ca);
      }
      vjpLinearBwd(gQ, lv(ap + "transition/fc3/weight", l), gUA, M * N, I_atom, Ca, false, true);
      vjpSwigluBwdF4K<<<blocks((size_t)M * N * (I_atom >> 2)), 256, 0, STREAM>>>(gUA, s.aU, s.aV, gUA, gVA, (size_t)M * N * I_atom);
      vjpLinearBwd(gUA, lv(ap + "transition/fc1/weight", l), gTmp, M * N, Ca, I_atom, false, true);
      vjpLinearBwd(gVA, lv(ap + "transition/fc2/weight", l), gTmp, M * N, Ca, I_atom, true, true);
      vjpAdaLnBwdF4K<<<dim3(gridTT(N), M), 256, 0, STREAM>>>(
        gq, gTmp, s.a2Xh, s.a2Inv, s.condA, T + 1, 6 * Ca, 3 * Ca, 4 * Ca, mp.atomRow, USE_JVP, USE_JVP ? ttAcc : nullptr, M, N, Ca, true);
      if (!USE_JVP) {
        vjpAdaCondBwdCsrK<<<dim3(blocks(Ca, 256), gridRowsY(T + 1), M), 256, 0, STREAM>>>(gCondA, gTmp, s.a2Xh, mp.rowAtomOff, mp.rowAtomIdx, T + 1, 6 * Ca, 3 * Ca, 4 * Ca, N, Ca);
      }

      // 7. Atom Attention backward
      vjpGatedAddBwdF4K<<<dim3(gridTTF4((size_t)N * (Ca >> 2)), M), 256, 0, STREAM>>>(
        gq, s.aAo, s.condA, T + 1, 6 * Ca, 2 * Ca, mp.atomRow, USE_JVP, nullptr, gQ, USE_JVP ? ttAcc : nullptr, M, N, Ca, false);
      if (!USE_JVP) {
        vjpGateCondBwdCsrK<<<dim3(blocks(Ca, 256), gridRowsY(T + 1), M), 256, 0, STREAM>>>(gCondA, gq, s.aAo, mp.rowAtomOff, mp.rowAtomIdx, T + 1, 6 * Ca, 2 * Ca, N, Ca);
      }
      vjpLinearBwd(gQ, lv(ap + ab + "proj_o/weight", l), gTmp, M * N, Ca, Ca, false, true);
      vjpSigMulBwdF4K<<<blocks((size_t)M * N * (Ca >> 2)), 256, 0, STREAM>>>(gTmp, s.aGpre, s.aO, gGpreA, gOA, (size_t)M * N * Ca);
      CK(cudaMemsetAsync(gQkvA, 0, (size_t)M * N * 3 * Ca * 4, STREAM));
      BatchedAttnArgs aa{true, M, N, 4, 32, WK, d.wbias + wb * l, mp.atomPad, s.aQkv, lv(ap + ab + "proj_q_bias", l),
                         s.aO, s.aLse, aDelta, gOA, gQkvA};
      launchAttnBwd(aa, STREAM);
      vjpLinearBwd(gQkvA, lv(ap + ab + "proj_qkv/weight", l), gTmp, M * N, Ca, 3 * Ca, false, true);
      vjpLinearBwd(gGpreA, lv(ap + ab + "proj_g/weight", l), gTmp, M * N, Ca, Ca, true, true);
      vjpAdaLnBwdF4K<<<dim3(gridTT(N), M), 256, 0, STREAM>>>(
        gq, gTmp, s.a1Xh, s.a1Inv, s.condA, T + 1, 6 * Ca, 0, Ca, mp.atomRow, USE_JVP, USE_JVP ? ttAcc : nullptr, M, N, Ca, true);
      if (!USE_JVP) {
        vjpAdaCondBwdCsrK<<<dim3(blocks(Ca, 256), gridRowsY(T + 1), M), 256, 0, STREAM>>>(gCondA, gTmp, s.a1Xh, mp.rowAtomOff, mp.rowAtomIdx, T + 1, 6 * Ca, 0, Ca, N, Ca);
      }

      // 8. Conditioning backward (only when JVP=0!)
      if (!USE_JVP) {
        bwdLayerCond(gScn, gCondTok, T, cp, "s_coupling_cond_0", "s_coupling_cond_2", l, 2 * Dc + Dt, s.sCxh, s.sCinv);
        bwdLayerCond(gQc, gCond, T + 1, cp, "q_coupling_cond_0", "q_coupling_cond_2", l, 2 * Dc + Ca, s.qCxh, s.qCinv);
        bwdLayerCond(gCondT, gCondTok, T, tp, "cond_0", "cond_2", l, 6 * Dt, s.tNxh, s.tNinv);
        bwdLayerCond(gCondA, gCond, T + 1, ap, "cond_0", "cond_2", l, 6 * Ca, s.aNxh, s.aNinv);
      }
    }

    // ---------------- Backward: Single Conditioner (only when JVP=0!) ----------------
    if (!USE_JVP) {
      vjpCopyTokToCondBwdK<<<blocks((size_t)M * T * (Dt >> 2)), 256, 0, STREAM>>>(gCond, gCondTok, M, T, Dt);
      for (int i = 1; i >= 0; --i) {
        const std::string p = sc + "transitions_" + std::to_string(i) + "/";
        int Ii = (i == 0) ? I_sc0 : I_sc1;
        float* gH = ARENA.get((size_t)M * (T + 1) * Dt);
        vjpMaskRowsBwdWriteK<<<blocks((size_t)M * (T + 1) * (Dt >> 2)), 256, 0, STREAM>>>(gH, gCond, mp.realRow, M, T + 1, Dt, false);
        float* gM = ARENA.get((size_t)M * (T + 1) * Ii);
        float* gU = ARENA.get((size_t)M * (T + 1) * Ii);
        float* gV = ARENA.get((size_t)M * (T + 1) * Ii);
        vjpLinearBwd(gH, pv(p + "fc3/weight"), gM, M * (T + 1), Ii, Dt, false);
        vjpSwigluBwdF4K<<<blocks((size_t)M * (T + 1) * (Ii >> 2)), 256, 0, STREAM>>>(gM, scS.u[i], scS.v[i], gU, gV, (size_t)M * (T + 1) * Ii);
        vjpLinearBwd(gU, pv(p + "fc1/weight"), gCondTmp, M * (T + 1), Dt, Ii, false);
        vjpLinearBwd(gV, pv(p + "fc2/weight"), gCondTmp, M * (T + 1), Dt, Ii, true);
        vjpLnBwdF4K<<<(unsigned)((M * (T + 1) + 7) / 8), 256, 0, STREAM>>>(
          gCond, gCondTmp, scS.xhat[i], scS.inv[i], (size_t)M * (T + 1), Dt, pv(p + "norm/weight"), true);
      }
      float* gFr = ARENA.get((size_t)M * Dt);
      vjpColSumMaskedBwdK<<<dim3(blocks(Dt, 256), M), 256, 0, STREAM>>>(gFr, gCond, mp.realRow, T + 1, Dt, false);
      float* gFourN = ARENA.get((size_t)M * F);
      float* gFour = ARENA.get((size_t)M * F);
      vjpLinearBwd(gFr, pv(sc + "fourier_to_single/weight"), gFourN, M, F, Dt, false);
      vjpLnBwdF4K<<<(unsigned)((M + 7) / 8), 256, 0, STREAM>>>(gFour, gFourN, scS.fourXh, scS.fourInv, M, F, pv(sc + "norm_fourier/weight"), false);
      vjpFourierDotK<<<dim3(1, M), 256, 0, STREAM>>>(gFour, dFourRaw + F, F, ttAcc);
    }

    // ---------------- Backward: Input Embedders ----------------
    vjpLinearBwd(ga, pv("r_token_to_a/weight"), gTmp, M * T, 3, Dt, false);
    for (int p = 0; p < M; ++p)
      maskRowsK<<<blocks((size_t)T * 3), 256, 0, STREAM>>>(gTmp + (size_t)p * T * 3, gTmp + (size_t)p * T * 3, mp.tokPad, T, 3);
    float* gr = ARENA.get((size_t)M * N3);
    vjpGatherCsrBwdK<<<dim3(1, gridRowsY(N), M), 32, 0, STREAM>>>(gr, gTmp, mp.ctrTokOff, mp.ctrTokIdx, N, T, 3, false);
    vjpLinearBwd(gq, pv(af + "r_to_q_trans/weight"), gr, M * N, 3, Ca, true);
    vjpMaskScaleBwdK<<<dim3(gridTTF4(N3), M), 256, 0, STREAM>>>(gxDev, gr, xDev, mp.atomMask, (float)cInV, cInDot, N);

    // SYNC #2: Single batched D2H for gx and per-particle FP64 scalar buffers
    res.gx.resize((size_t)M * N3);
    std::vector<double> hIn((size_t)M * TT_SLOTS), hSk((size_t)M * TT_SLOTS), hOu((size_t)M * TT_SLOTS), hTt((size_t)M * TT_SLOTS);
    CK(cudaMemcpyAsync(res.gx.data(), gxDev, res.gx.size() * 4, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(hIn.data(), cInDot, hIn.size() * 8, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(hSk.data(), cSkipDot, hSk.size() * 8, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(hOu.data(), cOutDot, hOu.size() * 8, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(hTt.data(), ttAcc, hTt.size() * 8, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));

    res.gs.assign(M, 0.0);
    for (int p = 0; p < M; ++p) {
      double si = 0, ss = 0, so = 0, st = 0;
      for (int k = 0; k < TT_SLOTS; ++k) {
        size_t idx = (size_t)p * TT_SLOTS + k;
        si += hIn[idx]; ss += hSk[idx]; so += hOu[idx]; st += hTt[idx];
      }
      res.gs[p] = si * cInD + ss * cSkipD + so * cOutD + st * ttD;
    }
  } else {
    res.gx.assign((size_t)M * N3, 0.f);
    res.gs.assign(M, 0.0);
  }
  res.bytes = ARENA.high;
  return res;
}

}  // namespace be2vjp
