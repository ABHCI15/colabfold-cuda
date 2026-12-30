// vjp_attn.cuh - Header-only, atomic-free, recompute-P tiled FP32 attention fwd+bwd for BioEmu2 VJP.
// Zero O(K) SMEM, exact -INFINITY all-masked zero-output semantics, dead-key zero-writes, zero P/dl DRAM.
#pragma once
#include "../../af3/src/kshard.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace be2vjp {

__device__ __forceinline__ float fmaxNan(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

struct BatchedAttnArgs {
  bool window;
  int M, R, H, HD, K;
  const float* bias;    // window: [nWin, H, 32, 128]; full: [H, R, R]
  const int* live;      // [R]
  const float* qkv;     // [M, R, 3*D]
  const float* qBias;   // [D]
  float* out;           // [M, R, D]
  float2* lse;          // [M, R, H] -> (mx, invL); invL=0 if all masked
  float* delta;         // [M, R, H]
  const float* gy;      // [M, R, D]
  float* gqkv;          // [M, R, 3*D] (accumulated in bwdQK for Q, written ONCE in bwdKVK for K/V)
};

// -------------------- 1. Windowed Attention (H=4, HD=32, WQ=32, WK=128) --------------------
__global__ void __launch_bounds__(128)
winAttnFwdK(BatchedAttnArgs a)
#if LF_OWN(0)
{
  __shared__ float sK[128][33];
  __shared__ float sV[128][33];
  __shared__ float sQ[32][33];
  __shared__ float sP[4][128];
  const int win = (int)blockIdx.x, h = (int)blockIdx.y, p = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int D = a.H * 32;
  const int kBase = win * 32 - 48;
  const float* qkvP = a.qkv + (size_t)p * a.R * 3 * D;
  const float qb = a.qBias[h * 32 + lane];
  const float scale = rsqrtf(32.f);

#pragma unroll
  for (int it = 0; it < 32; ++it) {
    const int s = it * 4 + warp;
    const int k = kBase + s;
    const bool ok = (k >= 0 && k < a.R && a.live[k] != 0);
    sK[s][lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 32 + lane] : 0.f;
    sV[s][lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 32 + lane] : 0.f;
  }
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    const int i = win * 32 + qi;
    sQ[qi][lane] = (i < a.R) ? (qkvP[(size_t)i * 3 * D + h * 32 + lane] + qb) * scale : 0.f;
  }
  __syncthreads();

  const float* bBase = a.bias + ((size_t)win * a.H + h) * (32 * 128);
  for (int qi = warp; qi < 32; qi += 4) {
    const int i = win * 32 + qi;
    if (i >= a.R) continue;
    const float* bRow = bBase + qi * 128;
    float dp[4] = {0.f, 0.f, 0.f, 0.f};
    bool ok[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = kBase + j * 32 + lane;
      ok[j] = (k >= 0 && k < a.R && a.live[k] != 0);
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const float qv = sQ[qi][e];
#pragma unroll
      for (int j = 0; j < 4; ++j) dp[j] = fmaf(qv, sK[j * 32 + lane][e], dp[j]);
    }
    float l[4], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = j * 32 + lane;
      l[j] = ok[j] ? (dp[j] + bRow[s]) : -INFINITY;
      mx = fmaxNan(mx, l[j]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxNan(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      l[j] = (isnan(mx) || isnan(l[j])) ? NAN : ((l[j] == -INFINITY) ? 0.f : expf(l[j] - mx));
      sum += l[j];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = (sum == 0.f) ? 0.f : (1.f / sum);
#pragma unroll
    for (int j = 0; j < 4; ++j) sP[warp][j * 32 + lane] = l[j] * inv;
    if (lane == 0) a.lse[((size_t)p * a.R + i) * a.H + h] = make_float2(mx, inv);
    __syncwarp();
    float acc = 0.f;
    for (int s = 0; s < 128; ++s) {
      const float pv = sP[warp][s];
      if (pv != 0.f) acc = fmaf(pv, sV[s][lane], acc);
    }
    a.out[((size_t)p * a.R + i) * D + h * 32 + lane] = acc;
    __syncwarp();
  }
}
#else
;
#endif

__global__ void __launch_bounds__(128)
winAttnBwdQK(BatchedAttnArgs a)
#if LF_OWN(0)
{
  __shared__ float sK[128][33];
  __shared__ float sV[128][33];
  __shared__ float sQ[32][33];
  __shared__ float sG[32][33];
  __shared__ float sDL[4][128];
  const int win = (int)blockIdx.x, h = (int)blockIdx.y, p = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int D = a.H * 32;
  const int kBase = win * 32 - 48;
  const float* qkvP = a.qkv + (size_t)p * a.R * 3 * D;
  const float* gyP = a.gy + (size_t)p * a.R * D;
  float* gqkvP = a.gqkv + (size_t)p * a.R * 3 * D;
  const float qb = a.qBias[h * 32 + lane];
  const float scale = rsqrtf(32.f);

#pragma unroll
  for (int it = 0; it < 32; ++it) {
    const int s = it * 4 + warp;
    const int k = kBase + s;
    const bool ok = (k >= 0 && k < a.R && a.live[k] != 0);
    sK[s][lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 32 + lane] : 0.f;
    sV[s][lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 32 + lane] : 0.f;
  }
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    const int i = win * 32 + qi;
    sQ[qi][lane] = (i < a.R) ? (qkvP[(size_t)i * 3 * D + h * 32 + lane] + qb) * scale : 0.f;
    sG[qi][lane] = (i < a.R) ? gyP[(size_t)i * D + h * 32 + lane] : 0.f;
  }
  __syncthreads();

  const float* bBase = a.bias + ((size_t)win * a.H + h) * (32 * 128);
  for (int qi = warp; qi < 32; qi += 4) {
    const int i = win * 32 + qi;
    if (i >= a.R) continue;
    const float2 lse = a.lse[((size_t)p * a.R + i) * a.H + h];
    const float mx = lse.x, inv = lse.y;
    // Exact Delta = <g_i, o_i> (0 if all-masked since o_i = 0)
    float dot = sG[qi][lane] * a.out[((size_t)p * a.R + i) * D + h * 32 + lane];
#pragma unroll
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    if (lane == 0) a.delta[((size_t)p * a.R + i) * a.H + h] = dot;
    const float* bRow = bBase + qi * 128;
    float dp[4] = {0.f, 0.f, 0.f, 0.f}, gd[4] = {0.f, 0.f, 0.f, 0.f};
    bool ok[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = kBase + j * 32 + lane;
      ok[j] = (inv != 0.f && k >= 0 && k < a.R && a.live[k] != 0);
    }
    if (inv != 0.f) {
#pragma unroll
      for (int e = 0; e < 32; ++e) {
        const float qv = sQ[qi][e], gv = sG[qi][e];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int s = j * 32 + lane;
          dp[j] = fmaf(qv, sK[s][e], dp[j]);
          gd[j] = fmaf(gv, sV[s][e], gd[j]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = j * 32 + lane;
      float dl = 0.f;
      if (ok[j]) {
        dl = isnan(inv) ? NAN : (expf((dp[j] + bRow[s]) - mx) * inv * (gd[j] - dot) * scale);
      }
      sDL[warp][s] = dl;
    }
    __syncwarp();
    float gq = 0.f;
    for (int s = 0; s < 128; ++s) {
      const float dl = sDL[warp][s];
      if (dl != 0.f) gq = fmaf(dl, sK[s][lane], gq);
    }
    gqkvP[(size_t)i * 3 * D + h * 32 + lane] += gq;
    __syncwarp();
  }
}
#else
;
#endif

// Atomic-free KV backward: 1 CTA per (particle p, head h, kTile=32 keys).
__global__ void __launch_bounds__(128)
winAttnBwdKVK(BatchedAttnArgs a)
#if LF_OWN(0)
{
  __shared__ float sK[32][33];
  __shared__ float sV[32][33];
  __shared__ float sQ[32][33];
  __shared__ float sG[32][33];
  __shared__ float sP[32][33];
  __shared__ float sDL[32][33];
  __shared__ float2 sLse[32];
  __shared__ float sDel[32];
  const int kt = (int)blockIdx.x, h = (int)blockIdx.y, p = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int D = a.H * 32;
  const int k0 = kt * 32;
  const float* qkvP = a.qkv + (size_t)p * a.R * 3 * D;
  const float* gyP = a.gy + (size_t)p * a.R * D;
  float* gqkvP = a.gqkv + (size_t)p * a.R * 3 * D;
  const float qb = a.qBias[h * 32 + lane];
  const float scale = rsqrtf(32.f);

  // Load 32 keys K/V; remember live flags in smem? Simply zero K/V & write 0 for dead keys!
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int kl = it * 4 + warp;
    const int k = k0 + kl;
    const bool ok = (k < a.R && a.live[k] != 0);
    sK[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 32 + lane] : 0.f;
    sV[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 32 + lane] : 0.f;
  }
  __syncthreads();

  float gk[8] = {}, gv[8] = {};
  const int nWin = (a.R + 31) / 32;
  const int wLo = max(0, kt - 2);
  const int wHi = min(nWin - 1, kt + 2);
  for (int win = wLo; win <= wHi; ++win) {
    const int sBase = k0 - (win * 32 - 48);  // key k0+kl sits at slot sBase+kl in window win
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      const int i = win * 32 + qi;
      sQ[qi][lane] = (i < a.R) ? (qkvP[(size_t)i * 3 * D + h * 32 + lane] + qb) : 0.f;
      sG[qi][lane] = (i < a.R) ? gyP[(size_t)i * D + h * 32 + lane] : 0.f;
    }
    if (tid < 32) {
      const int i = win * 32 + tid;
      sLse[tid] = (i < a.R) ? a.lse[((size_t)p * a.R + i) * a.H + h] : make_float2(-INFINITY, 0.f);
      sDel[tid] = (i < a.R) ? a.delta[((size_t)p * a.R + i) * a.H + h] : 0.f;
    }
    __syncthreads();

    const float* bBase = a.bias + ((size_t)win * a.H + h) * (32 * 128);
    const int k = k0 + lane;
    const bool kOk = (k < a.R && a.live[k] != 0);
    const int s = sBase + lane;
    const bool sOk = (kOk && s >= 0 && s < 128);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      const int i = win * 32 + qi;
      float pv = 0.f, dl = 0.f;
      const float2 lse = sLse[qi];
      if (sOk && i < a.R && lse.y != 0.f) {
        float dp = 0.f, gd = 0.f;
#pragma unroll
        for (int e = 0; e < 32; ++e) {
          dp = fmaf(sQ[qi][e], sK[lane][e], dp);
          gd = fmaf(sG[qi][e], sV[lane][e], gd);
        }
        pv = isnan(lse.y) ? NAN : (expf((dp * scale + bBase[qi * 128 + s]) - lse.x) * lse.y);
        dl = pv * (gd - sDel[qi]) * scale;
      }
      sP[qi][lane] = pv;
      sDL[qi][lane] = dl;
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int kl = it * 4 + warp;
      float ak = 0.f, av = 0.f;
      for (int qi = 0; qi < 32; ++qi) {
        const float pv = sP[qi][kl], dl = sDL[qi][kl];
        if (pv != 0.f) av = fmaf(pv, sG[qi][lane], av);
        if (dl != 0.f) ak = fmaf(dl, sQ[qi][lane], ak);
      }
      gk[it] += ak;
      gv[it] += av;
    }
    __syncthreads();
  }

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int kl = it * 4 + warp;
    const int k = k0 + kl;
    if (k < a.R) {
      const bool ok = (a.live[k] != 0);
      gqkvP[(size_t)k * 3 * D + D + h * 32 + lane] = ok ? gk[it] : 0.f;
      gqkvP[(size_t)k * 3 * D + 2 * D + h * 32 + lane] = ok ? gv[it] : 0.f;
    }
  }
}
#else
;
#endif

// -------------------- 2. Full Token Attention (H=16, HD=48, O(1)-in-K SMEM) --------------------
__global__ void __launch_bounds__(128)
tokAttnFwdK(BatchedAttnArgs a)
#if LF_OWN(0)
{
  __shared__ float sK[32][49];
  __shared__ float sV[32][49];
  __shared__ float sQ[32][49];
  __shared__ float sP[32][33];
  __shared__ float sO[32][48];
  __shared__ float sMx[32];
  __shared__ float sSum[32];
  const int qt = (int)blockIdx.x, h = (int)blockIdx.y, p = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int D = a.H * 48;
  const int q0 = qt * 32;
  const float* qkvP = a.qkv + (size_t)p * a.R * 3 * D;
  const float scale = rsqrtf(48.f);

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    const int i = q0 + qi;
    if (i < a.R) {
      sQ[qi][lane] = (qkvP[(size_t)i * 3 * D + h * 48 + lane] + a.qBias[h * 48 + lane]) * scale;
      if (lane < 16) sQ[qi][32 + lane] = (qkvP[(size_t)i * 3 * D + h * 48 + 32 + lane] + a.qBias[h * 48 + 32 + lane]) * scale;
    } else {
      sQ[qi][lane] = 0.f;
      if (lane < 16) sQ[qi][32 + lane] = 0.f;
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    if (lane == 0) { sMx[qi] = -INFINITY; sSum[qi] = 0.f; }
    sO[qi][lane] = 0.f;
    if (lane < 16) sO[qi][32 + lane] = 0.f;
  }

  const float* bHead = a.bias + (size_t)h * a.R * a.R;
  for (int k0 = 0; k0 < a.R; k0 += 32) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int kl = it * 4 + warp;
      const int k = k0 + kl;
      const bool ok = (k < a.R && a.live[k] != 0);
      sK[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 48 + lane] : 0.f;
      sV[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 48 + lane] : 0.f;
      if (lane < 16) {
        sK[kl][32 + lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 48 + 32 + lane] : 0.f;
        sV[kl][32 + lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 48 + 32 + lane] : 0.f;
      }
    }
    __syncthreads();

    const int k = k0 + lane;
    const bool kOk = (k < a.R && a.live[k] != 0);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      const int i = q0 + qi;
      float l = -INFINITY;
      if (kOk && i < a.R) {
        float dp = 0.f;
#pragma unroll
        for (int e = 0; e < 48; ++e) dp = fmaf(sQ[qi][e], sK[lane][e], dp);
        l = dp + bHead[(size_t)i * a.R + k];
      }
      float tm = l;
#pragma unroll
      for (int o = 16; o; o >>= 1) tm = fmaxNan(tm, __shfl_xor_sync(0xffffffffu, tm, o));
      // Only lane 0 reads and updates this shared cell. Exchange its value
      // through registers so the later store needs no warp memory barrier.
      const float mxi = __shfl_sync(0xffffffffu, lane == 0 ? sMx[qi] : 0.f, 0);
      const float newMx = fmaxNan(mxi, tm);
      if (isnan(newMx) || newMx > -INFINITY) {
        const float corr = isnan(newMx) ? NAN : ((mxi == -INFINITY) ? 0.f : expf(mxi - newMx));
        const float pv = (isnan(newMx) || isnan(l)) ? NAN : ((l == -INFINITY) ? 0.f : expf(l - newMx));
        float psum = pv;
#pragma unroll
        for (int o = 16; o; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
        sP[qi][lane] = pv;
        if (lane == 0) { sMx[qi] = newMx; sSum[qi] = sSum[qi] * corr + psum; }
        sO[qi][lane] *= corr;
        if (lane < 16) sO[qi][32 + lane] *= corr;
      } else {
        sP[qi][lane] = 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      float a0 = 0.f, a1 = 0.f;
      for (int kl = 0; kl < 32; ++kl) {
        const float pv = sP[qi][kl];
        if (pv != 0.f) {
          a0 = fmaf(pv, sV[kl][lane], a0);
          if (lane < 16) a1 = fmaf(pv, sV[kl][32 + lane], a1);
        }
      }
      sO[qi][lane] += a0;
      if (lane < 16) sO[qi][32 + lane] += a1;
    }
    __syncthreads();
  }

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    const int i = q0 + qi;
    if (i < a.R) {
      const float sm = sSum[qi];
      const float inv = (sm == 0.f) ? 0.f : (1.f / sm);
      a.out[((size_t)p * a.R + i) * D + h * 48 + lane] = sO[qi][lane] * inv;
      if (lane < 16) a.out[((size_t)p * a.R + i) * D + h * 48 + 32 + lane] = sO[qi][32 + lane] * inv;
      if (lane == 0) a.lse[((size_t)p * a.R + i) * a.H + h] = make_float2(sMx[qi], inv);
    }
  }
}
#else
;
#endif

__global__ void __launch_bounds__(128)
tokAttnBwdQK(BatchedAttnArgs a)
#if LF_OWN(0)
{
  __shared__ float sK[32][49];
  __shared__ float sV[32][49];
  __shared__ float sQ[32][49];
  __shared__ float sG[32][49];
  __shared__ float sDL[32][33];
  __shared__ float2 sLse[32];
  __shared__ float sDel[32];
  const int qt = (int)blockIdx.x, h = (int)blockIdx.y, p = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int D = a.H * 48;
  const int q0 = qt * 32;
  const float* qkvP = a.qkv + (size_t)p * a.R * 3 * D;
  const float* gyP = a.gy + (size_t)p * a.R * D;
  float* gqkvP = a.gqkv + (size_t)p * a.R * 3 * D;
  const float scale = rsqrtf(48.f);

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    const int i = q0 + qi;
    if (i < a.R) {
      const float g0 = gyP[(size_t)i * D + h * 48 + lane];
      const float o0 = a.out[((size_t)p * a.R + i) * D + h * 48 + lane];
      float d = g0 * o0;
      sQ[qi][lane] = (qkvP[(size_t)i * 3 * D + h * 48 + lane] + a.qBias[h * 48 + lane]) * scale;
      sG[qi][lane] = g0;
      if (lane < 16) {
        const float g1 = gyP[(size_t)i * D + h * 48 + 32 + lane];
        const float o1 = a.out[((size_t)p * a.R + i) * D + h * 48 + 32 + lane];
        d = fmaf(g1, o1, d);
        sQ[qi][32 + lane] = (qkvP[(size_t)i * 3 * D + h * 48 + 32 + lane] + a.qBias[h * 48 + 32 + lane]) * scale;
        sG[qi][32 + lane] = g1;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      if (lane == 0) {
        sDel[qi] = d;
        sLse[qi] = a.lse[((size_t)p * a.R + i) * a.H + h];
        a.delta[((size_t)p * a.R + i) * a.H + h] = d;
      }
    } else {
      sQ[qi][lane] = 0.f; sG[qi][lane] = 0.f;
      if (lane < 16) { sQ[qi][32 + lane] = 0.f; sG[qi][32 + lane] = 0.f; }
      if (lane == 0) { sDel[qi] = 0.f; sLse[qi] = make_float2(-INFINITY, 0.f); }
    }
  }
  __syncthreads();

  __shared__ float sGQ[32][48];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    sGQ[qi][lane] = 0.f;
    if (lane < 16) sGQ[qi][32 + lane] = 0.f;
  }
  const float* bHead = a.bias + (size_t)h * a.R * a.R;
  for (int k0 = 0; k0 < a.R; k0 += 32) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int kl = it * 4 + warp;
      const int k = k0 + kl;
      const bool ok = (k < a.R && a.live[k] != 0);
      sK[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 48 + lane] : 0.f;
      sV[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 48 + lane] : 0.f;
      if (lane < 16) {
        sK[kl][32 + lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 48 + 32 + lane] : 0.f;
        sV[kl][32 + lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 48 + 32 + lane] : 0.f;
      }
    }
    __syncthreads();

    const int k = k0 + lane;
    const bool kOk = (k < a.R && a.live[k] != 0);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      const int i = q0 + qi;
      const float2 lse = sLse[qi];
      float dl = 0.f;
      if (kOk && i < a.R && lse.y != 0.f) {
        float dp = 0.f, gd = 0.f;
#pragma unroll
        for (int e = 0; e < 48; ++e) {
          dp = fmaf(sQ[qi][e], sK[lane][e], dp);
          gd = fmaf(sG[qi][e], sV[lane][e], gd);
        }
        const float pv = isnan(lse.y) ? NAN : (expf((dp + bHead[(size_t)i * a.R + k]) - lse.x) * lse.y);
        dl = pv * (gd - sDel[qi]) * scale;
      }
      sDL[qi][lane] = dl;
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      float a0 = 0.f, a1 = 0.f;
      for (int kl = 0; kl < 32; ++kl) {
        const float dl = sDL[qi][kl];
        if (dl != 0.f) {
          a0 = fmaf(dl, sK[kl][lane], a0);
          if (lane < 16) a1 = fmaf(dl, sK[kl][32 + lane], a1);
        }
      }
      sGQ[qi][lane] += a0;
      if (lane < 16) sGQ[qi][32 + lane] += a1;
    }
    __syncthreads();
  }

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int qi = it * 4 + warp;
    const int i = q0 + qi;
    if (i < a.R) {
      gqkvP[(size_t)i * 3 * D + h * 48 + lane] += sGQ[qi][lane];
      if (lane < 16) gqkvP[(size_t)i * 3 * D + h * 48 + 32 + lane] += sGQ[qi][32 + lane];
    }
  }
}
#else
;
#endif

__global__ void __launch_bounds__(128)
tokAttnBwdKVK(BatchedAttnArgs a)
#if LF_OWN(0)
{
  __shared__ float sK[32][49];
  __shared__ float sV[32][49];
  __shared__ float sQ[32][49];
  __shared__ float sG[32][49];
  __shared__ float sP[32][33];
  __shared__ float sDL[32][33];
  __shared__ float2 sLse[32];
  __shared__ float sDel[32];
  const int kt = (int)blockIdx.x, h = (int)blockIdx.y, p = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int D = a.H * 48;
  const int k0 = kt * 32;
  const float* qkvP = a.qkv + (size_t)p * a.R * 3 * D;
  const float* gyP = a.gy + (size_t)p * a.R * D;
  float* gqkvP = a.gqkv + (size_t)p * a.R * 3 * D;
  const float scale = rsqrtf(48.f);

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int kl = it * 4 + warp;
    const int k = k0 + kl;
    const bool ok = (k < a.R && a.live[k] != 0);
    sK[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 48 + lane] : 0.f;
    sV[kl][lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 48 + lane] : 0.f;
    if (lane < 16) {
      sK[kl][32 + lane] = ok ? qkvP[(size_t)k * 3 * D + D + h * 48 + 32 + lane] : 0.f;
      sV[kl][32 + lane] = ok ? qkvP[(size_t)k * 3 * D + 2 * D + h * 48 + 32 + lane] : 0.f;
    }
  }
  __syncthreads();

  float gk0[8] = {}, gk1[8] = {}, gv0[8] = {}, gv1[8] = {};
  const float* bHead = a.bias + (size_t)h * a.R * a.R;
  const int kLane = k0 + lane;
  const bool kOk = (kLane < a.R && a.live[kLane] != 0);

  for (int q0 = 0; q0 < a.R; q0 += 32) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      const int i = q0 + qi;
      if (i < a.R) {
        sQ[qi][lane] = qkvP[(size_t)i * 3 * D + h * 48 + lane] + a.qBias[h * 48 + lane];
        sG[qi][lane] = gyP[(size_t)i * D + h * 48 + lane];
        if (lane < 16) {
          sQ[qi][32 + lane] = qkvP[(size_t)i * 3 * D + h * 48 + 32 + lane] + a.qBias[h * 48 + 32 + lane];
          sG[qi][32 + lane] = gyP[(size_t)i * D + h * 48 + 32 + lane];
        }
      } else {
        sQ[qi][lane] = 0.f; sG[qi][lane] = 0.f;
        if (lane < 16) { sQ[qi][32 + lane] = 0.f; sG[qi][32 + lane] = 0.f; }
      }
    }
    if (tid < 32) {
      const int i = q0 + tid;
      sLse[tid] = (i < a.R) ? a.lse[((size_t)p * a.R + i) * a.H + h] : make_float2(-INFINITY, 0.f);
      sDel[tid] = (i < a.R) ? a.delta[((size_t)p * a.R + i) * a.H + h] : 0.f;
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qi = it * 4 + warp;
      const int i = q0 + qi;
      const float2 lse = sLse[qi];
      float pv = 0.f, dl = 0.f;
      if (kOk && i < a.R && lse.y != 0.f) {
        float dp = 0.f, gd = 0.f;
#pragma unroll
        for (int e = 0; e < 48; ++e) {
          dp = fmaf(sQ[qi][e], sK[lane][e], dp);
          gd = fmaf(sG[qi][e], sV[lane][e], gd);
        }
        pv = isnan(lse.y) ? NAN : (expf((dp * scale + bHead[(size_t)i * a.R + kLane]) - lse.x) * lse.y);
        dl = pv * (gd - sDel[qi]) * scale;
      }
      sP[qi][lane] = pv;
      sDL[qi][lane] = dl;
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int kl = it * 4 + warp;
      float ak0 = 0.f, ak1 = 0.f, av0 = 0.f, av1 = 0.f;
      for (int qi = 0; qi < 32; ++qi) {
        const float pv = sP[qi][kl], dl = sDL[qi][kl];
        if (pv != 0.f) {
          av0 = fmaf(pv, sG[qi][lane], av0);
          if (lane < 16) av1 = fmaf(pv, sG[qi][32 + lane], av1);
        }
        if (dl != 0.f) {
          ak0 = fmaf(dl, sQ[qi][lane], ak0);
          if (lane < 16) ak1 = fmaf(dl, sQ[qi][32 + lane], ak1);
        }
      }
      gk0[it] += ak0; gk1[it] += ak1;
      gv0[it] += av0; gv1[it] += av1;
    }
    __syncthreads();
  }

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int kl = it * 4 + warp;
    const int k = k0 + kl;
    if (k < a.R) {
      const bool ok = (a.live[k] != 0);
      gqkvP[(size_t)k * 3 * D + D + h * 48 + lane] = ok ? gk0[it] : 0.f;
      gqkvP[(size_t)k * 3 * D + 2 * D + h * 48 + lane] = ok ? gv0[it] : 0.f;
      if (lane < 16) {
        gqkvP[(size_t)k * 3 * D + D + h * 48 + 32 + lane] = ok ? gk1[it] : 0.f;
        gqkvP[(size_t)k * 3 * D + 2 * D + h * 48 + 32 + lane] = ok ? gv1[it] : 0.f;
      }
    }
  }
}
#else
;
#endif

inline void launchAttnFwd(const BatchedAttnArgs& a, cudaStream_t s) {
  dim3 g((a.R + 31) / 32, a.H, a.M);
  if (a.window) winAttnFwdK<<<g, 128, 0, s>>>(a);
  else          tokAttnFwdK<<<g, 128, 0, s>>>(a);
}
inline void launchAttnBwd(const BatchedAttnArgs& a, cudaStream_t s) {
  dim3 g((a.R + 31) / 32, a.H, a.M);
  if (a.window) {
    winAttnBwdQK<<<g, 128, 0, s>>>(a);
    winAttnBwdKVK<<<g, 128, 0, s>>>(a);
  } else {
    tokAttnBwdQK<<<g, 128, 0, s>>>(a);
    tokAttnBwdKVK<<<g, 128, 0, s>>>(a);
  }
}

}  // namespace be2vjp
