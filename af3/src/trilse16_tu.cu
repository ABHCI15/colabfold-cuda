// trilse16_tu.cu - Bitter-Lesson-evolved Zero-Sort 4-Warp LSE Key-Box Exact-Key Triangle
// Attention for Volta sm_70 (CuBeans2).
//
// Formal spec: af3/src/bean/trilse16.bean
//
// 4-kernel decoupled pipeline (0 B stack / 0 B spills across sm_70..90 under -O1 and -O3):
//   1. prepBiasLse16K   : exact 16x16 log2(mean(2^B)) per (head, qw16, kb16) + NaN detection
//   2. prepQKBox16K     : vectorized single-pass Q_mean16, K_mid16, K_half16 + Q/K/V NaN check
//   3. selectTriLse16TCK: 2-pass online LSE selector on Volta m8n8k4 Tensor Cores (4 KB SMEM,
//                         0 sorting) emitting uint64_t[4] per (rowPair, head, qb64), with
//                         own-row, diagonal, tail, chainFloor, and row-isolated poison pinning
//   4. triLse16AttnK    : exact TriNative32 Volta m8n8k4 RR=2 QB=64 BK=16 attention iterating
//                         only over kept bitmask tiles (128 regs, 12.8 KB SMEM, 4 CTAs/SM)
#include "trilse16.h"

#if LF_TRILSE16

#include <cmath>
#include <cstdint>
#include <cstring>

namespace trilse16 {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
static constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float expSafe(float v, float mx) {
  return (mx == -INFINITY && v == -INFINITY) ? 0.f : exp2f(v - mx);
}

__device__ __forceinline__ int kOff32(int k, int col) {
  return k * D_HEAD + (((col >> 3) ^ (k & 3)) << 3) + (col & 7);
}

__device__ __forceinline__ int vtOff32(int d, int k) {
  return d * BK + ((k & 12) ^ ((d & 3) << 2)) + (k & 3);
}

__device__ __forceinline__ void nativeD8Step32(
    const uint32_t qma[8][2],
    const half* __restrict__ sK,
    const half* __restrict__ sVT,
    const half* __restrict__ sB_tile,
    int curVk, int lane, bool firstTile,
    float& mx0, float& mx1, float& sOwn0, float& sOwn1,
    float o8[2][8]) {
  const int mrb  = (lane >> 2) & 1;
  const int hi   = lane >> 4;
  const int pr0  = 8 * mrb + (lane & 1) + 4 * hi;
  const int pr2  = pr0 + 2;
  const int c0   = 8 * ((lane >> 3) & 1) + (lane & 2);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * hi;
  const bool odd2 = (lane & 2) != 0;
  const bool bit3 = ((lane >> 3) & 1) != 0;

  float d8[8];
  const half* br0 = sB_tile + pr0 * BK;
  const half* br2 = sB_tile + pr2 * BK;
  d8[0] = __half2float(br0[c0 + 0]); d8[1] = __half2float(br0[c0 + 1]);
  d8[2] = __half2float(br2[c0 + 0]); d8[3] = __half2float(br2[c0 + 1]);
  d8[4] = __half2float(br0[c0 + 4]); d8[5] = __half2float(br0[c0 + 5]);
  d8[6] = __half2float(br2[c0 + 4]); d8[7] = __half2float(br2[c0 + 5]);

#pragma unroll
  for (int k4 = 0; k4 < 8; ++k4) {
    uint2 bb = *reinterpret_cast<const uint2*>(sK + kOff32(bcol, 4 * k4));
    mmaM8N8K4(d8, qma[k4][0], qma[k4][1], bb.x, bb.y);
  }
  if (curVk < BK) {
    if (c0     >= curVk) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (c0 + 1 >= curVk) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (c0 + 4 >= curVk) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (c0 + 5 >= curVk) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
  }

  float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
  float t1 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
  bool doFull = firstTile;
  if (!firstTile) {
    bool over = !(t0 <= mx0 + 8.f) || !(t1 <= mx1 + 8.f);
    doFull = __any_sync(0xffffffffu, over);
  }
  if (doFull) {
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 8));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 8));
    float n0 = fmaxf(mx0, t0);
    if (n0 > mx0) {
      float f0 = (mx0 == -INFINITY) ? 0.f : exp2f(mx0 - n0);
      mx0 = n0; sOwn0 *= f0;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        o8[e][0] *= f0; o8[e][1] *= f0; o8[e][4] *= f0; o8[e][5] *= f0;
      }
    }
    float n1 = fmaxf(mx1, t1);
    if (n1 > mx1) {
      float f2 = (mx1 == -INFINITY) ? 0.f : exp2f(mx1 - n1);
      mx1 = n1; sOwn1 *= f2;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        o8[e][2] *= f2; o8[e][3] *= f2; o8[e][6] *= f2; o8[e][7] *= f2;
      }
    }
  }

  float p0 = expSafe(d8[0], mx0), p1 = expSafe(d8[1], mx0);
  float p2 = expSafe(d8[2], mx1), p3 = expSafe(d8[3], mx1);
  float p4 = expSafe(d8[4], mx0), p5 = expSafe(d8[5], mx0);
  float p6 = expSafe(d8[6], mx1), p7 = expSafe(d8[7], mx1);
  sOwn0 += (p0 + p1) + (p4 + p5);
  sOwn1 += (p2 + p3) + (p6 + p7);

  uint32_t u0 = pack2(p0, p1), u1 = pack2(p2, p3);
  uint32_t u2 = pack2(p4, p5), u3 = pack2(p6, p7);
  uint32_t s_u0 = __shfl_xor_sync(0xffffffffu, u0, 2), s_u1 = __shfl_xor_sync(0xffffffffu, u1, 2);
  uint32_t s_u2 = __shfl_xor_sync(0xffffffffu, u2, 2), s_u3 = __shfl_xor_sync(0xffffffffu, u3, 2);
  uint32_t a0_lo = odd2 ? s_u1 : u0, a0_hi = odd2 ? u1 : s_u0;
  uint32_t a1_lo = odd2 ? s_u3 : u2, a1_hi = odd2 ? u3 : s_u2;
  uint32_t x0_lo = __shfl_xor_sync(0xffffffffu, a0_lo, 8), x0_hi = __shfl_xor_sync(0xffffffffu, a0_hi, 8);
  uint32_t x1_lo = __shfl_xor_sync(0xffffffffu, a1_lo, 8), x1_hi = __shfl_xor_sync(0xffffffffu, a1_hi, 8);

  uint32_t A0, A1;
  A0 = bit3 ? x0_lo : a0_lo; A1 = bit3 ? x0_hi : a0_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 0)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 0)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
  A0 = bit3 ? x1_lo : a1_lo; A1 = bit3 ? x1_hi : a1_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 4)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 4)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
  A0 = bit3 ? a0_lo : x0_lo; A1 = bit3 ? a0_hi : x0_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 8)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 8)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
  A0 = bit3 ? a1_lo : x1_lo; A1 = bit3 ? a1_hi : x1_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 12)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 12)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
}
#endif

// Kernel 1: Exact 16x16 bias summary wLse*B_lse + wMean*B_mean + wStd*B_std per (head, qw, kb)
// with NaN/+Inf detection. When wMean==0 && wStd==0, reduces to exact #1591 B_lse.
__global__ void __launch_bounds__(256, 4) prepBiasLse16K(
    const half* __restrict__ bias, int biasStride,
    float* __restrict__ bLse,
#if LF_TRICENT16
    half* __restrict__ bCent,
    float cBlse, float cBmean, float cBstd, float cBmax, float cLogk, float cBias, float invCTau,
#endif
#if LF_TRICENT16_CAP
    float wLse2, float wQmax, float wKmax,
#endif
    int n, int heads, int nk,
    float wLse, float wMean, float wStd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int kb = blockIdx.x, qw = blockIdx.y, h = blockIdx.z;
  if (kb >= nk || qw >= nk || h >= heads) return;
  const int tid = threadIdx.x;
  const int qr = tid >> 4, kc = tid & 15;
  const int q = qw * BK + qr, k = kb * BK + kc;
  const bool ok = (q < n) && (k < n);
  const float v = ok ? __half2float(bias[((size_t)h * (size_t)n + (size_t)q) * (size_t)biasStride + (size_t)k]) : -INFINITY;
  // Treat NaN and +Inf as non-finite poison (while -Inf is a valid attention mask value).
  const bool bad = ok && (isnan(v) || (isinf(v) && v > 0.f));
  const bool fin = ok && isfinite(v);
#if LF_TRICENT16_CAP
  const float vc = fin ? fminf(fmaxf(v, -60.f), 60.f) : 0.f;
#else
  const float vc = fin ? v : 0.f;
#endif

  float mx = v;
  float bs = vc;
  float bq = vc * vc;
  int bc = fin ? 1 : 0;
#if LF_TRICENT16_CAP
  float rSum = vc;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) rSum += __shfl_xor_sync(0xffffffffu, rSum, off);
  __shared__ float sRowSum[16];
  __shared__ float sColSum[16];
  if (kc == 0) sRowSum[qr] = rSum;
  if (tid < 16) sColSum[tid] = 0.f;
#endif
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    bs += __shfl_xor_sync(0xffffffffu, bs, off);
    bq += __shfl_xor_sync(0xffffffffu, bq, off);
    bc += __shfl_xor_sync(0xffffffffu, bc, off);
  }
  const int anyBad = __any_sync(0xffffffffu, bad);

  __shared__ float sMax[8];
  __shared__ float sSum[8];
  __shared__ float sBMean[8];
  __shared__ float sBSq[8];
  __shared__ int sBCnt[8];
  __shared__ int sBad;
  if (tid == 0) sBad = 0;
  __syncthreads();
#if LF_TRICENT16_CAP
  if (fin) atomicAdd(&sColSum[kc], vc);
#endif
  if ((tid & 31) == 0) {
    const int w = tid >> 5;
    sMax[w] = mx;
    sBMean[w] = bs;
    sBSq[w] = bq;
    sBCnt[w] = bc;
    if (anyBad) atomicOr(&sBad, 1);
  }
  __syncthreads();

  float bMax = sMax[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) bMax = fmaxf(bMax, sMax[i]);

  float ex = (ok && bMax > -1e30f && isfinite(v)) ? exp2f(fmaxf(v - bMax, -80.f)) : 0.f;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ex += __shfl_xor_sync(0xffffffffu, ex, off);
  if ((tid & 31) == 0) sSum[tid >> 5] = ex;
  __syncthreads();

  if (tid == 0) {
    float outVal;
#if LF_TRICENT16
    half outCent = __float2half(-INFINITY);
#endif
    if (sBad) {
      outVal = NAN;
    } else {
      float sum = 0.f, tBs = 0.f, tBq = 0.f;
      int tBc = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) { sum += sSum[i]; tBs += sBMean[i]; tBq += sBSq[i]; tBc += sBCnt[i]; }
      const int qCnt = min(BK, n - qw * BK);
      const int kCnt = min(BK, n - kb * BK);
      const float cnt = (float)max(1, qCnt * kCnt);
      const float lseVal = (sum > 0.f) ? (bMax + log2f(sum / cnt)) : -1e9f;
      const float fcnt = (float)max(1, tBc);
      const float bMean = (tBc > 0) ? (tBs / fcnt) : -1e9f;
      const float bVar = (tBc > 0) ? fmaxf(tBq / fcnt - bMean * bMean, 0.f) : 0.f;
      const float bStd = sqrtf(bVar);
#if LF_TRICENT16_CAP
      if (sum > 0.f) {
        const float lse2Val = bMax + 2.f * log2f(sum / cnt);
        float qMaxB = -1e9f, kMaxB = -1e9f;
        const float invK = 1.f / (float)max(1, kCnt);
        const float invQ = 1.f / (float)max(1, qCnt);
        for (int i = 0; i < qCnt; ++i) qMaxB = fmaxf(qMaxB, sRowSum[i] * invK);
        for (int i = 0; i < kCnt; ++i) kMaxB = fmaxf(kMaxB, sColSum[i] * invQ);
        outVal = wLse * lseVal + wLse2 * lse2Val + wMean * bMean + wStd * bStd + wQmax * qMaxB + wKmax * kMaxB;
      } else {
        outVal = -1e9f;
      }
#else
      if (wMean == 0.f && wStd == 0.f) {
        outVal = wLse * lseVal;
      } else {
        outVal = (sum > 0.f) ? (wLse * lseVal + wMean * bMean + wStd * bStd) : -1e9f;
      }
#endif
#if LF_TRICENT16
      if (sum > 0.f) {
        const float bc = (cBlse * lseVal + cBmean * bMean + cBstd * bStd +
                          cBmax * bMax + cLogk * log2f((float)max(1, kCnt)) + cBias) * invCTau;
        // A finite FP32 score can overflow half. The selector treats a NaN
        // in bLse as a request to keep all keys for this query block.
        outCent = __float2half_rn(bc);
        if ((__half_as_ushort(outCent) & 0x7c00u) == 0x7c00u) {
          outVal = NAN;
          outCent = __float2half(-INFINITY);
        }
      }
#endif
    }
    const size_t bIdx = ((size_t)h * (size_t)nk + (size_t)qw) * (size_t)nk + (size_t)kb;
    bLse[bIdx] = outVal;
#if LF_TRICENT16
    bCent[bIdx] = outCent;
#endif
  }
#endif
}

// Kernel 2: Vectorized single-pass Q_mean16, K_mid16, K_half16 + full Q/K/V non-finite check.
// 4 threads per (row, head, tile), 8 dims per thread via uint4 loads.
#if LF_TRICENT16_CAP
__global__ void __launch_bounds__(256, 2) prepQKBox16K(
#elif LF_TRICENT16
__global__ void __launch_bounds__(256, 3) prepQKBox16K(
#else
__global__ void __launch_bounds__(256, 4) prepQKBox16K(
#endif
    const half* __restrict__ qkvg, const float* __restrict__ qBias,
    half* __restrict__ qMean, half* __restrict__ kMid, half* __restrict__ kHalf,
#if LF_TRICENT16
    half* __restrict__ kCent, half* __restrict__ vMean,
    float cKmScaled, float cKmidScaled,
#endif
#if LF_TRICENT16_CAP
    half* __restrict__ qAbs,
    float wKmSel, float wKmidSel, float wKhalfSel, float wQmaxhSel,
#endif
    unsigned* __restrict__ rowBad,
    int n, int heads, int rows, int nk, float scale2, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const size_t tileId = (size_t)blockIdx.x * (size_t)(blockDim.x >> 2) + (size_t)(threadIdx.x >> 2);
  const int dGrp = (threadIdx.x & 3) * 8;
  const size_t totalTiles = (size_t)rows * (size_t)heads * (size_t)nk;
  if (tileId >= totalTiles) return;

  const int kb = (int)(tileId % (size_t)nk);
  const size_t rh = tileId / (size_t)nk;
  const int row = (int)(rh / (size_t)heads);
  const int h   = (int)(rh - (size_t)row * (size_t)heads);

  const size_t WD = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * WD;
  const half* rowPtr = qkvg + (size_t)row * (size_t)n * W4 + (size_t)h * (size_t)D_HEAD + dGrp;
  const float* qbPtr = qBias ? (qBias + (size_t)h * (size_t)D_HEAD + dGrp) : nullptr;
  const int t0 = kb * BK;
  const int tEnd = min(t0 + BK, n);
  const float invCnt = scale2 / (float)max(1, tEnd - t0);
#if LF_TRICENT16
  const float invN = 1.f / (float)max(1, tEnd - t0);
#endif

  float qSum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if LF_TRICENT16
  float kSum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float vSum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif
#if LF_TRICENT16_CAP
  float qAbsMx[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif
  float kMn[8]  = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  float kMx[8]  = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  bool bad = false;

  for (int t = t0; t < tEnd; ++t) {
    const half* qp = rowPtr + (size_t)t * W4;
    uint4 qv = *reinterpret_cast<const uint4*>(qp);
    uint4 kv = *reinterpret_cast<const uint4*>(qp + WD);
    uint4 vv = *reinterpret_cast<const uint4*>(qp + 2u * WD);
    alignas(16) half qh[8], kh[8], vh[8];
    memcpy(qh, &qv, 16);
    memcpy(kh, &kv, 16);
    memcpy(vh, &vv, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float fq = __half2float(qh[i]);
      if (qbPtr) fq += qbPtr[i];
      float fk = __half2float(kh[i]);
      float fv = __half2float(vh[i]);
      if (!isfinite(fq) || !isfinite(fk) || !isfinite(fv)) bad = true;
      qSum[i] += fq;
#if LF_TRICENT16_CAP
      qAbsMx[i] = fmaxf(qAbsMx[i], fabsf(fq));
#endif
#if LF_TRICENT16
      kSum[i] += fk;
      vSum[i] += fv;
#endif
      kMn[i] = fminf(kMn[i], fk);
      kMx[i] = fmaxf(kMx[i], fk);
    }
  }

  alignas(16) half oQ[8], oM[8], oH[8];
#if LF_TRICENT16
  alignas(16) half oKC[8], oVM[8];
#endif
#if LF_TRICENT16_CAP
  alignas(16) half oQA[8];
#endif
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float qm = qSum[i] * invCnt;
    const float km = 0.5f * (kMx[i] + kMn[i]);
#if LF_TRICENT16_CAP
    const float kMeanF = kSum[i] * invN;
    const float kh = 0.5f * (kMx[i] - kMn[i]);
    oQ[i]  = __float2half_rn(qm);
    oM[i]  = __float2half_rn(kMeanF * wKmSel + km * wKmidSel);
    oH[i]  = __float2half_rn(kh);
    oQA[i] = __float2half_rn(fabsf(qm) * wKhalfSel + qAbsMx[i] * scale2 * wQmaxhSel);
    if (!isfinite(__half2float(oQ[i])) || !isfinite(__half2float(oM[i])) ||
        !isfinite(__half2float(oH[i])) || !isfinite(__half2float(oQA[i]))) {
      bad = true;
    }
#else
    const float kh = 0.5f * (kMx[i] - kMn[i]) * alpha;
    oQ[i] = __float2half_rn(qm);
    oM[i] = __float2half_rn(km);
    oH[i] = __float2half_rn(kh);
    if (!isfinite(__half2float(oQ[i])) || !isfinite(__half2float(oM[i])) || !isfinite(__half2float(oH[i]))) {
      bad = true;
    }
#endif
#if LF_TRICENT16
    const float kc = (kSum[i] * invN) * cKmScaled + km * cKmidScaled;
    const float vm = vSum[i] * invN;
    oKC[i] = __float2half_rn(kc);
    oVM[i] = __float2half_rn(vm);
    if ((__half_as_ushort(oKC[i]) & 0x7c00u) == 0x7c00u ||
        (__half_as_ushort(oVM[i]) & 0x7c00u) == 0x7c00u) bad = true;
#endif
  }
  // Different heads and key tiles can flag the same row concurrently.
  if (bad) atomicOr(rowBad + row, 1u);
  const size_t outOff = (rh * (size_t)nk + (size_t)kb) * (size_t)D_HEAD + (size_t)dGrp;
  *reinterpret_cast<uint4*>(qMean + outOff) = *reinterpret_cast<const uint4*>(oQ);
  *reinterpret_cast<uint4*>(kMid  + outOff) = *reinterpret_cast<const uint4*>(oM);
  *reinterpret_cast<uint4*>(kHalf + outOff) = *reinterpret_cast<const uint4*>(oH);
#if LF_TRICENT16
  *reinterpret_cast<uint4*>(kCent + outOff) = *reinterpret_cast<const uint4*>(oKC);
  *reinterpret_cast<uint4*>(vMean + outOff) = *reinterpret_cast<const uint4*>(oVM);
#endif
#if LF_TRICENT16_CAP
  *reinterpret_cast<uint4*>(qAbs  + outOff) = *reinterpret_cast<const uint4*>(oQA);
#endif
#endif
}

// Kernel 3: Volta m8n8k4 Tensor-Core Zero-Sort 4-Warp LSE Selector.
// Grid: dim3(rows * heads, (nk + 63) / 64), Block: 128 (4 warps x 16 qw-tiles = 16 QB64 tiles).
// SMEM: 4,096 B (double-buffered sKm + sKh) -> 0 B spills, ~0.75 ms @ N=1384.
#if LF_TRICENT16_CAP
__global__ void __launch_bounds__(128, 4) selectTriLse16TCK(
#else
__global__ void __launch_bounds__(128, 6) selectTriLse16TCK(
#endif
    const half* __restrict__ qMean, const half* __restrict__ kMid, const half* __restrict__ kHalf,
#if LF_TRICENT16_CAP
    const half* __restrict__ qAbs,
    uint64_t* __restrict__ centMask,
    float capGap,
#endif
    const float* __restrict__ bLse, const unsigned* __restrict__ rowBad,
    uint64_t* __restrict__ tileMask,
    int n, int heads, int rows, int nk, int nq64, int r0Global,
    float invTau, float tau, float delta, float cEnt,
    uint64_t cf0, uint64_t cf1, uint64_t cf2, uint64_t cf3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int rh   = blockIdx.x;
  const int qt64 = blockIdx.y;
  const int row  = rh / heads;
  const int h    = rh - row * heads;
  const int rp   = row >> 1;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qwBase = qt64 * 64 + warp * 16;

  // Row-isolated poison fallback: force dense ONLY on this row's pair (rp).
  if (rowBad[row] != 0u) {
    const int qb0 = qt64 * 16;
    for (int j = tid; j < 16; j += 128) {
      const int qb = qb0 + j;
      if (qb < nq64) {
#if LF_TRILSE16_SUB && !LF_TRICENT16
        uint64_t* dstBase = tileMask + (((size_t)(rp * heads + h) * (size_t)nq64 + (size_t)qb) * 8u + (size_t)(row & 1) * 4u) * (size_t)MASK_WORDS;
        for (int qs = 0; qs < 4; ++qs) {
          for (int w = 0; w < MASK_WORDS; ++w) {
            const int rem = nk - w * 64;
            const uint64_t full = (rem >= 64) ? ~0ull : ((rem > 0) ? ((1ull << rem) - 1ull) : 0ull);
            dstBase[qs * MASK_WORDS + w] = full;
          }
        }
#else
        uint64_t* dst = tileMask + (((size_t)(rp * heads + h) * (size_t)nq64 + (size_t)qb) * (size_t)MASK_WORDS);
#pragma unroll
        for (int w = 0; w < MASK_WORDS; ++w) {
          const int rem = nk - w * 64;
          const uint64_t full = (rem >= 64) ? ~0ull : ((rem > 0) ? ((1ull << rem) - 1ull) : 0ull);
          if (full) atomicOr(reinterpret_cast<unsigned long long*>(&dst[w]), (unsigned long long)full);
        }
#endif
      }
    }
    return;
  }

  const half* qmSrc = qMean + (size_t)rh * (size_t)nk * (size_t)D_HEAD;
#if LF_TRICENT16_CAP
  const half* qaSrc = qAbs  + (size_t)rh * (size_t)nk * (size_t)D_HEAD;
#endif
  const half* kmSrc = kMid  + (size_t)rh * (size_t)nk * (size_t)D_HEAD;
  const half* khSrc = kHalf + (size_t)rh * (size_t)nk * (size_t)D_HEAD;
  const float* bHead = bLse + (size_t)h * (size_t)nk * (size_t)nk;

  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int pr0  = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int pr2  = pr0 + 2;
  const int c0   = 8 * ((lane >> 3) & 1) + (lane & 2);

  uint32_t qma[8][2];
#if LF_TRICENT16_CAP
  uint32_t qmaAbs[8][2];
#endif
  {
    const int qw = qwBase + arow;
    if (qw < nk) {
      const half* qp = qmSrc + (size_t)qw * (size_t)D_HEAD;
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        uint4 qv = *reinterpret_cast<const uint4*>(qp + 8 * k8);
        qma[2 * k8 + 0][0] = qv.x; qma[2 * k8 + 0][1] = qv.y;
        qma[2 * k8 + 1][0] = qv.z; qma[2 * k8 + 1][1] = qv.w;
      }
#if LF_TRICENT16_CAP
      const half* qap = qaSrc + (size_t)qw * (size_t)D_HEAD;
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        uint4 qv = *reinterpret_cast<const uint4*>(qap + 8 * k8);
        qmaAbs[2 * k8 + 0][0] = qv.x; qmaAbs[2 * k8 + 0][1] = qv.y;
        qmaAbs[2 * k8 + 1][0] = qv.z; qmaAbs[2 * k8 + 1][1] = qv.w;
      }
#endif
    } else {
#pragma unroll
      for (int k4 = 0; k4 < 8; ++k4) {
        qma[k4][0] = 0u; qma[k4][1] = 0u;
#if LF_TRICENT16_CAP
        qmaAbs[k4][0] = 0u; qmaAbs[k4][1] = 0u;
#endif
      }
    }
  }

  __shared__ __align__(16) half sKm[2][BK * D_HEAD];
  __shared__ __align__(16) half sKh[2][BK * D_HEAD];

  const int nKt  = (nk + BK - 1) / BK;
  const int qw0  = qwBase + pr0;
  const int qw2  = qwBase + pr2;
  const bool q0Ok = (qw0 < nk);
  const bool q2Ok = (qw2 < nk);
  const float* bRow0 = q0Ok ? (bHead + (size_t)qw0 * (size_t)nk) : nullptr;
  const float* bRow2 = q2Ok ? (bHead + (size_t)qw2 * (size_t)nk) : nullptr;

  auto loadKStage = [&](int st, int kt) {
    const int kb0 = kt * BK;
    const int isH = tid >> 6;
    const int lt = tid & 63, kr = lt >> 2, dc = (lt & 3) * 8;
    const int kb = kb0 + kr;
    half* dst = isH ? sKh[st] : sKm[st];
    const half* src = isH ? khSrc : kmSrc;
    *reinterpret_cast<uint4*>(dst + kOff32(kr, dc)) =
        (kb < nk) ? *reinterpret_cast<const uint4*>(src + (size_t)kb * (size_t)D_HEAD + dc) : make_uint4(0u, 0u, 0u, 0u);
  };

  // Pass 0: Online LSE across all nKt key-tile blocks -> exact thresholds + bias NaN detection.
  float mx0 = -INFINITY, sum0 = 0.f;
  float mx2 = -INFINITY, sum2 = 0.f;
  bool bad0 = false, bad2 = false;

  loadKStage(0, 0);
  __syncthreads();
  for (int kt = 0; kt < nKt; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < nKt) loadKStage(cur ^ 1, kt + 1);
    const int kb0 = kt * BK;
    const int k0 = kb0 + c0, k1 = k0 + 1, k4 = k0 + 4, k5 = k0 + 5;
    float d8[8] = {
      (q0Ok && k0 < nk) ? bRow0[k0] : -INFINITY, (q0Ok && k1 < nk) ? bRow0[k1] : -INFINITY,
      (q2Ok && k0 < nk) ? bRow2[k0] : -INFINITY, (q2Ok && k1 < nk) ? bRow2[k1] : -INFINITY,
      (q0Ok && k4 < nk) ? bRow0[k4] : -INFINITY, (q0Ok && k5 < nk) ? bRow0[k5] : -INFINITY,
      (q2Ok && k4 < nk) ? bRow2[k4] : -INFINITY, (q2Ok && k5 < nk) ? bRow2[k5] : -INFINITY,
    };
    if (q0Ok) {
      if ((k0 < nk && isnan(d8[0])) || (k1 < nk && isnan(d8[1])) ||
          (k4 < nk && isnan(d8[4])) || (k5 < nk && isnan(d8[5]))) bad0 = true;
    }
    if (q2Ok) {
      if ((k0 < nk && isnan(d8[2])) || (k1 < nk && isnan(d8[3])) ||
          (k4 < nk && isnan(d8[6])) || (k5 < nk && isnan(d8[7]))) bad2 = true;
    }
#pragma unroll
    for (int k4i = 0; k4i < 8; ++k4i) {
      const int off = kOff32(bcol, 4 * k4i);
      const uint2 bm = *reinterpret_cast<const uint2*>(sKm[cur] + off);
      const uint2 bh = *reinterpret_cast<const uint2*>(sKh[cur] + off);
      mmaM8N8K4(d8, qma[k4i][0], qma[k4i][1], bm.x, bm.y);
#if LF_TRICENT16_CAP
      mmaM8N8K4(d8, qmaAbs[k4i][0], qmaAbs[k4i][1], bh.x, bh.y);
#else
      mmaM8N8K4(d8, qma[k4i][0] & 0x7FFF7FFFu, qma[k4i][1] & 0x7FFF7FFFu, bh.x, bh.y);
#endif
    }
    if (k0 >= nk) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (k1 >= nk) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (k4 >= nk) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (k5 >= nk) { d8[5] = -INFINITY; d8[7] = -INFINITY; }

    float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
    float t2 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 8));
    t2 = fmaxf(t2, __shfl_xor_sync(0xffffffffu, t2, 2)); t2 = fmaxf(t2, __shfl_xor_sync(0xffffffffu, t2, 8));
    const float n0 = fmaxf(mx0, t0);
    if (n0 > mx0) { sum0 *= (mx0 == -INFINITY) ? 0.f : exp2f((mx0 - n0) * invTau); mx0 = n0; }
    const float n2 = fmaxf(mx2, t2);
    if (n2 > mx2) { sum2 *= (mx2 == -INFINITY) ? 0.f : exp2f((mx2 - n2) * invTau); mx2 = n2; }

    if (k0 < nk) { sum0 += exp2f(fmaxf((d8[0] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[2] - mx2) * invTau, -60.f)); }
    if (k1 < nk) { sum0 += exp2f(fmaxf((d8[1] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[3] - mx2) * invTau, -60.f)); }
    if (k4 < nk) { sum0 += exp2f(fmaxf((d8[4] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[6] - mx2) * invTau, -60.f)); }
    if (k5 < nk) { sum0 += exp2f(fmaxf((d8[5] - mx0) * invTau, -60.f)); sum2 += exp2f(fmaxf((d8[7] - mx2) * invTau, -60.f)); }
    __syncthreads();
  }

  sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
  sum2 += __shfl_xor_sync(0xffffffffu, sum2, 2); sum2 += __shfl_xor_sync(0xffffffffu, sum2, 8);
  // Propagate poison within each QB64 group (lanes sharing qsub = pr0 >> 2 -> XOR 1, 2, 8).
  uint32_t badG = (bad0 || bad2 || (q0Ok && !isfinite(mx0)) || (q2Ok && !isfinite(mx2))) ? 1u : 0u;
  badG |= __shfl_xor_sync(0xffffffffu, badG, 1);
  badG |= __shfl_xor_sync(0xffffffffu, badG, 2);
  badG |= __shfl_xor_sync(0xffffffffu, badG, 8);
  const bool forceDense = (badG != 0u);
#if LF_TRILSE16_CENT_MILLI == 0
  // Keep the original multiply-add contraction when the entropy adjustment is off.
  (void)cEnt;
  const float thr0 = forceDense ? -INFINITY : (mx0 + tau * log2f(fmaxf(sum0, 1e-12f)) - delta);
  const float thr2 = forceDense ? -INFINITY : (mx2 + tau * log2f(fmaxf(sum2, 1e-12f)) - delta);
#else
  const float lseOff0 = tau * log2f(fmaxf(sum0, 1e-12f));
  const float lseOff2 = tau * log2f(fmaxf(sum2, 1e-12f));
  const float thr0 = forceDense ? -INFINITY : (mx0 + lseOff0 - (delta + cEnt * lseOff0));
  const float thr2 = forceDense ? -INFINITY : (mx2 + lseOff2 - (delta + cEnt * lseOff2));
#endif

  const int ownKb  = min(nk - 1, max(0, (r0Global + row) >> 4));
  const int tailKb = nk - 1;
  const int qsub   = pr0 >> 2;
  const int myQb   = (qwBase >> 2) + qsub;
  const bool qbOk  = (myQb < nq64);

  // Pass 1: Recompute exact d8 via Tensor Cores and emit 16-bit masks via 3 XOR shuffles.
  loadKStage(0, 0);
  __syncthreads();
  for (int kt = 0; kt < nKt; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < nKt) loadKStage(cur ^ 1, kt + 1);
    const int kb0 = kt * BK;
    const int k0 = kb0 + c0, k1 = k0 + 1, k4 = k0 + 4, k5 = k0 + 5;
    float d8[8] = {
      (q0Ok && k0 < nk) ? bRow0[k0] : -INFINITY, (q0Ok && k1 < nk) ? bRow0[k1] : -INFINITY,
      (q2Ok && k0 < nk) ? bRow2[k0] : -INFINITY, (q2Ok && k1 < nk) ? bRow2[k1] : -INFINITY,
      (q0Ok && k4 < nk) ? bRow0[k4] : -INFINITY, (q0Ok && k5 < nk) ? bRow0[k5] : -INFINITY,
      (q2Ok && k4 < nk) ? bRow2[k4] : -INFINITY, (q2Ok && k5 < nk) ? bRow2[k5] : -INFINITY,
    };
#pragma unroll
    for (int k4i = 0; k4i < 8; ++k4i) {
      const int off = kOff32(bcol, 4 * k4i);
      const uint2 bm = *reinterpret_cast<const uint2*>(sKm[cur] + off);
      const uint2 bh = *reinterpret_cast<const uint2*>(sKh[cur] + off);
      mmaM8N8K4(d8, qma[k4i][0], qma[k4i][1], bm.x, bm.y);
#if LF_TRICENT16_CAP
      mmaM8N8K4(d8, qmaAbs[k4i][0], qmaAbs[k4i][1], bh.x, bh.y);
#else
      mmaM8N8K4(d8, qma[k4i][0] & 0x7FFF7FFFu, qma[k4i][1] & 0x7FFF7FFFu, bh.x, bh.y);
#endif
    }

#if LF_TRILSE16_SUB && !LF_TRICENT16
    uint32_t m16a = 0u, m16b = 0u;
    auto chkAB = [&](int k, float v0, float v2, int bit) {
      if (k >= nk) return;
      if (q0Ok && (forceDense || k == ownKb || k == tailKb || v0 >= thr0 || k == qw0)) m16a |= (1u << bit);
      if (q2Ok && (forceDense || k == ownKb || k == tailKb || v2 >= thr2 || k == qw2)) m16b |= (1u << bit);
    };
    chkAB(k0, d8[0], d8[2], c0);
    chkAB(k1, d8[1], d8[3], c0 + 1);
    chkAB(k4, d8[4], d8[6], c0 + 4);
    chkAB(k5, d8[5], d8[7], c0 + 5);
    m16a |= __shfl_xor_sync(0xffffffffu, m16a, 2);
    m16a |= __shfl_xor_sync(0xffffffffu, m16a, 8);
    m16b |= __shfl_xor_sync(0xffffffffu, m16b, 2);
    m16b |= __shfl_xor_sync(0xffffffffu, m16b, 8);

    // Lanes differing in bits 1 and 3 already combined their key choices.
    // Each remaining lane owns two strips for every iteration over keys.
    if (qbOk && (lane & 0xA) == 0) {
      const int word  = kb0 >> 6;
      const int shift = kb0 & 63;
      const uint64_t cfWord = (word == 0) ? cf0 : (word == 1) ? cf1 : (word == 2) ? cf2 : cf3;
      const uint32_t cf16 = (uint32_t)((cfWord >> shift) & 0xFFFFull);
      const uint32_t nkRem = (uint32_t)min(16, max(0, nk - kb0));
      const uint32_t valid16 = (nkRem >= 16u) ? 0xFFFFu : ((1u << nkRem) - 1u);
      const uint32_t outA = (m16a | cf16) & valid16;
      const uint32_t outB = (m16b | cf16) & valid16;
      if (q0Ok && outA) {
        const int subA = (pr0 & 3);
        uint64_t* dst = tileMask + (((size_t)(rp * heads + h) * (size_t)nq64 + (size_t)myQb) * 8u + (size_t)((row & 1) * 4 + subA)) * (size_t)MASK_WORDS;
        dst[word] |= ((uint64_t)outA) << shift;
      }
      if (q2Ok && outB) {
        const int subB = (pr2 & 3);
        uint64_t* dst = tileMask + (((size_t)(rp * heads + h) * (size_t)nq64 + (size_t)myQb) * 8u + (size_t)((row & 1) * 4 + subB)) * (size_t)MASK_WORDS;
        dst[word] |= ((uint64_t)outB) << shift;
      }
    }
#else
    uint32_t m16 = 0u;
#if LF_TRICENT16_CAP
    uint32_t c16 = 0u;
    const float thrC0 = forceDense ? -INFINITY : (thr0 - capGap);
    const float thrC2 = forceDense ? -INFINITY : (thr2 - capGap);
#endif
    auto chk = [&](int k, float v0, float v2, int bit) {
      if (k >= nk) return;
      const bool keep = forceDense || (k == ownKb) || (k == tailKb) ||
                        (q0Ok && (v0 >= thr0 || k == qw0)) ||
                        (q2Ok && (v2 >= thr2 || k == qw2));
      if (keep) m16 |= (1u << bit);
#if LF_TRICENT16_CAP
      else if ((q0Ok && v0 >= thrC0) || (q2Ok && v2 >= thrC2)) c16 |= (1u << bit);
#endif
    };
    chk(k0, d8[0], d8[2], c0);
    chk(k1, d8[1], d8[3], c0 + 1);
    chk(k4, d8[4], d8[6], c0 + 4);
    chk(k5, d8[5], d8[7], c0 + 5);

    m16 |= __shfl_xor_sync(0xffffffffu, m16, 1);
    m16 |= __shfl_xor_sync(0xffffffffu, m16, 2);
    m16 |= __shfl_xor_sync(0xffffffffu, m16, 8);
#if LF_TRICENT16_CAP
    c16 |= __shfl_xor_sync(0xffffffffu, c16, 1);
    c16 |= __shfl_xor_sync(0xffffffffu, c16, 2);
    c16 |= __shfl_xor_sync(0xffffffffu, c16, 8);
#endif

    if (qbOk && (lane & 0xB) == 0) {
      const int word  = kb0 >> 6;
      const int shift = kb0 & 63;
      const uint64_t cfWord = (word == 0) ? cf0 : (word == 1) ? cf1 : (word == 2) ? cf2 : cf3;
      const uint32_t cf16 = (uint32_t)((cfWord >> shift) & 0xFFFFull);
      const uint32_t nkRem = (uint32_t)min(16, max(0, nk - kb0));
      const uint32_t valid16 = (nkRem >= 16u) ? 0xFFFFu : ((1u << nkRem) - 1u);
      const uint32_t out16 = (m16 | cf16) & valid16;
      const size_t mOff = (((size_t)(rp * heads + h) * (size_t)nq64 + (size_t)myQb) * (size_t)MASK_WORDS);
      if (out16) {
        uint64_t* dst = tileMask + mOff;
        atomicOr(reinterpret_cast<unsigned long long*>(&dst[word]), ((unsigned long long)out16) << shift);
      }
#if LF_TRICENT16_CAP
      const uint32_t outC16 = c16 & (~out16) & valid16;
      if (outC16) {
        uint64_t* cdst = centMask + mOff;
        atomicOr(reinterpret_cast<unsigned long long*>(&cdst[word]), ((unsigned long long)outC16) << shift);
      }
#endif
    }
#endif
    __syncthreads();
  }
#endif
}

// Kernel 4: Decoupled Zero-Spill Bitmask Volta m8n8k4 Attention (RR=2, QB=64, BK=16).
// 128 regs, 12,802 B SMEM, 0 B spills, 4 CTAs/SM.
__global__ void __launch_bounds__(128, 4) triLse16AttnK(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias, int biasStride,
    const float* __restrict__ qBias,
    const uint64_t* __restrict__ tileMask,
#if LF_TRICENT16
    const half* __restrict__ kCent,
    const half* __restrict__ vMean,
    const half* __restrict__ bCent,
#endif
#if LF_TRICENT16_CAP
    const uint64_t* __restrict__ centMask,
#endif
    half* __restrict__ out,
    int n, int heads, int chunkRows, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int qb = blockIdx.x, rh = blockIdx.y;
  const int rp = rh / heads, h = rh - rp * heads, rBase = rp * RR;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg = warp >> 1, wq = warp & 1;
  const bool rowOk = (rBase + rg < chunkRows);
  const int q0 = qb * QB, wq0 = q0 + wq * QW;

  const size_t WD = (size_t)heads * (size_t)D_HEAD;
  const size_t W4 = 4u * WD;
  const half* rowPtr0 = qkvg + (size_t)rBase * (size_t)n * W4 + (size_t)h * (size_t)D_HEAD;
  const half* rowPtr1 = (rBase + 1 < chunkRows) ? (rowPtr0 + (size_t)n * W4) : rowPtr0;
  const half* myRowPtr = rg ? rowPtr1 : rowPtr0;
#if !LF_TRICENT16_CAP
  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;
#endif
  const float* qbHead = qBias ? (qBias + (size_t)h * (size_t)D_HEAD) : nullptr;

  const float scale2 = scale * LOG2E;
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int pr0  = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int c0   = 8 * ((lane >> 3) & 1) + (lane & 2);

  uint32_t qma[2][8][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int qi = wq0 + mt * 16 + arow;
    if (rowOk && qi < n) {
      const half* qp = myRowPtr + (size_t)qi * W4;
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        uint4 qv = *reinterpret_cast<const uint4*>(qp + 8 * k8);
        alignas(16) half qh[8];
        memcpy(qh, &qv, sizeof(qh));
        float qf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          qf[i] = __half2float(qh[i]);
          if (qbHead) qf[i] += qbHead[8 * k8 + i];
        }
        qma[mt][2 * k8 + 0][0] = pack2(qf[0] * scale2, qf[1] * scale2);
        qma[mt][2 * k8 + 0][1] = pack2(qf[2] * scale2, qf[3] * scale2);
        qma[mt][2 * k8 + 1][0] = pack2(qf[4] * scale2, qf[5] * scale2);
        qma[mt][2 * k8 + 1][1] = pack2(qf[6] * scale2, qf[7] * scale2);
      }
    } else {
#pragma unroll
      for (int k4 = 0; k4 < 8; ++k4) { qma[mt][k4][0] = 0u; qma[mt][k4][1] = 0u; }
    }
  }

  __shared__ __align__(16) half sK[2][RR][BK * D_HEAD];
  __shared__ __align__(16) half sVT[2][RR][D_HEAD * BK];
  __shared__ __align__(16) half sB[2][QB * BK];
  __shared__ uint16_t sKb[MAX_NK16 + 1];
#if LF_TRICENT16_CAP
  __shared__ uint16_t sCent[MAX_NK16 + 1];
#elif LF_TRICENT16
  __shared__ uint64_t sMask[MASK_WORDS];
#endif

#if LF_TRILSE16_SUB && !LF_TRICENT16
  __shared__ uint8_t sSub[MAX_NK16];
  const int nk16 = (n + BK - 1) / BK;
  if (tid == 0) {
    const uint64_t* mBase = tileMask + (((size_t)rh * (size_t)gridDim.x + (size_t)qb) * 8u * (size_t)MASK_WORDS);
    int cnt = 0;
#pragma unroll
    for (int w = 0; w < MASK_WORDS; ++w) {
      uint64_t mw[8];
      uint64_t bits = 0ull;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        mw[s] = mBase[s * MASK_WORDS + w];
        bits |= mw[s];
      }
      while (bits) {
        const int b = __ffsll((long long)bits) - 1;
        bits &= (bits - 1);
        const int kb = (w << 6) + b;
        if (kb < nk16) {
          uint8_t sub = 0u;
#pragma unroll
          for (int s = 0; s < 8; ++s) sub |= (uint8_t)(((mw[s] >> b) & 1ull) << s);
          sSub[cnt] = sub;
          sKb[cnt++] = (uint16_t)kb;
        }
      }
    }
    if (cnt == 0 && nk16 > 0) {
      sSub[cnt] = 0xFFu;
      sKb[cnt++] = (uint16_t)(nk16 - 1);
    }
    sKb[MAX_NK16] = (uint16_t)cnt;
  }
#else
  const int nk16 = (n + BK - 1) / BK;
  if (tid == 0) {
    const size_t mBaseOff = ((size_t)rh * (size_t)gridDim.x + (size_t)qb) * (size_t)MASK_WORDS;
    const uint64_t* mPtr = tileMask + mBaseOff;
#if LF_TRICENT16_CAP
    const uint64_t* cPtr = centMask + mBaseOff;
    int cntC = 0;
#endif
    int cnt = 0;
#pragma unroll
    for (int w = 0; w < MASK_WORDS; ++w) {
      uint64_t bits = mPtr[w];
#if LF_TRICENT16_CAP
      uint64_t cbits = cPtr[w] & ~bits;
      while (cbits) {
        const int cb = __ffsll((long long)cbits) - 1;
        cbits &= (cbits - 1);
        const int ckb = (w << 6) + cb;
        if (ckb < nk16) sCent[cntC++] = (uint16_t)ckb;
      }
#elif LF_TRICENT16
      sMask[w] = bits;
#endif
      while (bits) {
        const int b = __ffsll((long long)bits) - 1;
        bits &= (bits - 1);
        const int kb = (w << 6) + b;
        if (kb < nk16) sKb[cnt++] = (uint16_t)kb;
      }
    }
    if (cnt == 0 && nk16 > 0) {
      sKb[cnt++] = (uint16_t)(nk16 - 1);
#if LF_TRICENT16_CAP
      // Filter tail key out if it landed in sCent before cnt==0 fallback.
      int wIdx = 0;
      for (int i = 0; i < cntC; ++i) {
        if (sCent[i] != (uint16_t)(nk16 - 1)) sCent[wIdx++] = sCent[i];
      }
      cntC = wIdx;
#elif LF_TRICENT16
      sMask[(nk16 - 1) >> 6] |= (1ull << ((nk16 - 1) & 63));
#endif
    }
    sKb[MAX_NK16] = (uint16_t)cnt;
#if LF_TRICENT16_CAP
    sCent[MAX_NK16] = (uint16_t)cntC;
#endif
  }
#endif
  __syncthreads();
#if !LF_TRICENT16_CAP
  const int nTiles = (int)sKb[MAX_NK16];
#endif

#if !LF_TRICENT16_CAP
  const int kvRow = tid >> 6;
  const int kvIdx = tid & 63;
  const int kvKey = kvIdx >> 2;
  const int kvCol = (kvIdx & 3) << 3;
  const int bq    = tid >> 1;
  const int bc    = (tid & 1) << 3;
  const bool bRowOk = (q0 + bq < n);
  const half* kvBasePtr = kvRow ? rowPtr1 : rowPtr0;
#endif

#if LF_TRICENT16_CAP
  uint4 regK, regV, regB;
  int nextVk = 0;
  auto prefetchAny = [&](int it) {
    const int nTiles = (int)sKb[MAX_NK16];
    const int nk16L  = (n + BK - 1) / BK;
    const int rBaseL = (blockIdx.y / heads) * RR;
    const int hL     = blockIdx.y - (blockIdx.y / heads) * heads;
    const int kvRow  = threadIdx.x >> 6;
    const int kvKey  = (threadIdx.x & 63) >> 2;
    const int kvCol  = (threadIdx.x & 3) << 3;
    const int bq     = threadIdx.x >> 1;
    const int bc     = (threadIdx.x & 1) << 3;
    const int q0L    = blockIdx.x * QB;
    const bool bRowOk = (q0L + bq < n);
    const size_t WDL = (size_t)heads * (size_t)D_HEAD;
    const size_t W4L = 4u * WDL;
    const half* kvBasePtr = qkvg + (size_t)min(chunkRows - 1, rBaseL + kvRow) * (size_t)n * W4L + (size_t)hL * (size_t)D_HEAD;
    const half* biasHeadL = bias + (size_t)hL * (size_t)n * (size_t)biasStride;
    if (it < nTiles) {
      const int kBase = (int)sKb[it] * BK;
      nextVk = min(BK, n - kBase);
      if (kvKey < nextVk) {
        const half* kp = kvBasePtr + (size_t)(kBase + kvKey) * W4L + WDL + kvCol;
        regK = *reinterpret_cast<const uint4*>(kp);
        regV = *reinterpret_cast<const uint4*>(kp + WDL);
      } else {
        regK = make_uint4(0u, 0u, 0u, 0u);
        regV = make_uint4(0u, 0u, 0u, 0u);
      }
      if (bRowOk && bc + 8 <= nextVk) {
        regB = *reinterpret_cast<const uint4*>(biasHeadL + (size_t)(q0L + bq) * (size_t)biasStride + kBase + bc);
      } else if (bRowOk && bc < nextVk) {
        alignas(16) half tmp[8];
        const half* bp = biasHeadL + (size_t)(q0L + bq) * (size_t)biasStride + kBase + bc;
#pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = (bc + i < nextVk) ? bp[i] : __float2half(-INFINITY);
        memcpy(&regB, tmp, sizeof(regB));
      } else {
        constexpr uint32_t negInf2 = 0xfc00fc00u;
        regB = make_uint4(negInf2, negInf2, negInf2, negInf2);
      }
    } else {
      const int c0 = (it - nTiles) * BK;
      const int nCent = (int)sCent[MAX_NK16];
      nextVk = min(BK, nCent - c0);
      if (kvKey < nextVk) {
        const int ci = (int)sCent[c0 + kvKey];
        const size_t cOff = (((size_t)min(chunkRows - 1, rBaseL + kvRow) * (size_t)heads + (size_t)hL) * (size_t)nk16L + (size_t)ci) * (size_t)D_HEAD + (size_t)kvCol;
        regK = *reinterpret_cast<const uint4*>(kCent + cOff);
        regV = *reinterpret_cast<const uint4*>(vMean + cOff);
      } else {
        regK = make_uint4(0u, 0u, 0u, 0u);
        regV = make_uint4(0u, 0u, 0u, 0u);
      }
      if (bRowOk && bc < nextVk) {
        const half* bcRow = bCent + ((size_t)hL * (size_t)nk16L + (size_t)((q0L + bq) >> 4)) * (size_t)nk16L;
        alignas(16) half tmp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          tmp[i] = (bc + i < nextVk) ? bcRow[(int)sCent[c0 + bc + i]] : __float2half(-INFINITY);
        }
        memcpy(&regB, tmp, sizeof(regB));
      } else {
        constexpr uint32_t negInf2 = 0xfc00fc00u;
        regB = make_uint4(negInf2, negInf2, negInf2, negInf2);
      }
    }
  };
#else
  uint4 regK, regV, regB;
  int nextVk = 0;
  auto prefetchAny = [&](int it) {
#if LF_TRICENT16
    const int nTiles = (int)sKb[MAX_NK16];
    const int nk16L  = nk16;
    const int q0L    = q0;
    const size_t WDL = WD;
    const size_t W4L = W4;
    const half* biasHeadL = biasHead;
    if (it < nTiles) {
      const int kBase = (int)sKb[it] * BK;
      nextVk = min(BK, n - kBase);
      if (kvKey < nextVk) {
        const half* kp = kvBasePtr + (size_t)(kBase + kvKey) * W4L + WDL + kvCol;
        regK = *reinterpret_cast<const uint4*>(kp);
        regV = *reinterpret_cast<const uint4*>(kp + WDL);
      } else {
        regK = make_uint4(0u, 0u, 0u, 0u);
        regV = make_uint4(0u, 0u, 0u, 0u);
      }
      if (bRowOk && bc + 8 <= nextVk) {
        regB = *reinterpret_cast<const uint4*>(biasHeadL + (size_t)(q0L + bq) * (size_t)biasStride + kBase + bc);
      } else if (bRowOk && bc < nextVk) {
        alignas(16) half tmp[8];
        const half* bp = biasHeadL + (size_t)(q0L + bq) * (size_t)biasStride + kBase + bc;
#pragma unroll
        for (int i = 0; i < 8; ++i) tmp[i] = (bc + i < nextVk) ? bp[i] : __float2half(-INFINITY);
        memcpy(&regB, tmp, sizeof(regB));
      } else {
        constexpr uint32_t negInf2 = 0xfc00fc00u;
        regB = make_uint4(negInf2, negInf2, negInf2, negInf2);
      }
    } else {
      const int c0 = (it - nTiles) * BK;
      nextVk = min(BK, nk16 - c0);
      if (kvKey < nextVk) {
        const size_t cOff = (((size_t)min(chunkRows - 1, rBase + kvRow) * (size_t)heads + (size_t)h) * (size_t)nk16 + (size_t)(c0 + kvKey)) * (size_t)D_HEAD + (size_t)kvCol;
        regK = *reinterpret_cast<const uint4*>(kCent + cOff);
        regV = *reinterpret_cast<const uint4*>(vMean + cOff);
      } else {
        regK = make_uint4(0u, 0u, 0u, 0u);
        regV = make_uint4(0u, 0u, 0u, 0u);
      }
      if (bRowOk && bc < nextVk) {
        const half* bcRow = bCent + ((size_t)h * (size_t)nk16 + (size_t)((q0 + bq) >> 4)) * (size_t)nk16;
        alignas(16) half tmp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ti = c0 + bc + i;
          const bool dropped = (bc + i < nextVk) && (((sMask[ti >> 6] >> (ti & 63)) & 1ull) == 0ull);
          tmp[i] = dropped ? bcRow[ti] : __float2half(-INFINITY);
        }
        memcpy(&regB, tmp, sizeof(regB));
      } else {
        constexpr uint32_t negInf2 = 0xfc00fc00u;
        regB = make_uint4(negInf2, negInf2, negInf2, negInf2);
      }
    }
#else
    const int kBase = (int)sKb[it] * BK;
    nextVk = min(BK, n - kBase);
#if LF_TRILSE16_SUB && !LF_TRICENT16
    const uint8_t pSub = sSub[it];
    const bool needKV = (pSub & (kvRow ? 0xF0u : 0x0Fu)) != 0u;
    const bool needB  = (pSub & (0x11u << (bq >> 4))) != 0u;
#else
    const bool needKV = true;
    const bool needB  = true;
#endif
    if (needKV && kvKey < nextVk) {
      const half* kp = kvBasePtr + (size_t)(kBase + kvKey) * W4 + WD + kvCol;
      regK = *reinterpret_cast<const uint4*>(kp);
      regV = *reinterpret_cast<const uint4*>(kp + WD);
    } else {
      regK = make_uint4(0u, 0u, 0u, 0u);
      regV = make_uint4(0u, 0u, 0u, 0u);
    }
    if (needB && bRowOk && bc + 8 <= nextVk) {
      regB = *reinterpret_cast<const uint4*>(biasHead + (size_t)(q0 + bq) * (size_t)biasStride + kBase + bc);
    } else if (needB && bRowOk && bc < nextVk) {
      alignas(16) half tmp[8];
      const half* bp = biasHead + (size_t)(q0 + bq) * (size_t)biasStride + kBase + bc;
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = (bc + i < nextVk) ? bp[i] : __float2half(-INFINITY);
      memcpy(&regB, tmp, sizeof(regB));
    } else {
      constexpr uint32_t negInf2 = 0xfc00fc00u;
      regB = make_uint4(negInf2, negInf2, negInf2, negInf2);
    }
#endif
  };
#endif
  auto storeBuf = [&](int buf) {
#if LF_TRICENT16_CAP
    const int kvRow = threadIdx.x >> 6;
    const int kvKey = (threadIdx.x & 63) >> 2;
    const int kvCol = (threadIdx.x & 3) << 3;
    const int bq    = threadIdx.x >> 1;
    const int bc    = (threadIdx.x & 1) << 3;
#endif
    *reinterpret_cast<uint4*>(&sK[buf][kvRow][kOff32(kvKey, kvCol)]) = regK;
    alignas(16) half vh[8];
    memcpy(vh, &regV, sizeof(vh));
#pragma unroll
    for (int i = 0; i < 8; ++i) sVT[buf][kvRow][vtOff32(kvCol + i, kvKey)] = vh[i];
    *reinterpret_cast<uint4*>(&sB[buf][bq * BK + bc]) = regB;
  };

#if LF_TRICENT16_CAP
  const int nTotal = (int)sKb[MAX_NK16] < nk16
      ? (int)sKb[MAX_NK16] + ((int)sCent[MAX_NK16] + BK - 1) / BK
      : (int)sKb[MAX_NK16];
#elif LF_TRICENT16
  // A dense fallback can have nonfinite centroid data. A -inf bias
  // alone cannot mask those values in the key or value products.
  const int nTotal = nTiles < nk16 ? nTiles + (nk16 + BK - 1) / BK : nTiles;
#else
  const int nTotal = nTiles;
#endif
  if (nTotal > 0) {
    prefetchAny(0);
    storeBuf(0);
  }
  __syncthreads();

  float mx0_0 = -INFINITY, mx1_0 = -INFINITY, s0_0 = 0.f, s1_0 = 0.f;
  float mx0_1 = -INFINITY, mx1_1 = -INFINITY, s0_1 = 0.f, s1_1 = 0.f;
  float o8_0[2][8], o8_1[2][8];
#pragma unroll
  for (int e = 0; e < 2; ++e)
#pragma unroll
    for (int i = 0; i < 8; ++i) { o8_0[e][i] = 0.f; o8_1[e][i] = 0.f; }

#if LF_TRILSE16_SUB && !LF_TRICENT16
  bool first0 = true, first1 = true;
  const uint8_t bit0 = (uint8_t)(1u << (rg * 4 + wq * 2 + 0));
  const uint8_t bit1 = (uint8_t)(1u << (rg * 4 + wq * 2 + 1));
#endif
  for (int it = 0; it < nTotal; ++it) {
    const int cur = it & 1;
    const int curVk = nextVk;
    if (it + 1 < nTotal) prefetchAny(it + 1);

    if (rowOk) {
#if LF_TRILSE16_SUB && !LF_TRICENT16
      const uint8_t sm = sSub[it];
      if (wq0 < n && (sm & bit0)) {
        nativeD8Step32(qma[0], sK[cur][rg], sVT[cur][rg], sB[cur] + (wq * QW) * BK,
                       curVk, lane, first0, mx0_0, mx1_0, s0_0, s1_0, o8_0);
        first0 = false;
      }
      if (wq0 + 16 < n && (sm & bit1)) {
        nativeD8Step32(qma[1], sK[cur][rg], sVT[cur][rg], sB[cur] + (wq * QW + 16) * BK,
                       curVk, lane, first1, mx0_1, mx1_1, s0_1, s1_1, o8_1);
        first1 = false;
      }
#else
      if (wq0 < n) {
        nativeD8Step32(qma[0], sK[cur][rg], sVT[cur][rg], sB[cur] + (wq * QW) * BK,
                       curVk, lane, it == 0, mx0_0, mx1_0, s0_0, s1_0, o8_0);
      }
      if (wq0 + 16 < n) {
        nativeD8Step32(qma[1], sK[cur][rg], sVT[cur][rg], sB[cur] + (wq * QW + 16) * BK,
                       curVk, lane, it == 0, mx0_1, mx1_1, s0_1, s1_1, o8_1);
      }
#endif
    }

    if (it + 1 < nTotal) {
      storeBuf(cur ^ 1);
      __syncthreads();
    }
  }

  if (!rowOk) return;
  half* outRow = out + (size_t)(rBase + rg) * (size_t)n * WD + (size_t)h * (size_t)D_HEAD;
  auto emitTile = [&](int tileQ0, float s0, float s2, const float o8[2][8]) {
    if (tileQ0 >= n) return;
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
    s2 += __shfl_xor_sync(0xffffffffu, s2, 2); s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
    const float inv0 = 1.f / s0, inv2 = 1.f / s2;
    auto writeRow = [&](int qi, float inv, int idx0, int idx1, int idx4, int idx5) {
      if (qi >= n) return;
      const half* gp = myRowPtr + (size_t)qi * W4 + 3u * WD;
      half* op = outRow + (size_t)qi * WD;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int dc = e * 16 + c0;
        float2 g0 = __half22float2(*reinterpret_cast<const half2*>(gp + dc));
        float2 g4 = __half22float2(*reinterpret_cast<const half2*>(gp + dc + 4));
        const float sg0 = 1.f / (1.f + expf(-g0.x)), sg1 = 1.f / (1.f + expf(-g0.y));
        const float sg4 = 1.f / (1.f + expf(-g4.x)), sg5 = 1.f / (1.f + expf(-g4.y));
        *reinterpret_cast<half2*>(op + dc)     = __floats2half2_rn(o8[e][idx0] * inv * sg0, o8[e][idx1] * inv * sg1);
        *reinterpret_cast<half2*>(op + dc + 4) = __floats2half2_rn(o8[e][idx4] * inv * sg4, o8[e][idx5] * inv * sg5);
      }
    };
    writeRow(tileQ0 + pr0,     inv0, 0, 1, 4, 5);
    writeRow(tileQ0 + pr0 + 2, inv2, 2, 3, 6, 7);
  };
  emitTile(wq0,      s0_0, s1_0, o8_0);
  emitTile(wq0 + 16, s0_1, s1_1, o8_1);
#endif
}

}  // namespace

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static constexpr int MAX_DEVS = 32;
  static thread_local int cached[MAX_DEVS] = {};
  if (dev < MAX_DEVS && cached[dev] != 0) return cached[dev] > 0;

  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  if (maj != 7 || min != 0) {
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes aBias{}, aQK{}, aSel{}, aAttn{};
  if (cudaFuncGetAttributes(&aBias, prepBiasLse16K) != cudaSuccess ||
      cudaFuncGetAttributes(&aQK, prepQKBox16K) != cudaSuccess ||
      cudaFuncGetAttributes(&aSel, selectTriLse16TCK) != cudaSuccess ||
      cudaFuncGetAttributes(&aAttn, triLse16AttnK) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  const bool ok = ((aBias.ptxVersion == 70 || aBias.binaryVersion == 70) &&
                   (aQK.ptxVersion == 70 || aQK.binaryVersion == 70) &&
                   (aSel.ptxVersion == 70 || aSel.binaryVersion == 70) && aSel.sharedSizeBytes >= 4096u &&
                   (aAttn.ptxVersion == 70 || aAttn.binaryVersion == 70) && aAttn.sharedSizeBytes >= 8192u);
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t r0, size_t rows, float scale,
            const float* qBias, const uint64_t* chainFloor4,
            void* work, cudaStream_t stream, cudaError_t* outErr) {
  if (outErr) *outErr = cudaSuccess;
  if (!ready()) return false;
  if (!qkvg || !bias || !out || !work) return false;
  if (n <= 0 || n > MAX_N || stride < n || (stride & 7) != 0 || heads <= 0 || heads > 16 || rows == 0) return false;
  if (rows > (size_t)0x7fffffff || r0 > (size_t)0x7fffffff) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out | (uintptr_t)work) & 15u) != 0u) return false;
  if (qBias && (((uintptr_t)qBias) & 3u) != 0u) return false;
  const size_t rpCheck = (rows + 1u) / 2u;
  if (rpCheck * (size_t)heads > 65535u) return false;

  const int nk   = (n + BK - 1) / BK;
  const int nq64 = (n + QB - 1) / QB;
  const int rp   = (int)((rows + 1u) / 2u);
  const int iRows = (int)rows;
  const WorkLayout wl = layout(n, heads, rows);
  char* base = reinterpret_cast<char*>(work);

  float*    bLse     = reinterpret_cast<float*>(base + wl.offBLse);
  half*     qMean    = reinterpret_cast<half*>(base + wl.offQMean);
  half*     kMid     = reinterpret_cast<half*>(base + wl.offKMid);
  half*     kHalf    = reinterpret_cast<half*>(base + wl.offKHalf);
  unsigned* rowBad   = reinterpret_cast<unsigned*>(base + wl.offRowBad);
  uint64_t* tileMask = reinterpret_cast<uint64_t*>(base + wl.offMask);
#if LF_TRICENT16
  half*     bCent    = reinterpret_cast<half*>(base + wl.offBCent);
  half*     kCent    = reinterpret_cast<half*>(base + wl.offKCent);
  half*     vMean    = reinterpret_cast<half*>(base + wl.offVMean);
#endif
#if LF_TRICENT16_CAP
  half*     qAbs     = reinterpret_cast<half*>(base + wl.offQAbs);
  uint64_t* centMask = reinterpret_cast<uint64_t*>(base + wl.offCentMask);
#endif

  cudaError_t err = cudaMemsetAsync(rowBad, 0, rows * sizeof(unsigned), stream);
  if (err == cudaSuccess) err = cudaMemsetAsync(tileMask, 0, maskBytes(n, heads, rows), stream);
#if LF_TRICENT16_CAP
  if (err == cudaSuccess) err = cudaMemsetAsync(centMask, 0, maskBytes(n, heads, rows), stream);
#endif
  if (err != cudaSuccess) {
    if (outErr) *outErr = err;
    return false;
  }

  static constexpr float LOG2E_H = 1.4426950408889634f;
  const float wQkm   = (float)LF_TRILSE16_QKM_MILLI * 1e-3f;
  const float wLse   = (float)LF_TRILSE16_BLSE_MILLI * 1e-3f;
  const float wMean  = (float)LF_TRILSE16_BMEAN_MILLI * 1e-3f;
  const float wStd   = (float)LF_TRILSE16_BSTD_MILLI * 1e-3f;
  const float scale2 = scale * LOG2E_H;
  const float alpha  = (float)LF_TRILSE16_ALPHA_MILLI * 1e-3f;
  const float tau    = (float)LF_TRILSE16_TAU_MILLI * 1e-3f;
  const float invTau = 1.f / tau;
  const float delta  = (float)LF_TRILSE16_DELTA_MILLI * 1e-3f;
  const float cEnt   = (float)LF_TRILSE16_CENT_MILLI * 1e-3f;

  const uint64_t cf0 = chainFloor4 ? chainFloor4[0] : 0ull;
  const uint64_t cf1 = chainFloor4 ? chainFloor4[1] : 0ull;
  const uint64_t cf2 = chainFloor4 ? chainFloor4[2] : 0ull;
  const uint64_t cf3 = chainFloor4 ? chainFloor4[3] : 0ull;

  // Stage 1: Bias 16x16 evolved summary (wLse*B_lse + wMean*B_mean + wStd*B_std) [+ bCent]
  dim3 gBias((unsigned)nk, (unsigned)nk, (unsigned)heads);
#if LF_TRICENT16
  static_assert(LF_TRICENT16_CTAU_MILLI > 0, "TriCent16 needs a positive temperature");
  const float cTau    = (float)LF_TRICENT16_CTAU_MILLI * 1e-3f;
  const float invCTau = 1.f / cTau;
  const float cBlse   = (float)LF_TRICENT16_CBLSE_MILLI * 1e-3f;
  const float cBmean  = (float)LF_TRICENT16_CBMEAN_MILLI * 1e-3f;
  const float cBstd   = (float)LF_TRICENT16_CBSTD_MILLI * 1e-3f;
  const float cBmax   = (float)LF_TRICENT16_CBMAX_MILLI * 1e-3f;
  const float cLogk   = (float)LF_TRICENT16_CLOGK_MILLI * 1e-3f;
  const float cBias   = (float)LF_TRICENT16_CBIAS_MILLI * 1e-3f;
  const float cKm     = (float)LF_TRICENT16_CKM_MILLI * 1e-3f * invCTau;
  const float cKmid   = (float)LF_TRICENT16_CKMID_MILLI * 1e-3f * invCTau;
#if LF_TRICENT16_CAP
  const float wLse2   = (float)LF_TRILSE16_BLSE2_MILLI * 1e-3f;
  const float wQmax   = (float)LF_TRILSE16_BQMAX_MILLI * 1e-3f;
  const float wKmax   = (float)LF_TRILSE16_BKMAX_MILLI * 1e-3f;
  prepBiasLse16K<<<gBias, 256, 0, stream>>>(
      bias, stride, bLse, bCent, cBlse, cBmean, cBstd, cBmax, cLogk, cBias, invCTau,
      wLse2, wQmax, wKmax, n, heads, nk, wLse, wMean, wStd);
#else
  prepBiasLse16K<<<gBias, 256, 0, stream>>>(
      bias, stride, bLse, bCent, cBlse, cBmean, cBstd, cBmax, cLogk, cBias, invCTau,
      n, heads, nk, wLse, wMean, wStd);
#endif
#else
  prepBiasLse16K<<<gBias, 256, 0, stream>>>(bias, stride, bLse, n, heads, nk, wLse, wMean, wStd);
#endif

  // Stage 2: Vectorized Q_mean16 + K_mid16 + K_half16 [+ kCent, vMean] + Q/K/V NaN detect
  const size_t totalTiles = rows * (size_t)heads * (size_t)nk;
  const unsigned gQK = (unsigned)((totalTiles + 63u) / 64u);
#if LF_TRICENT16_CAP
  const float wKmSel   = (float)LF_TRICENT16_KM_SEL_MILLI * 1e-3f;
  const float wKmidSel = (float)LF_TRICENT16_KMID_SEL_MILLI * 1e-3f;
  const float wQmaxh   = (float)LF_TRICENT16_QMAXH_MILLI * 1e-3f;
  prepQKBox16K<<<gQK, 256, 0, stream>>>(
      qkvg, qBias, qMean, kMid, kHalf, kCent, vMean, cKm, cKmid,
      qAbs, wKmSel, wKmidSel, alpha, wQmaxh,
      rowBad, n, heads, iRows, nk, scale2 * wQkm, 1.f);
#elif LF_TRICENT16
  prepQKBox16K<<<gQK, 256, 0, stream>>>(
      qkvg, qBias, qMean, kMid, kHalf, kCent, vMean, cKm, cKmid,
      rowBad, n, heads, iRows, nk, scale2 * wQkm, alpha / (wQkm > 0.f ? wQkm : 1.f));
#else
  prepQKBox16K<<<gQK, 256, 0, stream>>>(qkvg, qBias, qMean, kMid, kHalf, rowBad, n, heads, iRows, nk, scale2 * wQkm, alpha / (wQkm > 0.f ? wQkm : 1.f));
#endif

  // Stage 3: Tensor-Core Zero-Sort 4-Warp Entropy-Adaptive LSE Selector
  dim3 gSel((unsigned)(iRows * heads), (unsigned)((nk + 63) / 64));
#if LF_TRICENT16_CAP
  const float capGap = (float)LF_TRICENT16_CAPGAP_MILLI * 1e-3f;
  selectTriLse16TCK<<<gSel, 128, 0, stream>>>(
      qMean, kMid, kHalf, qAbs, centMask, capGap, bLse, rowBad, tileMask,
      n, heads, iRows, nk, nq64, (int)r0, invTau, tau, delta, cEnt, cf0, cf1, cf2, cf3);
#else
  selectTriLse16TCK<<<gSel, 128, 0, stream>>>(
      qMean, kMid, kHalf, bLse, rowBad, tileMask,
      n, heads, iRows, nk, nq64, (int)r0, invTau, tau, delta, cEnt, cf0, cf1, cf2, cf3);
#endif

  // Stage 4: Decoupled Zero-Spill Bitmask Volta m8n8k4 Attention [+ fused true-Q centroid pass]
  dim3 gAttn((unsigned)nq64, (unsigned)(rp * heads));
#if LF_TRICENT16_CAP
  triLse16AttnK<<<gAttn, 128, 0, stream>>>(qkvg, bias, stride, qBias, tileMask, kCent, vMean, bCent, centMask, out, n, heads, iRows, scale);
#elif LF_TRICENT16
  triLse16AttnK<<<gAttn, 128, 0, stream>>>(qkvg, bias, stride, qBias, tileMask, kCent, vMean, bCent, out, n, heads, iRows, scale);
#else
  triLse16AttnK<<<gAttn, 128, 0, stream>>>(qkvg, bias, stride, qBias, tileMask, out, n, heads, iRows, scale);
#endif
  return true;
}

}  // namespace trilse16

#endif  // LF_TRILSE16
