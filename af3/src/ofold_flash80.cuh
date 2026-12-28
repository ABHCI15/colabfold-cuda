// ofold_flash80.cuh - Ampere+ (sm_80+) Tensor Core FlashAttention for OFold (--model=ofold).
//
// Replaces scalar FP32 SIMT ofo::attnTileK<32> (triAttn H=4 D=32) and ofo::attnTileK<64>
// (diffusion tokRef H=16 D=48, localAtomAttention H=8 D=64) on the default 16-bit OFold path
// (!EXACT) with an mma.sync.m16n8k16 (FP16 inputs, exact FP32 accumulation) online-softmax
// FlashAttention kernel.
//
// Key design choices for sm_80 (A100 108-SM / A30 56-SM):
//   - Direct float* Q/K/V/O interface: zero extra toHalfRowsK launches, zero extra cudaMallocAsync.
//   - Specialized DP in {32, 48, 64} with zero-padding, zero-bank-conflict XOR-swizzled 2-stage
//     K/V SMEM (8 KB / 12 KB / 16 KB static SMEM -> 4..16 CTAs/SM, 0 B stack/spills).
//   - Dynamic shape-only WARPS in {4, 2, 1} (BQ = 64, 32, 16) so every (N, S) cell including
//     localAtomAttention (Lq=32 -> WARPS=2) and S=1 tokRef (N=200/293 -> WARPS=1, N=1000 -> WARPS=2)
//     hits >= 86% wave efficiency on both 108-SM A100 and 56-SM A30.
//   - Hoisted grid-uniform bias/mask dispatch, pre-stepped pointers, branchless full-tile K/V/bias
//     loads, 32-bit ballot key-mask cache when mQ == 0, warp-uniform rescale skip, branchless
//     mSafe exp2f, overlapped V ldmatrix prefetch, exact FP32 online softmax + P*V accumulation,
//     and strict NaN/Inf propagation.
//   - On by default; --define=LF_OFOLD_FLASH80=0 compiles it out completely.
//   - sm_75 portability: all sm_80 PTX guarded by __CUDA_ARCH__ >= 800 + host ptxVersion >= 80 probe.
#pragma once

#ifndef LF_OFOLD_FLASH80
#define LF_OFOLD_FLASH80 1
#endif
#ifndef LF_OFOLD_FLASH80_SMS
#define LF_OFOLD_FLASH80_SMS 0  // lower the long-query cutoffs on smaller GPUs and partitions
#endif

#if LF_OFOLD_FLASH80

#include <cstdint>
#include <cuda_fp16.h>

namespace ofoldFlash80 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t ofAsU32(__half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr)
      : "memory");
}
__device__ __forceinline__ void mma16816f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Zero-bank-conflict XOR-swizzled offsets (in half elements) for 32-col and 16-col planes.
__device__ __forceinline__ int offA32(int row, int c8) {
  return row * 32 + ((c8 ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ int offB16(int row, int c8) {
  return row * 16 + ((c8 ^ ((row >> 2) & 1)) << 3);
}

// Map (row, col) (col multiple of 4) into planar XOR-swizzled half array with `nrows` rows per plane.
template <int DP>
__device__ __forceinline__ int swizElem(int row, int col, int nrows) {
  if constexpr (DP == 32) {
    return offA32(row, col >> 3) + (col & 7);
  } else if constexpr (DP == 48) {
    if (col < 32) return offA32(row, col >> 3) + (col & 7);
    return nrows * 32 + offB16(row, (col - 32) >> 3) + (col & 7);
  } else {
    if (col < 32) return offA32(row, col >> 3) + (col & 7);
    return nrows * 32 + offA32(row, (col - 32) >> 3) + (col & 7);
  }
}

#endif  // __CUDA_ARCH__ >= 800

// Note: uses explicit ofo::AttnP (no local aliases) for CUDA 12.8 cudafe++ compatibility.
template <int DP, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 4) ? 4 : ((WARPS == 2) ? 8 : 12))
ofoldFlash80K(ofo::AttnP p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 32;
  constexpr int BQ = WARPS * 16;
  constexpr int NT = WARPS * 32;
  constexpr int KD16 = DP / 16;
  constexpr int ED8 = DP / 8;
  constexpr int KV_HALF = BK * DP;
  constexpr int STAGE_HALF = 2 * KV_HALF;

  static_assert(DP == 32 || DP == 48 || DP == 64, "DP must be 32, 48, or 64");
  static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "WARPS must be 1, 2, or 4");
  static_assert(BQ * DP <= 2 * STAGE_HALF, "Q prologue fits inside 2-stage KV SMEM");

  __shared__ __align__(16) half kvSmem[2 * STAGE_HALF];
  __shared__ uint32_t maskBitsS[2];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  // Grid: (H, nq, B) -> h-inner (100% bias[i,j,h] cache-line reuse), qt-mid (K/V L2 reuse), b-outer.
  const int h = (int)blockIdx.x;
  const int q0 = (int)blockIdx.y * BQ;
  const int b = (int)blockIdx.z;

  const int D = p.D;
  const int Lq = p.Lq;
  const int Lk = p.Lk;
  const bool fullD = (D == DP);
  const float scaleLog2e = rsqrtf((float)D) * kLog2e;

  // 1) Coalesced float4 Q prologue -> XOR-swizzled half SMEM -> ldmatrix into qa[KD16][4].
  const float* qb = p.q + (size_t)b * Lq * p.ldq + (size_t)h * D;
  constexpr int Q_CHUNKS = BQ * (DP / 4);
#pragma unroll
  for (int idx = tid; idx < Q_CHUNKS; idx += NT) {
    const int r = idx / (DP / 4);
    const int col = (idx % (DP / 4)) * 4;
    const int qi = q0 + r;
    uint2 packed = make_uint2(0u, 0u);
    if (qi < Lq && col < D) {
      const float4 fq = *reinterpret_cast<const float4*>(qb + (size_t)qi * p.ldq + col);
      packed.x = ofAsU32(__float22half2_rn(make_float2(fq.x * scaleLog2e, fq.y * scaleLog2e)));
      packed.y = ofAsU32(__float22half2_rn(make_float2(fq.z * scaleLog2e, fq.w * scaleLog2e)));
    }
    *reinterpret_cast<uint2*>(kvSmem + swizElem<DP>(r, col, BQ)) = packed;
  }
  __syncthreads();

  uint32_t qa[KD16][4];
  {
    const int qr = warp * 16 + (lane & 15);
    const int c8hi = lane >> 4;
    const uint32_t qBase = sptr(kvSmem);
    ldsm4(qa[0], qBase + (uint32_t)(offA32(qr, c8hi) * 2));
    ldsm4(qa[1], qBase + (uint32_t)(offA32(qr, 2 + c8hi) * 2));
    if constexpr (DP == 48) {
      ldsm4(qa[2], qBase + (uint32_t)((BQ * 32 + offB16(qr, c8hi)) * 2));
    } else if constexpr (DP == 64) {
      ldsm4(qa[2], qBase + (uint32_t)((BQ * 32 + offA32(qr, c8hi)) * 2));
      ldsm4(qa[3], qBase + (uint32_t)((BQ * 32 + offA32(qr, 2 + c8hi)) * 2));
    }
  }
  // K/V staging reuses the Q tile. Order the last cross-lane ldmatrix
  // reads before any lane starts writing the same shared addresses.
  if constexpr (WARPS > 1) __syncthreads();
  else __syncwarp();

  // Precompute clamped row pointers outside the K loop so full-tile bias/mask loads are branchless.
  const int i0 = q0 + warp * 16 + g;
  const int i1 = i0 + 8;
  const bool qv0 = i0 < Lq;
  const bool qv1 = i1 < Lq;
  const int i0c = qv0 ? i0 : (Lq - 1);
  const int i1c = qv1 ? i1 : (Lq - 1);

  const bool hasBiasH = (p.biasH != nullptr);
  const bool hasBiasF = (!hasBiasH) && (p.bias != nullptr);
  const long long boHead = (hasBiasH || hasBiasF)
      ? ((long long)(b % p.bP) * p.bB + (long long)h * p.bH)
      : 0LL;
  const long long bK = p.bK;
  const long long bK8 = bK * 8LL;
  const float* bF0 = hasBiasF ? (p.bias + boHead + (long long)i0c * p.bQ + (long long)(2 * tig) * bK) : nullptr;
  const float* bF1 = hasBiasF ? (p.bias + boHead + (long long)i1c * p.bQ + (long long)(2 * tig) * bK) : nullptr;
  const half* bH0 = hasBiasH ? (p.biasH + boHead + (long long)i0c * p.bQ + (long long)(2 * tig) * bK) : nullptr;
  const half* bH1 = hasBiasH ? (p.biasH + boHead + (long long)i1c * p.bQ + (long long)(2 * tig) * bK) : nullptr;

  const bool hasMask = (p.mask != nullptr);
  const bool maskRowIndep = hasMask && (p.mQ == 0);
  const float* maskBatch = hasMask ? (p.mask + (long long)(b % p.mP) * p.mB) : nullptr;
  const float* maskRow0 = (hasMask && !maskRowIndep) ? (maskBatch + (long long)i0c * p.mQ) : nullptr;
  const float* maskRow1 = (hasMask && !maskRowIndep) ? (maskBatch + (long long)i1c * p.mQ) : nullptr;

  const float* kb = p.k + (size_t)b * Lk * p.ldk + (size_t)h * D;
  const float* vb = p.v + (size_t)b * Lk * p.ldv + (size_t)h * D;
  const long long ldk = p.ldk;
  const long long ldv = p.ldv;

  // Precompute per-thread K/V staging offsets (pure power-of-2 bit shifts for all DP in {32, 48, 64}).
  constexpr int PLANE_A_CHUNKS = BK * 8;  // 256 float4 chunks for cols 0..31
  constexpr int PA_ITERS = PLANE_A_CHUNKS / NT;
  constexpr int PA_RSTEP = NT >> 3;
  const int paR0 = tid >> 3;
  const int paCol = (tid & 7) * 4;
  const float* kbA = kb + (size_t)paR0 * ldk + paCol;
  const float* vbA = vb + (size_t)paR0 * ldv + paCol;
  const size_t kStepRowA = (size_t)PA_RSTEP * ldk;
  const size_t vStepRowA = (size_t)PA_RSTEP * ldv;

  constexpr int PLANE_B_CHUNKS = (DP == 48) ? (BK * 4) : (BK * 8);
  constexpr int PB_ITERS = (DP == 32) ? 0 : (PLANE_B_CHUNKS / NT);
  constexpr int PB_RSTEP = (DP == 48) ? (NT >> 2) : (NT >> 3);
  const int pbR0 = (DP == 48) ? (tid >> 2) : (tid >> 3);
  const int pbCol = 32 + ((DP == 48) ? ((tid & 3) * 4) : ((tid & 7) * 4));
  const float* kbB = (DP == 32) ? nullptr : (kb + (size_t)pbR0 * ldk + pbCol);
  const float* vbB = (DP == 32) ? nullptr : (vb + (size_t)pbR0 * ldv + pbCol);
  const size_t kStepRowB = (size_t)PB_RSTEP * ldk;
  const size_t vStepRowB = (size_t)PB_RSTEP * ldv;

  const size_t kStepTile = (size_t)BK * ldk;
  const size_t vStepTile = (size_t)BK * ldv;

  auto stageKVFull = [&](int j0, int st, const float* kPtrA, const float* vPtrA,
                         const float* kPtrB, const float* vPtrB) {
    half* Kst = kvSmem + st * STAGE_HALF;
    half* Vst = Kst + KV_HALF;
#pragma unroll 2
    for (int k = 0; k < PA_ITERS; ++k) {
      const int r = paR0 + k * PA_RSTEP;
      const float4 fk = *reinterpret_cast<const float4*>(kPtrA + (size_t)k * kStepRowA);
      const float4 fv = *reinterpret_cast<const float4*>(vPtrA + (size_t)k * vStepRowA);
      const int off = offA32(r, paCol >> 3) + (paCol & 7);
      *reinterpret_cast<uint2*>(Kst + off) = make_uint2(
          ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y))),
          ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w))));
      *reinterpret_cast<uint2*>(Vst + off) = make_uint2(
          ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y))),
          ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w))));
    }
    if constexpr (DP > 32) {
#pragma unroll 2
      for (int k = 0; k < PB_ITERS; ++k) {
        const int r = pbR0 + k * PB_RSTEP;
        const float4 fk = *reinterpret_cast<const float4*>(kPtrB + (size_t)k * kStepRowB);
        const float4 fv = *reinterpret_cast<const float4*>(vPtrB + (size_t)k * vStepRowB);
        const int off = swizElem<DP>(r, pbCol, BK);
        *reinterpret_cast<uint2*>(Kst + off) = make_uint2(
            ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y))),
            ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w))));
        *reinterpret_cast<uint2*>(Vst + off) = make_uint2(
            ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y))),
            ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w))));
      }
    }
    if (maskRowIndep && tid < 32) {
      const bool mOk = maskBatch[(long long)(j0 + tid) * p.mK] != 0.f;
      const uint32_t bits = __ballot_sync(0xffffffffu, mOk);
      if (tid == 0) maskBitsS[st] = bits;
    }
  };

  auto stageKVTail = [&](int j0, int st, const float* kPtrA, const float* vPtrA,
                         const float* kPtrB, const float* vPtrB) {
    half* Kst = kvSmem + st * STAGE_HALF;
    half* Vst = Kst + KV_HALF;
#pragma unroll 2
    for (int k = 0; k < PA_ITERS; ++k) {
      const int r = paR0 + k * PA_RSTEP;
      const int j = j0 + r;
      uint2 pk = make_uint2(0u, 0u);
      uint2 pv = make_uint2(0u, 0u);
      if (j < Lk && paCol < D) {
        const float4 fk = *reinterpret_cast<const float4*>(kPtrA + (size_t)k * kStepRowA);
        const float4 fv = *reinterpret_cast<const float4*>(vPtrA + (size_t)k * vStepRowA);
        pk.x = ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y)));
        pk.y = ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w)));
        pv.x = ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y)));
        pv.y = ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w)));
      }
      const int off = offA32(r, paCol >> 3) + (paCol & 7);
      *reinterpret_cast<uint2*>(Kst + off) = pk;
      *reinterpret_cast<uint2*>(Vst + off) = pv;
    }
    if constexpr (DP > 32) {
#pragma unroll 2
      for (int k = 0; k < PB_ITERS; ++k) {
        const int r = pbR0 + k * PB_RSTEP;
        const int j = j0 + r;
        uint2 pk = make_uint2(0u, 0u);
        uint2 pv = make_uint2(0u, 0u);
        if (j < Lk && pbCol < D) {
          const float4 fk = *reinterpret_cast<const float4*>(kPtrB + (size_t)k * kStepRowB);
          const float4 fv = *reinterpret_cast<const float4*>(vPtrB + (size_t)k * vStepRowB);
          pk.x = ofAsU32(__float22half2_rn(make_float2(fk.x, fk.y)));
          pk.y = ofAsU32(__float22half2_rn(make_float2(fk.z, fk.w)));
          pv.x = ofAsU32(__float22half2_rn(make_float2(fv.x, fv.y)));
          pv.y = ofAsU32(__float22half2_rn(make_float2(fv.z, fv.w)));
        }
        const int off = swizElem<DP>(r, pbCol, BK);
        *reinterpret_cast<uint2*>(Kst + off) = pk;
        *reinterpret_cast<uint2*>(Vst + off) = pv;
      }
    }
    if (maskRowIndep && tid < 32) {
      const int mj = j0 + tid;
      const bool mOk = (mj < Lk) && (maskBatch[(long long)mj * p.mK] != 0.f);
      const uint32_t bits = __ballot_sync(0xffffffffu, mOk);
      if (tid == 0) maskBitsS[st] = bits;
    }
  };

  float o[ED8][4];
#pragma unroll
  for (int et = 0; et < ED8; ++et) {
    o[et][0] = 0.f; o[et][1] = 0.f; o[et][2] = 0.f; o[et][3] = 0.f;
  }
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  const int numTiles = (Lk + BK - 1) / BK;
  if (numTiles > 0) {
    if (fullD && BK <= Lk) stageKVFull(0, 0, kbA, vbA, kbB, vbB);
    else stageKVTail(0, 0, kbA, vbA, kbB, vbB);
    __syncthreads();
  }

  const uint32_t smBase = sptr(kvSmem);
  const int vRowBase = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vC = lane >> 4;
  const int kRowL = lane & 7;
  const int kC8 = lane >> 3;

  for (int tile = 0; tile < numTiles; ++tile) {
    const int cur = tile & 1;
    const int j0 = tile * BK;
    const bool fullTile = (j0 + BK <= Lk);
    const uint32_t kBase = smBase + (uint32_t)(cur * STAGE_HALF * 2);
    const uint32_t vBase = kBase + (uint32_t)(KV_HALF * 2);
    const uint32_t mBits = maskRowIndep ? maskBitsS[cur] : 0xffffffffu;

    // 2) Q * K^T in exact FP32.
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }

    if constexpr (DP == 32) {
      uint32_t ka[2][4];
      ldsm4(ka[0], kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt & 1;
        if (nt + 1 < 4) ldsm4(ka[c ^ 1], kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0], ka[c][0], ka[c][1]);
        mma16816f32(s[nt], qa[1], ka[c][2], ka[c][3]);
      }
    } else if constexpr (DP == 48) {
      const uint32_t kBaseB = kBase + (uint32_t)(BK * 32 * 2);
      const int kbRow = (lane >> 4) * 8 + kRowL;
      const int kbC8 = kC8 & 1;
      uint32_t ka0[4], ka1[4], kb0[4];
      ldsm4(ka0, kBase + (uint32_t)(offA32(kRowL, kC8) * 2));
      ldsm4(kb0, kBaseB + (uint32_t)(offB16(kbRow, kbC8) * 2));
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        ldsm4(ka1, kBase + (uint32_t)(offA32((nt + 1) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
        mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
        mma16816f32(s[nt], qa[2], kb0[0], kb0[1]);
        if (nt + 2 < 4) ldsm4(ka0, kBase + (uint32_t)(offA32((nt + 2) * 8 + kRowL, kC8) * 2));
        mma16816f32(s[nt + 1], qa[0], ka1[0], ka1[1]);
        mma16816f32(s[nt + 1], qa[1], ka1[2], ka1[3]);
        mma16816f32(s[nt + 1], qa[2], kb0[2], kb0[3]);
        if (nt + 2 < 4) ldsm4(kb0, kBaseB + (uint32_t)(offB16((nt + 2) * 8 + kbRow, kbC8) * 2));
      }
    } else {  // DP == 64
      const uint32_t kBase1 = kBase + (uint32_t)(BK * 32 * 2);
      uint32_t ka0[4], ka1[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const uint32_t off = (uint32_t)(offA32(nt * 8 + kRowL, kC8) * 2);
        ldsm4(ka0, kBase + off);
        ldsm4(ka1, kBase1 + off);
        mma16816f32(s[nt], qa[0], ka0[0], ka0[1]);
        mma16816f32(s[nt], qa[1], ka0[2], ka0[3]);
        mma16816f32(s[nt], qa[2], ka1[0], ka1[1]);
        mma16816f32(s[nt], qa[3], ka1[2], ka1[3]);
      }
    }

    // 3) Hoisted branchless bias + mask application (zero per-element control flow on full tiles).
    if (fullTile) {
      if (hasBiasH) {
        const half* p0 = bH0;
        const half* p1 = bH1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = fmaf(__half2float(p0[0]), kLog2e, s[nt][0]);
          s[nt][1] = fmaf(__half2float(p0[bK]), kLog2e, s[nt][1]);
          s[nt][2] = fmaf(__half2float(p1[0]), kLog2e, s[nt][2]);
          s[nt][3] = fmaf(__half2float(p1[bK]), kLog2e, s[nt][3]);
          p0 += bK8;
          p1 += bK8;
        }
      } else if (hasBiasF) {
        const float* p0 = bF0;
        const float* p1 = bF1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = fmaf(p0[0], kLog2e, s[nt][0]);
          s[nt][1] = fmaf(p0[bK], kLog2e, s[nt][1]);
          s[nt][2] = fmaf(p1[0], kLog2e, s[nt][2]);
          s[nt][3] = fmaf(p1[bK], kLog2e, s[nt][3]);
          p0 += bK8;
          p1 += bK8;
        }
      }
      if (maskRowIndep) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int k0 = nt * 8 + tig * 2;
          const bool okA = ((mBits >> k0) & 1u) != 0u;
          const bool okB = ((mBits >> (k0 + 1)) & 1u) != 0u;
          s[nt][0] = okA ? s[nt][0] : -INFINITY;
          s[nt][1] = okB ? s[nt][1] : -INFINITY;
          s[nt][2] = okA ? s[nt][2] : -INFINITY;
          s[nt][3] = okB ? s[nt][3] : -INFINITY;
        }
      } else if (hasMask) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jA = j0 + nt * 8 + tig * 2;
          const int jB = jA + 1;
          s[nt][0] = (maskRow0[(long long)jA * p.mK] != 0.f) ? s[nt][0] : -INFINITY;
          s[nt][1] = (maskRow0[(long long)jB * p.mK] != 0.f) ? s[nt][1] : -INFINITY;
          s[nt][2] = (maskRow1[(long long)jA * p.mK] != 0.f) ? s[nt][2] : -INFINITY;
          s[nt][3] = (maskRow1[(long long)jB * p.mK] != 0.f) ? s[nt][3] : -INFINITY;
        }
      }
    } else {
      // Final partial tile (j0 + BK > Lk): bounds-checked loads.
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int k0 = nt * 8 + tig * 2;
        const int jA = j0 + k0;
        const int jB = jA + 1;
        const bool inA = jA < Lk;
        const bool inB = jB < Lk;
        bool okA0, okB0, okA1, okB1;
        if (maskRowIndep) {
          okA0 = okA1 = ((mBits >> k0) & 1u) != 0u;
          okB0 = okB1 = ((mBits >> (k0 + 1)) & 1u) != 0u;
        } else if (!hasMask) {
          okA0 = okA1 = inA;
          okB0 = okB1 = inB;
        } else {
          okA0 = inA && (maskRow0[(long long)jA * p.mK] != 0.f);
          okB0 = inB && (maskRow0[(long long)jB * p.mK] != 0.f);
          okA1 = inA && (maskRow1[(long long)jA * p.mK] != 0.f);
          okB1 = inB && (maskRow1[(long long)jB * p.mK] != 0.f);
        }
        const long long o0 = (long long)nt * bK8;
        const long long o1 = o0 + bK;
        if (hasBiasH) {
          s[nt][0] = okA0 ? fmaf(__half2float(bH0[o0]), kLog2e, s[nt][0]) : -INFINITY;
          s[nt][1] = okB0 ? fmaf(__half2float(bH0[o1]), kLog2e, s[nt][1]) : -INFINITY;
          s[nt][2] = okA1 ? fmaf(__half2float(bH1[o0]), kLog2e, s[nt][2]) : -INFINITY;
          s[nt][3] = okB1 ? fmaf(__half2float(bH1[o1]), kLog2e, s[nt][3]) : -INFINITY;
        } else if (hasBiasF) {
          s[nt][0] = okA0 ? fmaf(bF0[o0], kLog2e, s[nt][0]) : -INFINITY;
          s[nt][1] = okB0 ? fmaf(bF0[o1], kLog2e, s[nt][1]) : -INFINITY;
          s[nt][2] = okA1 ? fmaf(bF1[o0], kLog2e, s[nt][2]) : -INFINITY;
          s[nt][3] = okB1 ? fmaf(bF1[o1], kLog2e, s[nt][3]) : -INFINITY;
        } else {
          s[nt][0] = okA0 ? s[nt][0] : -INFINITY;
          s[nt][1] = okB0 ? s[nt][1] : -INFINITY;
          s[nt][2] = okA1 ? s[nt][2] : -INFINITY;
          s[nt][3] = okB1 ? s[nt][3] : -INFINITY;
        }
      }
    }

    if (hasBiasH) { bH0 += (long long)BK * bK; bH1 += (long long)BK * bK; }
    else if (hasBiasF) { bF0 += (long long)BK * bK; bF1 += (long long)BK * bK; }

    // 4) Exact FP32 online softmax with warp-uniform rescale skip & strict NaN/Inf propagation.
    float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
    mx0 = fmaxf(mx0, fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
    mx1 = fmaxf(mx1, fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float mNew0 = fmaxf(m0, mx0);
    const float mNew1 = fmaxf(m1, mx1);
    const bool r0 = (m0 != -INFINITY) && (mNew0 != m0);
    const bool r1 = (m1 != -INFINITY) && (mNew1 != m1);
    if (__any_sync(0xffffffffu, r0 || r1)) {
      const float alpha0 = r0 ? exp2f(m0 - mNew0) : 1.f;
      const float alpha1 = r1 ? exp2f(m1 - mNew1) : 1.f;
      l0 *= alpha0;
      l1 *= alpha1;
#pragma unroll
      for (int et = 0; et < ED8; ++et) {
        o[et][0] *= alpha0;
        o[et][1] *= alpha0;
        o[et][2] *= alpha1;
        o[et][3] *= alpha1;
      }
    }
    m0 = mNew0;
    m1 = mNew1;

    // Branchless all-masked-safe shift: if m == -INF, subtracting 0 keeps -INF -> exp2(-INF)=0
    // while preserving NaN - 0 = NaN -> exp2(NaN)=NaN.
    const float mSafe0 = (m0 == -INFINITY) ? 0.f : m0;
    const float mSafe1 = (m1 == -INFINITY) ? 0.f : m1;

    // 5) Overlapped V ldmatrix prefetch + FP32 exp2f + FP32 row sum + FP32 P*V HMMA.
    float pSum0 = 0.f, pSum1 = 0.f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int vRow = t * 16 + vRowBase;
      uint32_t va0[4], va1[4];
      ldsm4t(va0, vBase + (uint32_t)(offA32(vRow, vC) * 2));
      ldsm4t(va1, vBase + (uint32_t)(offA32(vRow, 2 + vC) * 2));

      const int nA = 2 * t;
      const int nB = 2 * t + 1;
      const float pA0 = exp2f(s[nA][0] - mSafe0);
      const float pA1 = exp2f(s[nA][1] - mSafe0);
      const float pA2 = exp2f(s[nA][2] - mSafe1);
      const float pA3 = exp2f(s[nA][3] - mSafe1);
      const float pB0 = exp2f(s[nB][0] - mSafe0);
      const float pB1 = exp2f(s[nB][1] - mSafe0);
      const float pB2 = exp2f(s[nB][2] - mSafe1);
      const float pB3 = exp2f(s[nB][3] - mSafe1);

      pSum0 += (pA0 + pA1) + (pB0 + pB1);
      pSum1 += (pA2 + pA3) + (pB2 + pB3);

      uint32_t pa[4];
      pa[0] = ofAsU32(__float22half2_rn(make_float2(pA0, pA1)));
      pa[1] = ofAsU32(__float22half2_rn(make_float2(pA2, pA3)));
      pa[2] = ofAsU32(__float22half2_rn(make_float2(pB0, pB1)));
      pa[3] = ofAsU32(__float22half2_rn(make_float2(pB2, pB3)));

      mma16816f32(o[0], pa, va0[0], va0[1]);
      mma16816f32(o[1], pa, va0[2], va0[3]);
      mma16816f32(o[2], pa, va1[0], va1[1]);
      mma16816f32(o[3], pa, va1[2], va1[3]);

      if constexpr (DP == 48) {
        uint32_t vb0[4];
        ldsm4t(vb0, vBase + (uint32_t)((BK * 32 + offB16(vRow, vC)) * 2));
        mma16816f32(o[4], pa, vb0[0], vb0[1]);
        mma16816f32(o[5], pa, vb0[2], vb0[3]);
      } else if constexpr (DP == 64) {
        const uint32_t vBase1 = vBase + (uint32_t)(BK * 32 * 2);
        uint32_t vb0[4], vb1[4];
        ldsm4t(vb0, vBase1 + (uint32_t)(offA32(vRow, vC) * 2));
        ldsm4t(vb1, vBase1 + (uint32_t)(offA32(vRow, 2 + vC) * 2));
        mma16816f32(o[4], pa, vb0[0], vb0[1]);
        mma16816f32(o[5], pa, vb0[2], vb0[3]);
        mma16816f32(o[6], pa, vb1[0], vb1[1]);
        mma16816f32(o[7], pa, vb1[2], vb1[3]);
      }
    }

    pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 1);
    pSum0 += __shfl_xor_sync(0xffffffffu, pSum0, 2);
    pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 1);
    pSum1 += __shfl_xor_sync(0xffffffffu, pSum1, 2);
    l0 += pSum0;
    l1 += pSum1;

    // 6) Stage next tile into the idle SMEM buffer (1 __syncthreads() per tile).
    if (tile + 1 < numTiles) {
      kbA += kStepTile;
      vbA += vStepTile;
      if constexpr (DP > 32) { kbB += kStepTile; vbB += vStepTile; }
      const int nextJ0 = j0 + BK;
      if (fullD && nextJ0 + BK <= Lk) stageKVFull(nextJ0, cur ^ 1, kbA, vbA, kbB, vbB);
      else stageKVTail(nextJ0, cur ^ 1, kbA, vbA, kbB, vbB);
      __syncthreads();
    }
  }

  // 7) Normalize & vectorized float2 epilogue (preserves NaN if l == NaN; outputs 0 if l == 0).
  const float inv0 = (l0 == 0.f) ? 0.f : (1.f / l0);
  const float inv1 = (l1 == 0.f) ? 0.f : (1.f / l1);

  if (qv0) {
    float* out0 = p.o + ((size_t)b * Lq + i0) * p.ldo + (size_t)h * D;
#pragma unroll
    for (int et = 0; et < ED8; ++et) {
      const int c = et * 8 + tig * 2;
      if (c + 1 < D) {
        *reinterpret_cast<float2*>(out0 + c) = make_float2(o[et][0] * inv0, o[et][1] * inv0);
      } else if (c < D) {
        out0[c] = o[et][0] * inv0;
      }
    }
  }
  if (qv1) {
    float* out1 = p.o + ((size_t)b * Lq + i1) * p.ldo + (size_t)h * D;
#pragma unroll
    for (int et = 0; et < ED8; ++et) {
      const int c = et * 8 + tig * 2;
      if (c + 1 < D) {
        *reinterpret_cast<float2*>(out1 + c) = make_float2(o[et][2] * inv1, o[et][3] * inv1);
      } else if (c < D) {
        out1[c] = o[et][2] * inv1;
      }
    }
  }
#else
  (void)p;
#endif  // __CUDA_ARCH__ >= 800
}

// Rule 5 (loaded-code portability): probe cudaFuncGetAttributes ptxVersion >= 80 outside capture.
inline bool ready() {
  static LF_TLS int state = -1;
  if (state >= 0) return state == 1;
  if (capturingNow()) return false;
  cudaFuncAttributes a{};
  cudaError_t err = cudaFuncGetAttributes(&a, ofoldFlash80K<32, 4>);
  if (err != cudaSuccess) {
    cudaGetLastError();
    state = 0;
    return false;
  }
  state = (a.ptxVersion >= 80) ? 1 : 0;
  if (LF_OFOLD_FLASH80_SMS && state) (void)gemm16Sms();  // cache before graph capture
  return state == 1;
}

template <int DP>
inline void launchDP(const ofo::AttnP& p) {
  int warps;
  if (p.Lq <= 16) {
    warps = 1;
  } else if (p.Lq <= 32) {
    warps = 2;
  } else {
    const size_t n4 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 63) / 64);
    const size_t n2 = (size_t)p.B * (size_t)p.H * (size_t)((p.Lq + 31) / 32);
    // Scale down from the A100's blocks per SM. Keep its choice on
    // larger cards, where splitting a tile can double K/V reads.
    constexpr unsigned ref = 108;
    const unsigned sms = LF_OFOLD_FLASH80_SMS ? std::min(ref, (unsigned)gemm16Sms()) : ref;
    if (n4 >= (320ull * sms + ref - 1) / ref) warps = 4;
    else if (n2 >= (290ull * sms + ref - 1) / ref) warps = 2;
    else warps = 1;
  }
  if (warps == 4) {
    dim3 grid(p.H, (p.Lq + 63) / 64, p.B);
    ofoldFlash80K<DP, 4><<<grid, 128, 0, STREAM>>>(p);
  } else if (warps == 2) {
    dim3 grid(p.H, (p.Lq + 31) / 32, p.B);
    ofoldFlash80K<DP, 2><<<grid, 64, 0, STREAM>>>(p);
  } else {
    dim3 grid(p.H, (p.Lq + 15) / 16, p.B);
    ofoldFlash80K<DP, 1><<<grid, 32, 0, STREAM>>>(p);
  }
}

inline bool tryLaunch(const ofo::AttnP& p) {
  if (p.D <= 0 || p.D > 64 || p.Lk <= 0 || p.Lq <= 0 || p.B <= 0 || p.H <= 0) return false;
  if (p.B > 65535 || p.H > 65535 || p.Lq > 65535 * 16) return false;
  if ((p.biasH || p.bias) && p.bP <= 0) return false;
  if (p.mask && p.mP <= 0) return false;
  // Require 16-byte alignment & D/stride multiple of 4 for coalesced float4 loads and float2 stores.
  if ((p.D & 3) != 0 || ((p.ldq | p.ldk | p.ldv | p.ldo) & 3) != 0) return false;
  if ((((uintptr_t)p.q | (uintptr_t)p.k | (uintptr_t)p.v | (uintptr_t)p.o) & 15u) != 0) return false;
  if (!ready()) return false;
  if (p.D <= 32) launchDP<32>(p);
  else if (p.D <= 48) launchDP<48>(p);
  else launchDP<64>(p);
  return true;
}

}  // namespace ofoldFlash80

#endif  // LF_OFOLD_FLASH80
