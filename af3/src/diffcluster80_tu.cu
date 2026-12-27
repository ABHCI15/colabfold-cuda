// diffcluster80_tu.cu - Separate translation unit for evolved DiffCluster48 diffusion token attention (sm_80+).
// Zero spills across sm_80, sm_86, sm_89; multi-sample pocket-safe refresh; RS=5/4/1 zero-waste fast kernel.
#include "diffcluster80.h"

#if LF_DIFF_CLUSTER80
#include <cmath>

namespace diffcluster80 {
namespace {

static constexpr float LOG2E = 1.4426950408889634f;
static constexpr uint32_t DC_K_ROW = 4608u;
static constexpr uint32_t DC_B_A   = 1024u;
template <int RS> static constexpr uint32_t dcSmemBytes() { return (uint32_t)(2 * RS) * DC_K_ROW + 1536u; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t sptr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u)); return r; }
__device__ __forceinline__ void cp16u(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int offA32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int offB16(int r, int c8) { return r * 16 + ((c8 ^ ((r >> 2) & 1)) << 3); }
#endif

// Refresh 1: per-block V norm & head stdK/stdV + zero p_blk (int32 fixed-point for bit-exact determinism!)
static constexpr float FP_SCALE_P  = 16777216.0f;  // 2^24 (p in [0, 1] -> fits in int32, sum <= 2^24!)
static constexpr float FP_SCALE_KV = 65536.0f;     // 2^16 (K/V/Bias sums -> fits in int32, 1.5e-5 precision!)

__global__ void dc_vnorm_std_k(
    const half* __restrict__ qkvg,
    float* __restrict__ vn_blk,
    int* __restrict__ p_blk_fp,
    float* __restrict__ head_inv,
    int S, int N, int NK) {
  const int h = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;
  const float inv_s = 1.0f / (float)max(S, 1);

  __shared__ float s_red[8][5];
  float ks = 0, k2 = 0, vs = 0, v2 = 0, vns = 0;

  for (int kb = tid; kb < NK; kb += blockDim.x) {
    int k0 = kb * BK_SUB, k1 = min(N, k0 + BK_SUB);
    float bvn = 0.0f;
    for (int s = 0; s < S; ++s) {
      const half* base = qkvg + (size_t)s * N * W4 + h * D_HEAD;
      for (int k = k0; k < k1; ++k) {
        const half2* kp = reinterpret_cast<const half2*>(base + (size_t)k * W4 + Wd);
        const half2* vp = reinterpret_cast<const half2*>(base + (size_t)k * W4 + 2 * Wd);
        float n2 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 24; ++d) {
          float2 kf = __half22float2(kp[d]);
          float2 vf = __half22float2(vp[d]);
          ks += kf.x + kf.y; k2 += kf.x * kf.x + kf.y * kf.y;
          vs += vf.x + vf.y; v2 += vf.x * vf.x + vf.y * vf.y;
          n2 += vf.x * vf.x + vf.y * vf.y;
        }
        bvn += sqrtf(n2 + 1e-8f);
      }
    }
    bvn *= inv_s;
    vn_blk[(size_t)h * NK + kb] = bvn / (float)max(k1 - k0, 1);
    p_blk_fp[(size_t)h * NK + kb] = 0;
    vns += bvn;
  }
  for (int off = 16; off > 0; off >>= 1) {
    ks += __shfl_down_sync(0xffffffffu, ks, off); k2 += __shfl_down_sync(0xffffffffu, k2, off);
    vs += __shfl_down_sync(0xffffffffu, vs, off); v2 += __shfl_down_sync(0xffffffffu, v2, off);
    vns += __shfl_down_sync(0xffffffffu, vns, off);
  }
  if ((tid & 31) == 0) {
    int w = tid >> 5;
    s_red[w][0] = ks; s_red[w][1] = k2; s_red[w][2] = vs; s_red[w][3] = v2; s_red[w][4] = vns;
  }
  __syncthreads();
  float tks = 0, tk2 = 0, tvs = 0, tv2 = 0, tvns = 0;
  for (int w = 0; w < 8; ++w) {
    tks += s_red[w][0]; tk2 += s_red[w][1]; tvs += s_red[w][2]; tv2 += s_red[w][3]; tvns += s_red[w][4];
  }
  float inv_m = 1.0f / fmaxf(tvns / (float)max(N, 1), 1e-6f);
  for (int kb = tid; kb < NK; kb += blockDim.x) vn_blk[(size_t)h * NK + kb] *= inv_m;
  if (tid == 0) {
    float inv_nd = 1.0f / (float)((size_t)max(S, 1) * N * D_HEAD);
    float stdK = sqrtf(fmaxf(tk2 * inv_nd - (tks * inv_nd) * (tks * inv_nd), 1e-8f)) + 1e-6f;
    float stdV = sqrtf(fmaxf(tv2 * inv_nd - (tvs * inv_nd) * (tvs * inv_nd), 1e-8f)) + 1e-6f;
    head_inv[h * 2 + 0] = 1.0f / stdK;
    head_inv[h * 2 + 1] = 0.5f / stdV;
  }
}

// Refresh 2 (Tensor Core, Multi-Sample Pocket-Safe!):
//   Loops over samples s = 0..S-1 (or up to 5 samples) accumulating mean p_sum[kb] across all samples
//   so every sample's binding pocket / interface is covered in blkIdx while keeping shared-bias speed!
__global__ void __launch_bounds__(32, 8)
dc_stats_tc_k(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    const float* __restrict__ qBias,
    const float* __restrict__ vn_blk,
    int* __restrict__ p_blk_fp,
    uint16_t* __restrict__ blkIdx,
    uint8_t* __restrict__ tileMode,
    int S, int N, int stride, int NQ, int NK, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int qt = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int lane = (int)threadIdx.x;
  const int q0 = qt * QB;
  const int q_cnt = min(QB, N - q0);
  if (q_cnt <= 0) return;

  const int mg = lane >> 2, tig = lane & 3;
  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;
  const half* biasH = bias + (size_t)h * N * stride;
  const bool strideAligned = ((stride & 7) == 0);

  __shared__ __align__(16) unsigned char sm[4608 + 1536];
  __shared__ float s_psum[MAX_NK];
  __shared__ float s_rank[MAX_NK];
  __shared__ uint16_t s_sel[MAX_FINE_SUBS];
  const uint32_t sb = sptr(sm);
  constexpr uint32_t OFF_B = 4608u;
  constexpr uint32_t B_A   = 1024u;

  for (int kb = lane; kb < NK; kb += 32) s_psum[kb] = 0.0f;
  __syncwarp();

  const int rA = lane >> 2, cA = lane & 3;
  const int rB = lane >> 1, cB = lane & 1;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  const uint32_t kRdA = sb + (uint32_t)(offA32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB = sb + 3072u + (uint32_t)(offB16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  const int nTiles = (N + 47) / 48;
  const int sCheck = max(S, 1);  // all S samples vote symmetrically on kept blocks (permutation-invariant!)
  const float inv_s = 1.0f / (float)sCheck;
  const float inv_qcnt = 1.0f / (float)q_cnt;
  const float inv_nq   = 1.0f / (float)NQ;
  const float qsc = scale * LOG2E;

  for (int s = 0; s < sCheck; ++s) {
    const half* qkvgH = qkvg + (size_t)s * N * W4 + h * D_HEAD;
    {
      int qA0 = q0 + rA, qA1 = q0 + rA + 8, qB0 = q0 + rB;
      *reinterpret_cast<uint4*>(sm + (size_t)offA32(rA, cA) * 2) =
          (qA0 < N) ? *reinterpret_cast<const uint4*>(qkvgH + (size_t)qA0 * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(sm + (size_t)offA32(rA + 8, cA) * 2) =
          (qA1 < N) ? *reinterpret_cast<const uint4*>(qkvgH + (size_t)qA1 * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(sm + B_A + (size_t)offB16(rB, cB) * 2) =
          (qB0 < N) ? *reinterpret_cast<const uint4*>(qkvgH + (size_t)qB0 * W4 + 32 + cB * 8) : make_uint4(0, 0, 0, 0);
    }
    __syncwarp();

    uint32_t qa[3][4];
    ldsm4u(qa[0], sb + (uint32_t)(offA32(qRowL, qColL) * 2));
    ldsm4u(qa[1], sb + (uint32_t)(offA32(qRowL, 2 + qColL) * 2));
    ldsm4u(qa[2], sb + B_A + (uint32_t)(offB16(qRowL, qColL) * 2));
    if (qBias) {
      float2 qb0[3], qb1[3];
      #pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        int e = h * D_HEAD + ks * 16 + tig * 2;
        qb0[ks] = make_float2(qBias[e], qBias[e + 1]);
        qb1[ks] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
      #pragma unroll
      for (int ks = 0; ks < 3; ++ks)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          float2 f0 = __half22float2(asH2(qa[ks][r])), f1 = __half22float2(asH2(qa[ks][r + 2]));
          qa[ks][r]     = pack2((f0.x + qb0[ks].x) * qsc, (f0.y + qb0[ks].y) * qsc);
          qa[ks][r + 2] = pack2((f1.x + qb1[ks].x) * qsc, (f1.y + qb1[ks].y) * qsc);
        }
    } else {
      const __half2 hsc = __float2half2_rn(qsc);
      #pragma unroll
      for (int ks = 0; ks < 3; ++ks)
        #pragma unroll
        for (int e = 0; e < 4; ++e) qa[ks][e] = asU32(__hmul2(asH2(qa[ks][e]), hsc));
    }
    __syncwarp();

    auto loadTileKB = [&](int j0) {
      #pragma unroll
      for (int s6 = 0; s6 < 6; ++s6) {
        int row = s6 * 8 + rA, pk = j0 + row;
        cp16u(sb + (uint32_t)(offA32(row, cA) * 2), (pk < N) ? (qkvgH + (size_t)pk * W4 + Wd + cA * 8) : qkvgH, pk < N);
      }
      #pragma unroll
      for (int s3 = 0; s3 < 3; ++s3) {
        int row = s3 * 16 + rB, pk = j0 + row;
        cp16u(sb + 3072u + (uint32_t)(offB16(row, cB) * 2), (pk < N) ? (qkvgH + (size_t)pk * W4 + Wd + 32 + cB * 8) : qkvgH, pk < N);
      }
      #pragma unroll
      for (int step = 0; step < 2; ++step) {
        int qr = rA + step * 8, gq = q0 + qr, pk0 = j0 + cA * 8;
        uint32_t bOff = OFF_B + (uint32_t)(offA32(qr, cA) * 2);
        if (strideAligned && gq < N && pk0 + 8 <= N) {
          cp16u(sb + bOff, biasH + (size_t)gq * stride + pk0, true);
        } else {
          half* dst = reinterpret_cast<half*>(sm + bOff);
          half ninf = __float2half(-1e4f);
          for (int j = 0; j < 8; ++j) dst[j] = (gq < N && pk0 + j < N) ? biasH[(size_t)gq * stride + pk0 + j] : ninf;
        }
      }
      {
        int qr = rB, gq = q0 + qr, pk0 = j0 + 32 + cB * 8;
        uint32_t bOff = OFF_B + B_A + (uint32_t)(offB16(qr, cB) * 2);
        if (strideAligned && gq < N && pk0 + 8 <= N) {
          cp16u(sb + bOff, biasH + (size_t)gq * stride + pk0, true);
        } else {
          half* dst = reinterpret_cast<half*>(sm + bOff);
          half ninf = __float2half(-1e4f);
          for (int j = 0; j < 8; ++j) dst[j] = (gq < N && pk0 + j < N) ? biasH[(size_t)gq * stride + pk0 + j] : ninf;
        }
      }
      cpCommit();
      cpWait<0>();
      __syncwarp();
    };

    auto computeSh = [&](uint32_t (&sh)[6][2]) {
      uint32_t b0[4], b1[4], b2[4];
      ldsm4u(b0, sb + OFF_B + (uint32_t)(offA32(qRowL, qColL) * 2));
      ldsm4u(b1, sb + OFF_B + (uint32_t)(offA32(qRowL, 2 + qColL) * 2));
      ldsm4u(b2, sb + OFF_B + B_A + (uint32_t)(offB16(qRowL, qColL) * 2));
      sh[0][0] = b0[0]; sh[0][1] = b0[1]; sh[1][0] = b0[2]; sh[1][1] = b0[3];
      sh[2][0] = b1[0]; sh[2][1] = b1[1]; sh[3][0] = b1[2]; sh[3][1] = b1[3];
      sh[4][0] = b2[0]; sh[4][1] = b2[1]; sh[5][0] = b2[2]; sh[5][1] = b2[3];
      uint32_t ka0[4], ka1[4], kb[4];
      ldsm4u(ka0, kRdA); ldsm4u(kb, kRdB);
      #pragma unroll
      for (int nt = 0; nt < 6; nt += 2) {
        ldsm4u(ka1, kRdA + (uint32_t)((nt + 1) * 512));
        mma16816h(sh[nt], qa[0], ka0[0], ka0[1]);
        mma16816h(sh[nt], qa[1], ka0[2], ka0[3]);
        mma16816h(sh[nt], qa[2], kb[0],  kb[1]);
        if (nt + 2 < 6) ldsm4u(ka0, kRdA + (uint32_t)((nt + 2) * 512));
        mma16816h(sh[nt + 1], qa[0], ka1[0], ka1[1]);
        mma16816h(sh[nt + 1], qa[1], ka1[2], ka1[3]);
        mma16816h(sh[nt + 1], qa[2], kb[2],  kb[3]);
        if (nt + 2 < 6) ldsm4u(kb, kRdB + (uint32_t)((nt + 2) * 256));
      }
    };

    __half2 mxh = asH2(0xFBFFFBFFu);
    float lsum0 = 0.0f, lsum2 = 0.0f;
    for (int t = 0; t < nTiles; ++t) {
      loadTileKB(t * 48);
      uint32_t sh[6][2];
      computeSh(sh);
      __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
      #pragma unroll
      for (int nt = 1; nt < 6; ++nt) { x0 = __hmax2(x0, asH2(sh[nt][0])); x1 = __hmax2(x1, asH2(sh[nt][1])); }
      uint32_t m = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
      __half2 nm = (t == 0) ? asH2(m) : __hmax2(mxh, asH2(m));
      if (t > 0) {
        float2 mf = __half22float2(mxh), nf = __half22float2(nm);
        lsum0 *= exp2f(mf.x - nf.x);
        lsum2 *= exp2f(mf.y - nf.y);
      }
      mxh = nm;
      __half2 mh0 = __low2half2(mxh), mh1 = __high2half2(mxh);
      __half2 s0 = __float2half2_rn(0.f), s1 = __float2half2_rn(0.f);
      #pragma unroll
      for (int nt = 0; nt < 6; ++nt) {
        s0 = __hadd2(s0, asH2(ex2h2(asU32(__hsub2(asH2(sh[nt][0]), mh0)))));
        s1 = __hadd2(s1, asH2(ex2h2(asU32(__hsub2(asH2(sh[nt][1]), mh1)))));
      }
      float2 f0 = __half22float2(s0), f1 = __half22float2(s1);
      lsum0 += f0.x + f0.y;
      lsum2 += f1.x + f1.y;
    }
    lsum0 += __shfl_xor_sync(~0u, lsum0, 1); lsum0 += __shfl_xor_sync(~0u, lsum0, 2);
    lsum2 += __shfl_xor_sync(~0u, lsum2, 1); lsum2 += __shfl_xor_sync(~0u, lsum2, 2);
    const float inv0 = (q0 + mg < N) ? (1.0f / fmaxf(lsum0, 1e-30f)) : 0.0f;
    const float inv1 = (q0 + mg + 8 < N) ? (1.0f / fmaxf(lsum2, 1e-30f)) : 0.0f;
    const __half2 mh0 = __low2half2(mxh), mh1 = __high2half2(mxh);

    for (int t = 0; t < nTiles; ++t) {
      loadTileKB(t * 48);
      uint32_t sh[6][2];
      computeSh(sh);
      #pragma unroll
      for (int nt = 0; nt < 6; ++nt) {
        int kb = t * 6 + nt;
        if (kb < NK) {
          float2 e0 = __half22float2(asH2(ex2h2(asU32(__hsub2(asH2(sh[nt][0]), mh0)))));
          float2 e1 = __half22float2(asH2(ex2h2(asU32(__hsub2(asH2(sh[nt][1]), mh1)))));
          float mass = (e0.x + e0.y) * inv0 + (e1.x + e1.y) * inv1;
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) mass += __shfl_down_sync(~0u, mass, off);
          if (lane == 0) s_psum[kb] += mass * inv_qcnt * inv_s;
        }
      }
    }
    __syncwarp();
  }

  for (int kb = lane; kb < NK; kb += 32) {
    float pm = s_psum[kb];
    s_rank[kb] = pm * (1.0f + 0.30f * vn_blk[(size_t)h * NK + kb]);
    atomicAdd(&p_blk_fp[(size_t)h * NK + kb], __float2int_rn(fminf(fmaxf(pm * inv_nq, 0.0f), 1.0f) * FP_SCALE_P));
  }
  __syncwarp();

  const int nKeep = min(MAX_FINE_SUBS, NK);
  for (int r = 0; r < nKeep; ++r) {
    float bv = -1e30f; int bi = 0;
    for (int kb = lane; kb < NK; kb += 32) {
      float v = s_rank[kb];
      if (v > bv) { bv = v; bi = kb; }
    }
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down_sync(~0u, bv, off);
      int oi = __shfl_down_sync(~0u, bi, off);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_sel[r] = (uint16_t)bi; s_rank[bi] = -1e30f; }
    __syncwarp();
  }
  if (lane == 0) {
    float cdf6 = 0.0f, cdf12 = 0.0f;
    for (int r = 0; r < nKeep; ++r) {
      float pm = s_psum[s_sel[r]];
      if (r < 6) cdf6 += pm;
      cdf12 += pm;
    }
    uint8_t mode = (cdf6 >= 0.96f) ? 1 : ((cdf12 >= 0.96f) ? 2 : 3);
    tileMode[(size_t)h * NQ + qt] = mode;
    int nSort = (mode == 1) ? min(6, nKeep) : nKeep;
    for (int i = 1; i < nSort; ++i) {
      uint16_t key = s_sel[i]; int j = i - 1;
      while (j >= 0 && s_sel[j] > key) { s_sel[j + 1] = s_sel[j]; --j; }
      s_sel[j + 1] = key;
    }
    for (int r = nKeep; r < MAX_FINE_SUBS; ++r) s_sel[r] = (uint16_t)(NK - 1);
  }
  __syncwarp();
  if (lane < MAX_FINE_SUBS) blkIdx[((size_t)h * NQ + qt) * MAX_FINE_SUBS + lane] = s_sel[lane];
#endif
}

// Refresh 3: Parallel 64-CTA 3-iter weighted k-means on [K/stdK, 0.5*V/stdV] (bit-exact int32 fixed-point accum!)
__global__ void dc_km_init_k(
    const half* __restrict__ qkvg, const float* __restrict__ head_inv,
    float* __restrict__ C, int* __restrict__ Cnew_fp, int* __restrict__ wsum_fp, int* __restrict__ cnt, int N) {
  const int h = (int)blockIdx.x, tid = (int)threadIdx.x;
  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;
  const half* qkvgH = qkvg + h * D_HEAD;
  const float invK = head_inv[h * 2 + 0], invV = head_inv[h * 2 + 1];
  float* Ch = C + (size_t)h * M_CLUST * 96;
  int* Cnh = Cnew_fp + (size_t)h * M_CLUST * 96;
  for (int i = tid; i < M_CLUST * 96; i += blockDim.x) {
    int c = i / 96, f = i % 96;
    int j = (int)((long long)c * (N - 1) / (M_CLUST - 1));
    Ch[i] = (f < 48) ? (__half2float(qkvgH[(size_t)j * W4 + Wd + f]) * invK)
                     : (__half2float(qkvgH[(size_t)j * W4 + 2 * Wd + (f - 48)]) * invV);
    Cnh[i] = 0;
  }
  if (tid < M_CLUST) { wsum_fp[(size_t)h * M_CLUST + tid] = 0; cnt[(size_t)h * M_CLUST + tid] = 0; }
}

__global__ void dc_km_assign_k(
    const half* __restrict__ qkvg, const float* __restrict__ head_inv,
    const int* __restrict__ p_blk_fp, const float* __restrict__ C,
    int* __restrict__ Cnew_fp, int* __restrict__ wsum_fp, int* __restrict__ cnt,
    uint8_t* __restrict__ cid, int N, int NK, int isFinal) {
  const int chunk = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;
  const half* qkvgH = qkvg + h * D_HEAD;
  const float invK = head_inv[h * 2 + 0], invV = head_inv[h * 2 + 1];

  __shared__ float sC[M_CLUST * 96];
  const float* Ch = C + (size_t)h * M_CLUST * 96;
  for (int i = tid; i < M_CLUST * 96; i += blockDim.x) sC[i] = Ch[i];
  __syncthreads();

  auto loadF = [&](int j, int idx) -> float {
    return (idx < 48) ? (__half2float(qkvgH[(size_t)j * W4 + Wd + idx]) * invK)
                      : (__half2float(qkvgH[(size_t)j * W4 + 2 * Wd + (idx - 48)]) * invV);
  };

  const int j0 = (N * chunk) / 4, j1 = (N * (chunk + 1)) / 4;
  int* Cnh = Cnew_fp + (size_t)h * M_CLUST * 96;
  int* wsh = wsum_fp + (size_t)h * M_CLUST;
  int* cnth = cnt    + (size_t)h * M_CLUST;

  for (int j = j0 + warp; j < j1; j += 4) {
    float x0 = loadF(j, lane), x1 = loadF(j, lane + 32), x2 = loadF(j, lane + 64);
    float best_d = 1e30f; int best_c = 0;
    for (int c = 0; c < M_CLUST; ++c) {
      const float* cp = sC + c * 96;
      float d0 = x0 - cp[lane], d1 = x1 - cp[lane + 32], d2 = x2 - cp[lane + 64];
      float dist = d0 * d0 + d1 * d1 + d2 * d2;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dist += __shfl_xor_sync(~0u, dist, off);
      if (dist < best_d) { best_d = dist; best_c = c; }
    }
    float pb = fmaxf(((float)p_blk_fp[(size_t)h * NK + (j >> 3)] / FP_SCALE_P) * 0.125f, 1e-7f);
    if (!isFinal) {
      float w = powf(pb, 0.75f);
      atomicAdd(&Cnh[best_c * 96 + lane],      __float2int_rn(fminf(fmaxf(x0 * w, -100.f), 100.f) * FP_SCALE_KV));
      atomicAdd(&Cnh[best_c * 96 + lane + 32], __float2int_rn(fminf(fmaxf(x1 * w, -100.f), 100.f) * FP_SCALE_KV));
      atomicAdd(&Cnh[best_c * 96 + lane + 64], __float2int_rn(fminf(fmaxf(x2 * w, -100.f), 100.f) * FP_SCALE_KV));
      if (lane == 0) atomicAdd(&wsh[best_c], __float2int_rn(fminf(w, 10.f) * FP_SCALE_KV));
    } else if (lane == 0) {
      cid[(size_t)h * N + j] = (uint8_t)best_c;
      atomicAdd(&wsh[best_c], __float2int_rn(fminf(sqrtf(pb), 10.f) * FP_SCALE_KV));
      atomicAdd(&cnth[best_c], 1);
    }
  }
}

__global__ void dc_km_update_k(float* __restrict__ C, int* __restrict__ Cnew_fp, int* __restrict__ wsum_fp) {
  const int h = (int)blockIdx.x, tid = (int)threadIdx.x;
  float* Ch = C + (size_t)h * M_CLUST * 96;
  int* Cnh  = Cnew_fp + (size_t)h * M_CLUST * 96;
  int* wsh  = wsum_fp + (size_t)h * M_CLUST;
  for (int i = tid; i < M_CLUST * 96; i += blockDim.x) {
    int c = i / 96;
    int ws = wsh[c];
    if (ws > 0) Ch[i] = (float)Cnh[i] / (float)ws;
    Cnh[i] = 0;
  }
  __syncthreads();
  if (tid < M_CLUST) wsh[tid] = 0;
}

__global__ void dc_km_finalize_wp_k(
    const int* __restrict__ p_blk_fp, const uint8_t* __restrict__ cid,
    const int* __restrict__ wsum_fp, half* __restrict__ w_pool, int N, int NK) {
  const int h = (int)blockIdx.x, tid = (int)threadIdx.x;
  for (int j = tid; j < N; j += blockDim.x) {
    int c = (int)cid[(size_t)h * N + j];
    float pb = fmaxf(((float)p_blk_fp[(size_t)h * NK + (j >> 3)] / FP_SCALE_P) * 0.125f, 1e-7f);
    float ws = fmaxf((float)wsum_fp[(size_t)h * M_CLUST + c] / FP_SCALE_KV, 1e-12f);
    w_pool[(size_t)h * N + j] = __float2half(sqrtf(pb) / ws);
  }
}

// Refresh 4: Static Bc_eff[H, N, 48] = mean_{j in c}(Bias_log2[q, j]) + log2(unm_cnt[qt, c])
__global__ void dc_build_bc_k(
    const half* __restrict__ bias, const uint8_t* __restrict__ cid,
    const int* __restrict__ cnt_full, const uint16_t* __restrict__ blkIdx,
    const uint8_t* __restrict__ tileMode, half* __restrict__ Bc_eff,
    int N, int stride, int NQ) {
  extern __shared__ uint8_t sm_bc[];
  uint8_t* s_cid  = sm_bc;
  uint8_t* s_fine = sm_bc + ((N + 15) & ~15);

  const int qt = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
  const int mode = (int)tileMode[(size_t)h * NQ + qt];
  if (mode == 1 || mode == 2) return;

  __shared__ int   s_unm[M_CLUST];
  __shared__ float s_inv_cnt[M_CLUST];
  __shared__ float s_log_unm[M_CLUST];
  __shared__ int   s_bsum[QB][M_CLUST];

  const uint8_t* cidH = cid + (size_t)h * N;
  for (int j = tid; j < N; j += blockDim.x) { s_cid[j] = cidH[j]; s_fine[j] = 0; }
  if (tid < M_CLUST) {
    s_unm[tid] = 0;
    int cf = cnt_full[(size_t)h * M_CLUST + tid];
    s_inv_cnt[tid] = (cf > 0) ? (1.0f / (float)cf) : 0.0f;
  }
  for (int i = tid; i < QB * M_CLUST; i += blockDim.x) s_bsum[0][i] = 0;
  __syncthreads();

  const uint16_t* bPtr = blkIdx + ((size_t)h * NQ + qt) * MAX_FINE_SUBS;
  if (tid < MAX_FINE_SUBS * 8) {
    int gk = (int)bPtr[tid >> 3] * 8 + (tid & 7);
    if (gk < N) s_fine[gk] = 1;
  }
  __syncthreads();
  for (int j = tid; j < N; j += blockDim.x) if (!s_fine[j]) atomicAdd(&s_unm[s_cid[j]], 1);
  __syncthreads();
  if (tid < M_CLUST) s_log_unm[tid] = (s_unm[tid] > 0) ? log2f((float)s_unm[tid]) : -1e4f;
  __syncthreads();

  const int q_loc = tid >> 3, lane8 = tid & 7, gq = qt * QB + q_loc;
  if (gq < N) {
    const half* bRow = bias + ((size_t)h * N + gq) * stride;
    for (int j = lane8; j < N; j += 8) {
      float bv = fminf(fmaxf(__half2float(bRow[j]), -200.f), 200.f);
      atomicAdd(&s_bsum[q_loc][s_cid[j]], __float2int_rn(bv * 1024.0f));
    }
  }
  __syncthreads();
  if (gq < N) {
    half* outRow = Bc_eff + ((size_t)h * N + gq) * M_CLUST;
    for (int c = lane8; c < M_CLUST; c += 8) {
      float val = (s_unm[c] > 0) ? (((float)s_bsum[q_loc][c] / 1024.0f) * s_inv_cnt[c] + s_log_unm[c]) : -1e4f;
      outRow[c] = __float2half(val);
    }
  }
}

// Fast 1: Vectorized half2 bank-conflict-free BIT-EXACT DETERMINISTIC SMEM scatter-pool (int32 fixed-point!)
__global__ void pool_super_kv_k(
    const half* __restrict__ qkvg, const uint8_t* __restrict__ cid,
    const half* __restrict__ w_pool, half* __restrict__ Kc, half* __restrict__ Vc, int N) {
  const int s = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
  __shared__ int sK[M_CLUST][D_HEAD + 1];
  __shared__ int sV[M_CLUST][D_HEAD + 1];

  for (int i = tid; i < M_CLUST * (D_HEAD + 1); i += blockDim.x) { sK[0][i] = 0; sV[0][i] = 0; }
  __syncthreads();

  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)s * N * W4 + h * D_HEAD;
  const uint8_t* cidH = cid + (size_t)h * N;
  const half* wH = w_pool + (size_t)h * N;

  const int tlane = tid / 24;
  const int d = (tid - tlane * 24) * 2;
  for (int j = tlane; j < N; j += 8) {
    const int c = (int)cidH[j];
    const float w = __half2float(wH[j]);
    float2 kf = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)j * W4 + Wd + d));
    float2 vf = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)j * W4 + 2 * Wd + d));
    atomicAdd(&sK[c][d],     __float2int_rn(fminf(fmaxf(kf.x * w, -200.f), 200.f) * FP_SCALE_KV));
    atomicAdd(&sK[c][d + 1], __float2int_rn(fminf(fmaxf(kf.y * w, -200.f), 200.f) * FP_SCALE_KV));
    atomicAdd(&sV[c][d],     __float2int_rn(fminf(fmaxf(vf.x * w, -200.f), 200.f) * FP_SCALE_KV));
    atomicAdd(&sV[c][d + 1], __float2int_rn(fminf(fmaxf(vf.y * w, -200.f), 200.f) * FP_SCALE_KV));
  }
  __syncthreads();

  const float invS = 1.0f / FP_SCALE_KV;
  half* kOut = Kc + ((size_t)s * HEADS + h) * M_CLUST * D_HEAD;
  half* vOut = Vc + ((size_t)s * HEADS + h) * M_CLUST * D_HEAD;
  for (int i = tid; i < M_CLUST * 24; i += blockDim.x) {
    int c = i / 24, p = (i - c * 24) * 2;
    *reinterpret_cast<half2*>(kOut + c * D_HEAD + p) = __floats2half2_rn((float)sK[c][p] * invS, (float)sK[c][p + 1] * invS);
    *reinterpret_cast<half2*>(vOut + c * D_HEAD + p) = __floats2half2_rn((float)sV[c][p] * invS, (float)sV[c][p + 1] * invS);
  }
}

// Fast 2: RS=5/4/1 Zero-Waste Shared-Bias Tensor Core Sparse+SuperToken Kernel (0 B spills!)
template <int RS>
__global__ void __launch_bounds__(RS * 32, 2)
diffCluster48K(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias,
    const half* __restrict__ Kc,
    const half* __restrict__ Vc,
    const half* __restrict__ Bc_eff,
    const uint16_t* __restrict__ blkIdx,
    const uint8_t* __restrict__ tileMode,
    half* __restrict__ out,
    const float* __restrict__ qBias,
    int S, int N, int stride, int NQ, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t OFF_K = 0u;
  constexpr uint32_t OFF_V = (uint32_t)RS * DC_K_ROW;
  constexpr uint32_t OFF_B = (uint32_t)(2 * RS) * DC_K_ROW;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  const int qt = (int)blockIdx.x;
  const int nsg = (S + RS - 1) / RS;
  const int h = (int)blockIdx.y / nsg;
  const int sg = (int)blockIdx.y - h * nsg;
  const int sBase = sg * RS;
  const int q0 = qt * QB;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int mg = lane >> 2, tig = lane & 3;
  const int Wd = HEADS * D_HEAD, W4 = 4 * Wd;

  const int mode = (int)tileMode[(size_t)h * NQ + qt];
  const int nFineTiles = (mode == 1) ? 1 : 2;
  const bool hasSuper  = (mode == 3);
  const int totalTiles = nFineTiles + (hasSuper ? 1 : 0);

  __shared__ uint16_t s_bidx[MAX_FINE_SUBS];
  if (tid < MAX_FINE_SUBS) s_bidx[tid] = blkIdx[((size_t)h * NQ + qt) * MAX_FINE_SUBS + tid];

  const int sLoc = warp, sIdx = sBase + sLoc;
  const bool sLive = sIdx < S;
  const int sSafe = sLive ? sIdx : (S - 1);
  const half* qkvgS = qkvg + (size_t)sSafe * N * W4 + h * D_HEAD;
  const half* biasH = bias + (size_t)h * N * stride;
  const half* bcH   = Bc_eff + (size_t)h * N * M_CLUST;
  const half* kcS   = Kc + ((size_t)sSafe * HEADS + h) * M_CLUST * D_HEAD;
  const half* vcS   = Vc + ((size_t)sSafe * HEADS + h) * M_CLUST * D_HEAD;
  const bool strideAligned = ((stride & 7) == 0);

  const int rA = lane >> 2, cA = lane & 3;
  const int rB = lane >> 1, cB = lane & 1;

  {
    const uint32_t qBaseOff = (uint32_t)sLoc * 1536u;
    const int qA0 = q0 + rA, qA1 = q0 + rA + 8, qB0 = q0 + rB;
    *reinterpret_cast<uint4*>(smem + qBaseOff + (size_t)offA32(rA, cA) * 2) =
        (qA0 < N) ? *reinterpret_cast<const uint4*>(qkvgS + (size_t)qA0 * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(smem + qBaseOff + (size_t)offA32(rA + 8, cA) * 2) =
        (qA1 < N) ? *reinterpret_cast<const uint4*>(qkvgS + (size_t)qA1 * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(smem + qBaseOff + DC_B_A + (size_t)offB16(rB, cB) * 2) =
        (qB0 < N) ? *reinterpret_cast<const uint4*>(qkvgS + (size_t)qB0 * W4 + 32 + cB * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  uint32_t qa[3][4];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    const uint32_t qBase = sb + (uint32_t)sLoc * 1536u;
    ldsm4u(qa[0], qBase + (uint32_t)(offA32(qRowL, qColL) * 2));
    ldsm4u(qa[1], qBase + (uint32_t)(offA32(qRowL, 2 + qColL) * 2));
    ldsm4u(qa[2], qBase + DC_B_A + (uint32_t)(offB16(qRowL, qColL) * 2));
    if (qBias) {
      float2 qb0[3], qb1[3];
      #pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D_HEAD + ks * 16 + tig * 2;
        qb0[ks] = make_float2(qBias[e], qBias[e + 1]);
        qb1[ks] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
      #pragma unroll
      for (int ks = 0; ks < 3; ++ks)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          float2 f0 = __half22float2(asH2(qa[ks][r])), f1 = __half22float2(asH2(qa[ks][r + 2]));
          qa[ks][r]     = pack2((f0.x + qb0[ks].x) * qsc, (f0.y + qb0[ks].y) * qsc);
          qa[ks][r + 2] = pack2((f1.x + qb1[ks].x) * qsc, (f1.y + qb1[ks].y) * qsc);
        }
    } else {
      const __half2 hsc = __float2half2_rn(qsc);
      #pragma unroll
      for (int ks = 0; ks < 3; ++ks)
        #pragma unroll
        for (int e = 0; e < 4; ++e) qa[ks][e] = asU32(__hmul2(asH2(qa[ks][e]), hsc));
    }
  }
  __syncthreads();

  auto issueBias = [&](bool isSuper, int subBase) {
    for (int idx = tid; idx < 96; idx += RS * 32) {
      const int bIsB  = (idx >= 64) ? 1 : 0;
      const int bQ    = bIsB ? ((idx - 64) >> 1) : (idx >> 2);
      const int bC    = bIsB ? ((idx - 64) & 1)  : (idx & 3);
      const int bSlot = bIsB ? (4 + bC) : bC;
      const int gq = q0 + bQ;
      const uint32_t bOff = bIsB ? (OFF_B + DC_B_A + (uint32_t)(offB16(bQ, bC) * 2))
                                 : (OFF_B + (uint32_t)(offA32(bQ, bC) * 2));
      if (!isSuper) {
        const int pk0 = (int)s_bidx[subBase + bSlot] * 8;
        if (strideAligned && gq < N && pk0 + 8 <= N) {
          cp16u(sb + bOff, biasH + (size_t)gq * stride + pk0, true);
        } else {
          half* dst = reinterpret_cast<half*>(smem + bOff);
          const half ninf = __float2half(-1e4f);
          if (gq < N) {
            const half* src = biasH + (size_t)gq * stride + pk0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = (pk0 + j < N) ? src[j] : ninf;
          } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = ninf;
          }
        }
      } else {
        if (gq < N) {
          cp16u(sb + bOff, bcH + (size_t)gq * M_CLUST + bSlot * 8, true);
        } else {
          half* dst = reinterpret_cast<half*>(smem + bOff);
          const half ninf = __float2half(-1e4f);
          #pragma unroll
          for (int j = 0; j < 8; ++j) dst[j] = ninf;
        }
      }
    }
  };

  auto issueKB = [&](int tile) {
    const bool isSuper = hasSuper && (tile == nFineTiles);
    const int subBase = tile * 6;
    issueBias(isSuper, subBase);
    const uint32_t kDst = sb + OFF_K + (uint32_t)sLoc * DC_K_ROW;
    if (!isSuper) {
      #pragma unroll
      for (int s6 = 0; s6 < 6; ++s6) {
        const int row = s6 * 8 + rA, pk = (int)s_bidx[subBase + s6] * 8 + rA;
        cp16u(kDst + (uint32_t)(offA32(row, cA) * 2), (pk < N) ? (qkvgS + (size_t)pk * W4 + Wd + cA * 8) : qkvgS, pk < N);
      }
      #pragma unroll
      for (int s3 = 0; s3 < 3; ++s3) {
        const int row = s3 * 16 + rB, pk = (int)s_bidx[subBase + (row >> 3)] * 8 + (row & 7);
        cp16u(kDst + 3072u + (uint32_t)(offB16(row, cB) * 2), (pk < N) ? (qkvgS + (size_t)pk * W4 + Wd + 32 + cB * 8) : qkvgS, pk < N);
      }
    } else {
      #pragma unroll
      for (int s6 = 0; s6 < 6; ++s6) {
        const int row = s6 * 8 + rA;
        cp16u(kDst + (uint32_t)(offA32(row, cA) * 2), kcS + (size_t)row * D_HEAD + cA * 8, true);
      }
      #pragma unroll
      for (int s3 = 0; s3 < 3; ++s3) {
        const int row = s3 * 16 + rB;
        cp16u(kDst + 3072u + (uint32_t)(offB16(row, cB) * 2), kcS + (size_t)row * D_HEAD + 32 + cB * 8, true);
      }
    }
    cpCommit();
  };

  auto issueV = [&](int tile) {
    const bool isSuper = hasSuper && (tile == nFineTiles);
    const uint32_t vDst = sb + OFF_V + (uint32_t)sLoc * DC_K_ROW;
    if (!isSuper) {
      const int subBase = tile * 6;
      #pragma unroll
      for (int s6 = 0; s6 < 6; ++s6) {
        const int row = s6 * 8 + rA, pk = (int)s_bidx[subBase + s6] * 8 + rA;
        cp16u(vDst + (uint32_t)(offA32(row, cA) * 2), (pk < N) ? (qkvgS + (size_t)pk * W4 + 2 * Wd + cA * 8) : qkvgS, pk < N);
      }
      #pragma unroll
      for (int s3 = 0; s3 < 3; ++s3) {
        const int row = s3 * 16 + rB, pk = (int)s_bidx[subBase + (row >> 3)] * 8 + (row & 7);
        cp16u(vDst + 3072u + (uint32_t)(offB16(row, cB) * 2), (pk < N) ? (qkvgS + (size_t)pk * W4 + 2 * Wd + 32 + cB * 8) : qkvgS, pk < N);
      }
    } else {
      #pragma unroll
      for (int s6 = 0; s6 < 6; ++s6) {
        const int row = s6 * 8 + rA;
        cp16u(vDst + (uint32_t)(offA32(row, cA) * 2), vcS + (size_t)row * D_HEAD + cA * 8, true);
      }
      #pragma unroll
      for (int s3 = 0; s3 < 3; ++s3) {
        const int row = s3 * 16 + rB;
        cp16u(vDst + 3072u + (uint32_t)(offB16(row, cB) * 2), vcS + (size_t)row * D_HEAD + 32 + cB * 8, true);
      }
    }
    cpCommit();
  };

  issueKB(0);

  float o[6][4] = {};
  float lsum0 = 0.0f, lsum2 = 0.0f;
  __half2 mxh = asH2(0xFBFFFBFFu);
  const __half2 h8 = __float2half2_rn(8.f);

  const uint32_t kRdA = sb + OFF_K + (uint32_t)sLoc * DC_K_ROW + (uint32_t)(offA32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB = sb + OFF_K + (uint32_t)sLoc * DC_K_ROW + 3072u + (uint32_t)(offB16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const uint32_t vRdA0 = sb + OFF_V + (uint32_t)sLoc * DC_K_ROW + (uint32_t)(offA32(vRowL, lane >> 4) * 2);
  const uint32_t vRdA1 = sb + OFF_V + (uint32_t)sLoc * DC_K_ROW + (uint32_t)(offA32(vRowL, 2 + (lane >> 4)) * 2);
  const uint32_t vRdB0 = sb + OFF_V + (uint32_t)sLoc * DC_K_ROW + 3072u + (uint32_t)(offB16(vRowL, lane >> 4) * 2);

  for (int tile = 0; tile < totalTiles; ++tile) {
    cpWait<0>();
    __syncthreads();
    issueV(tile);

    uint32_t b0[4], b1[4], b2[4], sh[6][2];
    ldsm4u(b0, sb + OFF_B + (uint32_t)(offA32(qRowL, qColL) * 2));
    ldsm4u(b1, sb + OFF_B + (uint32_t)(offA32(qRowL, 2 + qColL) * 2));
    ldsm4u(b2, sb + OFF_B + DC_B_A + (uint32_t)(offB16(qRowL, qColL) * 2));
    sh[0][0] = b0[0]; sh[0][1] = b0[1]; sh[1][0] = b0[2]; sh[1][1] = b0[3];
    sh[2][0] = b1[0]; sh[2][1] = b1[1]; sh[3][0] = b1[2]; sh[3][1] = b1[3];
    sh[4][0] = b2[0]; sh[4][1] = b2[1]; sh[5][0] = b2[2]; sh[5][1] = b2[3];

    uint32_t ka0[4], ka1[4], kb[4];
    ldsm4u(ka0, kRdA); ldsm4u(kb, kRdB);
    #pragma unroll
    for (int nt = 0; nt < 6; nt += 2) {
      ldsm4u(ka1, kRdA + (uint32_t)((nt + 1) * 512));
      mma16816h(sh[nt], qa[0], ka0[0], ka0[1]);
      mma16816h(sh[nt], qa[1], ka0[2], ka0[3]);
      mma16816h(sh[nt], qa[2], kb[0],  kb[1]);
      if (nt + 2 < 6) ldsm4u(ka0, kRdA + (uint32_t)((nt + 2) * 512));
      mma16816h(sh[nt + 1], qa[0], ka1[0], ka1[1]);
      mma16816h(sh[nt + 1], qa[1], ka1[2], ka1[3]);
      mma16816h(sh[nt + 1], qa[2], kb[2],  kb[3]);
      if (nt + 2 < 6) ldsm4u(kb, kRdB + (uint32_t)((nt + 2) * 256));
    }

    __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
    #pragma unroll
    for (int nt = 1; nt < 6; ++nt) { x0 = __hmax2(x0, asH2(sh[nt][0])); x1 = __hmax2(x1, asH2(sh[nt][1])); }
    uint32_t bm = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
    if (tile == 0 || __any_sync(~0u, asU32(__hgt2(__hsub2(asH2(bm), mxh), h8)) != 0u)) {
      uint32_t m = bm;
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
      const __half2 nm = (tile == 0) ? asH2(m) : __hmax2(mxh, asH2(m));
      if (tile > 0) {
        const float2 mf = __half22float2(mxh), nf = __half22float2(nm);
        const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
        #pragma unroll
        for (int et = 0; et < 6; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
        lsum0 *= c0; lsum2 *= c1;
      }
      mxh = nm;
    }

    uint32_t ph[3][4];
    const __half2 mh0 = __low2half2(mxh), mh1 = __high2half2(mxh);
    __half2 s0 = __float2half2_rn(0.f), s1 = __float2half2_rn(0.f);
    #pragma unroll
    for (int nt = 0; nt < 6; ++nt) {
      const uint32_t e0 = ex2h2(asU32(__hsub2(asH2(sh[nt][0]), mh0)));
      const uint32_t e1 = ex2h2(asU32(__hsub2(asH2(sh[nt][1]), mh1)));
      s0 = __hadd2(s0, asH2(e0));
      s1 = __hadd2(s1, asH2(e1));
      const int k16 = nt >> 1;
      if ((nt & 1) == 0) { ph[k16][0] = e0; ph[k16][1] = e1; }
      else               { ph[k16][2] = e0; ph[k16][3] = e1; }
    }
    const float2 f0 = __half22float2(s0), f1 = __half22float2(s1);
    lsum0 += f0.x + f0.y;
    lsum2 += f1.x + f1.y;

    cpWait<0>();
    __syncthreads();
    if (tile + 1 < totalTiles) issueKB(tile + 1);

    #pragma unroll
    for (int k16 = 0; k16 < 3; ++k16) {
      uint32_t va0[4], va1[4], vb0[4];
      ldsm4tu(va0, vRdA0 + (uint32_t)(k16 * 1024));
      ldsm4tu(va1, vRdA1 + (uint32_t)(k16 * 1024));
      ldsm4tu(vb0, vRdB0 + (uint32_t)(k16 * 512));
      mma16816f(o[0], ph[k16], va0[0], va0[1]);
      mma16816f(o[1], ph[k16], va0[2], va0[3]);
      mma16816f(o[2], ph[k16], va1[0], va1[1]);
      mma16816f(o[3], ph[k16], va1[2], va1[3]);
      mma16816f(o[4], ph[k16], vb0[0], vb0[1]);
      mma16816f(o[5], ph[k16], vb0[2], vb0[3]);
    }
  }

  if (!sLive) return;
  lsum0 += __shfl_xor_sync(~0u, lsum0, 1); lsum0 += __shfl_xor_sync(~0u, lsum0, 2);
  lsum2 += __shfl_xor_sync(~0u, lsum2, 1); lsum2 += __shfl_xor_sync(~0u, lsum2, 2);
  const float inv0 = 1.f / lsum0, inv1 = 1.f / lsum2;
  const int i0 = q0 + mg, i1 = i0 + 8;
  const half* gBase = qkvgS + 3 * Wd;
  half* oBase = out + (size_t)sSafe * N * Wd + h * D_HEAD;
  #pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    if (i0 < N) {
      float2 ga = __half22float2(*reinterpret_cast<const half2*>(gBase + (size_t)i0 * W4 + e));
      *reinterpret_cast<half2*>(oBase + (size_t)i0 * Wd + e) = __floats2half2_rn(o[et][0] * inv0 * sigm(ga.x), o[et][1] * inv0 * sigm(ga.y));
    }
    if (i1 < N) {
      float2 gb = __half22float2(*reinterpret_cast<const half2*>(gBase + (size_t)i1 * W4 + e));
      *reinterpret_cast<half2*>(oBase + (size_t)i1 * Wd + e) = __floats2half2_rn(o[et][2] * inv1 * sigm(gb.x), o[et][3] * inv1 * sigm(gb.y));
    }
  }
#endif
}

}  // namespace

bool ready() {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, diffCluster48K<5>) != cudaSuccess) return false;
  if (attr.binaryVersion < 80 && attr.ptxVersion < 80) return false;
  if (cudaFuncSetAttribute(diffCluster48K<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dcSmemBytes<5>()) != cudaSuccess) return false;
  if (cudaFuncSetAttribute(diffCluster48K<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dcSmemBytes<4>()) != cudaSuccess) return false;
  if (cudaFuncSetAttribute(diffCluster48K<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dcSmemBytes<1>()) != cudaSuccess) return false;
  return true;
}

void refresh(const half* qkvg, const half* bias, int stride, int n, int rows,
             float scale, const float* qBias, int blockIdx, void* persistBuf, void* tmpBuf, cudaStream_t stream) {
  const int nq = (n + QB - 1) / QB;
  const int nk = (n + BK_SUB - 1) / BK_SUB;
  const BlockLayout bl = blockLayout(n);
  const TmpLayout tl = tmpLayout(rows, n);
  uint8_t* pb = reinterpret_cast<uint8_t*>(persistBuf) + (size_t)blockIdx * bl.blockBytes;
  uint8_t* tb = reinterpret_cast<uint8_t*>(tmpBuf);

  uint16_t* d_bidx = reinterpret_cast<uint16_t*>(pb + bl.offBidx);
  uint8_t*  d_mode = reinterpret_cast<uint8_t*>(pb + bl.offMode);
  uint8_t*  d_cid  = reinterpret_cast<uint8_t*>(pb + bl.offCid);
  half*     d_wp   = reinterpret_cast<half*>(pb + bl.offWp);
  half*     d_Bc   = reinterpret_cast<half*>(pb + bl.offBc);
  int*      d_cnt  = reinterpret_cast<int*>(pb + bl.offCnt);

  float* d_vn_blk   = reinterpret_cast<float*>(tb + tl.offVnBlk);
  int*   d_p_blk    = reinterpret_cast<int*>(tb + tl.offPBlk);
  float* d_head_inv = reinterpret_cast<float*>(tb + tl.offHeadInv);
  float* d_C        = reinterpret_cast<float*>(tb + tl.offC);
  int*   d_Cnew     = reinterpret_cast<int*>(tb + tl.offCnew);
  int*   d_wsum     = reinterpret_cast<int*>(tb + tl.offWsum);

  dc_vnorm_std_k<<<HEADS, 256, 0, stream>>>(qkvg, d_vn_blk, d_p_blk, d_head_inv, rows, n, nk);
  dc_stats_tc_k<<<dim3(nq, HEADS), 32, 0, stream>>>(
      qkvg, bias, qBias, d_vn_blk, d_p_blk, d_bidx, d_mode, rows, n, stride, nq, nk, scale);
  dc_km_init_k<<<HEADS, 256, 0, stream>>>(qkvg, d_head_inv, d_C, d_Cnew, d_wsum, d_cnt, n);
  for (int it = 0; it < 2; ++it) {
    dc_km_assign_k<<<dim3(4, HEADS), 128, 0, stream>>>(qkvg, d_head_inv, d_p_blk, d_C, d_Cnew, d_wsum, d_cnt, d_cid, n, nk, 0);
    dc_km_update_k<<<HEADS, 256, 0, stream>>>(d_C, d_Cnew, d_wsum);
  }
  dc_km_assign_k<<<dim3(4, HEADS), 128, 0, stream>>>(qkvg, d_head_inv, d_p_blk, d_C, d_Cnew, d_wsum, d_cnt, d_cid, n, nk, 1);
  dc_km_finalize_wp_k<<<HEADS, 256, 0, stream>>>(d_p_blk, d_cid, d_wsum, d_wp, n, nk);
  size_t bcSmem = (size_t)(((n + 15) & ~15) * 2);
  dc_build_bc_k<<<dim3(nq, HEADS), 128, bcSmem, stream>>>(bias, d_cid, d_cnt, d_bidx, d_mode, d_Bc, n, stride, nq);
}

void runFast(const half* qkvg, const half* bias, int stride, half* out, int n, int rows,
             float scale, const float* qBias, int blockIdx, void* persistBuf, void* tmpBuf, cudaStream_t stream) {
  const int nq = (n + QB - 1) / QB;
  const BlockLayout bl = blockLayout(n);
  const TmpLayout tl = tmpLayout(rows, n);
  uint8_t* pb = reinterpret_cast<uint8_t*>(persistBuf) + (size_t)blockIdx * bl.blockBytes;
  uint8_t* tb = reinterpret_cast<uint8_t*>(tmpBuf);

  uint16_t* d_bidx = reinterpret_cast<uint16_t*>(pb + bl.offBidx);
  uint8_t*  d_mode = reinterpret_cast<uint8_t*>(pb + bl.offMode);
  uint8_t*  d_cid  = reinterpret_cast<uint8_t*>(pb + bl.offCid);
  half*     d_wp   = reinterpret_cast<half*>(pb + bl.offWp);
  half*     d_Bc   = reinterpret_cast<half*>(pb + bl.offBc);
  half*     d_Kc   = reinterpret_cast<half*>(tb + tl.offKc);
  half*     d_Vc   = reinterpret_cast<half*>(tb + tl.offVc);

  pool_super_kv_k<<<dim3(rows, HEADS), 192, 0, stream>>>(qkvg, d_cid, d_wp, d_Kc, d_Vc, n);
  if (rows == 5) {
    diffCluster48K<5><<<dim3(nq, HEADS), 160, dcSmemBytes<5>(), stream>>>(
        qkvg, bias, d_Kc, d_Vc, d_Bc, d_bidx, d_mode, out, qBias, rows, n, stride, nq, scale);
  } else if (rows == 1) {
    diffCluster48K<1><<<dim3(nq, HEADS), 32, dcSmemBytes<1>(), stream>>>(
        qkvg, bias, d_Kc, d_Vc, d_Bc, d_bidx, d_mode, out, qBias, rows, n, stride, nq, scale);
  } else {
    int nsg = (rows + 3) / 4;
    diffCluster48K<4><<<dim3(nq, nsg * HEADS), 128, dcSmemBytes<4>(), stream>>>(
        qkvg, bias, d_Kc, d_Vc, d_Bc, d_bidx, d_mode, out, qBias, rows, n, stride, nq, scale);
  }
}

}  // namespace diffcluster80
#endif
