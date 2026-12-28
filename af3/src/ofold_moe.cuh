// OFold's mixture of experts (ofold/modules/moe, colabfold-jax network/ofold.py _moe_page): 64 routed experts and one
// shared expert. The router is sigmoid(W x); the experts are chosen on the score plus the routing biases of the
// position's modality group (4 token modalities, 10 modality pairs) and a global bias, top 7 (the lower index first on
// a tie, as a stable argsort); the selected raw scores, renormalised, weight the experts' outputs. A masked position
// gives zero and is routed to nothing.
//
// The routed experts run as a grouped GEMM over only the selected (position, expert) pairs: the positions sorted into
// per-expert segments padded to the tile height, one tile of one expert a block, no host round trip.
#pragma once
#include "ofold_ops.cuh"
#include <atomic>
#include <mma.h>

#ifndef LF_OFOLD_MOE80
#define LF_OFOLD_MOE80 0
#endif

namespace ofo {

constexpr int NE = 64, TOPK = 7, TM = 64;   // experts, chosen, tile height (a segment is padded to it)

// one position a thread: sel ascending by expert (the combine's summation order), w the renormalised scores
__global__ void routeK(const float* __restrict__ logits, const int* __restrict__ groups, const float* __restrict__ valid,
                       const float* __restrict__ rbias, const float* __restrict__ gbias, int* __restrict__ sel,
                       float* __restrict__ wsel, int* __restrict__ counts, size_t P) {
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  if (valid && valid[p] == 0.f) {
    for (int k = 0; k < TOPK; ++k) { sel[p * TOPK + k] = -1; wsel[p * TOPK + k] = 0.f; }
    return;
  }
  const float* lg = logits + p * NE;
  const float* rb = rbias + (size_t)groups[p] * NE;
  float key[NE];
  for (int e = 0; e < NE; ++e) key[e] = (1.f / (1.f + expf(-lg[e])) + rb[e]) + gbias[e];
  int chosen[TOPK];
  unsigned long long taken = 0;
  for (int k = 0; k < TOPK; ++k) {
    int best = -1; float bv = 0.f;
    for (int e = 0; e < NE; ++e)
      if (!((taken >> e) & 1ull) && (best < 0 || key[e] > bv)) { best = e; bv = key[e]; }
    taken |= 1ull << best; chosen[k] = best;
  }
  // ascending by expert
  for (int a = 1; a < TOPK; ++a) for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) { int t = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = t; }
  float sc[TOPK], s = 0.f;
  for (int k = 0; k < TOPK; ++k) { sc[k] = 1.f / (1.f + expf(-lg[chosen[k]])); }
  // (the sum in selection order is what JAX's w.sum takes; the set is the same, the order of seven positive
  // terms moves the last bit at most)
  for (int k = 0; k < TOPK; ++k) s += sc[k];
  s = fmaxf(s, 1.17549435e-38f);
  for (int k = 0; k < TOPK; ++k) {
    sel[p * TOPK + k] = chosen[k]; wsel[p * TOPK + k] = sc[k] / s;
    atomicAdd(&counts[chosen[k]], 1);
  }
}
// per expert: its segment's offset (padded to TM) and the expert of every tile; cursor zeroed
__global__ void scanK(const int* counts, int* offset, int* cursor, int* tileExpert, int* nTiles, int tm) {
  __shared__ int off[NE + 1];
  if (threadIdx.x == 0) {
    int o = 0;
    for (int e = 0; e < NE; ++e) { off[e] = o; o += (counts[e] + tm - 1) / tm * tm; }
    off[NE] = o; *nTiles = o / tm;
  }
  __syncthreads();
  int e = threadIdx.x;
  if (e < NE) {
    offset[e] = off[e]; cursor[e] = 0;
    for (int t = off[e] / tm; t < off[e + 1] / tm; ++t) tileExpert[t] = e;
  }
}
__global__ void assignK(const int* sel, const int* offset, int* cursor, int* slotPos, int* posSlot, size_t P) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * TOPK) return;
  int e = sel[t];
  if (e < 0) { posSlot[t] = -1; return; }
  int s = offset[e] + atomicAdd(&cursor[e], 1);
  slotPos[s] = (int)(t / TOPK);
  posSlot[t] = s;
}
// Y[slot, n] = sum_c A[row(slot), c] W_e[n, c]   (DUAL: silu(A W1_e^T) * (A W2_e^T))
// row(slot) = gather[slot] (or slot); a padding slot (gather -1) reads zeros. One TM x 64 tile a block.
__device__ __forceinline__ float wf(float v) { return v; }
__device__ __forceinline__ float wf(half v) { return __half2float(v); }
template <bool DUAL, class TW>
__global__ void __launch_bounds__(256) groupedK(const float* __restrict__ A, int lda, const int* __restrict__ gather,
                                                const TW* __restrict__ W1, const TW* __restrict__ W2, long long wStride,
                                                int N, int C, const int* __restrict__ tileExpert,
                                                const int* __restrict__ nTiles, float* __restrict__ Y) {
  const int tile = blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = blockIdx.y * 64;
  const TW* w1 = W1 + (long long)e * wStride;
  const TW* w2 = DUAL ? W2 + (long long)e * wStride : nullptr;
  __shared__ float As[16][TM + 1];
  __shared__ float B1[16][64 + 1];
  __shared__ float B2[DUAL ? 16 : 1][64 + 1];
  __shared__ int rows[TM];
  const int tid = threadIdx.x;
  if (tid < TM) { int s = tile * TM + tid; rows[tid] = gather ? gather[s] : s; }
  __syncthreads();
  const int tr = tid / 16, tc = tid % 16;   // 16 x 16 threads, 4 x 4 outputs each
  float acc1[4][4] = {}, acc2[4][4] = {};
  for (int k0 = 0; k0 < C; k0 += 16) {
    for (int q = tid; q < TM * 16; q += 256) {
      int r = q / 16, kk = q % 16; int row = rows[r];
      As[kk][r] = row < 0 ? 0.f : A[(size_t)row * lda + k0 + kk];
    }
    for (int q = tid; q < 64 * 16; q += 256) {
      int n = q / 16, kk = q % 16;
      bool in = n0 + n < N;
      B1[kk][n] = in ? wf(w1[(size_t)(n0 + n) * C + k0 + kk]) : 0.f;
      if (DUAL) B2[kk][n] = in ? wf(w2[(size_t)(n0 + n) * C + k0 + kk]) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      float a[4], b1[4], b2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = As[kk][tr * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) { b1[j] = B1[kk][tc * 4 + j]; if (DUAL) b2[j] = B2[kk][tc * 4 + j]; }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc1[i][j] += a[i] * b1[j]; if (DUAL) acc2[i][j] += a[i] * b2[j]; }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int n = n0 + tc * 4 + j;
      if (n >= N) continue;
      size_t s = (size_t)tile * TM + tr * 4 + i;
      float v = acc1[i][j];
      if (DUAL) v = v / (1.f + expf(-v)) * acc2[i][j];
      Y[s * N + n] = v;
    }
}
// groupedK on the tensor cores, the default path: the experts' f16 weights, A converted to f16 as it is staged,
// float32 accumulation (sm_70 and later). One TC_M x 64 tile a block (segments padded to TC_M), eight warps of
// 32 x 32, K in steps of 32 with the next step's loads issued before this step's products. DUAL's SwiGLU is applied
// in the accumulators (the two fragments share a layout). Needs C % 32 == 0 and N % 16 == 0
constexpr int TC_M = 128;
template <bool DUAL>
__global__ void __launch_bounds__(256) groupedHK(const float* __restrict__ A, int lda, const int* __restrict__ gather,
                                                 const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
                                                 int N, int C, const int* __restrict__ tileExpert,
                                                 const int* __restrict__ nTiles, float* __restrict__ Y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int tile = blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = blockIdx.y * 64;
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = DUAL ? W2 + (long long)e * wStride : nullptr;
  constexpr int BK = 32, LK = BK + 8;
  __shared__ __align__(32) half As[TC_M * LK];
  __shared__ __align__(32) half B1[64 * LK];
  __shared__ __align__(32) half B2[DUAL ? 64 * LK : 16];
  __shared__ int rows[TC_M];
  const int tid = threadIdx.x, warp = tid >> 5;
  if (tid < TC_M) { int s = tile * TC_M + tid; rows[tid] = gather ? gather[s] : s; }
  __syncthreads();
  const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c1[2][2], c2[2][2];
  for (int i = 0; i < 2; ++i) for (int f = 0; f < 2; ++f) { wmma::fill_fragment(c1[i][f], 0.f); if (DUAL) wmma::fill_fragment(c2[i][f], 0.f); }
  // per thread: 4 float4 of A (rows tid/8 + 32 q, columns (tid%8)*4), 2 of 4 halves of each B (rows tid/8 + 32 q)
  const int lr = tid >> 3, lc = (tid & 7) * 4;
  float4 ra[4]; uint2 rb1[2], rb2[2];
  auto load = [&](int k0) {
    for (int q = 0; q < 4; ++q) {
      const int row = rows[lr + 32 * q];
      ra[q] = row < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(A + (size_t)row * lda + k0 + lc);
    }
    for (int q = 0; q < 2; ++q) {
      const int n = n0 + lr + 32 * q;
      rb1[q] = n < N ? *reinterpret_cast<const uint2*>(w1 + (size_t)n * C + k0 + lc) : make_uint2(0u, 0u);
      if (DUAL) rb2[q] = n < N ? *reinterpret_cast<const uint2*>(w2 + (size_t)n * C + k0 + lc) : make_uint2(0u, 0u);
    }
  };
  auto h4 = [](float4 v) {
    half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b); return u;
  };
  load(0);
  for (int k0 = 0; k0 < C; k0 += BK) {
    __syncthreads();
    for (int q = 0; q < 4; ++q) *reinterpret_cast<uint2*>(As + (lr + 32 * q) * LK + lc) = h4(ra[q]);
    for (int q = 0; q < 2; ++q) {
      *reinterpret_cast<uint2*>(B1 + (lr + 32 * q) * LK + lc) = rb1[q];
      if (DUAL) *reinterpret_cast<uint2*>(B2 + (lr + 32 * q) * LK + lc) = rb2[q];
    }
    __syncthreads();
    if (k0 + BK < C) load(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As + (wm + 16 * i) * LK + kk, LK);
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, B1 + (wn + 16 * f) * LK + kk, LK);
        for (int i = 0; i < 2; ++i) wmma::mma_sync(c1[i][f], a[i], b, c1[i][f]);
        if (DUAL) {
          wmma::load_matrix_sync(b, B2 + (wn + 16 * f) * LK + kk, LK);
          for (int i = 0; i < 2; ++i) wmma::mma_sync(c2[i][f], a[i], b, c2[i][f]);
        }
      }
    }
  }
  for (int i = 0; i < 2; ++i)
    for (int f = 0; f < 2; ++f) {
      const int n = n0 + wn + 16 * f;
      if (n >= N) continue;
      if (DUAL) {
        for (int t = 0; t < c1[i][f].num_elements; ++t) { const float v = c1[i][f].x[t]; c1[i][f].x[t] = v / (1.f + expf(-v)) * c2[i][f].x[t]; }
      }
      wmma::store_matrix_sync(Y + ((size_t)tile * TC_M + wm + 16 * i) * N + n, c1[i][f], N, wmma::mem_row_major);
    }
#else
  __trap();
#endif
}
inline bool moeTensorCores(int C, int Hd) {
  static int cc = -1;
  if (cc < 0) { int dev = 0; CK(cudaGetDevice(&dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); cc = pr.major * 10 + pr.minor; }
  return cc >= 70 && C % 32 == 0 && Hd % 32 == 0;
}
// out[p, :] = (out[p, :] + sum_k w[p,k] Y[slot(p,k), :]) * valid[p]   (out holds the shared expert)
__global__ void combineK(float* out, const float* Y, const int* posSlot, const float* wsel, const float* valid, size_t P, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  size_t p = t / C; int c = (int)(t % C);
  if (valid && valid[p] == 0.f) { out[t] = 0.f; return; }
  float acc = 0.f;
  for (int k = 0; k < TOPK; ++k) {
    int s = posSlot[p * TOPK + k];
    if (s >= 0) acc += wsel[p * TOPK + k] * Y[(size_t)s * C + c];
  }
  out[t] = out[t] + acc;
}

#if LF_OFOLD_MOE80
// ---------------------------------------------------------------- sm_80+ Adaptive mma.sync.m16n8k16 MoE Crusher
// Opt-in (-DLF_OFOLD_MOE80=1):
//  1. Warp-coalesced router (route80K) + tail-zeroing scan (scan80K) + SMEM-histogram assign (assign80K):
//     eliminates 256B-strided logits loads, double expf, 64-element register arrays, slotPos memset, and global atomic contention.
//  2. Pre-converted FP16 activation buffer (toHalfMaskK) shared by shared_expert + groupedUp80K, plus swigluToHalfK
//     for shared_expert output (eliminates 3x per-call toHalfRowsK launches & allocations).
//  3. Adaptive BM in {16, 32, 64, 128} mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + cp.async.cg + ldmatrix.x4
//     with bank-conflict-free sw32 SMEM, FP16 Hb (0-ULP vs stock groupedHK<false> half cast), BN=128 Down-projection
//     with fused warp-coalesced FP32 atomicAdd epilogue (eliminating Yb HBM traffic & combineK; note FP32 atomicAdd
//     introduces non-deterministic reduction order across the 7 routed experts, while default LF_OFOLD_MOE80=0 keeps
//     stock deterministic combineK), and zero-Hb fused Up+Gate+SiLU+Down (groupedFusedSmall80K) for C=64, Hd in {16, 32}.
namespace moe80 {

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int sw32(int row, int c8) { return row * 32 + (c8 ^ (((row >> 1) & 3) << 3)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mmaH(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void cp16(uint32_t, const void*, bool) { __trap(); }
__device__ __forceinline__ void cp_commit() {}
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t) { r[0] = r[1] = r[2] = r[3] = 0u; __trap(); }
__device__ __forceinline__ void mmaH(float (&c)[4], const uint32_t (&)[4], uint32_t, uint32_t) { c[0] = 0.f; __trap(); }
#endif

// Vectorized float4 -> half4 conversion with optional row-masking (zeroes invalid rows before reading x).
__global__ void __launch_bounds__(256)
toHalfMaskK(const float* __restrict__ x, half* __restrict__ y, const float* __restrict__ valid, size_t P, int C) {
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t c4 = (size_t)(C >> 2);
  if (q >= P * c4) return;
  const size_t p = q / c4;
  uint2 out;
  if (valid && valid[p] == 0.f) {
    out = make_uint2(0u, 0u);
  } else {
    const float4 v = reinterpret_cast<const float4*>(x)[q];
    const half2 a = __floats2half2_rn(v.x, v.y);
    const half2 b = __floats2half2_rn(v.z, v.w);
    out.x = *reinterpret_cast<const uint32_t*>(&a);
    out.y = *reinterpret_cast<const uint32_t*>(&b);
  }
  reinterpret_cast<uint2*>(y)[q] = out;
}

// Vectorized SwiGLU directly into half: out[i] = half(silu(g[i]) * v[i]).
__global__ void __launch_bounds__(256)
swigluToHalfK(const float* __restrict__ g, const float* __restrict__ v, half* __restrict__ out, size_t n4) {
  const size_t q = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n4) return;
  const float4 gf = reinterpret_cast<const float4*>(g)[q];
  const float4 vf = reinterpret_cast<const float4*>(v)[q];
  const float r0 = (gf.x / (1.f + expf(-gf.x))) * vf.x;
  const float r1 = (gf.y / (1.f + expf(-gf.y))) * vf.y;
  const float r2 = (gf.z / (1.f + expf(-gf.z))) * vf.z;
  const float r3 = (gf.w / (1.f + expf(-gf.w))) * vf.w;
  const half2 a = __floats2half2_rn(r0, r1);
  const half2 b = __floats2half2_rn(r2, r3);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  reinterpret_cast<uint2*>(out)[q] = u;
}

// Sub-warp coalesced top-7 router: 8 threads per position (8 experts/thread via 2x float4 loads, 16 positions/CTA),
// single expf per expert, order-preserving uint64_t (val, 63-e) bit encoding for branchless 3-step sub-warp top-7
// with exact lower-index tie-break & NaN handling, and shared-memory block histogram.
__global__ void __launch_bounds__(128)
route80K(const float* __restrict__ logits, const int* __restrict__ groups, const float* __restrict__ valid,
         const float* __restrict__ rbias, const float* __restrict__ gbias, int* __restrict__ sel,
         float* __restrict__ wsel, int* __restrict__ counts, size_t P) {
  __shared__ __align__(16) float sGb[NE];
  __shared__ int sCounts[NE];
  const int tid = threadIdx.x;
  if (tid < NE) {
    sGb[tid] = gbias[tid];
    sCounts[tid] = 0;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int sub = lane >> 3;   // 0..3 within warp
  const int sl = lane & 7;     // 0..7 within 8-thread group
  const size_t p = (size_t)blockIdx.x * 16u + (size_t)(tid >> 3);
  if (p < P) {
    if (valid && valid[p] == 0.f) {
      if (sl < TOPK) {
        sel[p * TOPK + sl] = -1;
        wsel[p * TOPK + sl] = 0.f;
      }
    } else {
      const int eBase = sl * 8;
      const float* lg = logits + p * NE + eBase;
      const float* rb = rbias + (size_t)groups[p] * NE + eBase;
      const float4 l0 = reinterpret_cast<const float4*>(lg)[0];
      const float4 l1 = reinterpret_cast<const float4*>(lg)[1];
      const float4 r0 = reinterpret_cast<const float4*>(rb)[0];
      const float4 r1 = reinterpret_cast<const float4*>(rb)[1];
      const float4 g0 = reinterpret_cast<const float4*>(sGb + eBase)[0];
      const float4 g1 = reinterpret_cast<const float4*>(sGb + eBase)[1];
      const float lArr[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
      const float rArr[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      const float gArr[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

      float sc[8];
      uint64_t pk[8];
      auto encKey = [](float v, int e) -> uint64_t {
        uint64_t ord = 0x100000000ull;  // NaN ranks above +Inf so non-finite scores are never dropped (lower e wins ties)
        if (v == v) {
          if (v == 0.f) v = 0.f;  // unify -0.0f and +0.0f for tie-break
          const int32_t bits = __float_as_int(v);
          const uint32_t u = (bits >= 0) ? ((uint32_t)bits | 0x80000000u) : (~(uint32_t)bits);
          ord = (uint64_t)u + 1ull;  // reserve 0ull for taken sentinel
        }
        return (ord << 6) | (uint64_t)(63 - e);
      };
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float s = 1.f / (1.f + expf(-lArr[i]));
        sc[i] = s;
        pk[i] = encKey((s + rArr[i]) + gArr[i], eBase + i);
      }

      const unsigned subMask = 0xffu << (sub * 8);
      int chosen[TOPK];
      float csc[TOPK];
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        uint64_t best = pk[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) best = (pk[i] > best) ? pk[i] : best;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          const uint64_t ov = __shfl_xor_sync(subMask, best, off, 8);
          if (ov > best) best = ov;
        }
        const int win = 63 - (int)(best & 63u);
        const int owner = win >> 3;
        const int loc = win & 7;
        float wsc = 0.f;
        if (sl == owner) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (loc == i) {
              wsc = sc[i];
              pk[i] = 0ull;
            }
          }
        }
        wsc = __shfl_sync(subMask, wsc, (sub << 3) | owner);
        if (sl == 0) {
          chosen[k] = win;
          csc[k] = wsc;
        }
      }
      if (sl == 0) {
        for (int a = 1; a < TOPK; ++a) {
          for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
            const int ti = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = ti;
            const float tf = csc[b]; csc[b] = csc[b - 1]; csc[b - 1] = tf;
          }
        }
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) s += csc[k];
        s = fmaxf(s, 1.17549435e-38f);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          sel[p * TOPK + k] = chosen[k];
          wsel[p * TOPK + k] = csc[k] / s;
          atomicAdd(&sCounts[chosen[k]], 1);
        }
      }
    }
  }
  __syncthreads();
  if (tid < NE && sCounts[tid]) atomicAdd(&counts[tid], sCounts[tid]);
}

// Per-expert prefix sum, tileExpert table, tail padding slotPos=-1 / slotWeight=0 (eliminates full-buffer memset),
// and resets counts[e]=0 for the next page.
__global__ void __launch_bounds__(64)
scan80K(int* __restrict__ counts, int* __restrict__ offset, int* __restrict__ cursor,
        int* __restrict__ tileExpert, int* __restrict__ nTiles,
        int* __restrict__ slotPos, float* __restrict__ slotWeight, int bm) {
  __shared__ int off[NE + 1];
  __shared__ int cnt[NE];
  const int e = threadIdx.x;
  cnt[e] = counts[e];
  __syncthreads();
  if (e == 0) {
    int o = 0;
    for (int i = 0; i < NE; ++i) {
      off[i] = o;
      o += ((cnt[i] + bm - 1) / bm) * bm;
    }
    off[NE] = o;
    *nTiles = o / bm;
  }
  __syncthreads();
  const int o0 = off[e], o1 = off[e + 1];
  offset[e] = o0;
  cursor[e] = 0;
  counts[e] = 0;
  for (int t = o0 / bm; t < o1 / bm; ++t) tileExpert[t] = e;
  for (int s = o0 + cnt[e]; s < o1; ++s) {
    slotPos[s] = -1;
    slotWeight[s] = 0.f;
  }
}

// Block-aggregated slot assignment: 128 threads/CTA for high 108-SM wave fill, reduces global atomicAdd
// contention on cursor[64] by up to 128x and stores slotWeight[s] directly alongside slotPos[s].
__global__ void __launch_bounds__(128)
assign80K(const int* __restrict__ sel, const float* __restrict__ wsel, const int* __restrict__ offset,
          int* __restrict__ cursor, int* __restrict__ slotPos, float* __restrict__ slotWeight, uint32_t tot) {
  __shared__ int sCnt[NE];
  __shared__ int sBase[NE];
  const int tid = threadIdx.x;
  if (tid < NE) sCnt[tid] = 0;
  __syncthreads();

  const uint32_t t = (uint32_t)blockIdx.x * 128u + (uint32_t)tid;
  int e = -1;
  int loc = 0;
  float w = 0.f;
  if (t < tot) {
    e = sel[t];
    if (e >= 0) {
      w = wsel[t];
      loc = atomicAdd(&sCnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < NE && sCnt[tid]) {
    sBase[tid] = offset[tid] + atomicAdd(&cursor[tid], sCnt[tid]);
  }
  __syncthreads();
  if (e >= 0) {
    const int s = sBase[e] + loc;
    slotPos[s] = (int)(t / (uint32_t)TOPK);
    slotWeight[s] = w;
  }
}

// Adaptive sm_80 Up+Gate+SiLU grouped GEMM:
//   Hb[slot, n] = half(silu((A[row(slot)] @ W1_e^T)[n]) * (A[row(slot)] @ W2_e^T)[n])
// Valid (BM, BN) combos: (128,64)[256t, dyn 48KB], (64,64)[128t], (32,64)[128t], (32,32)[128t], (16,32)[64t]. ST=3, BK=32.
template <int BM, int BN, int ST>
__global__ void __launch_bounds__((BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128),
                                  (BM == 64 && BN == 64) ? 4 : 2)
groupedUp80K(const half* __restrict__ A, const int* __restrict__ slotPos,
             const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
             int N, int C, const int* __restrict__ tileExpert, const int* __restrict__ nTiles,
             half* __restrict__ Hb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : ((BM == 16 && BN == 32) ? 64 : 128);
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64 || (BM == 32 && BN == 32)) ? 2 : 1);
  constexpr int WN_WARPS = (NTHR / 32) / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = (int)blockIdx.y * BN;
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = W2 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + 2 * BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  __shared__ int rows[BM];

  const int tid = threadIdx.x;
  if (tid < BM) rows[tid] = slotPos[(size_t)tile * BM + tid];
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = C >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB10 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB20 = smBase + SA_B + SB_B + (uint32_t)(sw32(r0, c8) * 2);

  const half* gA[PA];
  bool okA[PA];
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    okA[p] = (r >= 0);
    gA[p] = A + (size_t)(okA[p] ? r : 0) * (size_t)C + c8;
  }
  const half* gB1[PB];
  const half* gB2[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    const size_t off = (size_t)(okB[p] ? n : 0) * (size_t)C + c8;
    gB1[p] = w1 + off;
    gB2[p] = w2 + off;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t b1Off0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t b1Off1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);
  const uint32_t b2Off0 = b1Off0 + SB_B;
  const uint32_t b2Off1 = b1Off1 + SB_B;

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32;
#pragma unroll
    for (int p = 0; p < PA; ++p)
      cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
#pragma unroll
    for (int p = 0; p < PB; ++p) {
      cp16(dB10 + stByte + (uint32_t)(p * R_STEP * 64), gB1[p] + kOff, okB[p]);
      cp16(dB20 + stByte + (uint32_t)(p * R_STEP * 64), gB2[p] + kOff, okB[p]);
    }
  };

  float c1[MI][2 * NJ][4] = {};
  float c2[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t b1Base, uint32_t b2Base) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, b1Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c1[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c1[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
      ldsm4(bf, b2Base + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(c2[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(c2[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, b1Off0 + rdOff, b2Off0 + rdOff);
    step16(aOff1 + rdOff, b1Off1 + rdOff, b2Off1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * (MI * 16) + mi * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      float v0 = c1[mi][nj][0], v1 = c1[mi][nj][1];
      float v2 = c1[mi][nj][2], v3 = c1[mi][nj][3];
      v0 = (v0 / (1.f + expf(-v0))) * c2[mi][nj][0];
      v1 = (v1 / (1.f + expf(-v1))) * c2[mi][nj][1];
      v2 = (v2 / (1.f + expf(-v2))) * c2[mi][nj][2];
      v3 = (v3 / (1.f + expf(-v3))) * c2[mi][nj][3];
      *reinterpret_cast<half2*>(&stagePtr[rA * BN + col]) = __floats2half2_rn(v0, v1);
      *reinterpret_cast<half2*>(&stagePtr[rB * BN + col]) = __floats2half2_rn(v2, v3);
    }
  }
  __syncthreads();

  constexpr int VPR = BN / 8;
  constexpr int TOT_V = BM * VPR;
  for (int q = tid; q < TOT_V; q += NTHR) {
    const int r = q / VPR;
    const int c = (q % VPR) * 8;
    if (rows[r] >= 0 && n0 + c < N) {
      *reinterpret_cast<uint4*>(Hb + ((size_t)tile * BM + r) * (size_t)N + n0 + c) =
          *reinterpret_cast<const uint4*>(&stagePtr[r * BN + c]);
    }
  }
#else
  (void)A; (void)slotPos; (void)W1; (void)W2; (void)wStride; (void)N; (void)C;
  (void)tileExpert; (void)nTiles; (void)Hb;
  __trap();
#endif
}

// Adaptive sm_80 Down-projection + fused weighted scatter-accumulate into out[p, n]:
//   out[slotPos[s], n] += slotWeight[s] * (Hb[s] @ W3_e^T)[n]
// Valid (BM, BN) combos: (128,128)[256t, dyn 48KB], (64,128), (32,128), (64,64), (32,64), (16,64). ST=3, BK=32.
template <int BM, int BN, int ST>
__global__ void __launch_bounds__((BM == 128) ? 256 : 128, (BM == 64 && BN == 128) ? 4 : 2)
groupedDown80K(const half* __restrict__ Hb, const int* __restrict__ slotPos, const float* __restrict__ slotWeight,
               const half* __restrict__ W3, long long wStride, int N, int K,
               const int* __restrict__ tileExpert, const int* __restrict__ nTiles, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM == 128) ? 256 : 128;
  constexpr int NWARP = NTHR >> 5;
  constexpr int WM_WARPS = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
  constexpr int WN_WARPS = NWARP / WM_WARPS;
  constexpr int MI = (BM / WM_WARPS) / 16;
  constexpr int NJ = (BN / WN_WARPS) / 16;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PB = BN / R_STEP;
  constexpr int BK = 32;
  constexpr uint32_t SA_B = (uint32_t)(BM * BK * 2);
  constexpr uint32_t SB_B = (uint32_t)(BN * BK * 2);
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  constexpr uint32_t RING_B = (uint32_t)ST * STAGE_B;
  constexpr int EPI_ROWS = WM_WARPS * 16;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = (int)blockIdx.y * BN;
  const half* w3 = W3 + (long long)e * wStride;

  extern __shared__ __align__(16) uint8_t dynSmem[];
  __shared__ __align__(16) half staticSmem[(BM == 128) ? 16 : (ST * (BM + BN) * BK)];
  half* stagePtr = (BM == 128) ? reinterpret_cast<half*>(dynSmem) : staticSmem;
  float* epiPtr = reinterpret_cast<float*>(stagePtr);
  __shared__ int rows[BM];
  __shared__ float wts[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * BM + tid;
    rows[tid] = slotPos[s];
    wts[tid] = slotWeight[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM_WARPS, wn = warp / WM_WARPS;
  const int kc = K >> 5;
  const uint32_t smBase = su32(stagePtr);
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;
  const uint32_t dA0 = smBase + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dB0 = smBase + SA_B + (uint32_t)(sw32(r0, c8) * 2);

  constexpr int PA = (BM >= R_STEP) ? (BM / R_STEP) : 1;
  const half* gA[PA];
  bool okA[PA];
  if constexpr (BM >= R_STEP) {
#pragma unroll
    for (int p = 0; p < PA; ++p) {
      const int lr = r0 + p * R_STEP;
      okA[p] = (rows[lr] >= 0);
      gA[p] = Hb + ((size_t)tile * BM + lr) * (size_t)K + c8;
    }
  } else {
    okA[0] = (r0 < BM) && (rows[r0] >= 0);
    gA[0] = Hb + ((size_t)tile * BM + (r0 < BM ? r0 : 0)) * (size_t)K + c8;
  }

  const half* gB[PB];
  bool okB[PB];
#pragma unroll
  for (int p = 0; p < PB; ++p) {
    const int n = n0 + r0 + p * R_STEP;
    okB[p] = (n < N);
    gB[p] = w3 + (size_t)(okB[p] ? n : 0) * (size_t)K + c8;
  }

  const int aRow0 = wm * (MI * 16) + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow0 = wn * (NJ * 16) + (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;
  const uint32_t aOff0 = smBase + (uint32_t)(sw32(aRow0, aCol) * 2);
  const uint32_t aOff1 = smBase + (uint32_t)(sw32(aRow0, aCol + 16) * 2);
  const uint32_t bOff0 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol) * 2);
  const uint32_t bOff1 = smBase + SA_B + (uint32_t)(sw32(bRow0, bCol + 16) * 2);

  auto nextOff = [](uint32_t o) -> uint32_t {
    o += STAGE_B;
    return (o == RING_B) ? 0u : o;
  };
  auto issue = [&](uint32_t stByte, int k) {
    const size_t kOff = (size_t)k * 32;
    if constexpr (BM >= R_STEP) {
#pragma unroll
      for (int p = 0; p < PA; ++p)
        cp16(dA0 + stByte + (uint32_t)(p * R_STEP * 64), gA[p] + kOff, okA[p]);
    } else {
      if (r0 < BM) cp16(dA0 + stByte, gA[0] + kOff, okA[0]);
    }
#pragma unroll
    for (int p = 0; p < PB; ++p)
      cp16(dB0 + stByte + (uint32_t)(p * R_STEP * 64), gB[p] + kOff, okB[p]);
  };

  float acc[MI][2 * NJ][4] = {};

  uint32_t wrOff = 0u, rdOff = 0u;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kc) { issue(wrOff, s); wrOff = nextOff(wrOff); }
    cp_commit();
  }

  auto step16 = [&](uint32_t aBase, uint32_t bBase) {
    uint32_t af[MI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm4(af[mi], aBase + (uint32_t)(mi * 1024));
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        mmaH(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
        mmaH(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
      }
    }
  };

#pragma unroll 1
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) { issue(wrOff, k + ST - 1); wrOff = nextOff(wrOff); }
    cp_commit();
    step16(aOff0 + rdOff, bOff0 + rdOff);
    step16(aOff1 + rdOff, bOff1 + rdOff);
    rdOff = nextOff(rdOff);
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int rA = wm * 16 + g;
    const int rB = rA + 8;
#pragma unroll
    for (int nj = 0; nj < 2 * NJ; ++nj) {
      const int col = wn * (NJ * 16) + nj * 8 + tig * 2;
      epiPtr[rA * BN + col]     = acc[mi][nj][0];
      epiPtr[rA * BN + col + 1] = acc[mi][nj][1];
      epiPtr[rB * BN + col]     = acc[mi][nj][2];
      epiPtr[rB * BN + col + 1] = acc[mi][nj][3];
    }
    __syncthreads();
    for (int rl = warp; rl < EPI_ROWS; rl += NWARP) {
      const int gr = (rl >> 4) * (MI * 16) + mi * 16 + (rl & 15);
      const int p = rows[gr];
      if (p < 0) continue;
      const float w = wts[gr];
      float* dstRow = out + (size_t)p * (size_t)N + n0;
#pragma unroll
      for (int c = lane; c < BN; c += 32) {
        if (n0 + c < N) atomicAdd(dstRow + c, w * epiPtr[rl * BN + c]);
      }
    }
    if (mi + 1 < MI) __syncthreads();
  }
#else
  (void)Hb; (void)slotPos; (void)slotWeight; (void)W3; (void)wStride; (void)N; (void)K;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}

// Zero-Hb Fused Up+Gate+SiLU+Down+ScatterAdd for C=64, HD in {16, 32} (Template 64->16->64 & MSA Seq 64->32->64).
// Keeps intermediate Hb entirely in SMEM (0 HBM round-trips for Hb and Yb!).
template <int BM, int HD>
__global__ void __launch_bounds__((BM / 16) * 32, 2)
groupedFusedSmall80K(const half* __restrict__ A, const int* __restrict__ slotPos, const float* __restrict__ slotWeight,
                     const half* __restrict__ W1, const half* __restrict__ W2, const half* __restrict__ W3,
                     const int* __restrict__ tileExpert, const int* __restrict__ nTiles, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NTHR = (BM / 16) * 32;
  constexpr int R_STEP = NTHR >> 2;
  constexpr int PA = BM / R_STEP;
  constexpr int NJ_UP = HD / 16;

  const int tile = (int)blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const half* w1 = W1 + (long long)e * (long long)(HD * 64);
  const half* w2 = W2 + (long long)e * (long long)(HD * 64);
  const half* w3 = W3 + (long long)e * (long long)(64 * HD);

  __shared__ __align__(16) union {
    struct {
      half A0[BM * 32];
      half A1[BM * 32];
      half W10[HD * 32];
      half W11[HD * 32];
      half W20[HD * 32];
      half W21[HD * 32];
    } p1;
    struct {
      half Hs[BM * 32];
      half W3s[64 * 32];
    } p2;
    float epi[BM * 64];
  } sm;
  __shared__ int rows[BM];
  __shared__ float wts[BM];

  const int tid = threadIdx.x;
  if (tid < BM) {
    const size_t s = (size_t)tile * BM + tid;
    rows[tid] = slotPos[s];
    wts[tid] = slotWeight[s];
  }
  __syncthreads();

  const int warp = tid >> 5, lane = tid & 31;
  const int c8 = (tid & 3) << 3, r0 = tid >> 2;

  // Phase 1: load A[BM, 64], W1[HD, 64], W2[HD, 64] via cp.async into sw32 panels.
  const uint32_t dA0 = su32(sm.p1.A0) + (uint32_t)(sw32(r0, c8) * 2);
  const uint32_t dA1 = su32(sm.p1.A1) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
  for (int p = 0; p < PA; ++p) {
    const int r = rows[r0 + p * R_STEP];
    const bool ok = (r >= 0);
    const half* src = A + (size_t)(ok ? r : 0) * 64u + c8;
    cp16(dA0 + (uint32_t)(p * R_STEP * 64), src, ok);
    cp16(dA1 + (uint32_t)(p * R_STEP * 64), src + 32, ok);
  }
  if constexpr (HD >= R_STEP) {
    constexpr int PW = HD / R_STEP;
    const uint32_t d10 = su32(sm.p1.W10) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d11 = su32(sm.p1.W11) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d20 = su32(sm.p1.W20) + (uint32_t)(sw32(r0, c8) * 2);
    const uint32_t d21 = su32(sm.p1.W21) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
    for (int p = 0; p < PW; ++p) {
      const size_t off = (size_t)(r0 + p * R_STEP) * 64u + c8;
      cp16(d10 + (uint32_t)(p * R_STEP * 64), w1 + off, true);
      cp16(d11 + (uint32_t)(p * R_STEP * 64), w1 + off + 32, true);
      cp16(d20 + (uint32_t)(p * R_STEP * 64), w2 + off, true);
      cp16(d21 + (uint32_t)(p * R_STEP * 64), w2 + off + 32, true);
    }
  } else {
    if (r0 < HD) {
      const size_t off = (size_t)r0 * 64u + c8;
      const uint32_t swOff = (uint32_t)(sw32(r0, c8) * 2);
      cp16(su32(sm.p1.W10) + swOff, w1 + off, true);
      cp16(su32(sm.p1.W11) + swOff, w1 + off + 32, true);
      cp16(su32(sm.p1.W20) + swOff, w2 + off, true);
      cp16(su32(sm.p1.W21) + swOff, w2 + off + 32, true);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  float c1[2 * NJ_UP][4] = {};
  float c2[2 * NJ_UP][4] = {};
  const int aRow = warp * 16 + (lane & 15), aCol = (lane >> 4) << 3;
  const int bRow = (lane & 7) + ((lane >> 4) << 3), bCol = ((lane >> 3) & 1) << 3;

  auto upPanel = [&](const half* AsP, const half* W1P, const half* W2P) {
    const uint32_t aB = su32(AsP);
    const uint32_t b1B = su32(W1P);
    const uint32_t b2B = su32(W2P);
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      uint32_t af[4];
      ldsm4(af, aB + (uint32_t)(sw32(aRow, aCol + kk) * 2));
#pragma unroll
      for (int nj = 0; nj < NJ_UP; ++nj) {
        uint32_t bf[4];
        ldsm4(bf, b1B + (uint32_t)(sw32(bRow, bCol + kk) * 2) + (uint32_t)(nj * 1024));
        mmaH(c1[2 * nj],     af, bf[0], bf[1]);
        mmaH(c1[2 * nj + 1], af, bf[2], bf[3]);
        ldsm4(bf, b2B + (uint32_t)(sw32(bRow, bCol + kk) * 2) + (uint32_t)(nj * 1024));
        mmaH(c2[2 * nj],     af, bf[0], bf[1]);
        mmaH(c2[2 * nj + 1], af, bf[2], bf[3]);
      }
    }
  };
  upPanel(sm.p1.A0, sm.p1.W10, sm.p1.W20);
  upPanel(sm.p1.A1, sm.p1.W11, sm.p1.W21);
  __syncthreads();

  // Phase 2: write SwiGLU half into sm.p2.Hs (sw32 layout) and async-load W3[64, HD] into sm.p2.W3s.
  const int g = lane >> 2, tig = lane & 3;
  const int rA = warp * 16 + g, rB = rA + 8;
#pragma unroll
  for (int nj = 0; nj < 2 * NJ_UP; ++nj) {
    const int col = nj * 8 + tig * 2;
    const int col8 = col & ~7;
    const int colIn = col & 7;
    float v0 = c1[nj][0], v1 = c1[nj][1], v2 = c1[nj][2], v3 = c1[nj][3];
    v0 = (v0 / (1.f + expf(-v0))) * c2[nj][0];
    v1 = (v1 / (1.f + expf(-v1))) * c2[nj][1];
    v2 = (v2 / (1.f + expf(-v2))) * c2[nj][2];
    v3 = (v3 / (1.f + expf(-v3))) * c2[nj][3];
    *reinterpret_cast<half2*>(&sm.p2.Hs[sw32(rA, col8) + colIn]) = __floats2half2_rn(v0, v1);
    *reinterpret_cast<half2*>(&sm.p2.Hs[sw32(rB, col8) + colIn]) = __floats2half2_rn(v2, v3);
  }
  if constexpr (HD == 32) {
    constexpr int PW3 = 64 / R_STEP;
    const uint32_t dW3 = su32(sm.p2.W3s) + (uint32_t)(sw32(r0, c8) * 2);
#pragma unroll
    for (int p = 0; p < PW3; ++p) {
      cp16(dW3 + (uint32_t)(p * R_STEP * 64), w3 + (size_t)(r0 + p * R_STEP) * 32u + c8, true);
    }
  } else {
    // HD == 16: 2 chunks of 8 halves per row, 64 rows = 128 cp16 total.
    constexpr int R3_STEP = NTHR >> 1;
    constexpr int PW3 = 64 / R3_STEP;
    const int r3 = tid >> 1, c3 = (tid & 1) << 3;
    const uint32_t dW3 = su32(sm.p2.W3s) + (uint32_t)(sw32(r3, c3) * 2);
#pragma unroll
    for (int p = 0; p < PW3; ++p) {
      cp16(dW3 + (uint32_t)(p * R3_STEP * 64), w3 + (size_t)(r3 + p * R3_STEP) * 16u + c3, true);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  float acc[8][4] = {};
  const uint32_t hB = su32(sm.p2.Hs);
  const uint32_t w3B = su32(sm.p2.W3s);
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16) {
    uint32_t af[4];
    ldsm4(af, hB + (uint32_t)(sw32(aRow, aCol + kk) * 2));
    const uint32_t bBase = w3B + (uint32_t)(sw32(bRow, bCol + kk) * 2);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t bf[4];
      ldsm4(bf, bBase + (uint32_t)(nj * 1024));
      mmaH(acc[2 * nj],     af, bf[0], bf[1]);
      mmaH(acc[2 * nj + 1], af, bf[2], bf[3]);
    }
  }
  __syncthreads();

  // Phase 3: stage 16x64 per warp into sm.epi and warp-coalesced scatter-add into out[p, 0..63].
#pragma unroll
  for (int nj = 0; nj < 8; ++nj) {
    const int col = nj * 8 + tig * 2;
    sm.epi[rA * 64 + col]     = acc[nj][0];
    sm.epi[rA * 64 + col + 1] = acc[nj][1];
    sm.epi[rB * 64 + col]     = acc[nj][2];
    sm.epi[rB * 64 + col + 1] = acc[nj][3];
  }
  __syncwarp();
  for (int i = 0; i < 16; ++i) {
    const int r = warp * 16 + i;
    const int p = rows[r];
    if (p < 0) continue;
    const float w = wts[r];
    float* dst = out + (size_t)p * 64u;
    atomicAdd(dst + lane,      w * sm.epi[r * 64 + lane]);
    atomicAdd(dst + lane + 32, w * sm.epi[r * 64 + lane + 32]);
  }
#else
  (void)A; (void)slotPos; (void)slotWeight; (void)W1; (void)W2; (void)W3;
  (void)tileExpert; (void)nTiles; (void)out;
  __trap();
#endif
}

// Rule-5 loaded-code portability probe: verify hardware cc >= 80 AND compiled PTX >= 80 for sm_80 kernels.
template <class K>
inline bool probeKernel80(K k, int dynSmemBytes = 0) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (a.ptxVersion < 80) return false;
  if (dynSmemBytes > 0) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynSmemBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return true;
}

inline bool ready80() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> state[64] = {};  // 0 = unchecked, 1 = ready, -1 = unavailable
  const int cached = state[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      (maj * 10 + min) < 80) {
    (void)cudaGetLastError();
    state[dev].store(-1, std::memory_order_release);
    return false;
  }
  const bool ok =
      probeKernel80(groupedUp80K<128, 64, 3>, 49152) &&
      probeKernel80(groupedUp80K<64, 64, 3>) &&
      probeKernel80(groupedUp80K<32, 64, 3>) &&
      probeKernel80(groupedUp80K<32, 32, 3>) &&
      probeKernel80(groupedUp80K<16, 32, 3>) &&
      probeKernel80(groupedDown80K<128, 128, 3>, 49152) &&
      probeKernel80(groupedDown80K<64, 128, 3>) &&
      probeKernel80(groupedDown80K<32, 128, 3>) &&
      probeKernel80(groupedDown80K<64, 64, 3>) &&
      probeKernel80(groupedDown80K<32, 64, 3>) &&
      probeKernel80(groupedDown80K<16, 64, 3>) &&
      probeKernel80(groupedFusedSmall80K<64, 16>) &&
      probeKernel80(groupedFusedSmall80K<16, 16>) &&
      probeKernel80(groupedFusedSmall80K<64, 32>) &&
      probeKernel80(groupedFusedSmall80K<16, 32>);
  if (!ok) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(STREAM, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
  }
  state[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}

inline bool canDispatch80(int C, int Hd) {
  if (!ready80()) return false;
  if (C == 64 && (Hd == 16 || Hd == 32)) return true;
  return (C > 0) && (Hd > 0) && (C % 64 == 0) && (Hd % 32 == 0);
}

inline int chooseBM80(size_t np, int C, int Hd) {
  if (C == 64 && (Hd == 16 || Hd == 32)) return (np <= 1024u) ? 16 : 64;
  if (np <= 512u) return 16;
  if (np <= 1500u || (Hd % 64 != 0)) return 32;
  if (np > 3500u && (C % 128 == 0)) return 128;
  return 64;
}

inline void moeSwiglu80(const L& ff, const float* x, float* out, size_t P, int C, int Hd,
                        const Wp& w1, const Wp& w2, const Wp& w3, const int* groups, const float* valid) {
  const bool fusedSmall = (C == 64 && (Hd == 16 || Hd == 32));
  const size_t maxByHb = ((size_t)128 << 20) / std::max<size_t>(1, (size_t)TOPK * (size_t)Hd);
  const size_t maxByL2 = fusedSmall ? (size_t)65536 : (size_t)49152;
  const size_t page = std::max<size_t>(4096, std::min<size_t>(P, std::min(maxByHb, maxByL2)));
  const int maxBm = chooseBM80(page, C, Hd);
  const int minBm = 16;
  const size_t maxSlots = ((page * TOPK + (size_t)NE * maxBm) / maxBm) * maxBm;
  const size_t maxTileCap = (page * TOPK + (size_t)NE * minBm) / minBm;

  // Pack scratch into 3 stream-ordered allocations (replaces 13 per-call allocs in stock moeSwiglu);
  // align every sub-slice to 64 elements (128-256 B) so float4/uint4 loads stay 16 B aligned even for odd P.
  auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
  const size_t nMeta = align64((size_t)(3 * NE + 1) + maxTileCap);
  const size_t nSel = align64(page * TOPK);
  const size_t nSlots = align64(maxSlots);
  const size_t nInt = nMeta + nSel + nSlots;
  int* iBuf = tmp<int>(nInt);
  int* meta = iBuf;
  int* sel = meta + nMeta;
  int* slotPos = sel + nSel;
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;

  const size_t nLog = align64(page * NE);
  const size_t nSgv = align64(page * Hd);
  const size_t nFlt = nLog + nSel + nSlots + 2 * nSgv;
  float* fBuf = tmpf(nFlt);
  float* logits = fBuf;
  float* wsel = logits + nLog;
  float* slotWeight = wsel + nSel;
  float* sg = slotWeight + nSlots;
  float* sv = sg + nSgv;

  // Hb (half) also serves as sgh (shared_expert SwiGLU half input) before groupedUp80K starts.
  const size_t nXph = align64(page * C);
  const size_t hbElems = align64(fusedSmall ? (page * Hd) : std::max(page * Hd, maxSlots * Hd));
  half* hBuf = tmp<half>(nXph + hbElems);
  half* xph = hBuf;
  half* Hb = xph + nXph;

  const L se = ff.sub("shared_expert");
  zero(counts, NE * 4);
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C;
    float* op = out + p0 * C;
    const float* vp = valid ? valid + p0 : nullptr;
    const int bm = chooseBM80(np, C, Hd);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * bm) / bm);

    // 1. Pedantic FP32 router logits + sub-warp coalesced top-7 routing + scan + block-aggregated assign.
    gemmF32(xp, ff("router/weight"), logits, np, C, NE);
    route80K<<<blocks(np, 16), 128, 0, STREAM>>>(logits, groups + p0, vp, ff("routing_bias"),
                                                 ff("global_routing_bias"), sel, wsel, counts, np);
    scan80K<<<1, NE, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, slotPos, slotWeight, bm);
    assign80K<<<blocks(np * TOPK, 128), 128, 0, STREAM>>>(sel, wsel, offset, cursor, slotPos, slotWeight,
                                                          (uint32_t)(np * TOPK));

    // 2. Single FP32->FP16 activation conversion (masked on invalid rows) + shared expert directly into op.
    toHalfMaskK<<<blocks(np * (size_t)(C >> 2), 256), 256, 0, STREAM>>>(xp, xph, vp, np, C);
    gemm(xph, se("gate_projection/weight"), sg, np, C, Hd);
    gemm(xph, se("value_projection/weight"), sv, np, C, Hd);
    swigluToHalfK<<<blocks((np * (size_t)Hd) >> 2, 256), 256, 0, STREAM>>>(sg, sv, Hb, (np * (size_t)Hd) >> 2);
    gemm(Hb, se("output_projection/weight"), op, np, Hd, C);

    // 3. Adaptive sm_80 Tensor Core routed experts + fused weighted scatter-accumulate into op.
    if (fusedSmall) {
      if (Hd == 16) {
        if (bm == 16)
          groupedFusedSmall80K<16, 16><<<tiles, 32, 0, STREAM>>>(xph, slotPos, slotWeight, w1.h, w2.h, w3.h, tileExpert, nTiles, op);
        else
          groupedFusedSmall80K<64, 16><<<tiles, 128, 0, STREAM>>>(xph, slotPos, slotWeight, w1.h, w2.h, w3.h, tileExpert, nTiles, op);
      } else {
        if (bm == 16)
          groupedFusedSmall80K<16, 32><<<tiles, 32, 0, STREAM>>>(xph, slotPos, slotWeight, w1.h, w2.h, w3.h, tileExpert, nTiles, op);
        else
          groupedFusedSmall80K<64, 32><<<tiles, 128, 0, STREAM>>>(xph, slotPos, slotWeight, w1.h, w2.h, w3.h, tileExpert, nTiles, op);
      }
    } else {
      if (bm == 16) {
        groupedUp80K<16, 32, 3><<<dim3(tiles, (Hd + 31) / 32), 64, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        groupedDown80K<16, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
            Hb, slotPos, slotWeight, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, op);
      } else if (bm == 32) {
        if (Hd % 64 == 0) {
          groupedUp80K<32, 64, 3><<<dim3(tiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        } else {
          groupedUp80K<32, 32, 3><<<dim3(tiles, (Hd + 31) / 32), 128, 0, STREAM>>>(
              xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        }
        if (C % 128 == 0) {
          groupedDown80K<32, 128, 3><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, slotPos, slotWeight, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, op);
        } else {
          groupedDown80K<32, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, slotPos, slotWeight, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, op);
        }
      } else if (bm == 128) {
        groupedUp80K<128, 64, 3><<<dim3(tiles, (Hd + 63) / 64), 256, 49152, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        groupedDown80K<128, 128, 3><<<dim3(tiles, (C + 127) / 128), 256, 49152, STREAM>>>(
            Hb, slotPos, slotWeight, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, op);
      } else {
        groupedUp80K<64, 64, 3><<<dim3(tiles, (Hd + 63) / 64), 128, 0, STREAM>>>(
            xph, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C, tileExpert, nTiles, Hb);
        if (C % 128 == 0) {
          groupedDown80K<64, 128, 3><<<dim3(tiles, (C + 127) / 128), 128, 0, STREAM>>>(
              Hb, slotPos, slotWeight, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, op);
        } else {
          groupedDown80K<64, 64, 3><<<dim3(tiles, (C + 63) / 64), 128, 0, STREAM>>>(
              Hb, slotPos, slotWeight, w3.h, (long long)C * Hd, C, Hd, tileExpert, nTiles, op);
        }
      }
    }
  }
  fr(iBuf); fr(fBuf); fr(hBuf);
}

}  // namespace moe80
#endif

// a SwiGLU MoE (MoEExperts, act swiglu) on P positions of width C: out[P, C] = MoE(x); `ff` is the feed_forward
// layer (router/weight, routing_bias, global_routing_bias, gate_weight, value_weight, output_weight, shared_expert/*);
// groups[P] the routing group, valid[P] (nullable: all) the mask. x must be zero where invalid (the caller masks).
inline void moeSwiglu(const L& ff, const float* x, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
  const int Hd = ff.dim("gate_weight", 1);
  const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
  const bool half16 = !EXACT && w1.h;         // the default path: the experts' f16 weights
#if LF_OFOLD_MOE80
  if (half16 && w2.h && w3.h && moe80::canDispatch80(C, Hd)) {
    const L se = ff.sub("shared_expert");
    if (se("gate_projection/weight").h && se("value_projection/weight").h && se("output_projection/weight").h) {
      moe80::moeSwiglu80(ff, x, out, P, C, Hd, w1, w2, w3, groups, valid);
      return;
    }
  }
#endif
  const bool tc = half16 && moeTensorCores(C, Hd);
  const int tm = tc ? TC_M : TM;
  // pages: the routed slots' hidden and output rows bounded to ~0.75 GB
  const size_t perPos = (size_t)TOPK * (Hd + C) + NE + 4 * TOPK;
  const size_t page = std::max<size_t>(4096, std::min<size_t>(P, ((size_t)192 << 20) / perPos));
  const size_t maxSlots = page * TOPK + (size_t)NE * TC_M;
  float* logits = tmpf(page * NE);
  int* sel = tmp<int>(page * TOPK); float* wsel = tmpf(page * TOPK);
  int* posSlot = tmp<int>(page * TOPK); int* slotPos = tmp<int>(maxSlots);
  int* meta = tmp<int>(3 * NE + 1 + maxSlots / TM);   // (TM: the smaller tile, the more tiles)
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;
  float* Hb = tmpf(maxSlots * Hd); float* Yb = tmpf(maxSlots * C);
  float* sg = tmpf(page * Hd); float* sv = tmpf(page * Hd);
  const L se = ff.sub("shared_expert");
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C; float* op = out + p0 * C;
    gemmF32(xp, ff("router/weight"), logits, np, C, NE);
    zero(counts, NE * 4);
    routeK<<<blocks(np, 128), 128, 0, STREAM>>>(logits, groups + p0, valid ? valid + p0 : nullptr, ff("routing_bias"),
                                           ff("global_routing_bias"), sel, wsel, counts, np);
    scanK<<<1, NE, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, tm);
    CK(cudaMemsetAsync(slotPos, 0xff, maxSlots * 4, STREAM));
    assignK<<<blocks(np * TOPK), 256, 0, STREAM>>>(sel, offset, cursor, slotPos, posSlot, np);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * tm) / tm);
    if (tc) {
      groupedHK<true><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C,
                                                                       tileExpert, nTiles, Hb);
      groupedHK<false><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3.h, nullptr, (long long)C * Hd, C, Hd,
                                                                       tileExpert, nTiles, Yb);
    } else if (half16) {
      groupedK<true, half><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1.h, w2.h, (long long)Hd * C, Hd,
                                                                            C, tileExpert, nTiles, Hb);
      groupedK<false, half><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3.h, nullptr, (long long)C * Hd,
                                                                            C, Hd, tileExpert, nTiles, Yb);
    } else {
      groupedK<true, float><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1, w2, (long long)Hd * C, Hd, C,
                                                                             tileExpert, nTiles, Hb);
      groupedK<false, float><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3, nullptr, (long long)C * Hd, C,
                                                                             Hd, tileExpert, nTiles, Yb);
    }
    // the shared expert into out
    gemm(xp, se("gate_projection/weight"), sg, np, C, Hd);
    gemm(xp, se("value_projection/weight"), sv, np, C, Hd);
    gate(sg, sg, sv, np * Hd, 1);
    gemm(sg, se("output_projection/weight"), op, np, Hd, C);
    combineK<<<blocks(np * C), 256, 0, STREAM>>>(op, Yb, posSlot, wsel, valid ? valid + p0 : nullptr, np, C);
  }
  fr(logits); fr(sel); fr(wsel); fr(posSlot); fr(slotPos); fr(meta); fr(Hb); fr(Yb); fr(sg); fr(sv);
}

// the atom-pair encoder's ReLU MoE (16->2->2->16 at the input embedding, 64->8->8->64 in the denoiser), one position a
// thread: out[p] = (shared(x) + sum w_k expert_k(x)) * valid; expert(x) = W3 relu(W2 relu(W1 x))
template <int C, int HD>
__global__ void moeReluK(const float* __restrict__ x, float* __restrict__ out, const int* __restrict__ groups,
                         const float* __restrict__ valid, size_t P, const float* __restrict__ Wr,
                         const float* __restrict__ rb, const float* __restrict__ gb, const float* __restrict__ W1,
                         const float* __restrict__ W2, const float* __restrict__ W3, const float* __restrict__ S1,
                         const float* __restrict__ S2, const float* __restrict__ S3) {
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  float* o = out + p * C;
  if (valid[p] == 0.f) { for (int c = 0; c < C; ++c) o[c] = 0.f; return; }
  float xv[C];
  for (int c = 0; c < C; ++c) xv[c] = x[p * C + c];
  float sc[NE], key[NE];
  const float* rbg = rb + (size_t)groups[p] * NE;
  for (int e = 0; e < NE; ++e) {
    float a = 0.f;
    for (int c = 0; c < C; ++c) a += Wr[e * C + c] * xv[c];
    sc[e] = 1.f / (1.f + expf(-a));
    key[e] = (sc[e] + rbg[e]) + gb[e];
  }
  int chosen[TOPK]; unsigned long long taken = 0;
  for (int k = 0; k < TOPK; ++k) {
    int best = -1; float bv = 0.f;
    for (int e = 0; e < NE; ++e) if (!((taken >> e) & 1ull) && (best < 0 || key[e] > bv)) { best = e; bv = key[e]; }
    taken |= 1ull << best; chosen[k] = best;
  }
  float s = 0.f;
  for (int k = 0; k < TOPK; ++k) s += sc[chosen[k]];
  s = fmaxf(s, 1.17549435e-38f);
  auto expert = [&](const float* w1, const float* w2, const float* w3, float* y) {
    float h1[HD], h2[HD];
    for (int i = 0; i < HD; ++i) { float a = 0.f; for (int c = 0; c < C; ++c) a += w1[i * C + c] * xv[c]; h1[i] = fmaxf(a, 0.f); }
    for (int i = 0; i < HD; ++i) { float a = 0.f; for (int j = 0; j < HD; ++j) a += w2[i * HD + j] * h1[j]; h2[i] = fmaxf(a, 0.f); }
    for (int c = 0; c < C; ++c) { float a = 0.f; for (int j = 0; j < HD; ++j) a += w3[c * HD + j] * h2[j]; y[c] = a; }
  };
  float acc[C], y[C];
  for (int c = 0; c < C; ++c) acc[c] = 0.f;
  for (int e = 0; e < NE; ++e) {          // (in expert order: the einsum's)
    if (!((taken >> e) & 1ull)) continue;
    expert(W1 + (size_t)e * HD * C, W2 + (size_t)e * HD * HD, W3 + (size_t)e * C * HD, y);
    const float w = sc[e] / s;
    for (int c = 0; c < C; ++c) acc[c] += w * y[c];
  }
  expert(S1, S2, S3, y);
  for (int c = 0; c < C; ++c) o[c] = y[c] + acc[c];
}
inline void moeRelu(const L& ff, const float* x, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
  const L se = ff.sub("shared_expert");
  auto run = [&](auto k) {
    k<<<blocks(P, 128), 128, 0, STREAM>>>(x, out, groups, valid, P, ff("router/weight"), ff("routing_bias"),
                                         ff("global_routing_bias"), ff("input_weight"), ff("intermediate_weight"),
                                         ff("output_weight"), se("input_projection/weight"),
                                         se("intermediate_projection/weight"), se("output_projection/weight"));
  };
  const int hd = ff.dim("input_weight", 1);
  if (C == 16 && hd == 2) run(moeReluK<16, 2>);
  else if (C == 64 && hd == 8) run(moeReluK<64, 8>);
  else { fprintf(stderr, "ofold: no atom-pair MoE kernel for %d -> %d\n", C, hd); lfExit(1); }
}

}  // namespace ofo
