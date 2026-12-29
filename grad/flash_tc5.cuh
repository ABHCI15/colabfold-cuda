// The grid attention's forward on the B200's tcgen05 tensor cores (sm_100a): gridFwdBf's contract - its tiles, key
// terms and bias tile, its log-sum-exp pair and fused gate - with the matrix products issued by one thread into
// tensor memory instead of 4,000 mma.sync a tile across the warps. gridFwdBf measured 155 TFLOP/s at 768 tokens on the
// B200 (cuDNN's tcgen05 SDPA 360, without a bias): with 32-wide heads it was bound by issue, ~20 instructions an MMA.
//
// A block: one (row b, head h, 128 queries), 128 threads, a thread a query - tensor memory's lane is the query, so the
// row's max and sum need no shuffles. A tile of 64 keys: S = Q K^T into tensor memory (columns 0..63), each thread its
// row's 64 logits out of it (s scale log2e + bias log2e + key term, gridFwdBf's two FMAs), the online softmax, O
// (columns 64..95) rescaled in place where the max moved, P in bf16 into shared memory, O += P V. K and V double
// buffered (cp.async); the two products' completions on mbarriers. Operands without swizzle: Q, K and P K-major, V
// MN-major (its rows as they are), each in 8 x 16-byte core matrices (test_tc5.cu holds the encodings to the host).
#pragma once
#include <array>
#include <cstdint>
#include <cuda.h>
#include <mutex>

#ifndef LF_GRAD_TC5_OPT
#define LF_GRAD_TC5_OPT 1      // (1: the TMA kernel below, verified on B200; -DLF_GRAD_TC5_OPT=0 reverts to gridFwdTc)
#endif

// TMA only. 1 packs the existing PV sums. 2 or 4 shorten their add chains.
// The unrounded sum used for lse keeps its original reduction in all modes.
#ifndef LF_GRAD_TC5_PVSUM
#define LF_GRAD_TC5_PVSUM 0
#endif

namespace grad {
namespace flash {
namespace tc5 {
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// the instruction descriptor (kind::f16): bf16 A and B, f32 accumulator; bMN: B MN-major (else K-major)
__host__ __device__ constexpr uint32_t idesc(int M, int N, bool bMN) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)bMN << 16) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
// shared-memory operand descriptor: lbo bytes between core matrices along K (or 8-row groups), sbo along M/N, optional swizzle
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ uint64_t sdesc(const void* p, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return sdesc(sa(p), lbo, sbo, layout);
}
__device__ __forceinline__ void mma(uint32_t c, uint64_t a, uint64_t b, uint32_t id, bool acc) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(c), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc) : "memory");
#endif
}
__device__ __forceinline__ void commit(uint64_t* m) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory");
#endif
}
__device__ __forceinline__ void barInit(uint64_t* m) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(m)) : "memory");
#endif
}
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void fenceBefore() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}
__device__ __forceinline__ void fenceAfter() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}
__device__ __forceinline__ void cpWait0() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void fenceProxy() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
// 32 consecutive columns of this warp's 32 lanes (a thread its lane's), and back
__device__ __forceinline__ void ld32nw(uint32_t addr, uint32_t* r) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(addr) : "memory");
#endif
}
__device__ __forceinline__ void ldWait() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void st32nw(uint32_t addr, const uint32_t* r) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
                  "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
                  "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]) : "memory");
#endif
}
__device__ __forceinline__ void stWait() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void ld32(uint32_t addr, float* v) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint32_t r[32];
  ld32nw(addr, r);
  ldWait();
#pragma unroll
  for (int i = 0; i < 32; ++i) v[i] = __uint_as_float(r[i]);
#endif
}
__device__ __forceinline__ void st32(uint32_t addr, const float* v) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint32_t r[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) r[i] = __float_as_uint(v[i]);
  st32nw(addr, r);
  stWait();
#endif
}
// whether this binary carries sm_100a code (tcgen05) for the current device: graph-safe metadata check (no stream-0 work)
__global__ void probeK(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t s[4];
  s[threadIdx.x & 3] = threadIdx.x;
  __syncthreads();
  if (out) *out = (int)s[(threadIdx.x + 1) & 3];
#else
  (void)out;
#endif
}
inline bool ready() {
  static std::mutex mu;
  static std::array<int8_t, 64> cache{};   // 0: uninit, 1: ok, -1: unavailable
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { cudaGetLastError(); return false; }
  std::lock_guard<std::mutex> hold(mu);
  if (dev < (int)cache.size() && cache[dev] != 0) return cache[dev] > 0;
  int major = 0;
  cudaFuncAttributes fa{};
  const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                  major == 10 &&
                  cudaFuncGetAttributes(&fa, probeK) == cudaSuccess &&
                  fa.binaryVersion >= 100 && fa.sharedSizeBytes > 0;
  if (!ok) cudaGetLastError();
  if (dev < (int)cache.size()) cache[dev] = ok ? 1 : -1;
  return ok;
}

__device__ __forceinline__ void barInitN(uint64_t* m, int n) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory");
#endif
}
__device__ __forceinline__ void barArrive(uint64_t* m) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory");
#endif
}
// the calling thread's cp.async copies so far, arriving on m once they land (the barrier's count holds the arrival)
__device__ __forceinline__ void cpArrive(uint64_t* m) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(sa(m)) : "memory");
#endif
}
}  // namespace tc5

// A block: one (row b, head h, 256 queries) in two query tiles of 128, ten warps with a role each - warps 0-3 and 4-7
// the two tiles' softmaxes (a thread a query: tensor memory's lane), warp 8 the products (one thread issues both tiles'
// S = Q K^T and O += P V), warp 9 the loads (K, V and the key terms, three stages ahead). Each tile's S and P double
// buffered (S in tensor memory, P in shared), so a softmax never waits on a product: S of tile j + 2 is issued while
// tile j's P is being written, and the two tiles' softmaxes overlap the products besides. O is rescaled lazily (as
// FlashAttention-4 does): a row keeps a shifted reference mx = peak + LAZY until a tile's max passes mx, so x - mx <= 0
// and P <= 1 always (no 2^LAZY amplification of FP32 sum or O), while rescaling stays equally rare - the log-sum-exp
// pair it writes (mx / log2e, log(sum at mx)) differs from gridFwdBf's individually, and their sum (all the backward
// reads) does not.
// The handoffs on mbarriers: K/V full (landed) and free (both tiles' products of it done); per tile and buffer S full,
// S read (its softmax has it in registers), P full (written), P free (its O += P V done).
constexpr int TQ = 128, TK = 64, TS = 3;
constexpr float LAZY = 8.f;   // (the max's slack, in base 2, before O is rescaled)
// NG query tiles a block (NG = 2: 256 queries; 3: 384 - three softmaxes a scheduler partition, where two left the
// exponential unit idle 3/4 of the time); warps: 4 NG softmax, the products', the loads'
template <int NG> __host__ __device__ constexpr int tcWarps() { return 4 * NG + 2; }
// shared memory: Q [NG][128 x 32], TS stages of K and V [64 x 32], P [NG tiles][2 buffers][128 x 64] (bf16), TS
// stages of the key terms, the barriers
template <int NG>
constexpr size_t gridFwdTcSmem() { return (size_t)NG * TQ * 32 * 2 + TS * 2 * TK * 32 * 2 + (size_t)2 * NG * TQ * TK * 2 + TS * TK * 4 + (2 * TS + 8 * NG) * 8; }

template <int NG>
__global__ void __launch_bounds__(32 * tcWarps<NG>(), 1) gridFwdTc(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_,
                                                         __nv_bfloat16* __restrict__ o, int ldo, float* __restrict__ lse,
                                                         __nv_bfloat16* __restrict__ gate, int ldg, __nv_bfloat16* __restrict__ og,
                                                         int ldog, const float* __restrict__ ka2, int kpad) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int D = 32;
  extern __shared__ __align__(1024) unsigned char tsm[];
  uint16_t* Qs = reinterpret_cast<uint16_t*>(tsm);                        // [tile] core matrices ((q / 8) 4 + d / 8)
  constexpr int MW = 4 * NG, LW = 4 * NG + 1, NT = 32 * tcWarps<NG>();   // (the products' warp, the loads')
  uint16_t* KVs = Qs + NG * TQ * D;                                       // [stage][K, V][64 x 32]
  uint16_t* Ps = KVs + TS * 2 * TK * D;                                   // [tile][buffer] core matrices ((q / 8) 8 + k / 8)
  float* KAs = reinterpret_cast<float*>(Ps + 2 * NG * TQ * TK);           // [stage][64]
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(KAs + TS * TK);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + 2 * NG, *pFull = sRead + 2 * NG, *pFree = pFull + 2 * NG;   // [tile 2 + buffer]
  __shared__ uint32_t tmBase;
  const int nqb = (a.Q + NG * TQ - 1) / (NG * TQ);
  const int qb = blockIdx.x % nqb, h = (blockIdx.x / nqb) % a.H, b = blockIdx.x / (nqb * a.H);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qb * NG * TQ;
  auto kOff = [](int r, int c) { return ((r >> 3) * 4 + c) * 64 + (r & 7) * 8; };          // K-major, 4 chunks a row group
  auto vOff = [](int r, int c) { return (c * (TK / 8) + (r >> 3)) * 64 + (r & 7) * 8; };   // V: MN-major, k-groups adjacent
  for (int i = tid; i < NG * TQ * 4; i += NT) {
    const int r = i >> 2, c = i & 3;
    const bool on = q0 + r < qs_.N && c * 8 < qs_.W;
    cp16(Qs + (r / TQ) * TQ * D + kOff(r % TQ, c), on ? hrow(qs_, b, h, q0 + r) + c * 8 : qs_.p, on);
  }
  cpCommit();
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tc5::sa(&tmBase)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { tc5::barInitN(kvFull + s, 32); tc5::barInitN(kvFree + s, 1); }
    for (int i = 0; i < 2 * NG; ++i) { tc5::barInitN(sFull + i, 1); tc5::barInitN(sRead + i, 4); tc5::barInitN(pFull + i, 4); tc5::barInitN(pFree + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tc5::cpWait0();
  tc5::fenceProxy();
  tc5::fenceBefore();
  __syncthreads();
  tc5::fenceAfter();
  const uint32_t tm = tmBase;   // S [tile 2 + buffer] at columns 64 i, O [tile] at 128 NG + 32 tile
  const int nk = (a.K + TK - 1) / TK;
  if (warp == LW) {
    for (int j = 0; j < nk; ++j) {
      const int s = j % TS, k0 = j * TK;
      if (j >= TS) tc5::barWait(kvFree + s, ((j - TS) / TS) & 1);
      uint16_t* Kt = KVs + s * 2 * TK * D; uint16_t* Vt = Kt + TK * D;
#pragma unroll 4
      for (int i = lane; i < TK * 4; i += 32) {
        const int r = i >> 2, c = i & 3;
        const bool on = k0 + r < ks_.N && c * 8 < ks_.W;
        cp16(Kt + kOff(r, c), on ? hrow(ks_, b, h, k0 + r) + c * 8 : ks_.p, on);
        cp16(Vt + vOff(r, c), on ? hrow(vs_, b, h, k0 + r) + c * 8 : vs_.p, on);
      }
      if (lane < TK / 4) cp16(KAs + s * TK + lane * 4, ka2 + (size_t)b * kpad + k0 + lane * 4, true);
      tc5::cpArrive(kvFull + s);
    }
  } else if (warp == MW) {
    if (lane == 0) {
      constexpr uint32_t ID1 = tc5::idesc(TQ, TK, false), ID2 = tc5::idesc(TQ, D, true);
      auto kvReady = [&](int j) {
        tc5::barWait(kvFull + j % TS, (j / TS) & 1);
        tc5::fenceProxy();
        tc5::fenceAfter();
      };
      auto S = [&](int g, int j) {   // S_g(j) = Q_g K(j)^T into buffer j % 2, once that buffer's last S is in registers
        const int i = g * 2 + (j & 1);
        if (j >= 2) { tc5::barWait(sRead + i, ((j - 2) >> 1) & 1); tc5::fenceAfter(); }
        const uint16_t* Kt = KVs + (j % TS) * 2 * TK * D;
#pragma unroll
        for (int k = 0; k < D / 16; ++k)
          tc5::mma(tm + i * TK, tc5::sdesc(Qs + g * TQ * D + k * 128, 128, 512), tc5::sdesc(Kt + k * 128, 128, 512), ID1, k > 0);
        tc5::commit(sFull + i);
      };
      for (int j = 0; j < nk && j < 2; ++j) { kvReady(j); for (int g = 0; g < NG; ++g) S(g, j); }
      for (int j = 0; j < nk; ++j) {
        const uint16_t* Vt = KVs + (j % TS) * 2 * TK * D + TK * D;
        for (int g = 0; g < NG; ++g) {
          const int i = g * 2 + (j & 1);
          tc5::barWait(pFull + i, (j >> 1) & 1);
          tc5::fenceAfter();
#pragma unroll
          for (int k = 0; k < TK / 16; ++k)   // O_g += P_g V: four K-16 steps over the keys
            tc5::mma(tm + 2 * NG * TK + g * D, tc5::sdesc(Ps + i * TQ * TK + k * 128, 128, (TK / 8) * 128),
                     tc5::sdesc(Vt + k * 128, 128, (TK / 8) * 128), ID2, j > 0 || k > 0);
          tc5::commit(pFree + i);
        }
        tc5::commit(kvFree + j % TS);
        if (j + 2 < nk) { kvReady(j + 2); for (int g = 0; g < NG; ++g) S(g, j + 2); }
      }
    }
  } else {
    const int g = warp >> 2, r = tid & 127, q = q0 + g * TQ + r;
    const uint32_t lane0 = (uint32_t)((warp & 3) * 32) << 16, tmO = tm + 2 * NG * TK + g * D;
    const float sl2 = (float)a.scale * LOG2E;
    const uint16_t* brow = bt.p && q < a.Q ? bt.p + h * bt.sh + (size_t)q * bt.ld : nullptr;
    // the row's 64 bias values (bf16, 128 bytes): the next tile's loaded as soon as this tile's are consumed, the rest of
    // the tile (its exponentials, P, the handoffs) covering the load
    uint4 bw[8];
    auto biasLoad = [&](int k0) {
#pragma unroll
      for (int j = 0; j < 8; ++j) bw[j] = brow ? __ldg(reinterpret_cast<const uint4*>(brow + k0) + j) : make_uint4(0, 0, 0, 0);
    };
    biasLoad(0);
    // Backward reconstructs exp(score - lse) from unrounded scores.
    // Use the BF16 weights consumed by PV only for the output denominator.
    float mx = -INFINITY, sum = 0.f, sumPV = 0.f;
    for (int j = 0; j < nk; ++j) {
      const int s = j % TS, i = g * 2 + (j & 1);
      tc5::barWait(kvFull + s, (j / TS) & 1);   // (the key terms)
      tc5::barWait(sFull + i, (j >> 1) & 1);
      tc5::fenceAfter();
      float x[TK];
      tc5::ld32(tm + i * TK + lane0, x);
      tc5::ld32(tm + i * TK + lane0 + 32, x + 32);
      tc5::fenceBefore();
      __syncwarp();
      if (lane == 0) tc5::barArrive(sRead + i);
      const float* ka = KAs + s * TK;
      float rmax = -INFINITY;
#pragma unroll
      for (int u = 0; u < TK; ++u) {
        const uint32_t w = (&bw[u >> 3].x)[(u >> 1) & 3];
        const float bias = __uint_as_float(u & 1 ? w & 0xffff0000u : w << 16);
        x[u] = fmaf(x[u], sl2, fmaf(bias, LOG2E, ka[u]));
        rmax = fmaxf(rmax, x[u]);
      }
      if (j + 1 < nk) biasLoad((j + 1) * TK);
      // lazily: keep mx = peak + LAZY so x[u] - nm <= 0 and P <= 1 always (no 2^LAZY overflow of sum/O)
      float alpha = 1.f;
      if (rmax > mx) {
        const float nmx = rmax + LAZY;
        alpha = mx == -INFINITY ? 1.f : ex2(mx - nmx);
        mx = nmx;
      }
      const float nm = mx == -INFINITY ? 0.f : mx;
      float rs = 0.f;
#pragma unroll
      for (int u = 0; u < TK; ++u) { x[u] = ex2(x[u] - nm); rs += x[u]; }
      sum = sum * alpha + rs;
      uint32_t pw[TK / 2];
#pragma unroll
      for (int c = 0; c < TK / 2; ++c) pw[c] = bf2(x[2 * c], x[2 * c + 1]);
      if (j > 0 && __any_sync(~0u, alpha != 1.f)) {   // O current first: every O += P V of this tile so far
        const int pi = g * 2 + ((j - 1) & 1);
        tc5::barWait(pFree + pi, ((j - 1) >> 1) & 1);
        tc5::fenceAfter();
        float ov[D];
        tc5::ld32(tmO + lane0, ov);
#pragma unroll
        for (int u = 0; u < D; ++u) ov[u] *= alpha;
        tc5::st32(tmO + lane0, ov);
      }
      if (j >= 2) { tc5::barWait(pFree + i, ((j - 2) >> 1) & 1); tc5::fenceAfter(); }   // (this buffer's last P read)
      uint16_t* P = Ps + i * TQ * TK;
#pragma unroll
      for (int c = 0; c < TK / 8; ++c)
        *reinterpret_cast<uint4*>(P + ((r >> 3) * (TK / 8) + c) * 64 + (r & 7) * 8) =
            make_uint4(pw[4 * c], pw[4 * c + 1], pw[4 * c + 2], pw[4 * c + 3]);
      tc5::fenceProxy();
      tc5::fenceBefore();
      __syncwarp();
      if (lane == 0) tc5::barArrive(pFull + i);
      float rs0 = 0.f, rs1 = 0.f;
#pragma unroll
      for (int c = 0; c < TK / 2; ++c) {
        const uint32_t w = pw[c];
        rs0 += __uint_as_float(w << 16);
        rs1 += __uint_as_float(w & 0xffff0000u);
      }
      sumPV = fmaf(sumPV, alpha, rs0 + rs1);
    }
    const int li = g * 2 + ((nk - 1) & 1);
    tc5::barWait(pFree + li, ((nk - 1) >> 1) & 1);
    tc5::fenceAfter();
    float ov[D];
    tc5::ld32(tmO + lane0, ov);
    if (q < a.Q) {
      const size_t bh = (size_t)b * a.H + h, N = (size_t)a.B * a.H * a.Q, row = (size_t)b * a.Q + q;
      const float inv = sumPV > 0.f ? 1.f / sumPV : 0.f;
#pragma unroll
      for (int n = 0; n < D; n += 2) {
        const int c = h * D + n;
        const uint32_t w = bf2(ov[n] * inv, ov[n + 1] * inv);
        *reinterpret_cast<uint32_t*>(o + row * ldo + c) = w;
        if (gate) {
          uint32_t* gp = reinterpret_cast<uint32_t*>(gate + row * ldg + c);
          const uint32_t gw = *gp;
          const float s0 = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-__uint_as_float(gw << 16))))),
                      s1 = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-__uint_as_float(gw & 0xffff0000u)))));
          *gp = bf2(s0, s1);
          *reinterpret_cast<uint32_t*>(og + row * ldog + c) = bf2(__uint_as_float(w << 16) * s0, __uint_as_float(w & 0xffff0000u) * s1);
        }
      }
      lse[bh * a.Q + q] = sum > 0.f ? mx / LOG2E : -INFINITY;
      lse[N + bh * a.Q + q] = sum > 0.f ? logf(sum) : 0.f;
    }
  }
  tc5::fenceBefore();
  __syncthreads();
  if (warp == MW) {
    tc5::fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#endif
}

namespace tc5 {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeFn tmaEncoder() {
  static const EncodeFn fn = []() -> EncodeFn {
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t err = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (err == cudaSuccess && p && q == cudaDriverEntryPointSuccess) return reinterpret_cast<EncodeFn>(p);
    cudaGetLastError();
    return nullptr;
  }();
  return fn;
}

inline bool makeMap3Bf(CUtensorMap& m, const void* p, std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                       std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  EncodeFn fn = tmaEncoder();
  if (!fn) return false;
  const cuuint32_t es[3] = { 1, 1, 1 };
  return fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(p), dims.data(), strides.data(),
            box.data(), es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

constexpr uint32_t SW128 = 2, SW64 = 4;

__device__ __forceinline__ void ld16nw(uint32_t addr, uint32_t* r) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]) : "r"(addr) : "memory");
#endif
}
__device__ __forceinline__ void mmaTs(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc) : "memory");
#endif
}
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void barWaitS(uint64_t* m, uint32_t parity) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"(0x989680u) : "memory");
#endif
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
#endif
}
}  // namespace tc5

#if LF_GRAD_TC5_OPT
namespace tc5 {
inline bool makeMap2F32(CUtensorMap& m, const float* p, uint64_t d0, uint64_t d1, uint32_t b0, uint32_t b1) {
  EncodeFn fn = tmaEncoder();
  if (!fn) return false;
  const cuuint64_t dims[2] = { d0, d1 }, strides[1] = { d0 * 4 };
  const cuuint32_t box[2] = { b0, b1 }, es[2] = { 1, 1 };
  return fn(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, const_cast<float*>(p), dims, strides, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

__device__ __forceinline__ void tma2(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* m) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(sa(m)) : "memory");
#endif
}
__device__ __forceinline__ uint64_t packF2(float2 v) { return ((uint64_t)__float_as_uint(v.y) << 32) | __float_as_uint(v.x); }
__device__ __forceinline__ float2 unpackF2(uint64_t r) { return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32))); }
__device__ __forceinline__ float2 fma2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint64_t r; asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(r) : "l"(packF2(a)), "l"(packF2(b)), "l"(packF2(c))); return unpackF2(r);
#else
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}
__device__ __forceinline__ float2 add2(float2 a, float2 b) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint64_t r; asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(packF2(a)), "l"(packF2(b))); return unpackF2(r);
#else
  return make_float2(a.x + b.x, a.y + b.y);
#endif
}
__device__ __forceinline__ float2 mul2(float2 a, float2 b) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint64_t r; asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(packF2(a)), "l"(packF2(b))); return unpackF2(r);
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

// Persistent R=3-row TMA + tcgen05 gridFwdTc layout (200,704 B dynamic SMEM, 16 warps, 127 regs, 0 B spills):
// - 12 softmax warps (3 rows x 4 warps sharing one SW128 bias tile), 3 per-row MMA warps, 1 TMA load warp.
// - Q/K/V loaded via 3D TMA (SW64), Bias via 3D TMA (SW128), ka2 via 2D TMA; P staged in TMEM (mmaTs), eliminating
//   all per-tile fence.proxy.async.shared::cta stalls; epilogue transposes through per-warp 2 KB SMEM for coalesced uint4 I/O.
template <int R, int TS_>
struct TmaLay {
  static constexpr size_t Q_BYTES = (size_t)2 * R * TQ * 32 * 2;
  static constexpr size_t B_BYTES = (size_t)TQ * TK * 2;
  static constexpr size_t KV_BYTES = (size_t)R * 2 * TK * 32 * 2;
  static constexpr size_t KA_BYTES = (size_t)R * TK * 4;
  static_assert(KA_BYTES <= 1024, "KA_BYTES exceeds 1024 B stage slot");
  static constexpr size_t STAGE_BYTES = B_BYTES + KV_BYTES + 1024;
  static constexpr size_t EPI_OFF = Q_BYTES + (size_t)TS_ * STAGE_BYTES;
  static constexpr size_t EPI_BYTES = (size_t)(4 * R) * 32 * 32 * 2;
  static constexpr size_t BAR_OFF = EPI_OFF + EPI_BYTES;
  static constexpr size_t BYTES = BAR_OFF + 1024;
};

inline bool makeHsrcMap(CUtensorMap& m, const HSrc& s, int B, int H, uint32_t boxN, bool& isHM) {
  if (!s.p || (((uintptr_t)s.p) & 15) != 0 || s.sN < 32 || (s.sN & 7) != 0 || s.sB < 0 || s.sH <= 0 || s.W != 32 || s.N <= 0)
    return false;
  isHM = (s.sH != 32);
  if (!isHM) {
    if ((s.sB & 7) != 0 || s.sN < (long long)H * 32) return false;
    return makeMap3Bf(m, s.p, {(uint64_t)H * 32, (uint64_t)s.N, (uint64_t)B},
                      {(uint64_t)s.sN * 2, (uint64_t)s.sB * 2}, {32u, boxN, 1u}, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  if ((s.sH & 7) != 0 || s.sB != (long long)H * s.sH) return false;
  return makeMap3Bf(m, s.p, {32ull, (uint64_t)s.N, (uint64_t)B * H},
                    {(uint64_t)s.sN * 2, (uint64_t)s.sH * 2}, {32u, boxN, 1u}, CU_TENSOR_MAP_SWIZZLE_64B);
}
}  // namespace tc5

template <int R = 3, int SB = 1, int TS_ = 3>
__global__ void __launch_bounds__(32 * (5 * R + 1), 1)
gridFwdTcTma(Sdpa a,
             const __grid_constant__ CUtensorMap mQ,
             const __grid_constant__ CUtensorMap mK,
             const __grid_constant__ CUtensorMap mV,
             const __grid_constant__ CUtensorMap mB,
             const __grid_constant__ CUtensorMap mKa,
             int flags,
             __nv_bfloat16* __restrict__ o, int ldo, float* __restrict__ lse,
             __nv_bfloat16* __restrict__ gate, int ldg, __nv_bfloat16* __restrict__ og, int ldog, int G) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  using L = tc5::TmaLay<R, TS_>;
  constexpr int D = 32, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = (uint32_t)(SB * R * TK), PCOL = OCOL + (uint32_t)(R * D);
  static_assert(L::KA_BYTES <= 1024 && SB < TS_, "invalid TMA pipeline parameters");
  static_assert(PCOL + 2 * R * 32 <= 512, "TMEM overflow");
  static_assert((2 * TS_ + 4 + 2 * SB * R + 4 * R) * sizeof(uint64_t) <= 1024, "SMEM barrier overflow");

  extern __shared__ __align__(1024) unsigned char tsm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(tsm + L::BAR_OFF);
  uint64_t *kvFree = kvFull + TS_, *qFull = kvFree + TS_, *qFree = qFull + 2,
           *sFull = qFree + 2, *sRead = sFull + SB * R, *pFull = sRead + SB * R, *pFree = pFull + 2 * R;
  __shared__ uint32_t tmBase;

  const int nqt = (a.Q + TQ - 1) / TQ, nrg = (a.B + R - 1) / R, nk = (a.K + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * nrg, items = per * (unsigned)a.H;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;

  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / ((unsigned)G * nqt), within = r0 % ((unsigned)G * nqt);
    const unsigned left = (unsigned)nrg - group * (unsigned)G, gsz = left < (unsigned)G ? left : (unsigned)G;
    rg = (int)(group * (unsigned)G + within % gsz);
    q0 = (int)(within / gsz) * TQ;
  };

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool hasBias = (flags & 1) != 0, biasPerH = (flags & 2) != 0;
  const bool qHM = (flags & 4) != 0, kHM = (flags & 8) != 0, vHM = (flags & 16) != 0;

  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(tc5::sa(&tmBase)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < TS_; ++s) { tc5::barInitN(kvFull + s, 1); tc5::barInitN(kvFree + s, R); }
    for (int i = 0; i < 2; ++i) { tc5::barInitN(qFull + i, 1); tc5::barInitN(qFree + i, R); }
    for (int i = 0; i < SB * R; ++i) { tc5::barInitN(sFull + i, 1); tc5::barInitN(sRead + i, 4); }
    for (int i = 0; i < 2 * R; ++i) { tc5::barInitN(pFull + i, 4); tc5::barInitN(pFree + i, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tc5::fenceBefore();
  __syncthreads();
  tc5::fenceAfter();

  const uint32_t tm = tmBase, base = tc5::sa(tsm);
  const int T = mine * nk;

  if (warp == LW) {
    if (lane == 0) {
      const uint32_t qBytes = (uint32_t)(R * TQ * D * 2);
      const uint32_t stBytes = (uint32_t)((hasBias ? L::B_BYTES : 0) + L::KV_BYTES + L::KA_BYTES);
      int t = 0;
      for (int k = 0; k < mine; ++k) {
        int h, q0, rg; decode(k, h, q0, rg);
        const int kb = k & 1;
        if (k >= 2) tc5::barWaitS(qFree + kb, ((k - 2) >> 1) & 1);
        tc5::barExpect(qFull + kb, qBytes);
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
          const int row = rg * R + rr;
          unsigned char* Qt = tsm + (size_t)(kb * R + rr) * TQ * D * 2;
          tc5::tma3(Qt, &mQ, qHM ? 0 : h * D, q0, qHM ? row * a.H + h : row, qFull + kb);
        }
        for (int j = 0; j < nk; ++j, ++t) {
          const int s = t % TS_, k0 = j * TK;
          if (t >= TS_) tc5::barWaitS(kvFree + s, ((t - TS_) / TS_) & 1);
          unsigned char* st = tsm + L::Q_BYTES + (size_t)s * L::STAGE_BYTES;
          tc5::barExpect(kvFull + s, stBytes);
          if (hasBias) tc5::tma3(st, &mB, k0, q0, biasPerH ? h : 0, kvFull + s);
#pragma unroll
          for (int rr = 0; rr < R; ++rr) {
            const int row = rg * R + rr;
            unsigned char* Kt = st + L::B_BYTES + (size_t)rr * 2 * TK * D * 2;
            unsigned char* Vt = Kt + TK * D * 2;
            tc5::tma3(Kt, &mK, kHM ? 0 : h * D, k0, kHM ? row * a.H + h : row, kvFull + s);
            tc5::tma3(Vt, &mV, vHM ? 0 : h * D, k0, vHM ? row * a.H + h : row, kvFull + s);
          }
          tc5::tma2(st + L::B_BYTES + L::KV_BYTES, &mKa, k0, rg * R, kvFull + s);
        }
      }
    }
  } else if (warp >= MW) {
    if (lane == 0) {
      const int rr = warp - MW;
      constexpr uint32_t ID1 = tc5::idesc(TQ, TK, false), ID2 = tc5::idesc(TQ, D, true);
      int ts = 0, ks = 0, js = 0, ss = 0;
      auto issueS = [&]() {
        const int sb = ts % SB, is = sb * R + rr;
        tc5::barWaitS(kvFull + ss, (ts / TS_) & 1);
        if (js == 0) tc5::barWaitS(qFull + (ks & 1), (ks >> 1) & 1);
        if (ts >= SB) tc5::barWaitS(sRead + is, ((ts - SB) / SB) & 1);
        tc5::fenceAfter();
        const uint32_t qAddr = base + (uint32_t)((ks & 1) * R + rr) * TQ * D * 2;
        const uint32_t kAddr = base + (uint32_t)(L::Q_BYTES + ss * L::STAGE_BYTES + L::B_BYTES + rr * 2 * TK * D * 2);
        const uint64_t dQ = tc5::sdesc(qAddr, 16, 512, tc5::SW64), dK = tc5::sdesc(kAddr, 16, 512, tc5::SW64);
#pragma unroll
        for (int c = 0; c < 2; ++c)
          tc5::mma(tm + is * TK, dQ + (c * 32 >> 4), dK + (c * 32 >> 4), ID1, c > 0);
        tc5::commit(sFull + is);
        if (js == nk - 1) tc5::commit(qFree + (ks & 1));
        ++ts; if (++ss == TS_) ss = 0; if (++js == nk) { js = 0; ++ks; }
      };
      for (int t = 0; t < T && t < SB; ++t) issueS();
      int j = 0, s = 0;
      for (int t = 0; t < T; ++t) {
        if (t + SB < T) issueS();
        const int ip = rr * 2 + (t & 1);
        const uint32_t vAddr = base + (uint32_t)(L::Q_BYTES + s * L::STAGE_BYTES + L::B_BYTES + rr * 2 * TK * D * 2 + TK * D * 2);
        const uint64_t dV = tc5::sdesc(vAddr, 16, 512, tc5::SW64);
        tc5::barWaitS(pFull + ip, (t >> 1) & 1);
        tc5::fenceAfter();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          tc5::mmaTs(tm + OCOL + rr * D, tm + PCOL + ip * 32 + kk * 8, dV + (kk * 1024 >> 4), ID2, j > 0 || kk > 0);
        tc5::commit(pFree + ip);
        tc5::commit(kvFree + s);
        if (++s == TS_) s = 0;
        if (++j == nk) j = 0;
      }
    }
  } else {
    const int rr = warp >> 2, sub = warp & 3, ql = tid & 127;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16, tmO = tm + OCOL + rr * D + lane0;
    const float sl2 = (float)a.scale * LOG2E;
    const float2 sl2v = make_float2(sl2, sl2), l2ev = make_float2(LOG2E, LOG2E);
    const int qsw = ql & 7;
    uint4* epiSm = reinterpret_cast<uint4*>(tsm + L::EPI_OFF + (size_t)warp * 32 * 64);
    const bool vec16 = (ldo % 8 == 0) && (((uintptr_t)o & 15) == 0) &&
                       (!gate || ((ldg % 8 == 0) && (ldog % 8 == 0) && (((uintptr_t)gate & 15) == 0) && (((uintptr_t)og & 15) == 0)));
    auto gatePair = [](uint32_t gw, uint32_t ow, uint32_t& sg, uint32_t& ogw) {
      const float s0 = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-__uint_as_float(gw << 16))))),
                  s1 = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-__uint_as_float(gw & 0xffff0000u)))));
      sg = bf2(s0, s1);
      ogw = bf2(__uint_as_float(ow << 16) * s0, __uint_as_float(ow & 0xffff0000u) * s1);
    };

    for (int k = 0; k < mine; ++k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = rg * R + rr;
      // Keep the FP32 log-sum for backward separate from the rounded PV mass.
      float mx = -INFINITY, sum = 0.f, sumPV = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, s = t % TS_, is = (t % SB) * R + rr, ip = rr * 2 + (t & 1);
        tc5::barWaitS(sFull + is, (t / SB) & 1);
        tc5::barWaitS(kvFull + s, (t / TS_) & 1);
        tc5::fenceAfter();

        uint32_t xr[TK];
        tc5::ld32nw(tm + is * TK + lane0, xr);
        tc5::ld32nw(tm + is * TK + lane0 + 32, xr + 32);
        tc5::ldWait();
        tc5::fenceBefore();
        __syncwarp();
        if (lane == 0) tc5::barArrive(sRead + is);

        const unsigned char* st = tsm + L::Q_BYTES + (size_t)s * L::STAGE_BYTES;
        const uint16_t* Brow = reinterpret_cast<const uint16_t*>(st) + ql * TK;
        const float* ka = reinterpret_cast<const float*>(st + L::B_BYTES + L::KV_BYTES) + rr * TK;

        float x[TK], m8[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const uint4 bw = hasBias ? *reinterpret_cast<const uint4*>(Brow + ((c ^ qsw) << 3)) : make_uint4(0, 0, 0, 0);
          float mv = -INFINITY;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint32_t w = (&bw.x)[p];
            const int u = c * 8 + p * 2;
            const float2 ka2v = *reinterpret_cast<const float2*>(ka + u);
            const float2 s2 = make_float2(__uint_as_float(xr[u]), __uint_as_float(xr[u + 1]));
            const float2 addv = hasBias ? tc5::fma2(make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)), l2ev, ka2v) : ka2v;
            const float2 res = tc5::fma2(s2, sl2v, addv);
            x[u] = res.x; x[u + 1] = res.y;
            mv = fmaxf(mv, fmaxf(res.x, res.y));
          }
          m8[c] = mv;
        }
        const float rmax = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])),
                                 fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        float alpha = 1.f;
        if (rmax > mx) {
          const float nmx = rmax + LAZY;
          alpha = mx == -INFINITY ? 1.f : ex2(mx - nmx);
          mx = nmx;
        }
        const float nm = mx == -INFINITY ? 0.f : mx;
        const float2 negNm = make_float2(-nm, -nm);
        float2 raw0 = make_float2(0.f, 0.f), raw1 = make_float2(0.f, 0.f);
        uint32_t pw[32];
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const float2 d = tc5::add2(make_float2(x[2 * c], x[2 * c + 1]), negNm);
          const float e0 = ex2(d.x), e1 = ex2(d.y);
          if (c & 1) raw1 = tc5::add2(raw1, make_float2(e0, e1));
          else       raw0 = tc5::add2(raw0, make_float2(e0, e1));
          pw[c] = bf2(e0, e1);
        }
        const float2 raw = tc5::add2(raw0, raw1);
        sum = fmaf(sum, alpha, raw.x + raw.y);
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          tc5::barWaitS(pFree + rr * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1);
          tc5::fenceAfter();
          uint32_t ov[32];
          tc5::ld32nw(tmO, ov);
          tc5::ldWait();
          const float2 av = make_float2(alpha, alpha);
#pragma unroll
          for (int u = 0; u < 32; u += 2) {
            const float2 r2 = tc5::mul2(make_float2(__uint_as_float(ov[u]), __uint_as_float(ov[u + 1])), av);
            ov[u] = __float_as_uint(r2.x); ov[u + 1] = __float_as_uint(r2.y);
          }
          tc5::st32nw(tmO, ov);
          tc5::stWait();
        }
        if (t >= 2) { tc5::barWaitS(pFree + ip, ((t - 2) >> 1) & 1); tc5::fenceAfter(); }
        tc5::st32nw(tm + PCOL + ip * 32 + lane0, pw);
        tc5::stWait();
        tc5::fenceBefore();
        __syncwarp();
        if (lane == 0) tc5::barArrive(pFull + ip);

#if LF_GRAD_TC5_PVSUM
        constexpr int stripes = LF_GRAD_TC5_PVSUM;
        static_assert(stripes == 1 || stripes == 2 || stripes == 4,
                      "LF_GRAD_TC5_PVSUM must be 0, 1, 2 or 4");
        float2 mass[stripes] = {};
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const float2 v = make_float2(__uint_as_float(pw[c] << 16),
                                       __uint_as_float(pw[c] & 0xffff0000u));
          const int k = c & (stripes - 1);
          mass[k] = tc5::add2(mass[k], v);
        }
        if constexpr (stripes == 4) {
          mass[0] = tc5::add2(mass[0], mass[2]);
          mass[1] = tc5::add2(mass[1], mass[3]);
        }
        if constexpr (stripes > 1) mass[0] = tc5::add2(mass[0], mass[1]);
        sumPV = fmaf(sumPV, alpha, mass[0].x + mass[0].y);
#else
        float rs0 = 0.f, rs1 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          rs0 += __uint_as_float(pw[c] << 16);
          rs1 += __uint_as_float(pw[c] & 0xffff0000u);
        }
        sumPV = fmaf(sumPV, alpha, rs0 + rs1);
#endif
      }

      const int tl = k * nk + nk - 1;
      tc5::barWaitS(pFree + rr * 2 + (tl & 1), (tl >> 1) & 1);
      tc5::fenceAfter();
      uint32_t ov[32];
      tc5::ld32nw(tmO, ov);
      tc5::ldWait();
      tc5::fenceBefore();

      if (row < a.B) {
        const size_t bh = (size_t)row * a.H + h, N = (size_t)a.B * a.H * a.Q;
        const float inv = sumPV > 0.f ? 1.f / sumPV : 0.f;
        if (q < a.Q) {
          lse[bh * a.Q + q] = sum > 0.f ? mx / LOG2E : -INFINITY;
          lse[N + bh * a.Q + q] = sum > 0.f ? logf(sum) : 0.f;
        }
        if (vec16) {
          const int sw4 = lane & 3;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int u = c * 8;
            epiSm[lane * 4 + (c ^ sw4)] = make_uint4(
                bf2(__uint_as_float(ov[u + 0]) * inv, __uint_as_float(ov[u + 1]) * inv),
                bf2(__uint_as_float(ov[u + 2]) * inv, __uint_as_float(ov[u + 3]) * inv),
                bf2(__uint_as_float(ov[u + 4]) * inv, __uint_as_float(ov[u + 5]) * inv),
                bf2(__uint_as_float(ov[u + 6]) * inv, __uint_as_float(ov[u + 7]) * inv));
          }
          __syncwarp();
          const int r8 = lane >> 2, c4 = lane & 3, col = h * D + c4 * 8;
          if (!gate) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              const int rl = it * 8 + r8, qr = q0 + sub * 32 + rl;
              if (qr < a.Q)
                *reinterpret_cast<uint4*>(o + ((size_t)row * a.Q + qr) * ldo + col) = epiSm[rl * 4 + (c4 ^ (rl & 3))];
            }
          } else {
            uint4 gw[4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              const int rl = it * 8 + r8, qr = q0 + sub * 32 + rl;
              if (qr < a.Q) gw[it] = *reinterpret_cast<const uint4*>(gate + ((size_t)row * a.Q + qr) * ldg + col);
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
              const int rl = it * 8 + r8, qr = q0 + sub * 32 + rl;
              if (qr < a.Q) {
                const size_t ridx = (size_t)row * a.Q + qr;
                const uint4 ow = epiSm[rl * 4 + (c4 ^ (rl & 3))];
                *reinterpret_cast<uint4*>(o + ridx * ldo + col) = ow;
                uint32_t sg[4], ogw[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) gatePair((&gw[it].x)[p], (&ow.x)[p], sg[p], ogw[p]);
                *reinterpret_cast<uint4*>(gate + ridx * ldg + col) = make_uint4(sg[0], sg[1], sg[2], sg[3]);
                *reinterpret_cast<uint4*>(og + ridx * ldog + col) = make_uint4(ogw[0], ogw[1], ogw[2], ogw[3]);
              }
            }
          }
          __syncwarp();
        } else if (q < a.Q) {
          const size_t ridx = (size_t)row * a.Q + q;
#pragma unroll
          for (int n = 0; n < D; n += 2) {
            const int c = h * D + n;
            const uint32_t w = bf2(__uint_as_float(ov[n]) * inv, __uint_as_float(ov[n + 1]) * inv);
            *reinterpret_cast<uint32_t*>(o + ridx * ldo + c) = w;
            if (gate) {
              uint32_t* gp = reinterpret_cast<uint32_t*>(gate + ridx * ldg + c);
              uint32_t sg, ogw;
              gatePair(*gp, w, sg, ogw);
              *gp = sg;
              *reinterpret_cast<uint32_t*>(og + ridx * ldog + c) = ogw;
            }
          }
        }
      }
    }
  }
  tc5::fenceBefore();
  __syncthreads();
  if (warp == MW) {
    tc5::fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  }
#endif
}

inline bool launchGridFwdTcTma(const Sdpa& a, const BiasTile& bt, const HSrc& qs_, const HSrc& ks_, const HSrc& vs_,
                               __nv_bfloat16* o, int ldo, float* lse, __nv_bfloat16* gate, int ldg,
                               __nv_bfloat16* og, int ldog, const float* ka2, int Npq, int Npk) {
  constexpr int R = 3, SB = 1, TS_ = 3;
  constexpr size_t smem = tc5::TmaLay<R, TS_>::BYTES;
  if (a.B <= 0 || a.H <= 0 || a.Q <= 0 || a.K <= 0 || a.D != 32 || Npq < a.Q || Npk < a.K) return false;
  if (bt.p && (bt.sb != 0 || (((uintptr_t)bt.p) & 15) != 0 || bt.ld < Npk || (bt.ld & 7) != 0 ||
               (bt.sh != 0 && bt.sh != (long long)Npq * bt.ld))) return false;
  if (!ka2 || (((uintptr_t)ka2) & 15) != 0 || (Npk & 3) != 0) return false;
  if (!tc5::ready()) return false;

  struct DevCache { int8_t state = 0; int sms = 0; };   // 0: uninit, 1: ok, -1: unavailable
  static std::mutex mu;
  static std::array<DevCache, 64> cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { cudaGetLastError(); return false; }
  int sms = 0;
  {
    std::lock_guard<std::mutex> hold(mu);
    DevCache cur = dev < (int)cache.size() ? cache[dev] : DevCache{};
    if (cur.state == 0) {
      int optin = 0;
      const bool ok = cudaDeviceGetAttribute(&cur.sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                      cur.sms > 0 &&
                      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                      (size_t)optin >= smem && tc5::tmaEncoder() != nullptr &&
                      cudaFuncSetAttribute(gridFwdTcTma<R, SB, TS_>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) == cudaSuccess;
      if (!ok) cudaGetLastError();
      cur.state = ok ? 1 : -1;
      if (dev < (int)cache.size()) cache[dev] = cur;
    }
    if (cur.state < 0) return false;
    sms = cur.sms;
  }

  bool qHM = false, kHM = false, vHM = false;
  CUtensorMap mq{}, mk{}, mv{}, mb{}, mka{};
  if (!tc5::makeHsrcMap(mq, qs_, a.B, a.H, TQ, qHM)) return false;
  if (!tc5::makeHsrcMap(mk, ks_, a.B, a.H, TK, kHM)) return false;
  if (!tc5::makeHsrcMap(mv, vs_, a.B, a.H, TK, vHM)) return false;
  if (bt.p) {
    const uint64_t Hh = bt.sh ? (uint64_t)a.H : 1ull;
    if (!tc5::makeMap3Bf(mb, bt.p, {(uint64_t)Npk, (uint64_t)Npq, Hh},
                         {(uint64_t)bt.ld * 2, (uint64_t)Npq * bt.ld * 2},
                         {(uint32_t)TK, (uint32_t)TQ, 1u}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  }
  if (!tc5::makeMap2F32(mka, ka2, (uint64_t)Npk, (uint64_t)a.B, TK, R)) return false;

  const int flags = (bt.p ? 1 : 0) | ((bt.p && bt.sh) ? 2 : 0) | (qHM ? 4 : 0) | (kHM ? 8 : 0) | (vHM ? 16 : 0);
  const int nqt = (a.Q + TQ - 1) / TQ, nrg = (a.B + R - 1) / R;
  const uint64_t items64 = (uint64_t)nqt * (uint64_t)nrg * (uint64_t)a.H;
  if (items64 == 0 || items64 > (uint64_t)INT_MAX) return false;
  const unsigned grid = items64 < (uint64_t)sms ? (unsigned)items64 : (unsigned)sms;
  gridFwdTcTma<R, SB, TS_><<<grid, 32 * (5 * R + 1), smem, STREAM>>>(
      a, mq, mk, mv, mb, mka, flags, o, ldo, lse, gate, ldg, og, ldog, 16);
  return true;
}
#endif

// ---- bwdTc: the grid attention's backward on tcgen05 - bwdBf's short form (D 32, no clip, chain ids or fixed point; the
// bias tile shared by the rows, any bias gradient a [h][q][k] one shared by the rows; Q and K multiples of 128). bwdBf was
// L1-bound (76% of its throughput: the ldmatrix operands, dS through shared memory, the atomics) at 46% issue.
// A CTA an SM a (row, head, 128-key block), 64-query tiles. S^T = K Q^T and dP^T = V dO^T into tensor memory (lane a key),
// double-buffered with P^T in its 512 columns, so tile i + 1's S and dP are issued before tile i's softmax ends and tile
// i's dV, dK, dQ run under tile i + 1's. The softmax a thread a key in two groups (a tile's queries 0-31, 32-63): p =
// 2^(s scale log2e + bias log2e + key term - c_q) and ds = p (dp - D_q), as bwdBf's - the general form only in a tile
// with a fully masked query (the producer's vote; both forms an element, or a branch an element, broke the overlap of
// the elements) - P^T in bf16 back into tensor memory (dV's A operand), dS^T into shared memory 128B-swizzled, the bias
// gradients by red.f32 from the float ds (a warp's 32 keys one line). dV += P^T dO and dK += dS^T Q (dO, Q the MN-major B
// operands - the same 64B-swizzled tiles S and dP read K-major), and every two tiles dQ = dS K (dS^T read MN-major: M the
// two tiles' 128 queries, K the keys). The loads all asynchronous, four stages (TMA; the raw lse, log-sum, D_i by bulk
// copies - blocking loads of them had starved the products). Self-contained on grad::flash::tc5 (no af3/ header required).
// Warps: 0 the loads, 1 the products, 4-11 the softmax, 12-15 dQ's adds. (Measured: each MMA ~108 cycles here against ~45
// alone - interference from the softmax's traffic on the SM. A two-CTAs-an-SM, single-buffered form with blocking per-query
// loads ran 3.60 ms at 768 in isolation against this one's 3.78-3.84; it was not kept or timed in a training step.)
namespace tcb {
constexpr int QT = 64, KB = 128, D = 32, WARPS = 16;
constexpr int NS = 4;   // (stages of a tile's loads)
struct Lay {   // K, V [128][32] (64B rows); dS^T [2][128][64] (128B rows); a softmax warp's {c_q, D_q, L_q, log2e lg_q} and
               // {c_q, D_q} of its 32 queries; [NS] stages { Q, dO [64][32]; the bias tile [64 q][128 k] as two 64-key boxes
               // (128B rows); the raw lse, log-sum, D_i of the tile's 64 queries }; barriers
  static constexpr uint32_t K = 0, V = 8192, DS = 16384, QW = 49152, QWS = 32 * 16 + 32 * 8, ST = 57344, SQ = 0, SO = 4096,
                            SB = 8192, SR = 24576, STS = 25600, BAR = ST + NS * STS, BYTES = BAR + 256;
};
__host__ __device__ constexpr uint32_t idescBf(int M, int N) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
constexpr uint32_t A_MN = 1u << 15, B_MN = 1u << 16;   // (the instruction descriptor's operand majors: MN-major)
}
__device__ __forceinline__ void bulk(void* dst, const void* src, uint32_t bytes, uint64_t* m) {   // a 1-d bulk copy
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(tc5::sa(dst)), "l"(src), "r"(bytes), "r"(tc5::sa(m)) : "memory");
#endif
}
__device__ __forceinline__ void red1(float* p, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(x) : "memory"); }
__device__ __forceinline__ void st8(uint32_t addr, const uint32_t* r) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]) : "memory");
#endif
}
template <class DKV>
__global__ void __launch_bounds__(32 * tcb::WARPS, 1) bwdTc(const __grid_constant__ CUtensorMap mapQ,
    const __grid_constant__ CUtensorMap mapK, const __grid_constant__ CUtensorMap mapV, const __grid_constant__ CUtensorMap mapO,
    const __grid_constant__ CUtensorMap mapB, Sdpa a, bool perH, const float* __restrict__ lse, const float* __restrict__ Di,
    float* __restrict__ dq, int lddq, DKV* __restrict__ dk, int lddk, DKV* __restrict__ dv, int lddv, bool accK, bool accV,
    uint16_t* __restrict__ dqo, int ldqo, unsigned* __restrict__ cnt) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  using namespace tc5;
  constexpr int QT = tcb::QT, KB = tcb::KB, D = tcb::D; using L = tcb::Lay; using tcb::idescBf;
  // tensor memory: S^T [2], dP^T [2], dV, dK, dQ, P^T [2] (bf16 pairs)
  constexpr uint32_t CS = 0, CP = 128, CV = 256, CK = 288, CQ = 320, CT = 352;
  extern __shared__ __align__(1024) unsigned char smB[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(smB + L::BAR);
  constexpr int NS = tcb::NS;
  uint64_t *kvFull = bar, *tFull = bar + 1, *tFree = tFull + NS, *sFull = tFree + NS, *pFull = sFull + 2, *dsFree = pFull + 1,
           *dqFull = dsFree + 2, *dqFree = dqFull + 1, *done = dqFree + 1;
  __shared__ uint32_t tmBase;
  __shared__ int lastBlk;
  const int nkb = a.K / KB, nq = a.Q / QT;
  const int kb = blockIdx.x % nkb, h = (blockIdx.x / nkb) % a.H, b = blockIdx.x / (nkb * a.H), k0 = kb * KB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = sa(smB);
  const size_t bh = (size_t)b * a.H + h;
  if (warp == 1) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
    barInitN(kvFull, 1);
    for (int s = 0; s < NS; ++s) { barInitN(tFull + s, 1); barInitN(tFree + s, 9); }
    for (int s = 0; s < 2; ++s) { barInitN(sFull + s, 1); barInitN(dsFree + s, 1); }
    barInitN(pFull, 8); barInitN(dqFull, 1); barInitN(dqFree, 4);
    barInitN(done, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fenceBefore();
  __syncthreads();
  fenceAfter();
  const uint32_t tm = tmBase;
  if (warp == 0) {   // the loads, all asynchronous (TMA, and bulk copies of the per-query terms)
    if (lane == 0) {
      const float* lseb = lse + bh * a.Q;
      const float* lgb = lseb + (size_t)a.B * a.H * a.Q;
      const float* Dib = Di + bh * a.Q;
      barExpect(kvFull, 16384);
      tma3(smB + L::K, &mapK, h * D, k0, b, kvFull);
      tma3(smB + L::V, &mapV, h * D, k0, b, kvFull);
      for (int i = 0; i < nq; ++i) {
        const int s = i % NS, q0 = i * QT;
        if (i >= NS) barWaitS(tFree + s, ((i / NS) - 1) & 1);
        unsigned char* st = smB + L::ST + s * L::STS;
        barExpect(tFull + s, 8192 + 16384 + 3 * QT * 4);
        tma3(st + L::SQ, &mapQ, h * D, q0, b, tFull + s);
        tma3(st + L::SO, &mapO, h * D, q0, b, tFull + s);
        tma3(st + L::SB, &mapB, k0, q0, perH ? h : 0, tFull + s);
        tma3(st + L::SB + 8192, &mapB, k0 + 64, q0, perH ? h : 0, tFull + s);
        bulk(st + L::SR, lseb + q0, QT * 4, tFull + s);
        bulk(st + L::SR + QT * 4, lgb + q0, QT * 4, tFull + s);
        bulk(st + L::SR + 2 * QT * 4, Dib + q0, QT * 4, tFull + s);
      }
    }
  } else if (warp == 1) {   // the products
    if (lane == 0) {
      constexpr uint32_t IDS = idescBf(128, QT), IDV = idescBf(128, D) | tcb::B_MN, IDQ = idescBf(128, D) | tcb::A_MN | tcb::B_MN;
      const uint64_t dK = sdesc(base + L::K, 16, 512, SW64), dV = sdesc(base + L::V, 16, 512, SW64);
      const uint64_t dKmn = sdesc(base + L::K, 16, 512, SW64);   // (MN-major, N = d: one 32-wide atom; 8 keys 512 B apart)
      const uint64_t dSmn = sdesc(base + L::DS, 16384, 1024, SW128);   // (MN-major: the two tiles' 64 queries 16 KB apart)
      barWaitS(kvFull, 0);
      fenceAfter();
      auto issueS = [&](int t) {   // S^T and dP^T of tile t into buffer t & 1 (its previous tile's softmax is done)
        const int s = t & 1, ts = t % NS;
        barWaitS(tFull + ts, (t / NS) & 1);
        fenceAfter();
        const uint32_t st = base + L::ST + ts * L::STS;
        const uint64_t dQ = sdesc(st + L::SQ, 16, 512, SW64), dO = sdesc(st + L::SO, 16, 512, SW64);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          mma(tm + CS + s * 64, dK + (c * 32 >> 4), dQ + (c * 32 >> 4), IDS, c > 0);
          mma(tm + CP + s * 64, dV + (c * 32 >> 4), dO + (c * 32 >> 4), IDS, c > 0);
        }
        commit(sFull + s);
      };
      issueS(0);
      for (int i = 0; i < nq; ++i) {
        const int s = i & 1;
        if (i + 1 < nq) issueS(i + 1);
        const uint32_t st = base + L::ST + (i % NS) * L::STS;
        const uint64_t dQ = sdesc(st + L::SQ, 16, 512, SW64), dO = sdesc(st + L::SO, 16, 512, SW64);
        barWaitS(pFull, i & 1);
        fenceAfter();
        const uint64_t dST = sdesc(base + L::DS + s * 16384, 16, 1024, SW128);
#pragma unroll
        for (int kk = 0; kk < QT / 16; ++kk) {
          mmaTs(tm + CV, tm + CT + s * 32 + kk * 8, dO + (kk * 1024 >> 4), IDV, i > 0 || kk > 0);
          mma(tm + CK, dST + (kk * 32 >> 4), dQ + (kk * 1024 >> 4), IDV, i > 0 || kk > 0);
        }
        if (i & 1) {
          if (i >= 3) barWaitS(dqFree, ((i >> 1) - 1) & 1);
          fenceAfter();
#pragma unroll
          for (int kk = 0; kk < KB / 16; ++kk) mma(tm + CQ, dSmn + (kk * 2048 >> 4), dKmn + (kk * 1024 >> 4), IDQ, kk > 0);
          commit(dqFull);
          commit(dsFree);       // (both dS^T regions read: by dK of tiles i - 1, i and by this dQ)
          commit(dsFree + 1);
        }
        commit(tFree + i % NS);
      }
      commit(done);
    }
  } else if (warp >= 4 && warp < 12) {   // the softmax: a thread a key, group g a tile's queries 32 g .. 32 g + 31
    const int g = (warp - 4) >> 2;
    const int kl = (warp & 3) * 32 + lane, kk_ = k0 + kl;
    const uint32_t lt = tm + ((uint32_t)((warp & 3) * 32) << 16);
    const float kaR = keyAdd(a, b, h, kk_), ckL = kaR * LOG2E, sl2 = a.scale * LOG2E, scale = a.scale;
    real* g0 = a.bias[0].grad ? a.bias[0].grad + h * a.bias[0].sh + kk_ : nullptr;
    real* g1 = a.bias[1].grad ? a.bias[1].grad + h * a.bias[1].sh + kk_ : nullptr;
    const long long sq0 = a.bias[0].sq, sq1 = a.bias[1].sq;
    const int kc = (kl & 63) >> 3, ke = kl & 7, sw = kl & 7;
    uint32_t bo[8];   // (the bias tile's swizzled offsets of this key, by query & 7: the reads then take immediates)
#pragma unroll
    for (int r = 0; r < 8; ++r) bo[r] = ((kc ^ r) << 4) + ke * 2;
    for (int i = 0; i < nq; ++i) {
      const int s = i & 1, q0 = i * QT;
      const int ts = i % NS;
      barWaitS(sFull + s, (i >> 1) & 1);
      barWaitS(tFull + ts, (i / NS) & 1);
      if (i >= 2) barWaitS(dsFree + s, ((i >> 1) - 1) & 1);
      fenceAfter();
      const unsigned char* stg = smB + L::ST + ts * L::STS;
      const unsigned char* T = stg + L::SB + (kl >> 6) * 8192;
      // this warp's 32 queries' terms from the raw ones (a query whose every key is out takes +inf: its every p is 0)
      float4* qv = reinterpret_cast<float4*>(smB + L::QW + (warp - 4) * L::QWS) - g * 32;   // (indexed by the tile's query)
      float2* qf = reinterpret_cast<float2*>(qv + g * 32 + 32) - g * 32;
      __syncwarp();   // (the previous tile's reads of them done)
      bool shortForm;
      {
        const int q = g * 32 + lane;
        const float* raw = reinterpret_cast<const float*>(stg + L::SR);
        const float l = raw[q], Lq = l != -INFINITY ? l : INFINITY, Lgq = LOG2E * raw[QT + q], cq = fmaf(Lq, LOG2E, Lgq), Dq = raw[2 * QT + q];
        qv[q] = make_float4(cq, Dq, Lq, Lgq);
        qf[q] = make_float2(cq, Dq);
        shortForm = __all_sync(~0u, Lq > -1e8f);
      }
      __syncwarp();
      unsigned char* DSrow = smB + L::DS + s * 16384 + kl * 128;
      auto tile = [&](auto SF) {
      constexpr bool SHORT = decltype(SF)::value;
#pragma unroll 1
      for (int hh = 0; hh < 2; ++hh) {   // (16 queries at a time; no branch inside: the bias gradients after - a branch an
                                         // element broke the overlap; the general form only in a tile that needs it)
        uint32_t sv[16], dp[16];
        const int qc = g * 32 + hh * 16;   // (the chunk's first query in the tile)
        ld16nw(lt + CS + s * 64 + qc, sv);
        ld16nw(lt + CP + s * 64 + qc, dp);
        ldWait();
        uint32_t pp[8], dd[8];
        float dr[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int q = qc + j;
          const uint16_t bb = *reinterpret_cast<const uint16_t*>(T + q * 128 + bo[q & 7]);
          const float bias = __uint_as_float((uint32_t)bb << 16);
          const float sc = __uint_as_float(sv[j]);
          float p, Dq;
          if constexpr (SHORT) {   // (bwdBf's short form: 2^(s scale log2e + (key term + bias) log2e - c_q))
            const float2 v = qf[q];
            p = ex2(fmaf(sc, sl2, fmaf(bias, LOG2E, ckL - v.x)));
            Dq = v.y;
          } else {   // (a row whose every key is masked, max ~-1e9, takes the general form in natural units)
            const float4 v = qv[q];
            const float xs = fmaf(sc, sl2, fmaf(bias, LOG2E, ckL - v.x)), xg = fmaf(fmaf(sc, scale, kaR + bias) - v.z, LOG2E, -v.w);
            p = ex2(v.z > -1e8f ? xs : xg);
            Dq = v.y;
          }
          dr[j] = p * (__uint_as_float(dp[j]) - Dq);
          sv[j] = __float_as_uint(p);
        }
#pragma unroll
        for (int j = 0; j < 16; j += 2) { pp[j >> 1] = bf2(__uint_as_float(sv[j]), __uint_as_float(sv[j + 1])); dd[j >> 1] = bf2(dr[j], dr[j + 1]); }
        if (g0) {
          real* gp = g0 + (long long)(q0 + qc) * sq0;
#pragma unroll
          for (int j = 0; j < 16; ++j, gp += sq0) red1(gp, dr[j]);
        }
        if (g1) {
          real* gp = g1 + (long long)(q0 + qc) * sq1;
#pragma unroll
          for (int j = 0; j < 16; ++j, gp += sq1) red1(gp, dr[j]);
        }
        st8(lt + CT + s * 32 + (qc >> 1), pp);   // (P^T into tensor memory: dV's A operand)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int ch = (((qc >> 3) + c) ^ sw) << 4;
          *reinterpret_cast<uint4*>(DSrow + ch) = make_uint4(dd[4 * c], dd[4 * c + 1], dd[4 * c + 2], dd[4 * c + 3]);
        }
      }
      };
      if (shortForm) tile(std::true_type{}); else tile(std::false_type{});
      stWait();
      fenceProxy();   // (dS^T, written by the generic proxy, visible to the tensor cores)
      fenceBefore();
      __syncwarp();
      if (lane == 0) { barArrive(pFull); barArrive(tFree + ts); }
    }
    barWaitS(done, 0);
    fenceAfter();
    uint32_t x[32];   // (group 0 writes dK, group 1 dV)
    ld32nw(lt + (g ? CV : CK), x);
    ldWait();
    DKV* pr = g ? dv + ((size_t)b * a.K + kk_) * lddv + h * D : dk + ((size_t)b * a.K + kk_) * lddk + h * D;
    const float m = g ? 1.f : scale;
    const bool acc = g ? accV : accK;
#pragma unroll
    for (int c = 0; c < D; c += 2) {
      float x0 = __uint_as_float(x[c]) * m, x1 = __uint_as_float(x[c + 1]) * m;
      if (acc) { x0 += ldOut(pr + c); x1 += ldOut(pr + c + 1); }
      st2(pr + c, x0, x1);
    }
  } else if (warp >= 12) {   // dQ: a thread a query of the two-tile block, its 32 columns added
    const int r = (warp & 3) * 32 + lane;
    const uint32_t ta = tm + ((uint32_t)((warp & 3) * 32) << 16) + CQ;
    float* dqb = dq + (size_t)b * a.Q * lddq + h * D;
    for (int p = 0; p < nq / 2; ++p) {
      barWaitS(dqFull, p & 1);
      fenceAfter();
      uint32_t x[32];
      ld32nw(ta, x);
      ldWait();
      fenceBefore();
      __syncwarp();
      if (lane == 0) barArrive(dqFree);
      float* row = dqb + (size_t)(p * 128 + r) * lddq;
#pragma unroll
      for (int c = 0; c < D; c += 4)
        redV4(row + c, __uint_as_float(x[c]) * a.scale, __uint_as_float(x[c + 1]) * a.scale, __uint_as_float(x[c + 2]) * a.scale,
              __uint_as_float(x[c + 3]) * a.scale);
    }
  }
  fenceBefore();
  __syncthreads();
  fenceAfter();
  if (warp == 1) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm) : "memory");
  // dqo: the last of a (b, h)'s key blocks narrows its dQ into the bf16 copy (bwdBf's)
  if (dqo) {
    __threadfence();
    __syncthreads();
    if (tid == 0) lastBlk = atomicAdd(cnt + bh, 1u) == (unsigned)(nkb - 1);
    __syncthreads();
    if (lastBlk) {
      __threadfence();
      const float* dqb = dq + (size_t)b * a.Q * lddq + h * D;
      for (int i = tid; i < a.Q * (D / 4); i += blockDim.x) {
        const int qq = i / (D / 4), c = (i % (D / 4)) * 4;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(dqb + (long long)qq * lddq + c));
        *reinterpret_cast<uint2*>(dqo + ((size_t)b * a.Q + qq) * ldqo + h * D + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
      }
    }
  }
#endif
}
// ON by default where it applies (--no-tc-bwd: bwdBf)
inline bool TCB = true;
// backwardBf's short form for bwdTc: D 32, bf16 q, k, v, dO rows (ld a multiple of 8), the bias tile shared by the rows,
// Q and K multiples of 128, every bias gradient a q-dependent one shared by the rows
template <class DKV>
inline bool bwdTcRun(const Sdpa& a, const BiasTile& bt, const __nv_bfloat16* q, int ldq, const __nv_bfloat16* k, int ldk,
                     const __nv_bfloat16* v, int ldv, const __nv_bfloat16* dO, int lddo, const float* lse, const float* Di,
                     float* dq, int lddq, DKV* dk, int lddk, DKV* dv, int lddv, bool accK, bool accV, uint16_t* dqo, int ldqo,
                     unsigned* cnt) {
  using tcb::QT; using tcb::KB;
  if (!TCB || a.B <= 0 || a.H <= 0 || a.Q <= 0 || a.K <= 0 || a.D != 32 || a.Q % 128 || a.K % 128 || !bt.p || bt.sb != 0 ||
      ldq < a.H * 32 || ldk < a.H * 32 || ldv < a.H * 32 || lddo < a.H * 32 ||
      ldq % 8 || ldk % 8 || ldv % 8 || lddo % 8 || (bt.ld & 7) != 0 || bt.ld < a.K ||
      a.clip || a.seqQ || a.seqK || a.deterministic)
    return false;
  for (int j = 0; j < 2; ++j)
    if (a.bias[j].grad && (a.bias[j].sb != 0 || a.bias[j].sq == 0)) return false;
  // The three 1D bulk copies need 16-byte sources. dQ uses red.v4 for every row, even
  // without a narrowed dqo. The ordinary path can handle scalar-aligned views.
  if ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)dO | (uintptr_t)bt.p |
        (uintptr_t)lse | (uintptr_t)Di | (uintptr_t)dq) & 15) || (lddq & 3)) return false;
  if (dqo && (!cnt || ((uintptr_t)dqo & 7) || (ldqo & 3))) return false;
  const uint64_t grid64 = (uint64_t)a.B * (uint64_t)a.H * (uint64_t)(a.K / KB);
  if (grid64 == 0 || grid64 > (uint64_t)INT_MAX) return false;
  if (!tc5::ready()) return false;

  static std::mutex mu;
  static std::array<int8_t, 64> attrCache{};   // 0: uninit, 1: ok, -1: unavailable (per-device for multi-GPU DDP)
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { cudaGetLastError(); return false; }
  {
    std::lock_guard<std::mutex> hold(mu);
    int8_t st = dev < (int)attrCache.size() ? attrCache[dev] : int8_t(0);
    if (st == 0) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      // With --default-stream per-thread, even a zero handle can be capturing.
      // Only a valid active capture can record the fallback. Leave this cache cold.
      GK(cudaStreamIsCapturing(STREAM, &cs));
      if (cs == cudaStreamCaptureStatusActive) return false;
      if (cs == cudaStreamCaptureStatusInvalidated) GK(cudaErrorStreamCaptureInvalidated);
      int optin = 0;
      const bool ok = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                      (uint32_t)optin >= tcb::Lay::BYTES && tc5::tmaEncoder() != nullptr &&
                      cudaFuncSetAttribute(bwdTc<DKV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)tcb::Lay::BYTES) == cudaSuccess;
      if (!ok) cudaGetLastError();
      st = ok ? 1 : -1;
      if (dev < (int)attrCache.size()) attrCache[dev] = st;
    }
    if (st < 0) return false;
  }

  const int Npq = a.Q, Npk = a.K;   // (multiples of 128: biasBf's 64-padded tile is exactly Q x K)
  const uint64_t Hh = bt.sh ? (uint64_t)a.H : 1ull;
  CUtensorMap mq{}, mo{}, mk{}, mv{}, mb{};
  if (!tc5::makeMap3Bf(mq, q, { (uint64_t)ldq, (uint64_t)a.Q, (uint64_t)a.B }, { (uint64_t)ldq * 2, (uint64_t)a.Q * ldq * 2 }, { 32u, (uint32_t)QT, 1u }, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
  if (!tc5::makeMap3Bf(mo, dO, { (uint64_t)lddo, (uint64_t)a.Q, (uint64_t)a.B }, { (uint64_t)lddo * 2, (uint64_t)a.Q * lddo * 2 }, { 32u, (uint32_t)QT, 1u }, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
  if (!tc5::makeMap3Bf(mk, k, { (uint64_t)ldk, (uint64_t)a.K, (uint64_t)a.B }, { (uint64_t)ldk * 2, (uint64_t)a.K * ldk * 2 }, { 32u, (uint32_t)KB, 1u }, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
  if (!tc5::makeMap3Bf(mv, v, { (uint64_t)ldv, (uint64_t)a.K, (uint64_t)a.B }, { (uint64_t)ldv * 2, (uint64_t)a.K * ldv * 2 }, { 32u, (uint32_t)KB, 1u }, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
  if (!tc5::makeMap3Bf(mb, bt.p, { (uint64_t)Npk, (uint64_t)Npq, Hh }, { (uint64_t)bt.ld * 2, (uint64_t)Npq * bt.ld * 2 }, { 64u, (uint32_t)QT, 1u }, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  bwdTc<DKV><<<(unsigned)grid64, 32 * tcb::WARPS, tcb::Lay::BYTES, STREAM>>>(mq, mk, mv, mo, mb, a, bt.sh != 0, lse, Di, dq, lddq, dk, lddk, dv, lddv,
                                                                              accK, accV, dqo, ldqo, cnt);
  // Once submitted this kernel may already be adding into dq and the bias gradients.
  // A pending CUDA error cannot tell us it is safe to run the fallback on the same buffers.
  GK(cudaGetLastError());
  return true;
}
}  // namespace flash
}  // namespace grad
