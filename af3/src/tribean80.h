// tribean80.h - CuBeans-evolved 3D Block-Sparse-K INT8 Triangle Multiplication (sm_80..89).
//
// Off by default (LF_TRI_BEAN80=0); build with --define=LF_TRI_BEAN80=1 to enable opt-in under --approx
// (lfmath::allowApprox()). Default --approx=0 and --f32 are completely untouched.
// Separate translation unit (tribean80_tu.cu) with zero runtime env vars, zero dlopen, and zero global pointer maps.
// Temporary storage uses cf-af3's scratch arena and the as-yet unwritten output.
//
// Algorithm (100% single-step, every block computed afresh, coordinate-free, multi-chain safe, 0 B spills):
//   Discovered by open-ended CuBeans evolution (CuBeans/pfkernels/cbean_tri_sparse_evo.py, 306 evals, Pareto #16):
//   1. Vectorized fused per-(channel, row) INT8 quantization + 64x64 tile L2 norm (zero atomics, bit-exact).
//      (For outgoing=false, transposes b and a via a 32x32 SMEM tile so both directions share the NT Tensor Core kernel.)
//   2. LayerNorm-aware per-(ib, jb) 14-step binary-search Cauchy-Schwarz score mask across all (C, KB) blocks
//      targeting LF_TRI_BEAN80_ETHR (default 0.98) score coverage of the sum of input Frobenius norm products
//      ||A[c,ib,kb]||_2 * ||B[c,jb,kb]||_2 per output tile (zero sorting, zero atomics, bit-exact).
//   3. Verbatim bean-lang 0.5.3 emitted 3D Block-Sparse-K INT8 Tensor Core contraction `tri_p0_i8_64_kernel`
//      (tile=64x64x64, warps=2, pipe_stages=1, swz_B=4, unroll=2, 124 regs, 0 B spills, 8 KB SMEM; spec in tribean80.bean).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_TRI_BEAN80
#define LF_TRI_BEAN80 0
#endif

#ifndef LF_TRI_BEAN80_MIN_NP
#define LF_TRI_BEAN80_MIN_NP 640
#endif

#ifndef LF_TRI_BEAN80_ETHR
#define LF_TRI_BEAN80_ETHR 0.98f
#endif

#if LF_TRI_BEAN80
namespace tribean80 {

static constexpr int TILE_MN = 64;
static constexpr int TILE_K  = 64;
static constexpr int MAX_NB  = 64;       // supports np up to 4096
static constexpr int MAX_CNB = 6144;     // C * NB <= 6144 (e.g. C=128 up to np=3072, C=256 up to np=1536)

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

inline bool eligible(int cc, int np, size_t cs, int C,
                     const void* a, const void* b, const void* p) {
  if (cc < 80 || cc >= 90) return false;
  if (np < LF_TRI_BEAN80_MIN_NP || np > MAX_NB * TILE_K) return false;
  if ((np & 15) != 0) return false;
  if (cs != (size_t)np * (size_t)np) return false;
  if (C < 32 || C > 256) return false;
  if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(p)) & 15u) != 0u)
    return false;
  const int nb = (np + TILE_K - 1) / TILE_K;
  if (C * nb > MAX_CNB) return false;
  // Incoming transposes each input through p before the final product overwrites it.
  if (!a || !b || !p) return false;
  const size_t bytes = (size_t)C * cs * sizeof(__nv_bfloat16);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(p);
  const void* inputs[] = {a, b};
  for (const void* src : inputs) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if ((dst < addr ? addr - dst : dst - addr) < bytes) return false;
  }
  return true;
}

struct ScratchLayout {
  size_t offAq, offBq, offSA, offSB, offAn, offBn, offBlkIdx, offNb1Buf;
  size_t totalBytes;
};

inline ScratchLayout scratchLayout(int np, int C) {
  const size_t plane = (size_t)np * (size_t)np;
  const int ntm = (np + TILE_MN - 1) / TILE_MN;
  const int nb  = (np + TILE_K  - 1) / TILE_K;
  ScratchLayout l{};
  size_t cur = 0;
  l.offAq     = cur; cur = align16(cur + (size_t)C * plane * sizeof(int8_t));
  l.offBq     = cur; cur = align16(cur + (size_t)C * plane * sizeof(int8_t));
  l.offSA     = cur; cur = align16(cur + (size_t)C * (size_t)np * sizeof(float));
  l.offSB     = cur; cur = align16(cur + (size_t)C * (size_t)np * sizeof(float));
  l.offAn     = cur; cur = align16(cur + (size_t)C * (size_t)ntm * (size_t)nb * sizeof(float));
  l.offBn     = cur; cur = align16(cur + (size_t)C * (size_t)ntm * (size_t)nb * sizeof(float));
  l.offBlkIdx = cur; cur = align16(cur + (size_t)C * (size_t)ntm * (size_t)ntm * (size_t)nb * sizeof(int32_t));
  l.offNb1Buf = cur; cur = align16(cur + (size_t)(nb + 1) * sizeof(int32_t));
  l.totalBytes = cur;
  return l;
}

inline size_t scratchBytes(int np, int C) { return scratchLayout(np, C).totalBytes; }

// True iff compiled binary has sm_80+ code and dynamic SMEM attributes succeed. Call outside capture.
bool ready();

// Full single-step triangle contraction (outgoing: alpha * A @ B^T; incoming: alpha * B^T @ A).
// As checked by eligible(), out must be disjoint from both inputs.
void run(bool outgoing, int np, int C, float alpha,
         const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
         void* scratchBuf, cudaStream_t stream);

}  // namespace tribean80
#endif
