// triattn128_sm12.h - Blackwell (sm_120a / sm_121a) C=128 Pair Attention (H=4, D=32):
//   1. Fused 2-kernel TMA + MXFP8 TriAttn (kvBias128Mx8K + fusedTriAttn128TmaK / fusedTriAttn128Tma128K):
//      - Pass 1 (kvBias128Mx8K): row-aligned 16-key warp tiles, coalesced uint4 K8 and inline-transposed
//        permuted uint4 V8 ([n][H][32][n_pad]) + f16 bias (17 KB SMEM, 2 blk/SM, STACK=0).
//      - Pass 2 (fusedTriAttn128TmaK BQ=64/RR=3 416t, fusedTriAttn128Tma128K BQ=128/RR=2 512t):
//        fused LN -> MXFP8 Q & uint8 sigmoid Gate -> 2-stage TMA attention (SWIZZLE_32B K, SWIZZLE_64B
//        transposed V with zero PRMTs, SWIZZLE_128B bias; standard FP32-PV mma.sync) -> MXFP8 Wo ->
//        exact FP32 residual add into pair_out (STACK=0, LOCAL=0).
//   2. 0-ULP bit-exact Blocked-Floyd-Warshall FP16-PV FP8 pair attention (flash8hBfwSm12K BQ=128/RR=8)
//      for non-fused --approx flash8 calls on sm_120/sm_121 (STACK=0, LOCAL=0).
//
// Attribution (Beer-Ware Rev. 42):
// - colabfold-cuda (Sergey Ovchinnikov, Milot Mirdita, Martin Steinegger et al.)
// - triattn256_tma.cuh warp-specialized TMA architecture (Milot Mirdita)
// - mx8trans12_tu.cu / mx8grid12_tu.cu Blackwell MXFP8 & KITE/CZ safety conventions (Ramith Hettiarachchi)
// - flash8_ada_tu.cu Blocked-Floyd-Warshall FP8 pair attention (Arthur Zalevsky)
//
// Scope control:
//   --define=LF_TRIATTN128_SM12=0             : compiled out (empty TU; 100% stock SASS untouched)
//   --define=LF_TRIATTN128_SM12=1             : active on sm_120a / sm_121a under --fp8 --approx (default)
//   --define=LF_TRIATTN128_SM12_APPROX_ONLY=1 : default; fused path only under --approx (plain --fp8 0-ULP bit-exact)
//   --define=LF_TRIATTN128_SM12_APPROX_ONLY=0 : opt-in fused path also for MXFP8_MODEL in plain --fp8
#pragma once
#ifndef LF_TRIATTN128_SM12
#define LF_TRIATTN128_SM12 1
#endif
// Independent controls for the projected attention path and the wider flash fallback.
#ifndef LF_TA128_FUSED
#define LF_TA128_FUSED 1
#endif
#ifndef LF_TA128_BFW
#define LF_TA128_BFW 1
#endif
#if LF_TRIATTN128_SM12
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace triattn128sm12 {

constexpr int C = 128;
constexpr int H = 4;
constexpr int D = 32;
constexpr int SMEM_ATTN = 90240;     // BQ=64,  RR=3, 416t (12 compute + 1 TMA warp), 2-stage TMA
constexpr int SMEM_ATTN128 = 84096;  // BQ=128, RR=2, 512t (16 warps, warp 0 issues TMA + compute), 2-stage TMA

constexpr int BFW_BQ = 128;
constexpr int BFW_BK = 64;
constexpr int BFW_RR_H16  = 8;
constexpr size_t BFW_SMEM_H16  = 2u * (BFW_RR_H16  * (BFW_BK * 32 + 32 * BFW_BK) + BFW_BQ * BFW_BK * 2); // 98,304 B

inline constexpr size_t woPackedBytes()  { return (size_t)4 * (32 * 128 + 128); }
inline constexpr size_t qgPackedBytes()  { return (size_t)8 * (32 * 128 + 128); }
inline constexpr size_t kvbPackedBytes() { return (size_t)9 * (32 * 128 + 128); }

// Mode policy compiled inside triattn128_sm12_tu.cu so tuning switches never recompile af3.cu.
bool fusedAllowed(bool isApprox, bool isMxfp8Model);
bool bfwAllowedH16(int n, int sms);

bool readyFused();
void packWoMx8(const half* wo, uint8_t* img, unsigned* ovf, cudaStream_t stream);
void packQgMx8(const half* wq, const half* wg, uint8_t* img, unsigned* ovf, cudaStream_t stream);
void packKvBiasMx8(const half* wk, const half* wv, const half* wb, uint8_t* img, unsigned* ovf, cudaStream_t stream);

bool launchKvBiasMx8(
    const void* pair, const float* ln_s, const float* ln_o,
    const uint8_t* kvbImg, uint8_t* K_out, uint8_t* V_out, half* bias_out,
    int n, int n_pad, int stride, bool tr, bool swapBias, unsigned* ovf, cudaStream_t stream);

bool launchFusedAttn(
    const void* pair_in, void* pair_out,
    const float* ln_s, const float* ln_o,
    const uint8_t* qgImg, const float* gb,
    const uint8_t* woImg, const float* ob,
    const uint8_t* K_buf, const uint8_t* V_buf, const half* B_buf,
    int n, int n_pad, int stride, bool tr, bool outTr, unsigned* ovf, cudaStream_t stream);

// 0-ULP bit-exact Blocked-Floyd-Warshall FP16-PV FP8 pair attention (sm_120 / sm_121, --approx fallback)
bool readyBfwH16();

void launchBfwH16(
    bool nogate, bool q8,
    const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
    half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
    int sw, unsigned* pvOvf, cudaStream_t stream);

}  // namespace triattn128sm12
#endif
