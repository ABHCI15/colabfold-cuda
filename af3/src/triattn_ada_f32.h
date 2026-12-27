// triattn_ada_f32.h - Ada Lovelace (sm_89, CUDA 12.8+) exact-FP32-PV E4M3 D=32 grid attention (--approx).
// Dedicated translation unit (triattn_ada_f32_tu.cu) leaving af3.cu and triattn_ada_tu.cu untouched.
// Pairs with existing ada::gridInWide16AdaK<256, QKV_F32=true> (exact FP32-accum QKV + exact FP32 Bias +
// FP16 Gate + inline E4M3 K8/Vt8) to bring wide-pair E4M3 attention to Protenix-2 (C=256, H=8) with
// exact FP32-accum mma8f PV + exact SFU ex2 (matching wideE8Attn's FoldBench-passed +1.4 pt numerics;
// flash.cuh:3774, whereas FP16-accum #648 flash8hAdaV2 lost -0.0107 DockQ on Protenix-2).
// OpenDDE (C=384) stays untouched on #648; Mol-1 stays untouched on 16-bit fg2rl2.
//
// Opt-in: --define=LF_TRIATTN_ADA_F32=1 (default 0 pending FoldBench scoring; default 0 leaves origin/faster 100% bit-exact).
#pragma once
#ifndef LF_TRIATTN_ADA_F32
#define LF_TRIATTN_ADA_F32 0
#endif
#if LF_TRIATTN_ADA_F32
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace ada_f32 {
constexpr int BQ_LONG_MIN_N = 768;   // n >= 768: W4M2R4 (BQ=128, RR=4, 64 KB SMEM, 16w/SM, 0 spills)
constexpr size_t SMEM_SHORT = 49152; // 48 KB (W2M2R4 BQ=64, RR=4, 2b/SM = 16w/SM, 0 spills, n < 768)
constexpr size_t SMEM_LONG  = 65536; // 64 KB (W4M2R4 BQ=128, RR=4, 1b/SM = 16w/SM, 0 spills, n >= 768)

bool ready();

void launchFlash8AdaF32(bool trOut,
                        const half* qg, const uint8_t* K8, const uint8_t* Vt8,
                        const half* bias, int biasStride, __nv_bfloat16* out,
                        int n, int NK, int heads, size_t rows, float scale,
                        int sw, unsigned* pvOvf, cudaStream_t stream);
}  // namespace ada_f32
#endif
