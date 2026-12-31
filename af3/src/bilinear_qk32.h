#pragma once

// Bilinear rank-32 Q/K factorization + H32 fast D_qk=32, D_v=64 kernels for Chai-1 (--approx=2).
// Included by both host (af3.cu/liveunits.cuh/gin256.cuh/seer_meta.cuh) and device TUs
// (flash90_kern.cuh -> flash90_d64_2x2_tu.cu, flash90_d64v8_tu.cu, flash90_4x4_8_tu.cu).
#ifndef LF_BILINEAR_QK_D32
#define LF_BILINEAR_QK_D32 0
#endif
#ifndef LF_BILINEAR_QK_D32_8
#define LF_BILINEAR_QK_D32_8 1      // (8 bits: FoldBench, 88 interface targets, six seeds: mean DockQ -0.0017 [-0.0083, +0.0048])
#endif
#ifndef LF_BILINEAR_QK_D32_MIN_E
#define LF_BILINEAR_QK_D32_MIN_E 0.95
#endif
#define LF_BILINEAR_QK_D32_ANY (LF_BILINEAR_QK_D32 != 0 || LF_BILINEAR_QK_D32_8 != 0)
