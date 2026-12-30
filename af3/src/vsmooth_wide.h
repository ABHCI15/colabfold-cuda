#pragma once
// Shared by the wide producer, its flash attention reader and host dispatch.
#ifndef LF_VSMOOTH_WIDE
#define LF_VSMOOTH_WIDE 3     // 1: with --fp8 --approx; 2: with --fp8 alone as well; 3: with --fp8 alone, for the models that passed their score (Mol-1)
#endif
#ifndef LF_VSMOOTH_WIDE_PLUS
#define LF_VSMOOTH_WIDE_PLUS 0      // OpenDDE --fp8 (8a0): headroom-constrained affine V-Smooth+ (Lam_V+mu_V) + K-Smooth (Lam_QK*R_32)
#endif
