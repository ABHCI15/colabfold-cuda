// Single-source compile-time switches for Chai-1 high-noise 8-bit denoiser with Sylvester Bent D_256 RHT.
#pragma once
#ifndef LF_CHAI_HN8_RHT
#define LF_CHAI_HN8_RHT 1        // (R18, 150 targets, six seeds; 0: 16 bits at every noise level) sampleChai: 8-bit denoiser at noise >= LF_CHAI_HN8_RHT_LEVEL with Sylvester Bent D_256 RHT (QKV + nr8) + 2nd-order support
#endif
#ifndef LF_CHAI_HN8_RHT_LEVEL
#define LF_CHAI_HN8_RHT_LEVEL 4.0 // (A; ZUGO C-N bond cutoff: 141/199 tHat & 135/199 level calls in 8-bit)
#endif
