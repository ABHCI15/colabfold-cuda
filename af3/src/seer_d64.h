#pragma once

// One policy for the D=64 consumer, selector and AF3 dispatch, regardless of
// which header a translation unit includes first. R2 scored 16-bit Chai-1 only.
// Explicit =1 keeps the original experiment, including its 8-bit fallback.
#ifndef LF_FL64_SEER
#define LF_FL64_SEER (LF_FL_SP_SEER != 0)
#define LF_FL64_SEER_AUTO 1
#else
#define LF_FL64_SEER_AUTO 0
#endif
// Hopper sm_90a D=64 H=8 (IntelliFold-2, 8-bit & 16-bit) block-sparse TriAttn +
// bit-exact D=64 dynamic atomic-ticket work-stealing (Chai-1 & IntelliFold-2).
#ifndef LF_FL64_SEER_H8
#define LF_FL64_SEER_H8 0
#endif
#if LF_FL64_SEER_H8 < 0 || LF_FL64_SEER_H8 > 1
#error "LF_FL64_SEER_H8 must be 0 or 1"
#endif
#if LF_FL64_SEER_H8 && (!LF_FL64_SEER || !LF_FL_SP_SEER)
#error "LF_FL64_SEER_H8 requires LF_FL_SP_SEER=1 and LF_FL64_SEER=1"
#endif
