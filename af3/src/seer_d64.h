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
