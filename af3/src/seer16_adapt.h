#pragma once
// Block-adaptive & Reverse-2D (b,r) dynamic TriAttn sparsity for 16-bit SeerAttention (compile-time default OFF).
// Single source of truth visible to BOTH host TUs (af3.cu / flash90.cuh / pairtrack.cuh) and device TUs (flash90_kern.cuh / seer_meta.cuh).
// Fresh sparse mask every block & recycle; strictly K>=3; exact non-negative integer interpolation; optional terminal-block valley protection.
//   LF_FL16_SEER_ADAPT=0 : off (100% compiled out, 0-diff SASS vs stock)
//   LF_FL16_SEER_ADAPT=1 : 1D block-adaptive schedule over Pairformer valley [S0, nBlks - TAIL) (0 extra graph captures)
//   LF_FL16_SEER_ADAPT=2 : Reverse-2D (b,r): pass < R_LATE protects docking; pass >= R_LATE ramps valley [S0, nBlks - TAIL)
#ifndef LF_FL16_SEER_ADAPT
#define LF_FL16_SEER_ADAPT 0
#endif
#ifndef LF_FL16_SEER_ADAPT_S0
#define LF_FL16_SEER_ADAPT_S0 12
#endif
#ifndef LF_FL16_SEER_ADAPT_TAIL
#define LF_FL16_SEER_ADAPT_TAIL 6
#endif
#ifndef LF_FL16_SEER_ADAPT_R_LATE
#define LF_FL16_SEER_ADAPT_R_LATE 2
#endif
#ifndef LF_FL16_SEER_ADAPT_K1
#define LF_FL16_SEER_ADAPT_K1 3
#endif
#ifndef LF_FL16_SEER_ADAPT_T1
#define LF_FL16_SEER_ADAPT_T1 180
#endif
