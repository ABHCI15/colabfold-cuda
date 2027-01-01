// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#ifdef __CUDACC__
#error "Compile boltz2loss_host.cpp as C++"
#endif
#ifndef LF_GRAD_B2_DIFF_HOST
#define LF_GRAD_B2_DIFF_HOST 1
#endif
#if LF_GRAD_B2_DIFF_HOST
#define LF_GRAD_B2_DIFF_HOST_IMPL 1
#include "boltz2loss.h"
#endif
