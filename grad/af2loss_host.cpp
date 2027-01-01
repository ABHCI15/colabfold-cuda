// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#if defined(LF_GRAD_AF2_LOSS_HOST) && LF_GRAD_AF2_LOSS_HOST
#ifdef __CUDACC__
#error "Compile af2loss_host.cpp as C++"
#endif
#define LF_GRAD_AF2_LOSS_HOST_IMPL 1
#include "af2loss.h"
#endif
