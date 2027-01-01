// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#if defined(LF_GRAD_B2_SYM_HOST) && LF_GRAD_B2_SYM_HOST
#ifdef __CUDACC__
#error "Compile boltz2sym_host.cpp as C++"
#endif
#define LF_GRAD_B2_SYM_HOST_IMPL 1
#include "boltz2sym.h"
#endif
