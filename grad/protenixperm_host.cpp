// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#if defined(LF_GRAD_PX_PERM_HOST) && LF_GRAD_PX_PERM_HOST
#ifdef __CUDACC__
#error "Compile protenixperm_host.cpp as C++"
#endif
#define LF_GRAD_PX_PERM_HOST_IMPL 1
#include "protenixperm.h"
#endif
