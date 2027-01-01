// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#if defined(LF_GRAD_B2_CONTACT_HOST) && LF_GRAD_B2_CONTACT_HOST
#ifdef __CUDACC__
#error "Compile boltz2contact_host.cpp as C++"
#endif
#define LF_GRAD_B2_CONTACT_HOST_IMPL 1
#include "boltz2contact.h"
#endif
