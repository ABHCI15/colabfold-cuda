// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#if defined(LF_GRAD_PX_LOSS_HOST) && LF_GRAD_PX_LOSS_HOST
#ifdef __CUDACC__
#error "Compile pxloss_host.cpp as C++"
#endif
#define LF_GRAD_PX_LOSS_HOST_IMPL 1
#include "pxloss.h"

namespace px {
template Bonds resolve<float, int>(const std::string&, int, int, const float*, const int*, const int*, const int*, Bonds*);
template Bonds resolve<double, int>(const std::string&, int, int, const double*, const int*, const int*, const int*, Bonds*);
template double paeLoss<float>(const Frames&, int, const std::vector<double>&, const std::vector<double>&,
                               const std::vector<double>&, const float*, int, double, double*);
template double paeLoss<double>(const Frames&, int, const std::vector<double>&, const std::vector<double>&,
                                const std::vector<double>&, const double*, int, double, double*);
}  // namespace px
#endif
