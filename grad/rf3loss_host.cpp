// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include grad/rf3loss.h with
// -DLF_GRAD_RF3_PLDDT_HOST=1 (declarations only) and link this object.
#ifdef __CUDACC__
#error "Compile rf3loss_host.cpp as C++"
#endif
#ifndef LF_GRAD_RF3_PLDDT_HOST
#define LF_GRAD_RF3_PLDDT_HOST 1
#endif
#if LF_GRAD_RF3_PLDDT_HOST
#define LF_GRAD_RF3_PLDDT_HOST_IMPL 1
#include "rf3loss.h"

namespace rf3 {
template double plddtLoss<float>(const of3::Layout&, const std::vector<double>&, const std::vector<double>&,
                                 const std::vector<double>&, const float*, int, double, double*);
template double plddtLoss<double>(const of3::Layout&, const std::vector<double>&, const std::vector<double>&,
                                  const std::vector<double>&, const double*, int, double, double*);
}  // namespace rf3
#endif
