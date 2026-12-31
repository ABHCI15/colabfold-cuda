// CPU implementation for the CUDA training driver. Retain per-function
// ISA targets and runtime dispatch. This file needs no global AVX flags.
#include "boltz2_bfactor_head.h"

namespace b2 {
template void bfactorLinearForward<float>(int, int, int, const float*, const float*, const float*, double*);
template void bfactorLinearForward<double>(int, int, int, const double*, const double*, const double*, double*);
template void bfactorLinearBackward<float>(int, int, int, const float*, const float*, const double*,
                                           double*, double*, double*) noexcept;
template void bfactorLinearBackward<double>(int, int, int, const double*, const double*, const double*,
                                            double*, double*, double*) noexcept;
}  // namespace b2
