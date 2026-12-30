// EF2 uses the original inline denoiser dispatch, including the driver's PDL pack guard,
// stream, device eligibility and served-job error handler. No AF3 launch shims here.
#define LF_EF2_BUILD 1
#define LF_EF2_GEMM90_TU 1
#define LF_COMMON_KERNEL_DECLS 1
#include "../../af3/src/common.cuh"
#include "../../af3/src/tma_encoder.cuh"
#include "ef2gemm90.cuh"
