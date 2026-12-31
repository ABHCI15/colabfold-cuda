// One share of the AF3 driver's heavy kernels (kshard.h).
#define LF_KSHARD 2
#define LF_DIFF_OWNER 0
#include "af3.cu"
#include "diffusion_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/2.inc"
#endif
