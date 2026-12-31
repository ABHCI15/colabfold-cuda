// AF3's diffusion and sampler kernels (LF_OWN_DIFF), including LF_DT_OFF, its writers, and rigidAlignK.
#define LF_KSHARD 7
#define LF_DIFF_OWNER 1
#define LF_ZERO_PART 6
#define LF_AF3_MAIN_TU 1
#define LF_FLASH90_LINKED 1
#define LN_VEC_MIN_K (LF_SM_SMEM >= (164 << 10) ? 2 : 8)
#include "diffusion_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/7.inc"
#endif
