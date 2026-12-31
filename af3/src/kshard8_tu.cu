// OFold pair-fusion and diffusion-AdaLN kernels (ofold_pairfuse80.cuh).
#define LF_OFOLD_SHARD 8
#define LF_ZERO_PART 6
#define LF_KSHARD -1
#include "ofold_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/8.inc"
#endif
