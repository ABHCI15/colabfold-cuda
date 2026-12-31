// OFold dense linear (ofold_lin80.cuh) and MoE (ofold_moe*.cuh) kernels.
#define LF_OFOLD_SHARD 9
#define LF_ZERO_PART 6
#define LF_KSHARD -1
#include "ofold_driver_tu.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/9.inc"
#endif
