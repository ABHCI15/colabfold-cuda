// One share of the MSA Pairformer driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 2
#include "msap.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/2.inc"
#endif
