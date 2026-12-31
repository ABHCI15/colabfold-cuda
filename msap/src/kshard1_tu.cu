// One share of the MSA Pairformer driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 1
#include "msap.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/1.inc"
#endif
