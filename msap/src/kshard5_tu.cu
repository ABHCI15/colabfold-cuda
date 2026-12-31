// One share of the MSA Pairformer driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 5
#include "msap.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/5.inc"
#endif
