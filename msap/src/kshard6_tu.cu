// The LF_OWN(0) kernels of the MSA Pairformer driver (af3/src/kshard.h).
#define LF_KSHARD 6
#include "msap.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/6.inc"
#endif
