// One share of the AF2 driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 1
#include "af2.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/1.inc"
#endif
