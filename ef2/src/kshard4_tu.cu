// One share of the ESMFold2 driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 4
#include "ef2.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/4.inc"
#endif
