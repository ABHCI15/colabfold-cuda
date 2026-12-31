// One share of the protein language models driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 2
#include "plm.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/2.inc"
#endif
