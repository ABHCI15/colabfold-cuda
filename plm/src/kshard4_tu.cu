// One share of the protein language models driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 4
#include "plm.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/4.inc"
#endif
