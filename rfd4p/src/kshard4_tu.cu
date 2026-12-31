// One share of the RFD4-Proteina driver's heavy kernels (af3/src/kshard.h).
#define LF_KSHARD 4
#include "rfd4p.cu"
#if LF_KSHARD_EXPLICIT
#include "kshard_forms/4.inc"
#endif
