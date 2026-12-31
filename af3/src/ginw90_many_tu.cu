// Second half of ginw90 Hopper kernels (ginw90pp, ginw90many, ginw90_short320, toutgin16_90).
#include "tu_common.cuh"
#include <algorithm>
#define LF_GINW90_TU 1
#define LF_GINW90_MANY_TU 1
#include "ginw90.cuh"
#include "ginw90pp.cuh"
#include "ginw90many.cuh"
#if LF_MOL1_SHORT320
#include "ginw90_short320.cuh"
#endif
#if LF_TOUTW16_GIN16
#include "toutgin16_90.cuh"
#endif
