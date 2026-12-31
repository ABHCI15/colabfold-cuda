// 16-bit Hopper 4x4 PV_HACC triangle attention kernels with Bilinear QK D_QK=16, D_V=32.
// Compiles to an empty TU when LF_BILINEAR_QK_D16 == 0.
#include "bilin_qk16_flags.h"
#if LF_BILINEAR_QK_D16
#define FL16_4X4_QK16 1
#include "flash90_4x4_16_tu.cu"
#endif
