#pragma once
// colabfold-cpp's rigid.cuh gives rigidAlignK to LF_KSHARD == 0. Where the driver holds no kernel (LF_ZERO_PART, kshard.h) it goes to the
// part that has the rest of part 0's.
#pragma push_macro("LF_KSHARD")
#if defined(LF_ZERO_PART) && LF_KSHARD == LF_ZERO_PART
#undef LF_KSHARD
#define LF_KSHARD 0
#elif defined(LF_ZERO_PART)
#undef LF_KSHARD
#define LF_KSHARD -1
#endif
#include "../../cpp/af3/src/rigid.cuh"
#pragma pop_macro("LF_KSHARD")
