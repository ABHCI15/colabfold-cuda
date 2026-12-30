// Shared by the dispatchers and the standalone kernels, before either side tests the switch.
#pragma once
#ifndef LF_TC5_DIFF16
#define LF_TC5_DIFF16 0
#endif
// Independent of the INT8 modes. 1 enables all three layouts for BF16 pairs on sm_100a.
#ifndef LF_TC5_GRIDOUT_WIDE
#define LF_TC5_GRIDOUT_WIDE 0
#endif
