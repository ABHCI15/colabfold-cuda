#include "tok90_vt8.h"
#if LF_TOK90_PV8T
// The TOK90_VT8 (pv8t) instantiation of run2x2, a unit of its own so it compiles beside tok90_tu.cu.
#define LF_TOK90_SPLIT_VT8 1
#include "tok90_tu.cu"
#endif
