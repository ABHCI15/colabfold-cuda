#include "tok90_vt8.h"
#if LF_TOK90_PV8T
// The two VT8 families shared by long queries, with their own lazy-loaded module.
#define LF_TOK90_HOT_UNIT 1
#include "tok90_tu.cu"

namespace tk90 {
TOK90_HOT_VT8(TOK90_HOT_DEFINE)
}  // namespace tk90
#endif
