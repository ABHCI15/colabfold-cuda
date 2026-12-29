// Short token attention and the common non-VT8 run2x2 forms. The callers retain dispatch.
#define LF_TOK90_HOT_UNIT 1
#include "tok90_tu.cu"

namespace tk90 {
TOK90_HOT_R400(TOK90_HOT_DEFINE)
TOK90_HOT_L112(TOK90_HOT_DEFINE)
TOK90_HOT_RUN2X2(TOK90_HOT_DEFINE)
}  // namespace tk90
