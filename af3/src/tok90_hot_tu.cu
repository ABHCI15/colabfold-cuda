// The token attention forms that folds launch by default (tok90_hot.h): a unit of their own, so a fold's first diffusion
// step loads their ~4 MB of code instead of tok90_tu.cu's 19 MB (lazy loading loads a unit's whole module at the first
// launch of any of its kernels: 64 ms on an H100 for tok90_tu.cu). The same header, the same kernels; tok90_tu.cu declares
// these forms extern and keeps every other one.
#define LF_TOK90_HOT_UNIT 1
#include "tok90_tu.cu"

namespace tk90 {
TOK90_HOT_R400(TOK90_HOT_DEFINE)
TOK90_HOT_L112(TOK90_HOT_DEFINE)
TOK90_HOT_RUN2X2(TOK90_HOT_DEFINE)
}  // namespace tk90
