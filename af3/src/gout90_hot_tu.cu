// The grid-out / transition forms that folds launch by default (gout90_hot.h) and the PAE heads: a unit of their own, so a
// fold's first pair update loads their code instead of gout90_tu.cu's 12.7 MB module (lazy loading loads a unit's whole
// module at the first launch of any of its kernels). The same file, the same kernels; gout90_tu.cu declares these forms extern.
#define LF_GOUT90_HOT 1
#include "gout90_tu.cu"

namespace gout90 {
#define GOUT90_HOT_DEFINE(F, ...) template F<__VA_ARGS__>::T goutHotK<F<__VA_ARGS__>>();
GOUT90_HOT_LIST(GOUT90_HOT_DEFINE)
}  // namespace gout90
