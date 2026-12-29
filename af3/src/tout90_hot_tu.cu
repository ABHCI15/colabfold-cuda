// The triangle-multiply forms that folds launch by default (tout90_hot.h): a unit of their own, so a fold's first pair
// update loads their code instead of tout90_tu.cu's module (lazy loading loads a unit's whole module at the first launch
// of any of its kernels). The same file, the same kernels; tout90_tu.cu declares these forms extern.
#define LF_TOUT90_HOT 1
#include "tout90_tu.cu"

namespace tout90 {
#define TOUT90_HOT_DEFINE(F, ...) template F<__VA_ARGS__>::T toutHotK<F<__VA_ARGS__>>();
TOUT90_HOT_LIST(TOUT90_HOT_DEFINE)
}  // namespace tout90
