// The 16-bit 4x4 forms that folds launch by default (flash90_4x4_16_hot.h): a unit of their own, so a fold's first
// triangle attention loads their code instead of a 10-14 MB 4x4 unit (lazy loading loads a unit's whole module at the
// first launch of any of its kernels). The same file, the same kernels; the 4x4 units declare these forms extern.
#define LF_FL16_4X4_HOT 1
#define FL16_4X4_LAST 0      // (as a tail unit: what the common unit emits is only declared here)
#include "flash90_4x4_16_tu.cu"

namespace fl90 {
#define FL16_HOT_DEFINE(...) template F16x4<__VA_ARGS__>::T fl16HotK<F16x4<__VA_ARGS__>>();
FL16_4X4_HOT_LIST(FL16_HOT_DEFINE)
}  // namespace fl90
