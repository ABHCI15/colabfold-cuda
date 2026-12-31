// Host only. Keep the same weight walk as the C++ input tool.
#ifndef __CUDA_ARCH__
#include "bundle_driver.h"
#include "../../cpp/featurise/af3_weights.h"

namespace af3bundle {
const std::string& dialectName(const std::string& family) {
  // The row belongs to the static dialect table, independent of the lookup object.
  return lf::weights::dialectNamed(family).t->name;
}
std::vector<std::string> weightLines(const std::string& family,
                                     const std::map<std::string, std::vector<long long>>& shapes) {
  lf::weights::Shapes S; S.shape = shapes;
  return lf::weights::af3WeightLines(family, S);
}
}  // namespace af3bundle
#endif
