#pragma once
#include <map>
#include <string>
#include <vector>

// The driver owns model loading. Only the family lookup and weight walk need
// the full C++ dialect and conversion tables.
namespace af3bundle {
const std::string& dialectName(const std::string& family);
std::vector<std::string> weightLines(const std::string& family,
                                     const std::map<std::string, std::vector<long long>>& shapes);
}  // namespace af3bundle
