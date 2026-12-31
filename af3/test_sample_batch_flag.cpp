// Compile with a C++17 host compiler, no GPU: this exercises the production sampler flag parser.
#include <string>
struct MockModel {
  bool flag(const std::string&) const { return false; }
  bool has(const std::string&) const { return false; }
  double meta(const std::string&) const { return 0; }
};
static MockModel M;
#include "src/sampler_options.h"
#include <cassert>
#include <climits>

int main() {
  for (const auto& item : std::vector<std::pair<const char*, int>>{{"1", 1}, {"5", 5}, {"007", 7}, {"2147483647", INT_MAX}}) {
    DiffusionOptions options;
    const std::string flag = std::string("--max-parallel-samples=") + item.first;
    assert(diffusionFlag(flag.c_str(), options) == 1);
    assert(options.maxParallelSamples == item.second);
    assert(!options.given && !options.scheduleGiven && options.geometric && options.exponential);
  }
  for (const char* value : {"", "0", "-1", "+5", " 5", "5 ", "abc", "2.5", "5x", "2147483648", "999999999999999999999999"}) {
    DiffusionOptions options; options.maxParallelSamples = 7;
    const std::string flag = std::string("--max-parallel-samples=") + value;
    assert(diffusionFlag(flag.c_str(), options) == -1);
    assert(options.maxParallelSamples == 7 && !options.given);
  }
  DiffusionOptions options;
  assert(options.maxParallelSamples == 0);
  assert(diffusionFlag("--other-option=5", options) == 0 && options.maxParallelSamples == 0);
  assert(diffusionFlag("--max-parallel-samples=5", options) == 1);
  const DiffusionOptions defaults;
  options = defaults;
  assert(options.maxParallelSamples == 0);
  assert(diffusionFlag("--update=euler", options) == 1 && options.given && !options.exponential);
  puts("Diffusion sample-cap parser and default sampler settings passed");
}
