#pragma once
#include <cstdint>
#include <functional>
#include <vector>

struct ProcessSettings;
struct DiffusionOptions;
namespace ofo {
// Implemented in ofold_driver_tu.cu. Take the flags before their OFold normalization.
void configurePrecision(ProcessSettings& s);
int ofoldMain(int argc, char** argv);

// The AF3 driver owns the sampler and its runtime state.
bool graphsEnabled();
bool guidanceActive();
std::vector<float> runSampler(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                              const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                              double gamma0, double gammaMin, double noiseScale, double stepScale,
                              const std::function<void(const std::vector<float>&)>& onLevels, const DiffusionOptions& opt);
}  // namespace ofo
