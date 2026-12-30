#pragma once
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>

struct Normal {                 // seeded Gaussian deviates
  std::mt19937_64 gen; std::normal_distribution<double> dist{0.0, 1.0};
  explicit Normal(uint64_t seed) : gen(seed) {}
  double operator()() { return dist(gen); }
};

inline double noiseSchedule(double t, double sigmaData = 16, double sigmaMin = 0.0004, double sigmaMax = 160,
                            double rho = 7) {
  double lo = std::pow(sigmaMin, 1 / rho), hi = std::pow(sigmaMax, 1 / rho);
  return sigmaData * std::pow(hi + t * (lo - hi), rho);
}

// AF3's sampler, every step on the device: each step centres the real atoms, rotates by a random
// rotation, translates by a unit normal, injects noise and takes the Euler step. The per-atom
// Gaussians (the start and every step's injected noise) are a counter-based hash of (seed, step,
// element) evaluated where they are used - drawing them on the host was 7.5 million deviates and
// ~200 ms a fold at 522 tokens - and the augmentation's twelve per step come from the host's
// seeded stream. Nothing synchronises until the end. The samples run as one batch (NS), each with
// its own seed: sample k of seed s draws from sampleSeed(s, k) = s + k 2^32 - sample 0 is what a
// single-sample run with that seed draws, and no two (seed, sample) pairs of distinct seeds below
// 2^32 share a stream (AF3's seeds are small integers, and five samples of seeds 1 and 2 would
// overlap under s + k).
__device__ __forceinline__ uint64_t mix64(uint64_t z) {        // splitmix64's finaliser
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
// a standard normal from (seed, step, index): Box-Muller on two 32-bit uniforms
__device__ __forceinline__ float gaussian(uint64_t seed, uint32_t step, uint64_t index) {
  uint64_t h = mix64(seed * 0x2545f4914f6cdd1dull ^ mix64(((uint64_t)step << 40) ^ index));
  float u1 = ((uint32_t)h + 1.f) * 2.3283064e-10f, u2 = (uint32_t)(h >> 32) * 2.3283064e-10f;
  return sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
}
inline uint64_t sampleSeed(uint64_t seed, int k) { return seed + ((uint64_t)k << 32); }

// Both host launch sites use the one definition of each kernel in sampler.cuh.
__global__ void initialNoiseK(float* x, size_t n3, const uint64_t* seeds, float scale, size_t total);
__global__ void eulerK(float* x, const float* noisy, const float* denoised, float scale, size_t n3);

// --sigma-max=X: where the diffusion schedule starts, in sigma_data units (AF3's own is 160); 0 is the model's
// own. A probe's knob - the page's short schedule that used it is gone (docs/AF3.md, "The default sampler").
inline LF_TLS double SAMPLER_SIGMA_MAX = 0;
// what a sampler step's prediction is handed to (FrameStreamer in sampler.cuh): the denoised positions on the device
// and the step, called on the host between steps - it must not wait on the GPU
inline std::function<void(const float*, int, int)> FRAME_HOOK;
