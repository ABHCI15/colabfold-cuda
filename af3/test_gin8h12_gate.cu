// Check the gate quarter of both Blackwell grid-input launchers against exact scalar values.
// nvcc -std=c++17 -O2 --use_fast_math -arch=sm_120a -DLF_GIN8H_SEER_SM12=1 -Iaf3/src \
//   af3/test_gin8h12_gate.cu af3/src/gin8h12_tu.cu -o /tmp/test-gin8h12-gate
// Use sm_121a on GB10. Run /tmp/test-gin8h12-gate under compute-sanitizer --tool memcheck.
#include "gin8h12.h"
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int n = 1028, logicalRows = 3, firstRow = 1, liveRows = 2;
constexpr int channels = 128, columns = channels * 4, tiles = (n + 63) / 64;
// Swapping offsets would move the output window past the last logical row.
constexpr size_t qOffset = 3 * n, windowOffset = firstRow * n, liveTokens = liveRows * n;
constexpr size_t guardHalves = 16;
constexpr uint8_t poison = 0xff;

void check(bool ok, const char* message) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", message);
  std::exit(1);
}

void ck(cudaError_t result) { check(result == cudaSuccess, cudaGetErrorString(result)); }

template <typename T>
class Buffer {
 public:
  T* device = nullptr;
  size_t count;

  explicit Buffer(size_t size) : count(size) { ck(cudaMalloc(&device, count * sizeof(T))); }
  ~Buffer() { ck(cudaFree(device)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void upload(const std::vector<T>& values) {
    check(count == values.size(), "unexpected input size");
    ck(cudaMemcpy(device, values.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
};

bool negative(size_t token, int channel) {
  uint64_t x = (static_cast<uint64_t>(token) << 6) | static_cast<unsigned>(channel / 2);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return bool(x >> 63) != bool(channel & 1);
}

int weightChannel(int channel) { return (37 * channel + 11) % channels; }

float gateWeight(int channel) { return 1.f + channel * (1.f / 256.f); }

void verify(const std::vector<half>& output, bool fused, bool q8) {
  for (size_t token = 0; token < liveTokens; ++token) {
    for (int c = 0; c < channels; ++c) {
      const size_t physical = qOffset + windowOffset + token;
      const float want = negative(physical, weightChannel(c)) ? -gateWeight(c) : gateWeight(c);
      const float got = __half2float(output[token * columns + 3 * channels + c]);
      if (got != want) {
        std::fprintf(stderr, "Blackwell gate mismatch fused=%d Q8=%d token=%zu channel=%d got=%g want=%g\n",
                     fused, q8, token, c, got, want);
        std::exit(1);
      }
    }
  }
  const auto* end = reinterpret_cast<const uint8_t*>(output.data() + output.size());
  check(std::all_of(end - guardHalves * sizeof(half), end, [](uint8_t value) { return value == poison; }),
        "gate output guard changed");
}
}  // namespace

int main() {
  int device;
  cudaDeviceProp prop{};
  ck(cudaGetDevice(&device));
  ck(cudaGetDeviceProperties(&prop, device));
  check(prop.major == 12 && (prop.minor == 0 || prop.minor == 1), "SM120 or SM121 required");
  const int cc = 10 * prop.major + prop.minor;
  check(gin8h12::ready(cc) && gin8h12::readySeer(cc), "both compiled Blackwell producers are required");
  cudaStream_t stream;
  ck(cudaStreamCreate(&stream));

  std::vector<__nv_bfloat16> pair((qOffset + logicalRows * n) * channels);
  // Every pair of channels sums to zero and each row has variance 0.25.
  // The normalized FP16 inputs round to exactly +1 or -1 despite the LN epsilon.
  for (size_t token = 0; token < pair.size() / channels; ++token) {
    for (int c = 0; c < channels; ++c)
      pair[token * channels + c] = __float2bfloat16_rn(negative(token, c) ? -0.5f : 0.5f);
  }
  std::vector<half> weights(channels * columns, __float2half_rn(0.f));
  for (int c = 0; c < channels; ++c) {
    for (int part = 0; part < 3; ++part) weights[c * columns + part * channels + c] = __float2half_rn(1.f);
    weights[weightChannel(c) * columns + 3 * channels + c] = __float2half_rn(gateWeight(c));
  }
  Buffer<__nv_bfloat16> x(pair.size());
  Buffer<half> wq(weights.size()), out(liveTokens * columns + guardHalves);
  Buffer<float> scale(channels), offset(channels);
  Buffer<uint8_t> w8(3 * channels * channels), k8(liveTokens * channels), vt8(liveRows * channels * tiles * 64);
  Buffer<half> qMean(liveRows * tiles * channels), kMean(liveRows * tiles * channels);
  Buffer<unsigned> overflow(1);
  x.upload(pair);
  wq.upload(weights);
  scale.upload(std::vector<float>(channels, 1.f));
  offset.upload(std::vector<float>(channels, 0.f));
  const int exponents[3] = {};
  const float inv[3] = {1.f, 1.f, 1.f};
  gin8h12::quantize(wq.device, w8.device, exponents, stream);
  ck(cudaGetLastError());
  auto* input = reinterpret_cast<const float*>(x.device);
  std::vector<half> readback(out.count);
  for (const bool fused : {false, true}) {
    for (const bool q8 : {false, true}) {
      const float q8Scale = q8 ? 0.25f : 0.f;
      ck(cudaMemsetAsync(out.device, poison, out.count * sizeof(half), stream));
      ck(cudaMemsetAsync(overflow.device, 0, sizeof(unsigned), stream));
      if (fused) {
        gin8h12::launchSeer(true, input, scale.device, offset.device, w8.device, wq.device, inv, out.device,
                           n, qOffset, logicalRows * n, false, nullptr, nullptr, 0, 0, false, k8.device, vt8.device,
                           windowOffset, liveTokens, false, overflow.device, q8Scale, qMean.device, kMean.device, 0.25f, stream);
      } else {
        gin8h12::launch(true, input, scale.device, offset.device, w8.device, wq.device, inv, out.device,
                       n, qOffset, logicalRows * n, false, nullptr, nullptr, 0, 0, false, k8.device, vt8.device,
                       windowOffset, liveTokens, false, overflow.device, q8Scale, stream);
      }
      ck(cudaGetLastError());
      ck(cudaStreamSynchronize(stream));
      ck(cudaMemcpy(readback.data(), out.device, out.count * sizeof(half), cudaMemcpyDeviceToHost));
      unsigned observedOverflow;
      ck(cudaMemcpy(&observedOverflow, overflow.device, sizeof(observedOverflow), cudaMemcpyDeviceToHost));
      check(observedOverflow == 0, "grid-input producer overflowed");
      verify(readback, fused, q8);
      std::printf("Seer gate N=%d fused=%d Q8=%d exact %zu values\n", n, fused, q8, liveTokens * channels);
    }
  }
  ck(cudaStreamDestroy(stream));
}
