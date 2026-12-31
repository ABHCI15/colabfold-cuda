// Compare the fused Blackwell Q/K mean writer with the ordinary grid-input producer.
// nvcc -std=c++17 -O2 --use_fast_math -arch=sm_120a -DLF_GIN8H_SEER_SM12=1 -Iaf3/src \
//   af3/test_seer_sm12_fused.cu af3/src/gin8h12_tu.cu -o test-seer-sm12-fused
// ./test-seer-sm12-fused  (build with sm_121a on GB10)
#include "gin8h12.h"
#include "pair16.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int channels = 128, outChannels = 4 * channels;
constexpr size_t guardBytes = 32;
constexpr uint8_t poison = 0xff;

void check(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "%s\n", what); std::exit(1); }
}

void cudaCheck(cudaError_t error) { check(error == cudaSuccess, cudaGetErrorString(error)); }

template <typename T>
struct Buffer {
  T* data = nullptr;
  size_t count;

  explicit Buffer(size_t n) : count(n) { cudaCheck(cudaMalloc(&data, n * sizeof(T))); }
  ~Buffer() { cudaCheck(cudaFree(data)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void put(const std::vector<T>& values) {
    check(values.size() == count, "wrong producer input size");
    cudaCheck(cudaMemcpy(data, values.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void fill(uint8_t byte) { cudaCheck(cudaMemset(data, byte, count * sizeof(T))); }
  std::vector<T> get() const {
    std::vector<T> out(count);
    cudaCheck(cudaMemcpy(out.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

template <typename T>
void guard(const std::vector<T>& out) {
  const auto* end = reinterpret_cast<const uint8_t*>(out.data() + out.size());
  check(std::all_of(end - guardBytes, end, [](uint8_t value) { return value == poison; }), "output guard changed");
}

template <typename T>
void same(const std::vector<T>& actual, const std::vector<T>& expected, const char* what) {
  check(actual.size() == expected.size() &&
        std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(T)) == 0, what);
}

float decodeE4M3(uint8_t bits) {
  const int mantissa = bits & 7, exponent = (bits >> 3) & 15;
  check((bits & 0x7fu) != 0x7fu, "unwritten or NaN FP8 output");
  const float value = exponent == 0 ? std::ldexp(float(mantissa), -9) : std::ldexp(float(8 + mantissa), exponent - 10);
  return bits & 0x80u ? -value : value;
}

void checkMeans(int n, int rows, bool q8, float qScale, const std::vector<half>& qkvg,
                const std::vector<uint8_t>& keys, const std::vector<half>& qMean, const std::vector<half>& kMean) {
  const int tiles = (n + 63) / 64;
  const auto* qBytes = reinterpret_cast<const uint8_t*>(qkvg.data());
  size_t nonzeroQ = 0, nonzeroK = 0;
  for (int row = 0; row < rows; ++row) {
    for (int tile = 0; tile < tiles; ++tile) {
      const int length = std::min(64, n - 64 * tile);
      for (int c = 0; c < channels; ++c) {
        float q[4]{}, k[4]{};
        for (int i = 0; i < length; ++i) {
          const size_t token = size_t(row) * n + 64 * tile + i;
          const size_t offset = token * outChannels;
          const float v = q8 ? decodeE4M3(qBytes[2 * offset + c]) : __half2float(qkvg[offset + c]);
          check(std::isfinite(v), "unwritten or non-finite FP16 query");
          check(std::isfinite(__half2float(qkvg[offset + 3 * channels + c])), "unwritten or non-finite gate");
          q[i % 4] += v;
          k[i % 4] += decodeE4M3(keys[token * channels + c]);
        }
        // All fixture tile lengths (1, 4 and 64) have exact reciprocals.
        const half qRef = __float2half_rn((q[0] + q[1] + q[2] + q[3]) * ((q8 ? 1.f : qScale) / length));
        const half kRef = __float2half_rn((k[0] + k[1] + k[2] + k[3]) / length);
        const size_t slot = (size_t(row) * tiles + tile) * channels + c;
        if (std::memcmp(&qMean[slot], &qRef, sizeof(half)) || std::memcmp(&kMean[slot], &kRef, sizeof(half))) {
          std::fprintf(stderr, "mean mismatch N=%d row=%d tile=%d channel=%d Q8=%d\n", n, row, tile, c, q8);
          std::exit(1);
        }
        nonzeroQ += __half2float(qRef) != 0.f;
        nonzeroK += __half2float(kRef) != 0.f;
      }
    }
  }
  check(nonzeroQ && nonzeroK, "degenerate reference means");
}

int valueInputChannel(int c) { return (53 * c + 19) % channels; }

uint8_t valueCode(int c) { return 0x38u + (13 * c) % 31; }

bool valueInputNegative(size_t token, int channel) {
  uint64_t word = (static_cast<uint64_t>(token) << 6) | static_cast<unsigned>(channel / 2);
  word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ull;
  word = (word ^ (word >> 27)) * 0x94d049bb133111ebull;
  return bool(word >> 63) != bool(channel & 1);
}

void initPackedVInputs(std::vector<P16>& pair, std::vector<half>& weights) {
  // Equal and opposite BF16 pairs normalize to exactly +/-1 after FP16 rounding.
  for (size_t token = 0; token < pair.size() / channels; ++token) {
    for (int c = 0; c < channels; ++c)
      pair[token * channels + c] = f1p(valueInputNegative(token, c) ? -0.5f : 0.5f);
  }
  // A one-hot V column copies an exact signed E4M3 value from the projection.
  for (int input = 0; input < channels; ++input) {
    for (int c = 0; c < channels; ++c) {
      weights[input * outChannels + 2 * channels + c] =
          __float2half_rn(input == valueInputChannel(c) ? decodeE4M3(valueCode(c)) : 0.f);
    }
  }
}

void checkValues(int n, int rows, const std::vector<uint8_t>& values, bool exactV, size_t inputStart) {
  const int padded = (n + 63) / 64 * 64;
  bool tailSignal = false;
  for (int channel = 0; channel < rows * channels; ++channel) {
    for (int key = 0; key < padded; ++key) {
      const int within = key % 16;
      const int packed = key - within + 4 * ((within % 8) / 2) + 2 * (within / 8) + within % 2;
      const uint8_t value = values[size_t(channel) * padded + packed];
      if (key < n) {
        const float decoded = decodeE4M3(value);
        if (key >= n - 2) tailSignal |= decoded != 0.f;
        if (exactV) {
          const int c = channel % channels, row = channel / channels;
          const size_t token = inputStart + size_t(row) * n + key;
          const uint8_t want = valueCode(c) | (valueInputNegative(token, valueInputChannel(c)) ? 0x80u : 0u);
          if (value != want) {
            std::fprintf(stderr, "packed V mismatch row=%d key=%d channel=%d got=%u want=%u\n",
                         row, key, c, unsigned(value), unsigned(want));
            std::exit(1);
          }
        }
      } else check(value == 0, "packed V padding is nonzero");
    }
  }
  // A four-key tail interleaves live keys and padding. Keep a nonzero value
  // in the last two live keys so linear stores cannot satisfy this check.
  if (n % 16 == 4) check(tailSignal, "degenerate packed V tail");
}

void run(int n, bool q8, bool exactV = false) {
  constexpr int rows = 5, window = 3, windowStart = 1;
  constexpr bool pairBf16 = true;
  constexpr float qScale = 0.25f;
  const int tiles = (n + 63) / 64;
  const size_t q0 = n, rowCount = rows * size_t(n), windowCount = window * size_t(n);
  const size_t meanCount = size_t(window) * tiles * channels;
  const float q8s = q8 ? qScale : 0.f;
  std::vector<P16> pair((q0 + rowCount) * channels);
  for (size_t i = 0; i < pair.size(); ++i) pair[i] = f1p(float(int((73 * i + 47 * (i / channels)) % 127) - 63) / 64);
  std::vector<half> weights(channels * outChannels);
  for (int i = 0; i < channels; ++i) {
    for (int j = 0; j < outChannels; ++j) {
      weights[i * outChannels + j] = __float2half_rn(float((i * 17 + j * 7 + ((i ^ j) & 15)) % 19 - 9) / 128);
    }
  }
  if (exactV) initPackedVInputs(pair, weights);
  Buffer<P16> devicePair(pair.size());
  Buffer<half> wq(weights.size()), qkvg(windowCount * outChannels + guardBytes / sizeof(half));
  Buffer<float> scale(channels), offset(channels);
  Buffer<uint8_t> w8(3 * channels * channels), keys(windowCount * channels + guardBytes);
  Buffer<uint8_t> values(size_t(window) * channels * tiles * 64 + guardBytes);
  Buffer<half> qMean(meanCount + guardBytes / sizeof(half)), kMean(meanCount + guardBytes / sizeof(half));
  Buffer<unsigned> overflow(1);
  devicePair.put(pair);
  wq.put(weights);
  scale.put(std::vector<float>(channels, 1.f));
  offset.fill(0);
  const int exponents[3] = {0, 0, 0};
  const float inv[3] = {1.f, 1.f, 1.f};
  gin8h12::quantize(wq.data, w8.data, exponents, nullptr);
  cudaCheck(cudaGetLastError());
  const auto* input = reinterpret_cast<const float*>(devicePair.data);

  const auto reset = [&] { qkvg.fill(poison); keys.fill(poison); values.fill(poison); overflow.fill(0); };
  reset();
  gin8h12::launch(pairBf16, input, scale.data, offset.data, w8.data, wq.data, inv, qkvg.data,
                  n, q0, rowCount, false, nullptr, nullptr, 0, 0, false, keys.data, values.data,
                  windowStart * size_t(n), windowCount, false, overflow.data, q8s, nullptr);
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());
  check(overflow.get()[0] == 0, "ordinary producer overflowed");
  const auto ordinaryQ = qkvg.get();
  const auto ordinaryK = keys.get();
  const auto ordinaryV = values.get();
  guard(ordinaryQ); guard(ordinaryK); guard(ordinaryV);

  reset();
  qMean.fill(poison); kMean.fill(poison);
  gin8h12::launchSeer(pairBf16, input, scale.data, offset.data, w8.data, wq.data, inv, qkvg.data,
                      n, q0, rowCount, false, nullptr, nullptr, 0, 0, false, keys.data, values.data,
                      windowStart * size_t(n), windowCount, false, overflow.data, q8s, qMean.data, kMean.data, qScale, nullptr);
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());
  check(overflow.get()[0] == 0, "fused producer overflowed");
  same(qkvg.get(), ordinaryQ, "fused queries or gates changed");
  same(keys.get(), ordinaryK, "fused keys changed");
  same(values.get(), ordinaryV, "fused packed values changed");
  const auto actualQ = qMean.get();
  const auto actualK = kMean.get();
  guard(actualQ); guard(actualK);
  checkMeans(n, window, q8, qScale, ordinaryQ, ordinaryK, actualQ, actualK);
  checkValues(n, window, ordinaryV, exactV, q0 + windowStart * size_t(n));
  if (exactV) {
    std::printf("N=%d Q8=%d exact %zu Q and K means and %d packed V bytes\n",
                n, q8, meanCount, window * channels * tiles * 64);
  } else {
    std::printf("N=%d Q8=%d exact %zu Q and K means\n", n, q8, meanCount);
  }
}

} // namespace

int main() {
  int device;
  cudaDeviceProp info{};
  cudaCheck(cudaGetDevice(&device));
  cudaCheck(cudaGetDeviceProperties(&info, device));
  check(info.major == 12 && (info.minor == 0 || info.minor == 1), "SM120 or SM121 required");
  const int cc = 10 * info.major + info.minor;
  check(gin8h12::ready(cc) && gin8h12::readySeer(cc), "both compiled grid-input producers are required");
  for (int n : {1025, 1028, 1408}) {
    run(n, false);
    run(n, true);
  }
  run(1028, false, true);
  run(1028, true, true);
}
