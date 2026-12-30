// From the repository root, use -arch=sm_121a on GB10 or -arch=sm_120a on SM120.
// nvcc -std=c++17 -O2 -arch=sm_121a -Iaf3 --use_fast_math --default-stream per-thread -DLF_FL8_SP_SEER_SM12=1 af3/test_seer_sm12_cache.cu af3/src/flash90_4x4_8_hot_tu.cu -lcuda -o /tmp/test-seer-sm12-cache
// compute-sanitizer --tool memcheck --error-exitcode 1 /tmp/test-seer-sm12-cache
#include <cuda_runtime.h>
#include "src/seer_meta.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !LF_FL8_SP_SEER_SM12
#error "Build both translation units with LF_FL8_SP_SEER_SM12=1"
#endif

namespace {
using seer::ckCuda;
constexpr int tokens = 2049, stride = 2056;
constexpr int heads = seer::SELECTOR_HEADS, channels = heads * 32;
constexpr int tiles = (tokens + 63) / 64, pitch = seer::MAX_TILES16;
constexpr int groups = 3, paddedRows = groups * 4;
constexpr int biasWords = heads * pitch * pitch;
constexpr int maskWords = 16 + 2 * groups * heads * pitch;
constexpr uint32_t poison = 0xa5a5a5a5u;
constexpr uint64_t guardMask = uint64_t{poison} << 32 | poison;
constexpr uint64_t chainFloor = uint64_t{1} << 1;
constexpr uint64_t full = (uint64_t{1} << tiles) - 1;

template <typename T>
T* allocate(size_t count) {
  T* ptr = nullptr;
  ckCuda(cudaMalloc(&ptr, count * sizeof(T)));
  return ptr;
}

void check(bool ok, const char* message) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", message);
  std::exit(1);
}

__host__ __device__ int peakTile(int layout, int head, int query) {
  return 3 + (query + 3 * head + 14 * layout) % 28;
}

__host__ __device__ float biasValue(int layout, int head, int query, int key) {
  if (key == 32 || key == peakTile(layout, head, query)) return 4.f;
  if (key == 0) return 2.f;
  if (key == 2) return 0.f;
  return -8.f;
}

__host__ __device__ float biasSample(int layout, int head, int query, int key) {
  const bool lastQuery = query % 64 == 63 || query == tokens - 1;
  const bool lastKey = key % 64 == 63 || key == tokens - 1;
  // Place each maximum at the last live element to test reduction and tail bounds.
  return biasValue(layout, head, query / 64, key / 64) - (lastQuery && lastKey ? 0.f : 1.f);
}

__global__ void fillBias(half* bias, int layout) {
  const int row = blockIdx.x, head = row / tokens, query = row % tokens;
  auto* dst = bias + static_cast<size_t>(row) * stride;
  for (int col = threadIdx.x; col < stride; col += blockDim.x) {
    dst[col] = col < tokens ? __float2half_rn(biasSample(layout, head, query, col)) : __ushort_as_half(0x7e00u);
  }
}

__global__ void fillMeans(half* q, half* k, int rows) {
  const int row = blockIdx.x;
  auto* qRow = q + static_cast<size_t>(row) * tiles * channels;
  auto* kRow = k + static_cast<size_t>(row) * tiles * channels;
  const half nan = __ushort_as_half(0x7e00u);
  const float tail = rows == 11 ? -2.5f : -4.f;
  const float v = row / 4 == (rows - 1) / 4 ? tail : (rows == 9 && row / 4 == 1 ? -4.f : 0.f);
  for (int item = threadIdx.x; item < tiles * channels; item += blockDim.x) {
    const bool activeChannel = item % 32 == 0;
    qRow[item] = (row >= rows || (row == 0 && item == 0)) ? nan : __float2half_rn(activeChannel ? v : 0.f);
    kRow[item] = row >= rows ? nan : __float2half_rn(activeChannel && item < channels ? 1.f : 0.f);
  }
}

uint32_t bits(float value) {
  uint32_t out;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

uint64_t expectedMask(int group, int head, int query, int rows, int layout) {
  if (group == 0) return full;
  const int lastKey = group == (rows - 1) / 4 || rows == 9 ? 2 : 0;
  return chainFloor | (uint64_t{1} << lastKey) | (uint64_t{1} << 32) | (uint64_t{1} << peakTile(layout, head, query));
}

void verifyBias(const std::vector<uint32_t>& maxima, int layout) {
  for (int h = 0; h < heads; ++h) {
    for (int query = 0; query < pitch; ++query) {
      for (int key = 0; key < pitch; ++key) {
        const uint32_t want = query < tiles && key < tiles ? bits(biasValue(layout, h, query, key)) : poison;
        if (maxima[(h * pitch + query) * pitch + key] != want) {
          std::fprintf(stderr, "bias layout=%d head=%d query=%d key=%d\n", layout, h, query, key);
          std::exit(1);
        }
      }
    }
  }
  for (size_t i = biasWords; i < maxima.size(); ++i) check(maxima[i] == poison, "bias guard was written");
}

void verifyMasks(const std::vector<uint32_t>& mask, int rows, int layout) {
  check(mask[0] == 3u && mask[1] == 2u && mask[2] == tiles && mask[3] == heads, "wrong mask header");
  for (int i = 4; i < 16; ++i) check(mask[i] == 0u, "stale mask header");
  const int liveGroups = (rows + 3) / 4;
  for (int group = 0; group < groups; ++group) {
    for (int h = 0; h < heads; ++h) {
      for (int query = 0; query < pitch; ++query) {
        const size_t i = 16 + 2 * ((group * heads + h) * pitch + query);
        const uint64_t got = uint64_t{mask[i + 1]} << 32 | mask[i];
        const uint64_t want = group < liveGroups && query < tiles ? expectedMask(group, h, query, rows, layout) : guardMask;
        if (got != want) {
          std::fprintf(stderr, "rows=%d layout=%d group=%d head=%d query=%d got=%llx want=%llx\n", rows, layout,
                       group, h, query, static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
          std::exit(1);
        }
      }
    }
  }
  for (size_t i = maskWords; i < mask.size(); ++i) check(mask[i] == poison, "mask guard was written");
}
}  // namespace

int main() {
  int device;
  cudaDeviceProp prop{};
  ckCuda(cudaGetDevice(&device));
  ckCuda(cudaGetDeviceProperties(&prop, device));
  check(prop.major == 12 && (prop.minor == 0 || prop.minor == 1), "an SM120 or SM121 device is required");
  check(seer::meanSelectorBlackwellReady(10 * prop.major + prop.minor), "Blackwell selector image is unavailable");
  cudaStream_t stream;
  ckCuda(cudaStreamCreate(&stream));
  auto* bias = allocate<half>(static_cast<size_t>(heads) * tokens * stride);
  auto* q = allocate<half>(paddedRows * tiles * channels);
  auto* k = allocate<half>(paddedRows * tiles * channels);
  std::vector<uint32_t> maximaHost(biasWords + 16), maskHost(maskWords + 16);
  auto* maxima = allocate<float>(maximaHost.size());
  auto* masks = allocate<uint32_t>(maskHost.size());
  ckCuda(cudaMemsetAsync(maxima, 0xa5, maximaHost.size() * sizeof(float), stream));

  const auto run = [&](int rows, int inputLayout, bool refresh, int cacheLayout) {
    ckCuda(cudaMemsetAsync(masks, 0xa5, maskHost.size() * sizeof(uint32_t), stream));
    fillBias<<<heads * tokens, 128, 0, stream>>>(bias, inputLayout);
    ckCuda(cudaGetLastError());
    fillMeans<<<paddedRows, 128, 0, stream>>>(q, k, rows);
    ckCuda(cudaGetLastError());
    seer::launchMeanSelectorBlackwellTU(bias, tokens, rows, stride, 3, chainFloor, refresh, q, k, maxima, masks, stream);
    ckCuda(cudaGetLastError());
    ckCuda(cudaStreamSynchronize(stream));
    ckCuda(cudaMemcpy(maximaHost.data(), maxima, maximaHost.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ckCuda(cudaMemcpy(maskHost.data(), masks, maskHost.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    verifyBias(maximaHost, cacheLayout);
    verifyMasks(maskHost, rows, cacheLayout);
  };
  run(11, 0, true, 0);
  run(9, 1, false, 0);  // Changed bias memory must leave the cached maxima live for this window.
  run(9, 1, true, 1);
  run(5, 0, false, 1);  // The former third group's mask words must remain poisoned.

  ckCuda(cudaFree(masks));
  ckCuda(cudaFree(maxima));
  ckCuda(cudaFree(k));
  ckCuda(cudaFree(q));
  ckCuda(cudaFree(bias));
  ckCuda(cudaStreamDestroy(stream));
  std::printf("Seer SM%d%d bias refresh, cached window and masks passed\n", prop.major, prop.minor);
}
