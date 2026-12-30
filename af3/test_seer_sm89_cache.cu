// nvcc -arch=sm_89 -std=c++17 -O2 --use_fast_math --default-stream per-thread -DLF_SEER_SM89=1 -Iaf3 \
//   af3/test_seer_sm89_cache.cu af3/src/seer_sm89_tu.cu -o /tmp/test-seer-sm89-cache
#include <src/seer_sm89.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int heads = 4;
constexpr int rows = 4;
constexpr int width = 32 * heads;
constexpr int rowBase = 4;
constexpr int guardWords = 32;
constexpr unsigned char poison = 0xa5;
constexpr uint64_t guard = 0xa5a5a5a5a5a5a5a5ull;

void check(bool ok, const char* error) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", error);
  std::exit(1);
}

void checkCuda(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }

__host__ __device__ int winner(int head, int query, int tiles, int phase) {
  return tiles - 1 - (head + query) % 3 - 3 * phase;
}

__global__ void fillBias(half* bias, int n, int stride, int tiles, int phase) {
  const int head = blockIdx.x / n, row = blockIdx.x % n;
  const int high = winner(head, row / 64, tiles, phase);
  half* out = bias + (size_t(head) * n + row) * stride;
  for (int key = threadIdx.x; key < n; key += blockDim.x) {
    out[key] = __float2half_rn(key / 64 == high ? 0.f : -64.f);
  }
}

uint64_t expected(int head, int query, int tiles, int phase) {
  const int high = winner(head, query, tiles, phase);
  const int count = std::min(tiles, std::max(3, LF_SEER_SM89_K));
  uint64_t mask = 1ull << high;
  for (int key = 0, kept = 1; kept < count; ++key) {
    if (key == high) continue;
    mask |= 1ull << key;
    ++kept;
  }
  if constexpr ((LF_SEER_SM89_DIAG & 1) != 0) {
    mask |= 1ull << query;
    if constexpr ((LF_SEER_SM89_DIAG & 4) != 0) {
      if (query > 0) mask |= 1ull << (query - 1);
      if (query + 1 < tiles) mask |= 1ull << (query + 1);
    }
  }
  // [rowBase, rowBase + rows) stays in the first physical tile.
  if constexpr ((LF_SEER_SM89_DIAG & 2) != 0) {
    mask |= 1ull;
    if constexpr ((LF_SEER_SM89_DIAG & 8) != 0) mask |= 2ull;
  }
  return mask;
}

void run(int n) {
  const int tiles = (n + 63) / 64;
  check(LF_SEER_SM89_K < tiles - 6, "fixture requires both winning tiles to rank outside the tie floor");
  const int wideStride = n + 7;
  const size_t biasBytes = size_t(heads) * n * wideStride * sizeof(half);
  const size_t qkBytes = size_t(rows) * n * 2 * width * sizeof(half);
  const size_t maskWords = size_t(heads) * tiles + guardWords;
  half* bias = nullptr;
  half* qk = nullptr;
  void* scratch = nullptr;
  cudaStream_t stream;
  checkCuda(cudaStreamCreate(&stream));
  checkCuda(cudaMalloc(&bias, biasBytes));
  checkCuda(cudaMalloc(&qk, qkBytes));
  checkCuda(cudaMalloc(&scratch, seer_sm89::metaBytesFor(n, width)));
  checkCuda(cudaMemsetAsync(qk, 0, qkBytes, stream));

  seer_sm89::bindMeta(scratch, n, width);
  seer_sm89::SPARSE_PASS = true;
  seer_sm89::CHAIN_FLOOR_MASK = 0;
  seer_sm89::Scope scope(true, rowBase);
  check(seer_sm89::canLaunch(n, heads, rows), "Ada selector fixture is not eligible");
  auto& meta = seer_sm89::meta();
  std::vector<uint64_t> observed(maskWords);
  const auto select = [&](int stride, bool saturated) {
    int returnedTiles = 0;
    checkCuda(cudaMemsetAsync(meta.itemMask, poison, maskWords * sizeof(uint64_t), stream));
    const uint64_t* mask = seer_sm89::buildMaskF16(qk, bias, stride,
        n, heads, rows, 1.f, nullptr, size_t(n) * 2 * width, 2 * width, stream, returnedTiles);
    check(returnedTiles == tiles, "wrong Ada selector tile count");
    check(mask == (saturated ? nullptr : meta.itemMask), "wrong Ada selector mask pointer");
    checkCuda(cudaGetLastError());
    checkCuda(cudaStreamSynchronize(stream));
    checkCuda(cudaMemcpy(observed.data(), meta.itemMask, maskWords * sizeof(uint64_t), cudaMemcpyDeviceToHost));
  };

  for (int phase = 0; phase < 2; ++phase) {
    const int stride = phase == 0 ? n : wideStride;
    checkCuda(cudaMemsetAsync(bias, 0x7b, biasBytes, stream));
    fillBias<<<heads * n, 128, 0, stream>>>(bias, n, stride, tiles, phase);
    checkCuda(cudaGetLastError());
    select(stride, false);
    for (int head = 0; head < heads; ++head) {
      for (int query = 0; query < tiles; ++query) {
        const uint64_t want = expected(head, query, tiles, phase);
        if (observed[head * tiles + query] != want) {
          std::fprintf(stderr, "N=%d stride=%d h=%d qt=%d got=%016llx want=%016llx\n", n, stride,
                       head, query, (unsigned long long)observed[head * tiles + query], (unsigned long long)want);
          std::exit(1);
        }
      }
    }
    check(std::all_of(observed.begin() + heads * tiles, observed.end(), [](uint64_t v) { return v == guard; }),
          "Ada selector wrote past its row group");
  }

  seer_sm89::CHAIN_FLOOR_MASK = ~0ull >> (64 - tiles);
  select(wideStride, true);
  check(std::all_of(observed.begin(), observed.end(), [](uint64_t v) { return v == guard; }),
        "saturated Ada selector wrote a mask");
  check(!meta.bMaxBias && !meta.bMaxN && !meta.bMaxH && !meta.bMaxStride,
        "saturated Ada selector retained its bias cache key");

  seer_sm89::CHAIN_FLOOR_MASK = 0;
  seer_sm89::SPARSE_PASS = false;
  checkCuda(cudaFree(scratch));
  checkCuda(cudaFree(qk));
  checkCuda(cudaFree(bias));
  checkCuda(cudaStreamDestroy(stream));
}

}  // namespace

int main() {
  int device = -1;
  cudaDeviceProp info{};
  checkCuda(cudaGetDevice(&device));
  checkCuda(cudaGetDeviceProperties(&info, device));
  check(info.major == 8 && info.minor == 9, "SM89 Ada device required");
  run(901);
  run(4033);
  std::puts("Ada selector bias cache and full-mask bypass passed");
}
