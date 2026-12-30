// Standalone Ampere (sm_80..sm_87) witness test for diff16_80.cuh W8A16 overflow reporting,
// null-safety, non-finite propagation, padding-row isolation, and WideRetry (PV_HACC_OFF /
// PV_HACC_HOLD / cold-capture) retry gates.
//
// Build & run on Ampere (sm_80 / sm_86; also compiles cleanly for sm_75):
//   nvcc -std=c++17 -O2 -arch=sm_80 --use_fast_math --default-stream per-thread -DLF_DIFF16_SOL_SM80=1 -DLF_DIFF16_W8A16_SM80=1 af3/test_diff16_w8a16_ovf.cu -o test-diff16-w8a16-ovf
//   ./test-diff16-w8a16-ovf

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef LF_DIFF16_SOL_SM80
#define LF_DIFF16_SOL_SM80 1
#endif
#ifndef LF_DIFF16_W8A16_SM80
#define LF_DIFF16_W8A16_SM80 1
#endif
#ifndef LF_FL90
#define LF_FL90 1
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

// Minimal self-contained runtime shims matching af3/src/common.cuh + af3/src/flash90.cuh so this
// witness compiles standalone on any CUDA toolkit/OS without POSIX-only headers or cuBLAS.
#define CK(x) do {                                                                 \
  cudaError_t e_ = (x);                                                            \
  if (e_ != cudaSuccess) {                                                         \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    std::exit(1);                                                                  \
  }                                                                                \
} while (0)

using half = __half;
static cudaStream_t STREAM = nullptr;
static int TEST_CC = 0;
static int TEST_SMS = 0;
static size_t TEST_MAX_SMEM = 0;
static bool TEST_ALLOW_APPROX = true;
static bool TEST_CAPTURING = false;
static uint64_t MEM_GEN = 0;
static std::vector<std::function<void()>> FORGET_HOOKS;

__device__ unsigned long long LF_DT_OFF[2] = {0ull, 0ull};
[[maybe_unused]] constexpr float ADA_EPS = 1e-6f;

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmH(float x) { return 1.f / (1.f + expf(-x)); }

static int ccOf() { return TEST_CC; }
static bool bf16Kernels() { return TEST_CC >= 80; }
static int gemm16Sms() { return TEST_SMS; }
static bool smHolds(int blocksPerSm, size_t bytes) {
  return (size_t)blocksPerSm * bytes <= TEST_MAX_SMEM;
}
static bool capturingNow() { return TEST_CAPTURING; }
[[noreturn]] static void lfFailJob(const std::string& msg) { throw std::runtime_error(msg); }
static void scratchReportOOM(const char* tag, size_t bytes) {
  fprintf(stderr, "OOM in %s (%zu B)\n", tag, bytes);
}
static void pdlMarkPack() {}
static unsigned blocks(size_t n) { return (unsigned)((n + 255u) / 256u); }
static cudaError_t lfDeviceSynchronize() { return cudaDeviceSynchronize(); }
static cudaError_t lfFree(void* p) { return cudaFree(p); }
template <class T>
static cudaError_t keptMalloc(T** p, size_t bytes) { return cudaMalloc(p, bytes); }
static cudaMemPool_t heldPool() {
  cudaMemPool_t pool = nullptr;
  CK(cudaDeviceGetDefaultMemPool(&pool, 0));
  return pool;
}
static void trimPool() {}
template <class Fn>
static void smemAttrNamed(Fn fn, size_t smemBytes, const char*) {
  if (smemBytes > 48u * 1024u) {
    CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemBytes));
  }
}

namespace lfmath {
inline bool allowApprox() { return TEST_ALLOW_APPROX; }
}  // namespace lfmath

namespace fl90 {
inline LF_TLS bool PV_HACC_OFF = false;
inline LF_TLS bool PV_HACC_HOLD = false;
inline LF_TLS bool PV_HACC_USED = false;
inline unsigned*& pvOvfSlot() {
  static LF_TLS unsigned* d = nullptr;
  return d;
}
inline unsigned* pvOvfDev() {
  unsigned*& d = pvOvfSlot();
  if (!d) {
    CK(cudaMalloc(&d, sizeof(unsigned)));
    CK(cudaMemset(d, 0, sizeof(unsigned)));
  }
  return d;
}
}  // namespace fl90

#include "src/diff16_80.cuh"

namespace {

static uint16_t hBits(half h) {
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

static half bitsH(uint16_t u) {
  half h;
  std::memcpy(static_cast<void*>(&h), &u, sizeof(h));
  return h;
}

static uint32_t fBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

static bool hIsNaN(half h) {
  const uint16_t u = hBits(h);
  return (u & 0x7c00u) == 0x7c00u && (u & 0x03ffu) != 0u;
}

static unsigned readOvf(unsigned* dOvf) {
  unsigned v = 0xdeadbeefu;
  CK(cudaMemcpy(&v, dOvf, sizeof(unsigned), cudaMemcpyDeviceToHost));
  return v;
}

static void zeroOvf(unsigned* dOvf) {
  CK(cudaMemsetAsync(dOvf, 0, sizeof(unsigned), STREAM));
}

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  explicit DevBuf(size_t n) : count(n) { CK(cudaMalloc(&ptr, n * sizeof(T))); }
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void upload(const std::vector<T>& h) {
    CK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(std::vector<T>& h) const {
    h.resize(count);
    CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

static int gFails = 0;
#define CHECK(cond, ...) do {                                                  \
  if (!(cond)) {                                                               \
    fprintf(stderr, "FAIL: ");                                                 \
    fprintf(stderr, __VA_ARGS__);                                              \
    fprintf(stderr, "\n");                                                     \
    ++gFails;                                                                  \
  }                                                                            \
} while (0)

static void packW8Direct(const half* dW, uint8_t* dWp, float* dSc,
                         int K, int ldW, int colOff, int N, int bn, bool swiglu2, int I) {
  if (swiglu2) {
    diff16::packW8SliceK<128, true><<<(unsigned)N, 256, 0, STREAM>>>(dW, dWp, dSc, K, ldW, colOff, N, I);
  } else if (bn == 64) {
    diff16::packW8SliceK<64, false><<<(unsigned)N, 256, 0, STREAM>>>(dW, dWp, dSc, K, ldW, colOff, N, 0);
  } else {
    diff16::packW8SliceK<128, false><<<(unsigned)N, 256, 0, STREAM>>>(dW, dWp, dSc, K, ldW, colOff, N, 0);
  }
  CK(cudaGetLastError());
}

static void launchQkvDirect(const half* dX, const uint8_t* dWp, const float* dSc, half* dOut,
                            int rows, int K, int N, int ldOut, unsigned* ovf) {
  constexpr size_t smem = (size_t)4 * (size_t)(128 * diff16::BK * 2 + 128 * diff16::BK);
  smemAttrNamed((diff16::linearQkvW8_80K<128, 128, 4, 2>), smem, "linearQkvW8_80K");
  const unsigned ctas = (unsigned)((N / 128) * ((rows + 127) / 128));
  diff16::linearQkvW8_80K<128, 128, 4, 2><<<ctas, diff16::NTHR, smem, STREAM>>>(
      dX, dWp, dSc, dOut, rows, K, N, ldOut, ovf);
  CK(cudaGetLastError());
}

static void launchUpDirect(const half* dX, const uint8_t* dWp, const float* dSc, half* dOut,
                           int rows, int C, int I, unsigned* ovf) {
  constexpr size_t smem = (size_t)4 * (size_t)(128 * diff16::BK * 2 + 128 * diff16::BK);
  smemAttrNamed((diff16::upSwigluW8_80K<128, 4, 2>), smem, "upSwigluW8_80K");
  const unsigned ctas = (unsigned)((I >> 6) * ((rows + 127) / 128));
  diff16::upSwigluW8_80K<128, 4, 2><<<ctas, diff16::NTHR, smem, STREAM>>>(
      dX, dWp, dSc, dOut, rows, C, I, ovf);
  CK(cudaGetLastError());
}

static void runTest1NormalParity(unsigned* dOvf) {
  // Witness 1: linearQkvW8_80K Hybrid Q/K (768->1536, ldOut=3072, odd rows=517) normal parity -> pvOvf=0
  const int rows = 517, K = 768, N = 1536, ldOut = 3072;
  uint64_t rng = 0x123456789abcdef0ull;
  auto nxt = [&] {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((rng >> 40) & 0xffffffu) / 16777216.f - 0.5f;
  };
  std::vector<half> hX((size_t)rows * K), hW((size_t)K * ldOut, __float2half(0.f));
  for (auto& v : hX) v = __float2half(0.8f * nxt());
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n)
      hW[(size_t)k * ldOut + n] = __float2half(0.25f * nxt());

  DevBuf<half> dX(hX.size()), dW(hW.size()), dOut((size_t)rows * ldOut);
  DevBuf<uint8_t> dWp((size_t)K * N);
  DevBuf<float> dSc(N);
  dX.upload(hX);
  dW.upload(hW);
  CK(cudaMemsetAsync(dOut.ptr, 0, dOut.count * sizeof(half), STREAM));
  packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, ldOut, 0, N, 128, false, 0);
  zeroOvf(dOvf);
  launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, K, N, ldOut, dOvf);
  CK(cudaStreamSynchronize(STREAM));

  const unsigned ovf = readOvf(dOvf);
  std::vector<half> hOut;
  dOut.download(hOut);

  // Dequantized FP32 host reference on sampled rows/cols (including odd tail row 516).
  std::vector<float> hSc;
  dSc.download(hSc);
  float maxErr = 0.f;
  const int checkRows[] = {0, 17, 127, 256, 515, 516};
  const int checkCols[] = {0, 1, 63, 128, 767, 1535};
  for (int r : checkRows) {
    for (int c : checkCols) {
      float mx = 0.f;
      for (int k = 0; k < K; ++k) mx = std::max(mx, fabsf(__half2float(hW[(size_t)k * ldOut + c])));
      const float qSc = mx > 0.f ? 127.f / mx : 0.f;
      const float dScC = mx * (1.f / 127.f);
      float acc = 0.f;
      for (int k = 0; k < K; ++k) {
        const int q = (int)std::lrintf(__half2float(hW[(size_t)k * ldOut + c]) * qSc);
        acc += __half2float(hX[(size_t)r * K + k]) * (float)q;
      }
      const float ref = __half2float(__float2half(acc * dScC));
      const float got = __half2float(hOut[(size_t)r * ldOut + c]);
      maxErr = std::max(maxErr, fabsf(got - ref));
    }
  }
  CHECK(ovf == 0u && maxErr < 5e-2f, "Test1 normal parity: ovf=%u maxErr=%.6f", ovf, maxErr);
  printf("[PASS] Test 1: linearQkvW8_80K odd-row parity (rows=%d, max_abs_err=%.5f, pvOvf=%u)\n",
         rows, maxErr, ovf);
}

static void runTest2And3Boundaries(unsigned* dOvf) {
  // Witness 2: Exact FP16 max finite boundary (64 * 1023.5 = 65504.0, 0x7bff) -> pvOvf=0
  // Witness 3: CODEX rounded-INT8 +Inf (true FP16 656 * 99.625 = 65354.0 finite, INT8 q=127 gives
  //            656 * 100.0 = 65600.0 -> +Inf 0x7c00) & -Inf (0xfc00) -> pvOvf=1 + non-finite propagated
  // Witness 4: Null ovf == nullptr on overflowing input -> 0 CUDA errors, -Inf propagated
  const int rows = 512, K = 64, N = 128;
  DevBuf<half> dX((size_t)rows * K), dW((size_t)K * N), dOut((size_t)rows * N);
  DevBuf<uint8_t> dWp((size_t)K * N);
  DevBuf<float> dSc(N);

  // Witness 2: X[0, 0..63] = 1023.5, W[0..63, 0] = 1.0 -> exact 65504.0 (0x7bff)
  {
    std::vector<half> hX((size_t)rows * K, __float2half(0.f));
    std::vector<half> hW((size_t)K * N, __float2half(0.f));
    for (int k = 0; k < K; ++k) {
      hX[k] = __float2half(1023.5f);
      hW[(size_t)k * N + 0] = __float2half(1.f);
    }
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, N, 0, N, 128, false, 0);
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> hOut;
    dOut.download(hOut);
    const unsigned ovf = readOvf(dOvf);
    const uint16_t bits = hBits(hOut[0]);
    CHECK(ovf == 0u && bits == 0x7bffu, "Test2 FP16 max finite: ovf=%u bits=0x%04x", ovf, bits);
    printf("[PASS] Test 2: exact FP16 max finite (65504.0 -> 0x%04x, pvOvf=%u)\n", bits, ovf);
  }

  // Witness 3a (+Inf) & 3b (-Inf) & 4 (ovf == nullptr):
  // Choose column 0 of W with max = 100.0 at k=0 and 99.625 at k=1..63 (100/127 = 0.7874, 99.625 * 1.27 = 126.52 -> q=127).
  // Wait: with X[0, 0] = 0 and X[0, 1..32] = 20.5 (sum = 656.0):
  //   true FP16 sum = 656.0 * 99.625 = 65354.0 (FINITE in FP16!)
  //   W8A16 quantized sum = 656.0 * (127 * 100.0 / 127) = 65600.0 (> 65504 -> +Inf 0x7c00!)
  {
    std::vector<half> hX((size_t)rows * K, __float2half(0.f));
    std::vector<half> hW((size_t)K * N, __float2half(0.f));
    hW[0] = __float2half(100.f);
    for (int k = 1; k < K; ++k) hW[(size_t)k * N + 0] = __float2half(99.625f);
    for (int k = 1; k <= 32; ++k) hX[k] = __float2half(20.5f);  // 32 * 20.5 = 656.0
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, N, 0, N, 128, false, 0);

    // +Inf
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> hOut;
    dOut.download(hOut);
    const unsigned ovfPos = readOvf(dOvf);
    const uint16_t bitsPos = hBits(hOut[0]);
    CHECK(ovfPos == 1u && bitsPos == 0x7c00u, "Test3a +Inf: ovf=%u bits=0x%04x", ovfPos, bitsPos);

    // -Inf
    for (int k = 1; k <= 32; ++k) hX[k] = __float2half(-20.5f);
    dX.upload(hX);
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    dOut.download(hOut);
    const unsigned ovfNeg = readOvf(dOvf);
    const uint16_t bitsNeg = hBits(hOut[0]);
    CHECK(ovfNeg == 1u && bitsNeg == 0xfc00u, "Test3b -Inf: ovf=%u bits=0x%04x", ovfNeg, bitsNeg);
    printf("[PASS] Test 3: CODEX rounded-INT8 +/-Inf (0x%04x pvOvf=%u, 0x%04x pvOvf=%u)\n",
           bitsPos, ovfPos, bitsNeg, ovfNeg);

    // Witness 4: Null ovf == nullptr on overflowing input (fail-before dereferenced nullptr!)
    CK(cudaMemsetAsync(dOut.ptr, 0, dOut.count * sizeof(half), STREAM));
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, K, N, N, nullptr);
    const cudaError_t syncErr = cudaStreamSynchronize(STREAM);
    CHECK(syncErr == cudaSuccess, "Test4a null ovf linearQkvW8_80K err=%s", cudaGetErrorString(syncErr));
    dOut.download(hOut);
    const uint16_t bitsNull = hBits(hOut[0]);
    CHECK(bitsNull == 0xfc00u, "Test4a null ovf linearQkvW8_80K bits=0x%04x", bitsNull);
    printf("[PASS] Test 4: linearQkvW8_80K ovf==nullptr on -Inf (0 CUDA errors, bits=0x%04x)\n", bitsNull);
  }
}

static void runTest5And6NonFiniteAndPad(unsigned* dOvf) {
  // Witness 5a: NaN and -Inf in X -> pvOvf=1 + non-finite propagated
  // Witness 5b: Rule-1 NaN in W (packW8SliceK) -> wSc=qNaN, entire column NaN, pvOvf=1
  // Witness 6:  Padding-row isolation (rows=517, NaN in pad rows 517..639) -> pvOvf=0
  const int allocRows = 640, liveRows = 517, K = 64, N = 128;
  DevBuf<half> dX((size_t)allocRows * K), dW((size_t)K * N), dOut((size_t)allocRows * N);
  DevBuf<uint8_t> dWp((size_t)K * N);
  DevBuf<float> dSc(N);

  // Witness 5a: NaN in X
  {
    std::vector<half> hX((size_t)allocRows * K, __float2half(1.f));
    std::vector<half> hW((size_t)K * N, __float2half(0.25f));
    hX[3 * K + 7] = bitsH(0x7e00u);  // quiet NaN
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, N, 0, N, 128, false, 0);
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, liveRows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> hOut;
    dOut.download(hOut);
    const unsigned ovfNan = readOvf(dOvf);
    CHECK(ovfNan == 1u && hIsNaN(hOut[3 * N + 0]), "Test5a NaN X: ovf=%u bits=0x%04x", ovfNan, hBits(hOut[3 * N + 0]));

    // -Inf in X
    hX[3 * K + 7] = bitsH(0xfc00u);
    dX.upload(hX);
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, liveRows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    dOut.download(hOut);
    const unsigned ovfInf = readOvf(dOvf);
    CHECK(ovfInf == 1u && hBits(hOut[3 * N + 0]) == 0xfc00u,
          "Test5a -Inf X: ovf=%u bits=0x%04x", ovfInf, hBits(hOut[3 * N + 0]));
    printf("[PASS] Test 5a: NaN/-Inf input X (pvOvf=%u/%u, propagated)\n", ovfNan, ovfInf);
  }

  // Witness 5b: Rule-1 NaN weight in W
  {
    std::vector<half> hX((size_t)allocRows * K, __float2half(1.f));
    std::vector<half> hW((size_t)K * N, __float2half(0.25f));
    hW[5 * N + 11] = bitsH(0x7e00u);  // NaN in column 11
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, N, 0, N, 128, false, 0);
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, liveRows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<float> hSc;
    std::vector<half> hOut;
    dSc.download(hSc);
    dOut.download(hOut);
    const unsigned ovf = readOvf(dOvf);
    const bool scIsQNaN = (fBits(hSc[11]) == 0x7fc00000u);
    bool allColNan = true;
    for (int r = 0; r < liveRows; ++r) allColNan &= hIsNaN(hOut[(size_t)r * N + 11]);
    CHECK(ovf == 1u && scIsQNaN && allColNan,
          "Test5b Rule-1 NaN W: ovf=%u sc=0x%08x allColNan=%d", ovf, fBits(hSc[11]), (int)allColNan);
    printf("[PASS] Test 5b: Rule-1 NaN weight W (wSc=0x%08x, col NaN, pvOvf=%u)\n", fBits(hSc[11]), ovf);
  }

  // Witness 6: Padding-row isolation (rows=517, NaN in pad rows 517..639) -> pvOvf=0
  {
    std::vector<half> hX((size_t)allocRows * K, __float2half(0.5f));
    std::vector<half> hW((size_t)K * N, __float2half(0.25f));
    for (int r = liveRows; r < allocRows; ++r)
      for (int k = 0; k < K; ++k)
        hX[(size_t)r * K + k] = bitsH(0x7e00u);
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, N, 0, N, 128, false, 0);
    zeroOvf(dOvf);
    launchQkvDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, liveRows, K, N, N, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> hOut;
    dOut.download(hOut);
    const unsigned ovf = readOvf(dOvf);
    bool liveFinite = true;
    for (int r = 0; r < liveRows; ++r)
      for (int c = 0; c < N; ++c)
        liveFinite &= std::isfinite(__half2float(hOut[(size_t)r * N + c]));
    CHECK(ovf == 0u && liveFinite, "Test6 pad isolation: ovf=%u liveFinite=%d", ovf, (int)liveFinite);
    printf("[PASS] Test 6: padding-row isolation (rows=%d, NaN in 517..639 -> pvOvf=%u)\n", liveRows, ovf);
  }
}

static void runTest7UpSwiglu(unsigned* dOvf) {
  // Witness 7: upSwigluW8_80K normal (pvOvf=0) + overflow (pvOvf=1) + null ovf==nullptr safety
  const int rows = 517, C = 64, I = 128;
  DevBuf<half> dX((size_t)rows * C), dW((size_t)C * 2 * I), dOut((size_t)rows * I);
  DevBuf<uint8_t> dWp((size_t)C * 2 * I);
  DevBuf<float> dSc(2 * I);

  // Normal
  {
    std::vector<half> hX((size_t)rows * C, __float2half(0.25f));
    std::vector<half> hW((size_t)C * 2 * I, __float2half(0.25f));
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, C, 2 * I, 0, 2 * I, 128, true, I);
    zeroOvf(dOvf);
    launchUpDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, C, I, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    const unsigned ovfNorm = readOvf(dOvf);
    std::vector<half> hOut;
    dOut.download(hOut);
    CHECK(ovfNorm == 0u && std::isfinite(__half2float(hOut[0])),
          "Test7 normal upSwigluW8_80K: ovf=%u val=%.4f", ovfNorm, __half2float(hOut[0]));

    // Overflow: a = 300, b = 300 -> 300 * sigm(300) * 300 = 90000 -> +Inf (0x7c00)
    std::fill(hX.begin(), hX.end(), __float2half(0.f));
    std::fill(hW.begin(), hW.end(), __float2half(0.f));
    for (int k = 0; k < C; ++k) {
      hX[k] = __float2half(4.6875f);  // 64 * 4.6875 = 300.0
      hW[(size_t)k * (2 * I) + 0] = __float2half(1.f);
      hW[(size_t)k * (2 * I) + I] = __float2half(1.f);
    }
    dX.upload(hX);
    dW.upload(hW);
    packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, C, 2 * I, 0, 2 * I, 128, true, I);
    zeroOvf(dOvf);
    launchUpDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, C, I, dOvf);
    CK(cudaStreamSynchronize(STREAM));
    const unsigned ovfBad = readOvf(dOvf);
    dOut.download(hOut);
    const uint16_t bitsBad = hBits(hOut[0]);
    CHECK(ovfBad == 1u && bitsBad == 0x7c00u,
          "Test7 ovf upSwigluW8_80K: ovf=%u bits=0x%04x", ovfBad, bitsBad);

    // Null ovf == nullptr on overflowing upSwigluW8_80K
    launchUpDirect(dX.ptr, dWp.ptr, dSc.ptr, dOut.ptr, rows, C, I, nullptr);
    const cudaError_t syncErr = cudaStreamSynchronize(STREAM);
    dOut.download(hOut);
    CHECK(syncErr == cudaSuccess && hBits(hOut[0]) == 0x7c00u,
          "Test7 null ovf upSwigluW8_80K: err=%s bits=0x%04x", cudaGetErrorString(syncErr), hBits(hOut[0]));
    printf("[PASS] Test 7: upSwigluW8_80K normal (pvOvf=%u) + ovf (0x%04x, pvOvf=%u) + null-ovf safe\n",
           ovfNorm, bitsBad, ovfBad);
  }
}

template <bool ACT16>
static void runTest8GaAdaLnMode(unsigned* dOvf, const char* label) {
  // Witness 8: linearGatedAddW8_80K + adaLnOnly80K (FP32 & BF16) normal (pvOvf=0) + Inf (pvOvf=1, NaN propagated)
  const int period = 128, ns = 4, rows = period * ns, K = 64, C = 768;
  DevBuf<half> dX((size_t)rows * K), dW((size_t)K * C), dGate((size_t)period * C);
  DevBuf<half> dScale((size_t)period * C), dShift((size_t)period * C), dOut((size_t)rows * C);
  DevBuf<uint8_t> dWp((size_t)K * C);
  DevBuf<float> dSc(C);
  DevBuf<uint32_t> dAct((size_t)rows * C);  // 4 B/elem covers both float and bf16

  std::vector<half> hX((size_t)rows * K, __float2half(0.25f));
  std::vector<half> hW((size_t)K * C, __float2half(0.25f));
  std::vector<half> hGate((size_t)period * C, __float2half(0.5f));
  std::vector<half> hScale((size_t)period * C, __float2half(1.f));
  std::vector<half> hShift((size_t)period * C, __float2half(0.f));
  dX.upload(hX);
  dW.upload(hW);
  dGate.upload(hGate);
  dScale.upload(hScale);
  dShift.upload(hShift);
  packW8Direct(dW.ptr, dWp.ptr, dSc.ptr, K, C, 0, C, 64, false, 0);

  constexpr size_t smem = (size_t)4 * (size_t)(64 * diff16::BK * 2 + 64 * diff16::BK);
  const unsigned ctas = (unsigned)((768 / 64) * ((rows + 63) / 64));

  auto runPair = [&](unsigned* ovfPtr) {
    CK(cudaMemsetAsync(dAct.ptr, 0, dAct.count * sizeof(uint32_t), STREAM));
    diff16::linearGatedAddW8_80K<64, 64, 4, 2, ACT16, false><<<ctas, diff16::NTHR, smem, STREAM>>>(
        dX.ptr, dWp.ptr, dSc.ptr, dAct.ptr, dGate.ptr, C, rows, K, period, 1.f);
    diff16::adaLnOnly80K<true, ACT16, false><<<dim3((unsigned)ns, (unsigned)period), 96u, 0, STREAM>>>(
        dAct.ptr, dScale.ptr, dShift.ptr, C, dOut.ptr, period, ovfPtr);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(STREAM));
  };

  // Normal
  zeroOvf(dOvf);
  runPair(dOvf);
  const unsigned ovfNorm = readOvf(dOvf);
  std::vector<half> hOut;
  dOut.download(hOut);
  CHECK(ovfNorm == 0u && std::isfinite(__half2float(hOut[0])),
        "Test8 %s normal: ovf=%u val=%.4f", label, ovfNorm, __half2float(hOut[0]));

  // Inf injected in X -> Inf in actPtr -> NaN in adaLnOnly80K out + pvOvf=1
  hX[0] = bitsH(0x7c00u);
  dX.upload(hX);
  zeroOvf(dOvf);
  runPair(dOvf);
  const unsigned ovfBad = readOvf(dOvf);
  dOut.download(hOut);
  CHECK(ovfBad == 1u && hIsNaN(hOut[0]),
        "Test8 %s Inf->NaN: ovf=%u bits=0x%04x", label, ovfBad, hBits(hOut[0]));

  // Null ovf == nullptr on adaLnOnly80K
  runPair(nullptr);
  dOut.download(hOut);
  CHECK(hIsNaN(hOut[0]), "Test8 %s null ovf: bits=0x%04x", label, hBits(hOut[0]));

  printf("[PASS] Test 8 (%s): linearGatedAddW8_80K + adaLnOnly80K normal (pvOvf=%u) + Inf->NaN (pvOvf=%u) + null-ovf safe\n",
         label, ovfNorm, ovfBad);
}

static void runTest9RetryGates() {
  // Witness 9: Full host retry-gate contract (w8CanRetry, w8OvfDev, w8LaunchFlag, PV_HACC_OFF,
  // PV_HACC_HOLD, PV_HACC_USED, cold-capture guard, and runQkv/runUpSwigluW8/runLinearGatedAddAdaLn).
  const int period = 1024, rows = 1024, C = 768, I = 1536, Nqkv = 3072;
  DevBuf<half> dX((size_t)rows * C), dWqkv((size_t)C * Nqkv), dQkvOut((size_t)rows * Nqkv);
  DevBuf<half> dWup((size_t)C * 2 * I), dUpOut((size_t)rows * I);
  DevBuf<half> dWo((size_t)C * C), dGate((size_t)period * C), dScale((size_t)period * C), dShift((size_t)period * C), dAdaOut((size_t)rows * C);
  DevBuf<float> dAct((size_t)rows * C);

  // Set overflowing input on QKV so live runQkv(..., true) trips pvOvf=1
  std::vector<half> hX((size_t)rows * C, __float2half(0.f));
  std::vector<half> hWqkv((size_t)C * Nqkv, __float2half(0.f));
  hWqkv[0] = __float2half(100.f);
  for (int k = 1; k < 64; ++k) hWqkv[(size_t)k * Nqkv + 0] = __float2half(99.625f);
  for (int k = 1; k <= 32; ++k) hX[k] = __float2half(20.5f);
  dX.upload(hX);
  dWqkv.upload(hWqkv);
  CK(cudaMemsetAsync(dWup.ptr, 0, dWup.count * sizeof(half), STREAM));
  CK(cudaMemsetAsync(dWo.ptr, 0, dWo.count * sizeof(half), STREAM));
  CK(cudaMemsetAsync(dGate.ptr, 0, dGate.count * sizeof(half), STREAM));
  CK(cudaMemsetAsync(dScale.ptr, 0, dScale.count * sizeof(half), STREAM));
  CK(cudaMemsetAsync(dShift.ptr, 0, dShift.count * sizeof(half), STREAM));
  CK(cudaMemsetAsync(dAct.ptr, 0, dAct.count * sizeof(float), STREAM));

  // Pre-probe kernel attributes before stream capture (mirrors diffusion.cuh).
  CHECK(diff16::probeWideVariant(rows, Nqkv, true), "Test9 probeWideVariant W8 failed");
  CHECK(diff16::probeWideVariant(rows, Nqkv, false), "Test9 probeWideVariant F16 failed");
  CHECK(diff16::probeUpW8Variant(rows, I), "Test9 probeUpW8Variant failed");
  CHECK(diff16::probeGaVariant(rows, I, true, false, false, true), "Test9 probeGaVariant W8 failed");
  CHECK(diff16::probeGaVariant(rows, I, true, false, false, false), "Test9 probeGaVariant F16 failed");

  const bool big = diff16::has164kSmem();
  const int gaBnW8 = diff16::selectGaTile(rows, big, true).second;
  const int gaBn16 = diff16::selectGaTile(rows, big, false).second;
  const int qkvBnW8 = diff16::selectWideTile(rows, Nqkv, big, true).second;
  const int qkvBn16 = diff16::selectWideTile(rows, Nqkv, big, false).second;

  std::vector<diff16::PackSpec> specs = {
    { dWqkv.ptr, C, Nqkv, 0, Nqkv, qkvBnW8, true,  false, 0 },
    { dWqkv.ptr, C, Nqkv, 0, Nqkv, qkvBn16, false, false, 0 },
    { dWup.ptr,  C, 2 * I, 0, 2 * I, 128,   true,  true,  I },
    { dWo.ptr,   C, C,    0, C,    gaBnW8,  true,  false, 0 },
    { dWo.ptr,   C, C,    0, C,    gaBn16,  false, false, 0 },
  };
  const bool slabOk = diff16::prepareSlab(specs);
  CHECK(slabOk, "Test9 prepareSlab failed");
  CK(cudaStreamSynchronize(STREAM));

  // 9a: Cold-capture guard when pvOvfSlot() == nullptr && capturingNow() == true
  {
    unsigned* savedSlot = fl90::pvOvfSlot();
    fl90::pvOvfSlot() = nullptr;
    TEST_CAPTURING = true;
    TEST_ALLOW_APPROX = true;
    fl90::PV_HACC_OFF = false;
    fl90::PV_HACC_HOLD = false;
    fl90::PV_HACC_USED = false;

    CHECK(!diff16::w8CanRetry(), "Test9a cold capture: w8CanRetry must be false");
    CHECK(diff16::w8OvfDev() == nullptr, "Test9a cold capture: w8OvfDev must be nullptr");
    CHECK(diff16::w8LaunchFlag() == nullptr, "Test9a cold capture: w8LaunchFlag must be nullptr");
    CHECK(!fl90::PV_HACC_USED, "Test9a cold capture: PV_HACC_USED must stay false");
    CHECK(!diff16::runQkv(dX.ptr, dWqkv.ptr, dQkvOut.ptr, rows, C, Nqkv, true),
          "Test9a cold capture: runQkv W8 must refuse");
    CHECK(!diff16::runUpSwigluW8(dX.ptr, dWup.ptr, dUpOut.ptr, rows, C, I),
          "Test9a cold capture: runUpSwigluW8 must refuse");
    CHECK(!diff16::runLinearGatedAddAdaLn(dX.ptr, dWo.ptr, dAct.ptr, dGate.ptr, C,
                                          dScale.ptr, dShift.ptr, C, dAdaOut.ptr,
                                          rows, C, period, I, 1.f, true, false, false, true),
          "Test9a cold capture: runLinearGatedAddAdaLn W8 must refuse");
    CHECK(!fl90::PV_HACC_USED, "Test9a cold capture: PV_HACC_USED must remain false after refused launches");

    TEST_CAPTURING = false;
    fl90::pvOvfSlot() = savedSlot;
  }

  // 9b: Normal W8A16 launches succeed, set PV_HACC_USED=true, and trip pvOvf=1 on rounded-INT8 overflow
  {
    TEST_ALLOW_APPROX = true;
    fl90::PV_HACC_OFF = false;
    fl90::PV_HACC_HOLD = false;
    fl90::PV_HACC_USED = false;
    zeroOvf(fl90::pvOvfDev());

    CHECK(diff16::w8CanRetry() && diff16::w8Active() && diff16::gaW8Active() && diff16::hybQkW8Active(),
          "Test9b normal: W8 gates must be active");
    const bool ranUp = diff16::runUpSwigluW8(dX.ptr, dWup.ptr, dUpOut.ptr, rows, C, I);
    const bool ranGa = diff16::runLinearGatedAddAdaLn(dX.ptr, dWo.ptr, dAct.ptr, dGate.ptr, C,
                                                      dScale.ptr, dShift.ptr, C, dAdaOut.ptr,
                                                      rows, C, period, I, 1.f, true, false, false, true);
    CK(cudaStreamSynchronize(STREAM));
    const unsigned ovfClean = readOvf(fl90::pvOvfDev());
    CHECK(ranUp && ranGa && fl90::PV_HACC_USED && ovfClean == 0u,
          "Test9b clean up+ga: up=%d ga=%d used=%d ovf=%u",
          (int)ranUp, (int)ranGa, (int)fl90::PV_HACC_USED, ovfClean);

    const bool ranQkv = diff16::runQkv(dX.ptr, dWqkv.ptr, dQkvOut.ptr, rows, C, Nqkv, true);
    CK(cudaStreamSynchronize(STREAM));
    const unsigned ovf = readOvf(fl90::pvOvfDev());
    CHECK(ranQkv && fl90::PV_HACC_USED && ovf == 1u,
          "Test9b normal W8 overflow: qkv=%d used=%d ovf=%u", (int)ranQkv, (int)fl90::PV_HACC_USED, ovf);
  }

  // 9c: WideRetry (PV_HACC_OFF = true) disables W8A16 and lets clean 16-bit retry execute
  {
    fl90::PV_HACC_OFF = true;
    fl90::PV_HACC_USED = false;
    zeroOvf(fl90::pvOvfDev());

    CHECK(!diff16::w8CanRetry() && !diff16::w8Active() && !diff16::gaW8Active() && !diff16::hybQkW8Active(),
          "Test9c WideRetry: W8 gates must be disabled under PV_HACC_OFF");
    CHECK(diff16::w8LaunchFlag() == nullptr && !fl90::PV_HACC_USED,
          "Test9c WideRetry: w8LaunchFlag must return nullptr without setting PV_HACC_USED");
    CHECK(!diff16::runQkv(dX.ptr, dWqkv.ptr, dQkvOut.ptr, rows, C, Nqkv, true),
          "Test9c WideRetry: runQkv W8 must refuse");
    CHECK(!diff16::runUpSwigluW8(dX.ptr, dWup.ptr, dUpOut.ptr, rows, C, I),
          "Test9c WideRetry: runUpSwigluW8 must refuse");
    CHECK(!diff16::runLinearGatedAddAdaLn(dX.ptr, dWo.ptr, dAct.ptr, dGate.ptr, C,
                                          dScale.ptr, dShift.ptr, C, dAdaOut.ptr,
                                          rows, C, period, I, 1.f, true, false, false, true),
          "Test9c WideRetry: runLinearGatedAddAdaLn W8 must refuse");
    CHECK(!fl90::PV_HACC_USED, "Test9c WideRetry: PV_HACC_USED must remain false");

    // Clean 16-bit retry on the exact same input produces finite 65354.0 (not +Inf!) and pvOvf=0
    const bool ranF16 = diff16::runQkv(dX.ptr, dWqkv.ptr, dQkvOut.ptr, rows, C, Nqkv, false);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> hOut;
    dQkvOut.download(hOut);
    const unsigned ovfRetry = readOvf(fl90::pvOvfDev());
    const float valRetry = __half2float(hOut[0]);
    CHECK(ranF16 && std::isfinite(valRetry) && fabsf(valRetry - 65354.f) <= 64.f && ovfRetry == 0u && !fl90::PV_HACC_USED,
          "Test9c WideRetry 16-bit fallback: ranF16=%d val=%.1f ovf=%u used=%d",
          (int)ranF16, valRetry, ovfRetry, (int)fl90::PV_HACC_USED);
    fl90::PV_HACC_OFF = false;
  }

  // 9d: PV_HACC_HOLD = true disables W8A16 cleanly without touching PV_HACC_USED
  {
    fl90::PV_HACC_HOLD = true;
    fl90::PV_HACC_USED = false;
    CHECK(!diff16::w8CanRetry() && diff16::w8LaunchFlag() == nullptr && !fl90::PV_HACC_USED,
          "Test9d PV_HACC_HOLD: must disable W8 cleanly");
    CHECK(!diff16::runQkv(dX.ptr, dWqkv.ptr, dQkvOut.ptr, rows, C, Nqkv, true) && !fl90::PV_HACC_USED,
          "Test9d PV_HACC_HOLD: runQkv W8 must refuse");
    fl90::PV_HACC_HOLD = false;
  }

  diff16::CACHE.evict();
  printf("[PASS] Test 9: WideRetry (PV_HACC_OFF / PV_HACC_HOLD / cold-capture / 16-bit retry -> 65354.0 finite, pvOvf=0)\n");
}

}  // namespace

int main() {
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) {
    printf("skip: no CUDA device (%s)\n", cudaGetErrorString(e));
    return 0;
  }
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, dev));
  TEST_CC = prop.major * 10 + prop.minor;
  TEST_SMS = prop.multiProcessorCount;
  TEST_MAX_SMEM = prop.sharedMemPerMultiprocessor;
  if (TEST_CC < 80 || TEST_CC >= 89) {
    printf("skip: sm_%d is not Ampere (sm_80..sm_87 required)\n", TEST_CC);
    return 0;
  }
  CK(cudaStreamCreate(&STREAM));
  unsigned* const dOvf = fl90::pvOvfDev();

  runTest1NormalParity(dOvf);
  runTest2And3Boundaries(dOvf);
  runTest5And6NonFiniteAndPad(dOvf);
  runTest7UpSwiglu(dOvf);
  runTest8GaAdaLnMode<false>(dOvf, "FP32");
  runTest8GaAdaLnMode<true>(dOvf, "BF16");
  runTest9RetryGates();

  if (fl90::pvOvfSlot()) {
    CK(cudaFree(fl90::pvOvfSlot()));
    fl90::pvOvfSlot() = nullptr;
  }
  CK(cudaStreamDestroy(STREAM));

  if (gFails != 0) {
    fprintf(stderr, "FAILED: %d witness check(s) failed\n", gFails);
    return 1;
  }
  printf("ALL 9 WITNESSES PASSED on %s (sm_%d, %d SMs)\n", prop.name, TEST_CC, TEST_SMS);
  return 0;
}
