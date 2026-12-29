// g++ -O2 -std=c++20 -Wall -Wextra -D_USE_MATH_DEFINES -D_GLIBCXX_DEBUG -pthread -I. tests/serve_safety_test.cpp -o serve_safety_test && ./serve_safety_test
// Pure-host regression test for --serve cross-job safety:
//  1. af3/src/side_stream.h: partial-resource cleanup on failure, lfFailJob vs cold lfExit,
//     STREAM/H restoration in Side::join() and ~Side() during stack unwinding, and LF_TLS isolation.
//  2. ef2/src/trunk.cuh (LF_EF2_BONDS_ONLY): buildBonds() validation before freeing prior pointers,
//     pointer/BONDS nulling after cudaFree, and OOM cleanup without double-free or leaks.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define LF_TLS thread_local

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

// ------------------------------------------------ lightweight CUDA/cuBLAS fault-injection stubs
enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInvalidDevicePointer = 17,
  cudaErrorUnknown = 999,
};
enum cublasStatus_t {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_STATUS_ALLOC_FAILED = 3,
  CUBLAS_STATUS_EXECUTION_FAILED = 13,
};
enum cublasMath_t {
  CUBLAS_DEFAULT_MATH = 0,
  CUBLAS_TF32_TENSOR_OP_MATH = 3,
};
enum cudaStreamCaptureStatus {
  cudaStreamCaptureStatusNone = 0,
  cudaStreamCaptureStatusActive = 1,
};
enum cudaMemcpyKind {
  cudaMemcpyHostToDevice = 1,
};
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDisableTiming = 2;

struct FakeStream { int id; };
struct FakeCublas { int id; FakeStream* stream; void* ws; size_t wsBytes; cublasMath_t math; };
struct FakeEvent { int id; };
using cudaStream_t = FakeStream*;
using cublasHandle_t = FakeCublas*;
using cudaEvent_t = FakeEvent*;

struct StubState {
  std::mutex mu;
  int nextId = 1;
  std::set<cudaStream_t> liveStreams;
  std::set<cublasHandle_t> liveHandles;
  std::set<cudaEvent_t> liveEvents;
  std::map<void*, std::unique_ptr<std::vector<unsigned char>>> liveAllocs;
  std::set<void*> freedAllocs;
  int doubleFrees = 0;
  int destroyOrderViolations = 0;
  int oomReports = 0;

  bool failStreamCreate = false;
  bool failCublasCreate = false;
  bool failCublasSetStream = false;
  int failMallocAt = 0;       // 1-indexed countdown; 0 = disabled
  bool failCublasSetWorkspace = false;
  int failEventCreateAt = 0;  // 1-indexed countdown; 0 = disabled
  bool failStreamWaitEvent = false;
  bool failEventRecord = false;
  bool capturing = false;
  bool failCaptureQuery = false;

  void resetFaults() {
    std::lock_guard<std::mutex> g(mu);
    failStreamCreate = false;
    failCublasCreate = false;
    failCublasSetStream = false;
    failMallocAt = 0;
    failCublasSetWorkspace = false;
    failEventCreateAt = 0;
    failStreamWaitEvent = false;
    failEventRecord = false;
    capturing = false;
    failCaptureQuery = false;
  }
};
static StubState STUB;
static thread_local cudaError_t STUB_LAST_ERROR = cudaSuccess;

inline const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidDevicePointer: return "invalid device pointer";
    default: return "unknown error";
  }
}
inline cudaError_t cudaGetLastError() {
  cudaError_t e = STUB_LAST_ERROR;
  STUB_LAST_ERROR = cudaSuccess;
  return e;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failCaptureQuery) return cudaErrorUnknown;
  *st = STUB.capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failStreamCreate) { STUB_LAST_ERROR = cudaErrorUnknown; return cudaErrorUnknown; }
  auto* p = new FakeStream{STUB.nextId++};
  STUB.liveStreams.insert(p);
  *s = p;
  return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (!s) return cudaSuccess;
  if (!STUB.liveStreams.erase(s)) { ++STUB.doubleFrees; STUB_LAST_ERROR = cudaErrorInvalidDevicePointer; return cudaErrorInvalidDevicePointer; }
  delete s;
  return cudaSuccess;
}
static thread_local cudaStream_t lastSync = nullptr;
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { lastSync = s; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failEventCreateAt > 0 && --STUB.failEventCreateAt == 0) {
    STUB_LAST_ERROR = cudaErrorUnknown;
    return cudaErrorUnknown;
  }
  auto* p = new FakeEvent{STUB.nextId++};
  STUB.liveEvents.insert(p);
  *e = p;
  return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (!e) return cudaSuccess;
  if (!STUB.liveEvents.erase(e)) { ++STUB.doubleFrees; STUB_LAST_ERROR = cudaErrorInvalidDevicePointer; return cudaErrorInvalidDevicePointer; }
  delete e;
  return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failEventRecord) { STUB_LAST_ERROR = cudaErrorUnknown; return cudaErrorUnknown; }
  return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failStreamWaitEvent) { STUB_LAST_ERROR = cudaErrorUnknown; return cudaErrorUnknown; }
  return cudaSuccess;
}
inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failCublasCreate) return CUBLAS_STATUS_ALLOC_FAILED;
  auto* p = new FakeCublas{STUB.nextId++, nullptr, nullptr, 0, CUBLAS_DEFAULT_MATH};
  STUB.liveHandles.insert(p);
  *h = p;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t h) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (!h) return CUBLAS_STATUS_SUCCESS;
  if (!STUB.liveHandles.erase(h)) { ++STUB.doubleFrees; return CUBLAS_STATUS_EXECUTION_FAILED; }
  delete h;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failCublasSetStream) return CUBLAS_STATUS_EXECUTION_FAILED;
  h->stream = s;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t* mode) {
  if (!h) return CUBLAS_STATUS_EXECUTION_FAILED;
  *mode = h->math;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetMathMode(cublasHandle_t h, cublasMath_t mode) {
  if (!h) return CUBLAS_STATUS_EXECUTION_FAILED;
  h->math = mode;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t h, void* ws, size_t bytes) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failCublasSetWorkspace) return CUBLAS_STATUS_ALLOC_FAILED;
  h->ws = ws;
  h->wsBytes = bytes;
  return CUBLAS_STATUS_SUCCESS;
}
inline cudaError_t cudaMalloc(void** p, size_t bytes) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (STUB.failMallocAt > 0 && --STUB.failMallocAt == 0) {
    STUB_LAST_ERROR = cudaErrorMemoryAllocation;
    return cudaErrorMemoryAllocation;
  }
  const size_t allocBytes = bytes > 0 ? (bytes > (1u << 20) ? 16u : bytes) : 1u;
  auto buf = std::make_unique<std::vector<unsigned char>>(allocBytes, 0);
  void* key = buf->data();
  STUB.liveAllocs.emplace(key, std::move(buf));
  STUB.freedAllocs.erase(key);
  *p = key;
  return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
  std::lock_guard<std::mutex> g(STUB.mu);
  if (!p) return cudaSuccess;
  for (cublasHandle_t h : STUB.liveHandles) {
    if (h->ws == p) ++STUB.destroyOrderViolations;  // workspace freed while a live cuBLAS handle still references it
  }
  auto it = STUB.liveAllocs.find(p);
  if (it == STUB.liveAllocs.end()) {
    ++STUB.doubleFrees;
    STUB_LAST_ERROR = cudaErrorInvalidDevicePointer;
    return cudaErrorInvalidDevicePointer;
  }
  STUB.liveAllocs.erase(it);
  STUB.freedAllocs.insert(p);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
  std::lock_guard<std::mutex> g(STUB.mu);
  auto it = STUB.liveAllocs.find(dst);
  if (it == STUB.liveAllocs.end() || bytes > it->second->size()) {
    STUB_LAST_ERROR = cudaErrorInvalidDevicePointer;
    return cudaErrorInvalidDevicePointer;
  }
  std::memcpy(it->second->data(), src, bytes);
  return cudaSuccess;
}
template <class P> inline cudaError_t keptMalloc(P** p, size_t bytes) {
  void* raw = nullptr;
  cudaError_t e = cudaMalloc(&raw, bytes);
  if (e == cudaSuccess) *p = static_cast<P*>(raw);
  return e;
}
inline void scratchReportOOM(const char*, size_t) {
  std::lock_guard<std::mutex> g(STUB.mu);
  ++STUB.oomReports;
}

// ------------------------------------------------ minimal common.cuh runtime surface
struct SimulatedExit { int code; };
namespace lfdone {
inline LF_TLS std::string path;
inline thread_local bool failThrows = false;
}
[[noreturn]] inline void lfExit(int code) { throw SimulatedExit{code}; }
struct JobFailure : std::runtime_error {
  int code;
  JobFailure(const std::string& msg, int c = 1) : std::runtime_error(msg), code(c) {}
};
[[noreturn]] inline void lfFailJob(const std::string& msg, int code = 1) {
  if (lfdone::failThrows || !lfdone::path.empty()) throw JobFailure(msg, code);
  lfExit(code);
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) lfExit(1); } while (0)

inline LF_TLS cublasHandle_t H = nullptr;
inline LF_TLS cudaStream_t STREAM = nullptr;

struct MockModel {
  std::map<std::string, std::vector<float>> tensors;
  bool has(const std::string& k) const { return tensors.count(k) > 0; }
  size_t len(const std::string& k) const {
    auto it = tensors.find(k);
    if (it == tensors.end()) lfFailJob("model has no " + k);
    return it->second.size();
  }
  const float* f(const std::string& k) const {
    auto it = tensors.find(k);
    if (it == tensors.end()) lfFailJob("model has no " + k);
    return it->second.data();
  }
};
static MockModel M;

// Include the real production headers under test.
#include "af3/src/side_stream.h"
#define LF_EF2_BONDS_ONLY
#include "ef2/src/trunk.cuh"

static int testSideStreamFailures() {
  lfdone::path = "job.done";
  FakeStream mainS{1000};
  FakeCublas mainH{1001, &mainS, nullptr, 0, CUBLAS_TF32_TENSOR_OP_MATH};
  STREAM = &mainS;
  H = &mainH;

  // Test every single failure point inside sideStream(): must throw JobFailure,
  // leak zero resources, reset SIDE_STREAM + SIDE_READY, and clear sticky CUDA errors.
  for (int mode = 0; mode < 9; ++mode) {
    STUB.resetFaults();
    STUB_LAST_ERROR = cudaSuccess;
    SIDE_READY = true;
    switch (mode) {
      case 0: STUB.failStreamCreate = true; break;
      case 1: STUB.failCublasCreate = true; break;
      case 2: STUB.failCublasSetStream = true; break;
      case 3: STUB.failMallocAt = 1; break;
      case 4: STUB.failCublasSetWorkspace = true; break;
      case 5: STUB.failEventCreateAt = 1; break;
      case 6: STUB.failEventCreateAt = 2; break;
      case 7: STUB.failEventCreateAt = 3; break;
      case 8: STUB.failEventCreateAt = 4; break;
    }
    bool caughtJob = false;
    try {
      (void)sideStream();
    } catch (const JobFailure&) {
      caughtJob = true;
    }
    CHECK(caughtJob);
    CHECK(SIDE_STREAM.s == nullptr && SIDE_STREAM.h == nullptr && SIDE_STREAM.ws == nullptr);
    for (auto e : SIDE_STREAM.ev) CHECK(e == nullptr);
    CHECK(!SIDE_READY);
    CHECK(STUB.liveStreams.empty());
    CHECK(STUB.liveHandles.empty());
    CHECK(STUB.liveEvents.empty());
    CHECK(STUB.liveAllocs.empty());
    CHECK(STUB.doubleFrees == 0);
    CHECK(STUB.destroyOrderViolations == 0);
    CHECK(STUB_LAST_ERROR == cudaSuccess);
  }

  // Subsequent job succeeds cleanly.
  STUB.resetFaults();
  SideStream& ss = sideStream();
  CHECK(ss.s != nullptr && ss.h != nullptr && ss.ws != nullptr);
  CHECK(ss.h->math == CUBLAS_TF32_TENSOR_OP_MATH);
  for (auto e : ss.ev) CHECK(e != nullptr);
  CHECK(STUB.liveStreams.size() == 1 && STUB.liveHandles.size() == 1);
  CHECK(STUB.liveEvents.size() == 4 && STUB.liveAllocs.size() == 1);

  // Side ctor failure on cudaStreamWaitEvent leaves STREAM/H untouched.
  lastSync = nullptr;
  STUB.failStreamWaitEvent = true;
  bool caughtWait = false;
  try {
    Side side(ss.ev[0], ss.ev[1]);
  } catch (const JobFailure& e) {
    caughtWait = std::string(e.what()) == "second stream: wait";
  }
  CHECK(caughtWait);
  CHECK(STREAM == &mainS && H == &mainH);
  CHECK(STUB_LAST_ERROR == cudaSuccess);
  STUB.resetFaults();

  // Side::join() failure on cudaEventRecord restores STREAM/H BEFORE throwing JobFailure.
  {
    bool caughtRec = false;
    try {
      Side side(ss.ev[0], ss.ev[1]);
      CHECK(STREAM == ss.s && H == ss.h);
      STUB.failEventRecord = true;
      side.join(true);
    } catch (const JobFailure& e) {
      caughtRec = std::string(e.what()) == "second stream: record";
    }
    CHECK(caughtRec);
    CHECK(lastSync == ss.s);
    lastSync = nullptr;
    CHECK(STREAM == &mainS && H == &mainH);
    CHECK(STUB_LAST_ERROR == cudaSuccess);
    STUB.resetFaults();
  }

  // Side::join() failure on cudaStreamWaitEvent restores STREAM/H and throws JobFailure.
  {
    bool caughtJoin = false;
    try {
      Side side(ss.ev[0], ss.ev[1]);
      CHECK(STREAM == ss.s && H == ss.h);
      STUB.failStreamWaitEvent = true;
      side.join(true);
    } catch (const JobFailure& e) {
      caughtJoin = std::string(e.what()) == "second stream: join";
    }
    CHECK(caughtJoin);
    CHECK(lastSync == ss.s);
    lastSync = nullptr;
    CHECK(STREAM == &mainS && H == &mainH);
    CHECK(STUB_LAST_ERROR == cudaSuccess);
    STUB.resetFaults();
  }

  // ~Side() during stack unwinding must restore STREAM/H and NEVER throw or terminate,
  // even when cudaEventRecord also fails during unwinding.
  {
    bool caughtInner = false;
    try {
      Side side(ss.ev[0], ss.ev[1]);
      CHECK(STREAM == ss.s && H == ss.h);
      STUB.failEventRecord = true;
      lfFailJob("inner job failure");
    } catch (const JobFailure& e) {
      caughtInner = std::string(e.what()) == "inner job failure";
    }
    CHECK(caughtInner);
    CHECK(lastSync == ss.s);
    lastSync = nullptr;
    CHECK(STREAM == &mainS && H == &mainH);
    CHECK(STUB_LAST_ERROR == cudaSuccess);
    STUB.resetFaults();
  }

  // Failure with an active or unqueryable capture must never become a
  // recoverable exception or a stream synchronization during recording.
  for (int mode = 0; mode < 3; ++mode) {
    STUB.capturing = (mode != 1);
    STUB.failCaptureQuery = (mode == 1);
    bool fatal = false;
    try {
      if (mode == 0) lfFailStreamJob("missing key during capture");
      Side side(ss.ev[0], ss.ev[1]);
      STUB.failEventRecord = true;
      side.join(false);
    } catch (const SimulatedExit& e) {
      fatal = e.code == 1;
    }
    CHECK(fatal);
    CHECK(STREAM == &mainS && H == &mainH && !lastSync);
    STUB.resetFaults();
  }

  sideStreamGiveBack();
  CHECK(STUB.liveStreams.empty() && STUB.liveHandles.empty() && STUB.liveEvents.empty() && STUB.liveAllocs.empty());
  STUB.capturing = true;
  bool refusedColdCapture = false;
  try { (void)sideStream(); }
  catch (const SimulatedExit& e) { refusedColdCapture = e.code == 1; }
  CHECK(refusedColdCapture && STUB.liveStreams.empty());
  STUB.resetFaults();

  // Cold-mode (outside --serve): lfFailJob routes to lfExit(1), not JobFailure.
  lfdone::path.clear();
  lfdone::failThrows = false;
  STUB.failMallocAt = 1;
  bool caughtExit = false;
  try {
    (void)sideStream();
  } catch (const SimulatedExit& e) {
    caughtExit = (e.code == 1);
  }
  CHECK(caughtExit);
  CHECK(STUB.liveStreams.empty() && STUB.liveHandles.empty() && STUB.liveAllocs.empty());
  STUB.resetFaults();
  return 0;
}

static int testSideStreamTlsIsolation() {
  std::atomic<int> failures{0};
  std::atomic<int> ready{0};
  cudaStream_t seen[2] = {nullptr, nullptr};
  int seenId[2] = {0, 0};
  auto worker = [&](int idx) {
    lfdone::path = "lane_" + std::to_string(idx) + ".done";
    FakeStream s{2000 + idx};
    FakeCublas h{2100 + idx, &s, nullptr, 0, CUBLAS_DEFAULT_MATH};
    STREAM = &s;
    H = &h;
    if (sideForCapture(true)) ++failures;
    if (!SIDE_READY || SIDE_STREAM.s == nullptr) ++failures;
    seen[idx] = SIDE_STREAM.s;
    seenId[idx] = SIDE_STREAM.s->id;
    ready.fetch_add(1, std::memory_order_acq_rel);
    while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
    {
      Side side(SIDE_STREAM.ev[0], SIDE_STREAM.ev[1]);
      if (STREAM != SIDE_STREAM.s || H != SIDE_STREAM.h) ++failures;
      side.join(true);
    }
    if (STREAM != &s || H != &h) ++failures;
    sideStreamGiveBack();
    if (SIDE_STREAM.s != nullptr || SIDE_READY) ++failures;
  };
  std::thread t0(worker, 0);
  std::thread t1(worker, 1);
  t0.join();
  t1.join();
  CHECK(failures.load() == 0);
  CHECK(seen[0] != nullptr && seen[1] != nullptr && seen[0] != seen[1]);
  CHECK(seenId[0] != 0 && seenId[1] != 0 && seenId[0] != seenId[1]);
  CHECK(STUB.liveStreams.empty() && STUB.liveHandles.empty() && STUB.liveEvents.empty() && STUB.liveAllocs.empty());
  CHECK(STUB.doubleFrees == 0);
  return 0;
}

static int testBuildBondsCrossJobSafety() {
  lfdone::path = "ef2.done";
  STUB.resetFaults();
  STUB.oomReports = 0;

  // Job 1: valid 3x3 sparse token_bonds.
  M.tensors.clear();
  M.tensors["token_bonds"] = {
      0.f, 0.f, 1.5f,
      0.f, 0.f, 0.f,
      2.5f, 3.5f, 0.f,
  };
  buildBonds(3);
  CHECK(BONDS.start != nullptr && BONDS.col != nullptr && BONDS.val != nullptr);
  CHECK(STUB.liveAllocs.size() == 3);
  CHECK(STUB.doubleFrees == 0);
  {
    const auto& sBytes = *STUB.liveAllocs.at(const_cast<int*>(BONDS.start));
    const auto& cBytes = *STUB.liveAllocs.at(const_cast<int*>(BONDS.col));
    const auto& vBytes = *STUB.liveAllocs.at(const_cast<float*>(BONDS.val));
    int s[4] = {};
    int c[3] = {};
    float v[3] = {};
    CHECK(sBytes.size() == sizeof(s) && cBytes.size() == sizeof(c) && vBytes.size() == sizeof(v));
    std::memcpy(s, sBytes.data(), sizeof(s));
    std::memcpy(c, cBytes.data(), sizeof(c));
    std::memcpy(v, vBytes.data(), sizeof(v));
    CHECK(s[0] == 0 && s[1] == 1 && s[2] == 1 && s[3] == 3);
    CHECK(c[0] == 2 && c[1] == 0 && c[2] == 1);
    CHECK(v[0] == 1.5f && v[1] == 2.5f && v[2] == 3.5f);
  }
  const int* job1Start = BONDS.start;

  // Job 2a: missing token_bonds -> fails BEFORE freeing Job 1's allocations.
  M.tensors.clear();
  bool caughtMissing = false;
  try {
    buildBonds(3);
  } catch (const JobFailure& e) {
    caughtMissing = std::string(e.what()) == "model has no token_bonds";
  }
  CHECK(caughtMissing);
  CHECK(STUB.liveAllocs.size() == 3 && BONDS.start == job1Start);
  CHECK(STUB.doubleFrees == 0);

  // Job 2b: truncated token_bonds (4 < 3*3) -> fails BEFORE freeing Job 1's allocations, zero OOB.
  M.tensors["token_bonds"] = {1.f, 0.f, 0.f, 1.f};
  bool caughtTrunc = false;
  try {
    buildBonds(3);
  } catch (const JobFailure& e) {
    caughtTrunc = std::string(e.what()).find("smaller than 3x3") != std::string::npos;
  }
  CHECK(caughtTrunc);
  CHECK(STUB.liveAllocs.size() == 3 && BONDS.start == job1Start);
  CHECK(STUB.doubleFrees == 0);

  // Job 2c: negative T -> fails cleanly.
  bool caughtNeg = false;
  try {
    buildBonds(-1);
  } catch (const JobFailure& e) {
    caughtNeg = std::string(e.what()).find("negative") != std::string::npos;
  }
  CHECK(caughtNeg);
  CHECK(STUB.liveAllocs.size() == 3 && BONDS.start == job1Start);

  // Job 3: valid 2x2 after failed Job 2s -> cleanly frees Job 1 with zero double-free.
  M.tensors["token_bonds"] = {0.f, 4.f, 0.f, 0.f};
  buildBonds(2);
  CHECK(STUB.liveAllocs.size() == 3);
  CHECK(STUB.doubleFrees == 0);
  CHECK(BONDS.start != nullptr && BONDS.col != nullptr && BONDS.val != nullptr);

  // Job 4: OOM on 2nd keptMalloc (col) after freeing Job 3 -> clears sticky error, frees partial start,
  // nulls static pointers + BONDS so Job 5 never double-frees.
  STUB.failMallocAt = 2;
  bool caughtOom = false;
  try {
    buildBonds(2);
  } catch (const JobFailure& e) {
    caughtOom = std::string(e.what()).find("out of device memory") != std::string::npos;
  }
  CHECK(caughtOom);
  CHECK(STUB.oomReports == 1);
  CHECK(STUB_LAST_ERROR == cudaSuccess);
  CHECK(STUB.liveAllocs.empty());
  CHECK(BONDS.start == nullptr && BONDS.col == nullptr && BONDS.val == nullptr);
  CHECK(STUB.doubleFrees == 0);

  // Job 5: valid 2x2 after Job 4 OOM -> succeeds cleanly with zero double-free.
  STUB.resetFaults();
  buildBonds(2);
  CHECK(STUB.liveAllocs.size() == 3);
  CHECK(STUB.doubleFrees == 0);
  CHECK(BONDS.start != nullptr && BONDS.col != nullptr && BONDS.val != nullptr);
  return 0;
}

int main() {
  if (testSideStreamFailures() != 0) return 1;
  if (testSideStreamTlsIsolation() != 0) return 1;
  if (testBuildBondsCrossJobSafety() != 0) return 1;
  std::printf("serve_safety_test: ok\n");
  return 0;
}
