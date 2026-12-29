#pragma once
#include <cstdio>
#include <exception>
#include <string>

// A SECOND STREAM for work a step can run beside its main chain (the denoiser's conditioning beside the atom encoder; a
// block's transition beside its attention where the transition reads the block's input): its own cuBLAS handle and
// workspace - cublasSetStream on H would drop H's workspace, which the graph capture needs, and two GEMMs at once cannot
// share one. Side{after}: the launches that follow go to the second stream, starting once `after` (an event recorded on
// the main stream) has passed; join() puts them back and makes the main stream wait for them. In a capture these are the
// graph's edges; eager, real waits. The arithmetic is the main chain's own - only its order in time changes.
struct SideStream { cudaStream_t s = nullptr; cublasHandle_t h = nullptr; cudaEvent_t ev[4] = {}; void* ws = nullptr; };
inline LF_TLS SideStream SIDE_STREAM;
// whether this (captured) step may use the second stream: made in an EAGER step - cuBLAS cannot create a handle inside a
// capture - so a step forks only once an eager one has run with the switch on
inline LF_TLS bool SIDE_READY = false;
inline bool capturingNow() {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(STREAM, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}
// A direct cudaStreamBeginCaptureToGraph (sampler.cuh) cannot be unwound
// through job cleanup. Treat an invalidated or unknown capture as active.
inline bool lfOutsideCapture(cudaStream_t s) {
  cudaStreamCaptureStatus st{};
  return cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone;
}
[[noreturn]] inline void lfStreamFatal(const char* msg) {
  fprintf(stderr, "%s\n", msg);
  lfExit(1);
}
[[noreturn]] inline void lfFailStreamJob(const std::string& msg) {
  if (!lfOutsideCapture(STREAM)) lfStreamFatal(msg.c_str());
  lfFailJob(msg);
}
inline SideStream& sideStream() {
  SideStream& x = SIDE_STREAM;
  if (!x.s) {
    if (!lfOutsideCapture(STREAM)) lfStreamFatal("second stream not prepared before capture");
    auto fail = [&](const char* msg) {
      SIDE_READY = false;
      for (auto& e : x.ev) if (e) (void)cudaEventDestroy(e);
      if (x.h) (void)cublasDestroy(x.h);
      if (x.ws) (void)cudaFree(x.ws);
      if (x.s) (void)cudaStreamDestroy(x.s);
      x = SideStream{};
      (void)cudaGetLastError();
      lfFailJob(msg);
    };
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) fail("no second stream");
    x.s = s;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) fail("no second stream");
    x.h = h;
    if (cublasSetStream(x.h, x.s) != CUBLAS_STATUS_SUCCESS) fail("no second stream");
    cublasMath_t mode{};
    if (cublasGetMathMode(H, &mode) == CUBLAS_STATUS_SUCCESS) (void)cublasSetMathMode(x.h, mode);
    void* ws = nullptr;
    if (cudaMalloc(&ws, 64 << 20) != cudaSuccess) fail("no second stream's workspace");
    x.ws = ws;
    if (cublasSetWorkspace(x.h, x.ws, 64 << 20) != CUBLAS_STATUS_SUCCESS) fail("no second stream's workspace");
    for (auto& e : x.ev) {
      cudaEvent_t ev = nullptr;
      if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) fail("no event");
      e = ev;
    }
  }
  return x;
}
struct Side {
  cudaStream_t mainS = nullptr; cublasHandle_t mainH = nullptr; cudaEvent_t done = nullptr; bool on = false;
  Side() {}
  Side(const Side&) = delete; Side& operator=(const Side&) = delete;      // (one owner: its destructor joins)
  Side(cudaEvent_t after, cudaEvent_t doneEv) : mainS(STREAM), mainH(H), done(doneEv) {
    SideStream& x = sideStream();
    if (cudaStreamWaitEvent(x.s, after, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      lfFailStreamJob("second stream: wait");
    }
    STREAM = x.s; H = x.h; on = true;
  }
  // Restore the main stream even if a CUDA call fails. On an eager error
  // there may be no dependency back to main, so drain the side before
  // unwinding can release or recycle anything it still uses.
  const char* finish(bool wait) {
    if (!on) return nullptr;
    on = false;
    cudaStream_t sideS = STREAM;
    STREAM = mainS; H = mainH;
    cudaError_t rc = cudaEventRecord(done, sideS);
    const char* msg = "second stream: record";
    if (rc == cudaSuccess && wait) {
      rc = cudaStreamWaitEvent(mainS, done, 0);
      msg = "second stream: join";
    }
    if (rc == cudaSuccess) return nullptr;
    (void)cudaGetLastError();
    if (!lfOutsideCapture(mainS) || !lfOutsideCapture(sideS)) lfStreamFatal(msg);
    CK(cudaStreamSynchronize(sideS));
    return msg;
  }
  // With wait=false the caller waits on done at the first dependent read.
  void join(bool wait = true) {
    if (const char* msg = finish(wait)) lfFailJob(msg);
  }
  ~Side() noexcept {
    // All normal callers explicitly join. Preserve the original exception
    // if an event fails while unwinding and the synchronous join succeeds.
    if (const char* msg = finish(true)) {
      if (std::uncaught_exceptions() == 0)
        fprintf(stderr, "%s (used a synchronous join)\n", msg);
    }
  }
};
// the second stream given back, its workspace with it (made again at its next use): between jobs, with no graph left that names it
inline void sideStreamGiveBack() {
  SideStream& x = SIDE_STREAM;
  SIDE_READY = false;
  if (!x.s) return;
  cudaStreamSynchronize(x.s);
  for (auto& e : x.ev) if (e) cudaEventDestroy(e);
  if (x.h) cublasDestroy(x.h);
  if (x.ws) cudaFree(x.ws);
  cudaStreamDestroy(x.s);
  x = SideStream{};
}
inline bool sideForCapture(bool wanted) {
  if (!wanted) return false;
  if (!capturingNow()) { sideStream(); SIDE_READY = true; return false; }
  return SIDE_READY;
}
