#pragma once
#include <cstdio>
#include <exception>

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
inline SideStream& sideStream() {
  SideStream& x = SIDE_STREAM;
  if (!x.s) {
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
      lfFailJob("second stream: wait");
    }
    STREAM = x.s; H = x.h; on = true;
  }
  // back to the main stream; wait: it waits here for the side's work (else the caller waits on `done` where it needs it)
  void join(bool wait = true) {
    if (!on) return;
    on = false;
    cudaStream_t sideS = STREAM;
    STREAM = mainS; H = mainH;
    if (cudaEventRecord(done, sideS) != cudaSuccess) {
      (void)cudaGetLastError();
      lfFailJob("second stream: record");
    }
    if (wait && cudaStreamWaitEvent(mainS, done, 0) != cudaSuccess) {
      (void)cudaGetLastError();
      lfFailJob("second stream: join");
    }
  }
  ~Side() {
    if (!on) return;
    on = false;
    cudaStream_t sideS = STREAM;
    STREAM = mainS; H = mainH;
    // Destructors must never throw (stack unwinding in --serve would call std::terminate).
    cudaError_t e = cudaEventRecord(done, sideS);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(mainS, done, 0);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      if (std::uncaught_exceptions() == 0) {
        fprintf(stderr, "second stream: join (%s)\n", cudaGetErrorString(e));
        lfExit(1);
      }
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
