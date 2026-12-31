// C=128 AF2 triangle projections. Only the linked AF2 port calls the separate TU.
#pragma once
#ifndef LF_TC5_AF2_TRI
#define LF_TC5_AF2_TRI 0
#endif

#if LF_TC5_AF2_TRI
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <tuple>

namespace tc5af2tri {

using B16 = __nv_bfloat16;
struct Device {
  int sms;
  void* encode;
};
struct Params {
  CUtensorMap weights, gate, pair, product, a, b;
  const B16* x;
  const float *scale, *offset, *bias;
  int n, np;
};

inline bool probeOk(cudaError_t e) {
  if (e == cudaSuccess) return true;
  if ((e == cudaErrorInvalidValue || e == cudaErrorInvalidDeviceFunction ||
       e == cudaErrorNoKernelImageForDevice || e == cudaErrorNotSupported ||
       e == cudaErrorMemoryAllocation) && cudaPeekAtLastError() == e)
    (void)cudaGetLastError();
  return false;
}

#if defined(LF_BUILD_NO_SM100) && LF_BUILD_NO_SM100
inline bool probe(int dev, Device& d) { return false; }
inline cudaError_t pack(const half* pg, const half* wl, const half* wo, half* dst, cudaStream_t stream) { return cudaErrorNotSupported; }
inline bool maps(const Device& d, Params& in, Params& out, const half* w, B16* pair,
          B16* a, B16* b, half* gate, B16* prod, int n, int np) { return false; }
inline cudaError_t launch(bool output, const Params& p, int sms, cudaStream_t stream) { return cudaErrorNotSupported; }
#else
bool probe(int dev, Device& d);
cudaError_t pack(const half* pg, const half* wl, const half* wo, half* dst, cudaStream_t stream);
bool maps(const Device& d, Params& in, Params& out, const half* w, B16* pair,
          B16* a, B16* b, half* gate, B16* prod, int n, int np);
cudaError_t launch(bool output, const Params& p, int sms, cudaStream_t stream);
#endif

#if defined(LF_FLASH90_LINKED)
inline bool aligned(const void* p) { return p && !(reinterpret_cast<uintptr_t>(p) & 15u); }
inline void checkLaunch(cudaError_t e, const char* step) {
  if (e == cudaSuccess) return;
  if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
  lfFailJob(std::string("tc5af2tri ") + step + " failed: " + cudaGetErrorString(e));
}

// P and PH index stacked Haiku tensors by len / dim0. Validate each slice
// before using any of the fixed extents below, including the fused pg/bias.
inline bool validSlices(const std::string& T, int blk) {
  auto valid = [&](const char* suffix, size_t count) {
    const std::string key = "w/" + T + suffix;
    if (!hasW(key)) return false;
    const size_t len = lenW(key);
    if (blk == -1) return len == count;
    return blk >= 0 && len % count == 0 && (size_t)blk < len / count &&
           M.meta(key + "#0", 0.) == (double)(len / count);
  };
  return valid("/projection/weights", 128 * 256) && valid("/projection/bias", 256) &&
         valid("/gate/weights", 128 * 256) && valid("/gate/bias", 256) &&
         valid("/gating_linear/weights", 128 * 128) && valid("/gating_linear/bias", 128) &&
         valid("/output_projection/weights", 128 * 128) && valid("/output_projection/bias", 128) &&
         valid("/left_norm_input/scale", 128) && valid("/left_norm_input/offset", 128) &&
         valid("/center_norm/scale", 128) && valid("/center_norm/offset", 128);
}

inline bool run(const std::string& T, int blk, const TriFused& w, float* pair,
                B16* a, B16* b, half* t2, int L, int Lp, size_t plane, bool outgoing) {
  if (L <= 0 || Lp < L || (Lp & 7) || plane != (size_t)Lp * Lp || plane > INT_MAX - 256 ||
      !aligned(pair) || !aligned(a) || !aligned(b) || !aligned(t2) ||
      !aligned(w.wpg) || !aligned(w.bias) || cudaPeekAtLastError() != cudaSuccess) return false;
  cudaStreamCaptureStatus status;
  if (!probeOk(cudaStreamIsCapturing(STREAM, &status)) || status == cudaStreamCaptureStatusInvalidated)
    return false;
  const bool capture = status != cudaStreamCaptureStatusNone;
  int dev;
  if (!probeOk(cudaGetDevice(&dev))) return false;

  // A pack is ordered on its consumer stream. Capture can only see completed
  // setup from an eager pass on that stream, including the two function probes.
  using Key = std::tuple<int, cudaStream_t, std::string, int, const half*, const float*>;
  struct Entry {
    half* packed;
    const float *ls, *lo, *cs, *co, *ob;
    int warmL = 0;
  };
  static LF_TLS std::map<Key, Entry> cache;
  static LF_TLS std::map<int, Device> devices;
  static LF_TLS bool hooked = false;
  const Key key{dev, STREAM, T, blk, w.wpg, w.bias};
  auto it = cache.find(key);
  if (capture && (it == cache.end() || it->second.warmL != L)) return false;
  auto di = devices.find(dev);
  if (di == devices.end()) {
    if (capture) return false;
    Device d{};
    // Cache unsupported devices as well. Leave transient runtime failures
    // visible and retry them only on a later eager pass.
    if (!probe(dev, d)) {
      if (cudaPeekAtLastError() == cudaSuccess) devices.emplace(dev, Device{});
      return false;
    }
    di = devices.emplace(dev, d).first;
  }
  if (!di->second.encode) return false;
  if (it == cache.end()) {
    if (!validSlices(T, blk)) return false;
    const half* wl = PH(T + "/gating_linear/weights", blk);
    const half* wo = PH(T + "/output_projection/weights", blk);
    Entry e{nullptr, P(T + "/left_norm_input/scale", blk), P(T + "/left_norm_input/offset", blk),
            P(T + "/center_norm/scale", blk), P(T + "/center_norm/offset", blk),
            P(T + "/output_projection/bias", blk)};
    if (!aligned(wl) || !aligned(wo) || !aligned(e.ls) || !aligned(e.lo) || !aligned(e.cs) ||
        !aligned(e.co) || !aligned(e.ob) || cudaPeekAtLastError() != cudaSuccess) return false;
    if (!hooked) {
      FORGET_HOOKS.push_back([] {
        for (auto& item : cache) CK(lfFree(item.second.packed));
        cache.clear();
        devices.clear();
      });
      hooked = true;
    }
    if (!probeOk(keptMalloc(&e.packed, 6 * 128 * 128 * sizeof(half)))) return false;
    if (!aligned(e.packed)) { CK(lfFree(e.packed)); return false; }
    const auto rc = pack(w.wpg, wl, wo, e.packed, STREAM);
    if (rc != cudaSuccess) {
      (void)cudaFreeAsync(e.packed, STREAM);
      checkLaunch(rc, "weight pack");
    }
    pdlMarkPack();
    it = cache.emplace(key, e).first;
  }

  Entry& e = it->second;
  B16* prod = scratch<B16>("ftri.pbf", plane * 128);
  Params in{}, out{};
  if (!aligned(prod) || !maps(di->second, in, out, e.packed, reinterpret_cast<B16*>(pair),
                              a, b, t2, prod, L, Lp)) return false;
  in.scale = e.ls; in.offset = e.lo; in.bias = w.bias;
  out.scale = e.cs; out.offset = e.co; out.bias = e.ob;
  // No fallback beyond this point. The contraction owns the direction.
  checkLaunch(launch(false, in, di->second.sms, STREAM), "input");
  triContractBf16(outgoing, Lp, plane, 128, 1.f, a, b, prod);
  checkLaunch(launch(true, out, di->second.sms, STREAM), "output");
  if (!capture) e.warmL = L;
  return true;
}
#endif
}  // namespace tc5af2tri
#endif
