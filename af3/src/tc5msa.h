// Compile-time opt-in. 1 = OPM output, 2 = both 8x32 PWA projections.
// 4 is reserved for the narrow OPM input projection (still msa80).
#pragma once
#ifndef LF_TC5_MSA
#define LF_TC5_MSA 0
#endif
#if LF_TC5_MSA < 0 || LF_TC5_MSA > 7
#error "LF_TC5_MSA must be in [0,7]"
#endif

#if (LF_TC5_MSA & 3) && (!defined(LF_AF3_MAIN_TU) || LF_MSA80)
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#if defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <map>
#include <tuple>
#include <vector>
#endif

namespace tc5msa {
bool configure(int device, bool capture);
void pack(const half* w, half* t, int K, int N, cudaStream_t stream);
#if LF_TC5_MSA & 1
void opm(bool p16, int C, const half* P, const CUtensorMap& w, const float* bias, const float* norm,
         float* pair, float* keep, int i0, int bi, int n, float up, bool after, cudaStream_t stream);
#endif
#if LF_TC5_MSA & 2
void vg(const CUtensorMap& ln, const CUtensorMap& v, const CUtensorMap& g, half* vh, half* gate,
        int sc, int n, int ldw, cudaStream_t stream);
void out(const CUtensorMap& oh, const CUtensorMap& gate, const CUtensorMap& w, float* msa,
         int sc, int n, cudaStream_t stream);
#endif

#if defined(LF_AF3_MAIN_TU)
// Only the AF3 driver owns the stream, weight pool and derived-weight lifetime.
inline bool aligned(const void* p) { return p && !(reinterpret_cast<uintptr_t>(p) & 15); }

inline bool capturing() {
  cudaStreamCaptureStatus status;
  CK(cudaStreamIsCapturing(STREAM, &status));
  return status != cudaStreamCaptureStatusNone;
}

inline bool ready(int& device, bool capture) {
  CK(cudaGetDevice(&device));
  return configure(device, capture);
}

// Per-device bump-slab pool so single-thread multi-device caches never alias a slab from another ordinal.
inline half* allocDev(int device, size_t nel) {
  struct DevPool {
    char* chunk = nullptr;
    size_t used = 0, have = 0;
    std::vector<char*> chunks;
  };
  static LF_TLS std::map<int, DevPool> pools;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      int orig = -1;
      CK(cudaGetDevice(&orig));
      for (auto& kv : pools) {
        if (kv.first != orig) CK(cudaSetDevice(kv.first));
        for (char* c : kv.second.chunks) CK(lfFree(c));
        if (kv.first != orig) CK(cudaSetDevice(orig));
      }
      pools.clear();
    });
    hooked = true;
  }
  DevPool& dp = pools[device];
  const size_t bytes = (nel * sizeof(half) + 255) / 256 * 256;
  if (dp.used + bytes > dp.have) {
    dp.have = std::max<size_t>(bytes, (size_t)16 << 20);
    CK(keptMalloc(&dp.chunk, dp.have));
    dp.chunks.push_back(dp.chunk);
    dp.used = 0;
  }
  half* p = reinterpret_cast<half*>(dp.chunk + dp.used);
  dp.used += bytes;
  return p;
}

// Two adjacent 64-wide K tiles are separate SW128 atoms. TMA zero-fills
// the high output columns in the last tile of 320- and 448-wide weights.
inline bool matrix(CUtensorMap& m, const half* p, int K, int N) {
  const cuuint64_t dims[] = {(cuuint64_t)K, (cuuint64_t)N}, pitch[] = {2ull * K};
  const cuuint32_t box[] = {64, 128}, step[] = {1, 1};
  return tc5a::encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(p), dims, pitch, box, step,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool weight(CUtensorMap& m, const half* w, int K, int N, int device, bool capture) {
  // Keep packs stream-local. A different stream cannot race an unfinished transpose.
  using Key = std::tuple<int, cudaStream_t, const half*, int, int>;
  struct Entry { half* dst; CUtensorMap map{}; bool ready = false; };
  static LF_TLS std::map<Key, Entry> cache;
  static LF_TLS bool hooked = false;
  const Key key(device, STREAM, w, K, N);
  auto it = cache.find(key);
  if (it == cache.end()) {
    if (capture) return false;
    if (!hooked) {
      FORGET_HOOKS.push_back([] { cache.clear(); });  // wpool releases the backing slabs
      hooked = true;
    }
    // The pool cannot give back a single slice. Retry encoding into the same allocation.
    it = cache.emplace(key, Entry{allocDev(device, (size_t)K * N)}).first;
  }
  Entry& e = it->second;
  if (!e.ready) {
    if (capture || !matrix(e.map, e.dst, K, N)) return false;
    pack(w, e.dst, K, N, STREAM);
    CK(cudaGetLastError());
    pdlMarkPack();
    e.ready = true;
  }
  m = e.map;
  return true;
}

#if LF_TC5_MSA & 1
inline bool tryOpm(bool p16, int C, const half* P, const half* w, const float* bias, const float* norm,
                   float* pair, float* keep, int i0, int bi, int n, float up, bool after) {
  if (i0 < 0 || bi <= 0 || n <= 0 || (size_t)bi * n > UINT32_MAX ||
      (C != 128 && C != 256 && C != 320 && C != 384 && C != 448 && C != 512) ||
      !aligned(P) || !aligned(w) || !aligned(bias) || !aligned(norm) || !aligned(pair) || (keep && !aligned(keep)))
    return false;
  const bool cap = capturing();
  int dev;
  CUtensorMap mw;
  if (!ready(dev, cap) || !weight(mw, w, 1024, C, dev, cap)) return false;
  opm(p16, C, P, mw, bias, norm, pair, keep, i0, bi, n, up, after, STREAM);
  CK(cudaGetLastError());
  return true;
}
#endif

#if LF_TC5_MSA & 2
// [sc,n,K] or [8*n,sc,32]. Keep sc as a distinct dimension so a tail
// cannot spill into the next position. The middle coordinate is fixed for ln and gate.
inline bool activation(CUtensorMap& m, const half* p, int sc, int n, int K) {
  const bool heads = K == 32;
  const cuuint64_t dims[] = {(cuuint64_t)K, (cuuint64_t)(heads ? sc : n), heads ? 8ull * n : (cuuint64_t)sc};
  const cuuint64_t pitch[] = {2ull * K, 2ull * K * dims[1]};
  const cuuint32_t box[] = {heads ? 32u : 64u, heads ? 128u : 1u, heads ? 1u : 128u}, step[] = {1, 1, 1};
  return tc5a::encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<half*>(p), dims, pitch, box, step,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, heads ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B,
                        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool tryVg(const half* ln, const half* v, const half* g, half* vh, half* gate, int sc, int n, int ldw) {
  if (sc <= 0 || sc > 65535 * 128 || n <= 0 || n > INT32_MAX / 8 || ldw < n ||
      !aligned(ln) || !aligned(v) || !aligned(g) || !aligned(vh) || !aligned(gate)) return false;
  const bool cap = capturing();
  int dev;
  CUtensorMap ml, mv, mg;
  if (!ready(dev, cap) || !weight(mv, v, 128, 256, dev, cap) || !weight(mg, g, 128, 256, dev, cap) ||
      !activation(ml, ln, sc, n, 128)) return false;
  vg(ml, mv, mg, vh, gate, sc, n, ldw, STREAM);
  CK(cudaGetLastError());
  return true;
}

inline bool tryOut(const half* oh, const half* gate, const half* w, float* msa, int sc, int n) {
  if (sc <= 0 || sc > 65535 * 128 || n <= 0 || n > INT32_MAX / 8 ||
      !aligned(oh) || !aligned(gate) || !aligned(w) || !aligned(msa)) return false;
  const bool cap = capturing();
  int dev;
  CUtensorMap mo, mg, mw;
  if (!ready(dev, cap) || !weight(mw, w, 256, 128, dev, cap) ||
      !activation(mo, oh, sc, n, 32) || !activation(mg, gate, sc, n, 256)) return false;
  out(mo, mg, mw, msa, sc, n, STREAM);
  CK(cudaGetLastError());
  return true;
}
#endif
#endif  // LF_AF3_MAIN_TU
}  // namespace tc5msa
#endif
