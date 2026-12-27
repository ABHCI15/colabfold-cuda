// Host-side weight caching and dispatch wrappers for sm89_opt.cu and sm89_w4.cu.
#pragma once
#include "sm89_opt.h"


namespace sm89 {

struct W8 { const F8* wt = nullptr; float inv = 1.f; };

inline float scaleToMax(const half* w, size_t n, float targetMax, float& inv) {
  unsigned* dm = scratch<unsigned>("sm89.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  absMaxHalf(w, n, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) {
    while (mx * ldexpf(1.f, k + 1) <= targetMax) ++k;
    while (mx * ldexpf(1.f, k) > targetMax) --k;
  }
  inv = ldexpf(1.f, -k);
  return ldexpf(1.f, k);
}

inline std::map<std::string, W8>& cache8() {
  static LF_TLS std::map<std::string, W8> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}
inline std::map<std::string, const half*>& cacheH16() {
  static LF_TLS std::map<std::string, const half*> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}

inline bool enabled() { return ccOf() == 89 && approxAllowed(2); }

inline void zeroBias8TailOnce(F8* bias8, int n, int NK, int NP_Q, int heads) {
  if (NP_Q <= n) return;
  struct Key { uint64_t gen; F8* ptr; int n, NK, NP_Q, heads; };
  static LF_TLS Key slots[2] = {};
  static LF_TLS int nextSlot = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { slots[0] = {}; slots[1] = {}; nextSlot = 0; });
    hooked = true;
  }
  const uint64_t g = MEM_GEN;
  for (int i = 0; i < 2; ++i) {
    if (slots[i].ptr == bias8 && slots[i].gen == g &&
        slots[i].n == n && slots[i].NK == NK && slots[i].NP_Q == NP_Q && slots[i].heads == heads) {
      return;
    }
  }
  CK(cudaMemset2DAsync(bias8 + (size_t)n * NK, (size_t)NP_Q * NK, 0,
                       (size_t)(NP_Q - n) * NK, (size_t)heads, STREAM));
  slots[nextSlot] = { g, bias8, n, NK, NP_Q, heads };
  nextSlot ^= 1;
}

inline size_t sharedHeldBytes(std::initializer_list<const char*> nms) {
  size_t b = 0;
  std::set<std::string> seen;
  for (const char* p : nms) {
    std::string k = heldAs(p);
    auto it = SCRATCH.find(k);
    if (it != SCRATCH.end() && it->second.first && seen.insert(k).second) b += it->second.second;
  }
  return b;
}

inline const W8& getWeight8_128x64(const std::string& key, const half* w, int K, int N, float targetMax) {
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  W8 r; float s = scaleToMax(w, (size_t)K * N, targetMax, r.inv);
  F8* o = poolAllocT<F8>((size_t)K * N);
  packWeight8_128x64(w, o, K, N, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const W8& getWeight8_TN(const std::string& key, const half* w, int K, int N, float targetMax) {
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  W8 r; float s = scaleToMax(w, (size_t)K * N, targetMax, r.inv);
  F8* o = poolAllocT<F8>((size_t)K * N);
  packWeight8_TN(w, o, K, N, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline bool tryFp8GemmTN_F16(int m, int n, int k, float alpha, const F8* A_tn, int lda,
                             const F8* B_rm, int ldb, half* C_rm, int ldc) {
  struct Plan16 { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc; cublasLtMatmulAlgo_t algo; size_t ws; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, int, int>, Plan16> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto key = std::make_tuple(m, n, k, lda, ldb, ldc);
  auto it = plans.find(key);
  const float beta = 0.f;
  if (it == plans.end()) {
    Plan16 pl{}; pl.ok = false;
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    int8_t fastAcc = 1;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAcc, sizeof(fastAcc)));
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, k, m, lda));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, k, n, ldb));
    CB(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16F,     m, n, ldc));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t wsCap = (size_t)16 << 20;
    constexpr int kMaxCands = 24;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsCap, sizeof(wsCap)));
    cublasLtMatmulHeuristicResult_t res[kMaxCands]; int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, kMaxCands, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(STREAM, &cap);
    if (got > 0 && cap == cudaStreamCaptureStatusNone) {
      void* tmpWs = scratch<unsigned char>("s89_fp8ws", wsCap);
      float bestMs = 1e9f; int bestIdx = -1;
      cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
      for (int i = 0; i < got; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsCap) continue;
        if (cublasLtMatmul(lt, pl.op, &alpha, A_tn, pl.la, B_rm, pl.lb, &beta, C_rm, pl.lc, C_rm, pl.lc, &res[i].algo, tmpWs, res[i].workspaceSize, STREAM) != CUBLAS_STATUS_SUCCESS) continue;
        CK(cudaEventRecord(e0, STREAM));
        for (int r = 0; r < 4; ++r)
          cublasLtMatmul(lt, pl.op, &alpha, A_tn, pl.la, B_rm, pl.lb, &beta, C_rm, pl.lc, C_rm, pl.lc, &res[i].algo, tmpWs, res[i].workspaceSize, STREAM);
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
        float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < bestMs) { bestMs = ms; bestIdx = i; }
      }
      CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
      if (bestIdx >= 0) { pl.algo = res[bestIdx].algo; pl.ws = res[bestIdx].workspaceSize; pl.ok = true; }
    } else if (got > 0) {
      for (int i = 0; i < got; ++i) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= wsCap) {
          pl.algo = res[i].algo; pl.ws = res[i].workspaceSize; pl.ok = true; break;
        }
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    it = plans.emplace(key, pl).first;
  }
  const Plan16& pl = it->second;
  if (!pl.ok) return false;
  void* ws = pl.ws ? scratch<unsigned char>("s89_fp8ws", pl.ws) : nullptr;
  return cublasLtMatmul(lt, pl.op, &alpha, A_tn, pl.la, B_rm, pl.lb, &beta, C_rm, pl.lc, C_rm, pl.lc, &pl.algo, ws, pl.ws, STREAM) == CUBLAS_STATUS_SUCCESS;
}

inline bool tryFp8GemmTN_BiasF16(int m, int n, int k, float alpha, const F8* A_tn, int lda,
                                 const F8* B_rm, int ldb, const half* bias16, half* C_rm, int ldc) {
  struct Plan16B {
    cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t algo; size_t ws; const half* bias; bool ok;
  };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, int, int>, Plan16B> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto key = std::make_tuple(m, n, k, lda, ldb, ldc);
  auto it = plans.find(key);
  const float beta = 0.f;
  if (it == plans.end()) {
    Plan16B pl{}; pl.ok = false; pl.bias = bias16;
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    int8_t fastAcc = 1;
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAcc, sizeof(fastAcc)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias16, sizeof(bias16)));
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, k, m, lda));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, k, n, ldb));
    CB(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16F,     m, n, ldc));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t wsCap = (size_t)16 << 20;
    constexpr int kMaxCands = 24;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsCap, sizeof(wsCap)));
    cublasLtMatmulHeuristicResult_t res[kMaxCands]; int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, kMaxCands, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(STREAM, &cap);
    if (got > 0 && cap == cudaStreamCaptureStatusNone) {
      void* tmpWs = scratch<unsigned char>("s89_fp8ws", wsCap);
      float bestMs = 1e9f; int bestIdx = -1;
      cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
      for (int i = 0; i < got; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsCap) continue;
        if (cublasLtMatmul(lt, pl.op, &alpha, A_tn, pl.la, B_rm, pl.lb, &beta, C_rm, pl.lc, C_rm, pl.lc, &res[i].algo, tmpWs, res[i].workspaceSize, STREAM) != CUBLAS_STATUS_SUCCESS) continue;
        CK(cudaEventRecord(e0, STREAM));
        for (int r = 0; r < 4; ++r)
          cublasLtMatmul(lt, pl.op, &alpha, A_tn, pl.la, B_rm, pl.lb, &beta, C_rm, pl.lc, C_rm, pl.lc, &res[i].algo, tmpWs, res[i].workspaceSize, STREAM);
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
        float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < bestMs) { bestMs = ms; bestIdx = i; }
      }
      CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
      if (bestIdx >= 0) { pl.algo = res[bestIdx].algo; pl.ws = res[bestIdx].workspaceSize; pl.ok = true; }
    } else if (got > 0) {
      for (int i = 0; i < got; ++i) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= wsCap) {
          pl.algo = res[i].algo; pl.ws = res[i].workspaceSize; pl.ok = true; break;
        }
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    it = plans.emplace(key, pl).first;
  }
  Plan16B& pl = it->second;
  if (!pl.ok) return false;
  if (pl.bias != bias16) {
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias16, sizeof(bias16)));
    pl.bias = bias16;
  }
  void* ws = pl.ws ? scratch<unsigned char>("s89_fp8ws", pl.ws) : nullptr;
  return cublasLtMatmul(lt, pl.op, &alpha, A_tn, pl.la, B_rm, pl.lb, &beta, C_rm, pl.lc, C_rm, pl.lc, &pl.algo, ws, pl.ws, STREAM) == CUBLAS_STATUS_SUCCESS;
}

inline const W8& getTransUp8(const std::string& pre, const std::string& wname, int C, int I) {
  std::string key = pre + ".sm89.w1_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(wname);
  W8 r; float s = scaleToMax(w, (size_t)C * 2 * I, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * 2 * I);
  packTransUp8(w, o, C, I, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTransUpH16(const std::string& pre, const std::string& wname, int C, int I) {
  std::string key = pre + ".sm89.w1_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * 2 * I);
  packTransUpH16(Wh(wname), o, C, I, STREAM);
  return c[key] = o;
}

inline const W8& getFusedTransW1_8(const std::string& pre, int C, int I) {
  std::string key = pre + ".sm89.ftw1_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(pre + ".transition1");
  W8 r; float s = scaleToMax(w, (size_t)C * 2 * I, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * 2 * I);
  packFusedTransW1_8(w, o, C, I, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const W8& getFusedTransW2_8(const std::string& pre, int I, int C) {
  std::string key = pre + ".sm89.ftw2_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(pre + ".transition2");
  W8 r; float s = scaleToMax(w, (size_t)I * C, 16.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)I * C);
  packFusedTransW2_8(w, o, I, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getFusedTransW1_H16(const std::string& pre, int C, int I) {
  std::string key = pre + ".sm89.ftw1_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * 2 * I);
  packFusedTransW1_H16(Wh(pre + ".transition1"), o, C, I, STREAM);
  return c[key] = o;
}

inline const half* getFusedTransW2_H16(const std::string& pre, int I, int C) {
  std::string key = pre + ".sm89.ftw2_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)I * C);
  packFusedTransW2_H16(Wh(pre + ".transition2"), o, I, C, STREAM);
  return c[key] = o;
}

inline const half* getWeightH16_128x32(const std::string& key, const half* w, int K, int N) {
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)K * N);
  packWeightH16_128x32(w, o, K, N, STREAM);
  return c[key] = o;
}

inline const W8& getTriIn8(const std::string& pre, int C) {
  std::string key = pre + ".sm89.triin8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* Wp = Wh(pre + ".projection");
  const half* Wg = Wh(pre + ".gate");
  const half* Wl = Wh(pre + ".gatingLinear");
  unsigned* dm = scratch<unsigned>("sm89.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  absMaxHalf(Wp, (size_t)C * 2 * C, dm, STREAM);
  absMaxHalf(Wg, (size_t)C * 2 * C, dm, STREAM);
  absMaxHalf(Wl, (size_t)C * C, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) {
    while (mx * ldexpf(1.f, k + 1) <= 32.f) ++k;
    while (mx * ldexpf(1.f, k) > 32.f) --k;
  }
  W8 r; r.inv = ldexpf(1.f, -k); float s = ldexpf(1.f, k);
  F8* o = poolAllocT<F8>((size_t)5 * C * C);
  packTriIn8(Wp, Wg, Wl, o, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTriInH16(const std::string& pre, int C) {
  std::string key = pre + ".sm89.triin_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)5 * C * C);
  packTriInH16(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), o, C, STREAM);
  return c[key] = o;
}

inline const W8& getTriOut8(const std::string& pre, const half* Wout, int C) {
  std::string key = pre + ".sm89.triout8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  W8 r; float s = scaleToMax(Wout, (size_t)C * C, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * C);
  packTriOut8(Wout, o, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const W8& getOpmWo8(const std::string& wname) {
  std::string key = wname + ".sm89.opmwo8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(wname);
  W8 r; float s = scaleToMax(w, (size_t)1024 * 384, 8.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)1024 * 384);
  packOpmWo8(w, o, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const W8& getWeight8_64x64(const std::string& key, const half* w, int K, float targetMax = 32.f) {
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  W8 r; float s = scaleToMax(w, (size_t)K * 64, targetMax, r.inv);
  F8* o = poolAllocT<F8>((size_t)K * 64);
  packWeight8_64x64(w, o, K, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTriOutH16(const std::string& pre, const half* Wout, int C) {
  std::string key = pre + ".sm89.triout_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * C);
  packTriOutH16(Wout, o, C, STREAM);
  return c[key] = o;
}

inline const half* getTriOutH16_64(const std::string& pre, const half* Wout, int C) {
  std::string key = pre + ".sm89.triout_h16_64";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * C);
  packTriOutH16_64(Wout, o, C, STREAM);
  return c[key] = o;
}

struct PendingHeads {
  float* pl = nullptr;
  const float* sc = nullptr;
  const float* of = nullptr;
  const half* W16 = nullptr;
  const F8* W8 = nullptr;
  const float* inv8 = nullptr;
  bool done = false;
  size_t rows = 0;
  int heads = 16;
  const float* extraBias = nullptr;
  bool extraFused = false;
  half* pl16 = nullptr;
  bool done16 = false;
};
inline LF_TLS PendingHeads PENDING_HEADS{};

struct NextTriIn {
  std::string pre;
  const float* mask = nullptr;
  F8* a8 = nullptr;
  F8* b8 = nullptr;
  F8* t2In = nullptr;
  int n = 0;
  int np = 0;
  size_t cs = 0;
  bool armed = false;
  bool done = false;
  bool t2InU4 = false;
};
inline LF_TLS NextTriIn NEXT_TRI_IN{};

struct NextBlockTriXn8 {
  std::string nextOutPre;
  F8* xn8 = nullptr;
  const float* sc = nullptr;
  const float* of = nullptr;
  int n = 0;
  bool armed = false;
  bool ready = false;
};
inline LF_TLS NextBlockTriXn8 NEXT_BLOCK_TRI_XN8{};

// Wave 26 Pillar 26.2b: Cross-block fusion (pairTransition -> next block's outgoing triIn).
// Split into ARM (for block k+1, produced at end of block k) and READY (for block k, consumed at tri.out of block k)
// so arming k+1 at the top of block k never overwrites k's ready buffers!
struct NextBlockTriOutArm {
  std::string nextOutPre;
  const float* mask = nullptr;
  int n = 0, np = 0;
  size_t cs = 0;
  bool armed = false;
  bool nextTriInOk = false;
};
struct NextBlockTriOutReady {
  std::string nextOutPre;
  F8* a8 = nullptr;
  F8* b8 = nullptr;
  F8* t2Out = nullptr;
  int n = 0, np = 0;
  bool done = false;
  bool t2u4 = false;
};
inline LF_TLS NextBlockTriOutArm   NEXT_BLOCK_TRI_ARM{};
inline LF_TLS NextBlockTriOutReady NEXT_BLOCK_TRI_READY{};

struct OpmNextTriOutArm {
  std::string nextOutPre;
  const float* mask = nullptr;
  int n = 0, np = 0;
  size_t cs = 0;
  bool armed = false;
};
inline LF_TLS OpmNextTriOutArm OPM_NEXT_TRI_ARM{};

inline void armNextBlockTriOut(int n, int C, const float* pairMask, const std::string& curB, const std::string& nextB) {
  NEXT_BLOCK_TRI_ARM = {};
  constexpr size_t kMaxPairs = 9000000u;
  if (!enabled() || !fp8Tensor() || !PAIR16 || C != 384 || n < FUSED_WIDE_MIN_TOKENS || (size_t)n * n > kMaxPairs) return;
  if (shortPair((size_t)n * n, C) || TIGHT_STACK) return;
  // Guarantee singleTrack between block k and k+1 never touches a shared-slot buffer (even under LF_SCRATCH_PROOF=2).
  int wdCheck = 384;
  if (M.has(curB + ".singleAttention.dimension") && !isDeadSingleAttention(curB)) {
    const int sd = (int)M.meta(curB + ".singleAttention.dimension");
    const int sh = M.has(curB + ".singleAttention.heads") ? (int)M.meta(curB + ".singleAttention.heads") : 16;
    const bool sdOk = (sd == 24 || sd == 32) || (n > 256 && (sd == 16 || sd == 48 || sd == 64));
    if (!sdOk) return;
    wdCheck = std::max(wdCheck, sh * sd);
  }
  if ((size_t)4 * (size_t)((n + 7) / 8 * 8) * (size_t)wdCheck * 2 >= SHARED_MIN) return;
  const std::string curTr = curB + ".pairTransition";
  const std::string nextOut = nextB + ".triangleMultiplicationOutgoing";
  if (isDeadTransition(curTr) || isDeadTriangle(nextOut)) return;
  if (!hasW(curTr + ".transition1")) return;
  const size_t t1Len = lenW(curTr + ".transition1");
  const bool t1Ok = (t1Len == (size_t)2 * 384 * 1536) || (n >= 256 && t1Len == (size_t)2 * 384 * 768);
  if (!t1Ok) return;
  if (!hasW(nextOut + ".projection") || lenW(nextOut + ".projection") != (size_t)2 * 384 * 384) return;
  const int np8 = (n + 15) / 16 * 16;
  const size_t cs8 = (size_t)np8 * np8;
  if ((size_t)n * n > 8500000u && !roomFor(cs8 * 384 * 5, { "tri.a8", "tri.b8", "tri.p8", "tri.t2whole" })) return;
  const std::string nextIn = nextB + ".triangleMultiplicationIncoming";
  const bool nextTriInOk = (n > 512) && !isDeadTriangle(nextIn) && hasW(nextIn + ".projection") &&
                           lenW(nextIn + ".projection") == (size_t)2 * 384 * 384;
  NEXT_BLOCK_TRI_ARM.nextOutPre  = nextOut;
  NEXT_BLOCK_TRI_ARM.mask        = MASK_ALL_ONES ? nullptr : pairMask;
  NEXT_BLOCK_TRI_ARM.n           = n;
  NEXT_BLOCK_TRI_ARM.np          = np8;
  NEXT_BLOCK_TRI_ARM.cs          = cs8;
  NEXT_BLOCK_TRI_ARM.armed       = true;
  NEXT_BLOCK_TRI_ARM.nextTriInOk = nextTriInOk;
}

inline void armNextBlockTriXn8(int n, int C, const std::string& curB, const std::string& nextB) {
  NEXT_BLOCK_TRI_XN8 = {};
  if (!enabled() || !fp8Tensor() || !PAIR16 || C != 384 || n < 128 || (size_t)n * n > 2200000) return;
  if (shortPair((size_t)n * n, C)) return;
  const std::string nextOut = nextB + ".triangleMultiplicationOutgoing";
  if (!hasW(curB + ".pairTransition.transition1") || !hasW(nextOut + ".projection")) return;
  if (lenW(nextOut + ".projection") != (size_t)2 * C * C) return;
  NEXT_BLOCK_TRI_XN8.nextOutPre = nextOut;
  NEXT_BLOCK_TRI_XN8.xn8   = scratch<F8>("s89_gridin.g8", (size_t)n * n * 384);
  NEXT_BLOCK_TRI_XN8.sc    = W(nextOut + ".leftNormInputScale");
  NEXT_BLOCK_TRI_XN8.of    = W(nextOut + ".leftNormInputOffset");
  NEXT_BLOCK_TRI_XN8.n     = n;
  NEXT_BLOCK_TRI_XN8.armed = true;
  NEXT_BLOCK_TRI_XN8.ready = false;
}

struct NextGridRow {
  std::string pre;
  std::string qkvgW;
  std::string biasW;
  F8* Q8 = nullptr;
  F8* K8 = nullptr;
  F8* Vt8 = nullptr;
  F8* G8 = nullptr;
  F8* bias8 = nullptr;
  int n = 0;
  int NK = 0;
  int NP_Q = 0;
  int heads = 0;
  bool armed = false;
  bool done = false;
  bool g4 = false;
};
inline LF_TLS NextGridRow NEXT_GRID_ROW{};
inline LF_TLS NextGridRow NEXT_GRID_COL{};

struct DeferGridColOut {
  const F8* g8 = nullptr;
  const F8* woWt = nullptr;
  float woInv = 1.f;
  int n = 0;
  bool armed = false;
  bool ready = false;
};
inline LF_TLS DeferGridColOut DEFER_GRID_COL_OUT{};

inline void flushDeferredGridColOut(float* pair) {
  if (DEFER_GRID_COL_OUT.ready) {
    launchGridOutAll384_8Hm(PAIR16, true, DEFER_GRID_COL_OUT.g8, DEFER_GRID_COL_OUT.woWt,
                            pair, DEFER_GRID_COL_OUT.n, 0, (size_t)DEFER_GRID_COL_OUT.n,
                            DEFER_GRID_COL_OUT.woInv, STREAM);
  }
  DEFER_GRID_COL_OUT = {};
}

inline void armNextGridRow(int n, int C, int heads, int D, const std::string& pre,
                           const std::string& qkvgW, const std::string& biasW) {
  (void)C; (void)D;
  const int Wd = 384;
  const int NK = (n + 63) / 64 * 64;
  const int NP_Q = ((n + 383) / 384) * 384;
  const size_t szPlane = (size_t)n * NK * Wd;
  const bool g4 = (n > 512);
  NEXT_GRID_ROW.pre   = pre;
  NEXT_GRID_ROW.qkvgW = qkvgW;
  NEXT_GRID_ROW.biasW = biasW;
  NEXT_GRID_ROW.Q8    = scratch<F8>("s89_gridin.q8",  szPlane);
  NEXT_GRID_ROW.K8    = scratch<F8>("s89_gridin.k8",  szPlane);
  NEXT_GRID_ROW.Vt8   = scratch<F8>("s89_gridin.vt8", szPlane);
  NEXT_GRID_ROW.G8    = scratch<F8>("s89_gridin.g8",  (size_t)n * n * (g4 ? 192 : Wd));
  NEXT_GRID_ROW.bias8 = scratch<F8>("s89_gridin.b8",  (size_t)heads * NP_Q * NK);
  NEXT_GRID_ROW.n     = n;
  NEXT_GRID_ROW.NK    = NK;
  NEXT_GRID_ROW.NP_Q  = NP_Q;
  NEXT_GRID_ROW.heads = heads;
  NEXT_GRID_ROW.armed = true;
  NEXT_GRID_ROW.done  = false;
  NEXT_GRID_ROW.g4    = g4;
}

inline void armNextGridCol(int n, int C, int heads, int D, const std::string& pre,
                           const std::string& qkvgW, const std::string& biasW) {
  (void)C; (void)D;
  const int Wd = 384;
  const int NK = (n + 63) / 64 * 64;
  const int NP_Q = ((n + 383) / 384) * 384;
  const size_t szPlane = (size_t)n * NK * Wd;
  const bool g4 = (n > 512);
  NEXT_GRID_COL.pre   = pre;
  NEXT_GRID_COL.qkvgW = qkvgW;
  NEXT_GRID_COL.biasW = biasW;
  NEXT_GRID_COL.Q8    = scratch<F8>("s89_gridin.q8",  szPlane);
  NEXT_GRID_COL.K8    = scratch<F8>("s89_gridin.k8",  szPlane);
  NEXT_GRID_COL.Vt8   = scratch<F8>("s89_gridin.vt8", szPlane);
  NEXT_GRID_COL.G8    = scratch<F8>("s89_gridin.g8",  (size_t)n * n * (g4 ? 192 : Wd));
  NEXT_GRID_COL.bias8 = scratch<F8>("s89_gridin.b8",  (size_t)heads * NP_Q * NK);
  NEXT_GRID_COL.n     = n;
  NEXT_GRID_COL.NK    = NK;
  NEXT_GRID_COL.NP_Q  = NP_Q;
  NEXT_GRID_COL.heads = heads;
  NEXT_GRID_COL.armed = true;
  NEXT_GRID_COL.done  = false;
  NEXT_GRID_COL.g4    = g4;
}

struct WB8 { const F8* wt = nullptr; const float* inv = nullptr; };
inline std::map<std::string, WB8>& cacheBias8() {
  static LF_TLS std::map<std::string, WB8> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}
inline const WB8& getBiasW8PerHead(const std::string& wname, int C) {
  std::string key = wname + ".sm89.bias8ph";
  auto& c = cacheBias8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  F8* o = poolAllocT<F8>((size_t)C * 16);
  float* inv = poolAllocT<float>(16);
  packBiasW8PerHead(Wh(wname), o, inv, C, STREAM);
  return c[key] = WB8{ o, inv };
}

// Pair transition C=384: 1-kernel fused in BOTH 8-bit (zero DRAM) and 16-bit (WM6 WN4, 96 KB, 0 spills, zero DRAM)!
// If PENDING_HEADS is armed by pairformerBlockAt, fuses single-track LN(new_pair) @ Wh16 -> pl[16, rows] (0 extra pair reads!).
inline bool pairTransition384(float* x, size_t rows, int C, int I, const std::string& pre) {
  if (!enabled() || C != 384 || (I % 64) != 0 || rows < 128) return false;
  if (I != 1536 && I != 768 && I != 384 && I != 256 && I != 128) return false;
  const bool doHeads = ((PENDING_HEADS.pl != nullptr || PENDING_HEADS.pl16 != nullptr) &&
                        !PENDING_HEADS.done && PENDING_HEADS.rows == rows);
  if (fp8Tensor()) {
    const W8& w1 = getFusedTransW1_8(pre, C, I);
    const W8& w2 = getFusedTransW2_8(pre, I, C);
    const bool doNextTri = false;
    F8* nextTriXn8 = doNextTri ? NEXT_BLOCK_TRI_XN8.xn8 : nullptr;
    const float* nextTriSc = doNextTri ? NEXT_BLOCK_TRI_XN8.sc : nullptr;
    const float* nextTriOf = doNextTri ? NEXT_BLOCK_TRI_XN8.of : nullptr;
    if (DEFER_GRID_COL_OUT.ready && (size_t)DEFER_GRID_COL_OUT.n * DEFER_GRID_COL_OUT.n == rows) {
      const bool xFuseIOk = (I == 1536) || (DEFER_GRID_COL_OUT.n >= 256 && I == 768);
      if (NEXT_BLOCK_TRI_ARM.armed && NEXT_BLOCK_TRI_ARM.n == DEFER_GRID_COL_OUT.n && xFuseIOk) {
        const size_t cs8 = NEXT_BLOCK_TRI_ARM.cs;
        half* t2 = scratch<half>("tri.t2whole", cs8 * 384);
        F8* a8   = scratch<F8>("tri.a8", cs8 * 384);
        F8* b8   = scratch<F8>("tri.b8", cs8 * 384);
        F8* t2Out = reinterpret_cast<F8*>(t2);
        const W8& wNextTri = getTriIn8(NEXT_BLOCK_TRI_ARM.nextOutPre, 384);
        const float* ebTri = doHeads ? PENDING_HEADS.extraBias : nullptr;
        half* pl16Tri = doHeads ? PENDING_HEADS.pl16 : nullptr;
        const bool t2OutU4 = false;
        launchGridOutColPairTransTriIn8_384(PAIR16, doHeads,
                                            DEFER_GRID_COL_OUT.g8, DEFER_GRID_COL_OUT.woWt, DEFER_GRID_COL_OUT.woInv,
                                            into(x), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                            w1.wt, w2.wt, DEFER_GRID_COL_OUT.n, NEXT_BLOCK_TRI_ARM.np, cs8, I,
                                            w1.inv / XN_SCALE, w2.inv,
                                            doHeads ? PENDING_HEADS.sc : nullptr,
                                            doHeads ? PENDING_HEADS.of : nullptr,
                                            doHeads ? PENDING_HEADS.W16 : nullptr,
                                            doHeads ? PENDING_HEADS.pl : nullptr,
                                            doHeads ? PENDING_HEADS.heads : 16,
                                            NEXT_BLOCK_TRI_ARM.mask,
                                            W(NEXT_BLOCK_TRI_ARM.nextOutPre + ".leftNormInputScale"),
                                            W(NEXT_BLOCK_TRI_ARM.nextOutPre + ".leftNormInputOffset"),
                                            wNextTri.wt, wNextTri.inv / XN_SCALE,
                                            a8, b8, t2Out, STREAM,
                                            doHeads ? PENDING_HEADS.W8 : nullptr,
                                            doHeads ? PENDING_HEADS.inv8 : nullptr,
                                            ebTri, pl16Tri, t2OutU4);
        DEFER_GRID_COL_OUT = {};
        if (doHeads) { PENDING_HEADS.done = true; if (ebTri) PENDING_HEADS.extraFused = true; if (pl16Tri) PENDING_HEADS.done16 = true; }
        NEXT_BLOCK_TRI_READY = { NEXT_BLOCK_TRI_ARM.nextOutPre, a8, b8, t2Out, NEXT_BLOCK_TRI_ARM.n, NEXT_BLOCK_TRI_ARM.np, true, t2OutU4 };
        NEXT_BLOCK_TRI_ARM = {};
        return true;
      }
      const bool doHeadsCol = doHeads && (PENDING_HEADS.pl != nullptr || (rows > 65536 && PENDING_HEADS.pl16 != nullptr));
      const float* ebCol = (doHeadsCol && rows > 65536) ? PENDING_HEADS.extraBias : nullptr;
      half* pl16Col = (doHeadsCol && rows > 65536) ? PENDING_HEADS.pl16 : nullptr;
      launchGridOutColPairTrans8_384(PAIR16, doHeadsCol,
                                     DEFER_GRID_COL_OUT.g8, DEFER_GRID_COL_OUT.woWt, DEFER_GRID_COL_OUT.woInv,
                                     into(x), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                     w1.wt, w2.wt, DEFER_GRID_COL_OUT.n, I, w1.inv / XN_SCALE, w2.inv,
                                     doHeadsCol ? PENDING_HEADS.sc : nullptr,
                                     doHeadsCol ? PENDING_HEADS.of : nullptr,
                                     doHeadsCol ? PENDING_HEADS.W16 : nullptr,
                                     doHeadsCol ? PENDING_HEADS.pl : nullptr, STREAM,
                                     nextTriXn8, nextTriSc, nextTriOf,
                                     doHeadsCol ? PENDING_HEADS.heads : 16,
                                     doHeadsCol ? PENDING_HEADS.W8 : nullptr,
                                     doHeadsCol ? PENDING_HEADS.inv8 : nullptr,
                                     ebCol, pl16Col);
      DEFER_GRID_COL_OUT = {};
      if (doHeadsCol) { PENDING_HEADS.done = true; if (ebCol) PENDING_HEADS.extraFused = true; if (pl16Col) PENDING_HEADS.done16 = true; }
      if (doNextTri) { NEXT_BLOCK_TRI_XN8.armed = false; NEXT_BLOCK_TRI_XN8.ready = true; }
      return true;
    }
    if (doHeads && (PENDING_HEADS.pl != nullptr || (rows > 65536 && PENDING_HEADS.pl16 != nullptr))) {
      const float* ebH = (rows > 65536) ? PENDING_HEADS.extraBias : nullptr;
      half* pl16H = (rows > 65536) ? PENDING_HEADS.pl16 : nullptr;
      launchFusedPairTrans8Heads_384(PAIR16, x, into(x),
                                     W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                     w1.wt, w2.wt,
                                     PENDING_HEADS.sc, PENDING_HEADS.of, PENDING_HEADS.W16, PENDING_HEADS.pl,
                                     rows, I, w1.inv / XN_SCALE, w2.inv, STREAM,
                                     nextTriXn8, nextTriSc, nextTriOf, PENDING_HEADS.heads,
                                     PENDING_HEADS.W8, PENDING_HEADS.inv8, ebH, pl16H);
      PENDING_HEADS.done = true;
      if (ebH) PENDING_HEADS.extraFused = true;
      if (pl16H) PENDING_HEADS.done16 = true;
      if (doNextTri) { NEXT_BLOCK_TRI_XN8.armed = false; NEXT_BLOCK_TRI_XN8.ready = true; }
    } else {
      if (rows <= 1024) {
        F8* g8 = scratch<F8>("sm89.st.g8", rows * (size_t)I);
        launchSmallTrans8_384(PAIR16, x, into(x),
                              W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                              w1.wt, w2.wt, g8, rows, I, w1.inv / XN_SCALE, w2.inv, STREAM);
        return true;
      }
      launchFusedPairTrans8_384(PAIR16, x, into(x),
                                W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                w1.wt, w2.wt, rows, I, w1.inv / XN_SCALE, w2.inv, STREAM);
    }
    return true;
  }
  const half* w1 = getFusedTransW1_H16(pre, C, I);
  const half* w2 = getFusedTransW2_H16(pre, I, C);
  if (doHeads) {
    launchFusedPairTransH16Heads_384(PAIR16, x, into(x),
                                     W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                     w1, w2,
                                     PENDING_HEADS.sc, PENDING_HEADS.of, PENDING_HEADS.W16, PENDING_HEADS.pl,
                                     rows, I, STREAM);
    PENDING_HEADS.done = true;
  } else {
    launchFusedPairTransH16_384(PAIR16, x, into(x),
                                W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                w1, w2, rows, I, STREAM);
  }
  return true;
}

inline void gridOutAdd8(const F8* X8, float* pairDst, size_t rows, int Wd, int C, const std::string& wname) {
  const W8& w = getWeight8_128x64(wname + ".sm89.go8", Wh(wname), Wd, C, 32.f);
  launchGemmAddPair8(PAIR16, X8, w.wt, pairDst, rows, Wd, C, w.inv, STREAM);
}
inline void gridOutAdd8TrCol(const F8* X8, float* pairDst, int n, size_t r0, size_t chunkRows, int Wd, int C, const std::string& wname) {
  const W8& w = getWeight8_128x64(wname + ".sm89.go8", Wh(wname), Wd, C, 32.f);
  launchGemmAddPair8TrCol(PAIR16, X8, w.wt, pairDst, n, r0, chunkRows, Wd, C, w.inv, STREAM);
}

// Triangle input 8-bit (Wave 14 256-thr register-A 128x384 for cs>=16384, else L2/R64; whole & blocked Rect)
inline bool triIn384_8(const float* pair, const float* mask, const std::string& pre,
                       F8* a8, F8* b8, void* t2, bool t2e4m3, int n, int np, size_t cs, bool tr) {
  if (!enabled() || !fp8Tensor() || !t2e4m3) return false;
  const W8& w = getTriIn8(pre, 384);
  if (cs >= 16384) {
    const F8* preXn8 = nullptr;
    if (!tr && NEXT_BLOCK_TRI_XN8.ready && NEXT_BLOCK_TRI_XN8.nextOutPre == pre && NEXT_BLOCK_TRI_XN8.n == n) {
      preXn8 = NEXT_BLOCK_TRI_XN8.xn8;
      NEXT_BLOCK_TRI_XN8 = {};
    }
    launchTriInFused8Reg_384(PAIR16, tr, pair, mask,
                             W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                             w.wt, a8, b8, (F8*)t2, n, np, cs, w.inv / XN_SCALE, STREAM, preXn8);
    return true;
  }
  if (cs >= 262144) {
    F8* slot8 = scratch<F8>("tri.s89_slot8", l2SlotElems8());
    launchTriInFused8L2_384(PAIR16, tr, pair, mask,
                            W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                            w.wt, a8, b8, (F8*)t2, slot8, n, np, cs, w.inv / XN_SCALE, STREAM);
  } else {
    launchTriInFused8_384(PAIR16, tr, pair, mask,
                          W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                          w.wt, a8, b8, (F8*)t2, n, np, cs, w.inv / XN_SCALE, STREAM);
  }
  return true;
}
inline bool triIn384_8Rect(const float* pair, const float* mask, const std::string& pre,
                           F8* a8, F8* b8, F8* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs, bool tr, int mode) {
  if (!enabled() || !fp8Tensor()) return false;
  const W8& w = getTriIn8(pre, 384);
  launchTriInFused8Rect_384(PAIR16, tr, mode, pair, mask,
                            W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                            w.wt, a8, b8, t2, n, i0, j0, wRow, wCol, cs, w.inv / XN_SCALE, STREAM);
  return true;
}

// Triangle input 16-bit (1-kernel fused LN + GEMM + gate + pad)
inline bool triIn384_H16(const float* pair, const float* mask, const std::string& pre,
                         __nv_bfloat16* ab, __nv_bfloat16* bb, half* t2, int n, int np, size_t cs, bool tr) {
  if (!enabled() || fp8Tensor()) return false;
  const half* w = getTriInH16(pre, 384);
  launchTriInFusedH16_384(PAIR16, tr, pair, mask,
                          W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                          w, ab, bb, t2, n, np, cs, STREAM);
  return true;
}

// Triangle input 16-bit V2 (L2-staged 128x128x32 2b for cs>=262144, else 3-stage R64; scaled FP16 for LtF16 NT)
inline bool triIn384_H16_F16(const float* pair, const float* mask, const std::string& pre,
                             half* ah, half* bh, half* t2, int n, int np, size_t cs, bool tr, float abScale) {
  if (!enabled() || fp8Tensor()) return false;
  const half* w = getTriInH16(pre, 384);
  if (cs >= 262144) {
    half* slot16 = scratch<half>("tri.s89_slot16", l2SlotElems16());
    launchTriInFusedH16L2_384(PAIR16, tr, pair, mask,
                              W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                              w, ah, bh, t2, slot16, n, np, cs, abScale, STREAM);
  } else {
    launchTriInFusedH16V2_384(PAIR16, tr, pair, mask,
                              W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                              w, ah, bh, t2, n, np, cs, abScale, STREAM);
  }
  return true;
}
inline bool triIn384_H16Rect(const float* pair, const float* mask, const std::string& pre,
                             half* ah, half* bh, half* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs,
                             bool tr, int mode, float abScale) {
  if (!enabled() || fp8Tensor()) return false;
  const half* w = getTriInH16(pre, 384);
  launchTriInFusedH16V2Rect_384(PAIR16, tr, mode, pair, mask,
                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                w, ah, bh, t2, n, i0, j0, wRow, wCol, cs, abScale, STREAM);
  return true;
}

// Triangle output 8-bit E4M3-prod (NC=128 mma8h 3-stage, halves prod DRAM; whole & blocked Rect!)
inline bool triOut384_E4Rect(bool t2e4m3, const void* prod, const std::string& pre,
                             const void* t2, float* pair, int n, int i0, int j0, int wRow, int wCol, float eps) {
  if (!enabled() || !fp8Tensor()) return false;
  const float* sc = W(pre + ".centerNormScale");
  const float* of = W(pre + ".centerNormOffset");
  const W8& w = getWeight8_128x64(pre + ".outputProjection.sm89.to128", Wh(pre + ".outputProjection"), 384, 384, 32.f);
  launchTriOut8E4Rect_384(PAIR16, t2e4m3, prod, sc, of, w.wt, t2, pair, n, i0, j0, wRow, wCol, w.inv / XN_SCALE, eps, STREAM);
  return true;
}
inline bool triOut384_E4(bool t2e4m3, const void* prod, const std::string& pre,
                         const void* t2, float* pair, int n, int np, float eps, bool t2IsU4 = false) {
  if (!enabled() || !fp8Tensor()) return false;
  if (NEXT_TRI_IN.armed && !NEXT_TRI_IN.done && t2e4m3 &&
      NEXT_TRI_IN.n == n && NEXT_TRI_IN.np == np) {
    const W8& wOut = getWeight8_128x64(pre + ".outputProjection.sm89.to128", Wh(pre + ".outputProjection"), 384, 384, 32.f);
    const W8& wIn  = getTriIn8(NEXT_TRI_IN.pre, 384);
    launchTriOutInFused8_384(PAIR16, (const F8*)prod,
                             W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                             wOut.wt, (const F8*)t2, pair,
                             NEXT_TRI_IN.mask,
                             W(NEXT_TRI_IN.pre + ".leftNormInputScale"), W(NEXT_TRI_IN.pre + ".leftNormInputOffset"),
                             wIn.wt, NEXT_TRI_IN.a8, NEXT_TRI_IN.b8, NEXT_TRI_IN.t2In,
                             n, np, NEXT_TRI_IN.cs, wOut.inv / XN_SCALE, eps, wIn.inv / XN_SCALE, STREAM,
                             t2IsU4, NEXT_TRI_IN.t2InU4);
    NEXT_TRI_IN.armed = false;
    NEXT_TRI_IN.done = true;
    return true;
  }
  if (NEXT_GRID_ROW.armed && !NEXT_GRID_ROW.done && t2e4m3 && NEXT_GRID_ROW.n == n) {
    zeroBias8TailOnce(NEXT_GRID_ROW.bias8, n, NEXT_GRID_ROW.NK, NEXT_GRID_ROW.NP_Q, NEXT_GRID_ROW.heads);
    const W8& wOut = getWeight8_128x64(pre + ".outputProjection.sm89.to128", Wh(pre + ".outputProjection"), 384, 384, 32.f);
    const W8& wq   = getWeight8_128x64(NEXT_GRID_ROW.qkvgW + ".sm89.qkvg8", Wh(NEXT_GRID_ROW.qkvgW), 384, 4 * 384, 32.f);
    const WB8& wb  = getBiasW8PerHead(NEXT_GRID_ROW.biasW, 384);
    const float qScaleLog2e = (1.f / sqrtf(32.f)) * 1.4426950408889634f;
    launchTriOutGridRowIn8_384(PAIR16, (const F8*)prod,
                               W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                               wOut.wt, (const F8*)t2, pair,
                               W(NEXT_GRID_ROW.pre + ".actNormScale"), W(NEXT_GRID_ROW.pre + ".actNormOffset"),
                               wq.wt, wb.wt, wb.inv,
                               NEXT_GRID_ROW.Q8, NEXT_GRID_ROW.K8, NEXT_GRID_ROW.Vt8, NEXT_GRID_ROW.G8, NEXT_GRID_ROW.bias8,
                               n, np, NEXT_GRID_ROW.NK, NEXT_GRID_ROW.NP_Q, NEXT_GRID_ROW.heads, (size_t)np * np,
                               wOut.inv / XN_SCALE, eps, wq.inv / XN_SCALE, qScaleLog2e, STREAM,
                               NEXT_GRID_ROW.g4, t2IsU4);
    NEXT_GRID_ROW.armed = false;
    NEXT_GRID_ROW.done = true;
    return true;
  }
  return triOut384_E4Rect(t2e4m3, prod, pre, t2, pair, n, 0, 0, np, np, eps);
}

// Triangle output 16-bit V2 (NC=64 mma16816h 3-stage, full 128B coalescing; whole & blocked Rect!)
inline bool triOut384_H16V2(const half* prod, const std::string& pre,
                            const half* t2, float* pair, int n, int i0, int j0, int wRow, int wCol, float eps) {
  if (!enabled() || fp8Tensor()) return false;
  const float* sc = W(pre + ".centerNormScale");
  const float* of = W(pre + ".centerNormOffset");
  const half* w = getTriOutH16_64(pre, Wh(pre + ".outputProjection"), 384);
  launchTriOutH16V2_384(PAIR16, prod, sc, of, w, t2, pair, n, i0, j0, wRow, wCol, eps, STREAM);
  return true;
}

inline bool triOut384(bool prodBf16, bool t2e4m3, const void* prod, const std::string& pre,
                      const void* t2, float* pair, int n, int np, float eps = 1e-5f) {
  if (!enabled()) return false;
  const float* sc = W(pre + ".centerNormScale");
  const float* of = W(pre + ".centerNormOffset");
  const half* Wout = Wh(pre + ".outputProjection");
  if (fp8Tensor()) {
    const W8& w = getTriOut8(pre, Wout, 384);
    launchTriOut8_384(PAIR16, prodBf16, t2e4m3, prod, sc, of, w.wt, t2, pair, n, np, w.inv / XN_SCALE, STREAM);
  } else {
    if (t2e4m3) return false;
    if (!prodBf16) return triOut384_H16V2((const half*)prod, pre, (const half*)t2, pair, n, 0, 0, np, np, eps);
    const half* w = getTriOutH16(pre, Wout, 384);
    launchTriOutH16_384(PAIR16, prodBf16, prod, sc, of, w, (const half*)t2, pair, n, np, STREAM, eps);
  }
  return true;
}

// Complete fused 8-bit Grid Attention pipeline for C=384, heads=12, D=32 (Wd=384)
// Wave 14: consumes fused triOut+gridRow inputs when ready; otherwise runs bias8 + Flash8AllHmBias8 when R == n!
inline bool gridAttn8_384(float* pair, const float* mask, int n, int C, int heads, int D,
                          const std::string& pre, bool tr, bool swapBias,
                          const std::string& qkvgWName, const std::string& biasPad16WName) {
  if (!enabled() || !fp8Tensor() || C != 384 || heads != 12 || D != 32) return false;
  if (!MASK_ALL_ONES && mask) return false;
  if (hasW(pre + ".gatingQueryBias") || hasW(pre + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);
  if (glo != 0 || ghi != n) return false;

  auto runRowOutOrColFuse = [&](const F8* g8, const W8& wo) {
    if (!tr && NEXT_GRID_COL.armed && !NEXT_GRID_COL.done && NEXT_GRID_COL.n == n) {
      zeroBias8TailOnce(NEXT_GRID_COL.bias8, n, NEXT_GRID_COL.NK, NEXT_GRID_COL.NP_Q, NEXT_GRID_COL.heads);
      const W8& wqCol  = getWeight8_128x64(NEXT_GRID_COL.qkvgW + ".sm89.qkvg8", Wh(NEXT_GRID_COL.qkvgW), C, 4 * 384, 32.f);
      const WB8& wbCol = getBiasW8PerHead(NEXT_GRID_COL.biasW, C);
      const float qScaleLog2e = (1.f / sqrtf(32.f)) * 1.4426950408889634f;
      launchGridOutRowColIn8_384(PAIR16, g8, wo.wt, into(pair),
                                 W(NEXT_GRID_COL.pre + ".actNormScale"), W(NEXT_GRID_COL.pre + ".actNormOffset"),
                                 wqCol.wt, wbCol.wt, wbCol.inv,
                                 NEXT_GRID_COL.Q8, NEXT_GRID_COL.K8, NEXT_GRID_COL.Vt8, NEXT_GRID_COL.G8, NEXT_GRID_COL.bias8,
                                 n, NEXT_GRID_COL.NK, NEXT_GRID_COL.NP_Q, NEXT_GRID_COL.heads,
                                 wo.inv, wqCol.inv / XN_SCALE, qScaleLog2e, STREAM, NEXT_GRID_COL.g4);
      NEXT_GRID_COL.armed = false;
      NEXT_GRID_COL.done = true;
      return;
    }
    launchGridOutAll384_8Hm(PAIR16, false, g8, wo.wt, into(pair), n, 0, (size_t)n, wo.inv, STREAM);
  };

  auto runColOutOrDefer = [&](const F8* g8, const W8& wo, bool trOutFlag) {
    if (tr && trOutFlag && DEFER_GRID_COL_OUT.armed && !DEFER_GRID_COL_OUT.ready && DEFER_GRID_COL_OUT.n == n) {
      DEFER_GRID_COL_OUT.g8    = g8;
      DEFER_GRID_COL_OUT.woWt  = wo.wt;
      DEFER_GRID_COL_OUT.woInv = wo.inv;
      DEFER_GRID_COL_OUT.armed = false;
      DEFER_GRID_COL_OUT.ready = true;
      return;
    }
    launchGridOutAll384_8Hm(PAIR16, trOutFlag, g8, wo.wt, into(pair), n, 0, (size_t)n, wo.inv, STREAM);
  };

  if (NEXT_GRID_ROW.done && !tr && NEXT_GRID_ROW.pre == pre && NEXT_GRID_ROW.n == n) {
    const int Wd = 384;
    F8* g8 = scratch<F8>("grid.s89_out8", (size_t)n * n * Wd);
    const W8& wo = getWeight8_128x64(pre + ".outputProjection.sm89.go8", Wh(pre + ".outputProjection"), Wd, C, 32.f);
    launchFlash8AllHmBias8(NEXT_GRID_ROW.Q8, NEXT_GRID_ROW.K8, NEXT_GRID_ROW.Vt8, NEXT_GRID_ROW.G8,
                           NEXT_GRID_ROW.bias8, NEXT_GRID_ROW.NP_Q, g8, n, NEXT_GRID_ROW.NK, heads, (size_t)n, STREAM,
                           NEXT_GRID_ROW.g4);
    NEXT_GRID_ROW = {};
    runRowOutOrColFuse(g8, wo);
    return true;
  }

  if (NEXT_GRID_COL.done && tr && NEXT_GRID_COL.pre == pre && NEXT_GRID_COL.n == n) {
    const int Wd = 384;
    const bool useTriP8 = DEFER_GRID_COL_OUT.armed &&
                          NEXT_BLOCK_TRI_ARM.armed && NEXT_BLOCK_TRI_ARM.n == n;
    F8* g8 = useTriP8 ? scratch<F8>("tri.p8", NEXT_BLOCK_TRI_ARM.cs * Wd)
                      : scratch<F8>("grid.s89_out8", (size_t)n * n * Wd);
    const W8& wo = getWeight8_128x64(pre + ".outputProjection.sm89.go8", Wh(pre + ".outputProjection"), Wd, C, 32.f);
    launchFlash8AllHmBias8(NEXT_GRID_COL.Q8, NEXT_GRID_COL.K8, NEXT_GRID_COL.Vt8, NEXT_GRID_COL.G8,
                           NEXT_GRID_COL.bias8, NEXT_GRID_COL.NP_Q, g8, n, NEXT_GRID_COL.NK, heads, (size_t)n, STREAM,
                           NEXT_GRID_COL.g4);
    NEXT_GRID_COL = {};
    const bool trOutFlag = tr && !RESIDUAL_UNTRANSPOSED;
    runColOutOrDefer(g8, wo, trOutFlag);
    return true;
  }

  const bool lean = shortPair(pairs, C);
  const int Wd = 384, NK = (n + 63) / 64 * 64, stride = (n + 7) / 8 * 8;
  const size_t perRow = (size_t)NK * Wd * 5;
  size_t maxR = (size_t)n;
  size_t heldB = sharedHeldBytes({ "grid.s89_q8", "grid.s89_k8", "grid.s89_vt8", "grid.s89_g8", "grid.s89_out8",
                                   "grid.s89_bias", "grid.s89_bias8", "tri.a8", "tri.b8", "tri.p8", "tri.t2whole",
                                   "s89_gridin.q8", "s89_gridin.k8", "s89_gridin.vt8", "s89_gridin.g8", "s89_gridin.b8" });
  size_t fB = 0, tB = 0; deviceMemInfo(&fB, &tB);
  size_t keepB = spareKept(tB, 16) + LEVER_FLOOR + othersReserved("sm89.grid8.rows");
  size_t availB = (fB + heldB > keepB) ? (fB + heldB - keepB) : 0;
  size_t R = std::max<size_t>(1, std::min<size_t>(maxR, availB / std::max<size_t>(perRow, 1)));

  const W8& wq = getWeight8_128x64(qkvgWName + ".sm89.qkvg8", Wh(qkvgWName), C, 4 * Wd, 32.f);
  const W8& wo = getWeight8_128x64(pre + ".outputProjection.sm89.go8", Wh(pre + ".outputProjection"), Wd, C, 32.f);
  const float scale = 1.f / sqrtf((float)D);
  const float qScaleLog2e = scale * 1.4426950408889634f;
  const bool trOut = tr && !RESIDUAL_UNTRANSPOSED;
  const bool useBias8 = (R == (size_t)n) && (!tr || swapBias);

  if (useBias8) {
    const int NP_Q = ((n + 383) / 384) * 384;
    F8* bias8 = scratch<F8>("grid.s89_bias8", (size_t)heads * NP_Q * NK);
    zeroBias8TailOnce(bias8, n, NK, NP_Q, heads);
    F8* Q8  = scratch<F8>("grid.s89_q8",   (size_t)n * n * Wd);
    F8* K8  = scratch<F8>("grid.s89_k8",   (size_t)n * NK * Wd);
    F8* Vt8 = scratch<F8>("grid.s89_vt8",  (size_t)n * Wd * NK);
    F8* G8  = scratch<F8>("grid.s89_g8",   (size_t)n * n * Wd);
    const bool useTriP8 = tr && DEFER_GRID_COL_OUT.armed &&
                          NEXT_BLOCK_TRI_ARM.armed && NEXT_BLOCK_TRI_ARM.n == n;
    F8* g8  = useTriP8 ? scratch<F8>("tri.p8", NEXT_BLOCK_TRI_ARM.cs * Wd)
                       : scratch<F8>("grid.s89_out8", (size_t)n * n * Wd);
    const WB8& wb = getBiasW8PerHead(biasPad16WName, C);
    launchLnQkvgBias8Reg_384(PAIR16, tr, tr && swapBias, true, true, pair,
                             W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                             wq.wt, wb.wt, wb.inv, Q8, K8, Vt8, G8, bias8,
                             n, NK, NP_Q, heads, stride, 0, (size_t)n,
                             wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    launchFlash8AllHmBias8(Q8, K8, Vt8, G8, bias8, NP_Q, g8, n, NK, heads, (size_t)n, STREAM);
    if (!tr) runRowOutOrColFuse(g8, wo);
    else     runColOutOrDefer(g8, wo, trOut);
    if (lean && !DEFER_GRID_COL_OUT.ready) releaseScratch({ "grid.s89_q8", "grid.s89_k8", "grid.s89_vt8", "grid.s89_g8", "grid.s89_out8", "grid.s89_bias", "grid.s89_bias8", "grid.s89_slot8" });
    return true;
  }

  half* bias = scratch<half>("grid.s89_bias", (size_t)heads * n * stride);
  const size_t allocRows = std::min(R, (size_t)n);
  F8* Q8  = scratch<F8>("grid.s89_q8",   allocRows * n * Wd);
  F8* K8  = scratch<F8>("grid.s89_k8",   allocRows * n * Wd);
  F8* Vt8 = scratch<F8>("grid.s89_vt8",  allocRows * Wd * NK);
  F8* G8  = scratch<F8>("grid.s89_g8",   allocRows * n * Wd);
  F8* g8  = scratch<F8>("grid.s89_out8", allocRows * n * Wd);

  const bool useReg = (n >= 256);
  const bool useL2 = !useReg && (n >= 512);
  F8* slot8 = useL2 ? scratch<F8>("grid.s89_slot8", l2SlotElems8()) : nullptr;

  if (R == (size_t)n) {
    const WB8& wb = getBiasW8PerHead(biasPad16WName, C);
    if (useReg) {
      launchLnQkvgBias8Reg_384(PAIR16, tr, tr && swapBias, true, false, pair,
                               W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                               wq.wt, wb.wt, wb.inv, Q8, K8, Vt8, G8, bias,
                               n, NK, 0, heads, stride, 0, (size_t)n,
                               wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    } else if (useL2) {
      launchLnQkvgBias8L2_384(PAIR16, tr, tr && swapBias, true, pair,
                              W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                              wq.wt, wb.wt, wb.inv, Q8, K8, Vt8, G8, bias, slot8,
                              n, NK, heads, stride, 0, (size_t)n,
                              wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    } else {
      launchLnQkvgBias8HM_384(PAIR16, tr, tr && swapBias, true, pair,
                              W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                              wq.wt, wb.wt, wb.inv, Q8, K8, Vt8, G8, bias,
                              n, NK, heads, stride, 0, (size_t)n,
                              wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    }
    launchFlash8AllHm(Q8, K8, Vt8, G8, bias, stride, g8, n, NK, heads, (size_t)n, STREAM);
    launchGridOutAll384_8Hm(PAIR16, trOut, g8, wo.wt, into(pair), n, 0, (size_t)n, wo.inv, STREAM);
    if (lean) releaseScratch({ "grid.s89_q8", "grid.s89_k8", "grid.s89_vt8", "grid.s89_g8", "grid.s89_out8", "grid.s89_bias", "grid.s89_bias8", "grid.s89_slot8" });
    return true;
  }

  // Chunked ALL-HM path (fallback when R < n): compute bias once (no norm8!), then chunk ALL-HM!
  launchLnNormHeads8_384(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                         Wh(biasPad16WName), nullptr, bias, n, heads, stride, false, tr && swapBias, STREAM);
  for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
    size_t rows = std::min(R, (size_t)n - r0);
    if (useReg) {
      launchLnQkvgBias8Reg_384(PAIR16, tr, tr && swapBias, false, false, pair,
                               W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                               wq.wt, nullptr, nullptr, Q8, K8, Vt8, G8, bias,
                               n, NK, 0, heads, stride, r0, rows,
                               wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    } else if (useL2) {
      launchLnQkvgBias8L2_384(PAIR16, tr, tr && swapBias, false, pair,
                              W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                              wq.wt, nullptr, nullptr, Q8, K8, Vt8, G8, bias, slot8,
                              n, NK, heads, stride, r0, rows,
                              wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    } else {
      launchLnQkvgBias8HM_384(PAIR16, tr, tr && swapBias, false, pair,
                              W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                              wq.wt, nullptr, nullptr, Q8, K8, Vt8, G8, bias,
                              n, NK, heads, stride, r0, rows,
                              wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    }
    launchFlash8AllHm(Q8, K8, Vt8, G8, bias, stride, g8, n, NK, heads, rows, STREAM);
    launchGridOutAll384_8Hm(PAIR16, trOut, g8, wo.wt, into(pair), n, r0, rows, wo.inv, STREAM);
  }
  if (lean) releaseScratch({ "grid.s89_q8", "grid.s89_k8", "grid.s89_vt8", "grid.s89_g8", "grid.s89_out8", "grid.s89_bias", "grid.s89_bias8", "grid.s89_slot8" });
  return true;
}

// Complete fused ALL-HEAD-MAJOR 16-bit Grid Attention pipeline for C=384, heads=12, D=32 (181.5 TF flash + 712 GB/s gridOut!)
// Handles BOTH whole (R == n) and chunked (R < n, Structural Refiner nStruct=2000..2800), AND BOTH bf16 and f32 pairs!
inline bool gridAttnH16_384(float* pair, const float* mask, int n, int C, int heads, int D,
                            const std::string& pre, bool tr, bool swapBias,
                            const std::string& qkvgWName, const std::string& biasPad16WName) {
  if (!enabled() || fp8Tensor() || C != 384 || heads != 12 || D != 32) return false;
  if (!MASK_ALL_ONES && mask) return false;
  if (hasW(pre + ".gatingQueryBias") || hasW(pre + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  const bool lean = shortPair(pairs, C);
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);
  if (glo != 0 || ghi != n) return false;
  const int Wd = 384, stride = (n + 7) / 8 * 8;
  const size_t perRow = (size_t)n * 5 * Wd * 2;
  size_t maxR = lean ? std::min<size_t>(n, 1536) : (size_t)n;
  size_t heldB = sharedHeldBytes({ "grid.s89_16_q", "grid.s89_16_k", "grid.s89_16_v", "grid.s89_16_g", "grid.s89_16_out",
                                   "grid.bias", "tri.ah", "tri.bh", "tri.ph", "tri.abf", "tri.bbf", "tri.pbf", "tri.t2whole" });
  size_t fB = 0, tB = 0; deviceMemInfo(&fB, &tB);
  size_t keepB = spareKept(tB, 16) + LEVER_FLOOR + othersReserved("sm89.grid16.rows");
  size_t availB = (fB + heldB > keepB) ? (fB + heldB - keepB) : 0;
  size_t R = std::max<size_t>(1, std::min<size_t>(maxR, availB / std::max<size_t>(perRow, 1)));
  const half* wq = getWeightH16_128x32(qkvgWName + ".sm89.qkvgh16", Wh(qkvgWName), C, 4 * Wd);
  const half* wo = getWeightH16_128x32(pre + ".outputProjection.sm89.go16", Wh(pre + ".outputProjection"), Wd, C);
  const size_t allocRows = std::min(R, (size_t)n);
  half* Q16   = scratch<half>("grid.s89_16_q",   allocRows * n * Wd);
  half* K16   = scratch<half>("grid.s89_16_k",   allocRows * n * Wd);
  half* V16   = scratch<half>("grid.s89_16_v",   allocRows * n * Wd);
  half* G16   = scratch<half>("grid.s89_16_g",   allocRows * n * Wd);
  half* out16 = scratch<half>("grid.s89_16_out", allocRows * n * Wd);
  half* bias  = scratch<half>("grid.bias",       (size_t)heads * n * stride);
  const float qScaleLog2e = (1.f / sqrtf((float)D)) * 1.4426950408889634f;
  const bool trOut = tr && !RESIDUAL_UNTRANSPOSED;
  const bool useL2 = (n >= 512);
  half* slot16 = useL2 ? scratch<half>("grid.s89_slot16", l2SlotElems16()) : nullptr;

  if (R == (size_t)n) {
    if (useL2) {
      launchLnQkvgBiasH16L2_384(PAIR16, tr, tr && swapBias, true, pair,
                                W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                wq, Wh(biasPad16WName), Q16, K16, V16, G16, bias, slot16,
                                n, heads, stride, 0, (size_t)n, qScaleLog2e, STREAM);
    } else {
      launchLnQkvgBiasH16HM_384(PAIR16, tr, tr && swapBias, true, pair,
                                W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                wq, Wh(biasPad16WName), Q16, K16, V16, G16, bias,
                                n, heads, stride, 0, (size_t)n, qScaleLog2e, STREAM);
    }
    launchFlash16_D32_AllHm(Q16, K16, V16, G16, bias, stride, out16, n, heads, (size_t)n, STREAM);
    launchGridOutAll384_H16Hm(PAIR16, trOut, out16, wo, into(pair), n, 0, (size_t)n, STREAM);
    if (lean) releaseScratch({ "grid.s89_16_q", "grid.s89_16_k", "grid.s89_16_v", "grid.s89_16_g", "grid.s89_16_out", "grid.bias", "grid.s89_slot16" });
    return true;
  }

  launchLnNormHeads8_384(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                         Wh(biasPad16WName), nullptr, bias, n, heads, stride, false, tr && swapBias, STREAM);
  for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
    size_t rows = std::min(R, (size_t)n - r0);
    if (useL2) {
      launchLnQkvgBiasH16L2_384(PAIR16, tr, tr && swapBias, false, pair,
                                W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                wq, nullptr, Q16, K16, V16, G16, bias, slot16,
                                n, heads, stride, r0, rows, qScaleLog2e, STREAM);
    } else {
      launchLnQkvgBiasH16HM_384(PAIR16, tr, tr && swapBias, false, pair,
                                W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                wq, nullptr, Q16, K16, V16, G16, bias,
                                n, heads, stride, r0, rows, qScaleLog2e, STREAM);
    }
    launchFlash16_D32_AllHm(Q16, K16, V16, G16, bias, stride, out16, n, heads, rows, STREAM);
    launchGridOutAll384_H16Hm(PAIR16, trOut, out16, wo, into(pair), n, r0, rows, STREAM);
  }
  if (lean) releaseScratch({ "grid.s89_16_q", "grid.s89_16_k", "grid.s89_16_v", "grid.s89_16_g", "grid.s89_16_out", "grid.bias", "grid.s89_slot16" });
  return true;
}

// Complete 8-bit Diffusion Attention block: diffQkvg8 -> flash8_D48_Out8 -> Transition2
inline bool diffAttn8_D48_FromX8(const F8* x8, half* att, const half* bias, int stride, const float* qBias,
                                 int n, int NS, const std::string& B, const std::string& wqName, float outAlpha,
                                 const F8* bias8 = nullptr, int bias8NPQ = 0) {
  if (!enabled() || !fp8Tensor() || n <= 0 || NS <= 0) return false;
  const int C = 768, W = 768, NK = (n + 63) / 64 * 64;
  const size_t rows = (size_t)NS * n;
  const bool g4Diff = false;
  const W8& wq = getWeight8_128x64(wqName + ".sm89.d8", Wh(wqName), C, 4 * W, 32.f);
  F8* Q8  = scratch<F8>("sm89.diff.q8",  rows * W);
  F8* K8  = scratch<F8>("sm89.diff.k8",  (size_t)NS * 16 * NK * 64);
  F8* Vt8 = scratch<F8>("sm89.diff.vt8", (size_t)NS * W * NK);
  F8* G8  = scratch<F8>("sm89.diff.g8a", g4Diff ? ((rows * W) >> 1) : (rows * W));
  F8* o8  = scratch<F8>("sm89.diff.o8",  rows * W);
  const float qScaleLog2e = (1.f / sqrtf(48.f)) * 1.4426950408889634f;
  launchDiffQkvg8_768(x8, wq.wt, qBias, Q8, K8, Vt8, G8, n, NK, NS, wq.inv, qScaleLog2e, STREAM, g4Diff);
  launchFlash8_D48_Out8(Q8, K8, Vt8, G8, bias, stride, o8, n, NK, 16, NS, STREAM, bias8, bias8NPQ, g4Diff);
  const W8& w2 = getWeight8_128x64(B + ".Transition2.sm89.d8", Wh(B + ".Transition2"), W, C, 32.f);
  constexpr size_t smallCap = 7500u;
  if (rows <= smallCap) launchDiffGemm8_64x64(o8, w2.wt, att, rows, W, C, w2.inv * outAlpha, STREAM);
  else                  launchDiffGemm8(o8, w2.wt, att, rows, W, C, w2.inv * outAlpha, STREAM);
  return true;
}
inline bool diffAttn8_D48_FusedAdaLn(const F8* x8, float* act, const half* gate, int ldg,
                                     const half* scale, const half* shift, int lds,
                                     F8* out8, float* partials, unsigned* doneCnt,
                                     const half* bias, int stride, const float* qBias,
                                     int n, int NS, const std::string& B, const std::string& wqName,
                                     float outAlpha, bool raw,
                                     const F8* bias8 = nullptr, int bias8NPQ = 0) {
  if (!enabled() || !fp8Tensor() || n <= 0 || NS <= 0) return false;
  const int C = 768, W = 768, NK = (n + 63) / 64 * 64;
  const size_t rows = (size_t)NS * n;
  const bool g4Diff = false;
  const W8& wq = getWeight8_128x64(wqName + ".sm89.d8", Wh(wqName), C, 4 * W, 32.f);
  F8* Q8  = scratch<F8>("sm89.diff.q8",  rows * W);
  F8* K8  = scratch<F8>("sm89.diff.k8",  (size_t)NS * 16 * NK * 64);
  F8* Vt8 = scratch<F8>("sm89.diff.vt8", (size_t)NS * W * NK);
  F8* G8  = scratch<F8>("sm89.diff.g8a", g4Diff ? ((rows * W) >> 1) : (rows * W));
  F8* o8  = scratch<F8>("sm89.diff.o8",  rows * W);
  const float qScaleLog2e = (1.f / sqrtf(48.f)) * 1.4426950408889634f;
  launchDiffQkvg8_768(x8, wq.wt, qBias, Q8, K8, Vt8, G8, n, NK, NS, wq.inv, qScaleLog2e, STREAM, g4Diff);
  launchFlash8_D48_Out8(Q8, K8, Vt8, G8, bias, stride, o8, n, NK, 16, NS, STREAM, bias8, bias8NPQ, g4Diff);
  const W8& w2 = getWeight8_128x64(B + ".Transition2.sm89.d8", Wh(B + ".Transition2"), W, C, 32.f);
  launchDiffGemmGatedAddAdaLn8(o8, w2.wt, act, gate, ldg, scale, shift, lds, out8, partials, doneCnt,
                               rows, W, n, w2.inv * outAlpha, raw, true, STREAM);
  return true;
}
inline bool diffAttn8_D48(const half* x, half* att, const half* bias, int stride, const float* qBias,
                          int n, int NS, const std::string& B, const std::string& wqName, float outAlpha) {
  if (!enabled() || !fp8Tensor() || n <= 0 || NS <= 0) return false;
  const size_t rows = (size_t)NS * n;
  F8* x8 = scratch<F8>("sm89.diff.x8", rows * 768);
  launchQuantHalfToF8(x, x8, rows * 768, 1.f, STREAM);
  return diffAttn8_D48_FromX8(x8, att, bias, stride, qBias, n, NS, B, wqName, outAlpha);
}

// Diffusion high-throughput GEMM wrappers (C=768, I=1536)
inline bool diffLinearH16(const half* X, half* Y, size_t rows, int K, int N, const std::string& wname, float alpha = 1.f) {
  if (!enabled() || (K != 768 && K != 1536) || (N % 128) != 0 || rows == 0) return false;
  const half* w = getWeightH16_128x32(wname + ".sm89.dh16", Wh(wname), K, N);
  if (rows <= 3600 && N <= 768) launchDiffGemmH16_64x64(X, w, Y, rows, K, N, alpha, STREAM);
  else                          launchDiffGemmH16(X, w, Y, rows, K, N, alpha, STREAM);
  return true;
}
inline bool diffTransUpH16(const half* xn, half* gated, size_t rows, int C, int I, const std::string& pre, const std::string& w1name) {
  if (!enabled() || C != 768 || (I % 64) != 0 || rows == 0) return false;
  const half* w = getTransUpH16(pre + ".diff", w1name, C, I);
  launchTransUpH16_768(xn, w, gated, rows, I, STREAM);
  return true;
}
inline bool diffLinear8(const half* X, half* Y, size_t rows, int K, int N, const std::string& wname, float alpha = 1.f) {
  if (!enabled() || !fp8Tensor() || (K != 768 && K != 1536) || (N % 128) != 0 || rows == 0) return false;
  const W8& w = getWeight8_128x64(wname + ".sm89.d8", Wh(wname), K, N, 32.f);
  F8* X8 = scratch<F8>("sm89.diff.x8", rows * K);
  launchQuantHalfToF8(X, X8, rows * K, 1.f, STREAM);
  constexpr size_t smallCap = 65535u;
  if (rows <= smallCap && N <= 768) launchDiffGemm8_64x64(X8, w.wt, Y, rows, K, N, w.inv * alpha, STREAM);
  else                              launchDiffGemm8(X8, w.wt, Y, rows, K, N, w.inv * alpha, STREAM);
  return true;
}
inline const W8& getAtomFfnW1_8(const std::string& w1name, int C, int I) {
  std::string key = w1name + ".sm89.afw1_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(w1name);
  W8 r; float s = scaleToMax(w, (size_t)C * 2 * I, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * 2 * I);
  packFusedTransW1_8(w, o, C, I, s, STREAM);
  r.wt = o;
  return c[key] = r;
}
inline const W8& getAtomFfnW2_8(const std::string& w2name, int I, int C) {
  std::string key = w2name + ".sm89.afw2_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(w2name);
  W8 r; float s = scaleToMax(w, (size_t)I * C, 16.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)I * C);
  packFusedTransW2_8(w, o, I, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
}
inline bool diffFfn8_FromX8(const F8* X8, half* proj, size_t rows, int C, int I, const std::string& B, const std::string& w1name) {
  if (!enabled() || !fp8Tensor() || C != 768 || I != 1536 || rows == 0) return false;
  const W8& w1 = getTransUp8(B + ".diff", w1name, C, I);
  F8* G8 = scratch<F8>("sm89.diff.g8", rows * I);
  launchTransUp8_768(X8, w1.wt, G8, rows, I, w1.inv, 1.f, STREAM);
  const W8& w2 = getWeight8_128x64(B + ".ffwTransition2.sm89.d8", Wh(B + ".ffwTransition2"), I, C, 16.f);
  constexpr size_t smallCap = 7500u;
  if (rows <= smallCap) launchDiffGemm8_64x64(G8, w2.wt, proj, rows, I, C, w2.inv, STREAM);
  else                  launchDiffGemm8(G8, w2.wt, proj, rows, I, C, w2.inv, STREAM);
  return true;
}
inline bool diffFfn8_FusedAdaLn(const F8* X8, float* act, const half* gate, int ldg,
                                const half* scale, const half* shift, int lds,
                                F8* out8, float* partials, unsigned* doneCnt,
                                size_t rows, int C, int I, int period,
                                const std::string& B, const std::string& w1name,
                                bool raw, bool doAdaLn) {
  if (!enabled() || !fp8Tensor() || C != 768 || I != 1536 || rows == 0) return false;
  const W8& w1 = getTransUp8(B + ".diff", w1name, C, I);
  F8* G8 = scratch<F8>("sm89.diff.g8", rows * I);
  launchTransUp8_768(X8, w1.wt, G8, rows, I, w1.inv, 1.f, STREAM);
  const W8& w2 = getWeight8_128x64(B + ".ffwTransition2.sm89.d8", Wh(B + ".ffwTransition2"), I, C, 16.f);
  launchDiffGemmGatedAddAdaLn8(G8, w2.wt, act, gate, ldg, scale, shift, lds, out8, partials, doneCnt,
                               rows, I, period, w2.inv, raw, doAdaLn, STREAM);
  return true;
}
inline bool diffFfn8(const half* tn, half* proj, size_t rows, int C, int I, const std::string& B, const std::string& w1name) {
  if (!enabled() || !fp8Tensor() || C != 768 || I != 1536 || rows == 0) return false;
  F8* X8 = scratch<F8>("sm89.diff.x8", rows * C);
  launchQuantHalfToF8(tn, X8, rows * C, 1.f, STREAM);
  return diffFfn8_FromX8(X8, proj, rows, C, I, B, w1name);
}
inline bool atomFfn8_128(const half* tn, half* out, size_t rows, int C, int I,
                         const std::string& w1name, const std::string& w2name) {
  if (!enabled() || !fp8Tensor() || C != 128 || (I % 64) != 0 || I <= 0 || rows == 0) return false;
  const W8& w1 = getAtomFfnW1_8(w1name, C, I);
  const W8& w2 = getAtomFfnW2_8(w2name, I, C);
  launchAtomFfn8_128(tn, w1.wt, w2.wt, out, rows, I, w1.inv, w2.inv, STREAM);
  return true;
}

// ---- Wave 23 Pillar 23.4: SMEM-Resident FP8 C = 64 Template Stack ----
inline bool triangle64_8(float* pair, const float* mask, int n, int C, const std::string& pre,
                         bool outgoing, bool divideByLength) {
  if (!enabled() || !fp8Tensor() || C != 64 || PAIR16 || into(pair) != pair || n < 80) return false;
  const int np8 = (n + 15) / 16 * 16;
  const size_t cs8 = (size_t)np8 * np8;
  F8* a8 = scratch<F8>("tri.a8", cs8 * 64);
  F8* b8 = scratch<F8>("tri.b8", cs8 * 64);
  F8* p8 = scratch<F8>("tri.p8", cs8 * 64);
  half* t2Dummy = scratch<half>("tri.t2whole", cs8 * 64);
  F8* t2 = reinterpret_cast<F8*>(t2Dummy);
  const W8& wIn  = getTriIn8(pre, 64);
  const W8& wOut = getWeight8_64x64(pre + ".outputProjection.sm89.to64", Wh(pre + ".outputProjection"), 64, 32.f);
  launchTriInFused8_64(!outgoing, pair, mask,
                       W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                       wIn.wt, a8, b8, t2, n, np8, cs8, wIn.inv / XN_SCALE, STREAM);
  const float alpha = divideByLength ? (1.f / (float)n) : 1.f;
  constexpr float scaleP = 0.125f;
  const float ratio = scaleP / alpha;
  const float eps = 1e-5f * ratio * ratio;
  const F8 *A = outgoing ? b8 : a8, *B = outgoing ? a8 : b8;
  fp8GemmTN(np8, np8, np8, scaleP, A, np8, (long long)cs8, B, np8, (long long)cs8,
            p8, np8, (long long)cs8, 64, CUDA_R_8F_E4M3, 0.f, t2Dummy);
  launchTriOut8E4_64(p8, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                     wOut.wt, t2, pair, n, np8, cs8, wOut.inv / XN_SCALE, eps, STREAM);
  return true;
}

inline bool gridAttn8_64(float* pair, const float* mask, int n, int C, int heads, int D,
                         const std::string& pre, bool tr, bool swapBias,
                         const std::string& qkvgWName, const std::string& biasPad16WName) {
  if (!enabled() || !fp8Tensor() || !fp8Attn() || PAIR16 || into(pair) != pair) return false;
  if (C != 64 || D != 32 || (heads != 2 && heads != 4)) return false;
  if (!MASK_ALL_ONES && mask) return false;
  if (tr && !swapBias) return false;
  if (hasW(pre + ".gatingQueryBias") || hasW(pre + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  if (shortPair(pairs, C)) return false;
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);
  if (glo != 0 || ghi != n) return false;

  const int Wd = heads * 32;
  const int NK = (n + 63) / 64 * 64;
  const int NP_Q = ((n + 383) / 384) * 384;
  F8* bias8 = scratch<F8>("grid.s89_bias8", (size_t)heads * NP_Q * NK);
  zeroBias8TailOnce(bias8, n, NK, NP_Q, heads);
  F8* Q8  = scratch<F8>("grid.s89_q8",   (size_t)n * n * Wd);
  F8* K8  = scratch<F8>("grid.s89_k8",   (size_t)n * NK * Wd);
  F8* Vt8 = scratch<F8>("grid.s89_vt8",  (size_t)n * Wd * NK);
  F8* G8  = scratch<F8>("grid.s89_g8",   (size_t)n * n * Wd);
  F8* g8  = scratch<F8>("grid.s89_out8", (size_t)n * n * Wd);
  const W8& wq  = getWeight8_128x64(qkvgWName + ".sm89.qkvg8", Wh(qkvgWName), C, 4 * Wd, 32.f);
  const W8& wo  = getWeight8_64x64(pre + ".outputProjection.sm89.go64", Wh(pre + ".outputProjection"), Wd, 32.f);
  const WB8& wb = getBiasW8PerHead(biasPad16WName, C);
  const float qScaleLog2e = (1.f / sqrtf(32.f)) * 1.4426950408889634f;
  const bool trOut = tr && !RESIDUAL_UNTRANSPOSED;
  launchLnQkvgBias8_64(tr, tr && swapBias, pair,
                       W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                       wq.wt, wb.wt, wb.inv, Q8, K8, Vt8, G8, bias8,
                       n, NK, NP_Q, heads, wq.inv / XN_SCALE, qScaleLog2e, STREAM);
  launchFlash8AllHmBias8(Q8, K8, Vt8, G8, bias8, NP_Q, g8, n, NK, heads, (size_t)n, STREAM);
  launchGridOut8Hm_64(trOut, g8, wo.wt, pair, n, heads, wo.inv, STREAM);
  return true;
}

// ---- Wave 42 Pillar 4: Full Cross-Fused bf16 C = 64 Template Stack ----
inline void runFusedTemplateStack64_8(float* actPair, bool pairBf16, const float* pairMask,
                                      int n, int nb, const std::string& P, bool divideByLength,
                                      const void* before, float* summed, float repeat) {
  const int np8 = (n + 15) / 16 * 16;
  const size_t cs8 = (size_t)np8 * np8;
  const int NK = (n + 63) / 64 * 64;
  const int NP_Q = ((n + 383) / 384) * 384;
  const float* mask = MASK_ALL_ONES ? nullptr : pairMask;
  const float alphaTri = divideByLength ? (1.f / (float)n) : 1.f;
  constexpr float scaleP = 0.125f;
  const float ratio = scaleP / alphaTri;
  const float eps = 1e-5f * ratio * ratio;
  const float qScaleLog2e = (1.f / sqrtf(32.f)) * 1.4426950408889634f;

  int maxWd = 64;
  for (int b = 0; b < nb; ++b) {
    maxWd = std::max(maxWd, (int)M.meta(P + "blocks." + std::to_string(b) + ".pairAttention1.heads") * 32);
  }
  F8* a8 = scratch<F8>("tri.a8", cs8 * 64);
  F8* b8 = scratch<F8>("tri.b8", cs8 * 64);
  F8* p8 = scratch<F8>("tri.p8", std::max(cs8 * 64, (size_t)n * n * maxWd));
  half* t2Dummy = scratch<half>("tri.t2whole", cs8 * 64);
  F8* t2Out = reinterpret_cast<F8*>(t2Dummy);
  F8* t2In  = reinterpret_cast<F8*>(t2Dummy) + cs8 * 64;

  // Block 0 outgoing triIn
  {
    const std::string outPre0 = P + "blocks.0.triangleMultiplicationOutgoing";
    const W8& wIn0 = getTriIn8(outPre0, 64);
    launchTriInFused8_64(false, actPair, mask,
                         W(outPre0 + ".leftNormInputScale"), W(outPre0 + ".leftNormInputOffset"),
                         wIn0.wt, a8, b8, t2Out, n, np8, cs8, wIn0.inv / XN_SCALE, STREAM, pairBf16);
  }

  for (int b = 0; b < nb; ++b) {
    const std::string B = P + "blocks." + std::to_string(b);
    const std::string outPre = B + ".triangleMultiplicationOutgoing";
    const std::string inPre  = B + ".triangleMultiplicationIncoming";
    const std::string pa1Pre = B + ".pairAttention1";
    const std::string pa2Pre = B + ".pairAttention2";
    const std::string trPre  = B + ".pairTransition";
    const int heads = (int)M.meta(pa1Pre + ".heads");
    const int Wd = heads * 32;
    const int I = (int)(lenW(trPre + ".transition1") / (2 * (size_t)64));

    F8* bias8 = scratch<F8>("s89_gridin.b8",  (size_t)heads * NP_Q * NK);
    F8* Q8    = scratch<F8>("s89_gridin.q8",  (size_t)n * n * Wd);
    F8* K8    = scratch<F8>("s89_gridin.k8",  (size_t)n * NK * Wd);
    F8* Vt8   = scratch<F8>("s89_gridin.vt8", (size_t)n * Wd * NK);
    F8* G8    = scratch<F8>("s89_gridin.g8",  (size_t)n * n * Wd);
    F8* g8    = p8;

    // 1) Tri.Out GEMM (transposed prodOut: A=a8, B=b8) + Fused TriOut + TriIn(incoming)
    fp8GemmTN(np8, np8, np8, scaleP, a8, np8, (long long)cs8, b8, np8, (long long)cs8,
              p8, np8, (long long)cs8, 64, CUDA_R_8F_E4M3, 0.f, t2Dummy);
    const W8& wOut1 = getWeight8_64x64(outPre + ".outputProjection.sm89.to64", Wh(outPre + ".outputProjection"), 64, 32.f);
    const W8& wIn2  = getTriIn8(inPre, 64);
    launchTriOutInFused8_64(pairBf16, p8, W(outPre + ".centerNormScale"), W(outPre + ".centerNormOffset"),
                            wOut1.wt, t2Out, actPair,
                            mask, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                            wIn2.wt, a8, b8, t2In,
                            n, np8, cs8, wOut1.inv / XN_SCALE, eps, wIn2.inv / XN_SCALE, STREAM);

    // 2) Tri.In GEMM (untransposed prodIn: A=a8, B=b8) + Fused TriOut + GridRowIn
    fp8GemmTN(np8, np8, np8, scaleP, a8, np8, (long long)cs8, b8, np8, (long long)cs8,
              p8, np8, (long long)cs8, 64, CUDA_R_8F_E4M3, 0.f, t2Dummy);
    zeroBias8TailOnce(bias8, n, NK, NP_Q, heads);
    const bool g4Tmpl = (n > 256);
    const W8& wOut2 = getWeight8_64x64(inPre + ".outputProjection.sm89.to64", Wh(inPre + ".outputProjection"), 64, 32.f);
    std::string qkvg1 = qkvgWeight(pa1Pre, 64, Wd, true);
    std::string wb1Name = concatColumns(pa1Pre + ".pairBiasProjection~pad16", 64, {{pa1Pre + ".pairBiasProjection", heads, false}, {"", 16 - heads, false}});
    const W8& wq1 = getWeight8_128x64(qkvg1 + ".sm89.qkvg8", Wh(qkvg1), 64, 4 * Wd, 32.f);
    const WB8& wb1 = getBiasW8PerHead(wb1Name, 64);
    launchTriOutGridRowIn8_64(pairBf16, p8, W(inPre + ".centerNormScale"), W(inPre + ".centerNormOffset"),
                              wOut2.wt, t2In, actPair,
                              W(pa1Pre + ".actNormScale"), W(pa1Pre + ".actNormOffset"),
                              wq1.wt, wb1.wt, wb1.inv,
                              Q8, K8, Vt8, G8, bias8, n, np8, NK, NP_Q, heads, cs8,
                              wOut2.inv / XN_SCALE, eps, wq1.inv / XN_SCALE, qScaleLog2e, STREAM, g4Tmpl);

    // 3) Grid.Row Flash8 + Fused GridOut(row) + GridColIn
    launchFlash8AllHmBias8(Q8, K8, Vt8, G8, bias8, NP_Q, g8, n, NK, heads, (size_t)n, STREAM, g4Tmpl);
    const W8& wo1 = getWeight8_64x64(pa1Pre + ".outputProjection.sm89.go64", Wh(pa1Pre + ".outputProjection"), Wd, 32.f);
    std::string qkvg2 = qkvgWeight(pa2Pre, 64, Wd, true);
    std::string wb2Name = concatColumns(pa2Pre + ".pairBiasProjection~pad16", 64, {{pa2Pre + ".pairBiasProjection", heads, false}, {"", 16 - heads, false}});
    const W8& wq2 = getWeight8_128x64(qkvg2 + ".sm89.qkvg8", Wh(qkvg2), 64, 4 * Wd, 32.f);
    const WB8& wb2 = getBiasW8PerHead(wb2Name, 64);
    launchGridOutRowColIn8_64(pairBf16, g8, wo1.wt, actPair,
                              W(pa2Pre + ".actNormScale"), W(pa2Pre + ".actNormOffset"),
                              wq2.wt, wb2.wt, wb2.inv,
                              Q8, K8, Vt8, G8, bias8, n, NK, NP_Q, heads,
                              wo1.inv, wq2.inv / XN_SCALE, qScaleLog2e, STREAM, g4Tmpl);

    // 4) Grid.Col Flash8 + Fused GridOut(col) + PairTransition + (NextBlock TriIn OR Final before+outLN+summed)
    launchFlash8AllHmBias8(Q8, K8, Vt8, G8, bias8, NP_Q, g8, n, NK, heads, (size_t)n, STREAM, g4Tmpl);
    const W8& wo2 = getWeight8_64x64(pa2Pre + ".outputProjection.sm89.go64", Wh(pa2Pre + ".outputProjection"), Wd, 32.f);
    const W8& w1  = getFusedTransW1_8(trPre, 64, I);
    const W8& w2  = getWeight8_64x64(trPre + ".transition2.sm89.ftw2_64", Wh(trPre + ".transition2"), I, 16.f);
    const bool doNextTri = (b + 1 < nb);
    const bool doFinal   = (b + 1 == nb);
    const float* nextSc = nullptr;
    const float* nextOf = nullptr;
    const F8* wpNext = nullptr;
    float alphaNext = 0.f;
    if (doNextTri) {
      const std::string nextOutPre = P + "blocks." + std::to_string(b + 1) + ".triangleMultiplicationOutgoing";
      const W8& wNext = getTriIn8(nextOutPre, 64);
      nextSc = W(nextOutPre + ".leftNormInputScale");
      nextOf = W(nextOutPre + ".leftNormInputOffset");
      wpNext = wNext.wt;
      alphaNext = wNext.inv / XN_SCALE;
    }
    launchGridOutColPairTrans8_64(pairBf16, heads, doNextTri, doFinal,
                                  g8, wo2.wt, wo2.inv,
                                  actPair, W(trPre + ".inputLayerNormScale"), W(trPre + ".inputLayerNormOffset"),
                                  w1.wt, w2.wt, n, np8, cs8, I,
                                  w1.inv / XN_SCALE, w2.inv,
                                  mask, nextSc, nextOf, wpNext, alphaNext, a8, b8, t2Out,
                                  before, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"),
                                  summed, repeat, STREAM);
  }
}

// ---- Wave 44 Pillar 4: Host Wrappers for Fused Trunk Recycle & Confidence PAE ----
inline void prewarmRecyclePrevPair8_384(int C, const std::string& E) {
  if (!enabled() || !fp8Tensor() || C != 384) return;
  (void)getWeight8_128x64(E + "prevEmbedding.sm89.prev8", Wh(E + "prevEmbedding"), 384, 384, 32.f);
}

inline bool recyclePrevPair8_384(float* pairBf16, const float* left, const float* right,
                                 int n, int C, const std::string& E) {
  if (!enabled() || !fp8Tensor() || C != 384 || n <= 0) return false;
  const W8& wp = getWeight8_128x64(E + "prevEmbedding.sm89.prev8", Wh(E + "prevEmbedding"), 384, 384, 32.f);
  launchRecyclePrevPair8_384(pairBf16, left, right,
                             W(E + "prevEmbeddingNormScale"), W(E + "prevEmbeddingNormOffset"),
                             wp.wt, n, wp.inv / XN_SCALE, STREAM);
  return true;
}

inline bool paeLnGemm8_384_64(bool pairBf16, const float* pair, float* logits,
                              size_t rows, int C, int paeBins, const std::string& P) {
  if (!enabled() || !fp8Tensor() || C != 384 || paeBins != 64 || rows == 0) return false;
  const W8& wp = getWeight8_64x64(P + "pae.sm89.pae8", Wh(P + "pae"), 384, 32.f);
  launchPaeLnGemm8_384_64(pairBf16, pair, W(P + "paeLnScale"), W(P + "paeLnOffset"),
                          wp.wt, logits, rows, wp.inv / XN_SCALE, STREAM);
  return true;
}

}  // namespace sm89
