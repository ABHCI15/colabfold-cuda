// nv4wide12host.cuh - host dispatcher, capture-safe weight cache, and L2-chunked scratch manager for nv4wide12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_WIDE_NVFP4_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "nv4wide12.h"
#if LF_WIDE_NVFP4_SM12 && defined(LF_AF3_MAIN_TU)
namespace nv4w12 {

struct Packed {
  uint8_t* w1_4 = nullptr; uint2* sf1 = nullptr;
  uint8_t* w2_4 = nullptr; uint2* sf2 = nullptr;
  const half* w1 = nullptr; const half* w2 = nullptr;
  int C = 0, I = 0;
};

inline void freePacked(Packed& p) {
  if (p.w1_4) { CK(lfFree(p.w1_4)); p.w1_4 = nullptr; }
  if (p.sf1)  { CK(lfFree(p.sf1));  p.sf1  = nullptr; }
  if (p.w2_4) { CK(lfFree(p.w2_4)); p.w2_4 = nullptr; }
  if (p.sf2)  { CK(lfFree(p.sf2));  p.sf2  = nullptr; }
}

inline bool ensureReady(int& maskOut, unsigned*& ovfOut) {
  static LF_TLS int devCached = -1;
  static LF_TLS int state = 0;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev != devCached) {
    if (capturingNow()) return false;
    state = readyMask();
    ovf = state ? fl90::pvOvfDev() : nullptr;
    if (!ovf) state = 0;
    devCached = dev;
  }
  if (!state || !ovf) return false;
  maskOut = state;
  ovfOut = ovf;
  return true;
}

inline const Packed* packedWeights(const std::string& key, const half* W1, const half* W2,
                                   int C, int I, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) freePacked(p);
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 &&
      it->second.C == C && it->second.I == I) {
    return &it->second;
  }
  // Never cold-pack during stream capture: Wh() may have just enqueued f32->f16 conversion on capturing STREAM.
  if (capturingNow()) return nullptr;

  if (it != cache.end()) {
    freePacked(it->second);
    cache.erase(it);
  }
  Packed e{};
  e.w1 = W1; e.w2 = W2; e.C = C; e.I = I;
  auto allocFail = [&]() -> const Packed* {
    (void)cudaGetLastError();
    freePacked(e);
    return nullptr;
  };
  if (keptMalloc(&e.w1_4, w1Bytes(C, I)) != cudaSuccess)                 return allocFail();
  if (keptMalloc(&e.sf1,  sf1Count(C, I) * sizeof(uint2)) != cudaSuccess) return allocFail();
  if (keptMalloc(&e.w2_4, w2Bytes(C, I)) != cudaSuccess)                 return allocFail();
  if (keptMalloc(&e.sf2,  sf2Count(C, I) * sizeof(uint2)) != cudaSuccess) return allocFail();

  packWeights(W1, W2, e.w1_4, e.sf1, e.w2_4, e.sf2, C, I, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = e);
}

inline size_t chunkRows2P(size_t rows, int C, int I) {
  static LF_TLS int devCached = -1;
  static LF_TLS int sms = 0;
  static LF_TLS size_t l2Bytes = 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    dev = devCached >= 0 ? devCached : 0;
  }
  if (dev != devCached || !sms) {
    int s = 0, l2 = 0;
    if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      s = 0;
    }
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      l2 = 0;
    }
    sms = s > 0 ? s : 64;
    l2Bytes = l2 > 0 ? (size_t)l2 : (size_t)(24u * 1024u * 1024u);
    devCached = dev;
  }
  // Keep X4 + G4 + sfX + sfG <= 50% of L2 cache (half the per-row footprint of MXFP8)
  // and snap to full waves of DownRes (2 CTAs/SM).
  const size_t Cp = (size_t)padK128(C);
  const size_t Ip = (size_t)padK128(I);
  const size_t rowBytes = (Cp + Ip) / 2u + ((Cp + Ip) / 128u) * sizeof(uint2);
  const size_t budget = std::max<size_t>(8ull * 1024 * 1024, l2Bytes / 2u);
  const size_t gridN = Cp / 128u;
  const size_t waveTiles = ((size_t)2 * (size_t)sms + gridN - 1) / gridN;
  const size_t maxTiles = std::max<size_t>(1, (budget / rowBytes) / 128u);
  const size_t chunkTiles = (maxTiles >= waveTiles) ? (maxTiles / waveTiles) * waveTiles : maxTiles;
  const size_t chunk = std::min<size_t>(chunkTiles * 128u, 65536u);
  return std::min(rows, std::max<size_t>(128u, chunk));
}

inline bool eligiblePrefix(const std::string& pre) {
  if (pre.compare(0, 11, "confidence.") == 0 ||
      pre.compare(0, 14, "ddeConfidence.") == 0 ||
      pre.compare(0, 9, "affinity.") == 0) {
    return false;
  }
  return true;
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  if (!PAIR16 || !approxAllowed(2) || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!eligiblePrefix(pre)) return false;
  const int minC = (ccOf() == 121) ? 320 : 384;
  if (!supportedC(C) || C < minC || I <= 0 || (I % 64) != 0) return false;
  if (rows < (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS || !x || !dst) return false;
  if ((((uintptr_t)x | (uintptr_t)dst) & 15u) != 0) return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C ||
      lenW(pre + ".inputLayerNormScale") != (size_t)C ||
      lenW(pre + ".inputLayerNormOffset") != (size_t)C) {
    return false;
  }

  int mask = 0;
  unsigned* ovf = nullptr;
  if (!ensureReady(mask, ovf)) return false;

  const bool try1P = (C == 256) && ((I % 128) == 0) && ((mask & ONE_PASS_256_BIT) != 0) && fitsSmem(SMEM_1P_256);
  const bool can2P = ((mask & TWO_PASS_BIT) != 0) && fitsSmem(SMEM_2P);
  if (!try1P && !can2P) return false;

  auto tryWh = [](const std::string& k) -> const half* {
    auto it = WH.find(k);
    if (it != WH.end()) return it->second;
    if (capturingNow()) return nullptr;
    return Wh(k);
  };
  const half* W1 = tryWh(pre + ".transition1");
  const half* W2 = tryWh(pre + ".transition2");
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  if (!W1 || !W2 || !sc || !of || (((uintptr_t)sc | (uintptr_t)of) & 15u) != 0) return false;

  const Packed* p = packedWeights(pre + ".nv4w12", W1, W2, C, I, ovf);
  if (!p) return false;

  if (try1P) {
    if (launch1P256(x, dst, sc, of, p->w1_4, p->sf1, p->w2_4, p->sf2, rows, I, ovf, STREAM)) {
      CK(cudaGetLastError());
      fl90::PV_HACC_USED = true;
      return true;
    }
    if (!can2P) return false;
  }

  const size_t chunk = chunkRows2P(rows, C, I);
  const size_t chunkP = (chunk + 127u) & ~size_t(127);
  const size_t Cp = (size_t)padK128(C);
  const size_t Ip = (size_t)padK128(I);
  auto tryScratch = [](const char* name, size_t count, size_t elemBytes) -> void* {
    if (capturingNow()) {
      const auto it = SCRATCH.find(SCRATCH_NS ? std::string(SCRATCH_NS) + name : heldAs(name));
      if (it == SCRATCH.end() || !it->second.first || it->second.second < count * elemBytes)
        return nullptr;
    }
    return scratch<uint8_t>(name, count * elemBytes, false);
  };
  uint8_t* X4  = static_cast<uint8_t*>(tryScratch("tr.nv4wx",   chunk * (Cp / 2u), 1));
  uint2*   sfX = static_cast<uint2*>(  tryScratch("tr.nv4wsfx", (Cp / 128u) * chunkP, sizeof(uint2)));
  uint8_t* G4  = static_cast<uint8_t*>(tryScratch("tr.nv4wg",   chunk * (Ip / 2u), 1));
  uint2*   sfG = static_cast<uint2*>(  tryScratch("tr.nv4wsfg", (Ip / 128u) * chunkP, sizeof(uint2)));
  if (!X4 || !sfX || !G4 || !sfG) return false;
  const bool ok = launch2P(x, dst, sc, of, p->w1_4, p->sf1, p->w2_4, p->sf2,
                           X4, sfX, G4, sfG, rows, chunk, C, I, ovf, STREAM);
  if (ok) {
    CK(cudaGetLastError());
    fl90::PV_HACC_USED = true;
  }
  return ok;
}

}  // namespace nv4w12
#endif
