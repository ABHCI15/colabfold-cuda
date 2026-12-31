// Boltz-2's training crop (BoltzCropper, src/boltz/data/crop/boltz.py in jwohlwend/boltz - the cp branch's copy, which
// fixes the v2 branch's neighbourhood loop): a query token - from the sampled interface, the sampled chain, or a random
// interface or chain of the entry - then every resolved token in order of its distance from it, each bringing the
// residues within a neighbourhood of it along its chain (0-40 tokens a crop, drawn in steps of 2: 0 the residue alone,
// larger a contiguous run - "interpolate between contiguous and spatial crops"), until the next would pass max_tokens
// or max_atoms. Held to cp's own crop by test-boltz2crop + boltz2_crop_oracle.py, which replays its random draws.
//
// A token's fields, as Boltz-2's tokenizer has them: its chain (asym), its residue index (res_idx: every token of a
// residue - a ligand's atoms - shares it), its centre atom's position (CA, C1', a ligand's atom) and whether that atom is
// resolved, its atom count. The entry's interfaces are its chain pairs with resolved atoms within 5 A
// (scripts/process/mmcif.py compute_interfaces); every chain is valid (Boltz's structure.mask). The DNA double-helix
// option is off in Boltz-2's configs and not ported.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(__CUDACC__)
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8) ||      \
     (defined(__clang__) && __clang_major__ >= 10))
#define B2CROP_X86_RUNTIME_SIMD 1
#else
#define B2CROP_X86_RUNTIME_SIMD 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define B2CROP_NO_CONTRACT_ATTR , optimize("fp-contract=off")
#define B2CROP_CLANG_FP_CONTRACT_OFF
#elif defined(__clang__)
#define B2CROP_NO_CONTRACT_ATTR
#define B2CROP_CLANG_FP_CONTRACT_OFF _Pragma("clang fp contract(off)")
#else
#define B2CROP_NO_CONTRACT_ATTR
#define B2CROP_CLANG_FP_CONTRACT_OFF
#endif

#if defined(__SANITIZE_ADDRESS__)
#define B2CROP_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define B2CROP_HAS_ASAN 1
#else
#define B2CROP_HAS_ASAN 0
#endif
#else
#define B2CROP_HAS_ASAN 0
#endif

namespace b2crop {

struct Token { int asym, res; std::array<double, 3> c; bool resolved; int atoms; };

// an entry's tokens and interfaces from the trainer's layout: [n] chains and residue indices, each token's centre slot
// (b2::Layout's, -1 for none) and its existing slots, the truth and its resolved mask by slot
struct Entry { std::vector<Token> tok; std::vector<int> chains; std::vector<std::pair<int, int>> ifaces; };

// With a host object, only that translation unit sees the ISA-specific
// implementation. Keep the header-only path for standalone callers.
#if defined(LF_GRAD_B2_CROP_HOST) && LF_GRAD_B2_CROP_HOST && !defined(LF_GRAD_B2_CROP_HOST_IMPL)
Entry entry(int n, int dense, const int* asym, const int* res, const std::vector<int>& center, const std::vector<char>& exists,
            const std::vector<double>& xt, const std::vector<double>& gm);
std::vector<int> crop(const Entry& E,
                      int maxTokens, int maxAtoms, const std::function<int(int)>& draw, int chain = -1,
                      std::pair<int, int> iface = {-1, -1}, int minNeighbourhood = 0, int maxNeighbourhood = 40);
#else
#ifdef LF_GRAD_B2_CROP_HOST_IMPL
#define B2CROP_API
#else
#define B2CROP_API inline
#endif

namespace detail {
// Keep ordinary squared distances unchanged. At either end of the range, shift by a
// power of two before squaring, leaving room to sum three squared components.
inline int distanceExponent(double length) {
  if (length >= std::sqrt(std::numeric_limits<double>::min()) &&
      length <= std::sqrt(std::numeric_limits<double>::max()) / 2) return 0;
  int e = 0;
  if (length > 0 && std::isfinite(length)) std::frexp(length, &e);
  return e;
}
inline double squaredDistance(const std::array<double, 3>& p, const std::array<double, 3>& q, int e) {
  if (e == 0) {
    const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
    double d2 = dx * dx;
    d2 += dy * dy;
    d2 += dz * dz;
    return d2;
  }
  double d2 = 0;
  for (int k = 0; k < 3; ++k) {
    const double d = std::ldexp(p[k] - q[k], -e);
    d2 += d * d;
  }
  return d2;
}

// Sentinel-free open-addressed int -> non-negative int map: packs ((uint32_t)key << 32) | (uint32_t)(val + 1),
// with 0ull representing empty so every 32-bit int (including INT_MIN, -1, 0, INT_MAX) is valid.
struct FlatIntMap {
  std::vector<uint64_t> slots;
  size_t mask = 0;

  static inline uint64_t mix32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    slots.assign(cap, 0ull);
    mask = cap - 1;
  }

  inline int find(int key) const noexcept {
    if (slots.empty()) return -1;
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) return -1;
      if ((uint32_t)(s >> 32) == uk) return (int)((uint32_t)s - 1u);
      pos = (pos + 1) & mask;
    }
  }

  inline int findOrInsert(int key, int newVal, bool& inserted) noexcept {
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) {
        slots[pos] = ((uint64_t)uk << 32) | (uint64_t)(uint32_t)(newVal + 1);
        inserted = true;
        return newVal;
      }
      if ((uint32_t)(s >> 32) == uk) {
        inserted = false;
        return (int)((uint32_t)s - 1u);
      }
      pos = (pos + 1) & mask;
    }
  }
};

static inline uint64_t mix64(uint64_t h) noexcept {
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebull;
  h ^= h >> 31;
  return h;
}

struct ChainRun {
  int cid;
  int start;
  int end;
};

struct IfaceVoxel {
  int64_t key = 0;
  int64_t a = 0, b = 0, c = 0;
  int start = 0;
  int count = 0;
  int firstCid = 0;
  int runStart = 0;
  int runEnd = 0;
  uint64_t chainMask = 0;
  bool multiChain = false;
};

struct DenseVoxel {
  uint32_t gPos;
  int start;
  int count;
  int firstCid;
  int runStart;  // -1 = single-chain, -2 = multi-chain (pending runs), >= 0 = multi-chain runStart
  int runEnd;
  uint64_t chainMask;
};

struct DistTok {
  double d;
  int t;
};

struct ResTok {
  int res;
  int tokIdx;
};

struct PickVoxel {
  int64_t cx, cy, cz;
  int start, count;
};

#if B2CROP_X86_RUNTIME_SIMD
inline bool hasAvx512F() noexcept {
#if defined(B2CROP_DISABLE_AVX512)
  return false;
#else
  static const bool yes = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx512f") != 0;
  }();
  return yes;
#endif
}

inline bool hasAvx2() noexcept {
#if defined(B2CROP_DISABLE_AVX2)
  return false;
#else
  static const bool yes = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") != 0;
  }();
  return yes;
#endif
}

inline bool hasFma() noexcept {
  static const bool yes = []() noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("fma") != 0;
  }();
  return yes;
}

// Detect whether the current translation unit contracts a*a + c into FMA.
// Exact across all 4 IEEE-754 rounding modes: (1 + 2^-52)^2 - (1 + 2^-51) is
// 2^-104 with FMA and 0.0 (RN/RD/RZ) or 2^-52 (RU) without FMA.
inline bool tuContractsFma() noexcept {
#if defined(__FMA__) || defined(__AVX512F__)
  static const bool yes = []() noexcept {
    volatile double a = 0x1.0000000000001p+0;
    volatile double c = -(1.0 + 0x1p-51);
    const double av = a, cv = c;
    const double r = av * av + cv;
    return r == 0x1p-104;
  }();
  return yes;
#else
  return false;
#endif
}

// Cached runtime dispatch level:
//   0 = scalar, 1 = AVX2 (non-FMA), 2 = AVX-512F (non-FMA),
//   3 = AVX2 + FMA, 4 = AVX-512F + FMA.
inline int simdDispatchMode() noexcept {
  static const int mode = []() noexcept {
    const bool contract = tuContractsFma();
    if (hasAvx512F()) return contract ? 4 : 2;
    if (hasAvx2()) return (contract && hasFma()) ? 3 : 1;
    return 0;
  }();
  return mode;
}

#define B2CROP_D2_512_NOFMA(dx, dy, dz) \
  _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz))
#define B2CROP_D2_512_FMA(dx, dy, dz) \
  _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)))
#define B2CROP_D2_256_NOFMA(dx, dy, dz) \
  _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz))
#define B2CROP_D2_256_FMA(dx, dy, dz) \
  _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)))

// Define AVX-512F and AVX2 variants of hasContactSoA (standalone fallback),
// scanVoxelsDense64 (whole-pass inlined voxel contact loop), pickInterfaceScanDense
// (whole-pass inlined 15/20 A interface scan), checkBucket (hash-grid fallback),
// and cropDistRun (crop() distance + sqrt pass) without code duplication.
#define B2CROP_DEFINE_AVX512_KERNELS(SUFFIX, ATTR, PROLOG, D2_EXPR)                                             \
  ATTR __attribute__((noinline)) inline bool hasContactSoAAvx512##SUFFIX(                                       \
      const double* __restrict__ cx, const double* __restrict__ cy, const double* __restrict__ cz,              \
      int s1, int e1, const double* __restrict__ bx, const double* __restrict__ by,                             \
      const double* __restrict__ bz, int n2, double r2) noexcept {                                              \
    PROLOG                                                                                                      \
    const __m512d vr2 = _mm512_set1_pd(r2);                                                                     \
    for (int i = s1; i < e1; ++i) {                                                                             \
      const double px = cx[i], py = cy[i], pz = cz[i];                                                          \
      const __m512d vx = _mm512_set1_pd(px), vy = _mm512_set1_pd(py), vz = _mm512_set1_pd(pz);                  \
      int j = 0;                                                                                                \
      for (; j + 8 <= n2; j += 8) {                                                                             \
        const __m512d dx = _mm512_sub_pd(vx, _mm512_loadu_pd(bx + j));                                          \
        const __m512d dy = _mm512_sub_pd(vy, _mm512_loadu_pd(by + j));                                          \
        const __m512d dz = _mm512_sub_pd(vz, _mm512_loadu_pd(bz + j));                                          \
        const __m512d d2 = D2_EXPR(dx, dy, dz);                                                                 \
        if (_mm512_cmp_pd_mask(d2, vr2, _CMP_LE_OQ) != 0) return true;                                          \
      }                                                                                                         \
      for (; j < n2; ++j) {                                                                                     \
        const double dx = px - bx[j], dy = py - by[j], dz = pz - bz[j];                                         \
        double d2 = dx * dx;                                                                                    \
        d2 += dy * dy;                                                                                          \
        d2 += dz * dz;                                                                                          \
        if (d2 <= r2) return true;                                                                              \
      }                                                                                                         \
    }                                                                                                           \
    return false;                                                                                               \
  }                                                                                                             \
                                                                                                                \
  ATTR static inline bool hasContactPaddedAvx512##SUFFIX(                                                       \
      const double* __restrict__ cx, const double* __restrict__ cy, const double* __restrict__ cz,              \
      int s1, int e1, int s2, int e2, double r2) noexcept {                                                     \
    PROLOG                                                                                                      \
    if ((e1 - s1) > (e2 - s2)) {                                                                                \
      std::swap(s1, s2);                                                                                        \
      std::swap(e1, e2);                                                                                        \
    }                                                                                                           \
    const int n2 = e2 - s2;                                                                                     \
    if (n2 <= 0) return false;                                                                                  \
    const double* bx = cx + s2;                                                                                 \
    const double* by = cy + s2;                                                                                 \
    const double* bz = cz + s2;                                                                                 \
    if (n2 == 1) {                                                                                              \
      const double dx = cx[s1] - bx[0], dy = cy[s1] - by[0], dz = cz[s1] - bz[0];                               \
      double d2 = dx * dx;                                                                                      \
      d2 += dy * dy;                                                                                            \
      d2 += dz * dz;                                                                                            \
      return d2 <= r2;                                                                                          \
    }                                                                                                           \
    const __m512d vr2 = _mm512_set1_pd(r2);                                                                     \
    for (int i = s1; i < e1; ++i) {                                                                             \
      const __m512d vx = _mm512_set1_pd(cx[i]), vy = _mm512_set1_pd(cy[i]), vz = _mm512_set1_pd(cz[i]);         \
      for (int j = 0; j < n2; j += 8) {                                                                         \
        const int rem = n2 - j;                                                                                 \
        const __mmask8 km = (rem >= 8) ? (__mmask8)0xffu : (__mmask8)((1u << rem) - 1u);                        \
        const __m512d dx = _mm512_sub_pd(vx, _mm512_loadu_pd(bx + j));                                          \
        const __m512d dy = _mm512_sub_pd(vy, _mm512_loadu_pd(by + j));                                          \
        const __m512d dz = _mm512_sub_pd(vz, _mm512_loadu_pd(bz + j));                                          \
        const __m512d d2 = D2_EXPR(dx, dy, dz);                                                                 \
        if (_mm512_mask_cmp_pd_mask(km, d2, vr2, _CMP_LE_OQ) != 0) return true;                                 \
      }                                                                                                         \
    }                                                                                                           \
    return false;                                                                                               \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline void scanVoxelsDense64Avx512##SUFFIX(                                   \
      const DenseVoxel* __restrict__ buckets, size_t nBuckets, const ChainRun* __restrict__ voxelRuns,          \
      const int* __restrict__ denseGrid, const int64_t* __restrict__ denseOffs,                                 \
      const double* __restrict__ cxPtr, const double* __restrict__ cyPtr, const double* __restrict__ czPtr,     \
      uint64_t* __restrict__ needMask, const int* __restrict__ rawChain, double r2,                             \
      int& remainingPotentialPairs, std::pair<int, int>* __restrict__ outPairs, int& nFound) noexcept {         \
    PROLOG                                                                                                      \
    /* Pass 1: intra-voxel multi-chain contacts first to prune needMask before 13-neighbor lookups. */          \
    for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {                                                            \
      if (remainingPotentialPairs == 0) return;                                                                 \
      const auto& bk = buckets[bIdx];                                                                           \
      if (bk.runStart < 0) continue;                                                                            \
      for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {                                                        \
        const auto& run1 = voxelRuns[(size_t)r1];                                                               \
        if ((needMask[(size_t)run1.cid] & bk.chainMask) == 0ull) continue;                                      \
        for (int r2Idx = r1 + 1; r2Idx < bk.runEnd; ++r2Idx) {                                                  \
          const auto& run2 = voxelRuns[(size_t)r2Idx];                                                          \
          if (((needMask[(size_t)run1.cid] >> run2.cid) & 1ull) == 0ull) continue;                              \
          if (hasContactPaddedAvx512##SUFFIX(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end,   \
                                             r2)) {                                                             \
            needMask[(size_t)run1.cid] &= ~(1ull << run2.cid);                                                  \
            needMask[(size_t)run2.cid] &= ~(1ull << run1.cid);                                                  \
            if (remainingPotentialPairs > 0) --remainingPotentialPairs;                                         \
            const int ch1 = rawChain[(size_t)run1.cid], ch2 = rawChain[(size_t)run2.cid];                       \
            outPairs[nFound++] = {std::min(ch1, ch2), std::max(ch1, ch2)};                                      \
            if (remainingPotentialPairs == 0) return;                                                           \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
    /* Pass 2: 13 positive half-space neighbors with upfront needMask pruning. */                               \
    for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {                                                            \
      if (remainingPotentialPairs == 0) return;                                                                 \
      const auto& bk = buckets[bIdx];                                                                           \
      const ChainRun bkSingle{bk.firstCid, bk.start, bk.start + bk.count};                                      \
      const ChainRun* r1Ptr = (bk.runStart >= 0) ? (voxelRuns + bk.runStart) : &bkSingle;                       \
      const int r1Cnt = (bk.runStart >= 0) ? (bk.runEnd - bk.runStart) : 1;                                     \
      uint64_t bkNeed = 0ull;                                                                                   \
      for (int i = 0; i < r1Cnt; ++i) bkNeed |= needMask[(size_t)r1Ptr[i].cid];                                 \
      if (bkNeed == 0ull) continue;                                                                             \
      const int64_t bkKey = (int64_t)bk.gPos;                                                                   \
      for (int d = 0; d < 13; ++d) {                                                                            \
        const int nbIdx = denseGrid[(size_t)(bkKey + denseOffs[d])];                                            \
        if (nbIdx < 0) continue;                                                                                \
        const auto& nb = buckets[(size_t)nbIdx];                                                                \
        if ((bkNeed & nb.chainMask) == 0ull) continue;                                                          \
        const ChainRun nbSingle{nb.firstCid, nb.start, nb.start + nb.count};                                    \
        const ChainRun* r2Ptr = (nb.runStart >= 0) ? (voxelRuns + nb.runStart) : &nbSingle;                     \
        const int r2Cnt = (nb.runStart >= 0) ? (nb.runEnd - nb.runStart) : 1;                                   \
        for (int i = 0; i < r1Cnt; ++i) {                                                                       \
          const auto& run1 = r1Ptr[i];                                                                          \
          if ((needMask[(size_t)run1.cid] & nb.chainMask) == 0ull) continue;                                    \
          for (int j = 0; j < r2Cnt; ++j) {                                                                     \
            const auto& run2 = r2Ptr[j];                                                                        \
            if (run1.cid == run2.cid || ((needMask[(size_t)run1.cid] >> run2.cid) & 1ull) == 0ull) continue;    \
            if (hasContactPaddedAvx512##SUFFIX(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start,           \
                                               run2.end, r2)) {                                                 \
              needMask[(size_t)run1.cid] &= ~(1ull << run2.cid);                                                \
              needMask[(size_t)run2.cid] &= ~(1ull << run1.cid);                                                \
              if (remainingPotentialPairs > 0) --remainingPotentialPairs;                                       \
              const int ch1 = rawChain[(size_t)run1.cid], ch2 = rawChain[(size_t)run2.cid];                     \
              outPairs[nFound++] = {std::min(ch1, ch2), std::max(ch1, ch2)};                                    \
              if (remainingPotentialPairs == 0) return;                                                         \
            }                                                                                                   \
          }                                                                                                     \
        }                                                                                                       \
        bkNeed = 0ull;                                                                                          \
        for (int i = 0; i < r1Cnt; ++i) bkNeed |= needMask[(size_t)r1Ptr[i].cid];                               \
        if (bkNeed == 0ull) break;                                                                              \
      }                                                                                                         \
    }                                                                                                           \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline void checkBucketPaddedAvx512##SUFFIX(                                   \
      size_t ia, double px, double py, double pz, int start, int end, const size_t* __restrict__ cellB,         \
      const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,              \
      uint8_t* __restrict__ hit15A, uint8_t* __restrict__ hit15B, uint8_t* __restrict__ hit20A,                 \
      uint8_t* __restrict__ hit20B, bool& any15, bool& any20, int& rem) noexcept {                              \
    PROLOG                                                                                                      \
    if (hit15A[ia] && rem == 0) return;                                                                         \
    const __m512d vpx = _mm512_set1_pd(px), vpy = _mm512_set1_pd(py), vpz = _mm512_set1_pd(pz);                 \
    const __m512d vSure15 = _mm512_set1_pd(224.999999999999), vLim15 = _mm512_set1_pd(225.0);                   \
    const __m512d vSure20 = _mm512_set1_pd(399.999999999999), vLim20 = _mm512_set1_pd(400.0);                   \
    for (int p = start; p < end; p += 8) {                                                                      \
      const int remLan = end - p;                                                                               \
      const __mmask8 km = (remLan >= 8) ? (__mmask8)0xffu : (__mmask8)((1u << remLan) - 1u);                    \
      const __m512d dx = _mm512_sub_pd(vpx, _mm512_loadu_pd(bx + p));                                           \
      const __m512d dy = _mm512_sub_pd(vpy, _mm512_loadu_pd(by + p));                                           \
      const __m512d dz = _mm512_sub_pd(vpz, _mm512_loadu_pd(bz + p));                                           \
      const __m512d d2 = D2_EXPR(dx, dy, dz);                                                                   \
      const unsigned mLe15 = (unsigned)_mm512_mask_cmp_pd_mask(km, d2, vLim15, _CMP_LE_OQ);                     \
      unsigned mHit15 = 0u;                                                                                     \
      if (mLe15) {                                                                                              \
        mHit15 = (unsigned)_mm512_mask_cmp_pd_mask(km, d2, vSure15, _CMP_LT_OQ);                                \
        unsigned mStrip = mLe15 & ~mHit15;                                                                      \
        if (mStrip) {                                                                                           \
          alignas(64) double d2s[8];                                                                            \
          _mm512_store_pd(d2s, d2);                                                                             \
          while (mStrip) {                                                                                      \
            const int k = __builtin_ctz(mStrip);                                                                \
            mStrip &= mStrip - 1u;                                                                              \
            if (_mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2s[k]))) < 15.0) mHit15 |= (1u << k);   \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
      if (mHit15) {                                                                                             \
        hit15A[ia] = 1;                                                                                         \
        any15 = true;                                                                                           \
        while (mHit15) {                                                                                        \
          const int k = __builtin_ctz(mHit15);                                                                  \
          mHit15 &= mHit15 - 1u;                                                                                \
          const size_t jb = cellB[(size_t)(p + k)];                                                             \
          if (!hit15B[jb]) {                                                                                    \
            hit15B[jb] = 1;                                                                                     \
            --rem;                                                                                              \
          }                                                                                                     \
        }                                                                                                       \
        if (rem == 0) return;                                                                                   \
      } else if (!any15) {                                                                                      \
        const unsigned mLe20 = (unsigned)_mm512_mask_cmp_pd_mask(km, d2, vLim20, _CMP_LE_OQ);                   \
        if (mLe20) {                                                                                            \
          unsigned mHit20 = (unsigned)_mm512_mask_cmp_pd_mask(km, d2, vSure20, _CMP_LT_OQ);                     \
          unsigned mStrip = mLe20 & ~mHit20;                                                                    \
          if (mStrip) {                                                                                         \
            alignas(64) double d2s[8];                                                                          \
            _mm512_store_pd(d2s, d2);                                                                           \
            while (mStrip) {                                                                                    \
              const int k = __builtin_ctz(mStrip);                                                              \
              mStrip &= mStrip - 1u;                                                                            \
              if (_mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2s[k]))) < 20.0) mHit20 |= (1u << k); \
            }                                                                                                   \
          }                                                                                                     \
          if (mHit20) {                                                                                         \
            hit20A[ia] = 1;                                                                                     \
            any20 = true;                                                                                       \
            while (mHit20) {                                                                                    \
              const int k = __builtin_ctz(mHit20);                                                              \
              mHit20 &= mHit20 - 1u;                                                                            \
              hit20B[cellB[(size_t)(p + k)]] = 1;                                                               \
            }                                                                                                   \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline void pickInterfaceScanDenseAvx512##SUFFIX(                              \
      const Token* __restrict__ tok, const int* __restrict__ a, size_t na,                                      \
      double bMinX, double bMaxX, double bMinY, double bMaxY, double bMinZ, double bMaxZ,                       \
      int64_t cMinX, int64_t cMinY, int64_t cMinZ, int64_t nx, int64_t ny, int64_t nz,                          \
      int64_t sx, int64_t sy, const int* __restrict__ denseB, const PickVoxel* __restrict__ buckets,            \
      int* __restrict__ bkRem15, const size_t* __restrict__ cellB,                                              \
      const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,              \
      uint8_t* __restrict__ hit15A, uint8_t* __restrict__ hit15B, uint8_t* __restrict__ hit20A,                 \
      uint8_t* __restrict__ hit20B, bool& any15, bool& any20) noexcept {                                        \
    PROLOG                                                                                                      \
    constexpr double INV_CELL = 16.0 / 321.0;                                                                   \
    const double loX = bMinX - 20.0625, hiX = bMaxX + 20.0625;                                                  \
    const double loY = bMinY - 20.0625, hiY = bMaxY + 20.0625;                                                  \
    const double loZ = bMinZ - 20.0625, hiZ = bMaxZ + 20.0625;                                                  \
    for (size_t ia = 0; ia < na; ++ia) {                                                                        \
      const auto& pa = tok[(size_t)a[ia]].c;                                                                    \
      if (pa[0] < loX || pa[0] > hiX || pa[1] < loY || pa[1] > hiY || pa[2] < loZ || pa[2] > hiZ) continue;     \
      const int64_t cx = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(pa[0] * INV_CELL)));  \
      const int64_t cy = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(pa[1] * INV_CELL)));  \
      const int64_t cz = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(pa[2] * INV_CELL)));  \
      const int64_t cx0 = cx - cMinX + 1, cy0 = cy - cMinY + 1, cz0 = cz - cMinZ + 1;                            \
      int centerBid = -1;                                                                                       \
      if (cx0 >= 0 && cx0 < nx && cy0 >= 0 && cy0 < ny && cz0 >= 0 && cz0 < nz) {                               \
        centerBid = denseB[(size_t)(cx0 * sx + cy0 * sy + cz0)];                                                \
        if (centerBid >= 0 && !(hit15A[ia] && bkRem15[(size_t)centerBid] == 0)) {                               \
          const auto& bk = buckets[(size_t)centerBid];                                                          \
          checkBucketPaddedAvx512##SUFFIX(ia, pa[0], pa[1], pa[2], bk.start, bk.start + bk.count, cellB, bx,    \
                                          by, bz, hit15A, hit15B, hit20A, hit20B, any15, any20,                 \
                                          bkRem15[(size_t)centerBid]);                                          \
        }                                                                                                       \
      }                                                                                                         \
      const int64_t ox0 = std::max<int64_t>(0, cx - cMinX), ox1 = std::min<int64_t>(nx - 1, cx - cMinX + 2);    \
      const int64_t oy0 = std::max<int64_t>(0, cy - cMinY), oy1 = std::min<int64_t>(ny - 1, cy - cMinY + 2);    \
      const int64_t oz0 = std::max<int64_t>(0, cz - cMinZ), oz1 = std::min<int64_t>(nz - 1, cz - cMinZ + 2);    \
      for (int64_t ox = ox0; ox <= ox1; ++ox) {                                                                 \
        const int64_t xBase = ox * sx;                                                                          \
        for (int64_t oy = oy0; oy <= oy1; ++oy) {                                                               \
          const int64_t xyBase = xBase + oy * sy;                                                               \
          for (int64_t oz = oz0; oz <= oz1; ++oz) {                                                             \
            const int bid = denseB[(size_t)(xyBase + oz)];                                                      \
            if (bid < 0 || bid == centerBid) continue;                                                          \
            if (hit15A[ia] && bkRem15[(size_t)bid] == 0) continue;                                              \
            const auto& bk = buckets[(size_t)bid];                                                              \
            checkBucketPaddedAvx512##SUFFIX(ia, pa[0], pa[1], pa[2], bk.start, bk.start + bk.count, cellB, bx,  \
                                            by, bz, hit15A, hit15B, hit20A, hit20B, any15, any20,               \
                                            bkRem15[(size_t)bid]);                                              \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline size_t cropDistRunAvx512##SUFFIX(                                       \
      const Token* __restrict__ tPtr, const int* __restrict__ vPtr, size_t vi, size_t nValid,                   \
      double qx, double qy, double qz, DistTok* __restrict__ order) noexcept {                                  \
    PROLOG                                                                                                      \
    const __m512d vqx = _mm512_set1_pd(qx), vqy = _mm512_set1_pd(qy), vqz = _mm512_set1_pd(qz);                 \
    const __m512d vLo = _mm512_set1_pd(0x1p-511), vHi = _mm512_set1_pd(0x1p510), vZero = _mm512_setzero_pd();   \
    const __m512i vAbsMask = _mm512_set1_epi64(0x7fffffffffffffffll);                                           \
    for (; vi + 8 <= nValid; vi += 8) {                                                                         \
      const int t0 = vPtr[vi], t1 = vPtr[vi + 1], t2 = vPtr[vi + 2], t3 = vPtr[vi + 3];                         \
      const int t4 = vPtr[vi + 4], t5 = vPtr[vi + 5], t6 = vPtr[vi + 6], t7 = vPtr[vi + 7];                     \
      const __m512d vx = _mm512_set_pd(tPtr[t7].c[0], tPtr[t6].c[0], tPtr[t5].c[0], tPtr[t4].c[0],              \
                                       tPtr[t3].c[0], tPtr[t2].c[0], tPtr[t1].c[0], tPtr[t0].c[0]);             \
      const __m512d vy = _mm512_set_pd(tPtr[t7].c[1], tPtr[t6].c[1], tPtr[t5].c[1], tPtr[t4].c[1],              \
                                       tPtr[t3].c[1], tPtr[t2].c[1], tPtr[t1].c[1], tPtr[t0].c[1]);             \
      const __m512d vz = _mm512_set_pd(tPtr[t7].c[2], tPtr[t6].c[2], tPtr[t5].c[2], tPtr[t4].c[2],              \
                                       tPtr[t3].c[2], tPtr[t2].c[2], tPtr[t1].c[2], tPtr[t0].c[2]);             \
      const __m512d dx = _mm512_sub_pd(vx, vqx), dy = _mm512_sub_pd(vy, vqy), dz = _mm512_sub_pd(vz, vqz);      \
      const __m512d ax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dx), vAbsMask));              \
      const __m512d ay = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dy), vAbsMask));              \
      const __m512d az = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dz), vAbsMask));              \
      const __m512d lg = _mm512_max_pd(ax, _mm512_max_pd(ay, az));                                              \
      const __mmask8 okZero = _mm512_cmp_pd_mask(lg, vZero, _CMP_EQ_OQ);                                        \
      const __mmask8 okRange = _mm512_cmp_pd_mask(lg, vLo, _CMP_GE_OQ) & _mm512_cmp_pd_mask(lg, vHi, _CMP_LE_OQ); \
      const __mmask8 nanM = _mm512_cmp_pd_mask(dx, dx, _CMP_UNORD_Q) | _mm512_cmp_pd_mask(dy, dy, _CMP_UNORD_Q) | \
                            _mm512_cmp_pd_mask(dz, dz, _CMP_UNORD_Q);                                           \
      if (((okZero | okRange) & ~nanM) != 0xff) return vi;                                                      \
      const __m512d vd = _mm512_sqrt_pd(D2_EXPR(dx, dy, dz));                                                   \
      alignas(64) double ds[8];                                                                                 \
      _mm512_store_pd(ds, vd);                                                                                  \
      order[vi + 0] = {ds[0], t0}; order[vi + 1] = {ds[1], t1};                                                 \
      order[vi + 2] = {ds[2], t2}; order[vi + 3] = {ds[3], t3};                                                 \
      order[vi + 4] = {ds[4], t4}; order[vi + 5] = {ds[5], t5};                                                 \
      order[vi + 6] = {ds[6], t6}; order[vi + 7] = {ds[7], t7};                                                 \
    }                                                                                                           \
    return vi;                                                                                                  \
  }

#define B2CROP_DEFINE_AVX2_KERNELS(SUFFIX, ATTR, PROLOG, D2_EXPR)                                               \
  ATTR __attribute__((noinline)) inline bool hasContactSoAAvx2##SUFFIX(                                         \
      const double* __restrict__ cx, const double* __restrict__ cy, const double* __restrict__ cz,              \
      int s1, int e1, const double* __restrict__ bx, const double* __restrict__ by,                             \
      const double* __restrict__ bz, int n2, double r2) noexcept {                                              \
    PROLOG                                                                                                      \
    const __m256d vr2 = _mm256_set1_pd(r2);                                                                     \
    for (int i = s1; i < e1; ++i) {                                                                             \
      const double px = cx[i], py = cy[i], pz = cz[i];                                                          \
      const __m256d vx = _mm256_set1_pd(px), vy = _mm256_set1_pd(py), vz = _mm256_set1_pd(pz);                  \
      int j = 0;                                                                                                \
      for (; j + 4 <= n2; j += 4) {                                                                             \
        const __m256d dx = _mm256_sub_pd(vx, _mm256_loadu_pd(bx + j));                                          \
        const __m256d dy = _mm256_sub_pd(vy, _mm256_loadu_pd(by + j));                                          \
        const __m256d dz = _mm256_sub_pd(vz, _mm256_loadu_pd(bz + j));                                          \
        const __m256d d2 = D2_EXPR(dx, dy, dz);                                                                 \
        if (_mm256_movemask_pd(_mm256_cmp_pd(d2, vr2, _CMP_LE_OQ)) != 0) return true;                           \
      }                                                                                                         \
      for (; j < n2; ++j) {                                                                                     \
        const double dx = px - bx[j], dy = py - by[j], dz = pz - bz[j];                                         \
        double d2 = dx * dx;                                                                                    \
        d2 += dy * dy;                                                                                          \
        d2 += dz * dz;                                                                                          \
        if (d2 <= r2) return true;                                                                              \
      }                                                                                                         \
    }                                                                                                           \
    return false;                                                                                               \
  }                                                                                                             \
                                                                                                                \
  ATTR static inline bool hasContactPaddedAvx2##SUFFIX(                                                         \
      const double* __restrict__ cx, const double* __restrict__ cy, const double* __restrict__ cz,              \
      int s1, int e1, int s2, int e2, double r2) noexcept {                                                     \
    PROLOG                                                                                                      \
    if ((e1 - s1) > (e2 - s2)) {                                                                                \
      std::swap(s1, s2);                                                                                        \
      std::swap(e1, e2);                                                                                        \
    }                                                                                                           \
    const int n2 = e2 - s2;                                                                                     \
    if (n2 <= 0) return false;                                                                                  \
    const double* bx = cx + s2;                                                                                 \
    const double* by = cy + s2;                                                                                 \
    const double* bz = cz + s2;                                                                                 \
    if (n2 < 4) {                                                                                               \
      for (int i = s1; i < e1; ++i) {                                                                           \
        const double px = cx[i], py = cy[i], pz = cz[i];                                                        \
        for (int j = 0; j < n2; ++j) {                                                                          \
          const double dx = px - bx[j], dy = py - by[j], dz = pz - bz[j];                                       \
          double d2 = dx * dx;                                                                                  \
          d2 += dy * dy;                                                                                        \
          d2 += dz * dz;                                                                                        \
          if (d2 <= r2) return true;                                                                            \
        }                                                                                                       \
      }                                                                                                         \
      return false;                                                                                             \
    }                                                                                                           \
    return hasContactSoAAvx2##SUFFIX(cx, cy, cz, s1, e1, bx, by, bz, n2, r2);                                   \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline void scanVoxelsDense64Avx2##SUFFIX(                                     \
      const DenseVoxel* __restrict__ buckets, size_t nBuckets, const ChainRun* __restrict__ voxelRuns,          \
      const int* __restrict__ denseGrid, const int64_t* __restrict__ denseOffs,                                 \
      const double* __restrict__ cxPtr, const double* __restrict__ cyPtr, const double* __restrict__ czPtr,     \
      uint64_t* __restrict__ needMask, const int* __restrict__ rawChain, double r2,                             \
      int& remainingPotentialPairs, std::pair<int, int>* __restrict__ outPairs, int& nFound) noexcept {         \
    PROLOG                                                                                                      \
    for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {                                                            \
      if (remainingPotentialPairs == 0) return;                                                                 \
      const auto& bk = buckets[bIdx];                                                                           \
      if (bk.runStart < 0) continue;                                                                            \
      for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {                                                        \
        const auto& run1 = voxelRuns[(size_t)r1];                                                               \
        if ((needMask[(size_t)run1.cid] & bk.chainMask) == 0ull) continue;                                      \
        for (int r2Idx = r1 + 1; r2Idx < bk.runEnd; ++r2Idx) {                                                  \
          const auto& run2 = voxelRuns[(size_t)r2Idx];                                                          \
          if (((needMask[(size_t)run1.cid] >> run2.cid) & 1ull) == 0ull) continue;                              \
          if (hasContactPaddedAvx2##SUFFIX(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end,     \
                                           r2)) {                                                               \
            needMask[(size_t)run1.cid] &= ~(1ull << run2.cid);                                                  \
            needMask[(size_t)run2.cid] &= ~(1ull << run1.cid);                                                  \
            if (remainingPotentialPairs > 0) --remainingPotentialPairs;                                         \
            const int ch1 = rawChain[(size_t)run1.cid], ch2 = rawChain[(size_t)run2.cid];                       \
            outPairs[nFound++] = {std::min(ch1, ch2), std::max(ch1, ch2)};                                      \
            if (remainingPotentialPairs == 0) return;                                                           \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
    for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {                                                            \
      if (remainingPotentialPairs == 0) return;                                                                 \
      const auto& bk = buckets[bIdx];                                                                           \
      const ChainRun bkSingle{bk.firstCid, bk.start, bk.start + bk.count};                                      \
      const ChainRun* r1Ptr = (bk.runStart >= 0) ? (voxelRuns + bk.runStart) : &bkSingle;                       \
      const int r1Cnt = (bk.runStart >= 0) ? (bk.runEnd - bk.runStart) : 1;                                     \
      uint64_t bkNeed = 0ull;                                                                                   \
      for (int i = 0; i < r1Cnt; ++i) bkNeed |= needMask[(size_t)r1Ptr[i].cid];                                 \
      if (bkNeed == 0ull) continue;                                                                             \
      const int64_t bkKey = (int64_t)bk.gPos;                                                                   \
      for (int d = 0; d < 13; ++d) {                                                                            \
        const int nbIdx = denseGrid[(size_t)(bkKey + denseOffs[d])];                                            \
        if (nbIdx < 0) continue;                                                                                \
        const auto& nb = buckets[(size_t)nbIdx];                                                                \
        if ((bkNeed & nb.chainMask) == 0ull) continue;                                                          \
        const ChainRun nbSingle{nb.firstCid, nb.start, nb.start + nb.count};                                    \
        const ChainRun* r2Ptr = (nb.runStart >= 0) ? (voxelRuns + nb.runStart) : &nbSingle;                     \
        const int r2Cnt = (nb.runStart >= 0) ? (nb.runEnd - nb.runStart) : 1;                                   \
        for (int i = 0; i < r1Cnt; ++i) {                                                                       \
          const auto& run1 = r1Ptr[i];                                                                          \
          if ((needMask[(size_t)run1.cid] & nb.chainMask) == 0ull) continue;                                    \
          for (int j = 0; j < r2Cnt; ++j) {                                                                     \
            const auto& run2 = r2Ptr[j];                                                                        \
            if (run1.cid == run2.cid || ((needMask[(size_t)run1.cid] >> run2.cid) & 1ull) == 0ull) continue;    \
            if (hasContactPaddedAvx2##SUFFIX(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start,             \
                                             run2.end, r2)) {                                                   \
              needMask[(size_t)run1.cid] &= ~(1ull << run2.cid);                                                \
              needMask[(size_t)run2.cid] &= ~(1ull << run1.cid);                                                \
              if (remainingPotentialPairs > 0) --remainingPotentialPairs;                                       \
              const int ch1 = rawChain[(size_t)run1.cid], ch2 = rawChain[(size_t)run2.cid];                     \
              outPairs[nFound++] = {std::min(ch1, ch2), std::max(ch1, ch2)};                                    \
              if (remainingPotentialPairs == 0) return;                                                         \
            }                                                                                                   \
          }                                                                                                     \
        }                                                                                                       \
        bkNeed = 0ull;                                                                                          \
        for (int i = 0; i < r1Cnt; ++i) bkNeed |= needMask[(size_t)r1Ptr[i].cid];                               \
        if (bkNeed == 0ull) break;                                                                              \
      }                                                                                                         \
    }                                                                                                           \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline void checkBucketPaddedAvx2##SUFFIX(                                     \
      size_t ia, double px, double py, double pz, int start, int end, const size_t* __restrict__ cellB,         \
      const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,              \
      uint8_t* __restrict__ hit15A, uint8_t* __restrict__ hit15B, uint8_t* __restrict__ hit20A,                 \
      uint8_t* __restrict__ hit20B, bool& any15, bool& any20, int& rem) noexcept {                              \
    PROLOG                                                                                                      \
    if (hit15A[ia] && rem == 0) return;                                                                         \
    const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz);                 \
    const __m256d vSure15 = _mm256_set1_pd(224.999999999999), vLim15 = _mm256_set1_pd(225.0);                   \
    const __m256d vSure20 = _mm256_set1_pd(399.999999999999), vLim20 = _mm256_set1_pd(400.0);                   \
    int p = start;                                                                                              \
    for (; p + 4 <= end; p += 4) {                                                                              \
      const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(bx + p));                                           \
      const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(by + p));                                           \
      const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(bz + p));                                           \
      const __m256d d2 = D2_EXPR(dx, dy, dz);                                                                   \
      const unsigned mLe15 = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, vLim15, _CMP_LE_OQ));               \
      unsigned mHit15 = 0u;                                                                                     \
      if (mLe15) {                                                                                              \
        mHit15 = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, vSure15, _CMP_LT_OQ));                          \
        unsigned mStrip = mLe15 & ~mHit15;                                                                      \
        if (mStrip) {                                                                                           \
          alignas(32) double d2s[4];                                                                            \
          _mm256_store_pd(d2s, d2);                                                                             \
          while (mStrip) {                                                                                      \
            const int k = __builtin_ctz(mStrip);                                                                \
            mStrip &= mStrip - 1u;                                                                              \
            if (_mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2s[k]))) < 15.0) mHit15 |= (1u << k);   \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
      if (mHit15) {                                                                                             \
        hit15A[ia] = 1;                                                                                         \
        any15 = true;                                                                                           \
        while (mHit15) {                                                                                        \
          const int k = __builtin_ctz(mHit15);                                                                  \
          mHit15 &= mHit15 - 1u;                                                                                \
          const size_t jb = cellB[(size_t)(p + k)];                                                             \
          if (!hit15B[jb]) {                                                                                    \
            hit15B[jb] = 1;                                                                                     \
            --rem;                                                                                              \
          }                                                                                                     \
        }                                                                                                       \
        if (rem == 0) return;                                                                                   \
      } else if (!any15) {                                                                                      \
        const unsigned mLe20 = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, vLim20, _CMP_LE_OQ));             \
        if (mLe20) {                                                                                            \
          unsigned mHit20 = (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(d2, vSure20, _CMP_LT_OQ));               \
          unsigned mStrip = mLe20 & ~mHit20;                                                                    \
          if (mStrip) {                                                                                         \
            alignas(32) double d2s[4];                                                                          \
            _mm256_store_pd(d2s, d2);                                                                           \
            while (mStrip) {                                                                                    \
              const int k = __builtin_ctz(mStrip);                                                              \
              mStrip &= mStrip - 1u;                                                                            \
              if (_mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2s[k]))) < 20.0) mHit20 |= (1u << k); \
            }                                                                                                   \
          }                                                                                                     \
          if (mHit20) {                                                                                         \
            hit20A[ia] = 1;                                                                                     \
            any20 = true;                                                                                       \
            while (mHit20) {                                                                                    \
              const int k = __builtin_ctz(mHit20);                                                              \
              mHit20 &= mHit20 - 1u;                                                                            \
              hit20B[cellB[(size_t)(p + k)]] = 1;                                                               \
            }                                                                                                   \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
    for (; p < end; ++p) {                                                                                      \
      const size_t jb = cellB[(size_t)p];                                                                       \
      if (hit15A[ia] && hit15B[jb]) continue;                                                                   \
      const double dx = px - bx[(size_t)p], dy = py - by[(size_t)p], dz = pz - bz[(size_t)p];                   \
      double d2 = dx * dx;                                                                                      \
      d2 += dy * dy;                                                                                            \
      d2 += dz * dz;                                                                                            \
      if (d2 < 224.999999999999 ||                                                                              \
          (d2 <= 225.0 && _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2))) < 15.0)) {               \
        hit15A[ia] = 1;                                                                                         \
        any15 = true;                                                                                           \
        if (!hit15B[jb]) { hit15B[jb] = 1; --rem; }                                                             \
        if (rem == 0) return;                                                                                   \
      } else if (!any15 &&                                                                                      \
                 (d2 < 399.999999999999 ||                                                                      \
                  (d2 <= 400.0 && _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(d2))) < 20.0))) {      \
        hit20A[ia] = 1;                                                                                         \
        hit20B[jb] = 1;                                                                                         \
        any20 = true;                                                                                           \
      }                                                                                                         \
    }                                                                                                           \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline void pickInterfaceScanDenseAvx2##SUFFIX(                                \
      const Token* __restrict__ tok, const int* __restrict__ a, size_t na,                                      \
      double bMinX, double bMaxX, double bMinY, double bMaxY, double bMinZ, double bMaxZ,                       \
      int64_t cMinX, int64_t cMinY, int64_t cMinZ, int64_t nx, int64_t ny, int64_t nz,                          \
      int64_t sx, int64_t sy, const int* __restrict__ denseB, const PickVoxel* __restrict__ buckets,            \
      int* __restrict__ bkRem15, const size_t* __restrict__ cellB,                                              \
      const double* __restrict__ bx, const double* __restrict__ by, const double* __restrict__ bz,              \
      uint8_t* __restrict__ hit15A, uint8_t* __restrict__ hit15B, uint8_t* __restrict__ hit20A,                 \
      uint8_t* __restrict__ hit20B, bool& any15, bool& any20) noexcept {                                        \
    PROLOG                                                                                                      \
    constexpr double INV_CELL = 16.0 / 321.0;                                                                   \
    const double loX = bMinX - 20.0625, hiX = bMaxX + 20.0625;                                                  \
    const double loY = bMinY - 20.0625, hiY = bMaxY + 20.0625;                                                  \
    const double loZ = bMinZ - 20.0625, hiZ = bMaxZ + 20.0625;                                                  \
    for (size_t ia = 0; ia < na; ++ia) {                                                                        \
      const auto& pa = tok[(size_t)a[ia]].c;                                                                    \
      if (pa[0] < loX || pa[0] > hiX || pa[1] < loY || pa[1] > hiY || pa[2] < loZ || pa[2] > hiZ) continue;     \
      const int64_t cx = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(pa[0] * INV_CELL)));  \
      const int64_t cy = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(pa[1] * INV_CELL)));  \
      const int64_t cz = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(pa[2] * INV_CELL)));  \
      const int64_t cx0 = cx - cMinX + 1, cy0 = cy - cMinY + 1, cz0 = cz - cMinZ + 1;                            \
      int centerBid = -1;                                                                                       \
      if (cx0 >= 0 && cx0 < nx && cy0 >= 0 && cy0 < ny && cz0 >= 0 && cz0 < nz) {                               \
        centerBid = denseB[(size_t)(cx0 * sx + cy0 * sy + cz0)];                                                \
        if (centerBid >= 0 && !(hit15A[ia] && bkRem15[(size_t)centerBid] == 0)) {                               \
          const auto& bk = buckets[(size_t)centerBid];                                                          \
          checkBucketPaddedAvx2##SUFFIX(ia, pa[0], pa[1], pa[2], bk.start, bk.start + bk.count, cellB, bx,      \
                                        by, bz, hit15A, hit15B, hit20A, hit20B, any15, any20,                   \
                                        bkRem15[(size_t)centerBid]);                                            \
        }                                                                                                       \
      }                                                                                                         \
      const int64_t ox0 = std::max<int64_t>(0, cx - cMinX), ox1 = std::min<int64_t>(nx - 1, cx - cMinX + 2);    \
      const int64_t oy0 = std::max<int64_t>(0, cy - cMinY), oy1 = std::min<int64_t>(ny - 1, cy - cMinY + 2);    \
      const int64_t oz0 = std::max<int64_t>(0, cz - cMinZ), oz1 = std::min<int64_t>(nz - 1, cz - cMinZ + 2);    \
      for (int64_t ox = ox0; ox <= ox1; ++ox) {                                                                 \
        const int64_t xBase = ox * sx;                                                                          \
        for (int64_t oy = oy0; oy <= oy1; ++oy) {                                                               \
          const int64_t xyBase = xBase + oy * sy;                                                               \
          for (int64_t oz = oz0; oz <= oz1; ++oz) {                                                             \
            const int bid = denseB[(size_t)(xyBase + oz)];                                                      \
            if (bid < 0 || bid == centerBid) continue;                                                          \
            if (hit15A[ia] && bkRem15[(size_t)bid] == 0) continue;                                              \
            const auto& bk = buckets[(size_t)bid];                                                              \
            checkBucketPaddedAvx2##SUFFIX(ia, pa[0], pa[1], pa[2], bk.start, bk.start + bk.count, cellB, bx,    \
                                          by, bz, hit15A, hit15B, hit20A, hit20B, any15, any20,                 \
                                          bkRem15[(size_t)bid]);                                                \
          }                                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
  }                                                                                                             \
                                                                                                                \
  ATTR __attribute__((noinline)) inline size_t cropDistRunAvx2##SUFFIX(                                         \
      const Token* __restrict__ tPtr, const int* __restrict__ vPtr, size_t vi, size_t nValid,                   \
      double qx, double qy, double qz, DistTok* __restrict__ order) noexcept {                                  \
    PROLOG                                                                                                      \
    const __m256d vqx = _mm256_set1_pd(qx), vqy = _mm256_set1_pd(qy), vqz = _mm256_set1_pd(qz);                 \
    const __m256d vLo = _mm256_set1_pd(0x1p-511), vHi = _mm256_set1_pd(0x1p510), vZero = _mm256_setzero_pd();   \
    const __m256d vAbsMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffll));                     \
    for (; vi + 4 <= nValid; vi += 4) {                                                                         \
      const int t0 = vPtr[vi], t1 = vPtr[vi + 1], t2 = vPtr[vi + 2], t3 = vPtr[vi + 3];                         \
      const __m256d vx = _mm256_set_pd(tPtr[t3].c[0], tPtr[t2].c[0], tPtr[t1].c[0], tPtr[t0].c[0]);             \
      const __m256d vy = _mm256_set_pd(tPtr[t3].c[1], tPtr[t2].c[1], tPtr[t1].c[1], tPtr[t0].c[1]);             \
      const __m256d vz = _mm256_set_pd(tPtr[t3].c[2], tPtr[t2].c[2], tPtr[t1].c[2], tPtr[t0].c[2]);             \
      const __m256d dx = _mm256_sub_pd(vx, vqx), dy = _mm256_sub_pd(vy, vqy), dz = _mm256_sub_pd(vz, vqz);      \
      const __m256d ax = _mm256_and_pd(dx, vAbsMask), ay = _mm256_and_pd(dy, vAbsMask),                         \
                    az = _mm256_and_pd(dz, vAbsMask);                                                           \
      const __m256d lg = _mm256_max_pd(ax, _mm256_max_pd(ay, az));                                              \
      const int okZero = _mm256_movemask_pd(_mm256_cmp_pd(lg, vZero, _CMP_EQ_OQ));                              \
      const int okRange = _mm256_movemask_pd(                                                                   \
          _mm256_and_pd(_mm256_cmp_pd(lg, vLo, _CMP_GE_OQ), _mm256_cmp_pd(lg, vHi, _CMP_LE_OQ)));               \
      const int nanM = _mm256_movemask_pd(_mm256_cmp_pd(dx, dx, _CMP_UNORD_Q)) |                                \
                       _mm256_movemask_pd(_mm256_cmp_pd(dy, dy, _CMP_UNORD_Q)) |                                \
                       _mm256_movemask_pd(_mm256_cmp_pd(dz, dz, _CMP_UNORD_Q));                                 \
      if (((okZero | okRange) & ~nanM) != 0xf) return vi;                                                       \
      const __m256d vd = _mm256_sqrt_pd(D2_EXPR(dx, dy, dz));                                                   \
      alignas(32) double ds[4];                                                                                 \
      _mm256_store_pd(ds, vd);                                                                                  \
      order[vi + 0] = {ds[0], t0}; order[vi + 1] = {ds[1], t1};                                                 \
      order[vi + 2] = {ds[2], t2}; order[vi + 3] = {ds[3], t3};                                                 \
    }                                                                                                           \
    return vi;                                                                                                  \
  }

B2CROP_DEFINE_AVX512_KERNELS(NoFma, __attribute__((target("avx512f") B2CROP_NO_CONTRACT_ATTR)),
                             B2CROP_CLANG_FP_CONTRACT_OFF, B2CROP_D2_512_NOFMA)
B2CROP_DEFINE_AVX2_KERNELS(NoFma, __attribute__((target("avx2") B2CROP_NO_CONTRACT_ATTR)),
                           B2CROP_CLANG_FP_CONTRACT_OFF, B2CROP_D2_256_NOFMA)
#if defined(__FMA__) || defined(__AVX512F__)
B2CROP_DEFINE_AVX512_KERNELS(Fma, __attribute__((target("avx512f"))), , B2CROP_D2_512_FMA)
B2CROP_DEFINE_AVX2_KERNELS(Fma, __attribute__((target("avx2,fma"))), , B2CROP_D2_256_FMA)
#endif

#undef B2CROP_DEFINE_AVX512_KERNELS
#undef B2CROP_DEFINE_AVX2_KERNELS
#undef B2CROP_D2_512_NOFMA
#undef B2CROP_D2_512_FMA
#undef B2CROP_D2_256_NOFMA
#undef B2CROP_D2_256_FMA

__attribute__((target("avx512f"), noinline))
inline void updateMinMaxAllAvx512(
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const int* __restrict__ pcid, size_t nFin,
    double* __restrict__ minX, double* __restrict__ maxX,
    double* __restrict__ minY, double* __restrict__ maxY,
    double* __restrict__ minZ, double* __restrict__ maxZ) noexcept {
  for (size_t i = 0; i < nFin;) {
    const int c = pcid[i];
    size_t j = i + 1;
    while (j < nFin && pcid[j] == c) ++j;
    double lx = minX[(size_t)c], hx = maxX[(size_t)c];
    double ly = minY[(size_t)c], hy = maxY[(size_t)c];
    double lz = minZ[(size_t)c], hz = maxZ[(size_t)c];
    size_t k = i;
    if (j - i >= 8) {
      __m512d vMinX = _mm512_set1_pd(lx), vMaxX = _mm512_set1_pd(hx);
      __m512d vMinY = _mm512_set1_pd(ly), vMaxY = _mm512_set1_pd(hy);
      __m512d vMinZ = _mm512_set1_pd(lz), vMaxZ = _mm512_set1_pd(hz);
      for (; k + 8 <= j; k += 8) {
        const __m512d vx = _mm512_loadu_pd(px + k);
        const __m512d vy = _mm512_loadu_pd(py + k);
        const __m512d vz = _mm512_loadu_pd(pz + k);
        vMinX = _mm512_min_pd(vMinX, vx); vMaxX = _mm512_max_pd(vMaxX, vx);
        vMinY = _mm512_min_pd(vMinY, vy); vMaxY = _mm512_max_pd(vMaxY, vy);
        vMinZ = _mm512_min_pd(vMinZ, vz); vMaxZ = _mm512_max_pd(vMaxZ, vz);
      }
      lx = _mm512_reduce_min_pd(vMinX); hx = _mm512_reduce_max_pd(vMaxX);
      ly = _mm512_reduce_min_pd(vMinY); hy = _mm512_reduce_max_pd(vMaxY);
      lz = _mm512_reduce_min_pd(vMinZ); hz = _mm512_reduce_max_pd(vMaxZ);
    }
    for (; k < j; ++k) {
      const double x = px[k], y = py[k], z = pz[k];
      if (x < lx) lx = x;
      if (x > hx) hx = x;
      if (y < ly) ly = y;
      if (y > hy) hy = y;
      if (z < lz) lz = z;
      if (z > hz) hz = z;
    }
    minX[(size_t)c] = lx; maxX[(size_t)c] = hx;
    minY[(size_t)c] = ly; maxY[(size_t)c] = hy;
    minZ[(size_t)c] = lz; maxZ[(size_t)c] = hz;
    i = j;
  }
}

__attribute__((target("avx2"), noinline))
inline void updateMinMaxAllAvx2(
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const int* __restrict__ pcid, size_t nFin,
    double* __restrict__ minX, double* __restrict__ maxX,
    double* __restrict__ minY, double* __restrict__ maxY,
    double* __restrict__ minZ, double* __restrict__ maxZ) noexcept {
  for (size_t i = 0; i < nFin;) {
    const int c = pcid[i];
    size_t j = i + 1;
    while (j < nFin && pcid[j] == c) ++j;
    double lx = minX[(size_t)c], hx = maxX[(size_t)c];
    double ly = minY[(size_t)c], hy = maxY[(size_t)c];
    double lz = minZ[(size_t)c], hz = maxZ[(size_t)c];
    size_t k = i;
    if (j - i >= 4) {
      __m256d vMinX = _mm256_set1_pd(lx), vMaxX = _mm256_set1_pd(hx);
      __m256d vMinY = _mm256_set1_pd(ly), vMaxY = _mm256_set1_pd(hy);
      __m256d vMinZ = _mm256_set1_pd(lz), vMaxZ = _mm256_set1_pd(hz);
      for (; k + 4 <= j; k += 4) {
        const __m256d vx = _mm256_loadu_pd(px + k);
        const __m256d vy = _mm256_loadu_pd(py + k);
        const __m256d vz = _mm256_loadu_pd(pz + k);
        vMinX = _mm256_min_pd(vMinX, vx); vMaxX = _mm256_max_pd(vMaxX, vx);
        vMinY = _mm256_min_pd(vMinY, vy); vMaxY = _mm256_max_pd(vMaxY, vy);
        vMinZ = _mm256_min_pd(vMinZ, vz); vMaxZ = _mm256_max_pd(vMaxZ, vz);
      }
      alignas(32) double tmp[24];
      _mm256_store_pd(tmp + 0, vMinX); _mm256_store_pd(tmp + 4, vMaxX);
      _mm256_store_pd(tmp + 8, vMinY); _mm256_store_pd(tmp + 12, vMaxY);
      _mm256_store_pd(tmp + 16, vMinZ); _mm256_store_pd(tmp + 20, vMaxZ);
      for (int m = 0; m < 4; ++m) {
        if (tmp[0 + m] < lx) lx = tmp[0 + m];
        if (tmp[4 + m] > hx) hx = tmp[4 + m];
        if (tmp[8 + m] < ly) ly = tmp[8 + m];
        if (tmp[12 + m] > hy) hy = tmp[12 + m];
        if (tmp[16 + m] < lz) lz = tmp[16 + m];
        if (tmp[20 + m] > hz) hz = tmp[20 + m];
      }
    }
    for (; k < j; ++k) {
      const double x = px[k], y = py[k], z = pz[k];
      if (x < lx) lx = x;
      if (x > hx) hx = x;
      if (y < ly) ly = y;
      if (y > hy) hy = y;
      if (z < lz) lz = z;
      if (z > hz) hz = z;
    }
    minX[(size_t)c] = lx; maxX[(size_t)c] = hx;
    minY[(size_t)c] = ly; maxY[(size_t)c] = hy;
    minZ[(size_t)c] = lz; maxZ[(size_t)c] = hz;
    i = j;
  }
}

__attribute__((target("avx512f"), noinline))
inline void insertDenseGridAvx512(
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const int* __restrict__ pcid, size_t nFin, bool useAabb, bool useMask64,
    const uint8_t* __restrict__ chainActive,
    const double* __restrict__ ovMinX, const double* __restrict__ ovMaxX,
    const double* __restrict__ ovMinY, const double* __restrict__ ovMaxY,
    const double* __restrict__ ovMinZ, const double* __restrict__ ovMaxZ,
    double invCell, int64_t minA, int64_t minB, int64_t minC, int64_t strideX, int64_t strideY,
    int* __restrict__ denseGrid, DenseVoxel* __restrict__ bucketsBuf, size_t& nBuckets,
    uint32_t* __restrict__ candIdx, int* __restrict__ candBucket, size_t& nCand) noexcept {
  const __m512d vInv = _mm512_set1_pd(invCell);
  size_t nb = 0, nc = 0;
  for (size_t i = 0; i < nFin;) {
    const int c = pcid[i];
    size_t j = i + 1;
    while (j < nFin && pcid[j] == c) ++j;
    if (useAabb && !chainActive[(size_t)c]) { i = j; continue; }
    const uint64_t cBit = useMask64 ? (1ull << c) : 0ull;
    const double oMinX = useAabb ? ovMinX[(size_t)c] : 0.0;
    const double oMaxX = useAabb ? ovMaxX[(size_t)c] : 0.0;
    const double oMinY = useAabb ? ovMinY[(size_t)c] : 0.0;
    const double oMaxY = useAabb ? ovMaxY[(size_t)c] : 0.0;
    const double oMinZ = useAabb ? ovMinZ[(size_t)c] : 0.0;
    const double oMaxZ = useAabb ? ovMaxZ[(size_t)c] : 0.0;
    const __m512d vLoX = _mm512_set1_pd(oMinX), vHiX = _mm512_set1_pd(oMaxX);
    const __m512d vLoY = _mm512_set1_pd(oMinY), vHiY = _mm512_set1_pd(oMaxY);
    const __m512d vLoZ = _mm512_set1_pd(oMinZ), vHiZ = _mm512_set1_pd(oMaxZ);
    size_t p = i;
    for (; p + 8 <= j; p += 8) {
      const __m512d vx = _mm512_loadu_pd(px + p);
      const __m512d vy = _mm512_loadu_pd(py + p);
      const __m512d vz = _mm512_loadu_pd(pz + p);
      unsigned m = 0xffu;
      if (useAabb) {
        const __mmask8 mx = _mm512_cmp_pd_mask(vx, vLoX, _CMP_GE_OQ) & _mm512_cmp_pd_mask(vx, vHiX, _CMP_LE_OQ);
        const __mmask8 my = _mm512_cmp_pd_mask(vy, vLoY, _CMP_GE_OQ) & _mm512_cmp_pd_mask(vy, vHiY, _CMP_LE_OQ);
        const __mmask8 mz = _mm512_cmp_pd_mask(vz, vLoZ, _CMP_GE_OQ) & _mm512_cmp_pd_mask(vz, vHiZ, _CMP_LE_OQ);
        m = (unsigned)(mx & my & mz);
        if (!m) continue;
      }
      alignas(32) int32_t ca[8], cb[8], cc[8];
      _mm256_store_si256((__m256i*)ca, _mm512_cvttpd_epi32(_mm512_floor_pd(_mm512_mul_pd(vx, vInv))));
      _mm256_store_si256((__m256i*)cb, _mm512_cvttpd_epi32(_mm512_floor_pd(_mm512_mul_pd(vy, vInv))));
      _mm256_store_si256((__m256i*)cc, _mm512_cvttpd_epi32(_mm512_floor_pd(_mm512_mul_pd(vz, vInv))));
      while (m) {
        const int k = __builtin_ctz(m);
        m &= m - 1u;
        const size_t gPos = (size_t)(((int64_t)ca[k] - minA + 1) * strideX +
                                     ((int64_t)cb[k] - minB + 1) * strideY +
                                     ((int64_t)cc[k] - minC + 1));
        int bid = denseGrid[gPos];
        if (bid < 0) {
          bid = (int)nb++;
          denseGrid[gPos] = bid;
          DenseVoxel& bk = bucketsBuf[(size_t)bid];
          bk.gPos = (uint32_t)gPos;
          bk.start = 0; bk.count = 1; bk.firstCid = c;
          bk.runStart = -1; bk.runEnd = 0;
          bk.chainMask = cBit;
        } else {
          DenseVoxel& bk = bucketsBuf[(size_t)bid];
          ++bk.count;
          if (bk.firstCid != c) bk.runStart = -2;
          if (useMask64) bk.chainMask |= cBit;
        }
        candIdx[nc] = (uint32_t)(p + (size_t)k);
        candBucket[nc] = bid;
        ++nc;
      }
    }
    for (; p < j; ++p) {
      const double x = px[p], y = py[p], z = pz[p];
      if (useAabb && (x < oMinX || x > oMaxX || y < oMinY || y > oMaxY || z < oMinZ || z > oMaxZ)) continue;
      const int64_t a = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(x * invCell)));
      const int64_t b = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(y * invCell)));
      const int64_t d = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(z * invCell)));
      const size_t gPos = (size_t)((a - minA + 1) * strideX + (b - minB + 1) * strideY + (d - minC + 1));
      int bid = denseGrid[gPos];
      if (bid < 0) {
        bid = (int)nb++;
        denseGrid[gPos] = bid;
        DenseVoxel& bk = bucketsBuf[(size_t)bid];
        bk.gPos = (uint32_t)gPos;
        bk.start = 0; bk.count = 1; bk.firstCid = c;
        bk.runStart = -1; bk.runEnd = 0;
        bk.chainMask = cBit;
      } else {
        DenseVoxel& bk = bucketsBuf[(size_t)bid];
        ++bk.count;
        if (bk.firstCid != c) bk.runStart = -2;
        if (useMask64) bk.chainMask |= cBit;
      }
      candIdx[nc] = (uint32_t)p;
      candBucket[nc] = bid;
      ++nc;
    }
    i = j;
  }
  nBuckets = nb;
  nCand = nc;
}

__attribute__((target("avx2"), noinline))
inline void insertDenseGridAvx2(
    const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
    const int* __restrict__ pcid, size_t nFin, bool useAabb, bool useMask64,
    const uint8_t* __restrict__ chainActive,
    const double* __restrict__ ovMinX, const double* __restrict__ ovMaxX,
    const double* __restrict__ ovMinY, const double* __restrict__ ovMaxY,
    const double* __restrict__ ovMinZ, const double* __restrict__ ovMaxZ,
    double invCell, int64_t minA, int64_t minB, int64_t minC, int64_t strideX, int64_t strideY,
    int* __restrict__ denseGrid, DenseVoxel* __restrict__ bucketsBuf, size_t& nBuckets,
    uint32_t* __restrict__ candIdx, int* __restrict__ candBucket, size_t& nCand) noexcept {
  const __m256d vInv = _mm256_set1_pd(invCell);
  size_t nb = 0, nc = 0;
  for (size_t i = 0; i < nFin;) {
    const int c = pcid[i];
    size_t j = i + 1;
    while (j < nFin && pcid[j] == c) ++j;
    if (useAabb && !chainActive[(size_t)c]) { i = j; continue; }
    const uint64_t cBit = useMask64 ? (1ull << c) : 0ull;
    const double oMinX = useAabb ? ovMinX[(size_t)c] : 0.0;
    const double oMaxX = useAabb ? ovMaxX[(size_t)c] : 0.0;
    const double oMinY = useAabb ? ovMinY[(size_t)c] : 0.0;
    const double oMaxY = useAabb ? ovMaxY[(size_t)c] : 0.0;
    const double oMinZ = useAabb ? ovMinZ[(size_t)c] : 0.0;
    const double oMaxZ = useAabb ? ovMaxZ[(size_t)c] : 0.0;
    const __m256d vLoX = _mm256_set1_pd(oMinX), vHiX = _mm256_set1_pd(oMaxX);
    const __m256d vLoY = _mm256_set1_pd(oMinY), vHiY = _mm256_set1_pd(oMaxY);
    const __m256d vLoZ = _mm256_set1_pd(oMinZ), vHiZ = _mm256_set1_pd(oMaxZ);
    size_t p = i;
    for (; p + 4 <= j; p += 4) {
      const __m256d vx = _mm256_loadu_pd(px + p);
      const __m256d vy = _mm256_loadu_pd(py + p);
      const __m256d vz = _mm256_loadu_pd(pz + p);
      unsigned m = 0xfu;
      if (useAabb) {
        const __m256d mx = _mm256_and_pd(_mm256_cmp_pd(vx, vLoX, _CMP_GE_OQ), _mm256_cmp_pd(vx, vHiX, _CMP_LE_OQ));
        const __m256d my = _mm256_and_pd(_mm256_cmp_pd(vy, vLoY, _CMP_GE_OQ), _mm256_cmp_pd(vy, vHiY, _CMP_LE_OQ));
        const __m256d mz = _mm256_and_pd(_mm256_cmp_pd(vz, vLoZ, _CMP_GE_OQ), _mm256_cmp_pd(vz, vHiZ, _CMP_LE_OQ));
        m = (unsigned)_mm256_movemask_pd(_mm256_and_pd(mx, _mm256_and_pd(my, mz)));
        if (!m) continue;
      }
      alignas(16) int32_t ca[4], cb[4], cc[4];
      _mm_store_si128((__m128i*)ca, _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_mul_pd(vx, vInv))));
      _mm_store_si128((__m128i*)cb, _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_mul_pd(vy, vInv))));
      _mm_store_si128((__m128i*)cc, _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_mul_pd(vz, vInv))));
      while (m) {
        const int k = __builtin_ctz(m);
        m &= m - 1u;
        const size_t gPos = (size_t)(((int64_t)ca[k] - minA + 1) * strideX +
                                     ((int64_t)cb[k] - minB + 1) * strideY +
                                     ((int64_t)cc[k] - minC + 1));
        int bid = denseGrid[gPos];
        if (bid < 0) {
          bid = (int)nb++;
          denseGrid[gPos] = bid;
          DenseVoxel& bk = bucketsBuf[(size_t)bid];
          bk.gPos = (uint32_t)gPos;
          bk.start = 0; bk.count = 1; bk.firstCid = c;
          bk.runStart = -1; bk.runEnd = 0;
          bk.chainMask = cBit;
        } else {
          DenseVoxel& bk = bucketsBuf[(size_t)bid];
          ++bk.count;
          if (bk.firstCid != c) bk.runStart = -2;
          if (useMask64) bk.chainMask |= cBit;
        }
        candIdx[nc] = (uint32_t)(p + (size_t)k);
        candBucket[nc] = bid;
        ++nc;
      }
    }
    for (; p < j; ++p) {
      const double x = px[p], y = py[p], z = pz[p];
      if (useAabb && (x < oMinX || x > oMaxX || y < oMinY || y > oMaxY || z < oMinZ || z > oMaxZ)) continue;
      const int64_t a = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(x * invCell)));
      const int64_t b = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(y * invCell)));
      const int64_t d = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(z * invCell)));
      const size_t gPos = (size_t)((a - minA + 1) * strideX + (b - minB + 1) * strideY + (d - minC + 1));
      int bid = denseGrid[gPos];
      if (bid < 0) {
        bid = (int)nb++;
        denseGrid[gPos] = bid;
        DenseVoxel& bk = bucketsBuf[(size_t)bid];
        bk.gPos = (uint32_t)gPos;
        bk.start = 0; bk.count = 1; bk.firstCid = c;
        bk.runStart = -1; bk.runEnd = 0;
        bk.chainMask = cBit;
      } else {
        DenseVoxel& bk = bucketsBuf[(size_t)bid];
        ++bk.count;
        if (bk.firstCid != c) bk.runStart = -2;
        if (useMask64) bk.chainMask |= cBit;
      }
      candIdx[nc] = (uint32_t)p;
      candBucket[nc] = bid;
      ++nc;
    }
    i = j;
  }
  nBuckets = nb;
  nCand = nc;
}

__attribute__((target("avx512f"), noinline))
inline void floorMulTokensAvx512(const Token* __restrict__ tok, const int* __restrict__ idx,
                                        size_t n, double scale,
                                        int64_t* __restrict__ cx, int64_t* __restrict__ cy,
                                        int64_t* __restrict__ cz) noexcept {
  const __m512d vSc = _mm512_set1_pd(scale);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const int t0 = idx[i], t1 = idx[i + 1], t2 = idx[i + 2], t3 = idx[i + 3];
    const int t4 = idx[i + 4], t5 = idx[i + 5], t6 = idx[i + 6], t7 = idx[i + 7];
    const __m512d vx = _mm512_set_pd(tok[t7].c[0], tok[t6].c[0], tok[t5].c[0], tok[t4].c[0],
                                     tok[t3].c[0], tok[t2].c[0], tok[t1].c[0], tok[t0].c[0]);
    const __m512d vy = _mm512_set_pd(tok[t7].c[1], tok[t6].c[1], tok[t5].c[1], tok[t4].c[1],
                                     tok[t3].c[1], tok[t2].c[1], tok[t1].c[1], tok[t0].c[1]);
    const __m512d vz = _mm512_set_pd(tok[t7].c[2], tok[t6].c[2], tok[t5].c[2], tok[t4].c[2],
                                     tok[t3].c[2], tok[t2].c[2], tok[t1].c[2], tok[t0].c[2]);
    alignas(64) double fx[8], fy[8], fz[8];
    _mm512_store_pd(fx, _mm512_floor_pd(_mm512_mul_pd(vx, vSc)));
    _mm512_store_pd(fy, _mm512_floor_pd(_mm512_mul_pd(vy, vSc)));
    _mm512_store_pd(fz, _mm512_floor_pd(_mm512_mul_pd(vz, vSc)));
    for (int k = 0; k < 8; ++k) {
      cx[i + (size_t)k] = (int64_t)fx[k];
      cy[i + (size_t)k] = (int64_t)fy[k];
      cz[i + (size_t)k] = (int64_t)fz[k];
    }
  }
  for (; i < n; ++i) {
    const auto& p = tok[(size_t)idx[i]].c;
    cx[i] = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(p[0] * scale)));
    cy[i] = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(p[1] * scale)));
    cz[i] = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(p[2] * scale)));
  }
}

__attribute__((target("avx2"), noinline))
inline void floorMulTokensAvx2(const Token* __restrict__ tok, const int* __restrict__ idx,
                                      size_t n, double scale,
                                      int64_t* __restrict__ cx, int64_t* __restrict__ cy,
                                      int64_t* __restrict__ cz) noexcept {
  const __m256d vSc = _mm256_set1_pd(scale);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const int t0 = idx[i], t1 = idx[i + 1], t2 = idx[i + 2], t3 = idx[i + 3];
    const __m256d vx = _mm256_set_pd(tok[t3].c[0], tok[t2].c[0], tok[t1].c[0], tok[t0].c[0]);
    const __m256d vy = _mm256_set_pd(tok[t3].c[1], tok[t2].c[1], tok[t1].c[1], tok[t0].c[1]);
    const __m256d vz = _mm256_set_pd(tok[t3].c[2], tok[t2].c[2], tok[t1].c[2], tok[t0].c[2]);
    alignas(32) double fx[4], fy[4], fz[4];
    _mm256_store_pd(fx, _mm256_floor_pd(_mm256_mul_pd(vx, vSc)));
    _mm256_store_pd(fy, _mm256_floor_pd(_mm256_mul_pd(vy, vSc)));
    _mm256_store_pd(fz, _mm256_floor_pd(_mm256_mul_pd(vz, vSc)));
    for (int k = 0; k < 4; ++k) {
      cx[i + (size_t)k] = (int64_t)fx[k];
      cy[i + (size_t)k] = (int64_t)fy[k];
      cz[i + (size_t)k] = (int64_t)fz[k];
    }
  }
  for (; i < n; ++i) {
    const auto& p = tok[(size_t)idx[i]].c;
    cx[i] = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(p[0] * scale)));
    cy[i] = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(p[1] * scale)));
    cz[i] = (int64_t)_mm_cvtsd_f64(_mm_floor_sd(_mm_setzero_pd(), _mm_set_sd(p[2] * scale)));
  }
}
#endif

// Exact SIMD contact test between two contiguous SoA atom ranges [s1, e1) and [s2, e2):
// returns true iff exists (i, j) with squared distance <= r2 (bit-identical to squaredDistance with e == 0
// under both contracted FMA and -ffp-contract=off).
inline bool hasContactSoA(const double* cx, const double* cy, const double* cz,
                          int s1, int e1, int s2, int e2, double r2, int e) noexcept {
  if (e == 0) {
    // Keep outer loop on the smaller range so inner SIMD loop has maximum vector width.
    if ((e1 - s1) > (e2 - s2)) {
      std::swap(s1, s2);
      std::swap(e1, e2);
    }
    const int n1 = e1 - s1;
    const int n2 = e2 - s2;
    if (n1 <= 0 || n2 <= 0) return false;
    const double* bx = cx + s2;
    const double* by = cy + s2;
    const double* bz = cz + s2;
#if B2CROP_X86_RUNTIME_SIMD
    if (n2 >= 4) {
      const int mode = simdDispatchMode();
      if (mode == 2 && n2 >= 8) return hasContactSoAAvx512NoFma(cx, cy, cz, s1, e1, bx, by, bz, n2, r2);
      if (mode == 1 || mode == 2) return hasContactSoAAvx2NoFma(cx, cy, cz, s1, e1, bx, by, bz, n2, r2);
#if defined(__FMA__) || defined(__AVX512F__)
      if (mode == 4 && n2 >= 8) return hasContactSoAAvx512Fma(cx, cy, cz, s1, e1, bx, by, bz, n2, r2);
      if (mode == 3 || mode == 4) return hasContactSoAAvx2Fma(cx, cy, cz, s1, e1, bx, by, bz, n2, r2);
#endif
    }
#endif
    for (int i = s1; i < e1; ++i) {
      const double px = cx[i], py = cy[i], pz = cz[i];
      int j = 0;
#if !defined(__CUDACC__) && defined(__ARM_NEON) && defined(__aarch64__)
      const float64x2_t vx = vdupq_n_f64(px), vy = vdupq_n_f64(py), vz = vdupq_n_f64(pz);
      const float64x2_t vr2 = vdupq_n_f64(r2);
      for (; j + 2 <= n2; j += 2) {
        const float64x2_t dx = vsubq_f64(vx, vld1q_f64(bx + j));
        const float64x2_t dy = vsubq_f64(vy, vld1q_f64(by + j));
        const float64x2_t dz = vsubq_f64(vz, vld1q_f64(bz + j));
#if defined(__GNUC__) || defined(__clang__)
        using v2d = double __attribute__((vector_size(16)));
        v2d vd2 = (v2d)dx * (v2d)dx;
        vd2 += (v2d)dy * (v2d)dy;
        vd2 += (v2d)dz * (v2d)dz;
        const float64x2_t d2 = (float64x2_t)vd2;
#else
        const float64x2_t d2 = vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
#endif
        const uint64x2_t cmp = vcleq_f64(d2, vr2);
        if ((vgetq_lane_u64(cmp, 0) | vgetq_lane_u64(cmp, 1)) != 0ull) return true;
      }
#endif
      for (; j < n2; ++j) {
        const double dx = px - bx[j], dy = py - by[j], dz = pz - bz[j];
        double d2 = dx * dx;
        d2 += dy * dy;
        d2 += dz * dz;
        if (d2 <= r2) return true;
      }
    }
    return false;
  }
  for (int i = s1; i < e1; ++i) {
    const std::array<double, 3> pi{cx[i], cy[i], cz[i]};
    for (int j = s2; j < e2; ++j) {
      if (squaredDistance(pi, {cx[j], cy[j], cz[j]}, e) <= r2) return true;
    }
  }
  return false;
}

// Core interface finder operating on compact finite SoA arrays (px, py, pz, pcid) with C distinct chains in rawChain.
inline std::vector<std::pair<int, int>> interfacesCore(const double* px, const double* py, const double* pz,
                                                       const int* pcid, size_t nFin, const std::vector<int>& rawChain,
                                                       double cutoff, int e, double r2) {
  const size_t C = rawChain.size();
  if (C < 2 || nFin < 2) return {};

  // For C <= 512, compute chain AABBs in one linear pass to prune non-overlapping chains & interior atoms early.
  const bool useAabb = (C <= 512 && e == 0 && cutoff > 1e-100 && cutoff < 1e100);
  const bool useMask64 = (C <= 64);
  std::vector<uint64_t> needMask(useMask64 ? C : 0u, 0ull);
  std::vector<double> ovMinX, ovMaxX, ovMinY, ovMaxY, ovMinZ, ovMaxZ;
  std::vector<uint8_t> chainActive;
  int remainingPotentialPairs = -1;

  const bool densePairs = (!useMask64 && C <= 2048);
  std::vector<uint8_t> pairMat(densePairs ? C * C : 0u, 0u);
  std::vector<uint64_t> pairHash;
  size_t pairHashMask = 0;
  if (!useMask64 && !densePairs) {
    size_t pcap = 1024;
    while (pcap < C * 8u) pcap <<= 1;
    pairHash.assign(pcap, 0ull);
    pairHashMask = pcap - 1;
  }

  double maxAbsCoord = 0.0;
  if (useAabb) {
    constexpr double INF = std::numeric_limits<double>::infinity();
    std::vector<double> minX(C, INF), maxX(C, -INF), minY(C, INF), maxY(C, -INF), minZ(C, INF), maxZ(C, -INF);
#if B2CROP_X86_RUNTIME_SIMD
    const int aabbMode = simdDispatchMode();
    if (aabbMode == 2 || aabbMode == 4) {
      updateMinMaxAllAvx512(px, py, pz, pcid, nFin, minX.data(), maxX.data(), minY.data(), maxY.data(), minZ.data(),
                            maxZ.data());
    } else if (aabbMode == 1 || aabbMode == 3) {
      updateMinMaxAllAvx2(px, py, pz, pcid, nFin, minX.data(), maxX.data(), minY.data(), maxY.data(), minZ.data(),
                          maxZ.data());
    } else
#endif
    {
      for (size_t i = 0; i < nFin; ++i) {
        const int c = pcid[i];
        const double x = px[i], y = py[i], z = pz[i];
        if (x < minX[(size_t)c]) minX[(size_t)c] = x;
        if (x > maxX[(size_t)c]) maxX[(size_t)c] = x;
        if (y < minY[(size_t)c]) minY[(size_t)c] = y;
        if (y > maxY[(size_t)c]) maxY[(size_t)c] = y;
        if (z < minZ[(size_t)c]) minZ[(size_t)c] = z;
        if (z > maxZ[(size_t)c]) maxZ[(size_t)c] = z;
      }
    }
    for (size_t c = 0; c < C; ++c) {
      if (minX[c] <= maxX[c]) {
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(minX[c]), std::fabs(maxX[c])));
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(minY[c]), std::fabs(maxY[c])));
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(minZ[c]), std::fabs(maxZ[c])));
      }
    }
    // Expand tolerance slightly so floating-point addition never drops a boundary contact.
    const double pad = cutoff * 1.000001 + 1e-12;
    ovMinX.assign(C, INF); ovMaxX.assign(C, -INF);
    ovMinY.assign(C, INF); ovMaxY.assign(C, -INF);
    ovMinZ.assign(C, INF); ovMaxZ.assign(C, -INF);
    chainActive.assign(C, 0);
    remainingPotentialPairs = 0;
    for (size_t c1 = 0; c1 < C; ++c1) {
      if (!(minX[c1] <= maxX[c1])) continue;
      for (size_t c2 = c1 + 1; c2 < C; ++c2) {
        if (!(minX[c2] <= maxX[c2])) continue;
        const bool ov = (maxX[c1] + pad >= minX[c2] && maxX[c2] + pad >= minX[c1] &&
                         maxY[c1] + pad >= minY[c2] && maxY[c2] + pad >= minY[c1] &&
                         maxZ[c1] + pad >= minZ[c2] && maxZ[c2] + pad >= minZ[c1]);
        if (ov) {
          ++remainingPotentialPairs;
          chainActive[c1] = 1;
          chainActive[c2] = 1;
          if (useMask64) {
            needMask[c1] |= (1ull << c2);
            needMask[c2] |= (1ull << c1);
          }
          // Expand each chain's overlap box with the intersection of the other chain's padded AABB.
          const double xLo1 = std::max(minX[c1], minX[c2] - pad), xHi1 = std::min(maxX[c1], maxX[c2] + pad);
          const double yLo1 = std::max(minY[c1], minY[c2] - pad), yHi1 = std::min(maxY[c1], maxY[c2] + pad);
          const double zLo1 = std::max(minZ[c1], minZ[c2] - pad), zHi1 = std::min(maxZ[c1], maxZ[c2] + pad);
          if (xLo1 < ovMinX[c1]) ovMinX[c1] = xLo1;
          if (xHi1 > ovMaxX[c1]) ovMaxX[c1] = xHi1;
          if (yLo1 < ovMinY[c1]) ovMinY[c1] = yLo1;
          if (yHi1 > ovMaxY[c1]) ovMaxY[c1] = yHi1;
          if (zLo1 < ovMinZ[c1]) ovMinZ[c1] = zLo1;
          if (zHi1 > ovMaxZ[c1]) ovMaxZ[c1] = zHi1;

          const double xLo2 = std::max(minX[c2], minX[c1] - pad), xHi2 = std::min(maxX[c2], maxX[c1] + pad);
          const double yLo2 = std::max(minY[c2], minY[c1] - pad), yHi2 = std::min(maxY[c2], maxY[c1] + pad);
          const double zLo2 = std::max(minZ[c2], minZ[c1] - pad), zHi2 = std::min(maxZ[c2], maxZ[c1] + pad);
          if (xLo2 < ovMinX[c2]) ovMinX[c2] = xLo2;
          if (xHi2 > ovMaxX[c2]) ovMaxX[c2] = xHi2;
          if (yLo2 < ovMinY[c2]) ovMinY[c2] = yLo2;
          if (yHi2 > ovMaxY[c2]) ovMaxY[c2] = yHi2;
          if (zLo2 < ovMinZ[c2]) ovMinZ[c2] = zLo2;
          if (zHi2 > ovMaxZ[c2]) ovMaxZ[c2] = zHi2;
        } else if (densePairs) {
          // Mark non-overlapping pairs as already ruled out so hasPair skips them in O(1).
          pairMat[c1 * C + c2] = 1;
          pairMat[c2 * C + c1] = 1;
        }
      }
    }
    if (remainingPotentialPairs == 0) return {};
  } else {
    if (useMask64) {
      const uint64_t allBits = (C == 64) ? ~0ull : ((1ull << C) - 1ull);
      for (size_t c = 0; c < C; ++c) needMask[c] = allBits ^ (1ull << c);
    }
    if (e == 0 && cutoff > 1e-100 && cutoff < 1e100) {
      for (size_t i = 0; i < nFin; ++i) {
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(px[i]), std::max(std::fabs(py[i]), std::fabs(pz[i]))));
      }
    }
  }

  // Compute global overlap bounding box (when useAabb) so we can decide dense vs hash grid in one pass without candA/B/C.
  double gMinX = std::numeric_limits<double>::infinity(), gMaxX = -std::numeric_limits<double>::infinity();
  double gMinY = std::numeric_limits<double>::infinity(), gMaxY = -std::numeric_limits<double>::infinity();
  double gMinZ = std::numeric_limits<double>::infinity(), gMaxZ = -std::numeric_limits<double>::infinity();
  if (useAabb) {
    for (size_t c = 0; c < C; ++c) {
      if (!chainActive[c]) continue;
      if (ovMinX[c] < gMinX) gMinX = ovMinX[c];
      if (ovMaxX[c] > gMaxX) gMaxX = ovMaxX[c];
      if (ovMinY[c] < gMinY) gMinY = ovMinY[c];
      if (ovMaxY[c] > gMaxY) gMaxY = ovMaxY[c];
      if (ovMinZ[c] < gMinZ) gMinZ = ovMinZ[c];
      if (ovMaxZ[c] > gMaxZ) gMaxZ = ovMaxZ[c];
    }
  } else {
    for (size_t i = 0; i < nFin; ++i) {
      const double x = px[i], y = py[i], z = pz[i];
      if (x < gMinX) gMinX = x;
      if (x > gMaxX) gMaxX = x;
      if (y < gMinY) gMinY = y;
      if (y > gMaxY) gMaxY = y;
      if (z < gMinZ) gMinZ = z;
      if (z > gMaxZ) gMaxZ = z;
    }
  }

  // Use multiplication by invCell = 1 / (cutoff * 1.001) when coordinates are safely within 1e9 * cutoff;
  // every pair with |p - q| <= cutoff is guaranteed to lie within adjacent 3x3x3 cells (10,000x ULP margin).
  const bool useInvMul = (e == 0 && cutoff > 1e-100 && cutoff < 1e100 && maxAbsCoord < 1e9 * cutoff);
  const double invCell = useInvMul ? (1.0 / (cutoff * 1.001)) : 0.0;
  auto cellOf = [&](double v) noexcept -> int64_t {
    return useInvMul ? (int64_t)std::floor(v * invCell) : (int64_t)std::floor(v / cutoff);
  };
  auto keyOf = [](int64_t a, int64_t b, int64_t c) noexcept -> int64_t {
    return (a & 0x1fffff) | ((b & 0x1fffff) << 21) | ((c & 0x1fffff) << 42);
  };

  const int64_t minA = cellOf(gMinX), maxA = cellOf(gMaxX);
  const int64_t minB = cellOf(gMinY), maxB = cellOf(gMaxY);
  const int64_t minC = cellOf(gMinZ), maxC = cellOf(gMaxZ);

  // Use a flat 3D L1-resident grid when the bounding box is compact (zero hashing), else open-addressed hash table.
  const int64_t dxSpan = (maxA >= minA && (uint64_t)(maxA - minA) < 4096ull) ? (maxA - minA + 3) : 0;
  const int64_t dySpan = (maxB >= minB && (uint64_t)(maxB - minB) < 4096ull) ? (maxB - minB + 3) : 0;
  const int64_t dzSpan = (maxC >= minC && (uint64_t)(maxC - minC) < 4096ull) ? (maxC - minC + 3) : 0;
  const bool useDenseGrid = (dxSpan > 0 && dySpan > 0 && dzSpan > 0 &&
                             dxSpan * dySpan <= 262144 && dxSpan * dySpan * dzSpan <= 262144);

  const size_t maxDenseBuckets =
      useDenseGrid ? std::min<size_t>(nFin, (size_t)(dxSpan * dySpan * dzSpan)) : 0u;
  std::vector<IfaceVoxel> buckets;
  std::unique_ptr<DenseVoxel[]> denseBucketsBuf;
  size_t nBuckets = 0;
  std::unique_ptr<uint32_t[]> candIdx(new uint32_t[nFin]);
  std::unique_ptr<int[]> candBucket(new int[nFin]);
  size_t nCand = 0;

  std::vector<int> denseGrid;
  std::vector<uint32_t> htab;
  size_t hmask = 0;
  int64_t strideY = 0, strideX = 0;

  if (useDenseGrid) {
    strideY = dzSpan;
    strideX = dySpan * dzSpan;
    denseGrid.assign((size_t)(dxSpan * dySpan * dzSpan), -1);
    denseBucketsBuf.reset(new DenseVoxel[maxDenseBuckets]);
#if B2CROP_X86_RUNTIME_SIMD
    const int gridMode = useInvMul ? simdDispatchMode() : 0;
    if (gridMode == 2 || gridMode == 4) {
      insertDenseGridAvx512(px, py, pz, pcid, nFin, useAabb, useMask64,
                            useAabb ? chainActive.data() : nullptr,
                            useAabb ? ovMinX.data() : nullptr, useAabb ? ovMaxX.data() : nullptr,
                            useAabb ? ovMinY.data() : nullptr, useAabb ? ovMaxY.data() : nullptr,
                            useAabb ? ovMinZ.data() : nullptr, useAabb ? ovMaxZ.data() : nullptr,
                            invCell, minA, minB, minC, strideX, strideY, denseGrid.data(), denseBucketsBuf.get(),
                            nBuckets, candIdx.get(), candBucket.get(), nCand);
    } else if (gridMode == 1 || gridMode == 3) {
      insertDenseGridAvx2(px, py, pz, pcid, nFin, useAabb, useMask64,
                          useAabb ? chainActive.data() : nullptr,
                          useAabb ? ovMinX.data() : nullptr, useAabb ? ovMaxX.data() : nullptr,
                          useAabb ? ovMinY.data() : nullptr, useAabb ? ovMaxY.data() : nullptr,
                          useAabb ? ovMinZ.data() : nullptr, useAabb ? ovMaxZ.data() : nullptr,
                          invCell, minA, minB, minC, strideX, strideY, denseGrid.data(), denseBucketsBuf.get(),
                          nBuckets, candIdx.get(), candBucket.get(), nCand);
    } else
#endif
    {
      auto insertDense = [&](size_t i, int cid, double x, double y, double z) {
        const int64_t ca = cellOf(x), cb = cellOf(y), cc = cellOf(z);
        const size_t gPos = (size_t)((ca - minA + 1) * strideX + (cb - minB + 1) * strideY + (cc - minC + 1));
        int bid = denseGrid[gPos];
        if (bid < 0) {
          bid = (int)nBuckets++;
          denseGrid[gPos] = bid;
          DenseVoxel& bk = denseBucketsBuf[(size_t)bid];
          bk.gPos = (uint32_t)gPos;
          bk.start = 0; bk.count = 1; bk.firstCid = cid;
          bk.runStart = -1; bk.runEnd = 0;
          bk.chainMask = useMask64 ? (1ull << cid) : 0ull;
        } else {
          DenseVoxel& bk = denseBucketsBuf[(size_t)bid];
          ++bk.count;
          if (bk.firstCid != cid) bk.runStart = -2;
          if (useMask64) bk.chainMask |= (1ull << cid);
        }
        candIdx[nCand] = (uint32_t)i;
        candBucket[nCand] = bid;
        ++nCand;
      };
      if (useAabb) {
        for (size_t i = 0; i < nFin; ++i) {
          const int c = pcid[i];
          if (!chainActive[(size_t)c]) continue;
          const double x = px[i], y = py[i], z = pz[i];
          if (x < ovMinX[(size_t)c] || x > ovMaxX[(size_t)c] ||
              y < ovMinY[(size_t)c] || y > ovMaxY[(size_t)c] ||
              z < ovMinZ[(size_t)c] || z > ovMaxZ[(size_t)c]) continue;
          insertDense(i, c, x, y, z);
        }
      } else {
        for (size_t i = 0; i < nFin; ++i) insertDense(i, pcid[i], px[i], py[i], pz[i]);
      }
    }
  } else {
    buckets.reserve(std::min<size_t>(nFin, 8192u));
    size_t hcap = 32;
    while (hcap < nFin * 2u + 16u) hcap <<= 1;
    hmask = hcap - 1;
    htab.assign(hcap, 0u);
    auto insertHash = [&](size_t i, int cid, double x, double y, double z) {
      const int64_t ca = cellOf(x), cb = cellOf(y), cc = cellOf(z);
      const int64_t key = keyOf(ca, cb, cc);
      size_t pos = (size_t)mix64((uint64_t)key) & hmask;
      int bid = -1;
      while (true) {
        const uint32_t slot = htab[pos];
        if (slot == 0u) {
          bid = (int)buckets.size();
          htab[pos] = (uint32_t)(bid + 1);
          IfaceVoxel bk;
          bk.key = key;
          bk.a = ca; bk.b = cb; bk.c = cc;
          bk.count = 1;
          bk.firstCid = cid;
          bk.chainMask = useMask64 ? (1ull << cid) : 0ull;
          buckets.push_back(bk);
          break;
        }
        auto& bk = buckets[(size_t)(slot - 1u)];
        if (bk.key == key) {
          bid = (int)(slot - 1u);
          ++bk.count;
          if (bk.firstCid != cid) bk.multiChain = true;
          if (useMask64) bk.chainMask |= (1ull << cid);
          break;
        }
        pos = (pos + 1) & hmask;
      }
      candIdx[nCand] = (uint32_t)i;
      candBucket[nCand] = bid;
      ++nCand;
    };
    if (useAabb) {
      for (size_t i = 0; i < nFin; ++i) {
        const int c = pcid[i];
        if (!chainActive[(size_t)c]) continue;
        const double x = px[i], y = py[i], z = pz[i];
        if (x < ovMinX[(size_t)c] || x > ovMaxX[(size_t)c] ||
            y < ovMinY[(size_t)c] || y > ovMaxY[(size_t)c] ||
            z < ovMinZ[(size_t)c] || z > ovMaxZ[(size_t)c]) continue;
        insertHash(i, c, x, y, z);
      }
    } else {
      for (size_t i = 0; i < nFin; ++i) insertHash(i, pcid[i], px[i], py[i], pz[i]);
    }
    nBuckets = buckets.size();
  }
  if (nCand < 2) return {};

  // Scatter into contiguous SoA voxel storage (cellX, cellY, cellZ, cellCid) and build per-chain runs for multi-chain voxels.
  std::unique_ptr<double[]> cellX(new double[nCand + 8]), cellY(new double[nCand + 8]), cellZ(new double[nCand + 8]);
  std::unique_ptr<int[]> cellCid(new int[nCand]);
  for (size_t p = 0; p < 8; ++p) {
    cellX[nCand + p] = 0.0; cellY[nCand + p] = 0.0; cellZ[nCand + p] = 0.0;
  }
  std::vector<ChainRun> voxelRuns;
  voxelRuns.reserve(nBuckets * 2);
  std::vector<int> tmpOrder;
  std::vector<double> tmpX, tmpY, tmpZ;
  std::vector<int> tmpC;

  auto sortAndBuildRuns = [&](int s, int cnt, int& runStartOut, int& runEndOut) {
    const int end = s + cnt;
    bool sortedByCid = true;
    for (int p = s + 1; p < end; ++p) {
      if (cellCid[(size_t)p] < cellCid[(size_t)(p - 1)]) { sortedByCid = false; break; }
    }
    if (!sortedByCid) {
      tmpOrder.resize((size_t)cnt);
      for (int i = 0; i < cnt; ++i) tmpOrder[(size_t)i] = s + i;
      std::sort(tmpOrder.begin(), tmpOrder.end(), [&](int u, int v) { return cellCid[(size_t)u] < cellCid[(size_t)v]; });
      tmpX.resize((size_t)cnt); tmpY.resize((size_t)cnt); tmpZ.resize((size_t)cnt); tmpC.resize((size_t)cnt);
      for (int i = 0; i < cnt; ++i) {
        const int src = tmpOrder[(size_t)i];
        tmpX[(size_t)i] = cellX[(size_t)src];
        tmpY[(size_t)i] = cellY[(size_t)src];
        tmpZ[(size_t)i] = cellZ[(size_t)src];
        tmpC[(size_t)i] = cellCid[(size_t)src];
      }
      for (int i = 0; i < cnt; ++i) {
        cellX[(size_t)(s + i)] = tmpX[(size_t)i];
        cellY[(size_t)(s + i)] = tmpY[(size_t)i];
        cellZ[(size_t)(s + i)] = tmpZ[(size_t)i];
        cellCid[(size_t)(s + i)] = tmpC[(size_t)i];
      }
    }
    runStartOut = (int)voxelRuns.size();
    for (int p = s; p < end;) {
      const int c0 = cellCid[(size_t)p];
      int q = p + 1;
      while (q < end && cellCid[(size_t)q] == c0) ++q;
      voxelRuns.push_back({c0, p, q});
      p = q;
    }
    runEndOut = (int)voxelRuns.size();
  };

  if (useDenseGrid) {
    DenseVoxel* db = denseBucketsBuf.get();
    int off = 0;
    for (size_t b = 0; b < nBuckets; ++b) {
      db[b].start = off;
      off += db[b].count;
      db[b].count = 0;
    }
    for (size_t k = 0; k < nCand; ++k) {
      DenseVoxel& bk = db[(size_t)candBucket[k]];
      const int dst = bk.start + bk.count++;
      const uint32_t idx = candIdx[k];
      cellX[(size_t)dst] = px[idx];
      cellY[(size_t)dst] = py[idx];
      cellZ[(size_t)dst] = pz[idx];
      cellCid[(size_t)dst] = pcid[idx];
    }
    for (size_t b = 0; b < nBuckets; ++b) {
      DenseVoxel& bk = db[b];
      if (bk.runStart != -2) continue;
      sortAndBuildRuns(bk.start, bk.count, bk.runStart, bk.runEnd);
    }
  } else {
    int off = 0;
    for (size_t b = 0; b < nBuckets; ++b) {
      buckets[b].start = off;
      off += buckets[b].count;
      buckets[b].count = 0;
    }
    for (size_t k = 0; k < nCand; ++k) {
      auto& bk = buckets[(size_t)candBucket[k]];
      const int dst = bk.start + bk.count++;
      const uint32_t idx = candIdx[k];
      cellX[(size_t)dst] = px[idx];
      cellY[(size_t)dst] = py[idx];
      cellZ[(size_t)dst] = pz[idx];
      cellCid[(size_t)dst] = pcid[idx];
    }
    for (size_t b = 0; b < nBuckets; ++b) {
      auto& bk = buckets[b];
      if (!bk.multiChain) continue;
      sortAndBuildRuns(bk.start, bk.count, bk.runStart, bk.runEnd);
    }
  }

  std::vector<std::pair<int, int>> out;
  out.reserve(std::min<size_t>(C * 4u, 256u));

  static constexpr int64_t HALF_OFFS[13][3] = {
      {0, 0, 1},  {0, 1, -1}, {0, 1, 0},  {0, 1, 1},
      {1, -1, -1},{1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0},
      {1, 0, 1},  {1, 1, -1}, {1, 1, 0},  {1, 1, 1},
  };
  int64_t denseOffs[13];
  if (useDenseGrid) {
    for (int d = 0; d < 13; ++d) {
      denseOffs[d] = HALF_OFFS[d][0] * strideX + HALF_OFFS[d][1] * strideY + HALF_OFFS[d][2];
    }
  }

  const double *cxPtr = cellX.get(), *cyPtr = cellY.get(), *czPtr = cellZ.get();

#if B2CROP_X86_RUNTIME_SIMD
  if (useDenseGrid && useMask64 && e == 0) {
    const int scanMode = simdDispatchMode();
    if (scanMode != 0) {
      std::pair<int, int> foundBuf[2016];
      int nFound = 0;
      const DenseVoxel* db = denseBucketsBuf.get();
      if (scanMode == 2) {
        scanVoxelsDense64Avx512NoFma(db, nBuckets, voxelRuns.data(), denseGrid.data(), denseOffs, cxPtr, cyPtr, czPtr,
                                     needMask.data(), rawChain.data(), r2, remainingPotentialPairs, foundBuf, nFound);
      } else if (scanMode == 1) {
        scanVoxelsDense64Avx2NoFma(db, nBuckets, voxelRuns.data(), denseGrid.data(), denseOffs, cxPtr, cyPtr, czPtr,
                                   needMask.data(), rawChain.data(), r2, remainingPotentialPairs, foundBuf, nFound);
      }
#if defined(__FMA__) || defined(__AVX512F__)
      else if (scanMode == 4) {
        scanVoxelsDense64Avx512Fma(db, nBuckets, voxelRuns.data(), denseGrid.data(), denseOffs, cxPtr, cyPtr, czPtr,
                                   needMask.data(), rawChain.data(), r2, remainingPotentialPairs, foundBuf, nFound);
      } else if (scanMode == 3) {
        scanVoxelsDense64Avx2Fma(db, nBuckets, voxelRuns.data(), denseGrid.data(), denseOffs, cxPtr, cyPtr, czPtr,
                                 needMask.data(), rawChain.data(), r2, remainingPotentialPairs, foundBuf, nFound);
      }
#endif
      out.assign(foundBuf, foundBuf + nFound);
      std::sort(out.begin(), out.end());
      return out;
    }
  }
#endif

  auto hasPair = [&](int c1, int c2) noexcept -> bool {
    if (useMask64) return ((needMask[(size_t)c1] >> c2) & 1ull) == 0ull;
    if (densePairs) return pairMat[(size_t)c1 * C + (size_t)c2] != 0;
    const uint32_t lo = (uint32_t)std::min(c1, c2), hi = (uint32_t)std::max(c1, c2);
    const uint64_t pk = ((uint64_t)(lo + 1u) << 32) | (uint64_t)(hi + 1u);
    size_t pos = (size_t)mix64(pk) & pairHashMask;
    while (true) {
      const uint64_t s = pairHash[pos];
      if (s == 0ull) return false;
      if (s == pk) return true;
      pos = (pos + 1) & pairHashMask;
    }
  };
  auto insertPairKey = [&](uint64_t pk) {
    size_t pos = (size_t)mix64(pk) & pairHashMask;
    while (pairHash[pos] != 0ull && pairHash[pos] != pk) pos = (pos + 1) & pairHashMask;
    pairHash[pos] = pk;
  };
  auto recordPair = [&](int c1, int c2) {
    if (useMask64) {
      needMask[(size_t)c1] &= ~(1ull << c2);
      needMask[(size_t)c2] &= ~(1ull << c1);
    } else if (densePairs) {
      pairMat[(size_t)c1 * C + (size_t)c2] = 1;
      pairMat[(size_t)c2 * C + (size_t)c1] = 1;
    } else {
      const uint32_t lo = (uint32_t)std::min(c1, c2), hi = (uint32_t)std::max(c1, c2);
      const uint64_t pk = ((uint64_t)(lo + 1u) << 32) | (uint64_t)(hi + 1u);
      if (out.size() >= pairHash.size() / 2) {
        if (pairHash.size() > pairHash.max_size() / 2) throw std::length_error("Too many chain pairs");
        std::vector<uint64_t> old(pairHash.size() * 2, 0ull);
        pairHash.swap(old);
        pairHashMask = pairHash.size() - 1;
        for (uint64_t k : old) if (k) insertPairKey(k);
      }
      insertPairKey(pk);
    }
    if (remainingPotentialPairs > 0) --remainingPotentialPairs;
    const int ch1 = rawChain[(size_t)c1], ch2 = rawChain[(size_t)c2];
    out.push_back({std::min(ch1, ch2), std::max(ch1, ch2)});
  };

  if (useDenseGrid) {
    const DenseVoxel* db = denseBucketsBuf.get();
    for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {
      if (remainingPotentialPairs == 0) break;
      const auto& bk = db[bIdx];
      if (bk.runStart < 0) continue;
      for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
        const auto& run1 = voxelRuns[(size_t)r1];
        if (useMask64 && (needMask[(size_t)run1.cid] & bk.chainMask) == 0ull) continue;
        for (int r2Idx = r1 + 1; r2Idx < bk.runEnd; ++r2Idx) {
          const auto& run2 = voxelRuns[(size_t)r2Idx];
          if (hasPair(run1.cid, run2.cid)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end, r2, e)) {
            recordPair(run1.cid, run2.cid);
          }
        }
      }
    }
    for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {
      if (remainingPotentialPairs == 0) break;
      const auto& bk = db[bIdx];
      const bool bkMulti = (bk.runStart >= 0);
      if (useMask64) {
        uint64_t bkNeed = 0ull;
        if (!bkMulti) bkNeed = needMask[(size_t)bk.firstCid];
        else for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) bkNeed |= needMask[(size_t)voxelRuns[(size_t)r1].cid];
        if (bkNeed == 0ull) continue;
      }
      const int64_t bkKey = (int64_t)bk.gPos;
      for (int d = 0; d < 13; ++d) {
        const int nbIdx = denseGrid[(size_t)(bkKey + denseOffs[d])];
        if (nbIdx < 0) continue;
        const auto& nb = db[(size_t)nbIdx];
        const bool nbMulti = (nb.runStart >= 0);
        if (!bkMulti && !nbMulti) {
          const int c1 = bk.firstCid, c2 = nb.firstCid;
          if (c1 == c2 || hasPair(c1, c2)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, bk.start, bk.start + bk.count, nb.start, nb.start + nb.count, r2, e)) {
            recordPair(c1, c2);
          }
        } else if (!bkMulti) {
          const int c1 = bk.firstCid;
          if (useMask64 && (needMask[(size_t)c1] & nb.chainMask) == 0ull) continue;
          for (int r2Idx = nb.runStart; r2Idx < nb.runEnd; ++r2Idx) {
            const auto& run2 = voxelRuns[(size_t)r2Idx];
            if (c1 == run2.cid || hasPair(c1, run2.cid)) continue;
            if (hasContactSoA(cxPtr, cyPtr, czPtr, bk.start, bk.start + bk.count, run2.start, run2.end, r2, e)) {
              recordPair(c1, run2.cid);
            }
          }
        } else if (!nbMulti) {
          const int c2 = nb.firstCid;
          if (useMask64 && (needMask[(size_t)c2] & bk.chainMask) == 0ull) continue;
          for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
            const auto& run1 = voxelRuns[(size_t)r1];
            if (run1.cid == c2 || hasPair(run1.cid, c2)) continue;
            if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, nb.start, nb.start + nb.count, r2, e)) {
              recordPair(run1.cid, c2);
            }
          }
        } else {
          for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
            const auto& run1 = voxelRuns[(size_t)r1];
            if (useMask64 && (needMask[(size_t)run1.cid] & nb.chainMask) == 0ull) continue;
            for (int r2Idx = nb.runStart; r2Idx < nb.runEnd; ++r2Idx) {
              const auto& run2 = voxelRuns[(size_t)r2Idx];
              if (run1.cid == run2.cid || hasPair(run1.cid, run2.cid)) continue;
              if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end, r2, e)) {
                recordPair(run1.cid, run2.cid);
              }
            }
          }
        }
      }
    }
    std::sort(out.begin(), out.end());
    return out;
  }

  for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {
    if (remainingPotentialPairs == 0) break;
    const auto& bk = buckets[bIdx];

    // Intra-voxel chain-run pairs (only when >= 2 chains share this cell).
    if (bk.multiChain) {
      for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
        const auto& run1 = voxelRuns[(size_t)r1];
        if (useMask64 && (needMask[(size_t)run1.cid] & bk.chainMask) == 0ull) continue;
        for (int r2Idx = r1 + 1; r2Idx < bk.runEnd; ++r2Idx) {
          const auto& run2 = voxelRuns[(size_t)r2Idx];
          if (hasPair(run1.cid, run2.cid)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end, r2, e)) {
            recordPair(run1.cid, run2.cid);
          }
        }
      }
      if (remainingPotentialPairs == 0) break;
    }

    // 13 positive half-space neighbor voxels.
    for (int d = 0; d < 13; ++d) {
      int nbIdx = -1;
      const int64_t nk = keyOf(bk.a + HALF_OFFS[d][0], bk.b + HALF_OFFS[d][1], bk.c + HALF_OFFS[d][2]);
      if (nk == bk.key) continue;
      size_t pos = (size_t)mix64((uint64_t)nk) & hmask;
      while (true) {
        const uint32_t slot = htab[pos];
        if (slot == 0u) break;
        if (buckets[(size_t)(slot - 1u)].key == nk) {
          nbIdx = (int)(slot - 1u);
          break;
        }
        pos = (pos + 1) & hmask;
      }
      if (nbIdx < 0) continue;
      const auto& nb = buckets[(size_t)nbIdx];

      if (!bk.multiChain && !nb.multiChain) {
        const int c1 = bk.firstCid, c2 = nb.firstCid;
        if (c1 == c2 || hasPair(c1, c2)) continue;
        if (hasContactSoA(cxPtr, cyPtr, czPtr, bk.start, bk.start + bk.count, nb.start, nb.start + nb.count, r2, e)) {
          recordPair(c1, c2);
        }
      } else if (!bk.multiChain) {
        const int c1 = bk.firstCid;
        if (useMask64 && (needMask[(size_t)c1] & nb.chainMask) == 0ull) continue;
        for (int r2Idx = nb.runStart; r2Idx < nb.runEnd; ++r2Idx) {
          const auto& run2 = voxelRuns[(size_t)r2Idx];
          if (c1 == run2.cid || hasPair(c1, run2.cid)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, bk.start, bk.start + bk.count, run2.start, run2.end, r2, e)) {
            recordPair(c1, run2.cid);
          }
        }
      } else if (!nb.multiChain) {
        const int c2 = nb.firstCid;
        if (useMask64 && (needMask[(size_t)c2] & bk.chainMask) == 0ull) continue;
        for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
          const auto& run1 = voxelRuns[(size_t)r1];
          if (run1.cid == c2 || hasPair(run1.cid, c2)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, nb.start, nb.start + nb.count, r2, e)) {
            recordPair(run1.cid, c2);
          }
        }
      } else {
        for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
          const auto& run1 = voxelRuns[(size_t)r1];
          if (useMask64 && (needMask[(size_t)run1.cid] & nb.chainMask) == 0ull) continue;
          for (int r2Idx = nb.runStart; r2Idx < nb.runEnd; ++r2Idx) {
            const auto& run2 = voxelRuns[(size_t)r2Idx];
            if (run1.cid == run2.cid || hasPair(run1.cid, run2.cid)) continue;
            if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end, r2, e)) {
              recordPair(run1.cid, run2.cid);
            }
          }
        }
      }
    }
  }

  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace detail

// the chain pairs (low, high) with present atoms within `cutoff` of each other - a 5 A grid
inline std::vector<std::pair<int, int>> interfaces(const std::vector<std::array<double, 3>>& x, const std::vector<int>& chain,
                                                   double cutoff = 5.0) {
  if (!(cutoff > 0.0) || !std::isfinite(cutoff)) return {};
  const size_t n = std::min(x.size(), chain.size());
  if (n < 2) return {};

  const int e = detail::distanceExponent(cutoff);
  const double radius = e ? std::ldexp(cutoff, -e) : cutoff;
  const double r2 = radius * radius;
  const double safeLim = (e == 0 && cutoff > 1e-100 && cutoff < 1e100) ? (cutoff * 0.999e15) : -1.0;

  auto finitePt = [&](const std::array<double, 3>& p) noexcept {
    const double ax = std::fabs(p[0]), ay = std::fabs(p[1]), az = std::fabs(p[2]);
    if (safeLim > 0.0 && ax < safeLim && ay < safeLim && az < safeLim) return true;
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
           std::fabs(p[0] / cutoff) < 1e15 && std::fabs(p[1] / cutoff) < 1e15 && std::fabs(p[2] / cutoff) < 1e15;
  };

  detail::FlatIntMap chainMap;
  chainMap.init(64);
  std::vector<int> rawChain;
  int lastChain = 0, lastCid = -1;

  std::vector<double> px, py, pz;
  std::vector<int> pcid;
  px.reserve(n); py.reserve(n); pz.reserve(n); pcid.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    if (!finitePt(x[i])) continue;
    const int ch = chain[i];
    int cid;
    if (lastCid >= 0 && ch == lastChain) {
      cid = lastCid;
    } else {
      if ((rawChain.size() + 1) * 2 >= chainMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((rawChain.size() + 1) * 2);
        for (size_t u = 0; u < rawChain.size(); ++u) {
          bool ins = false;
          grown.findOrInsert(rawChain[u], (int)u, ins);
        }
        chainMap = std::move(grown);
      }
      bool ins = false;
      cid = chainMap.findOrInsert(ch, (int)rawChain.size(), ins);
      if (ins) rawChain.push_back(ch);
      lastChain = ch;
      lastCid = cid;
    }
    px.push_back(x[i][0]);
    py.push_back(x[i][1]);
    pz.push_back(x[i][2]);
    pcid.push_back(cid);
  }

  return detail::interfacesCore(px.data(), py.data(), pz.data(), pcid.data(), px.size(), rawChain, cutoff, e, r2);
}

B2CROP_API Entry entry(int n, int dense, const int* asym, const int* res, const std::vector<int>& center, const std::vector<char>& exists,
                       const std::vector<double>& xt, const std::vector<double>& gm) {
  Entry E;
  if (n <= 0) return E;
  if (dense < 0) throw std::invalid_argument("b2crop::entry: negative dense slot count");
  if (!asym || !res) throw std::invalid_argument("b2crop::entry: null asym or res pointer");
  if (center.size() < (size_t)n) throw std::invalid_argument("b2crop::entry: center shorter than n");
  if (dense > 0) {
    if ((size_t)n > SIZE_MAX / (size_t)dense) throw std::invalid_argument("b2crop::entry: n * dense overflows size_t");
    const size_t totalSlots = (size_t)n * (size_t)dense;
    if (exists.size() < totalSlots || gm.size() < totalSlots || xt.size() / 3 < totalSlots) {
      throw std::invalid_argument("b2crop::entry: exists/gm/xt buffer shorter than n * dense");
    }
  }
  E.tok.resize((size_t)n);

  constexpr double CUTOFF = 5.0;
  constexpr double SAFE_LIM = CUTOFF * 0.999e15;
  const size_t totalSlots = (dense > 0) ? (size_t)n * (size_t)dense : 0u;
  const bool useFlatBuf = (dense > 0 && dense <= 16);
  std::unique_ptr<double[]> pxBuf, pyBuf, pzBuf;
  std::unique_ptr<int[]> pcidBuf;
  std::vector<double> pxVec, pyVec, pzVec;
  std::vector<int> pcidVec;
  size_t nFin = 0;
  if (useFlatBuf) {
    pxBuf.reset(new double[totalSlots]);
    pyBuf.reset(new double[totalSlots]);
    pzBuf.reset(new double[totalSlots]);
    pcidBuf.reset(new int[totalSlots]);
  } else {
    const size_t estAtoms = (size_t)n * (size_t)std::max(1, std::min(dense, 8));
    pxVec.reserve(estAtoms); pyVec.reserve(estAtoms); pzVec.reserve(estAtoms); pcidVec.reserve(estAtoms);
  }
  double *pxPtr = useFlatBuf ? pxBuf.get() : nullptr;
  double *pyPtr = useFlatBuf ? pyBuf.get() : nullptr;
  double *pzPtr = useFlatBuf ? pzBuf.get() : nullptr;
  int *pcidPtr = useFlatBuf ? pcidBuf.get() : nullptr;

  detail::FlatIntMap seenChains;
  seenChains.init(64);
  int lastAsym = 0, lastCid = -1;

  const char* exData = exists.data();
  const double* xtData = xt.data();
  const double* gmData = gm.data();

  for (int t = 0; t < n; ++t) {
    const int a = asym[t];
    int cid;
    if (lastCid >= 0 && a == lastAsym) {
      cid = lastCid;
    } else {
      if ((E.chains.size() + 1) * 2 >= seenChains.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((E.chains.size() + 1) * 2);
        for (size_t u = 0; u < E.chains.size(); ++u) {
          bool ins = false;
          grown.findOrInsert(E.chains[u], (int)u, ins);
        }
        seenChains = std::move(grown);
      }
      bool ins = false;
      cid = seenChains.findOrInsert(a, (int)E.chains.size(), ins);
      if (ins) E.chains.push_back(a);
      lastAsym = a;
      lastCid = cid;
    }

    Token k{a, res[t], {0, 0, 0}, false, 0};
    const int c = center[(size_t)t];
    if (c >= 0) {
      if ((size_t)c >= gm.size() || (size_t)c >= xt.size() / 3) {
        throw std::out_of_range("b2crop::entry: center atom index out of range");
      }
      const size_t c3 = (size_t)c * 3;
      k.c = {xtData[c3], xtData[c3 + 1], xtData[c3 + 2]};
      k.resolved = gmData[(size_t)c] > 0;
    }
    const size_t base = (size_t)t * (size_t)dense;
    const char* exRow = exData + base;
    const double* gmRow = gmData + base;
    const double* xtRow = xtData + base * 3;
    int atoms = 0;
    for (int s = 0; s < dense; ++s) {
      if (!exRow[s]) continue;
      ++atoms;
      if (gmRow[s] > 0) {
        const size_t s3 = (size_t)s * 3;
        const double x0 = xtRow[s3], x1 = xtRow[s3 + 1], x2 = xtRow[s3 + 2];
        const double ax = std::fabs(x0), ay = std::fabs(x1), az = std::fabs(x2);
        const bool fin = (ax < SAFE_LIM && ay < SAFE_LIM && az < SAFE_LIM) ||
                         (std::isfinite(x0) && std::isfinite(x1) && std::isfinite(x2) &&
                          std::fabs(x0 / CUTOFF) < 1e15 && std::fabs(x1 / CUTOFF) < 1e15 &&
                          std::fabs(x2 / CUTOFF) < 1e15);
        if (fin) {
          if (useFlatBuf) {
            pxPtr[nFin] = x0;
            pyPtr[nFin] = x1;
            pzPtr[nFin] = x2;
            pcidPtr[nFin] = cid;
            ++nFin;
          } else {
            pxVec.push_back(x0);
            pyVec.push_back(x1);
            pzVec.push_back(x2);
            pcidVec.push_back(cid);
          }
        }
      }
    }
    k.atoms = atoms;
    E.tok[(size_t)t] = k;
  }

  E.ifaces = useFlatBuf
                 ? detail::interfacesCore(pxPtr, pyPtr, pzPtr, pcidPtr, nFin, E.chains, CUTOFF, 0, 25.0)
                 : detail::interfacesCore(pxVec.data(), pyVec.data(), pzVec.data(), pcidVec.data(), pxVec.size(),
                                          E.chains, CUTOFF, 0, 25.0);
  return E;
}

inline double dist(const std::array<double, 3>& p, const std::array<double, 3>& q) {
  const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
  const double ax = std::fabs(dx), ay = std::fabs(dy), az = std::fabs(dz);
  const double largest = std::max(ax, std::max(ay, az));
  // 0x1p-511 == sqrt(DBL_MIN) and 0x1p510 < sqrt(DBL_MAX)/2: distanceExponent(largest) is identically 0 here.
  if (largest == 0.0 || (largest >= 0x1p-511 && largest <= 0x1p510)) {
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  const int e = detail::distanceExponent(largest);
  const double d = std::sqrt(detail::squaredDistance(p, q, e));
  return e ? std::ldexp(d, e) : d;
}

// the crop: the kept tokens' indices, ascending. `draw(n)` is a uniform draw in [0, n) - numpy's randint(n), and
// choice(list) as list[randint(len)]; `chain` / `iface` the sampler's chain or interface (-1 / {-1, -1}: none).
// Throws where Boltz raises.
B2CROP_API std::vector<int> crop(const Entry& E,
                                 int maxTokens, int maxAtoms, const std::function<int(int)>& draw, int chain = -1,
                                 std::pair<int, int> iface = {-1, -1}, int minNeighbourhood = 0, int maxNeighbourhood = 40) {
  const auto& tok = E.tok;
  const auto& chains = E.chains;
  const auto& ifaces = E.ifaces;
  if (minNeighbourhood > maxNeighbourhood) throw std::invalid_argument("Empty neighbourhood size range");
  const int64_t nSizes64 = ((int64_t)maxNeighbourhood - (int64_t)minNeighbourhood) / 2 + 1;
  if (nSizes64 > (int64_t)INT32_MAX) throw std::invalid_argument("Neighbourhood size range overflows int32");
  const int nSizes = (int)nSizes64;
  auto checkedDraw = [&](int limit) -> int {
    if (limit <= 0) throw std::out_of_range("Crop draw out of range");
    const int idx = draw(limit);
    if (idx < 0 || idx >= limit) throw std::out_of_range("Crop draw out of range");
    return idx;
  };
  const int drawIdx = checkedDraw(nSizes);
  const int neighbourhood = (int)((int64_t)minNeighbourhood + 2LL * (int64_t)drawIdx);

  const int n = (int)tok.size();
  if (n <= 0) throw std::runtime_error("No valid tokens in structure");

  // Single pass over tok[0..n-1]: collect resolved tokens AND detect contiguous chain runs with sorted res.
  struct TokRun { int asym, start, end; bool resSorted; };
  std::vector<int> valid;
  valid.reserve((size_t)n);
  detail::FlatIntMap runAsymMap;
  runAsymMap.init(std::max<size_t>(16, chains.size()));
  std::vector<TokRun> runs;
  runs.reserve(std::max<size_t>(16, chains.size()));
  bool contiguousChains = true;

  {
    int curAsym = tok[0].asym;
    int curStart = 0;
    bool curSorted = true;
    bool ins0 = false;
    runAsymMap.findOrInsert(curAsym, 0, ins0);
    if (tok[0].resolved) valid.push_back(0);
    for (int t = 1; t < n; ++t) {
      const auto& tk = tok[(size_t)t];
      if (tk.resolved) valid.push_back(t);
      if (tk.asym == curAsym) {
        if (tk.res < tok[(size_t)(t - 1)].res) curSorted = false;
      } else {
        runs.push_back({curAsym, curStart, t, curSorted});
        curAsym = tk.asym;
        curStart = t;
        curSorted = true;
        if (contiguousChains) {
          if ((runs.size() + 2) * 2 >= runAsymMap.slots.size()) {
            detail::FlatIntMap grown;
            grown.init((runs.size() + 2) * 2);
            for (size_t u = 0; u < runs.size(); ++u) {
              bool gIns = false;
              grown.findOrInsert(runs[u].asym, (int)u, gIns);
            }
            runAsymMap = std::move(grown);
          }
          bool ins = false;
          runAsymMap.findOrInsert(curAsym, (int)runs.size(), ins);
          if (!ins) contiguousChains = false;
        }
      }
    }
    runs.push_back({curAsym, curStart, n, curSorted});
  }
  if (valid.empty()) throw std::runtime_error("No valid tokens in structure");

  auto pickFrom = [&](const std::vector<int>& from) { return from[(size_t)checkedDraw((int)from.size())]; };
  auto ofChain = [&](int c) {
    std::vector<int> o;
    if (contiguousChains) {
      const int rid = runAsymMap.find(c);
      if (rid >= 0) {
        const auto& r = runs[(size_t)rid];
        o.reserve((size_t)(r.end - r.start));
        for (int t = r.start; t < r.end; ++t) {
          if (tok[(size_t)t].resolved) o.push_back(t);
        }
      }
      return o;
    }
    for (int t : valid) {
      if (tok[(size_t)t].asym == c) o.push_back(t);
    }
    return o;
  };
  auto pickChain = [&](int c) {
    auto o = ofChain(c);
    return pickFrom(o.empty() ? valid : o);
  };
  auto pickInterface = [&](std::pair<int, int> f) {
    auto a = ofChain(f.first), b = ofChain(f.second);
    if (!a.empty() && b.empty()) return pickFrom(a);
    if (a.empty() && !b.empty()) return pickFrom(b);
    if (a.empty() && b.empty()) return pickFrom(valid);

    const size_t na = a.size(), nb = b.size();
    std::vector<uint8_t> hit15A(na, 0), hit15B(nb, 0), hit20A(na, 0), hit20B(nb, 0);
    bool any15 = false, any20 = false;

    // Check finite coordinates within 1e13 A (guarantees dist(p, q) == sqrt(dx^2 + dy^2 + dz^2) with e == 0).
    constexpr double INF = std::numeric_limits<double>::infinity();
    double bMinX = INF, bMaxX = -INF, bMinY = INF, bMaxY = -INF, bMinZ = INF, bMaxZ = -INF;
    bool fastCoords = true;
    for (size_t ia = 0; ia < na; ++ia) {
      const auto& p = tok[(size_t)a[ia]].c;
      if (!(std::fabs(p[0]) < 1e13 && std::fabs(p[1]) < 1e13 && std::fabs(p[2]) < 1e13)) {
        fastCoords = false;
        break;
      }
    }
    for (size_t jb = 0; jb < nb && fastCoords; ++jb) {
      const auto& p = tok[(size_t)b[jb]].c;
      if (!(std::fabs(p[0]) < 1e13 && std::fabs(p[1]) < 1e13 && std::fabs(p[2]) < 1e13)) {
        fastCoords = false;
        break;
      }
      if (p[0] < bMinX) bMinX = p[0];
      if (p[0] > bMaxX) bMaxX = p[0];
      if (p[1] < bMinY) bMinY = p[1];
      if (p[1] > bMaxY) bMaxY = p[1];
      if (p[2] < bMinZ) bMinZ = p[2];
      if (p[2] > bMaxZ) bMaxZ = p[2];
    }

    // Exact 15 A / 20 A check avoiding std::sqrt except in the 1-ULP strip below 225.0 / 400.0.
    auto checkPairFast = [&](size_t ia, const std::array<double, 3>& pa, size_t jb, const std::array<double, 3>& pb) noexcept {
      const double dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
      double d2 = dx * dx;
      d2 += dy * dy;
      d2 += dz * dz;
      if (d2 < 224.999999999999 || (d2 <= 225.0 && std::sqrt(d2) < 15.0)) {
        hit15A[ia] = 1; hit15B[jb] = 1; any15 = true;
      } else if (!any15 && (d2 < 399.999999999999 || (d2 <= 400.0 && std::sqrt(d2) < 20.0))) {
        hit20A[ia] = 1; hit20B[jb] = 1; any20 = true;
      }
    };

    if (fastCoords && na * nb > 1024) {
      // Exact 20.0625 A (321/16 > 20.0 A) voxel grid over b (dense 3D grid when compact, hash fallback otherwise).
      constexpr double INV_CELL = 16.0 / 321.0;
      const int64_t cMinX = (int64_t)std::floor(bMinX * INV_CELL), cMaxX = (int64_t)std::floor(bMaxX * INV_CELL);
      const int64_t cMinY = (int64_t)std::floor(bMinY * INV_CELL), cMaxY = (int64_t)std::floor(bMaxY * INV_CELL);
      const int64_t cMinZ = (int64_t)std::floor(bMinZ * INV_CELL), cMaxZ = (int64_t)std::floor(bMaxZ * INV_CELL);
      const int64_t nx = (cMaxX >= cMinX && (uint64_t)(cMaxX - cMinX) < 1024ull) ? (cMaxX - cMinX + 3) : 0;
      const int64_t ny = (cMaxY >= cMinY && (uint64_t)(cMaxY - cMinY) < 1024ull) ? (cMaxY - cMinY + 3) : 0;
      const int64_t nz = (cMaxZ >= cMinZ && (uint64_t)(cMaxZ - cMinZ) < 1024ull) ? (cMaxZ - cMinZ + 3) : 0;
      const bool useDenseB = (nx > 0 && ny > 0 && nz > 0 && nx * ny <= 65536 && nx * ny * nz <= 65536);

      std::vector<detail::PickVoxel> buckets;
      buckets.reserve(nb);
      std::vector<int> bBid(nb, -1);
      std::vector<int> denseB;
      std::vector<uint32_t> htab;
      size_t hmask = 0;
      int64_t sy = 0, sx = 0;

      auto hCell = [](int64_t x, int64_t y, int64_t z) noexcept {
        return detail::mix64((uint64_t)x * 0x9e3779b97f4a7c15ull ^
                             (uint64_t)y * 0xbf58476d1ce4e5b9ull ^
                             (uint64_t)z * 0x94d049bb133111ebull);
      };

      std::unique_ptr<int64_t[]> bCx(new int64_t[nb]), bCy(new int64_t[nb]), bCz(new int64_t[nb]);
#if B2CROP_X86_RUNTIME_SIMD
      const int pickSimdMode = detail::simdDispatchMode();
      if (pickSimdMode == 2 || pickSimdMode == 4) {
        detail::floorMulTokensAvx512(tok.data(), b.data(), nb, INV_CELL, bCx.get(), bCy.get(), bCz.get());
      } else if (pickSimdMode == 1 || pickSimdMode == 3) {
        detail::floorMulTokensAvx2(tok.data(), b.data(), nb, INV_CELL, bCx.get(), bCy.get(), bCz.get());
      } else
#endif
      {
        for (size_t jb = 0; jb < nb; ++jb) {
          const auto& p = tok[(size_t)b[jb]].c;
          bCx[jb] = (int64_t)std::floor(p[0] * INV_CELL);
          bCy[jb] = (int64_t)std::floor(p[1] * INV_CELL);
          bCz[jb] = (int64_t)std::floor(p[2] * INV_CELL);
        }
      }

      if (useDenseB) {
        sy = nz;
        sx = ny * nz;
        denseB.assign((size_t)(nx * ny * nz), -1);
        for (size_t jb = 0; jb < nb; ++jb) {
          const int64_t cx = bCx[jb], cy = bCy[jb], cz = bCz[jb];
          const size_t gp = (size_t)((cx - cMinX + 1) * sx + (cy - cMinY + 1) * sy + (cz - cMinZ + 1));
          int bid = denseB[gp];
          if (bid < 0) {
            bid = (int)buckets.size();
            denseB[gp] = bid;
            buckets.push_back({cx, cy, cz, 0, 1});
          } else {
            ++buckets[(size_t)bid].count;
          }
          bBid[jb] = bid;
        }
      } else {
        size_t hcap = 32;
        while (hcap < nb * 2u + 16u) hcap <<= 1;
        hmask = hcap - 1;
        htab.assign(hcap, 0u);
        for (size_t jb = 0; jb < nb; ++jb) {
          const int64_t cx = bCx[jb], cy = bCy[jb], cz = bCz[jb];
          size_t pos = (size_t)hCell(cx, cy, cz) & hmask;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) {
              const int bid = (int)buckets.size();
              htab[pos] = (uint32_t)(bid + 1);
              buckets.push_back({cx, cy, cz, 0, 1});
              bBid[jb] = bid;
              break;
            }
            auto& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
              ++bk.count;
              bBid[jb] = (int)(slot - 1u);
              break;
            }
            pos = (pos + 1) & hmask;
          }
        }
      }

      int off = 0;
      std::vector<int> bkRem15(buckets.size());
      for (size_t bi = 0; bi < buckets.size(); ++bi) {
        buckets[bi].start = off;
        bkRem15[bi] = buckets[bi].count;
        off += buckets[bi].count;
        buckets[bi].count = 0;
      }
      std::unique_ptr<size_t[]> cellB(new size_t[nb + 8]);
      std::unique_ptr<double[]> bx(new double[nb + 8]), by(new double[nb + 8]), bz(new double[nb + 8]);
      for (size_t p = 0; p < 8; ++p) {
        cellB[nb + p] = 0;
        bx[nb + p] = 0.0; by[nb + p] = 0.0; bz[nb + p] = 0.0;
      }
      for (size_t jb = 0; jb < nb; ++jb) {
        auto& bk = buckets[(size_t)bBid[jb]];
        const int dst = bk.start + bk.count++;
        cellB[(size_t)dst] = jb;
        const auto& pb = tok[(size_t)b[jb]].c;
        bx[(size_t)dst] = pb[0]; by[(size_t)dst] = pb[1]; bz[(size_t)dst] = pb[2];
      }

      auto checkBucket = [&](size_t ia, const std::array<double, 3>& pa, int bid) {
        if (hit15A[ia] && bkRem15[(size_t)bid] == 0) return;
        const auto& bk = buckets[(size_t)bid];
        const int end = bk.start + bk.count;
        int& rem = bkRem15[(size_t)bid];
#if B2CROP_X86_RUNTIME_SIMD
        if (bk.count >= 2) {
          if (pickSimdMode == 2) {
            detail::checkBucketPaddedAvx512NoFma(ia, pa[0], pa[1], pa[2], bk.start, end, cellB.get(), bx.get(),
                                                 by.get(), bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                                 hit20B.data(), any15, any20, rem);
            return;
          }
          if (pickSimdMode == 1 && bk.count >= 4) {
            detail::checkBucketPaddedAvx2NoFma(ia, pa[0], pa[1], pa[2], bk.start, end, cellB.get(), bx.get(),
                                               by.get(), bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                               hit20B.data(), any15, any20, rem);
            return;
          }
#if defined(__FMA__) || defined(__AVX512F__)
          if (pickSimdMode == 4) {
            detail::checkBucketPaddedAvx512Fma(ia, pa[0], pa[1], pa[2], bk.start, end, cellB.get(), bx.get(),
                                               by.get(), bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                               hit20B.data(), any15, any20, rem);
            return;
          }
          if (pickSimdMode == 3 && bk.count >= 4) {
            detail::checkBucketPaddedAvx2Fma(ia, pa[0], pa[1], pa[2], bk.start, end, cellB.get(), bx.get(),
                                             by.get(), bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                             hit20B.data(), any15, any20, rem);
            return;
          }
#endif
        }
#endif
        for (int p = bk.start; p < end; ++p) {
          const size_t jb = cellB[(size_t)p];
          if (hit15A[ia] && hit15B[jb]) continue;
          const uint8_t prevB = hit15B[jb];
          checkPairFast(ia, pa, jb, {bx[(size_t)p], by[(size_t)p], bz[(size_t)p]});
          if (!prevB && hit15B[jb]) --rem;
          if (hit15A[ia] && rem == 0) break;
        }
      };

#if B2CROP_X86_RUNTIME_SIMD
      if (useDenseB && pickSimdMode != 0) {
        if (pickSimdMode == 2) {
          detail::pickInterfaceScanDenseAvx512NoFma(tok.data(), a.data(), na, bMinX, bMaxX, bMinY, bMaxY, bMinZ, bMaxZ,
                                                    cMinX, cMinY, cMinZ, nx, ny, nz, sx, sy, denseB.data(),
                                                    buckets.data(), bkRem15.data(), cellB.get(), bx.get(), by.get(),
                                                    bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                                    hit20B.data(), any15, any20);
        } else if (pickSimdMode == 1) {
          detail::pickInterfaceScanDenseAvx2NoFma(tok.data(), a.data(), na, bMinX, bMaxX, bMinY, bMaxY, bMinZ, bMaxZ,
                                                  cMinX, cMinY, cMinZ, nx, ny, nz, sx, sy, denseB.data(),
                                                  buckets.data(), bkRem15.data(), cellB.get(), bx.get(), by.get(),
                                                  bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                                  hit20B.data(), any15, any20);
        }
#if defined(__FMA__) || defined(__AVX512F__)
        else if (pickSimdMode == 4) {
          detail::pickInterfaceScanDenseAvx512Fma(tok.data(), a.data(), na, bMinX, bMaxX, bMinY, bMaxY, bMinZ, bMaxZ,
                                                 cMinX, cMinY, cMinZ, nx, ny, nz, sx, sy, denseB.data(),
                                                 buckets.data(), bkRem15.data(), cellB.get(), bx.get(), by.get(),
                                                 bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                                 hit20B.data(), any15, any20);
        } else if (pickSimdMode == 3) {
          detail::pickInterfaceScanDenseAvx2Fma(tok.data(), a.data(), na, bMinX, bMaxX, bMinY, bMaxY, bMinZ, bMaxZ,
                                               cMinX, cMinY, cMinZ, nx, ny, nz, sx, sy, denseB.data(),
                                               buckets.data(), bkRem15.data(), cellB.get(), bx.get(), by.get(),
                                               bz.get(), hit15A.data(), hit15B.data(), hit20A.data(),
                                               hit20B.data(), any15, any20);
        }
#endif
      } else
#endif
      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        if (pa[0] < bMinX - 20.0625 || pa[0] > bMaxX + 20.0625 ||
            pa[1] < bMinY - 20.0625 || pa[1] > bMaxY + 20.0625 ||
            pa[2] < bMinZ - 20.0625 || pa[2] > bMaxZ + 20.0625) continue;
        const int64_t cx = (int64_t)std::floor(pa[0] * INV_CELL);
        const int64_t cy = (int64_t)std::floor(pa[1] * INV_CELL);
        const int64_t cz = (int64_t)std::floor(pa[2] * INV_CELL);
        if (useDenseB) {
          const int64_t ox0 = std::max<int64_t>(0, cx - cMinX), ox1 = std::min<int64_t>(nx - 1, cx - cMinX + 2);
          const int64_t oy0 = std::max<int64_t>(0, cy - cMinY), oy1 = std::min<int64_t>(ny - 1, cy - cMinY + 2);
          const int64_t oz0 = std::max<int64_t>(0, cz - cMinZ), oz1 = std::min<int64_t>(nz - 1, cz - cMinZ + 2);
          for (int64_t ox = ox0; ox <= ox1; ++ox) {
            const int64_t xBase = ox * sx;
            for (int64_t oy = oy0; oy <= oy1; ++oy) {
              const int64_t xyBase = xBase + oy * sy;
              for (int64_t oz = oz0; oz <= oz1; ++oz) {
                const int bid = denseB[(size_t)(xyBase + oz)];
                if (bid >= 0) checkBucket(ia, pa, bid);
              }
            }
          }
        } else {
          for (int64_t dx = -1; dx <= 1; ++dx) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
              for (int64_t dz = -1; dz <= 1; ++dz) {
                const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                size_t pos = (size_t)hCell(qx, qy, qz) & hmask;
                while (true) {
                  const uint32_t slot = htab[pos];
                  if (slot == 0u) break;
                  const auto& bk = buckets[(size_t)(slot - 1u)];
                  if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                    checkBucket(ia, pa, (int)(slot - 1u));
                    break;
                  }
                  pos = (pos + 1) & hmask;
                }
              }
            }
          }
        }
      }
    } else if (fastCoords) {
      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        if (pa[0] < bMinX - 20.0625 || pa[0] > bMaxX + 20.0625 ||
            pa[1] < bMinY - 20.0625 || pa[1] > bMaxY + 20.0625 ||
            pa[2] < bMinZ - 20.0625 || pa[2] > bMaxZ + 20.0625) continue;
        for (size_t jb = 0; jb < nb; ++jb) {
          if (hit15A[ia] && hit15B[jb]) continue;
          checkPairFast(ia, pa, jb, tok[(size_t)b[jb]].c);
        }
      }
    } else {
      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        for (size_t jb = 0; jb < nb; ++jb) {
          if (hit15A[ia] && hit15B[jb]) continue;
          const double d = dist(pa, tok[(size_t)b[jb]].c);
          if (d < 15.0) {
            hit15A[ia] = 1; hit15B[jb] = 1; any15 = true;
          } else if (!any15 && d < 20.0) {
            hit20A[ia] = 1; hit20B[jb] = 1; any20 = true;
          }
        }
      }
    }

    std::vector<int> cand;
    if (any15) {
      cand.reserve(na + nb);
      for (size_t ia = 0; ia < na; ++ia) if (hit15A[ia]) cand.push_back(a[ia]);
      for (size_t jb = 0; jb < nb; ++jb) if (hit15B[jb]) cand.push_back(b[jb]);
    } else if (any20) {
      cand.reserve(na + nb);
      for (size_t ia = 0; ia < na; ++ia) if (hit20A[ia]) cand.push_back(a[ia]);
      for (size_t jb = 0; jb < nb; ++jb) if (hit20B[jb]) cand.push_back(b[jb]);
    }
    if (cand.empty()) {
      double nearest = INFINITY;
      bool anyNonNan = false;
      for (int s : a) {
        for (int t : b) {
          const double d = dist(tok[(size_t)s].c, tok[(size_t)t].c);
          if (!std::isnan(d) && (!anyNonNan || d < nearest)) {
            nearest = d;
            anyNonNan = true;
          }
        }
      }
      if (!anyNonNan) nearest = dist(tok[(size_t)a.front()].c, tok[(size_t)b.front()].c);
      throw std::runtime_error("No centre pair < 20 A for interface " + std::to_string(f.first) + "-" + std::to_string(f.second)
                               + " (resolved centres " + std::to_string(a.size()) + "/" + std::to_string(b.size())
                               + ", nearest " + std::to_string(nearest) + " A)");
    }
    return pickFrom(cand);
  };

  int query;
  if (chain >= 0) query = pickChain(chain);
  else if (iface.first >= 0) query = pickInterface(iface);
  else if (!ifaces.empty()) query = pickInterface(ifaces[(size_t)checkedDraw((int)ifaces.size())]);
  else if (!chains.empty()) query = pickChain(chains[(size_t)checkedDraw((int)chains.size())]);
  else query = pickFrom(valid);

  // Resolved tokens ordered by distance from query (exact IEEE-754 SIMD sqrt on fast range, scalar fallback otherwise).
  const size_t nValid = valid.size();
  std::unique_ptr<detail::DistTok[]> orderBuf(new detail::DistTok[nValid]);
  detail::DistTok* orderPtr = orderBuf.get();
  const auto& qc = tok[(size_t)query].c;
  const double qx = qc[0], qy = qc[1], qz = qc[2];
  (void)qx; (void)qy; (void)qz;
  const int* vPtr = valid.data();
  const Token* tPtr = tok.data();
  size_t vi = 0;
#if B2CROP_X86_RUNTIME_SIMD
  {
    const int mode = detail::simdDispatchMode();
    if (mode == 2 || mode == 4) {
      while (vi + 8 <= nValid) {
        vi = (mode == 2)
                 ? detail::cropDistRunAvx512NoFma(tPtr, vPtr, vi, nValid, qx, qy, qz, orderPtr)
#if defined(__FMA__) || defined(__AVX512F__)
                 : detail::cropDistRunAvx512Fma(tPtr, vPtr, vi, nValid, qx, qy, qz, orderPtr);
#else
                 : vi;
#endif
        if (vi + 8 <= nValid) {
          for (int k = 0; k < 8; ++k, ++vi) {
            const int t = vPtr[vi];
            const double d = dist(tPtr[t].c, qc);
            if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
            orderPtr[vi] = {d, t};
          }
        }
      }
    } else if (mode == 1 || mode == 3) {
      while (vi + 4 <= nValid) {
        vi = (mode == 1)
                 ? detail::cropDistRunAvx2NoFma(tPtr, vPtr, vi, nValid, qx, qy, qz, orderPtr)
#if defined(__FMA__) || defined(__AVX512F__)
                 : detail::cropDistRunAvx2Fma(tPtr, vPtr, vi, nValid, qx, qy, qz, orderPtr);
#else
                 : vi;
#endif
        if (vi + 4 <= nValid) {
          for (int k = 0; k < 4; ++k, ++vi) {
            const int t = vPtr[vi];
            const double d = dist(tPtr[t].c, qc);
            if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
            orderPtr[vi] = {d, t};
          }
        }
      }
    }
  }
#elif !defined(__CUDACC__) && defined(__ARM_NEON) && defined(__aarch64__)
  {
    const float64x2_t vqx = vdupq_n_f64(qx), vqy = vdupq_n_f64(qy), vqz = vdupq_n_f64(qz);
    const float64x2_t vLo = vdupq_n_f64(0x1p-511), vHi = vdupq_n_f64(0x1p510), vZero = vdupq_n_f64(0.0);
    for (; vi + 2 <= nValid; vi += 2) {
      const int t0 = vPtr[vi], t1 = vPtr[vi + 1];
      const double xArr[2] = {tPtr[t0].c[0], tPtr[t1].c[0]};
      const double yArr[2] = {tPtr[t0].c[1], tPtr[t1].c[1]};
      const double zArr[2] = {tPtr[t0].c[2], tPtr[t1].c[2]};
      const float64x2_t dx = vsubq_f64(vld1q_f64(xArr), vqx);
      const float64x2_t dy = vsubq_f64(vld1q_f64(yArr), vqy);
      const float64x2_t dz = vsubq_f64(vld1q_f64(zArr), vqz);
      const float64x2_t ax = vabsq_f64(dx), ay = vabsq_f64(dy), az = vabsq_f64(dz);
      const float64x2_t lg = vmaxq_f64(ax, vmaxq_f64(ay, az));
      const uint64x2_t okZ = vceqq_f64(lg, vZero);
      const uint64x2_t okR = vandq_u64(vcgeq_f64(lg, vLo), vcleq_f64(lg, vHi));
      const uint64x2_t finM = vandq_u64(vceqq_f64(dx, dx), vandq_u64(vceqq_f64(dy, dy), vceqq_f64(dz, dz)));
      const uint64x2_t ok = vandq_u64(vorrq_u64(okZ, okR), finM);
      if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != 0ull) {
#if defined(__GNUC__) || defined(__clang__)
        using v2d = double __attribute__((vector_size(16)));
        const float64x2_t d2 = (float64x2_t)((v2d)dx * (v2d)dx + (v2d)dy * (v2d)dy + (v2d)dz * (v2d)dz);
#else
        const float64x2_t d2 = vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
#endif
        const float64x2_t vd = vsqrtq_f64(d2);
        orderPtr[vi] = {vgetq_lane_f64(vd, 0), t0};
        orderPtr[vi + 1] = {vgetq_lane_f64(vd, 1), t1};
      } else {
        for (int k = 0; k < 2; ++k) {
          const int t = vPtr[vi + (size_t)k];
          const double d = dist(tPtr[t].c, qc);
          if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
          orderPtr[vi + (size_t)k] = {d, t};
        }
      }
    }
  }
#endif
  for (; vi < nValid; ++vi) {
    const int t = vPtr[vi];
    const double d = dist(tPtr[t].c, qc);
    if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
    orderPtr[vi] = {d, t};
  }

  auto orderCmp = [](const detail::DistTok& p, const detail::DistTok& q) {
    return (p.d < q.d) || (p.d == q.d && p.t < q.t);
  };
  const size_t kOrder = (neighbourhood >= 0)
                            ? std::min(nValid, (size_t)std::max(0, maxTokens) + 1u)
                            : nValid;
  if (kOrder < nValid) {
    std::nth_element(orderPtr, orderPtr + (ptrdiff_t)kOrder, orderPtr + (ptrdiff_t)nValid, orderCmp);
    std::sort(orderPtr, orderPtr + (ptrdiff_t)kOrder, orderCmp);
  } else {
    std::sort(orderPtr, orderPtr + (ptrdiff_t)nValid, orderCmp);
  }

  // Compact bitset for cropped membership + direct push into result (sorted at end) avoids scanning all n tokens.
  std::vector<uint64_t> croppedBits((size_t)((n + 63) / 64), 0ull);
  std::vector<int> result;
  result.reserve((size_t)std::min(n, std::max(0, maxTokens)));
  int croppedCount = 0;
  long atoms = 0;

  if (contiguousChains) {
    // Fast path: every chain is a contiguous slice [r.start, r.end) of tok. Lazily sort res only for unsorted touched chains.
    std::vector<std::vector<detail::ResTok>> lazySorted(runs.size());
    int lastRid = -1;

    for (size_t oi = 0; oi < kOrder; ++oi) {
      const int t = orderPtr[oi].t;
      int rid = lastRid;
      if (rid < 0 || t < runs[(size_t)rid].start || t >= runs[(size_t)rid].end) {
        rid = runAsymMap.find(tok[(size_t)t].asym);
        lastRid = rid;
      }
      const auto& rn = runs[(size_t)rid];
      const int cLen = rn.end - rn.start;

      if (rn.resSorted) {
        int pLo = rn.start, pHi = rn.end;
        if (cLen > neighbourhood) {
          if (neighbourhood < 0) {
            pLo = pHi = rn.start;
          } else {
            const int64_t r = tok[(size_t)t].res;
            const int64_t minR = r - (int64_t)neighbourhood;
            const int64_t maxR = r + (int64_t)neighbourhood;
            const auto cBeg = tok.begin() + rn.start;
            const auto cEnd = tok.begin() + rn.end;
            const int wLo = (int)(std::lower_bound(cBeg, cEnd, minR,
                                                   [](const Token& e, int64_t v) { return (int64_t)e.res < v; }) -
                                  tok.begin());
            const int wHi = (int)(std::upper_bound(tok.begin() + wLo, cEnd, maxR,
                                                   [](int64_t v, const Token& e) { return v < (int64_t)e.res; }) -
                                  tok.begin());
            const int target = std::min(neighbourhood, wHi - wLo);
            pLo = (int)(std::lower_bound(tok.begin() + wLo, tok.begin() + wHi, r,
                                         [](const Token& e, int64_t v) { return (int64_t)e.res < v; }) -
                        tok.begin());
            pHi = (int)(std::upper_bound(tok.begin() + pLo, tok.begin() + wHi, r,
                                         [](int64_t v, const Token& e) { return v < (int64_t)e.res; }) -
                        tok.begin());
            while (pHi - pLo < target) {
              const int64_t dL = (pLo > wLo) ? (r - (int64_t)tok[(size_t)(pLo - 1)].res) : INT64_MAX;
              const int64_t dR = (pHi < wHi) ? ((int64_t)tok[(size_t)pHi].res - r) : INT64_MAX;
              const int64_t nextK = std::min(dL, dR);
              const int64_t loR = r - nextK, hiR = r + nextK;
              while (pLo > wLo && (int64_t)tok[(size_t)(pLo - 1)].res >= loR) --pLo;
              while (pHi < wHi && (int64_t)tok[(size_t)pHi].res <= hiR) ++pHi;
            }
          }
        }
        int addCount = 0;
        long more = 0;
        for (int u = pLo; u < pHi; ++u) {
          if (!((croppedBits[(size_t)(u >> 6)] >> (u & 63)) & 1ull)) {
            ++addCount;
            more += tok[(size_t)u].atoms;
          }
        }
        if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
        for (int u = pLo; u < pHi; ++u) {
          uint64_t& w = croppedBits[(size_t)(u >> 6)];
          const uint64_t bit = 1ull << (u & 63);
          if (!(w & bit)) {
            w |= bit;
            result.push_back(u);
          }
        }
        croppedCount += addCount;
        atoms += more;
      } else {
        auto& sl = lazySorted[(size_t)rid];
        if (sl.empty()) {
          sl.resize((size_t)cLen);
          for (int i = 0; i < cLen; ++i) sl[(size_t)i] = {tok[(size_t)(rn.start + i)].res, rn.start + i};
          std::sort(sl.begin(), sl.end(), [](const detail::ResTok& x, const detail::ResTok& y) {
            return (x.res < y.res) || (x.res == y.res && x.tokIdx < y.tokIdx);
          });
        }
        int pLo = 0, pHi = cLen;
        if (cLen > neighbourhood) {
          if (neighbourhood < 0) {
            pLo = pHi = 0;
          } else {
            const int64_t r = tok[(size_t)t].res;
            const int64_t minR = r - (int64_t)neighbourhood;
            const int64_t maxR = r + (int64_t)neighbourhood;
            const int wLo = (int)(std::lower_bound(sl.begin(), sl.end(), minR,
                                                   [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                                  sl.begin());
            const int wHi = (int)(std::upper_bound(sl.begin() + wLo, sl.end(), maxR,
                                                   [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                                  sl.begin());
            const int target = std::min(neighbourhood, wHi - wLo);
            pLo = (int)(std::lower_bound(sl.begin() + wLo, sl.begin() + wHi, r,
                                         [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                        sl.begin());
            pHi = (int)(std::upper_bound(sl.begin() + pLo, sl.begin() + wHi, r,
                                         [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                        sl.begin());
            while (pHi - pLo < target) {
              const int64_t dL = (pLo > wLo) ? (r - (int64_t)sl[(size_t)(pLo - 1)].res) : INT64_MAX;
              const int64_t dR = (pHi < wHi) ? ((int64_t)sl[(size_t)pHi].res - r) : INT64_MAX;
              const int64_t nextK = std::min(dL, dR);
              const int64_t loR = r - nextK, hiR = r + nextK;
              while (pLo > wLo && (int64_t)sl[(size_t)(pLo - 1)].res >= loR) --pLo;
              while (pHi < wHi && (int64_t)sl[(size_t)pHi].res <= hiR) ++pHi;
            }
          }
        }
        int addCount = 0;
        long more = 0;
        for (int p = pLo; p < pHi; ++p) {
          const int u = sl[(size_t)p].tokIdx;
          if (!((croppedBits[(size_t)(u >> 6)] >> (u & 63)) & 1ull)) {
            ++addCount;
            more += tok[(size_t)u].atoms;
          }
        }
        if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
        for (int p = pLo; p < pHi; ++p) {
          const int u = sl[(size_t)p].tokIdx;
          uint64_t& w = croppedBits[(size_t)(u >> 6)];
          const uint64_t bit = 1ull << (u & 63);
          if (!(w & bit)) {
            w |= bit;
            result.push_back(u);
          }
        }
        croppedCount += addCount;
        atoms += more;
      }
    }
  } else {
    // Non-contiguous chain fallback: flat CSR slices sorted by res ascending.
    detail::FlatIntMap asymToCid;
    asymToCid.init((size_t)std::max<size_t>(16, chains.size()));
    std::vector<int> chainCount;
    std::vector<int> tokCid((size_t)n);
    int lastAsym = 0, lastCid = -1;
    for (int t = 0; t < n; ++t) {
      const int a = tok[(size_t)t].asym;
      int cid;
      if (lastCid >= 0 && a == lastAsym) {
        cid = lastCid;
      } else {
        if ((chainCount.size() + 1) * 2 >= asymToCid.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((chainCount.size() + 1) * 2);
          for (uint64_t s : asymToCid.slots) {
            if (s != 0ull) {
              bool ins = false;
              grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
            }
          }
          asymToCid = std::move(grown);
        }
        bool ins = false;
        cid = asymToCid.findOrInsert(a, (int)chainCount.size(), ins);
        if (ins) chainCount.push_back(0);
        lastAsym = a;
        lastCid = cid;
      }
      ++chainCount[(size_t)cid];
      tokCid[(size_t)t] = cid;
    }

    const size_t nC = chainCount.size();
    std::vector<int> chainStart(nC, 0), chainWrite(nC, 0);
    int totalTok = 0;
    for (size_t c = 0; c < nC; ++c) {
      chainStart[c] = totalTok;
      chainWrite[c] = totalTok;
      totalTok += chainCount[c];
    }
    std::vector<detail::ResTok> chainSlices((size_t)n);
    for (int t = 0; t < n; ++t) {
      const int cid = tokCid[(size_t)t];
      chainSlices[(size_t)chainWrite[(size_t)cid]++] = {tok[(size_t)t].res, t};
    }
    for (size_t c = 0; c < nC; ++c) {
      auto beg = chainSlices.begin() + chainStart[c];
      auto end = beg + chainCount[c];
      if (!std::is_sorted(beg, end, [](const detail::ResTok& x, const detail::ResTok& y) { return x.res < y.res; })) {
        std::sort(beg, end, [](const detail::ResTok& x, const detail::ResTok& y) {
          return (x.res < y.res) || (x.res == y.res && x.tokIdx < y.tokIdx);
        });
      }
    }

    for (size_t oi = 0; oi < kOrder; ++oi) {
      const int t = orderPtr[oi].t;
      const int cid = tokCid[(size_t)t];
      const int cStart = chainStart[(size_t)cid];
      const int cLen = chainCount[(size_t)cid];
      int pLo = cStart, pHi = cStart + cLen;

      if (cLen > neighbourhood) {
        if (neighbourhood < 0) {
          pLo = pHi = cStart;
        } else {
          const int64_t r = tok[(size_t)t].res;
          const int64_t minR = r - (int64_t)neighbourhood;
          const int64_t maxR = r + (int64_t)neighbourhood;
          const auto cBeg = chainSlices.begin() + cStart;
          const auto cEnd = cBeg + cLen;

          const int wLo = (int)(std::lower_bound(cBeg, cEnd, minR,
                                                 [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                                chainSlices.begin());
          const int wHi = (int)(std::upper_bound(chainSlices.begin() + wLo, cEnd, maxR,
                                                 [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                                chainSlices.begin());
          const int target = std::min(neighbourhood, wHi - wLo);

          pLo = (int)(std::lower_bound(chainSlices.begin() + wLo, chainSlices.begin() + wHi, r,
                                       [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                      chainSlices.begin());
          pHi = (int)(std::upper_bound(chainSlices.begin() + pLo, chainSlices.begin() + wHi, r,
                                       [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                      chainSlices.begin());

          while (pHi - pLo < target) {
            const int64_t dL = (pLo > wLo) ? (r - (int64_t)chainSlices[(size_t)(pLo - 1)].res) : INT64_MAX;
            const int64_t dR = (pHi < wHi) ? ((int64_t)chainSlices[(size_t)pHi].res - r) : INT64_MAX;
            const int64_t nextK = std::min(dL, dR);
            const int64_t loR = r - nextK, hiR = r + nextK;
            while (pLo > wLo && (int64_t)chainSlices[(size_t)(pLo - 1)].res >= loR) --pLo;
            while (pHi < wHi && (int64_t)chainSlices[(size_t)pHi].res <= hiR) ++pHi;
          }
        }
      }

      int addCount = 0;
      long more = 0;
      for (int p = pLo; p < pHi; ++p) {
        const int u = chainSlices[(size_t)p].tokIdx;
        if (!((croppedBits[(size_t)(u >> 6)] >> (u & 63)) & 1ull)) {
          ++addCount;
          more += tok[(size_t)u].atoms;
        }
      }
      if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
      for (int p = pLo; p < pHi; ++p) {
        const int u = chainSlices[(size_t)p].tokIdx;
        uint64_t& w = croppedBits[(size_t)(u >> 6)];
        const uint64_t bit = 1ull << (u & 63);
        if (!(w & bit)) {
          w |= bit;
          result.push_back(u);
        }
      }
      croppedCount += addCount;
      atoms += more;
    }
  }

  std::sort(result.begin(), result.end());
  return result;
}

#undef B2CROP_API
#endif

}  // namespace b2crop
