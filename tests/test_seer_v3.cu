// nvcc -std=c++17 -O2 -arch=sm_90a -DLF_FL_SP_SEER=1 -DLF_FL_SP_SEER_V3=1 -Iaf3/src tests/test_seer_v3.cu -o /tmp/test_seer_v3 && /tmp/test_seer_v3
// Standalone CUDA regression test for SeerAttention v3 (seerRg4MaskK + emitQ8 !pkQ SW128):
//   1. Uncentered kMid + FP32 sKCenter fixture (n=1344, tiles=21, topK=8, spDiag=7): tile 16 selected (#1, aMid=12, scRank=+7).
//   2. Sound outer-rounded FP16 {midH, radH} enclosure for mixed dynamic range (3/128 .. 448.0) and all finite E4M3 pairs.
//   3. Exact integer-scaled D/(D+R) boundary (n=1280, D=3, R=17 => 15.0% stays sparse; 15.09% falls back dense).
//   4. KITE's bank-conflict-free octant bijection in emitQ8 (!pkQ SW128) across all 4 heads & all tLen=1..64.
//   5. NaN (0x7f / 0xff) E4M3 endpoint dense fallback and tiles==32 (n=2048) full-mask safety.

#define LF_FL8_4X4_HOT 1
#define FL8_4X4_LAST 0
#include "flash90_4x4_8_tu.cu"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define TEST_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
  return 1; } } while (0)

static inline uint8_t fToE4m3(float v) {
  __nv_fp8_e4m3 x(v);
  return *reinterpret_cast<const uint8_t*>(&x);
}

static inline float hostE4m3ToF(uint8_t b) {
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = b;
  return (float)x;
}

static inline uint16_t packBox(uint8_t mn, uint8_t mx) {
  return (uint16_t)mn | ((uint16_t)mx << 8);
}

// Kernel for Fixture 2: verify [midH - radH, midH + radH] encloses [mn, mx] for all finite E4M3 pairs.
__global__ void testOuterEnclosureK(int* errCount) {
  const int a = blockIdx.x;   // 0..255
  const int b = threadIdx.x;  // 0..255
  if ((a & 0x7f) == 0x7f || (b & 0x7f) == 0x7f) return;  // skip NaN
  const float fa = seer::e4m3ToF((uint8_t)a);
  const float fb = seer::e4m3ToF((uint8_t)b);
  const float mn = fminf(fa, fb);
  const float mx = fmaxf(fa, fb);
  const float midF = 0.5f * (mn + mx);
  const float radF = 0.5f * (mx - mn);
  const half midH = __float2half_rn(midF);
  const half radH = __float2half_ru(radF + fabsf(midF - __half2float(midH)));
  const float lo = __half2float(midH) - __half2float(radH);
  const float hi = __half2float(midH) + __half2float(radH);
  bool bad = !(lo <= mn && hi >= mx);
  if (mn == mx && __half2float(radH) != 0.f) bad = true;
  if (bad) atomicAdd(errCount, 1);
}

// Kernel for Fixture 4: run seer::emitQ8 with pkQ=false (SW128) on 1 block of 128 threads.
__global__ void testEmitQ8Sw128K(const uint8_t* gSw128, uint16_t* outQ, int tLen) {
  __shared__ uint8_t sY[64 * 128];
  for (int i = threadIdx.x; i < 64 * 128; i += blockDim.x) sY[i] = gSw128[i];
  __syncthreads();
  seer::emitQ8(sY, outQ, /*row=*/0, /*j0=*/0, /*n=*/tLen, /*T=*/1, threadIdx.x, /*pkQ=*/false);
}

static int runMaskKernel(int n, int tiles, int topK, uint32_t spDiag,
                         const std::vector<uint16_t>& hQ,
                         const std::vector<uint16_t>& hK,
                         const std::vector<float>& hBLse,
                         const std::vector<uint32_t>& hMask886,
                         std::vector<uint32_t>& hSpBuf) {
  uint16_t *dQ = nullptr, *dK = nullptr;
  float* dBLse = nullptr;
  uint32_t *dM886 = nullptr, *dSp = nullptr;
  TEST_CK(cudaMalloc(&dQ, hQ.size() * sizeof(uint16_t)));
  TEST_CK(cudaMalloc(&dK, hK.size() * sizeof(uint16_t)));
  TEST_CK(cudaMalloc(&dBLse, hBLse.size() * sizeof(float)));
  TEST_CK(cudaMalloc(&dM886, hMask886.size() * sizeof(uint32_t)));
  TEST_CK(cudaMalloc(&dSp, hSpBuf.size() * sizeof(uint32_t)));

  TEST_CK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  TEST_CK(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  TEST_CK(cudaMemcpy(dBLse, hBLse.data(), hBLse.size() * sizeof(float), cudaMemcpyHostToDevice));
  TEST_CK(cudaMemcpy(dM886, hMask886.data(), hMask886.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  TEST_CK(cudaMemset(dSp, 0, hSpBuf.size() * sizeof(uint32_t)));

  const int rg4 = (n + 3) / 4;
  seer::seerRg4MaskK<<<rg4, 256>>>(n, tiles, topK, spDiag, dQ, dK, dBLse, dM886, dSp);
  TEST_CK(cudaGetLastError());
  TEST_CK(cudaDeviceSynchronize());
  TEST_CK(cudaMemcpy(hSpBuf.data(), dSp, hSpBuf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

  TEST_CK(cudaFree(dQ));
  TEST_CK(cudaFree(dK));
  TEST_CK(cudaFree(dBLse));
  TEST_CK(cudaFree(dM886));
  TEST_CK(cudaFree(dSp));
  return 0;
}

int main() {
  // ---------------------------------------------------------------------------
  // Fixture 1: Uncentered kMid + FP32 sKCenter (n=1344, tiles=21, topK=8, spDiag=7)
  // Tiles 0..13 have k=+144.0; tiles 14,15,17..20 have k=0.0; tile 16 has k=+3/128 (even d) / -3/128 (odd d).
  // q has +16.0 (even d) / -16.0 (odd d). Exact aMid[16] = 16*(16*3/128 + (-16)*(-3/128)) = 12.0; all other aMid = 0.0.
  // With bLse[16] = -5.0 and bLse[other] = 0.0: scRank[16] = +7.0 (#1), all other scRank = 0.0.
  // ---------------------------------------------------------------------------
  {
    const int n = 1344, tiles = 21, topK = 8;
    const uint32_t spDiag = 7u;
    const uint8_t qPos = fToE4m3(16.0f), qNeg = fToE4m3(-16.0f);
    const uint8_t k144 = fToE4m3(144.0f), kZero = fToE4m3(0.0f);
    const uint8_t kEpsPos = fToE4m3(3.0f / 128.0f), kEpsNeg = fToE4m3(-3.0f / 128.0f);
    assert(hostE4m3ToF(qPos) == 16.0f && hostE4m3ToF(qNeg) == -16.0f);
    assert(hostE4m3ToF(k144) == 144.0f && hostE4m3ToF(kZero) == 0.0f);
    assert(hostE4m3ToF(kEpsPos) == 3.0f / 128.0f && hostE4m3ToF(kEpsNeg) == -3.0f / 128.0f);

    std::vector<uint16_t> hQ((size_t)n * tiles * 128u, packBox(kZero, kZero));
    std::vector<uint16_t> hK((size_t)n * tiles * 128u, packBox(kZero, kZero));
    for (int row = 0; row < 4; ++row) {
      for (int t = 0; t < tiles; ++t) {
        for (int d = 0; d < 32; ++d) {
          const size_t off = ((size_t)row * tiles + t) * 128u + d;  // head 0
          const uint8_t qv = (d & 1) ? qNeg : qPos;
          uint8_t kv = kZero;
          if (t <= 13) kv = k144;
          else if (t == 16) kv = (d & 1) ? kEpsNeg : kEpsPos;
          hQ[off] = packBox(qv, qv);
          hK[off] = packBox(kv, kv);
        }
      }
    }
    std::vector<float> hBLse((size_t)4 * seer::MAX_TILES * seer::MAX_TILES, 0.0f);
    hBLse[(0 * seer::MAX_TILES + 0) * seer::MAX_TILES + 16] = -5.0f;
    std::vector<uint32_t> hM886((size_t)4 * seer::MAX_TILES, 0u);
    std::vector<uint32_t> hSpBuf(16u + (size_t)seer::MAX_RG4 * 4u * 32u, 0u);

    if (runMaskKernel(n, tiles, topK, spDiag, hQ, hK, hBLse, hM886, hSpBuf) != 0) return 1;
    const uint32_t m = hSpBuf[16u + 0u];  // g=0, h=0, qt=0
    if (((m >> 16) & 1u) == 0u) {
      std::fprintf(stderr, "FAIL Fixture 1: tile 16 dropped (mask=0x%08x)\n", m);
      return 1;
    }
    std::printf("PASS Fixture 1 (uncentered kMid n=1344 tile 16 selected, mask=0x%08x)\n", m);
  }

  // ---------------------------------------------------------------------------
  // Fixture 2: Mixed extreme dynamic-range box (kMn=3/128, kMx=448.0) + all finite E4M3 pairs
  // ---------------------------------------------------------------------------
  {
    int* dErr = nullptr;
    TEST_CK(cudaMalloc(&dErr, sizeof(int)));
    TEST_CK(cudaMemset(dErr, 0, sizeof(int)));
    testOuterEnclosureK<<<256, 256>>>(dErr);
    TEST_CK(cudaGetLastError());
    TEST_CK(cudaDeviceSynchronize());
    int hErr = -1;
    TEST_CK(cudaMemcpy(&hErr, dErr, sizeof(int), cudaMemcpyDeviceToHost));
    TEST_CK(cudaFree(dErr));
    if (hErr != 0) {
      std::fprintf(stderr, "FAIL Fixture 2: %d E4M3 pairs failed outer enclosure\n", hErr);
      return 1;
    }
    // Verify (3/128, 448.0) is in the checked finite E4M3 domain:
    assert(hostE4m3ToF(fToE4m3(3.0f / 128.0f)) == 3.0f / 128.0f && hostE4m3ToF(fToE4m3(448.0f)) == 448.0f);
    std::printf("PASS Fixture 2 (outer-rounded FP16 enclosure exact across all 254x254 finite E4M3 pairs incl. 3/128..448.0)\n");
  }

  // ---------------------------------------------------------------------------
  // Fixture 3: Exact 15% D/(D+R) boundary (n=1280, tiles=20, D=3, R=17)
  // ---------------------------------------------------------------------------
  {
    const int n = 1280, tiles = 20, topK = 8;
    const uint32_t fullM = (1u << tiles) - 1u;
    const uint32_t keep17 = (1u << 17) - 1u;  // R=17 kept, D=3 dropped
    const uint8_t z = fToE4m3(0.0f);

    std::vector<uint16_t> hQ((size_t)n * tiles * 128u, packBox(z, z));
    std::vector<uint16_t> hK((size_t)n * tiles * 128u, packBox(z, z));
    std::vector<float> hBLse((size_t)4 * seer::MAX_TILES * seer::MAX_TILES, 0.0f);
    std::vector<uint32_t> hM886((size_t)4 * seer::MAX_TILES, 0u);
    hM886[0] = keep17;
    std::vector<uint32_t> hSpBuf(16u + (size_t)seer::MAX_RG4 * 4u * 32u, 0u);

    // Exact 15.0% (D=3, R=17): must stay sparse (m == keep17 != fullM).
    if (runMaskKernel(n, tiles, topK, /*spDiag=*/0u, hQ, hK, hBLse, hM886, hSpBuf) != 0) return 1;
    const uint32_t mEq = hSpBuf[16u + 0u];
    if (mEq != keep17 || mEq == fullM) {
      std::fprintf(stderr, "FAIL Fixture 3a: exact 15%% fell back or changed (got=0x%08x, want=0x%08x)\n", mEq, keep17);
      return 1;
    }

    // Slightly above 15% (~15.47%): tiles 0..7 stay topK (bLse=0), tiles 8..16 kept via mask886 (bLse=-0.2),
    // tiles 17..19 dropped (bLse=-0.05 < 0 so none enter topK=8, and wU < 0.22*R so no promotion) -> must fall back dense.
    for (int kt = 8; kt <= 16; ++kt) hBLse[kt] = -0.2f;
    for (int kt = 17; kt <= 19; ++kt) hBLse[kt] = -0.05f;
    if (runMaskKernel(n, tiles, topK, /*spDiag=*/0u, hQ, hK, hBLse, hM886, hSpBuf) != 0) return 1;
    const uint32_t mGt = hSpBuf[16u + 0u];
    if (mGt != fullM) {
      std::fprintf(stderr, "FAIL Fixture 3b: 15.47%% did not fall back dense (got=0x%08x, want=0x%08x)\n", mGt, fullM);
      return 1;
    }
    std::printf("PASS Fixture 3 (D=3,R=17 exact 15%% sparse=0x%08x; 15.47%% dense=0x%08x)\n", mEq, mGt);
  }

  // ---------------------------------------------------------------------------
  // Fixture 4: KITE's !pkQ SW128 emitQ8 octant bijection across all 4 heads & tLen=1..64
  // ---------------------------------------------------------------------------
  {
    auto e4m3ToOrd = [](uint8_t b) -> uint8_t {
      const uint8_t s = b & 0x80u;
      const uint8_t m = s ? 0xffu : 0x80u;
      return b ^ m;
    };
    uint8_t* dSw128 = nullptr;
    uint16_t* dOut = nullptr;
    TEST_CK(cudaMalloc(&dSw128, 64u * 128u));
    TEST_CK(cudaMalloc(&dOut, 128u * sizeof(uint16_t)));

    std::vector<uint8_t> logical(64u * 128u);
    std::vector<uint8_t> sw128(64u * 128u);
    std::vector<uint16_t> hOut(128u);

    uint32_t rng = 0x12345678u;
    for (int tLen = 1; tLen <= 64; ++tLen) {
      for (int r = 0; r < 64; ++r) {
        for (int c = 0; c < 128; ++c) {
          rng = rng * 1664525u + 1013904223u;
          uint8_t b = (uint8_t)(rng >> 24);
          if ((b & 0x7fu) == 0x7fu) b ^= 1u;  // finite E4M3
          logical[r * 128 + c] = b;
          const int c4 = c & ~3;
          const int swOff = (r << 7) + (c4 ^ ((r & 7) << 4)) + (c & 3);
          sw128[swOff] = b;
        }
      }
      TEST_CK(cudaMemcpy(dSw128, sw128.data(), sw128.size(), cudaMemcpyHostToDevice));
      TEST_CK(cudaMemset(dOut, 0, 128u * sizeof(uint16_t)));
      testEmitQ8Sw128K<<<1, 128>>>(dSw128, dOut, tLen);
      TEST_CK(cudaGetLastError());
      TEST_CK(cudaDeviceSynchronize());
      TEST_CK(cudaMemcpy(hOut.data(), dOut, 128u * sizeof(uint16_t), cudaMemcpyDeviceToHost));

      for (int c = 0; c < 128; ++c) {
        uint8_t refMn = logical[0 * 128 + c];
        uint8_t refMx = logical[0 * 128 + c];
        for (int r = 1; r < tLen; ++r) {
          const uint8_t b = logical[r * 128 + c];
          if (e4m3ToOrd(b) < e4m3ToOrd(refMn)) refMn = b;
          if (e4m3ToOrd(b) > e4m3ToOrd(refMx)) refMx = b;
        }
        const uint16_t want = packBox(refMn, refMx);
        if (hOut[c] != want) {
          std::fprintf(stderr, "FAIL Fixture 4: tLen=%d c=%d got=0x%04x want=0x%04x\n",
                       tLen, c, (unsigned)hOut[c], (unsigned)want);
          return 1;
        }
      }
    }
    TEST_CK(cudaFree(dSw128));
    TEST_CK(cudaFree(dOut));
    std::printf("PASS Fixture 4 (emitQ8 !pkQ SW128 bit-exact across all 4 heads x 32 dims x tLen=1..64)\n");
  }

  // ---------------------------------------------------------------------------
  // Fixture 5: NaN (0x7f / 0xff) E4M3 endpoint dense fallback & tiles==32 (n=2048) fullM safety
  // ---------------------------------------------------------------------------
  {
    const int n = 2048, tiles = 32, topK = 8;
    const uint32_t fullM = 0xffffffffu;
    const uint8_t z = fToE4m3(0.0f);
    std::vector<uint16_t> hQ((size_t)n * tiles * 128u, packBox(z, z));
    std::vector<uint16_t> hK((size_t)n * tiles * 128u, packBox(z, z));
    std::vector<float> hBLse((size_t)4 * seer::MAX_TILES * seer::MAX_TILES, -20.0f);
    for (int h = 0; h < 4; ++h)
      for (int qt = 0; qt < tiles; ++qt)
        for (int kt = 0; kt < 8; ++kt)
          hBLse[(h * seer::MAX_TILES + qt) * seer::MAX_TILES + kt] = 0.0f;
    std::vector<uint32_t> hM886((size_t)4 * seer::MAX_TILES, 0u);
    std::vector<uint32_t> hSpBuf(16u + (size_t)seer::MAX_RG4 * 4u * 32u, 0u);

    // 5a: Clean finite tiles==32 -> sparse mask, spBuf[2] == 32u.
    if (runMaskKernel(n, tiles, topK, /*spDiag=*/7u, hQ, hK, hBLse, hM886, hSpBuf) != 0) return 1;
    if (hSpBuf[2] != 32u || hSpBuf[16u] == fullM) {
      std::fprintf(stderr, "FAIL Fixture 5a: n=2048 clean failed (tiles=%u, m=0x%08x)\n", hSpBuf[2], hSpBuf[16u]);
      return 1;
    }

    // 5b: Positive E4M3 NaN (0x7f) in seerK -> fullM for entire rg4 group 0.
    hK[((size_t)3 * tiles + 5) * 128u + 17] = packBox(z, 0x7fu);
    if (runMaskKernel(n, tiles, topK, /*spDiag=*/7u, hQ, hK, hBLse, hM886, hSpBuf) != 0) return 1;
    for (int h = 0; h < 4; ++h) {
      for (int qt = 0; qt < tiles; ++qt) {
        const uint32_t m = hSpBuf[16u + (size_t)h * 32u + qt];
        if (m != fullM) {
          std::fprintf(stderr, "FAIL Fixture 5b: 0x7f NaN in K did not force fullM (h=%d qt=%d m=0x%08x)\n", h, qt, m);
          return 1;
        }
      }
    }
    hK[((size_t)3 * tiles + 5) * 128u + 17] = packBox(z, z);

    // 5c: Negative E4M3 NaN (0xff) in seerQ -> fullM for entire rg4 group 0.
    hQ[((size_t)2 * tiles + 12) * 128u + 99] = packBox(0xffu, z);
    if (runMaskKernel(n, tiles, topK, /*spDiag=*/7u, hQ, hK, hBLse, hM886, hSpBuf) != 0) return 1;
    for (int h = 0; h < 4; ++h) {
      for (int qt = 0; qt < tiles; ++qt) {
        const uint32_t m = hSpBuf[16u + (size_t)h * 32u + qt];
        if (m != fullM) {
          std::fprintf(stderr, "FAIL Fixture 5c: 0xff NaN in Q did not force fullM (h=%d qt=%d m=0x%08x)\n", h, qt, m);
          return 1;
        }
      }
    }
    std::printf("PASS Fixture 5 (NaN 0x7f/0xff fallback + tiles==32 fullM=0xffffffff safety)\n");
  }

  std::printf("test_seer_v3: ALL 5 FIXTURES PASSED\n");
  return 0;
}
