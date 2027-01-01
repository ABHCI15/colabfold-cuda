// Pure C++17 policy, layout, swizzle, and WGMMA mapping definitions for Wave-12C (LF_OFOLD_MOE90).
// Zero CUDA runtime/device dependencies so host unit tests can validate every invariant directly.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ofo {
namespace moe90 {

#ifdef __CUDACC__
#define LF_MOE90_HD __host__ __device__
#else
#define LF_MOE90_HD
#endif

// Hopper sm_90a WGMMA grouped MoE tile and ring constants.
static constexpr int BK = 64;             // 64 halves = 128 B/row (exact SWIZZLE_128B row width)
static constexpr int ST = 3;              // 3-stage cp.async + WGMMA pipeline ring
static constexpr int BN_UP = 64;          // Up+Gate+SiLU N-tile (m64n64k16 x2 accumulators)
static constexpr int BN_DN_WIDE = 128;    // Down N-tile when C % 128 == 0 (m64n128k16)
static constexpr int BN_DN_NARROW = 64;   // Down N-tile when C % 64 == 0 && C % 128 != 0 (m64n64k16)
static constexpr int SWZ128_ALIGN = 1024; // Required base alignment for SWIZZLE_128B matrix_base_offset=0
static constexpr int HOPPER_MAX_SMEM = 232448;  // 227 KiB opt-in SMEM per SM on H100/H200
static constexpr int MAX_GRID_DIM = 65535;
static constexpr size_t MIN_NP_FOR_BM64 = 192u;
static constexpr size_t MIN_NP_FOR_SHARED_BM64 = 1500u;

// Compile-time SMEM layout descriptor for groupedUp90K<BM, BN, ST>.
template <int BM, int BN = BN_UP, int STAGES = ST>
struct UpSmemLayout {
  static_assert(BM == 64 || BM == 128, "UpSmemLayout BM must be 64 or 128");
  static_assert(BN == 64, "UpSmemLayout BN must be 64");
  static_assert(STAGES == 3, "UpSmemLayout STAGES must be 3");

  static constexpr int NTHR = (BM == 128) ? 256 : 128;
  static constexpr int NWG = NTHR / 128;
  static constexpr int MIN_BLOCKS = (BM == 128) ? 2 : 3;
  static constexpr int R_STEP = NTHR / 8;  // 8 threads per 128B row (16B each)
  static constexpr int PA = BM / R_STEP;
  static constexpr int PB = BN / R_STEP;

  static constexpr uint32_t SA_B = static_cast<uint32_t>(BM * BK * 2);
  static constexpr uint32_t SB_B = static_cast<uint32_t>(BN * BK * 2);
  static constexpr uint32_t STAGE_B = SA_B + 2u * SB_B;
  static constexpr uint32_t RING_B = static_cast<uint32_t>(STAGES) * STAGE_B;
  static constexpr uint32_t ROWS_OFF = RING_B;
  static constexpr uint32_t ROWS_B = static_cast<uint32_t>(BM * 4);
  static constexpr uint32_t TOTAL_B = RING_B + ROWS_B;
  static constexpr uint32_t EPI_B = static_cast<uint32_t>(BM * BN * 2);

  static_assert(R_STEP % 8 == 0, "R_STEP must preserve (row & 7) swizzle lane across passes");
  static_assert(BM % R_STEP == 0 && BN % R_STEP == 0, "tile height must divide cleanly by R_STEP");
  static_assert(SA_B % SWZ128_ALIGN == 0 && SB_B % SWZ128_ALIGN == 0, "sub-tiles must be 1024B aligned");
  static_assert(STAGE_B % SWZ128_ALIGN == 0, "stage stride must be 1024B aligned");
  static_assert(EPI_B <= RING_B, "epilogue staging must not overlap rows[BM] at RING_B");
  static_assert(static_cast<int>(TOTAL_B) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "UpSmemLayout exceeds Hopper SMEM budget for target occupancy");
};

// Compile-time SMEM layout descriptor for groupedDown90K<BM, BN, ST>.
template <int BM, int BN, int STAGES = ST>
struct DownSmemLayout {
  static_assert(BM == 64 || BM == 128, "DownSmemLayout BM must be 64 or 128");
  static_assert(BN == 64 || BN == 128, "DownSmemLayout BN must be 64 or 128");
  static_assert(!(BM == 128 && BN == 64), "BM=128 Down always uses BN=128");
  static_assert(STAGES == 3, "DownSmemLayout STAGES must be 3");

  static constexpr int NTHR = (BM == 128) ? 256 : 128;
  static constexpr int NWG = NTHR / 128;
  static constexpr int MIN_BLOCKS = (BM == 128) ? 2 : ((BN == 128) ? 3 : 4);
  static constexpr int R_STEP = NTHR / 8;
  static constexpr int PA = BM / R_STEP;
  static constexpr int PB = BN / R_STEP;

  static constexpr uint32_t SA_B = static_cast<uint32_t>(BM * BK * 2);
  static constexpr uint32_t SB_B = static_cast<uint32_t>(BN * BK * 2);
  static constexpr uint32_t STAGE_B = SA_B + SB_B;
  static constexpr uint32_t RING_B = static_cast<uint32_t>(STAGES) * STAGE_B;
  static constexpr uint32_t ROWS_OFF = RING_B;
  static constexpr uint32_t ROWS_B = static_cast<uint32_t>(BM * 4);
  static constexpr uint32_t TOTAL_B = RING_B + ROWS_B;

  // Bank-conflict-free float epilogue staging: (BN + 8) mod 32 == 8 gives 0 conflicts on st.shared.v2.f32
  // and keeps every row 16-byte aligned for coalesced float4 ld.shared.v4.f32 + STG.128.
  static constexpr int EPI_LD = BN + 8;
  static constexpr uint32_t EPI_B = static_cast<uint32_t>(BM * EPI_LD * 4);

  static_assert(R_STEP % 8 == 0, "R_STEP must preserve (row & 7) swizzle lane across passes");
  static_assert(BM % R_STEP == 0 && BN % R_STEP == 0, "tile height must divide cleanly by R_STEP");
  static_assert(SA_B % SWZ128_ALIGN == 0 && SB_B % SWZ128_ALIGN == 0, "sub-tiles must be 1024B aligned");
  static_assert(STAGE_B % SWZ128_ALIGN == 0, "stage stride must be 1024B aligned");
  static_assert((EPI_LD * 4) % 16 == 0 && (EPI_LD % 32) == 8, "EPI_LD must be 16B aligned with +8 bank skew");
  static_assert(EPI_B <= RING_B, "epilogue staging must not overlap rows[BM] at RING_B");
  static_assert(static_cast<int>(TOTAL_B) * MIN_BLOCKS <= HOPPER_MAX_SMEM,
                "DownSmemLayout exceeds Hopper SMEM budget for target occupancy");
};

// Instantiate and verify all supported layouts at compile time.
using Up128x64Layout = UpSmemLayout<128, 64, 3>;
using Up64x64Layout = UpSmemLayout<64, 64, 3>;
using Down128x128Layout = DownSmemLayout<128, 128, 3>;
using Down64x128Layout = DownSmemLayout<64, 128, 3>;
using Down64x64Layout = DownSmemLayout<64, 64, 3>;

// SWIZZLE_128B byte offset within an [R, 64] half (128B/row) K-major matrix.
LF_MOE90_HD constexpr uint32_t swz128Byte(uint32_t row, uint32_t colB) noexcept {
  return row * 128u + ((((colB >> 4) ^ (row & 7u)) << 4) | (colB & 15u));
}

// SWIZZLE_128B byte offset for 16-byte chunk c16 in [0..7] of row r.
LF_MOE90_HD constexpr uint32_t swz128Chunk16(uint32_t row, uint32_t c16) noexcept {
  return row * 128u + ((c16 ^ (row & 7u)) << 4);
}

// Bank-conflict-free half index in groupedUp epilogue staging [BM, 64] (half).
// Chunk j in [0..7] (8 halves = 16B), pair t in [0..3] (2 halves = 4B), sub b in [0..1].
LF_MOE90_HD constexpr uint32_t epiUpSwzHalf(uint32_t row, uint32_t j, uint32_t t, uint32_t b = 0u) noexcept {
  return row * 64u + (((j ^ (row & 7u)) << 3) + (t << 1) + b);
}

// WGMMA K-major SWIZZLE_128B descriptor encoding (LBO=16, SBO=1024, swizzle=1, matrix_base_offset=0).
// Valid for any 1024B-aligned matrix base plus intra-row K-step byte offset in {0, 32, 64, 96}.
static constexpr uint32_t WGMMA_DESC_SW128_HI = (1024u >> 4) | (1u << 30);

LF_MOE90_HD constexpr uint32_t wgmmaDescSw128Lo(uint32_t smemByteAddr) noexcept {
  return ((smemByteAddr >> 4) & 0x3fffu) | (1u << 16);
}

LF_MOE90_HD constexpr uint64_t wgmmaDescSw128(uint32_t smemByteAddr) noexcept {
  return static_cast<uint64_t>(wgmmaDescSw128Lo(smemByteAddr)) |
         (static_cast<uint64_t>(WGMMA_DESC_SW128_HI) << 32);
}

// PTX ISA 9.7.14.5.5 accumulator coordinate mapping for wgmma.mma_async.m64nNk16.f32.f16.f16.
// tidInWg in [0..127], regIdx in [0 .. N/2 - 1].
struct WgmmaCoord {
  int row;
  int col;
};

LF_MOE90_HD constexpr WgmmaCoord wgmmaAccCoord(int tidInWg, int regIdx) noexcept {
  const int warp = (tidInWg >> 5) & 3;
  const int lane = tidInWg & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int j = regIdx >> 2;
  const int sub = regIdx & 3;
  const int row = warp * 16 + g + ((sub >= 2) ? 8 : 0);
  const int col = j * 8 + t * 2 + (sub & 1);
  return {row, col};
}

LF_MOE90_HD constexpr bool isAligned16Addr(uintptr_t addr) noexcept {
  return (addr & 15u) == 0u;
}

LF_MOE90_HD inline bool isAligned16Ptr(const void* p) noexcept {
  return isAligned16Addr(reinterpret_cast<uintptr_t>(p));
}

// Hopper BM policy: matches chooseBM80 for small-MoE (C=64) and large pages (BM=128),
// and promotes medium/Token-MoE pages (np >= 192 with C%64==0 && Hd%64==0) to BM=64 so
// WGMMA runs on both Pair MoE (512->256) and Token MoE (768->384) while remaining monotonic in np.
LF_MOE90_HD constexpr int chooseBmHopper(size_t np, int C, int Hd) noexcept {
  if (C == 64 && (Hd == 16 || Hd == 32)) return (np <= 1024u) ? 16 : 64;
  if (np > 3500u && (C % 128 == 0) && (Hd % 64 == 0)) return 128;
  if (np >= MIN_NP_FOR_BM64 && (C % 64 == 0) && (Hd % 64 == 0)) return 64;
  if (np <= 512u) return 16;
  if (np <= 1500u || (Hd % 64 != 0)) return 32;
  return 64;
}

LF_MOE90_HD constexpr int chooseSharedBmHopper(size_t np, int C, int Hd) noexcept {
  if (Hd % 64 != 0) return (np <= 512u) ? 16 : 32;
  if (np >= 8192u && (C % 128 == 0)) return 128;
  if (np >= MIN_NP_FOR_SHARED_BM64 && (C % 64 == 0)) return 64;
  if (np >= 1500u) return 32;
  return 16;
}

LF_MOE90_HD constexpr int chooseDownBnHopper(int bm, int N) noexcept {
  if (bm == 128) return (N > 0 && (N % 128) == 0) ? BN_DN_WIDE : 0;
  if (bm == 64) {
    if (N > 0 && (N % 128) == 0) return BN_DN_WIDE;
    if (N > 0 && (N % 64) == 0) return BN_DN_NARROW;
  }
  return 0;
}

LF_MOE90_HD constexpr bool eligibleUpShape(int bm, int N, int K, unsigned tiles) noexcept {
  if (bm != 64 && bm != 128) return false;
  if (N < 64 || (N % 64) != 0) return false;
  if (K < 64 || (K % 64) != 0) return false;
  if (tiles > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  if (static_cast<unsigned>(N / BN_UP) > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  return true;
}

LF_MOE90_HD constexpr bool eligibleDownShape(int bm, int N, int K, unsigned tiles) noexcept {
  const int bn = chooseDownBnHopper(bm, N);
  if (bn == 0) return false;
  if (K < 64 || (K % 64) != 0) return false;
  if (tiles > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  if (static_cast<unsigned>(N / bn) > static_cast<unsigned>(MAX_GRID_DIM)) return false;
  return true;
}

#undef LF_MOE90_HD

}  // namespace moe90
}  // namespace ofo
