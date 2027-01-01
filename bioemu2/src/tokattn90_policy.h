// Pure C++17 layout, alignment, swizzle, and dispatch policy for BioEmu-2 exact dense sm_90a
// token attention (H=16, D=48). Zero CUDA header dependencies so host unit tests compile directly.
#pragma once
#include <cstddef>
#include <cstdint>

namespace be2_tok90 {

constexpr int HD = 48;
constexpr int BQ = 64;
constexpr int BK = 64;
constexpr int HEADS = 16;

constexpr int BIAS_B = BQ * BK * 2;        // 8,192 B (64x64 f16, SW128, 1024B-aligned)
constexpr int KV_B = BK * HD * 2;          // 6,144 B (TMA payload for {48,64,1} and Q/G/Ys)
constexpr int KV_B128 = BK * 64 * 2;       // 8,192 B (SMEM footprint for {48,64,1} SW128, 1024B-aligned)
constexpr int HOPPER_MAX_SMEM = 232448;    // 227 KiB opt-in SMEM per SM on H100/H200/GH200

struct LayR1 {
  static constexpr int R = 1;
  static constexpr int NST = 4;
  static constexpr int MB = 2;
  static constexpr int STAGE = BIAS_B + 2 * KV_B128;        // 24,576 B (24 KiB)
  static constexpr int QGS = NST * STAGE;                   // 98,304 B
  static constexpr int BARS = QGS + KV_B;                   // 104,448 B
  static constexpr int BYTES = BARS + 256;                  // 104,704 B
  static constexpr int THREADS = 160;                       // 1 consumer WG + 1 producer warp
};
static_assert((LayR1::STAGE & 1023) == 0, "LayR1 stage must be 1024B-aligned for SW128");
static_assert(LayR1::BYTES * LayR1::MB <= HOPPER_MAX_SMEM, "LayR1 MB=2 SMEM budget");

struct LayR2 {
  static constexpr int R = 2;
  static constexpr int NST = 3;
  static constexpr int MB = 2;
  static constexpr int THREADS = 384;                       // 2 consumer WGs + 1 producer WG
  static constexpr int STATIC_REGS = (65536 / (THREADS * MB)) & ~7;  // 80 regs/thr CTA pool
  static constexpr int PROD_REGS = 24;
  static constexpr int CONS_REGS = 104;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B128;    // 32,768 B (32 KiB)
  static constexpr int QGS = NST * STAGE;                   // 98,304 B
  static constexpr int BARS = QGS + R * KV_B;               // 110,592 B
  static constexpr int BYTES = BARS + 256;                  // 110,848 B
};
static_assert((LayR2::STAGE & 1023) == 0, "LayR2 stage must be 1024B-aligned for SW128");
static_assert(LayR2::BYTES * LayR2::MB <= HOPPER_MAX_SMEM, "LayR2 MB=2 SMEM budget");
static_assert(128 * LayR2::PROD_REGS + 256 * LayR2::CONS_REGS <= LayR2::THREADS * LayR2::STATIC_REGS,
              "LayR2 setmaxnreg must fit inside __launch_bounds__(384, 2) CTA register pool");
static_assert((128 * LayR2::PROD_REGS + 256 * LayR2::CONS_REGS) * LayR2::MB <= 65536,
              "LayR2 MB=2 SM register budget");
static_assert((32 * LayR2::PROD_REGS + 64 * LayR2::CONS_REGS) * LayR2::MB <= 16384,
              "LayR2 MB=2 per-SMSP register budget");

// 16-byte aligned row stride (in half elements) for TMA SW128 bias16 [H, T, stride].
inline constexpr int bias16Stride(int T) {
  return (T > 0) ? ((T + 7) & ~7) : 0;
}

// Check whether [layers, H, T, stride] FP16 bias fits inside d.z [T*T, C] FP32 (LF_BE2_LONG_TBIAS).
inline constexpr bool fitsLongTbias16(int T, int H, int layers, int C) {
  if (T <= 0 || H <= 0 || layers <= 0 || C <= 0) return false;
  const size_t stride = (size_t)bias16Stride(T);
  const size_t biasBytes = (size_t)layers * (size_t)H * (size_t)T * stride * 2u;
  const size_t zBytes = (size_t)T * (size_t)T * (size_t)C * 4u;
  return biasBytes <= zBytes;
}

// Deterministic form selection: 1 = R1 (BQ=64, NST=4, MB=2), 2 = R2 (BQ=128, NST=3, MB=2).
// R2 requires at least 2 query tiles and enough CTAs to fill >= 1 CTA/SM so sharing K/V never under-fills.
inline constexpr int selectForm(int T, int H, int S, int sms, int formOverride = 0) {
  if (formOverride == 1 || formOverride == 2) return formOverride;
  if (T <= 0 || H <= 0 || S <= 0) return 1;
  const int qt = (T + BQ - 1) / BQ;
  if (qt < 2) return 1;
  const int qgn2 = (qt + 1) / 2;
  const size_t ctasR2 = (size_t)S * (size_t)qgn2 * (size_t)H;
  const size_t minCtas = (sms > 0) ? (size_t)sms : (size_t)132;
  return (ctasR2 >= minCtas) ? 2 : 1;
}

#ifdef __CUDACC__
#define BE2_TOK90_HD __host__ __device__
#else
#define BE2_TOK90_HD
#endif

// Bank-conflict-free XOR column swizzle for epilogue Ys[16, 48] half staging.
BE2_TOK90_HD inline constexpr int epilogueSwizzleCol(int col, int row) {
  return col ^ ((row & 4) << 1);
}

// SW128 byte offset for ldmatrix.m8n8.x4 on a 64x64 f16 bias tile.
BE2_TOK90_HD inline constexpr uint32_t biasSwizzleByteOffset(int brow, int nb, int bkb) {
  return (uint32_t)(brow * 128 + (((nb + bkb) ^ (brow & 7)) << 4));
}

#undef BE2_TOK90_HD

}  // namespace be2_tok90
