#pragma once
// Shared host+device layout, bounds, chunk-alignment, mask-decoding, and
// coordinate helpers for Hopper D=64 H=4/H=8 SeerAttention + dynamic ticket
// scheduling (LF_FL64_SEER_H8). Included ONLY when LF_FL64_SEER_H8 != 0.

#include <cstddef>
#include <cstdint>
#ifndef LF_FL64_SP_DYN
#define LF_FL64_SP_DYN 1
#endif
#if LF_FL64_SP_DYN != 0 && LF_FL64_SP_DYN != 1
#error "LF_FL64_SP_DYN must be 0 or 1"
#endif

#ifdef __CUDACC__
#define LF_D64_HD __host__ __device__ __forceinline__
#else
#define LF_D64_HD inline
#endif

namespace seer_d64 {

static constexpr int MAX_N = 4096;
static constexpr int MAX_TILES = 64;
static constexpr int MAX_RG4 = 1024;
static constexpr int ROW_GROUP = 4;
static constexpr uint32_t DYN_SENTINEL = 0x7fffffffu;

LF_D64_HD constexpr bool headsValid(int heads) {
  return heads == 4 || heads == 8;
}

LF_D64_HD constexpr size_t bMaxElems(int heads) {
  if (heads <= 0) return 0u;
  constexpr size_t kTileArea = (size_t)MAX_TILES * (size_t)MAX_TILES;
  if ((size_t)heads > (~(size_t)0) / kTileArea) return 0u;
  return (size_t)heads * kTileArea;
}

LF_D64_HD constexpr size_t spBufBytes(int maxRg4, int heads) {
  if (maxRg4 <= 0 || heads <= 0) return 0u;
  constexpr size_t kHeader = 16u * sizeof(uint32_t);
  constexpr size_t kPerRgHead = (size_t)MAX_TILES * sizeof(uint64_t);
  constexpr size_t kMaxRgHeads = (~(size_t)0 - kHeader) / kPerRgHead;
  if ((size_t)maxRg4 > kMaxRgHeads / (size_t)heads) return 0u;
  return kHeader + (size_t)maxRg4 * (size_t)heads * kPerRgHead;
}

inline constexpr bool h8Enabled() { return true; }
inline constexpr bool dynTicketEnabled() { return LF_FL64_SP_DYN != 0; }

// The counter is consumed only together with this mask. Give both the
// lifetime of the same allocation, including capture and failed jobs.
LF_D64_HD constexpr size_t ticketOffset(int maxRg4, int heads) {
  const size_t bMax = bMaxElems(heads);
  const size_t spBytes = spBufBytes(maxRg4, heads);
  if (bMax == 0u || spBytes == 0u) return 0u;
  if (bMax > (~(size_t)0) / sizeof(float)) return 0u;
  const size_t bMaxBytes = bMax * sizeof(float);
  if (bMaxBytes > (~(size_t)0) - spBytes) return 0u;
  return bMaxBytes + spBytes;
}
LF_D64_HD constexpr size_t metaTotalBytes(int maxRg4, int heads) {
  const size_t off = ticketOffset(maxRg4, heads);
  if (off == 0u) return 0u;
  constexpr size_t kDynBytes = LF_FL64_SP_DYN ? sizeof(uint32_t) : 0u;
  if (kDynBytes != 0u && off > (~(size_t)0) - kDynBytes) return 0u;
  return off + kDynBytes;
}

// Align chunk budget R strictly DOWN to selector row group (4 rows).
// Never raises R above the memory budget; leaves R unchanged when R >= n
// (whole-plane) or R < ROW_GROUP (caller skips sparse cleanly).
LF_D64_HD constexpr size_t alignChunkRowsDown(size_t R, int n) {
  return (n > 0 && R < (size_t)n && R >= (size_t)ROW_GROUP)
             ? (R - (R % (size_t)ROW_GROUP))
             : R;
}

// Align keep64 intermediate chunk size strictly DOWN to a multiple of 4 rows.
LF_D64_HD constexpr size_t alignKeep64Take(size_t take) {
  return take & ~(size_t)(ROW_GROUP - 1);
}

LF_D64_HD constexpr bool chunkArgsValid(int n, int rows, int chunkRow0, int stride,
                                        int heads, int minN, int maxRg4, int maxH,
                                        bool biasReady, bool qk32) {
  if (!headsValid(heads) || heads > maxH) return false;
  if (qk32 && heads != 4) return false;
  if (n < 1 || n < minN || n > MAX_N || stride < n || ((n + 63) / 64) < 4) return false;
  if (rows < ROW_GROUP || rows > n || chunkRow0 < 0 ||
      (chunkRow0 & (ROW_GROUP - 1)) != 0 || chunkRow0 > n - rows) return false;
  if (chunkRow0 != 0 && !biasReady) return false;
  const int rg4 = (rows + 3) / 4;
  if (rg4 < 1 || rg4 > maxRg4 || rg4 > MAX_RG4) return false;
  return true;
}

LF_D64_HD constexpr size_t bMaxIndex(int h, int qt, int kt) {
  return ((size_t)h * (size_t)MAX_TILES + (size_t)qt) * (size_t)MAX_TILES + (size_t)kt;
}

LF_D64_HD constexpr size_t meanMaskSlot(uint32_t g, int h, int heads, int qt) {
  return (((size_t)g * (size_t)heads + (size_t)h) << 6) + (size_t)qt;
}

LF_D64_HD constexpr size_t jointMaskSlot(uint32_t g, int h, int heads, uint32_t sub, uint32_t qi) {
  return (((size_t)g * (size_t)heads + (size_t)h) << 6) + ((size_t)sub << 5) + (size_t)qi;
}

LF_D64_HD constexpr size_t pack8MaskSlot(uint32_t g4, int h, int heads, uint32_t slot) {
  return (((size_t)g4 * (size_t)heads + (size_t)h) << 6) + (size_t)slot;
}

LF_D64_HD int popc64(uint64_t x) {
#ifdef __CUDA_ARCH__
  return __popcll(x);
#else
  return __builtin_popcountll(x);
#endif
}

LF_D64_HD uint64_t fullMaskForTiles(int tiles) {
  return (tiles <= 0) ? 0ull : (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
}

// Exact item-mask decoder shared between stream64x2x2K<..., SPARSE=true> and host tests.
// Fails closed to fullMaskForTiles(tiles) on any header, head-count, chunk, or bounds mismatch.
LF_D64_HD uint64_t decodeItemMask(const uint32_t* buf, int n, int rows, int heads,
                                  int tiles, int qt, int q0, int row0, int h, int kind,
                                  bool allowJoint) {
  const uint64_t fullM = fullMaskForTiles(tiles);
  if (!buf || !headsValid(heads) || n < 1 || rows < 1 || rows > n ||
      tiles < 1 || tiles > MAX_TILES || qt < 1 || qt > tiles || q0 < 0) {
    return fullM;
  }
  const int qt0 = q0 >> 6;
  if ((unsigned)row0 >= (unsigned)rows || (unsigned)h >= (unsigned)heads ||
      (unsigned)qt0 >= (unsigned)tiles ||
      (buf[0] != 3u && !(allowJoint && buf[0] == 5u)) ||
      buf[2] != (uint32_t)tiles || buf[3] != (uint32_t)heads ||
      buf[4] > (uint32_t)n || (uint64_t)buf[4] + (uint64_t)rows > (uint64_t)n ||
      (buf[5] == 0u ? (rows != n || buf[4] != 0u) : (buf[5] != (uint32_t)rows))) {
    return fullM;
  }
  const uint32_t g = (uint32_t)(row0 >> 2);
  const uint64_t* m64 = reinterpret_cast<const uint64_t*>(buf + 16);
  if (allowJoint && buf[0] == 5u) {
    const uint32_t sub = (uint32_t)((row0 >> 1) & 1);
    const uint32_t qi = (uint32_t)(qt0 >> 1);
    uint64_t m = m64[jointMaskSlot(g, h, heads, sub, qi)];
    m &= fullM;
    if ((n & 63) != 0) m |= (1ull << (tiles - 1));
    if (popc64(m) < 3) m = (m | 7ull) & fullM;
    return m;
  }
  const uint32_t spDiag = buf[1];
  const uint64_t* base = m64 + meanMaskSlot(g, h, heads, qt0);
  uint64_t m = base[0];
  if (kind > 1 && qt0 + 1 < qt && qt0 + 1 < tiles) m |= base[1];
  if (spDiag & 2u) {
    const int chunkRow0 = (int)buf[4];
    const int rt = (chunkRow0 + row0) >> 6;
    if (rt >= 0 && rt < tiles) m |= (1ull << rt);
    if (spDiag & 8u) {
      if (rt > 0 && rt - 1 < tiles) m |= (1ull << (rt - 1));
      if (rt + 1 >= 0 && rt + 1 < tiles) m |= (1ull << (rt + 1));
    }
    const int rowEnd = (rows - row0 > 2) ? (row0 + 2) : rows;
    const int rtLast = (chunkRow0 + rowEnd - 1) >> 6;
    if (rtLast >= 0 && rtLast < tiles) m |= (1ull << rtLast);
    if ((spDiag & 8u) && rtLast + 1 >= 0 && rtLast + 1 < tiles) m |= (1ull << (rtLast + 1));
  }
  m &= fullM;
  if ((n & 63) != 0) m |= (1ull << (tiles - 1));
  if (popc64(m) < 3) m = (m | 7ull) & fullM;
  return m;
}

LF_D64_HD uint64_t decodePack8ItemMask(const uint32_t* buf, int n, int rows, int heads,
                                       int tiles, int q0, int row0, int h, int kind,
                                       bool pairMode) {
  const uint64_t fullM = fullMaskForTiles(tiles);
  if (!buf || !headsValid(heads) || n < 1 || rows < 1 || rows > n ||
      tiles < 1 || tiles > MAX_TILES ||
      (unsigned)row0 >= (unsigned)rows || (unsigned)h >= (unsigned)heads ||
      buf[0] != 6u || buf[2] != (uint32_t)tiles || buf[3] != (uint32_t)heads ||
      buf[4] != 0u || buf[5] != (uint32_t)rows) {
    return fullM;
  }
  const uint32_t g4 = (uint32_t)(row0 >> 2);
  uint32_t slot = 32u;
  if (!(pairMode && kind == 2)) {
    if (q0 < 0) return fullM;
    const uint32_t qSlot = (uint32_t)(q0 >> 8);
    if (qSlot >= 16u) return fullM;
    slot = (((uint32_t)((row0 >> 1) & 1)) << 4) | qSlot;
  }
  const uint64_t* m64 = reinterpret_cast<const uint64_t*>(buf + 16);
  uint64_t m = m64[pack8MaskSlot(g4, h, heads, slot)];
  m &= fullM;
  if ((n & 63) != 0) m |= (1ull << (tiles - 1));
  if (popc64(m) < 3) m = (m | 7ull) & fullM;
  return m;
}

// Exact flat-item -> (q0, row0, h, kind) bijection used by stream64x2x2K.
LF_D64_HD bool itemCoords(int item, int total, int nq, int heads, int qt, bool rot,
                          int& q0, int& row0, int& h, int& kind) {
  if (item < 0 || total <= 0 || item >= total || nq <= 0 || heads <= 0 || qt <= 0) {
    return false;
  }
  const int grp = item / nq;
  const int sg = grp / heads;
  if (sg > 0x3fffffff) return false;
  const int lh = grp - sg * heads;
  int qi = item - grp * nq;
  if (rot) qi = (int)(((int64_t)qi + (int64_t)sg) % (int64_t)nq);
  if (qi > 0x00ffffff) return false;
  const int64_t rem = (int64_t)qt - 2ll * (int64_t)qi;
  if (rem <= 0) return false;
  h = lh;
  row0 = 2 * sg;
  q0 = 2 * qi * 64;
  kind = (rem < 2) ? (int)rem : 2;
  return true;
}

}  // namespace seer_d64

#undef LF_D64_HD
