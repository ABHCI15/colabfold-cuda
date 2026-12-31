// Pure-CPU regression test for overflow and wrap handling in af2sp80::layout() (af2/src/af2_sp80.h).
// Build & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -DLF_AF2_SP80_NO_CUDA_HEADERS=1 -Iaf2/src af2/src/af2_sp80_layout_overflow_test.cpp -o /tmp/af2_sp80_layout_overflow_test && /tmp/af2_sp80_layout_overflow_test
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

#ifndef LF_AF2_SP80_NO_CUDA_HEADERS
#define LF_AF2_SP80_NO_CUDA_HEADERS 1
#endif
struct half { uint16_t bits = 0; };
struct __nv_bfloat16 { uint16_t bits = 0; };
using cudaStream_t = void*;

#include "af2_sp80.h"

namespace {

int failCount = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL af2_sp80_layout_overflow_test: %s\n", msg);
    ++failCount;
  }
}

bool isEmpty(const af2sp80::MetaLayout& m) {
  return m.sliceRows == 0 && m.offBlse == 0 && m.offBmean == 0 && m.offBpm == 0 &&
         m.offQblk == 0 && m.offQrad == 0 && m.offKblk == 0 && m.offKrad == 0 &&
         m.offBidx == 0 && m.totalBytes == 0;
}

bool offsetsValid(const af2sp80::MetaLayout& m) {
  return (m.offBlse & 15u) == 0 && (m.offBmean & 15u) == 0 && (m.offBpm & 15u) == 0 &&
         (m.offQblk & 15u) == 0 && (m.offQrad & 15u) == 0 && (m.offKblk & 15u) == 0 &&
         (m.offKrad & 15u) == 0 && (m.offBidx & 15u) == 0 && (m.totalBytes & 15u) == 0 &&
         m.offBlse < m.offBmean && m.offBmean < m.offBpm && m.offBpm < m.offQblk &&
         m.offQblk < m.offQrad && m.offQrad < m.offKblk && m.offKblk < m.offKrad &&
         m.offKrad < m.offBidx && m.offBidx < m.totalBytes;
}

}  // namespace

int main() {
  const size_t kSizeMax = std::numeric_limits<size_t>::max();

  // 1. Non-positive / zero arguments must return an empty MetaLayout.
  check(isEmpty(af2sp80::layout(0, 16, 4, 16)), "n == 0 returns empty");
  check(isEmpty(af2sp80::layout(-1, 16, 4, 16)), "n == -1 returns empty");
  check(isEmpty(af2sp80::layout(INT_MIN, 16, 4, 16)), "n == INT_MIN returns empty");
  check(isEmpty(af2sp80::layout(64, 0, 4, 16)), "rows == 0 returns empty");
  check(isEmpty(af2sp80::layout(64, 16, 0, 16)), "heads == 0 returns empty");
  check(isEmpty(af2sp80::layout(64, 16, INT_MIN, 16)), "heads == INT_MIN returns empty");
  check(isEmpty(af2sp80::layout(64, 16, 4, 0)), "nkKeep == 0 returns empty");
  check(isEmpty(af2sp80::layout(64, 16, 4, INT_MIN)), "nkKeep == INT_MIN returns empty");
  check(af2sp80::metaBytes(0, 16, 4, 16) == 0, "metaBytes(n == 0) == 0");

  // 2. Signed 32-bit int overflow in (n + QB - 1) and (n + BK - 1) for n > INT_MAX - 31.
  //    On 64-bit size_t with heads=1, rows=1, nkKeep=1, the exact layout fits without size_t overflow.
  if (sizeof(size_t) >= 8) {
    const af2sp80::MetaLayout mMax = af2sp80::layout(INT_MAX, 1, 1, 1);
    const size_t nqBlk = 67108864u;   // ceil(2147483647 / 32) = 2^26
    const size_t nkBlk = 268435456u;  // ceil(2147483647 / 8)  = 2^28
    const size_t biasBytes = nqBlk * nkBlk * sizeof(float);  // 2^56
    const size_t expectedTotal =
        3u * biasBytes +
        nqBlk * (size_t)af2sp80::D_HEAD * sizeof(float) +
        nqBlk * sizeof(float) +
        nkBlk * (size_t)af2sp80::D_HEAD * sizeof(float) +
        nkBlk * sizeof(float) +
        nqBlk * sizeof(int32_t);
    check(mMax.sliceRows == 1, "n == INT_MAX sliceRows == 1");
    check(mMax.offBlse == 0, "n == INT_MAX offBlse == 0");
    check(mMax.offBmean == biasBytes, "n == INT_MAX offBmean == 2^56");
    check(mMax.offBpm == 2u * biasBytes, "n == INT_MAX offBpm == 2 * 2^56");
    check(mMax.offQblk == 3u * biasBytes, "n == INT_MAX offQblk == 3 * 2^56");
    check(offsetsValid(mMax), "n == INT_MAX offsets strictly monotonic and 16-byte aligned");
    check(mMax.totalBytes == expectedTotal, "n == INT_MAX exact totalBytes");
    check(af2sp80::metaBytes(INT_MAX, 1, 1, 1) == expectedTotal, "metaBytes(INT_MAX) exact");

    // n == INT_MAX - 30 overflows (n + QB) only; n == INT_MAX - 6 overflows both (n + QB) and (n + BK).
    const af2sp80::MetaLayout mQ = af2sp80::layout(INT_MAX - 30, 1, 1, 1);
    const size_t nkBlkQ = 268435453u;  // ceil((2^31 - 31) / 8) = 2^28 - 3
    const size_t biasBytesQ = af2sp80::align16(nqBlk * nkBlkQ * sizeof(float));
    const size_t expectedTotalQ =
        3u * biasBytesQ +
        af2sp80::align16(nqBlk * (size_t)af2sp80::D_HEAD * sizeof(float)) +
        af2sp80::align16(nqBlk * sizeof(float)) +
        af2sp80::align16(nkBlkQ * (size_t)af2sp80::D_HEAD * sizeof(float)) +
        af2sp80::align16(nkBlkQ * sizeof(float)) +
        af2sp80::align16(nqBlk * sizeof(int32_t));
    const af2sp80::MetaLayout mK = af2sp80::layout(INT_MAX - 6, 1, 1, 1);
    check(offsetsValid(mQ) && mQ.totalBytes == expectedTotalQ, "n == INT_MAX - 30 exact layout");
    check(offsetsValid(mK) && mK.totalBytes == expectedTotal, "n == INT_MAX - 6 exact layout");
  }

  // 3. Unchecked size_t multiplication overflow in H * nqBlk * nkBlk * sizeof(float).
  //    For n == INT_MAX, heads == 256: 2^8 * 2^26 * 2^28 * 4 == 2^64 (wraps to 0 on 64-bit).
  check(isEmpty(af2sp80::layout(INT_MAX, 1, 256, 1)), "H*nqBlk*nkBlk*4 == 2^64 returns empty");
  check(af2sp80::metaBytes(INT_MAX, 1, 256, 1) == 0, "metaBytes on 2^64 mul wrap == 0");
  check(isEmpty(af2sp80::layout(INT_MAX, 256, INT_MAX, INT_MAX)), "all-max params return empty");

  // 4. Cumulative addition wrap (cur + bytes) across bias buffers without signed int overflow in (n + QB) - 1.
  //    n == INT_MAX - 32 satisfies n + QB == INT_MAX (no signed overflow), while 2 * or 3 * biasBytes wraps size_t.
  check(isEmpty(af2sp80::layout(INT_MAX - 32, 1, 256, 1)), "cur + offBmean wrap returns empty");
  check(isEmpty(af2sp80::layout(INT_MAX - 32, 1, 100, 1)), "cur + offBpm wrap returns empty");
  //    n == INT_MAX - 31 overflows (n + QB) before subtracting 1 on unpatched code.
  check(isEmpty(af2sp80::layout(INT_MAX - 31, 1, 256, 1)), "n == INT_MAX - 31 wrap returns empty");

  // 5. Late-buffer overflow in offBidx while offBlse..offKrad all fit in 64-bit size_t.
  //    n = 2^20 (nqBlk = 2^15, nkBlk = 2^17), rows = 256 (G = 32), heads = 2^26:
  //    3 * H * nqBlk * nkBlk * 4 = 3 * 2^60 < 2^64, while G * H * nqBlk * INT_MAX * 4 ~= 2^79 > 2^64.
  check(isEmpty(af2sp80::layout(1 << 20, 256, 1 << 26, INT_MAX)), "offBidx overflow returns empty");
  check(af2sp80::metaBytes(1 << 20, 256, 1 << 26, INT_MAX) == 0, "metaBytes on offBidx overflow == 0");

  // 6. Standard production shapes and rows == SIZE_MAX clamping remain unchanged.
  {
    const af2sp80::MetaLayout mTri = af2sp80::layout(4096, 4096, 4, 24);
    check(mTri.sliceRows == af2sp80::SLICE_ROWS, "L=4096 sliceRows == SLICE_ROWS");
    check(mTri.offBlse == 0, "L=4096 offBlse == 0");
    check(mTri.offQblk == 3u * 1048576u, "L=4096 offQblk == 3 MiB");
    check(mTri.totalBytes == 15532032u, "L=4096 TriAttn totalBytes == 15532032");
    check(offsetsValid(mTri), "L=4096 offsets valid");

    const af2sp80::MetaLayout mRowsMax = af2sp80::layout(4096, kSizeMax, 4, 24);
    check(mRowsMax.sliceRows == af2sp80::SLICE_ROWS, "rows == SIZE_MAX clamped to SLICE_ROWS");
    check(mRowsMax.totalBytes == 15532032u, "rows == SIZE_MAX totalBytes == 15532032");

    check(af2sp80::metaBytes(4096, 5120, 8, 24) == 31064064u, "L=4096 MSA RowAttn totalBytes == 31064064");

    const af2sp80::MetaLayout mMin = af2sp80::layout(1, 1, 1, 1);
    check(mMin.sliceRows == 1 && offsetsValid(mMin), "minimal valid (1,1,1,1) layout valid");
    check(mMin.totalBytes == 16u + 16u + 16u + 128u + 16u + 128u + 16u + 16u, "minimal valid totalBytes == 352");
  }

  if (failCount != 0) {
    std::fprintf(stderr, "FAILED %d check(s)\n", failCount);
    return 1;
  }
  std::puts("PASS af2_sp80_layout_overflow_test");
  return 0;
}
