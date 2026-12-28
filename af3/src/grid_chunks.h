#pragma once
#include <cstddef>

// alignedCap is a positive multiple of 16. Below 32 rows there is no full tile
// to borrow for a short tail: subtracting 16 would return zero and stall the loop.
inline std::size_t adaWideChunkRows(std::size_t left, std::size_t alignedCap) {
  if (left <= alignedCap) return left;
  return alignedCap >= 32 && left - alignedCap < 16 ? alignedCap - 16 : alignedCap;
}
