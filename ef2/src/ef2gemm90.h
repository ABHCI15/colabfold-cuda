// Keep shape checks separate from launches. The caller packs weights only on a hit.
#pragma once
#include <cuda_fp16.h>

namespace ef2gemm90 {
bool useF16Qkv(int M, int K, int N);
void runF16Qkv(const half* x, const half* km, half* y, int M);
bool useF16Out(int M, int K, int N);
void runF16Out(const half* x, const half* km, half* y, int M);
void launchF16ZeroY192(const half* x, const half* km, half* y, int M, int N, int K);
void project(const half* x, const half* km, half* y, int M, int N, int K);
}  // namespace ef2gemm90
