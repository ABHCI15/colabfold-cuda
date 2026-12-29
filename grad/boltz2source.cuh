// Boltz-2's own parameters behind the port's (grad/make_boltz2_map.py has why): the parameters train-of3 --source
// steps are Boltz-2's 5,035 tensors, by their Boltz names; the port's tensors - what the training graph
// reads - are a function of them, rebuilt after every step, and the port's gradients are carried back through it.
//
// The function, per element of a port tensor: a constant, k * m[a] (a copy of one Boltz element, k 1, -1 or 0.5),
// or k * m[a] * m[b] (a LayerNorm scale folded into a projection). It is the converter's map (bundle tensor ->
// Boltz-2, written by make_boltz2_map.py) composed here with the port's weight walk (port tensor -> bundle tensor,
// cpp/featurise/af3_weights.h: a slice, zeros, literals, or strided views and products of bundle tensors), and stored
// as 2D runs: a block of rows of consecutive port elements whose sources step by constant strides (a transposed
// matrix is one run).
//
// At load: every source element is set from the port's own values through the copies (m[a] = port / k; several port
// elements naming one source - a tied tensor - must agree), the rest from the map's carried values (the folded
// factors, the softmax-invariant LayerNorm offsets, the B-factor head); then the sources are gathered back and must
// reproduce every port tensor (copies and constants to the bit, products to their rounding).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace grad {

struct SourceRun {                      // rows x cols port elements from pw (+ r * pRow + c), their sources at
  real *pw, *pg;                        // a0 + r * aRow + c * aCol (and b likewise)
  unsigned rows, cols; long long pRow;
  long long a0, aRow, aCol, b0, bRow, bCol;
  real k; int kind;                     // 0 the constant k, 1 k * m[a], 2 k * m[a] * m[b]
};

enum : uint32_t {
  SR_1D       = 1u << 0,   // flattened 1D indexing: pOff = e, a = a0 + e * aCol, b = b0 + e * bCol
  SR_POW2     = 1u << 1,   // cols is a power of two (shift in bits 16..23)
  SR_VEC4     = 1u << 2,   // float32 1D contiguous (aCol == 1, kind 0 or 1, 16-byte aligned, count % 4 == 0)
  SR_UNIQ_A   = 1u << 3,   // every a in this run has global refcount 1 (plain store in scatter, no atomic)
  SR_UNIQ_B   = 1u << 4,   // every b in this run has global refcount 1
  SR_B_COL    = 1u << 5,   // kind == 2 with bRow == 0 && bCol == 1 (scale along c)
  SR_B_ROW    = 1u << 6    // kind == 2 with bRow == 1 && bCol == 0 (scale along r)
};

struct SourceTransTile {
  uint32_t runIdx, r0, c0, flags;
  uint32_t portIdx;
  size_t pOff;
};
struct SourceSlice {
  uint32_t runIdx, e0, count, flags;
  uint32_t portIdx;
  size_t pOff;
};
struct SourcePackBlock {
  uint32_t first, nSlices, total;
};

struct SourceScatterCtx {
  real* mg;                               // default contiguous gradient slab
  real* const* paramG;                    // non-null only when any source Param::g was frozen/redirected
  const size_t* paramOff;                 // each source's 64-aligned slab offset
  const int* chunkParam;                  // [total / 64] -> source Param index
  real* const* portG;                     // non-null only when any port Param::g changed since init
  unsigned long long* fxBuf;              // non-null when DETERMINISTIC && sharedChunks > 0
  const int* chunkFxOff;                  // [total / 64] -> compact offset in fxBuf (or -1)
};

__device__ __forceinline__ const real* sourcePortGrad(const SourceRun& R, uint32_t portIdx, size_t pOff,
                                                      const SourceScatterCtx& ctx) {
  if (!ctx.portG) return R.pg;
  const real* base = ctx.portG[portIdx];
  return base ? base + pOff : nullptr;
}

__device__ __forceinline__ void sourceWriteGrad(long long idx, real val, bool unique, const SourceScatterCtx& ctx) {
  real* dst = ctx.mg + idx;
  if (ctx.paramG) {
    const int p = ctx.chunkParam[idx >> 6];
    real* pg = ctx.paramG[p];
    if (!pg) return;
    dst = pg + ((size_t)idx - ctx.paramOff[p]);
  }
  if (unique) {
    *dst = val;
    return;
  }
  if (ctx.fxBuf) {
    const int fo = ctx.chunkFxOff[idx >> 6];
    if (fo >= 0) {
      atomicAdd(ctx.fxBuf + (size_t)fo + (idx & 63), (unsigned long long)__double2ll_rn((double)val * FIXED_GRAD));
      return;
    }
  }
  atomicAdd(dst, val);
}

// 32 x 32 shared-memory tiled transpose gather: mw[a0 + r + c * aCol] coalesced on load, pw[r * pRow + c] coalesced on store
__global__ void sourceGatherTransK(const SourceRun* __restrict__ runs, const SourceTransTile* __restrict__ tiles,
                                   const real* __restrict__ mw) {
  __shared__ real sh[32][33];
  const SourceTransTile T = tiles[blockIdx.x];
  const SourceRun R = runs[T.runIdx];
  const uint32_t nr = min(32u, R.rows - T.r0), nc = min(32u, R.cols - T.c0);
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  if (tx < nr) {
    const long long r = (long long)(T.r0 + tx);
    for (uint32_t dc = ty; dc < nc; dc += 8) {
      const long long c = (long long)(T.c0 + dc);
      sh[dc][tx] = mw[R.a0 + r + c * R.aCol];
    }
  }
  __syncthreads();
  if (tx < nc) {
    const long long c = (long long)(T.c0 + tx);
    const real mbCol = (R.kind == 2 && (T.flags & SR_B_COL)) ? mw[R.b0 + c] : (real)1;
    for (uint32_t dr = ty; dr < nr; dr += 8) {
      const long long r = (long long)(T.r0 + dr);
      real v;
      if (R.kind == 1) v = R.k * sh[tx][dr];
      else {
        const real mb = (T.flags & SR_B_COL) ? mbCol : mw[R.b0 + r];
        v = R.k * (sh[tx][dr] * mb);
      }
      R.pw[r * R.pRow + c] = v;
    }
  }
}

// 32 x 32 shared-memory tiled transpose scatter: pg[r * pRow + c] coalesced on load, mg[a0 + r + c * aCol] coalesced on store,
// and folded LayerNorm scale gradients (kind == 2) reduced across rows/columns before a single atomic per tile
__global__ void sourceScatterTransK(const SourceRun* __restrict__ runs, const SourceTransTile* __restrict__ tiles,
                                    const real* __restrict__ mw, SourceScatterCtx ctx) {
  __shared__ real sh[32][33];
  __shared__ real shRed[8][33];
  const SourceTransTile T = tiles[blockIdx.x];
  const SourceRun R = runs[T.runIdx];
  const real* pg = sourcePortGrad(R, T.portIdx, T.pOff, ctx);
  if (!pg) return;
  const uint32_t nr = min(32u, R.rows - T.r0), nc = min(32u, R.cols - T.c0);
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  if (tx < nc) {
    const long long c = (long long)(T.c0 + tx);
    for (uint32_t dr = ty; dr < nr; dr += 8) {
      const long long r = (long long)(T.r0 + dr);
      sh[tx][dr] = R.k * pg[r * R.pRow + c];
    }
  }
  __syncthreads();
  const bool uniqA = (T.flags & SR_UNIQ_A) != 0;
  const bool uniqB = (T.flags & SR_UNIQ_B) != 0 && R.rows <= 32 && R.cols <= 32;
  if (R.kind == 1) {
    if (tx < nr) {
      const long long r = (long long)(T.r0 + tx);
      for (uint32_t dc = ty; dc < nc; dc += 8) {
        const long long c = (long long)(T.c0 + dc);
        sourceWriteGrad(R.a0 + r + c * R.aCol, sh[dc][tx], uniqA, ctx);
      }
    }
    return;
  }
  if (T.flags & SR_B_ROW) {
    const long long r = (long long)(T.r0 + tx);
    const real mb = tx < nr ? mw[R.b0 + r] : (real)0;
    real accB = 0;
    if (tx < nr) {
      for (uint32_t dc = ty; dc < nc; dc += 8) {
        const long long c = (long long)(T.c0 + dc);
        const long long a = R.a0 + r + c * R.aCol;
        const real g = sh[dc][tx], ma = mw[a];
        sourceWriteGrad(a, g * mb, uniqA, ctx);
        accB += g * ma;
      }
    }
    shRed[ty][tx] = accB;
    __syncthreads();
    if (ty == 0 && tx < nr) {
      for (int k = 1; k < 8; ++k) accB += shRed[k][tx];
      sourceWriteGrad(R.b0 + r, accB, uniqB, ctx);
    }
  } else {
    const long long r = (long long)(T.r0 + tx);
    for (uint32_t dc = ty; dc < nc; dc += 8) {
      const long long c = (long long)(T.c0 + dc);
      const real mb = mw[R.b0 + c];
      real prodB = 0;
      if (tx < nr) {
        const long long a = R.a0 + r + c * R.aCol;
        const real g = sh[dc][tx], ma = mw[a];
        sourceWriteGrad(a, g * mb, uniqA, ctx);
        prodB = g * ma;
      }
      for (int o = 16; o; o >>= 1) prodB += __shfl_xor_sync(~0u, prodB, o);
      if (tx == 0) sourceWriteGrad(R.b0 + c, prodB, uniqB, ctx);
    }
  }
}

__device__ __forceinline__ void sourceCoord(uint32_t e, uint32_t cols, uint32_t flags, uint32_t& r, uint32_t& c) {
  if (flags & SR_1D) { r = 0; c = e; return; }
  if (flags & SR_POW2) {
    const uint32_t sh = (flags >> 16) & 31u;
    r = e >> sh; c = e & (cols - 1u);
    return;
  }
  r = e / cols; c = e - r * cols;
}

__global__ void sourceGatherPackedK(const SourceRun* __restrict__ runs, const SourceSlice* __restrict__ slices,
                                    const SourcePackBlock* __restrict__ pblocks, const real* __restrict__ mw) {
  __shared__ uint32_t shEnd[33];
  const SourcePackBlock B = pblocks[blockIdx.x];
  if (B.nSlices == 1) {
    const SourceSlice S = slices[B.first];
    const SourceRun R = runs[S.runIdx];
#ifndef GRAD_F64
    if (S.flags & SR_VEC4) {
      float4* dst = reinterpret_cast<float4*>(R.pw + S.e0);
      const uint32_t n4 = S.count >> 2;
      if (R.kind == 0) {
        const float kv = R.k;
        const float4 v4 = make_float4(kv, kv, kv, kv);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = v4;
      } else {
        const float4* src = reinterpret_cast<const float4*>(mw + R.a0 + S.e0);
        const float kv = R.k;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
          const float4 u = src[i];
          dst[i] = make_float4(kv * u.x, kv * u.y, kv * u.z, kv * u.w);
        }
      }
      return;
    }
#endif
    for (uint32_t t = threadIdx.x; t < S.count; t += blockDim.x) {
      uint32_t r, c;
      sourceCoord(S.e0 + t, R.cols, S.flags, r, c);
      real v = R.k;
      if (R.kind >= 1) {
        const long long a = R.a0 + (long long)r * R.aRow + (long long)c * R.aCol;
        if (R.kind == 1) v = R.k * mw[a];
        else v = R.k * (mw[a] * mw[R.b0 + (long long)r * R.bRow + (long long)c * R.bCol]);
      }
      R.pw[(long long)r * R.pRow + c] = v;
    }
    return;
  }
  if (threadIdx.x == 0) {
    uint32_t acc = 0;
    shEnd[0] = 0;
    for (uint32_t i = 0; i < B.nSlices; ++i) { acc += slices[B.first + i].count; shEnd[i + 1] = acc; }
  }
  __syncthreads();
  for (uint32_t t = threadIdx.x; t < B.total; t += blockDim.x) {
    uint32_t lo = 0, hi = B.nSlices;
    while (lo + 1 < hi) {
      const uint32_t mid = (lo + hi) >> 1;
      if (shEnd[mid] <= t) lo = mid; else hi = mid;
    }
    const SourceSlice S = slices[B.first + lo];
    const SourceRun R = runs[S.runIdx];
    uint32_t r, c;
    sourceCoord(S.e0 + (t - shEnd[lo]), R.cols, S.flags, r, c);
    real v = R.k;
    if (R.kind >= 1) {
      const long long a = R.a0 + (long long)r * R.aRow + (long long)c * R.aCol;
      if (R.kind == 1) v = R.k * mw[a];
      else v = R.k * (mw[a] * mw[R.b0 + (long long)r * R.bRow + (long long)c * R.bCol]);
    }
    R.pw[(long long)r * R.pRow + c] = v;
  }
}

__global__ void sourceScatterPackedK(const SourceRun* __restrict__ runs, const SourceSlice* __restrict__ slices,
                                     const SourcePackBlock* __restrict__ pblocks, const real* __restrict__ mw,
                                     SourceScatterCtx ctx) {
  __shared__ uint32_t shEnd[33];
  const SourcePackBlock B = pblocks[blockIdx.x];
  if (B.nSlices == 1) {
    const SourceSlice S = slices[B.first];
    const SourceRun R = runs[S.runIdx];
    const real* pg = sourcePortGrad(R, S.portIdx, S.pOff, ctx);
    if (!pg) return;
#ifndef GRAD_F64
    if ((S.flags & SR_VEC4) && (S.flags & SR_UNIQ_A) && !ctx.paramG &&
        (((uintptr_t)(pg + S.e0) | (uintptr_t)(ctx.mg + R.a0 + S.e0)) & 15u) == 0) {
      const float4* src = reinterpret_cast<const float4*>(pg + S.e0);
      float4* dst = reinterpret_cast<float4*>(ctx.mg + R.a0 + S.e0);
      const float kv = R.k;
      const uint32_t n4 = S.count >> 2;
      for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 u = src[i];
        dst[i] = make_float4(kv * u.x, kv * u.y, kv * u.z, kv * u.w);
      }
      return;
    }
#endif
    const bool uniqA = (S.flags & SR_UNIQ_A) != 0, uniqB = (S.flags & SR_UNIQ_B) != 0;
    for (uint32_t t = threadIdx.x; t < S.count; t += blockDim.x) {
      uint32_t r, c;
      sourceCoord(S.e0 + t, R.cols, S.flags, r, c);
      const real g = R.k * pg[(long long)r * R.pRow + c];
      const long long a = R.a0 + (long long)r * R.aRow + (long long)c * R.aCol;
      if (R.kind == 1) { sourceWriteGrad(a, g, uniqA, ctx); continue; }
      const long long b = R.b0 + (long long)r * R.bRow + (long long)c * R.bCol;
      sourceWriteGrad(a, g * mw[b], uniqA, ctx);
      sourceWriteGrad(b, g * mw[a], uniqB, ctx);
    }
    return;
  }
  if (threadIdx.x == 0) {
    uint32_t acc = 0;
    shEnd[0] = 0;
    for (uint32_t i = 0; i < B.nSlices; ++i) { acc += slices[B.first + i].count; shEnd[i + 1] = acc; }
  }
  __syncthreads();
  for (uint32_t t = threadIdx.x; t < B.total; t += blockDim.x) {
    uint32_t lo = 0, hi = B.nSlices;
    while (lo + 1 < hi) {
      const uint32_t mid = (lo + hi) >> 1;
      if (shEnd[mid] <= t) lo = mid; else hi = mid;
    }
    const SourceSlice S = slices[B.first + lo];
    const SourceRun R = runs[S.runIdx];
    const real* pg = sourcePortGrad(R, S.portIdx, S.pOff, ctx);
    if (!pg) continue;
    uint32_t r, c;
    sourceCoord(S.e0 + (t - shEnd[lo]), R.cols, S.flags, r, c);
    const real g = R.k * pg[(long long)r * R.pRow + c];
    const long long a = R.a0 + (long long)r * R.aRow + (long long)c * R.aCol;
    const bool uniqA = (S.flags & SR_UNIQ_A) != 0, uniqB = (S.flags & SR_UNIQ_B) != 0;
    if (R.kind == 1) { sourceWriteGrad(a, g, uniqA, ctx); continue; }
    const long long b = R.b0 + (long long)r * R.bRow + (long long)c * R.bCol;
    sourceWriteGrad(a, g * mw[b], uniqA, ctx);
    sourceWriteGrad(b, g * mw[a], uniqB, ctx);
  }
}

__global__ void sourceZeroActiveParamsK(real* const* __restrict__ paramG, const size_t* __restrict__ paramN, int nm) {
  const int p = blockIdx.y;
  if (p >= nm) return;
  real* dst = paramG[p];
  if (!dst) return;
  const size_t n = paramN[p];
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = 0;
}

__global__ void sourceFinishChunkFxK(const int* __restrict__ chunks, const unsigned long long* __restrict__ fxBuf,
                                     SourceScatterCtx ctx, size_t total) {
  const int c = chunks[blockIdx.x];
  const size_t idx = (size_t)c * 64 + threadIdx.x;
  if (idx >= total) return;
  const unsigned long long fv = fxBuf[(size_t)blockIdx.x * 64 + threadIdx.x];
  if (!fv) return;
  real* dst = ctx.mg + idx;
  if (ctx.paramG) {
    const int p = ctx.chunkParam[c];
    real* pg = ctx.paramG[p];
    if (!pg) return;
    dst = pg + (idx - ctx.paramOff[p]);
  }
  *dst += (real)((double)(long long)fv / FIXED_GRAD);
}

__global__ void sourceFillNanK(real* w, size_t n) {
  const real v = (real)NAN;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) w[i] = v;
}

__global__ void sourceFromPortK(const SourceRun* runs, real* mw) {
  const SourceRun R = runs[blockIdx.x];
  if (R.kind != 1 || R.k == 0) return;
  const uint32_t n = R.rows * R.cols;
  for (uint32_t e = threadIdx.x; e < n; e += blockDim.x) {
    const uint32_t r = e / R.cols, c = e - r * R.cols;
    mw[R.a0 + (long long)r * R.aRow + (long long)c * R.aCol] = R.pw[(long long)r * R.pRow + c] / R.k;
  }
}
// the sources gathered against the port's values: mismatches (copies and constants bitwise, products to 2 ulp)
__global__ void sourceCheckK(const SourceRun* runs, const real* mw, unsigned long long* bad, double* worst) {
  const SourceRun R = runs[blockIdx.x];
  const uint32_t n = R.rows * R.cols;
  for (uint32_t e = threadIdx.x; e < n; e += blockDim.x) {
    const uint32_t r = e / R.cols, c = e - r * R.cols;
    const long long a = R.a0 + (long long)r * R.aRow + (long long)c * R.aCol, b = R.b0 + (long long)r * R.bRow + (long long)c * R.bCol;
    real v = R.kind == 0 ? R.k : R.kind == 1 ? R.k * mw[a] : R.k * (mw[a] * mw[b]);
    const real p = R.pw[(long long)r * R.pRow + c];
    const double d = fabs((double)v - (double)p);
    const bool ok = R.kind == 2 ? d <= 2.5e-7 * fabs((double)p) : (v == p);
    if (!ok || isnan((double)v)) { atomicAdd(bad, 1ull); atomicMax((unsigned long long*)worst, __double_as_longlong(d)); }
  }
}
__global__ void nanCountK(const real* w, size_t n, unsigned long long* bad) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (isnan((double)w[i])) atomicAdd(bad, 1ull);
}
__global__ void nanCountSlabsK(const real* __restrict__ w, const size_t* __restrict__ off, const size_t* __restrict__ len,
                               const int* __restrict__ chunkParam, size_t total, unsigned long long* bad) {
  unsigned long long local = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
    const int p = chunkParam[i >> 6];
    if (p >= 0 && i - off[p] < len[p] && isnan((double)w[i])) ++local;
  }
  for (int o = 16; o; o >>= 1) local += __shfl_xor_sync(~0u, local, o);
  if ((threadIdx.x & 31) == 0 && local) atomicAdd(bad, local);
}

struct Boltz2Source {
  std::vector<std::string> names;       // the sources, Boltz-2's keys
  std::vector<Param> params; Params ps; // the optimiser's parameters (w and g in the two slabs below)
  real *w = nullptr, *g = nullptr; size_t total = 0;
  std::vector<size_t> offset;           // each source's offset in the slabs
  SourceRun* runs = nullptr; unsigned nRuns = 0;

  // execution plan for gather / scatter: tiled transposes, packed slices, unique-store flags, and DETERMINISTIC / frozen metadata
  std::vector<Param*> portParams;
  std::vector<real*> initPortG;
  real **hParamG = nullptr, **hPortG = nullptr;   // pinned host staging for graph-capture-safe pointer-table H2D
  real **dParamG = nullptr, **dPortG = nullptr;
  size_t *dParamOff = nullptr, *dParamN = nullptr;
  int *dChunkParam = nullptr, *dChunkFxOff = nullptr, *dSharedChunks = nullptr;
  unsigned nSharedChunks = 0;
  SourceTransTile* dTransTiles = nullptr; unsigned nTransTiles = 0;
  SourceSlice *dGatherSlices = nullptr, *dScatterSlices = nullptr;
  SourcePackBlock *dGatherBlocks = nullptr, *dScatterBlocks = nullptr;
  unsigned nGatherBlocks = 0, nScatterBlocks = 0;

  Boltz2Source() = default;
  Boltz2Source(const Boltz2Source&) = delete;
  Boltz2Source& operator=(const Boltz2Source&) = delete;
  ~Boltz2Source() { releaseSchedule(); }
  void releaseSchedule() {
    auto freeDev = [](auto*& p) {
      if (!p) return;
      const cudaError_t e = cudaFree(p);
      if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
      p = nullptr;
    };
    auto freeHost = [](auto*& p) {
      if (!p) return;
      const cudaError_t e = cudaFreeHost(p);
      if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void)cudaGetLastError();
      p = nullptr;
    };
    freeHost(hParamG); freeHost(hPortG);
    freeDev(dParamG); freeDev(dPortG);
    freeDev(dParamOff); freeDev(dParamN);
    freeDev(dChunkParam); freeDev(dChunkFxOff); freeDev(dSharedChunks);
    freeDev(dTransTiles);
    freeDev(dGatherSlices); freeDev(dScatterSlices);
    freeDev(dGatherBlocks); freeDev(dScatterBlocks);
  }

  static void skipWs(const char*& p) { while (*p == ' ' || *p == '\t' || *p == '\r') ++p; }
  static std::string nextTok(const char*& p) {
    skipWs(p);
    const char* s = p;
    while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
    return std::string(s, (size_t)(p - s));
  }
  static long long nextI64(const char*& p) { skipWs(p); char* e = nullptr; long long v = std::strtoll(p, &e, 10); p = e; return v; }
  static size_t nextU64(const char*& p) { skipWs(p); char* e = nullptr; size_t v = (size_t)std::strtoull(p, &e, 10); p = e; return v; }
  static float nextF32(const char*& p) { skipWs(p); char* e = nullptr; float v = std::strtof(p, &e); p = e; return v; }

  // ports: the training graph's parameters (their names the walk's, their w the bundle's values as loaded);
  // walk: the weight walk's lines for the bundle; dir: make_boltz2_map.py's output
  void init(const Params& ports, const std::vector<std::string>& walk, const std::string& dir) {
    const auto t0 = std::chrono::steady_clock::now();
    M.load(dir);
    std::vector<std::string> all;
    { std::ifstream f(dir + "/names.txt"); std::string s; while (std::getline(f, s)) if (!s.empty()) all.push_back(s); }
    const int nb = (int)M.meta("boltz2map.bundleTensors"), nm = (int)M.meta("boltz2source.count");
    if ((int)all.size() != nb + nm) { fprintf(stderr, "%s/names.txt: %zu names, %d expected\n", dir.c_str(), all.size(), nb + nm); exit(1); }
    std::map<std::string, int> bundleId;
    for (int i = 0; i < nb; ++i) bundleId[all[i]] = i;
    names.assign(all.begin() + nb, all.end());
    // the slabs: every source 64-element aligned
    total = 0;
    offset.resize(nm);
    std::vector<size_t> paramLengths(nm);
    for (int i = 0; i < nm; ++i) {
      offset[i] = total;
      paramLengths[i] = (size_t)M.meta("boltz2source." + std::to_string(i) + ".n");
      total += (paramLengths[i] + 63) / 64 * 64;
    }
    GK(cudaMalloc(&w, std::max<size_t>(total, 1) * sizeof(real)));
    GK(cudaMalloc(&g, std::max<size_t>(total, 1) * sizeof(real)));
    GK(cudaMemsetAsync(g, 0, total * sizeof(real), STREAM));
    if (total) sourceFillNanK<<<(unsigned)std::min<size_t>(blocks(total), 1024), 256, 0, STREAM>>>(w, total);
    params.resize(nm);
    ps.all.clear();
    for (int i = 0; i < nm; ++i) {
      Param& p = params[i]; p.name = names[i]; p.n = paramLengths[i];
      p.w = w + offset[i]; p.g = g + offset[i];
    }
    for (auto& p : params) ps.add(p);

    const size_t nChunks = total / 64;
    std::vector<int> chunkParam(std::max<size_t>(nChunks, 1), -1);
    for (int i = 0; i < nm; ++i) {
      const size_t c0 = offset[i] / 64, cn = (paramLengths[i] + 63) / 64;
      for (size_t c = 0; c < cn; ++c) chunkParam[c0 + c] = i;
    }
    GK(cudaMalloc(&dParamOff, std::max<size_t>(nm, 1) * sizeof(size_t)));
    GK(cudaMalloc(&dParamN, std::max<size_t>(nm, 1) * sizeof(size_t)));
    GK(cudaMalloc(&dChunkParam, chunkParam.size() * sizeof(int)));
    if (nm) {
      GK(cudaMemcpyAsync(dParamOff, offset.data(), nm * sizeof(size_t), cudaMemcpyHostToDevice, STREAM));
      GK(cudaMemcpyAsync(dParamN, paramLengths.data(), nm * sizeof(size_t), cudaMemcpyHostToDevice, STREAM));
    }
    GK(cudaMemcpyAsync(dChunkParam, chunkParam.data(), chunkParam.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));

    // the converter's runs, by bundle tensor
    const int* RR = M.i("boltz2map.runs"); const int* BS = M.i("boltz2map.bstep"); const float* KK = M.f("boltz2map.k");
    const size_t nr = M.len("boltz2map.runs") / 9;
    std::vector<std::vector<size_t>> byTensor(nb);
    for (size_t r = 0; r < nr; ++r) byTensor[RR[r * 9]].push_back(r);
    struct E { int kind; float k; long long a, b; };
    struct BT { std::vector<size_t> first, count, run; size_t extent = 0; };
    std::vector<BT> bt(nb);
    for (int t = 0; t < nb; ++t) {
      std::vector<size_t> rs = byTensor[t];
      std::sort(rs.begin(), rs.end(), [&](size_t x, size_t y) { return RR[x * 9 + 1] < RR[y * 9 + 1]; });
      BT& b = bt[t];
      for (size_t r : rs) {
        const size_t f = (size_t)RR[r * 9 + 1], c = (size_t)RR[r * 9 + 2];
        if (!b.first.empty() && f < b.extent) { fprintf(stderr, "boltz2 source: %s: overlapping runs in the map\n", all[t].c_str()); exit(1); }
        b.first.push_back(f); b.count.push_back(c); b.run.push_back(r); b.extent = std::max(b.extent, f + c);
      }
    }
    auto element = [&](size_t r, size_t j) {          // run r's j-th element
      const int* q = RR + r * 9;   // tensor, first, count, kind, a, afirst, astep, b, bfirst
      E e{q[3], KK[r], -1, -1};
      if (q[3] >= 1) e.a = (long long)offset[q[4]] + q[5] + (long long)j * q[6];
      if (q[3] == 2) e.b = (long long)offset[q[7]] + q[8] + (long long)j * BS[r];
      return e;
    };
    auto atHinted = [&](int t, long long i, size_t& hint) -> E {
      const BT& b = bt[t];
      const size_t idx = (size_t)i;
      if (hint < b.first.size()) {
        const size_t f0 = b.first[hint];
        if (idx >= f0 && idx < f0 + b.count[hint]) return element(b.run[hint], idx - f0);
        if (hint + 1 < b.first.size() && idx >= b.first[hint + 1] && idx < b.first[hint + 1] + b.count[hint + 1]) {
          ++hint;
          return element(b.run[hint], idx - b.first[hint]);
        }
      }
      auto u = std::upper_bound(b.first.begin(), b.first.end(), idx);
      if (u == b.first.begin()) return E{};
      const size_t k = (size_t)(u - b.first.begin()) - 1;
      hint = k;
      return idx < b.first[k] + b.count[k] ? element(b.run[k], idx - b.first[k]) : E{};
    };
    auto tensorId = [&](const std::string& nmB) {
      auto it = bundleId.find(nmB);
      if (it == bundleId.end()) { fprintf(stderr, "boltz2 source: the walk reads %s, which the map does not cover\n", nmB.c_str()); exit(1); }
      return it->second;
    };
    // the walk's lines by port name (parsed lock-free without std::istringstream's locale mutex)
    std::map<std::string, std::vector<std::string>> lines;
    for (const auto& l : walk) {
      const char* p = l.c_str();
      const std::string kTok = nextTok(p);
      if (kTok.empty() || kTok[0] == 'm') continue;
      lines[nextTok(p)].push_back(l);
    }
    uint64_t fp = 1469598103934665603ull;   // (the runs' fingerprint: the same map and walk give the same runs)
    std::vector<SourceRun> host, others;
    std::vector<uint32_t> hostPortIdx;
    std::vector<size_t> hostPOff;
    size_t covered = 0;
    std::set<std::string> loaded;
    for (Param* P : ports.all) {
      if (!lines.count(P->name)) { fprintf(stderr, "boltz2 source: %s is not a tensor of the weight walk\n", P->name.c_str()); exit(1); }
      loaded.insert(P->name);
    }
    portParams = ports.all;
    std::vector<Param> extra;
    for (auto& [nmP, ls] : lines) if (!loaded.count(nmP)) {
      Param q; q.name = nmP; q.n = M.len(nmP); q.w = nullptr; q.g = nullptr;
      GK(cudaMalloc(&q.w, std::max<size_t>(q.n, 1) * sizeof(real)));
      if constexpr (sizeof(real) == sizeof(float)) {
        GK(cudaMemcpyAsync(q.w, M.f(nmP), q.n * sizeof(real), cudaMemcpyHostToDevice, STREAM));
      } else {
        std::vector<real> h(M.f(nmP), M.f(nmP) + q.n);
        GK(cudaMemcpy(q.w, h.data(), q.n * sizeof(real), cudaMemcpyHostToDevice));
      }
      extra.push_back(q);
    }
    std::vector<Param*> todo(ports.all.begin(), ports.all.end());
    for (auto& q : extra) todo.push_back(&q);
    struct Out { SourceRun run; size_t p0; float k; };
    std::vector<std::vector<Out>> outs(todo.size());
    auto compose = [&](size_t ti) {
      Param* P = todo[ti];
      std::vector<Out>& out = outs[ti];
      auto it = lines.find(P->name);
      std::vector<E> d(P->n, E{0, 0.f, -1, -1});
      for (const std::string& l : it->second) {
        const char* cur = l.c_str();
        const std::string kTok = nextTok(cur);
        const char kind = kTok[0];
        const std::string nmP = nextTok(cur);
        if (kind == 'b') {
          const std::string src = nextTok(cur);
          const size_t first = nextU64(cur), n = nextU64(cur);
          const int t = tensorId(src); const BT& b = bt[t];
          if (n != P->n || first + n > b.extent) { fprintf(stderr, "boltz2 source: %s: a slice the map cannot hold\n", nmP.c_str()); exit(1); }
          size_t k = (size_t)(std::upper_bound(b.first.begin(), b.first.end(), first) - b.first.begin());
          if (k > 0) --k;
          for (size_t i = 0; i < n; ++i) d[i] = E{};
          for (; k < b.first.size() && b.first[k] < first + n; ++k) {
            const size_t r = b.run[k], f = b.first[k], c = b.count[k];
            for (size_t j = f < first ? first - f : 0; j < c && f + j < first + n; ++j) d[f + j - first] = element(r, j);
          }
        } else if (kind == 'z') {
        } else if (kind == 'c') {
          const size_t n = nextU64(cur);
          for (size_t i = 0; i < n; ++i) d[i] = E{0, nextF32(cur), -1, -1};
        } else if (kind == 'p') {
          (void)nextU64(cur);
          const std::string opTok = nextTok(cur);
          const char op = opTok[0];
          const int rank = (int)nextI64(cur);
          size_t dims[6]; long long dst, ds[6], off[2] = {0, 0}, ss[2][6] = {};
          for (int k = 0; k < rank; ++k) dims[k] = nextU64(cur);
          dst = nextI64(cur);
          for (int k = 0; k < rank; ++k) ds[k] = nextI64(cur);
          const int nsrc = op == 'o' ? 0 : op == 'x' ? 2 : 1;
          int src[2] = {-1, -1};
          std::string sn[2];
          for (int q = 0; q < nsrc; ++q) {
            sn[q] = nextTok(cur); off[q] = nextI64(cur);
            for (int k = 0; k < rank; ++k) ss[q][k] = nextI64(cur);
          }
          for (int q = 0; q < nsrc; ++q) src[q] = tensorId(sn[q]);
          if (op == 'i') { fprintf(stderr, "boltz2 source: %s is an integer view, not a parameter\n", nmP.c_str()); exit(1); }
          size_t nEl = 1; for (int k = 0; k < rank; ++k) nEl *= dims[k];
          size_t idx[6] = {}, hint0 = 0, hint1 = 0;
          long long dd = dst, a = off[0], c = off[1];
          for (size_t o = 0; o < nEl; ++o) {
            E v{0, 1.f, -1, -1};
            if (op == 'v') v = atHinted(src[0], a, hint0);
            else if (op == 'x') {
              E x = atHinted(src[0], a, hint0), y = atHinted(src[1], c, hint1);
              if (x.kind == 0 && y.kind == 0) v = E{0, x.k * y.k, -1, -1};
              else if (x.kind == 0 || y.kind == 0) { v = x.kind ? x : y; v.k *= x.kind ? y.k : x.k; }
              else if (x.kind == 1 && y.kind == 1) v = E{2, x.k * y.k, x.a, y.a};
              else { fprintf(stderr, "boltz2 source: %s: a product of a product\n", nmP.c_str()); exit(1); }
            }
            d[dd] = v;
            for (int k = rank - 1; k >= 0; --k) {
              if (++idx[k] < dims[k]) { dd += ds[k]; a += ss[0][k]; c += ss[1][k]; break; }
              const long long span = (long long)(dims[k] - 1);
              idx[k] = 0; dd -= span * ds[k]; a -= span * ss[0][k]; c -= span * ss[1][k];
            }
          }
        } else { fprintf(stderr, "boltz2 source: %s: a walk line of kind %c\n", nmP.c_str(), kind); exit(1); }
      }
      struct R1 { size_t p0, n; int kind; float k; long long a, as, b, bs; };
      std::vector<R1> r1;
      for (size_t i = 0; i < P->n; ++i) {
        const E& e = d[i];
        if (!r1.empty()) {
          R1& r = r1.back();
          if (r.kind == e.kind && r.k == e.k && r.p0 + r.n == i) {
            const long long as = e.a - (r.a + (long long)(r.n - 1) * r.as), bs = e.b - (r.b + (long long)(r.n - 1) * r.bs);
            if (r.n == 1) { r.as = e.kind ? e.a - r.a : 0; r.bs = e.kind == 2 ? e.b - r.b : 0; ++r.n; continue; }
            if ((e.kind == 0 || as == r.as) && (e.kind != 2 || bs == r.bs)) { ++r.n; continue; }
          }
        }
        r1.push_back(R1{i, 1, e.kind, e.k, e.a, 0, e.b, 0});
      }
      for (size_t q = 0; q < r1.size();) {
        const R1& s = r1[q];
        size_t rows = 1; long long pRow = 0, aRow = 0, bRow = 0;
        while (q + rows < r1.size()) {
          const R1& t = r1[q + rows];
          if (t.n != s.n || t.kind != s.kind || t.k != s.k || t.as != s.as || t.bs != s.bs) break;
          const long long dp = (long long)t.p0 - (long long)r1[q + rows - 1].p0, da = t.a - r1[q + rows - 1].a, db = t.b - r1[q + rows - 1].b;
          if (rows == 1) { pRow = dp; aRow = da; bRow = db; }
          else if (dp != pRow || (s.kind && da != aRow) || (s.kind == 2 && db != bRow)) break;
          ++rows;
          if ((size_t)rows * s.n >= (1u << 16)) break;
        }
        out.push_back({SourceRun{P->w + s.p0, P->g ? P->g + s.p0 : nullptr, (unsigned)rows, (unsigned)s.n, pRow, s.a, aRow, s.as, s.b, bRow, s.bs, (real)s.k, s.kind}, s.p0, s.k});
        q += rows;
      }
    };
    {
      std::atomic<size_t> next{0};
      std::vector<std::thread> pool;
      const unsigned T = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
      for (unsigned t = 0; t < T; ++t) pool.emplace_back([&] { for (size_t ti; (ti = next++) < todo.size();) compose(ti); });
      for (auto& th : pool) th.join();
    }
    const size_t nPort = ports.all.size();
    for (size_t ti = 0; ti < todo.size(); ++ti) {
      const bool trains = ti < nPort;
      for (const Out& o : outs[ti]) {
        const SourceRun& R = o.run;
        const long long f[] = {(long long)ti, (long long)o.p0, (long long)R.rows, (long long)R.cols, R.pRow, R.a0, R.aRow, R.aCol, R.b0, R.bRow, R.bCol, R.kind};
        for (long long x : f) { fp ^= (uint64_t)x; fp *= 1099511628211ull; }
        uint32_t kb; memcpy(&kb, &o.k, 4); fp ^= kb; fp *= 1099511628211ull;
        if (trains) {
          host.push_back(R);
          hostPortIdx.push_back((uint32_t)ti);
          hostPOff.push_back(o.p0);
        } else others.push_back(R);
      }
      if (trains) covered += todo[ti]->n;
      std::vector<Out>().swap(outs[ti]);
    }
    nRuns = (unsigned)host.size();
    const unsigned nOther = (unsigned)others.size();
    SourceRun* otherRuns = nullptr;
    GK(cudaMalloc(&otherRuns, std::max<size_t>(others.size(), 1) * sizeof(SourceRun)));
    if (nOther) GK(cudaMemcpyAsync(otherRuns, others.data(), others.size() * sizeof(SourceRun), cudaMemcpyHostToDevice, STREAM));
    GK(cudaMalloc(&runs, std::max<size_t>(host.size(), 1) * sizeof(SourceRun)));
    if (nRuns) GK(cudaMemcpyAsync(runs, host.data(), host.size() * sizeof(SourceRun), cudaMemcpyHostToDevice, STREAM));

    // build the coalesced transpose + packed-slice execution plan and global refcounts
    buildSchedule(host, hostPortIdx, hostPOff);

    // the sources: from the port through the copies, then the carried ones
    if (nOther) sourceFromPortK<<<nOther, 256, 0, STREAM>>>(otherRuns, w);
    if (nRuns) sourceFromPortK<<<nRuns, 256, 0, STREAM>>>(runs, w);
    for (int i = 0; i < nm; ++i) {
      const std::string key = "boltz2source." + std::to_string(i);
      if (!M.has(key)) continue;
      if (M.len(key) != params[i].n) { fprintf(stderr, "boltz2 source: %s carries %zu values, %zu expected\n", names[i].c_str(), M.len(key), params[i].n); exit(1); }
      if constexpr (sizeof(real) == sizeof(float)) {
        GK(cudaMemcpyAsync(params[i].w, M.f(key), params[i].n * sizeof(real), cudaMemcpyHostToDevice, STREAM));
      } else {
        std::vector<real> h(M.f(key), M.f(key) + params[i].n);
        GK(cudaMemcpy(params[i].w, h.data(), h.size() * sizeof(real), cudaMemcpyHostToDevice));
      }
    }
    unsigned long long* bad; double* worst; GK(cudaMalloc(&bad, 8)); GK(cudaMalloc(&worst, 8));
    GK(cudaMemsetAsync(bad, 0, 8, STREAM)); GK(cudaMemsetAsync(worst, 0, 8, STREAM));
    if (total) nanCountSlabsK<<<(unsigned)std::min<size_t>(blocks(total), 1024), 256, 0, STREAM>>>(w, dParamOff, dParamN, dChunkParam, total, bad);
    unsigned long long nNan; GK(cudaMemcpy(&nNan, bad, 8, cudaMemcpyDeviceToHost));
    if (nNan) {
      for (auto& p : params) {
        GK(cudaMemset(bad, 0, 8)); nanCountK<<<64, 256, 0, STREAM>>>(p.w, p.n, bad);
        unsigned long long c; GK(cudaMemcpy(&c, bad, 8, cudaMemcpyDeviceToHost));
        if (c) fprintf(stderr, "  %s: %llu of %zu elements set by nothing\n", p.name.c_str(), c, p.n);
      }
      fprintf(stderr, "boltz2 source: %llu source elements are neither read by the port nor carried by the map\n", nNan); exit(1);
    }
    GK(cudaMemsetAsync(bad, 0, 8, STREAM));
    if (nRuns) sourceCheckK<<<nRuns, 256, 0, STREAM>>>(runs, w, bad, worst);
    if (nOther) sourceCheckK<<<nOther, 256, 0, STREAM>>>(otherRuns, w, bad, worst);
    unsigned long long nb2; double wd; GK(cudaMemcpy(&nb2, bad, 8, cudaMemcpyDeviceToHost)); GK(cudaMemcpy(&wd, worst, 8, cudaMemcpyDeviceToHost));
    GK(cudaFree(bad)); GK(cudaFree(worst)); GK(cudaFree(otherRuns));
    for (auto& q : extra) GK(cudaFree(q.w));
    size_t nmEl = 0; for (auto& p : params) nmEl += p.n;
    printf("boltz2 source: %d Boltz-2 tensors (%.1f M parameters) behind %zu port tensors (%.1f M elements) in %u runs; "
           "the port rebuilt from them: %llu elements differ%s (and %zu walk tensors the graph does not read: values only); "
           "runs %016llx, %.1f s\n",
           nm, nmEl / 1e6, ports.all.size(), covered / 1e6, nRuns, nb2,
           nb2 ? (" (worst " + std::to_string(wd) + ")").c_str() : "", extra.size(), (unsigned long long)fp,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    for (auto& q : extra) printf("  (not read by the graph: %s)\n", q.name.c_str());
    if (nb2) exit(1);
  }

  void buildSchedule(const std::vector<SourceRun>& host, const std::vector<uint32_t>& portIdx, const std::vector<size_t>& pOff) {
    // 1. elementwise global reference counts across all live scatter targets (clamped at 2)
    std::vector<uint8_t> ref(total, 0);
    auto bump = [&](long long idx) {
      if (idx >= 0 && (size_t)idx < total && ref[(size_t)idx] < 2) ++ref[(size_t)idx];
    };
    for (const SourceRun& R : host) {
      if (R.kind == 0) continue;
      for (uint32_t r = 0; r < R.rows; ++r) {
        const long long ar = R.a0 + (long long)r * R.aRow, br = R.b0 + (long long)r * R.bRow;
        for (uint32_t c = 0; c < R.cols; ++c) {
          bump(ar + (long long)c * R.aCol);
          if (R.kind == 2) bump(br + (long long)c * R.bCol);
        }
      }
    }
    // 2. compact 64-element fixed-point chunk table for DETERMINISTIC scatter on contended chunks
    const size_t nChunks = total / 64;
    std::vector<int> chunkFxOff(std::max<size_t>(nChunks, 1), -1), sharedChunks;
    for (size_t c = 0; c < nChunks; ++c) {
      bool shared = false;
      const uint8_t* p = ref.data() + c * 64;
      for (int j = 0; j < 64; ++j) if (p[j] >= 2) { shared = true; break; }
      if (shared) {
        chunkFxOff[c] = (int)(sharedChunks.size() * 64);
        sharedChunks.push_back((int)c);
      }
    }
    nSharedChunks = (unsigned)sharedChunks.size();
    GK(cudaMalloc(&dChunkFxOff, chunkFxOff.size() * sizeof(int)));
    GK(cudaMemcpyAsync(dChunkFxOff, chunkFxOff.data(), chunkFxOff.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    if (nSharedChunks) {
      GK(cudaMalloc(&dSharedChunks, sharedChunks.size() * sizeof(int)));
      GK(cudaMemcpyAsync(dSharedChunks, sharedChunks.data(), sharedChunks.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    }

    // 3. classify each run: 2D shared-memory transpose tiles vs packed 1D/2D slices
    std::vector<SourceTransTile> transTiles;
    std::vector<SourceSlice> gSlices, sSlices;
    constexpr uint32_t SLICE_MAX = 1024;
    for (uint32_t ri = 0; ri < (uint32_t)host.size(); ++ri) {
      const SourceRun& R = host[ri];
      const uint32_t n = R.rows * R.cols;
      if (!n) continue;
      uint32_t flags = 0;
      if (R.kind >= 1) {
        bool uA = true, uB = R.kind == 2;
        for (uint32_t r = 0; r < R.rows && (uA || uB); ++r) {
          const long long ar = R.a0 + (long long)r * R.aRow, br = R.b0 + (long long)r * R.bRow;
          for (uint32_t c = 0; c < R.cols; ++c) {
            if (uA && ref[(size_t)(ar + (long long)c * R.aCol)] != 1) uA = false;
            if (uB && ref[(size_t)(br + (long long)c * R.bCol)] != 1) uB = false;
          }
        }
        if (uA) flags |= SR_UNIQ_A;
        if (uB) flags |= SR_UNIQ_B;
      }
      if (R.kind == 2 && R.bRow == 0 && R.bCol == 1) flags |= SR_B_COL;
      if (R.kind == 2 && R.bRow == 1 && R.bCol == 0) flags |= SR_B_ROW;

      const bool isTrans = R.kind >= 1 && R.rows >= 8 && R.cols >= 8 && R.pRow >= (long long)R.cols &&
                           R.aRow == 1 && (R.aCol >= 8 || R.aCol <= -8) &&
                           (R.kind == 1 || (flags & (SR_B_COL | SR_B_ROW)) != 0);
      if (isTrans) {
        for (uint32_t r0 = 0; r0 < R.rows; r0 += 32)
          for (uint32_t c0 = 0; c0 < R.cols; c0 += 32)
            transTiles.push_back(SourceTransTile{ri, r0, c0, flags, portIdx[ri], pOff[ri]});
        continue;
      }
      const bool flat1D = R.rows == 1 ||
                          (R.pRow == (long long)R.cols &&
                           (R.kind == 0 || R.aRow == (long long)R.cols * R.aCol) &&
                           (R.kind != 2 || R.bRow == (long long)R.cols * R.bCol));
      if (flat1D) flags |= SR_1D;
      else if ((R.cols & (R.cols - 1u)) == 0) {
        uint32_t sh = 0; while ((1u << sh) < R.cols) ++sh;
        flags |= SR_POW2 | (sh << 16);
      }
      for (uint32_t e0 = 0; e0 < n; e0 += SLICE_MAX) {
        const uint32_t cnt = std::min(SLICE_MAX, n - e0);
        uint32_t sf = flags;
        if constexpr (sizeof(real) == 4) {
          if (flat1D && (R.kind == 0 || (R.kind == 1 && R.aCol == 1)) && (cnt & 3u) == 0 &&
              (((uintptr_t)(R.pw + e0)) & 15u) == 0 &&
              (R.kind == 0 || (((uintptr_t)(w + R.a0 + e0)) & 15u) == 0) &&
              (!R.pg || (((uintptr_t)(R.pg + e0)) & 15u) == 0)) {
            sf |= SR_VEC4;
          }
        }
        const SourceSlice sl{ri, e0, cnt, sf, portIdx[ri], pOff[ri]};
        gSlices.push_back(sl);
        if (R.kind != 0) sSlices.push_back(sl);
      }
    }

    auto packSlices = [](const std::vector<SourceSlice>& in, std::vector<SourcePackBlock>& blocksOut) {
      for (uint32_t i = 0; i < (uint32_t)in.size();) {
        if (in[i].count >= 512 || (in[i].flags & SR_VEC4)) {
          blocksOut.push_back(SourcePackBlock{i, 1, in[i].count});
          ++i;
          continue;
        }
        uint32_t first = i, cnt = 0, tot = 0;
        while (i < (uint32_t)in.size() && cnt < 32 && !(in[i].flags & SR_VEC4) && tot + in[i].count <= 1024) {
          tot += in[i].count; ++cnt; ++i;
        }
        blocksOut.push_back(SourcePackBlock{first, cnt, tot});
      }
    };
    std::vector<SourcePackBlock> gBlocks, sBlocks;
    packSlices(gSlices, gBlocks);
    packSlices(sSlices, sBlocks);

    nTransTiles = (unsigned)transTiles.size();
    nGatherBlocks = (unsigned)gBlocks.size();
    nScatterBlocks = (unsigned)sBlocks.size();
    if (nTransTiles) {
      GK(cudaMalloc(&dTransTiles, transTiles.size() * sizeof(SourceTransTile)));
      GK(cudaMemcpyAsync(dTransTiles, transTiles.data(), transTiles.size() * sizeof(SourceTransTile), cudaMemcpyHostToDevice, STREAM));
    }
    if (nGatherBlocks) {
      GK(cudaMalloc(&dGatherSlices, gSlices.size() * sizeof(SourceSlice)));
      GK(cudaMalloc(&dGatherBlocks, gBlocks.size() * sizeof(SourcePackBlock)));
      GK(cudaMemcpyAsync(dGatherSlices, gSlices.data(), gSlices.size() * sizeof(SourceSlice), cudaMemcpyHostToDevice, STREAM));
      GK(cudaMemcpyAsync(dGatherBlocks, gBlocks.data(), gBlocks.size() * sizeof(SourcePackBlock), cudaMemcpyHostToDevice, STREAM));
    }
    if (nScatterBlocks) {
      GK(cudaMalloc(&dScatterSlices, sSlices.size() * sizeof(SourceSlice)));
      GK(cudaMalloc(&dScatterBlocks, sBlocks.size() * sizeof(SourcePackBlock)));
      GK(cudaMemcpyAsync(dScatterSlices, sSlices.data(), sSlices.size() * sizeof(SourceSlice), cudaMemcpyHostToDevice, STREAM));
      GK(cudaMemcpyAsync(dScatterBlocks, sBlocks.data(), sBlocks.size() * sizeof(SourcePackBlock), cudaMemcpyHostToDevice, STREAM));
    }

    // Pre-allocate device + pinned host pointer tables once during init so scatter() never calls cudaMalloc or
    // pageable H2D cudaMemcpyAsync (safe under CUDA Graph capture even when param/port .g pointers are redirected).
    const size_t nParamSlots = std::max<size_t>(params.size(), 1);
    const size_t nPortSlots = std::max<size_t>(portParams.size(), 1);
    GK(cudaMalloc(&dParamG, nParamSlots * sizeof(real*)));
    GK(cudaMallocHost(&hParamG, nParamSlots * sizeof(real*)));
    for (size_t i = 0; i < params.size(); ++i) hParamG[i] = params[i].g;
    if (!params.empty())
      GK(cudaMemcpyAsync(dParamG, hParamG, params.size() * sizeof(real*), cudaMemcpyHostToDevice, STREAM));

    GK(cudaMalloc(&dPortG, nPortSlots * sizeof(real*)));
    GK(cudaMallocHost(&hPortG, nPortSlots * sizeof(real*)));
    initPortG.resize(portParams.size());
    for (size_t i = 0; i < portParams.size(); ++i) initPortG[i] = hPortG[i] = portParams[i]->g;
    if (!portParams.empty())
      GK(cudaMemcpyAsync(dPortG, hPortG, portParams.size() * sizeof(real*), cudaMemcpyHostToDevice, STREAM));
  }

  // the port's tensors from the sources (after every optimiser step, and after swapping in the EMA). 🔴 FROM WHERE THE
  // SOURCES ARE NOW, not from this slab: Of3Optimizer::swapEma swaps each parameter's POINTER with its EMA's, so
  // gathering from `w` rebuilt the live weights under the EMA's name - validation and the EMA's evaluation scored the
  // live ones, and the B-factor head (read through the pointer) the EMA's beside them. The EMA's slab lays the sources
  // out at the same 64-aligned offsets; a parameter that is not where that says is refused.
  void gather() {
    if (params.empty()) return;
    const real* base = params[0].w - offset[0];
    for (size_t i = 0; i < params.size(); ++i)
      if (params[i].w != base + offset[i]) { fprintf(stderr, "boltz2 source: %s is not at its offset in the slab gathered from\n", names[i].c_str()); exit(1); }
    if (nTransTiles) sourceGatherTransK<<<nTransTiles, dim3(32, 8), 0, STREAM>>>(runs, dTransTiles, base);
    if (nGatherBlocks) sourceGatherPackedK<<<nGatherBlocks, 256, 0, STREAM>>>(runs, dGatherSlices, dGatherBlocks, base);
  }

  // the port's gradients onto the sources (their g zeroed first; frozen source or port parameters skipped, DETERMINISTIC
  // contended chunks accumulated in 2^40 fixed point)
  void scatter() {
    if (params.empty()) return;
    const real* mw = params[0].w - offset[0];
    bool customParamG = false, anyParamG = false;
    for (size_t i = 0; i < params.size(); ++i) {
      if (params[i].g) anyParamG = true;
      if (params[i].g != g + offset[i]) customParamG = true;
    }
    if (!anyParamG) return;
    if (customParamG) {
      bool changed = false;
      for (size_t i = 0; i < params.size(); ++i) if (params[i].g != hParamG[i]) { changed = true; break; }
      if (changed) {
        for (size_t i = 0; i < params.size(); ++i) hParamG[i] = params[i].g;
        GK(cudaMemcpyAsync(dParamG, hParamG, params.size() * sizeof(real*), cudaMemcpyHostToDevice, STREAM));
      }
      size_t maxN = 1;
      for (const auto& p : params) if (p.g && p.n > maxN) maxN = p.n;
      const unsigned bx = (unsigned)std::min<size_t>((maxN + 255) / 256, 256);
      sourceZeroActiveParamsK<<<dim3(bx, (unsigned)params.size()), 256, 0, STREAM>>>(dParamG, dParamN, (int)params.size());
    } else {
      GK(cudaMemsetAsync(g, 0, total * sizeof(real), STREAM));
    }

    bool customPortG = false;
    for (size_t i = 0; i < portParams.size(); ++i) if (portParams[i]->g != initPortG[i]) { customPortG = true; break; }
    if (customPortG) {
      bool changed = false;
      for (size_t i = 0; i < portParams.size(); ++i) if (portParams[i]->g != hPortG[i]) { changed = true; break; }
      if (changed) {
        for (size_t i = 0; i < portParams.size(); ++i) hPortG[i] = portParams[i]->g;
        if (!portParams.empty())
          GK(cudaMemcpyAsync(dPortG, hPortG, portParams.size() * sizeof(real*), cudaMemcpyHostToDevice, STREAM));
      }
    }

    Scratch sc;
    unsigned long long* fxBuf = nullptr;
    if (DETERMINISTIC && nSharedChunks > 0) {
      const size_t nFx = (size_t)nSharedChunks * 64;
      fxBuf = reinterpret_cast<unsigned long long*>(ARENA.get((nFx * 8 + sizeof(real) - 1) / sizeof(real)));
      GK(cudaMemsetAsync(fxBuf, 0, nFx * 8, STREAM));
    }
    const SourceScatterCtx ctx{g, customParamG ? dParamG : nullptr, dParamOff, dChunkParam,
                               customPortG ? dPortG : nullptr, fxBuf, dChunkFxOff};
    if (nTransTiles) sourceScatterTransK<<<nTransTiles, dim3(32, 8), 0, STREAM>>>(runs, dTransTiles, mw, ctx);
    if (nScatterBlocks) sourceScatterPackedK<<<nScatterBlocks, 256, 0, STREAM>>>(runs, dScatterSlices, dScatterBlocks, mw, ctx);
    if (fxBuf) sourceFinishChunkFxK<<<nSharedChunks, 64, 0, STREAM>>>(dSharedChunks, fxBuf, ctx, total);
  }

  int index(const std::string& nm) const { for (size_t i = 0; i < names.size(); ++i) if (names[i] == nm) return (int)i; return -1; }
};

}  // namespace grad
