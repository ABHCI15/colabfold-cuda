// RFD4P 256 -> 384. Each CTA supplies 64 rows of X and half of each
// 64-column projection tile. The two CTAs read the existing FP16 weights.
#include "tc5triout.h"
#if LF_TC5_RFD4P_TRIOUT
#include "../../af3/src/tu_common.cuh"
#include <climits>
#include <map>

namespace tc5triout {
namespace {

constexpr int Threads = 128, Rows = 64, Width = 384, Strip = 64;
constexpr int W = Rows * 256 * sizeof(half), Weight = (Strip / 2) * 64 * sizeof(half);
constexpr int Control = W + 2 * Weight, Bytes = Control + 128;
struct Sync {
  uint64_t x, full[2], freeW[2], done;
  uint32_t tm;
};
static_assert(sizeof(Sync) <= 128 && Bytes <= 43008);
static_assert(Rows * Strip * sizeof(float) <= W);

struct Params {
  CUtensorMap x, w;
  const float *scale, *offset, *bias;
  const half* gate;
  const float* mask;
  half* z;
  void* norm;
  const float *nw, *nb;
  float2* stats;
  unsigned rows, gn, gnp;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define TC5_OUT_D __device__ __forceinline__
TC5_OUT_D uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TC5_OUT_D void init(uint64_t* b, int count = 1) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(b)), "r"(count) : "memory");
}
TC5_OUT_D void expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(b)), "r"(bytes) : "memory");
}
TC5_OUT_D void wait(uint64_t* b, int phase) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
               "@!p bra W; }" :: "r"(sa(b)), "r"(phase & 1) : "memory");
}
TC5_OUT_D void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
TC5_OUT_D void before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
TC5_OUT_D void after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
TC5_OUT_D void proxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
TC5_OUT_D void commit(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(b)), "h"((uint16_t)3) : "memory");
}
TC5_OUT_D void loadW(unsigned char* sm, const CUtensorMap* map, Sync& s, int seq, int rank) {
  const int slot = seq & 1;
  if (seq >= 2) wait(s.freeW + slot, (seq >> 1) - 1);
  if (!rank) expect(s.full + slot, 2 * Weight);
  // Both local K-major boxes count toward a single transaction on rank 0.
  asm volatile("{ .reg .b32 b; mapa.shared::cluster.u32 b, %4, 0; "
               "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [b]; }"
               :: "r"(sa(sm + W + slot * Weight)), "l"(map), "r"((seq & 3) * 64),
                  "r"((seq >> 2) * Strip + rank * (Strip / 2)), "r"(sa(s.full + slot)) : "memory");
}

TC5_OUT_D float2 unpack(uint32_t x) { return __half22float2(*reinterpret_cast<const half2*>(&x)); }
TC5_OUT_D uint32_t pack(float x, float y) {
  const half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&h);
}
TC5_OUT_D float warpSum(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d);
  return v;
}

// A lane owns two adjacent rows at channels lane + 32*k. Keep X in its
// SW128 M-major TMA layout. Only this lane writes back these half pairs.
TC5_OUT_D int xPair(int c, int r) {
  return c * 32 + ((r >> 1) ^ ((c & 7) << 2));
}
TC5_OUT_D float2 moments(const float (&v)[8]) {
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += v[k];
  const float mean = warpSum(sum) / 256.f;
  float q = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float d = v[k] - mean;
    q += d * d;
  }
  const float inv = rsqrtf(warpSum(q) / 256.f + 1e-5f);
  return make_float2(__shfl_sync(~0u, mean, 0), __shfl_sync(~0u, inv, 0));
}
TC5_OUT_D void center(const Params& p, uint32_t* x, int warp, int lane) {
  float scale[8], offset[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = lane + 32 * k;
    scale[k] = p.scale ? p.scale[c] : 1.f;
    offset[k] = p.offset ? p.offset[c] : 0.f;
  }
#pragma unroll 1
  for (int r = 2 * warp; r < Rows; r += 8) {
    float a[8], b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 v = unpack(x[xPair(lane + 32 * k, r)]);
      a[k] = v.x;
      b[k] = v.y;
    }
    const float2 ma = moments(a), mb = moments(b);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float va = (a[k] - ma.x) * ma.y * scale[k] + offset[k];
      const float vb = (b[k] - mb.x) * mb.y * scale[k] + offset[k];
      x[xPair(lane + 32 * k, r)] = pack(va, vb);
    }
  }
}

TC5_OUT_D uint64_t desc(uint32_t a) {
  return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | ((a >> 4) & 0x3fffu);
}
TC5_OUT_D void project(uint32_t base, Sync& s, uint32_t tm) {
  // m128n64k16, M-major X (bit 15), K-major W, FP16 x FP16 -> FP32.
  constexpr uint32_t id = (8u << 24) | (8u << 17) | (1u << 15) | (1u << 4);
#pragma unroll 1
  for (int n = 0; n < Width / Strip; ++n) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int seq = 4 * n + k, slot = seq & 1;
      wait(s.full + slot, seq >> 1);
      after();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
                     "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }"
                     :: "r"(tm + n * (Strip / 2)), "l"(desc(base + (4 * k + j) * 2048)),
                        "l"(desc(base + W + slot * Weight + j * 32)), "r"(id), "r"(k + j) : "memory");
      }
      if (seq < 4 * (Width / Strip) - 2) commit(s.freeW + slot);
    }
  }
  commit(&s.done);
}

TC5_OUT_D bool pairAt(const Params& p, unsigned q, size_t& r) {
  if (q >= p.rows) return false;
  r = q;
  if (!p.gnp) return true;
  const unsigned i = q / p.gnp, j = q - i * p.gnp;
  if (i >= p.gn || j >= p.gn) return false;
  r = (size_t)i * p.gn + j;
  return true;
}
TC5_OUT_D float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
TC5_OUT_D uint32_t add2(uint32_t old, uint32_t gate, float x, float y) {
  const float2 z = unpack(old), g = unpack(gate);
  return pack(fmaf(x, sigmH(g.x), z.x), fmaf(y, sigmH(g.y), z.y));
}

// Dense M=128 with two CTAs uses two row groups and two column groups
// per CTA. Warps 0/1 own columns 0..31 and 2/3 own 32..63.
TC5_OUT_D int exchangeIndex(int r, int c) {
  return r * (Strip / 4) + ((c >> 2) ^ (r & 7));
}
TC5_OUT_D void exchange(uint32_t tm, int n, float4* tmp, int warp, int lane) {
  const uint32_t src = tm + (warp << 21) + n * (Strip / 2);
  float4 v[8];
#define OUT4(i) "=f"(v[i].x), "=f"(v[i].y), "=f"(v[i].z), "=f"(v[i].w)
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : OUT4(0), OUT4(1), OUT4(2), OUT4(3), OUT4(4), OUT4(5), OUT4(6), OUT4(7) : "r"(src) : "memory");
#undef OUT4
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) tmp[exchangeIndex((warp & 1) * 32 + lane, (warp >> 1) * 32 + 4 * i)] = v[i];
}

template <class TN, bool Norm>
TC5_OUT_D void emit(const Params& p, uint32_t tm, float4* tmp, unsigned row, int warp, int lane) {
  // As in the generic kernel, each group of eight lanes handles four
  // rows in increasing 32-channel chunks. The RAW sums use rounded z.
  size_t pairs[4] = {};
  bool valid[4], live[4];
  float sums[4] = {}, squares[4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = warp * 16 + 4 * i + (lane >> 3);
    valid[i] = pairAt(p, row + r, pairs[i]);
    live[i] = valid[i] && (!p.mask || p.mask[pairs[i]] != 0.f);
  }
#pragma unroll 1
  for (int n = 0; n < Width / Strip; ++n) {
    exchange(tm, n, tmp, warp, lane);
    __syncthreads();
#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int col = u * 32 + (lane & 7) * 4, c = n * Strip + col;
      const float4 b = p.bias ? *reinterpret_cast<const float4*>(p.bias + c) : make_float4(0, 0, 0, 0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (!valid[i] || (Norm && !live[i])) continue;
        const int r = warp * 16 + 4 * i + (lane >> 3);
        auto* dst = reinterpret_cast<uint2*>(p.z + pairs[i] * Width + c);
        uint2 z = *dst;
        if (live[i]) {
          const uint2 g = *reinterpret_cast<const uint2*>(p.gate + (size_t)(row + r) * Width + c);
          const float4 a = tmp[exchangeIndex(r, col)];
          z = make_uint2(add2(z.x, g.x, a.x + b.x, a.y + b.y), add2(z.y, g.y, a.z + b.z, a.w + b.w));
          *dst = z;
        }
        if constexpr (!Norm) {
          const float2 lo = unpack(z.x), hi = unpack(z.y);
          sums[i] += lo.x + lo.y + hi.x + hi.y;
          squares[i] += lo.x * lo.x + lo.y * lo.y + hi.x * hi.x + hi.y * hi.y;
        }
      }
    }
    // All readers finish before another strip or the next normalization.
    __syncthreads();
  }
  if constexpr (!Norm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float s = sums[i], ss = squares[i];
#pragma unroll
      for (int d = 4; d; d >>= 1) {
        s += __shfl_xor_sync(~0u, s, d);
        ss += __shfl_xor_sync(~0u, ss, d);
      }
      if (valid[i] && !(lane & 7)) {
        const float mean = s / (float)Width;
        const float var = fmaxf(ss / (float)Width - mean * mean, 0.f);
        p.stats[pairs[i]] = make_float2(mean, rsqrtf(var + 1e-5f));
      }
    }
  } else {
    float4 w[3], b[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int c = j * 128 + 4 * lane;
      w[j] = p.nw ? *reinterpret_cast<const float4*>(p.nw + c) : make_float4(1, 1, 1, 1);
      b[j] = p.nb ? *reinterpret_cast<const float4*>(p.nb + c) : make_float4(0, 0, 0, 0);
    }
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const int r = warp * 16 + i;
      size_t pair;
      if (!pairAt(p, row + r, pair)) continue;
      float4 v[3];
      float sum = 0;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const uint2 h = *reinterpret_cast<const uint2*>(p.z + pair * Width + j * 128 + 4 * lane);
        const float2 x = unpack(h.x), y = unpack(h.y);
        v[j] = make_float4(x.x, x.y, y.x, y.y);
        sum += x.x + x.y + y.x + y.y;
      }
      const float mean = warpSum(sum) / (float)Width;
      float var = 0;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const float x = v[j].x - mean, y = v[j].y - mean, z = v[j].z - mean, t = v[j].w - mean;
        var += x * x + y * y + z * z + t * t;
      }
      const float inv = rsqrtf(warpSum(var) / (float)Width + 1e-5f);
      if (p.stats && !lane) p.stats[pair] = make_float2(mean, inv);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const float x = (v[j].x - mean) * inv * w[j].x + b[j].x;
        const float y = (v[j].y - mean) * inv * w[j].y + b[j].y;
        const float z = (v[j].z - mean) * inv * w[j].z + b[j].z;
        const float t = (v[j].w - mean) * inv * w[j].w + b[j].w;
        TN* out = static_cast<TN*>(p.norm) + pair * Width + j * 128 + 4 * lane;
        if constexpr (std::is_same_v<TN, half>) {
          *reinterpret_cast<uint2*>(out) = make_uint2(pack(x, y), pack(z, t));
        } else {
          const __nv_fp8x2_e4m3 lo(make_float2(x, y)), hi(make_float2(z, t));
          *reinterpret_cast<uint32_t*>(out) = (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
        }
      }
    }
  }
}
#undef TC5_OUT_D
#endif

template <class TN, bool Norm>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
__launch_bounds__(Threads, 2) __cluster_dims__(2, 1, 1)
#endif
triOutK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) unsigned char sm[];
  Sync& s = *reinterpret_cast<Sync*>(sm + Control);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x & 1;
  const unsigned row = blockIdx.x * Rows;
  // A padded last CTA contributes W and takes part in every rendezvous.
  // The TMA map clips X at rows, even if the plane stride is larger.
  if (warp == 3) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(sa(&s.tm)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
  }
  if (!tid) {
    init(&s.x);
    init(&s.done);
    for (int i = 0; i < 2; ++i) { init(s.full + i); init(s.freeW + i); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    proxy();
    expect(&s.x, W);
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(sa(sm)), "l"(&p.x), "r"(row), "r"(0), "r"(sa(&s.x)) : "memory");
  }
  before();
  __syncthreads();
  clusterSync();
  after();
  const uint32_t tm = s.tm;
  if (!tid) {
    loadW(sm, &p.w, s, 0, rank);
    loadW(sm, &p.w, s, 1, rank);
  }
  wait(&s.x, 0);
  center(p, reinterpret_cast<uint32_t*>(sm), warp, lane);
  proxy();
  clusterSync();
  after();
  if (!tid) {
#pragma unroll 1
    for (int seq = 2; seq < 4 * (Width / Strip); ++seq) loadW(sm, &p.w, s, seq, rank);
  } else if (tid == 32 && !rank) {
    project(sa(sm), s, tm);
  }
  wait(&s.done, 0);
  after();
  // Only now can the exchange reuse X. All 192 TMEM columns remain
  // distinct until both CTAs have completed the six loads per warp.
  emit<TN, Norm>(p, tm, reinterpret_cast<float4*>(sm), row, warp, lane);
  before();
  clusterSync();
  if (warp == 3) {
    after();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;" :: "r"(tm) : "memory");
  }
#endif
}

template <class K>
bool configure(K kernel, int limit) {
  cudaFuncAttributes a{};
  return cudaFuncGetAttributes(&a, kernel) == cudaSuccess && a.binaryVersion == 100 &&
         a.ptxVersion >= 100 && a.numRegs > 4 && a.maxThreadsPerBlock == Threads &&
         a.sharedSizeBytes + Bytes <= (size_t)limit &&
         cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes) == cudaSuccess;
}

bool probe(int dev, Device& d) {
  int major, minor, clusters, sms, limit;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major != 10 ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || minor != 0 ||
      cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, dev) != cudaSuccess || !clusters ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 2 ||
      cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || limit < Bytes ||
      !configure(triOutK<half, false>, limit) || !configure(triOutK<half, true>, limit) ||
      !configure(triOutK<__nv_fp8_e4m3, true>, limit)) return false;
  cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
  const auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &d.encode, 12000, cudaEnableDefault, &q);
#else
  const auto e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &d.encode, cudaEnableDefault, &q);
#endif
  return e == cudaSuccess && q == cudaDriverEntryPointSuccess && d.encode;
}

// Same SW128 boxes as lf_tu::makeMap2D, with a recoverable encode failure
// and the driver entry point already resolved by an eager launch.
bool map2D(const Device& d, CUtensorMap& m, const half* ptr, size_t cols, size_t rows, size_t pitch, unsigned boxRows) {
  const cuuint64_t dims[] = {cols, rows}, strides[] = {pitch * sizeof(half)};
  const cuuint32_t box[] = {64, boxRows}, unit[] = {1, 1};
  return reinterpret_cast<lf_tu::TmaEncodeFn>(d.encode)(
      &m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<half*>(ptr), dims, strides, box, unit,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
}  // namespace

bool ready(cudaStream_t stream, Device& device) {
  cudaStreamCaptureStatus status;
  int dev;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess || cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  if (status == cudaStreamCaptureStatusInvalidated) return false;
  static thread_local std::map<int, Device> cache;
  auto it = cache.find(dev);
  if (it == cache.end()) {
    if (status != cudaStreamCaptureStatusNone) return false;
    Device d{};
    if (!probe(dev, d)) {
      (void)cudaGetLastError();
      return false;
    }
    it = cache.emplace(dev, d).first;
  }
  device = it->second;
  return true;
}

bool launch(const Device& device, const half* xT, const float* cnScale, const float* cnOffset,
            const half* wout, const float* zBias, const half* gate, const float* pairMask,
            half* z, void* nextNorm, bool nextIsF8, const float* nextW, const float* nextB,
            float2* statsOut, size_t rows, size_t ps, unsigned gn, unsigned gnp, cudaStream_t stream) {
  auto aligned = [](const void* p, unsigned n) { return !(reinterpret_cast<uintptr_t>(p) & (n - 1)); };
  if (!rows || ps < rows || ps > INT_MAX || (ps & 7) || (gnp && (!gn || gn > gnp || (size_t)gnp * gnp != rows)) ||
      !xT || !wout || !gate || !z || (!nextNorm && !statsOut) || !device.encode ||
      !aligned(xT, 16) || !aligned(wout, 16) || !aligned(gate, 8) || !aligned(z, 8) ||
      !aligned(cnScale, 4) || !aligned(cnOffset, 4) || !aligned(zBias, 16) || !aligned(pairMask, 4) ||
      !aligned(statsOut, 8) || !aligned(nextNorm, nextIsF8 ? 4 : 8) || !aligned(nextW, 16) || !aligned(nextB, 16))
    return false;
  Params p{};
  if (!map2D(device, p.x, xT, rows, 256, ps, 256) ||
      !map2D(device, p.w, wout, 256, Width, 256, Strip / 2)) return false;
  p.scale = cnScale; p.offset = cnOffset; p.bias = zBias; p.gate = gate; p.mask = pairMask; p.z = z;
  p.norm = nextNorm; p.nw = nextW; p.nb = nextB; p.stats = statsOut;
  p.rows = (unsigned)rows; p.gn = gn; p.gnp = gnp;
  const unsigned tiles = (p.rows + Rows - 1) / Rows, grid = (tiles + 1) & ~1u;
  if (!nextNorm) {
    triOutK<half, false><<<grid, Threads, Bytes, stream>>>(p);
  } else if (nextIsF8) {
    triOutK<__nv_fp8_e4m3, true><<<grid, Threads, Bytes, stream>>>(p);
  } else {
    triOutK<half, true><<<grid, Threads, Bytes, stream>>>(p);
  }
  return true;
}
}  // namespace tc5triout
#endif
