// The main MSA's column output and transition on Hopper. One CTA owns 128 rows through
// both residual adds. Keep outLn90's bf16 rounding and the transition's input rounding
// even though neither intermediate goes through global memory.
#pragma once

#ifndef LF_AF2_COLTR90
#define LF_AF2_COLTR90 1
#endif

// Portable builds can take host registrations from the generic PTX pass.
// Keep both launch specializations visible in every pass.
#if LF_AF2_COLTR90
namespace coltr90 {
using B = __nv_bfloat16;
constexpr int C = 256, I = 1024, BM = 128, NTHR = 384;
constexpr int SLOT = 32768, RES = 5 * SLOT, BARS = 7 * SLOT, SMEM = BARS + 128;
static_assert(SMEM <= 232448 && C == outln90::C && BM == msatr90::BM && BM == msatr90f8::BM);

struct Params {
  CUtensorMap o, wo, w1, w2;
  B* msa;
  const float *bo, *scale, *offset, *b1, *b2;
  float s1m, s2;
  int rows;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// The first eight rows of every warp live above the projection weight and can
// arrive under its GEMM. The next eight take the last slab of the retired weight.
__device__ __forceinline__ int residual(int warp, int r, int c) {
  return ((r < 8 ? 64 : 0) + 8 * warp + (r & 7)) * C + (c ^ ((r & 7) * 8));
}

// Two or four K slabs, exactly the 128-byte swizzle of the transition's input TMA.
template <bool E8>
__device__ __forceinline__ int xnByte(int r, int c) {
  int k = c * (E8 ? 1 : 2);
  return ((k / 128) * BM + r) * 128 + ((k & 127) ^ ((r & 7) * 16));
}

template <bool E8>
__device__ __forceinline__ void normalize(uint8_t* x, B* res, const Params& p, int warp, int lane) {
  const int c = lane * 8;
  float sc[8], of[8];
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
    *reinterpret_cast<float4*>(sc + i) = __ldg(reinterpret_cast<const float4*>(p.scale + c + i));
    *reinterpret_cast<float4*>(of + i) = __ldg(reinterpret_cast<const float4*>(p.offset + c + i));
  }
#pragma unroll 1
  for (int r = 0; r < 16; ++r) {
    const uint4 u = *reinterpret_cast<const uint4*>(res + residual(warp, r, c));
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    float v[8], s = 0.f, q = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b[i]);
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s += v[i];
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(~0u, s, d);
    const float mean = s / C;
#pragma unroll
    for (int i = 0; i < 8; ++i) { float d = v[i] - mean; q += d * d; }
    for (int d = 16; d; d >>= 1) q += __shfl_xor_sync(~0u, q, d);
    const float inv = rsqrtf(q / C + 1e-5f);
    uint4 packed;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float a = (v[i] - mean) * inv * sc[i] + of[i];
      const float b1 = (v[i+1] - mean) * inv * sc[i+1] + of[i+1];
      if constexpr (E8) {
        reinterpret_cast<uint16_t*>(&packed)[i/2] = outln90::e8x2(a * OLN_F8_SCALE, b1 * OLN_F8_SCALE);
      } else {
        reinterpret_cast<__nv_bfloat162*>(&packed)[i/2] = __floats2bfloat162_rn(a, b1);
      }
    }
    auto* dst = x + xnByte<E8>(warp * 16 + r, c);
    if constexpr (E8) *reinterpret_cast<uint2*>(dst) = make_uint2(packed.x, packed.y);
    else *reinterpret_cast<uint4*>(dst) = packed;
  }
}

template <bool E8>
__device__ __forceinline__ void weights(const Params& p, uint8_t* w, uint64_t* full, uint64_t* empty) {
  using namespace msatr90;
  constexpr int slots = E8 ? 4 : 3, width = E8 ? 128 : 64;
#pragma unroll 1
  for (int i = 0; i < 2 * I / width; ++i) {
    const int s = i % slots;
    if (i >= slots) barWait(empty + s, (i / slots - 1) & 1);
    barExpect(full + s, SLOT);
    const uint32_t addr = su(w + s * SLOT);
    if ((i & 1) == 0) {
#pragma unroll
      for (int j = 0; j < C / width; ++j)
        tma3(addr + j * width * 128, &p.w1, full + s, width * j, width * (i / 2));
    } else {
      tma3(addr, &p.w2, full + s, width * (i / 2), 0);
    }
  }
}

// A slice of 64 hidden channels, in the same register order as the two
// standalone kernels. In FP8 two slices share one pair of ring slots.
template <bool E8>
__device__ __forceinline__ void transition(const Params& p, uint8_t* x, uint8_t* w, uint64_t* full,
                                           uint64_t* empty, int cw, int lane, float (&out)[128]) {
  using namespace msatr90;
  constexpr int slots = E8 ? 4 : 3;
  const int q = lane & 3;
  const uint64_t dx = desc(su(x) + cw * 8192);
  float a[32];
  uint32_t h[E8 ? 2 : 4][4];
#pragma unroll
  for (int e = 0; e < 128; ++e) out[e] = 0.f;
  fenceF(out);
#pragma unroll 1
  for (int j = 0; j < 16; ++j) {
    const int i = E8 ? j & ~1 : j * 2;
    const int s1 = i % slots, s2 = (i + 1) % slots;
    const bool first = !E8 || !(j & 1), last = !E8 || (j & 1);
    if (first) barWait(full + s1, (i / slots) & 1);
    wgFence();
    const uint64_t dw1 = desc(su(w + s1 * SLOT) + (first ? 0 : 8192));
    if constexpr (E8) msatr90f8::upChainE8_64(a, dx, dw1);
    else upChain(a, dx, dw1);
    wgCommit();
    wgWait0();
    fenceF(a);
    if (j > 0) {
#pragma unroll
      for (int e = 0; e < (E8 ? 2 : 4); ++e) fenceR4(h[e]);
    }
    __syncwarp();
    if (lane == 0) {
      if (last) barArrive(empty + s1);
      if (first && j) barArrive(empty + (i - 1) % slots);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float2 bias = __ldg(reinterpret_cast<const float2*>(p.b1 + j * 64 + 8 * c + 2 * q));
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float u = a[4 * c + 2 * side], v = a[4 * c + 2 * side + 1];
        if constexpr (E8) {
          const float lo = fmaxf(fmaf(u, p.s1m, bias.x * f8m::MID_SCALE), 0.f);
          const float hi = fmaxf(fmaf(v, p.s1m, bias.y * f8m::MID_SCALE), 0.f);
          auto& word = h[c / 4][(c & 2) + side];
          const uint32_t pair = msatr90f8::e8x2(lo, hi);
          if (c & 1) word |= pair << 16;
          else word = pair;
        } else {
          h[c / 2][(c & 1) * 2 + side] = packH(fmaxf(u + bias.x, 0.f), fmaxf(v + bias.y, 0.f));
        }
      }
    }
    if (first) barWait(full + s2, ((i + 1) / slots) & 1);
    // A 128-channel E4M3 tile serves two iterations. Put the 64-byte
    // half-tile offset in the descriptor so both use the same RS chain.
    const uint64_t dw2 = desc(su(w + s2 * SLOT) + (first ? 0 : 64));
    const uint32_t lo = (uint32_t)dw2, hi = (uint32_t)(dw2 >> 32);
    wgFence();
    if constexpr (E8) {
      msatr90f8::mmaDownE8<0>(out, h[0], lo, hi);
      msatr90f8::mmaDownE8<32>(out, h[1], lo, hi);
    } else {
      mmaDown<0>(out, h[0], lo, hi); mmaDown<32>(out, h[1], lo, hi);
      mmaDown<64>(out, h[2], lo, hi); mmaDown<96>(out, h[3], lo, hi);
    }
    wgCommit();
  }
  wgWait0();
  fenceF(out);
#pragma unroll
  for (int e = 0; e < (E8 ? 2 : 4); ++e) fenceR4(h[e]);
}
#endif

// Layout in KiB     0       32      64                  160     192     224
// projection        |      O        |             Wo             | res0   |
// transition, bf16  |      xn       | 3 weight slots     | res1   | res0   |
// transition, e4m3  |  xn   |      4 weight slots        | res1   | res0   |
template <bool E8>
__global__ void __launch_bounds__(NTHR, 1) colTr90K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace msatr90;
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int slots = E8 ? 4 : 3;
  auto* wo = smem + 2 * SLOT;
  auto* w = smem + RES - slots * SLOT;
  auto* res = reinterpret_cast<B*>(smem + RES);
  auto* full = reinterpret_cast<uint64_t*>(smem + BARS);
  auto* empty = full + slots;
  auto* ready = empty + slots;
  auto* retired = ready + 1;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wg = __shfl_sync(~0u, tid >> 7, 0);
  const int cw = wg - 1, warp = (tid >> 5) - 4, g = lane >> 2, q = lane & 3;
  const int row0 = (int)blockIdx.x * BM;
  if (tid == 0) {
    for (int s = 0; s < slots; ++s) { barInit(full + s, 1); barInit(empty + s, 8); }
    barInit(ready, 1);
    barInit(retired, 8);
    barInitFence();
    barExpect(ready, 6 * SLOT);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      tma3(su(smem) + k * 16384, &p.o, ready, k * 64, row0);
      tma3(su(wo) + k * SLOT, &p.wo, ready, k * 64, 0);
    }
  }
  __syncthreads();
  const int c0 = lane * 8;
  auto getRows = [&](int start) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = start + i, row = row0 + 16 * warp + r;
      B* dst = res + residual(warp, r, c0);
      if (row < p.rows) outln90::cpAsync16(dst, p.msa + (size_t)row * C + c0);
      else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
    outln90::cpAsyncCommit();
  };
  // Keep the producer and consumers on separate paths after setmaxnreg.
  // Each consumer warp releases its projection operands after the WGMMA wait.
  if (wg == 0) {
    regsDec<40>();
    if (tid == 0) {
      barWait(retired, 0);
      weights<E8>(p, w, full, empty);
    }
    return;
  }
  regsInc<232>();
  float out[128];
  barWait(ready, 0);
  wgFence();
  outln90::gemmChain(out, desc(su(smem) + cw * 8192), desc(su(wo)));
  wgCommit();
  getRows(0);
  wgWait0();
  fenceF(out);
  __syncwarp();
  if (lane == 0) barArrive(retired);
  barWait(retired, 0);
  outln90::cpAsyncWait0();
  getRows(8);
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    if (side) outln90::cpAsyncWait0();
    __syncwarp();
#pragma unroll
    for (int c = 0; c < 32; ++c) {
      const int col = c * 8 + 2 * q;
      auto* dst = reinterpret_cast<__nv_bfloat162*>(res + residual(warp, g + side * 8, col));
      const float2 rf = __bfloat1622float2(*dst);
      const float2 b = __ldg(reinterpret_cast<const float2*>(p.bo + col));
      const int k = c * 4 + 2 * side;
      *dst = __floats2bfloat162_rn((out[k] + b.x) + rf.x, (out[k+1] + b.y) + rf.y);
    }
  }
  __syncwarp();
  normalize<E8>(smem, res, p, warp, lane);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  transition<E8>(p, smem, w, full, empty, cw, lane, out);

  // The residual is warp-private. Reuse it for contiguous final stores.
#pragma unroll
  for (int c = 0; c < 32; ++c) {
    const int col = c * 8 + 2 * q;
    const float2 b = __ldg(reinterpret_cast<const float2*>(p.b2 + col));
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      auto* dst = reinterpret_cast<__nv_bfloat162*>(res + residual(warp, g + side * 8, col));
      const float2 rf = __bfloat1622float2(*dst);
      const int k = c * 4 + 2 * side;
      float x = out[k], y = out[k+1];
      if constexpr (E8) { x = fmaf(x, p.s2, b.x); y = fmaf(y, p.s2, b.y); }
      else { x += b.x; y += b.y; }
      *dst = __floats2bfloat162_rn(rf.x + x, rf.y + y);
    }
  }
  __syncwarp();
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int row = row0 + 16 * warp + r;
    if (row < p.rows)
      *reinterpret_cast<uint4*>(p.msa + (size_t)row * C + c0) = *reinterpret_cast<const uint4*>(res + residual(warp, r, c0));
  }
#endif
}

template <bool E8>
inline bool run(const B* o, const half* wo, const float* bo, B* msa, size_t rows,
                const std::string& T, int blk) {
  if (!outln90::on() || !(E8 ? msatr90f8::on() : msatr90::on()) || AF2_TIGHT || lfmath::allowApprox() ||
      fl90::PV_HACC_HOLD || fl90::PV_HACC_OFF || rows <= 2048 || rows > 0x7fffffffU ||
      !fitsSmem(SMEM) || dimW(T + "/transition1/weights", 2) != I || (E8 && LF_FP8_EMULATE)) return false;
  // As in outln90 and msatr90f8, a cache miss under capture declines the fusion.
  // The preceding eager pass visits this same call before capture in foldInput.
  static LF_TLS bool attr = false;
  if (!attr) {
    cudaStreamCaptureStatus cs;
    if (cudaStreamIsCapturing(STREAM, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
    smemAttrNamed(colTr90K<E8>, SMEM, "coltr90::colTr90K");
    attr = true;
  }
  const B* wk = outln90::wKmOf(bf16Of(wo, C * C));
  if (!wk) return false;
  Params p{};
  p.o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, o, { C, rows, 1 }, { C * 2, rows * C * 2 },
                   { 64, BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.wo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, wk, { C, C, 1 }, { C * 2, C * C * 2 },
                    { 64, C, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const half *w1 = PH(T + "/transition1/weights", blk), *w2 = PH(T + "/transition2/weights", blk);
  const void *a, *b;
  if constexpr (E8) {
    const std::string key = T + "#" + std::to_string(blk);
    const auto& u = f8m::weight(key + "/w1", w1, C, I);
    const auto& v = f8m::weight(key + "/w2", w2, I, C);
    a = u.wt;
    b = msatr90f8::w2PermOf(reinterpret_cast<const uint8_t*>(v.wt));
    if (!b) return false;
    p.s1m = (u.inv / f8m::XN_SCALE) * f8m::MID_SCALE;
    p.s2 = v.inv / f8m::MID_SCALE;
  } else {
    a = msatr90::w1Of(w1);
    b = msatr90::w2Of(w2);
  }
  constexpr auto kind = E8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  constexpr int bytes = E8 ? 1 : 2, width = E8 ? 128 : 64;
  p.w1 = tc5a::map3(kind, a, { C, I, 1 }, { C * bytes, I * C * bytes }, { width, width, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.w2 = tc5a::map3(E8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_FLOAT16, b,
                    { I, C, 1 }, { I * bytes, I * C * bytes }, { width, C, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bo = bo; p.msa = msa; p.rows = (int)rows;
  p.scale = P(T + "/input_layer_norm/scale", blk); p.offset = P(T + "/input_layer_norm/offset", blk);
  p.b1 = P(T + "/transition1/bias", blk); p.b2 = P(T + "/transition2/bias", blk);
  colTr90K<E8><<<(unsigned)((rows + BM - 1) / BM), NTHR, SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
  return true;
}
}  // namespace coltr90
#endif
