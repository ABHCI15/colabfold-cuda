// Multi-wave SM90 path from C298 (WARP, e8adce41). One 128-thread CTA per subset, sample and head pair.
// The caller chooses the byte layout before the producer launches. All loads from that producer follow PDL_WAIT.
#pragma once
#if LF_ATOM_ATT_E8 && defined(LF_ATOM90_TU)
namespace atomatt90 {
struct ParamsE8 {
  CUtensorMap mKv8;       // uint8_t [256][live rows][samples], box [64][128][1], 64-byte swizzle
  const uint8_t* qg8;     // [qRows][256] uint8_t: [0..127]=Q e4m3 pre-folded, [128..255]=u8 sigmoid gate
  const half* plH;        // [subsets][4][32][128] half
  half* out;
  int subsets, kBase, kLo, kHi; float outScale;
  int qRows; unsigned* ovf;
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint16_t packE8H2(uint32_t h2) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h2));
  return e;
}
__device__ __forceinline__ uint32_t unpackE8H2(uint16_t e) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h) : "h"(e));
  return h;
}
__device__ __forceinline__ uint32_t decGate2(uint16_t u) {
  uint32_t h;
  asm("prmt.b32 %0, %1, 0x00640064, 0x6140;\n" : "=r"(h) : "r"((uint32_t)u));
  __half2 h2; memcpy(&h2, &h, 4);
  __half2 s = __hfma2(h2, __float2half2_rn(1.f / 255.f), __float2half2_rn(-1024.f / 255.f));
  uint32_t r; memcpy(&r, &s, 4);
  return r;
}
__device__ __forceinline__ uint32_t prmtB32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ void mmaQK128E8H(uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                 "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
                 "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
template <int SD>
__device__ __forceinline__ void mmaPV64E8(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, %37, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD));
}
#endif

// QK accumulates into the packed half bias. Quantize P at x256 and accumulate both its sum and PV in float.
__global__ void __launch_bounds__(128, 6) atomAttentionWg90E8K(const __grid_constant__ ParamsE8 p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int wiw = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sample = (int)blockIdx.y;
  const int ss     = p.subsets - 1 - (int)blockIdx.z;
  const int hBase  = (int)blockIdx.x * 2;
  const int h = hBase + (wiw >> 1);
  const uint32_t i0 = (uint32_t)(sample * p.subsets + ss) * 32u + (uint32_t)((wiw & 1) * 16 + g);
  uint8_t* sK8  = smem;
  uint8_t* sV8  = smem + 8192;
  uint8_t* sVT8 = smem + 16384;
  uint64_t* bK = reinterpret_cast<uint64_t*>(smem + 24576);
  uint64_t* bV = bK + 1;
  if (tid == 0) {
    barInit(bK, 1); barInit(bV, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  uint32_t sh[32];
  const uint2* pl2 = reinterpret_cast<const uint2*>(p.plH) + (((size_t)ss * 4 + h) * 32 + (wiw & 1) * 16) * 32 + lane;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) { const uint2 u = __ldg(pl2 + nt * 32); sh[2 * nt] = u.x; sh[2 * nt + 1] = u.y; }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
    const int ks = min(max(ss * 32 + p.kBase, p.kLo), p.kHi);
    barExpect(bK, 8192);
    tma3(su(sK8), &p.mKv8, bK, hBase * 32, ks, sample);
    barExpect(bV, 8192);
    tma3(su(sV8), &p.mKv8, bV, 128 + hBase * 32, ks, sample);
  }
  {
    const uint8_t* qrow8 = p.qg8 + (size_t)i0 * 256 + h * 32;
    const uint32_t qa0 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + tig * 4));
    const uint32_t qa1 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + 8 * 256 + tig * 4));
    const uint32_t qa2 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + 16 + tig * 4));
    const uint32_t qa3 = __ldg(reinterpret_cast<const uint32_t*>(qrow8 + 8 * 256 + 16 + tig * 4));
    const bool topH = (wiw < 2);
    uint32_t a0[4] = { topH ? qa0 : 0u, topH ? qa1 : 0u, topH ? qa2 : 0u, topH ? qa3 : 0u };
    uint32_t a1[4] = { topH ? 0u : qa0, topH ? 0u : qa1, topH ? 0u : qa2, topH ? 0u : qa3 };
    barWait(bK, 0);
    const uint32_t uK = su(sK8);
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a0[j]), "+r"(a1[j]));
    wgFence();
    mmaQK128E8H(sh, a0, desc64(uK + 0));
    mmaQK128E8H(sh, a1, desc64(uK + 32));
    wgCommit();
    if (wiw < 2 && tig == 0) {
      asm volatile("prefetch.global.L1 [%0];\n prefetch.global.L1 [%1];\n"
                   :: "l"(p.qg8 + (size_t)i0 * 256 + 128 + hBase * 32),
                      "l"(p.qg8 + (size_t)(i0 + 8u) * 256 + 128 + hBase * 32));
    }
    wgWait0();
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(sh[i]));
  // Packed logit biases are finite. A negative overflow could disappear in exp2.
  const int qpos = ss * 32 + (wiw & 1) * 16 + g;
  const bool live0 = qpos < p.qRows, live1 = qpos + 8 < p.qRows;
  uint32_t bad0 = 0, bad1 = 0;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    bad0 |= (sh[2 * nt] & 0x7c007c00u) + 0x04000400u;
    bad1 |= (sh[2 * nt + 1] & 0x7c007c00u) + 0x04000400u;
  }
  if (((live0 ? bad0 : 0u) | (live1 ? bad1 : 0u)) & 0x80008000u) atomicExch(p.ovf, 1u);
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  uint32_t x0 = sh[0], x1 = sh[1];
#pragma unroll
  for (int nt = 1; nt < 16; ++nt) { x0 = hmax2(x0, sh[2 * nt]); x1 = hmax2(x1, sh[2 * nt + 1]); }
  const float2 e0 = __half22float2(toH2(x0)), e1 = __half22float2(toH2(x1));
  float m0 = fmaxf(e0.x, e0.y), m1 = fmaxf(e1.x, e1.y);
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  const uint32_t mh0 = pack2(m0, m0), mh1 = pack2(m1, m1);
  constexpr uint32_t k256 = 0x5c005c00u; // (256.f, 256.f) in f16
  float l0 = 0.f, l1 = 0.f;
  uint32_t pa8[4][4];
  auto addE8 = [&](uint16_t e, float& acc) __attribute__((always_inline)) {
    const float2 f = __half22float2(toH2(unpackE8H2(e)));
    acc += f.x + f.y;
  };
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    uint16_t e0 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 0], mh0)), k256));
    uint16_t e2 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 2], mh0)), k256));
    pa8[t][0] = (uint32_t)e0 | ((uint32_t)e2 << 16);
    addE8(e0, l0); addE8(e2, l0);
    e0 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 4], mh0)), k256));
    e2 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 6], mh0)), k256));
    pa8[t][2] = (uint32_t)e0 | ((uint32_t)e2 << 16);
    addE8(e0, l0); addE8(e2, l0);
    uint16_t e1 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 1], mh1)), k256));
    uint16_t e3 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 3], mh1)), k256));
    pa8[t][1] = (uint32_t)e1 | ((uint32_t)e3 << 16);
    addE8(e1, l1); addE8(e3, l1);
    e1 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 5], mh1)), k256));
    e3 = packE8H2(hmul2(ex2h2(hsub2(sh[8 * t + 7], mh1)), k256));
    pa8[t][3] = (uint32_t)e1 | ((uint32_t)e3 << 16);
    addE8(e1, l1); addE8(e3, l1);
  }
  barWait(bV, 0);
  // Transpose sV8 [128 keys][64 d] (SWIZZLE_64B) -> sVT8 [64 d][128 keys] (SWIZZLE_128B + PERM16)
  {
    const uint32_t kg = (uint32_t)(tid >> 4), dg = (uint32_t)(tid & 15);
    const uint32_t kBase = kg * 16u, dBase = dg * 4u;
    const uint32_t dChunk = dg >> 2, dIn16 = (dg & 3u) << 2;
    auto ldV = [&](uint32_t k) __attribute__((always_inline)) -> uint32_t {
      const uint32_t row = kBase + k;
      return *reinterpret_cast<const uint32_t*>(sV8 + row * 64u + ((dChunk ^ ((row >> 1) & 3u)) << 4) + dIn16);
    };
    const uint32_t dst0 = (dBase + 0u) * 128u + ((kg ^ ((dBase + 0u) & 7u)) << 4);
    const uint32_t dst1 = (dBase + 1u) * 128u + ((kg ^ ((dBase + 1u) & 7u)) << 4);
    const uint32_t dst2 = (dBase + 2u) * 128u + ((kg ^ ((dBase + 2u) & 7u)) << 4);
    const uint32_t dst3 = (dBase + 3u) * 128u + ((kg ^ ((dBase + 3u) & 7u)) << 4);
#pragma unroll 1
    for (uint32_t a = 0; a < 4; ++a) {
      const uint32_t r0 = ldV(2u * a), r1 = ldV(2u * a + 1u), r2 = ldV(8u + 2u * a), r3 = ldV(9u + 2u * a);
      const uint32_t t0 = prmtB32(r0, r1, 0x5140u);
      const uint32_t t1 = prmtB32(r2, r3, 0x5140u);
      const uint32_t t2 = prmtB32(r0, r1, 0x7362u);
      const uint32_t t3 = prmtB32(r2, r3, 0x7362u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst0 + a * 4u) = prmtB32(t0, t1, 0x5410u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst1 + a * 4u) = prmtB32(t0, t1, 0x7632u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst2 + a * 4u) = prmtB32(t2, t3, 0x5410u);
      *reinterpret_cast<uint32_t*>(sVT8 + dst3 + a * 4u) = prmtB32(t2, t3, 0x7632u);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const uint32_t uVT = su(sVT8);
  float o[32] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 4; ++k) asm volatile("" : "+r"(pa8[j][k]));
  wgFence();
  mmaPV64E8<0>(o, pa8[0], desc128(uVT + 0));
  mmaPV64E8<1>(o, pa8[1], desc128(uVT + 32));
  mmaPV64E8<1>(o, pa8[2], desc128(uVT + 64));
  mmaPV64E8<1>(o, pa8[3], desc128(uVT + 96));
  wgCommit();
  uint16_t ga8[4], gb8[4];
  const uint8_t* grow = p.qg8 + (size_t)i0 * 256 + 128 + h * 32 + tig * 2;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    ga8[et] = __ldg(reinterpret_cast<const uint16_t*>(grow + et * 8));
    gb8[et] = __ldg(reinterpret_cast<const uint16_t*>(grow + 8 * 256 + et * 8));
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(p.outScale, l0);
  const float inv1 = fdividef(p.outScale, l1);
  wgWait0();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i]));
  const bool topH = (wiw < 2);
  uint32_t lo[4], hi[4];
  uint32_t ovfBits = 0u;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    const float x0 = topH ? o[4 * et] : o[16 + 4 * et], x1 = topH ? o[4 * et + 1] : o[16 + 4 * et + 1];
    const float y0 = topH ? o[4 * et + 2] : o[16 + 4 * et + 2], y1 = topH ? o[4 * et + 3] : o[16 + 4 * et + 3];
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(lo[et]) : "r"(pack2(x0 * inv0, x1 * inv0)), "r"(decGate2(ga8[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hi[et]) : "r"(pack2(y0 * inv1, y1 * inv1)), "r"(decGate2(gb8[et])));
    if (!live0) lo[et] = 0u;
    if (!live1) hi[et] = 0u;
    ovfBits |= (((lo[et] & 0x7c007c00u) + 0x04000400u) | ((hi[et] & 0x7c007c00u) + 0x04000400u));
  }
  if (ovfBits & 0x80008000u) atomicExch(p.ovf, 1u);
  uint8_t* sOut = sK8 + wiw * 1024;
  const uint32_t sm = su(sOut + (lane & 7) * 64 + ((lane >> 3) ^ ((lane >> 1) & 3)) * 16);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm), "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]) : "memory");
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(sm + 512), "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]) : "memory");
  __syncwarp();
  const uint8_t* rp = sOut + g * 64 + (tig ^ ((g >> 1) & 3)) * 16;
  *reinterpret_cast<uint4*>(p.out + (size_t)i0 * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp);
  *reinterpret_cast<uint4*>(p.out + (size_t)(i0 + 8u) * 128 + h * 32 + tig * 8) = *reinterpret_cast<const uint4*>(rp + 512);
#else
  (void)p;
  if (threadIdx.x == 0) __trap();
#endif
}

void tu_launchAtomE8(const half* qg, const half* kv, size_t q1, const half* pl, half* out,
                     int subsets, int ns, float scale, const Windows& w, const ByteOut& bytes,
                     cudaStream_t stream, bool usePdl) {
  gStream = stream;
  gPdl = usePdl;
  ParamsE8 p{};
  p.mKv8 = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv, {256, (uint64_t)bytes.kvRows, (uint64_t)ns},
                            {256, (uint64_t)q1 * 256}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
  p.qg8 = reinterpret_cast<const uint8_t*>(qg);
  p.plH = pl; p.out = out; p.qRows = bytes.qRows; p.ovf = bytes.ovf;
  p.subsets = subsets; p.kBase = w.kBase; p.kLo = w.kLo; p.kHi = w.kHi;
  p.outScale = scale * KV_INV;
  const dim3 grid(2u, (unsigned)ns, (unsigned)subsets);
  constexpr size_t smem = 3 * 8192 + 64;
  if (usePdl) pdlLaunch(atomAttentionWg90E8K, grid, dim3(128), smem, p);
  else atomAttentionWg90E8K<<<grid, 128, smem, STREAM>>>(p);
}
}  // namespace atomatt90
#endif
