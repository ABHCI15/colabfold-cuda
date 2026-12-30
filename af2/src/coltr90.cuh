// The main MSA's column output and transition on Hopper. One CTA owns 128 rows through
// both residual adds. Keep outLn90's bf16 rounding and the transition's input rounding
// even though neither intermediate goes through global memory.
#pragma once
#include "../../af3/src/kshard.h"

#ifndef LF_AF2_COLTR90
#define LF_AF2_COLTR90 1
#endif
#ifndef LF_AF2_COLTR90_E8
#define LF_AF2_COLTR90_E8 1
#endif
#ifndef LF_AF2_COLTR90_PIPE
#define LF_AF2_COLTR90_PIPE 1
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
  float so, s1m, s2;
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

template <bool E8, bool OE8 = false>
__device__ __forceinline__ void weights(const Params& p, uint8_t* w, uint64_t* full, uint64_t* empty,
                                        uint64_t* retired) {
  static_assert(!OE8 || E8);
  static_assert(I % 128 == 0);
  using namespace msatr90;
  constexpr int slots = E8 ? 4 : 3, width = E8 ? 128 : 64;
  if constexpr (!OE8) barWait(retired, 0);
#if LF_AF2_COLTR90_PIPE
  if constexpr (!E8) {
    uint32_t idx = 0;
    const uint32_t sWu = su(w);
    auto loadW1 = [&](int hc) __attribute__((always_inline)) {
      const int s = idx % slots;
      const uint32_t u = idx / slots;
      ++idx;
      if (u > 0) barWait(empty + s, (u - 1) & 1);
      barExpect(full + s, SLOT);
      const uint32_t addr = sWu + s * SLOT;
#pragma unroll
      for (int j = 0; j < C / width; ++j)
        tma3(addr + j * width * 128, &p.w1, full + s, width * j, width * hc);
    };
    auto loadW2 = [&](int hc) __attribute__((always_inline)) {
      const int s = idx % slots;
      const uint32_t u = idx / slots;
      ++idx;
      if (u > 0) barWait(empty + s, (u - 1) & 1);
      barExpect(full + s, SLOT);
      tma3(sWu + s * SLOT, &p.w2, full + s, width * hc, 0);
    };
#pragma unroll 1
    for (int hc = 0; hc < I / width; hc += 2) {
      loadW1(hc);
      loadW1(hc + 1);
      loadW2(hc);
      loadW2(hc + 1);
    }
  } else
#endif
  {
#pragma unroll 1
    for (int i = 0; i < 2 * I / width; ++i) {
      if constexpr (OE8) {
        if (i == 2) barWait(retired, 0);
      }
      const int s = i % slots;
      const int ps = OE8 ? ((s + 2) & 3) : s;
      if (i >= slots) barWait(empty + s, (i / slots - 1) & 1);
      barExpect(full + s, SLOT);
      const uint32_t addr = su(w + ps * SLOT);
      if ((i & 1) == 0) {
#pragma unroll
        for (int j = 0; j < C / width; ++j)
          tma3(addr + j * width * 128, &p.w1, full + s, width * j, width * (i / 2));
      } else {
        tma3(addr, &p.w2, full + s, width * (i / 2), 0);
      }
    }
  }
}

// A slice of 64 hidden channels, in the same register order as the two
// standalone kernels. In FP8 two slices share one pair of ring slots.
template <bool E8, bool OE8 = false>
__device__ __forceinline__ void transition(const Params& p, uint8_t* x, uint8_t* w, uint64_t* full,
                                           uint64_t* empty, int cw, int lane, float (&out)[128]) {
  static_assert(!OE8 || E8);
  using namespace msatr90;
  constexpr int slots = E8 ? 4 : 3;
  const int q = lane & 3;
  const uint64_t dx = desc(su(x) + cw * 8192);
#pragma unroll
  for (int e = 0; e < 128; ++e) out[e] = 0.f;
  fenceF(out);
#if LF_AF2_COLTR90_PIPE
  const uint32_t sWu = su(w);
  if constexpr (E8) {
    float a0[32], a1[32];
    uint32_t hf8[2][2][4];
    auto quantHalf = [&](uint32_t (&hf)[2][4], const float (&a)[32], int base) __attribute__((always_inline)) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + base + 8 * c0 + 2 * q));
          const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + base + 8 * c1 + 2 * q));
          const float b0x = u0.x * f8m::MID_SCALE, b0y = u0.y * f8m::MID_SCALE;
          const float b1x = u1.x * f8m::MID_SCALE, b1y = u1.y * f8m::MID_SCALE;
          const float r00 = fmaxf(fmaf(a[4 * c0 + 0], p.s1m, b0x), 0.f);
          const float r01 = fmaxf(fmaf(a[4 * c0 + 1], p.s1m, b0y), 0.f);
          const float r10 = fmaxf(fmaf(a[4 * c1 + 0], p.s1m, b1x), 0.f);
          const float r11 = fmaxf(fmaf(a[4 * c1 + 1], p.s1m, b1y), 0.f);
          const float r20 = fmaxf(fmaf(a[4 * c0 + 2], p.s1m, b0x), 0.f);
          const float r21 = fmaxf(fmaf(a[4 * c0 + 3], p.s1m, b0y), 0.f);
          const float r30 = fmaxf(fmaf(a[4 * c1 + 2], p.s1m, b1x), 0.f);
          const float r31 = fmaxf(fmaf(a[4 * c1 + 3], p.s1m, b1y), 0.f);
          hf[sl][2 * hh]     = msatr90f8::e8x2(r00, r01) | (msatr90f8::e8x2(r10, r11) << 16);
          hf[sl][2 * hh + 1] = msatr90f8::e8x2(r20, r21) | (msatr90f8::e8x2(r30, r31) << 16);
        }
      }
    };
    auto runSlice = [&](int j, auto hasPrevTag) __attribute__((always_inline)) {
      constexpr bool HAS_PREV = decltype(hasPrevTag)::value;
      const int idx = 2 * j;
      const int s1 = idx & 3, s2 = (idx + 1) & 3, sPrev = (idx - 1) & 3;
      const int ps1 = OE8 ? ((s1 + 2) & 3) : s1, ps2 = OE8 ? ((s2 + 2) & 3) : s2;
      const uint32_t ph = (uint32_t)(idx >> 2) & 1u;
      barWait(full + s1, ph);
      wgFence();
      msatr90f8::upChainE8_64(a0, dx, desc(sWu + ps1 * SLOT));
      wgCommit();
      if constexpr (HAS_PREV) {
        wgWait1();
        fenceR4(hf8[1][0]); fenceR4(hf8[1][1]);
        __syncwarp();
        if (lane == 0) barArrive(empty + sPrev);
      }
      wgFence();
      msatr90f8::upChainE8_64(a1, dx, desc(sWu + ps1 * SLOT + 8192));
      wgCommit();
      wgWait1();
      fenceF(a0);
      quantHalf(hf8[0], a0, 128 * j);
      barWait(full + s2, ph);
      const uint64_t dw2 = desc(sWu + ps2 * SLOT);
      const uint32_t lo = (uint32_t)dw2, hi = (uint32_t)(dw2 >> 32);
      wgFence();
      msatr90f8::mmaDownE8<0>(out, hf8[0][0], lo, hi);
      msatr90f8::mmaDownE8<32>(out, hf8[0][1], lo, hi);
      wgCommit();
      wgWait1();
      fenceF(a1);
      __syncwarp();
      if (lane == 0) barArrive(empty + s1);
      quantHalf(hf8[1], a1, 128 * j + 64);
      wgFence();
      msatr90f8::mmaDownE8<64>(out, hf8[1][0], lo, hi);
      msatr90f8::mmaDownE8<96>(out, hf8[1][1], lo, hi);
      wgCommit();
      wgWait1();
      fenceR4(hf8[0][0]); fenceR4(hf8[0][1]);
    };
    runSlice(0, std::integral_constant<bool, false>{});
#pragma unroll 1
    for (int j = 1; j < I / 128; ++j) {
      runSlice(j, std::integral_constant<bool, true>{});
    }
    wgWait0();
    fenceF(out);
    fenceR4(hf8[1][0]); fenceR4(hf8[1][1]);
  } else {
    float a0[32], a1[32];
    uint32_t hf0[4][4], hf1[4][4];
    uint32_t idx = 0;
    auto issueUp = [&](float (&dst)[32], int& slotOut) __attribute__((always_inline)) {
      const int s = idx % slots;
      const uint32_t ph = (idx / slots) & 1u;
      ++idx;
      barWait(full + s, ph);
      wgFence();
      upChain(dst, dx, desc(sWu + s * SLOT));
      wgCommit();
      slotOut = s;
    };
    auto reluPack = [&](uint32_t (&hf)[4][4], const float (&a)[32], int hc) __attribute__((always_inline)) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + 64 * hc + 8 * c0 + 2 * q));
        const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + 64 * hc + 8 * c1 + 2 * q));
        hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
        hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
        hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
        hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
      }
    };
    auto issueDown = [&](uint32_t (&hf)[4][4], int& slotOut) __attribute__((always_inline)) {
      const int s = idx % slots;
      const uint32_t ph = (idx / slots) & 1u;
      ++idx;
      barWait(full + s, ph);
      const uint64_t dw2 = desc(sWu + s * SLOT);
      const uint32_t lo = (uint32_t)dw2, hi = (uint32_t)(dw2 >> 32);
      wgFence();
      mmaDown<0>(out, hf[0], lo, hi); mmaDown<32>(out, hf[1], lo, hi);
      mmaDown<64>(out, hf[2], lo, hi); mmaDown<96>(out, hf[3], lo, hi);
      wgCommit();
      slotOut = s;
    };
    int s2Prev = -1;
    auto runPair = [&](int hc, auto hasPrevTag) __attribute__((always_inline)) {
      constexpr bool HAS_PREV = decltype(hasPrevTag)::value;
      int s1a, s1b, s2a;
      issueUp(a0, s1a);
      if constexpr (HAS_PREV) {
        wgWait1();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf1[s]);
        __syncwarp();
        if (lane == 0) barArrive(empty + s2Prev);
      }
      issueUp(a1, s1b);
      wgWait1();
      fenceF(a0);
      __syncwarp();
      if (lane == 0) barArrive(empty + s1a);
      reluPack(hf0, a0, hc);
      issueDown(hf0, s2a);
      wgWait1();
      fenceF(a1);
      __syncwarp();
      if (lane == 0) barArrive(empty + s1b);
      reluPack(hf1, a1, hc + 1);
      issueDown(hf1, s2Prev);
      wgWait1();
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf0[s]);
      __syncwarp();
      if (lane == 0) barArrive(empty + s2a);
    };
    runPair(0, std::integral_constant<bool, false>{});
#pragma unroll 1
    for (int hc = 2; hc < I / 64; hc += 2) {
      runPair(hc, std::integral_constant<bool, true>{});
    }
    wgWait0();
    fenceF(out);
#pragma unroll
    for (int s = 0; s < 4; ++s) fenceR4(hf1[s]);
  }
#else
  float a[32];
  uint32_t h[E8 ? 2 : 4][4];
#pragma unroll 1
  for (int j = 0; j < 16; ++j) {
    const int i = E8 ? j & ~1 : j * 2;
    const int s1 = i % slots, s2 = (i + 1) % slots;
    const int ps1 = OE8 ? ((s1 + 2) & 3) : s1, ps2 = OE8 ? ((s2 + 2) & 3) : s2;
    const bool first = !E8 || !(j & 1), last = !E8 || (j & 1);
    if (first) barWait(full + s1, (i / slots) & 1);
    wgFence();
    const uint64_t dw1 = desc(su(w + ps1 * SLOT) + (first ? 0 : 8192));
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
    const uint64_t dw2 = desc(su(w + ps2 * SLOT) + (first ? 0 : 64));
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
#endif
}
#if LF_AF2_COLTR90_E8
#define CTR8_REGS \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
  "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
  "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
  "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63," \
  "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79," \
  "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95," \
  "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111," \
  "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}"
#define CTR8_OUTS(R) \
  R(d[0]),R(d[1]),R(d[2]),R(d[3]),R(d[4]),R(d[5]),R(d[6]),R(d[7]), \
  R(d[8]),R(d[9]),R(d[10]),R(d[11]),R(d[12]),R(d[13]),R(d[14]),R(d[15]), \
  R(d[16]),R(d[17]),R(d[18]),R(d[19]),R(d[20]),R(d[21]),R(d[22]),R(d[23]), \
  R(d[24]),R(d[25]),R(d[26]),R(d[27]),R(d[28]),R(d[29]),R(d[30]),R(d[31]), \
  R(d[32]),R(d[33]),R(d[34]),R(d[35]),R(d[36]),R(d[37]),R(d[38]),R(d[39]), \
  R(d[40]),R(d[41]),R(d[42]),R(d[43]),R(d[44]),R(d[45]),R(d[46]),R(d[47]), \
  R(d[48]),R(d[49]),R(d[50]),R(d[51]),R(d[52]),R(d[53]),R(d[54]),R(d[55]), \
  R(d[56]),R(d[57]),R(d[58]),R(d[59]),R(d[60]),R(d[61]),R(d[62]),R(d[63]), \
  R(d[64]),R(d[65]),R(d[66]),R(d[67]),R(d[68]),R(d[69]),R(d[70]),R(d[71]), \
  R(d[72]),R(d[73]),R(d[74]),R(d[75]),R(d[76]),R(d[77]),R(d[78]),R(d[79]), \
  R(d[80]),R(d[81]),R(d[82]),R(d[83]),R(d[84]),R(d[85]),R(d[86]),R(d[87]), \
  R(d[88]),R(d[89]),R(d[90]),R(d[91]),R(d[92]),R(d[93]),R(d[94]),R(d[95]), \
  R(d[96]),R(d[97]),R(d[98]),R(d[99]),R(d[100]),R(d[101]),R(d[102]),R(d[103]), \
  R(d[104]),R(d[105]),R(d[106]),R(d[107]),R(d[108]),R(d[109]),R(d[110]),R(d[111]), \
  R(d[112]),R(d[113]),R(d[114]),R(d[115]),R(d[116]),R(d[117]),R(d[118]),R(d[119]), \
  R(d[120]),R(d[121]),R(d[122]),R(d[123]),R(d[124]),R(d[125]),R(d[126]),R(d[127])
template <int OFFA, int OFFB, int SD>
__device__ __forceinline__ void mmaE8_256(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
                 "add.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
                 "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
                 "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 " CTR8_REGS ", da, db, 0, 1, 1;\n}\n"
                 : CTR8_OUTS("=f")
                 : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile("{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n"
                 "add.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
                 "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
                 "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 " CTR8_REGS ", da, db, 1, 1, 1;\n}\n"
                 : CTR8_OUTS("+f")
                 : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
#undef CTR8_OUTS
#undef CTR8_REGS
template <int... I>
__device__ __forceinline__ void chainE8_256_(float (&acc)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi,
                                             std::integer_sequence<int, I...>) {
  (mmaE8_256<(I >> 2) * 16384 + (I & 3) * 32, (I >> 2) * 32768 + (I & 3) * 32, I == 0 ? 0 : 1>(
       acc, alo, ahi, blo, bhi), ...);
}
__device__ __forceinline__ void chainE8_256(float (&acc)[128], uint64_t da, uint64_t db) {
  chainE8_256_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32),
               std::make_integer_sequence<int, 8>{});
}
#endif
#endif

// Layout in KiB     0       32      64      96     128     160     192     224
// projection (bf16) |      O        |             Wo               | res0  |
// projection (e4m3) |  O8   |      Wo8      |  w[2] |  w[3] | res1 | res0  |
// transition, bf16  |      xn       | 3 weight slots        | res1 | res0  |
// transition, e4m3  |  xn   |  w[0] |  w[1] |  w[2] |  w[3] | res1 | res0  |
template <bool E8, bool OE8 = false>
__global__ void __launch_bounds__(NTHR, 1) colTr90K(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using namespace msatr90;
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int slots = E8 ? 4 : 3;
  auto* wo = smem + (OE8 ? SLOT : 2 * SLOT);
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
    if constexpr (OE8) {
      barExpect(ready, 3 * SLOT);
      tma3(su(smem),         &p.o,  ready, 0,   row0);
      tma3(su(smem) + 16384, &p.o,  ready, 128, row0);
      tma3(su(wo),           &p.wo, ready, 0,   0);
      tma3(su(wo) + SLOT,    &p.wo, ready, 128, 0);
    } else {
      barExpect(ready, 6 * SLOT);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        tma3(su(smem) + k * 16384, &p.o, ready, k * 64, row0);
        tma3(su(wo) + k * SLOT, &p.wo, ready, k * 64, 0);
      }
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
    if (tid == 0) weights<E8, OE8>(p, w, full, empty, retired);
    return;
  }
  regsInc<232>();
  float out[128];
  barWait(ready, 0);
  wgFence();
#if LF_AF2_COLTR90_E8
  if constexpr (OE8) chainE8_256(out, desc(su(smem) + cw * 8192), desc(su(wo)));
  else
#endif
  outln90::gemmChain(out, desc(su(smem) + cw * 8192), desc(su(wo)));
  wgCommit();
  getRows(0);
  if constexpr (OE8) getRows(8);
  wgWait0();
  fenceF(out);
  __syncwarp();
  if (lane == 0) barArrive(retired);
  barWait(retired, 0);
  outln90::cpAsyncWait0();
  if constexpr (!OE8) getRows(8);
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    if (side && !OE8) outln90::cpAsyncWait0();
    __syncwarp();
#pragma unroll
    for (int c = 0; c < 32; ++c) {
      const int col = c * 8 + 2 * q;
      auto* dst = reinterpret_cast<__nv_bfloat162*>(res + residual(warp, g + side * 8, col));
      const float2 rf = __bfloat1622float2(*dst);
      const float2 b = __ldg(reinterpret_cast<const float2*>(p.bo + col));
      const int k = c * 4 + 2 * side;
      if constexpr (OE8) {
        *dst = __floats2bfloat162_rn(fmaf(out[k], p.so, b.x) + rf.x, fmaf(out[k+1], p.so, b.y) + rf.y);
      } else {
        *dst = __floats2bfloat162_rn((out[k] + b.x) + rf.x, (out[k+1] + b.y) + rf.y);
      }
    }
  }
  __syncwarp();
  normalize<E8>(smem, res, p, warp, lane);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
  transition<E8, OE8>(p, smem, w, full, empty, cw, lane, out);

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
#else
;
#endif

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

#if LF_AF2_COLTR90_E8
struct E8Plan {
  const float *scale = nullptr, *offset = nullptr, *b1 = nullptr, *b2 = nullptr;
  bool ok = false;
};

inline E8Plan prepareE8(const uint8_t* o8, const f8m::W& wo8, const float* bo, const B* msa, size_t rows,
                        const std::string& T, int blk) {
  E8Plan pl{};
  if (!outln90::on() || !msatr90f8::on() || AF2_TIGHT || lfmath::allowApprox() ||
      fl90::PV_HACC_HOLD || fl90::PV_HACC_OFF || rows <= 2048 || rows > 0x7fffffffU ||
      !fitsSmem(SMEM) || dimW(T + "/transition1/weights", 2) != I || LF_FP8_EMULATE) return pl;
  pl.scale = P(T + "/input_layer_norm/scale", blk);
  pl.offset = P(T + "/input_layer_norm/offset", blk);
  pl.b1 = P(T + "/transition1/bias", blk);
  pl.b2 = P(T + "/transition2/bias", blk);
  if ((((uintptr_t)o8 | (uintptr_t)wo8.wt | (uintptr_t)msa | (uintptr_t)pl.scale | (uintptr_t)pl.offset) & 15u) != 0 ||
      (((uintptr_t)bo | (uintptr_t)pl.b1 | (uintptr_t)pl.b2) & 7u) != 0) return pl;
  pl.ok = true;
  return pl;
}

inline bool runE8(const E8Plan& pl, const uint8_t* o8, const f8m::W& wo8, float outScale, const float* bo,
                  B* msa, size_t rows, const std::string& T, int blk) {
  if (!pl.ok) return false;
  static LF_TLS bool attr = false;
  if (!attr) {
    cudaStreamCaptureStatus cs;
    if (cudaStreamIsCapturing(STREAM, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
    smemAttrNamed(colTr90K<true, true>, SMEM, "coltr90::colTr90K<true,true>");
    attr = true;
  }
  const half *w1 = PH(T + "/transition1/weights", blk), *w2 = PH(T + "/transition2/weights", blk);
  const std::string key = T + "#" + std::to_string(blk);
  const auto& u = f8m::weight(key + "/w1", w1, C, I);
  const auto& v = f8m::weight(key + "/w2", w2, I, C);
  const void* b = msatr90f8::w2PermOf(reinterpret_cast<const uint8_t*>(v.wt));
  if (!b) return false;
  Params p{};
  p.o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, o8, { C, rows, 1 }, { C, rows * C },
                   { 128, BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.wo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.wt, { C, C, 1 }, { C, C * C },
                    { 128, C, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, u.wt, { C, I, 1 }, { C, I * C },
                    { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { I, C, 1 }, { I, I * C },
                    { 128, C, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.bo = bo; p.msa = msa; p.rows = (int)rows;
  p.so = outScale;
  p.s1m = (u.inv / f8m::XN_SCALE) * f8m::MID_SCALE;
  p.s2 = v.inv / f8m::MID_SCALE;
  p.scale = pl.scale; p.offset = pl.offset;
  p.b1 = pl.b1; p.b2 = pl.b2;
  colTr90K<true, true><<<(unsigned)((rows + BM - 1) / BM), NTHR, SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
  return true;
}
#endif
}  // namespace coltr90
#endif
