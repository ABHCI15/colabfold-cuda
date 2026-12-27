// tok90v7.cuh - token attention at 577 to 640 tokens (ten 64-token query tiles) with bytes throughout: Q, K, the pair bias, V^T and
// the output in e4m3, the weights in e5m2 (PV8_E5) or e4m3, FP16 sums. Seven warpgroups a block, 128 blocks: one wave on 128 SMs or more.
// After WARP's tok90_7wg600_pv8tK (opus-55-opt-h100, e8adce41). Included by tok90.cuh, for its own unit alone; launched where the driver
// hands over V^T, Q/K and bias bytes (LF_TOK_VT600, diffusion.cuh). --approx only.
#pragma once
#if LF_FL90
FL90_DEVI void mmaO56_E5E4(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f16.e5m2.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1;\n"
               : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                 "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
FL90_DEVI uint32_t ex2_e5m2_pack4(uint32_t sLo, uint32_t sHi, uint32_t b) {
  uint32_t r0, r1, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r0) : "r"(sLo), "r"(0x00040004u), "r"(b));
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r1) : "r"(sHi), "r"(0x00040004u), "r"(b));
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(r0), "r"(r1));
  return out;
}
#endif
struct Lay7WgVT {
  static constexpr int NST = 3;
  static constexpr int FRONT = 4 * BIAS_B + 2 * KV_B;            // 45,056 B (covers both 4B+2K=45,056 & 2B+3K=34,816 across decodeRole600!)
  static constexpr int STAGE = 56320;                            // ceil1024(45,056 + 3*3,584 = 55,808) = 55 * 1024, 1024-aligned!
  static_assert((STAGE & 1023) == 0 && FRONT + 3 * VT_SLAB <= STAGE, "Lay7WgVT STAGE 1024-aligned & fits 3 VT slabs");
  static constexpr int QONLY = 7 * KV_B;                         // 43,008 B (42 * 1024)
  static constexpr int QGS = NST * STAGE;                        // 168,960 B
  static constexpr int BARS = QGS + QONLY;                       // 211,968 B
  static constexpr int BYTES = BARS + (2 * NST + 1) * 8 + 1024;  // 213,048 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (REG:72 STACK:0)
};
static_assert(Lay7WgVT::BYTES <= 232448, "Lay7WgVT smem");

template <int LW, bool PV8_E5>
__global__ void __launch_bounds__(Lay7WgVT::THREADS, 1) tok90_7wg600_pv8tK(const __grid_constant__ VtParams p) {
#if LF_FL90
  using L = Lay7WgVT;
  constexpr int NST = L::NST;
  constexpr bool E8 = true;
  constexpr int Q_B = QK8_B;
  constexpr int B_STR = 4096;
  constexpr float PV8_SHIFT = 9.f;      // (a row's peak kept nine doublings under the byte weights' top: WARP #1044)
  static_assert(LW == 16 || LW == 32 || LW == 48 || LW == 64, "tok90_7wg600_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, warp = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3, n = p.n;
  constexpr int tiles = 10; const int Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  const int h = item >> 3, loc = item & 7;
  WgRole7 rl; int nBias;
  decodeRole600(loc, wg, rl, nBias);
  const uint32_t kvBaseOff = (uint32_t)(nBias * BIAS_B);
  const bool wgLead = ((tid & 127) == 0);
  const int actWgs = (loc < 2) ? 7 : 6;

  for (int s = 0; s < NST; ++s) {
    for (int smp = 0; smp < 3; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + L::FRONT + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, actWgs); barInit(empty + s, 4 * actWgs); }
    barInit(qFull, actWgs);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  // #521 (ChatGPT): wg0 always owns stage 0's bias slot (decodeRole600: tmaKind 1); its first request, (0, tmaCoord, h) at
  // stage 0, before the wait. The other leaders still arrive on full[0] after it, so the stage cannot complete early.
  const bool bPre0 = p.biasPre && tid == 0 && rl.active && rl.tmaKind == 1;
  if (bPre0) {
    barExpect(full + 0, B_STR);
    tma3(su(smem) + rl.tmaSlot * B_STR, &p.mb, full + 0, 0, rl.tmaCoord * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (!rl.active) return;

  auto issueStage = [&](int s, int t) __attribute__((always_inline)) {
    if (!wgLead) return;
    if (bPre0 && s == 0 && t == 0) return;
    const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
    if (rl.tmaKind == 1) {
      barExpect(full + s, B_STR);
      tma3(st + rl.tmaSlot * B_STR, &p.mb, full + s, t * BK, rl.tmaCoord * BQ, h);
    } else if (rl.tmaKind == 2) {
      barExpect(full + s, Q_B + VT_RAW);
      const uint32_t kDst = st + kvBaseOff + rl.tmaSlot * KV_B;
      {
        tma3(kDst, &p.mqk8, full + s, 1024 + h * 64, t * BK, rl.tmaCoord);
      }
      tma3(st + L::FRONT + rl.tmaSlot * VT_SLAB + 512, &p.mvt, full + s, 0, t * 24, rl.tmaCoord * p.heads + h);
    } else {
      barArrive(full + s);
    }
  };
  if (wgLead) {
    const uint32_t qDst = su(smem) + L::QGS + wg * KV_B;
    barExpect(qFull, Q_B);
    {
      tma3(qDst, &p.mqk8, qFull, h * 64, rl.qt * BQ, rl.row);
    }
  }
  issueStage(0, 0);
  issueStage(1, 1);
  barWait(qFull, 0);

  const int ql = warp * 16 + g;
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  const uint32_t bOffStage = (uint32_t)rl.bIdx * B_STR;
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kvBaseOff + (uint32_t)rl.sIdx * KV_B, 0);
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd0 = __shfl_sync(~0u, ((su(smem) + L::FRONT + (uint32_t)rl.sIdx * VT_SLAB) >> 4) & 0x3fffu, 0);

  uint32_t acc[14];
#pragma unroll
  for (int i = 0; i < 14; ++i) acc[i] = 0u;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0;

  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr int LAST_M = decltype(lastTag)::value;
    uint32_t S[keys / 4];
    barWait(full + cs, cph);
    const uint32_t bS = su(smem) + cStOff + bOffStage;
    loadBiasKeys<keys, true>(bS, brow, bkb, S);
    if constexpr (LAST_M == 1) {
      constexpr int firstMask = keys / 8 - 2;
#pragma unroll
      for (int nb = firstMask; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint32_t k64Lo = kd64_0 + cSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    {
      if constexpr (keys == 16) { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq1, dk1); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0); mmaS8_48_SS(S, dq1, dk1); }
      else { mmaS8_SS(S, dq0, dk0); mmaS8_SS(S, dq1, dk1); }
    }
    wgCommit();
    if (t + 2 < tiles) {
      int ns = cs + 2; if (ns >= NST) ns -= NST;
      if (t >= 1) {
        barWait(empty + ns, ((t + 2) / NST - 1) & 1);
        if (wgLead && rl.tmaKind == 1) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      issueStage(ns, t + 2);  // #627b: behind the QK wait
    }
    wgWait0(); fenceR(S);
    __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < keys / 8; ++nb) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - PV8_SHIFT), __float2half_ru(ceilf(sf.y) - PV8_SHIFT));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + (PV8_E5 ? 22.5f : 14.5f)), __float2half_rd(uf.y + (PV8_E5 ? 22.5f : 14.5f)));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(PV8_E5 ? 0x80048004u : 0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    auto pk4 = [&](uint32_t lo, uint32_t hi, uint32_t b) __attribute__((always_inline)) {
      if constexpr (PV8_E5) return ex2_e5m2_pack4(lo, hi, b);
      else                  return ex2_e4m3_pack4(lo, hi, b);
    };
    uint32_t p8[8];
    p8[0] = pk4(S[0], S[2], b0); p8[1] = pk4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = pk4(S[4], S[6], b0); p8[3] = pk4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = pk4(S[8], S[10], b0);  p8[5] = pk4(S[9], S[11], b1);
      p8[6] = pk4(S[12], S[14], b0); p8[7] = pk4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = pk4(S[8], S[10], b0); p8[5] = pk4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    const uint32_t vLo = vd0 + cSD;
    if constexpr (PV8_E5) {
      mmaO56_E5E4(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E5E4(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    } else {
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    }
    wgCommit(); wgWait0(); fenceR14(acc);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
    if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
  };
  doStep(0, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 2; ++t)
    doStep(t, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  if (wgLead) {
    constexpr int gStg = 1;
    barWait(empty + gStg, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barExpect(full + gStg, KV_B);
    tma3(su(smem) + (uint32_t)gStg * L::STAGE + (uint32_t)wg * KV_B, &p.mg, full + gStg, 3 * Wd + h * D, rl.qt * BQ, rl.row);
  }
  doStep(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LW>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  const int q0 = rl.qt * BQ, i0 = q0 + ql, i1 = q0 + ql + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if (((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
      ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) {
    if (p.pvOvf) atomicExch(p.pvOvf, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;
  constexpr int gStgW = 1;
  barWait(full + gStgW, 1);
  const half* Gs = reinterpret_cast<const half*>(smem + (uint32_t)gStgW * L::STAGE + (uint32_t)wg * KV_B);
  half* Ys = qp32 + (size_t)warp * 16 * D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  {
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c0);
    }
  }
#endif
}
