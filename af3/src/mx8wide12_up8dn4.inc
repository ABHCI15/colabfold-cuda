// mx8wide12_up8dn4.inc - Included inside namespace mx8w12 in mx8wide12_tu.cu when LF_MX8_UP_NV4_DN_SM12 != 0.
// Opt-in mixed-precision wide pair transition for sm_120a (C == 512, I >= 128 && I % 128 == 0, --approx=2):
//   - Pass 0: reuses lnQuantWide12K<512> (MXFP8 activations X8 + sfX8)
//   - Pass 1: MXFP8 Up + SwiGLU -> NVFP4 G4 (alphaG=16, no RHT, no 4/6) reusing Packed2P W1 weights
//   - Pass 2: NVFP4 Down + Residual add (alphaW2 + ScaleSweep W2, no RHT, no 4/6)
// Zero getenv calls, default-OFF (LF_MX8_UP_NV4_DN_SM12=0), multi-arch guarded by MX8W12_DEV.
#if LF_MX8_UP_NV4_DN_SM12

constexpr float UP8DN4_ALPHA_G = 16.0f;
constexpr float UP8DN4_INV_ALPHA_G = 1.0f / 16.0f;
#if LF_UP_NV4_ST2_SM12
constexpr size_t UP8DN4_SMEM_UP_ST2 = 2u * 128u * 128u + 64u;  // 32,832 B (1024B-aligned, 2 CTAs/SM)
static_assert(UP8DN4_SMEM_UP_ST2 >= 4u * 64u * 32u + 512u, "ew + sScale must fit ST=2 SMEM");
static_assert(2u * ((UP8DN4_SMEM_UP_ST2 + 1023u) & ~size_t(1023u)) <= 101376u, "2 CTAs/SM fit sm_120a opt-in");
#endif
#if LF_DN_NV4_16W_SM12
constexpr int UP8DN4_DN_ST = 2;
constexpr size_t UP8DN4_SMEM_DN_16W = (size_t)UP8DN4_DN_ST * 128u * 128u + (size_t)UP8DN4_DN_ST * 16u;
static_assert(UP8DN4_SMEM_DN_16W >= 8u * 16u * 32u * 4u, "Ys epilogue overlay must fit DN 16w SMEM");
static_assert(2u * ((UP8DN4_SMEM_DN_16W + 1023u) & ~size_t(1023u)) <= 101376u, "2 CTAs/SM fit sm_120a opt-in");
#endif

#if MX8W12_DEV
__device__ __forceinline__ void up8dn4_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                           uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ float up8dn4_q_e2m1(float x) {
  const float a = fabsf(x), s = (x < 0.f) ? -1.f : 1.f;
  float q;
  if (a <= 0.25f) q = 0.f;
  else if (a < 0.75f) q = 0.5f;
  else if (a <= 1.25f) q = 1.f;
  else if (a < 1.75f) q = 1.5f;
  else if (a <= 2.5f) q = 2.f;
  else if (a < 3.5f) q = 3.f;
  else if (a <= 5.0f) q = 4.f;
  else q = 6.f;
  return s * q;
}
__device__ __forceinline__ uint32_t up8dn4_pack_e2m1x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7) {
  uint32_t out;
  asm("{\n.reg .b8 b0,b1,b2,b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0,b1,b2,b3};\n}\n"
      : "=r"(out) : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
}
__device__ __forceinline__ uint32_t up8dn4_pack_e2m1x2(float f0, float f1) {
  uint32_t bw;
  asm("{\n.reg .b8 b0;\ncvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\ncvt.u32.u8 %0, b0;\n}\n"
      : "=r"(bw) : "f"(f0), "f"(f1));
  return bw;
}
__device__ __forceinline__ uint32_t up8dn4_pack_p16x2(float a, float b) {
  const P162 v = f2p(a, b);
  uint32_t r; memcpy(&r, &v, 4); return r;
}
__device__ __forceinline__ uint32_t up8dn4_ue4m3_code(float amax) {
  if (!(amax > 0.f) || !isfinite(amax)) return 0x38u;
  const float tgt = fmaxf(amax / 6.0f, 1.0f / 512.0f);
  const __half2 h = __float2half2_rn(tgt);
  uint32_t hu; memcpy(&hu, &h, 4);
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(hu));
  uint32_t c = (uint32_t)r & 0xFFu;
  if (c == 0x7Fu) c = 0x7Eu;
  if (c == 0x00u) c = 0x01u;
  return c;
}
__device__ __forceinline__ float up8dn4_ue4m3_f(uint32_t c) {
  uint32_t b; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"((uint16_t)c));
  __half2 h; memcpy(&h, &b, 4); return __low2float(h);
}
__device__ __forceinline__ void up8dn4_atomicMaxPos(unsigned* addr, float v) {
  if (v > 0.f && isfinite(v)) atomicMax(addr, __float_as_uint(v));
}
__device__ __forceinline__ void up8dn4_q16_epi(
    const float x[8], int t, int rl, int gr, int M, int wm, int WM, int wn,
    uint8_t* ew, uint16_t* sScale) {
  constexpr int EPITCH = 32;
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = x[i] * UP8DN4_ALPHA_G;
  float m0 = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
  float m1 = fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7])));
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  const uint32_t c0 = (gr < M) ? up8dn4_ue4m3_code(m0) : 0x38u;
  const uint32_t c1 = (gr < M) ? up8dn4_ue4m3_code(m1) : 0x38u;
  const float i0 = 1.0f / up8dn4_ue4m3_f(c0), i1 = 1.0f / up8dn4_ue4m3_f(c1);
  if (t == 0) sScale[(wm * WM + rl) * 2 + wn] = (uint16_t)(c0 | (c1 << 8));
  const uint32_t p = up8dn4_pack_e2m1x8(y[0]*i0, y[1]*i0, y[2]*i0, y[3]*i0,
                                        y[4]*i1, y[5]*i1, y[6]*i1, y[7]*i1);
  uint8_t* row = ew + rl * EPITCH;
  row[t] = (uint8_t)p; row[4 + t] = (uint8_t)(p >> 8);
  row[8 + t] = (uint8_t)(p >> 16); row[12 + t] = (uint8_t)(p >> 24);
}
#endif

// Per-layer W2 amax reduction (runs once per layer during pack; zero host sync).
static __global__ void __launch_bounds__(256)
up8dn4AmaxW2K(const half* __restrict__ W2, int C, int I, unsigned* __restrict__ amaxBits) {
#if MX8W12_DEV
  const int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= I) return;
  float max2 = 0.f;
  for (int c = 0; c < C; ++c) {
    const float v2 = fabsf(__half2float(W2[(size_t)j * C + c]));
    if (isfinite(v2)) max2 = fmaxf(max2, v2);
  }
  up8dn4_atomicMaxPos(amaxBits, max2);
#else
  (void)W2; (void)C; (void)I; (void)amaxBits;
#endif
}

static __global__ void __launch_bounds__(32)
up8dn4FinalizeAlphaW2K(const unsigned* __restrict__ amaxBits, float* __restrict__ dScale) {
#if MX8W12_DEV
  if (threadIdx.x == 0) {
    const float am = __uint_as_float(*amaxBits);
    float a2 = 1.0f;
    if (isfinite(am) && am > 0.f) {
      // Reserve headroom so E4M3 block scales stay well below saturation after alpha scaling.
      a2 = fmaxf(1e-6f, fminf(1536.f, (448.f * 6.0f) / (am * 1.8f)));
    }
    dScale[0] = a2;
    dScale[1] = 1.0f / a2;
  }
#else
  (void)amaxBits; (void)dScale;
#endif
}

// One-time W2 packer: alphaW2 + ScaleSweep ({-2..+6}) into packed E2M1 + UE4M3 block scales.
static __global__ void __launch_bounds__(256)
packW2_4Up8Dn4K(const half* __restrict__ W2, uint8_t* __restrict__ w4, uint32_t* __restrict__ sfW,
                const float* __restrict__ dScale, int I, int C, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int nk64 = I / 64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk64) return;
  const int n = idx / nk64, kb = idx - n * nk64;
  if (n >= C) {
    sfW[(size_t)kb * Np + n] = 0x38383838u;
    for (int i = 0; i < 32; ++i) w4[(size_t)n * (I / 2) + kb * 32 + i] = 0u;
    return;
  }
  const float aW = dScale[0];
  const int k0 = kb * 64;
  float v[64];
  bool nf = false;
  for (int i = 0; i < 64; ++i) {
    const float fv = __half2float(W2[(size_t)(k0 + i) * C + n]);
    nf |= !isfinite(fv);
    v[i] = fv * aW;
  }
  if (nf) {
    if (ovf) atomicExch(ovf, 1u);
    for (int i = 0; i < 32; ++i) w4[(size_t)n * (I / 2) + kb * 32 + i] = 0u;
    sfW[(size_t)kb * Np + n] = 0x7E7E7E7Eu;
    return;
  }
  uint32_t word = 0u;
  uint8_t* dst = w4 + (size_t)n * (I / 2) + kb * 32;
  for (int b = 0; b < 4; ++b) {
    float am = 0.f;
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(v[b * 16 + i]));
    uint32_t bestC = up8dn4_ue4m3_code(am);
    float bestErr = 1e30f;
    const int c0 = (int)bestC;
    for (int d = -2; d <= 6; ++d) {
      const int ci = c0 + d;
      if (ci < 1 || ci > 0x7E) continue;
      const float s = up8dn4_ue4m3_f((uint32_t)ci), inv = 1.0f / s;
      float err = 0.f;
      for (int i = 0; i < 16; ++i) {
        const float orig = v[b * 16 + i];
        const float df = up8dn4_q_e2m1(orig * inv) * s - orig;
        err = fmaf(df, df, err);
      }
      if (err < bestErr) { bestErr = err; bestC = (uint32_t)ci; }
    }
    const float inv = 1.0f / up8dn4_ue4m3_f(bestC);
    for (int i = 0; i < 8; ++i)
      dst[b * 8 + i] = (uint8_t)up8dn4_pack_e2m1x2(v[b * 16 + 2 * i] * inv, v[b * 16 + 2 * i + 1] * inv);
    word |= (bestC << (8 * b));
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)W2; (void)w4; (void)sfW; (void)dScale; (void)I; (void)C; (void)Np; (void)ovf;
#endif
}

// Pass 1 mixed (MXFP8 Up + SwiGLU -> NVFP4 G4): reuses Packed2P W1 and lnQuantWide12K<512>.
template <int GRP = 4>
static __global__ void __launch_bounds__(128, 2)
mx8WideUpSwigluOutNv4K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                       const uint16_t* __restrict__ sfA, const uint16_t* __restrict__ sfB,
                       uint8_t* __restrict__ G4, uint32_t* __restrict__ sfG,
                       int M, int I, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
#if LF_UP_NV4_ST2_SM12
  constexpr int BM = 128, BN = 128, BK = 64, NW = 4, ST = 2;
#else
  constexpr int BM = 128, BN = 128, BK = 64, NW = 4, ST = 3;
#endif
  constexpr int WM = 64, WN = 64, MT = 4, NT = 8, EPITCH = 32;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
#if LF_UP_NV4_ST2_SM12
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t sbase = su(smraw);
  uint8_t* sg = smraw;
#else
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
#endif
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = Mp / BM, gridN = I / 64, lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN, grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN, nk = K / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST; const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) { for (int kt = 0; kt < ST && kt < nk; ++kt) issue(kt); }

  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3), rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t *pA = sfA + (size_t)kb * Mp + rA_base, *pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk) loadSF(1, sA_next, sB_next);
  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;
  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7), ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int cur = kk, nxt = kk ^ 1;
      if (kk == 0) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, 1));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
        }
    }
#if LF_UP_NV4_ST2_SM12
    if (kt + ST < nk) {
      fence_async_smem(); __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    }
#else
    fence_async_smem(); __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
#endif
    if (kt + 1 < nk) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kt + 2 < nk) loadSF(kt + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint16_t* sScale = reinterpret_cast<uint16_t*>(sg + NW * WM * EPITCH);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8, gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    float v0[8], v1[8];
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v0[2 * k]     = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      v0[2 * k + 1] = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      v1[2 * k]     = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      v1[2 * k + 1] = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      nfLo |= !(isfinite(v0[2 * k]) && isfinite(v0[2 * k + 1]));
      nfHi |= !(isfinite(v1[2 * k]) && isfinite(v1[2 * k + 1]));
    }
    if (__any_sync(~0u, ((gr0 < M) && nfLo) || ((gr1 < M) && nfHi)) && lane == 0 && ovf) atomicExch(ovf, 1u);
    up8dn4_q16_epi(v0, t, rl0, gr0, M, wm, WM, wn, ew, sScale);
    up8dn4_q16_epi(v1, t, rl1, gr1, M, wm, WM, wn, ew, sScale);
  }
  __syncwarp();
  const int outCol0 = bn * 32 + wn * 16;
  for (int i = lane; i < WM; i += 32) {
    const int m = m0 + wm * WM + i;
    if (m < M)
      *reinterpret_cast<uint4*>(G4 + (size_t)m * (I / 2) + outCol0) = *reinterpret_cast<const uint4*>(ew + i * EPITCH);
  }
  __syncthreads();
  for (int r = tid; r < BM; r += NW * 32)
    sfG[(size_t)bn * Mp + m0 + r] = (uint32_t)sScale[r * 2] | ((uint32_t)sScale[r * 2 + 1] << 16);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G4; (void)sfG;
  (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

// Pass 2 (NVFP4 G4 @ W2_4 -> residual add into dst).
template <int BN = 128, int GRP = 4>
static __global__ void __launch_bounds__(LF_DN_NV4_16W_SM12 ? 256 : 128, 2)
nvfp4WideDownResK(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                  const uint32_t* __restrict__ sfA, const uint32_t* __restrict__ sfB,
                  const float* __restrict__ dScale, float invAG,
                  P16* __restrict__ dst, int M, int N, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
#if LF_DN_NV4_16W_SM12
  constexpr int BM = 128, BK_B = 64, WM_W = 2, WN_W = 4, NW = 8, ST = UP8DN4_DN_ST;
#else
  constexpr int BM = 128, BK_B = 64, WM_W = 2, WN_W = 2, NW = 4, ST = 3;
#endif
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK_B, B_BYTES = BN * BK_B, STG = A_BYTES + B_BYTES;
  extern __shared__ __align__(1024) uint8_t smraw[];
#if LF_DN_NV4_16W_SM12
  const uint32_t sbase = su(smraw);
  uint8_t* sg = smraw;
#else
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
#endif
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp / WN_W, wn = warp % WN_W;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN, lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN, grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN, nk = K / 128, nkb = K / 64;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  auto issue = [&](int kt) {
    const int s = kt % ST; const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK_B, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK_B, n0);
  };
  if (tid == 0) { for (int kt = 0; kt < ST && kt < nk; ++kt) issue(kt); }
  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;
  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7), ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3), rB_base = n0 + wn * WN + g;
  uint32_t sA[MT], sB[NT], sA_n[MT], sB_n[NT];
  auto ldSF = [&](int kb64, uint32_t* dA, uint32_t* dB) {
    const uint32_t *pA = sfA + (size_t)kb64 * Mp + rA_base, *pB = sfB + (size_t)kb64 * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = __ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = __ldg(pB + nt * 8);
  };
  ldSF(0, sA, sB);
  if (1 < nkb) ldSF(1, sA_n, sB_n);
  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int np = 0; np < NT; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + offB(np, kk));
        bReg[np][0] = r[0]; bReg[np][1] = r[1]; bReg[np + 1][0] = r[2]; bReg[np + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) up8dn4_mma(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
      }
      const int kb64 = kt * 2 + kk;
      if (kb64 + 1 < nkb) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_n[mt];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_n[nt];
        if (kb64 + 2 < nkb) ldSF(kb64 + 2, sA_n, sB_n);
      }
    }
#if LF_DN_NV4_16W_SM12
    if (kt + ST < nk) {
      fence_async_smem(); __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    }
#else
    fence_async_smem(); __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
#endif
  }
  const float sd = dScale[1] * invAG;
  bool bad = false;
#if LF_DN_NV4_16W_SM12
  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  constexpr int Q32 = WN / 32;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int q = 0; q < Q32; ++q) {
      const int colBase = n0 + wn * WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(af[mt][q * 4 + e8][0], af[mt][q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(af[mt][q * 4 + e8][2], af[mt][q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int rl = p * 8 + (lane >> 2);
        const int c8 = (lane & 3);
        const int cl = c8 * 8;
        const int sw0 = ((c8 * 2) ^ ((rl & 3) << 1)) * 4;
        const int sw1 = ((c8 * 2 + 1) ^ ((rl & 3) << 1)) * 4;
        const int m = m0 + wm * WM + mt * 16 + rl;
        if (m < M && colBase + cl < N) {
          const float4 a0 = *reinterpret_cast<const float4*>(Ys + rl * 32 + sw0);
          const float4 a1 = *reinterpret_cast<const float4*>(Ys + rl * 32 + sw1);
          uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)m * N + colBase + cl);
          const uint4 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x), f1 = ldP16x2(&cur.y);
          const float2 f2 = ldP16x2(&cur.z), f3 = ldP16x2(&cur.w);
          const P162 o0 = f2p(fmaf(a0.x, sd, f0.x), fmaf(a0.y, sd, f0.y));
          const P162 o1 = f2p(fmaf(a0.z, sd, f1.x), fmaf(a0.w, sd, f1.y));
          const P162 o2 = f2p(fmaf(a1.x, sd, f2.x), fmaf(a1.y, sd, f2.y));
          const P162 o3 = f2p(fmaf(a1.z, sd, f3.x), fmaf(a1.w, sd, f3.y));
          uint4 out4;
          memcpy(&out4.x, &o0, 4); memcpy(&out4.y, &o1, 4);
          memcpy(&out4.z, &o2, 4); memcpy(&out4.w, &o3, 4);
          bad |= packedP162Bad(out4.x) || packedP162Bad(out4.y) || packedP162Bad(out4.z) || packedP162Bad(out4.w);
          *dp = out4;
        }
      }
      __syncwarp();
    }
  }
#else
  const int c0 = n0 + wn * WN;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = m0 + wm * WM + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c = c0 + nt * 8 + t * 2;
      if (r0 < M && c < N) {
        uint32_t* p = reinterpret_cast<uint32_t*>(dst + (size_t)r0 * N + c);
        const float2 v = ldP16x2(p);
        const float o0 = fmaf(af[mt][nt][0], sd, v.x), o1 = fmaf(af[mt][nt][1], sd, v.y);
        bad |= !(isfinite(o0) && isfinite(o1));
        *p = up8dn4_pack_p16x2(o0, o1);
      }
      if (r1 < M && c < N) {
        uint32_t* p = reinterpret_cast<uint32_t*>(dst + (size_t)r1 * N + c);
        const float2 v = ldP16x2(p);
        const float o0 = fmaf(af[mt][nt][2], sd, v.x), o1 = fmaf(af[mt][nt][3], sd, v.y);
        bad |= !(isfinite(o0) && isfinite(o1));
        *p = up8dn4_pack_p16x2(o0, o1);
      }
    }
  }
#endif
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)dScale; (void)invAG;
  (void)dst; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

bool up8dn4Ready() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  int maj = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj < 12) return false;
  void* tmaSym = nullptr;
  cudaDriverEntryPointQueryResult qr{};
#if CUDART_VERSION >= 12050
  const cudaError_t te = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &tmaSym, 12000, cudaEnableDefault, &qr);
#else
  const cudaError_t te = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &tmaSym, cudaEnableDefault, &qr);
#endif
  if (te != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (qr != cudaDriverEntryPointSuccess || !tmaSym) return false;
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8w12ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (p.maxThreadsPerBlock != 32 || p.binaryVersion < 120) return false;
  auto prep = [](auto k, size_t sm, int minThreads) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.maxThreadsPerBlock < minThreads || a.binaryVersion < 120) return false;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
#if LF_UP_NV4_ST2_SM12
  const bool upOk = prep(mx8WideUpSwigluOutNv4K<4>, UP8DN4_SMEM_UP_ST2, 128);
#else
  const bool upOk = prep(mx8WideUpSwigluOutNv4K<4>, SMEM_2P, 128);
#endif
#if LF_DN_NV4_16W_SM12
  const bool dnOk = prep(nvfp4WideDownResK<128, 4>, UP8DN4_SMEM_DN_16W, 256);
#else
  const bool dnOk = prep(nvfp4WideDownResK<128, 4>, SMEM_2P, 128);
#endif
  return upOk && dnOk;
}

bool packUp8Dn4(const half* W2, uint8_t* w2_4, uint32_t* sf2,
                float* dScale, unsigned* amaxBits, int C, int I,
                unsigned* ovf, cudaStream_t stream) {
  if (!W2 || !w2_4 || !sf2 || !dScale || !amaxBits || C != 512 || I < 128 || (I % 128) != 0) return false;
  const int Np2 = (C + 127) & ~127;
  const size_t n2 = (size_t)Np2 * (size_t)(I / 64);
  if (cudaMemsetAsync(amaxBits, 0, sizeof(unsigned), stream) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  up8dn4AmaxW2K<<<(unsigned)((I + 255) / 256), 256, 0, stream>>>(W2, C, I, amaxBits);
  if (cudaGetLastError() != cudaSuccess) return false;
  up8dn4FinalizeAlphaW2K<<<1, 32, 0, stream>>>(amaxBits, dScale);
  if (cudaGetLastError() != cudaSuccess) return false;
  packW2_4Up8Dn4K<<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_4, sf2, dScale, I, C, Np2, ovf);
  if (cudaGetLastError() != cudaSuccess) return false;
  return true;
}

bool launchUp8Dn4(const float* x, float* dst, const float* lnScale, const float* lnOffset,
                  const uint8_t* w1_8, const uint16_t* sf1_8,
                  const uint8_t* w2_4, const uint32_t* sf2_4, const float* dScale,
                  uint8_t* X8, uint16_t* sfX8, uint8_t* G4, uint32_t* sfG4,
                  size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream,
                  cudaError_t* launchErr) {
  if (launchErr) *launchErr = cudaSuccess;
  if (rows == 0 || chunkRows == 0 || C != 512 || I < 128 || (I % 128) != 0) return false;
#if LF_DN_NV4_16W_SM12
  // The 16-warp epilogue uses uint4 reads and writes. C=512 preserves
  // alignment for every row. Decline a misaligned view before any work.
  if ((reinterpret_cast<uintptr_t>(dst) & (alignof(uint4) - 1u)) != 0) return false;
#endif
  const int Np1 = 2 * I, Np2 = (C + 127) & ~127;
  const int gridNUp = I / 64;
  const int gridNDn = (C + 127) / 128;

  CUtensorMap tmW1{}, tmW2{};
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u)) return false;
  if (!encode2D_sw64(&tmW2, w2_4, I / 2, C, 64u, 128u)) return false;

  const size_t fullR = std::min(rows, chunkRows), tailR = rows % chunkRows;
  CUtensorMap tmXFull{}, tmGFull{}, tmXTail{}, tmGTail{};
  if (!encode2D_sw64(&tmXFull, X8, C, (int)fullR, 64u, 128u)) return false;
  if (tailR > 0 && tailR != fullR && !encode2D_sw64(&tmXTail, X8, C, (int)tailR, 64u, 128u)) return false;
  if (!encode2D_sw64(&tmGFull, G4, I / 2, (int)fullR, 64u, 128u)) return false;
  if (tailR > 0 && tailR != fullR && !encode2D_sw64(&tmGTail, G4, I / 2, (int)tailR, 64u, 128u)) return false;

  const P16* xBase = reinterpret_cast<const P16*>(x);
  P16* dBase = reinterpret_cast<P16*>(dst);
  for (size_t r0 = 0; r0 < rows; r0 += chunkRows) {
    const int r = (int)std::min(chunkRows, rows - r0);
    const int rp = (r + 127) & ~127;
    const CUtensorMap& tmX = ((size_t)r == fullR) ? tmXFull : tmXTail;
    const CUtensorMap& tmG = ((size_t)r == fullR) ? tmGFull : tmGTail;
    const P16* xr = xBase + r0 * (size_t)C;
    P16* dr = dBase + r0 * (size_t)C;
    lnQuantWide12K<512><<<(unsigned)((rp + 7) / 8), 256, 0, stream>>>(xr, X8, sfX8, lnScale, lnOffset, r, rp, ovf);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { if (launchErr) *launchErr = err; return false; }
#if LF_UP_NV4_ST2_SM12
    mx8WideUpSwigluOutNv4K<4><<<(unsigned)((rp / 128) * gridNUp), 128, UP8DN4_SMEM_UP_ST2, stream>>>(
#else
    mx8WideUpSwigluOutNv4K<4><<<(unsigned)((rp / 128) * gridNUp), 128, SMEM_2P, stream>>>(
#endif
        tmX, tmW1, sfX8, sf1_8, G4, sfG4, r, I, C, rp, Np1, ovf);
    err = cudaGetLastError();
    if (err != cudaSuccess) { if (launchErr) *launchErr = err; return false; }
#if LF_DN_NV4_16W_SM12
    nvfp4WideDownResK<128, 4><<<(unsigned)((rp / 128) * gridNDn), 256, UP8DN4_SMEM_DN_16W, stream>>>(
        tmG, tmW2, sfG4, sf2_4, dScale, UP8DN4_INV_ALPHA_G, dr, r, C, I, rp, Np2, ovf);
#else
    nvfp4WideDownResK<128, 4><<<(unsigned)((rp / 128) * gridNDn), 128, SMEM_2P, stream>>>(
        tmG, tmW2, sfG4, sf2_4, dScale, UP8DN4_INV_ALPHA_G, dr, r, C, I, rp, Np2, ovf);
#endif
    err = cudaGetLastError();
    if (err != cudaSuccess) { if (launchErr) *launchErr = err; return false; }
  }
  return true;
}
#endif
