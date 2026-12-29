// One CTA owns 64 rows. Four CTAs multicast the same weights, amortizing the
// Packed8 reads over 256 rows without keeping two full projections in one WG.
#pragma once
namespace glu90 {

struct Fused8Params {
  CUtensorMap w1, w2, out;
  const __nv_bfloat16* x;
  const float *gamma, *beta;
  float inv1, hsc, inv2;
  int rows, tiles;
};

// In the column fusion, the rounded attention residual lives through W2.
// Gout weights ping-pong over [H,R), then the two projections reuse that space.
struct Gout8Params {
  CUtensorMap w1, w2, out, gx, gw;
  const float *gamma, *beta;
  float inv1, hsc, inv2, alpha;
  int rows, tiles;
};
struct MsaFused8Params {
  MsaOut8 head;
  CUtensorMap w1, w2;
  float inv1, hsc, inv2;
  int rows, tiles;
};
template <int C, bool GO> using Fused8Args =
    std::conditional_t<C == 192, MsaFused8Params, std::conditional_t<GO, Gout8Params, Fused8Params>>;

template <int C, bool GO = false> struct Fused8Layout {
  static constexpr int box = 8192, slabs = C / 64, chunks = (C + 127) / 128;
  // At 448 channels, reuse the first two W1 slots for K=256 and K=384.
  static constexpr int slots = (C == 192 || C == 448) ? 2 : 3;
  static constexpr int X = 0, H = chunks * box;
  static constexpr int W1 = H + box, W2 = W1 + slots * 4 * box;
  static constexpr int R = GO ? W2 + slabs * box : W1;
  // The MSA output has its own FP32 residual and 64-wide head tile.
  // No overlap with the first transition weights fetched during projection.
  static constexpr int work = R + MSA_RES;
  static constexpr int bars = C == 192 ? work + MSA_HEAD : GO ? R + slabs * box : W2 + slabs * box;
  static constexpr int bytes = bars + 128;
  static_assert(C == 320 || (GO ? (C == 448 || C == 192) : C == 384));
  static_assert(chunks % slots == 0 && bytes <= 232448);
  static_assert(GO ? H + 2 * slabs * box <= R : R + slabs * box <= W2);
  static_assert(16 * sizeof(uint64_t) <= 128);
};

template <int C, bool GO>
__global__ void __launch_bounds__(512, 1) glu90Fused8K(const __grid_constant__ Fused8Args<C, GO> p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = Fused8Layout<C, GO>;
  constexpr int B = L::box;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::bars);
  uint64_t *empty = full + 4, *ready = empty + 4, *freeH = ready + 1, *dstReady = freeH + 1;
  const int tid = threadIdx.x, wg = tid / 128, t = tid & 127, lane = t & 31;
  const int rank = blockIdx.x & 3, row0 = blockIdx.x * 64;
  if (!tid) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      mbar_init(full + s, 1);
      mbar_init(empty + s, 8);  // all readers in all four CTAs
    }
    mbar_init(ready, 1);
    mbar_init(freeH, 2);
    mbar_init(dstReady, 1);
    if constexpr (GO && C != 192) {
      mbar_init(dstReady + 1, 1);
      mbar_init(dstReady + 2, 1);
      mbar_init(dstReady + 3, 16);  // Gout uses all four groups in all four CTAs
      mbar_init(dstReady + 4, 16);
      mbar_init(dstReady + 5, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");

  // The two W1 groups share the same K-major input. At 448 the ring
  // advances twice per hidden tile, once at the narrower widths.
  constexpr int rounds = L::chunks / L::slots;
  auto loadUp = [&](int k, int i) {
    if (tid != 0 || i >= p.tiles) return;
    const int slot = k % L::slots, phase = i * rounds + k / L::slots;
    if (phase) mbar_wait(empty + slot, (phase - 1) & 1);
    mbar_expect(full + slot, 4 * B);
    // Global [a0,a1,b0,b1] -> shared [a0,b0,a1,b1], 64 columns each.
    const int col = i * 256 + (rank & 1) * 128 + (rank >> 1) * 64;
    tma3Mcast(smem + L::W1 + (4 * slot + rank) * B, &p.w1, full + slot, 128 * k, col, 15);
  };
  auto loadDown = [&](int i) {
    if (tid != 256 || i >= p.tiles) return;
    if (i) mbar_wait(empty + 3, (i - 1) & 1);
    mbar_expect(full + 3, L::slabs * B);
    for (int j = rank; j < L::slabs; j += 4)
      tma3Mcast(smem + L::W2 + j * B, &p.w2, full + 3, i * 128, j * 64, 15);
  };
  auto refill = [&](int k, int i) {
    if (t < 4) mbar_arrive_remote(empty + k % L::slots, t);
    const int next = k + L::slots;
    loadUp(next % L::chunks, i + next / L::chunks);
  };
  auto sw = [](int r, int b) { return r * 128 + (b ^ ((r & 7) << 4)); };
  auto release = [&](int s) {
    if (t < 4) mbar_arrive_remote(empty + s, t);
  };
  // Both operands are K-major. A descriptor offset of two advances K by 32 bytes.
  auto mma = [](auto& d, uint64_t a, uint64_t b, auto sd) {
    if constexpr (sizeof(d) == 16 * sizeof(float)) {
      asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, %18, 1, 1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "l"(a), "l"(b), "n"(decltype(sd)::value));
    } else if constexpr (sizeof(d) == 32 * sizeof(float)) {
      asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                   "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "l"(a), "l"(b), "n"(decltype(sd)::value));
    } else if constexpr (sizeof(d) == 48 * sizeof(float)) {
      asm volatile("wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                   "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                   "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, %50, 1, 1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
        : "l"(a), "l"(b), "n"(decltype(sd)::value));
    } else {
      asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                   "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
                   "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
                   "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
        : "l"(a), "l"(b), "n"(decltype(sd)::value));
    }
  };
  auto fence = [](auto& d) {
#pragma unroll
    for (int j = 0; j < int(sizeof(d) / sizeof(float)); ++j) asm volatile("" : "+f"(d[j]) :: "memory");
  };
  constexpr std::integral_constant<int, 1> add{};
  constexpr std::integral_constant<int, 0> reset{};
  const int r = (t / 32) * 16 + lane / 4, q = lane & 3;
  if constexpr (C == 192) {
#pragma unroll
    for (int k = 0; k < L::slots; ++k) loadUp(k, 0);
    loadDown(0);
    msaHead<512, true>(p.head, row0, smem + L::work, reinterpret_cast<float*>(smem + L::R), smem + L::X);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
  } else if constexpr (GO) {
    // Gout borrows X for the gathered FP8 tile. The residual in R is BF16
    // before and after the addition, including the rounding before LayerNorm.
    uint64_t *gfull = dstReady + 1, *gempty = gfull + 2, *xReady = gempty + 2;
    if (!tid) {
      mbar_expect(xReady, L::chunks * B);
#pragma unroll
      for (int k = 0; k < L::chunks; ++k)
        tma3(smem + L::X + k * B, &p.gx, xReady, k * 128, row0);
    }
    if (tid == 256) {
      mbar_expect(dstReady, L::slabs * B);
#pragma unroll
      for (int j = 0; j < L::slabs; ++j)
        tma3(smem + L::R + j * B, &p.out, dstReady, j * 64, row0);
    }
    auto loadG = [&](int k) {
      if (tid || k >= L::chunks) return;
      const int slot = k & 1;
      if (k >= 2) mbar_wait(gempty + slot, ((k >> 1) - 1) & 1);
      mbar_expect(gfull + slot, L::slabs * B);
      for (int j = rank; j < L::slabs; j += 4)
        tma3Mcast(smem + L::H + (slot * L::slabs + j) * B, &p.gw, gfull + slot, 128 * k, j * 64, 15);
    };
    loadG(0);
    loadG(1);
    // Assign 128/64/64/64 or 128/128/128/64 columns. No dead N tile.
    constexpr int wide = L::slabs - 4;
    const int slab = wg + (wg < wide ? wg : wide);
    auto project = [&](auto width) {
      constexpr int N = decltype(width)::value;
      float go[N / 2]{};
      fence(go);
      mbar_wait(xReady, 0);
#pragma unroll
      for (int k = 0; k < L::chunks; ++k) {
        const int slot = k & 1;
        mbar_wait(gfull + slot, k >> 1);
        const uint64_t a = desc128(su32(smem + L::X + k * B));
        const uint64_t w = desc128(su32(smem + L::H + (slot * L::slabs + slab) * B));
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        if (!k) mma(go, a, w, reset);
        else    mma(go, a, w, add);
        mma(go, a + 2, w + 2, add);
        if (k + 1 < L::chunks) {
          mma(go, a + 4, w + 4, add);
          mma(go, a + 6, w + 6, add);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        if (k && k + 1 < L::chunks) {
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
          if (t < 4) mbar_arrive_remote(gempty + (slot ^ 1), t);
          loadG(k + 1);
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      fence(go);
      mbar_wait(dstReady, 0);
#pragma unroll
      for (int j = 0; j < N / 4; ++j) {
        const int c = slab * 64 + (j / 2) * 8 + q * 2;
        auto* pair = reinterpret_cast<uint32_t*>(smem + L::R + c / 64 * B + sw(r + (j & 1) * 8, (c % 64) * 2));
        const uint32_t old = *pair;
        *pair = pack_bf16(bflo(old) + (go[2*j] * p.alpha + 0.f), bfhi(old) + (go[2*j+1] * p.alpha + 0.f));
      }
    };
    if (wg < wide) project(std::integral_constant<int, 128>{});
    else           project(std::integral_constant<int, 64>{});
    // A remote multicast to W1 or W2 must not overwrite a slower CTA's Gout.
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (wg < 2) {
    // At 96/160 the two-slot W1 loop spilled 13 words while W2 topped
    // out at R135 (sm_90a, CUDA 12.8). Return 16 registers to W1.
    if constexpr (C == 448) asm volatile("setmaxnreg.dec.sync.aligned.u32 112;" ::: "memory");
    if constexpr (C != 192) {
#pragma unroll
      for (int k = 0; k < L::slots; ++k) loadUp(k, 0);
      // One warp per row, identical lane order, two reductions, affine and
      // satfinite conversion to lnPairE4K. No clamped reads from another CTA.
      constexpr int V = C == 384 ? 4 : 2, S = C / (32 * V);
      using Affine = std::conditional_t<V == 2, float2, float4>;
      using Input = std::conditional_t<V == 2, uint32_t, uint2>;
      Affine g[S], b[S];
#pragma unroll
      for (int j = 0; j < S; ++j) {
        const int c = (j * 32 + lane) * V;
        g[j] = __ldg(reinterpret_cast<const Affine*>(p.gamma + c));
        b[j] = __ldg(reinterpret_cast<const Affine*>(p.beta + c));
      }
#pragma unroll 1
      for (int y = tid / 32; y < 64; y += 8) {
        const int row = row0 + y;
        float v[S * V], sum = 0.f, ss = 0.f;
#pragma unroll
        for (int j = 0; j < S; ++j) {
          const int c = (j * 32 + lane) * V;
          Input raw{};
          if constexpr (GO) {
            raw = *reinterpret_cast<const Input*>(smem + L::R + j * B + sw(y, lane * 4));
          } else if (row < p.rows) {
            raw = *reinterpret_cast<const Input*>(p.x + (size_t)row * C + c);
          }
          if constexpr (V == 2) {
            v[2*j] = bflo(raw); v[2*j+1] = bfhi(raw);
          } else {
            v[4*j] = bflo(raw.x); v[4*j+1] = bfhi(raw.x);
            v[4*j+2] = bflo(raw.y); v[4*j+3] = bfhi(raw.y);
          }
        }
#pragma unroll
        for (int j = 0; j < S * V; ++j) sum += v[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / C);
#pragma unroll
        for (int j = 0; j < S * V; ++j) { const float d = v[j] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        const float inv = rsqrtf(ss * (1.f / C) + 1e-5f), nmr = -mean * inv;
        auto affine = [&](float x, float gain, float bias) {
          return fmaf(fmaf(x, inv, nmr), gain, bias) * F8_XSC;
        };
#pragma unroll
        for (int j = 0; j < S; ++j) {
          const int c = (j * 32 + lane) * V;
          uint8_t* dst = smem + L::X + c / 128 * B + sw(y, c % 128);
          uint32_t lo = pack_e4x2(affine(v[j*V], g[j].x, b[j].x), affine(v[j*V+1], g[j].y, b[j].y));
          if constexpr (V == 2) {
            *reinterpret_cast<uint16_t*>(dst) = (uint16_t)lo;
          } else {
            uint32_t hi = pack_e4x2(affine(v[j*V+2], g[j].z, b[j].z), affine(v[j*V+3], g[j].w, b[j].w));
            *reinterpret_cast<uint32_t*>(dst) = lo | (hi << 16);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta; barrier.cta.sync 1, 256;" ::: "memory");
    }

    const int halfTile = wg;
    for (int i = 0; i < p.tiles; ++i) {
      float up[64]{};
      fence(up);
#pragma unroll
      for (int k = 0; k < L::chunks; ++k) {
        const int slot = k % L::slots;
        mbar_wait(full + slot, (i * rounds + k / L::slots) & 1);
        const uint64_t a = desc128(su32(smem + L::X + k * B));
        const uint64_t w = desc128(su32(smem + L::W1 + (slot * 4 + halfTile * 2) * B));
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        if (k == 0) mma(up, a, w, reset);
        else        mma(up, a, w, add);
        mma(up, a + 2, w + 2, add);
        if (k + 1 < L::chunks || C == 384) {
          mma(up, a + 4, w + 4, add);
          mma(up, a + 6, w + 6, add);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        if (k) {
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
          refill(k - 1, i);
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      refill(L::chunks - 1, i);
      fence(up);

      uint16_t gate[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float h[2];
#pragma unroll
        for (int z = 0; z < 2; ++z) {
          const float a = up[j * 2 + z] * p.inv1, b1 = up[32 + j * 2 + z] * p.inv1;
          h[z] = a * sigm(a) * b1 * p.hsc;
        }
        gate[j] = pack_e4x2(h[0], h[1]);
      }
      if (i) mbar_wait(freeH, (i - 1) & 1);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int c = halfTile * 64 + j / 2 * 8 + q * 2;
        *reinterpret_cast<uint16_t*>(smem + L::H + sw(r + (j & 1) * 8, c)) = gate[j];
      }
      asm volatile("fence.proxy.async.shared::cta; barrier.cta.sync 1, 256;" ::: "memory");
      if (tid == 0) mbar_arrive(ready);
    }
  } else {
    // Two groups each own 128 columns and a tail. The 448-wide accumulator
    // has 112 floats per lane. Redistribute 16 registers from each W1 lane.
    if constexpr (C == 448) asm volatile("setmaxnreg.inc.sync.aligned.u32 144;" ::: "memory");
    // The K32 chain is fixed here. fp8GemmTN can choose another reduction.
    const int first = (wg - 2) * (C / 2);
    if constexpr (C != 192) loadDown(0);
    constexpr int mainCols = C == 192 ? 64 : 128;
    float acc[mainCols / 2]{}, tail[(C / 2 - mainCols) / 2]{};
    fence(acc);
    fence(tail);
    const uint64_t a = desc128(su32(smem + L::H)), w = desc128(su32(smem + L::W2 + first * 128));
    for (int i = 0; i < p.tiles; ++i) {
      mbar_wait(full + 3, i & 1);
      mbar_wait(ready, i & 1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j) mma(acc, a + j * 2, w + j * 2, add);
#pragma unroll
      for (int j = 0; j < 4; ++j) mma(tail, a + j * 2, w + mainCols * 128 / 16 + j * 2, add);
      asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
      release(3);
      if (!t) mbar_arrive(freeH);
      loadDown(i + 1);
    }
    fence(acc);
    fence(tail);

    if constexpr (!GO) {
      // The last W2 empty phase needs both readers in all four CTAs. Each
      // waited for its local gate (both W1 groups drained) and then waited
      // at depth zero. No refill follows. Only now can dst overwrite W1.
      if (tid == 256) {
        mbar_wait(empty + 3, (p.tiles - 1) & 1);
        mbar_expect(dstReady, L::slabs * B);
#pragma unroll
        for (int j = 0; j < L::slabs; ++j)
          tma3(smem + L::R + j * B, &p.out, dstReady, j * 64, row0);
      }
      // Wait for the complete residual before any lane replaces its BF16
      // pair. This also orders the in-place write after all input reads.
      mbar_wait(dstReady, 0);
    }
    auto residual = [&](auto& vals, int col) {
#pragma unroll
      for (int j = 0; j < int(sizeof(vals) / (2 * sizeof(float))); ++j) {
        const int c = col + (j / 2) * 8 + q * 2;
        if constexpr (C == 192) {
          auto* at = reinterpret_cast<float2*>(msaR(reinterpret_cast<float*>(smem + L::R), r + (j & 1) * 8, c));
          *at = make_float2(fmaf(vals[2*j], p.inv2, at->x), fmaf(vals[2*j+1], p.inv2, at->y));
        } else {
          auto* pair = reinterpret_cast<uint32_t*>(smem + L::R + c / 64 * B + sw(r + (j & 1) * 8, (c % 64) * 2));
          const uint32_t old = *pair;
          *pair = pack_bf16(fmaf(vals[2 * j], p.inv2, bflo(old)), fmaf(vals[2 * j + 1], p.inv2, bfhi(old)));
        }
      }
    };
    residual(acc, first);
    residual(tail, first + mainCols);
    asm volatile("fence.proxy.async.shared::cta; barrier.cta.sync 2, 256;" ::: "memory");
    if constexpr (C == 192) {
#pragma unroll
      for (int i = tid - 256; i < 64 * 48; i += 256) {
        const int y = i / 48, c = (i % 48) * 4;
        if (row0 + y < p.rows) {
          const float* src = msaR(reinterpret_cast<float*>(smem + L::R), y, c);
          *reinterpret_cast<float4*>(p.head.dst + (size_t)(row0 + y) * 192 + c) =
              *reinterpret_cast<const float4*>(src);
        }
      }
    } else if (tid == 256 && row0 < p.rows) {
#pragma unroll
      for (int j = 0; j < L::slabs; ++j) tma_store3(&p.out, smem + L::R + j * B, j * 64, row0);
      asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;" ::: "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

template <int C, bool GO = false>
static bool launchFused8(const Fused8Args<C, GO>& p, cudaStream_t stream) {
  constexpr int bytes = Fused8Layout<C, GO>::bytes;
  static LF_TLS int available = -1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(((unsigned(p.rows) + 255) / 256) * 4);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = stream;
  if (available < 0) {
    cudaStreamCaptureStatus status;
    CK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) return false;
    int dev, clusters;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, dev));
    if (clusters) {
      smemAttrNamed(glu90Fused8K<C, GO>, bytes, "glu90::glu90Fused8K");
      CK(cudaOccupancyMaxPotentialClusterSize(&clusters, glu90Fused8K<C, GO>, &cfg));
    }
    available = clusters >= 4;
  }
  if (!available) return false;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 4;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, glu90Fused8K<C, GO>, p));
  return true;
}

#if LF_GLU90_FUSED8
bool tu_launchFused8(const __nv_bfloat16* x, __nv_bfloat16* dst, size_t rows, int C, int I,
                     const float* gamma, const float* beta, const uint8_t* w1, const uint8_t* w2,
                     float inv1, float hsc, float inv2, cudaStream_t stream) {
  Fused8Params p{};
  constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_128B;
  p.w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w1, {(uint64_t)C, 2ull * I, 1},
                    {(uint64_t)C, 2ull * I * C}, {128, 64, 1}, sw);
  p.w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w2, {(uint64_t)I, (uint64_t)C, 1},
                    {(uint64_t)I, (uint64_t)I * C}, {128, 64, 1}, sw);
  p.out = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {(uint64_t)C, rows, 1},
                     {2ull * C, 2ull * rows * C}, {64, 64, 1}, sw);
  p.x = x; p.gamma = gamma; p.beta = beta;
  p.inv1 = inv1; p.hsc = hsc; p.inv2 = inv2;
  p.rows = (int)rows; p.tiles = I / HN;
  return C == 320 ? launchFused8<320>(p, stream) : launchFused8<384>(p, stream);
}
#endif

#if LF_GOUTW_GLU90
bool tu_launchGout8(const uint8_t* gx, const uint8_t* gw, float alpha, __nv_bfloat16* dst,
                    size_t rows, int C, int I, const float* gamma, const float* beta,
                    const uint8_t* w1, const uint8_t* w2, float inv1, float hsc, float inv2,
                    cudaStream_t stream) {
  Gout8Params p{};
  constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_128B;
  p.w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w1, {(uint64_t)C, 2ull * I, 1},
                    {(uint64_t)C, 2ull * I * C}, {128, 64, 1}, sw);
  p.w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w2, {(uint64_t)I, (uint64_t)C, 1},
                    {(uint64_t)I, (uint64_t)I * C}, {128, 64, 1}, sw);
  p.out = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {(uint64_t)C, rows, 1},
                     {2ull * C, 2ull * rows * C}, {64, 64, 1}, sw);
  p.gx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gx, {(uint64_t)C, rows, 1},
                    {(uint64_t)C, rows * C}, {128, 64, 1}, sw);
  p.gw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gw, {(uint64_t)C, (uint64_t)C, 1},
                    {(uint64_t)C, (uint64_t)C * C}, {128, 64, 1}, sw);
  p.alpha = alpha; p.gamma = gamma; p.beta = beta;
  p.inv1 = inv1; p.hsc = hsc; p.inv2 = inv2;
  p.rows = (int)rows; p.tiles = I / HN;
  return C == 320 ? launchFused8<320, true>(p, stream) : launchFused8<448, true>(p, stream);
}
#endif

#if LF_MSA_OUT_GLU90 >= 2
bool tu_launchMsaFused8(const half* oh, const half* gate, const half* wo, float* dst,
                        int n, int S, int I, const float* gamma, const float* beta, const uint8_t* w1,
                        const uint8_t* w2, float inv1, float inv2, cudaStream_t stream) {
  constexpr int C = 192;
  MsaFused8Params p{};
  p.head = {oh, gate, wo, gamma, beta, dst, n, S, 0, S * n};
  constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_128B;
  p.w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w1, {(uint64_t)C, 2ull * I, 1},
                    {(uint64_t)C, 2ull * I * C}, {128, 64, 1}, sw);
  p.w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w2, {(uint64_t)I, (uint64_t)C, 1},
                    {(uint64_t)I, (uint64_t)I * C}, {128, 64, 1}, sw);
  p.rows = p.head.rows; p.tiles = I / HN;
  p.inv1 = inv1; p.inv2 = inv2; p.hsc = 1.f;
  return launchFused8<192, true>(p, stream);
}
#endif

}  // namespace glu90
