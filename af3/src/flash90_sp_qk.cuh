// Arthur Zalevsky (#1091, d5e68e48). Included inside fl90 from the four 8-bit tail units.
// Only the common unit emits the kernel. Keep the sampled selector separate from its launch sites.
void launchSpQk(const Params& p, bool pair8, bool rem1, cudaStream_t stream);
#ifndef FL8_4X4_LAST

// Stage 2. Choose one mask per consumer item, including both halves of an eight-row item.
__global__ void __launch_bounds__(256) streamRows_spMode2QkK(const __grid_constant__ Params p, bool pair8, bool rem1) {
#if LF_FL90
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g8   = (int)blockIdx.x;
  const int h    = (int)blockIdx.y;
  const int n    = p.n;
  const int tiles = (n + 63) / 64;
  constexpr int pStep = 8, rStep = 4;
  constexpr float massTarget = 0.96f, qkScale = 1.f;
  const bool qPacked = p.qHp != 0;

  uint32_t* buf = p.spBuf;
  uint32_t* itemMaskG = buf + 16;
  const float* biasLseG = reinterpret_cast<const float*>(buf + SP_QK_BIAS);
  const uint32_t* biasBadG = buf + SP_QK_BAD;

  __shared__ float sQ[2][32][32];
  __shared__ float sK[2][32][32];
  __shared__ float sW[2][32][32];
  __shared__ uint32_t sBad;

  if (tid == 0) sBad = 0u;
  __syncthreads();

  auto e4m3ToF32 = [](uint8_t b) -> float {
    uint16_t pair = (uint16_t)b;
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pair));
    return __half2float(*reinterpret_cast<const half*>(&h2));
  };
  auto warpMax = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };

  const int nLiveHf = (8 * g8 + 4 < n) ? 2 : 1;
  const uint8_t* qU8 = p.spQ;
  const uint8_t* kU8 = p.spK;
  const size_t qPosStride = qPacked ? 32u : 128u;

  // Phase A: Strided coalesced load + average of Q and K per (hf, tile, d=lane).
  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = 2 * g8 + hf;
    const int rBase = rg * 4;
    const int rCnt = (rBase + 4 <= n) ? 4 : (n - rBase);
    for (int t = warp; t < tiles; t += 8) {
      const int pos0 = t * 64;
      const int cnt = (pos0 + 64 <= n) ? 64 : (n - pos0);
      float sumQ = 0.f, sumK = 0.f;
      int nAcc = 0;
      for (int rr = 0; rr < rCnt; rr += rStep) {
        const int row = rBase + rr;
        const uint8_t* qRow = qPacked
            ? (qU8 + ((size_t)h * (size_t)n + (size_t)row) * (size_t)n * 32u)
            : (qU8 + (size_t)row * (size_t)n * qPosStride + (size_t)h * 32u);
        // TOUT and GOUT-GIN pack [rg4][tile][head] with four SW32 key rows followed by V.
        const uint8_t* k8Row = kU8 + (((size_t)rg * tiles + t) * 4u + h) * 16384u + (size_t)rr * 2048u;
        for (int ks = 0; ks < cnt; ks += pStep) {
          const int pos = pos0 + ks;
          sumQ += e4m3ToF32(qRow[(size_t)pos * qPosStride + (size_t)lane]);
          sumK += e4m3ToF32(k8Row[ks * 32 + (lane ^ (((ks >> 2) & 1) << 4))]);
          ++nAcc;
        }
      }
      const float inv = (nAcc > 0) ? (1.f / (float)nAcc) : 0.f;
      sQ[hf][t][lane] = sumQ * inv;
      sK[hf][t][lane] = sumK * inv;
    }
  }
  __syncthreads();

  // Phase B: Coarse (Q_bar . K_bar) * qkScale + biasLse64 -> per-qt softmax weights sW[hf][qt][kt].
  for (int idx = warp; idx < nLiveHf * tiles; idx += 8) {
    const int hf = idx / tiles;
    const int qt = idx - hf * tiles;
    if (lane == 0 && biasBadG[h * 32 + qt] != 0u) atomicOr(&sBad, 1u);
    const float qv = sQ[hf][qt][lane];
    float myScore = -1e30f;
    for (int kt = 0; kt < tiles; ++kt) {
      float dot = qv * sK[hf][kt][lane];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(~0u, dot, off);
      if (lane == kt) myScore = qkScale * dot + biasLseG[(h * 32 + qt) * 32 + kt];
    }
    const int badLane = (lane < tiles) && (isnan(myScore) || (isinf(myScore) && myScore > 0.f));
    if (__any_sync(~0u, badLane) && lane == 0) atomicOr(&sBad, 1u);
    const float mx = warpMax(myScore);
    const float w = (lane < tiles && myScore > -1e20f && mx > -1e20f) ? exp2f(myScore - mx) : 0.f;
    const float z = warpSum(w);
    if (!(z > 0.f) || isnan(z) || isinf(z)) {
      if (lane == 0) atomicOr(&sBad, 1u);
      if (lane < tiles) sW[hf][qt][lane] = 0.f;
    } else if (lane < tiles) {
      sW[hf][qt][lane] = w / z;
    }
  }
  __syncthreads();

  // Phase C: One decision per consumer item (zero union inflation, incl. 8-row P8 / P8T pairs).
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  constexpr int spDiag = LF_FL_SP_DIAG;
  constexpr int minKeep = LF_FL_SP_MIN_K > 3 ? LF_FL_SP_MIN_K : 3;
  const bool forceLast = (((n - 1) % 64) + 1) <= 48;
  const bool forceDense = (sBad != 0u) || (massTarget >= 1.f);

  auto pickMask = [&](float myP, uint32_t fMask) -> uint32_t {
    if (forceDense) return fullM;
    const float pSum = warpSum(myP);
    myP = (pSum > 0.f) ? (myP / pSum) : ((lane < tiles) ? (1.f / (float)tiles) : 0.f);
    uint32_t m = fMask & fullM;
    float kept = warpSum(((lane < tiles) && (((m >> lane) & 1u) != 0u)) ? myP : 0.f);
    while ((kept < massTarget || __popc(m) < minKeep) && m != fullM) {
      const float cand = (lane < tiles && (((m >> lane) & 1u) == 0u)) ? myP : -1.f;
      const float bestV = warpMax(cand);
      const uint32_t tie = __ballot_sync(~0u, lane < tiles && (((m >> lane) & 1u) == 0u) && cand == bestV);
      if (tie == 0u) break;
      const int bestT = __ffs((int)tie) - 1;
      m |= (1u << bestT);
      if (bestV > 0.f) kept += bestV;
    }
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    return m & fullM;
  };

  // Match streamRows8_4x4K. An ordinary group has quads then triples. PAIR8
  // ends in a pair shared across both halves, preceded by a triple for rem1.
  const int groups = (tiles + 3) >> 2;
  const int quads = pair8 ? ((tiles - (rem1 ? 5 : 2)) >> 2) : tiles - 3 * groups;
  const int triples = pair8 ? (rem1 ? 1 : 0) : groups - quads;
  const int nItems = quads + triples + (int)pair8;
  for (int it = warp; it < nItems; it += 8) {
    const bool isP8 = pair8 && it == nItems - 1;
    const int qt0 = (it < quads) ? it * 4 : quads * 4 + (it - quads) * 3;
    const int nq = isP8 ? 2 : (it < quads ? 4 : 3);
    }
    uint32_t fBase = 0u;
    if (spDiag & 1) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) fBase |= (1u << q);
    }
    if (spDiag & 4) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
        if (q > 0) fBase |= (1u << (q - 1));
        if (q + 1 < tiles) fBase |= (1u << (q + 1));
      }
    }
    if (forceLast) fBase |= (1u << (tiles - 1));

    if (isP8) {
      float myP = 0.f;
      if (lane < tiles) {
        for (int hf = 0; hf < nLiveHf; ++hf)
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q)
            myP += sW[hf][q][lane];
      }
      uint32_t fMask = fBase;
      if (spDiag & 2) {
        const int rt0 = (8 * g8) >> 6;
        if (rt0 < tiles) fMask |= (1u << rt0);
        if (spDiag & 8) { if (rt0 > 0) fMask |= (1u << (rt0 - 1)); if (rt0 + 1 < tiles) fMask |= (1u << (rt0 + 1)); }
        if (8 * g8 + 4 < n) {
          const int rt1 = (8 * g8 + 4) >> 6;
          if (rt1 < tiles) fMask |= (1u << rt1);
          if (spDiag & 8) { if (rt1 > 0) fMask |= (1u << (rt1 - 1)); if (rt1 + 1 < tiles) fMask |= (1u << (rt1 + 1)); }
        }
      }
      const uint32_t m = pickMask(myP, fMask);
      if (lane == 0) {
        for (int hf = 0; hf < nLiveHf; ++hf) {
          const int rg = 2 * g8 + hf;
          uint32_t* dst = itemMaskG + (rg * p.heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    } else {
      for (int hf = 0; hf < nLiveHf; ++hf) {
        float myP = 0.f;
        if (lane < tiles) {
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) myP += sW[hf][q][lane];
        }
        uint32_t fMask = fBase;
        if (spDiag & 2) {
          const int rt = ((2 * g8 + hf) * 4) >> 6;
          if (rt < tiles) fMask |= (1u << rt);
          if (spDiag & 8) { if (rt > 0) fMask |= (1u << (rt - 1)); if (rt + 1 < tiles) fMask |= (1u << (rt + 1)); }
        }
        const uint32_t m = pickMask(myP, fMask);
        if (lane == 0) {
          const int rg = 2 * g8 + hf;
          uint32_t* dst = itemMaskG + (rg * p.heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = m;
        }
      }
    }
  }

  if (g8 == 0 && h == 0 && tid == 0) {
    buf[0] = 2u;
    buf[1] = (uint32_t)spDiag;
    buf[2] = (uint32_t)tiles;
    buf[3] = (uint32_t)p.heads;
    buf[4] = 0u;
    buf[5] = 0u;
    buf[6] = 0u;
  }
#else
  (void)p; (void)pair8; (void)rem1;
#endif
}

void launchSpQk(const Params& p, bool pair8, bool rem1, cudaStream_t stream) {
  // A normal same-stream launch waits for stage 1 and publishes the entire mask before attention.
  streamRows_spMode2QkK<<<dim3((p.n + 7) / 8, p.heads), 256, 0, stream>>>(p, pair8, rem1);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) { fprintf(stderr, "flash90_spQk: %s\n", cudaGetErrorString(e)); exit(1); }
}
#endif
