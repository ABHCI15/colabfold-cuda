// OpenDDE's structural tokens. The trunk runs on residues; after it each standard residue becomes a
// backbone and a sidechain token (a ligand atom stays one), the expander maps the trunk's single
// and pair onto those, a four-block refiner runs on them, and the diffusion and OpenDDE's own
// confidence head run in that token space. Transcribed from webgpu/af3/fold.js
// (expandToStructuralTokens), cpu/af3/structure/structural-expander.js and
// webgpu/af3/confidence/opendde-confidence.js. The layout, the structural batch (sbatch.*) and the
// pair features come from the exporter, which runs the page's own structural-tokens.js.
#pragma once
#include "confidence.cuh"

constexpr int DDE_ROLES = 7;

// The structural batch replaces the residue batch for everything after the trunk: every
// batch.<x> the structural batch carries is swapped with sbatch.<x> (and back, to write the
// structure on residues). The device copies of the swapped fields are dropped with them.
// A structural stage short of room for its own pair - ~4x the trunk's - runs the blocked triangle outright, as the
// template stack does on a trunk short of room (TIGHT_STACK): the whole form's answer (lever "tri.whole") was given
// for the trunk's smaller pair, and OpenDDE at 512 tokens under a T4's 15 GB took its confidence triangle's whole
// planes on it and ran out in the fifth (2026-12-01). With the room kept beside a whole form raised to its pair's
struct StructuralRoom {
  FloorFor floor; bool was;
  StructuralRoom(size_t pairs, int C) : floor(pairs, C), was(TIGHT_STACK) { TIGHT_STACK = TIGHT_STACK || shortPair(pairs, C); }
  ~StructuralRoom() { TIGHT_STACK = was; }
};
inline void swapBatch() {
  std::vector<std::string> keys;
  for (auto& [name, e] : M.index) if (name.rfind("sbatch.", 0) == 0) keys.push_back(name.substr(7));
  for (auto& k : keys) {
    std::string a = "batch." + k, b = "sbatch." + k;
    if (!M.index.count(a)) { M.index[a] = M.index[b]; M.index.erase(b); }
    else std::swap(M.index[a], M.index[b]);
    for (auto* key : {&a, &b}) { WF.erase(*key); WH.erase(*key); WLEN.erase(*key); IDEV.erase(*key); }
  }
}

// a structural-stage seam against oracle.structural.stages.<name>, whose token axis the reference
// pads (160 for 6MRR's 130): the first `rows` rows (and, for a [N][N] matrix, columns) compared
inline void structuralTap(const char* name, const float* d, int rows, int cols, bool square = false) {
  std::string k = std::string("oracle.structural.stages.") + name;
  if (!M.has(k)) return;
  int N = (int)M.meta(k + ".shape0");
  std::vector<float> mine = download(d, (size_t)rows * (square ? rows : cols)), theirs;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < (square ? rows : cols); ++j) theirs.push_back(M.f(k)[(size_t)i * (square ? N : cols) + j]);
  printf("  %-24s relRMS %.3e  (%d of the oracle's %d tokens)\n", name, relRms(mine.data(), theirs.data(), mine.size()), rows, N);
}
struct Structural {
  int n = 0;
  float *single = nullptr, *pair = nullptr, *targetFeat = nullptr, *bias = nullptr;
  float *seqMask = nullptr, *pairMask = nullptr;
  bool pair16 = false;          // `pair` bf16 (the fast path), its readers told so: the refiner's PAIR16, prepareDiffusion
};

// targetFeat[parent] + role embedding (the expander's s_inputs), or the parent's single
__global__ void gatherParentK(const float* src, const int* parent, const int* role, const float* roleEmb, float* out,
                              int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int i = (int)(t / C), c = (int)(t % C);
  out[t] = src[(size_t)parent[i] * C + c] + (roleEmb ? roleEmb[(size_t)role[i] * C + c] : 0.f);
}
__global__ void siluK(float* x, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = x[i]; x[i] = v / (1.f + expf(-v)); }
}
// out = a + b + roleEmb[role]
__global__ void singleStructK(float* out, const float* a, const float* b, const int* role, const float* roleEmb,
                              int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int i = (int)(t / C), c = (int)(t % C);
  out[t] = a[t] + b[t] + roleEmb[(size_t)role[i] * C + c];
}
// the residue pair under each structural pair, in matrix-group order
__global__ void gatherPairSortedK(const float* pair, const int* order, const int* parent, float* out, int n, int nRes,
                                  int C, size_t rows) {       // (rows: of `order`, from its pointer - a chunk of it)
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= rows * c4) return;
    size_t r = t4 / c4; int c = (int)(t4 % c4) << 2;
    int ij = order[r], i = ij / n, j = ij % n;
    reinterpret_cast<float4*>(out)[t4] = *reinterpret_cast<const float4*>(pair + ((size_t)parent[i] * nRes + parent[j]) * C + c);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  int ij = order[r], i = ij / n, j = ij % n;
  out[t] = pair[((size_t)parent[i] * nRes + parent[j]) * C + c];
}
// pair[ij] = gathered + projected + the five boolean-feature embeddings (the false row counts)
template <class PT>
__global__ void scatterPairK(PT* pair, const float* gathered, const float* projected, const int* order,
                             const int* sameParent, const int* twin, const int* prev, const int* next, const int* type,
                             const float* eSame, const float* eTwin, const float* ePrev, const float* eNext,
                             const float* eType, int n, int C, size_t rows) {
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= rows * c4) return;
    size_t r = t4 / c4; int c = (int)(t4 % c4) << 2;
    int ij = order[r];
    float4 g = reinterpret_cast<const float4*>(gathered)[t4];
    float4 p = reinterpret_cast<const float4*>(projected)[t4];
    float4 es = *reinterpret_cast<const float4*>(eSame + sameParent[ij] * C + c);
    float4 et = *reinterpret_cast<const float4*>(eTwin + twin[ij] * C + c);
    float4 ep = *reinterpret_cast<const float4*>(ePrev + prev[ij] * C + c);
    float4 en = *reinterpret_cast<const float4*>(eNext + next[ij] * C + c);
    float4 ey = *reinterpret_cast<const float4*>(eType + type[ij] * C + c);
    const float4 v = make_float4(g.x + p.x + es.x + et.x + ep.x + en.x + ey.x, g.y + p.y + es.y + et.y + ep.y + en.y + ey.y,
                                 g.z + p.z + es.z + et.z + ep.z + en.z + ey.z, g.w + p.w + es.w + et.w + ep.w + en.w + ey.w);
    if constexpr (std::is_same_v<PT, float>) {
      *reinterpret_cast<float4*>(pair + (size_t)ij * C + c) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 w; w.x = *reinterpret_cast<uint32_t*>(&lo); w.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(pair + (size_t)ij * C + c) = w;
    }
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  int ij = order[r];
  pair[(size_t)ij * C + c] = (PT)(gathered[t] + projected[t] + eSame[sameParent[ij] * C + c] + eTwin[twin[ij] * C + c]
                                + ePrev[prev[ij] * C + c] + eNext[next[ij] * C + c] + eType[type[ij] * C + c]);
}
__global__ void attentionBiasK(float* bias, const int* sameParent, const int* twin, const int* prev, const int* next,
                               const int* type, const float* bSame, const float* bTwin, const float* bPrev,
                               const float* bNext, const float* bType, size_t pairs) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  bias[ij] = bSame[0] * sameParent[ij] + bTwin[0] * twin[ij] + bPrev[0] * prev[ij] + bNext[0] * next[ij]
           + bType[type[ij]];
}

// GPU construction of role-sorted pair order (bit-identical to CPU prefix-bucket loop)
__global__ void buildRoleOrderK(const int* __restrict__ roleToks, const int* __restrict__ roleOff,
                                const int* __restrict__ start, int* __restrict__ order, int n, size_t pairs) {
  __shared__ int sStart[DDE_ROLES * DDE_ROLES + 1], sOff[DDE_ROLES + 1];
  if (threadIdx.x <= DDE_ROLES * DDE_ROLES) sStart[threadIdx.x] = start[threadIdx.x];
  if (threadIdx.x <= DDE_ROLES) sOff[threadIdx.x] = roleOff[threadIdx.x];
  __syncthreads();
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pairs) return;
  int u = (int)idx;
  int lo = 0, hi = DDE_ROLES * DDE_ROLES;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (sStart[mid] <= u) lo = mid; else hi = mid;
  }
  int k = lo;
  int q = u - sStart[k];
  int r1 = k / DDE_ROLES, r2 = k - r1 * DDE_ROLES;
  int cnt2 = sOff[r2 + 1] - sOff[r2];
  int i = roleToks[sOff[r1] + q / cnt2];
  int j = roleToks[sOff[r2] + q % cnt2];
  order[idx] = i * n + j;
}
template <class PT_IN>
__global__ void gatherPairSorted16K(const float* __restrict__ pair, const int* __restrict__ order,
                                    const int* __restrict__ parent, half* __restrict__ out,
                                    int n, int nRes, int C, size_t rows,
                                    sm89::F8* __restrict__ out8 = nullptr) {
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= rows * c4) return;
    size_t r = t4 / c4; int c = (int)(t4 % c4) << 2;
    int ij = order[r], i = ij / n, j = ij % n;
    float4 v = pairLd4<PT_IN>(pair, ((size_t)parent[i] * nRes + parent[j]) * C + c);
    half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
    uint2 w; w.x = *reinterpret_cast<uint32_t*>(&h0); w.y = *reinterpret_cast<uint32_t*>(&h1);
    reinterpret_cast<uint2*>(out)[t4] = w;
    if (out8) {
      float2 q0 = __half22float2(h0), q1 = __half22float2(h1);
      uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(q0.x * 0.25f, q0.y * 0.25f), __NV_SATFINITE, __NV_E4M3);
      uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(q1.x * 0.25f, q1.y * 0.25f), __NV_SATFINITE, __NV_E4M3);
      reinterpret_cast<uint32_t*>(out8)[t4] = lo | (hi << 16);
    }
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  int ij = order[r], i = ij / n, j = ij % n;
  half hv = __float2half(pairLd<PT_IN>(pair, ((size_t)parent[i] * nRes + parent[j]) * C + c));
  out[t] = hv;
  if (out8) out8[t] = sm89::F8(__half2float(hv) * 0.25f);
}
template <class PT_OUT>
__global__ void scatterPair16K(PT_OUT* __restrict__ pair, const half* __restrict__ gathered,
                               const half* __restrict__ projected, const int* __restrict__ order,
                               const int* __restrict__ sameParent, const int* __restrict__ twin,
                               const int* __restrict__ prev, const int* __restrict__ next, const int* __restrict__ type,
                               const float* __restrict__ eSame, const float* __restrict__ eTwin,
                               const float* __restrict__ ePrev, const float* __restrict__ eNext,
                               const float* __restrict__ eType, int n, int C, size_t rows) {
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= rows * c4) return;
    size_t r = t4 / c4; int c = (int)(t4 % c4) << 2;
    int ij = order[r];
    uint2 gu = reinterpret_cast<const uint2*>(gathered)[t4];
    uint2 pu = reinterpret_cast<const uint2*>(projected)[t4];
    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gu.x));
    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gu.y));
    float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pu.x));
    float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pu.y));
    float4 es = *reinterpret_cast<const float4*>(eSame + sameParent[ij] * C + c);
    float4 et = *reinterpret_cast<const float4*>(eTwin + twin[ij] * C + c);
    float4 ep = *reinterpret_cast<const float4*>(ePrev + prev[ij] * C + c);
    float4 en = *reinterpret_cast<const float4*>(eNext + next[ij] * C + c);
    float4 ey = *reinterpret_cast<const float4*>(eType + type[ij] * C + c);
    const float4 v = make_float4(g0.x + p0.x + es.x + et.x + ep.x + en.x + ey.x,
                                 g0.y + p0.y + es.y + et.y + ep.y + en.y + ey.y,
                                 g1.x + p1.x + es.z + et.z + ep.z + en.z + ey.z,
                                 g1.y + p1.y + es.w + et.w + ep.w + en.w + ey.w);
    if constexpr (std::is_same_v<PT_OUT, float>) {
      *reinterpret_cast<float4*>(pair + (size_t)ij * C + c) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 w; w.x = *reinterpret_cast<uint32_t*>(&lo); w.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(pair + (size_t)ij * C + c) = w;
    }
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  int ij = order[r];
  pair[(size_t)ij * C + c] = (PT_OUT)(__half2float(gathered[t]) + __half2float(projected[t]) +
    eSame[sameParent[ij] * C + c] + eTwin[twin[ij] * C + c] + ePrev[prev[ij] * C + c] +
    eNext[next[ij] * C + c] + eType[type[ij] * C + c]);
}

// The expander and the refiner. Reads the residue batch (call before swapBatch).
// parkTrunk: the residue trunk's pair (parkBytes long) - read by the expander alone. The refiner, the diffusion and the
// sampler run on the structural pair, and the confidence head (af3.cu) brings it back where it finds it parked
inline Structural expandStructural(const float* trunkSingle, const float* trunkPair, const float* targetFeat, int nRes,
                                   bool fast, float** parkTrunk = nullptr, size_t parkBytes = 0, bool trunkPair16 = false) {
  const std::string E = "expander.";
  Structural s;
  s.n = (int)M.meta("sbatch.tokens");
  int n = s.n;
  int F = (int)M.meta(E + "singleInputChannels"), Cs = (int)M.meta(E + "singleChannels"), C = (int)M.meta(E + "pairChannels");
  if ((int)M.meta(E + "roles") != DDE_ROLES) { fprintf(stderr, "the expander has %d roles, not 7\n", (int)M.meta(E + "roles")); lfExit(1); }
  size_t pairs = (size_t)n * n;
  StructuralRoom roomHere(pairs, C);     // (short of room for the structural pair: the blocked triangle - above)
  const int* parent = Idev("structural.parent"); const int* role = Idev("structural.role");
  // s_inputs and the single
  s.targetFeat = poolAlloc((size_t)n * F);
  gatherParentK<<<blocks((size_t)n * F), 256, 0, STREAM>>>(targetFeat, parent, role, W(E + "singleInputRoleEmbedding"),
                                                          s.targetFeat, n, F);
  float* ps = scratch<float>("st.parentSingle", (size_t)n * Cs);
  gatherParentK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(trunkSingle, parent, role, nullptr, ps, n, Cs);
  float* ln = scratch<float>("st.ln", (size_t)n * Cs);
  layerNorm2<float, float>(ps, ln, n, Cs, E + "singleSplitNormScale", E + "singleSplitNormOffset");
  float* hidden = scratch<float>("st.hidden", (size_t)n * 2 * Cs);
  linear<float, float>(ln, hidden, n, Cs, 2 * Cs, E + "singleSplit1");
  siluK<<<blocks((size_t)n * 2 * Cs), 256, 0, STREAM>>>(hidden, (size_t)n * 2 * Cs);
  float* proj = scratch<float>("st.proj", (size_t)n * Cs);
  linear<float, float>(hidden, proj, n, 2 * Cs, Cs, E + "singleSplit2");
  s.single = poolAlloc((size_t)n * Cs);
  singleStructK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(s.single, ps, proj, role, W(E + "singleRoleEmbedding"), n, Cs);
  structuralTap("expander.targetFeat", s.targetFeat, n, F);
  structuralTap("expander.single", s.single, n, Cs);
  // the pair: each structural pair through the matrix its two roles name (49 of them), as one
  // GEMM per matrix over the pairs sorted by it
  const int* hp = M.i("structural.parent"); const int* hr = M.i("structural.role");
  (void)hp;
  if (lenW(E + "pairBlockProj") != (size_t)DDE_ROLES * DDE_ROLES * C * C) { fprintf(stderr, "pairBlockProj is not 49 x C x C\n"); lfExit(1); }
  // the structural pair in bf16 on the fast path, as the trunk's (PAIR16): half the bytes of the stage's largest tensor -
  // 18 GB of 36 at 4,204 structural tokens (OpenDDE-v2's CASP17 9yrq) - and the refiner's blocks on their bf16 forms
  s.pair16 = fast;
  s.pair = poolAlloc(fast ? (pairs * C + 1) / 2 : pairs * C);
  const int *sp = Idev("structural.sameParent"), *tw = Idev("structural.twin"), *pv = Idev("structural.prevBackbone"),
            *nx = Idev("structural.nextBackbone"), *ty = Idev("structural.rolePairType");
  int* dOrder = scratch<int>("st.order", pairs);
  const bool sm89FastExp = fast && sm89::enabled() && C == 384;
  if (sm89FastExp) {
    int roleCnt[DDE_ROLES] = {}, roleOff[DDE_ROLES + 1] = {};
    for (int i = 0; i < n; ++i) ++roleCnt[hr[i]];
    for (int r = 0; r < DDE_ROLES; ++r) roleOff[r + 1] = roleOff[r] + roleCnt[r];
    std::vector<int> start(DDE_ROLES * DDE_ROLES + 1, 0);
    for (int r1 = 0; r1 < DDE_ROLES; ++r1)
      for (int r2 = 0; r2 < DDE_ROLES; ++r2)
        start[r1 * DDE_ROLES + r2 + 1] = roleCnt[r1] * roleCnt[r2];
    for (int k = 0; k < DDE_ROLES * DDE_ROLES; ++k) start[k + 1] += start[k];
    static LF_TLS std::vector<int> meta;
    meta.assign((size_t)n + (DDE_ROLES + 1) + (DDE_ROLES * DDE_ROLES + 1), 0);
    int fillR[DDE_ROLES];
    for (int r = 0; r < DDE_ROLES; ++r) fillR[r] = roleOff[r];
    for (int i = 0; i < n; ++i) meta[fillR[hr[i]]++] = i;
    for (int r = 0; r <= DDE_ROLES; ++r) meta[n + r] = roleOff[r];
    for (int k = 0; k <= DDE_ROLES * DDE_ROLES; ++k) meta[n + DDE_ROLES + 1 + k] = start[k];
    int* dMeta = scratch<int>("st.roleMeta", meta.size());
    CK(cudaMemcpyAsync(dMeta, meta.data(), meta.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    buildRoleOrderK<<<blocks(pairs), 256, 0, STREAM>>>(dMeta, dMeta + n, dMeta + n + DDE_ROLES + 1, dOrder, n, pairs);
    const size_t per = std::min<size_t>(pairs, (size_t)4 << 20);
    half* gathered16 = scratch<half>("st.gathered16", (per + 16) * C);
    half* projected16 = scratch<half>("st.projected16", (per + 16) * C);
    CK(cudaMemsetAsync(gathered16 + per * C, 0, (size_t)16 * C * sizeof(half), STREAM));
    const bool useFp8Exp = fp8Tensor() && (pairs >= 65536);
    sm89::F8* gathered8 = useFp8Exp ? scratch<sm89::F8>("st.gathered8", (per + 16) * C) : nullptr;
    for (size_t a = 0; a < pairs; a += per) {
      size_t cnt = std::min(per, pairs - a);
      size_t gElems = (C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C);
      sm89::F8* fusedOut8 = useFp8Exp ? gathered8 : nullptr;
      if (trunkPair16)
        gatherPairSorted16K<__nv_bfloat16><<<blocks(gElems), 256, 0, STREAM>>>(trunkPair, dOrder + a, parent, gathered16, n, nRes, C, cnt, fusedOut8);
      else
        gatherPairSorted16K<float><<<blocks(gElems), 256, 0, STREAM>>>(trunkPair, dOrder + a, parent, gathered16, n, nRes, C, cnt, fusedOut8);
      if (useFp8Exp) {
        if (!fusedOut8) sm89::launchQuantHalfToF8(gathered16, gathered8, cnt * (size_t)C, 0.25f, STREAM);
        CK(cudaMemsetAsync(gathered8 + cnt * (size_t)C, 0, (size_t)16 * C, STREAM));
      }
      for (int k = 0; k < DDE_ROLES * DDE_ROLES; ++k) {
        size_t lo = std::max<size_t>(start[k], a), hi = std::min<size_t>(start[k + 1], a + cnt);
        if (lo >= hi) continue;
        std::string w = E + "pairBlockProj#" + std::to_string(k);
        if (!WF.count(w)) deviceWeight(w, (float*)W(E + "pairBlockProj") + (size_t)k * C * C, (size_t)C * C);
        size_t mPad = ((hi - lo + 15) / 16) * 16;
        if (useFp8Exp) {
          const sm89::W8& w8 = sm89::getWeight8_TN(w + ".sm89.tn8", Wh(w), C, C, 32.f);
          if (sm89::tryFp8GemmTN_F16(C, (int)mPad, C, w8.inv * 4.f, w8.wt, C,
                                     gathered8 + (lo - a) * C, C, projected16 + (lo - a) * C, C))
            continue;
        }
        linear<half, half>(gathered16 + (lo - a) * C, projected16 + (lo - a) * C, mPad, C, C, w);
      }
      scatterPair16K<<<blocks(gElems), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(s.pair), gathered16, projected16,
        dOrder + a, sp, tw, pv, nx, ty, W(E + "sameParentEmbedding"), W(E + "sameResidueTwinEmbedding"),
        W(E + "prevBbChainEmbedding"), W(E + "nextBbChainEmbedding"), W(E + "rolePairTypeEmbedding"), n, C, cnt);
    }
  } else {
    std::vector<int> order(pairs), start(DDE_ROLES * DDE_ROLES + 1, 0);
    for (size_t ij = 0; ij < pairs; ++ij) ++start[hr[ij / n] * DDE_ROLES + hr[ij % n] + 1];
    for (int k = 0; k < DDE_ROLES * DDE_ROLES; ++k) start[k + 1] += start[k];
    { std::vector<int> fill(start.begin(), start.end() - 1);
      for (size_t ij = 0; ij < pairs; ++ij) order[fill[hr[ij / n] * DDE_ROLES + hr[ij % n]]++] = (int)ij; }
    CK(cudaMemcpyAsync(dOrder, order.data(), pairs * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    // the sorted pairs whole, or - where two f32 [pairs, C] work buffers do not fit beside the pair they build (12.2 GB
    // each at 1450 residues) - in chunks of the sorted order, each role's GEMM over its part of the chunk (a GEMM of
    // other rows may round differently, so only there)
    const size_t per = lever("struct.whole", 2 * pairs * C * 4) ? pairs : std::max<size_t>(1, CHUNK / C);
    float* gathered = scratch<float>("st.gathered", per * C);
    float* projected = scratch<float>("st.projected", per * C);
    for (size_t a = 0; a < pairs; a += per) {
      size_t cnt = std::min(per, pairs - a);
      gatherPairSortedK<<<blocks((C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C)), 256, 0, STREAM>>>(trunkPair, dOrder + a, parent, gathered, n, nRes, C, cnt);
      for (int k = 0; k < DDE_ROLES * DDE_ROLES; ++k) {
        size_t lo = std::max<size_t>(start[k], a), hi = std::min<size_t>(start[k + 1], a + cnt);
        if (lo >= hi) continue;
        std::string w = E + "pairBlockProj#" + std::to_string(k);
        if (!WF.count(w)) deviceWeight(w, (float*)W(E + "pairBlockProj") + (size_t)k * C * C, (size_t)C * C);
        linear<float, float>(gathered + (lo - a) * C, projected + (lo - a) * C, hi - lo, C, C, w);
      }
      auto scatter = [&](auto* out) {
        scatterPairK<<<blocks((C & 3) == 0 ? (cnt * (C >> 2)) : (cnt * C)), 256, 0, STREAM>>>(out, gathered, projected, dOrder + a, sp, tw, pv, nx, ty,
          W(E + "sameParentEmbedding"), W(E + "sameResidueTwinEmbedding"), W(E + "prevBbChainEmbedding"),
          W(E + "nextBbChainEmbedding"), W(E + "rolePairTypeEmbedding"), n, C, cnt);
      };
      if (s.pair16) scatter(reinterpret_cast<__nv_bfloat16*>(s.pair)); else scatter(s.pair);
    }
  }
  s.bias = poolAlloc(pairs);
  attentionBiasK<<<blocks(pairs), 256, 0, STREAM>>>(s.bias, sp, tw, pv, nx, ty, W(E + "attnBiasSameParent"),
    W(E + "attnBiasSameResidueTwin"), W(E + "attnBiasPrevBbChain"), W(E + "attnBiasNextBbChain"),
    W(E + "attnBiasRolePairType"), pairs);
  structuralTap("expander.attnBias", s.bias, n, n, true);
  // the two f32 [pairs, C] work buffers read by nothing past the scatter: given back before the refiner, whose
  // pairformer blocks over the same structural pair need the room (9.8 GB each at 1300 residues, 2530 subtokens,
  // which is what the refiner's triangle ran out beside) - cheap through the scratch pool
  releaseScratch({ "st.gathered", "st.projected", "st.gathered16", "st.projected16", "st.gathered8", "st.order", "st.roleMeta", "s89_fp8ws" });
  // ...and on a card short of room the residue trunk's pair waits in host memory from here to the confidence head:
  // read by nothing until then, it sat beside the refiner's structural pair - 5.1 GB of bf16 at 2,234 residues,
  // OpenDDE-v2's widest, where the structural pair and the refiner's triangle are the fold's peak
  if (parkTrunk && *parkTrunk && parkWorthIt("struct.trunkPairOnCard", parkBytes)) parkToHost(*parkTrunk, parkBytes);
  // the masks, from the structural batch's own seq mask
  s.seqMask = poolAlloc(n); s.pairMask = poolAlloc(pairs);
  CK(cudaMemcpyAsync(s.seqMask, M.f("sbatch.seqMask"), n * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  outerMaskK<<<blocks(pairs), 256, 0, STREAM>>>(s.seqMask, s.pairMask, n);
  stage("structural.expand");
  // the refiner: four pairformer blocks, each adding the expander's attention bias
  bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  struct Pair16Scope { bool was; explicit Pair16Scope(bool on) : was(PAIR16) { PAIR16 = on; } ~Pair16Scope() { PAIR16 = was; } };
  Pair16Scope p16(s.pair16);
  sm89::NEXT_BLOCK_TRI_ARM = {};
  sm89::NEXT_BLOCK_TRI_READY = {};
  for (int k = 0; M.has("refiner.blocks." + std::to_string(k) + ".singleChannels"); ++k) {
    std::string B = "refiner.blocks." + std::to_string(k);
    if (fast && s.pair16 && M.has("refiner.blocks." + std::to_string(k + 1) + ".singleChannels")) {
      sm89::armNextBlockTriOut(n, C, s.pairMask, B, "refiner.blocks." + std::to_string(k + 1));
    }
    if (fast) pairformerBlockAt<half>(s.pair, s.single, s.pairMask, s.seqMask, n, C, Cs, B, swap, divide, s.bias);
    else pairformerBlockAt<float>(s.pair, s.single, s.pairMask, s.seqMask, n, C, Cs, B, swap, divide, s.bias);
    structuralTap(("refiner.block" + std::to_string(k) + ".single").c_str(), s.single, n, Cs);
  }
  sm89::NEXT_BLOCK_TRI_XN8 = {};
  sm89::NEXT_BLOCK_TRI_ARM = {};
  sm89::NEXT_BLOCK_TRI_READY = {};
  stage("structural.refine");
  releaseScratch({ "s89_gridin.", "tri.", "grid." });
  return s;
}

// ---------------------------------------------------------------- OpenDDE's confidence head
// pair + s1[j] + s2[i] + the distance's bin embedding (3.25 A up, 1.25 A bins, the last open) +
// the raw distance's projection, off the per-token coordinates the sampler produced
__global__ void ddePairDistK(const float* coords, float* distOut, int* binOut, int n, int bins) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  float sq = 0;
  for (int k = 0; k < 3; ++k) { float d = coords[i * 3 + k] - coords[j * 3 + k]; sq += d * d; }
  float distance = sqrtf(fmaxf(1e-10f, sq));
  int bin = (int)floorf((distance - 3.25f) * 0.8f);
  if (distance < 3.25f) bin = -1;
  if (bin >= bins) bin = bins - 1;
  distOut[ij] = distance;
  binOut[ij] = bin;
}
template <class PT = float>
__global__ void ddePairInitK(float* pair, const float* s1, const float* s2, const float* distIn, const int* binIn,
                             const float* Wd, const float* Wraw, int n, int C) {
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)n * n * c4) return;
    size_t ij = t4 / c4; int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    float4 p = pairLd4<PT>(pair, t4 << 2);
    float4 l = *reinterpret_cast<const float4*>(s1 + (size_t)j * C + c);
    float4 r = *reinterpret_cast<const float4*>(s2 + (size_t)i * C + c);
    float4 wr = *reinterpret_cast<const float4*>(Wraw + c);
    float d = distIn[ij]; int bin = binIn[ij];
    float4 wd = bin >= 0 ? *reinterpret_cast<const float4*>(Wd + (size_t)bin * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    p.x += l.x + r.x + wd.x + d * wr.x;
    p.y += l.y + r.y + wd.y + d * wr.y;
    p.z += l.z + r.z + wd.z + d * wr.z;
    p.w += l.w + r.w + wd.w + d * wr.w;
    pairSt4<PT>(pair, t4 << 2, p);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  int bin = binIn[ij]; float distance = distIn[ij];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + s1[(size_t)j * C + c] + s2[(size_t)i * C + c] +
             (bin >= 0 ? Wd[(size_t)bin * C + c] : 0.f) + distance * Wraw[c]);
}
// plddt_weight [slot][c][bin] -> [c][slot * bins + bin], so one GEMM gives every slot's logits
__global__ void slotMajorK(const float* w, float* out, int slots, int C, int bins) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)slots * C * bins) return;
  int b = (int)(t % bins); size_t r = t / bins; int c = (int)(r % C), slot = (int)(r / C);
  out[(size_t)c * slots * bins + slot * bins + b] = w[t];
}
// Deterministic per-row double reduction for pTM / ipTM (eliminates O(n^2) tmTerm D2H & CPU loop)
__global__ void ddeTmRowSumsK(const float* __restrict__ tm, const int* __restrict__ asym, int n,
                              double* __restrict__ rowTotAll, double* __restrict__ rowTotInter,
                              int* __restrict__ rowCntInter) {
  int i = (int)blockIdx.x;
  if (i >= n) return;
  int tx = (int)threadIdx.x;
  int ai = asym[i];
  const float* row = tm + (size_t)i * (size_t)n;
  double sAll = 0.0, sInter = 0.0;
  int cInter = 0;
  for (int j = tx; j < n; j += 256) {
    double v = (double)row[j];
    sAll += v;
    if (asym[j] != ai) { sInter += v; ++cInter; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    sAll   += __shfl_down_sync(~0u, sAll, o);
    sInter += __shfl_down_sync(~0u, sInter, o);
    cInter += __shfl_down_sync(~0u, cInter, o);
  }
  __shared__ double smAll[8], smInter[8];
  __shared__ int smCnt[8];
  if ((tx & 31) == 0) {
    int w = tx >> 5;
    smAll[w] = sAll; smInter[w] = sInter; smCnt[w] = cInter;
  }
  __syncthreads();
  if (tx == 0) {
    double tAll = 0.0, tInter = 0.0;
    int tCnt = 0;
    for (int w = 0; w < 8; ++w) { tAll += smAll[w]; tInter += smInter[w]; tCnt += smCnt[w]; }
    rowTotAll[i] = tAll;
    rowTotInter[i] = tInter;
    rowCntInter[i] = tCnt;
  }
}
__global__ void ddeChainRowSumsPaeMinK(const float* __restrict__ tmc, const float* __restrict__ pae,
                                       const int* __restrict__ lOf, const int* __restrict__ aOf,
                                       const char* __restrict__ frame, int n, int nc,
                                       double* __restrict__ rowChainSum, double* __restrict__ rowPaeMin) {
  int i = (int)blockIdx.x;
  if (i >= n) return;
  int tx = (int)threadIdx.x;
  const float* tmRow = tmc + (size_t)i * (size_t)n;
  const float* paeRow = pae + (size_t)i * (size_t)n;
  const bool activePae = (frame[i] != 0) && (aOf[i] < nc);
  __shared__ double smSum[8], smMin[8];
  for (int c = 0; c < nc; ++c) {
    double sTm = 0.0, mPae = INFINITY;
    for (int j = tx; j < n; j += 256) {
      if (lOf[j] == c) sTm += (double)tmRow[j];
      if (activePae && aOf[j] == c) {
        double v = (double)paeRow[j];
        if (v < mPae) mPae = v;
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      sTm += __shfl_down_sync(~0u, sTm, o);
      double om = __shfl_down_sync(~0u, mPae, o);
      if (om < mPae) mPae = om;
    }
    if ((tx & 31) == 0) {
      int w = tx >> 5;
      smSum[w] = sTm;
      smMin[w] = mPae;
    }
    __syncthreads();
    if (tx == 0) {
      double tot = 0.0, best = INFINITY;
      for (int w = 0; w < 8; ++w) {
        tot += smSum[w];
        if (smMin[w] < best) best = smMin[w];
      }
      rowChainSum[(size_t)i * nc + c] = tot;
      rowPaeMin[(size_t)i * nc + c] = best;
    }
    __syncthreads();
  }
}
// tokens' coordinates, refined pair and single, s_inputs: all on the structural tokens.
// Returns pLDDT per structural atom slot, PAE/PDE per structural pair, and the per-pair TM terms: the global one (d0
// from `tmTokens`, the residue count pTM is reported over) and AF3's interface one (tmChainK: d0 from the residue
// tokens of the pair's chains, each structural token in its parent residue's chain) - af3.cu gathers both to the
// residue pairs, as af3-any-model gathers the logits before tmscore_adjusted_pae
struct DdeConfidence {
  std::vector<float> plddt, pae, pde, tmTerm, tmChain;
  std::vector<double> rowTotAll, rowTotInter;
  std::vector<int> rowCntInter;
  bool hasRowSums = false;
  std::vector<double> chainRowSum, chainPaeMin;
  const char* paeJsonPtr = nullptr;
  size_t paeJsonLen = 0;
  bool hasChainSummaries = false;
};
inline DdeConfidence ddeConfidence(const float* refinedPair, const float* refinedSingle, const float* sInputs,
                                   const float* coords, const float* seqMask, const float* pairMask, const float* bias,
                                   int n, int dense, int tmTokens, bool consume = false, bool residueTokens = false,
                                   bool pair16 = false, bool needPde = true, const int* resAsymHost = nullptr,
                                   int sampleSlot = -1) {
  const std::string P = "ddeConfidence.";
  int C = (int)M.meta(P + "pairChannels"), Cs = (int)M.meta(P + "singleChannels"), F = (int)M.meta(P + "singleInputChannels");
  int bins = (int)M.meta(P + "distanceBins"), paeBins = (int)M.meta(P + "paeBins"), pdeBins = (int)M.meta(P + "pdeBins");
  int slots = (int)M.meta(P + "denseSlots"), PB = (int)M.meta(P + "plddtBins");
  if (slots != dense) { fprintf(stderr, "plddt_weight has %d slots, the batch %d\n", slots, dense); lfExit(1); }
  size_t pairs = (size_t)n * n;
  StructuralRoom roomHere(pairs, C);     // (short of room for the structural pair: the blocked triangle - above)
  static LF_TLS int heldNc = 0, heldN = 0;
  static LF_TLS int heldOutNc = 0;
  static LF_TLS std::vector<int> heldOutAOf;
  static LF_TLS std::vector<char> heldOutFrame;
  const bool sm89FastConf = sm89::enabled() && CONF_HALF && C == 384;
  const bool reuseHit = sm89FastConf && CONF_REUSE && CONF_HELD && heldN == n;
  const bool gpuRowSums = sm89FastConf && residueTokens && (resAsymHost != nullptr);
  int* dResAsym = gpuRowSums ? scratch<int>("dc.resAsym", n) : nullptr;
  int* dOutLOf = gpuRowSums ? scratch<int>("dc.outLOf", n) : nullptr;
  int* dOutAOf = gpuRowSums ? scratch<int>("dc.outAOf", n) : nullptr;
  char* dOutFrame = gpuRowSums ? scratch<char>("dc.outFrame", n) : nullptr;

  float* snInit = scratch<float>("dc.snInit", (size_t)n * Cs);
  float* s12 = scratch<float>("dc.s1", 2 * (size_t)n * C); float *s1 = s12, *s2 = s12 + (size_t)n * C;
  const size_t tablesLen = (size_t)pdeBins + paeBins + paeBins + PB;
  float* dTables = scratch<float>("dc.dPde", tablesLen);
  const float* dPde = dTables;
  const float* dPae = dTables + pdeBins;
  const float* dPer = dPae + paeBins;
  const float* dpc  = dPer + paeBins;
  ChainTm ct{};

  if (!reuseHit) {
    float* single = scratch<float>("dc.single", (size_t)n * Cs);
    CK(cudaMemcpyAsync(single, refinedSingle, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
    clampK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(single, 512.f, (size_t)n * Cs);
    layerNorm2<float, float>(single, snInit, n, Cs, P + "inputStrunkLnScale", P + "inputStrunkLnOffset");
    {
      std::string w2 = concatColumns(P + "s12~stack", 1, {{P + "s1", F * C, false}, {P + "s2", F * C, false}});
      const float one = 1.f, zero = 0.f;
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, n, F, &one, W(w2), CUDA_R_32F, C,
         (long long)F * C, sInputs, CUDA_R_32F, F, 0, &zero, s12, CUDA_R_32F, C,
         (long long)n * C, 2, F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
         F32_TF32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
    }
    auto centresFor = [](int nb) {
      std::vector<float> c(nb); for (int b = 0; b < nb; ++b) c[b] = 32.f / nb * (b + 0.5f); return c;
    };
    std::vector<float> pdeC = centresFor(pdeBins), paeC = centresFor(paeBins);
    double d0 = 1.24 * std::cbrt(std::max(tmTokens, 19) - 15.0) - 1.8;     // the TM term per pair off the PAE distribution
    std::vector<float> perBin(paeBins);
    for (int b = 0; b < paeBins; ++b) perBin[b] = (float)(1 / (1 + (double)paeC[b] * paeC[b] / (d0 * d0)));
    static LF_TLS std::vector<float> tables;
    tables.clear();
    tables.insert(tables.end(), pdeC.begin(), pdeC.end());
    tables.insert(tables.end(), paeC.begin(), paeC.end());
    tables.insert(tables.end(), perBin.begin(), perBin.end());
    for (int b = 0; b < PB; ++b) tables.push_back((b + 0.5f) / PB);
    CK(cudaMemcpyAsync(dTables, tables.data(), tables.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    {   // the residues' chains and live tokens, each structural token in its parent's
      const int nRes = (int)M.meta("batch.tokens");
      const int* parent = M.i("structural.parent"); const int* asym = M.i("batch.asymId"); const float* rseq = M.f("batch.seqMask");
      std::vector<int> chainRes(nRes); for (int r = 0; r < nRes; ++r) chainRes[r] = rseq[r] > 0 ? asym[r] : -1;
      ChainTm residues = chainTmTables(chainRes.data(), rseq, nRes, paeC.data(), paeBins, "dc.res");   // (the tables: residue counts)
      std::vector<int> resOf(nRes, -1);
      CK(cudaMemcpy(resOf.data(), residues.chainOf, nRes * sizeof(int), cudaMemcpyDeviceToHost));
      std::vector<int> of(n);
      for (int i = 0; i < n; ++i) of[i] = residueTokens ? resOf[i] : parent[i] >= 0 && parent[i] < nRes ? resOf[parent[i]] : -1;
      ct = residues;
      ct.chainOf = scratch<int>("dc.chainOf", n);
      CK(cudaMemcpy(ct.chainOf, of.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (gpuRowSums) {
      CK(cudaMemcpyAsync(dResAsym, resAsymHost, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      const int* outAsym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
      const float* outSeq = M.f("batch.seqMask");
      const ptm::Layout outL = ptm::layout(outAsym, outSeq, n);
      heldOutNc = outL.nc();
      heldOutAOf.assign(n, heldOutNc);
      for (int i = 0; i < n; ++i) {
        auto it = std::find(outL.ids.begin(), outL.ids.end(), outAsym[i]);
        if (it != outL.ids.end()) heldOutAOf[i] = (int)(it - outL.ids.begin());
      }
      heldOutFrame = tokenFrameMask(n);
      CK(cudaMemcpyAsync(dOutLOf, outL.of.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dOutAOf, heldOutAOf.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(dOutFrame, heldOutFrame.data(), (size_t)n * sizeof(char), cudaMemcpyHostToDevice, STREAM));
    }
    heldNc = ct.nc; heldN = n;
    if (sm89FastConf && CONF_REUSE) CONF_HELD = true;
  } else {
    ct.nc = heldNc;
    ct.chainOf = scratch<int>("dc.chainOf", n);
    ct.tables = scratch<float>("dc.res.chainTables", (size_t)heldNc * heldNc * paeBins);
  }

  float* sn = scratch<float>("dc.singleNorm", (size_t)n * Cs);
  CK(cudaMemcpyAsync(sn, snInit, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
  // consume: the refined pair worked on in place - the fold's last head, nothing reads it after (the copy is a whole
  // f32 pair, 7.7 GB at 1150 residues)
  const size_t pairBytes = pairs * C * (pair16 ? 2 : 4);
  float* pair = consume ? const_cast<float*>(refinedPair) : scratch<float>("dc.pair", (pairBytes + 3) / 4);
  if (!consume) CK(cudaMemcpyAsync(pair, refinedPair, pairBytes, cudaMemcpyDeviceToDevice, STREAM));
  float* dists = scratch<float>("dc.dists", pairs); int* dBins = scratch<int>("dc.bins", pairs);
  ddePairDistK<<<blocks(pairs), 256, 0, STREAM>>>(coords, dists, dBins, n, bins);
  size_t initGrid = (C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C);
  if (pair16) ddePairInitK<__nv_bfloat16><<<blocks(initGrid), 256, 0, STREAM>>>(pair, s1, s2, dists, dBins, W(P + "distance"), W(P + "distanceRaw"), n, C);
  else        ddePairInitK<float><<<blocks(initGrid), 256, 0, STREAM>>>(pair, s1, s2, dists, dBins, W(P + "distance"), W(P + "distanceRaw"), n, C);
  bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  {
    struct Pair16Scope { bool was; explicit Pair16Scope(bool on) : was(PAIR16) { PAIR16 = on; } ~Pair16Scope() { PAIR16 = was; } } p16Scope(pair16);
    sm89::NEXT_BLOCK_TRI_ARM = {};
    sm89::NEXT_BLOCK_TRI_READY = {};
    for (int k = 0; M.has(P + "blocks." + std::to_string(k) + ".singleChannels"); ++k) {
      std::string B = P + "blocks." + std::to_string(k);
      if (CONF_HALF && pair16 && M.has(P + "blocks." + std::to_string(k + 1) + ".singleChannels")) {
        sm89::armNextBlockTriOut(n, C, pairMask, B, P + "blocks." + std::to_string(k + 1));
      }
      if (CONF_HALF) pairformerBlockAt<half>(pair, sn, pairMask, seqMask, n, C, Cs, B, swap, divide, bias);
      else pairformerBlockAt<float>(pair, sn, pairMask, seqMask, n, C, Cs, B, swap, divide, bias);
    }
    sm89::NEXT_BLOCK_TRI_XN8 = {};
    sm89::NEXT_BLOCK_TRI_ARM = {};
    sm89::NEXT_BLOCK_TRI_READY = {};
  }
  // PAE from the pair, PDE from the symmetrised pair; 64 bins over [0, 32], softmax against centres - in blocks of
  // rows (each pair's LayerNorm, projection and expectation are its own, so byte-identical): the symmetrised and the
  // LayerNorm'd pair whole were two more f32 copies of the pair beside it and the refined one, 7.7 GB each at 1150
  // residues (2236 structural tokens), which is what ran out of a 40 GB card
  DdeConfidence out;
  int NB = std::max(paeBins, pdeBins);
  const size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(C, NB))));
  float* ln = (needPde || !sm89FastConf) ? scratch<float>("dc.ln", R * n * C) : nullptr;
  half* lnh = sm89FastConf ? scratch<half>("dc.lnh", R * n * C) : nullptr;
  float* sym = needPde ? scratch<float>("dc.sym", R * n * C) : nullptr;
  float* logits = scratch<float>("dc.logits", R * n * NB);
  float* pde = needPde ? scratch<float>("dc.pde", pairs) : nullptr;
  float* pae = scratch<float>("dc.pae", pairs);
  float* tm = scratch<float>("dc.tm", pairs);
  float* tmc = scratch<float>("dc.tmChain", pairs);
  for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
    size_t r = std::min(R, (size_t)n - r0), rows = r * n, p0 = r0 * n;
    if (needPde) {
      if (pair16) symmetriseRowsK<__nv_bfloat16><<<blocks(rows * C), 256, 0, STREAM>>>(pair, sym, p0, rows, n, C);
      else        symmetriseRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(pair, sym, n, C, r0, r);
      layerNorm2<float, float>(sym, ln, rows, C, P + "pdeLnScale", P + "pdeLnOffset");
      linear<float, float>(ln, logits, rows, C, pdeBins, P + "pde");
      expectationK<<<blocks(rows), 256, 0, STREAM>>>(logits, pde + p0, nullptr, rows, pdeBins, dPde, 0, 1.f);
    }
    if (sm89FastConf) {
      const float* pairRowPtr = pair16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(pair) + p0 * C)
                                       : (pair + p0 * C);
      const bool fusedPae = sm89::paeLnGemm8_384_64(pair16, pairRowPtr, logits, rows, C, paeBins, P);
      if (!fusedPae) {
        if (pair16) layerNorm2<__nv_bfloat16, half>(reinterpret_cast<const __nv_bfloat16*>(pair) + p0 * C, lnh, rows, C, P + "paeLnScale", P + "paeLnOffset");
        else        layerNorm2<float, half>(pair + p0 * C, lnh, rows, C, P + "paeLnScale", P + "paeLnOffset");
        linear<half, float>(lnh, logits, rows, C, paeBins, P + "pae");
      }
    } else {
      layerNorm2<float, float>(pair + p0 * C, ln, rows, C, P + "paeLnScale", P + "paeLnOffset");
      linear<float, float>(ln, logits, rows, C, paeBins, P + "pae");
    }
    expectationK<<<blocks(rows), 256, 0, STREAM>>>(logits, pae + p0, nullptr, rows, paeBins, dPae, 0, 1.f, tm + p0, dPer);
    tmChainK<<<blocks(rows), 256, 0, STREAM>>>(logits, tmc + p0, rows, p0, n, paeBins, ct.chainOf, ct.nc, ct.tables);
  }
  // pLDDT per atom: the token's normalised single against the matrix of the atom's dense slot
  std::string wk = P + "plddtWeight~slotMajor";
  if (!WF.count(wk)) {
    float* w = dalloc((size_t)slots * Cs * PB);
    slotMajorK<<<blocks((size_t)slots * Cs * PB), 256, 0, STREAM>>>(W(P + "plddtWeight"), w, slots, Cs, PB);
    deviceWeight(wk, w, (size_t)slots * Cs * PB);
  }
  float* pl = scratch<float>("dc.plddtLogits", (size_t)n * slots * PB);
  if (sm89FastConf) {
    half* slnh = scratch<half>("dc.slnh", (size_t)n * Cs);
    layerNorm2<float, half>(sn, slnh, n, Cs, P + "plddtLnScale", P + "plddtLnOffset");
    linear<half, float>(slnh, pl, n, Cs, slots * PB, wk);
  } else {
    float* sln = scratch<float>("dc.sln", (size_t)n * Cs);
    layerNorm2<float, float>(sn, sln, n, Cs, P + "plddtLnScale", P + "plddtLnOffset");
    linear<float, float>(sln, pl, n, Cs, slots * PB, wk);
  }
  float* plddt = scratch<float>("dc.plddt", (size_t)n * slots);
  expectationK<<<blocks((size_t)n * slots), 256, 0, STREAM>>>(pl, plddt, nullptr, (size_t)n * slots, PB, dpc, 0, 100.f);
  if (needPde) out.pde.resize(pairs);
  out.plddt.resize((size_t)n * slots);
  if (needPde) CK(cudaMemcpyAsync(out.pde.data(), pde, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  (void)sampleSlot;
  out.pae.resize(pairs);
  CK(cudaMemcpyAsync(out.pae.data(), pae, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  if (gpuRowSums) {
    double* dRowTotAll   = scratch<double>("dc.rowTotAll", n);
    double* dRowTotInter = scratch<double>("dc.rowTotInter", n);
    int*    dRowCntInter = scratch<int>("dc.rowCntInter", n);
    ddeTmRowSumsK<<<(unsigned)n, 256, 0, STREAM>>>(tm, dResAsym, n, dRowTotAll, dRowTotInter, dRowCntInter);
    out.rowTotAll.resize(n); out.rowTotInter.resize(n); out.rowCntInter.resize(n);
    out.hasRowSums = true;
    CK(cudaMemcpyAsync(out.rowTotAll.data(), dRowTotAll, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(out.rowTotInter.data(), dRowTotInter, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(out.rowCntInter.data(), dRowCntInter, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  } else {
    out.tmTerm.resize(pairs);
    CK(cudaMemcpyAsync(out.tmTerm.data(), tm, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  }
  const bool doChainGpu = gpuRowSums && heldOutNc >= 1 && heldOutNc <= 32;
  std::vector<double> hostRowPaeMin;
  if (doChainGpu) {
    double* dChainRowSum = scratch<double>("dc.chainRowSum", (size_t)n * heldOutNc);
    double* dRowPaeMin   = scratch<double>("dc.rowPaeMin",   (size_t)n * heldOutNc);
    ddeChainRowSumsPaeMinK<<<(unsigned)n, 256, 0, STREAM>>>(tmc, pae, dOutLOf, dOutAOf, dOutFrame, n, heldOutNc,
                                                            dChainRowSum, dRowPaeMin);
    out.chainRowSum.resize((size_t)n * heldOutNc);
    hostRowPaeMin.resize((size_t)n * heldOutNc);
    CK(cudaMemcpyAsync(out.chainRowSum.data(), dChainRowSum, (size_t)n * heldOutNc * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(hostRowPaeMin.data(), dRowPaeMin, (size_t)n * heldOutNc * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
  } else {
    out.tmChain.resize(pairs);
    CK(cudaMemcpyAsync(out.tmChain.data(), tmc, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  }
  CK(cudaMemcpyAsync(out.plddt.data(), plddt, (size_t)n * slots * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  if (doChainGpu) {
    out.chainPaeMin.assign((size_t)heldOutNc * heldOutNc, INFINITY);
    for (int i = 0; i < n; ++i) {
      if (!heldOutFrame[i]) continue;
      int a = heldOutAOf[i];
      if (a >= heldOutNc) continue;
      double* mnRow = out.chainPaeMin.data() + (size_t)a * heldOutNc;
      const double* rm = hostRowPaeMin.data() + (size_t)i * heldOutNc;
      for (int b = 0; b < heldOutNc; ++b) {
        if (rm[b] < mnRow[b]) mnRow[b] = rm[b];
      }
    }
    out.hasChainSummaries = true;
  }
  return out;
}
