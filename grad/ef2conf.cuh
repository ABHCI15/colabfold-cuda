// ESMFold2's confidence head for training (Synthyra's, which biohub ships without; ef2/src/confidence.cuh is the
// forward it follows):
//   s = LN(s_inputs);  z = LN(z_trunk) + rel_pos + bonds + sToZ(s)_i + sToZ^T(s)_j + prodOut(in1(s)_i * in2(s)_j)
//                        + distance_embed[#(|x_rep_i - x_rep_j| > boundaries)]
//   z = z + blocks(z)          (four pair-only blocks of the trunk's form, their own weights)
//   single = (softmax_j(z @ attn) z) @ out;  pLDDT logits per atom = LN(single[token]) @ plddtWeight[slot]
//   PAE logits = (LN)(z) @ pae
// rel_pos and the bond weight are z_init's (ef2trunk.cuh's ZInit): one parameter, both gradients. The coordinates are
// an input (the sampler's; the distance bucket takes no gradient).
#pragma once
#include <cstdint>
#include "ef2trunk.cuh"
#include "af3conf.cuh"

namespace grad {
namespace ef2 {

struct Ef2Confidence {
  LayerNorm sInLn, zLn, paeLn, plddtLn;
  Linear sToZ, sToZT, in1, in2, prodOut, poolAttn, poolOut, pae;
  Param distEmb, plddtW;           // [edges + 1, C], [slots, Cs, bins]
  std::vector<real> edges;         // the distance boundaries (host)
  real* dEdges = nullptr;
  std::vector<af3::Pairformer> blocks;
  ZInit* zi = nullptr;             // its rel_pos and bond weight
  bool hasPaeLn = false;
  int Si = 0, C = 0, Cs = 0, slots = 0, bins = 0, pb = 0;
};
inline void forEachParam(Ef2Confidence& h, int nb, int pairFactor, const std::function<bool(const std::string&)>& has,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string P = "confidence/";
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(P + n + "/scale", l.g, C); f(P + n + "/offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; f(P + n, l.w, (size_t)K * N); };
  ln("sInputsNorm", h.sInLn, h.Si); ln("zNorm", h.zLn, h.C);
  lin("sToZ", h.sToZ, h.Si, h.C); lin("sToZTranspose", h.sToZT, h.Si, h.C);
  lin("sToZProdIn1", h.in1, h.Si, h.C); lin("sToZProdIn2", h.in2, h.Si, h.C); lin("sToZProdOut", h.prodOut, h.C, h.C);
  f(P + "distanceEmbedding", h.distEmb, (h.edges.size() + 1) * h.C);
  h.blocks.resize(nb);
  for (int k = 0; k < nb; ++k)
    af3::forEachParam(h.blocks[k], P + "blocks/" + std::to_string(k), h.C, 0, 0, 0, 0, 0, pairFactor, 0, false, false, f, false, false, "/");
  lin("poolingAttention", h.poolAttn, h.C, 1); lin("poolingOutput", h.poolOut, h.C, h.Cs);
  ln("plddtNorm", h.plddtLn, h.Cs);
  f(P + "plddtWeight", h.plddtW, (size_t)h.slots * h.Cs * h.bins);
  h.hasPaeLn = has(P + "paeNorm/scale"); if (h.hasPaeLn) ln("paeNorm", h.paeLn, h.C);
  lin("pae", h.pae, h.C, h.pb);
}

struct ConfInputs { const Tokens* tok; const real* x; const int *rep, *atomToToken, *slot; int A; };
struct ConfLogits { real *plddt, *pae; };          // [A, bins], [T T, pb]

// ---------------------------------------------------------------- packed 4-way s_inputs projections (FP32 / FP64)
__global__ void confPack4RealK(const real* __restrict__ w0, const real* __restrict__ w1, const real* __restrict__ w2,
                               const real* __restrict__ w3, real* __restrict__ W4, int K, int C) {
  const int Nt = 4 * C;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt), r = col / C, j = col % C;
  const real* src = r == 0 ? w0 : r == 1 ? w1 : r == 2 ? w2 : w3;
  W4[i] = src[(size_t)k * C + j];
}
__global__ void confUnpack4GradRealK(const real* __restrict__ dW4, real* g0, real* g1, real* g2, real* g3, int K, int C) {
  const int Nt = 4 * C;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt), r = col / C, j = col % C;
  real* dst = r == 0 ? g0 : r == 1 ? g1 : r == 2 ? g2 : g3;
  if (dst) dst[(size_t)k * C + j] += dW4[i];
}

// outerRows from strided l, rr [T, ld] -> prod [T^2, C] (real or bf16)
template <class IN, class OUT>
__global__ void confOuterRowsLdK(const IN* __restrict__ l, const IN* __restrict__ rr, int ld, OUT* __restrict__ out,
                                 int T, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  const int c = (int)(t % (size_t)C);
  const size_t ij = t / (size_t)C;
  const int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
  str(out + t, ldr(l + (size_t)i * ld + c) * ldr(rr + (size_t)j * ld + c));
}

// relOneHot's four active indices (ef2diff.cuh's relOneHotK): b0 in [0, 65], b1 in [0, 65], sameEnt at 132, b3 in [0, 5]
__device__ __forceinline__ void confRelBins(const int* ri, const int* asym, const int* sym, const int* ent, const int* ti,
                                            int i, int j, int& b0, int& b1, bool& sameEnt, int& b3) {
  constexpr int rb = 32, cb = 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  const int ai = asym[i], aj = asym[j], rii = ri[i], rij = ri[j];
  const bool sameChain = ai == aj, sameRes = rii == rij;
  b0 = sameChain ? clip(rii - rij + rb, 2 * rb) : 2 * rb + 1;
  b1 = sameChain && sameRes ? clip(ti[i] - ti[j] + rb, 2 * rb) : 2 * rb + 1;
  sameEnt = ent[i] == ent[j];
  b3 = sameChain ? 2 * cb + 1 : clip(sym[i] - sym[j] + cb, 2 * cb);
}

// Fused warp-per-pair z0 init: distance bucket + zLn(zTrunk) + r[i] + c[j] + distEmb[bucket] + relPos(i, j) + bonds * bondW
// added onto z0 (which already holds prodOut(l_i * rr_j)), avoiding the [T^2, 139] one-hot matrix and 6 pair passes.
template <int NW, class PR, class BuckT>
__global__ void confZ0InitRegK(const real* __restrict__ zTrunk, real* __restrict__ z0,
                               const real* __restrict__ zLnG, const real* __restrict__ zLnB, real eps,
                               real* __restrict__ mean, real* __restrict__ rstd,
                               const PR* __restrict__ rProj, const PR* __restrict__ cProj, int ldProj,
                               const real* __restrict__ x, const int* __restrict__ rep,
                               const real* __restrict__ edges, int nEdges, BuckT* __restrict__ bucket,
                               const real* __restrict__ distW,
                               const int* __restrict__ ri, const int* __restrict__ asym, const int* __restrict__ sym,
                               const int* __restrict__ ent, const int* __restrict__ ti, const real* __restrict__ relW,
                               const real* __restrict__ bonds, const real* __restrict__ bondW, int T) {
  constexpr int C = 32 * NW;
  const size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (ij >= (size_t)T * T) return;
  const int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);

  const real *xa = x + (size_t)rep[i] * 3, *xb = x + (size_t)rep[j] * 3;
  const float dx = (float)xa[0] - (float)xb[0], dy = (float)xa[1] - (float)xb[1], dz = (float)xa[2] - (float)xb[2];
  const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
  int bk = 0;
  for (int e0 = 0; e0 < nEdges; e0 += 32)
    bk += __popc(__ballot_sync(~0u, e0 + lane < nEdges && dist > (float)edges[e0 + lane]));
  if (lane == 0) bucket[ij] = (BuckT)bk;

  int b0, b1, b3; bool sameEnt;
  confRelBins(ri, asym, sym, ent, ti, i, j, b0, b1, sameEnt, b3);
  const real bond = bonds ? bonds[ij] : (real)0;

  const real* zr = zTrunk + ij * C;
  real xv[NW], s = 0;
#pragma unroll
  for (int k = 0; k < NW; ++k) { xv[k] = zr[lane + 32 * k]; s += xv[k]; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
#pragma unroll
  for (int k = 0; k < NW; ++k) { const real d = xv[k] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
  if (lane == 0) { mean[ij] = mu; rstd[ij] = rs; }

  real* out = z0 + ij * C;
  const PR *rr = rProj + (size_t)i * ldProj, *cr = cProj + (size_t)j * ldProj;
  const real *dw = distW + (size_t)bk * C;
  const real *rw0 = relW + (size_t)b0 * C, *rw1 = relW + (size_t)(66 + b1) * C,
             *rw2 = relW + (size_t)132 * C, *rw3 = relW + (size_t)(133 + b3) * C;
#pragma unroll
  for (int k = 0; k < NW; ++k) {
    const int c = lane + 32 * k;
    const real zn = (xv[k] - mu) * rs * zLnG[c] + zLnB[c];
    real rp = rw0[c] + rw1[c] + rw3[c];
    if (sameEnt) rp += rw2[c];
    out[c] += zn + ldr(rr + c) + ldr(cr + c) + dw[c] + rp + (bonds ? bond * bondW[c] : (real)0);
  }
}

template <class PR, class BuckT>
__global__ void confZ0InitGenK(const real* __restrict__ zTrunk, real* __restrict__ z0,
                               const real* __restrict__ zLnG, const real* __restrict__ zLnB, real eps,
                               real* __restrict__ mean, real* __restrict__ rstd,
                               const PR* __restrict__ rProj, const PR* __restrict__ cProj, int ldProj,
                               const real* __restrict__ x, const int* __restrict__ rep,
                               const real* __restrict__ edges, int nEdges, BuckT* __restrict__ bucket,
                               const real* __restrict__ distW,
                               const int* __restrict__ ri, const int* __restrict__ asym, const int* __restrict__ sym,
                               const int* __restrict__ ent, const int* __restrict__ ti, const real* __restrict__ relW,
                               const real* __restrict__ bonds, const real* __restrict__ bondW, int T, int C) {
  const size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (ij >= (size_t)T * T) return;
  const int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);

  const real *xa = x + (size_t)rep[i] * 3, *xb = x + (size_t)rep[j] * 3;
  const float dx = (float)xa[0] - (float)xb[0], dy = (float)xa[1] - (float)xb[1], dz = (float)xa[2] - (float)xb[2];
  const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
  int bk = 0;
  for (int e0 = 0; e0 < nEdges; e0 += 32)
    bk += __popc(__ballot_sync(~0u, e0 + lane < nEdges && dist > (float)edges[e0 + lane]));
  if (lane == 0) bucket[ij] = (BuckT)bk;

  int b0, b1, b3; bool sameEnt;
  confRelBins(ri, asym, sym, ent, ti, i, j, b0, b1, sameEnt, b3);
  const real bond = bonds ? bonds[ij] : (real)0;

  const real* zr = zTrunk + ij * C;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += zr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
  for (int c = lane; c < C; c += 32) { const real d = zr[c] - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
  if (lane == 0) { mean[ij] = mu; rstd[ij] = rs; }

  real* out = z0 + ij * C;
  const PR *rr = rProj + (size_t)i * ldProj, *cr = cProj + (size_t)j * ldProj;
  const real *dw = distW + (size_t)bk * C;
  const real *rw0 = relW + (size_t)b0 * C, *rw1 = relW + (size_t)(66 + b1) * C,
             *rw2 = relW + (size_t)132 * C, *rw3 = relW + (size_t)(133 + b3) * C;
  for (int c = lane; c < C; c += 32) {
    const real zn = (zr[c] - mu) * rs * zLnG[c] + zLnB[c];
    real rp = rw0[c] + rw1[c] + rw3[c];
    if (sameEnt) rp += rw2[c];
    out[c] += zn + ldr(rr + c) + ldr(cr + c) + dw[c] + rp + (bonds ? bond * bondW[c] : (real)0);
  }
}

template <class PR, class BuckT>
inline void confZ0Init(const Ef2Confidence& h, const ConfInputs& in, const real* zTrunk, real* z0, LnSave& lz,
                       const PR* rProj, const PR* cProj, int ldProj, BuckT* bucket, int T) {
  const size_t P = (size_t)T * T;
  if (!P) return;
  const unsigned gr = blocks(P, 8);
  const Tokens& tk = *in.tok;
  if (h.C == 256) {
    confZ0InitRegK<8, PR, BuckT><<<gr, 256, 0, STREAM>>>(
        zTrunk, z0, h.zLn.g.w, h.zLn.b.w, h.zLn.eps, lz.mean, lz.rstd, rProj, cProj, ldProj, in.x, in.rep, h.dEdges,
        (int)h.edges.size(), bucket, h.distEmb.w, tk.ri, tk.asym, tk.sym, tk.ent, tk.ti, h.zi->rel.w.w, tk.bonds,
        h.zi->bond.w, T);
  } else if (h.C == 128) {
    confZ0InitRegK<4, PR, BuckT><<<gr, 256, 0, STREAM>>>(
        zTrunk, z0, h.zLn.g.w, h.zLn.b.w, h.zLn.eps, lz.mean, lz.rstd, rProj, cProj, ldProj, in.x, in.rep, h.dEdges,
        (int)h.edges.size(), bucket, h.distEmb.w, tk.ri, tk.asym, tk.sym, tk.ent, tk.ti, h.zi->rel.w.w, tk.bonds,
        h.zi->bond.w, T);
  } else {
    confZ0InitGenK<PR, BuckT><<<gr, 256, 0, STREAM>>>(
        zTrunk, z0, h.zLn.g.w, h.zLn.b.w, h.zLn.eps, lz.mean, lz.rstd, rProj, cProj, ldProj, in.x, in.rep, h.dEdges,
        (int)h.edges.size(), bucket, h.distEmb.w, tk.ri, tk.asym, tk.sym, tk.ent, tk.ti, h.zi->rel.w.w, tk.bonds,
        h.zi->bond.w, T, h.C);
  }
}

// Single-pass atomic-free backward for distEmb, relPos and tokenBonds: each CTA owns a pair slab [p0, p1) and BC
// channels (every thread on the same pair ij, so shared-memory updates have zero atomics and zero bank conflicts),
// writing block partials reduced deterministically by sumColsK.
template <int BC, class BuckT>
__global__ void confZ0TermsBwdK(const real* __restrict__ dz0, const BuckT* __restrict__ bucket, int distBase, int distRows,
                                const int* __restrict__ ri, const int* __restrict__ asym, const int* __restrict__ sym,
                                const int* __restrict__ ent, const int* __restrict__ ti, bool doRel,
                                const real* __restrict__ bonds, bool doBond,
                                real* __restrict__ partRel, real* __restrict__ partDist, real* __restrict__ partBond,
                                int T, int C) {
  extern __shared__ __align__(16) unsigned char z0Sm[];
  real* acc = reinterpret_cast<real*>(z0Sm);   // [shRows][BC]
  const int shRows = (doRel ? 139 : 0) + distRows;
  const int tc = threadIdx.x, c = blockIdx.y * BC + tc;
  for (int i = tc; i < shRows * BC; i += BC) acc[i] = 0;
  __syncthreads();

  const size_t P = (size_t)T * T;
  const size_t per = (P + gridDim.x - 1) / gridDim.x, p0 = (size_t)blockIdx.x * per;
  const size_t p1 = p0 + per < P ? p0 + per : P;
  real sb = 0;
  if (c < C && p0 < p1) {
    int i = (int)(p0 / (size_t)T), j = (int)(p0 % (size_t)T);
    const int dOff = doRel ? 139 : 0;
    for (size_t ij = p0; ij < p1; ++ij) {
      const real g = dz0[ij * C + c];
      if (doRel) {
        int b0, b1, b3; bool sameEnt;
        confRelBins(ri, asym, sym, ent, ti, i, j, b0, b1, sameEnt, b3);
        acc[b0 * BC + tc] += g;
        acc[(66 + b1) * BC + tc] += g;
        if (sameEnt) acc[132 * BC + tc] += g;
        acc[(133 + b3) * BC + tc] += g;
      }
      if (distRows > 0) {
        const int bk = (int)bucket[ij] - distBase;
        if ((unsigned)bk < (unsigned)distRows) acc[(dOff + bk) * BC + tc] += g;
      }
      if (doBond) sb += bonds[ij] * g;
      if (++j == T) { j = 0; ++i; }
    }
  }
  if (c >= C) return;
  if (doRel) {
    real* dst = partRel + (size_t)blockIdx.x * 139 * C;
    for (int r = 0; r < 139; ++r) dst[(size_t)r * C + c] = acc[r * BC + tc];
  }
  if (distRows > 0) {
    const int dOff = doRel ? 139 : 0;
    real* dst = partDist + (size_t)blockIdx.x * (size_t)distRows * C;
    for (int r = 0; r < distRows; ++r) dst[(size_t)r * C + c] = acc[(dOff + r) * BC + tc];
  }
  if (doBond) partBond[(size_t)blockIdx.x * C + c] = sb;
}

template <class BuckT>
inline void confZ0TermsBwd(const real* dz0, const BuckT* bucket, int nBins, const Tokens& tok, real* dDist, real* dRel,
                           real* dBond, int T, int C) {
  const bool hasBond = tok.bonds && dBond;
  const bool hasRel = dRel != nullptr;
  const bool hasDist = dDist != nullptr && nBins > 0;
  if (!hasDist && !hasRel && !hasBond) return;
  const size_t P = (size_t)T * T;
  if (!P) return;
  const unsigned parts = (unsigned)std::min<size_t>(256, (P + 63) / 64);
  constexpr int BC = sizeof(real) == 4 ? 64 : 32;
  const int maxShRows = (int)((48 * 1024) / (BC * sizeof(real)));
  const dim3 gr(parts, (unsigned)((C + BC - 1) / BC));

  auto runPass = [&](int distBase, int distRows, bool doRel, bool doBond) {
    const int shRows = (doRel ? 139 : 0) + distRows;
    Scratch sc;
    real* partRel = doRel ? ARENA.get((size_t)parts * 139 * C) : nullptr;
    real* partDist = distRows > 0 ? ARENA.get((size_t)parts * (size_t)distRows * C) : nullptr;
    real* partBond = doBond ? ARENA.get((size_t)parts * C) : nullptr;
    confZ0TermsBwdK<BC, BuckT><<<gr, BC, (size_t)shRows * BC * sizeof(real), STREAM>>>(
        dz0, bucket, distBase, distRows, tok.ri, tok.asym, tok.sym, tok.ent, tok.ti, doRel, tok.bonds, doBond,
        partRel, partDist, partBond, T, C);
    if (doRel) sumColsK<<<(unsigned)((139 * C + 31) / 32), 256, 0, STREAM>>>(dRel, partRel, (int)parts, 139 * C);
    if (distRows > 0)
      sumColsK<<<(unsigned)((distRows * C + 31) / 32), 256, 0, STREAM>>>(dDist + (size_t)distBase * C, partDist,
                                                                         (int)parts, distRows * C);
    if (doBond) sumColsK<<<(unsigned)((C + 31) / 32), 256, 0, STREAM>>>(dBond, partBond, (int)parts, C);
  };

  if ((hasRel ? 139 : 0) + (hasDist ? nBins : 0) <= maxShRows) {
    runPass(0, hasDist ? nBins : 0, hasRel, hasBond);
    return;
  }
  if (hasRel || hasBond) runPass(0, 0, hasRel, hasBond);
  if (hasDist) {
    for (int b0 = 0; b0 < nBins; b0 += maxShRows) runPass(b0, std::min(maxShRows, nBins - b0), false, false);
  }
}

// Fused confPairInitBwdLR + outerRowsBwd into packed dproj4 [T, 4 * C] = [dr | dc | dl | drr]
// blockIdx.z == 0: row reductions over j (dr, dl), caching rr[32][32] in shared memory across 8 rows i;
// blockIdx.z == 1: col reductions over i (dc, drr), caching l[32][32] in shared memory across 8 cols j.
template <class DP, class LR, class OUT>
__global__ void confPairOuterBwdK(const real* __restrict__ dz0, const DP* __restrict__ dprod,
                                  const LR* __restrict__ l, const LR* __restrict__ rr, int ldProj,
                                  OUT* __restrict__ dproj4, int T, int C) {
  __shared__ real sh[32][33];
  const int tx = threadIdx.x, ty = threadIdx.y;   // tx in 0..31 (channel), ty in 0..7 (token)
  const int c0 = blockIdx.x * 32, k0 = blockIdx.y * 8;
  const int c = c0 + tx, k = k0 + ty;
  real sPair = 0, sProd = 0;
  if (blockIdx.z == 0) {
    for (int o0 = 0; o0 < T; o0 += 32) {
      for (int jj = ty; jj < 32; jj += 8) {
        const int j = o0 + jj;
        sh[jj][tx] = (j < T && c < C && dprod) ? ldr(rr + (size_t)j * ldProj + c) : (real)0;
      }
      __syncthreads();
      if (k < T && c < C) {
        const int lim = min(32, T - o0);
        for (int jj = 0; jj < lim; ++jj) {
          const size_t idx = ((size_t)k * T + (size_t)(o0 + jj)) * C + c;
          sPair += dz0[idx];
          if (dprod) sProd += ldr(dprod + idx) * sh[jj][tx];
        }
      }
      __syncthreads();
    }
    if (k < T && c < C) {
      str(dproj4 + (size_t)k * 4 * C + c, sPair);
      str(dproj4 + (size_t)k * 4 * C + 2 * C + c, sProd);
    }
  } else {
    for (int o0 = 0; o0 < T; o0 += 32) {
      for (int ii = ty; ii < 32; ii += 8) {
        const int i = o0 + ii;
        sh[ii][tx] = (i < T && c < C && dprod) ? ldr(l + (size_t)i * ldProj + c) : (real)0;
      }
      __syncthreads();
      if (k < T && c < C) {
        const int lim = min(32, T - o0);
        for (int ii = 0; ii < lim; ++ii) {
          const size_t idx = ((size_t)(o0 + ii) * T + (size_t)k) * C + c;
          sPair += dz0[idx];
          if (dprod) sProd += ldr(dprod + idx) * sh[ii][tx];
        }
      }
      __syncthreads();
    }
    if (k < T && c < C) {
      str(dproj4 + (size_t)k * 4 * C + C + c, sPair);
      str(dproj4 + (size_t)k * 4 * C + 3 * C + c, sProd);
    }
  }
}

// ---------------------------------------------------------------- fused rowPool + poolingAttention (forward & backward)
template <bool ROUND_W, class Z, class P>
__global__ void rowPoolAttnFwdK(const Z* __restrict__ z, const real* __restrict__ wAttn, real* __restrict__ wOut,
                                P* __restrict__ pooled, real* __restrict__ scoreTmp, int T, int C) {
  constexpr int SH_T = 2048;
  __shared__ real shBuf[SH_T];
  __shared__ real shRed[8];
  __shared__ real shScalar;
  const int i = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  real* scGlobal = scoreTmp ? scoreTmp + (size_t)i * T : nullptr;
  auto roundW = [](real v) -> real {
#ifndef GRAD_F64
    if constexpr (ROUND_W) {
      return __bfloat162float(__float2bfloat16(v));
    }
#endif
    return v;
  };

  real wmx = (real)-INFINITY;
  for (int j = warp; j < T; j += 8) {
    const Z* zj = z + ((size_t)i * T + j) * C;
    real dot = 0;
    for (int c = lane; c < C; c += 32) dot += ldr(zj + c) * roundW(wAttn[c]);
    for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
    if (lane == 0) {
      if (T <= SH_T) shBuf[j] = dot; else scGlobal[j] = dot;
      wmx = fmax(wmx, dot);
    }
  }
  if (lane == 0) shRed[warp] = wmx;
  __syncthreads();
  if (tid == 0) {
    real m = shRed[0];
    for (int k = 1; k < 8; ++k) m = fmax(m, shRed[k]);
    shScalar = m;
  }
  __syncthreads();
  const real mx = shScalar;

  real esum = 0;
  for (int j = tid; j < T; j += 256) {
    const real s = T <= SH_T ? shBuf[j] : scGlobal[j];
    const real e = exp(s - mx);
    if (T <= SH_T) shBuf[j] = e; else scGlobal[j] = e;
    esum += e;
  }
  for (int o = 16; o; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
  if (lane == 0) shRed[warp] = esum;
  __syncthreads();
  if (tid == 0) {
    real s = 0;
    for (int k = 0; k < 8; ++k) s += shRed[k];
    shScalar = (real)1 / s;
  }
  __syncthreads();
  const real invS = shScalar;
  for (int j = tid; j < T; j += 256) {
    const real wv = (T <= SH_T ? shBuf[j] : scGlobal[j]) * invS;
    wOut[(size_t)i * T + j] = wv;
    if (T <= SH_T) shBuf[j] = wv;
  }
  __syncthreads();

  if (T <= SH_T) {
    for (int c = tid; c < C; c += 256) {
      real acc = 0;
      const Z* zr = z + (size_t)i * T * C + c;
      for (int j = 0; j < T; ++j) acc += shBuf[j] * ldr(zr + (size_t)j * C);
      str(pooled + (size_t)i * C + c, acc);
    }
    return;
  }
  for (int c0 = 0; c0 < C; c0 += 256) {
    const int c = c0 + tid;
    real acc = 0;
    for (int j0 = 0; j0 < T; j0 += 256) {
      const int chunk = min(256, T - j0);
      if (tid < chunk) shBuf[tid] = wOut[(size_t)i * T + j0 + tid];
      __syncthreads();
      if (c < C) {
        const Z* zr = z + ((size_t)i * T + j0) * C + c;
        for (int jj = 0; jj < chunk; ++jj) acc += shBuf[jj] * ldr(zr + (size_t)jj * C);
      }
      __syncthreads();
    }
    if (c < C) str(pooled + (size_t)i * C + c, acc);
  }
}

template <bool ROUND_W, class Z, class DP>
__global__ void rowPoolAttnBwdK(const Z* __restrict__ z, const real* __restrict__ w, const DP* __restrict__ dp,
                                const real* __restrict__ wAttn, real* __restrict__ dz, real* __restrict__ dwPart,
                                real* __restrict__ dwTmp, int T, int C) {
  constexpr int SH_T = 2048;
  __shared__ real shDw[SH_T];
  __shared__ real shW[256], shDs[256];
  __shared__ real shRed[8];
  __shared__ real shScalar;
  const int i = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  real* dwGlobal = dwTmp ? dwTmp + (size_t)i * T : nullptr;
  auto roundW = [](real v) -> real {
#ifndef GRAD_F64
    if constexpr (ROUND_W) {
      return __bfloat162float(__float2bfloat16(v));
    }
#endif
    return v;
  };

  const DP* dpi = dp + (size_t)i * C;
  real wsum = 0;
  for (int j = warp; j < T; j += 8) {
    const Z* zj = z + ((size_t)i * T + j) * C;
    real a = 0;
    for (int c = lane; c < C; c += 32) a += ldr(dpi + c) * ldr(zj + c);
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
    if (lane == 0) {
      if (T <= SH_T) shDw[j] = a; else dwGlobal[j] = a;
      wsum += w[(size_t)i * T + j] * a;
    }
  }
  if (lane == 0) shRed[warp] = wsum;
  __syncthreads();
  if (tid == 0) {
    real s = 0;
    for (int k = 0; k < 8; ++k) s += shRed[k];
    shScalar = s;
  }
  __syncthreads();
  const real s = shScalar;

  for (int c0 = 0; c0 < C; c0 += 256) {
    const int c = c0 + tid;
    const real dpc = c < C ? ldr(dpi + c) : (real)0;
    const real wac = c < C ? roundW(wAttn[c]) : (real)0;
    real pwa = 0;
    for (int j0 = 0; j0 < T; j0 += 256) {
      const int chunk = min(256, T - j0);
      if (tid < chunk) {
        const real wv = w[(size_t)i * T + j0 + tid];
        const real dwv = T <= SH_T ? shDw[j0 + tid] : dwGlobal[j0 + tid];
        shW[tid] = wv;
        shDs[tid] = wv * (dwv - s);
      }
      __syncthreads();
      if (c < C) {
        real* dzr = dz + ((size_t)i * T + j0) * C + c;
        const Z* zr = z + ((size_t)i * T + j0) * C + c;
        for (int jj = 0; jj < chunk; ++jj) {
          const real wj = shW[jj], dsj = shDs[jj];
          dzr[(size_t)jj * C] += wj * dpc + dsj * wac;
          if (dwPart) pwa += ldr(zr + (size_t)jj * C) * dsj;
        }
      }
      __syncthreads();
    }
    if (c < C && dwPart) dwPart[(size_t)i * C + c] = pwa;
  }
}

// ---------------------------------------------------------------- per-atom pLDDT head (forward & backward)
// 4 atoms a CTA, 64 threads an atom: sn[token] staged in shared memory once, W[slot, c, b] read coalesced across b
__global__ void plddtLogitsTiledK(const real* __restrict__ sn, const int* __restrict__ a2t, const int* __restrict__ slot,
                                  const real* __restrict__ W, real* __restrict__ out, int A, int Cs, int bins) {
  extern __shared__ __align__(16) unsigned char plSm[];
  real* shS = reinterpret_cast<real*>(plSm);   // [4][Cs]
  const int ty = threadIdx.y, tx = threadIdx.x, a = blockIdx.x * 4 + ty;
  if (a < A) {
    const real* s = sn + (size_t)a2t[a] * Cs;
    for (int c = tx; c < Cs; c += 64) shS[ty * Cs + c] = s[c];
  }
  __syncthreads();
  if (a >= A) return;
  const real* sRow = shS + ty * Cs;
  const real* wBase = W + (size_t)slot[a] * Cs * bins;
  for (int b = tx; b < bins; b += 64) {
    const real* wb = wBase + b;
    real acc = 0;
    for (int c = 0; c < Cs; ++c) acc += sRow[c] * wb[(size_t)c * bins];
    out[(size_t)a * bins + b] = acc;
  }
}
__global__ void plddtLogitsGenK(const real* sn, const int* a2t, const int* slot, const real* W, real* out, int A, int Cs, int bins) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * bins) return;
  const int a = (int)(t / bins), b = (int)(t % bins);
  const real* s = sn + (size_t)a2t[a] * Cs;
  const real* w = W + (size_t)slot[a] * Cs * bins + b;
  real acc = 0;
  for (int c = 0; c < Cs; ++c) acc += s[c] * w[(size_t)c * bins];
  out[t] = acc;
}

// 2D register-tiled [32 c x 32 b] per slot: scans slot[0..A-1] coalesced, compacts matching atoms in exact increasing
// order, and stages 8 matching atoms at a time into shared memory (zero atomics, zero wasted slot mismatches).
__global__ void plddtBwdWTiledK(const real* __restrict__ sn, const int* __restrict__ a2t, const int* __restrict__ slot,
                                const real* __restrict__ d, real* __restrict__ dW, int A, int Cs, int bins) {
  __shared__ int shMatch[256];
  __shared__ int shWarpCnt[8], shWarpOff[8], shCnt;
  __shared__ real shS[8][33], shD[8][33];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int warp = tid >> 5, lane = tid & 31;
  const int b0 = blockIdx.x * 32, c0 = blockIdx.y * 32, sl = blockIdx.z;
  real acc00 = 0, acc01 = 0, acc10 = 0, acc11 = 0;

  for (int a0 = 0; a0 < A; a0 += 256) {
    const int aCand = a0 + tid;
    const bool match = aCand < A && slot[aCand] == sl;
    const unsigned mask = __ballot_sync(~0u, match);
    if (lane == 0) shWarpCnt[warp] = __popc(mask);
    __syncthreads();
    if (tid == 0) {
      int sum = 0;
      for (int w = 0; w < 8; ++w) { const int cnt = shWarpCnt[w]; shWarpOff[w] = sum; sum += cnt; }
      shCnt = sum;
    }
    __syncthreads();
    if (match) {
      const int rank = __popc(mask & ((1u << lane) - 1u));
      shMatch[shWarpOff[warp] + rank] = aCand;
    }
    __syncthreads();
    const int cnt = shCnt;
    for (int m0 = 0; m0 < cnt; m0 += 8) {
      const int nb = min(8, cnt - m0);
      if (warp < nb) {
        const int a = shMatch[m0 + warp], tok = a2t[a];
        shS[warp][lane] = (c0 + lane < Cs) ? sn[(size_t)tok * Cs + c0 + lane] : (real)0;
        shD[warp][lane] = (b0 + lane < bins) ? d[(size_t)a * bins + b0 + lane] : (real)0;
      }
      __syncthreads();
      for (int k = 0; k < nb; ++k) {
        const real s0 = shS[k][ty], s1 = shS[k][ty + 16];
        const real d0 = shD[k][tx], d1 = shD[k][tx + 16];
        acc00 += s0 * d0; acc01 += s0 * d1;
        acc10 += s1 * d0; acc11 += s1 * d1;
      }
      __syncthreads();
    }
  }
  const int r0 = c0 + ty, r1 = r0 + 16, col0 = b0 + tx, col1 = col0 + 16;
  real* dst = dW + (size_t)sl * Cs * bins;
  if (r0 < Cs && col0 < bins) dst[(size_t)r0 * bins + col0] += acc00;
  if (r0 < Cs && col1 < bins) dst[(size_t)r0 * bins + col1] += acc01;
  if (r1 < Cs && col0 < bins) dst[(size_t)r1 * bins + col0] += acc10;
  if (r1 < Cs && col1 < bins) dst[(size_t)r1 * bins + col1] += acc11;
}

// 16-lane half-warp per channel c: stages d[a, 0..bins-1] once per CTA and reads W[slot[a], c, b] coalesced across b
__global__ void plddtBwdSTiledK(const real* __restrict__ W, const int* __restrict__ a2t, const int* __restrict__ slot,
                                const real* __restrict__ d, real* __restrict__ dsn, int Cs, int bins,
                                unsigned long long* fx = nullptr) {
  extern __shared__ __align__(16) unsigned char psSm[];
  real* shD = reinterpret_cast<real*>(psSm);   // [bins]
  const int a = blockIdx.x, tid = threadIdx.x, hw = tid >> 4, lane = tid & 15;
  const real* da = d + (size_t)a * bins;
  for (int b = tid; b < bins; b += 256) shD[b] = da[b];
  __syncthreads();
  const int tok = a2t[a], sl = slot[a], cBase = blockIdx.y * 64 + hw;
  const unsigned hwMask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const real* wSlot = W + (size_t)sl * Cs * bins;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = cBase + 16 * k;
    if (c >= Cs) break;
    const real* wc = wSlot + (size_t)c * bins;
    real acc = 0;
    for (int b = lane; b < bins; b += 16) acc += wc[b] * shD[b];
    for (int o = 8; o; o >>= 1) acc += __shfl_xor_sync(hwMask, acc, o);
    if (lane == 0) {
      const size_t idx = (size_t)tok * Cs + c;
      addFx(&dsn[idx], fx ? fx + idx : nullptr, acc);
    }
  }
}

// Reconstruct y = (x - mean) * rstd * g + b from saved LayerNorm statistics (avoids saving the [T^2, C] normalised PAE input)
template <class X, class Y>
__global__ void confLnEvalK(const X* __restrict__ x, const real* __restrict__ mean, const real* __restrict__ rstd,
                            const real* __restrict__ g, const real* __restrict__ b, Y* __restrict__ y,
                            size_t rows, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const size_t r = t / (size_t)C;
  const int c = (int)(t % (size_t)C);
  str(y + t, (ldr(x + t) - mean[r]) * rstd[r] * g[c] + b[c]);
}

#ifndef GRAD_F64
__global__ void confAddF2ToBfK(const float* __restrict__ a, const float* __restrict__ b, bf* __restrict__ out, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 1) == 0 && (((uintptr_t)a | (uintptr_t)b) & 7) == 0 && ((uintptr_t)out & 3) == 0) {
    if (t >= n / 2) return;
    const float2 u = reinterpret_cast<const float2*>(a)[t], v = reinterpret_cast<const float2*>(b)[t];
    reinterpret_cast<__nv_bfloat162*>(out)[t] = __floats2bfloat162_rn(u.x + v.x, u.y + v.y);
    return;
  }
  for (size_t i = t; i < n; i += (size_t)blockDim.x * gridDim.x) out[i] = __float2bfloat16(a[i] + b[i]);
}

inline void confLnBackwardBfUnhat(LayerNorm& ln, const bf* x, const real* mean, const real* rstd, const bf* dy,
                                  real* dx, size_t rows, bool accumulate) {
  const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 8), 1024);
  const size_t sh = 8 * 2 * (size_t)ln.C * sizeof(real);
  if (ln.C % 32 == 0 && sh <= 48 * 1024) {
    const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C);
#define CONF_LN_UNHAT(N) \
    case N: \
      lnBwdRegK<N, bf, bf, real><<<gr, 256, sh, STREAM>>>(x, dy, ln.g.w, mean, rstd, dx, ln.g.g, ln.b.g, rows, \
                                                          accumulate, LnPairBias{}, fg.fx(), fb.fx()); \
      fg.finish(); fb.finish(); return;
    switch (ln.C / 32) {
      CONF_LN_UNHAT(1) CONF_LN_UNHAT(2) CONF_LN_UNHAT(3) CONF_LN_UNHAT(4) CONF_LN_UNHAT(5) CONF_LN_UNHAT(6)
      CONF_LN_UNHAT(7) CONF_LN_UNHAT(8) CONF_LN_UNHAT(10) CONF_LN_UNHAT(12) CONF_LN_UNHAT(14)
      default: break;
    }
#undef CONF_LN_UNHAT
  }
  Scratch sc;
  real* xf = ARENA.get(rows * ln.C);
  bfToFK<<<blocks(rows * ln.C), 256, 0, STREAM>>>(x, xf, rows * ln.C);
  lnBackward(ln, LnSave{xf, const_cast<real*>(mean), const_cast<real*>(rstd), nullptr}, dy, dx, rows, accumulate);
}
#endif

struct ConfSave {
  real *s, *r, *c, *l, *rr, *z0, *z, *score, *w, *pooled, *single, *sn, *pn;
  int* bucket;
  LnSave lsIn, lz, lpl, lpae;
  std::vector<real*> ins;
  int T;
  int ldProj = 0;
  bool bf = false, byteBucket = false;
  real* W4 = nullptr;
};

inline ConfSave confForward(Ef2Confidence& h, const ConfInputs& in, const real* sIn, const real* zTrunk, const real* mask, ConfLogits& o) {
  ConfSave s{};
  const int T = in.tok->T, C = h.C;
  s.T = T;
  const size_t P = (size_t)T * T, PC = P * C;
  s.byteBucket = h.edges.size() < 255;
  s.bucket = (int*)ARENA.get(s.byteBucket ? (P + sizeof(real) - 1) / sizeof(real) : P);
  s.lz = LnSave{zTrunk, ARENA.get(P), ARENA.get(P), nullptr};

#ifndef GRAD_F64
  if (BF16) {
    s.bf = true;
    bf* sb = bfGet((size_t)T * h.Si);
    s.lsIn = lnForward(h.sInLn, sIn, sb, T, true);
    s.s = reinterpret_cast<real*>(sb);

    const Linear* roles[4] = {&h.sToZ, &h.sToZT, &h.in1, &h.in2};
    bf* W4 = packLinears(roles, 4, nullptr);
    s.W4 = reinterpret_cast<real*>(W4);
    bf* proj4 = bfGet((size_t)T * 4 * C);
    mmBf(sb, W4, proj4, T, h.Si, 4 * C);
    s.r = reinterpret_cast<real*>(proj4);
    s.c = reinterpret_cast<real*>(proj4 + C);
    s.l = reinterpret_cast<real*>(proj4 + 2 * C);
    s.rr = reinterpret_cast<real*>(proj4 + 3 * C);
    s.ldProj = 4 * C;

    // Pre-allocate every saved pair activation in ARENA before temporary Scratch scopes
    const size_t nb = h.blocks.size();
    s.ins.assign(nb, nullptr);
    const bool keepAll = h.hasPaeLn && nb <= 4;
    for (size_t k = 0; k < nb; ++k) {
      if (keepAll || k == 0 || (nb >= 3 && k == nb / 2)) s.ins[k] = reinterpret_cast<real*>(bfGet(PC));
    }
    bf* zb = bfGet(PC);
    s.z = reinterpret_cast<real*>(zb);
    s.z0 = nb ? s.ins[0] : s.z;

    {
      Scratch sc;
      real* z0Work = ARENA.get(PC);
      {
        Scratch psc;
        bf* prodb = bfGet(PC);
        confOuterRowsLdK<<<blocks(PC), 256, 0, STREAM>>>(proj4 + 2 * C, proj4 + 3 * C, 4 * C, prodb, T, C);
        linearFwdBf(h.prodOut, prodb, z0Work, P, 0.f);
      }
      if (s.byteBucket)
        confZ0Init(h, in, zTrunk, z0Work, s.lz, proj4, proj4 + C, 4 * C, reinterpret_cast<uint8_t*>(s.bucket), T);
      else
        confZ0Init(h, in, zTrunk, z0Work, s.lz, proj4, proj4 + C, 4 * C, s.bucket, T);

      if (nb == 0) {
        confAddF2ToBfK<<<blocks((PC + 1) / 2), 256, 0, STREAM>>>(z0Work, z0Work, zb, PC);
      } else {
        toBf(z0Work, reinterpret_cast<bf*>(s.ins[0]), PC);
        real* zCur = cloneR(z0Work, PC);
        for (size_t k = 0; k < nb; ++k) {
          if (k > 0 && s.ins[k]) toBf(zCur, reinterpret_cast<bf*>(s.ins[k]), PC);
          Scratch bsc;
          af3::pairformerForward(h.blocks[k], {}, zCur, nullptr, mask, mask, nullptr, nullptr, zCur, nullptr, T);
        }
        confAddF2ToBfK<<<blocks((PC + 1) / 2), 256, 0, STREAM>>>(zCur, z0Work, zb, PC);
      }
    }

    s.w = ARENA.get(P);
    bf* pooledB = bfGet((size_t)T * C);
    s.pooled = reinterpret_cast<real*>(pooledB);
    s.lpl = LnSave{nullptr, ARENA.get(T), ARENA.get(T), bfGet((size_t)T * h.Cs)};
    s.sn = ARENA.get((size_t)T * h.Cs);
    o.plddt = ARENA.get((size_t)in.A * h.bins);
    if (h.hasPaeLn) s.lpae = LnSave{nullptr, ARENA.get(P), ARENA.get(P), nullptr};
    o.pae = ARENA.get(P * h.pb);

    {
      Scratch sc;
      real* scoreTmp = T > 2048 ? ARENA.get(P) : nullptr;
      if (T > 0) rowPoolAttnFwdK<true><<<T, 256, 0, STREAM>>>(zb, h.poolAttn.w.w, s.w, pooledB, scoreTmp, T, C);
      bf* singleB = bfGet((size_t)T * h.Cs);
      linearFwdBf(h.poolOut, pooledB, singleB, T);
      lnFwdK<real, bf, bf><<<blocks(T, 8), 256, 0, STREAM>>>(
          singleB, h.plddtLn.g.w, h.plddtLn.b.w, s.sn, s.lpl.mean, s.lpl.rstd, T, h.Cs, h.plddtLn.eps,
          static_cast<bf*>(const_cast<void*>(s.lpl.xb)));
    }
    if (in.A > 0 && h.bins > 0) {
      if (h.Cs <= 1024)
        plddtLogitsTiledK<<<(unsigned)((in.A + 3) / 4), dim3(64, 4), 4 * (size_t)h.Cs * sizeof(real), STREAM>>>(
            s.sn, in.atomToToken, in.slot, h.plddtW.w, o.plddt, in.A, h.Cs, h.bins);
      else
        plddtLogitsGenK<<<blocks((size_t)in.A * h.bins), 256, 0, STREAM>>>(
            s.sn, in.atomToToken, in.slot, h.plddtW.w, o.plddt, in.A, h.Cs, h.bins);
    }
    {
      Scratch sc;
      const bf* pnb = zb;
      if (h.hasPaeLn) {
        bf* tmp = bfGet(PC);
        lnFwdK<bf, bf, bf><<<blocks(P, 8), 256, 0, STREAM>>>(zb, h.paeLn.g.w, h.paeLn.b.w, tmp, s.lpae.mean,
                                                             s.lpae.rstd, P, C, h.paeLn.eps, nullptr);
        pnb = tmp;
      }
      linearFwdBf(h.pae, pnb, o.pae, P);
    }
    return s;
  }
#endif

  s.s = ARENA.get((size_t)T * h.Si);
  s.lsIn = lnForward(h.sInLn, sIn, s.s, T);
  real* proj4 = ARENA.get((size_t)T * 4 * C);
  s.r = proj4; s.c = proj4 + C; s.l = proj4 + 2 * C; s.rr = proj4 + 3 * C;
  s.ldProj = 4 * C;
  {
    Scratch sc;
    real* W4 = ARENA.get((size_t)h.Si * 4 * C);
    confPack4RealK<<<blocks((size_t)h.Si * 4 * C), 256, 0, STREAM>>>(h.sToZ.w.w, h.sToZT.w.w, h.in1.w.w, h.in2.w.w, W4, h.Si, C);
    mm(s.s, W4, proj4, T, h.Si, 4 * C);
  }

  s.z0 = ARENA.get(PC);
  {
    Scratch sc;
    real* prod = ARENA.get(PC);
    confOuterRowsLdK<<<blocks(PC), 256, 0, STREAM>>>(s.l, s.rr, 4 * C, prod, T, C);
    h.prodOut.forward(prod, s.z0, P, 0);
  }
  if (s.byteBucket)
    confZ0Init(h, in, zTrunk, s.z0, s.lz, s.r, s.c, 4 * C, reinterpret_cast<uint8_t*>(s.bucket), T);
  else
    confZ0Init(h, in, zTrunk, s.z0, s.lz, s.r, s.c, 4 * C, s.bucket, T);

  s.z = cloneR(s.z0, PC);
  stackForward(h.blocks, s.z, mask, T);
  add(s.z, s.z0, PC);

  s.w = ARENA.get(P);
  s.pooled = ARENA.get((size_t)T * C);
  {
    Scratch sc;
    real* scoreTmp = T > 2048 ? ARENA.get(P) : nullptr;
    if (T > 0) rowPoolAttnFwdK<false><<<T, 256, 0, STREAM>>>(s.z, h.poolAttn.w.w, s.w, s.pooled, scoreTmp, T, C);
  }
  s.single = ARENA.get((size_t)T * h.Cs);
  h.poolOut.forward(s.pooled, s.single, T);
  s.sn = ARENA.get((size_t)T * h.Cs);
  s.lpl = lnForward(h.plddtLn, s.single, s.sn, T);

  o.plddt = ARENA.get((size_t)in.A * h.bins);
  if (in.A > 0 && h.bins > 0) {
    if (h.Cs <= 1024)
      plddtLogitsTiledK<<<(unsigned)((in.A + 3) / 4), dim3(64, 4), 4 * (size_t)h.Cs * sizeof(real), STREAM>>>(
          s.sn, in.atomToToken, in.slot, h.plddtW.w, o.plddt, in.A, h.Cs, h.bins);
    else
      plddtLogitsGenK<<<blocks((size_t)in.A * h.bins), 256, 0, STREAM>>>(
          s.sn, in.atomToToken, in.slot, h.plddtW.w, o.plddt, in.A, h.Cs, h.bins);
  }

  o.pae = ARENA.get(P * h.pb);
  if (h.hasPaeLn) {
    s.lpae = LnSave{s.z, ARENA.get(P), ARENA.get(P), nullptr};
    Scratch sc;
    real* pn = ARENA.get(PC);
    lnFwdK<<<blocks(P, 8), 256, 0, STREAM>>>(s.z, h.paeLn.g.w, h.paeLn.b.w, pn, s.lpae.mean, s.lpae.rstd, P, C, h.paeLn.eps);
    h.pae.forward(pn, o.pae, P);
  } else {
    h.pae.forward(s.z, o.pae, P);
  }
  return s;
}

// the logits' cotangents -> every parameter (rel_pos and the bond weight into z_init's); dsIn, dzTrunk added (null: none)
inline void confBackward(Ef2Confidence& h, const ConfInputs& in, const ConfSave& s, const real* sIn, const real* mask,
                         const ConfLogits& d, real* dsIn, real* dzTrunk) {
  (void)sIn;
  Scratch scratch;
  const int T = s.T, C = h.C;
  const size_t P = (size_t)T * T, PC = P * C;

#ifndef GRAD_F64
  if (s.bf) {
    const bf* zb = reinterpret_cast<const bf*>(s.z);
    real* dz = d.pae ? ARENA.get(PC) : ARENA.zeros(PC);
    if (d.pae) {
      Scratch sc;
      const bf* dpae = toBf(d.pae, P * h.pb);
      if (h.hasPaeLn) {
        if (h.pae.w.g) {
          bf* pnb = bfGet(PC);
          confLnEvalK<<<blocks(PC), 256, 0, STREAM>>>(zb, s.lpae.mean, s.lpae.rstd, h.paeLn.g.w, h.paeLn.b.w, pnb, P, C);
          mmATBf(pnb, dpae, h.pae.w.g, (int)P, C, h.pb);
        }
        bf* dpn = bfGet(PC);
        {
          Scratch wsc;
          const bf* pw = toBf(h.pae.w.w, (size_t)C * h.pb);
          mmBTBf(dpae, pw, dpn, (int)P, C, h.pb, 0.f);
        }
        confLnBackwardBfUnhat(h.paeLn, zb, s.lpae.mean, s.lpae.rstd, dpn, dz, P, false);
      } else {
        mmATBf(zb, dpae, h.pae.w.g, (int)P, C, h.pb);
        Scratch wsc;
        const bf* pw = toBf(h.pae.w.w, (size_t)C * h.pb);
        mmBTBf(dpae, pw, dz, (int)P, C, h.pb, 0.f);
      }
    }

    if (d.plddt) {
      if (h.plddtW.g && in.A > 0 && h.bins > 0 && h.Cs > 0 && h.slots > 0) {
        const dim3 gr((unsigned)((h.bins + 31) / 32), (unsigned)((h.Cs + 31) / 32), (unsigned)h.slots);
        plddtBwdWTiledK<<<gr, dim3(16, 16), 0, STREAM>>>(s.sn, in.atomToToken, in.slot, d.plddt, h.plddtW.g, in.A, h.Cs, h.bins);
      }
      Scratch sc;
      real* dsn = ARENA.zeros((size_t)T * h.Cs);
      if (in.A > 0 && h.bins > 0 && h.Cs > 0) {
        const FixedSum fs(dsn, (size_t)T * h.Cs);
        plddtBwdSTiledK<<<dim3((unsigned)in.A, (unsigned)((h.Cs + 63) / 64)), 256, (size_t)h.bins * sizeof(real), STREAM>>>(
            h.plddtW.w, in.atomToToken, in.slot, d.plddt, dsn, h.Cs, h.bins, fs.fx());
        fs.finish();
      }
      real* dsg = ARENA.get((size_t)T * h.Cs);
      if (s.lpl.xb && !s.lpl.x) {
        if (!lnBackwardBf(h.plddtLn, s.lpl, dsn, dsg, T, false)) {
          Scratch usc;
          LnSave lf = s.lpl;
          float* xf = ARENA.get((size_t)T * h.Cs);
          bfToF(static_cast<const bf*>(s.lpl.xb), xf, (size_t)T * h.Cs);
          lf.x = xf; lf.xb = nullptr; lf.mean = ARENA.zeros(T);
          lnBackward(h.plddtLn, lf, dsn, dsg, T, false);
        }
      } else {
        lnBackward(h.plddtLn, s.lpl, dsn, dsg, T, false);
      }
      bf* dsgB = toBf(dsg, (size_t)T * h.Cs);
      bf* dpoolB = bfGet((size_t)T * C);
      linearBwdBf(h.poolOut, reinterpret_cast<const bf*>(s.pooled), dsgB, dpoolB, T);
      real* dwPart = h.poolAttn.w.g ? ARENA.get((size_t)T * C) : nullptr;
      real* dwTmp = T > 2048 ? ARENA.get(P) : nullptr;
      if (T > 0)
        rowPoolAttnBwdK<true><<<T, 256, 0, STREAM>>>(zb, s.w, dpoolB, h.poolAttn.w.w, dz, dwPart, dwTmp, T, C);
      if (dwPart) sumColsK<<<(unsigned)((C + 31) / 32), 256, 0, STREAM>>>(h.poolAttn.w.g, dwPart, T, C);
    }

    // z = z0 + blocks(z0), replayed directly from bf16 block-input checkpoints
    real* dz0 = cloneR(dz, PC);
    const size_t nb = h.blocks.size();
    for (size_t segEnd = nb; segEnd > 0;) {
      size_t segStart = segEnd - 1;
      while (segStart > 0 && !s.ins[segStart]) --segStart;
      Scratch segSc;
      const size_t segLen = segEnd - segStart;
      std::vector<real*> segIns(segLen);
      segIns[0] = ARENA.get(PC);
      bfToFK<<<blocks(PC), 256, 0, STREAM>>>(reinterpret_cast<const bf*>(s.ins[segStart]), segIns[0], PC);
      for (size_t j = 1; j < segLen; ++j) {
        segIns[j] = cloneR(segIns[j - 1], PC);
        Scratch bsc;
        af3::pairformerForward(h.blocks[segStart + j - 1], {}, segIns[j], nullptr, mask, mask, nullptr, nullptr, segIns[j], nullptr, T);
      }
      for (size_t j = segLen; j-- > 0;) {
        Scratch bsc;
        real* po = ARENA.get(PC);
        auto bs = af3::pairformerForward(h.blocks[segStart + j], {}, segIns[j], nullptr, mask, mask, nullptr, nullptr, po, nullptr, T);
        af3::pairformerBackward(h.blocks[segStart + j], {}, bs, mask, mask, nullptr, dz, nullptr, dz, nullptr, nullptr);
      }
      segEnd = segStart;
    }
    add(dz0, dz, PC);

    if (s.byteBucket)
      confZ0TermsBwd(dz0, reinterpret_cast<const uint8_t*>(s.bucket), (int)h.edges.size() + 1, *in.tok,
                     h.distEmb.g, h.zi->rel.w.g, h.zi->bond.g, T, C);
    else
      confZ0TermsBwd(dz0, s.bucket, (int)h.edges.size() + 1, *in.tok, h.distEmb.g, h.zi->rel.w.g, h.zi->bond.g, T, C);

    {
      Scratch sc;
      const bf *lb = reinterpret_cast<const bf*>(s.l), *rrb = reinterpret_cast<const bf*>(s.rr);
      const bool anyProjW = h.sToZ.w.g || h.sToZT.w.g || h.in1.w.g || h.in2.w.g;
      const bool needSIn = dsIn || h.sInLn.g.g || h.sInLn.b.g;
      const bool needDprod = anyProjW || needSIn;

      const bf* dz0B = (h.prodOut.w.g || needDprod) ? toBf(dz0, PC) : nullptr;
      if (h.prodOut.w.g) {
        Scratch psc;
        bf* prodb = bfGet(PC);
        confOuterRowsLdK<<<blocks(PC), 256, 0, STREAM>>>(lb, rrb, s.ldProj, prodb, T, C);
        mmATBf(prodb, dz0B, h.prodOut.w.g, (int)P, C, C);
      }
      bf* dprodB = nullptr;
      if (needDprod) {
        dprodB = bfGet(PC);
        Scratch wsc;
        const bf* pw = toBf(h.prodOut.w.w, (size_t)C * C);
        mmBTBf(dz0B, pw, dprodB, (int)P, C, C);
      }
      if (anyProjW || needSIn) {
        bf* dproj4 = bfGet((size_t)T * 4 * C);
        if (T > 0 && C > 0) {
          const dim3 gr((unsigned)((C + 31) / 32), (unsigned)((T + 7) / 8), 2);
          confPairOuterBwdK<<<gr, dim3(32, 8), 0, STREAM>>>(dz0, dprodB, lb, rrb, s.ldProj, dproj4, T, C);
        }
        const Linear* roles[4] = {&h.sToZ, &h.sToZT, &h.in1, &h.in2};
        const bf* sb = reinterpret_cast<const bf*>(s.s);
        if (anyProjW) {
          Scratch wsc;
          real* dW4 = ARENA.get((size_t)h.Si * 4 * C);
          mmATBf(sb, dproj4, dW4, T, h.Si, 4 * C, 0.f);
          unpackLinearGrads(roles, 4, dW4);
        }
        if (needSIn) {
          bf* dsb = bfGet((size_t)T * h.Si);
          mmBTBf(dproj4, reinterpret_cast<const bf*>(s.W4), dsb, T, h.Si, 4 * C);
          lnBackward(h.sInLn, s.lsIn, dsb, dsIn ? dsIn : ARENA.get((size_t)T * h.Si), T, dsIn != nullptr);
        }
      }
    }
    if (dzTrunk) lnBackward(h.zLn, s.lz, dz0, dzTrunk, P, true);
    else if (h.zLn.g.g || h.zLn.b.g) { Scratch zsc; lnBackward(h.zLn, s.lz, dz0, ARENA.get(PC), P, false); }
    return;
  }
#endif

  real* dz = d.pae ? ARENA.get(PC) : ARENA.zeros(PC);
  if (d.pae) {
    Scratch sc;
    if (h.hasPaeLn) {
      if (h.pae.w.g) {
        real* pn = ARENA.get(PC);
        confLnEvalK<<<blocks(PC), 256, 0, STREAM>>>(s.z, s.lpae.mean, s.lpae.rstd, h.paeLn.g.w, h.paeLn.b.w, pn, P, C);
        mmAT(pn, d.pae, h.pae.w.g, (int)P, C, h.pb, 1.f);
      }
      real* dpn = ARENA.get(PC);
      mmBT(d.pae, h.pae.w.w, dpn, (int)P, C, h.pb, 0.f);
      lnBackward(h.paeLn, s.lpae, dpn, dz, P, false);
    } else {
      h.pae.backward(s.z, d.pae, dz, P, false);
    }
  }
  if (d.plddt) {
    if (h.plddtW.g && in.A > 0 && h.bins > 0 && h.Cs > 0 && h.slots > 0) {
      const dim3 gr((unsigned)((h.bins + 31) / 32), (unsigned)((h.Cs + 31) / 32), (unsigned)h.slots);
      plddtBwdWTiledK<<<gr, dim3(16, 16), 0, STREAM>>>(s.sn, in.atomToToken, in.slot, d.plddt, h.plddtW.g, in.A, h.Cs, h.bins);
    }
    Scratch sc;
    real* dsn = ARENA.zeros((size_t)T * h.Cs);
    if (in.A > 0 && h.bins > 0 && h.Cs > 0) {
      const FixedSum fs(dsn, (size_t)T * h.Cs);
      plddtBwdSTiledK<<<dim3((unsigned)in.A, (unsigned)((h.Cs + 63) / 64)), 256, (size_t)h.bins * sizeof(real), STREAM>>>(
          h.plddtW.w, in.atomToToken, in.slot, d.plddt, dsn, h.Cs, h.bins, fs.fx());
      fs.finish();
    }
    real* dsg = ARENA.get((size_t)T * h.Cs);
    lnBackward(h.plddtLn, s.lpl, dsn, dsg, T, false);
    real* dpool = ARENA.get((size_t)T * C);
    h.poolOut.backward(s.pooled, dsg, dpool, T);
    real* dwPart = h.poolAttn.w.g ? ARENA.get((size_t)T * C) : nullptr;
    real* dwTmp = T > 2048 ? ARENA.get(P) : nullptr;
    if (T > 0)
      rowPoolAttnBwdK<false><<<T, 256, 0, STREAM>>>(s.z, s.w, dpool, h.poolAttn.w.w, dz, dwPart, dwTmp, T, C);
    if (dwPart) sumColsK<<<(unsigned)((C + 31) / 32), 256, 0, STREAM>>>(h.poolAttn.w.g, dwPart, T, C);
  }

  // z = z0 + blocks(z0)
  real* dz0 = cloneR(dz, PC);
  stackBackward(h.blocks, s.z0, dz, mask, T, C);
  add(dz0, dz, PC);

  if (s.byteBucket)
    confZ0TermsBwd(dz0, reinterpret_cast<const uint8_t*>(s.bucket), (int)h.edges.size() + 1, *in.tok,
                   h.distEmb.g, h.zi->rel.w.g, h.zi->bond.g, T, C);
  else
    confZ0TermsBwd(dz0, s.bucket, (int)h.edges.size() + 1, *in.tok, h.distEmb.g, h.zi->rel.w.g, h.zi->bond.g, T, C);

  {
    Scratch sc;
    const bool anyProjW = h.sToZ.w.g || h.sToZT.w.g || h.in1.w.g || h.in2.w.g;
    const bool needSIn = dsIn || h.sInLn.g.g || h.sInLn.b.g;
    const bool needDprod = anyProjW || needSIn;
    if (h.prodOut.w.g) {
      Scratch psc;
      real* prod = ARENA.get(PC);
      confOuterRowsLdK<<<blocks(PC), 256, 0, STREAM>>>(s.l, s.rr, s.ldProj, prod, T, C);
      mmAT(prod, dz0, h.prodOut.w.g, (int)P, C, C, 1);
    }
    real* dprod = nullptr;
    if (needDprod) {
      dprod = ARENA.get(PC);
      mmBT(dz0, h.prodOut.w.w, dprod, (int)P, C, C, 0);
    }
    if (anyProjW || needSIn) {
      real* dproj4 = ARENA.get((size_t)T * 4 * C);
      if (T > 0 && C > 0) {
        const dim3 gr((unsigned)((C + 31) / 32), (unsigned)((T + 7) / 8), 2);
        confPairOuterBwdK<<<gr, dim3(32, 8), 0, STREAM>>>(dz0, dprod, s.l, s.rr, s.ldProj, dproj4, T, C);
      }
      if (anyProjW) {
        Scratch wsc;
        real* dW4 = ARENA.get((size_t)h.Si * 4 * C);
        mmAT(s.s, dproj4, dW4, T, h.Si, 4 * C, 0);
        confUnpack4GradRealK<<<blocks((size_t)h.Si * 4 * C), 256, 0, STREAM>>>(
            dW4, h.sToZ.w.g, h.sToZT.w.g, h.in1.w.g, h.in2.w.g, h.Si, C);
      }
      if (needSIn) {
        real* ds = ARENA.get((size_t)T * h.Si);
        {
          Scratch wsc;
          real* W4 = ARENA.get((size_t)h.Si * 4 * C);
          confPack4RealK<<<blocks((size_t)h.Si * 4 * C), 256, 0, STREAM>>>(
              h.sToZ.w.w, h.sToZT.w.w, h.in1.w.w, h.in2.w.w, W4, h.Si, C);
          mmBT(dproj4, W4, ds, T, h.Si, 4 * C, 0);
        }
        lnBackward(h.sInLn, s.lsIn, ds, dsIn ? dsIn : ARENA.get((size_t)T * h.Si), T, dsIn != nullptr);
      }
    }
  }
  if (dzTrunk) lnBackward(h.zLn, s.lz, dz0, dzTrunk, P, true);
  else if (h.zLn.g.g || h.zLn.b.g) { Scratch zsc; lnBackward(h.zLn, s.lz, dz0, ARENA.get(PC), P, false); }
}

}  // namespace ef2
}  // namespace grad
