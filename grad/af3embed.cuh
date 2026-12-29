// The AF3 lineage's input embedder and distogram head for training: target_feat (its atom encoder, af3denoise.cuh's
// DiffEncoder under targetFeat.encoder / targetFeat.reference, and the concatenation), z_init and s_init (the left and
// right single projections' outer sum, the recycled pair and single through their LayerNorms and projections, the
// relative encoding, the bond terms) and the MSA's embedding; the distogram head. af3/src/atom.cuh's
// buildTargetFeat() and trunk.cuh's embed() (up to the template term) and distogram() are what the forward is held to.
//
// The generic path: AF3, boltz2's bond-type table, OpenDDE's pair from s_init (pairInitFromSingle), the paired-query
// MSA column. Not here: chai-1's token embedding and relative encoding, boltz2's atom-only target_feat sum, MC dropout,
// constraint tables. The recycled pair and single are inputs whose gradients are returned (a caller that stops them,
// as AF3's training does between cycles, drops them).
#pragma once
#include "af3denoise.cuh"

namespace grad {
namespace af3 {

// [aatype one-hot 31 | profile 31 | deletion mean | atom features P]
// (isDna: targetDnClass's 449 columns (af3/src/atom.cuh targetFeatK) - a DNA token's unknown class (30) moves, of its restype
// and of its profile, to two columns at the end; null: the 447)
__global__ void targetFeatCatK(const int* aatype, const real* profile, const real* delMean, const real* atom, real* out,
                               int n, int P, const int* isDna) {
  const int W = 63 + P + (isDna ? 2 : 0);
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * W) return;
  int i = t / W, c = t % W;
  const bool dna = isDna && isDna[i];
  if (c >= 63 + P) { out[t] = !dna ? 0 : c == 63 + P ? (aatype[i] == 30 ? (real)1 : 0) : profile[i * 31 + 30]; return; }
  if (dna && (c == 30 || c == 61)) { out[t] = 0; return; }
  out[t] = c < 31 ? (aatype[i] == c ? (real)1 : 0) : c < 62 ? profile[i * 31 + c - 31] : c == 62 ? delMean[i] : atom[(size_t)i * P + c - 63];
}
__global__ void targetFeatAtomBwdK(const real* d, real* datom, int n, int P, int W) {   // (W: the columns, 63 + P or two more)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * P) return;
  datom[t] = d[(t / P) * W + 63 + t % P];
}
// boltz2's atom-only target_feat: the encoder's 384 columns plus six summed token terms (af3's targetFeatSumK) -
// the residue type, the profile and mean deletion, the molecule type, the method (x-ray), the modified flag, and Boltz's
// DNA unknown (DN) rows where the bundle has them
struct AtomSum {
  Param res, prof, mol, method, mod, dnRes, dnProf;     // [31, C], [32, C], [4, C], [M, C], [2, C], [C], [C]
  bool dn = false;
};
struct TokenFlags { const int *isDna, *isRna, *isLigand, *isModified; int method = 1; };   // (each may be null: false everywhere;
// method: boltz2's method feature row, const.method_types_ids - X-ray 1, the inference default)
__global__ void atomSumK(real* tf, const int* aatype, const real* profile, const real* delMean, TokenFlags fl,
                         const real* wRes, const real* wProf, const real* wMol, const real* wMethod, const real* wMod,
                         const real* dnRes, const real* dnProf, int tokens, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  real v = 0;
  int a = aatype[token];
  if (a >= 0 && a < 31) v += wRes[a * C + c];
  for (int k = 0; k < 31; ++k) v += profile[token * 31 + k] * wProf[k * C + c];
  v += delMean[token] * wProf[31 * C + c];
  bool dna = fl.isDna && fl.isDna[token];
  if (dnRes && dna) v += (a == 30 ? dnRes[c] : 0) + profile[token * 31 + 30] * dnProf[c];
  int mol = fl.isLigand && fl.isLigand[token] ? 3 : fl.isRna && fl.isRna[token] ? 2 : dna ? 1 : 0;
  v += wMol[mol * C + c] + wMethod[(size_t)fl.method * C + c] + wMod[(fl.isModified && fl.isModified[token] ? 1 : 0) * C + c];
  tf[t] += v;
}
// one thread a (table row, channel) over the tokens: the residue, molecule, method, modified and DN tables
__global__ void atomSumBwdK(const real* d, const int* aatype, const real* profile, TokenFlags fl, real* gRes, real* gMol,
                           real* gMethod, real* gMod, real* gDnRes, real* gDnProf, int tokens, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int rows = 31 + 4 + 1 + 2 + 2;
  if (t >= (size_t)rows * C) return;
  int k = (int)(t / C), c = (int)(t % C);
  real acc = 0;
  for (int token = 0; token < tokens; ++token) {
    real g = d[(size_t)token * C + c];
    int a = aatype[token];
    bool dna = fl.isDna && fl.isDna[token];
    int mol = fl.isLigand && fl.isLigand[token] ? 3 : fl.isRna && fl.isRna[token] ? 2 : dna ? 1 : 0;
    int mod = fl.isModified && fl.isModified[token] ? 1 : 0;
    if (k < 31) { if (a == k) acc += g; }
    else if (k < 35) { if (mol == k - 31) acc += g; }
    else if (k == 35) acc += g;
    else if (k < 38) { if (mod == k - 36) acc += g; }
    else if (k == 38) { if (dna && a == 30) acc += g; }
    else if (dna) acc += profile[token * 31 + 30] * g;
  }
  if (k < 31) { if (gRes) gRes[(size_t)k * C + c] += acc; }
  else if (k < 35) { if (gMol) gMol[(size_t)(k - 31) * C + c] += acc; }
  else if (k == 35) { if (gMethod) gMethod[(size_t)fl.method * C + c] += acc; }
  else if (k < 38) { if (gMod) gMod[(size_t)(k - 36) * C + c] += acc; }
  else if (k == 38) { if (gDnRes) gDnRes[c] += acc; }
  else if (gDnProf) gDnProf[c] += acc;
}
// chai-1's token embedding: feat = one_hot(aatype) W + b + [profile | deletion mean] W' (+ DX on a DNA unknown) + esm W_e;
// target_feat = [the encoder's columns | feat] W_trunk, and the diffusion module's own [..] W_structure
struct ChaiToken {
  Linear tok, esm, trunk, structure;     // [31, C] + b, [E, C], [P + C, out] each
  Param prof, dx;                         // [32, C], [C]
  bool hasDx = false;
  int C = 0, E = 0;
};
inline void forEachParam(ChaiToken& t, int P, int C, int E, int out, int outS, bool dx,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string S = "targetFeat.encoder.chaiToken.";
  t.C = C; t.E = E; t.hasDx = dx;
  t.tok.K = 31; t.tok.N = C; f(S + "tokenFeatureWeights", t.tok.w, (size_t)31 * C); f(S + "tokenFeatureBias", t.tok.b, C);
  f(S + "msaProfileWeights", t.prof, (size_t)32 * C);
  if (dx) f(S + "dx", t.dx, C);
  t.esm.K = E; t.esm.N = C; t.esm.hasBias = false; f(S + "esmWeights", t.esm.w, (size_t)E * C);
  t.trunk.K = P + C; t.trunk.N = out; t.trunk.hasBias = false; f(S + "singleProjInTrunk", t.trunk.w, (size_t)(P + C) * out);
  t.structure.K = P + C; t.structure.N = outS; t.structure.hasBias = false; f(S + "singleProjInStructure", t.structure.w, (size_t)(P + C) * outS);
}
__global__ void chaiTokFeatK(const int* aatype, const real* profile, const real* delMean, const real* Wp, const real* dx,
                             const int* isDna, real* feat, int tokens, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)tokens * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  int a = aatype[token];
  real v = 0;
  if (dx && isDna && isDna[token] && a == 30) v += dx[c];
  for (int k = 0; k < 31; ++k) v += profile[(size_t)token * 31 + k] * Wp[(size_t)k * C + c];
  feat[t] += v + delMean[token] * Wp[(size_t)31 * C + c];
}
__global__ void oneHot31K(const int* aatype, real* oh, int n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)n * 31) oh[t] = aatype[t / 31] == (int)(t % 31) ? (real)1 : 0;
}
__global__ void catColsK(const real* a, int wa, const real* b, int wb, real* out, size_t rows, bool back, real* da, real* db) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int W = wa + wb;
  if (t >= rows * W) return;
  size_t r = t / W; int c = t % W;
  if (!back) out[t] = c < wa ? a[r * wa + c] : b[r * wb + c - wa];
  else if (c < wa) da[r * wa + c] = out[t]; else db[r * wb + c - wa] = out[t];
}
__global__ void dnaUnknownSumK(const real* d, const int* aatype, const int* isDna, real* g, int tokens, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  real acc = 0;
  for (int t = 0; t < tokens; ++t) if (isDna && isDna[t] && aatype[t] == 30) acc += d[(size_t)t * C + c];
  g[c] += acc;
}
// (dnCols: trunk.dialect.targetDnClass, the 449 columns - Protenix-2, Mol-1, OpenDDE; they need flags.isDna)
struct TargetFeat { DiffEncoder enc; bool atomOnly = false, chai = false, dnCols = false; AtomSum sum; ChaiToken ct; TokenFlags flags{}; };
struct TargetFeatSave { EncSave es; real *atom, *oh, *cat; const int* aatype; const real *profile, *delMean, *esm; };
// boltz2's six tables, under targetFeat.encoder.targetFeatSum.
inline void forEachParam(AtomSum& a, int C, int methods, bool dn, const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string S = "targetFeat.encoder.targetFeatSum.";
  f(S + "resType", a.res, (size_t)31 * C); f(S + "msaProfile", a.prof, (size_t)32 * C); f(S + "molType", a.mol, (size_t)4 * C);
  f(S + "method", a.method, (size_t)methods * C); f(S + "modified", a.mod, (size_t)2 * C);
  a.dn = dn;
  if (dn) { f(S + "dnResType", a.dnRes, C); f(S + "dnMsaProfile", a.dnProf, C); }
}
// (chai-1: esm [n, E] its ESM2 embeddings, outStructure the diffusion module's target_feat - null: not wanted)
inline TargetFeatSave targetFeatForward(TargetFeat& m, const AtomBatch& b, const int* aatype, const real* profile,
                                        const real* delMean, real* out, const real* esm = nullptr, real* outStructure = nullptr) {
  TargetFeatSave s{};
  s.aatype = aatype; s.profile = profile; s.delMean = delMean; s.esm = esm;
  const int n = b.tokens, P = m.enc.perToken;
  s.atom = ARENA.get((size_t)n * P);
  s.es = encForward(m.enc, b, nullptr, nullptr, nullptr, nullptr, s.atom);
  if (m.chai) {
    const int C = m.ct.C;
    s.oh = ARENA.get((size_t)n * 31); oneHot31K<<<blocks((size_t)n * 31), 256, 0, STREAM>>>(aatype, s.oh, n);
    real* feat = ARENA.get((size_t)n * C);
    m.ct.tok.forward(s.oh, feat, n);
    chaiTokFeatK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(aatype, profile, delMean, m.ct.prof.w, m.ct.hasDx ? m.ct.dx.w : nullptr,
                                                           m.flags.isDna, feat, n, C);
    m.ct.esm.forward(esm, feat, n, 1);
    s.cat = ARENA.get((size_t)n * (P + C));
    catColsK<<<blocks((size_t)n * (P + C)), 256, 0, STREAM>>>(s.atom, P, feat, C, s.cat, n, false, nullptr, nullptr);
    m.ct.trunk.forward(s.cat, out, n);
    if (outStructure) m.ct.structure.forward(s.cat, outStructure, n);
    return s;
  }
  if (m.atomOnly) {
    GK(cudaMemcpyAsync(out, s.atom, (size_t)n * P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    atomSumK<<<blocks((size_t)n * P), 256, 0, STREAM>>>(out, aatype, profile, delMean, m.flags, m.sum.res.w, m.sum.prof.w, m.sum.mol.w,
      m.sum.method.w, m.sum.mod.w, m.sum.dn ? m.sum.dnRes.w : nullptr, m.sum.dn ? m.sum.dnProf.w : nullptr, n, P);
    return s;
  }
  if (m.dnCols && !m.flags.isDna) { fprintf(stderr, "a 449-wide target_feat reads batch.isDna, which this input does not carry\n"); exit(1); }
  targetFeatCatK<<<blocks((size_t)n * (63 + P + (m.dnCols ? 2 : 0))), 256, 0, STREAM>>>(aatype, profile, delMean, s.atom, out, n, P,
                                                                                       m.dnCols ? m.flags.isDna : nullptr);
  return s;
}
inline void targetFeatBackward(TargetFeat& m, const AtomBatch& b, const TargetFeatSave& s, const real* dout,
                               const real* doutStructure = nullptr, real* desm = nullptr) {
  Scratch scratch;
  const int n = b.tokens, P = m.enc.perToken, C = m.enc.C, Cp = m.enc.Cp;
  const size_t Rq = (size_t)b.subsets * b.Q, rows = Rq * b.K;
  real* datom = ARENA.get((size_t)n * P);
  if (m.chai) {
    const int Ct = m.ct.C;
    real* dcat = ARENA.get((size_t)n * (P + Ct));
    m.ct.trunk.backward(s.cat, dout, dcat, n);
    if (doutStructure) m.ct.structure.backward(s.cat, doutStructure, dcat, n, true);
    real* dfeat = ARENA.get((size_t)n * Ct);
    catColsK<<<blocks((size_t)n * (P + Ct)), 256, 0, STREAM>>>(nullptr, P, nullptr, Ct, dcat, n, true, datom, dfeat);
    m.ct.tok.backward(s.oh, dfeat, nullptr, n);
    if (m.ct.prof.g) {
      mmAT(s.profile, dfeat, m.ct.prof.g, n, 31, Ct);
      mmAT(s.delMean, dfeat, m.ct.prof.g + (size_t)31 * Ct, n, 1, Ct);
    }
    if (m.ct.hasDx && m.ct.dx.g) dnaUnknownSumK<<<blocks(Ct, 64), 64, 0, STREAM>>>(dfeat, s.aatype, m.flags.isDna, m.ct.dx.g, n, Ct);
    m.ct.esm.backward(s.esm, dfeat, desm, n, desm != nullptr);
  } else if (m.atomOnly) {
    GK(cudaMemcpyAsync(datom, dout, (size_t)n * P * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    if (m.sum.res.g || m.sum.mol.g || m.sum.method.g || m.sum.mod.g || (m.sum.dn && (m.sum.dnRes.g || m.sum.dnProf.g)))
      atomSumBwdK<<<blocks((size_t)40 * P), 256, 0, STREAM>>>(dout, s.aatype, s.profile, m.flags, m.sum.res.g, m.sum.mol.g, m.sum.method.g,
        m.sum.mod.g, m.sum.dn ? m.sum.dnRes.g : nullptr, m.sum.dn ? m.sum.dnProf.g : nullptr, n, P);
    if (m.sum.prof.g) {
      mmAT(s.profile, dout, m.sum.prof.g, n, 31, P);                       // (rows 0..30: the profile)
      mmAT(s.delMean, dout, m.sum.prof.g + (size_t)31 * P, n, 1, P);      // (row 31: the mean deletion)
    }
  } else targetFeatAtomBwdK<<<blocks((size_t)n * P), 256, 0, STREAM>>>(dout, datom, n, P, 63 + P + (m.dnCols ? 2 : 0));
  encBackward(m.enc, b, s.es, nullptr, nullptr, datom, ARENA.zeros(Rq * C), ARENA.zeros(rows * Cp), ARENA.zeros(Rq * C),
              nullptr, nullptr, nullptr);
}

// ---------------------------------------------------------------- z_init, s_init, the MSA
struct TrunkEmbedder {
  int C = 0, Cs = 0, Cm = 0, F = 0, msaWidth = 34, rel = 139;
  bool fromSingle = false, hasBond = false, hasBondType = false, pairedQuery = false;
  Linear left, right, single, prevPair, prevSingle, msaFromTarget, relpos;
  LayerNorm prevPairLn, prevSingleLn;
  Param msaW, bondW, bondTypeTable, unspecified;
  const float* dnMsa = nullptr;   // [Cm]: boltz2's DN row less its N row, where the bundle has it (held, not trained)
  // chai-1's (trunk.dialect.recycleFromInit / chaiMsaFeatures): its relative encoding (134 position columns and a bias,
  // the chain-entity table, the declared bonds), its first pass recycling z_init and s_init themselves, its 41 MSA
  // columns with a bias and the single's projection; set chai before forEachParam
  bool chai = false, hasCe = false, hasChaiBond = false;
  Param posBias, ce, chaiBond, msaBias;
};
inline void forEachParam(TrunkEmbedder& e, const std::function<bool(const std::string&)>& has,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string E = "trunk.embedder.";
  auto ln = [&](const std::string& n, LayerNorm& l, int C) {
    l.C = C; f(n + "Scale", l.g, C); if (has(n + "Offset")) f(n + "Offset", l.b, C);
  };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; l.w.fanIn = K; f(n, l.w, (size_t)K * N); };
  if (e.chai) e.rel = 134;
  const int src = e.fromSingle ? e.Cs : e.F;
  lin(E + "singleActivations", e.single, e.F, e.Cs);
  lin(E + "leftSingle", e.left, src, e.C); lin(E + "rightSingle", e.right, src, e.C);
  ln(E + "prevEmbeddingNorm", e.prevPairLn, e.C); lin(E + "prevEmbedding", e.prevPair, e.C, e.C);
  lin(E + "positionActivations", e.relpos, e.rel, e.C);
  e.hasBond = has(E + "bondEmbedding"); if (e.hasBond) f(E + "bondEmbedding", e.bondW, e.C);
  e.hasBondType = has(E + "tokenBondsTypeEmbed");
  if (e.hasBondType) { f(E + "tokenBondsTypeEmbed", e.bondTypeTable, (size_t)7 * e.C); f(E + "contactEncodingUnspecified", e.unspecified, e.C); }
  ln(E + "prevSingleEmbeddingNorm", e.prevSingleLn, e.Cs); lin(E + "prevSingleEmbedding", e.prevSingle, e.Cs, e.Cs);
  if (e.chai) {
    f(E + "positionActivationsBias", e.posBias, e.C);
    e.hasCe = has(E + "chaiChainEntity"); if (e.hasCe) f(E + "chaiChainEntity", e.ce, (size_t)9 * e.C);
    e.hasChaiBond = has(E + "chaiBondTrunk"); if (e.hasChaiBond) f(E + "chaiBondTrunk", e.chaiBond, e.C);
    e.msaWidth = 41;
    lin(E + "extraMsaTargetFeat", e.msaFromTarget, e.Cs, e.Cm);
    f(E + "msaActivations", e.msaW, (size_t)41 * e.Cm);
    f(E + "msaActivationsBias", e.msaBias, e.Cm);
    return;
  }
  lin(E + "extraMsaTargetFeat", e.msaFromTarget, e.F, e.Cm);
  f(E + "msaActivations", e.msaW, (size_t)e.msaWidth * e.Cm);
}
struct EmbedBatch {
  const int *ri, *ti, *asym, *ent, *sym;      // [n]
  const real *bonds, *bondOrders;              // [n, n] (either may be null)
  const int* msaRows; const real* deletion;    // [S, n]
  int n, S;
  // chai-1's: the declared bonds [n, n], its MSA's 41 feature columns [S n, 41] (chaiMsaFeatures, inputs), and whether
  // this is the first pass (z_init and s_init recycled through themselves)
  const real* declaredBonds = nullptr;
  const real* chaiMsa = nullptr;
  bool firstPass = true;
  const unsigned char* pairedRow = nullptr;   // [S, n]: the cells msa_paired flags (null: the query row alone)
  const int* isDna = nullptr;                 // [n]: the columns whose class 30 is boltz2's DN
};

// up to four bias-free Linears sharing one input packed into one GEMM (float/double or BF16), selectively freeze-safe
struct EmbedPack { const real* w[4]; real* g[4]; bool trans[4]; int off[5]; int n; };
template <class W>
__global__ void embedPackLinK(EmbedPack p, W* Wout, const real* dW, int K, bool back) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt);
  int r = 0;
  while (col >= p.off[r + 1]) ++r;
  const int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  const size_t at = p.trans[r] ? (size_t)j * K + k : (size_t)k * N + j;
  if (back) {
    if (p.g[r]) p.g[r][at] += dW[i];
  } else str(Wout + i, p.w[r][at]);
}
inline bool canEmbedPack(const Linear* const* L, int m) {
  for (int r = 0; r < m; ++r) if (L[r]->hasBias || L[r]->K != L[0]->K) return false;
  return true;
}
inline EmbedPack makeEmbedPack(const Linear* const* L, int m) {
  EmbedPack p{}; p.n = m;
  for (int r = 0; r < m; ++r) { p.w[r] = L[r]->w.w; p.g[r] = L[r]->w.g; p.trans[r] = L[r]->trans; p.off[r + 1] = p.off[r] + L[r]->N; }
  return p;
}
inline void embedPackFwd(const Linear* const* L, int m, const real* x, real* y, int rows) {
  const EmbedPack p = makeEmbedPack(L, m);
  const int K = L[0]->K, Nt = p.off[m];
  Scratch sc;
#ifndef GRAD_F64
  if (BF16) {
    const bf* xb = toBf(x, (size_t)rows * K);
    bf* wb = bfGet((size_t)K * Nt);
    embedPackLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, wb, nullptr, K, false);
    mmBf(xb, wb, y, rows, K, Nt);
    return;
  }
#endif
  real* w = ARENA.get((size_t)K * Nt);
  embedPackLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, w, nullptr, K, false);
  mm(x, w, y, rows, K, Nt);
}
inline void embedPackBwd(const Linear* const* L, int m, const real* x, const real* dy, real* dx, int rows, bool accumulate) {
  const EmbedPack p = makeEmbedPack(L, m);
  const int K = L[0]->K, Nt = p.off[m];
  bool anyW = false;
  for (int r = 0; r < m; ++r) anyW |= (p.g[r] != nullptr);
  if (!anyW && !dx) return;
  Scratch sc;
#ifndef GRAD_F64
  if (BF16) {
    const bf* dyb = toBf(dy, (size_t)rows * Nt);
    if (anyW) {
      const bf* xb = toBf(x, (size_t)rows * K);
      float* dw = ARENA.get((size_t)K * Nt);
      mmATBf(xb, dyb, dw, rows, K, Nt, 0.f);
      embedPackLinK<bf><<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, nullptr, dw, K, true);
    }
    if (dx) {
      bf* wb = bfGet((size_t)K * Nt);
      embedPackLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, wb, nullptr, K, false);
      mmBTBf(dyb, wb, dx, rows, K, Nt, accumulate ? 1.f : 0.f);
    }
    return;
  }
#endif
  if (anyW) {
    real* dw = ARENA.get((size_t)K * Nt);
    mmAT(x, dy, dw, rows, K, Nt, 0);
    embedPackLinK<real><<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, nullptr, dw, K, true);
  }
  if (dx) {
    real* w = ARENA.get((size_t)K * Nt);
    embedPackLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, w, nullptr, K, false);
    mmBT(dy, w, dx, rows, K, Nt, accumulate ? (real)1 : (real)0);
  }
}
__global__ void sliceColsK(real* dst, int ldDst, const real* src, int ldSrc, size_t rows, int W, bool acc = false) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * W) return;
  const size_t r = t / W; const int c = (int)(t % W);
  if (acc) dst[r * ldDst + c] += src[r * ldSrc + c];
  else dst[r * ldDst + c] = src[r * ldSrc + c];
}
// out += proj(LN(x)); under BF16 the saved normalised activation is bf16 (half the arena bytes)
inline void normProjFwd(const LayerNorm& ln, const Linear& proj, const real* x, real*& saveF, void*& saveBf, LnSave& ls,
                        real* out, size_t rows) {
#ifndef GRAD_F64
  if (BF16) {
    bf* yb = bfGet(rows * ln.C);
    saveBf = yb; saveF = nullptr;
    ls = lnForward(ln, x, yb, rows);
    linearFwdBf(proj, yb, out, rows, 1.f);
    return;
  }
#endif
  saveBf = nullptr;
  saveF = ARENA.get(rows * ln.C);
  ls = lnForward(ln, x, saveF, rows);
  proj.forward(saveF, out, rows, 1);
}
inline void normProjBwd(LayerNorm& ln, Linear& proj, const real* saveF, const void* saveBf, const LnSave& ls,
                        const real* dout, real* dxPrev, size_t rows) {
  const bool needLn = dxPrev || ln.g.g || ln.b.g;
  if (!needLn && !proj.w.g && !(proj.hasBias && proj.b.g)) return;
  Scratch sc;
#ifndef GRAD_F64
  if (saveBf) {
    const bf* xb = static_cast<const bf*>(saveBf);
    const bf* dyb = toBf(dout, rows * proj.N);
    if (!needLn) { linearBwdBf<float>(proj, xb, dyb, nullptr, rows); return; }
    bf* dxb = bfGet(rows * ln.C);
    linearBwdBf(proj, xb, dyb, dxb, rows);
    if (dxPrev) lnBackward(ln, ls, dxb, dxPrev, rows, true);
    else { real* t = ARENA.get(rows * ln.C); lnBackward(ln, ls, dxb, t, rows, false); }
    return;
  }
#endif
  if (!needLn) { proj.backward(saveF, dout, nullptr, rows); return; }
  real* dxn = ARENA.get(rows * ln.C);
  proj.backward(saveF, dout, dxn, rows);
  if (dxPrev) lnBackward(ln, ls, dxn, dxPrev, rows, true);
  else { real* t = ARENA.get(rows * ln.C); lnBackward(ln, ls, dxn, t, rows, false); }
}

// the relative-encoding bins of pair (i, j): AF3's 139 columns (3 or 4 live rows) and chai-1's 134 + 9 (2 + 2 live rows)
__device__ __forceinline__ void relposBins(const int* ri, const int* ti, const int* asym, const int* ent, const int* sym,
                                           int i, int j, int& c0, int& c1, bool& sameEnt, int& c3) {
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  const bool sameChain = asym[i] == asym[j];
  sameEnt = ent[i] == ent[j];
  c0 = sameChain ? clamp(ri[i] - ri[j] + 32, 64) : 65;
  c1 = 66 + (sameChain && ri[i] == ri[j] ? clamp(ti[i] - ti[j] + 32, 64) : 65);
  c3 = 133 + (sameEnt ? clamp(sym[i] - sym[j] + 2, 4) : 5);
}
__device__ __forceinline__ void chaiRelBins(const int* ri, const int* ti, const int* asym, const int* ent, const int* sym,
                                            int i, int j, int& rss, int& rts, int& rchain, int& rent) {
  auto clip = [](int v) { return v < 0 ? 0 : (v > 65 ? 65 : v); };
  const bool same = asym[i] == asym[j];
  rss = same ? clip(ri[i] - ri[j] + 33) : 66;
  rts = same && ri[i] == ri[j] ? clip(ti[i] - ti[j] + 32) : 66;
  const int relE = ent ? ent[i] - ent[j] : 0, relS = sym ? sym[i] - sym[j] + 2 : 2;
  rchain = relE != 0 ? 5 : (relS < 0 ? 0 : relS > 4 ? 4 : relS);
  rent = relE + 1 < 0 ? 0 : relE + 1 > 2 ? 2 : relE + 1;
}

// chai-1's relative encoding one-hots: [n n, 134] (the residue offset 0..66, the token offset 67..133) and [n n, 9]
// (the chain 0..5, the entity 6..8) - af3's chaiRelativeEncodingK
__global__ void chaiRelOneHotK(const int* ri, const int* ti, const int* asym, const int* ent, const int* sym, real* pos,
                               real* ce, int n) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int rss, rts, rchain, rent;
  chaiRelBins(ri, ti, asym, ent, sym, (int)(ij / n), (int)(ij % n), rss, rts, rchain, rent);
  for (int k = 0; k < 134; ++k) pos[ij * 134 + k] = (k == rss || k == 67 + rts) ? (real)1 : 0;
  if (!ce) return;
  for (int k = 0; k < 9; ++k) ce[ij * 9 + k] = (k == rchain || k == 6 + rent) ? (real)1 : 0;
}
// chai-1's MSA's 41 columns: paired | source one-hot (5) | atan(d/3) 2/pi | clip(d) | the residue class one-hot (32)
// (af3's chaiMsaEmbedK, its weights' rows in order) - an input, built once from the alignment
__global__ void chaiMsaFeatK(const int* rows, const float* deletion, const float* msaMask, const int* asymId, const int* chainHit,
                             int chains, int pairedRows, const int* isLigand, const int* source, real* F, size_t count, int n) {
  size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= count) return;
  int token = (int)(row % n); size_t s = row / n;
  real* f = F + row * 41;
  for (int k = 0; k < 41; ++k) f[k] = 0;
  bool paired = s > 0 && s < (size_t)pairedRows && msaMask[row] != 0 && chainHit[s * chains + asymId[token]] && chainHit[s * chains + asymId[0]];
  float d = deletion[row];
  int code = rows[row];
  if (isLigand && isLigand[token]) code = s == 0 ? 20 : 31;
  int src = s == 0 ? 4 : source ? source[s] : 2;
  f[0] = paired ? 1 : 0;
  f[1 + src] = 1;
  f[7] = atanf(d / 3.f) * (2.f / 3.14159265358979f);
  f[8] = fminf(fmaxf(d, 0.f), 1.f);
  if (code >= 0 && code < 32) f[9 + code] = 1;
}
// msa = F W + b + fromSingle[token], and back (dfs [n, C] summed over the rows)
__global__ void chaiMsaAddK(real* msa, const real* bias, const real* fs, size_t count, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = t % C; size_t row = t / C;
  msa[t] += bias[c] + fs[(size_t)(row % n) * C + c];
}
__global__ void rowsSumK(const real* d, real* out, size_t count, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int c = t % C, tok = t / C;
  real s = 0;
  for (size_t row = tok; row < count; row += n) s += d[row * C + c];
  out[t] = s;
}
__global__ void rowsSum8K(const real* __restrict__ d, real* __restrict__ out, int S, int n, int C, int ldOut) {
  __shared__ real sh[8][32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const size_t idx = (size_t)blockIdx.x * 32 + tx, span = (size_t)n * C;
  real s = 0;
  if (idx < span) for (int r = ty; r < S; r += 8) s += d[(size_t)r * span + idx];
  sh[ty][tx] = s;
  __syncthreads();
  if (ty == 0 && idx < span) {
    for (int y = 1; y < 8; ++y) s += sh[y][tx];
    out[(idx / C) * ldOut + (idx % C)] = s;
  }
}
__global__ void rowsSum4K(const float4* __restrict__ d, float* __restrict__ out, int S, int n, int C4, int ldOut) {
  __shared__ float4 sh[8][32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const size_t idx4 = (size_t)blockIdx.x * 32 + tx, span4 = (size_t)n * C4;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  if (idx4 < span4)
    for (int r = ty; r < S; r += 8) {
      const float4 v = d[(size_t)r * span4 + idx4];
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
  sh[ty][tx] = s;
  __syncthreads();
  if (ty == 0 && idx4 < span4) {
    for (int y = 1; y < 8; ++y) { const float4 v = sh[y][tx]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
    *reinterpret_cast<float4*>(out + (idx4 / C4) * ldOut + (idx4 % C4) * 4) = s;
  }
}
inline void rowsSum(const real* d, real* out, size_t count, int n, int C, int ldOut = 0) {
  if (!n || !C) return;
  if (!ldOut) ldOut = C;
  const int S = (int)(count / n);
  if (sizeof(real) == 4 && C % 4 == 0 && ldOut % 4 == 0 && !(((uintptr_t)d | (uintptr_t)out) & 15)) {
    const int C4 = C / 4;
    rowsSum4K<<<(unsigned)(((size_t)n * C4 + 31) / 32), dim3(32, 8), 0, STREAM>>>(reinterpret_cast<const float4*>(d),
                                                                                  reinterpret_cast<float*>(out), S, n, C4, ldOut);
    return;
  }
  rowsSum8K<<<(unsigned)(((size_t)n * C + 31) / 32), dim3(32, 8), 0, STREAM>>>(d, out, S, n, C, ldOut);
}

// pair = left[i] + right[j] (+ the bond terms) (+ the 139-column relative encoding directly from its weight rows: no
// [n^2, 139] one-hot buffer held across the step, no [n^2, 139] x [139, C] GEMM)
__global__ void outerSumBondK(const real* l, const real* r, const real* bonds, const real* bw, const real* orders,
                              const real* table, const real* unspec, real* pair, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / n, j = ij % n;
  real v = l[(size_t)i * C + c] + r[(size_t)j * C + c];
  if (bw) v += bonds[ij] * bw[c];
  if (table) { int o = orders ? bondTypeRow((int)orders[ij]) : 0; v += table[o * C + c] + unspec[c]; }
  pair[t] = v;
}
__global__ void pairInitFwdK(const real* __restrict__ l, int ldL, const real* __restrict__ r, int ldR,
                             const int* __restrict__ ri, const int* __restrict__ ti, const int* __restrict__ asym,
                             const int* __restrict__ ent, const int* __restrict__ sym, const real* __restrict__ wRel,
                             const real* __restrict__ bonds, const real* __restrict__ bw, const real* __restrict__ orders,
                             const real* __restrict__ table, const real* __restrict__ unspec, real* __restrict__ pair,
                             int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n);
  real v = l[(size_t)i * ldL + c] + r[(size_t)j * ldR + c];
  if (bw) v += bonds[ij] * bw[c];
  if (table) { const int o = orders ? bondTypeRow((int)orders[ij]) : 0; v += table[(size_t)o * C + c] + unspec[c]; }
  if (wRel) {
    int c0, c1, c3; bool sameEnt;
    relposBins(ri, ti, asym, ent, sym, i, j, c0, c1, sameEnt, c3);
    v += wRel[(size_t)c0 * C + c] + wRel[(size_t)c1 * C + c] + wRel[(size_t)c3 * C + c];
    if (sameEnt) v += wRel[(size_t)132 * C + c];
  }
  pair[t] = v;
}
__global__ void pairInitFwdV4K(const float* __restrict__ l, int ldL, const float* __restrict__ r, int ldR,
                               const int* __restrict__ ri, const int* __restrict__ ti, const int* __restrict__ asym,
                               const int* __restrict__ ent, const int* __restrict__ sym, const float4* __restrict__ wRel,
                               const float* __restrict__ bonds, const float4* __restrict__ bw, const float* __restrict__ orders,
                               const float4* __restrict__ table, const float4* __restrict__ unspec, float4* __restrict__ pair,
                               int n, int C4) {
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= (size_t)n * n * C4) return;
  const int c4 = (int)(t4 % C4); const size_t ij = t4 / C4; const int i = (int)(ij / n), j = (int)(ij % n);
  const float4 lv = *reinterpret_cast<const float4*>(l + (size_t)i * ldL + c4 * 4);
  const float4 rv = *reinterpret_cast<const float4*>(r + (size_t)j * ldR + c4 * 4);
  float4 v = make_float4(lv.x + rv.x, lv.y + rv.y, lv.z + rv.z, lv.w + rv.w);
  if (bw) {
    const float b = bonds[ij]; const float4 w = bw[c4];
    v.x += b * w.x; v.y += b * w.y; v.z += b * w.z; v.w += b * w.w;
  }
  if (table) {
    const int o = orders ? bondTypeRow((int)orders[ij]) : 0;
    const float4 tb = table[(size_t)o * C4 + c4], un = unspec[c4];
    v.x += tb.x + un.x; v.y += tb.y + un.y; v.z += tb.z + un.z; v.w += tb.w + un.w;
  }
  if (wRel) {
    int c0, c1, c3; bool sameEnt;
    relposBins(ri, ti, asym, ent, sym, i, j, c0, c1, sameEnt, c3);
    const float4 w0 = wRel[(size_t)c0 * C4 + c4], w1 = wRel[(size_t)c1 * C4 + c4], w3 = wRel[(size_t)c3 * C4 + c4];
    v.x += w0.x + w1.x + w3.x; v.y += w0.y + w1.y + w3.y; v.z += w0.z + w1.z + w3.z; v.w += w0.w + w1.w + w3.w;
    if (sameEnt) {
      const float4 we = wRel[(size_t)132 * C4 + c4];
      v.x += we.x; v.y += we.y; v.z += we.z; v.w += we.w;
    }
  }
  pair[t4] = v;
}
inline void pairInitFwd(const real* l, int ldL, const real* r, int ldR, const EmbedBatch& b, const real* wRel,
                        const real* bw, const real* table, const real* unspec, real* pair, int n, int C) {
  const size_t nn = (size_t)n * n;
  if (!nn || !C) return;
  if (sizeof(real) == 4 && C % 4 == 0 && ldL % 4 == 0 && ldR % 4 == 0 &&
      !(((uintptr_t)l | (uintptr_t)r | (uintptr_t)wRel | (uintptr_t)bw | (uintptr_t)table | (uintptr_t)unspec | (uintptr_t)pair) & 15)) {
    const int C4 = C / 4;
    pairInitFwdV4K<<<blocks(nn * C4), 256, 0, STREAM>>>(reinterpret_cast<const float*>(l), ldL, reinterpret_cast<const float*>(r), ldR,
      b.ri, b.ti, b.asym, b.ent, b.sym, reinterpret_cast<const float4*>(wRel), reinterpret_cast<const float*>(b.bonds),
      reinterpret_cast<const float4*>(bw), reinterpret_cast<const float*>(b.bondOrders), reinterpret_cast<const float4*>(table),
      reinterpret_cast<const float4*>(unspec), reinterpret_cast<float4*>(pair), n, C4);
    return;
  }
  pairInitFwdK<<<blocks(nn * C), 256, 0, STREAM>>>(l, ldL, r, ldR, b.ri, b.ti, b.asym, b.ent, b.sym, wRel, b.bonds, bw,
                                                   b.bondOrders, table, unspec, pair, n, C);
}
__global__ void chaiPairInitK(const real* __restrict__ l, int ldL, const real* __restrict__ r, int ldR,
                              const int* __restrict__ ri, const int* __restrict__ ti, const int* __restrict__ asym,
                              const int* __restrict__ ent, const int* __restrict__ sym, const real* __restrict__ wRel,
                              const real* __restrict__ posBias, const real* __restrict__ wCe, const real* __restrict__ decl,
                              const real* __restrict__ wDecl, real* __restrict__ pair, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n);
  int rss, rts, rchain, rent;
  chaiRelBins(ri, ti, asym, ent, sym, i, j, rss, rts, rchain, rent);
  real v = l[(size_t)i * ldL + c] + r[(size_t)j * ldR + c] + wRel[(size_t)rss * C + c] + wRel[(size_t)(67 + rts) * C + c] + posBias[c];
  if (wCe) v += wCe[(size_t)rchain * C + c] + wCe[(size_t)(6 + rent) * C + c];
  if (wDecl) v += decl[ij] * wDecl[c];
  pair[t] = v;
}
__global__ void addPairBondsK(real* __restrict__ pair, const real* __restrict__ bonds, const real* __restrict__ bw,
                              const real* __restrict__ orders, const real* __restrict__ table, const real* __restrict__ unspec,
                              size_t nn, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nn * C) return;
  const int c = (int)(t % C); const size_t ij = t / C;
  real v = 0;
  if (bw) v += bonds[ij] * bw[c];
  if (table) { const int o = orders ? bondTypeRow((int)orders[ij]) : 0; v += table[(size_t)o * C + c] + unspec[c]; }
  pair[t] += v;
}

// d pair -> dleft, dright (8 row/col lanes a token, no atomics), and the relative/bond tables (a block a slab of pairs
// and TC channels in shared memory, added once per block)
__global__ void outerSumBondBwdK(const real* d, const real* bonds, const real* orders, real* dl, real* dr, real* dbw,
                                 real* dtable, real* dunspec, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int c = t % C, i = t / C;
  real sl = 0, sr = 0, sb = 0;
  for (int j = 0; j < n; ++j) {
    real a = d[((size_t)i * n + j) * C + c];
    sl += a; sr += d[((size_t)j * n + i) * C + c];
    if (dbw) sb += a * bonds[(size_t)i * n + j];
    if (dtable) { int o = orders ? bondTypeRow((int)orders[(size_t)i * n + j]) : 0; addFxT(&dtable[o * C + c], a); }
  }
  dl[t] = sl; dr[t] = sr;
  if (dbw) addFxT(&dbw[c], sb);
  if (dunspec) addFxT(&dunspec[c], sl);
}
__global__ void pairOuterBwdLRK(const real* __restrict__ d, real* __restrict__ dl, int ldL, real* __restrict__ dr, int ldR,
                                int n, int C) {
  __shared__ real shL[8][32], shR[8][32];
  const int tx = threadIdx.x, ty = threadIdx.y, c = blockIdx.x * 32 + tx, i = blockIdx.y;
  real sl = 0, sr = 0;
  if (c < C)
    for (int j = ty; j < n; j += 8) {
      sl += d[((size_t)i * n + j) * C + c];
      sr += d[((size_t)j * n + i) * C + c];
    }
  shL[ty][tx] = sl; shR[ty][tx] = sr;
  __syncthreads();
  if (ty == 0 && c < C) {
    for (int y = 1; y < 8; ++y) { sl += shL[y][tx]; sr += shR[y][tx]; }
    dl[(size_t)i * ldL + c] = sl;
    dr[(size_t)i * ldR + c] = sr;
  }
}
__global__ void pairOuterBwdLR4K(const float4* __restrict__ d, float* __restrict__ dl, int ldL, float* __restrict__ dr, int ldR,
                                 int n, int C4) {
  __shared__ float4 shL[8][32], shR[8][32];
  const int tx = threadIdx.x, ty = threadIdx.y, c4 = blockIdx.x * 32 + tx, i = blockIdx.y;
  float4 sl = make_float4(0.f, 0.f, 0.f, 0.f), sr = make_float4(0.f, 0.f, 0.f, 0.f);
  if (c4 < C4)
    for (int j = ty; j < n; j += 8) {
      const float4 u = d[((size_t)i * n + j) * C4 + c4], v = d[((size_t)j * n + i) * C4 + c4];
      sl.x += u.x; sl.y += u.y; sl.z += u.z; sl.w += u.w;
      sr.x += v.x; sr.y += v.y; sr.z += v.z; sr.w += v.w;
    }
  shL[ty][tx] = sl; shR[ty][tx] = sr;
  __syncthreads();
  if (ty == 0 && c4 < C4) {
    for (int y = 1; y < 8; ++y) {
      const float4 u = shL[y][tx], v = shR[y][tx];
      sl.x += u.x; sl.y += u.y; sl.z += u.z; sl.w += u.w;
      sr.x += v.x; sr.y += v.y; sr.z += v.z; sr.w += v.w;
    }
    *reinterpret_cast<float4*>(dl + (size_t)i * ldL + c4 * 4) = sl;
    *reinterpret_cast<float4*>(dr + (size_t)i * ldR + c4 * 4) = sr;
  }
}
inline void pairOuterBwdLR(const real* d, real* dl, int ldL, real* dr, int ldR, int n, int C) {
  if (!n || !C) return;
  if (sizeof(real) == 4 && C % 4 == 0 && ldL % 4 == 0 && ldR % 4 == 0 &&
      !(((uintptr_t)d | (uintptr_t)dl | (uintptr_t)dr) & 15)) {
    const int C4 = C / 4;
    pairOuterBwdLR4K<<<dim3((C4 + 31) / 32, n), dim3(32, 8), 0, STREAM>>>(reinterpret_cast<const float4*>(d),
      reinterpret_cast<float*>(dl), ldL, reinterpret_cast<float*>(dr), ldR, n, C4);
    return;
  }
  pairOuterBwdLRK<<<dim3((C + 31) / 32, n), dim3(32, 8), 0, STREAM>>>(d, dl, ldL, dr, ldR, n, C);
}
struct PairTermsGrads {
  real *dRel, *dBw, *dTab, *dUn;
  unsigned long long *fRel, *fBw, *fTab, *fUn;
};
__global__ void pairTermsBwdWK(const real* __restrict__ d, const int* __restrict__ ri, const int* __restrict__ ti,
                               const int* __restrict__ asym, const int* __restrict__ ent, const int* __restrict__ sym,
                               const real* __restrict__ bonds, const real* __restrict__ orders, PairTermsGrads gr,
                               int n, int C) {
  constexpr int TC = sizeof(real) == 8 ? 32 : 64;
  __shared__ real acc[146][TC];
  const int tc = threadIdx.x, c = blockIdx.y * TC + tc;
  if (c >= C) return;
  if (gr.dRel) for (int k = 0; k < 139; ++k) acc[k][tc] = 0;
  if (gr.dTab) for (int o = 0; o < 7; ++o) acc[139 + o][tc] = 0;
  const size_t nn = (size_t)n * n, per = (nn + gridDim.x - 1) / gridDim.x;
  const size_t i0 = (size_t)blockIdx.x * per, i1 = i0 + per < nn ? i0 + per : nn;
  real sb = 0, su = 0;
  for (size_t ij = i0; ij < i1; ++ij) {
    const real g = d[ij * C + c];
    if (gr.dRel) {
      int c0, c1, c3; bool sameEnt;
      relposBins(ri, ti, asym, ent, sym, (int)(ij / n), (int)(ij % n), c0, c1, sameEnt, c3);
      acc[c0][tc] += g; acc[c1][tc] += g; acc[c3][tc] += g;
      if (sameEnt) acc[132][tc] += g;
    }
    if (gr.dTab) {
      const int o = orders ? bondTypeRow((int)orders[ij]) : 0;
      acc[139 + o][tc] += g;
    }
    if (gr.dBw) sb += bonds[ij] * g;
    if (gr.dUn) su += g;
  }
  if (gr.dRel)
    for (int k = 0; k < 139; ++k)
      if (acc[k][tc] != 0) { const size_t at = (size_t)k * C + c; addFx(gr.dRel + at, gr.fRel ? gr.fRel + at : nullptr, acc[k][tc]); }
  if (gr.dTab)
    for (int o = 0; o < 7; ++o)
      if (acc[139 + o][tc] != 0) { const size_t at = (size_t)o * C + c; addFx(gr.dTab + at, gr.fTab ? gr.fTab + at : nullptr, acc[139 + o][tc]); }
  if (gr.dBw && sb != 0) addFx(gr.dBw + c, gr.fBw ? gr.fBw + c : nullptr, sb);
  if (gr.dUn && su != 0) addFx(gr.dUn + c, gr.fUn ? gr.fUn + c : nullptr, su);
}
inline void pairTermsBwdW(const real* d, const EmbedBatch& b, real* dRel, real* dBw, real* dTab, real* dUn, int n, int C) {
  const size_t nn = (size_t)n * n;
  if (!nn || !C || (!dRel && !dBw && !dTab && !dUn)) return;
  constexpr int TC = sizeof(real) == 8 ? 32 : 64;
  const FixedSum fsRel(dRel, (size_t)139 * C), fsBw(dBw, C), fsTab(dTab, (size_t)7 * C), fsUn(dUn, C);
  const unsigned gx = (unsigned)std::min<size_t>(256, nn);
  pairTermsBwdWK<<<dim3(gx, (C + TC - 1) / TC), TC, 0, STREAM>>>(d, b.ri, b.ti, b.asym, b.ent, b.sym, b.bonds, b.bondOrders,
    PairTermsGrads{dRel, dBw, dTab, dUn, fsRel.fx(), fsBw.fx(), fsTab.fx(), fsUn.fx()}, n, C);
  fsRel.finish(); fsBw.finish(); fsTab.finish(); fsUn.finish();
}
__global__ void chaiPairTermsBwdWK(const real* __restrict__ d, const int* __restrict__ ri, const int* __restrict__ ti,
                                   const int* __restrict__ asym, const int* __restrict__ ent, const int* __restrict__ sym,
                                   const real* __restrict__ decl, PairTermsGrads gr, int n, int C) {
  constexpr int TC = sizeof(real) == 8 ? 32 : 64;
  __shared__ real acc[143][TC];
  const int tc = threadIdx.x, c = blockIdx.y * TC + tc;
  if (c >= C) return;
  if (gr.dRel) for (int k = 0; k < 134; ++k) acc[k][tc] = 0;
  if (gr.dTab) for (int k = 0; k < 9; ++k) acc[134 + k][tc] = 0;
  const size_t nn = (size_t)n * n, per = (nn + gridDim.x - 1) / gridDim.x;
  const size_t i0 = (size_t)blockIdx.x * per, i1 = i0 + per < nn ? i0 + per : nn;
  real sbias = 0, sdecl = 0;
  for (size_t ij = i0; ij < i1; ++ij) {
    const real g = d[ij * C + c];
    if (gr.dRel || gr.dTab) {
      int rss, rts, rchain, rent;
      chaiRelBins(ri, ti, asym, ent, sym, (int)(ij / n), (int)(ij % n), rss, rts, rchain, rent);
      if (gr.dRel) { acc[rss][tc] += g; acc[67 + rts][tc] += g; }
      if (gr.dTab) { acc[134 + rchain][tc] += g; acc[134 + 6 + rent][tc] += g; }
    }
    if (gr.dUn) sbias += g;
    if (gr.dBw) sdecl += decl[ij] * g;
  }
  if (gr.dRel)
    for (int k = 0; k < 134; ++k)
      if (acc[k][tc] != 0) { const size_t at = (size_t)k * C + c; addFx(gr.dRel + at, gr.fRel ? gr.fRel + at : nullptr, acc[k][tc]); }
  if (gr.dTab)
    for (int k = 0; k < 9; ++k)
      if (acc[134 + k][tc] != 0) { const size_t at = (size_t)k * C + c; addFx(gr.dTab + at, gr.fTab ? gr.fTab + at : nullptr, acc[134 + k][tc]); }
  if (gr.dUn && sbias != 0) addFx(gr.dUn + c, gr.fUn ? gr.fUn + c : nullptr, sbias);
  if (gr.dBw && sdecl != 0) addFx(gr.dBw + c, gr.fBw ? gr.fBw + c : nullptr, sdecl);
}
inline void chaiPairTermsBwdW(const real* d, const EmbedBatch& b, real* dRel, real* dPosBias, real* dCe, real* dDecl, int n, int C) {
  const size_t nn = (size_t)n * n;
  if (!nn || !C || (!dRel && !dPosBias && !dCe && !dDecl)) return;
  constexpr int TC = sizeof(real) == 8 ? 32 : 64;
  const FixedSum fsRel(dRel, (size_t)134 * C), fsDecl(dDecl, C), fsCe(dCe, (size_t)9 * C), fsBias(dPosBias, C);
  const unsigned gx = (unsigned)std::min<size_t>(256, nn);
  chaiPairTermsBwdWK<<<dim3(gx, (C + TC - 1) / TC), TC, 0, STREAM>>>(d, b.ri, b.ti, b.asym, b.ent, b.sym, b.declaredBonds,
    PairTermsGrads{dRel, dDecl, dCe, dPosBias, fsRel.fx(), fsDecl.fx(), fsCe.fx(), fsBias.fx()}, n, C);
  fsRel.finish(); fsDecl.finish(); fsCe.finish(); fsBias.finish();
}

// msa = W[code] + clip(d, 0, 1) W[32] + atan(d / 3) 2/pi W[33] (+ W[34] on the query row - or, pairedRow, on each cell it
// flags: Boltz-2's msa_paired, RF3's residue_is_paired) + fromTarget[token]
__global__ void msaEmbedK(const int* rows, const real* del, const real* W, const real* ft, real* msa, size_t count, int n,
                          int C, int width, bool pairedQuery, const unsigned char* pairedRow, const float* dnMsa, const int* isDna,
                          int ldFt = 0) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  if (!ldFt) ldFt = C;
  int c = t % C; size_t row = t / C; int tok = row % n;
  int code = rows[row]; real d = del[row];
  real v = (code >= 0 && code < 32) ? W[(size_t)code * C + c] : 0;
  v += fmin(fmax(d, (real)0), (real)1) * W[32 * C + c] + atan(d / 3) * (real)(2 / 3.14159265358979) * W[33 * C + c];
  if (width > 34 && (pairedRow ? pairedRow[row] != 0 : pairedQuery && row < (size_t)n)) v += W[34 * C + c];
  if (dnMsa && isDna && code == 30 && isDna[tok]) v += dnMsa[c];
  msa[t] = v + ft[(size_t)tok * ldFt + c];
}
__global__ void msaEmbedV4K(const int* __restrict__ rows, const float* __restrict__ del, const float4* __restrict__ W,
                            const float* __restrict__ ft, int ldFt, float4* __restrict__ msa, size_t count, int n,
                            int C4, int width, bool pairedQuery, const unsigned char* __restrict__ pairedRow,
                            const float4* __restrict__ dnMsa, const int* __restrict__ isDna) {
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= count * C4) return;
  const int c4 = (int)(t4 % C4); const size_t row = t4 / C4; const int tok = (int)(row % n);
  const int code = rows[row]; const float d = del[row];
  float4 v = (code >= 0 && code < 32) ? W[(size_t)code * C4 + c4] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float c32 = fminf(fmaxf(d, 0.f), 1.f), c33 = atanf(d / 3.f) * (float)(2 / 3.14159265358979);
  const float4 w32 = W[(size_t)32 * C4 + c4], w33 = W[(size_t)33 * C4 + c4];
  v.x += c32 * w32.x + c33 * w33.x; v.y += c32 * w32.y + c33 * w33.y;
  v.z += c32 * w32.z + c33 * w33.z; v.w += c32 * w32.w + c33 * w33.w;
  if (width > 34 && (pairedRow ? pairedRow[row] != 0 : pairedQuery && row < (size_t)n)) {
    const float4 w34 = W[(size_t)34 * C4 + c4];
    v.x += w34.x; v.y += w34.y; v.z += w34.z; v.w += w34.w;
  }
  if (dnMsa && isDna && code == 30 && isDna[tok]) {
    const float4 dn = dnMsa[c4];
    v.x += dn.x; v.y += dn.y; v.z += dn.z; v.w += dn.w;
  }
  const float4 f = *reinterpret_cast<const float4*>(ft + (size_t)tok * ldFt + c4 * 4);
  msa[t4] = make_float4(v.x + f.x, v.y + f.y, v.z + f.z, v.w + f.w);
}
inline void msaEmbedFwd(const int* rows, const real* del, const real* W, const real* ft, int ldFt, real* msa, size_t count,
                        int n, int C, int width, bool pairedQuery, const unsigned char* pairedRow, const float* dnMsa,
                        const int* isDna) {
  if (!count || !C) return;
  if (sizeof(real) == 4 && C % 4 == 0 && ldFt % 4 == 0 &&
      !(((uintptr_t)W | (uintptr_t)ft | (uintptr_t)msa | (uintptr_t)dnMsa) & 15)) {
    const int C4 = C / 4;
    msaEmbedV4K<<<blocks(count * C4), 256, 0, STREAM>>>(rows, reinterpret_cast<const float*>(del),
      reinterpret_cast<const float4*>(W), reinterpret_cast<const float*>(ft), ldFt, reinterpret_cast<float4*>(msa),
      count, n, C4, width, pairedQuery, pairedRow, reinterpret_cast<const float4*>(dnMsa), isDna);
    return;
  }
  msaEmbedK<<<blocks(count * C), 256, 0, STREAM>>>(rows, del, W, ft, msa, count, n, C, width, pairedQuery, pairedRow, dnMsa,
                                                   isDna, ldFt);
}
// dW [width, C] summed in shared memory per slab of MSA rows (rows 32..34 in registers), added once per block
__global__ void msaEmbedBwdK(const int* rows, const real* del, const real* d, real* dW, real* dft, size_t count, int n,
                             int C, int width, bool pairedQuery, const unsigned char* pairedRow = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int c = t % C, tok = t / C;
  real s = 0;
  for (size_t row = tok; row < count; row += n) {
    real g = d[row * C + c]; s += g;
    int code = rows[row]; real dl = del[row];
    if (dW && code >= 0 && code < 32) addFxT(&dW[(size_t)code * C + c], g);
    if (dW) addFxT(&dW[32 * C + c], fmin(fmax(dl, (real)0), (real)1) * g);
    if (dW) addFxT(&dW[33 * C + c], atan(dl / 3) * (real)(2 / 3.14159265358979) * g);
    if (dW && width > 34 && (pairedRow ? pairedRow[row] != 0 : pairedQuery && row < (size_t)n)) addFxT(&dW[34 * C + c], g);
  }
  dft[t] = s;
}
__global__ void msaEmbedBwdWK(const int* __restrict__ rows, const real* __restrict__ del, const real* __restrict__ d,
                              real* __restrict__ dW, unsigned long long* __restrict__ fx, size_t count, int n,
                              int C, int width, bool pairedQuery, const unsigned char* __restrict__ pairedRow) {
  constexpr int TC = sizeof(real) == 8 ? 32 : 64;
  __shared__ real acc[32][TC];
  const int tc = threadIdx.x, c = blockIdx.y * TC + tc;
  if (c >= C) return;
  for (int k = 0; k < 32; ++k) acc[k][tc] = 0;
  const size_t per = (count + gridDim.x - 1) / gridDim.x;
  const size_t i0 = (size_t)blockIdx.x * per, i1 = i0 + per < count ? i0 + per : count;
  real s32 = 0, s33 = 0, s34 = 0;
  for (size_t row = i0; row < i1; ++row) {
    const real g = d[row * C + c];
    const int code = rows[row];
    const real dl = del[row];
    if (code >= 0 && code < 32) acc[code][tc] += g;
    s32 += fmin(fmax(dl, (real)0), (real)1) * g;
    s33 += atan(dl / 3) * (real)(2 / 3.14159265358979) * g;
    if (width > 34 && (pairedRow ? pairedRow[row] != 0 : pairedQuery && row < (size_t)n)) s34 += g;
  }
  for (int k = 0; k < 32; ++k)
    if (acc[k][tc] != 0) { const size_t at = (size_t)k * C + c; addFx(dW + at, fx ? fx + at : nullptr, acc[k][tc]); }
  if (s32 != 0) { const size_t at = (size_t)32 * C + c; addFx(dW + at, fx ? fx + at : nullptr, s32); }
  if (s33 != 0) { const size_t at = (size_t)33 * C + c; addFx(dW + at, fx ? fx + at : nullptr, s33); }
  if (width > 34 && s34 != 0) { const size_t at = (size_t)34 * C + c; addFx(dW + at, fx ? fx + at : nullptr, s34); }
}
inline void msaEmbedBwdW(const int* rows, const real* del, const real* d, real* dW, size_t count, int n, int C, int width,
                         bool pairedQuery, const unsigned char* pairedRow) {
  if (!count || !C || !dW) return;
  constexpr int TC = sizeof(real) == 8 ? 32 : 64;
  const FixedSum fs(dW, (size_t)width * C);
  const unsigned gx = (unsigned)std::min<size_t>(256, count);
  msaEmbedBwdWK<<<dim3(gx, (C + TC - 1) / TC), TC, 0, STREAM>>>(rows, del, d, dW, fs.fx(), count, n, C, width, pairedQuery, pairedRow);
  fs.finish();
}

struct EmbedSave {
  real *src, *sInit, *l, *r, *ppn, *rel, *psn, *ft, *ceOh, *z0, *s0, *sFin;
  void *ppnBf, *psnBf;
  LnSave lpp, lps;
};
// targetFeat [n, F], prevPair [n*n, C], prevSingle [n, Cs] -> pair (z_init, before the template term), single, msa
inline EmbedSave trunkEmbedForward(TrunkEmbedder& e, const EmbedBatch& b, const real* tf, const real* prevPair,
                                   const real* prevSingle, real* pair, real* single, real* msa) {
  EmbedSave s{};
  const int n = b.n; const size_t nn = (size_t)n * n;
  if (e.chai) {
    s.src = const_cast<real*>(tf);
    const bool fastRel = e.rel == 134 && !e.relpos.trans && !e.relpos.hasBias;
    const Linear* L3[3] = {&e.left, &e.right, &e.single};
    if (fastRel && canEmbedPack(L3, 3)) {
      Scratch sc;
      const int Nt = 2 * e.C + e.Cs;
      real* Y = ARENA.get((size_t)n * Nt);
      embedPackFwd(L3, 3, tf, Y, n);
      chaiPairInitK<<<blocks(nn * e.C), 256, 0, STREAM>>>(Y, Nt, Y + e.C, Nt, b.ri, b.ti, b.asym, b.ent, b.sym, e.relpos.w.w,
        e.posBias.w, e.hasCe ? e.ce.w : nullptr, b.declaredBonds, e.hasChaiBond && b.declaredBonds ? e.chaiBond.w : nullptr,
        pair, n, e.C);
      sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(single, e.Cs, Y + 2 * e.C, Nt, n, e.Cs);
    } else {
      s.l = ARENA.get((size_t)n * e.C); e.left.forward(tf, s.l, n);
      s.r = ARENA.get((size_t)n * e.C); e.right.forward(tf, s.r, n);
      outerSumBondK<<<blocks(nn * e.C), 256, 0, STREAM>>>(s.l, s.r, nullptr, nullptr, nullptr, nullptr, nullptr, pair, n, e.C);
      s.rel = ARENA.get(nn * 134); s.ceOh = e.hasCe ? ARENA.get(nn * 9) : nullptr;
      chaiRelOneHotK<<<blocks(nn), 256, 0, STREAM>>>(b.ri, b.ti, b.asym, b.ent, b.sym, s.rel, s.ceOh, n);
      e.relpos.forward(s.rel, pair, nn, 1);
      biasK<<<blocks(nn * e.C), 256, 0, STREAM>>>(pair, e.posBias.w, nn, e.C);
      if (e.hasCe) mm(s.ceOh, e.ce.w, pair, (int)nn, 9, e.C, 1);
      if (e.hasChaiBond && b.declaredBonds) mm(b.declaredBonds, e.chaiBond.w, pair, (int)nn, 1, e.C, 1);
      e.single.forward(tf, single, n);
    }
    // the recycled pair: z_init itself on the first pass (before the bond terms, which the port adds after it)
    const real* pp = prevPair;
    if (b.firstPass) { s.z0 = cloneR(pair, nn * e.C); pp = s.z0; }
    normProjFwd(e.prevPairLn, e.prevPair, pp, s.ppn, s.ppnBf, s.lpp, pair, nn);
    if ((e.hasBond && b.bonds) || e.hasBondType)
      addPairBondsK<<<blocks(nn * e.C), 256, 0, STREAM>>>(pair, b.bonds, e.hasBond && b.bonds ? e.bondW.w : nullptr,
        b.bondOrders, e.hasBondType ? e.bondTypeTable.w : nullptr, e.hasBondType ? e.unspecified.w : nullptr, nn, e.C);
    // the single: s_init recycled through itself on the first pass
    const real* ps = prevSingle;
    if (b.firstPass) { s.s0 = cloneR(single, (size_t)n * e.Cs); ps = s.s0; }
    normProjFwd(e.prevSingleLn, e.prevSingle, ps, s.psn, s.psnBf, s.lps, single, n);
    s.sFin = cloneR(single, (size_t)n * e.Cs);
    // the MSA, from the single
    {
      Scratch sc;
      const size_t rows = (size_t)b.S * n;
      if (rows) {
        real* ft = ARENA.get((size_t)n * e.Cm);
#ifndef GRAD_F64
        if (BF16) {
          linearFwdBf(e.msaFromTarget, toBf(single, (size_t)n * e.Cs), ft, n);
          mmBf(toBf(b.chaiMsa, rows * 41), toBf(e.msaW.w, (size_t)41 * e.Cm), msa, (int)rows, 41, e.Cm);
        } else
#endif
        {
          e.msaFromTarget.forward(single, ft, n);
          mm(b.chaiMsa, e.msaW.w, msa, (int)rows, 41, e.Cm);
        }
        chaiMsaAddK<<<blocks(rows * e.Cm), 256, 0, STREAM>>>(msa, e.msaBias.w, ft, rows, n, e.Cm);
      }
    }
    return s;
  }
  const bool fastRel = e.rel == 139 && !e.relpos.trans && !e.relpos.hasBias;
  s.src = const_cast<real*>(tf);
  if (!e.fromSingle) {
    const Linear* L4[4] = {&e.left, &e.right, &e.single, &e.msaFromTarget};
    if (canEmbedPack(L4, 4)) {
      {
        Scratch sc;
        const int Nt = 2 * e.C + e.Cs + e.Cm;
        real* Y = ARENA.get((size_t)n * Nt);
        embedPackFwd(L4, 4, tf, Y, n);
        pairInitFwd(Y, Nt, Y + e.C, Nt, b, fastRel ? e.relpos.w.w : nullptr, e.hasBond && b.bonds ? e.bondW.w : nullptr,
                    e.hasBondType ? e.bondTypeTable.w : nullptr, e.hasBondType ? e.unspecified.w : nullptr, pair, n, e.C);
        sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(single, e.Cs, Y + 2 * e.C, Nt, n, e.Cs);
        msaEmbedFwd(b.msaRows, b.deletion, e.msaW.w, Y + 2 * e.C + e.Cs, Nt, msa, (size_t)b.S * n, n, e.Cm, e.msaWidth,
                    e.pairedQuery, b.pairedRow, e.dnMsa, b.isDna);
      }
      normProjFwd(e.prevPairLn, e.prevPair, prevPair, s.ppn, s.ppnBf, s.lpp, pair, nn);
      if (!fastRel) {
        s.rel = ARENA.get(nn * e.rel);
        relposK<<<blocks(nn * e.rel), 256, 0, STREAM>>>(b.ri, b.ti, b.asym, b.ent, b.sym, s.rel, n);
        e.relpos.forward(s.rel, pair, nn, 1);
      }
      normProjFwd(e.prevSingleLn, e.prevSingle, prevSingle, s.psn, s.psnBf, s.lps, single, n);
      return s;
    }
  } else {
    const Linear* Lsf[2] = {&e.single, &e.msaFromTarget};
    const Linear* Llr[2] = {&e.left, &e.right};
    if (canEmbedPack(Lsf, 2) && canEmbedPack(Llr, 2)) {
      s.sInit = ARENA.get((size_t)n * e.Cs);
      s.src = s.sInit;
      {
        Scratch sc;
        const int Nsf = e.Cs + e.Cm, Nlr = 2 * e.C;
        real* Ysf = ARENA.get((size_t)n * Nsf);
        embedPackFwd(Lsf, 2, tf, Ysf, n);
        sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(s.sInit, e.Cs, Ysf, Nsf, n, e.Cs);
        GK(cudaMemcpyAsync(single, s.sInit, (size_t)n * e.Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
        msaEmbedFwd(b.msaRows, b.deletion, e.msaW.w, Ysf + e.Cs, Nsf, msa, (size_t)b.S * n, n, e.Cm, e.msaWidth,
                    e.pairedQuery, b.pairedRow, e.dnMsa, b.isDna);
        real* Ylr = ARENA.get((size_t)n * Nlr);
        embedPackFwd(Llr, 2, s.sInit, Ylr, n);
        pairInitFwd(Ylr, Nlr, Ylr + e.C, Nlr, b, fastRel ? e.relpos.w.w : nullptr, e.hasBond && b.bonds ? e.bondW.w : nullptr,
                    e.hasBondType ? e.bondTypeTable.w : nullptr, e.hasBondType ? e.unspecified.w : nullptr, pair, n, e.C);
      }
      normProjFwd(e.prevPairLn, e.prevPair, prevPair, s.ppn, s.ppnBf, s.lpp, pair, nn);
      if (!fastRel) {
        s.rel = ARENA.get(nn * e.rel);
        relposK<<<blocks(nn * e.rel), 256, 0, STREAM>>>(b.ri, b.ti, b.asym, b.ent, b.sym, s.rel, n);
        e.relpos.forward(s.rel, pair, nn, 1);
      }
      normProjFwd(e.prevSingleLn, e.prevSingle, prevSingle, s.psn, s.psnBf, s.lps, single, n);
      return s;
    }
  }
  if (e.fromSingle) { s.sInit = ARENA.get((size_t)n * e.Cs); e.single.forward(tf, s.sInit, n); s.src = s.sInit; }
  {
    Scratch sc;
    real *l = ARENA.get((size_t)n * e.C), *r = ARENA.get((size_t)n * e.C), *ft = ARENA.get((size_t)n * e.Cm);
    e.left.forward(s.src, l, n); e.right.forward(s.src, r, n);
    pairInitFwd(l, e.C, r, e.C, b, fastRel ? e.relpos.w.w : nullptr, e.hasBond && b.bonds ? e.bondW.w : nullptr,
                e.hasBondType ? e.bondTypeTable.w : nullptr, e.hasBondType ? e.unspecified.w : nullptr, pair, n, e.C);
    e.single.forward(tf, single, n);
    e.msaFromTarget.forward(tf, ft, n);
    msaEmbedFwd(b.msaRows, b.deletion, e.msaW.w, ft, e.Cm, msa, (size_t)b.S * n, n, e.Cm, e.msaWidth, e.pairedQuery,
                b.pairedRow, e.dnMsa, b.isDna);
  }
  normProjFwd(e.prevPairLn, e.prevPair, prevPair, s.ppn, s.ppnBf, s.lpp, pair, nn);
  if (!fastRel) {
    s.rel = ARENA.get(nn * e.rel);
    relposK<<<blocks(nn * e.rel), 256, 0, STREAM>>>(b.ri, b.ti, b.asym, b.ent, b.sym, s.rel, n);
    e.relpos.forward(s.rel, pair, nn, 1);
  }
  normProjFwd(e.prevSingleLn, e.prevSingle, prevSingle, s.psn, s.psnBf, s.lps, single, n);
  return s;
}
// dpair, dsingle, dmsa -> every parameter; dtf, dprevPair, dprevSingle (added; any may be null)
inline void trunkEmbedBackward(TrunkEmbedder& e, const EmbedBatch& b, const EmbedSave& s, const real* tf, const real* dpair,
                               const real* dsingle, const real* dmsa, real* dtf, real* dprevPair, real* dprevSingle) {
  Scratch scratch;
  const int n = b.n; const size_t nn = (size_t)n * n;
  if (e.chai) {
    const bool fastRel = !s.rel;
    const Linear* L3[3] = {&e.left, &e.right, &e.single};
    const bool packed = fastRel && canEmbedPack(L3, 3);
    const int Nt = 2 * e.C + e.Cs;
    real* dY = packed ? ARENA.zeros((size_t)n * Nt) : nullptr;
    real* dtfl = !packed && dtf ? ARENA.zeros((size_t)n * e.F) : nullptr;
    real* ds = ARENA.zeros((size_t)n * e.Cs);
    if (dsingle) add(ds, dsingle, (size_t)n * e.Cs);
    if (dmsa) {
      const size_t rows = (size_t)b.S * n;
      real* dft = ARENA.get((size_t)n * e.Cm);
      rowsSum(dmsa, dft, rows, n, e.Cm);
      colSum(e.msaBias.g, dmsa, rows, e.Cm);
#ifndef GRAD_F64
      if (BF16) {
        if (rows && e.msaW.g) mmATBf(toBf(b.chaiMsa, rows * 41), toBf(dmsa, rows * e.Cm), e.msaW.g, (int)rows, 41, e.Cm);
        linearBwdBf(e.msaFromTarget, toBf(s.sFin, (size_t)n * e.Cs), toBf(dft, (size_t)n * e.Cm), ds, n, true);
      } else
#endif
      {
        if (rows) mmAT(b.chaiMsa, dmsa, e.msaW.g, (int)rows, 41, e.Cm);
        e.msaFromTarget.backward(s.sFin, dft, ds, n, true);
      }
    }
    if (dsingle || dmsa) {   // single = s_init + W LN(s_init | prevSingle)
      real* dsInit = cloneR(ds, (size_t)n * e.Cs);
      normProjBwd(e.prevSingleLn, e.prevSingle, s.psn, s.psnBf, s.lps, ds, b.firstPass ? dsInit : dprevSingle, n);
      if (packed) sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(dY + 2 * e.C, Nt, dsInit, e.Cs, n, e.Cs);
      else e.single.backward(tf, dsInit, dtfl, n, true);
    }
    if (dpair) {
      // the bond terms read the finished pair's gradient; z_init (outer, relative) also the recycle's through it
      pairTermsBwdW(dpair, b, nullptr, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                    e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
      real* dz0 = b.firstPass ? cloneR(dpair, nn * e.C) : const_cast<real*>(dpair);
      normProjBwd(e.prevPairLn, e.prevPair, s.ppn, s.ppnBf, s.lpp, dpair, b.firstPass ? dz0 : dprevPair, nn);
      if (fastRel) {
        chaiPairTermsBwdW(dz0, b, e.relpos.w.g, e.posBias.g, e.hasCe ? e.ce.g : nullptr,
                          e.hasChaiBond && b.declaredBonds ? e.chaiBond.g : nullptr, n, e.C);
      } else {
        e.relpos.backward(s.rel, dz0, nullptr, nn);
        colSum(e.posBias.g, dz0, nn, e.C);
        if (e.hasCe) mmAT(s.ceOh, dz0, e.ce.g, (int)nn, 9, e.C);
        if (e.hasChaiBond && b.declaredBonds) mmAT(b.declaredBonds, dz0, e.chaiBond.g, (int)nn, 1, e.C);
      }
      if (packed) pairOuterBwdLR(dz0, dY, Nt, dY + e.C, Nt, n, e.C);
      else {
        real *dl = ARENA.get((size_t)n * e.C), *dr = ARENA.get((size_t)n * e.C);
        pairOuterBwdLR(dz0, dl, e.C, dr, e.C, n, e.C);
        e.left.backward(tf, dl, dtfl, n, true);
        e.right.backward(tf, dr, dtfl, n, true);
      }
    }
    if (packed) { if (dpair || dsingle || dmsa) embedPackBwd(L3, 3, tf, dY, dtf, n, true); }
    else if (dtf) add(dtf, dtfl, (size_t)n * e.F);
    return;
  }
  const bool fastRel = !s.rel;
  if (!e.fromSingle) {
    const Linear* L4[4] = {&e.left, &e.right, &e.single, &e.msaFromTarget};
    if (canEmbedPack(L4, 4)) {
      const int Nt = 2 * e.C + e.Cs + e.Cm;
      real* dY = ARENA.zeros((size_t)n * Nt);
      if (dmsa) {
        msaEmbedBwdW(b.msaRows, b.deletion, dmsa, e.msaW.g, (size_t)b.S * n, n, e.Cm, e.msaWidth, e.pairedQuery, b.pairedRow);
        rowsSum(dmsa, dY + 2 * e.C + e.Cs, (size_t)b.S * n, n, e.Cm, Nt);
      }
      if (dsingle) {
        normProjBwd(e.prevSingleLn, e.prevSingle, s.psn, s.psnBf, s.lps, dsingle, dprevSingle, n);
        sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(dY + 2 * e.C, Nt, dsingle, e.Cs, n, e.Cs);
      }
      if (dpair) {
        if (fastRel)
          pairTermsBwdW(dpair, b, e.relpos.w.g, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                        e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
        else {
          e.relpos.backward(s.rel, dpair, nullptr, nn);
          pairTermsBwdW(dpair, b, nullptr, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                        e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
        }
        normProjBwd(e.prevPairLn, e.prevPair, s.ppn, s.ppnBf, s.lpp, dpair, dprevPair, nn);
        pairOuterBwdLR(dpair, dY, Nt, dY + e.C, Nt, n, e.C);
      }
      if (dpair || dsingle || dmsa) embedPackBwd(L4, 4, tf, dY, dtf, n, true);
      return;
    }
  } else {
    const Linear* Lsf[2] = {&e.single, &e.msaFromTarget};
    const Linear* Llr[2] = {&e.left, &e.right};
    if (canEmbedPack(Lsf, 2) && canEmbedPack(Llr, 2)) {
      const int Nsf = e.Cs + e.Cm;
      real* dYsf = ARENA.zeros((size_t)n * Nsf);
      if (dmsa) {
        msaEmbedBwdW(b.msaRows, b.deletion, dmsa, e.msaW.g, (size_t)b.S * n, n, e.Cm, e.msaWidth, e.pairedQuery, b.pairedRow);
        rowsSum(dmsa, dYsf + e.Cs, (size_t)b.S * n, n, e.Cm, Nsf);
      }
      if (dsingle) {
        normProjBwd(e.prevSingleLn, e.prevSingle, s.psn, s.psnBf, s.lps, dsingle, dprevSingle, n);
        sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(dYsf, Nsf, dsingle, e.Cs, n, e.Cs);
      }
      if (dpair) {
        if (fastRel)
          pairTermsBwdW(dpair, b, e.relpos.w.g, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                        e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
        else {
          e.relpos.backward(s.rel, dpair, nullptr, nn);
          pairTermsBwdW(dpair, b, nullptr, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                        e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
        }
        normProjBwd(e.prevPairLn, e.prevPair, s.ppn, s.ppnBf, s.lpp, dpair, dprevPair, nn);
        real* dYlr = ARENA.get((size_t)n * 2 * e.C);
        pairOuterBwdLR(dpair, dYlr, 2 * e.C, dYlr + e.C, 2 * e.C, n, e.C);
        real* dsInit = ARENA.get((size_t)n * e.Cs);
        embedPackBwd(Llr, 2, s.sInit, dYlr, dsInit, n, false);
        sliceColsK<<<blocks((size_t)n * e.Cs), 256, 0, STREAM>>>(dYsf, Nsf, dsInit, e.Cs, n, e.Cs, true);
      }
      if (dpair || dsingle || dmsa) embedPackBwd(Lsf, 2, tf, dYsf, dtf, n, true);
      return;
    }
  }
  real* dtfl = dtf ? ARENA.zeros((size_t)n * e.F) : nullptr;
  if (dmsa) {
    msaEmbedBwdW(b.msaRows, b.deletion, dmsa, e.msaW.g, (size_t)b.S * n, n, e.Cm, e.msaWidth, e.pairedQuery, b.pairedRow);
    real* dft = ARENA.get((size_t)n * e.Cm);
    rowsSum(dmsa, dft, (size_t)b.S * n, n, e.Cm);
    e.msaFromTarget.backward(tf, dft, dtfl, n, true);
  }
  real* dsInit = e.fromSingle ? ARENA.zeros((size_t)n * e.Cs) : nullptr;
  if (dsingle) {
    normProjBwd(e.prevSingleLn, e.prevSingle, s.psn, s.psnBf, s.lps, dsingle, dprevSingle, n);
    e.single.backward(tf, dsingle, dtfl, n, true);
  }
  if (dpair) {
    if (fastRel)
      pairTermsBwdW(dpair, b, e.relpos.w.g, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                    e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
    else {
      e.relpos.backward(s.rel, dpair, nullptr, nn);
      pairTermsBwdW(dpair, b, nullptr, e.hasBond && b.bonds ? e.bondW.g : nullptr,
                    e.hasBondType ? e.bondTypeTable.g : nullptr, e.hasBondType ? e.unspecified.g : nullptr, n, e.C);
    }
    normProjBwd(e.prevPairLn, e.prevPair, s.ppn, s.ppnBf, s.lpp, dpair, dprevPair, nn);
    real *dl = ARENA.get((size_t)n * e.C), *dr = ARENA.get((size_t)n * e.C);
    pairOuterBwdLR(dpair, dl, e.C, dr, e.C, n, e.C);
    real* dsrc = e.fromSingle ? dsInit : dtfl;
    e.left.backward(s.src, dl, dsrc, n, true);
    e.right.backward(s.src, dr, dsrc, n, true);
  }
  if (e.fromSingle && dpair) e.single.backward(tf, dsInit, dtfl, n, true);
  if (dtf) add(dtf, dtfl, (size_t)n * e.F);
}

// ---------------------------------------------------------------- the distogram head
// logits = scale (h[i, j] + h[j, i]), h = pair W + b (scale 1/2 under mlpDistogram)
// (chai-1's MLP distogram: h = half(gelu(hidden(LN(pair)) + b)))
struct DistogramHead { Linear half, hidden; LayerNorm ln; bool mlp = false; int bins = 64, C = 0, Hd = 0; real scale = 1; };
inline void forEachParam(DistogramHead& d, const std::function<bool(const std::string&)>& has,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string D = "trunk.distogram.";
  d.mlp = has(D + "hidden");
  int in = d.C;
  if (d.mlp) {
    d.ln.C = d.C; f(D + "inputLayerNormScale", d.ln.g, d.C); f(D + "inputLayerNormOffset", d.ln.b, d.C);
    d.hidden.K = d.C; d.hidden.N = d.Hd; f(D + "hidden", d.hidden.w, (size_t)d.C * d.Hd); f(D + "hiddenBias", d.hidden.b, d.Hd);
    in = d.Hd;
  }
  d.half.K = in; d.half.N = d.bins; d.half.hasBias = has(D + "halfLogitsBias");
  f(D + "halfLogits", d.half.w, (size_t)in * d.bins);
  if (d.half.hasBias) f(D + "halfLogitsBias", d.half.b, d.bins);
}
__global__ void symScaleK(const real* h, real* out, int n, int B, real s) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * B) return;
  int c = t % B; size_t ij = t / B; int i = ij / n, j = ij % n;
  out[t] = s * (h[t] + h[((size_t)j * n + i) * B + c]);
}
__global__ void symScaleV4K(const float4* __restrict__ h, float4* __restrict__ out, int n, int B4, float s) {
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= (size_t)n * n * B4) return;
  const int c4 = (int)(t4 % B4); const size_t ij = t4 / B4; const int i = (int)(ij / n), j = (int)(ij % n);
  const float4 u = h[t4], v = h[((size_t)j * n + i) * B4 + c4];
  out[t4] = make_float4(s * (u.x + v.x), s * (u.y + v.y), s * (u.z + v.z), s * (u.w + v.w));
}
inline void symScale(const real* h, real* out, int n, int B, real s) {
  const size_t nn = (size_t)n * n;
  if (!nn || !B) return;
  if (sizeof(real) == 4 && B % 4 == 0 && !(((uintptr_t)h | (uintptr_t)out) & 15)) {
    const int B4 = B / 4;
    symScaleV4K<<<blocks(nn * B4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(h), reinterpret_cast<float4*>(out), n, B4, (float)s);
    return;
  }
  symScaleK<<<blocks(nn * B), 256, 0, STREAM>>>(h, out, n, B, s);
}
#ifndef GRAD_F64
__global__ void symScaleToBfK(const float* __restrict__ h, bf* __restrict__ out, int n, int B, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * B) return;
  const int c = (int)(t % B); const size_t ij = t / B; const int i = (int)(ij / n), j = (int)(ij % n);
  out[t] = __float2bfloat16(s * (h[t] + h[((size_t)j * n + i) * B + c]));
}
__global__ void symScaleToBfV4K(const float4* __restrict__ h, __nv_bfloat162* __restrict__ out2, int n, int B4, float s) {
  const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t4 >= (size_t)n * n * B4) return;
  const int c4 = (int)(t4 % B4); const size_t ij = t4 / B4; const int i = (int)(ij / n), j = (int)(ij % n);
  const float4 u = h[t4], v = h[((size_t)j * n + i) * B4 + c4];
  out2[2 * t4] = __floats2bfloat162_rn(s * (u.x + v.x), s * (u.y + v.y));
  out2[2 * t4 + 1] = __floats2bfloat162_rn(s * (u.z + v.z), s * (u.w + v.w));
}
inline void symScaleToBf(const float* h, bf* out, int n, int B, float s) {
  const size_t nn = (size_t)n * n;
  if (!nn || !B) return;
  if (B % 4 == 0 && !((uintptr_t)h & 15) && !((uintptr_t)out & 3)) {
    const int B4 = B / 4;
    symScaleToBfV4K<<<blocks(nn * B4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(h),
                                                         reinterpret_cast<__nv_bfloat162*>(out), n, B4, s);
    return;
  }
  symScaleToBfK<<<blocks(nn * B), 256, 0, STREAM>>>(h, out, n, B, s);
}
__global__ void geluToBfK(bf* __restrict__ y, const float* __restrict__ x, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) { const float v = x[t]; y[t] = __float2bfloat16(0.5f * v * (1.f + erff(v * 0.70710678118654752f))); }
}
__global__ void geluBwdToBfK(const float* __restrict__ d, const float* __restrict__ x, bf* __restrict__ out, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const float v = x[t];
  out[t] = __float2bfloat16(d[t] * (0.5f * (1.f + erff(v * 0.70710678118654752f)) + v * expf(-0.5f * v * v) * 0.3989422804014327f));
}
#endif
inline real* distogramForward(DistogramHead& d, const real* pair, int n, real* logits) {
  const size_t nn = (size_t)n * n;
  real* h = ARENA.get(nn * d.bins);
#ifndef GRAD_F64
  if (BF16) {
    if (d.mlp) {
      Scratch sc;
      bf *xn = bfGet(nn * d.C), *a = bfGet(nn * d.Hd);
      real* pre = ARENA.get(nn * d.Hd);
      lnForward(d.ln, pair, xn, nn); linearFwdBf(d.hidden, xn, pre, nn);
      geluToBfK<<<blocks(nn * d.Hd), 256, 0, STREAM>>>(a, pre, nn * d.Hd);
      linearFwdBf(d.half, a, h, nn);
    } else {
      Scratch sc;
      linearFwdBf(d.half, toBf(pair, nn * d.C), h, nn);
    }
    symScale(h, logits, n, d.bins, d.scale);
    return h;
  }
#endif
  if (d.mlp) {
    Scratch sc;
    real *xn = ARENA.get(nn * d.C), *pre = ARENA.get(nn * d.Hd), *a = ARENA.get(nn * d.Hd);
    lnForward(d.ln, pair, xn, nn); d.hidden.forward(xn, pre, nn);
    geluK<<<blocks(nn * d.Hd), 256, 0, STREAM>>>(a, pre, nn * d.Hd);
    d.half.forward(a, h, nn);
  } else d.half.forward(pair, h, nn);
  symScale(h, logits, n, d.bins, d.scale);
  return h;
}
inline void distogramBackward(DistogramHead& d, const real* pair, int n, const real* dlogits, real* dpair) {
  Scratch scratch;
  const size_t nn = (size_t)n * n;
#ifndef GRAD_F64
  if (BF16) {
    if (!d.mlp) {
      if (!d.half.w.g && !(d.half.hasBias && d.half.b.g) && !dpair) return;
      bf* dh = bfGet(nn * d.bins);
      symScaleToBf(dlogits, dh, n, d.bins, d.scale);
      linearBwdBf(d.half, d.half.w.g ? toBf(pair, nn * d.C) : nullptr, dh, dpair, nn, true);
      return;
    }
    const bool needLn = dpair || d.ln.g.g || d.ln.b.g;
    if (!needLn && !d.hidden.w.g && !d.hidden.b.g && !d.half.w.g && !(d.half.hasBias && d.half.b.g)) return;
    bf* dh = bfGet(nn * d.bins);
    symScaleToBf(dlogits, dh, n, d.bins, d.scale);
    bf *xn = bfGet(nn * d.C), *a = bfGet(nn * d.Hd);
    real* pre = ARENA.get(nn * d.Hd);
    LnSave ls = lnForward(d.ln, pair, xn, nn); linearFwdBf(d.hidden, xn, pre, nn);
    geluToBfK<<<blocks(nn * d.Hd), 256, 0, STREAM>>>(a, pre, nn * d.Hd);
    real* da = ARENA.get(nn * d.Hd); linearBwdBf(d.half, a, dh, da, nn);
    bf* dpre = bfGet(nn * d.Hd); geluBwdToBfK<<<blocks(nn * d.Hd), 256, 0, STREAM>>>(da, pre, dpre, nn * d.Hd);
    if (needLn) {
      bf* dxn = bfGet(nn * d.C); linearBwdBf(d.hidden, xn, dpre, dxn, nn);
      if (dpair) lnBackward(d.ln, ls, dxn, dpair, nn, true);
      else { real* t = ARENA.get(nn * d.C); lnBackward(d.ln, ls, dxn, t, nn, false); }
    } else linearBwdBf<float>(d.hidden, xn, dpre, nullptr, nn);
    return;
  }
#endif
  real* dh = ARENA.get(nn * d.bins);
  symScale(dlogits, dh, n, d.bins, d.scale);
  if (!d.mlp) { d.half.backward(pair, dh, dpair, nn, true); return; }
  const bool needLn = dpair || d.ln.g.g || d.ln.b.g;
  real *xn = ARENA.get(nn * d.C), *pre = ARENA.get(nn * d.Hd), *a = ARENA.get(nn * d.Hd);
  LnSave ls = lnForward(d.ln, pair, xn, nn); d.hidden.forward(xn, pre, nn);
  geluK<<<blocks(nn * d.Hd), 256, 0, STREAM>>>(a, pre, nn * d.Hd);
  real* da = ARENA.get(nn * d.Hd); d.half.backward(a, dh, da, nn);
  geluBwdK<<<blocks(nn * d.Hd), 256, 0, STREAM>>>(da, pre, nn * d.Hd);
  if (needLn) {
    real* dxn = ARENA.get(nn * d.C); d.hidden.backward(xn, da, dxn, nn);
    if (dpair) lnBackward(d.ln, ls, dxn, dpair, nn, true);
    else { real* t = ARENA.get(nn * d.C); lnBackward(d.ln, ls, dxn, t, nn, false); }
  } else d.hidden.backward(xn, da, nullptr, nn);
}

}  // namespace af3
}  // namespace grad
