#pragma once
#include "nucleo_cdist.cuh"

// ---------------------------------------------------------------- nucleo1's RnaTemplateEmbedder
// Nucleo's template embedder (nucleo/model/modules/rna_template.py, empty_returns_zero): for each slot of C1'
// distances and open bins:
//   act = sRow(target_feat)[i] + sCol(target_feat)[j] + z + distance * linearDRaw + linearD[bin]
// Two pair-track blocks and a LayerNorm transform each slot. Project the
// mean over the supplied slots directly into the pair. Read the job's own
// inputs on each pass, including when a resident server reuses the buffer.
template <class PT>
__global__ void rnaTemplateActK(float* act, const float* pair, const float* row, const float* col, const float* dist, const float* bin,
                                const float* linearD, const float* linearDRaw, int n, int C, int bins) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / n), j = (int)(ij % n), b = (int)bin[ij];
  float v = row[(size_t)i * C + c] + col[(size_t)j * C + c] + pairLd<PT>(pair, t) + dist[ij] * linearDRaw[c];
  if (b > 0 && b <= bins) { v += linearD[(size_t)(b - 1) * C + c]; }
  act[t] = v;
}
template <class T>
void rnaTemplateEmbedding(Trunk& t) {
  const std::string P = "trunk.rnaTemplate.";
  const double count = M.meta("batch.rnaTemplates");
  if (count == 0) return;
  if (!M.flag("trunk.dialect.rnaPtm") || !(count >= 1 && count <= 4) || count != (int)count) {
    fprintf(stderr, "RNA template features require nucleo1 and one to four slots\n"); lfExit(1);
  }
  const int slots = (int)count;
  if (!M.has(P + "channels")) {
    fprintf(stderr, "this nucleo1 bundle has no RNA template weights; convert the checkpoint with --conditioning or omit templates\n"); lfExit(1);
  }
  if (sharded(t)) { fprintf(stderr, "Nucleo's RNA templates have no several-GPU form\n"); lfExit(1); }
  const int n = t.n, C = t.C; const size_t pairs = (size_t)n * n, elems = pairs * C;
  const int bins = (int)M.meta(P + "bins"), nb = (int)M.meta(P + "blockCount");
  if (C != 128 || bins != 39 || nb != 2 || (int)M.meta(P + "channels") != C ||
      lenW(P + "sRow") != (size_t)t.F * C || lenW(P + "sCol") != (size_t)t.F * C ||
      lenW(P + "linearD") != (size_t)bins * C || lenW(P + "linearDRaw") != (size_t)C) {
    fprintf(stderr, "the RNA template embedder is not %d -> %d channels over %d bins\n", t.F, C, bins); lfExit(1);
  }
  const bool tight = shortPair(pairs, C);
  float* rc = scratch<float>("nucleo.trc", 2 * (size_t)n * C); float* row = rc, *col = rc + (size_t)n * C;
  linear<float, float>(t.targetFeat, row, n, t.F, C, P + "sRow");
  linear<float, float>(t.targetFeat, col, n, t.F, C, P + "sCol");
  float* act = scratch<float>("nucleo.tact", elems);
  float* summed = slots == 1 ? act : scratch<float>("nucleo.tsum", elems);
  if (slots != 1) CK(cudaMemsetAsync(summed, 0, elems * 4, STREAM));
  for (int k = 0; k < slots; ++k) {
    const std::string S = "batch.rnaTemplate." + std::to_string(k);
    if (!M.has(S + ".coords") || !M.has(S + ".mask") || M.len(S + ".coords") != (size_t)n * 3 || M.len(S + ".mask") != (size_t)n) {
      fprintf(stderr, "%s: missing or mismatched coordinates/mask (expected %d tokens)\n", S.c_str(), n); lfExit(1);
    }
    float* rows = scratch<float>("nucleo.trows", 10 * (size_t)n);
    float* dist = scratch<float>("nucleo.tgeom", 2 * pairs); float* bin = dist + pairs;
    CB(nucleo::templateGeometry(H, STREAM, Fdev(S + ".coords"), Fdev(S + ".mask"), n, bins, rows, dist, bin));
    CK(cudaGetLastError());
    WITH_PT(t.p16, rnaTemplateActK<PT><<<blocks(elems), 256, 0, STREAM>>>(act, t.pair, row, col, dist, bin,
                                                                        W(P + "linearD"), W(P + "linearDRaw"), n, C, bins));
    for (int b = 0; b < nb; ++b) {
      const std::string B = P + "blocks." + std::to_string(b);
      const int factor = (int)(lenW(B + ".pairTransition.transition1") / ((size_t)C * C * 2));
      struct Restore { bool was; ~Restore() { TIGHT_STACK = was; } } restore{TIGHT_STACK};
      TIGHT_STACK = tight;
      pairUpdates<T>(act, t.pairMask, n, C, B, t.swap, t.divide, factor, tight);
    }
    layerNorm2<float, float>(act, act, pairs, C, P + "outputLayerNormScale", P + "outputLayerNormOffset");
    if (slots != 1) addScaledK<<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(summed, act, 1.f, elems);
  }
  if (slots != 1) scaleK<<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(summed, 1.f / slots, elems);
  linearIntoPair<float>(summed, t.pair, t.p16, 0, pairs, C, C, P + "outputLinear");
  if (tight) releaseScratch({ "nucleo.t", "tri.", "trib.", "grid.", "tr.", "p16." });
}
