// The AlphaFold 3 lineage's layers for training, forward with saves and backward into every parameter, under the
// CUDA port's own weight names (cpp/featurise/af3_weights.h's walk: the bundle read as published). The
// specification is cpu/af3/ (trunk/pairformer.js and its neighbours); the CUDA port, held to af3-any-model's oracles,
// is what the forward is compared with (test_af3.cu).
//
//   pairformer block:  pair += triMul(out); pair += triMul(in); pair += grid(row); pair += grid(column);
//                      pair += transition; single += singleAttention(single, pairLogits(pair)); single += transition
//
// Dialects carried here (shared/af3/dialect.js): swapTransposedBias (the column direction's pair bias transposed:
// openfold3, opendde, boltz2, protenix2), triangleMulDivideByLength (rosettafold3), the grid attention's gate and
// output biases (rosettafold3: present when the bundle has them), and an extra pair-logit bias broadcast over heads
// (OpenDDE's refiner).
#pragma once
#include "pair.cuh"

namespace grad {
namespace af3 {

struct Dialect {
  bool swapTransposedBias = false, divideByLength = false;
};
// Boltz-2's bond-type embedding row from the featuriser's bond code (af3/src/trunk.cuh's boltzBondType)
__device__ inline int bondTypeRow(int code) { return code > 0 && code < 6 ? code + 1 : 0; }

// AF3's gated transition: LN, transition1 [C, 2F] -> swish(first half) * second half, transition2 [F, C]; no biases
struct GatedTransition {
  LayerNorm ln;
  Linear t1, t2;
  int C = 0, F = 0;
  // chunkElems > 0: rows taken a chunk at a time (chunkElems / 2F rows: the hidden layer's elements a chunk) and nothing
  // saved but the input, which the backward recomputes each chunk's hidden layer from - OpenFold3's
  // transition_ckpt_chunk_size. The input must outlive the backward (a block's saved residual stream does).
  size_t chunkElems = 0;
};
struct GtSave { LnSave ln; real *xn, *h; size_t rows; void *xb = nullptr, *hb = nullptr, *gb = nullptr; const real* x = nullptr; bool bf = false; bool fused80 = false; };   // (gb: swish(h1) h2, kept; x: the chunked form's input, bf its precision)
inline size_t gtChunkRows(const GatedTransition& t, size_t rows) {
  return t.chunkElems ? std::max<size_t>(1, std::min(rows, t.chunkElems / (2 * (size_t)t.F))) : rows;
}
// the chunked forward: each chunk's LN, hidden layer and output, its scratch returned before the next
inline GtSave gtForwardChunked(const GatedTransition& t, const real* x, real* out, size_t rows, real beta) {
  GtSave s; s.rows = rows; s.x = x;
#ifndef GRAD_F64
  s.bf = BF16;
#endif
  const size_t R = gtChunkRows(t, rows);
  for (size_t r0 = 0; r0 < rows; r0 += R) {
    Scratch scratch;
    const size_t r = std::min(R, rows - r0);
#ifndef GRAD_F64
    if (BF16) {
      bf* xb = bfGet(r * t.C); lnForward(t.ln, x + r0 * t.C, xb, r);
      bf* hb = bfGet(r * 2 * t.F); linearFwdBf(t.t1, xb, hb, r);
      bf* g = bfGet(r * t.F); swigluBf(hb, g, r, t.F);
      linearFwdBf(t.t2, g, out + r0 * t.C, r, beta);
      continue;
    }
#endif
    real* xn = ARENA.get(r * t.C); lnForward(t.ln, x + r0 * t.C, xn, r);
    real* h = ARENA.get(r * 2 * t.F); t.t1.forward(xn, h, r);
    real* g = ARENA.get(r * t.F); swigluK<<<blocks(r * t.F), 256, 0, STREAM>>>(h, g, r, t.F);
    t.t2.forward(g, out + r0 * t.C, r, beta);
  }
  return s;
}
// ...and its backward, a chunk at a time: the chunk's forward again, then its backward (rows are independent, so dout
// and dx may be one buffer: a chunk reads its rows of dout before it adds into its rows of dx)
template <class PD>
inline void gtBackwardChunked(GatedTransition& t, const GtSave& s, const PD* dout, PD* dx) {
  const size_t rows = s.rows, R = gtChunkRows(t, rows);
  for (size_t r0 = 0; r0 < rows; r0 += R) {
    Scratch scratch;
    const size_t r = std::min(R, rows - r0);
    const real* x = s.x + r0 * t.C;
#ifndef GRAD_F64
    if (s.bf || sizeof(PD) == 2) {
      bf* xb = bfGet(r * t.C); LnSave ls = lnForward(t.ln, x, xb, r);
      bf* hb = bfGet(r * 2 * t.F); linearFwdBf(t.t1, xb, hb, r);
      bf* g = bfGet(r * t.F); swigluBf(hb, g, r, t.F);
      const bf* db;
      if constexpr (sizeof(PD) == 2) db = dout + r0 * t.C; else db = toBf(dout + r0 * t.C, r * t.C);
      bf* dg = bfGet(r * t.F); linearBwdBf(t.t2, g, db, dg, r);
      bf* dh = bfGet(r * 2 * t.F); swigluBwdBf(hb, dg, dh, r, t.F);
      bf* dxn = bfGet(r * t.C); linearBwdBf(t.t1, xb, dh, dxn, r);
      lnBackward(t.ln, ls, dxn, dx + r0 * t.C, r, true);
      continue;
    }
#endif
    if constexpr (sizeof(PD) != 2) {
      real* xn = ARENA.get(r * t.C); LnSave ls = lnForward(t.ln, x, xn, r);
      real* h = ARENA.get(r * 2 * t.F); t.t1.forward(xn, h, r);
      real* g = ARENA.get(r * t.F); swigluK<<<blocks(r * t.F), 256, 0, STREAM>>>(h, g, r, t.F);
      real* dg = ARENA.get(r * t.F); t.t2.backward(g, dout + r0 * t.C, dg, r);
      real* dh = ARENA.get(r * 2 * t.F); swigluBwdK<<<blocks(r * t.F), 256, 0, STREAM>>>(h, dg, dh, r, t.F);
      real* dxn = ARENA.get(r * t.C); t.t1.backward(xn, dh, dxn, r);
      lnBackward(t.ln, ls, dxn, dx + r0 * t.C, r, true);
    }
  }
}
// BF16: the normalised input and the hidden layer kept in bf16, every GEMM on bf16 operands
#ifndef GRAD_F64
inline GtSave gtForwardBf(const GatedTransition& t, const real* x, real* out, size_t rows, real beta, const real* residIn = nullptr) {
  GtSave s; s.rows = rows;
#if LF_GRAD_FUSE80
  if (t.C == 128 && t.F > 0 && t.F % 32 == 0 && !t.t1.hasBias && !t.t2.hasBias && !t.t1.trans && !t.t2.trans &&
      !t.ln.saveBf && rows >= 1024 && !((uintptr_t)x & 15) && !((uintptr_t)out & 15) &&
      (!residIn || !((uintptr_t)residIn & 15)) && (!t.ln.g.w || !((uintptr_t)t.ln.g.w & 15)) &&
      (!t.ln.b.w || !((uintptr_t)t.ln.b.w & 15)) && fuse80::readyGt80(STREAM)) {
    s.fused80 = true;
    bf* xb = bfGet(rows * t.C);
    s.ln = {x, ARENA.get(rows), ARENA.get(rows), nullptr};
    s.xb = xb; s.hb = nullptr; s.gb = nullptr;
    Scratch sc;
    bf* W1 = toBf(t.t1.w.w, (size_t)t.C * 2 * t.F);
    bf* W2 = toBf(t.t2.w.w, (size_t)t.F * t.C);
    fuse80::FUSE80_SEEN |= fuse80::SEEN_GT_FWD;
    fuse80::GtFwd80Params p{x, t.ln.g.w, t.ln.b.w, W1, W2, residIn, xb, s.ln.mean, s.ln.rstd, out, rows, t.F, t.ln.eps, beta};
    fuse80::gtFwdFused80K<<<(unsigned)((rows + 63) / 64), 256, fuse80::gtFwd80Smem(), STREAM>>>(p);
    return s;
  }
#endif
  bf* xb = bfGet(rows * t.C);
  s.ln = lnForward(t.ln, x, xb, rows);
  bf* hb = bfGet(rows * 2 * t.F);
  linearFwdBf(t.t1, xb, hb, rows);
  s.xb = xb; s.hb = hb;
  bf* g = bfGet(rows * t.F);   // (kept for t2's weight gradient: recomputing it was 0.25 ms of AF3's backward)
  swigluBf(hb, g, rows, t.F);
  s.gb = g;
  // residIn overrides beta * out, including on the unfused path.
#if LF_GRAD_GEMM80
  if (residIn && !t.t2.hasBias) {
    linearFwdBfAdd(t.t2, g, residIn, out, rows);
    return s;
  }
#endif
  if (residIn) {
    GK(cudaMemcpyAsync(out, residIn, rows * t.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    linearFwdBf(t.t2, g, out, rows, 1.f);
  } else {
    linearFwdBf(t.t2, g, out, rows, beta);
  }
  return s;
}
// (PD: the running gradient's type - real, or bf16 where BF16 mode keeps the pair track's gradient so)
template <class PD>
inline void gtBackwardBf(GatedTransition& t, const GtSave& s, const PD* dout, PD* dx) {
  Scratch scratch;
  const size_t rows = s.rows;
  const bf *xb = static_cast<const bf*>(s.xb), *hb = static_cast<const bf*>(s.hb);
  const bf* g = static_cast<const bf*>(s.gb);
  const bf* db;
  if constexpr (sizeof(PD) == 2) db = dout; else db = toBf(dout, rows * t.C);
#if LF_GRAD_FUSE80
  if (s.fused80) {
    // gtBwdChunk80K reads db with 16-byte cp.async.cg; stage misaligned BF16 dout into an aligned buffer.
    if constexpr (sizeof(PD) == 2) {
      if ((uintptr_t)db & 15) {
        bf* dbAligned = bfGet(rows * t.C);
        GK(cudaMemcpyAsync(dbAligned, db, rows * t.C * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
        db = dbAligned;
      }
    }
    bf* W1 = toBf(t.t1.w.w, (size_t)t.C * 2 * t.F);
    bf* W2 = toBf(t.t2.w.w, (size_t)t.F * t.C);
    // Balanced chunking within gridBwd scratch envelope (<=196K rows for F=512: 3ch at N=768, 6ch at N=1024;
    // gC + dbCopy packs into <=256 MiB chunk -> 0 MiB added to Peak Arena and lower ARENA.held()!).
    const size_t maxRByMem = (size_t)196608 * 512 / (size_t)t.F;
    const size_t maxR = std::max<size_t>(64, std::min(maxRByMem, std::max<size_t>(131072, (rows * 5) / 9)));
    const size_t nChunks = (rows + maxR - 1) / maxR;
    const size_t R = std::min(rows, (((rows + nChunks - 1) / nChunks + 63) / 64) * 64);
    const size_t rcMax = std::min(R, rows);
    const bool needDbCopy = t.t2.w.g && (static_cast<const void*>(db) == static_cast<const void*>(dx));
    bf* gC     = t.t2.w.g ? bfGet(rcMax * t.F) : nullptr;
    bf* dbCopy = needDbCopy ? bfGet(rcMax * t.C) : nullptr;
    bf* dhC    = t.t1.w.g ? bfGet(rcMax * 2 * t.F) : nullptr;
    const FixedSum fg(t.ln.g.g, (size_t)t.ln.C), fb(t.ln.b.g, (size_t)t.ln.C);
    (void)fuse80::readyGt80(STREAM);
    for (size_t r0 = 0; r0 < rows; r0 += R) {
      const size_t r = std::min(R, rows - r0);
      if constexpr (sizeof(PD) == 2) {
        fuse80::FUSE80_SEEN |= fuse80::SEEN_GT_BWD_BF;
        fuse80::GtBwd80Params<__nv_bfloat16> p{
            xb + r0 * t.C, db + r0 * t.C, W1, W2, s.ln.x + r0 * t.C, s.ln.mean + r0, s.ln.rstd + r0, t.ln.g.w,
            dx + r0 * t.C, t.ln.g.g, t.ln.b.g, fg.fx(), fb.fx(), dbCopy, gC, dhC, r, t.F};
        fuse80::gtBwdChunk80K<__nv_bfloat16><<<(unsigned)((r + 63) / 64), 256, fuse80::gtBwd80Smem(), STREAM>>>(p);
      } else {
        fuse80::FUSE80_SEEN |= fuse80::SEEN_GT_BWD_F32;
        fuse80::GtBwd80Params<float> p{
            xb + r0 * t.C, db + r0 * t.C, W1, W2, s.ln.x + r0 * t.C, s.ln.mean + r0, s.ln.rstd + r0, t.ln.g.w,
            dx + r0 * t.C, t.ln.g.g, t.ln.b.g, fg.fx(), fb.fx(), dbCopy, gC, dhC, r, t.F};
        fuse80::gtBwdChunk80K<float><<<(unsigned)((r + 63) / 64), 256, fuse80::gtBwd80Smem(), STREAM>>>(p);
      }
      if (t.t2.w.g) mmATBf(gC, dbCopy ? dbCopy : (db + r0 * t.C), t.t2.w.g, (int)r, t.F, t.C, 1.f);
      if (t.t1.w.g) mmATBf(xb + r0 * t.C, dhC, t.t1.w.g, (int)r, t.C, 2 * t.F, 1.f);
    }
    fg.finish(); fb.finish();
    return;
  }
#endif
  bf* dg = bfGet(rows * t.F);
  linearBwdBf(t.t2, g, db, dg, rows);
  bf* dh = bfGet(rows * 2 * t.F);
  swigluBwdBf(hb, dg, dh, rows, t.F);
  bf* dxn = bfGet(rows * t.C);   // (only the LayerNorm's backward reads it)
  linearBwdBf(t.t1, xb, dh, dxn, rows);
  lnBackward(t.ln, s.ln, dxn, dx, rows, true);
}
#endif
inline GtSave gtForward(const GatedTransition& t, const real* x, real* out, size_t rows, real beta = 0) {
  if (gtChunkRows(t, rows) < rows) return gtForwardChunked(t, x, out, rows, beta);
#ifndef GRAD_F64
  if (BF16) return gtForwardBf(t, x, out, rows, beta);
#endif
  GtSave s; s.rows = rows;
  s.xn = ARENA.get(rows * t.C);
  s.ln = lnForward(t.ln, x, s.xn, rows);
  s.h = ARENA.get(rows * 2 * t.F);
  t.t1.forward(s.xn, s.h, rows);
  Scratch scratch;
  real* g = ARENA.get(rows * t.F);
  swigluK<<<blocks(rows * t.F), 256, 0, STREAM>>>(s.h, g, rows, t.F);
  t.t2.forward(g, out, rows, beta);
  return s;
}
// dout -> dx (added)
#ifndef GRAD_F64
inline void gtBackward(GatedTransition& t, const GtSave& s, const bf* dout, bf* dx) { if (s.x) gtBackwardChunked(t, s, dout, dx); else gtBackwardBf(t, s, dout, dx); }
#endif
inline void gtBackward(GatedTransition& t, const GtSave& s, const real* dout, real* dx) {
  if (s.x) { gtBackwardChunked(t, s, dout, dx); return; }
#ifndef GRAD_F64
  if (s.xb) { gtBackwardBf(t, s, dout, dx); return; }
#endif
  Scratch scratch;
  size_t rows = s.rows;
  real* g = ARENA.get(rows * t.F);
  swigluK<<<blocks(rows * t.F), 256, 0, STREAM>>>(s.h, g, rows, t.F);
  real* dg = ARENA.get(rows * t.F);
  t.t2.backward(g, dout, dg, rows);
  real* dh = ARENA.get(rows * 2 * t.F);
  swigluBwdK<<<blocks(rows * t.F), 256, 0, STREAM>>>(s.h, dg, dh, rows, t.F);
  real* dxn = ARENA.get(rows * t.C);
  t.t1.backward(s.xn, dh, dxn, rows);
  lnBackward(t.ln, s.ln, dxn, dx, rows, true);
}

__global__ void addConstK(real* x, real a, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] += a;
}

// ---------------------------------------------------------------- grid ("triangle") self-attention
struct GridAttn {
  LayerNorm ln;
  Linear bias, q, k, v, gate, out;     // bias [C, H]; q, k, gate transposed [HD, C]; v [C, HD]; out [HD, C]
  int C = 0, H = 0, D = 0;
  bool transpose = false;
  bool untransposedResidual = false;   // chai-1's parallel block: the column pass's update added as it comes out
};
struct GridSave { LnSave ln; real *xn, *act, *nb, *qkvg, *o; int n; real* lse = nullptr; bool bf = false; real* W = nullptr; void* og = nullptr; };   // (bf: xn, act, qkvg [nn, 4 HD] and W [C, 4 HD] in bf16)
// rawBias [nn, H] -> nb [H, nn], the column direction's source transposed when swap
__global__ void gridBiasK(const real* raw, real* nb, int n, int H, bool swap, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t nn = (size_t)n * n;
  if (t >= nn * H) return;
  int h = t / nn; size_t ij = t % nn;
  size_t i = ij / n, j = ij % n, src = swap ? j * n + i : ij;
  if (back) atomicAdd(const_cast<real*>(&raw[src * H + h]), nb[t]);   // (raw is the gradient here)
  else nb[t] = raw[src * H + h];
}
inline Sdpa gridSdpa(const GridAttn& g, int n, const real* keyMask, const real* nb, real* dnb = nullptr) {
  Sdpa a;
  a.B = n; a.H = g.H; a.Q = n; a.K = n; a.D = g.D; a.scale = 1 / sqrt((real)g.D);
  a.keyMask = keyMask;
  a.bias[0] = Bias{nb, 0, (long long)n * n, n, dnb};
  return a;
}
#ifndef GRAD_F64
// q, k, v, gate's weights packed side by side as one [C, 4 HD] bf16 matrix (each role [HD, C] when its Linear is
// transposed, [C, HD] otherwise); back: dW [C, 4 HD] (float) added into each role's gradient in its own layout
__global__ void packQkvgK(bf* W, float* dW, const float* w0, const float* w1, const float* w2, const float* w3,
                          float* g0, float* g1, float* g2, float* g3, bool t0, bool t1, bool t2, bool t3, int C,
                          int HD, bool back, bool disjoint = false) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)C * 4 * HD) return;
  const int col = (int)(i % (4 * HD)), c = (int)(i / (4 * HD)), r = col / HD, j = col % HD;
  const bool tr = r == 0 ? t0 : r == 1 ? t1 : r == 2 ? t2 : t3;
  const size_t at = tr ? (size_t)j * C + c : (size_t)c * HD + j;
  if (back) {
    float* dst = r == 0 ? g0 : r == 1 ? g1 : r == 2 ? g2 : g3;
#if LF_GRAD_GEMM80
    if (dst) {
      if (disjoint) dst[at] += dW[i];
      else atomicAdd(dst + at, dW[i]);
    }
#else
    if (dst) atomicAdd(dst + at, dW[i]);
#endif
  } else W[i] = __float2bfloat16((r == 0 ? w0 : r == 1 ? w1 : r == 2 ? w2 : w3)[at]);
}
inline void packQkvg(const GridAttn& g, bf* W, float* dW, bool back) {
  const int HD = g.H * g.D;
  const Linear* L[4] = {&g.q, &g.k, &g.v, &g.gate};
  bool disjoint = true;
#if LF_GRAD_GEMM80
  if (back) {
    const uintptr_t bytes = (uintptr_t)g.C * (uintptr_t)HD * sizeof(float);
    const uintptr_t gs[4] = {(uintptr_t)L[0]->w.g, (uintptr_t)L[1]->w.g, (uintptr_t)L[2]->w.g, (uintptr_t)L[3]->w.g};
    for (int a = 0; a < 4 && disjoint; ++a)
      for (int b = a + 1; b < 4 && disjoint; ++b)
        if (gs[a] && gs[b] && !(gs[a] + bytes <= gs[b] || gs[b] + bytes <= gs[a])) disjoint = false;
  }
#endif
  packQkvgK<<<blocks((size_t)g.C * 4 * HD), 256, 0, STREAM>>>(W, dW, L[0]->w.w, L[1]->w.w, L[2]->w.w, L[3]->w.w,
      L[0]->w.g, L[1]->w.g, L[2]->w.g, L[3]->w.g, L[0]->trans, L[1]->trans, L[2]->trans, L[3]->trans, g.C, HD, back, disjoint);
}
#ifdef LF_TEST_GRID_BIAS
inline unsigned gridBiasFwdSeen = 0, gridBiasBwdSeen = 0;   // row bit 0, column bit 1
#endif
// BF16: the normalised pair and q, k, v, gate kept in bf16, the four projections one bf16 GEMM into [nn, 4 HD]
// (bindcraft2's packed Q|K|V|G), the attention reading q, k, v there in place
// (rs: out = rs.in + drop(the update) where rs.in is set, out written whole; else the update added into out)
inline GridSave gridForwardBf(const GridAttn& g, const Dialect& d, const real* pair, const real* mask,
                              const real* maskT, real* out, int n, const Resid& rs = Resid{}) {
  const size_t nn = (size_t)n * n;
  const int HD = g.H * g.D;
  GridSave s; s.n = n; s.bf = true;
  s.nb = ARENA.get(nn * g.H);
  const bool fusedBias = g.C == 128 && (g.H == 4 || g.H == 8) && !g.bias.hasBias && !g.bias.trans;
  bf *xn = nullptr, *act = nullptr;
  if (fusedBias) {
#ifdef LF_TEST_GRID_BIAS
    gridBiasFwdSeen |= 1u << g.transpose;
#endif
    act = bfGet(nn * g.C);
    if (!g.transpose) xn = act;
    s.ln = lnForwardPairBias(g.ln, pair, act, nn, g.bias.w, s.nb, g.H, nullptr,
                             g.transpose && d.swapTransposedBias ? n : 0, false, g.transpose ? n : 0);
  } else {
    xn = bfGet(nn * g.C);
    s.ln = lnForward(g.ln, pair, xn, nn);
    {
      Scratch scratch;
      real* raw = ARENA.get(nn * g.H);
      linearFwdBf(g.bias, xn, raw, nn);
      gridBiasK<<<blocks(nn * g.H), 256, 0, STREAM>>>(raw, s.nb, n, g.H, g.transpose && d.swapTransposedBias, false);
    }
    act = xn;
    if (g.transpose) { act = bfGet(nn * g.C); swap01(xn, act, n, n, g.C); }
  }
  const int P = 4 * HD;
  bf* W = bfGet((size_t)g.C * P);
  packQkvg(g, W, nullptr, false);
  bf* qkvg = bfGet(nn * P);
  mmBf(act, W, qkvg, (int)nn, g.C, P);
  const Linear* roles[4] = {&g.q, &g.k, &g.v, &g.gate};
  for (int r = 0; r < 4; ++r)
    if (roles[r]->hasBias) biasAddLdK<<<blocks(nn * HD), 256, 0, STREAM>>>(qkvg + r * HD, roles[r]->b.w, nn, HD, P);
  bf *q = qkvg, *k = q + HD, *v = k + HD, *gt = v + HD;
  bf* ob = bfGet(nn * HD);   // the attention's output in bf16
  s.o = reinterpret_cast<real*>(ob);
  bf* og = bfGet(nn * HD);   // (kept for the output projection's weight gradient)
  {
    // the gate's sigmoid (over the raw gate, in place) and its product with the output in the attention's epilogue
    // (flash::gridForwardBf), where the shape has that kernel
    const Sdpa sd_ = gridSdpa(g, n, g.transpose ? maskT : mask, s.nb);
    s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q);
    if (!FLASH || !flash::gridForwardBf(sd_, q, P, k, P, v, P, ob, HD, s.lse, gt, P, og, HD, LF_GRAD_TC5_OPT && n >= 256)) {
      gateSigLdBfK<<<blocks(nn * HD), 256, 0, STREAM>>>(gt, nn, HD, P);
      sdpaForwardBf(sd_, q, P, k, P, v, P, ob, HD, s.lse);
      gateMulBfK<<<blocks(nn * HD), 256, 0, STREAM>>>(og, ob, gt, nn, HD, P);
    }
  }
  s.xn = reinterpret_cast<real*>(xn); s.act = reinterpret_cast<real*>(act); s.qkvg = reinterpret_cast<real*>(qkvg);
  s.W = reinterpret_cast<real*>(W);
  s.og = og;
  Scratch scratch;
  if (!g.transpose || g.untransposedResidual) {
    if (!rs.in) { linearFwdBf(g.out, og, out, nn, 1.f); return s; }
#if LF_GRAD_GEMM80
    if (!rs.keep && !g.out.hasBias) {
      linearFwdBfAdd(g.out, og, rs.in, out, nn);
      return s;
    }
    if (g.out.K == 128 && g.out.N == 128 &&
        mm128GridOutResid80(og, g.out.w.w, g.out.trans, g.out.hasBias ? g.out.b.w : nullptr,
                            rs.in, out, rs.keep, n, n, false, rs.perRow, rs.rate)) {
      return s;
    }
#endif
    linearFwdBf(g.out, og, out, nn);
    residAdd(out, rs, out, n, n, g.C);
    return s;
  }
#if LF_GRAD_GEMM80
  if (rs.in && g.out.K == 128 && g.out.N == 128 &&
      mm128GridOutResid80(og, g.out.w.w, g.out.trans, g.out.hasBias ? g.out.b.w : nullptr,
                          rs.in, out, rs.keep, n, n, true, rs.perRow, rs.rate)) {
    return s;
  }
#endif
  real* t = ARENA.get(nn * g.C);
  linearFwdBf(g.out, og, t, nn);
  if (rs.in) swapResid(t, out, rs, n, n, g.C);
  else swap01(t, out, n, n, g.C, true);
  return s;
}
template <class PD>
inline void gridBackwardBf(GridAttn& g, const Dialect& d, const GridSave& s, const real* mask, const real* maskT,
                           const PD* dout, PD* dpair) {
  Scratch scratch;
  const int n = s.n, HD = g.H * g.D;
  const size_t nn = (size_t)n * n;
  const bf *xn = reinterpret_cast<const bf*>(s.xn), *act = reinterpret_cast<const bf*>(s.act),
           *qkvg = reinterpret_cast<const bf*>(s.qkvg);
  const int P = 4 * HD;
  const bf *q = qkvg, *k = q + HD, *v = k + HD, *gt = v + HD, *W = reinterpret_cast<const bf*>(s.W);
  const bf* og = static_cast<const bf*>(s.og);
  const bf* ob = reinterpret_cast<const bf*>(s.o);
#if LF_GRAD_FUSE80
  bf* dqkvg = bfGet(nn * P);
  real* dnb = ARENA.zeros(nn * g.H);
  bool gateSummed = false;
  {
    Scratch scSdpa;
    bf* dO = bfGet(nn * HD);
    real* Di = ARENA.get(nn * g.H);
    {
      Scratch scDog;
      const PD* dy = dout;
      if (g.transpose && !g.untransposedResidual) {
        PD* t = reinterpret_cast<PD*>(sizeof(PD) == 2 ? (real*)bfGet(nn * g.C) : ARENA.get(nn * g.C));
        swap01(dout, t, n, n, g.C); dy = t;
      }
      const bf* dyb;
      if constexpr (sizeof(PD) == 2) dyb = dy; else dyb = toBf(dy, nn * g.C);
      bf* dog = bfGet(nn * HD);
      linearBwdBf(g.out, og, dyb, dog, nn);
      if (g.D > 0 && g.D % 8 == 0 && g.D <= 256 && !((g.D / 8) & (g.D / 8 - 1)) && P % 8 == 0 && 256 % (HD / 8) == 0 &&
          !((uintptr_t)dog & 15) && !((uintptr_t)ob & 15) && !((uintptr_t)gt & 15) &&
          !((uintptr_t)dO & 15) && !((uintptr_t)(dqkvg + 3 * HD) & 15)) {
        gateSummed = true;
        fuse80::FUSE80_SEEN |= fuse80::SEEN_GRID_GATE8;
        const FixedSum fs(g.gate.hasBias ? g.gate.b.g : nullptr, (size_t)HD);
        const size_t gSmem = (g.gate.hasBias && g.gate.b.g) ? (size_t)(256 / (HD / 8)) * HD * sizeof(float) : 0;
        gateBwdLdDiBf8K<<<432, 256, gSmem, STREAM>>>(
            reinterpret_cast<const uint4*>(dog), reinterpret_cast<const uint4*>(ob),
            reinterpret_cast<const uint4*>(gt), reinterpret_cast<uint4*>(dO),
            reinterpret_cast<uint4*>(dqkvg + 3 * HD), Di, nn, g.H, g.D, P, n,
            g.gate.hasBias ? g.gate.b.g : nullptr, fs.fx());
        fs.finish();
      } else {
        gateBwdLdDiBfK<<<blocks(nn * g.H * 32), 256, 0, STREAM>>>(dog, ob, gt, dO, dqkvg + 3 * HD, Di, nn, g.H, g.D, P, n);
      }
    }
    real* dq = ARENA.get(nn * HD);
    sdpaBackwardBf(gridSdpa(g, n, g.transpose ? maskT : mask, s.nb, dnb), q, P, k, P, v, P, dO, HD, dq, HD,
                   dqkvg + HD, P, dqkvg + 2 * HD, P, nullptr, HD, s.lse, Di, dqkvg, P);
  }
  const Linear* roles[4] = {&g.q, &g.k, &g.v, &g.gate};
  for (int r = 0; r < 4; ++r)
    if (roles[r]->hasBias && !(r == 3 && gateSummed)) colSumBf(roles[r]->b.g, dqkvg + r * HD, nn, HD, P);
#else
  const PD* dy = dout;
  if (g.transpose && !g.untransposedResidual) {
    PD* t = reinterpret_cast<PD*>(sizeof(PD) == 2 ? (real*)bfGet(nn * g.C) : ARENA.get(nn * g.C));
    swap01(dout, t, n, n, g.C); dy = t;
  }
  const bf* dyb;
  if constexpr (sizeof(PD) == 2) dyb = dy; else dyb = toBf(dy, nn * g.C);
  bf* dog = bfGet(nn * HD);
  linearBwdBf(g.out, og, dyb, dog, nn);
  // d q, k, v, gate straight into one bf16 [nn, 4 HD]: dq through float (its atomics'), dk, dv from the attention,
  // the gate's from its backward, which also forms the softmax backward's row term
  bf* dqkvg = bfGet(nn * P);
  bf* dO = bfGet(nn * HD);   // (bf16: the attention reads it in place, and its row term is formed here)
  real* Di = ARENA.get(nn * g.H);
  gateBwdLdDiBfK<<<blocks(nn * g.H * 32), 256, 0, STREAM>>>(dog, ob, gt, dO, dqkvg + 3 * HD, Di, nn, g.H, g.D, P, n);
  real* dq = ARENA.get(nn * HD);
  real* dnb = ARENA.zeros(nn * g.H);
  sdpaBackwardBf(gridSdpa(g, n, g.transpose ? maskT : mask, s.nb, dnb), q, P, k, P, v, P, dO, HD, dq, HD,
                 dqkvg + HD, P, dqkvg + 2 * HD, P, nullptr, HD, s.lse, Di, dqkvg, P);
  const Linear* roles[4] = {&g.q, &g.k, &g.v, &g.gate};
  for (int r = 0; r < 4; ++r)
    if (roles[r]->hasBias) colSumBf(roles[r]->b.g, dqkvg + r * HD, nn, HD, P);
#endif
  {
    Scratch sc;
    if (g.q.w.g || g.k.w.g || g.v.w.g || g.gate.w.g) {
      real* dW = ARENA.get((size_t)g.C * P);
      mmATBf(act, dqkvg, dW, (int)nn, g.C, P, 0.f);
      packQkvg(g, nullptr, dW, true);
    }
  }
  // dx in bf16 (its transpose too): the LayerNorm's backward is its only reader
  bf* dact = bfGet(nn * g.C);
  mmBTBf(dqkvg, W, dact, (int)nn, g.C, P);
  if (g.C == 128 && (g.H == 4 || g.H == 8) && !g.bias.hasBias && !g.bias.trans) {
#ifdef LF_TEST_GRID_BIAS
    gridBiasBwdSeen |= 1u << g.transpose;
#endif
    lnBackwardPairBias(g.ln, s.ln, dact, dpair, nn, true, dnb, g.bias.w, g.H,
                       g.transpose && d.swapTransposedBias ? n : 0, g.transpose ? n : 0);
  } else {
    bf* dxn = dact;
    if (g.transpose) { dxn = bfGet(nn * g.C); swap01(dact, dxn, n, n, g.C); }
    real* draw = ARENA.zeros(nn * g.H);
    gridBiasK<<<blocks(nn * g.H), 256, 0, STREAM>>>(draw, dnb, n, g.H, g.transpose && d.swapTransposedBias, true);
    linearBwdBf(g.bias, xn, toBf(draw, nn * g.H), dxn, nn, true);
    lnBackward(g.ln, s.ln, dxn, dpair, nn, true);
  }
}
#endif
// pair [n, n, C] -> out (+= when beta 1), mask / maskT [n, n]
inline GridSave gridForward(const GridAttn& g, const Dialect& d, const real* pair, const real* mask, const real* maskT,
                            real* out, int n, const Resid& rs = Resid{}) {
#ifndef GRAD_F64
  if (BF16) return gridForwardBf(g, d, pair, mask, maskT, out, n, rs);
#endif
  size_t nn = (size_t)n * n;
  const int HD = g.H * g.D;
  GridSave s; s.n = n;
  s.nb = ARENA.get(nn * g.H);
  if (g.C == 128 && (g.H == 4 || g.H == 8) && !g.bias.hasBias && !g.bias.trans) {
    s.act = ARENA.get(nn * g.C);
    s.xn = g.transpose ? nullptr : s.act;
    s.ln = lnForwardPairBias(g.ln, pair, s.act, nn, g.bias.w, s.nb, g.H, nullptr,
                             g.transpose && d.swapTransposedBias ? n : 0, g.transpose ? n : 0);
  } else {
    s.xn = ARENA.get(nn * g.C);
    s.ln = lnForward(g.ln, pair, s.xn, nn);
    {
      Scratch scratch;
      real* raw = ARENA.get(nn * g.H);
      g.bias.forward(s.xn, raw, nn);
      gridBiasK<<<blocks(nn * g.H), 256, 0, STREAM>>>(raw, s.nb, n, g.H, g.transpose && d.swapTransposedBias, false);
    }
    s.act = s.xn;
    if (g.transpose) { s.act = ARENA.get(nn * g.C); swap01(s.xn, s.act, n, n, g.C); }
  }
  s.qkvg = ARENA.get(nn * 4 * HD);
  real *q = s.qkvg, *k = q + nn * HD, *v = k + nn * HD, *gt = v + nn * HD;
  g.q.forward(s.act, q, nn); g.k.forward(s.act, k, nn); g.v.forward(s.act, v, nn); g.gate.forward(s.act, gt, nn);
  sigmoidK<<<blocks(nn * HD), 256, 0, STREAM>>>(gt, nn * HD);
  s.o = ARENA.get(nn * HD);
  { const Sdpa sd_ = gridSdpa(g, n, g.transpose ? maskT : mask, s.nb); s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q); sdpaForward(sd_, q, HD, k, HD, v, HD, s.o, HD, s.lse); }
  Scratch scratch;
  real* og = ARENA.get(nn * HD);
  mulK<<<blocks(nn * HD), 256, 0, STREAM>>>(og, s.o, gt, nn * HD);
  if (!g.transpose || g.untransposedResidual) {
    if (!rs.in) { g.out.forward(og, out, nn, 1); return s; }
    g.out.forward(og, out, nn);
    residAdd(out, rs, out, n, n, g.C);
    return s;
  }
  real* t = ARENA.get(nn * g.C);
  g.out.forward(og, t, nn);
  if (rs.in) swapResid(t, out, rs, n, n, g.C);
  else swap01(t, out, n, n, g.C, true);
  return s;
}
#ifndef GRAD_F64
inline void gridBackward(GridAttn& g, const Dialect& d, const GridSave& s, const real* mask, const real* maskT,
                         const bf* dout, bf* dpair) {
  gridBackwardBf(g, d, s, mask, maskT, dout, dpair);
}
#endif
inline void gridBackward(GridAttn& g, const Dialect& d, const GridSave& s, const real* mask, const real* maskT,
                         const real* dout, real* dpair) {
#ifndef GRAD_F64
  if (s.bf) { gridBackwardBf(g, d, s, mask, maskT, dout, dpair); return; }
#endif
  Scratch scratch;
  const int n = s.n, HD = g.H * g.D;
  size_t nn = (size_t)n * n;
  const real* dy = dout;
  if (g.transpose && !g.untransposedResidual) { real* t = ARENA.get(nn * g.C); swap01(dout, t, n, n, g.C); dy = t; }
  real *q = s.qkvg, *k = q + nn * HD, *v = k + nn * HD, *gt = v + nn * HD;
  real* og = ARENA.get(nn * HD);
  mulK<<<blocks(nn * HD), 256, 0, STREAM>>>(og, s.o, gt, nn * HD);
  real* dog = ARENA.get(nn * HD);
  g.out.backward(og, dy, dog, nn);
  real* dqkvg = ARENA.get(nn * 4 * HD);
  real *dq = dqkvg, *dk = dq + nn * HD, *dv = dk + nn * HD, *dg = dv + nn * HD;
  real* dO = ARENA.get(nn * HD);
  gateBwdK<<<blocks(nn * HD), 256, 0, STREAM>>>(dog, s.o, gt, dO, dg, nn * HD);
  real* dnb = ARENA.zeros(nn * g.H);
  sdpaBackward(gridSdpa(g, n, g.transpose ? maskT : mask, s.nb, dnb), q, HD, k, HD, v, HD, dO, HD, dq, HD, dk, HD, dv, HD, false, false, false, s.o, HD, s.lse);
  real* dact = ARENA.get(nn * g.C);
  g.q.backward(s.act, dq, dact, nn);
  g.k.backward(s.act, dk, dact, nn, true);
  g.v.backward(s.act, dv, dact, nn, true);
  g.gate.backward(s.act, dg, dact, nn, true);
  if (g.C == 128 && (g.H == 4 || g.H == 8) && !g.bias.hasBias && !g.bias.trans) {
    lnBackwardPairBias(g.ln, s.ln, dact, dpair, nn, true, dnb, g.bias.w, g.H,
                       g.transpose && d.swapTransposedBias ? n : 0, g.transpose ? n : 0);
  } else {
    real* dxn = dact;
    if (g.transpose) { dxn = ARENA.get(nn * g.C); swap01(dact, dxn, n, n, g.C); }
    real* draw = ARENA.zeros(nn * g.H);
    gridBiasK<<<blocks(nn * g.H), 256, 0, STREAM>>>(draw, dnb, n, g.H, g.transpose && d.swapTransposedBias, true);
    g.bias.backward(s.xn, draw, dxn, nn, true);
    lnBackward(g.ln, s.ln, dxn, dpair, nn, true);
  }
}

// ---------------------------------------------------------------- the single track's attention, pair-biased
struct SingleAttn {
  LayerNorm ln;
  Linear q, k, v, gate, out;           // all [C, HD] / [HD, C]; q has the block's one bias
  LayerNorm pairLn;                    // singlePairLogitsNorm
  Linear pairProj;                     // singlePairLogitsProjection [Cz, H]
  int C = 0, Cz = 0, H = 0, D = 0;
  real gateConst = 0;                  // chai-1: sigmoid(g + 1), its gating linear's bias a constant
};
struct SingleSave { LnSave ln, pln; real *xn, *pn, *pl, *qkvg, *o; int n; real* lse = nullptr; bool bf = false; real* W = nullptr; void* og = nullptr; };
inline Sdpa singleSdpa(const SingleAttn& a, int n, const real* seqMask, const real* pl, real* dpl = nullptr) {
  Sdpa s;
  s.B = 1; s.H = a.H; s.Q = n; s.K = n; s.D = a.D; s.scale = 1 / sqrt((real)a.D);
  s.keyMask = seqMask;
  s.bias[0] = Bias{pl, 0, (long long)n * n, n, dpl};
  return s;
}
#ifndef GRAD_F64
__global__ void singlePairLogitsFwdK(const bf* __restrict__ raw, const real* __restrict__ extra, real* __restrict__ pl,
                                     size_t nn, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nn * H) return;
  const int h = (int)(t / nn);
  const size_t ij = t % nn;
  pl[t] = __bfloat162float(raw[ij * H + h]) + (extra ? extra[ij] : 0.f);
}
__global__ void singlePairLogitsBwdK(const real* __restrict__ dpl, bf* __restrict__ draw, size_t nn, int H) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nn * H) return;
  const int h = (int)(t % H);
  const size_t ij = t / H;
  draw[t] = __float2bfloat16(dpl[(size_t)h * nn + ij]);
}
#if LF_GRAD_GEMM80
// 32x16 shared-memory tiled transpose for SingleAttn pair logits (H == 16): coalesced bf162/float on both sides.
__global__ void __launch_bounds__(256)
singlePairLogitsFwd16_80K(const bf* __restrict__ raw, const float* __restrict__ extra, float* __restrict__ pl, size_t nn) {
  __shared__ float tile[16][33];
  const size_t r0 = (size_t)blockIdx.x * 32;
  const int tid = threadIdx.x;
  const int row = tid >> 3, h2 = (tid & 7) << 1;
  if (r0 + row < nn) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(raw + (r0 + row) * 16 + h2);
    const float2 f = __bfloat1622float2(v);
    tile[h2][row]     = f.x;
    tile[h2 + 1][row] = f.y;
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5;
  const size_t ij = r0 + lane;
  if (ij < nn) {
    const float ex = extra ? extra[ij] : 0.f;
    pl[(size_t)(warp * 2)     * nn + ij] = tile[warp * 2][lane]     + ex;
    pl[(size_t)(warp * 2 + 1) * nn + ij] = tile[warp * 2 + 1][lane] + ex;
  }
}
__global__ void __launch_bounds__(256)
singlePairLogitsBwd16_80K(const float* __restrict__ dpl, bf* __restrict__ draw, size_t nn) {
  __shared__ float tile[16][33];
  const size_t r0 = (size_t)blockIdx.x * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t ij = r0 + lane;
  if (ij < nn) {
    tile[warp * 2][lane]     = dpl[(size_t)(warp * 2)     * nn + ij];
    tile[warp * 2 + 1][lane] = dpl[(size_t)(warp * 2 + 1) * nn + ij];
  }
  __syncthreads();
  const int row = tid >> 3, h2 = (tid & 7) << 1;
  if (r0 + row < nn) {
    *reinterpret_cast<__nv_bfloat162*>(draw + (r0 + row) * 16 + h2) =
        __floats2bfloat162_rn(tile[h2][row], tile[h2 + 1][row]);
  }
}
#endif
__global__ void gateConstSigLdBfK(bf* g, float c, size_t rows, int C, int ld) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) {
    bf& x = g[(t / C) * ld + t % C];
    x = __float2bfloat16(1.f / (1.f + __expf(-(__bfloat162float(x) + c))));
  }
}
inline SingleSave singleForwardBf(const SingleAttn& a, const real* single, const real* pair, const real* seqMask,
                                  const real* extra, real* out, int n, bool savePairBf = false) {
  const size_t nn = (size_t)n * n;
  const int HD = a.H * a.D, P = 4 * HD;
  SingleSave s; s.n = n; s.bf = true;
  s.pl = ARENA.get(nn * a.H);
  bf* pn = bfGet(nn * a.Cz);
  s.pln = lnForward(a.pairLn, pair, pn, nn, savePairBf || LF_GRAD_GEMM80);
  {
    Scratch scratch;
    bf* raw = bfGet(nn * a.H);
    linearFwdBf(a.pairProj, pn, raw, nn);
#if LF_GRAD_GEMM80
    if (a.H == 16 && !((uintptr_t)raw & 3))
      singlePairLogitsFwd16_80K<<<(unsigned)((nn + 31) / 32), 256, 0, STREAM>>>(raw, extra, s.pl, nn);
    else
#endif
      singlePairLogitsFwdK<<<blocks(nn * a.H), 256, 0, STREAM>>>(raw, extra, s.pl, nn, a.H);
  }
  bf* xn = bfGet((size_t)n * a.C);
  s.ln = lnForward(a.ln, single, xn, n);
  const Linear* roles[4] = {&a.q, &a.k, &a.v, &a.gate};
  bf* W = packLinears(roles, 4, nullptr);   // biases are added in float below
  bf* qkvg = bfGet((size_t)n * P);
  mmBf(xn, W, qkvg, n, a.C, P);
  for (int r = 0; r < 4; ++r)
    if (roles[r]->hasBias) biasAddLdK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(qkvg + r * HD, roles[r]->b.w, n, HD, P);
  bf *q = qkvg, *k = q + HD, *v = k + HD, *gt = v + HD;
  gateConstSigLdBfK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(gt, (float)a.gateConst, n, HD, P);
  bf* ob = bfGet((size_t)n * HD);
  bf* og = bfGet((size_t)n * HD);
  {
    const Sdpa sd_ = singleSdpa(a, n, seqMask, s.pl);
    s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q);
    sdpaForwardBf(sd_, q, P, k, P, v, P, ob, HD, s.lse);
  }
  gateMulBfK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(og, ob, gt, n, HD, P);
  linearFwdBf(a.out, og, out, n, 1.f);
  s.xn = reinterpret_cast<real*>(xn);
  s.pn = reinterpret_cast<real*>(pn);
  s.qkvg = reinterpret_cast<real*>(qkvg);
  s.o = reinterpret_cast<real*>(ob);
  s.W = reinterpret_cast<real*>(W);
  s.og = og;
  return s;
}
template <class PD>
inline void singleBackwardBf(SingleAttn& a, const SingleSave& s, const real* seqMask, const real* dout, real* dsingle,
                             PD* dpair, real* dextra) {
  Scratch scratch;
  const int n = s.n, HD = a.H * a.D, P = 4 * HD;
  const size_t nn = (size_t)n * n;
  const bf *xn = reinterpret_cast<const bf*>(s.xn), *pn = reinterpret_cast<const bf*>(s.pn),
           *qkvg = reinterpret_cast<const bf*>(s.qkvg), *ob = reinterpret_cast<const bf*>(s.o),
           *W = reinterpret_cast<const bf*>(s.W), *og = static_cast<const bf*>(s.og);
  const bf *q = qkvg, *k = q + HD, *v = k + HD, *gt = v + HD;
  const bf* dyb = toBf(dout, (size_t)n * a.C);
  bf* dog = bfGet((size_t)n * HD);
  linearBwdBf(a.out, og, dyb, dog, n);
  bf* dqkvg = bfGet((size_t)n * P);
  bf* dO = bfGet((size_t)n * HD);
  real* Di = ARENA.get((size_t)n * a.H);
  gateBwdLdDiBfK<<<blocks((size_t)n * a.H * 32), 256, 0, STREAM>>>(dog, ob, gt, dO, dqkvg + 3 * HD, Di, n, a.H, a.D, P, n);
  real* dq = ARENA.get((size_t)n * HD);
  real* dpl = ARENA.zeros(nn * a.H);
  sdpaBackwardBf(singleSdpa(a, n, seqMask, s.pl, dpl), q, P, k, P, v, P, dO, HD, dq, HD,
                 dqkvg + HD, P, dqkvg + 2 * HD, P, nullptr, HD, s.lse, Di, dqkvg, P);
  const Linear* roles[4] = {&a.q, &a.k, &a.v, &a.gate};
  for (int r = 0; r < 4; ++r)
    if (roles[r]->hasBias) colSumBf(roles[r]->b.g, dqkvg + r * HD, n, HD, P);
  if (a.q.w.g || a.k.w.g || a.v.w.g || a.gate.w.g) {
    Scratch sc;
    real* dW = ARENA.get((size_t)a.C * P);
    mmATBf(xn, dqkvg, dW, n, a.C, P, 0.f);
    unpackLinearGrads(roles, 4, dW);
  }
  bf* dxn = bfGet((size_t)n * a.C);
  mmBTBf(dqkvg, W, dxn, n, a.C, P);
  lnBackward(a.ln, s.ln, dxn, dsingle, n, true);
  if (dextra) for (int h = 0; h < a.H; ++h) add(dextra, dpl + h * nn, nn);
  bf* draw = bfGet(nn * a.H);
#if LF_GRAD_GEMM80
  if (a.H == 16 && !((uintptr_t)draw & 3))
    singlePairLogitsBwd16_80K<<<(unsigned)((nn + 31) / 32), 256, 0, STREAM>>>(dpl, draw, nn);
  else
#endif
    singlePairLogitsBwdK<<<blocks(nn * a.H), 256, 0, STREAM>>>(dpl, draw, nn, a.H);
  bf* dpn = bfGet(nn * a.Cz);
  linearBwdBf(a.pairProj, pn, draw, dpn, nn);
  lnBackward(a.pairLn, s.pln, dpn, dpair, nn, true);
}
#endif
// single [n, Cs] += attention; pair [n, n, Cz] read for the logits; extra [n, n] (may be null) added to every head
inline SingleSave singleForward(const SingleAttn& a, const real* single, const real* pair, const real* seqMask,
                                const real* extra, real* out, int n, bool savePairBf = false) {
#ifndef GRAD_F64
  if (BF16) return singleForwardBf(a, single, pair, seqMask, extra, out, n, savePairBf);
#endif
  size_t nn = (size_t)n * n;
  const int HD = a.H * a.D;
  SingleSave s; s.n = n;
  s.pl = ARENA.get(nn * a.H);
  s.pn = ARENA.get(nn * a.Cz);
  s.pln = lnForward(a.pairLn, pair, s.pn, nn);
  {
    Scratch scratch;
    real* raw = ARENA.get(nn * a.H);
    a.pairProj.forward(s.pn, raw, nn);
    gridBiasK<<<blocks(nn * a.H), 256, 0, STREAM>>>(raw, s.pl, n, a.H, false, false);
    if (extra) for (int h = 0; h < a.H; ++h) add(s.pl + h * nn, extra, nn);
  }
  s.xn = ARENA.get((size_t)n * a.C);
  s.ln = lnForward(a.ln, single, s.xn, n);
  s.qkvg = ARENA.get((size_t)n * 4 * HD);
  real *q = s.qkvg, *k = q + (size_t)n * HD, *v = k + (size_t)n * HD, *g = v + (size_t)n * HD;
  a.q.forward(s.xn, q, n); a.k.forward(s.xn, k, n); a.v.forward(s.xn, v, n); a.gate.forward(s.xn, g, n);
  if (a.gateConst != 0) addConstK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(g, a.gateConst, (size_t)n * HD);
  sigmoidK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(g, (size_t)n * HD);
  s.o = ARENA.get((size_t)n * HD);
  { const Sdpa sd_ = singleSdpa(a, n, seqMask, s.pl); s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q); sdpaForward(sd_, q, HD, k, HD, v, HD, s.o, HD, s.lse); }
  Scratch scratch;
  real* og = ARENA.get((size_t)n * HD);
  mulK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(og, s.o, g, (size_t)n * HD);
  a.out.forward(og, out, n, 1);
  return s;
}
// dout [n, Cs] -> dsingle (added), dpair (added); dextra [n, n] (added, may be null)
template <class PD>   // (PD: the pair gradient's type)
inline void singleBackward(SingleAttn& a, const SingleSave& s, const real* seqMask, const real* dout, real* dsingle,
                           PD* dpair, real* dextra) {
#ifndef GRAD_F64
  if (s.bf) { singleBackwardBf(a, s, seqMask, dout, dsingle, dpair, dextra); return; }
#endif
  Scratch scratch;
  const int n = s.n, HD = a.H * a.D;
  size_t nn = (size_t)n * n;
  real *q = s.qkvg, *k = q + (size_t)n * HD, *v = k + (size_t)n * HD, *g = v + (size_t)n * HD;
  real* og = ARENA.get((size_t)n * HD);
  mulK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(og, s.o, g, (size_t)n * HD);
  real* dog = ARENA.get((size_t)n * HD);
  a.out.backward(og, dout, dog, n);
  real* dqkvg = ARENA.get((size_t)n * 4 * HD);
  real *dq = dqkvg, *dk = dq + (size_t)n * HD, *dv = dk + (size_t)n * HD, *dg = dv + (size_t)n * HD;
  real* dO = ARENA.get((size_t)n * HD);
  gateBwdK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(dog, s.o, g, dO, dg, (size_t)n * HD);
  real* dpl = ARENA.zeros(nn * a.H);
  sdpaBackward(singleSdpa(a, n, seqMask, s.pl, dpl), q, HD, k, HD, v, HD, dO, HD, dq, HD, dk, HD, dv, HD, false, false, false, s.o, HD, s.lse);
  real* dxn = ARENA.get((size_t)n * a.C);
  a.q.backward(s.xn, dq, dxn, n);
  a.k.backward(s.xn, dk, dxn, n, true);
  a.v.backward(s.xn, dv, dxn, n, true);
  a.gate.backward(s.xn, dg, dxn, n, true);
  lnBackward(a.ln, s.ln, dxn, dsingle, n, true);
  if (dextra) for (int h = 0; h < a.H; ++h) add(dextra, dpl + h * nn, nn);
  real* draw = ARENA.zeros(nn * a.H);
  gridBiasK<<<blocks(nn * a.H), 256, 0, STREAM>>>(draw, dpl, n, a.H, false, true);
  real* dpn = ARENA.get(nn * a.Cz);
  a.pairProj.backward(s.pn, draw, dpn, nn);
  lnBackward(a.pairLn, s.pln, dpn, dpair, nn, true);
}

// ---------------------------------------------------------------- the pairformer block
struct Pairformer {
  TriMul triOut, triIn;
  GridAttn grid1, grid2;
  GatedTransition pairTrans, singleTrans;
  SingleAttn single;
  bool hasSingle = true;              // the template stack and the MSA module's pair half have no single track
  bool hasGrid = true;                // Mol-1's PairMixer blocks carry no triangle attention
  bool parallel = false;              // chai-1: every update reads the block's input, and they are summed
  // training's dropout (OpenFold3's pair_dropout, AF3 Algorithm 17): the two triangle multiplications' and the
  // starting attention's updates rowwise, the ending attention's columnwise, at dropRate (0: off, inference). The
  // masks come from a counter hash of (dropSeed, module, position), so a recomputed forward and the backward regenerate
  // them and none is stored.
  float dropRate = 0;
  unsigned long long dropSeed = 0;
  bool dropLines = false;   // Boltz-2's masks: a draw a row (or column), every channel and position of it alike
};
inline void drop3(real* x, int A, int B, int C, bool perRow, float rate, unsigned long long seed, int module, bool lines = false) {
  if (rate <= 0) return;
  Scratch sc;
  perRow = dropAxis(perRow, lines);
  const unsigned char* keep = dropTable(A, B, C, perRow, rate, dropMix(seed * 8 + module), lines);
  dropK<<<blocks((size_t)A * B * C), 256, 0, STREAM>>>(x, keep, A, B, C, perRow, rate);
}
#ifndef GRAD_F64
inline bf* drop3Bf(const bf* x, int A, int B, int C, bool perRow, float rate, unsigned long long seed, int module, bool lines = false) {
  const size_t n = (size_t)A * B * C;
  bf* y = bfGet(n);
  perRow = dropAxis(perRow, lines);
  const unsigned char* keep = dropTable(A, B, C, perRow, rate, dropMix(seed * 8 + module), lines);   // (in the caller's scratch)
  if (C % 8 == 0 && ((uintptr_t)x | (uintptr_t)y) % 16 == 0)
    dropCopyBf8K<<<blocks(n / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), keep, A, B, C, perRow, rate);
  else dropCopyBfK<<<blocks(n), 256, 0, STREAM>>>(x, y, keep, A, B, C, perRow, rate);
  return y;
}
#endif
struct PairformerSave {
  const real *pair0, *single0;
  real *p1, *p2, *p3, *p4, *pair5, *s1;
  TriMulSave tOut, tIn;
  GridSave g1, g2;
  GtSave pt, st;
  SingleSave sa;
  int n;
};

// every parameter under `pre` (e.g. "trunk.pairformerBlocks.0"), the port's names, sized from the channel counts
inline void forEachParam(Pairformer& b, const std::string& pre, int Cz, int Cs, int Hp, int Dp, int Hs, int Ds,
                         int pairFactor, int singleFactor, bool gridBiases, bool hasSingle,
                         const std::function<void(const std::string&, Param&, size_t)>& f, bool hasGrid = true,
                         bool parallel = false, const std::string& sep = ".") {
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "Scale", l.g, C); f(n + "Offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N, bool trans = false, bool bias = false) {
    l.K = K; l.N = N; l.trans = trans; l.hasBias = bias; l.w.fanIn = K; f(n, l.w, (size_t)K * N);
  };
  b.hasSingle = hasSingle; b.hasGrid = hasGrid; b.parallel = parallel;
  for (auto* t : {&b.triOut, &b.triIn}) {
    std::string n = pre + (t == &b.triOut ? sep + "triangleMultiplicationOutgoing" : sep + "triangleMultiplicationIncoming");
    t->C = Cz; t->I = Cz; t->outgoing = t == &b.triOut; t->interleaved = true;
    ln(n + sep + "leftNormInput", t->lnIn, Cz);
    ln(n + sep + "centerNorm", t->lnCenter, Cz);
    lin(n + sep + "projection", t->proj, Cz, 2 * Cz);
    lin(n + sep + "gate", t->gate, Cz, 2 * Cz);
    lin(n + sep + "outputProjection", t->out, Cz, Cz);
    lin(n + sep + "gatingLinear", t->gating, Cz, Cz);
  }
  for (auto* g : {&b.grid1, &b.grid2}) {
    if (!hasGrid) break;
    std::string n = pre + (g == &b.grid1 ? sep + "pairAttention1" : sep + "pairAttention2");
    g->C = Cz; g->H = Hp; g->D = Dp; g->transpose = g == &b.grid2; g->untransposedResidual = parallel && g == &b.grid2;
    const int HD = Hp * Dp;
    ln(n + sep + "actNorm", g->ln, Cz);
    lin(n + sep + "pairBiasProjection", g->bias, Cz, Hp);
    lin(n + sep + "qProjection", g->q, Cz, HD, true);
    lin(n + sep + "kProjection", g->k, Cz, HD, true);
    lin(n + sep + "vProjection", g->v, Cz, HD);
    lin(n + sep + "gatingQuery", g->gate, Cz, HD, true);
    lin(n + sep + "outputProjection", g->out, HD, Cz);
    if (gridBiases) {
      g->gate.hasBias = true; f(n + sep + "gatingQueryBias", g->gate.b, HD);
      g->out.hasBias = true; f(n + sep + "outputProjectionBias", g->out.b, Cz);
    }
  }
  b.pairTrans.C = Cz; b.pairTrans.F = Cz * pairFactor;
  ln(pre + sep + "pairTransition" + sep + "inputLayerNorm", b.pairTrans.ln, Cz);
  lin(pre + sep + "pairTransition" + sep + "transition1", b.pairTrans.t1, Cz, 2 * Cz * pairFactor);
  lin(pre + sep + "pairTransition" + sep + "transition2", b.pairTrans.t2, Cz * pairFactor, Cz);
  if (!hasSingle) return;
  SingleAttn& a = b.single;
  a.C = Cs; a.Cz = Cz; a.H = Hs; a.D = Ds; a.gateConst = parallel ? 1 : 0;
  const int HD = Hs * Ds;
  ln(pre + sep + "singleAttention" + sep + "layerNorm", a.ln, Cs);
  lin(pre + sep + "singleAttention" + sep + "qProjection", a.q, Cs, HD);
  a.q.hasBias = true; f(pre + sep + "singleAttention" + sep + "qBias", a.q.b, HD);
  lin(pre + sep + "singleAttention" + sep + "kProjection", a.k, Cs, HD);
  lin(pre + sep + "singleAttention" + sep + "vProjection", a.v, Cs, HD);
  lin(pre + sep + "singleAttention" + sep + "gatingQuery", a.gate, Cs, HD);
  lin(pre + sep + "singleAttention" + sep + "outputProjection", a.out, HD, Cs);
  ln(pre + sep + "singlePairLogitsNorm", a.pairLn, Cz);
  lin(pre + sep + "singlePairLogitsProjection", a.pairProj, Cz, Hs);
  b.singleTrans.C = Cs; b.singleTrans.F = Cs * singleFactor;
  ln(pre + sep + "singleTransition" + sep + "inputLayerNorm", b.singleTrans.ln, Cs);
  lin(pre + sep + "singleTransition" + sep + "transition1", b.singleTrans.t1, Cs, 2 * Cs * singleFactor);
  lin(pre + sep + "singleTransition" + sep + "transition2", b.singleTrans.t2, Cs * singleFactor, Cs);
}

inline real* cloneR(const real* x, size_t n) {
  real* y = ARENA.get(n);
  GK(cudaMemcpyAsync(y, x, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  return y;
}

// pair [n, n, Cz], single [n, Cs] -> pairOut, singleOut. maskT is pairMask transposed.
// Sequential (AF3): each update reads the running pair; the single track reads the pair after all five.
// Parallel (chai-1): every update reads the block's input pair and they are summed; the single track's attention
// reads the input pair, and its transition the input single.
inline PairformerSave pairformerForward(Pairformer& b, const Dialect& d, const real* pair, const real* single,
                                        const real* pairMask, const real* maskT, const real* seqMask, const real* extra,
                                        real* pairOut, real* singleOut, int n) {
  const int Cz = b.triOut.C;
  size_t nn = (size_t)n * n;
  PairformerSave s{};
  s.n = n; s.pair0 = pair; s.single0 = single;
  b.triOut.divideByLength = b.triIn.divideByLength = d.divideByLength;
  if (b.parallel) {
    real* u = ARENA.get(nn * Cz);               // a triangle update's output, before its residual
    if (b.dropRate > 0) { fprintf(stderr, "the parallel pairformer's dropout is not written\n"); exit(1); }
    real* acc = cloneR(pair, nn * Cz);
    s.tOut = triMulForward(b.triOut, pair, pairMask, u, n); add(acc, u, nn * Cz);
    s.tIn = triMulForward(b.triIn, pair, pairMask, u, n); add(acc, u, nn * Cz);
    if (b.hasGrid) {
      s.g1 = gridForward(b.grid1, d, pair, pairMask, maskT, acc, n);
      s.g2 = gridForward(b.grid2, d, pair, pairMask, maskT, acc, n);
    }
    s.pt = gtForward(b.pairTrans, pair, acc, nn, 1);
    s.pair5 = acc;
  } else {
    // each update linked into the next pair by the module that makes it (Resid: the input, and the dropout's mask table)
    const float rate = b.dropRate;
    auto link = [&](const real* in, bool perRow, int module) {
      perRow = dropAxis(perRow, b.dropLines);
      return Resid{in, rate > 0 ? dropTable(n, n, Cz, perRow, rate, dropMix(b.dropSeed * 8 + module), b.dropLines) : nullptr, perRow, rate};
    };
    s.p1 = ARENA.get(nn * Cz);
    s.tOut = triMulForward(b.triOut, pair, pairMask, s.p1, n, link(pair, true, DROP3_TRI_OUT));
    s.p2 = ARENA.get(nn * Cz);
    s.tIn = triMulForward(b.triIn, s.p1, pairMask, s.p2, n, link(s.p1, true, DROP3_TRI_IN));
    s.p4 = s.p2;
    if (b.hasGrid) {
      s.p3 = ARENA.get(nn * Cz);
      s.g1 = gridForward(b.grid1, d, s.p2, pairMask, maskT, s.p3, n, link(s.p2, true, DROP3_START));
      s.p4 = ARENA.get(nn * Cz);
      s.g2 = gridForward(b.grid2, d, s.p3, pairMask, maskT, s.p4, n, link(s.p3, false, DROP3_END));
    }
#if (LF_GRAD_FUSE80 || LF_GRAD_GEMM80) && !defined(GRAD_F64)
#if LF_GRAD_GEMM80
    if (BF16 && !b.pairTrans.t2.hasBias && gtChunkRows(b.pairTrans, nn) == nn) {
#else
    const bool singleSavesOwnPair = !b.hasSingle || (b.single.Cz % 32 == 0 && b.single.Cz <= 448);
    if (BF16 && singleSavesOwnPair && gtChunkRows(b.pairTrans, nn) >= nn &&
        b.pairTrans.C == 128 && b.pairTrans.F > 0 && b.pairTrans.F % 32 == 0 &&
        !b.pairTrans.t1.hasBias && !b.pairTrans.t2.hasBias && !b.pairTrans.t1.trans && !b.pairTrans.t2.trans &&
        !b.pairTrans.ln.saveBf && nn >= 1024 && !((uintptr_t)s.p4 & 15) && !((uintptr_t)pairOut & 15) &&
        (!b.pairTrans.ln.g.w || !((uintptr_t)b.pairTrans.ln.g.w & 15)) &&
        (!b.pairTrans.ln.b.w || !((uintptr_t)b.pairTrans.ln.b.w & 15)) &&
        fuse80::readyGt80(STREAM)) {
#endif
      // The single branch must keep its own input for backward when writing directly to pairOut.
      s.pair5 = nullptr;
      s.pt = gtForwardBf(b.pairTrans, s.p4, pairOut, nn, 1.f, s.p4);
    } else
#endif
    {
      s.pair5 = cloneR(s.p4, nn * Cz);
      s.pt = gtForward(b.pairTrans, s.p4, s.pair5, nn, 1);
      GK(cudaMemcpyAsync(pairOut, s.pair5, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
  }
  if (b.parallel) GK(cudaMemcpyAsync(pairOut, s.pair5, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  if (!b.hasSingle) return s;
  const int Cs = b.single.C;
  s.s1 = cloneR(single, (size_t)n * Cs);
  s.sa = singleForward(b.single, single, b.parallel ? pair : (s.pair5 ? s.pair5 : pairOut), seqMask, extra, s.s1, n, !b.parallel && !s.pair5);
#if LF_GRAD_GEMM80 && !defined(GRAD_F64)
  if (!b.parallel && BF16 && !b.singleTrans.t2.hasBias && gtChunkRows(b.singleTrans, n) == (size_t)n) {
    s.st = gtForwardBf(b.singleTrans, s.s1, singleOut, n, 1.f, s.s1);
    return s;
  }
#endif
  GK(cudaMemcpyAsync(singleOut, s.s1, (size_t)n * Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.st = gtForward(b.singleTrans, b.parallel ? single : s.s1, singleOut, n, 1);
  return s;
}
#if (LF_GRAD_FUSE80 || LF_GRAD_GEMM80) && !defined(GRAD_F64)
// In-place BF16 running pair-gradient backward (used by pairformerBackward and train_core.cuh's 48-block loop).
inline void pairformerBackwardRunBf(Pairformer& b, const Dialect& d, const PairformerSave& s, const real* pairMask,
                                    const real* maskT, const real* seqMask, bf* dpb, const real* dsingleOut,
                                    real* dsingle, real* dextra) {
  const int n = s.n, Cz = b.triOut.C;
  const size_t nn = (size_t)n * n;
  if (b.hasSingle) {
    Range r_("bw.single");
    const int Cs = b.single.C;
    real* ds = cloneR(dsingleOut, (size_t)n * Cs);
    gtBackward(b.singleTrans, s.st, dsingleOut, ds);
    { Scratch sc; real* dsa = cloneR(ds, (size_t)n * Cs); singleBackward(b.single, s.sa, seqMask, dsa, ds, dpb, dextra); }
    GK(cudaMemcpyAsync(dsingle, ds, (size_t)n * Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  { Range r_("bw.pairTrans"); gtBackward(b.pairTrans, s.pt, dpb, dpb); }
  const float rate = b.dropRate;
  auto du = [&](bool perRow, int module) -> const bf* { return rate > 0 ? drop3Bf(dpb, n, n, Cz, perRow, rate, b.dropSeed, module, b.dropLines) : dpb; };
  if (b.hasGrid) {
    { Range r_("bw.grid2"); Scratch sc; gridBackward(b.grid2, d, s.g2, pairMask, maskT, du(false, DROP3_END), dpb); }
    { Range r_("bw.grid1"); Scratch sc; gridBackward(b.grid1, d, s.g1, pairMask, maskT, du(true, DROP3_START), dpb); }
  }
  { Range r_("bw.triIn"); Scratch sc; triMulBackward(b.triIn, s.tIn, pairMask, du(true, DROP3_TRI_IN), dpb); }
  { Range r_("bw.triOut"); Scratch sc; triMulBackward(b.triOut, s.tOut, pairMask, du(true, DROP3_TRI_OUT), dpb); }
}
#endif
// dpairOut, dsingleOut -> dpair, dsingle (written; may alias the outputs' gradients); dextra added when not null
inline void pairformerBackward(Pairformer& b, const Dialect& d, const PairformerSave& s, const real* pairMask,
                               const real* maskT, const real* seqMask, const real* dpairOut, const real* dsingleOut,
                               real* dpair, real* dsingle, real* dextra) {
  const int n = s.n, Cz = b.triOut.C;
  size_t nn = (size_t)n * n;
#if (LF_GRAD_FUSE80 || LF_GRAD_GEMM80) && !defined(GRAD_F64)
  if (!b.parallel && BF16) {
    Scratch sc;
    bf* dpb = toBf(dpairOut, nn * Cz);
    pairformerBackwardRunBf(b, d, s, pairMask, maskT, seqMask, dpb, dsingleOut, dsingle, dextra);
    bfToF(dpb, dpair, nn * Cz);
    return;
  }
#endif
  real* dp = cloneR(dpairOut, nn * Cz);
  if (b.parallel) {
    real* dIn = cloneR(dpairOut, nn * Cz);       // the input's gradient: the residual, and every update's
    if (b.hasSingle) {
      const int Cs = b.single.C;
      real* ds = cloneR(dsingleOut, (size_t)n * Cs);
      gtBackward(b.singleTrans, s.st, dsingleOut, ds);
      singleBackward(b.single, s.sa, seqMask, dsingleOut, ds, dIn, dextra);
      GK(cudaMemcpyAsync(dsingle, ds, (size_t)n * Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    gtBackward(b.pairTrans, s.pt, dp, dIn);
    if (b.hasGrid) {
      gridBackward(b.grid2, d, s.g2, pairMask, maskT, dp, dIn);
      gridBackward(b.grid1, d, s.g1, pairMask, maskT, dp, dIn);
    }
    triMulBackward(b.triIn, s.tIn, pairMask, dp, dIn);
    triMulBackward(b.triOut, s.tOut, pairMask, dp, dIn);
    GK(cudaMemcpyAsync(dpair, dIn, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    return;
  }
#ifndef GRAD_F64
  if (BF16) {   // the pair track's running gradient in bf16 (bindcraft2's dp): every module reads it and adds into it
    bf* dpb = toBf(dpairOut, nn * Cz);
    if (b.hasSingle) {
      Range r_("bw.single");
      const int Cs = b.single.C;
      real* ds = cloneR(dsingleOut, (size_t)n * Cs);
      gtBackward(b.singleTrans, s.st, dsingleOut, ds);
      { Scratch sc; real* dsa = cloneR(ds, (size_t)n * Cs); singleBackward(b.single, s.sa, seqMask, dsa, ds, dpb, dextra); }
      GK(cudaMemcpyAsync(dsingle, ds, (size_t)n * Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    { Range r_("bw.pairTrans"); gtBackward(b.pairTrans, s.pt, dpb, dpb); }
    // (dropout: an update's gradient is a masked copy of the running one, so the in-place pass reads the copy)
    const float rate = b.dropRate;
    auto du = [&](bool perRow, int module) -> const bf* { return rate > 0 ? drop3Bf(dpb, n, n, Cz, perRow, rate, b.dropSeed, module, b.dropLines) : dpb; };
    if (b.hasGrid) {
      { Range r_("bw.grid2"); Scratch sc; gridBackward(b.grid2, d, s.g2, pairMask, maskT, du(false, DROP3_END), dpb); }
      { Range r_("bw.grid1"); Scratch sc; gridBackward(b.grid1, d, s.g1, pairMask, maskT, du(true, DROP3_START), dpb); }
    }
    { Range r_("bw.triIn"); Scratch sc; triMulBackward(b.triIn, s.tIn, pairMask, du(true, DROP3_TRI_IN), dpb); }
    { Range r_("bw.triOut"); Scratch sc; triMulBackward(b.triOut, s.tOut, pairMask, du(true, DROP3_TRI_OUT), dpb); }
    bfToFK<<<blocks(nn * Cz), 256, 0, STREAM>>>(dpb, dpair, nn * Cz);
    return;
  }
#endif
  if (b.hasSingle) {
    Range r_("bw.single");
    const int Cs = b.single.C;
    real* ds = cloneR(dsingleOut, (size_t)n * Cs);
    gtBackward(b.singleTrans, s.st, dsingleOut, ds);
    { Scratch sc; real* dsa = cloneR(ds, (size_t)n * Cs); singleBackward(b.single, s.sa, seqMask, dsa, ds, dp, dextra); }
    GK(cudaMemcpyAsync(dsingle, ds, (size_t)n * Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  // (a module's bf16 backward reads its incoming gradient whole before it adds into dpair, so in BF16 the running
  // gradient is passed as both - bindcraft2's ACC - where float's backwards need it copied first)
  auto cur = [&](Scratch&) { return BF16 ? dp : cloneR(dp, nn * Cz); };
  // (with dropout an update's gradient is the running gradient under the forward's mask: always a masked copy)
  const float rate = b.dropRate;
  auto masked = [&](Scratch&, bool perRow, int module) { real* du = cloneR(dp, nn * Cz); drop3(du, n, n, Cz, perRow, rate, b.dropSeed, module, b.dropLines); return du; };
  { Range r_("bw.pairTrans"); Scratch sc; real* du = cur(sc); gtBackward(b.pairTrans, s.pt, du, dp); }
  if (b.hasGrid) {
    { Range r_("bw.grid2"); Scratch sc; real* du = rate > 0 ? masked(sc, false, DROP3_END) : cur(sc); gridBackward(b.grid2, d, s.g2, pairMask, maskT, du, dp); }
    { Range r_("bw.grid1"); Scratch sc; real* du = rate > 0 ? masked(sc, true, DROP3_START) : cur(sc); gridBackward(b.grid1, d, s.g1, pairMask, maskT, du, dp); }
  }
  { Range r_("bw.triIn"); Scratch sc; real* du = rate > 0 ? masked(sc, true, DROP3_TRI_IN) : cur(sc); triMulBackward(b.triIn, s.tIn, pairMask, du, dp); }
  { Range r_("bw.triOut"); Scratch sc; real* du = rate > 0 ? masked(sc, true, DROP3_TRI_OUT) : cur(sc); triMulBackward(b.triOut, s.tOut, pairMask, du, dp); }
  GK(cudaMemcpyAsync(dpair, dp, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}


// ---------------------------------------------------------------- the MSA module
// Pair-weighted averaging (AF3's MSA attention): no queries and no keys - the weights are softmax_j of LN(pair) Wl
// plus a key mask (the coverage: max over the rows; chai-1 the token mask, with masked rows' values zeroed), shared
// by every MSA row; values and a gate from LN(msa).
struct Pwa {
  LayerNorm ln, pn;
  Linear logits, v, gate, out;     // logits [Cz, H]; v, gate [Cm, HD]; out [HD, Cm]
  int Cm = 0, Cz = 0, H = 0, D = 0;
  bool chaiMask = false;
  bool noKeyMask = false;          // ESMFold2's MSA encoder and MSA Pairformer: no mask on the weights at all
};
struct PwaSave { LnSave ln, lp; real *xn, *pn, *w, *vh, *oh, *g, *km; int S, n; bool bf = false; void* W = nullptr; };   // (bf: xn, pn, w, vh, oh=og, g and W [Cm, 2 HD] in bf16)
__global__ void fillK(real* x, real v, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = v;
}
// keyMask[j] = max_s msaMask[s, j]
__global__ void coverageK(const real* m, real* km, int S, int n) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  real a = 0; for (int s = 0; s < S; ++s) a = fmax(a, m[(size_t)s * n + j]);
  km[j] = a;
}
// w[h, i, j] = softmax_j(flat[(i j), h] + 1e9 (km[j] - 1))
__global__ void pwaWeightsK(const real* flat, const real* km, real* w, int n, int H) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * n) return;
  int h = row / n, i = row % n;
  real* wr = w + row * n;
  real mx = -INFINITY;
  for (int j = lane; j < n; j += 32) { real v = flat[((size_t)i * n + j) * H + h] + 1e9f * (km[j] - 1); wr[j] = v; mx = fmax(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
  real sum = 0;
  for (int j = lane; j < n; j += 32) { real e = exp(wr[j] - mx); wr[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  for (int j = lane; j < n; j += 32) wr[j] /= sum;
}
// dW [H, n, n] in place -> dlogits, then scattered to dflat [(i j), h]
__global__ void pwaWeightsBwdK(real* dw, const real* w, real* dflat, int n, int H) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * n) return;
  int h = row / n, i = row % n;
  real* d = dw + row * n;
  const real* p = w + row * n;
  real s = 0;
  for (int j = lane; j < n; j += 32) s += d[j] * p[j];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  for (int j = lane; j < n; j += 32) dflat[((size_t)i * n + j) * H + h] = p[j] * (d[j] - s);
}
// [S, n, H, D] <-> [H][n][S D]
__global__ void pwaHeadsK(const real* x, real* y, int S, int n, int H, int D, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * H * D) return;
  int d = t % D; size_t r = t / D; int h = r % H; r /= H; int j = r % n; int s = (int)(r / n);
  size_t q = (((size_t)h * n + j) * S + s) * D + d;
  if (back) y[t] = x[q]; else y[q] = x[t];
}
#ifndef GRAD_F64
// BF16: softmax in float -> wb [H, n, n] in bf16, warps ordered (i, h) so flat[i, :, :] shares L1
__global__ void pwaWeightsBfK(const float* __restrict__ flat, const float* __restrict__ km, bf* __restrict__ wb,
                              int n, int H, bool useSh) {
  extern __shared__ float pwaSh[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + warp;
  if (row >= (size_t)n * H) return;
  const int i = (int)(row / H), h = (int)(row % H);
  const float* fr = flat + (size_t)i * n * H + h;
  bf* wr = wb + ((size_t)h * n + i) * n;
  float* sr = useSh ? pwaSh + warp * n : nullptr;
  float mx = -INFINITY;
  for (int j = lane; j < n; j += 32) {
    const float v = fr[(size_t)j * H] + (km ? 1e9f * (km[j] - 1.f) : 0.f);
    if (sr) sr[j] = v;
    mx = fmaxf(mx, v);
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
  for (int j = lane; j < n; j += 32) {
    const float v = sr ? sr[j] : fr[(size_t)j * H] + (km ? 1e9f * (km[j] - 1.f) : 0.f);
    const float e = expf(v - mx);
    if (sr) sr[j] = e;
    sum += e;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float inv = 1.f / sum;
  for (int j = lane; j < n; j += 32) {
    const float e = sr ? sr[j] : expf(fr[(size_t)j * H] + (km ? 1e9f * (km[j] - 1.f) : 0.f) - mx);
    wr[j] = __float2bfloat16(e * inv);
  }
}
// dw [H, n, n] (float), wb [H, n, n] (bf16, re-normalised per row) -> dflat [(i j), h] in bf16
__global__ void pwaWeightsBwdBfK(const float* __restrict__ dw, const bf* __restrict__ wb, bf* __restrict__ dflat,
                                 int n, int H) {
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= (size_t)n * H) return;
  const int i = (int)(row / H), h = (int)(row % H);
  const float* d = dw + ((size_t)h * n + i) * n;
  const bf* p = wb + ((size_t)h * n + i) * n;
  float s = 0.f, sp = 0.f;
  for (int j = lane; j < n; j += 32) { const float pj = __bfloat162float(p[j]); s += d[j] * pj; sp += pj; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); sp += __shfl_xor_sync(~0u, sp, o); }
  const float inv = !(sp <= 0.f) ? 1.f / sp : 0.f;
  s *= inv;
  bf* df = dflat + (size_t)i * n * H + h;
  for (int j = lane; j < n; j += 32) df[(size_t)j * H] = __float2bfloat16(__bfloat162float(p[j]) * inv * (d[j] - s));
}
// vg [S n, 2 H D] -> vh [H, n, S D] (row-masked when msaMask is set) and g = sigmoid(gate) [S n, H D]
__global__ void pwaPrepBf8K(const uint4* __restrict__ vg, const float* __restrict__ bv, const float* __restrict__ bg,
                            const float* __restrict__ msaMask, uint4* __restrict__ vh, uint4* __restrict__ g,
                            int S, int n, int H, int D8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, HD8 = (size_t)H * D8;
  if (t >= (size_t)S * n * HD8) return;
  const int d8 = (int)(t % D8); size_t r = t / D8;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  const size_t row = (size_t)s * n + j, c8 = (size_t)h * D8 + d8, q = (((size_t)h * n + j) * S + s) * D8 + d8;
  if (!bv && !msaMask) vh[q] = vg[row * 2 * HD8 + c8];
  else {
    float v[8]; bf8(vg[row * 2 * HD8 + c8], v);
    const float m = msaMask ? msaMask[row] : 1.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (v[k] + (bv ? bv[c8 * 8 + k] : 0.f)) * m;
    vh[q] = bf8(v);
  }
  float gv[8]; bf8(vg[row * 2 * HD8 + HD8 + c8], gv);
#pragma unroll
  for (int k = 0; k < 8; ++k) gv[k] = 1.f / (1.f + expf(-(gv[k] + (bg ? bg[c8 * 8 + k] : 0.f))));
  g[t] = bf8(gv);
}
__global__ void pwaPrepBfK(const bf* __restrict__ vg, const float* __restrict__ bv, const float* __restrict__ bg,
                           const float* __restrict__ msaMask, bf* __restrict__ vh, bf* __restrict__ g,
                           int S, int n, int H, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, HD = (size_t)H * D;
  if (t >= (size_t)S * n * HD) return;
  const int d = (int)(t % D); size_t r = t / D;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  const size_t row = (size_t)s * n + j, c = (size_t)h * D + d;
  const float v = (__bfloat162float(vg[row * 2 * HD + c]) + (bv ? bv[c] : 0.f)) * (msaMask ? msaMask[row] : 1.f);
  const float gv = __bfloat162float(vg[row * 2 * HD + HD + c]) + (bg ? bg[c] : 0.f);
  vh[(((size_t)h * n + j) * S + s) * D + d] = __float2bfloat16(v);
  g[t] = __float2bfloat16(1.f / (1.f + expf(-gv)));
}
// oh [H, n, S D], g [S n, H D] -> og [S n, H D]
__global__ void pwaOutGateBf8K(const uint4* __restrict__ oh, const uint4* __restrict__ g, uint4* __restrict__ og,
                               int S, int n, int H, int D8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * H * D8) return;
  const int d8 = (int)(t % D8); size_t r = t / D8;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  float o[8], gv[8];
  bf8(oh[(((size_t)h * n + j) * S + s) * D8 + d8], o);
  bf8(g[t], gv);
#pragma unroll
  for (int k = 0; k < 8; ++k) o[k] *= gv[k];
  og[t] = bf8(o);
}
__global__ void pwaOutGateBfK(const bf* __restrict__ oh, const bf* __restrict__ g, bf* __restrict__ og,
                              int S, int n, int H, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * H * D) return;
  const int d = (int)(t % D); size_t r = t / D;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  og[t] = __float2bfloat16(__bfloat162float(oh[(((size_t)h * n + j) * S + s) * D + d]) * __bfloat162float(g[t]));
}
// dog, og, g [S n, H D] -> doh [H, n, S D] and dgate_pre = dog og (1 - g) into dvg[:, H D : 2 H D]
__global__ void pwaGateBwdBf8K(const uint4* __restrict__ dog, const uint4* __restrict__ og, const uint4* __restrict__ g,
                               uint4* __restrict__ doh, uint4* __restrict__ dvg, int S, int n, int H, int D8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, HD8 = (size_t)H * D8;
  if (t >= (size_t)S * n * HD8) return;
  const int d8 = (int)(t % D8); size_t r = t / D8;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  const size_t row = (size_t)s * n + j, c8 = (size_t)h * D8 + d8;
  float dy[8], ov[8], sg[8], da[8], dg[8];
  bf8(dog[t], dy); bf8(og[t], ov); bf8(g[t], sg);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    da[k] = dy[k] * sg[k];
    dg[k] = dy[k] * ov[k] * (1.f - sg[k]);
  }
  doh[(((size_t)h * n + j) * S + s) * D8 + d8] = bf8(da);
  dvg[row * 2 * HD8 + HD8 + c8] = bf8(dg);
}
__global__ void pwaGateBwdBfK(const bf* __restrict__ dog, const bf* __restrict__ og, const bf* __restrict__ g,
                              bf* __restrict__ doh, bf* __restrict__ dvg, int S, int n, int H, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, HD = (size_t)H * D;
  if (t >= (size_t)S * n * HD) return;
  const int d = (int)(t % D); size_t r = t / D;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  const size_t row = (size_t)s * n + j, c = (size_t)h * D + d;
  const float dy = __bfloat162float(dog[t]), ov = __bfloat162float(og[t]), sg = __bfloat162float(g[t]);
  doh[(((size_t)h * n + j) * S + s) * D + d] = __float2bfloat16(dy * sg);
  dvg[row * 2 * HD + HD + c] = __float2bfloat16(dy * ov * (1.f - sg));
}
// dvh [H, n, S D] -> dv (row-masked when msaMask is set) into dvg[:, 0 : H D]
__global__ void pwaValBwdBf8K(const uint4* __restrict__ dvh, const float* __restrict__ msaMask, uint4* __restrict__ dvg,
                              int S, int n, int H, int D8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, HD8 = (size_t)H * D8;
  if (t >= (size_t)S * n * HD8) return;
  const int d8 = (int)(t % D8); size_t r = t / D8;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  const size_t row = (size_t)s * n + j, c8 = (size_t)h * D8 + d8;
  const uint4 u = dvh[(((size_t)h * n + j) * S + s) * D8 + d8];
  if (!msaMask) { dvg[row * 2 * HD8 + c8] = u; return; }
  float v[8]; bf8(u, v);
  const float m = msaMask[row];
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] *= m;
  dvg[row * 2 * HD8 + c8] = bf8(v);
}
__global__ void pwaValBwdBfK(const bf* __restrict__ dvh, const float* __restrict__ msaMask, bf* __restrict__ dvg,
                             int S, int n, int H, int D) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, HD = (size_t)H * D;
  if (t >= (size_t)S * n * HD) return;
  const int d = (int)(t % D); size_t r = t / D;
  const int h = (int)(r % H); r /= H;
  const int j = (int)(r % n), s = (int)(r / n);
  const size_t row = (size_t)s * n + j, c = (size_t)h * D + d;
  const bf u = dvh[(((size_t)h * n + j) * S + s) * D + d];
  dvg[row * 2 * HD + c] = msaMask ? __float2bfloat16(__bfloat162float(u) * msaMask[row]) : u;
}
// BF16: normalised MSA and pair in bf16, v and gate packed as one [Cm, 2 HD] bf16 GEMM, all three [n, S D, n]
// contractions on bf16 tensor cores
inline PwaSave pwaForwardBf(const Pwa& a, const real* msa, const real* msaMask, const real* seqMask, const real* pair,
                            real* msaOut, int S, int n) {
  const size_t rows = (size_t)S * n, nn = (size_t)n * n;
  const int HD = a.H * a.D, SD = S * a.D;
  PwaSave s{}; s.S = S; s.n = n; s.bf = true;
  bf* xn = bfGet(rows * a.Cm);
  s.ln = lnForward(a.ln, msa, xn, rows);
  bf* pn = bfGet(nn * a.Cz);
  s.lp = lnForward(a.pn, pair, pn, nn);
  bf* wb = bfGet((size_t)a.H * nn);
  {
    Scratch scratch;
    const real* km = nullptr;
    if (!a.noKeyMask) {
      if (a.chaiMask) km = seqMask;
      else { real* cov = ARENA.get(n); coverageK<<<blocks(n), 256, 0, STREAM>>>(msaMask, cov, S, n); km = cov; }
    }
    real* flat = ARENA.get(nn * a.H);
    linearFwdBf(a.logits, pn, flat, nn);
    const bool sh = n <= 1024;
    pwaWeightsBfK<<<blocks((size_t)n * a.H, 8), 256, sh ? (size_t)8 * n * sizeof(float) : 0, STREAM>>>(flat, km, wb, n, a.H, sh);
  }
  const Linear* roles[2] = {&a.v, &a.gate};
  bf* W = bfGet((size_t)a.Cm * 2 * HD);
  packLinK<<<blocks((size_t)a.Cm * 2 * HD), 256, 0, STREAM>>>(pack4(roles, 2), W, nullptr, a.Cm, false);
  bf *vh = bfGet(rows * HD), *g = bfGet(rows * HD), *og = bfGet(rows * HD);
  {
    Scratch scratch;
    bf* vg = bfGet(rows * 2 * HD);
    mmBf(xn, W, vg, (int)rows, a.Cm, 2 * HD);
    const float *bv = a.v.hasBias ? a.v.b.w : nullptr, *bg = a.gate.hasBias ? a.gate.b.w : nullptr,
                *mm = a.chaiMask ? msaMask : nullptr;
    if (a.D % 8 == 0)
      pwaPrepBf8K<<<blocks(rows * HD / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(vg), bv, bg, mm,
          reinterpret_cast<uint4*>(vh), reinterpret_cast<uint4*>(g), S, n, a.H, a.D / 8);
    else pwaPrepBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(vg, bv, bg, mm, vh, g, S, n, a.H, a.D);
    bf* oh = vg;
    bmmBf(false, false, n, SD, n, wb, (long long)nn, vh, (long long)n * SD, oh, (long long)n * SD, a.H);
    if (a.D % 8 == 0)
      pwaOutGateBf8K<<<blocks(rows * HD / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(oh),
          reinterpret_cast<const uint4*>(g), reinterpret_cast<uint4*>(og), S, n, a.H, a.D / 8);
    else pwaOutGateBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(oh, g, og, S, n, a.H, a.D);
  }
  linearFwdBf(a.out, og, msaOut, rows, 1.f);
  s.xn = reinterpret_cast<real*>(xn); s.pn = reinterpret_cast<real*>(pn); s.w = reinterpret_cast<real*>(wb);
  s.vh = reinterpret_cast<real*>(vh); s.oh = reinterpret_cast<real*>(og); s.g = reinterpret_cast<real*>(g);
  s.W = W;
  return s;
}
template <class MD, class PD>
inline void pwaBackwardBf(Pwa& a, const PwaSave& s, const real* msaMask, const MD* dout, MD* dmsa, PD* dpair) {
  Scratch scratch;
  const int S = s.S, n = s.n, HD = a.H * a.D, SD = S * a.D;
  const size_t rows = (size_t)S * n, nn = (size_t)n * n;
  const bf *xn = reinterpret_cast<const bf*>(s.xn), *pn = reinterpret_cast<const bf*>(s.pn),
           *wb = reinterpret_cast<const bf*>(s.w), *vh = reinterpret_cast<const bf*>(s.vh),
           *og = reinterpret_cast<const bf*>(s.oh), *g = reinterpret_cast<const bf*>(s.g),
           *W = static_cast<const bf*>(s.W);
  real* dw = ARENA.get((size_t)a.H * nn);
  {
    Scratch sc;
    const bf* dyb;
    if constexpr (sizeof(MD) == 2) { dyb = dout; } else { dyb = toBf(dout, rows * a.Cm); }
    bf* dog = bfGet(rows * HD);
    linearBwdBf(a.out, og, dyb, dog, rows);
    bf* dvg = bfGet(rows * 2 * HD);
    {
      Scratch sc2;
      bf* doh = bfGet(rows * HD);
      if (a.D % 8 == 0)
        pwaGateBwdBf8K<<<blocks(rows * HD / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(dog),
            reinterpret_cast<const uint4*>(og), reinterpret_cast<const uint4*>(g), reinterpret_cast<uint4*>(doh),
            reinterpret_cast<uint4*>(dvg), S, n, a.H, a.D / 8);
      else pwaGateBwdBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(dog, og, g, doh, dvg, S, n, a.H, a.D);
      bmmBf(false, true, n, n, SD, doh, (long long)n * SD, vh, (long long)n * SD, dw, (long long)nn, a.H);
      bf* dvh = bfGet(rows * HD);
      bmmBf(true, false, n, SD, n, wb, (long long)nn, doh, (long long)n * SD, dvh, (long long)n * SD, a.H);
      const float* mm = a.chaiMask ? msaMask : nullptr;
      if (a.D % 8 == 0)
        pwaValBwdBf8K<<<blocks(rows * HD / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(dvh), mm,
            reinterpret_cast<uint4*>(dvg), S, n, a.H, a.D / 8);
      else pwaValBwdBfK<<<blocks(rows * HD), 256, 0, STREAM>>>(dvh, mm, dvg, S, n, a.H, a.D);
    }
    if (a.v.hasBias) colSumBf(a.v.b.g, dvg, rows, HD, 2 * HD);
    if (a.gate.hasBias) colSumBf(a.gate.b.g, dvg + HD, rows, HD, 2 * HD);
    const Linear* roles[2] = {&a.v, &a.gate};
    if (a.v.w.g && a.gate.w.g) {
      Scratch sc2;
      real* dW = ARENA.get((size_t)a.Cm * 2 * HD);
      mmATBf(xn, dvg, dW, (int)rows, a.Cm, 2 * HD, 0.f);
      unpackLinearGrads(roles, 2, dW);
    } else {
      for (int r = 0; r < 2; ++r)
        if (roles[r]->w.g) {
          Scratch sc2;
          bf* dr = bfGet(rows * HD);
          GK(cudaMemcpy2DAsync(dr, HD * sizeof(bf), dvg + r * HD, 2 * HD * sizeof(bf), HD * sizeof(bf), rows,
                               cudaMemcpyDeviceToDevice, STREAM));
          if (roles[r]->trans) mmATBf(dr, xn, roles[r]->w.g, (int)rows, HD, a.Cm);
          else mmATBf(xn, dr, roles[r]->w.g, (int)rows, a.Cm, HD);
        }
    }
    bf* dxn = bfGet(rows * a.Cm);
    mmBTBf(dvg, W, dxn, (int)rows, a.Cm, 2 * HD);
    lnBackward(a.ln, s.ln, dxn, dmsa, rows, true);
  }
  bf* dflat = bfGet(nn * a.H);
  pwaWeightsBwdBfK<<<blocks((size_t)n * a.H, 8), 256, 0, STREAM>>>(dw, wb, dflat, n, a.H);
  bf* dpn = bfGet(nn * a.Cz);
  linearBwdBf(a.logits, pn, dflat, dpn, nn);
  lnBackward(a.pn, s.lp, dpn, dpair, nn, true);
}
#endif
// msa [S, n, Cm] += pwa(msa, pair)
inline PwaSave pwaForward(const Pwa& a, const real* msa, const real* msaMask, const real* seqMask, const real* pair,
                          real* msaOut, int S, int n) {
#ifndef GRAD_F64
  if (BF16 && (a.Cm | a.Cz | a.H | (a.H * a.D)) % 2 == 0)
    return pwaForwardBf(a, msa, msaMask, seqMask, pair, msaOut, S, n);
#endif
  size_t rows = (size_t)S * n, nn = (size_t)n * n;
  const int HD = a.H * a.D;
  PwaSave s{}; s.S = S; s.n = n;
  s.xn = ARENA.get(rows * a.Cm);
  s.ln = lnForward(a.ln, msa, s.xn, rows);
  s.pn = ARENA.get(nn * a.Cz);
  s.lp = lnForward(a.pn, pair, s.pn, nn);
  s.km = ARENA.get(n);
  if (a.noKeyMask) fillK<<<blocks(n), 256, 0, STREAM>>>(s.km, 1, n);
  else if (a.chaiMask) GK(cudaMemcpyAsync(s.km, seqMask, n * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  else coverageK<<<blocks(n), 256, 0, STREAM>>>(msaMask, s.km, S, n);
  s.w = ARENA.get((size_t)a.H * nn);
  {
    Scratch scratch;
    real* flat = ARENA.get(nn * a.H);
    a.logits.forward(s.pn, flat, nn);
    pwaWeightsK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(flat, s.km, s.w, n, a.H);
  }
  s.vh = ARENA.get(rows * HD); s.oh = ARENA.get(rows * HD); s.g = ARENA.get(rows * HD);
  Scratch scratch;
  real* v = ARENA.get(rows * HD);
  a.v.forward(s.xn, v, rows);
  if (a.chaiMask) rowMaskK<<<blocks(rows * HD), 256, 0, STREAM>>>(v, msaMask, rows, HD);
  pwaHeadsK<<<blocks(rows * HD), 256, 0, STREAM>>>(v, s.vh, S, n, a.H, a.D, false);
  const int SD = S * a.D;
  bmm(false, false, n, SD, n, s.w, (long long)nn, s.vh, (long long)n * SD, s.oh, (long long)n * SD, a.H);
  a.gate.forward(s.xn, s.g, rows);
  sigmoidK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.g, rows * HD);
  real* o = ARENA.get(rows * HD);
  pwaHeadsK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.oh, o, S, n, a.H, a.D, true);
  mulK<<<blocks(rows * HD), 256, 0, STREAM>>>(o, o, s.g, rows * HD);
  a.out.forward(o, msaOut, rows, 1);
  return s;
}
#ifndef GRAD_F64
inline void pwaBackward(Pwa& a, const PwaSave& s, const real* msaMask, const bf* dout, bf* dmsa, bf* dpair) {
  pwaBackwardBf(a, s, msaMask, dout, dmsa, dpair);
}
#endif
// dout [S n, Cm] -> dmsa (added), dpair (added)
inline void pwaBackward(Pwa& a, const PwaSave& s, const real* msaMask, const real* dout, real* dmsa, real* dpair) {
#ifndef GRAD_F64
  if (s.bf) { pwaBackwardBf(a, s, msaMask, dout, dmsa, dpair); return; }
#endif
  Scratch scratch;
  const int S = s.S, n = s.n, HD = a.H * a.D, SD = S * a.D;
  size_t rows = (size_t)S * n, nn = (size_t)n * n;
  real *o = ARENA.get(rows * HD), *og = ARENA.get(rows * HD);
  pwaHeadsK<<<blocks(rows * HD), 256, 0, STREAM>>>(s.oh, o, S, n, a.H, a.D, true);
  mulK<<<blocks(rows * HD), 256, 0, STREAM>>>(og, o, s.g, rows * HD);
  real* dog = ARENA.get(rows * HD);
  a.out.backward(og, dout, dog, rows);
  real *dO = ARENA.get(rows * HD), *dg = ARENA.get(rows * HD);
  gateBwdK<<<blocks(rows * HD), 256, 0, STREAM>>>(dog, o, s.g, dO, dg, rows * HD);
  real* dxn = ARENA.get(rows * a.Cm);
  a.gate.backward(s.xn, dg, dxn, rows);
  real* doh = ARENA.get(rows * HD);
  pwaHeadsK<<<blocks(rows * HD), 256, 0, STREAM>>>(dO, doh, S, n, a.H, a.D, false);
  real *dw = ARENA.get((size_t)a.H * nn), *dvh = ARENA.get(rows * HD);
  bmm(false, true, n, n, SD, doh, (long long)n * SD, s.vh, (long long)n * SD, dw, (long long)nn, a.H);   // dW = dO V^T
  bmm(true, false, n, SD, n, s.w, (long long)nn, doh, (long long)n * SD, dvh, (long long)n * SD, a.H);  // dV = W^T dO
  real* dv = ARENA.get(rows * HD);
  pwaHeadsK<<<blocks(rows * HD), 256, 0, STREAM>>>(dvh, dv, S, n, a.H, a.D, true);
  if (a.chaiMask) rowMaskK<<<blocks(rows * HD), 256, 0, STREAM>>>(dv, msaMask, rows, HD);
  a.v.backward(s.xn, dv, dxn, rows, true);
  lnBackward(a.ln, s.ln, dxn, dmsa, rows, true);
  real* dflat = ARENA.get(nn * a.H);
  pwaWeightsBwdK<<<blocks((size_t)a.H * n, 8), 256, 0, STREAM>>>(dw, s.w, dflat, n, a.H);
  real* dpn = ARENA.get(nn * a.Cz);
  a.logits.backward(s.pn, dflat, dpn, nn);
  lnBackward(a.pn, s.lp, dpn, dpair, nn, true);
}

// One MSA block:  AF3:  pair += OPM(msa); msa += PWA(msa, pair); msa += T(msa); then the pair half
//                 updateFirst (OpenDDE, Boltz-2): the MSA update first, the outer product of the updated MSA
//                 chai-1 (grouped): pair += gOPM(msa); msa += T(msa) + PWA(msa, pair) off the same msa; then the
//                 pair half in two parallel stages: {triOut, triIn, transition}, then {grid row, grid column}
struct MsaBlock {
  Opm opm;
  Pwa att;
  GatedTransition trans;
  Pairformer pairHalf;
  bool updateFirst = false, chai = false;
  // training's MSA dropout (OpenFold3's msa_dropout): the pair-weighted averaging's update rowwise (shared over the
  // MSA's rows), at dropRate; the pair half's own in pairHalf
  float dropRate = 0;
  unsigned long long dropSeed = 0;
  bool dropLines = false;   // Boltz-2's: a whole MSA row dropped (one draw a row)
};
struct MsaSave {
  OpmSave opm;
  PwaSave att;
  GtSave tr;
  PairformerSave ph;       // sequential pair half
  TriMulSave tOut, tIn; GtSave pt; GridSave g1, g2;  // chai's two parallel stages
  real *pairA, *pairB, *msaA;
  int S, n;
};
inline MsaSave msaForward(MsaBlock& b, const Dialect& d, const real* msa, const real* pair, const real* msaMask,
                          const real* pairMask, const real* maskT, const real* seqMask, real* msaOut, real* pairOut,
                          int S, int n) {
  const int Cz = b.pairHalf.triOut.C, Cm = b.att.Cm;
  size_t rows = (size_t)S * n, nn = (size_t)n * n;
  MsaSave s{}; s.S = S; s.n = n;
  real* p = cloneR(pair, nn * Cz);
  if (b.chai) {
    if (b.dropRate > 0 || b.pairHalf.dropRate > 0) { fprintf(stderr, "chai-1's MSA block's dropout is not written\n"); exit(1); }
    s.opm = opmForward(b.opm, msa, msaMask, p, S, n);
    GK(cudaMemcpyAsync(msaOut, msa, rows * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.tr = gtForward(b.trans, msa, msaOut, rows, 1);
    s.att = pwaForward(b.att, msa, msaMask, seqMask, p, msaOut, S, n);
    s.pairA = p;
    real* a2 = cloneR(p, nn * Cz);
    real* u = ARENA.get(nn * Cz);
    b.pairHalf.triOut.divideByLength = b.pairHalf.triIn.divideByLength = d.divideByLength;
    s.tOut = triMulForward(b.pairHalf.triOut, p, pairMask, u, n); add(a2, u, nn * Cz);
    s.tIn = triMulForward(b.pairHalf.triIn, p, pairMask, u, n); add(a2, u, nn * Cz);
    s.pt = gtForward(b.pairHalf.pairTrans, p, a2, nn, 1);
    s.pairB = a2;
    real* a3 = cloneR(a2, nn * Cz);
    s.g1 = gridForward(b.pairHalf.grid1, d, a2, pairMask, maskT, a3, n);
    s.g2 = gridForward(b.pairHalf.grid2, d, a2, pairMask, maskT, a3, n);
    GK(cudaMemcpyAsync(pairOut, a3, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    return s;
  }
  const real* mIn = msa;
  if (!b.updateFirst) s.opm = opmForward(b.opm, msa, msaMask, p, S, n);
  s.pairA = p;
  s.msaA = cloneR(msa, rows * Cm);
  // (update first: the attention reads the incoming pair, which p is about to stop being - a save keeps a pointer)
  if (b.dropRate > 0) {
    real* mu = ARENA.zeros(rows * Cm);
    s.att = pwaForward(b.att, msa, msaMask, seqMask, b.updateFirst ? pair : p, mu, S, n);
    drop3(mu, S, n, Cm, true, b.dropRate, b.dropSeed, DROP3_MSA, b.dropLines); add(s.msaA, mu, rows * Cm);
  } else
    s.att = pwaForward(b.att, msa, msaMask, seqMask, b.updateFirst ? pair : p, s.msaA, S, n);
  GK(cudaMemcpyAsync(msaOut, s.msaA, rows * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.tr = gtForward(b.trans, s.msaA, msaOut, rows, 1);
  if (b.updateFirst) { s.pairA = p; s.opm = opmForward(b.opm, msaOut, msaMask, p, S, n); }
  (void)mIn;
  s.ph = pairformerForward(b.pairHalf, d, p, nullptr, pairMask, maskT, seqMask, nullptr, pairOut, nullptr, n);
  return s;
}
// dmsaOut, dpairOut -> dmsa, dpair (written; may alias them)
inline void msaBackward(MsaBlock& b, const Dialect& d, const MsaSave& s, const real* msaMask, const real* pairMask,
                        const real* maskT, const real* seqMask, const real* dmsaOut, const real* dpairOut, real* dmsa,
                        real* dpair) {
  const int S = s.S, n = s.n, Cz = b.pairHalf.triOut.C, Cm = b.att.Cm;
  size_t rows = (size_t)S * n, nn = (size_t)n * n;
  real* dm = cloneR(dmsaOut, rows * Cm);
  real* dp = ARENA.get(nn * Cz);
  if (b.chai) {
    // pairOut = a2 + g1(a2) + g2(a2); a2 = p + triOut(p) + triIn(p) + T(p); p = pair + gOPM(msa)
    real* da2 = cloneR(dpairOut, nn * Cz);
    gridBackward(b.pairHalf.grid2, d, s.g2, pairMask, maskT, dpairOut, da2);
    gridBackward(b.pairHalf.grid1, d, s.g1, pairMask, maskT, dpairOut, da2);
    GK(cudaMemcpyAsync(dp, da2, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    gtBackward(b.pairHalf.pairTrans, s.pt, da2, dp);
    triMulBackward(b.pairHalf.triIn, s.tIn, pairMask, da2, dp);
    triMulBackward(b.pairHalf.triOut, s.tOut, pairMask, da2, dp);
    // msaOut = msa + T(msa) + PWA(msa, p)
    gtBackward(b.trans, s.tr, dmsaOut, dm);
    pwaBackward(b.att, s.att, msaMask, dmsaOut, dm, dp);
    opmBackward(b.opm, s.opm, msaMask, dp, dm);
  } else {
    pairformerBackward(b.pairHalf, d, s.ph, pairMask, maskT, seqMask, dpairOut, nullptr, dp, nullptr, nullptr);
    if (b.updateFirst) opmBackward(b.opm, s.opm, msaMask, dp, dm);    // p = pairA + OPM(msaOut)
    { Scratch sc; real* du = cloneR(dm, rows * Cm); gtBackward(b.trans, s.tr, du, dm); }   // msaOut = msaA + T(msaA)
    { Scratch sc; real* du = cloneR(dm, rows * Cm); drop3(du, S, n, Cm, true, b.dropRate, b.dropSeed, DROP3_MSA, b.dropLines); pwaBackward(b.att, s.att, msaMask, du, dm, dp); }
    if (!b.updateFirst) opmBackward(b.opm, s.opm, msaMask, dp, dm);   // pairA = pair + OPM(msa)
  }
  GK(cudaMemcpyAsync(dmsa, dm, rows * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  GK(cudaMemcpyAsync(dpair, dp, nn * Cz * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}

// every parameter of an MSA block under `pre` ("trunk.msaBlocks.0"), the port's names
inline void forEachParam(MsaBlock& b, const std::string& pre, int Cz, int Cm, int Hp, int Dp, int Ha, int Da, int O, int G,
                         bool opmBiases, bool gridBiases, const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto ln = [&](const std::string& n, LayerNorm& l, int C) { l.C = C; f(n + "Scale", l.g, C); f(n + "Offset", l.b, C); };
  auto lin = [&](const std::string& n, Linear& l, int K, int N, bool bias = false, const std::string& bn = "") {
    l.K = K; l.N = N; l.hasBias = bias; l.w.fanIn = K; f(n, l.w, (size_t)K * N); if (bias) f(bn, l.b, N);
  };
  const std::string O_ = pre + ".outerProductMean";
  b.opm.C = Cm; b.opm.O = O; b.opm.Cz = Cz; b.opm.grouped = b.chai; b.opm.G = G;
  ln(O_ + ".layerNormInput", b.opm.ln, Cm);
  lin(O_ + ".leftProjection", b.opm.left, Cm, O, opmBiases, O_ + ".leftProjectionBias");
  lin(O_ + ".rightProjection", b.opm.right, Cm, O, opmBiases, O_ + ".rightProjectionBias");
  const int OO = b.chai ? O / G * O : O * O;
  if (b.chai) { ln(O_ + ".productNorm", b.opm.pn, OO); b.opm.pn.eps = 0.1f; }
  f(O_ + ".outputW", b.opm.wo, (size_t)OO * Cz);
  f(O_ + ".outputB", b.opm.bo, Cz);
  const std::string A = pre + ".msaAttention1";
  b.att.Cm = Cm; b.att.Cz = Cz; b.att.H = Ha; b.att.D = Da; b.att.chaiMask = b.chai;
  ln(A + ".actNorm", b.att.ln, Cm);
  ln(A + ".pairNorm", b.att.pn, Cz);
  lin(A + ".pairLogits", b.att.logits, Cz, Ha);
  lin(A + ".vProjection", b.att.v, Cm, Ha * Da);
  lin(A + ".gatingQuery", b.att.gate, Cm, Ha * Da);
  lin(A + ".outputProjection", b.att.out, Ha * Da, Cm);
  b.trans.C = Cm; b.trans.F = 4 * Cm;
  ln(pre + ".msaTransition.inputLayerNorm", b.trans.ln, Cm);
  lin(pre + ".msaTransition.transition1", b.trans.t1, Cm, 8 * Cm);
  lin(pre + ".msaTransition.transition2", b.trans.t2, 4 * Cm, Cm);
  forEachParam(b.pairHalf, pre, Cz, 0, Hp, Dp, 0, 0, 4, 4, gridBiases, false, f, true, b.chai);
}

}  // namespace af3
}  // namespace grad
