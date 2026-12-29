// ESMFold2's diffusion module for training: one denoiser call D(x, t) into every parameter and the trunk's pair and
// single inputs. ef2/src/diffusion.cuh's makeDenoiser() + denoise() in their float32 arm (FAST off, ATOM_BF16 off)
// are what the forward is held to:
//
//   pair    = 2 transitions(LN([z_trunk | relpos]) Wz)              ; each token block's bias = LN_b(pair) Wbias_b
//   single  = 2 transitions(LN(s_inputs) Ws + LN(cos(2 pi (t_noise w + b))) Wnoise)
//   q       = c0 + [x / sqrt(t^2 + sigma^2) | 0] Wcoords;  q = encoder SWA stack (c0)
//   a       = pool(relu(q WtoToken)) + LN(single; stepNorm) WsingleToToken
//   12 token blocks: a += sigmoid(single Wog + bog) attention(adaLN(a)), a += sigmoid(...) swiglu(adaLN(a))
//             adaLN(a) = sigmoid(sn Wg + bg) LN(a) + sn Wsh,  sn = LN(single) * singleScale (each adaLN its own)
//   q      += gather(LN(a; tokenNorm) WtokenToAtom) live;  q = decoder SWA stack (c0);  r = LN(q; norm) Wout
//   D       = sigma^2 / (sigma^2 + t^2) x + sigma t / sqrt(sigma^2 + t^2) r
// Every token block's input is kept and the block replayed before its backward; the SWA stacks are ef2atom.cuh's.
#pragma once
#include "ef2atom.cuh"

namespace grad {
namespace ef2 {

// ESMFold2's relative position one-hot (139 columns): offset 66 | token offset 66 | same entity | chain 6
__global__ void relOneHotK(const int* ri, const int* asym, const int* sym, const int* ent, const int* ti, real* out, int T) {
  const int rb = 32, cb = 2, w = 2 * rb + 2, W = 2 * w + 1 + 2 * cb + 2;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * W) return;
  int c = t % W; size_t ij = t / W; int i = ij / T, j = ij % T;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  bool sameChain = asym[i] == asym[j], sameRes = ri[i] == ri[j];
  int b0 = sameChain ? clip(ri[i] - ri[j] + rb, 2 * rb) : 2 * rb + 1;
  int b1 = sameChain && sameRes ? clip(ti[i] - ti[j] + rb, 2 * rb) : 2 * rb + 1;
  int b3 = sameChain ? 2 * cb + 1 : clip(sym[i] - sym[j] + cb, 2 * cb);
  out[t] = (c == b0 || c == w + b1 || c == 2 * w + 1 + b3 || (c == 2 * w && ent[i] == ent[j])) ? (real)1 : 0;
}
// [a | b] rows (widths wa, wb), and back
__global__ void catK(const real* a, int wa, const real* b, int wb, real* out, size_t rows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int W = wa + wb;
  if (t >= rows * W) return;
  size_t r = t / W; int c = t % W;
  out[t] = c < wa ? a[r * wa + c] : b[r * wb + c - wa];
}
__global__ void splitK(const real* d, int wa, int wb, real* da, real* db, size_t rows) {     // (added; either null)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int W = wa + wb;
  if (t >= rows * W) return;
  size_t r = t / W; int c = t % W;
  if (c < wa) { if (da) da[r * wa + c] += d[t]; } else if (db) db[r * wb + c - wa] += d[t];
}
__global__ void fourierK(const real* w, const real* b, real tn, real* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = cos(2 * (real)3.14159265358979323846 * (tn * w[i] + b[i]));
}
__global__ void fourierBwdK(const real* w, const real* b, real tn, const real* d, real* dw, real* db, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  real g = -d[i] * sin(2 * (real)3.14159265358979323846 * (tn * w[i] + b[i])) * 2 * (real)3.14159265358979323846;
  if (dw) dw[i] += g * tn;
  if (db) db[i] += g;
}
__global__ void addRowBroadcastK(real* x, const real* v, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) x[t] += v[t % C];
}
__global__ void mulVecK(const real* x, const real* v, real* y, size_t rows, int C) {     // y = x * v[c]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) y[t] = x[t] * v[t % C];
}
__global__ void mulVecBwdK(const real* x, const real* v, const real* dy, real* dx, real* dv, size_t rows, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;      // by channel: dv[c] = sum_r dy x; dx = dy v (added)
  if (c >= C) return;
  real s = 0;
  for (size_t r = 0; r < rows; ++r) { s += dy[r * C + c] * x[r * C + c]; dx[r * C + c] += dy[r * C + c] * v[c]; }
  if (dv) dv[c] += s;   // (frozen weights: null)
}
// y = sigmoid(g + gb) * x (+ s);  the adaLN combine and the out gate, and their backward
__global__ void sigGateK(const real* g, const real* gb, const real* x, const real* s, real* y, size_t rows, int C, bool add) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  real v = x[t] / (1 + exp(-(g[t] + gb[t % C]))) + (s ? s[t] : (real)0);
  y[t] = add ? y[t] + v : v;
}
__global__ void sigGateBwdK(const real* g, const real* gb, const real* x, const real* dy, real* dg, real* dx, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;      // dg written, dx (added)
  if (t >= rows * C) return;
  real s = 1 / (1 + exp(-(g[t] + gb[t % C])));
  dg[t] = dy[t] * x[t] * s * (1 - s);
  dx[t] += dy[t] * s;
}
// mean over each token's valid atoms (CSR), and back
__global__ void poolK(const real* v, const int* start, const int* atoms, real* out, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int tok = t / C, c = t % C, a0 = start[tok], a1 = start[tok + 1];
  real s = 0;
  for (int k = a0; k < a1; ++k) s += v[(size_t)atoms[k] * C + c];
  out[t] = a1 > a0 ? s / (a1 - a0) : (real)0;
}
__global__ void poolBwdK(const real* d, const int* start, const int* atoms, real* dv, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int tok = t / C, c = t % C, a0 = start[tok], a1 = start[tok + 1];
  for (int k = a0; k < a1; ++k) dv[(size_t)atoms[k] * C + c] = d[t] / (a1 - a0);
}
// q[a] += pt[token(a)] * live, and back (by token: its atoms)
__global__ void gatherTokK(const real* pt, const int* toTok, const real* mask, real* q, int A, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C;
  q[t] += pt[(size_t)toTok[a] * C + t % C] * mask[a];
}
__global__ void gatherTokBwdK(const real* dq, const int* start, const int* atoms, real* dpt, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int tok = t / C, c = t % C;
  real s = 0;
  for (int k = start[tok]; k < start[tok + 1]; ++k) s += dq[(size_t)atoms[k] * C + c];   // (an invalid atom's is masked)
  dpt[t] = s;
}
__global__ void coordsInK(const real* x, real inv, real* r6, int A) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < A * 6) r6[t] = t % 6 < 3 ? x[(t / 6) * 3 + t % 6] * inv : (real)0;
}
__global__ void coordsInBwdK(const real* dr6, real inv, real* dx, int A) {   // (r6 = [x inv | 0]; dx added)
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < A * 3) dx[t] += dr6[(t / 3) * 6 + t % 3] * inv;
}
__global__ void edmK(const real* x, const real* r, real keep, real take, real* out, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = keep * x[t] + take * r[t];
}
// [P, H] -> [H, T, T], and back
__global__ void toHeadMajorK(const real* pb, real* out, size_t P, int H, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * H) return;
  size_t p = t / H; int h = t % H;
  if (back) out[t] = pb[(size_t)h * P + p];     // (pb is [H, P] here, out [P, H])
  else out[(size_t)h * P + p] = pb[t];
}

// ---------------------------------------------------------------- the model
struct Transition { LayerNorm ln; Linear a, b, out; int C = 0, Hd = 0; };
struct AdaLN { Param scale; Linear gate, shift; Param gateBias; };
struct TokenBlock {
  LayerNorm pairLn; Linear pairBias;
  AdaLN attnAda, trAda;
  Linear q, kv, gate, out, swish, trOut, attnOg, trOg;
  Param attnOgB, trOgB;
};
struct Ef2Denoiser {
  int T = 0, A = 0, Cz = 0, Ct = 0, H = 0, Si = 0, nf = 0, Hd = 0, Ca = 128;
  real sigma = 16;
  LayerNorm zInLn, sInLn, noiseLn, stepLn, tokenLn, encLn, decLn;
  Linear zProj, relPos, sProj, noiseProj, singleToToken, encLinear, coords, toToken, tokenToAtom, outLin;
  Transition zT[2], sT[2];
  Param fw, fb;
  std::vector<TokenBlock> blocks;
  SwaStack enc, dec;
};
inline void forEachParam(Ef2Denoiser& m, int nb, int atomBlocks, int atomHidden, int pairHd, int singleHd,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto ln = [&](const std::string& n, LayerNorm& l, int C, const std::string& s = "/scale", const std::string& o = "/offset") {
    l.C = C; f(n + s, l.g, C); f(n + o, l.b, C);
  };
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; f(n, l.w, (size_t)K * N); };
  auto tr = [&](const std::string& n, Transition& t, int C, int Hd) {
    t.C = C; t.Hd = Hd; ln(n + "norm", t.ln, C); lin(n + "aProjection", t.a, C, Hd); lin(n + "bProjection", t.b, C, Hd);
    lin(n + "outProjection", t.out, Hd, C);
  };
  const std::string D = "f/diffusion/", E = "f/diffusionAtomEncoder", Dd = "f/diffusionAtomDecoder";
  const int Cz = m.Cz, Ct = m.Ct;
  ln(D + "zInputNorm", m.zInLn, 2 * Cz); lin(D + "zProjection", m.zProj, 2 * Cz, Cz);
  lin("f/featuriser/relPos", m.relPos, 139, Cz);
  for (int l = 0; l < 2; ++l) tr(D + "zTransitions/" + std::to_string(l) + "/", m.zT[l], Cz, pairHd);
  ln(D + "sInputNorm", m.sInLn, m.Si); lin(D + "sProjection", m.sProj, m.Si, Ct);
  f(D + "fourier/weights", m.fw, m.nf); f(D + "fourier/offsets", m.fb, m.nf);
  ln(D + "noiseNorm", m.noiseLn, m.nf); lin(D + "noiseProjection", m.noiseProj, m.nf, Ct);
  for (int l = 0; l < 2; ++l) tr(D + "sTransitions/" + std::to_string(l) + "/", m.sT[l], Ct, singleHd);
  ln(D + "stepNorm", m.stepLn, Ct); lin(D + "singleToToken", m.singleToToken, Ct, Ct);
  m.blocks.assign(nb, TokenBlock{});
  for (int b = 0; b < nb; ++b) {
    const std::string B = D + "tokenBlocks/" + std::to_string(b) + "/";
    TokenBlock& k = m.blocks[b];
    ln(B + "attention/pair", k.pairLn, Cz, "NormScale", "NormOffset");
    lin(B + "attention/pairBiasWeights", k.pairBias, Cz, m.H);
    auto ada = [&](const std::string& n, AdaLN& a) {
      f(n + "singleScale", a.scale, Ct); lin(n + "gateWeights", a.gate, Ct, Ct); f(n + "gateBias", a.gateBias, Ct);
      lin(n + "shiftWeights", a.shift, Ct, Ct);
    };
    ada(B + "attention/adaln/", k.attnAda); ada(B + "transition/adaln/", k.trAda);
    lin(B + "attention/queryWeights", k.q, Ct, Ct); k.q.hasBias = true; f(B + "attention/queryBias", k.q.b, Ct);
    lin(B + "attention/kvWeights", k.kv, Ct, 2 * Ct); lin(B + "attention/gateWeights", k.gate, Ct, Ct);
    lin(B + "attention/outWeights", k.out, Ct, Ct);
    lin(B + "attention/outGateWeights", k.attnOg, Ct, Ct); f(B + "attention/outGateBias", k.attnOgB, Ct);
    lin(B + "transition/swishWeights", k.swish, Ct, 2 * m.Hd); lin(B + "transition/outWeights", k.trOut, m.Hd, Ct);
    lin(B + "transition/outGateWeights", k.trOg, Ct, Ct); f(B + "transition/outGateBias", k.trOgB, Ct);
  }
  ln(D + "tokenNorm", m.tokenLn, Ct);
  lin(E + "/linear", m.encLinear, 389, m.Ca); ln(E + "/norm", m.encLn, m.Ca);
  lin(E + "/coordsLinear", m.coords, 6, m.Ca); lin(E + "/toToken", m.toToken, m.Ca, Ct);
  m.enc.C = m.dec.C = m.Ca; m.enc.hidden = m.dec.hidden = atomHidden; m.enc.hw = m.dec.hw = 64;
  forEachParam(m.enc, E, atomBlocks, f);
  lin(Dd + "/tokenToAtom", m.tokenToAtom, Ct, m.Ca);
  forEachParam(m.dec, Dd, atomBlocks, f);
  ln(Dd + "/norm", m.decLn, m.Ca); lin(Dd + "/outputLinear", m.outLin, m.Ca, 3);
}

struct TrSave { LnSave ln; real *xn, *a, *b; };
inline TrSave trForward(Transition& t, const real* x, real* y, size_t rows) {   // y = x + out(silu(a LN x) * b LN x)
  TrSave s{};
  GK(cudaMemcpyAsync(y, x, rows * t.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.xn = ARENA.get(rows * t.C); s.ln = lnForward(t.ln, x, s.xn, rows);
  s.a = ARENA.get(rows * t.Hd); t.a.forward(s.xn, s.a, rows);
  s.b = ARENA.get(rows * t.Hd); t.b.forward(s.xn, s.b, rows);
  real* g = ARENA.get(rows * 2 * t.Hd);         // [silu(a) | b] -> swiglu's layout
  catK<<<blocks(rows * 2 * t.Hd), 256, 0, STREAM>>>(s.a, t.Hd, s.b, t.Hd, g, rows);
  real* h = ARENA.get(rows * t.Hd); swigluK<<<blocks(rows * t.Hd), 256, 0, STREAM>>>(g, h, rows, t.Hd);
  t.out.forward(h, y, rows, 1);
  return s;
}
// dy -> dx (added: the branch; dx may be dy itself, whose residual it then already holds)
inline void trBackward(Transition& t, const TrSave& s, const real* dy, real* dx, size_t rows) {
  Scratch scratch;
  real* g = ARENA.get(rows * 2 * t.Hd);
  catK<<<blocks(rows * 2 * t.Hd), 256, 0, STREAM>>>(s.a, t.Hd, s.b, t.Hd, g, rows);
  real* h = ARENA.get(rows * t.Hd); swigluK<<<blocks(rows * t.Hd), 256, 0, STREAM>>>(g, h, rows, t.Hd);
  real* dh = ARENA.get(rows * t.Hd); t.out.backward(h, dy, dh, rows);
  real* dg = ARENA.get(rows * 2 * t.Hd); swigluBwdK<<<blocks(rows * t.Hd), 256, 0, STREAM>>>(g, dh, dg, rows, t.Hd);
  real *da = ARENA.zeros(rows * t.Hd), *db = ARENA.zeros(rows * t.Hd);
  splitK<<<blocks(rows * 2 * t.Hd), 256, 0, STREAM>>>(dg, t.Hd, t.Hd, da, db, rows);
  real* dxn = ARENA.get(rows * t.C); t.a.backward(s.xn, da, dxn, rows); t.b.backward(s.xn, db, dxn, rows, true);
  lnBackward(t.ln, s.ln, dxn, dx, rows, true);
}
// one token block's saves
struct TokSave {
  real *sna, *snt, *ga, *sha, *gt, *sht, *ogA, *ogT, *an, *x, *q, *kv, *g, *ctx, *cg, *o, *a1, *an2, *x2, *w, *sg, *o2;
  LnSave l1, l2;
  real* lse = nullptr;   // the attention's logit max and log-sum, kept for its backward
};
struct TokenCtx { const real* single; const real* sn; const real* bias; int T; };     // sn: LN(single), affine-free
inline Sdpa tokenSdpa(const Ef2Denoiser& m, const real* bias, real* grad) {
  Sdpa a; a.B = 1; a.H = m.H; a.Q = a.K = m.T; a.D = m.Ct / m.H; a.scale = 1 / sqrt((real)a.D);
  a.bias[0] = Bias{bias, 0, (long long)m.T * m.T, m.T, grad};
  return a;
}
inline TokSave tokenForward(Ef2Denoiser& m, TokenBlock& k, const TokenCtx& c, const real* a, real* out) {
  TokSave s{};
  const int T = c.T, C = m.Ct; const size_t TC = (size_t)T * C;
  LayerNorm plain; plain.C = C;
  auto ada = [&](AdaLN& ad, real*& sn, real*& g, real*& sh) {
    sn = ARENA.get(TC); mulVecK<<<blocks(TC), 256, 0, STREAM>>>(c.sn, ad.scale.w, sn, T, C);
    g = ARENA.get(TC); ad.gate.forward(sn, g, T);
    sh = ARENA.get(TC); ad.shift.forward(sn, sh, T);
  };
  ada(k.attnAda, s.sna, s.ga, s.sha); ada(k.trAda, s.snt, s.gt, s.sht);
  s.ogA = ARENA.get(TC); k.attnOg.forward(c.single, s.ogA, T);
  s.ogT = ARENA.get(TC); k.trOg.forward(c.single, s.ogT, T);
  // attention
  s.an = ARENA.get(TC); s.l1 = lnForward(plain, a, s.an, T);
  s.x = ARENA.get(TC); sigGateK<<<blocks(TC), 256, 0, STREAM>>>(s.ga, k.attnAda.gateBias.w, s.an, s.sha, s.x, T, C, false);
  s.q = ARENA.get(TC); k.q.forward(s.x, s.q, T);
  s.kv = ARENA.get(TC * 2); k.kv.forward(s.x, s.kv, T);
  s.g = ARENA.get(TC); k.gate.forward(s.x, s.g, T);
  s.ctx = ARENA.get(TC);
  { const Sdpa sd_ = tokenSdpa(m, c.bias, nullptr); s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q); sdpaForward(sd_, s.q, C, s.kv, 2 * C, s.kv + C, 2 * C, s.ctx, C, s.lse); }
  s.cg = ARENA.get(TC); sigGateK<<<blocks(TC), 256, 0, STREAM>>>(s.g, ARENA.zeros(C), s.ctx, nullptr, s.cg, T, C, false);
  s.o = ARENA.get(TC); k.out.forward(s.cg, s.o, T);
  s.a1 = cloneR(a, TC); sigGateK<<<blocks(TC), 256, 0, STREAM>>>(s.ogA, k.attnOgB.w, s.o, nullptr, s.a1, T, C, true);
  // transition
  s.an2 = ARENA.get(TC); s.l2 = lnForward(plain, s.a1, s.an2, T);
  s.x2 = ARENA.get(TC); sigGateK<<<blocks(TC), 256, 0, STREAM>>>(s.gt, k.trAda.gateBias.w, s.an2, s.sht, s.x2, T, C, false);
  s.w = ARENA.get((size_t)T * 2 * m.Hd); k.swish.forward(s.x2, s.w, T);
  s.sg = ARENA.get((size_t)T * m.Hd); swigluK<<<blocks((size_t)T * m.Hd), 256, 0, STREAM>>>(s.w, s.sg, T, m.Hd);
  s.o2 = ARENA.get(TC); k.trOut.forward(s.sg, s.o2, T);
  GK(cudaMemcpyAsync(out, s.a1, TC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  sigGateK<<<blocks(TC), 256, 0, STREAM>>>(s.ogT, k.trOgB.w, s.o2, nullptr, out, T, C, true);
  return s;
}
// dout -> da (written), dsingle, dsn (added), dbias (added: [H, T, T])
inline void tokenBackward(Ef2Denoiser& m, TokenBlock& k, const TokenCtx& c, const real* a, const TokSave& s, const real* dout,
                          real* da, real* dsingle, real* dsn, real* dbias) {
  Scratch scratch;
  const int T = c.T, C = m.Ct; const size_t TC = (size_t)T * C;
  LayerNorm plain; plain.C = C;
  real* zeroB = ARENA.zeros(C);
  // out = a1 + sig(ogT + b) o2
  real* da1 = cloneR(dout, TC);
  real *dogT = ARENA.get(TC), *do2 = ARENA.zeros(TC);
  sigGateBwdK<<<blocks(TC), 256, 0, STREAM>>>(s.ogT, k.trOgB.w, s.o2, dout, dogT, do2, T, C);
  colSum(k.trOgB.g, dogT, T, C);
  k.trOg.backward(c.single, dogT, dsingle, T, true);
  real* dsg = ARENA.get((size_t)T * m.Hd); k.trOut.backward(s.sg, do2, dsg, T);
  real* dw = ARENA.get((size_t)T * 2 * m.Hd); swigluBwdK<<<blocks((size_t)T * m.Hd), 256, 0, STREAM>>>(s.w, dsg, dw, T, m.Hd);
  real* dx2 = ARENA.get(TC); k.swish.backward(s.x2, dw, dx2, T);
  // x2 = sig(gt + bg) an2 + sht
  real *dgt = ARENA.get(TC), *dan2 = ARENA.zeros(TC);
  sigGateBwdK<<<blocks(TC), 256, 0, STREAM>>>(s.gt, k.trAda.gateBias.w, s.an2, dx2, dgt, dan2, T, C);
  colSum(k.trAda.gateBias.g, dgt, T, C);
  real* dsnt = ARENA.get(TC); k.trAda.gate.backward(s.snt, dgt, dsnt, T); k.trAda.shift.backward(s.snt, dx2, dsnt, T, true);
  mulVecBwdK<<<blocks(C, 64), 64, 0, STREAM>>>(c.sn, k.trAda.scale.w, dsnt, dsn, k.trAda.scale.g, T, C);
  lnBackward(plain, s.l2, dan2, da1, T, true);
  // a1 = a + sig(ogA + b) o
  real* dA = cloneR(da1, TC);
  real *dogA = ARENA.get(TC), *dO = ARENA.zeros(TC);
  sigGateBwdK<<<blocks(TC), 256, 0, STREAM>>>(s.ogA, k.attnOgB.w, s.o, da1, dogA, dO, T, C);
  colSum(k.attnOgB.g, dogA, T, C);
  k.attnOg.backward(c.single, dogA, dsingle, T, true);
  real* dcg = ARENA.get(TC); k.out.backward(s.cg, dO, dcg, T);
  real *dg = ARENA.get(TC), *dctx = ARENA.zeros(TC);
  sigGateBwdK<<<blocks(TC), 256, 0, STREAM>>>(s.g, zeroB, s.ctx, dcg, dg, dctx, T, C);
  real *dq = ARENA.get(TC), *dkv = ARENA.get(TC * 2);
  sdpaBackward(tokenSdpa(m, c.bias, dbias), s.q, C, s.kv, 2 * C, s.kv + C, 2 * C, dctx, C, dq, C, dkv, 2 * C, dkv + C, 2 * C, false, false, false, s.ctx, C, s.lse);
  real* dx = ARENA.get(TC);
  k.q.backward(s.x, dq, dx, T); k.kv.backward(s.x, dkv, dx, T, true); k.gate.backward(s.x, dg, dx, T, true);
  real *dga = ARENA.get(TC), *dan = ARENA.zeros(TC);
  sigGateBwdK<<<blocks(TC), 256, 0, STREAM>>>(s.ga, k.attnAda.gateBias.w, s.an, dx, dga, dan, T, C);
  colSum(k.attnAda.gateBias.g, dga, T, C);
  real* dsna = ARENA.get(TC); k.attnAda.gate.backward(s.sna, dga, dsna, T); k.attnAda.shift.backward(s.sna, dx, dsna, T, true);
  mulVecBwdK<<<blocks(C, 64), 64, 0, STREAM>>>(c.sn, k.attnAda.scale.w, dsna, dsn, k.attnAda.scale.g, T, C);
  lnBackward(plain, s.l1, dan, dA, T, true);
  GK(cudaMemcpyAsync(da, dA, TC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}

// the batch's atoms and tokens
struct Ef2Batch {
  AtomLayout L;
  const real* feat;                     // [A, 389] atom features
  const int *tokStart, *tokAtoms, *atomToTok;
  const int *ri, *asym, *sym, *ent, *ti;
  int T;
};

#ifndef GRAD_F64
template <bool FX>
__global__ void ef2LnBwdBfK(const bf* __restrict__ xb, const bf* __restrict__ dy, const float* __restrict__ g,
                            const float* __restrict__ rstd, float* __restrict__ dx, float* __restrict__ dg,
                            float* __restrict__ db, size_t rows, int C, bool accumulate,
                            unsigned long long* fg = nullptr, unsigned long long* fb = nullptr) {
  extern __shared__ __align__(8) unsigned char shRaw[];
  float* sh = reinterpret_cast<float*>(shRaw);
  unsigned long long* shF = reinterpret_cast<unsigned long long*>(shRaw);
  for (int c = threadIdx.x; c < 2 * C; c += blockDim.x) {
    if constexpr (FX) { shF[c] = 0; } else { sh[c] = 0.f; }
  }
  __syncthreads();
  int warps = blockDim.x / 32, lane = threadIdx.x & 31;
  for (size_t r = (size_t)blockIdx.x * warps + threadIdx.x / 32; r < rows; r += (size_t)gridDim.x * warps) {
    const bf *xr = xb + r * C, *dr = dy + r * C;
    float rs = rstd[r], s1 = 0.f, s2 = 0.f;
    for (int c = lane; c < C; c += 32) {
      float xh = __bfloat162float(xr[c]) * rs, dv = __bfloat162float(dr[c]);
      float dh = dv * (g ? g[c] : 1.f);
      s1 += dh; s2 += dh * xh;
      if constexpr (FX) {
        atomicAdd(&shF[c], (unsigned long long)__double2ll_rn((double)(dv * xh) * FIXED_GRAD));
        atomicAdd(&shF[C + c], (unsigned long long)__double2ll_rn((double)dv * FIXED_GRAD));
      } else {
        atomicAdd(&sh[c], dv * xh);
        atomicAdd(&sh[C + c], dv);
      }
    }
    for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
    s1 /= C; s2 /= C;
    for (int c = lane; c < C; c += 32) {
      float xh = __bfloat162float(xr[c]) * rs, dv = __bfloat162float(dr[c]);
      float v = rs * (dv * (g ? g[c] : 1.f) - s1 - xh * s2);
      dx[r * C + c] = accumulate ? dx[r * C + c] + v : v;
    }
  }
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    if constexpr (FX) {
      if (dg) atomicAdd(fg + c, shF[c]);
      if (db) atomicAdd(fb + c, shF[C + c]);
    } else {
      if (dg) atomicAdd(&dg[c], sh[c]);
      if (db) atomicAdd(&db[c], sh[C + c]);
    }
  }
}
inline void ef2AffineLnBwdBf(LayerNorm& ln, const LnSave& s, const bf* dy, float* dx, size_t rows, bool accumulate) {
  if (lnBackwardBf(ln, s, dy, dx, rows, accumulate)) return;
  Scratch sc;
  const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 8), 1024);
  const bf* xb = static_cast<const bf*>(s.xb);
  const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C);
  if (DETERMINISTIC) {
    unsigned long long *g8 = fg.fx(), *b8 = fb.fx();
    ef2LnBwdBfK<true><<<gr, 256, 2 * (size_t)ln.C * sizeof(unsigned long long), STREAM>>>(
        xb, dy, ln.g.w, s.rstd, dx, ln.g.g, ln.b.g, rows, ln.C, accumulate, g8, b8);
    fg.finish(); fb.finish();
    return;
  }
  ef2LnBwdBfK<false><<<gr, 256, 2 * (size_t)ln.C * sizeof(float), STREAM>>>(
      xb, dy, ln.g.w, s.rstd, dx, ln.g.g, ln.b.g, rows, ln.C, accumulate);
}
template <class DY>
__global__ void plainLnBwdBfK(const bf* __restrict__ xhat, const float* __restrict__ rstd, const DY* __restrict__ dy,
                              float* __restrict__ dx, size_t rows, int C, bool accumulate) {
  int warps = blockDim.x / 32, lane = threadIdx.x & 31;
  size_t r = (size_t)blockIdx.x * warps + threadIdx.x / 32;
  if (r >= rows) return;
  const bf* xh = xhat + r * C;
  const DY* dr = dy + r * C;
  float rs = rstd[r], s1 = 0.f, s2 = 0.f;
  for (int c = lane; c < C; c += 32) {
    float h = __bfloat162float(xh[c]), d = ldr(dr + c);
    s1 += d; s2 += d * h;
  }
  for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
  s1 /= C; s2 /= C;
  for (int c = lane; c < C; c += 32) {
    float h = __bfloat162float(xh[c]), d = ldr(dr + c);
    float v = rs * (d - s1 - h * s2);
    dx[r * C + c] = accumulate ? dx[r * C + c] + v : v;
  }
}

// [zTrunk | onehot(rel) @ relPos] without materialising the 139-column one-hot matrix
__global__ void joinPairRelK(const float* __restrict__ zTrunk, const float* __restrict__ wRel,
                             const int* __restrict__ ri, const int* __restrict__ asym, const int* __restrict__ sym,
                             const int* __restrict__ ent, const int* __restrict__ ti,
                             float* __restrict__ joined, int T, int Cz) {
  const size_t P = (size_t)T * T;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * 2 * Cz) return;
  size_t p = t / (2 * Cz); int c = (int)(t % (2 * Cz));
  if (c < Cz) { joined[t] = zTrunk[p * Cz + c]; return; }
  c -= Cz;
  int i = (int)(p / T), j = (int)(p % T);
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  bool sameChain = asym[i] == asym[j], sameRes = ri[i] == ri[j];
  int b0 = sameChain ? clip(ri[i] - ri[j] + 32, 64) : 65;
  int b1 = sameChain && sameRes ? clip(ti[i] - ti[j] + 32, 64) : 65;
  int b3 = sameChain ? 5 : clip(sym[i] - sym[j] + 2, 4);
  float v = wRel[(size_t)b0 * Cz + c] + wRel[(size_t)(66 + b1) * Cz + c] + wRel[(size_t)(133 + b3) * Cz + c];
  if (ent[i] == ent[j]) v += wRel[(size_t)132 * Cz + c];
  joined[t] = v;
}
template <bool FX>
__global__ void splitRelPosBwdK(const float* __restrict__ dj, int T, int Cz, const int* __restrict__ ri,
                                const int* __restrict__ asym, const int* __restrict__ sym,
                                const int* __restrict__ ent, const int* __restrict__ ti,
                                float* __restrict__ dzTrunk, float* __restrict__ dWrel,
                                unsigned long long* fx = nullptr) {
  __shared__ union { float f[139][32]; unsigned long long u[139][32]; } sh;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int c = blockIdx.y * 32 + lane;
  for (int r = threadIdx.x; r < 139 * 32; r += blockDim.x) {
    if constexpr (FX) {
      sh.u[r >> 5][r & 31] = 0ull;
    } else {
      sh.f[r >> 5][r & 31] = 0.f;
    }
  }
  __syncthreads();
  const size_t P = (size_t)T * T;
  if (c < Cz) {
    auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
    for (size_t p = (size_t)blockIdx.x * warps + warp; p < P; p += (size_t)gridDim.x * warps) {
      if (dzTrunk) dzTrunk[p * Cz + c] += dj[p * 2 * Cz + c];
      if (dWrel) {
        int i = (int)(p / T), j = (int)(p % T);
        bool sameChain = asym[i] == asym[j], sameRes = ri[i] == ri[j];
        int b0 = sameChain ? clip(ri[i] - ri[j] + 32, 64) : 65;
        int b1 = sameChain && sameRes ? clip(ti[i] - ti[j] + 32, 64) : 65;
        int b3 = sameChain ? 5 : clip(sym[i] - sym[j] + 2, 4);
        float g = dj[p * 2 * Cz + Cz + c];
        if constexpr (FX) {
          unsigned long long ug = (unsigned long long)__double2ll_rn((double)g * FIXED_GRAD);
          atomicAdd(&sh.u[b0][lane], ug);
          atomicAdd(&sh.u[66 + b1][lane], ug);
          if (ent[i] == ent[j]) atomicAdd(&sh.u[132][lane], ug);
          atomicAdd(&sh.u[133 + b3][lane], ug);
        } else {
          atomicAdd(&sh.f[b0][lane], g);
          atomicAdd(&sh.f[66 + b1][lane], g);
          if (ent[i] == ent[j]) atomicAdd(&sh.f[132][lane], g);
          atomicAdd(&sh.f[133 + b3][lane], g);
        }
      }
    }
  }
  __syncthreads();
  if (!dWrel || c >= Cz) return;
  for (int b = warp; b < 139; b += warps) {
    if constexpr (FX) {
      unsigned long long v = sh.u[b][lane];
      if (v) atomicAdd(fx + (size_t)b * Cz + c, v);
    } else {
      float v = sh.f[b][lane];
      if (v != 0.f) atomicAdd(&dWrel[(size_t)b * Cz + c], v);
    }
  }
}

// BF16 transition: packed [a | b] projection into swigluBf's layout directly (no catK / splitK)
struct TrSaveBf { LnSave ln; bf *xb, *ab, *hb; };
// LayerNorm saves centered BF16 inputs before the residual GEMM updates x.
inline TrSaveBf trForwardBf(Transition& t, float* x, size_t rows) {
  TrSaveBf s{};
  s.xb = bfGet(rows * t.C); s.ln = lnForward(t.ln, x, s.xb, rows, true);
  s.ab = bfGet(rows * 2 * t.Hd);
  {
    Scratch sc;
    const Linear* L[2] = {&t.a, &t.b};
    bf* Wab = ef2PackWeights(L, 2);
    mmBf(s.xb, Wab, s.ab, (int)rows, t.C, 2 * t.Hd);
  }
  s.hb = bfGet(rows * t.Hd);
  swigluBf(s.ab, s.hb, rows, t.Hd);
  linearFwdBf(t.out, s.hb, x, rows, 1.f);
  return s;
}
inline void trBackwardBf(Transition& t, const TrSaveBf& s, float* dx, size_t rows) {
  Scratch scratch;
  bf* dab = bfGet(rows * 2 * t.Hd);
  {
    Scratch sc;
    const bf* dyb = toBf(dx, rows * t.C);
    bf* dhb = bfGet(rows * t.Hd);
    linearBwdBf(t.out, s.hb, dyb, dhb, rows);
    swigluBwdBf(s.ab, dhb, dab, rows, t.Hd);
  }
  const Linear* L[2] = {&t.a, &t.b};
  bf* Wab = ef2PackWeights(L, 2);
  if (anyGrad(L, 2)) {
    float* dW = ARENA.get((size_t)t.C * 2 * t.Hd);
    mmATBf(s.xb, dab, dW, (int)rows, t.C, 2 * t.Hd, 0.f);
    ef2UnpackGrads(L, 2, dW);
  }
  bf* dxn = bfGet(rows * t.C);
  mmBTBf(dab, Wab, dxn, (int)rows, t.C, 2 * t.Hd);
  ef2AffineLnBwdBf(t.ln, s.ln, dxn, dx, rows, true);
}

// Fused multi-block pair biases: LN_k(pair) W_k = xhat (g_k * W_k) + (b_k @ W_k), one LN + one GEMM for up to 16 blocks
struct PairBiasPack {
  const float *g[16], *b[16], *w[16];
  float *dg[16], *db[16], *dw[16];
  int cnt, Cz, H;
};
__global__ void packPairBiasK(PairBiasPack p, bf* __restrict__ Weff, float* __restrict__ beff) {
  const int NH = p.cnt * p.H;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= NH) return;
  const int k = col / p.H, h = col % p.H;
  float bs = 0.f;
  for (int c = 0; c < p.Cz; ++c) {
    float wv = p.w[k][c * p.H + h];
    Weff[c * NH + col] = __float2bfloat16(p.g[k][c] * wv);
    if (beff) bs += p.b[k][c] * wv;
  }
  if (beff) beff[col] = bs;
}
// Transpose [pair, block*head] to head-major FP32 for attention, or the
// reverse to BF16 for backward. Keep the long pair axis on grid.x both ways.
template <typename Out>
__global__ void pairBiasTransposeK(const float* __restrict__ in, const float* __restrict__ beff,
                                   Out* __restrict__ out, size_t P, int NH) {
  constexpr bool forward = sizeof(Out) == sizeof(float);
  __shared__ float tile[32][33];
  const size_t p0 = (size_t)blockIdx.x * 32, h0 = (size_t)blockIdx.y * 32;
  const size_t rows = forward ? P : (size_t)NH, cols = forward ? (size_t)NH : P;
  const size_t r0 = forward ? p0 : h0, c0 = forward ? h0 : p0;
  const int x = threadIdx.x;
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    if (r0 + y < rows && c0 + x < cols) {
      float v = in[(r0 + y) * cols + c0 + x];
      if constexpr (forward) v += beff[c0 + x];
      tile[y][x] = v;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    if (r0 + x < rows && c0 + y < cols) {
      const size_t i = (c0 + y) * rows + r0 + x;
      if constexpr (forward) out[i] = tile[x][y];
      else out[i] = __float2bfloat16(tile[x][y]);
    }
  }
}
template <typename Out>
inline void transposePairBias(const float* in, const float* beff, Out* out, size_t P, int NH) {
  dim3 gr((unsigned)((P + 31) / 32), (unsigned)((NH + 31) / 32));
  pairBiasTransposeK<<<gr, dim3(32, 8), 0, STREAM>>>(in, beff, out, P, NH);
}
__global__ void unpackPairBiasGradsK(PairBiasPack p, const float* __restrict__ dWEff, const float* __restrict__ dbEff) {
  const int NH = p.cnt * p.H;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= p.cnt * p.Cz) return;
  int k = idx / p.Cz, c = idx % p.Cz;
  float sg = 0.f, sb = 0.f, gk = p.g[k][c], bk = p.b[k][c];
  for (int h = 0; h < p.H; ++h) {
    int col = k * p.H + h;
    float dwT = dWEff[c * NH + col], dbT = dbEff[col], wv = p.w[k][c * p.H + h];
    if (p.dw[k]) p.dw[k][c * p.H + h] += gk * dwT + bk * dbT;
    sg += wv * dwT;
    sb += wv * dbT;
  }
  if (p.dg[k]) p.dg[k][c] += sg;
  if (p.db[k]) p.db[k][c] += sb;
}
inline PairBiasPack makePairBiasPack(Ef2Denoiser& m, int k0, int cnt) {
  PairBiasPack p{};
  p.cnt = cnt; p.Cz = m.Cz; p.H = m.H;
  for (int i = 0; i < cnt; ++i) {
    TokenBlock& bk = m.blocks[k0 + i];
    p.g[i] = bk.pairLn.g.w; p.b[i] = bk.pairLn.b.w; p.w[i] = bk.pairBias.w.w;
    p.dg[i] = bk.pairLn.g.g; p.db[i] = bk.pairLn.b.g; p.dw[i] = bk.pairBias.w.g;
  }
  return p;
}

// BF16 token block kernels & saves
__global__ void mulVecBfK(const float* __restrict__ x, const float* __restrict__ v, bf* __restrict__ y, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) y[t] = __float2bfloat16(x[t] * v[t % C]);
}
// gsh [rows, 2C] = [gate | shift] (FP32 from Tensor Cores): out = bf16(sigmoid(gate + gb) * x + shift)
__global__ void adaSigGateToBfK(const float* __restrict__ gsh, const float* __restrict__ gb, const bf* __restrict__ x,
                                bf* __restrict__ out, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = gsh[r * 2 * C + c] + gb[c];
  float sh = gsh[r * 2 * C + C + c];
  out[t] = __float2bfloat16(__bfloat162float(x[t]) / (1.f + __expf(-g)) + sh);
}
__global__ void adaSigGateBwdF32ToBfK(const float* __restrict__ gsh, const float* __restrict__ gb, const bf* __restrict__ x,
                                      const float* __restrict__ dy, bf* __restrict__ dgsh, float* __restrict__ dgateF,
                                      float* __restrict__ dx, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = gsh[r * 2 * C + c] + gb[c];
  float s = 1.f / (1.f + __expf(-g)), d = dy[t];
  float dg = d * __bfloat162float(x[t]) * s * (1.f - s);
  dgateF[t] = dg;
  dgsh[r * 2 * C + c] = __float2bfloat16(dg);
  dgsh[r * 2 * C + C + c] = __float2bfloat16(d);
  dx[t] = d * s;
}
// out = base + sigmoid(og[r * ld + off + c] + gb[c]) * x[t]
// The transition gate accumulates into base in place. Each thread owns one element.
__global__ void outGateAddF32K(const float* base, const float* __restrict__ og, int off, int ld,
                               const float* __restrict__ gb, const float* __restrict__ x, float* out,
                               size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = og[r * ld + off + c] + gb[c];
  out[t] = base[t] + x[t] / (1.f + __expf(-g));
}
__global__ void outGateBwdF32ToBfK(const float* __restrict__ dout, const float* __restrict__ og, int off, int ld,
                                   const float* __restrict__ gb, const float* __restrict__ x, bf* __restrict__ dogBf,
                                   float* __restrict__ dogF, int ldd, bf* __restrict__ dx, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = og[r * ld + off + c] + gb[c];
  float s = 1.f / (1.f + __expf(-g)), d = dout[t];
  float dg = d * x[t] * s * (1.f - s);
  dogF[r * ldd + off + c] = dg;
  dogBf[r * ldd + off + c] = __float2bfloat16(dg);
  dx[t] = __float2bfloat16(d * s);
}

struct TokSaveBf {
  bf *sna, *snt, *an, *x, *qkvg, *o, *cg, *an2, *x2, *w, *sg;
  float *gsha, *gsht, *ogAT, *oProj, *o2;
  LnSave l1, l2;
  float* lse = nullptr;
};
inline TokSaveBf tokenForwardBf(Ef2Denoiser& m, TokenBlock& k, const float* snF, const bf* singleBf,
                                const float* bias, const float* a, float* out, int T) {
  TokSaveBf s{};
  const int C = m.Ct; const size_t TC = (size_t)T * C;
  LayerNorm plain; plain.C = C;
  auto ada = [&](AdaLN& ad, bf*& sn, float*& gsh) {
    sn = bfGet(TC); mulVecBfK<<<blocks(TC), 256, 0, STREAM>>>(snF, ad.scale.w, sn, T, C);
    gsh = ARENA.get(TC * 2);
    Scratch sc;
    const Linear* L[2] = {&ad.gate, &ad.shift};
    bf* W = ef2PackWeights(L, 2);
    mmBf(sn, W, gsh, T, C, 2 * C);
  };
  ada(k.attnAda, s.sna, s.gsha);
  ada(k.trAda, s.snt, s.gsht);
  s.ogAT = ARENA.get(TC * 2);
  {
    Scratch sc;
    const Linear* L[2] = {&k.attnOg, &k.trOg};
    bf* W = ef2PackWeights(L, 2);
    mmBf(singleBf, W, s.ogAT, T, C, 2 * C);
  }
  s.an = bfGet(TC); s.l1 = lnForward(plain, a, s.an, T, false);
  s.x = bfGet(TC); adaSigGateToBfK<<<blocks(TC), 256, 0, STREAM>>>(s.gsha, k.attnAda.gateBias.w, s.an, s.x, T, C);
  s.qkvg = bfGet(TC * 4);
  {
    Scratch sc;
    const Linear* L[3] = {&k.q, &k.kv, &k.gate};
    bf* bq = nullptr; bf* Wq = packLinears(L, 3, &bq);
    if (bq) ltLinear(s.x, Wq, false, bq, false, s.qkvg, T, C, 4 * C, 0.f);
    else mmBf(s.x, Wq, s.qkvg, T, C, 4 * C);
  }
  gateSigLdBfK<<<blocks(TC), 256, 0, STREAM>>>(s.qkvg + 3 * C, T, C, 4 * C);
  s.o = bfGet(TC);
  {
    const Sdpa sd_ = tokenSdpa(m, bias, nullptr);
    s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q);
    sdpaForwardBf(sd_, s.qkvg, 4 * C, s.qkvg + C, 4 * C, s.qkvg + 2 * C, 4 * C, s.o, C, s.lse);
  }
  s.cg = bfGet(TC); gateMulBfK<<<blocks(TC), 256, 0, STREAM>>>(s.cg, s.o, s.qkvg + 3 * C, T, C, 4 * C);
  s.oProj = ARENA.get(TC); linearFwdBf(k.out, s.cg, s.oProj, T);
  outGateAddF32K<<<blocks(TC), 256, 0, STREAM>>>(a, s.ogAT, 0, 2 * C, k.attnOgB.w, s.oProj, out, T, C);
  s.an2 = bfGet(TC); s.l2 = lnForward(plain, out, s.an2, T, false);
  s.x2 = bfGet(TC); adaSigGateToBfK<<<blocks(TC), 256, 0, STREAM>>>(s.gsht, k.trAda.gateBias.w, s.an2, s.x2, T, C);
  s.w = bfGet((size_t)T * 2 * m.Hd); linearFwdBf(k.swish, s.x2, s.w, T);
  s.sg = bfGet((size_t)T * m.Hd); swigluBf(s.w, s.sg, T, m.Hd);
  s.o2 = ARENA.get(TC); linearFwdBf(k.trOut, s.sg, s.o2, T);
  outGateAddF32K<<<blocks(TC), 256, 0, STREAM>>>(out, s.ogAT, C, 2 * C, k.trOgB.w, s.o2, out, T, C);
  return s;
}
inline void tokenBackwardBf(Ef2Denoiser& m, TokenBlock& k, const float* snF, const bf* singleBf, const float* bias,
                            const TokSaveBf& s, const float* dout, float* da, float* dsingle, float* dsn,
                            float* dbias, int T) {
  Scratch scratch;
  const int C = m.Ct; const size_t TC = (size_t)T * C;
  float* da1 = cloneR(dout, TC);
  bf *dogAT = bfGet(TC * 2), *do2 = bfGet(TC);
  float* dogATF = ARENA.get(TC * 2);
  outGateBwdF32ToBfK<<<blocks(TC), 256, 0, STREAM>>>(dout, s.ogAT, C, 2 * C, k.trOgB.w, s.o2, dogAT, dogATF, 2 * C, do2, T, C);
  bf* dsg = bfGet((size_t)T * m.Hd); linearBwdBf(k.trOut, s.sg, do2, dsg, T);
  bf* dw = bfGet((size_t)T * 2 * m.Hd); swigluBwdBf(s.w, dsg, dw, T, m.Hd);
  float* dx2 = ARENA.get(TC); linearBwdBf(k.swish, s.x2, dw, dx2, T);
  bf* dgsht = bfGet(TC * 2);
  float *dgateF = ARENA.get(TC), *dan2 = ARENA.get(TC);
  adaSigGateBwdF32ToBfK<<<blocks(TC), 256, 0, STREAM>>>(s.gsht, k.trAda.gateBias.w, s.an2, dx2, dgsht, dgateF, dan2, T, C);
  colSum(k.trAda.gateBias.g, dgateF, T, C);
  {
    const Linear* L[2] = {&k.trAda.gate, &k.trAda.shift};
    bf* W = ef2PackWeights(L, 2);
    if (anyGrad(L, 2)) {
      float* dW = ARENA.get((size_t)C * 2 * C);
      mmATBf(s.snt, dgsht, dW, T, C, 2 * C, 0.f);
      ef2UnpackGrads(L, 2, dW);
    }
    float* dsnt = ARENA.get(TC);
    mmBTBf(dgsht, W, dsnt, T, C, 2 * C);
    mulVecBwdK<<<blocks(C, 64), 64, 0, STREAM>>>(snF, k.trAda.scale.w, dsnt, dsn, k.trAda.scale.g, T, C);
  }
  plainLnBwdBfK<<<blocks(T, 8), 256, 0, STREAM>>>(s.an2, s.l2.rstd, dan2, da1, T, C, true);

  float* dA = cloneR(da1, TC);
  bf* dO = bfGet(TC);
  outGateBwdF32ToBfK<<<blocks(TC), 256, 0, STREAM>>>(da1, s.ogAT, 0, 2 * C, k.attnOgB.w, s.oProj, dogAT, dogATF, 2 * C, dO, T, C);
  bf* dcg = bfGet(TC); linearBwdBf(k.out, s.cg, dO, dcg, T);
  bf *dqkvg = bfGet(TC * 4), *dctx = bfGet(TC);
  float* Di = ARENA.get((size_t)T * m.H);
  gateBwdLdDiBfK<<<blocks((size_t)T * m.H * 32), 256, 0, STREAM>>>(
      dcg, s.o, s.qkvg + 3 * C, dctx, dqkvg + 3 * C, Di, T, m.H, C / m.H, 4 * C, T);
  float* dq = ARENA.get(TC);
  sdpaBackwardBf(tokenSdpa(m, bias, dbias), s.qkvg, 4 * C, s.qkvg + C, 4 * C, s.qkvg + 2 * C, 4 * C, dctx, C,
                 dq, C, dqkvg + C, 4 * C, dqkvg + 2 * C, 4 * C, nullptr, C, s.lse, Di, dqkvg, 4 * C);
  if (k.q.hasBias) colSumBf(k.q.b.g, dqkvg, T, C, 4 * C);
  float* dx = ARENA.get(TC);
  {
    const Linear* L[3] = {&k.q, &k.kv, &k.gate};
    bf* Wq = ef2PackWeights(L, 3);
    if (anyGrad(L, 3)) {
      float* dW = ARENA.get((size_t)C * 4 * C);
      mmATBf(s.x, dqkvg, dW, T, C, 4 * C, 0.f);
      ef2UnpackGrads(L, 3, dW);
    }
    mmBTBf(dqkvg, Wq, dx, T, C, 4 * C);
  }
  bf* dgsha = bfGet(TC * 2);
  float* dan = ARENA.get(TC);
  adaSigGateBwdF32ToBfK<<<blocks(TC), 256, 0, STREAM>>>(s.gsha, k.attnAda.gateBias.w, s.an, dx, dgsha, dgateF, dan, T, C);
  colSum(k.attnAda.gateBias.g, dgateF, T, C);
  {
    const Linear* L[2] = {&k.attnAda.gate, &k.attnAda.shift};
    bf* W = ef2PackWeights(L, 2);
    if (anyGrad(L, 2)) {
      float* dW = ARENA.get((size_t)C * 2 * C);
      mmATBf(s.sna, dgsha, dW, T, C, 2 * C, 0.f);
      ef2UnpackGrads(L, 2, dW);
    }
    float* dsna = ARENA.get(TC);
    mmBTBf(dgsha, W, dsna, T, C, 2 * C);
    mulVecBwdK<<<blocks(C, 64), 64, 0, STREAM>>>(snF, k.attnAda.scale.w, dsna, dsn, k.attnAda.scale.g, T, C);
  }
  plainLnBwdBfK<<<blocks(T, 8), 256, 0, STREAM>>>(s.an, s.l1.rstd, dan, dA, T, C, true);

  colSum(k.attnOgB.g, dogATF, T, C, 2 * C);
  colSum(k.trOgB.g, dogATF + C, T, C, 2 * C);
  {
    const Linear* L[2] = {&k.attnOg, &k.trOg};
    bf* W = ef2PackWeights(L, 2);
    if (anyGrad(L, 2)) {
      float* dW = ARENA.get((size_t)C * 2 * C);
      mmATBf(singleBf, dogAT, dW, T, C, 2 * C, 0.f);
      ef2UnpackGrads(L, 2, dW);
    }
    mmBTBf(dogAT, W, dsingle, T, C, 2 * C, 1.f);
  }
  GK(cudaMemcpyAsync(da, dA, TC * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
}
#endif

struct Ef2Save {
  real *rel, *joined, *jn, *pair0, *pair, *biasPB, *pn;
  std::vector<real*> biases;            // [H, T, T] each block's
  std::vector<LnSave> pairLns; std::vector<real*> pairNs;
  TrSave zt[2], st[2];
  LnSave lzin, lsin, lnoise, lstep, ltok, lenc, ldec, lsn;
  real *sinN, *sBase, *four, *fourN, *noise, *single, *sn, *snStep;
  real *encPre, *c0, *r6, *q0, *q, *tokPre, *tok, *pooled, *a0, *aOut, *aN, *pt, *qd0, *qd, *qN, *r;
  std::vector<real*> as;
  SwaRun encRun, decRun;
  real tn, inv, keep, take, t;
#ifndef GRAD_F64
  bool bfMode = false;
  bf *jnBf = nullptr, *pairHatBf = nullptr, *singleBf = nullptr, *snBf = nullptr, *snStepBf = nullptr;
  bf *qBf = nullptr, *tokBf = nullptr, *aNBf = nullptr;
  LnSave lpairPlain;
  TrSaveBf ztBf[2], stBf[2];
  std::vector<TokSaveBf> tokSavesBf;
#endif
};

#ifndef GRAD_F64
inline bool ef2CanBf16(const Ef2Denoiser& m) {
  return BF16 && m.Cz > 0 && m.Cz % 32 == 0 && m.Ct > 0 && m.Ct % 32 == 0 && m.Ca > 0 && m.Ca % 32 == 0 &&
         m.Hd > 0 && m.Hd % 8 == 0 && m.H > 0 && m.H % 2 == 0 && (m.Ct % m.H == 0) &&
         m.zT[0].Hd > 0 && m.zT[0].Hd % 8 == 0 && m.zT[1].Hd > 0 && m.zT[1].Hd % 8 == 0 &&
         m.sT[0].Hd > 0 && m.sT[0].Hd % 8 == 0 && m.sT[1].Hd > 0 && m.sT[1].Hd % 8 == 0;
}
inline Ef2Save ef2ForwardBf(Ef2Denoiser& m, const Ef2Batch& b, const float* zTrunk, const float* sInputs, const float* x,
                            float t, float* out) {
  if (b.T <= 0 || b.L.A <= 0) return Ef2Save{};
  Ef2Save s{};
  s.bfMode = true;
  const int T = b.T, A = b.L.A, Cz = m.Cz, Ct = m.Ct, Ca = m.Ca, nb = (int)m.blocks.size();
  const size_t P = (size_t)T * T, TC = (size_t)T * Ct, AC = (size_t)A * Ca;
  const float s2 = m.sigma * m.sigma, t2 = t * t;
  s.t = t; s.tn = 0.25f * logf(fmaxf(t / m.sigma, 1e-20f)); s.inv = 1.f / sqrtf(t2 + s2);
  s.keep = s2 / (s2 + t2); s.take = m.sigma * t / sqrtf(s2 + t2);
  // pair conditioning: fused [zTrunk | relPos], bf16 transitions, and algebraically fused multi-block pair biases
  s.jnBf = bfGet(P * 2 * Cz);
  {
    bf* zInXb = bfGet(P * 2 * Cz);
    s.lzin = LnSave{nullptr, ARENA.get(P), ARENA.get(P), zInXb};
    Scratch sc;
    float* joined = ARENA.get(P * 2 * Cz);
    joinPairRelK<<<blocks(P * 2 * Cz), 256, 0, STREAM>>>(zTrunk, m.relPos.w.w, b.ri, b.asym, b.sym, b.ent, b.ti, joined, T, Cz);
    lnFwdK<bf, bf><<<blocks(P, 8), 256, 0, STREAM>>>(joined, m.zInLn.g.w, m.zInLn.b.w, s.jnBf, s.lzin.mean, s.lzin.rstd,
                                                     P, m.zInLn.C, m.zInLn.eps, zInXb);
  }
  // Only the normalized BF16 values and rstd survive into pair backward.
  // Once the final norm reads the residual, reuse its storage for head-major biases.
  float* pair = ARENA.get(P * std::max((size_t)Cz, (size_t)nb * m.H));
  linearFwdBf(m.zProj, s.jnBf, pair, P);
  for (int l = 0; l < 2; ++l) s.ztBf[l] = trForwardBf(m.zT[l], pair, P);
  LayerNorm plainPair; plainPair.C = Cz;
  s.pairHatBf = bfGet(P * Cz);
  s.lpairPlain = lnForward(plainPair, pair, s.pairHatBf, P, false);
  s.lpairPlain.x = nullptr;
  float* biasesAll = pair;
  s.biases.assign(nb, nullptr);
  for (int k0 = 0; k0 < nb; k0 += 16) {
    Scratch sc;
    const int cnt = std::min(16, nb - k0), NH = cnt * m.H;
    PairBiasPack pk = makePairBiasPack(m, k0, cnt);
    bf* Weff = bfGet((size_t)Cz * NH);
    float* beff = ARENA.get(NH);
    packPairBiasK<<<blocks(NH, 64), 64, 0, STREAM>>>(pk, Weff, beff);
    float* pbAll = ARENA.get(P * NH);
    mmBf(s.pairHatBf, Weff, pbAll, (int)P, Cz, NH);
    float* dst = biasesAll + (size_t)k0 * m.H * P;
    transposePairBias(pbAll, beff, dst, P, NH);
    for (int i = 0; i < cnt; ++i) s.biases[k0 + i] = dst + (size_t)i * m.H * P;
  }
  // single conditioning
  s.sinN = ARENA.get((size_t)T * m.Si); s.lsin = lnForward(m.sInLn, sInputs, s.sinN, T);
  s.four = ARENA.get(m.nf); fourierK<<<blocks(m.nf), 256, 0, STREAM>>>(m.fw.w, m.fb.w, s.tn, s.four, m.nf);
  s.fourN = ARENA.get(m.nf); s.lnoise = lnForward(m.noiseLn, s.four, s.fourN, 1);
  s.single = ARENA.get(TC);
  m.sProj.forward(s.sinN, s.single, T);
  {
    Scratch sc;
    float* noise = ARENA.get(Ct); m.noiseProj.forward(s.fourN, noise, 1);
    addRowBroadcastK<<<blocks(TC), 256, 0, STREAM>>>(s.single, noise, T, Ct);
  }
  for (int l = 0; l < 2; ++l) s.stBf[l] = trForwardBf(m.sT[l], s.single, T);
  LayerNorm plainTok; plainTok.C = Ct;
  s.sn = ARENA.get(TC); s.lsn = lnForward(plainTok, s.single, s.sn, T);
  s.singleBf = toBf(s.single, TC);
  s.snBf = toBf(s.sn, TC);
  // encoder
  s.encPre = ARENA.get(AC); m.encLinear.forward(b.feat, s.encPre, A);
  s.c0 = ARENA.get(AC); s.lenc = lnForward(m.encLn, s.encPre, s.c0, A);
  s.r6 = ARENA.get((size_t)A * 6); coordsInK<<<blocks((size_t)A * 6), 256, 0, STREAM>>>(x, s.inv, s.r6, A);
  s.q = ARENA.get(AC);
  {
    float* q0 = cloneR(s.c0, AC); m.coords.forward(s.r6, q0, A, 1.f);
    swaStackForward(m.enc, b.L, s.c0, q0, s.q, s.encRun);
  }
  s.tokPre = ARENA.get((size_t)A * Ct); m.toToken.forward(s.q, s.tokPre, A);
  s.a0 = ARENA.get(TC);
  {
    Scratch sc;
    float* tok = ARENA.get((size_t)A * Ct);
    reluK<<<blocks((size_t)A * Ct), 256, 0, STREAM>>>(tok, s.tokPre, (size_t)A * Ct);
    poolK<<<blocks(TC), 256, 0, STREAM>>>(tok, b.tokStart, b.tokAtoms, s.a0, T, Ct);
  }
  s.snStepBf = bfGet(TC);
  s.lstep = lnForward(m.stepLn, s.single, s.snStepBf, T, true);
  linearFwdBf(m.singleToToken, s.snStepBf, s.a0, T, 1.f);
  // token blocks (bf16 saves kept: O(T) memory, no replay in backward)
  s.as.assign(nb + 1, nullptr);
  s.as[0] = s.a0;
  s.tokSavesBf.resize(nb);
  for (int k = 0; k < nb; ++k) {
    s.as[k + 1] = ARENA.get(TC);
    s.tokSavesBf[k] = tokenForwardBf(m, m.blocks[k], s.sn, s.singleBf, s.biases[k], s.as[k], s.as[k + 1], T);
  }
  s.aNBf = bfGet(TC);
  s.ltok = lnForward(m.tokenLn, s.as[nb], s.aNBf, T, true);
  s.qd = ARENA.get(AC);
  {
    float* pt = ARENA.get((size_t)T * Ca);
    linearFwdBf(m.tokenToAtom, s.aNBf, pt, T);
    float* qd0 = cloneR(s.q, AC);
    gatherTokK<<<blocks(AC), 256, 0, STREAM>>>(pt, b.atomToTok, b.L.mask, qd0, A, Ca);
    swaStackForward(m.dec, b.L, s.c0, qd0, s.qd, s.decRun);
  }
  s.qN = ARENA.get(AC); s.ldec = lnForward(m.decLn, s.qd, s.qN, A);
  s.r = ARENA.get((size_t)A * 3); m.outLin.forward(s.qN, s.r, A);
  edmK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(x, s.r, s.keep, s.take, out, A * 3);
  return s;
}
inline void ef2BackwardBf(Ef2Denoiser& m, const Ef2Batch& b, const Ef2Save& s, const float* dout,
                          float* dzTrunk, float* dsInputs, float* dx) {
  if (b.T <= 0 || b.L.A <= 0) return;
  Scratch scratch;
  const int T = b.T, A = b.L.A, Cz = m.Cz, Ct = m.Ct, Ca = m.Ca, nb = (int)m.blocks.size();
  const size_t P = (size_t)T * T, TC = (size_t)T * Ct, AC = (size_t)A * Ca;
  float* dr = cloneR(dout, (size_t)A * 3);
  scaleK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(dr, s.take, (size_t)A * 3);
  if (dx) axpyR<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(dx, dout, s.keep, (size_t)A * 3);
  float* dqN = ARENA.get(AC); m.outLin.backward(s.qN, dr, dqN, A);
  float* dqd = ARENA.get(AC); lnBackward(m.decLn, s.ldec, dqN, dqd, A, false);
  float *dqd0 = ARENA.get(AC), *dc0 = ARENA.zeros(AC);
  swaStackBackward(m.dec, b.L, s.c0, s.decRun, dqd, dqd0, dc0);
  float* dq = cloneR(dqd0, AC);
  float* da = ARENA.get(TC);
  {
    Scratch sc;
    float* dpt = ARENA.get((size_t)T * Ca);
    gatherTokBwdK<<<blocks((size_t)T * Ca), 256, 0, STREAM>>>(dqd0, b.tokStart, b.tokAtoms, dpt, T, Ca);
    bf* daNBf = bfGet(TC);
    linearBwdBf(m.tokenToAtom, s.aNBf, toBf(dpt, (size_t)T * Ca), daNBf, T);
    ef2AffineLnBwdBf(m.tokenLn, s.ltok, daNBf, da, T, false);
  }
  float *dsingle = ARENA.zeros(TC), *dsn = ARENA.zeros(TC);
  float* dpair = ARENA.zeros(P * Cz);
  const auto biasMark = ARENA.mark();
  float* dbiasAll = ARENA.zeros(P * (size_t)std::max(nb, 1) * m.H);
  for (int k = nb; k-- > 0;) {
    Scratch sc;
    float* dIn = ARENA.get(TC);
    tokenBackwardBf(m, m.blocks[k], s.sn, s.singleBf, s.biases[k], s.tokSavesBf[k], da, dIn, dsingle, dsn,
                    dbiasAll + (size_t)k * m.H * P, T);
    GK(cudaMemcpyAsync(da, dIn, TC * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
  }
  {
    Scratch sc;
    bf* dsnStepBf = bfGet(TC);
    linearBwdBf(m.singleToToken, s.snStepBf, toBf(da, TC), dsnStepBf, T);
    ef2AffineLnBwdBf(m.stepLn, s.lstep, dsnStepBf, dsingle, T, true);
    float* dtok = ARENA.zeros((size_t)A * Ct);
    poolBwdK<<<blocks(TC), 256, 0, STREAM>>>(da, b.tokStart, b.tokAtoms, dtok, T, Ct);
    reluBwdK<<<blocks((size_t)A * Ct), 256, 0, STREAM>>>(dtok, s.tokPre, (size_t)A * Ct);
    m.toToken.backward(s.q, dtok, dq, A, true);
  }
  {
    Scratch sc;
    float* dq0 = ARENA.get(AC);
    swaStackBackward(m.enc, b.L, s.c0, s.encRun, dq, dq0, dc0);
    add(dc0, dq0, AC);
    float* dr6 = dx ? ARENA.get((size_t)A * 6) : nullptr;
    m.coords.backward(s.r6, dq0, dr6, A);
    if (dx) coordsInBwdK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(dr6, s.inv, dx, A);
    float* dencPre = ARENA.get(AC); lnBackward(m.encLn, s.lenc, dc0, dencPre, A, false);
    m.encLinear.backward(b.feat, dencPre, nullptr, A);
  }
  // single conditioning backward
  plainLnBwdBfK<<<blocks(T, 8), 256, 0, STREAM>>>(s.snBf, s.lsn.rstd, dsn, dsingle, T, Ct, true);
  for (int l = 2; l-- > 0;) trBackwardBf(m.sT[l], s.stBf[l], dsingle, T);
  {
    Scratch sc;
    float* dnoise = ARENA.zeros(Ct); colSum(dnoise, dsingle, T, Ct);
    float* dfourN = ARENA.get(m.nf); m.noiseProj.backward(s.fourN, dnoise, dfourN, 1);
    float* dfour = ARENA.get(m.nf); lnBackward(m.noiseLn, s.lnoise, dfourN, dfour, 1, false);
    if (m.fw.g || m.fb.g) fourierBwdK<<<blocks(m.nf), 256, 0, STREAM>>>(m.fw.w, m.fb.w, s.tn, dfour, m.fw.g, m.fb.g, m.nf);
    float* dsinN = ARENA.get((size_t)T * m.Si); m.sProj.backward(s.sinN, dsingle, dsinN, T);
    if (dsInputs) lnBackward(m.sInLn, s.lsin, dsinN, dsInputs, T, true);
    else { float* t = ARENA.get((size_t)T * m.Si); lnBackward(m.sInLn, s.lsin, dsinN, t, T, false); }
  }
  // pair conditioning backward: fused multi-block pair biases, bf16 transitions, projection, [zTrunk | relPos]
  for (int k0 = 0; k0 < nb; k0 += 16) {
    Scratch sc;
    const int cnt = std::min(16, nb - k0), NH = cnt * m.H;
    PairBiasPack pk = makePairBiasPack(m, k0, cnt);
    bf* dpbBf = bfGet(P * NH);
    transposePairBias(dbiasAll + (size_t)k0 * m.H * P, nullptr, dpbBf, P, NH);
    bool wantGrad = false;
    for (int i = 0; i < cnt; ++i) wantGrad |= (pk.dw[i] || pk.dg[i] || pk.db[i]);
    if (wantGrad) {
      float* dbEff = ARENA.zeros(NH);
      colSumBf(dbEff, dpbBf, P, NH, NH);
      float* dWEff = ARENA.get((size_t)Cz * NH);
      mmATBf(s.pairHatBf, dpbBf, dWEff, (int)P, Cz, NH, 0.f);
      unpackPairBiasGradsK<<<blocks(cnt * Cz), 256, 0, STREAM>>>(pk, dWEff, dbEff);
    }
    bf* Weff = bfGet((size_t)Cz * NH);
    packPairBiasK<<<blocks(NH, 64), 64, 0, STREAM>>>(pk, Weff, nullptr);
    bf* dpairHat = bfGet(P * Cz);
    mmBTBf(dpbBf, Weff, dpairHat, (int)P, Cz, NH);
    plainLnBwdBfK<<<blocks(P, 8), 256, 0, STREAM>>>(s.pairHatBf, s.lpairPlain.rstd, dpairHat, dpair, P, Cz, true);
  }
  ARENA.rewind(biasMark);  // dbiasAll was consumed on STREAM, dpair precedes the mark.
  for (int l = 2; l-- > 0;) trBackwardBf(m.zT[l], s.ztBf[l], dpair, P);
  {
    Scratch sc;
    bf* djnBf = bfGet(P * 2 * Cz);
    {
      Scratch scProj;
      linearBwdBf(m.zProj, s.jnBf, toBf(dpair, P * Cz), djnBf, P);
    }
    float* dj = ARENA.get(P * 2 * Cz);
    ef2AffineLnBwdBf(m.zInLn, s.lzin, djnBf, dj, P, false);
    if (dzTrunk || m.relPos.w.g) {
      const FixedSum fs(m.relPos.w.g, (size_t)139 * Cz);
      dim3 gr((unsigned)std::min<size_t>(blocks(P, 8), 256), (unsigned)((Cz + 31) / 32));
      if (DETERMINISTIC && m.relPos.w.g)
        splitRelPosBwdK<true><<<gr, 256, 0, STREAM>>>(dj, T, Cz, b.ri, b.asym, b.sym, b.ent, b.ti, dzTrunk, m.relPos.w.g, fs.fx());
      else
        splitRelPosBwdK<false><<<gr, 256, 0, STREAM>>>(dj, T, Cz, b.ri, b.asym, b.sym, b.ent, b.ti, dzTrunk, m.relPos.w.g, nullptr);
      fs.finish();
    }
  }
}
#endif

inline Ef2Save ef2Forward(Ef2Denoiser& m, const Ef2Batch& b, const real* zTrunk, const real* sInputs, const real* x, real t, real* out) {
  if (b.T <= 0 || b.L.A <= 0) return Ef2Save{};
#ifndef GRAD_F64
  if (ef2CanBf16(m)) return ef2ForwardBf(m, b, zTrunk, sInputs, x, t, out);
#endif
  Ef2Save s{};
  const int T = b.T, A = b.L.A, Cz = m.Cz, Ct = m.Ct, Ca = m.Ca, nb = (int)m.blocks.size();
  const size_t P = (size_t)T * T, TC = (size_t)T * Ct, AC = (size_t)A * Ca;
  const real s2 = m.sigma * m.sigma, t2 = t * t;
  s.t = t; s.tn = (real)0.25 * log(fmax(t / m.sigma, (real)1e-20)); s.inv = 1 / sqrt(t2 + s2);
  s.keep = s2 / (s2 + t2); s.take = m.sigma * t / sqrt(s2 + t2);
  // the conditioning pair and every block's bias
  s.rel = ARENA.get(P * 139);
  relOneHotK<<<blocks(P * 139), 256, 0, STREAM>>>(b.ri, b.asym, b.sym, b.ent, b.ti, s.rel, T);
  real* relProj = ARENA.get(P * Cz); m.relPos.forward(s.rel, relProj, P);
  s.joined = ARENA.get(P * 2 * Cz); catK<<<blocks(P * 2 * Cz), 256, 0, STREAM>>>(zTrunk, Cz, relProj, Cz, s.joined, P);
  s.jn = ARENA.get(P * 2 * Cz); s.lzin = lnForward(m.zInLn, s.joined, s.jn, P);
  s.pair0 = ARENA.get(P * Cz); m.zProj.forward(s.jn, s.pair0, P);
  real* p1 = ARENA.get(P * Cz); s.pair = ARENA.get(P * Cz);
  s.zt[0] = trForward(m.zT[0], s.pair0, p1, P); s.zt[1] = trForward(m.zT[1], p1, s.pair, P);
  s.biases.assign(nb, nullptr); s.pairLns.assign(nb, LnSave{}); s.pairNs.assign(nb, nullptr);
  for (int k = 0; k < nb; ++k) {
    s.pairNs[k] = ARENA.get(P * Cz); s.pairLns[k] = lnForward(m.blocks[k].pairLn, s.pair, s.pairNs[k], P);
    real* pb = ARENA.get(P * m.H); m.blocks[k].pairBias.forward(s.pairNs[k], pb, P);
    s.biases[k] = ARENA.get(P * m.H); toHeadMajorK<<<blocks(P * m.H), 256, 0, STREAM>>>(pb, s.biases[k], P, m.H, false);
  }
  // the single
  s.sinN = ARENA.get((size_t)T * m.Si); s.lsin = lnForward(m.sInLn, sInputs, s.sinN, T);
  real* single0 = ARENA.get(TC); m.sProj.forward(s.sinN, single0, T);
  s.four = ARENA.get(m.nf); fourierK<<<blocks(m.nf), 256, 0, STREAM>>>(m.fw.w, m.fb.w, s.tn, s.four, m.nf);
  s.fourN = ARENA.get(m.nf); s.lnoise = lnForward(m.noiseLn, s.four, s.fourN, 1);
  s.noise = ARENA.get(Ct); m.noiseProj.forward(s.fourN, s.noise, 1);
  addRowBroadcastK<<<blocks(TC), 256, 0, STREAM>>>(single0, s.noise, T, Ct);
  real* single1 = ARENA.get(TC); s.single = ARENA.get(TC);
  s.st[0] = trForward(m.sT[0], single0, single1, T); s.st[1] = trForward(m.sT[1], single1, s.single, T);
  LayerNorm plain; plain.C = Ct;
  s.sn = ARENA.get(TC); s.lsn = lnForward(plain, s.single, s.sn, T);
  // the encoder
  s.encPre = ARENA.get(AC); m.encLinear.forward(b.feat, s.encPre, A);
  s.c0 = ARENA.get(AC); s.lenc = lnForward(m.encLn, s.encPre, s.c0, A);
  s.r6 = ARENA.get((size_t)A * 6); coordsInK<<<blocks((size_t)A * 6), 256, 0, STREAM>>>(x, s.inv, s.r6, A);
  s.q0 = cloneR(s.c0, AC); m.coords.forward(s.r6, s.q0, A, 1);
  s.q = ARENA.get(AC); swaStackForward(m.enc, b.L, s.c0, s.q0, s.q, s.encRun);
  s.tokPre = ARENA.get((size_t)A * Ct); m.toToken.forward(s.q, s.tokPre, A);
  s.tok = ARENA.get((size_t)A * Ct); reluK<<<blocks((size_t)A * Ct), 256, 0, STREAM>>>(s.tok, s.tokPre, (size_t)A * Ct);
  s.a0 = ARENA.get(TC); poolK<<<blocks(TC), 256, 0, STREAM>>>(s.tok, b.tokStart, b.tokAtoms, s.a0, T, Ct);
  s.snStep = ARENA.get(TC); s.lstep = lnForward(m.stepLn, s.single, s.snStep, T);
  m.singleToToken.forward(s.snStep, s.a0, T, 1);
  // the token blocks
  s.as.assign(nb + 1, nullptr);
  s.as[0] = s.a0;
  TokenCtx c{s.single, s.sn, nullptr, T};
  for (int k = 0; k < nb; ++k) {
    s.as[k + 1] = ARENA.get(TC);
    Scratch sc;
    c.bias = s.biases[k];
    tokenForward(m, m.blocks[k], c, s.as[k], s.as[k + 1]);
  }
  s.aN = ARENA.get(TC); s.ltok = lnForward(m.tokenLn, s.as[nb], s.aN, T);
  s.pt = ARENA.get((size_t)T * Ca); m.tokenToAtom.forward(s.aN, s.pt, T);
  s.qd0 = cloneR(s.q, AC); gatherTokK<<<blocks(AC), 256, 0, STREAM>>>(s.pt, b.atomToTok, b.L.mask, s.qd0, A, Ca);
  s.qd = ARENA.get(AC); swaStackForward(m.dec, b.L, s.c0, s.qd0, s.qd, s.decRun);
  s.qN = ARENA.get(AC); s.ldec = lnForward(m.decLn, s.qd, s.qN, A);
  s.r = ARENA.get((size_t)A * 3); m.outLin.forward(s.qN, s.r, A);
  edmK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(x, s.r, s.keep, s.take, out, A * 3);
  return s;
}
// dout [A, 3] -> every parameter; dzTrunk, dsInputs, dx (added; any may be null)
inline void ef2Backward(Ef2Denoiser& m, const Ef2Batch& b, const Ef2Save& s, const real* zTrunk, const real* sInputs,
                        const real* dout, real* dzTrunk, real* dsInputs, real* dx) {
  if (b.T <= 0 || b.L.A <= 0) return;
#ifndef GRAD_F64
  if (s.bfMode) { ef2BackwardBf(m, b, s, dout, dzTrunk, dsInputs, dx); return; }
#endif
  Scratch scratch;
  const int T = b.T, A = b.L.A, Cz = m.Cz, Ct = m.Ct, Ca = m.Ca, nb = (int)m.blocks.size();
  const size_t P = (size_t)T * T, TC = (size_t)T * Ct, AC = (size_t)A * Ca;
  LayerNorm plain; plain.C = Ct;
  real* dr = ARENA.get((size_t)A * 3);
  GK(cudaMemcpyAsync(dr, dout, (size_t)A * 3 * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  scaleK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(dr, s.take, (size_t)A * 3);
  if (dx) { real* t = cloneR(dout, (size_t)A * 3); scaleK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(t, s.keep, (size_t)A * 3); add(dx, t, (size_t)A * 3); }
  real* dqN = ARENA.get(AC); m.outLin.backward(s.qN, dr, dqN, A);
  real* dqd = ARENA.get(AC); lnBackward(m.decLn, s.ldec, dqN, dqd, A, false);
  real *dqd0 = ARENA.get(AC), *dc0 = ARENA.zeros(AC);
  swaStackBackward(m.dec, b.L, s.c0, s.decRun, dqd, dqd0, dc0);
  // qd0 = q + gather(pt) live
  real* dq = cloneR(dqd0, AC);
  real* dqm = ARENA.get(AC); GK(cudaMemcpyAsync(dqm, dqd0, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  real* dpt = ARENA.get((size_t)T * Ca);
  gatherTokBwdK<<<blocks((size_t)T * Ca), 256, 0, STREAM>>>(dqm, b.tokStart, b.tokAtoms, dpt, T, Ca);
  real* daN = ARENA.get(TC); m.tokenToAtom.backward(s.aN, dpt, daN, T);
  real* da = ARENA.get(TC); lnBackward(m.tokenLn, s.ltok, daN, da, T, false);
  // the token blocks, last first; their biases' gradients kept to fold back through the pair
  real *dsingle = ARENA.zeros(TC), *dsn = ARENA.zeros(TC);
  std::vector<real*> dbias(nb);
  for (int k = 0; k < nb; ++k) dbias[k] = ARENA.zeros(P * m.H);
  TokenCtx c{s.single, s.sn, nullptr, T};
  for (int k = nb; k-- > 0;) {
    Scratch sc;
    c.bias = s.biases[k];
    real* o = ARENA.get(TC);
    TokSave ts = tokenForward(m, m.blocks[k], c, s.as[k], o);
    real* dIn = ARENA.get(TC);
    tokenBackward(m, m.blocks[k], c, s.as[k], ts, da, dIn, dsingle, dsn, dbias[k]);
    GK(cudaMemcpyAsync(da, dIn, TC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  // a0 = pool(relu(q WtoToken)) + LN(single; step) WsingleToToken
  real* dsnStep = ARENA.get(TC); m.singleToToken.backward(s.snStep, da, dsnStep, T);
  lnBackward(m.stepLn, s.lstep, dsnStep, dsingle, T, true);
  real* dtok = ARENA.zeros((size_t)A * Ct);
  poolBwdK<<<blocks(TC), 256, 0, STREAM>>>(da, b.tokStart, b.tokAtoms, dtok, T, Ct);
  reluBwdK<<<blocks((size_t)A * Ct), 256, 0, STREAM>>>(dtok, s.tokPre, (size_t)A * Ct);
  m.toToken.backward(s.q, dtok, dq, A, true);
  real* dq0 = ARENA.get(AC);
  swaStackBackward(m.enc, b.L, s.c0, s.encRun, dq, dq0, dc0);
  add(dc0, dq0, AC);                                   // q0 = c0 + r6 Wcoords
  real* dr6 = dx ? ARENA.get((size_t)A * 6) : nullptr;
  m.coords.backward(s.r6, dq0, dr6, A);
  if (dx) coordsInBwdK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(dr6, s.inv, dx, A);
  real* dencPre = ARENA.get(AC); lnBackward(m.encLn, s.lenc, dc0, dencPre, A, false);
  m.encLinear.backward(b.feat, dencPre, nullptr, A);
  // the single: sn = LN(single) (the adaLNs'), the transitions, the noise, the inputs
  lnBackward(plain, s.lsn, dsn, dsingle, T, true);
  for (int l = 2; l-- > 0;) trBackward(m.sT[l], s.st[l], dsingle, dsingle, T);
  real* dnoise = ARENA.zeros(Ct); colSum(dnoise, dsingle, T, Ct);
  real* dfourN = ARENA.get(m.nf); m.noiseProj.backward(s.fourN, dnoise, dfourN, 1);
  real* dfour = ARENA.get(m.nf); lnBackward(m.noiseLn, s.lnoise, dfourN, dfour, 1, false);
  if (m.fw.g || m.fb.g) fourierBwdK<<<blocks(m.nf), 256, 0, STREAM>>>(m.fw.w, m.fb.w, s.tn, dfour, m.fw.g, m.fb.g, m.nf);
  real* dsinN = ARENA.get((size_t)T * m.Si); m.sProj.backward(s.sinN, dsingle, dsinN, T);
  if (dsInputs) lnBackward(m.sInLn, s.lsin, dsinN, dsInputs, T, true);
  else { real* t = ARENA.get((size_t)T * m.Si); lnBackward(m.sInLn, s.lsin, dsinN, t, T, false); }
  // the pair: every block's bias, the transitions, the projection, [z | relpos]
  real* dpair = ARENA.zeros(P * Cz);
  for (int k = 0; k < nb; ++k) {
    real* dpb = ARENA.get(P * m.H); toHeadMajorK<<<blocks(P * m.H), 256, 0, STREAM>>>(dbias[k], dpb, P, m.H, true);
    real* dpn = ARENA.get(P * Cz); m.blocks[k].pairBias.backward(s.pairNs[k], dpb, dpn, P);
    lnBackward(m.blocks[k].pairLn, s.pairLns[k], dpn, dpair, P, true);
  }
  for (int l = 2; l-- > 0;) trBackward(m.zT[l], s.zt[l], dpair, dpair, P);
  real* djn = ARENA.get(P * 2 * Cz); m.zProj.backward(s.jn, dpair, djn, P);
  real* dj = ARENA.get(P * 2 * Cz); lnBackward(m.zInLn, s.lzin, djn, dj, P, false);
  real* drel = ARENA.zeros(P * Cz);
  splitK<<<blocks(P * 2 * Cz), 256, 0, STREAM>>>(dj, Cz, Cz, dzTrunk, drel, P);
  m.relPos.backward(s.rel, drel, nullptr, P);
}

}  // namespace ef2
}  // namespace grad
