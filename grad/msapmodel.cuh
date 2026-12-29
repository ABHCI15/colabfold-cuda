// MSA Pairformer's whole model for training: the MSA's embedding (a table row a token), the pair's initial value (the
// relative-position rows and the bond), the layers (msap.cuh), the two contact heads at their layers and the LM head on
// the query row. msap/src/msap.cu's msaEmbedK, pairInitK, contacts() and lmHead() are what the new pieces are held
// to; the layers are test_msap's.
#pragma once
#include "msap.cuh"

namespace grad {
namespace msap {

// m[r] = table[token[r]]; and back
__global__ void embedRowsK(const int* tok, const real* W, real* m, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) m[t] = W[(size_t)tok[t / C] * C + t % C];
}
__global__ void embedRowsBwdK(const int* tok, const real* d, real* dW, size_t rows, int C) {
  if (!dW) return;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) atomicAdd(&dW[(size_t)tok[t / C] * C + t % C], d[t]);
}
// deterministic, zero-atomic multi-CTA embedding backward (V <= 32 covers MSA Pairformer's V=28)
__global__ void embedRowsPar32BK(const int* __restrict__ tok, const real* __restrict__ d, real* __restrict__ part,
                                 size_t rows, int V, int C) {
  __shared__ real sh[32][64];
  const int tx = threadIdx.x, c = (int)blockIdx.y * 64 + tx;
  for (int v = 0; v < V; ++v) sh[v][tx] = 0;
  if (c >= C) return;
  const size_t per = (rows + gridDim.x - 1) / gridDim.x;
  const size_t r0 = (size_t)blockIdx.x * per, r1 = r0 + per < rows ? r0 + per : rows;
  for (size_t r = r0; r < r1; ++r) {
    int t = tok[r];
    if ((unsigned)t < (unsigned)V) sh[t][tx] += d[r * C + c];
  }
  real* dst = part + (size_t)blockIdx.x * V * C;
  for (int v = 0; v < V; ++v) dst[(size_t)v * C + c] = sh[v][tx];
}
inline void msapEmbedRowsBwd(const int* tok, const real* d, real* dW, size_t rows, int V, int C) {
  if (!dW || !rows || V <= 0 || C <= 0) return;
  if (V <= 32) {
    Scratch sc;
    unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>((rows + 127) / 128, 256));
    unsigned gy = (unsigned)((C + 63) / 64);
    real* part = ARENA.get((size_t)gx * V * C);
    embedRowsPar32BK<<<dim3(gx, gy), 64, 0, STREAM>>>(tok, d, part, rows, V, C);
    addPartsMsap(dW, part, (int)gx, V * C);
    return;
  }
  const FixedSum fs(dW, (size_t)V * C);
  embedBwdK<<<blocks(rows * C), 256, 0, STREAM>>>(tok, d, dW, rows, C, (real)1, fs.fx());
  fs.finish();
}

// z = W[32] + W[66 + d] + W[132] + W[138] (+ bond where |i - j| = 1), d the shifted index's clipped offset; and back
__global__ void pairInitK2(const int* shifted, const real* W, const real* bond, real* z, int L, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / L, j = ij % L;
  int d = min(max(shifted[i] - shifted[j] + 32, 0), 64);
  real v = W[32 * C + c] + W[(66 + d) * C + c] + W[132 * C + c] + W[138 * C + c];
  if (abs(i - j) == 1) v += bond[c];
  z[t] = v;
}
__global__ void pairInitBwdK(const int* shifted, const real* dz, real* dW, real* dbond, int L, int C) {
  if (!dW && !dbond) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;     // by channel
  if (c >= C) return;
  real s = 0, sb = 0;
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j) {
      real g = dz[((size_t)i * L + j) * C + c];
      int d = min(max(shifted[i] - shifted[j] + 32, 0), 64);
      if (dW) dW[(size_t)(66 + d) * C + c] += g;
      s += g;
      if (abs(i - j) == 1) sb += g;
    }
  if (dW) { dW[32 * C + c] += s; dW[132 * C + c] += s; dW[138 * C + c] += s; }
  if (dbond) dbond[c] += sb;
}
// multi-CTA deterministic pairInit backward: splits i across CTAs, 64 channels per CTA, zero atomics
__global__ void pairInitParBK(const int* __restrict__ shifted, const real* __restrict__ dz, real* __restrict__ part,
                              int L, int C) {
  __shared__ real sh[65][64];
  const int tx = threadIdx.x, c = (int)blockIdx.y * 64 + tx;
  for (int d = 0; d < 65; ++d) sh[d][tx] = 0;
  if (c >= C) return;
  real s = 0, sb = 0;
  const int per = (L + (int)gridDim.x - 1) / (int)gridDim.x;
  const int i0 = (int)blockIdx.x * per, i1 = min(L, i0 + per);
  for (int i = i0; i < i1; ++i) {
    const int si = shifted[i];
    for (int j = 0; j < L; ++j) {
      const real g = dz[((size_t)i * L + j) * C + c];
      const int d = min(max(si - shifted[j] + 32, 0), 64);
      sh[d][tx] += g;
      s += g;
      if (i - j == 1 || j - i == 1) sb += g;
    }
  }
  real* dst = part + (size_t)blockIdx.x * 67 * C;
  for (int d = 0; d < 65; ++d) dst[(size_t)d * C + c] = sh[d][tx];
  dst[(size_t)65 * C + c] = s;
  dst[(size_t)66 * C + c] = sb;
}
__global__ void pairInitRedBK(const real* __restrict__ part, int parts, real* __restrict__ dW,
                              real* __restrict__ dbond, int C) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 67 * C) return;
  int k = idx / C, c = idx % C;
  real a = 0;
  for (int p = 0; p < parts; ++p) a += part[((size_t)p * 67 + k) * C + c];
  if (k < 65) { if (dW) dW[(size_t)(66 + k) * C + c] += a; }
  else if (k == 65) { if (dW) { dW[32 * C + c] += a; dW[132 * C + c] += a; dW[138 * C + c] += a; } }
  else { if (dbond) dbond[c] += a; }
}
inline void msapPairInitBwd(const int* shifted, const real* dz, real* dW, real* dbond, int L, int C) {
  if ((!dW && !dbond) || L <= 0 || C <= 0) return;
  Scratch sc;
  unsigned gx = (unsigned)std::min(L, 256), gy = (unsigned)((C + 63) / 64);
  real* part = ARENA.get((size_t)gx * 67 * C);
  pairInitParBK<<<dim3(gx, gy), 64, 0, STREAM>>>(shifted, dz, part, L, C);
  pairInitRedBK<<<blocks((size_t)67 * C), 256, 0, STREAM>>>(part, (int)gx, dW, dbond, C);
}

// out[i, j] = (sigmoid(l_ij) + sigmoid(l_ji)) / 2, and back into the logits
__global__ void contactSymK(const real* l, real* out, int L) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L) return;
  int i = t / L, j = t % L;
  out[t] = (1 / (1 + exp(-l[t])) + 1 / (1 + exp(-l[(size_t)j * L + i]))) / 2;
}
__global__ void contactSymBwdK(const real* l, const real* d, real* dl, int L) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * L) return;
  int i = t / L, j = t % L;
  real s = 1 / (1 + exp(-l[t]));
  dl[t] = (d[t] + d[(size_t)j * L + i]) / 2 * s * (1 - s);
}

// Fused ContactHead LN + dot(y, w) + wb (C <= 256): eliminates saving [L^2, C] xn and rank-1 GEMMs
__global__ void contactLnDotFK(const real* __restrict__ z, const real* __restrict__ g, const real* __restrict__ b,
                               const real* __restrict__ w, const real* __restrict__ wb, real* __restrict__ l,
                               real* __restrict__ mean, real* __restrict__ rstd, size_t rows, int C, real eps) {
  const size_t r = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const real* zr = z + r * C;
  real xv[8], s = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = lane + 32 * k;
    xv[k] = c < C ? zr[c] : (real)0;
    s += xv[k];
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = lane + 32 * k;
    if (c < C) { real d = xv[k] - mu; v += d * d; }
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
  real dot = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = lane + 32 * k;
    if (c < C) {
      real y = (xv[k] - mu) * rs * (g ? g[c] : (real)1) + (b ? b[c] : (real)0);
      dot += y * w[c];
    }
  }
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
  if (lane == 0) {
    mean[r] = mu;
    rstd[r] = rs;
    l[r] = dot + (wb ? wb[0] : (real)0);
  }
}
__global__ void contactLnDotBK(const real* __restrict__ z, const real* __restrict__ l, const real* __restrict__ dout,
                               const real* __restrict__ g, const real* __restrict__ b, const real* __restrict__ w,
                               const real* __restrict__ mean, const real* __restrict__ rstd, real* __restrict__ dz,
                               real* __restrict__ part, int L, int C) {
  __shared__ real sh[8][256];
  __shared__ real shB[8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t rows = (size_t)L * L;
  real pw[8], pg[8], pb[8], pbias = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) pw[k] = pg[k] = pb[k] = 0;
  for (size_t r = (size_t)blockIdx.x * 8 + warp; r < rows; r += (size_t)gridDim.x * 8) {
    real dlr = 0;
    if (lane == 0) {
      int i = (int)(r / L), j = (int)(r % L);
      real sg = (real)1 / ((real)1 + exp(-l[r]));
      dlr = (dout[r] + dout[(size_t)j * L + i]) * (real)0.5 * sg * ((real)1 - sg);
      pbias += dlr;
    }
    dlr = __shfl_sync(~0u, dlr, 0);
    const real* zr = z + r * C;
    const real mu = mean[r], rs = rstd[r];
    real xh[8], dh[8], s1 = 0, s2 = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int c = lane + 32 * k;
      if (c < C) {
        real xv = (zr[c] - mu) * rs;
        real gv = g ? g[c] : (real)1, bv = b ? b[c] : (real)0, wv = w[c];
        real y = xv * gv + bv;
        real dy = dlr * wv;
        xh[k] = xv;
        dh[k] = dy * gv;
        s1 += dh[k];
        s2 += dh[k] * xv;
        pw[k] += dlr * y;
        pg[k] += dy * xv;
        pb[k] += dy;
      } else {
        xh[k] = 0; dh[k] = 0;
      }
    }
    for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
    s1 /= C; s2 /= C;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int c = lane + 32 * k;
      if (c < C) dz[r * C + c] += rs * (dh[k] - s1 - xh[k] * s2);
    }
  }
  if (!part) return;
  real* dst = part + (size_t)blockIdx.x * (3 * C + 1);
  if (lane == 0) shB[warp] = pbias;
#pragma unroll
  for (int k = 0; k < 8; ++k) { int c = lane + 32 * k; if (c < C) sh[warp][c] = pw[k]; }
  __syncthreads();
  if (threadIdx.x < C) {
    real a = 0;
    for (int q = 0; q < 8; ++q) a += sh[q][threadIdx.x];
    dst[threadIdx.x] = a;
  }
  if (threadIdx.x == 0) {
    real a = 0;
    for (int q = 0; q < 8; ++q) a += shB[q];
    dst[3 * C] = a;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) { int c = lane + 32 * k; if (c < C) sh[warp][c] = pg[k]; }
  __syncthreads();
  if (threadIdx.x < C) {
    real a = 0;
    for (int q = 0; q < 8; ++q) a += sh[q][threadIdx.x];
    dst[C + threadIdx.x] = a;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) { int c = lane + 32 * k; if (c < C) sh[warp][c] = pb[k]; }
  __syncthreads();
  if (threadIdx.x < C) {
    real a = 0;
    for (int q = 0; q < 8; ++q) a += sh[q][threadIdx.x];
    dst[2 * C + threadIdx.x] = a;
  }
}

// the LM head's gate: out = silu(h[:C] + b[:C]) * (h[C:] + b[C:])
__global__ void lmGateK2(const real* h, const real* b, real* out, int rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  size_t r = t / C; int c = t % C;
  real g = h[r * 2 * C + c] + b[c], x = h[r * 2 * C + C + c] + b[C + c];
  out[t] = g / (1 + exp(-g)) * x;
}
__global__ void lmGateBwdK(const real* h, const real* b, const real* d, real* dh, int rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  size_t r = t / C; int c = t % C;
  real g = h[r * 2 * C + c] + b[c], x = h[r * 2 * C + C + c] + b[C + c], s = 1 / (1 + exp(-g));
  dh[r * 2 * C + c] = d[t] * x * s * (1 + g * (1 - s));
  dh[r * 2 * C + C + c] = d[t] * g * s;
}
#ifndef GRAD_F64
__global__ void lmGateBfK(const bf* h, const float* b, bf* out, int rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = __bfloat162float(h[r * 2 * C + c]) + b[c], x = __bfloat162float(h[r * 2 * C + C + c]) + b[C + c];
  out[t] = __float2bfloat16(g / (1.f + __expf(-g)) * x);
}
__global__ void lmGateBwdBfK(const bf* h, const float* b, const float* d, bf* dh, int rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  float g = __bfloat162float(h[r * 2 * C + c]) + b[c], x = __bfloat162float(h[r * 2 * C + C + c]) + b[C + c];
  float s = 1.f / (1.f + __expf(-g)), dy = d[t];
  dh[r * 2 * C + c] = __float2bfloat16(dy * x * s * (1.f + g * (1.f - s)));
  dh[r * 2 * C + C + c] = __float2bfloat16(dy * g * s);
}
#endif

struct ContactHead { LayerNorm ln; Linear w; };       // w [C, 1] with its bias
struct LmHead { LayerNorm init, pre; Linear dense, logits; Param denseBias; int C = 464, V = 26; };
struct Model {
  int Cm = 464, C = 256, V = 0, depth = 0, cbLayer = 0, cfLayer = 0;
  Param msaInit, relpos, bond;
  std::vector<Layer> layers;
  ContactHead cb, cf;
  LmHead lm;
};
inline void forEachParam(Model& m, int H, int D, int I, const std::function<double(int)>& lambdaInit,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string P = "f/msap/";
  f(P + "msaInit", m.msaInit, (size_t)m.V * m.Cm);
  f(P + "relpos", m.relpos, (size_t)139 * m.C);
  f(P + "bond", m.bond, m.C);
  m.layers.assign(m.depth, Layer{});
  for (int l = 0; l < m.depth; ++l) forEachParam(m.layers[l], P + "blocks/" + std::to_string(l), m.Cm, m.C, H, D, I, lambdaInit(l), f);
  for (auto* h : {&m.cb, &m.cf}) {
    const std::string Hn = P + (h == &m.cb ? "cbContact/" : "confindContact/");
    h->ln.C = m.C; f(Hn + "normScale", h->ln.g, m.C); f(Hn + "normOffset", h->ln.b, m.C);
    h->w.K = m.C; h->w.N = 1; h->w.hasBias = true; f(Hn + "weight", h->w.w, m.C); f(Hn + "bias", h->w.b, 1);
  }
  LmHead& l = m.lm; l.C = m.Cm;
  l.init.C = l.C; f(P + "lm/initNormScale", l.init.g, l.C); f(P + "lm/initNormOffset", l.init.b, l.C);
  l.dense.K = l.C; l.dense.N = 2 * l.C; l.dense.hasBias = false; f(P + "lm/dense", l.dense.w, (size_t)2 * l.C * l.C);
  f(P + "lm/denseBias", l.denseBias, 2 * l.C);
  l.pre.C = l.C; f(P + "lm/preLogitNormScale", l.pre.g, l.C); f(P + "lm/preLogitNormOffset", l.pre.b, l.C);
  l.logits.K = l.C; l.logits.N = l.V; l.logits.hasBias = true; f(P + "lm/logits", l.logits.w, (size_t)l.C * l.V); f(P + "lm/logitsBias", l.logits.b, l.V);
}
struct HeadSave { LnSave ln; real *xn, *l; };
inline HeadSave contactForward(ContactHead& h, const real* z, int L, real* out) {
  HeadSave s{};
  const size_t P = (size_t)L * L;
  if (h.ln.C > 0 && h.ln.C <= 256 && h.w.N == 1 && !h.w.trans) {
    s.xn = nullptr;
    s.ln = {z, ARENA.get(P), ARENA.get(P), nullptr};
    s.l = ARENA.get(P);
    contactLnDotFK<<<blocks(P, 8), 256, 0, STREAM>>>(z, h.ln.g.w, h.ln.b.w, h.w.w.w, h.w.hasBias ? h.w.b.w : nullptr,
                                                     s.l, s.ln.mean, s.ln.rstd, P, h.ln.C, h.ln.eps);
    contactSymK<<<blocks(P), 256, 0, STREAM>>>(s.l, out, L);
    return s;
  }
  s.xn = ARENA.get(P * h.ln.C); s.ln = lnForward(h.ln, z, s.xn, P);
  s.l = ARENA.get(P); h.w.forward(s.xn, s.l, P);
  contactSymK<<<blocks(P), 256, 0, STREAM>>>(s.l, out, L);
  return s;
}
inline void contactBackward(ContactHead& h, const HeadSave& s, const real* dout, int L, real* dz) {     // dz added
  Scratch scratch;
  const size_t P = (size_t)L * L;
  if (!s.xn) {
    const int C = h.ln.C;
    unsigned gr = (unsigned)std::min<size_t>(blocks(P, 8), 512);
    bool wantP = h.w.w.g || (h.w.hasBias && h.w.b.g) || h.ln.g.g || h.ln.b.g;
    real* part = wantP ? ARENA.get((size_t)gr * (3 * C + 1)) : nullptr;
    contactLnDotBK<<<gr, 256, 0, STREAM>>>(s.ln.x, s.l, dout, h.ln.g.w, h.ln.b.w, h.w.w.w, s.ln.mean, s.ln.rstd,
                                           dz, part, L, C);
    if (wantP) {
      addPartsMsap(h.w.w.g, part, (int)gr, C, 3 * C + 1, 0);
      addPartsMsap(h.ln.g.g, part, (int)gr, C, 3 * C + 1, C);
      addPartsMsap(h.ln.b.g, part, (int)gr, C, 3 * C + 1, 2 * C);
      if (h.w.hasBias) addPartsMsap(h.w.b.g, part, (int)gr, 1, 3 * C + 1, 3 * C);
    }
    return;
  }
  real* dl = ARENA.get(P); contactSymBwdK<<<blocks(P), 256, 0, STREAM>>>(s.l, dout, dl, L);
  real* dxn = ARENA.get(P * h.ln.C); h.w.backward(s.xn, dl, dxn, P);
  lnBackward(h.ln, s.ln, dxn, dz, P, true);
}
struct LmSave { LnSave l1, l2; real *x1, *h, *g, *x2; bool bf = false; };
inline LmSave lmForward(LmHead& l, const real* mq, int L, real* logits) {
  LmSave s{};
#ifndef GRAD_F64
  if (BF16 && l.C % 2 == 0 && l.V % 2 == 0) {
    s.bf = true;
    bf* x1 = bfGet((size_t)L * l.C);
    s.l1 = lnForward(l.init, mq, x1, L, true);
    bf* h = bfGet((size_t)L * 2 * l.C);
    linearFwdBf(l.dense, x1, h, L);
    bf *x2 = bfGet((size_t)L * l.C), *gxb = bfGet((size_t)L * l.C);
    s.l2 = {nullptr, ARENA.get(L), ARENA.get(L), gxb};
    {
      Scratch sc;
      bf* g = bfGet((size_t)L * l.C);
      lmGateBfK<<<blocks((size_t)L * l.C), 256, 0, STREAM>>>(h, l.denseBias.w, g, L, l.C);
      lnFwdK<bf, bf, bf><<<blocks(L, 8), 256, 0, STREAM>>>(g, l.pre.g.w, l.pre.b.w, x2, s.l2.mean, s.l2.rstd,
                                                           L, l.C, l.pre.eps, gxb);
    }
    linearFwdBf(l.logits, x2, logits, L);
    s.x1 = reinterpret_cast<real*>(x1); s.h = reinterpret_cast<real*>(h); s.g = nullptr; s.x2 = reinterpret_cast<real*>(x2);
    return s;
  }
#endif
  s.x1 = ARENA.get((size_t)L * l.C); s.l1 = lnForward(l.init, mq, s.x1, L);
  s.h = ARENA.get((size_t)L * 2 * l.C); l.dense.forward(s.x1, s.h, L);
  s.g = ARENA.get((size_t)L * l.C); lmGateK2<<<blocks((size_t)L * l.C), 256, 0, STREAM>>>(s.h, l.denseBias.w, s.g, L, l.C);
  s.x2 = ARENA.get((size_t)L * l.C); s.l2 = lnForward(l.pre, s.g, s.x2, L);
  l.logits.forward(s.x2, logits, L);
  return s;
}
inline void lmBackward(LmHead& l, const LmSave& s, const real* dlogits, int L, real* dmq) {     // dmq added
  Scratch scratch;
#ifndef GRAD_F64
  if (s.bf) {
    const bf *x1 = reinterpret_cast<const bf*>(s.x1), *h = reinterpret_cast<const bf*>(s.h),
             *x2 = reinterpret_cast<const bf*>(s.x2);
    bf* dx2 = bfGet((size_t)L * l.C);
    linearBwdBf(l.logits, x2, toBf(dlogits, (size_t)L * l.V), dx2, L);
    float* dg = ARENA.get((size_t)L * l.C);
    msapLnBackward(l.pre, s.l2, dx2, dg, L, false);
    bf* dh = bfGet((size_t)L * 2 * l.C);
    lmGateBwdBfK<<<blocks((size_t)L * l.C), 256, 0, STREAM>>>(h, l.denseBias.w, dg, dh, L, l.C);
    colSumBf(l.denseBias.g, dh, L, 2 * l.C, 2 * l.C);
    bf* dx1 = bfGet((size_t)L * l.C);
    linearBwdBf(l.dense, x1, dh, dx1, L);
    msapLnBackward(l.init, s.l1, dx1, dmq, L, true);
    return;
  }
#endif
  real* dx2 = ARENA.get((size_t)L * l.C); l.logits.backward(s.x2, dlogits, dx2, L);
  real* dg = ARENA.get((size_t)L * l.C); msapLnBackward(l.pre, s.l2, dx2, dg, L, false);
  real* dh = ARENA.get((size_t)L * 2 * l.C); lmGateBwdK<<<blocks((size_t)L * l.C), 256, 0, STREAM>>>(s.h, l.denseBias.w, dg, dh, L, l.C);
  colSum(l.denseBias.g, dh, L, 2 * l.C);
  real* dx1 = ARENA.get((size_t)L * l.C); l.dense.backward(s.x1, dh, dx1, L);
  msapLnBackward(l.init, s.l1, dx1, dmq, L, true);
}

struct Run { std::vector<real*> m, z; HeadSave cb, cf; LmSave lm; real *cbOut, *cfOut, *logits; };
// tokens [S, L], shifted [L] (the token index, 100 past each chain break); masks all ones (the release's form)
inline Run modelForward(Model& mo, const int* tok, const int* shifted, const real* msaMask, const real* pairMask, const real* maskT,
                        int S, int L) {
  Run r;
  const size_t R = (size_t)S * L, P = (size_t)L * L;
  r.m.assign(mo.depth + 1, nullptr); r.z.assign(mo.depth + 1, nullptr);
  for (int l = 0; l <= mo.depth; ++l) { r.m[l] = ARENA.get(R * mo.Cm); r.z[l] = ARENA.get(P * mo.C); }
  embedRowsK<<<blocks(R * mo.Cm), 256, 0, STREAM>>>(tok, mo.msaInit.w, r.m[0], R, mo.Cm);
  pairInitK2<<<blocks(P * mo.C), 256, 0, STREAM>>>(shifted, mo.relpos.w, mo.bond.w, r.z[0], L, mo.C);
  r.cbOut = ARENA.get(P); r.cfOut = ARENA.get(P); r.logits = ARENA.get((size_t)L * mo.lm.V);
  for (int l = 0; l < mo.depth; ++l) {
    { Scratch sc; layerForward(mo.layers[l], r.m[l], r.z[l], msaMask, pairMask, maskT, r.m[l + 1], r.z[l + 1], S, L, mo.C, false); }
    if (l == mo.cbLayer) r.cb = contactForward(mo.cb, r.z[l + 1], L, r.cbOut);
    if (l == mo.cfLayer) r.cf = contactForward(mo.cf, r.z[l + 1], L, r.cfOut);
  }
  r.lm = lmForward(mo.lm, r.m[mo.depth], L, r.logits);       // (the query row: the first L rows)
  return r;
}
// the heads' cotangents (any null) -> every parameter
inline void modelBackward(Model& mo, const Run& r, const int* tok, const int* shifted, const real* msaMask, const real* pairMask,
                          const real* maskT, int S, int L, const real* dcb, const real* dcf, const real* dlogits) {
  Scratch scratch;
  const size_t R = (size_t)S * L, P = (size_t)L * L;
  real* dm = ARENA.zeros(R * mo.Cm);
  real* dz = ARENA.zeros(P * mo.C);
  if (dlogits) lmBackward(mo.lm, r.lm, dlogits, L, dm);
  for (int l = mo.depth; l-- > 0;) {
    if (l == mo.cfLayer && dcf) contactBackward(mo.cf, r.cf, dcf, L, dz);
    if (l == mo.cbLayer && dcb) contactBackward(mo.cb, r.cb, dcb, L, dz);
    Scratch sc;
    LayerSave s = layerForward(mo.layers[l], r.m[l], r.z[l], msaMask, pairMask, maskT, ARENA.get(R * mo.Cm), ARENA.get(P * mo.C), S, L, mo.C, true);
    layerBackward(mo.layers[l], s, msaMask, pairMask, maskT, dm, dz, dm, dz, S, L, mo.C);
  }
  msapEmbedRowsBwd(tok, dm, mo.msaInit.g, R, mo.V, mo.Cm);
  msapPairInitBwd(shifted, dz, mo.relpos.g, mo.bond.g, L, mo.C);
}

}  // namespace msap
}  // namespace grad
