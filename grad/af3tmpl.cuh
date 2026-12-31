// The AF3 lineage's template embedder for training (af3/src/trunk.cuh's templateEmbedding is the forward):
//
//   query = LN(pair) @ (templatePairEmbedding8 | zProjection)                         the same for every slot
//   per slot k with a weight:  act = query + features_k
//       nine-projection embedder (af3, intellifold2, openbind0, opendde, mol1):
//         features = onehot(aatype)[j] W2 + onehot(aatype)[i] W3 + W0[bin] + pb W1 + uv . (W4, W5, W6) + bb W7
//       fused (protenix2, boltz2, rf3, chai-1):  features = dense feature columns @ aProjection  (+ chai's bias)
//       act = blocks(act) (+ act, boltz2's outer residual);  y_k = LN(act) (* chai's per-template coverage)
//   pair += relu(sum_k repeat_k y_k / (1e-7 + templates)) @ outputLinear
//
// The blocks are the pairformer's without a single track (af3.cuh), chai-1's parallel. Saved for the backward: the
// query's LayerNorm and projection, each slot's output-norm stats, and the post-ReLU scaled sum; each slot's input and
// stack are replayed block by block (in bf16 storage and tensor-core kernels when BF16 is on).
#pragma once
#include "af3.cuh"

namespace grad {
namespace af3 {

struct TemplateEmbedder {
  LayerNorm qln, outLn;
  Linear query, aProj, w2, w3, outLin;
  Param w0, w1, w4, w5, w6, w7, featBias;
  std::vector<Pairformer> blocks;
  Dialect d;
  bool fused = false, outer = false, chaiMask = false, hasFeatBias = false;
  int Cq = 0, Ct = 0, bins = 0, width = 0;
};
// every parameter under "trunk.template.", the port's names; has(name) asks the bundle
inline void forEachParam(TemplateEmbedder& m, int Cq, int Ct, int width, int bins, int nb, int Hp, int Dp, int pairFactor,
                         bool gridBiases, bool parallel, const std::function<bool(const std::string&)>& has,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const std::string P = "trunk.template.";
  m.Cq = Cq; m.Ct = Ct; m.width = width; m.bins = bins;
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; l.w.fanIn = K; f(P + n, l.w, (size_t)K * N); };
  m.qln.C = Cq; f(P + "queryEmbeddingNormScale", m.qln.g, Cq); f(P + "queryEmbeddingNormOffset", m.qln.b, Cq);
  if (m.fused) {
    lin("zProjection", m.query, Cq, Ct);
    lin("aProjection", m.aProj, width, Ct);
  } else {
    lin("templatePairEmbedding8", m.query, Cq, Ct);
    lin("templatePairEmbedding2", m.w2, 31, Ct);
    lin("templatePairEmbedding3", m.w3, 31, Ct);
    f(P + "templatePairEmbedding0", m.w0, (size_t)bins * Ct);
    f(P + "templatePairEmbedding1", m.w1, Ct); f(P + "templatePairEmbedding4", m.w4, Ct);
    f(P + "templatePairEmbedding5", m.w5, Ct); f(P + "templatePairEmbedding6", m.w6, Ct);
    f(P + "templatePairEmbedding7", m.w7, Ct);
  }
  m.hasFeatBias = has(P + "templateFeatureBias");          // (chai-1's, once on the stack's input, in either form)
  if (m.hasFeatBias) f(P + "templateFeatureBias", m.featBias, Ct);
  m.blocks.resize(nb);
  for (int b = 0; b < nb; ++b)
    forEachParam(m.blocks[b], P + "blocks." + std::to_string(b), Ct, 0, Hp, Dp, 0, 0, pairFactor, 0, gridBiases, false, f, true,
                 parallel, ".");
  m.outLn.C = Ct; f(P + "outputLayerNormScale", m.outLn.g, Ct); f(P + "outputLayerNormOffset", m.outLn.b, Ct);
  lin("outputLinear", m.outLin, Ct, Cq);
}
// one slot's inputs (the exporter's "template.<k>." tensors)
struct TemplateSlot {
  real repeat = 0;
  const int* aatype = nullptr;                  // [n]
  const int* bin = nullptr;                     // [n, n], -1 none (null: no geometry, a padded slot)
  const real *pb = nullptr, *uv = nullptr, *bb = nullptr;   // [n, n], [n, n, 3], [n, n]
  const real* dense = nullptr;                  // fused: [n, n, width]
  const real* coverage = nullptr;               // chai-1: [n, n], the slot's output mask
};
struct TemplateSave {
  real *qn = nullptr, *query = nullptr, *h = nullptr;   // BF16: qn, h held in bf16; h is the post-ReLU scaled sum
  uint32_t* hMask = nullptr;                            // BF16: exact FP32 (x * scale > 0) mask for ReLU backward
  LnSave lq;
  std::vector<LnSave> lo;                               // per live slot: outLn's mean and rstd (its input is replayed)
  int n = 0, templates = 0, live = 0;
  bool bf = false;
};
__global__ void tmplOneHotK(const int* aatype, real* oh, int n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * 31) return;
  oh[t] = aatype[t / 31] == (int)(t % 31) ? (real)1 : 0;
}
// drow[j] = sum_i d[i][j], dcol[i] = sum_j d[i][j] (fallback when Ct != 64)
__global__ void tmplRowColBwdK(const real* d, real* drow, real* dcol, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  int a = (int)(t / C), c = (int)(t % C);
  real r = 0, k = 0;
  for (int b = 0; b < n; ++b) { r += d[((size_t)b * n + a) * C + c]; k += d[((size_t)a * n + b) * C + c]; }
  drow[t] = r; dcol[t] = k;
}
__global__ void tmplGeometryBwdK(const real* d, const int* bin, const real* pb, const real* uv, const real* bb, real* dW0,
                                 real* dW1, real* dW4, real* dW5, real* dW6, real* dW7, size_t pairs, int C, int bins) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)(bins + 5) * C) return;
  int k = (int)(t / C), c = (int)(t % C);
  real acc = 0;
  for (size_t p = 0; p < pairs; ++p) {
    real g = d[p * C + c];
    if (k < bins) { if (bin[p] == k) acc += g; }
    else if (k == bins) acc += pb[p] * g;
    else if (k < bins + 4) acc += uv[p * 3 + (k - bins - 1)] * g;
    else acc += bb[p] * g;
  }
  real* dst = k < bins ? (dW0 ? dW0 + (size_t)k * C + c : nullptr)
                       : (k == bins ? dW1 : k == bins + 1 ? dW4 : k == bins + 2 ? dW5 : k == bins + 3 ? dW6 : dW7);
  if (dst) dst[k < bins ? 0 : c] += acc;
}
// fused nine-projection slot input: query (+ featBias) + W2[aa_j] + W3[aa_i] + W0[bin] + pb W1 + uv . W4..6 + bb W7
__global__ void tmplInputK(real* __restrict__ act, const real* __restrict__ query, const real* __restrict__ featBias,
                           const int* __restrict__ aatype, const real* __restrict__ W2, bool w2Trans,
                           const real* __restrict__ W3, bool w3Trans,
                           const int* __restrict__ bin, const real* __restrict__ pb, const real* __restrict__ uv,
                           const real* __restrict__ bb, const real* __restrict__ W0, const real* __restrict__ W1,
                           const real* __restrict__ W4, const real* __restrict__ W5, const real* __restrict__ W6,
                           const real* __restrict__ W7, int n, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, pairs = (size_t)n * n;
  if (t >= pairs * C) return;
  const int c = (int)(t % C);
  const size_t p = t / C;
  const int i = (int)(p / n), j = (int)(p % n);
  real v = featBias ? query[t] + featBias[c] : query[t];
  const int aj = aatype[j], ai = aatype[i];
  const real r = (unsigned)aj < 31u ? W2[w2Trans ? (size_t)c * 31 + aj : (size_t)aj * C + c] : (real)0;
  const real k = (unsigned)ai < 31u ? W3[w3Trans ? (size_t)c * 31 + ai : (size_t)ai * C + c] : (real)0;
  v += r + k;
  if (bin) {
    const int b = bin[p];
    real gv = b >= 0 ? W0[(size_t)b * C + c] : (real)0;
    gv += pb[p] * W1[c] + uv[p * 3] * W4[c] + uv[p * 3 + 1] * W5[c] + uv[p * 3 + 2] * W6[c] + bb[p] * W7[c];
    v += gv;
  }
  act[t] = v;
}
#ifndef GRAD_F64
__global__ void tmplInput4K(float4* __restrict__ act, const float4* __restrict__ query, const float4* __restrict__ featBias,
                            const int* __restrict__ aatype, const float4* __restrict__ W2, const float4* __restrict__ W3,
                            const int* __restrict__ bin, const float* __restrict__ pb, const float* __restrict__ uv,
                            const float* __restrict__ bb, const float4* __restrict__ W0, const float4* __restrict__ W1,
                            const float4* __restrict__ W4, const float4* __restrict__ W5, const float4* __restrict__ W6,
                            const float4* __restrict__ W7, int n, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, pairs = (size_t)n * n;
  if (t >= pairs * C4) return;
  const int c = (int)(t % C4);
  const size_t p = t / C4;
  const int i = (int)(p / n), j = (int)(p % n);
  float4 v = query[t];
  if (featBias) { const float4 b = featBias[c]; v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w; }
  const int aj = aatype[j], ai = aatype[i];
  const float4 r = (unsigned)aj < 31u ? W2[(size_t)aj * C4 + c] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 k = (unsigned)ai < 31u ? W3[(size_t)ai * C4 + c] : make_float4(0.f, 0.f, 0.f, 0.f);
  v.x += r.x + k.x; v.y += r.y + k.y; v.z += r.z + k.z; v.w += r.w + k.w;
  if (bin) {
    const int b = bin[p];
    float4 gv = b >= 0 ? W0[(size_t)b * C4 + c] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float pbf = pb[p], u0 = uv[p * 3], u1 = uv[p * 3 + 1], u2 = uv[p * 3 + 2], bbf = bb[p];
    const float4 w1 = W1[c], w4 = W4[c], w5 = W5[c], w6 = W6[c], w7 = W7[c];
    gv.x += pbf * w1.x + u0 * w4.x + u1 * w5.x + u2 * w6.x + bbf * w7.x;
    gv.y += pbf * w1.y + u0 * w4.y + u1 * w5.y + u2 * w6.y + bbf * w7.y;
    gv.z += pbf * w1.z + u0 * w4.z + u1 * w5.z + u2 * w6.z + bbf * w7.z;
    gv.w += pbf * w1.w + u0 * w4.w + u1 * w5.w + u2 * w6.w + bbf * w7.w;
    v.x += gv.x; v.y += gv.y; v.z += gv.z; v.w += gv.w;
  }
  act[t] = v;
}
#endif
__global__ void tmplCopyBiasK(real* __restrict__ dst, const real* __restrict__ src, const real* __restrict__ bias,
                              size_t rows, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) dst[t] = src[t] + bias[t % C];
}
// all-SM nine-projection backward for Ct = 64: one 64-thread CTA owns channel c = threadIdx.x of its (row, col-split)
// tiles, updating dq += da and accumulating W2, W3, W0, W1, W4..7 and featBias with no atomics; reduced in fixed order
template <class DA>
__global__ void __launch_bounds__(64) tmplFeatBwd64K(const DA* __restrict__ da, real* __restrict__ dq,
                                                     const int* __restrict__ aatype, const int* __restrict__ bin,
                                                     const real* __restrict__ pb, const real* __restrict__ uv,
                                                     const real* __restrict__ bb, real* __restrict__ part, int n,
                                                     int bins, int jSplits) {
  extern __shared__ __align__(8) unsigned char tmplShRaw[];
  real* sh = reinterpret_cast<real*>(tmplShRaw);   // [62 + bins][64]: W2 (31), W3 (31), W0 (bins)
  const int c = threadIdx.x, Rsh = 62 + bins, R = 68 + bins;
  for (int r = 0; r < Rsh; ++r) sh[r * 64 + c] = 0;
  real a1 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, aBias = 0;
  const int total = n * jSplits;
  for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
    const int i = tile / jSplits, s = tile % jSplits;
    const int j0 = (int)(((size_t)n * s) / jSplits), j1 = (int)(((size_t)n * (s + 1)) / jSplits);
    real colSum = 0;
    for (int j = j0; j < j1; ++j) {
      const size_t p = (size_t)i * n + j, t = p * 64 + c;
      const real g = ldr(da + t);
      dq[t] += g;
      colSum += g;
      const int aj = aatype[j];
      if ((unsigned)aj < 31u) sh[aj * 64 + c] += g;
      if (bin) {
        const int b = bin[p];
        if ((unsigned)b < (unsigned)bins) sh[(62 + b) * 64 + c] += g;
        a1 += pb[p] * g;
        a4 += uv[p * 3] * g; a5 += uv[p * 3 + 1] * g; a6 += uv[p * 3 + 2] * g;
        a7 += bb[p] * g;
      }
    }
    aBias += colSum;
    const int ai = aatype[i];
    if ((unsigned)ai < 31u) sh[(31 + ai) * 64 + c] += colSum;
  }
  real* dst = part + (size_t)blockIdx.x * R * 64;
  for (int r = 0; r < 62; ++r) dst[r * 64 + c] = sh[r * 64 + c];
  dst[62 * 64 + c] = a1; dst[63 * 64 + c] = a4; dst[64 * 64 + c] = a5;
  dst[65 * 64 + c] = a6; dst[66 * 64 + c] = a7; dst[67 * 64 + c] = aBias;
  for (int b = 0; b < bins; ++b) dst[(68 + b) * 64 + c] = sh[(62 + b) * 64 + c];
}
__global__ void tmplGradReduceK(const real* __restrict__ part, int G, int R, int bins, real* dW2, bool w2Trans,
                                real* dW3, bool w3Trans, real* dW1, real* dW4, real* dW5, real* dW6, real* dW7,
                                real* dBias, real* dW0) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= R * 64) return;
  const int row = idx / 64, c = idx % 64;
  real* dst = nullptr;
  if (row < 31) dst = dW2 ? dW2 + (w2Trans ? c * 31 + row : idx) : nullptr;
  else if (row < 62) dst = dW3 ? dW3 + (w3Trans ? c * 31 + (row - 31) : (row - 31) * 64 + c) : nullptr;
  else if (row == 62) dst = dW1 ? dW1 + c : nullptr;
  else if (row == 63) dst = dW4 ? dW4 + c : nullptr;
  else if (row == 64) dst = dW5 ? dW5 + c : nullptr;
  else if (row == 65) dst = dW6 ? dW6 + c : nullptr;
  else if (row == 66) dst = dW7 ? dW7 + c : nullptr;
  else if (row == 67) dst = dBias ? dBias + c : nullptr;
  else if (row < 68 + bins) dst = dW0 ? dW0 + (size_t)(row - 68) * 64 + c : nullptr;
  if (!dst) return;
  real acc = 0;
  const size_t stride = (size_t)R * 64;
  for (int g = 0; g < G; ++g) acc += part[(size_t)g * stride + idx];
  *dst += acc;
}
// fused outLn (+ boltz2's outer residual, + chai-1's coverage) accumulated straight into summed
__global__ void tmplOutLnAddK(const real* __restrict__ x, const real* __restrict__ outerIn, const real* __restrict__ g,
                              const real* __restrict__ b, const real* __restrict__ cov, real* __restrict__ summed,
                              real* __restrict__ mean, real* __restrict__ rstd, size_t rows, int C, real eps,
                              real repeat, bool first) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const real* xr = x + r * C;
  const real* orw = outerIn ? outerIn + r * C : nullptr;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += xr[c] + (orw ? orw[c] : (real)0);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
  for (int c = lane; c < C; c += 32) { const real d = xr[c] + (orw ? orw[c] : (real)0) - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps), w = cov ? repeat * cov[r] : repeat;
  for (int c = lane; c < C; c += 32) {
    const real y = (xr[c] + (orw ? orw[c] : (real)0) - mu) * rs * g[c] + b[c];
    summed[r * C + c] = first ? w * y : summed[r * C + c] + w * y;
  }
  if (lane == 0) { mean[r] = mu; rstd[r] = rs; }
}
__global__ void tmplReluScaleK(const real* x, real* y, real s, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = reluNan(x[t] * s);
}
__global__ void tmplReluScaleBwdHK(const real* h, real* d, real s, size_t n) {   // h = relu(x * s) <= 0 iff x * s <= 0
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) d[t] = h[t] <= (real)0 ? (real)0 : d[t] * s;
}
__global__ void tmplScaleMaskK(real* __restrict__ dy, const real* __restrict__ dsum, const real* __restrict__ cov,
                               real repeat, size_t pairs, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs * C) dy[t] = dsum[t] * (cov ? repeat * cov[t / C] : repeat);
}
#ifndef GRAD_F64
__global__ void tmplReluScaleBfMaskK(const float* __restrict__ x, bf* __restrict__ y, uint32_t* __restrict__ mask,
                                     float s, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const float v = t < n ? x[t] * s : 0.f;
  const bool pos = !(v <= 0.f);
  if (t < n) y[t] = __float2bfloat16(pos ? v : 0.f);
  const unsigned m = __ballot_sync(~0u, pos);
  if ((threadIdx.x & 31) == 0 && (t >> 5) < ((n + 31) >> 5)) mask[t >> 5] = m;
}
__global__ void tmplReluScaleBwdMaskK(const uint32_t* __restrict__ mask, float* __restrict__ d, float s, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) d[t] = (mask[t >> 5] & (1u << (t & 31))) ? d[t] * s : 0.f;
}
__global__ void tmplAddBf2ToFK(float2* __restrict__ y, const __nv_bfloat162* __restrict__ x, size_t n2) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n2) { const float2 a = y[i], b = __bfloat1622float2(x[i]); y[i] = make_float2(a.x + b.x, a.y + b.y); }
}
__global__ void tmplAddBfToFK(float* y, const bf* x, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] += __bfloat162float(x[t]);
}
// channel-major ccm [64][rows] -> LayerNorm(center) in bf16 (cn, and centred xb + rstd when saved), without writing center
__global__ void __launch_bounds__(256) tmplTriCenterLn64BfK(const bf* __restrict__ ccm, const float* __restrict__ g,
                                                            const float* __restrict__ b, bf* __restrict__ cn,
                                                            bf* __restrict__ xb, float* __restrict__ rstd,
                                                            size_t rows, float eps) {
  __shared__ float tile[32][65];
  const size_t r0 = (size_t)blockIdx.x * 32;
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
  for (int c = ty; c < 64; c += 8) {
    const size_t r = r0 + tx;
    if (r < rows) tile[tx][c] = __bfloat162float(ccm[(size_t)c * rows + r]);
  }
  __syncthreads();
  const float g0 = g ? g[tx] : 1.f, g1 = g ? g[tx + 32] : 1.f;
  const float b0 = b ? b[tx] : 0.f, b1 = b ? b[tx + 32] : 0.f;
  for (int k = ty; k < 32; k += 8) {
    const size_t r = r0 + k;
    if (r >= rows) break;
    const float x0 = tile[k][tx], x1 = tile[k][tx + 32];
    float s = x0 + x1;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mu = s * (1.f / 64.f), d0 = x0 - mu, d1 = x1 - mu;
    float v = d0 * d0 + d1 * d1;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    const float rs = rsqrtf(v * (1.f / 64.f) + eps);
    cn[r * 64 + tx] = __float2bfloat16(d0 * rs * g0 + b0);
    cn[r * 64 + tx + 32] = __float2bfloat16(d1 * rs * g1 + b1);
    if (xb) { xb[r * 64 + tx] = __float2bfloat16(d0); xb[r * 64 + tx + 32] = __float2bfloat16(d1); }
    if (rstd && tx == 0) rstd[r] = rs;
  }
}
// BF16 template TriMul (C = I = 64): fused triProjK<64, 64> and fused channel-transpose + centre LayerNorm
inline TriMulSave tmplTriMulForward64Bf(const TriMul& m, const float* pair, const float* mask, float* out, int L,
                                        const Resid& rs, bool needSave) {
  const size_t rows = (size_t)L * L;
  constexpr int C = 64, I2 = 128, GS = 192;
  TriMulSave s{}; s.L = L; s.bf = true;
  bf* xn = bfGet(rows * C);
  s.lnIn = lnForward(m.lnIn, pair, xn, rows, needSave);
  const Linear* roles[3] = {&m.proj, &m.gate, &m.gating};
  bf* bias;
  bf* W = packLinears(roles, 3, &bias);
  bf* gs = bfGet(rows * GS);
  bf* ab = bfGet(rows * I2);
  static int attrDev[64] = {};
  int dev = 0;
  GK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 64 || !attrDev[dev]) {
    GK(cudaFuncSetAttribute(triProjK<64, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)triProjSmem<64, 64>()));
    if (dev >= 0 && dev < 64) attrDev[dev] = 1;
  }
  triProjK<64, 64><<<(unsigned)((rows + 63) / 64), 256, triProjSmem<64, 64>(), STREAM>>>(xn, W, bias,
      m.masked ? mask : nullptr, ab, gs, rows, I2, C, m.interleaved);
  bf* cn = bfGet(rows * C);
  bf* xb = needSave ? bfGet(rows * C) : nullptr;
  s.lnC = LnSave{nullptr, nullptr, needSave ? ARENA.get(rows) : nullptr, xb};
  {
    Scratch scratch;
    const bf *A = ab, *B = ab + (size_t)C * rows;
    if (m.swapAB) std::swap(A, B);
    bf* ccm = bfGet(rows * C);
    const long long st = (long long)L * L;
    const float alpha = m.divideByLength ? 1.f / L : 1.f;
    if (m.outgoing) bmmBf(false, true, L, L, L, A, st, B, st, ccm, st, C, alpha);
    else bmmBf(true, false, L, L, L, B, st, A, st, ccm, st, C, alpha);
    tmplTriCenterLn64BfK<<<(unsigned)((rows + 31) / 32), 256, 0, STREAM>>>(ccm, m.lnCenter.g.w, m.lnCenter.b.w, cn, xb,
                                                                           s.lnC.rstd, rows, m.lnCenter.eps);
  }
  bf* po = bfGet(rows * C);
  linearFwdBf(m.out, cn, po, rows);
  if (rs.in && ((uintptr_t)out | (uintptr_t)rs.in) % 16 == 0 && (uintptr_t)po % 8 == 0 && (uintptr_t)(gs + I2) % 8 == 0)
    gateResid4K<<<blocks(rows * C / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(out),
        reinterpret_cast<const float4*>(rs.in), reinterpret_cast<const uint2*>(po), gs + I2, rs.keep, L, L, C, GS,
        rs.perRow, rs.rate);
  else {
    gateOutLdBfK<<<blocks(rows * C), 256, 0, STREAM>>>(out, po, gs + I2, rows, C, GS);
    if (rs.in) residAdd(out, rs, out, L, L, C);
  }
  s.xn = reinterpret_cast<real*>(xn); s.proj = reinterpret_cast<real*>(gs); s.gate = reinterpret_cast<real*>(W);
  s.ab = reinterpret_cast<real*>(ab); s.cn = reinterpret_cast<real*>(cn); s.og = reinterpret_cast<real*>(po);
  return s;
}
#endif
inline TriMulSave tmplTriMulFwd(const TriMul& t, const real* pair, const real* mask, real* out, int n,
                                const Resid& rs, bool needSave) {
#ifndef GRAD_F64
  if (BF16 && t.C == 64 && t.I == 64 && flash::hasSm80()) return tmplTriMulForward64Bf(t, pair, mask, out, n, rs, needSave);
#endif
  return triMulForward(t, pair, mask, out, n, rs);
}
// forward-only pairformer block (no single track): each sub-layer rewinds its saves immediately, no tail D2D copies
inline void tmplBlockFwdOnly(Pairformer& b, const Dialect& d, const real* pairIn, real* pairOut, const real* pairMask,
                             int n) {
  if (b.parallel) {
    Scratch sc;
    pairformerForward(b, d, pairIn, nullptr, pairMask, pairMask, nullptr, nullptr, pairOut, nullptr, n);
    return;
  }
  Scratch sc;
  const int Cz = b.triOut.C;
  const size_t nn = (size_t)n * n;
  b.triOut.divideByLength = b.triIn.divideByLength = d.divideByLength;
  const float rate = b.dropRate;
  auto link = [&](const real* in, bool perRow, int mod) {
    perRow = dropAxis(perRow, b.dropLines);
    return Resid{in, rate > 0 ? dropTable(n, n, Cz, perRow, rate, dropMix(b.dropSeed * 8 + mod), b.dropLines) : nullptr, perRow, rate};
  };
  real* tmp = ARENA.get(nn * Cz);
  { Scratch ms; tmplTriMulFwd(b.triOut, pairIn, pairMask, tmp, n, link(pairIn, true, DROP3_TRI_OUT), false); }
  { Scratch ms; tmplTriMulFwd(b.triIn, tmp, pairMask, pairOut, n, link(tmp, true, DROP3_TRI_IN), false); }
  if (b.hasGrid) {
    if (rate > 0) {
      { Scratch ms; gridForward(b.grid1, d, pairOut, pairMask, pairMask, tmp, n, link(pairOut, true, DROP3_START)); }
      { Scratch ms; gridForward(b.grid2, d, tmp, pairMask, pairMask, pairOut, n, link(tmp, false, DROP3_END)); }
    } else {
      { Scratch ms; gridForward(b.grid1, d, pairOut, pairMask, pairMask, pairOut, n); }
      { Scratch ms; gridForward(b.grid2, d, pairOut, pairMask, pairMask, pairOut, n); }
    }
  }
  { Scratch ms; gtForward(b.pairTrans, pairOut, pairOut, nn, 1); }
}
#ifndef GRAD_F64
// BF16 replay forward: every LayerNorm saves x - mean in bf16, so one ping-pong buffer replaces p1..pair5
inline PairformerSave tmplBlockFwdSaveBf(Pairformer& b, const Dialect& d, const float* pairIn, float* pairOut,
                                         const float* pairMask, int n) {
  const int Cz = b.triOut.C;
  const size_t nn = (size_t)n * n;
  PairformerSave s{}; s.n = n; s.pair0 = pairIn;
  b.triOut.divideByLength = b.triIn.divideByLength = d.divideByLength;
  const bool chunked = gtChunkRows(b.pairTrans, nn) < nn;
  const bool prev[5] = {b.triOut.lnIn.saveBf, b.triIn.lnIn.saveBf, b.grid1.ln.saveBf, b.grid2.ln.saveBf, b.pairTrans.ln.saveBf};
  b.triOut.lnIn.saveBf = b.triIn.lnIn.saveBf = b.grid1.ln.saveBf = b.grid2.ln.saveBf = true;
  if (!chunked) b.pairTrans.ln.saveBf = true;
  const float rate = b.dropRate;
  auto link = [&](const float* in, bool perRow, int mod) {
    perRow = dropAxis(perRow, b.dropLines);
    return Resid{in, rate > 0 ? dropTable(n, n, Cz, perRow, rate, dropMix(b.dropSeed * 8 + mod), b.dropLines) : nullptr, perRow, rate};
  };
  float* tmp = ARENA.get(nn * Cz);
  s.tOut = tmplTriMulFwd(b.triOut, pairIn, pairMask, tmp, n, link(pairIn, true, DROP3_TRI_OUT), true);
  s.tIn = tmplTriMulFwd(b.triIn, tmp, pairMask, pairOut, n, link(tmp, true, DROP3_TRI_IN), true);
  if (b.hasGrid) {
    if (rate > 0) {
      s.g1 = gridForward(b.grid1, d, pairOut, pairMask, pairMask, tmp, n, link(pairOut, true, DROP3_START));
      s.g2 = gridForward(b.grid2, d, tmp, pairMask, pairMask, pairOut, n, link(tmp, false, DROP3_END));
    } else {
      s.g1 = gridForward(b.grid1, d, pairOut, pairMask, pairMask, pairOut, n);
      s.g2 = gridForward(b.grid2, d, pairOut, pairMask, pairMask, pairOut, n);
    }
  }
  if (chunked) {
    GK(cudaMemcpyAsync(tmp, pairOut, nn * Cz * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    s.pt = gtForward(b.pairTrans, tmp, pairOut, nn, 1);
  } else s.pt = gtForward(b.pairTrans, pairOut, pairOut, nn, 1);
  b.triOut.lnIn.saveBf = prev[0]; b.triIn.lnIn.saveBf = prev[1];
  b.grid1.ln.saveBf = prev[2]; b.grid2.ln.saveBf = prev[3]; b.pairTrans.ln.saveBf = prev[4];
  return s;
}
inline void tmplBlockBwdBf(Pairformer& b, const Dialect& d, const PairformerSave& s, const float* pairMask, bf* dpb) {
  {
    const bool prevPt = b.pairTrans.ln.saveBf;
    b.pairTrans.ln.saveBf = true;
    gtBackward(b.pairTrans, s.pt, dpb, dpb);
    b.pairTrans.ln.saveBf = prevPt;
  }
  const float rate = b.dropRate;
  auto du = [&](bool perRow, int mod) -> const bf* {
    return rate > 0 ? drop3Bf(dpb, s.n, s.n, b.triOut.C, perRow, rate, b.dropSeed, mod, b.dropLines) : dpb;
  };
  if (b.hasGrid) {
    { Scratch sc; gridBackward(b.grid2, d, s.g2, pairMask, pairMask, du(false, DROP3_END), dpb); }
    { Scratch sc; gridBackward(b.grid1, d, s.g1, pairMask, pairMask, du(true, DROP3_START), dpb); }
  }
  { Scratch sc; triMulBackward(b.triIn, s.tIn, pairMask, du(true, DROP3_TRI_IN), dpb); }
  { Scratch sc; triMulBackward(b.triOut, s.tOut, pairMask, du(true, DROP3_TRI_OUT), dpb); }
}
#endif
// act = query + slot k's features (the stack's input)
inline void templateInput(TemplateEmbedder& m, const TemplateSlot& k, const real* query, real* act, int n) {
  const size_t pairs = (size_t)n * n, PC = pairs * m.Ct;
  if (m.fused) {
    if (m.hasFeatBias) tmplCopyBiasK<<<blocks(PC), 256, 0, STREAM>>>(act, query, m.featBias.w, pairs, m.Ct);
    else GK(cudaMemcpyAsync(act, query, PC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
#ifndef GRAD_F64
    if (BF16) { Scratch sc; linearFwdBf(m.aProj, toBf(k.dense, pairs * m.width), act, pairs, 1.f); return; }
#endif
    m.aProj.forward(k.dense, act, pairs, 1);
    return;
  }
  const real* fb = m.hasFeatBias ? m.featBias.w : nullptr;
#ifndef GRAD_F64
  const uintptr_t al = (uintptr_t)act | (uintptr_t)query | (uintptr_t)fb | (uintptr_t)m.w2.w.w | (uintptr_t)m.w3.w.w |
                       (uintptr_t)(k.bin ? ((uintptr_t)m.w0.w | (uintptr_t)m.w1.w | (uintptr_t)m.w4.w |
                                            (uintptr_t)m.w5.w | (uintptr_t)m.w6.w | (uintptr_t)m.w7.w) : 0);
  if (!m.w2.trans && !m.w3.trans && m.Ct % 4 == 0 && !(al & 15)) {
    tmplInput4K<<<blocks(PC / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(act), reinterpret_cast<const float4*>(query),
        reinterpret_cast<const float4*>(fb), k.aatype, reinterpret_cast<const float4*>(m.w2.w.w),
        reinterpret_cast<const float4*>(m.w3.w.w), k.bin, k.pb, k.uv, k.bb, reinterpret_cast<const float4*>(m.w0.w),
        reinterpret_cast<const float4*>(m.w1.w), reinterpret_cast<const float4*>(m.w4.w),
        reinterpret_cast<const float4*>(m.w5.w), reinterpret_cast<const float4*>(m.w6.w),
        reinterpret_cast<const float4*>(m.w7.w), n, m.Ct / 4);
    return;
  }
#endif
  tmplInputK<<<blocks(PC), 256, 0, STREAM>>>(act, query, fb, k.aatype, m.w2.w.w, m.w2.trans, m.w3.w.w, m.w3.trans,
                                             k.bin, k.pb, k.uv, k.bb,
                                             m.w0.w, m.w1.w, m.w4.w, m.w5.w, m.w6.w, m.w7.w, n, m.Ct);
}
inline void tmplStackForward(TemplateEmbedder& m, real* z, const real* pairMask, int n) {
  for (auto& b : m.blocks) tmplBlockFwdOnly(b, m.d, z, z, pairMask, n);
}
// pair [n, n, Cq] -> out (+)= the template term (out may be pair); templates the divisor (every slot, the exporter's)
inline TemplateSave templateForward(TemplateEmbedder& m, const std::vector<TemplateSlot>& slots, int templates,
                                    const real* pair, const real* pairMask, int n, real* out) {
  TemplateSave s{}; s.n = n; s.templates = templates;
  for (const auto& sl : slots) s.live += sl.repeat != 0;
  if (!s.live || n <= 0) return s;
  const size_t pairs = (size_t)n * n, PC = pairs * m.Ct;
#ifndef GRAD_F64
  if (BF16) {
    s.bf = true;
    bf* qnb = bfGet(pairs * m.Cq);
    s.lq = lnForward(m.qln, pair, qnb, pairs, out == pair);
    s.qn = reinterpret_cast<real*>(qnb);
    s.query = ARENA.get(PC);
    linearFwdBf(m.query, qnb, s.query, pairs);
    s.h = reinterpret_cast<real*>(bfGet(PC));
    s.hMask = reinterpret_cast<uint32_t*>(ARENA.get((PC + 31) / 32));
  } else
#endif
  {
    if (out == pair) pair = cloneR(pair, pairs * m.Cq);
    s.qn = ARENA.get(pairs * m.Cq); s.lq = lnForward(m.qln, pair, s.qn, pairs);
    s.query = ARENA.get(PC); m.query.forward(s.qn, s.query, pairs);
    s.h = ARENA.get(PC);
  }
  s.lo.assign(slots.size(), LnSave{});
  for (size_t k = 0; k < slots.size(); ++k)
    if (slots[k].repeat != 0) s.lo[k] = LnSave{nullptr, ARENA.get(pairs), ARENA.get(pairs)};
  Scratch sc;
  real* summed = s.bf ? ARENA.get(PC) : s.h;
  real* ins0 = ARENA.get(PC);
  real* z = m.blocks.empty() ? ins0 : ARENA.get(PC);
  bool first = true;
  for (size_t k = 0; k < slots.size(); ++k) {
    if (slots[k].repeat == 0) continue;
    templateInput(m, slots[k], s.query, ins0, n);
    for (size_t b = 0; b < m.blocks.size(); ++b)
      tmplBlockFwdOnly(m.blocks[b], m.d, b == 0 ? ins0 : z, z, pairMask, n);
    const real* cov = m.chaiMask ? slots[k].coverage : nullptr;
    tmplOutLnAddK<<<blocks(pairs, 8), 256, 0, STREAM>>>(z, m.outer ? ins0 : nullptr, m.outLn.g.w, m.outLn.b.w, cov,
        summed, s.lo[k].mean, s.lo[k].rstd, pairs, m.Ct, m.outLn.eps, slots[k].repeat, first);
    first = false;
  }
  const real scale = (real)(1 / (1e-7 + templates));
#ifndef GRAD_F64
  if (s.bf) {
    bf* hb = reinterpret_cast<bf*>(s.h);
    tmplReluScaleBfMaskK<<<blocks(PC), 256, 0, STREAM>>>(summed, hb, s.hMask, scale, PC);
    linearFwdBf(m.outLin, hb, out, pairs, 1.f);
    return s;
  }
#endif
  tmplReluScaleK<<<blocks(PC), 256, 0, STREAM>>>(s.h, s.h, scale, PC);
  m.outLin.forward(s.h, out, pairs, 1);
  return s;
}
// slot k's feature gradients (+= da into dq, plus featBias and either aProj or the nine projections)
template <class DA>
inline void tmplSlotFeaturesBwd(TemplateEmbedder& m, const TemplateSlot& sl, const DA* da, real* dq, int n) {
  const size_t pairs = (size_t)n * n, PC = pairs * m.Ct;
  if (m.fused) {
#ifndef GRAD_F64
    if constexpr (sizeof(DA) == 2) {
      if (PC % 2 == 0)
        tmplAddBf2ToFK<<<blocks(PC / 2), 256, 0, STREAM>>>(reinterpret_cast<float2*>(dq),
                                                           reinterpret_cast<const __nv_bfloat162*>(da), PC / 2);
      else tmplAddBfToFK<<<blocks(PC), 256, 0, STREAM>>>(dq, da, PC);
      if (m.hasFeatBias) colSumBf(m.featBias.g, da, pairs, m.Ct, m.Ct);
      if (m.aProj.w.g) {
        Scratch sc;
        const bf* x = toBf(sl.dense, pairs * m.width);
        if (m.aProj.trans) mmATBf(da, x, m.aProj.w.g, (int)pairs, m.Ct, m.width);
        else mmATBf(x, da, m.aProj.w.g, (int)pairs, m.width, m.Ct);
      }
      return;
    }
#endif
    if constexpr (sizeof(DA) != 2) {
      add(dq, da, PC);
      if (m.hasFeatBias) colSum(m.featBias.g, da, pairs, m.Ct);
      m.aProj.backward(sl.dense, da, nullptr, pairs);
      return;
    }
  }
  const size_t smem = (size_t)(62 + m.bins) * 64 * sizeof(real);
  // Per host thread and DA. A change of device invalidates both cached settings.
  static thread_local int cachedDevice = -1, maxOptin = 0;
  static thread_local bool optedIn = false;
  if (m.Ct == 64 && n > 0) {
    int dev;
    GK(cudaGetDevice(&dev));
    if (dev != cachedDevice) {
      int limit;
      GK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
      maxOptin = std::min(80 * 1024, limit);
      optedIn = false;
      cachedDevice = dev;
    }
  }
  if (m.Ct == 64 && n > 0 && smem <= (size_t)maxOptin) {
    Scratch sc;
    if (smem > 48 * 1024 && !optedIn) {
      // The function attribute is shared. Always set the same ceiling on this
      // device so a smaller launch cannot lower it under another worker.
      GK(cudaFuncSetAttribute(tmplFeatBwd64K<DA>, cudaFuncAttributeMaxDynamicSharedMemorySize, maxOptin));
      optedIn = true;
    }
    const int js = std::max(1, std::min(4, 1024 / n)), G = std::min(n * js, 1024), R = 68 + m.bins;
    real* part = ARENA.get((size_t)G * R * 64);
    tmplFeatBwd64K<DA><<<(unsigned)G, 64, smem, STREAM>>>(da, dq, sl.aatype, sl.bin, sl.pb, sl.uv, sl.bb, part, n, m.bins, js);
    tmplGradReduceK<<<blocks((size_t)R * 64), 256, 0, STREAM>>>(part, G, R, m.bins, m.w2.w.g, m.w2.trans, m.w3.w.g,
        m.w3.trans, sl.bin ? m.w1.g : nullptr, sl.bin ? m.w4.g : nullptr, sl.bin ? m.w5.g : nullptr,
        sl.bin ? m.w6.g : nullptr, sl.bin ? m.w7.g : nullptr, m.hasFeatBias ? m.featBias.g : nullptr,
        sl.bin ? m.w0.g : nullptr);
    return;
  }
  const real* daf = nullptr;
#ifndef GRAD_F64
  if constexpr (sizeof(DA) == 2) { daf = widen(da, PC); } else
#endif
  { daf = reinterpret_cast<const real*>(da); }
  add(dq, daf, PC);
  if (m.hasFeatBias) colSum(m.featBias.g, daf, pairs, m.Ct);
  real* oh = ARENA.get((size_t)n * 31); tmplOneHotK<<<blocks((size_t)n * 31), 256, 0, STREAM>>>(sl.aatype, oh, n);
  real *drow = ARENA.get((size_t)n * m.Ct), *dcol = ARENA.get((size_t)n * m.Ct);
  tmplRowColBwdK<<<blocks((size_t)n * m.Ct), 256, 0, STREAM>>>(daf, drow, dcol, n, m.Ct);
  m.w2.backward(oh, drow, nullptr, n); m.w3.backward(oh, dcol, nullptr, n);
  if (sl.bin)
    tmplGeometryBwdK<<<blocks((size_t)(m.bins + 5) * m.Ct), 256, 0, STREAM>>>(daf, sl.bin, sl.pb, sl.uv, sl.bb,
        m.w0.g, m.w1.g, m.w4.g, m.w5.g, m.w6.g, m.w7.g, pairs, m.Ct, m.bins);
}
// float-gradient stack replay + outLn backward for one live slot (FP32, GRAD_F64, and parallel BF16)
inline void tmplSlotStackBwdFp(TemplateEmbedder& m, const LnSave& loSave, const std::vector<real*>& ins,
                               const real* pairMask, const real* dy, real* da, int n) {
  const int nb = (int)m.blocks.size();
  const size_t pairs = (size_t)n * n, PC = pairs * m.Ct;
  real* dIn = m.outer ? ARENA.get(PC) : nullptr;
  if (nb == 0) {
    real* outk = m.outer ? ARENA.get(PC) : ins[0];
    if (m.outer) add3(outk, ins[0], ins[0], PC);
    LnSave lo = loSave; lo.x = outk;
    lnBackward(m.outLn, lo, dy, da, pairs, false);
    if (dIn) GK(cudaMemcpyAsync(dIn, da, PC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  } else {
    {
      Scratch t;
      real* po = ARENA.get(PC);
      auto bs = pairformerForward(m.blocks[nb - 1], m.d, ins[nb - 1], nullptr, pairMask, pairMask, nullptr, nullptr, po, nullptr, n);
      if (m.outer) add(po, ins[0], PC);
      LnSave lo = loSave; lo.x = po;
      lnBackward(m.outLn, lo, dy, da, pairs, false);
      if (dIn) GK(cudaMemcpyAsync(dIn, da, PC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      pairformerBackward(m.blocks[nb - 1], m.d, bs, pairMask, pairMask, nullptr, da, nullptr, da, nullptr, nullptr);
    }
    for (int b = nb - 1; b-- > 0;) {
      Scratch t;
      real* po = ARENA.get(PC);
      auto bs = pairformerForward(m.blocks[b], m.d, ins[b], nullptr, pairMask, pairMask, nullptr, nullptr, po, nullptr, n);
      pairformerBackward(m.blocks[b], m.d, bs, pairMask, pairMask, nullptr, da, nullptr, da, nullptr, nullptr);
    }
  }
  if (dIn) add(da, dIn, PC);
}
// dout -> every parameter; dpair added (the query's path only: the residual into the pair is the caller's)
inline void templateBackward(TemplateEmbedder& m, const std::vector<TemplateSlot>& slots, const TemplateSave& s,
                             const real* pairMask, const real* dout, real* dpair) {
  if (!s.live || s.n <= 0) return;
  Scratch scratch;
  const int n = s.n, nb = (int)m.blocks.size();
  const size_t pairs = (size_t)n * n, PC = pairs * m.Ct;
  const real scale = (real)(1 / (1e-7 + s.templates));
  const bool prevBf = BF16;
  BF16 = s.bf;
#ifndef GRAD_F64
  bool anyParallel = false;
  for (int b = 0; b < nb; ++b) anyParallel |= m.blocks[b].parallel;
  const bool bfStack = s.bf && m.Ct % 32 == 0 && m.Ct <= 256 && !anyParallel;
  if (s.bf) {
    const bf* hb = reinterpret_cast<const bf*>(s.h);
    float* dsum = ARENA.get(PC);
    linearBwdBf(m.outLin, hb, toBf(dout, pairs * m.Cq), dsum, pairs);
    tmplReluScaleBwdMaskK<<<blocks(PC), 256, 0, STREAM>>>(s.hMask, dsum, scale, PC);
    real* dq = ARENA.zeros(PC);
    for (size_t k = 0; k < slots.size(); ++k) {
      if (slots[k].repeat == 0) continue;
      Scratch sc;
      const real* cov = m.chaiMask ? slots[k].coverage : nullptr;
      float* dy = ARENA.get(PC);
      tmplScaleMaskK<<<blocks(PC), 256, 0, STREAM>>>(dy, dsum, cov, slots[k].repeat, pairs, m.Ct);
      real* ins0 = ARENA.get(PC);
      templateInput(m, slots[k], s.query, ins0, n);
      std::vector<real*> ins(std::max(nb, 1));
      ins[0] = ins0;
      for (int b = 1; b < nb; ++b) {
        ins[b] = ARENA.get(PC);
        tmplBlockFwdOnly(m.blocks[b - 1], m.d, ins[b - 1], ins[b], pairMask, n);
      }
      if (bfStack) {
        float* da0 = m.outer ? ARENA.get(PC) : nullptr;
        bf* dab = (m.outer && nb == 0) ? nullptr : bfGet(PC);
        if (nb == 0) {
          real* outk = m.outer ? ARENA.get(PC) : ins0;
          if (m.outer) add3(outk, ins0, ins0, PC);
          LnSave lo = s.lo[k]; lo.x = outk;
          if (m.outer) { lnBackward(m.outLn, lo, dy, da0, pairs, false); add(da0, da0, PC); }
          else lnBackward(m.outLn, lo, dy, dab, pairs, false);
        } else {
          {
            Scratch t;
            real* po = ARENA.get(PC);
            auto bs = tmplBlockFwdSaveBf(m.blocks[nb - 1], m.d, ins[nb - 1], po, pairMask, n);
            if (m.outer) add(po, ins0, PC);
            LnSave lo = s.lo[k]; lo.x = po;
            if (m.outer) { lnBackward(m.outLn, lo, dy, da0, pairs, false); toBf(da0, dab, PC); }
            else lnBackward(m.outLn, lo, dy, dab, pairs, false);
            tmplBlockBwdBf(m.blocks[nb - 1], m.d, bs, pairMask, dab);
          }
          for (int b = nb - 1; b-- > 0;) {
            Scratch t;
            real* po = ARENA.get(PC);
            auto bs = tmplBlockFwdSaveBf(m.blocks[b], m.d, ins[b], po, pairMask, n);
            tmplBlockBwdBf(m.blocks[b], m.d, bs, pairMask, dab);
          }
          if (m.outer) {
            if (PC % 2 == 0)
              tmplAddBf2ToFK<<<blocks(PC / 2), 256, 0, STREAM>>>(reinterpret_cast<float2*>(da0),
                                                                 reinterpret_cast<const __nv_bfloat162*>(dab), PC / 2);
            else tmplAddBfToFK<<<blocks(PC), 256, 0, STREAM>>>(da0, dab, PC);
          }
        }
        if (m.outer) tmplSlotFeaturesBwd(m, slots[k], da0, dq, n);
        else tmplSlotFeaturesBwd(m, slots[k], dab, dq, n);
      } else {
        real* da = ARENA.get(PC);
        tmplSlotStackBwdFp(m, s.lo[k], ins, pairMask, dy, da, n);
        tmplSlotFeaturesBwd(m, slots[k], da, dq, n);
      }
    }
    bf* dqnb = bfGet(pairs * m.Cq);
    linearBwdBf(m.query, reinterpret_cast<const bf*>(s.qn), toBf(dq, PC), dqnb, pairs);
    lnBackward(m.qln, s.lq, dqnb, dpair, pairs, true);
    BF16 = prevBf;
    return;
  }
#endif
  real* dsum = ARENA.get(PC); m.outLin.backward(s.h, dout, dsum, pairs);
  tmplReluScaleBwdHK<<<blocks(PC), 256, 0, STREAM>>>(s.h, dsum, scale, PC);
  real* dq = ARENA.zeros(PC);
  for (size_t k = 0; k < slots.size(); ++k) {
    if (slots[k].repeat == 0) continue;
    Scratch sc;
    const real* cov = m.chaiMask ? slots[k].coverage : nullptr;
    real* dy = ARENA.get(PC);
    tmplScaleMaskK<<<blocks(PC), 256, 0, STREAM>>>(dy, dsum, cov, slots[k].repeat, pairs, m.Ct);
    real* ins0 = ARENA.get(PC);
    templateInput(m, slots[k], s.query, ins0, n);
    std::vector<real*> ins(std::max(nb, 1));
    ins[0] = ins0;
    for (int b = 1; b < nb; ++b) {
      ins[b] = ARENA.get(PC);
      tmplBlockFwdOnly(m.blocks[b - 1], m.d, ins[b - 1], ins[b], pairMask, n);
    }
    real* da = ARENA.get(PC);
    tmplSlotStackBwdFp(m, s.lo[k], ins, pairMask, dy, da, n);
    tmplSlotFeaturesBwd(m, slots[k], da, dq, n);
  }
  real* dqn = ARENA.get(pairs * m.Cq); m.query.backward(s.qn, dq, dqn, pairs);
  lnBackward(m.qln, s.lq, dqn, dpair, pairs, true);
  BF16 = prevBf;
}

}  // namespace af3
}  // namespace grad
