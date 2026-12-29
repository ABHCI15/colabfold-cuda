// The protein language-model towers for training: ESM-C (plm/esmc.cuh) and ESM2 (plm/esm2.cuh) as one
// pre-LayerNorm transformer block with flags, forward with saves and backward into every parameter.
//
//   ESM-C:  h = LN(x; attn_norm) qkv;  q, k = LN(q; q_norm), LN(k; k_norm) over the full width, scale only;
//           RoPE (split halves, head 64, position = row); attention within a chain; x += h_attn Wout / r;
//           x += swiglu(LN(x; ffn_norm) W1) W2 / r   (r = sqrt(layers / 36)); out = LN(x; final_norm), scale only
//   ESM2:   biases on every Linear, no q/k norms, x = embed * 0.88 for unmasked inputs (train_plm.cu
//           accounts for the observed mask fraction), exact GELU, final LN with offset
//
// The sequence head (Linear, GELU, LayerNorm, Linear to the vocabulary) and a masked-LM cross entropy
// close it into a loss. Rematerialised per block like grad/af2.cuh's stack: each block's input kept, its
// forward replayed before its backward.
#pragma once
#include "pair.cuh"
#include "plmlora.cuh"

namespace grad {
namespace plm {

struct Config {
  int C = 1152, H = 18, D = 64, F = 3072, layers = 36, vocab = 64;
  bool swiglu = true, qkNorm = true, bias = false, finalOffset = false;
  real residual = 1;      // the residual branch's multiplier, 1 / sqrt(layers / 36) for ESM-C
  real embedScale = 1;    // ESM2: 1 - 0.15 * 0.8
  double ropeBase = 10000;
  bool trans = false, tied = false;   // published (out, in) matrices; ESM2 shares the decoder with the embedding
  real* angles = nullptr;
  unsigned long long loraSeed = 0;   // per microbatch, reused on replay, zero in evaluation
};

struct BlockLinear : Linear {
  Lora lora;
  bool needsInput() const { return w.g || lora.count; }
#ifndef GRAD_F64
  const bf* frozen = nullptr;   // optional rounded copy of a frozen weight
#endif
};
struct Block {
  LayerNorm ln1, qn, kn, ln2;
  BlockLinear qkv, out, fc1, fc2;
};
struct Head {
  Linear dense, out;
  LayerNorm ln;
  bool present = false;
};
struct Tower {
  Config cfg;
  Param embed;
  std::vector<Block> blocks;
  LayerNorm final;
  Head head;
  Params params;
};

template<class F>
inline void forEachLora(Tower& t, F f) {
  for (auto& b : t.blocks)
    for (auto* l : {&b.qkv, &b.out, &b.fc1, &b.fc2})
      if (l->lora.count) f(*l, l->lora);
}

// every base parameter, by the bundle's name (plm's), with its size
inline void forEachParam(Tower& t, const std::function<void(const std::string&, Param&, size_t)>& f) {
  const Config& c = t.cfg;
  auto ln = [&](const std::string& n, LayerNorm& l, int C, bool offset) {
    l.C = C; f(n + "/scale", l.g, C); if (offset) f(n + "/offset", l.b, C);
  };
  auto lin = [&](const std::string& n, Linear& l, int K, int N, bool bias) {
    l.K = K; l.N = N; l.hasBias = bias; l.trans = c.trans;
    f(n + "/weights", l.w, (size_t)K * N); if (bias) f(n + "/bias", l.b, N);
  };
  f("embed/weights", t.embed, (size_t)c.vocab * c.C);
  t.blocks.resize(c.layers);
  for (int l = 0; l < c.layers; ++l) {
    Block& b = t.blocks[l];
    std::string B = "blocks/" + std::to_string(l) + "/";
    ln(B + "attn_norm", b.ln1, c.C, true);
    lin(B + "qkv", b.qkv, c.C, 3 * c.C, c.bias);
    if (c.qkNorm) { ln(B + "q_norm", b.qn, c.C, false); ln(B + "k_norm", b.kn, c.C, false); }
    lin(B + "attn_out", b.out, c.C, c.C, c.bias);
    ln(B + "ffn_norm", b.ln2, c.C, true);
    lin(B + "fc1", b.fc1, c.C, c.swiglu ? 2 * c.F : c.F, c.bias);
    lin(B + "fc2", b.fc2, c.F, c.C, c.bias);
  }
  ln("final_norm", t.final, c.C, c.finalOffset);
  if (t.head.present) {
    lin("head/dense", t.head.dense, c.C, c.C, true);
    ln("head/norm", t.head.ln, c.C, true);
    if (c.tied) {
      Linear& out = t.head.out;
      out.K = c.C; out.N = c.vocab; out.hasBias = out.trans = true;
      out.w = t.embed;   // both gradients accumulate into one Param, stepped once
      f("head/out/bias", out.b, c.vocab);
    } else lin("head/out", t.head.out, c.C, c.vocab, true);
  }
}
inline void allocTower(Tower& t) {
  forEachParam(t, [&](const std::string& n, Param& p, size_t len) { allocParam(p, n, len); t.params.add(p); });
}

inline void copyCols(const real* x, int ldx, real* y, int ldy, size_t rows, int cols, bool accumulate = false) {
  copyColsK<<<blocks(rows * cols), 256, 0, STREAM>>>(x, ldx, y, ldy, rows, cols, accumulate);
}
// y = x + a * u
__global__ void addScaledK(real* y, const real* x, const real* u, real a, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = x[t] + a * u[t];
}

// ---------------------------------------------------------------- vectorised elementwise pieces
__global__ void embed4K(const int* __restrict__ ids, const float4* __restrict__ table, float4* __restrict__ x,
                        size_t rows, int C4, float scale) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const float4 v = table[(size_t)ids[t / C4] * C4 + t % C4];
  x[t] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
}
inline void plmEmbed(const int* ids, const real* table, real* x, size_t rows, int C, real scale) {
  if (!rows) return;
  if (sizeof(real) == 4 && C % 4 == 0 && !(((uintptr_t)table | (uintptr_t)x) & 15))
    embed4K<<<blocks(rows * (C / 4)), 256, 0, STREAM>>>(ids, reinterpret_cast<const float4*>(table),
                                                        reinterpret_cast<float4*>(x), rows, C / 4, (float)scale);
  else
    embedK<<<blocks(rows * C), 256, 0, STREAM>>>(ids, table, x, rows, C, scale);
}

__global__ void addScaled4K(float4* __restrict__ y, const float4* __restrict__ x, const float4* __restrict__ u,
                            float a, size_t n4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 xv = x[t], uv = u[t];
  y[t] = make_float4(xv.x + a * uv.x, xv.y + a * uv.y, xv.z + a * uv.z, xv.w + a * uv.w);
}
__global__ void addScaledBias4K(float4* __restrict__ y, const float4* __restrict__ x, const float4* __restrict__ u,
                                const float4* __restrict__ b, float a, size_t rows, int C4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C4) return;
  const float4 xv = x[t], uv = u[t], bv = b[t % C4];
  y[t] = make_float4(xv.x + a * (uv.x + bv.x), xv.y + a * (uv.y + bv.y),
                     xv.z + a * (uv.z + bv.z), xv.w + a * (uv.w + bv.w));
}
__global__ void addScaledBiasK(real* __restrict__ y, const real* __restrict__ x, const real* __restrict__ u,
                               const real* __restrict__ b, real a, size_t rows, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * (size_t)C) y[t] = x[t] + a * (u[t] + (b ? b[t % C] : (real)0));
}
inline void addScaledBias(real* y, const real* x, const real* u, const real* b, real a, size_t rows, int C) {
  const size_t n = rows * (size_t)C;
  if (!n) return;
  if (sizeof(real) == 4 && C % 4 == 0 && !(((uintptr_t)y | (uintptr_t)x | (uintptr_t)u | (uintptr_t)b) & 15)) {
    if (!b)
      addScaled4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x),
                                                     reinterpret_cast<const float4*>(u), (float)a, n / 4);
    else
      addScaledBias4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x),
                                                         reinterpret_cast<const float4*>(u),
                                                         reinterpret_cast<const float4*>(b), (float)a, rows, C / 4);
    return;
  }
  addScaledBiasK<<<blocks(n), 256, 0, STREAM>>>(y, x, u, b, a, rows, C);
}

__global__ void scaleCopy4K(float4* __restrict__ y, const float4* __restrict__ x, float a, size_t n4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n4) { const float4 v = x[t]; y[t] = make_float4(v.x * a, v.y * a, v.z * a, v.w * a); }
}
__global__ void scaleCopyK(real* __restrict__ y, const real* __restrict__ x, real a, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = x[t] * a;
}
inline void scaleCopy(real* y, const real* x, real a, size_t n) {
  if (!n) return;
  if (sizeof(real) == 4 && n % 4 == 0 && !(((uintptr_t)y | (uintptr_t)x) & 15))
    scaleCopy4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x), (float)a, n / 4);
  else
    scaleCopyK<<<blocks(n), 256, 0, STREAM>>>(y, x, a, n);
}

__global__ void swiglu4K(const float4* __restrict__ h, float4* __restrict__ g, size_t rows, int F4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)F4) return;
  const size_t r = t / F4, f = t % F4;
  const float4 a = h[r * 2 * F4 + f], b = h[r * 2 * F4 + F4 + f];
  g[t] = make_float4(a.x / (1.f + expf(-a.x)) * b.x, a.y / (1.f + expf(-a.y)) * b.y,
                     a.z / (1.f + expf(-a.z)) * b.z, a.w / (1.f + expf(-a.w)) * b.w);
}
__global__ void swigluBwd4K(const float4* __restrict__ h, const float4* __restrict__ dg, float4* __restrict__ dh,
                            size_t rows, int F4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)F4) return;
  const size_t r = t / F4, f = t % F4;
  const float4 a = h[r * 2 * F4 + f], b = h[r * 2 * F4 + F4 + f], d = dg[t];
  const float s0 = 1.f / (1.f + expf(-a.x)), s1 = 1.f / (1.f + expf(-a.y)),
              s2 = 1.f / (1.f + expf(-a.z)), s3 = 1.f / (1.f + expf(-a.w));
  dh[r * 2 * F4 + f] = make_float4(d.x * b.x * (s0 + a.x * s0 * (1.f - s0)), d.y * b.y * (s1 + a.y * s1 * (1.f - s1)),
                                   d.z * b.z * (s2 + a.z * s2 * (1.f - s2)), d.w * b.w * (s3 + a.w * s3 * (1.f - s3)));
  dh[r * 2 * F4 + F4 + f] = make_float4(d.x * a.x * s0, d.y * a.y * s1, d.z * a.z * s2, d.w * a.w * s3);
}
inline void plmSwiglu(const real* h, real* g, size_t rows, int F) {
  if (!rows) return;
  if (sizeof(real) == 4 && F % 4 == 0 && !(((uintptr_t)h | (uintptr_t)g) & 15))
    swiglu4K<<<blocks(rows * (F / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(h), reinterpret_cast<float4*>(g), rows, F / 4);
  else
    swigluK<<<blocks(rows * F), 256, 0, STREAM>>>(h, g, rows, F);
}
inline void plmSwigluBwd(const real* h, const real* dg, real* dh, size_t rows, int F) {
  if (!rows) return;
  if (sizeof(real) == 4 && F % 4 == 0 && !(((uintptr_t)h | (uintptr_t)dg | (uintptr_t)dh) & 15))
    swigluBwd4K<<<blocks(rows * (F / 4)), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(h), reinterpret_cast<const float4*>(dg),
                                                            reinterpret_cast<float4*>(dh), rows, F / 4);
  else
    swigluBwdK<<<blocks(rows * F), 256, 0, STREAM>>>(h, dg, dh, rows, F);
}

__device__ __forceinline__ float geluF(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }
__device__ __forceinline__ float geluGradF(float v) {
  return 0.5f * (1.f + erff(v * 0.70710678118654752f)) + v * expf(-0.5f * v * v) * 0.3989422804014327f;
}
__global__ void gelu4K(float4* __restrict__ y, const float4* __restrict__ x, size_t n4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 v = x[t];
  y[t] = make_float4(geluF(v.x), geluF(v.y), geluF(v.z), geluF(v.w));
}
__global__ void geluBwd4K(float4* __restrict__ d, const float4* __restrict__ x, size_t n4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 dv = d[t], xv = x[t];
  d[t] = make_float4(dv.x * geluGradF(xv.x), dv.y * geluGradF(xv.y), dv.z * geluGradF(xv.z), dv.w * geluGradF(xv.w));
}
inline void plmGelu(real* y, const real* x, size_t n) {
  if (!n) return;
  if (sizeof(real) == 4 && n % 4 == 0 && !(((uintptr_t)y | (uintptr_t)x) & 15))
    gelu4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x), n / 4);
  else
    geluK<<<blocks(n), 256, 0, STREAM>>>(y, x, n);
}
inline void plmGeluBwd(real* d, const real* x, size_t n) {
  if (!n) return;
  if (sizeof(real) == 4 && n % 4 == 0 && !(((uintptr_t)d | (uintptr_t)x) & 15))
    geluBwd4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<float4*>(d), reinterpret_cast<const float4*>(x), n / 4);
  else
    geluBwdK<<<blocks(n), 256, 0, STREAM>>>(d, x, n);
}

#ifndef GRAD_F64
__global__ void scaleToBf4K(const float4* __restrict__ x, uint2* __restrict__ y, float a, size_t n4) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n4) return;
  const float4 v = x[t];
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * a, v.y * a);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * a, v.w * a);
  y[t] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}
__global__ void scaleToBfK(const float* __restrict__ x, bf* __restrict__ y, float a, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2bfloat16(x[t] * a);
}
inline void scaleToBf(const float* x, bf* y, float a, size_t n) {
  if (!n) return;
  if (n % 4 == 0 && !((uintptr_t)x & 15) && !((uintptr_t)y & 7))
    scaleToBf4K<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(y), a, n / 4);
  else
    scaleToBfK<<<blocks(n), 256, 0, STREAM>>>(x, y, a, n);
}
__global__ void geluBf8K(const uint4* __restrict__ h, uint4* __restrict__ g, size_t n8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n8) return;
  float a[8], o[8];
  bf8(h[t], a);
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = geluF(a[i]);
  g[t] = bf8(o);
}
__global__ void geluBfK(const bf* __restrict__ h, bf* __restrict__ g, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) g[t] = __float2bfloat16(geluF(__bfloat162float(h[t])));
}
__global__ void geluBwdBf8K(const uint4* __restrict__ h, const uint4* __restrict__ dg, uint4* __restrict__ dh, size_t n8) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n8) return;
  float a[8], d[8], o[8];
  bf8(h[t], a); bf8(dg[t], d);
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = d[i] * geluGradF(a[i]);
  dh[t] = bf8(o);
}
__global__ void geluBwdBfK(const bf* __restrict__ h, const bf* __restrict__ dg, bf* __restrict__ dh, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) dh[t] = __float2bfloat16(__bfloat162float(dg[t]) * geluGradF(__bfloat162float(h[t])));
}
inline void plmGeluBf(const bf* h, bf* g, size_t n) {
  if (!n) return;
  if (n % 8 == 0 && !(((uintptr_t)h | (uintptr_t)g) & 15))
    geluBf8K<<<blocks(n / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h), reinterpret_cast<uint4*>(g), n / 8);
  else
    geluBfK<<<blocks(n), 256, 0, STREAM>>>(h, g, n);
}
inline void plmGeluBwdBf(const bf* h, const bf* dg, bf* dh, size_t n) {
  if (!n) return;
  if (n % 8 == 0 && !(((uintptr_t)h | (uintptr_t)dg | (uintptr_t)dh) & 15))
    geluBwdBf8K<<<blocks(n / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h), reinterpret_cast<const uint4*>(dg),
                                                   reinterpret_cast<uint4*>(dh), n / 8);
  else
    geluBwdBfK<<<blocks(n), 256, 0, STREAM>>>(h, dg, dh, n);
}
struct BfW4 { const float* src[4]; __nv_bfloat162* dst[4]; size_t end[5]; };
__global__ void toBf4K(BfW4 p) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.end[4]) return;
  const int r = (i >= p.end[2]) ? ((i >= p.end[3]) ? 3 : 2) : ((i >= p.end[1]) ? 1 : 0);
  const size_t j = i - p.end[r];
  const float2 v = reinterpret_cast<const float2*>(p.src[r])[j];
  p.dst[r][j] = __floats2bfloat162_rn(v.x, v.y);
}
#endif

// ---------------------------------------------------------------- precomputed RoPE and fused QK-Norm + RoPE
// cs [rows, D / 2, 2]: (cos, sin) per (row, pair), shared across heads, q/k and every block
__global__ void ropeTableK(real* __restrict__ cs, size_t rows, int D, const int* __restrict__ pos, double base) {
  const int half = D / 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)half) return;
  const int d = (int)(t % half), row = (int)(t / half);
  const double ang = (double)(pos ? pos[row] : row) * pow(base, -2.0 * d / D);
  cs[2 * t] = (real)cos(ang);
  cs[2 * t + 1] = (real)sin(ang);
}
inline real* ropeTable(size_t R, int D, const int* pos, double base) {
  if (!R) return nullptr;
  real* cs = ARENA.get(R * (size_t)D);
  ropeTableK<<<blocks(R * (size_t)(D / 2)), 256, 0, STREAM>>>(cs, R, D, pos, base);
  return cs;
}
template <class T>
__global__ void ropeApply2K(T* __restrict__ q, T* __restrict__ k, const real* __restrict__ cs, size_t rows, int heads,
                            int D, int ld, real sign) {
  const int half = D / 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)heads * half) return;
  const int d = (int)(t % half), h = (int)((t / half) % heads);
  const size_t row = t / ((size_t)half * heads);
  const real c = cs[(row * half + d) * 2], s = cs[(row * half + d) * 2 + 1] * sign;
  T* pq = q + row * ld + h * D + d;
  const real aq = ldr(pq), bq = ldr(pq + half);
  str(pq, aq * c - bq * s);
  str(pq + half, aq * s + bq * c);
  if (k) {
    T* pk = k + row * ld + h * D + d;
    const real ak = ldr(pk), bk = ldr(pk + half);
    str(pk, ak * c - bk * s);
    str(pk + half, ak * s + bk * c);
  }
}

// D = 64: lane d (0..31) owns both halves (h*64 + d, h*64 + 32 + d) of every head, so Q/K LayerNorm and RoPE fuse in-lane
template <int H, class T>
__global__ void __launch_bounds__(256)
qkNormRopeFwdK(const T* __restrict__ qkv, const real* __restrict__ qg, const real* __restrict__ kg,
               const real* __restrict__ cs, T* __restrict__ qOut, T* __restrict__ kOut,
               real* __restrict__ qMean, real* __restrict__ qRstd, real* __restrict__ kMean, real* __restrict__ kRstd,
               size_t rows, real qEps, real kEps) {
  constexpr int C = H * 64;
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31, isK = blockIdx.y;
  if (r >= rows) return;
  const T* xr = qkv + r * (3 * C) + isK * C;
  T* yr = (isK ? kOut : qOut) + r * C;
  const real* g = isK ? kg : qg;
  real xv[2 * H], s = 0;
#pragma unroll
  for (int k = 0; k < 2 * H; ++k) {
    xv[k] = ldr(xr + k * 32 + lane);
    s += xv[k];
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
#pragma unroll
  for (int k = 0; k < 2 * H; ++k) {
    const real d = xv[k] - mu;
    v += d * d;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + (isK ? kEps : qEps));
  const real c = cs[(r * 32 + lane) * 2], sn = cs[(r * 32 + lane) * 2 + 1];
#pragma unroll
  for (int h = 0; h < H; ++h) {
    const int c0 = h * 64 + lane, c1 = c0 + 32;
    const real a = (xv[2 * h] - mu) * rs * (g ? g[c0] : (real)1);
    const real b = (xv[2 * h + 1] - mu) * rs * (g ? g[c1] : (real)1);
    str(yr + c0, a * c - b * sn);
    str(yr + c1, a * sn + b * c);
  }
  if (lane == 0 && qMean) {
    (isK ? kMean : qMean)[r] = mu;
    (isK ? kRstd : qRstd)[r] = rs;
  }
}

template <int H, class T, class DQ = T>
__global__ void __launch_bounds__(128)
qkNormRopeBwdK(const T* __restrict__ qkv, const DQ* __restrict__ dq, const T* __restrict__ dk,
               const real* __restrict__ qg, const real* __restrict__ kg,
               const real* __restrict__ qMean, const real* __restrict__ qRstd,
               const real* __restrict__ kMean, const real* __restrict__ kRstd,
               const real* __restrict__ cs, T* __restrict__ dqkv,
               real* __restrict__ dqg, real* __restrict__ dkg, size_t rows,
               unsigned long long* fqg = nullptr, unsigned long long* fkg = nullptr) {
  constexpr int C = H * 64, WARPS = 4;
  __shared__ real sh[WARPS * C];
  __shared__ real gs[C];
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, isK = blockIdx.y;
  const real* g = isK ? kg : qg;
  for (int c = threadIdx.x; c < C; c += 128) gs[c] = g ? g[c] : (real)1;
  __syncthreads();
  const real *mean = isK ? kMean : qMean, *rstd = isK ? kRstd : qRstd;
  real pg[2 * H];
#pragma unroll
  for (int k = 0; k < 2 * H; ++k) pg[k] = 0;
  for (size_t r = (size_t)blockIdx.x * WARPS + warp; r < rows; r += (size_t)gridDim.x * WARPS) {
    const T* xr = qkv + r * (3 * C) + isK * C;
    T* dxr = dqkv + r * (3 * C) + isK * C;
    const real mu = mean[r], rs = rstd[r];
    const real c = cs[(r * 32 + lane) * 2], sn = cs[(r * 32 + lane) * 2 + 1];
    real xh[2 * H], dv[2 * H], s1 = 0, s2 = 0;
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const int c0 = h * 64 + lane, c1 = c0 + 32;
      const real dy0 = isK ? ldr(dk + r * C + c0) : ldr(dq + r * C + c0);
      const real dy1 = isK ? ldr(dk + r * C + c1) : ldr(dq + r * C + c1);
      const real d0 = dy0 * c + dy1 * sn;
      const real d1 = -dy0 * sn + dy1 * c;
      const real x0 = (ldr(xr + c0) - mu) * rs;
      const real x1 = (ldr(xr + c1) - mu) * rs;
      dv[2 * h] = d0; dv[2 * h + 1] = d1;
      xh[2 * h] = x0; xh[2 * h + 1] = x1;
      pg[2 * h] += d0 * x0; pg[2 * h + 1] += d1 * x1;
      const real dh0 = d0 * gs[c0], dh1 = d1 * gs[c1];
      s1 += dh0 + dh1;
      s2 += dh0 * x0 + dh1 * x1;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      s1 += __shfl_xor_sync(~0u, s1, o);
      s2 += __shfl_xor_sync(~0u, s2, o);
    }
    s1 /= C; s2 /= C;
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const int c0 = h * 64 + lane, c1 = c0 + 32;
      str(dxr + c0, rs * (dv[2 * h] * gs[c0] - s1 - xh[2 * h] * s2));
      str(dxr + c1, rs * (dv[2 * h + 1] * gs[c1] - s1 - xh[2 * h + 1] * s2));
    }
  }
  real* dg = isK ? dkg : dqg;
  if (!dg) return;
#pragma unroll
  for (int k = 0; k < 2 * H; ++k) sh[warp * C + k * 32 + lane] = pg[k];
  __syncthreads();
  unsigned long long* fg = isK ? fkg : fqg;
  for (int c = threadIdx.x; c < C; c += 128) {
    const real a = sh[c] + sh[C + c] + sh[2 * C + c] + sh[3 * C + c];
    addFx(&dg[c], fg ? fg + c : nullptr, a);
  }
}

template <class T>
inline bool qkNormRopeFwd(const Config& c, const Block& b, const T* qkv, const real* cs, T* q, T* k,
                          LnSave& lq, LnSave& lk, size_t R, bool save) {
  if (!R) return true;
  if (!(c.D == 64 && c.C == c.H * 64 && !b.qn.b.w && !b.kn.b.w)) return false;
  const dim3 gr(blocks(R, 8), 2);
#define PLM_QKF(HH) case HH: { \
  if (save) { \
    lq.mean = ARENA.get(R); lq.rstd = ARENA.get(R); \
    lk.mean = ARENA.get(R); lk.rstd = ARENA.get(R); \
  } \
  qkNormRopeFwdK<HH, T><<<gr, 256, 0, STREAM>>>(qkv, b.qn.g.w, b.kn.g.w, cs, q, k, \
                               lq.mean, lq.rstd, lk.mean, lk.rstd, R, b.qn.eps, b.kn.eps); return true; }
  switch (c.H) {
    PLM_QKF(1) PLM_QKF(2) PLM_QKF(4)
#ifndef GRAD_F64
    PLM_QKF(6) PLM_QKF(8) PLM_QKF(12) PLM_QKF(15) PLM_QKF(16) PLM_QKF(18) PLM_QKF(20)
#endif
    default: break;
  }
#undef PLM_QKF
  return false;
}

template <class T, class DQ = T>
inline bool qkNormRopeBwd(const Config& c, Block& b, const T* qkv, const DQ* dq, const T* dk,
                          const LnSave& lq, const LnSave& lk, const real* cs, T* dqkv, size_t R) {
  if (!R) return true;
  if (!(c.D == 64 && c.C == c.H * 64 && !b.qn.b.w && !b.kn.b.w)) return false;
  const dim3 gr((unsigned)std::min<size_t>(blocks(R, 4), 512), 2);
#define PLM_QKB(HH) case HH: { \
  const FixedSum fqg(b.qn.g.g, c.C), fkg(b.kn.g.g, c.C); \
  qkNormRopeBwdK<HH, T, DQ><<<gr, 128, 0, STREAM>>>(qkv, dq, dk, b.qn.g.w, b.kn.g.w, \
                               lq.mean, lq.rstd, lk.mean, lk.rstd, cs, dqkv, b.qn.g.g, b.kn.g.g, R, fqg.fx(), fkg.fx()); \
                               fqg.finish(); fkg.finish(); return true; }
  switch (c.H) {
    PLM_QKB(1) PLM_QKB(2) PLM_QKB(4)
#ifndef GRAD_F64
    PLM_QKB(6) PLM_QKB(8) PLM_QKB(12) PLM_QKB(15) PLM_QKB(16) PLM_QKB(18) PLM_QKB(20)
#endif
    default: break;
  }
#undef PLM_QKB
  return false;
}

// ---------------------------------------------------------------- single-pass LayerNorm forward, residual+LN2, and register LN backward
template <int N, class Y = real, class XB = Y>
__global__ void __launch_bounds__(256)
plmLnFwdRegK(const real* __restrict__ x, const real* __restrict__ g, const real* __restrict__ b,
             Y* __restrict__ y, real* __restrict__ mean, real* __restrict__ rstd, size_t rows, real eps,
             XB* __restrict__ xb = nullptr) {
  constexpr int C = 32 * N;
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const real* xr = x + r * C;
  Y* yr = y + r * C;
  XB* xbr = xb ? xb + r * C : nullptr;
  real xv[N], s = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) { xv[k] = xr[lane + 32 * k]; s += xv[k]; }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) { const real d = xv[k] - mu; v += d * d; }
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int c = lane + 32 * k;
    const real d = xv[k] - mu;
    str(yr + c, d * rs * (g ? g[c] : (real)1) + (b ? b[c] : (real)0));
    if (xbr) str(xbr + c, d);
  }
  if (lane == 0) {
    if (mean) mean[r] = mu;
    if (rstd) rstd[r] = rs;
  }
}

template <int N, class Y = real, class XB = Y>
__global__ void __launch_bounds__(256)
resBiasLnFwdRegK(const real* __restrict__ x0, const real* __restrict__ u, const real* __restrict__ uBias,
                 real residual, real* __restrict__ x1, const real* __restrict__ g, const real* __restrict__ b,
                 Y* __restrict__ xn2, real* __restrict__ mean, real* __restrict__ rstd, size_t rows, real eps,
                 XB* __restrict__ xb = nullptr) {
  constexpr int C = 32 * N;
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const size_t off = r * C;
  real xv[N], s = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int c = lane + 32 * k;
    const real val = x0[off + c] + residual * (u[off + c] + (uBias ? uBias[c] : (real)0));
    xv[k] = val;
    if (x1) x1[off + c] = val;
    s += val;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) { const real d = xv[k] - mu; v += d * d; }
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int c = lane + 32 * k;
    const real d = xv[k] - mu;
    str(xn2 + off + c, d * rs * (g ? g[c] : (real)1) + (b ? b[c] : (real)0));
    if (xb) str(xb + off + c, d);
  }
  if (lane == 0) {
    if (mean) mean[r] = mu;
    if (rstd) rstd[r] = rs;
  }
}

template <int N, class X = real, class DY = real, class DU = real>
__global__ void __launch_bounds__(128)
plmLnBwdRegK(const X* __restrict__ x, const DY* __restrict__ dy, const real* __restrict__ g,
             const real* __restrict__ mean, const real* __restrict__ rstd, const real* addIn,
             real* dx, DU* __restrict__ duOut, real duScale, real* __restrict__ dg,
             real* __restrict__ db, size_t rows, unsigned long long* fg = nullptr, unsigned long long* fb = nullptr) {
  constexpr int C = 32 * N, WARPS = 4;
  __shared__ real sh[WARPS * C];
  __shared__ real gs[C];
  const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  for (int c = threadIdx.x; c < C; c += 128) gs[c] = g ? g[c] : (real)1;
  __syncthreads();
  real pg[N], pb[N];
#pragma unroll
  for (int k = 0; k < N; ++k) pg[k] = pb[k] = 0;
  for (size_t r = (size_t)blockIdx.x * WARPS + warp; r < rows; r += (size_t)gridDim.x * WARPS) {
    const X* xr = x + r * C;
    const DY* dr = dy + r * C;
    const real mu = mean ? mean[r] : (real)0, rs = rstd[r];
    real xh[N], dv[N], s1 = 0, s2 = 0;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      const int c = lane + 32 * k;
      const real x0 = (ldr(xr + c) - mu) * rs;
      const real d0 = ldr(dr + c);
      xh[k] = x0; dv[k] = d0;
      pg[k] += d0 * x0; pb[k] += d0;
      const real dh = d0 * gs[c];
      s1 += dh; s2 += dh * x0;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      s1 += __shfl_xor_sync(~0u, s1, o);
      s2 += __shfl_xor_sync(~0u, s2, o);
    }
    s1 /= C; s2 /= C;
    const real* ar = addIn ? addIn + r * C : nullptr;
    real* dxr = dx + r * C;
    DU* dur = duOut ? duOut + r * C : nullptr;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      const int c = lane + 32 * k;
      real v = rs * (dv[k] * gs[c] - s1 - xh[k] * s2);
      if (ar) v += ar[c];
      dxr[c] = v;
      if (dur) str(dur + c, v * duScale);
    }
  }
  if (dg) {
#pragma unroll
    for (int k = 0; k < N; ++k) sh[warp * C + lane + 32 * k] = pg[k];
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += 128) {
      const real a = sh[c] + sh[C + c] + sh[2 * C + c] + sh[3 * C + c];
      addFx(&dg[c], fg ? fg + c : nullptr, a);
    }
  }
  if (db) {
    if (dg) __syncthreads();
#pragma unroll
    for (int k = 0; k < N; ++k) sh[warp * C + lane + 32 * k] = pb[k];
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += 128) {
      const real b = sh[c] + sh[C + c] + sh[2 * C + c] + sh[3 * C + c];
      addFx(&db[c], fb ? fb + c : nullptr, b);
    }
  }
}

inline LnSave plmLnForward(const LayerNorm& ln, const real* x, real* y, size_t rows, bool save = true,
                           real* meanOut = nullptr, real* rstdOut = nullptr) {
#ifndef GRAD_F64
  // External statistics must outlive the temporary projections in the Q/K fallback.
  if (rows && BF16 && ln.saveBf && save && !meanOut && !rstdOut) return lnForward(ln, x, y, rows);
#endif
  LnSave s{x, save ? (meanOut ? meanOut : ARENA.get(rows)) : nullptr,
           save ? (rstdOut ? rstdOut : ARENA.get(rows)) : nullptr};
  if (!rows) return s;
  if (ln.C % 32 == 0) {
    const unsigned gr = blocks(rows, 8);
#define PLM_LNF(NN) case NN: plmLnFwdRegK<NN><<<gr, 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.eps); return s;
    switch (ln.C / 32) {
      PLM_LNF(1) PLM_LNF(2) PLM_LNF(4) PLM_LNF(8)
#ifndef GRAD_F64
      PLM_LNF(6) PLM_LNF(12) PLM_LNF(16) PLM_LNF(20) PLM_LNF(24) PLM_LNF(30) PLM_LNF(36) PLM_LNF(40)
#endif
      default: break;
    }
#undef PLM_LNF
  }
  if (!s.mean) { s.mean = ARENA.get(rows); s.rstd = ARENA.get(rows); }
  lnFwdK<<<blocks(rows, 8), 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, s.mean, s.rstd, rows, ln.C, ln.eps);
  return s;
}

#ifndef GRAD_F64
inline LnSave plmLnForwardBf(const LayerNorm& ln, const float* x, bf* y, size_t rows, bool save) {
  if (!rows) return {};
  if (ln.C % 32 == 0) {
    const unsigned gr = blocks(rows, 8);
#define PLM_LNFB(NN) case NN: { \
  LnSave s{nullptr, nullptr, save ? ARENA.get(rows) : nullptr}; \
  bf* xb = save ? bfGet(rows * ln.C) : nullptr; \
  s.xb = xb; \
  plmLnFwdRegK<NN, bf, bf><<<gr, 256, 0, STREAM>>>(x, ln.g.w, ln.b.w, y, nullptr, s.rstd, rows, ln.eps, xb); return s; }
    switch (ln.C / 32) {
      PLM_LNFB(1) PLM_LNFB(2) PLM_LNFB(4) PLM_LNFB(6) PLM_LNFB(8) PLM_LNFB(12) PLM_LNFB(16) PLM_LNFB(20)
      PLM_LNFB(24) PLM_LNFB(30) PLM_LNFB(36) PLM_LNFB(40)
      default: break;
    }
#undef PLM_LNFB
  }
  return lnForward(ln, x, y, rows, save);
}
#endif

template <class Y = real, class XB = Y>
inline LnSave resBiasLnForward(const LayerNorm& ln, const real* x0, const real* u, const real* uBias, real residual,
                               real* x1, Y* xn2, size_t rows, bool save, XB* xb = nullptr,
                               real* meanOut = nullptr, real* rstdOut = nullptr) {
  LnSave s{xb ? nullptr : x1,
           (save && !xb) ? (meanOut ? meanOut : ARENA.get(rows)) : nullptr,
           save ? (rstdOut ? rstdOut : ARENA.get(rows)) : nullptr,
           xb};
  if (!rows) return s;
  if (ln.C % 32 == 0) {
    const unsigned gr = blocks(rows, 8);
#define PLM_RBLN(NN) case NN: resBiasLnFwdRegK<NN, Y, XB><<<gr, 256, 0, STREAM>>>(x0, u, uBias, residual, x1, ln.g.w, ln.b.w, \
                                xn2, s.mean, s.rstd, rows, ln.eps, xb); return s;
    switch (ln.C / 32) {
      PLM_RBLN(1) PLM_RBLN(2) PLM_RBLN(4) PLM_RBLN(8)
#ifndef GRAD_F64
      PLM_RBLN(6) PLM_RBLN(12) PLM_RBLN(16) PLM_RBLN(20) PLM_RBLN(24) PLM_RBLN(30) PLM_RBLN(36) PLM_RBLN(40)
#endif
      default: break;
    }
#undef PLM_RBLN
  }
  real* x1Buf = x1 ? x1 : ARENA.get(rows * ln.C);
  addScaledBias(x1Buf, x0, u, uBias, residual, rows, ln.C);
  real* muTmp = s.mean ? s.mean : ARENA.get(rows);
  real* rsTmp = s.rstd ? s.rstd : ARENA.get(rows);
  lnFwdK<Y, XB><<<blocks(rows, 8), 256, 0, STREAM>>>(x1Buf, ln.g.w, ln.b.w, xn2, muTmp, rsTmp, rows, ln.C, ln.eps, xb);
  return s;
}

template <class DY = real, class DU = real>
inline void plmLnBackward(LayerNorm& ln, const LnSave& s, const DY* dy, const real* addIn, real* dx, size_t rows,
                          DU* duOut = nullptr, real duScale = 1) {
  if (!rows) return;
  if (ln.C % 32 == 0) {
    const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, 4), 512);
#ifndef GRAD_F64
    if (s.xb) {
      const bf* xb = static_cast<const bf*>(s.xb);
#define PLM_LNBB(NN) case NN: { \
    const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C); \
  plmLnBwdRegK<NN, bf, DY, DU><<<gr, 128, 0, STREAM>>>(xb, dy, ln.g.w, nullptr, s.rstd, addIn, \
                                dx, duOut, duScale, ln.g.g, ln.b.g, rows, fg.fx(), fb.fx()); fg.finish(); fb.finish(); return; }
      switch (ln.C / 32) {
        PLM_LNBB(1) PLM_LNBB(2) PLM_LNBB(4) PLM_LNBB(6) PLM_LNBB(8) PLM_LNBB(12) PLM_LNBB(16) PLM_LNBB(20)
        PLM_LNBB(24) PLM_LNBB(30) PLM_LNBB(36) PLM_LNBB(40)
        default: break;
      }
#undef PLM_LNBB
    } else
#endif
    {
#define PLM_LNB(NN) case NN: { \
    const FixedSum fg(ln.g.g, ln.C), fb(ln.b.g, ln.C); \
  plmLnBwdRegK<NN, real, DY, DU><<<gr, 128, 0, STREAM>>>(s.x, dy, ln.g.w, s.mean, s.rstd, addIn, \
                               dx, duOut, duScale, ln.g.g, ln.b.g, rows, fg.fx(), fb.fx()); fg.finish(); fb.finish(); return; }
      switch (ln.C / 32) {
        PLM_LNB(1) PLM_LNB(2) PLM_LNB(4) PLM_LNB(8)
#ifndef GRAD_F64
        PLM_LNB(6) PLM_LNB(12) PLM_LNB(16) PLM_LNB(20) PLM_LNB(24) PLM_LNB(30) PLM_LNB(36) PLM_LNB(40)
#endif
        default: break;
      }
#undef PLM_LNB
    }
  }
  if (addIn && addIn != dx) GK(cudaMemcpyAsync(dx, addIn, rows * ln.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  lnBackward(ln, s, dy, dx, rows, addIn != nullptr);
  if (duOut) {
#ifndef GRAD_F64
    if constexpr (sizeof(DU) == 2) { scaleToBf(dx, reinterpret_cast<bf*>(duOut), duScale, rows * ln.C); return; }
#endif
    if constexpr (sizeof(DU) == sizeof(real)) { scaleCopy(reinterpret_cast<real*>(duOut), dx, duScale, rows * ln.C); }
  }
}

// The batch length changes frequently. Use cuBLAS's heuristic for each BF16 product,
// keeping the rounded inputs for the two backward products. The results, including
// all accumulated weight gradients, stay float32.
struct Projection {
  LoraSave lora;
  real* input = nullptr;
#ifndef GRAD_F64
  bf* x = nullptr;
  const bf* w = nullptr;
#endif
  // Write the input in the type the GEMM will read, also kept for its weight gradient.
  void prepare(const BlockLinear& l, size_t rows, real* src = nullptr) {
    // Keep the low-rank intermediate for backward, even for a frozen base.
    if (l.lora.count) lora.z = ARENA.get(rows * l.lora.rank * l.lora.count);
#ifndef GRAD_F64
    if (BF16 && l.trans) {
      // A large frozen tower may not fit a second full set of weights.
      // In that case round one projection at a time on the two passes.
      w = l.w.g ? toBf(l.w.w, l.w.n) : l.frozen;
      x = src ? toBf(src, rows * l.K) : bfGet(rows * l.K);
      return;
    }
#endif
    input = src ? src : ARENA.get(rows * l.K);
  }
  LnSave normalize(const BlockLinear& l, const LayerNorm& ln, const real* src, size_t rows, bool save) {
    prepare(l, rows);
#ifndef GRAD_F64
    if (x) return lnForward(ln, src, x, rows);
#endif
    return plmLnForward(ln, src, input, rows, save);
  }
  void activate(const BlockLinear& l, const real* h, size_t rows, bool swiglu) {
    prepare(l, rows);
#ifndef GRAD_F64
    if (x) {
      if (swiglu) grad::swigluK<<<blocks(rows * l.K), 256, 0, STREAM>>>(h, x, rows, l.K);
      else grad::geluK<<<blocks(rows * l.K), 256, 0, STREAM>>>(x, h, rows * l.K);
      return;
    }
#endif
    if (swiglu) plmSwiglu(h, input, rows, l.K);
    else plmGelu(input, h, rows * l.K);
  }
#ifndef GRAD_F64
  void inputGrad(const BlockLinear& l, const bf* d, real* dx, int rows) const {
    product(CUBLAS_OP_N, CUBLAS_OP_N, l.K, rows, l.N, w ? w : toBf(l.w.w, l.w.n), l.K, d, l.N, dx);
  }
#endif
  void forward(const BlockLinear& l, real* out, int rows, unsigned long long seed, bool bias = true) {
#ifndef GRAD_F64
    if (BF16 && l.trans) {
      Scratch scratch;
      product(CUBLAS_OP_T, CUBLAS_OP_N, l.N, rows, l.K, w ? w : toBf(l.w.w, l.w.n), l.K, x, l.K, out);
      if (bias && l.hasBias) biasK<<<blocks((size_t)rows * l.N), 256, 0, STREAM>>>(out, l.b.w, rows, l.N);
      if (l.lora.count) lora.forward(l.lora, x, out, rows, l.K, l.N, seed);
      return;
    }
#endif
    if (bias) l.forward(input, out, rows);
    else if (l.trans) mmBT(input, l.w.w, out, rows, l.N, l.K);
    else mm(input, l.w.w, out, rows, l.K, l.N);
    if (l.lora.count) lora.forward(l.lora, input, out, rows, l.K, l.N, seed);
  }
  void backward(BlockLinear& l, const real* dy, real* dx, int rows) const {
#ifndef GRAD_F64
    if (BF16 && l.trans) {
      Scratch scratch;
      const bf* d = toBf(dy, (size_t)rows * l.N);
      if (l.w.g) product(CUBLAS_OP_N, CUBLAS_OP_T, l.K, l.N, rows, x, l.K, d, l.N, l.w.g, 1);
      if (l.hasBias) colSum(l.b.g, dy, rows, l.N);
      inputGrad(l, d, dx, rows);
      if (l.lora.count) lora.backward(l.lora, x, dy, dx, rows, l.K, l.N);
      return;
    }
#endif
    l.backward(input, dy, dx, rows);
    if (l.lora.count) lora.backward(l.lora, input, dy, dx, rows, l.K, l.N);
  }
};

struct BlockSave {
  Projection qkvProj, outProj, up, down;
  const real* x0;
  LnSave l1, lq, lk, l2;
  real *xn1, *qkv, *qraw, *kraw, *q, *k, *ctx, *x1, *xn2, *h, *g;
  real* lse = nullptr;   // the attention's logit max and log-sum, kept for its backward
  const real* cs = nullptr;
  const void *wqkv = nullptr, *wout = nullptr, *wfc1 = nullptr, *wfc2 = nullptr;
  bool bf = false;
};
inline Sdpa towerSdpa(const Config& c, int R, const int* seq) {
  Sdpa a;
  a.B = 1; a.H = c.H; a.Q = R; a.K = R; a.D = c.D; a.scale = 1 / sqrt((real)c.D);
  a.seqQ = seq; a.seqK = seq;
  return a;
}

#ifndef GRAD_F64
inline void mmLinBf(const Linear& l, const bf* x, const bf* w, bf* y, size_t R) {
  if (l.hasBias && l.K % 8 == 0 && l.N % 8 == 0) {
    Scratch sc;
    ltLinear(x, w, l.trans, toBf(l.b.w, l.N), false, y, (int)R, l.K, l.N, 0.f);
    return;
  }
  if (l.trans) mmBTBf(x, w, y, (int)R, l.N, l.K);
  else mmBf(x, w, y, (int)R, l.K, l.N);
  if (l.hasBias) biasAddK<<<blocks(R * l.N), 256, 0, STREAM>>>(y, l.b.w, R, l.N);
}
inline void bwdLinBf(Linear& l, const bf* x, const bf* w, const bf* dy, bf* dx, size_t R) {
  if (l.trans) mmATBf(dy, x, l.w.g, (int)R, l.N, l.K);
  else mmATBf(x, dy, l.w.g, (int)R, l.K, l.N);
  if (l.hasBias) colSumBf(l.b.g, dy, R, l.N, l.N);
  if (l.trans) mmBf(dy, w, dx, (int)R, l.N, l.K);
  else mmBTBf(dy, w, dx, (int)R, l.K, l.N);
}

inline BlockSave blockForwardBf(const Config& c, Block& b, const float* x0, float* x2, size_t R, const int* seq,
                                const int* pos, const float* csIn, bool save) {
  const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
  BlockSave s{};
  s.x0 = x0; s.bf = true;
  if (!R) return s;
  const float* cs = csIn ? csIn : ropeTable(R, c.D, pos, c.ropeBase);
  s.cs = cs;
  const size_t n0 = (size_t)C * 3 * C, n1 = (size_t)C * C, n2 = (size_t)C * F1, n3 = (size_t)F * C;
  bf *wqkv = bfGet(n0), *wout = bfGet(n1), *wfc1 = bfGet(n2), *wfc2 = (x2 || save) ? bfGet(n3) : nullptr;
  if (wfc2 && !((n0 | n1 | n2 | n3) & 1) &&
      !(((uintptr_t)b.qkv.w.w | (uintptr_t)b.out.w.w | (uintptr_t)b.fc1.w.w | (uintptr_t)b.fc2.w.w) & 7)) {
    BfW4 p{{b.qkv.w.w, b.out.w.w, b.fc1.w.w, b.fc2.w.w},
           {reinterpret_cast<__nv_bfloat162*>(wqkv), reinterpret_cast<__nv_bfloat162*>(wout),
            reinterpret_cast<__nv_bfloat162*>(wfc1), reinterpret_cast<__nv_bfloat162*>(wfc2)},
           {0, n0 / 2, (n0 + n1) / 2, (n0 + n1 + n2) / 2, (n0 + n1 + n2 + n3) / 2}};
    toBf4K<<<blocks(p.end[4]), 256, 0, STREAM>>>(p);
  } else {
    toBf(b.qkv.w.w, wqkv, n0); toBf(b.out.w.w, wout, n1); toBf(b.fc1.w.w, wfc1, n2);
    if (wfc2) toBf(b.fc2.w.w, wfc2, n3);
  }
  s.wqkv = wqkv; s.wout = wout; s.wfc1 = wfc1; s.wfc2 = wfc2;
  bf* xn1 = bfGet(R * C);
  s.l1 = plmLnForwardBf(b.ln1, x0, xn1, R, save);
  bf* qkv = bfGet(R * 3 * C);
  mmLinBf(b.qkv, xn1, wqkv, qkv, R);
  bf *q = qkv, *k = qkv + C;
  int ldqk = 3 * C;
  if (c.qkNorm) {
    q = bfGet(R * C); k = bfGet(R * C); ldqk = C;
    if (!qkNormRopeFwd(c, b, qkv, cs, q, k, s.lq, s.lk, R, save)) {
      float *qf = save ? ARENA.get(R * C) : nullptr, *kf = save ? ARENA.get(R * C) : nullptr;
      float *muQ = save ? ARENA.get(R) : nullptr, *rsQ = save ? ARENA.get(R) : nullptr;
      float *muK = save ? ARENA.get(R) : nullptr, *rsK = save ? ARENA.get(R) : nullptr;
      {
        Scratch sc;
        if (!qf) { qf = ARENA.get(R * C); kf = ARENA.get(R * C); }
        float *qkvF = ARENA.get(R * 3 * C), *qnf = ARENA.get(R * C), *knf = ARENA.get(R * C);
        bfToFK<<<blocks(R * 3 * C), 256, 0, STREAM>>>(qkv, qkvF, R * 3 * C);
        copyCols(qkvF, 3 * C, qf, C, R, C); copyCols(qkvF + C, 3 * C, kf, C, R, C);
        s.lq = plmLnForward(b.qn, qf, qnf, R, save, muQ, rsQ);
        s.lk = plmLnForward(b.kn, kf, knf, R, save, muK, rsK);
        ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(qnf, knf, cs, R, c.H, c.D, C, 1.f);
        toBf(qnf, q, R * C); toBf(knf, k, R * C);
      }
      s.qraw = qf; s.kraw = kf;
    }
  } else {
    ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(qkv, qkv + C, cs, R, c.H, c.D, 3 * C, 1.f);
  }
  bf* ctx = bfGet(R * C);
  {
    const Sdpa sd_ = towerSdpa(c, (int)R, seq);
    s.lse = ARENA.get((size_t)2 * sd_.B * sd_.H * sd_.Q);
    sdpaForwardBf(sd_, q, ldqk, k, ldqk, qkv + 2 * C, 3 * C, ctx, C, s.lse);
  }
  s.x1 = x2 ? ARENA.get(R * C) : nullptr;
  bf* xn2 = bfGet(R * C);
  bf* xb2 = save ? bfGet(R * C) : nullptr;
  float* rstd2 = save ? ARENA.get(R) : nullptr;
  {
    Scratch sc;
    float* u = ARENA.get(R * C);
    if (b.out.trans) mmBTBf(ctx, wout, u, (int)R, C, C);
    else mmBf(ctx, wout, u, (int)R, C, C);
    s.l2 = resBiasLnForward<bf, bf>(b.ln2, x0, u, b.out.hasBias ? b.out.b.w : nullptr, c.residual, s.x1, xn2, R, save,
                                    xb2, nullptr, rstd2);
  }
  bf* h = bfGet(R * F1);
  mmLinBf(b.fc1, xn2, wfc1, h, R);
  bf* g = bfGet(R * F);
  if (c.swiglu) swigluBf(h, g, R, F);
  else plmGeluBf(h, g, R * F);
  if (x2) {
    Scratch sc;
    float* u = ARENA.get(R * C);
    if (b.fc2.trans) mmBTBf(g, wfc2, u, (int)R, C, F);
    else mmBf(g, wfc2, u, (int)R, F, C);
    addScaledBias(x2, s.x1, u, b.fc2.hasBias ? b.fc2.b.w : nullptr, c.residual, R, C);
  }
  s.xn1 = reinterpret_cast<float*>(xn1); s.qkv = reinterpret_cast<float*>(qkv);
  s.q = reinterpret_cast<float*>(q); s.k = reinterpret_cast<float*>(k);
  s.ctx = reinterpret_cast<float*>(ctx); s.xn2 = reinterpret_cast<float*>(xn2);
  s.h = reinterpret_cast<float*>(h); s.g = reinterpret_cast<float*>(g);
  return s;
}

inline void blockBackwardBf(const Config& c, Block& b, const BlockSave& s, const float* dx2, float* dx0, size_t R,
                            const int* seq, const int* pos) {
  if (!R) return;
  Scratch scratch;
  const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
  const float* cs = s.cs ? s.cs : ropeTable(R, c.D, pos, c.ropeBase);
  const bf *xn1 = reinterpret_cast<const bf*>(s.xn1), *qkv = reinterpret_cast<const bf*>(s.qkv),
           *q = reinterpret_cast<const bf*>(s.q), *k = reinterpret_cast<const bf*>(s.k),
           *ctx = reinterpret_cast<const bf*>(s.ctx), *xn2 = reinterpret_cast<const bf*>(s.xn2),
           *h = reinterpret_cast<const bf*>(s.h), *g = reinterpret_cast<const bf*>(s.g);
  const bf* wqkv = s.wqkv ? static_cast<const bf*>(s.wqkv) : toBf(b.qkv.w.w, (size_t)C * 3 * C);
  const bf* wout = s.wout ? static_cast<const bf*>(s.wout) : toBf(b.out.w.w, (size_t)C * C);
  const bf* wfc1 = s.wfc1 ? static_cast<const bf*>(s.wfc1) : toBf(b.fc1.w.w, (size_t)C * F1);
  const bf* wfc2 = s.wfc2 ? static_cast<const bf*>(s.wfc2) : toBf(b.fc2.w.w, (size_t)F * C);

  bf* du = bfGet(R * C);
  scaleToBf(dx2, du, c.residual, R * C);
  float* dx1 = ARENA.get(R * C);
  {
    Scratch sc;
    bf* dg = bfGet(R * F);
    bwdLinBf(b.fc2, g, wfc2, du, dg, R);
    bf* dh = bfGet(R * F1);
    if (c.swiglu) swigluBwdBf(h, dg, dh, R, F);
    else plmGeluBwdBf(h, dg, dh, R * F);
    bf* dxn2 = bfGet(R * C);
    bwdLinBf(b.fc1, xn2, wfc1, dh, dxn2, R);
    plmLnBackward<bf, bf>(b.ln2, s.l2, dxn2, dx2, dx1, R, du, c.residual);
  }
  bf* dctx = bfGet(R * C);
  bwdLinBf(b.out, ctx, wout, du, dctx, R);
  bf* dqkv = bfGet(R * 3 * C);
  {
    Scratch sc;
    float* Di = ARENA.get(R * c.H);
    rowDotBfK<<<blocks(R * c.H * 32), 256, 0, STREAM>>>(dctx, ctx, Di, R, c.H, c.D, (int)R);
    float* dq = ARENA.get(R * C);
    if (c.qkNorm) {
      bf* dk = bfGet(R * C);
      sdpaBackwardBf(towerSdpa(c, (int)R, seq), q, C, k, C, qkv + 2 * C, 3 * C, (const bf*)dctx, C,
                     dq, C, dk, C, dqkv + 2 * C, 3 * C, nullptr, C, s.lse, Di);
      if (!qkNormRopeBwd<bf, float>(c, b, qkv, dq, dk, s.lq, s.lk, cs, dqkv, R)) {
        float* dkf = ARENA.get(R * C);
        bfToFK<<<blocks(R * C), 256, 0, STREAM>>>(dk, dkf, R * C);
        ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(dq, dkf, cs, R, c.H, c.D, C, -1.f);
        float *dqr = ARENA.get(R * C), *dkr = ARENA.get(R * C);
        lnBackward(b.qn, s.lq, dq, dqr, R, false);
        lnBackward(b.kn, s.lk, dkf, dkr, R, false);
        narrowColsK<<<blocks(R * C), 256, 0, STREAM>>>(dqr, dqkv, 3 * C, R, C);
        narrowColsK<<<blocks(R * C), 256, 0, STREAM>>>(dkr, dqkv + C, 3 * C, R, C);
      }
    } else {
      sdpaBackwardBf(towerSdpa(c, (int)R, seq), qkv, 3 * C, qkv + C, 3 * C, qkv + 2 * C, 3 * C, (const bf*)dctx, C,
                     dq, C, dqkv + C, 3 * C, dqkv + 2 * C, 3 * C, nullptr, C, s.lse, Di, dqkv, 3 * C);
      ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(dqkv, dqkv + C, cs, R, c.H, c.D, 3 * C, -1.f);
    }
  }
  bf* dxn1 = bfGet(R * C);
  bwdLinBf(b.qkv, xn1, wqkv, dqkv, dxn1, R);
  plmLnBackward<bf, float>(b.ln1, s.l1, dxn1, dx1, dx0, R);
}
#endif

// The FASTA trainer supplies its padded attention mask and checkpoint-specific RoPE table.
// Its BF16 products write float32 activations, including the sums with the adapter outputs.
inline BlockSave blockForward(const Config& c, Block& b, const real* x0, real* x2, size_t R, const Sdpa& sd,
                              const real* cs, bool save = true) {
  const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
  BlockSave s{};
  s.x0 = x0;
  if (!R) return s;
  s.cs = cs;
  s.l1 = s.qkvProj.normalize(b.qkv, b.ln1, x0, R, save);
  s.qkv = ARENA.get(R * 3 * C);
  s.qkvProj.forward(b.qkv, s.qkv, R, c.loraSeed);
  int ldqk = 3 * C;
  if (c.qkNorm) {
    s.q = ARENA.get(R * C); s.k = ARENA.get(R * C); ldqk = C;
    if (!qkNormRopeFwd(c, b, s.qkv, cs, s.q, s.k, s.lq, s.lk, R, save)) {
      s.qraw = ARENA.get(R * C); s.kraw = ARENA.get(R * C);
      copyCols(s.qkv, 3 * C, s.qraw, C, R, C);
      copyCols(s.qkv + C, 3 * C, s.kraw, C, R, C);
      s.lq = plmLnForward(b.qn, s.qraw, s.q, R, save);
      s.lk = plmLnForward(b.kn, s.kraw, s.k, R, save);
      ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(s.q, s.k, cs, R, c.H, c.D, C, (real)1);
    }
  } else {
    s.q = s.qkv; s.k = s.qkv + C;
    ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(s.qkv, s.qkv + C, cs, R, c.H, c.D, 3 * C, (real)1);
  }
  s.ctx = ARENA.get(R * C);
  s.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
  sdpaForward(sd, s.q, ldqk, s.k, ldqk, s.qkv + 2 * C, 3 * C, s.ctx, C, s.lse);
  s.x1 = (x2 || save) ? ARENA.get(R * C) : nullptr;
  s.up.prepare(b.fc1, R);
  real *mean2 = save ? ARENA.get(R) : nullptr, *rstd2 = save ? ARENA.get(R) : nullptr;
  {
    auto mark = ARENA.mark();
    s.outProj.prepare(b.out, R, s.ctx);
    Scratch scratch{b.out.needsInput() ? ARENA.mark() : mark};
    real* u = ARENA.get(R * C);
    s.outProj.forward(b.out, u, R, c.loraSeed, false);
    auto normalize = [&](auto* y) {
      return resBiasLnForward(b.ln2, x0, u, b.out.hasBias ? b.out.b.w : nullptr, c.residual, s.x1, y, R, save,
                              (real*)nullptr, mean2, rstd2);
    };
#ifndef GRAD_F64
    if (s.up.x) s.l2 = normalize(s.up.x);
    else
#endif
      s.l2 = normalize(s.up.input);
  }
  s.h = ARENA.get(R * F1);
  s.up.forward(b.fc1, s.h, R, c.loraSeed);
  auto mark = ARENA.mark();
  s.down.activate(b.fc2, s.h, R, c.swiglu);
  Scratch scratch{b.fc2.needsInput() ? ARENA.mark() : mark};
  // Replay can skip the last product unless an adapter needs its intermediate.
  if (x2 || b.fc2.lora.count) {
    real* u = ARENA.get(R * C);
    s.down.forward(b.fc2, u, R, c.loraSeed, false);
    if (x2) addScaledBias(x2, s.x1, u, b.fc2.hasBias ? b.fc2.b.w : nullptr, c.residual, R, C);
  }
  return s;
}

// dx2 -> dx0 (written; may alias dx2)
inline void blockBackward(const Config& c, Block& b, const BlockSave& s, const real* dx2, real* dx0, size_t R,
                          const Sdpa& sd) {
  if (!R) return;
  Scratch scratch;
  const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
  const real* cs = s.cs;
  const bool unit = c.residual == (real)1;
  real* duBuf = unit ? nullptr : ARENA.get(R * C);
  const real* du = unit ? dx2 : duBuf;
  if (!unit) scaleCopy(duBuf, dx2, c.residual, R * C);
  real* dx1 = ARENA.get(R * C);
  // the feed-forward: u = act(h) W2 + b2
  {
    Scratch sc;
    real* dg = ARENA.get(R * F);
    s.down.backward(b.fc2, du, dg, R);
    real* dxn2 = ARENA.get(R * C);
#ifndef GRAD_F64
    // A trainable bias still needs the float32 column sum even if the weight is frozen.
    if (s.up.x && !b.fc1.needsInput() && !(b.fc1.hasBias && b.fc1.b.g)) {
      bf* dh = bfGet(R * F1);
      if (c.swiglu) swigluBwdK<<<blocks(R * F), 256, 0, STREAM>>>(s.h, dg, dh, R, F);
      else geluBwdK<<<blocks(R * F), 256, 0, STREAM>>>(dg, s.h, R * F, dh);
      s.up.inputGrad(b.fc1, dh, dxn2, R);
    } else
#endif
    {
      real* dh = c.swiglu ? ARENA.get(R * F1) : dg;
      if (c.swiglu) plmSwigluBwd(s.h, dg, dh, R, F);
      else plmGeluBwd(dh, s.h, R * F);
      s.up.backward(b.fc1, dh, dxn2, R);
    }
    plmLnBackward(b.ln2, s.l2, dxn2, dx2, dx1, R, duBuf, c.residual);
  }
  // the attention: u = ctx Wout + b
  du = unit ? dx1 : duBuf;
  real* dctx = ARENA.get(R * C);
  s.outProj.backward(b.out, du, dctx, R);
  real* dqkv = ARENA.get(R * 3 * C);
  if (c.qkNorm) {
    Scratch sc;
    real *dq = ARENA.get(R * C), *dk = ARENA.get(R * C);
    sdpaBackward(sd, s.q, C, s.k, C, s.qkv + 2 * C, 3 * C, dctx, C,
                 dq, C, dk, C, dqkv + 2 * C, 3 * C, false, false, false, s.ctx, C, s.lse);
    if (!qkNormRopeBwd(c, b, s.qkv, dq, dk, s.lq, s.lk, cs, dqkv, R)) {
      ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(dq, dk, cs, R, c.H, c.D, C, (real)-1);
      real *dqr = ARENA.get(R * C), *dkr = ARENA.get(R * C);
      plmLnBackward(b.qn, s.lq, dq, nullptr, dqr, R);
      plmLnBackward(b.kn, s.lk, dk, nullptr, dkr, R);
      copyCols(dqr, C, dqkv, 3 * C, R, C);
      copyCols(dkr, C, dqkv + C, 3 * C, R, C);
    }
  } else {
    sdpaBackward(sd, s.qkv, 3 * C, s.qkv + C, 3 * C, s.qkv + 2 * C, 3 * C, dctx, C,
                 dqkv, 3 * C, dqkv + C, 3 * C, dqkv + 2 * C, 3 * C, false, false, false, s.ctx, C, s.lse);
    ropeApply2K<<<blocks(R * c.H * (c.D / 2)), 256, 0, STREAM>>>(dqkv, dqkv + C, cs, R, c.H, c.D, 3 * C, (real)-1);
  }
  real* dxn1 = ARENA.get(R * C);
  s.qkvProj.backward(b.qkv, dqkv, dxn1, R);
  plmLnBackward(b.ln1, s.l1, dxn1, dx1, dx0, R);
}

// Preserve the compact BF16 path for the unadapted tower.
inline BlockSave blockForward(const Config& c, Block& b, const real* x0, real* x2, size_t R, const int* seq,
                              const int* pos, const real* csIn = nullptr, bool save = true) {
#ifndef GRAD_F64
  if (BF16 && !b.qkv.lora.count && !b.out.lora.count && !b.fc1.lora.count && !b.fc2.lora.count)
    return blockForwardBf(c, b, x0, x2, R, seq, pos, csIn, save);
#endif
  const real* cs = csIn ? csIn : ropeTable(R, c.D, pos, c.ropeBase);
  return blockForward(c, b, x0, x2, R, towerSdpa(c, (int)R, seq), cs, save);
}
inline void blockBackward(const Config& c, Block& b, const BlockSave& s, const real* dx2, real* dx0, size_t R,
                          const int* seq, const int* pos) {
#ifndef GRAD_F64
  if (s.bf) return blockBackwardBf(c, b, s, dx2, dx0, R, seq, pos);
#endif
  blockBackward(c, b, s, dx2, dx0, R, towerSdpa(c, (int)R, seq));
}

// ---------------------------------------------------------------- the whole tower, rematerialised
struct Run {
  std::vector<real*> xs;      // [layers + 1]: each block's input, the last block's output
  real *out = nullptr;        // the final LayerNorm's output [R, C]
  real *finalMean = nullptr, *finalRstd = nullptr;
  LnSave finalSave{};
  size_t R = 0;
  int curC = 0, finalL = -1;
  void ensure(const Config& c, size_t R_) {
    if (R_ == R && curC == c.C && xs.size() == (size_t)c.layers + 1) return;
    for (real* p : xs) GK(cudaFree(p));
    if (out) GK(cudaFree(out));
    if (finalMean) GK(cudaFree(finalMean));
    if (finalRstd) GK(cudaFree(finalRstd));
    R = R_; curC = c.C;
    xs.assign(c.layers + 1, nullptr);
    const size_t rc = std::max<size_t>(R * c.C, 1), r1 = std::max<size_t>(R, 1);
    for (auto& p : xs) GK(cudaMalloc(&p, rc * sizeof(real)));
    GK(cudaMalloc(&out, rc * sizeof(real)));
    GK(cudaMalloc(&finalMean, r1 * sizeof(real)));
    GK(cudaMalloc(&finalRstd, r1 * sizeof(real)));
    finalL = -1;
  }
};
// ids, seq (chain id a row), pos (RoPE position a row; null = the row) -> run.out
inline void towerForward(Tower& t, Run& run, const int* ids, const int* seq, const int* pos, size_t R,
                         int upToLayers = -1) {
  const Config& c = t.cfg;
  const int L = upToLayers < 0 ? c.layers : upToLayers;
  run.ensure(c, R);
  if (!R) return;
  plmEmbed(ids, t.embed.w, run.xs[0], R, c.C, c.embedScale);
  {
    Scratch sc;
    const real* cs = L > 0 ? ropeTable(R, c.D, pos, c.ropeBase) : nullptr;
    for (int l = 0; l < L; ++l) {
      Scratch bsc;
      blockForward(c, t.blocks[l], run.xs[l], run.xs[l + 1], R, seq, pos, cs, false);
    }
  }
  run.finalSave = plmLnForward(t.final, run.xs[L], run.out, R, true, run.finalMean, run.finalRstd);
  run.finalL = L;
}
// dout [R, C] (the final LayerNorm's output's gradient) -> every parameter's. dstate(l, dx), when given, adds a
// cotangent on block l's input xs[l] (ESMFold2's shim reads every hidden state: grad/ef2trunk.cuh); dx is that
// state's gradient so far
inline void towerBackward(Tower& t, Run& run, const real* dout, const int* ids, const int* seq, const int* pos,
                          int upToLayers = -1, const std::function<void(int, real*)>& dstate = nullptr) {
  const Config& c = t.cfg;
  const int L = upToLayers < 0 ? c.layers : upToLayers;
  const size_t R = run.R;
  if (!R) return;
  Scratch scratch;
  real* dx = ARENA.get(R * c.C);
  if (run.finalL == L && run.finalSave.x == run.xs[L] && !run.finalSave.xb) {
    plmLnBackward(t.final, run.finalSave, dout, nullptr, dx, R);
  } else {
    Scratch sc;
    real* y = ARENA.get(R * c.C);
    LnSave fs = plmLnForward(t.final, run.xs[L], y, R, true);
    plmLnBackward(t.final, fs, dout, nullptr, dx, R);
  }
  const real* cs = L > 0 ? ropeTable(R, c.D, pos, c.ropeBase) : nullptr;
  for (int l = L; l-- > 0;) {
    Scratch sc;
    BlockSave s = blockForward(c, t.blocks[l], run.xs[l], nullptr, R, seq, pos, cs, true);
    blockBackward(c, t.blocks[l], s, dx, dx, R, seq, pos);
    if (dstate) dstate(l, dx);
  }
  if (t.embed.g) {   // (frozen: none; DETERMINISTIC: in fixed point)
    const FixedSum fs(t.embed.g, t.embed.n);
    embedBwdK<<<blocks(R * c.C), 256, 0, STREAM>>>(ids, dx, t.embed.g, R, c.C, c.embedScale, fs.fx());
    fs.finish();
  }
}

// the sequence head and a masked-LM cross entropy over the rows whose target >= 0: returns the mean loss, and
// leaves the gradient of the tower's output in dout
inline double headLoss(Tower& t, const real* x, const int* target, int count, real* dout, size_t R, bool grads = true) {
  if (!R) return 0.0;
  Scratch scratch;
  const Config& c = t.cfg;
  real *h = ARENA.get(R * c.C), *g = ARENA.get(R * c.C), *gn = ARENA.get(R * c.C), *z = ARENA.get(R * c.vocab),
       *dz = ARENA.get(R * c.vocab);
  t.head.dense.forward(x, h, R);
  plmGelu(g, h, R * c.C);
  LnSave ls = plmLnForward(t.head.ln, g, gn, R, grads);
  t.head.out.forward(gn, z, R);
  static double* acc = nullptr;
  static int* cnt = nullptr;
  if (!acc) { GK(cudaMalloc(&acc, 8)); GK(cudaMalloc(&cnt, 4)); }
  GK(cudaMemsetAsync(acc, 0, 8, STREAM));
  GK(cudaMemcpyAsync(cnt, &count, 4, cudaMemcpyHostToDevice, STREAM));
  crossEntropyK<<<blocks(R, 8), 256, 0, STREAM>>>(z, target, dz, (int)R, c.vocab, acc, cnt);
  if (!grads) {
    double loss; GK(cudaMemcpyAsync(&loss, acc, 8, cudaMemcpyDeviceToHost, STREAM));
    GK(cudaStreamSynchronize(STREAM));
    return loss;
  }
  real* dgn = ARENA.get(R * c.C);
  t.head.out.backward(gn, dz, dgn, R);
  real* dg = ARENA.get(R * c.C);
  plmLnBackward(t.head.ln, ls, dgn, nullptr, dg, R);
  plmGeluBwd(dg, h, R * c.C);
  t.head.dense.backward(x, dg, dout, R);
  double loss; GK(cudaMemcpyAsync(&loss, acc, 8, cudaMemcpyDeviceToHost, STREAM));
  GK(cudaStreamSynchronize(STREAM));
  return loss;
}

}  // namespace plm
}  // namespace grad
