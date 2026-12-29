// ESMFold2's sliding-window atom transformer with 3D RoPE, for training: the atom embedding c0 and the adaLN-Zero SWA
// block stacks the inputs embedder and the diffusion module's encoder and decoder share. ef2/src/atoms.cuh's
// prepareAtoms() and swaStack() are what the forward is held to - in its float32 arm (ATOM_BF16 off: the module
// narrows q, k, v to bfloat16, which a training graph does not).
//
//   c0 = LN(atomFeatures W)
//   block: mod = silu(c0) Wadaln -> shift_a scale_a gate_a shift_f scale_f gate_f
//          x += gate_a * (ctx * sigmoid(xm Wgate) * live) Wout,   xm = rms(x) (1 + scale_a) + shift_a
//          ctx = window attention over valid atoms by rank, q and k rms-normed per head (32) then rotated
//          x += gate_f * swiglu(xm2 Wup) Wdown,                    xm2 = rms(x) (1 + scale_f) + shift_f
// Every rms affine-free, eps 1.19e-7. Each block's input is kept and the block replayed before its backward.
#pragma once
#include "ops.cuh"

namespace grad {
namespace ef2 {

constexpr real RMS_EPS = (real)1.1920928955078125e-7;
constexpr int HD = 32;

__global__ void siluFwdK(const real* x, real* y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = x[t] / (1 + exp(-x[t]));
}
__global__ void siluBwdK(const real* x, const real* dy, real* dx, size_t n) {     // dx += dy silu'(x)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  real s = 1 / (1 + exp(-x[t]));
  dx[t] += dy[t] * s * (1 + x[t] * (1 - s));
}
// a warp a row: y = rms(x) (1 + mod[scale]) + mod[shift]; xhat and 1/r saved
__global__ void rmsModK(const real* x, const real* mod, int shift, int scale, real* y, real* xhat, real* inv, int rows, int C) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const real* xr = x + (size_t)row * C;
  const real* m = mod + (size_t)row * 6 * C;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += xr[c] * xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  real iv = 1 / sqrt(s / C + RMS_EPS);
  if (lane == 0) inv[row] = iv;
  for (int c = lane; c < C; c += 32) {
    real h = xr[c] * iv;
    xhat[(size_t)row * C + c] = h;
    y[(size_t)row * C + c] = h * (1 + m[scale * C + c]) + m[shift * C + c];
  }
}
// dy -> dmod (shift, scale; written), dx (added)
__global__ void rmsModBwdK(const real* xhat, const real* inv, const real* mod, int shift, int scale, const real* dy,
                           real* dmod, real* dx, int rows, int C) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const real* m = mod + (size_t)row * 6 * C;
  real* dm = dmod + (size_t)row * 6 * C;
  real dot = 0;
  for (int c = lane; c < C; c += 32) {
    size_t k = (size_t)row * C + c;
    real g = dy[k], h = xhat[k];
    dm[shift * C + c] = g; dm[scale * C + c] = g * h;
    dot += g * (1 + m[scale * C + c]) * h;
  }
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
  dot /= C;
  for (int c = lane; c < C; c += 32) {
    size_t k = (size_t)row * C + c;
    dx[k] += (dy[k] * (1 + m[scale * C + c]) - xhat[k] * dot) * inv[row];
  }
}
// x[a, c] += mod[a, which, c] d[a, c]; and back: dmod[which] = dx d, dd = dx mod[which]
__global__ void gatedAddK(real* x, const real* mod, const real* d, int A, int C, int which) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = t % C;
  x[t] += mod[a * 6 * C + which * C + c] * d[t];
}
__global__ void gatedAddBwdK(const real* dx, const real* mod, const real* d, real* dmod, real* dd, int A, int C, int which) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = t % C;
  dmod[a * 6 * C + which * C + c] = dx[t] * d[t];
  dd[t] = dx[t] * mod[a * 6 * C + which * C + c];
}
// q and k (parts 0, 1 of qkv [A, 3C]) rms-normed per head of 32 and rotated: out[d] = n[d] c + sigma n[d ^ 16] s,
// sigma -1 below 16 (cos/sin [A, 16], indexed d & 15); a thread a (atom, part, head); the normed n saved
__global__ void qkPrepK(const real* qkv, const real* cosT, const real* sinT, real* out, real* nrm, real* inv, int A, int C) {
  const int heads = C / HD;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * 2 * heads) return;
  int h = t % heads; int part = (t / heads) % 2; size_t a = t / (2 * heads);
  const real* x = qkv + a * 3 * C + part * C + h * HD;
  real s = 0;
  for (int d = 0; d < HD; ++d) s += x[d] * x[d];
  real iv = 1 / sqrt(s / HD + RMS_EPS);
  inv[t] = iv;
  real n[HD];
  for (int d = 0; d < HD; ++d) { n[d] = x[d] * iv; nrm[a * 2 * C + part * C + h * HD + d] = n[d]; }
  real* o = out + a * 3 * C + part * C + h * HD;
  for (int d = 0; d < HD; ++d) {
    real c = cosT[a * 16 + (d & 15)], sn = sinT[a * 16 + (d & 15)];
    o[d] = n[d] * c + (d < 16 ? -1 : 1) * n[d ^ 16] * sn;
  }
}
__global__ void qkPrepBwdK(const real* dout, const real* nrm, const real* inv, const real* cosT, const real* sinT, real* dqkv,
                           int A, int C) {
  const int heads = C / HD;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * 2 * heads) return;
  int h = t % heads; int part = (t / heads) % 2; size_t a = t / (2 * heads);
  const real* g = dout + a * 3 * C + part * C + h * HD;
  const real* n = nrm + a * 2 * C + part * C + h * HD;
  real dn[HD], dot = 0;
  for (int e = 0; e < HD; ++e) {
    real c = cosT[a * 16 + (e & 15)], sn = sinT[a * 16 + (e & 15)];
    dn[e] = g[e] * c + (e < 16 ? 1 : -1) * g[e ^ 16] * sn;
    dot += dn[e] * n[e];
  }
  dot /= HD;
  real* dx = dqkv + a * 3 * C + part * C + h * HD;
  for (int e = 0; e < HD; ++e) dx[e] = (dn[e] - n[e] * dot) * inv[t];
}
// the window attention by valid rank: P [heads, nValid, W] (W = 2 hw + 1), the softmax of scale q.k over the keys
// r - hw .. r + hw that exist; ctx[valid[r]] = sum P v
__global__ void swaScoresK(const real* qkv, const int* valid, int nValid, int hw, real scale, real* P, int C) {
  const int heads = C / HD, W = 2 * hw + 1;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * nValid) return;
  int h = t / nValid, r = t % nValid;
  const real* q = qkv + (size_t)valid[r] * 3 * C + h * HD;
  real* p = P + t * W;
  real mx = -INFINITY;
  for (int o = 0; o < W; ++o) {
    int k = r - hw + o;
    if (k < 0 || k >= nValid) { p[o] = -INFINITY; continue; }
    const real* kk = qkv + (size_t)valid[k] * 3 * C + C + h * HD;
    real s = 0;
    for (int d = 0; d < HD; ++d) s += q[d] * kk[d];
    p[o] = s * scale; mx = fmax(mx, p[o]);
  }
  real sum = 0;
  for (int o = 0; o < W; ++o) { real e = p[o] == -INFINITY ? 0 : exp(p[o] - mx); p[o] = e; sum += e; }
  for (int o = 0; o < W; ++o) p[o] /= sum;
}
// ctx [A, C]: zero on an invalid atom
__global__ void swaApplyK(const real* qkv, const int* valid, int nValid, int hw, const real* P, real* ctx, int C) {
  const int heads = C / HD, W = 2 * hw + 1;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * nValid * HD) return;
  int d = t % HD; size_t hr = t / HD; int h = hr / nValid, r = hr % nValid;
  const real* p = P + hr * W;
  real s = 0;
  for (int o = 0; o < W; ++o) {
    int k = r - hw + o;
    if (k < 0 || k >= nValid) continue;
    s += p[o] * qkv[(size_t)valid[k] * 3 * C + 2 * C + h * HD + d];
  }
  ctx[(size_t)valid[r] * C + h * HD + d] = s;
}
// dP [heads, nValid, W] = dctx[query] . v[key], then the softmax's backward into dS (scaled), in place
__global__ void swaScoresBwdK(const real* qkv, const int* valid, int nValid, int hw, real scale, const real* P,
                              const real* dctx, real* dS, int C) {
  const int heads = C / HD, W = 2 * hw + 1;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * nValid) return;
  int h = t / nValid, r = t % nValid;
  const real* g = dctx + (size_t)valid[r] * C + h * HD;
  const real* p = P + t * W;
  real* ds = dS + t * W;
  real dot = 0;
  for (int o = 0; o < W; ++o) {
    int k = r - hw + o;
    real dp = 0;
    if (k >= 0 && k < nValid) {
      const real* v = qkv + (size_t)valid[k] * 3 * C + 2 * C + h * HD;
      for (int d = 0; d < HD; ++d) dp += g[d] * v[d];
    }
    ds[o] = dp; dot += p[o] * dp;
  }
  for (int o = 0; o < W; ++o) ds[o] = p[o] * (ds[o] - dot) * scale;
}
// dq (by query), dk and dv (by key: the queries k - o .. k + o whose windows hold it) into dqkv (written)
__global__ void swaQKVBwdK(const real* qkv, const int* valid, int nValid, int hw, const real* P, const real* dS,
                           const real* dctx, real* dqkv, int C) {
  const int heads = C / HD, W = 2 * hw + 1;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * nValid * HD) return;
  int d = t % HD; size_t hr = t / HD; int h = hr / nValid, r = hr % nValid;
  size_t at = (size_t)valid[r] * 3 * C + h * HD + d;
  real dq = 0, dk = 0, dv = 0;
  for (int o = 0; o < W; ++o) {
    int k = r - hw + o;                // r as the query: its key k
    if (k >= 0 && k < nValid) dq += dS[hr * W + o] * qkv[(size_t)valid[k] * 3 * C + C + h * HD + d];
    int q = r + hw - o;                // r as the key of query q (whose offset to r is o)
    if (q >= 0 && q < nValid) {
      size_t qr = (size_t)h * nValid + q;
      dk += dS[qr * W + o] * qkv[(size_t)valid[q] * 3 * C + h * HD + d];
      dv += P[qr * W + o] * dctx[(size_t)valid[q] * C + h * HD + d];
    }
  }
  dqkv[at] = dq; dqkv[at + C] = dk; dqkv[at + 2 * C] = dv;
}
// cg = ctx sigmoid(g) live, and back
__global__ void gateLiveFwdK(const real* ctx, const real* g, const real* mask, real* out, int A, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  out[t] = mask[t / C] == 0 ? (real)0 : ctx[t] / (1 + exp(-g[t]));
}
__global__ void gateLiveBwdK(const real* ctx, const real* g, const real* mask, const real* d, real* dctx, real* dg, int A, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  if (mask[t / C] == 0) { dctx[t] = 0; dg[t] = 0; return; }
  real s = 1 / (1 + exp(-g[t]));
  dctx[t] = d[t] * s; dg[t] = d[t] * ctx[t] * s * (1 - s);
}

struct SwaBlock { Linear adaln, qkv, gate, out, up, down; };
struct SwaStack { std::vector<SwaBlock> blocks; int C = 128, hidden = 256, hw = 64; };
inline void forEachParam(SwaStack& st, const std::string& prefix, int nb, const std::function<void(const std::string&, Param&, size_t)>& f) {
  const int C = st.C, Hd = st.hidden;
  auto lin = [&](const std::string& n, Linear& l, int K, int N) { l.K = K; l.N = N; l.hasBias = false; f(n, l.w, (size_t)K * N); };
  st.blocks.assign(nb, SwaBlock{});
  for (int b = 0; b < nb; ++b) {
    const std::string B = prefix + "/blocks/" + std::to_string(b) + "/";
    SwaBlock& k = st.blocks[b];
    lin(B + "adaln", k.adaln, C, 6 * C); lin(B + "qkv", k.qkv, C, 3 * C); lin(B + "attnGate", k.gate, C, C);
    lin(B + "attnOut", k.out, C, C); lin(B + "ffnUp", k.up, C, 2 * Hd); lin(B + "ffnDown", k.down, Hd, C);
  }
}
// the atom layout a stack reads: the valid atoms in rank order, the mask, the rotary table
struct AtomLayout { int A = 0, nValid = 0; const int* valid; const real* mask; const real *cosT, *sinT; };

#ifndef GRAD_F64
__global__ void ef2UnpackLinK(Pack4 p, int Nt, const float* dW, int K) {
  __shared__ Pack4 sp;
  if (threadIdx.x == 0) sp = p;
  __syncthreads();
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (r < sp.n && col >= sp.off[r] && col < sp.off[r + 1]) {
      if (sp.g[r]) {
        const int j = col - sp.off[r], N = sp.off[r + 1] - sp.off[r];
        sp.g[r][sp.trans[r] ? (size_t)j * K + k : (size_t)k * N + j] += dW[i];
      }
      return;
    }
  }
}
inline bool anyGrad(const Linear* const* L, int n) {
  for (int r = 0; r < n; ++r) if (L[r]->w.g) return true;
  return false;
}
inline bf* ef2PackWeights(const Linear* const* L, int n) {
  const Pack4 p = pack4(L, n);
  const int K = L[0]->K, Nt = p.off[n];
  bf* W = bfGet((size_t)K * Nt);
  packLinK<<<blocks((size_t)K * Nt), 256, 0, STREAM>>>(p, W, nullptr, K, false);
  return W;
}
inline void ef2UnpackGrads(const Linear* const* L, int n, const float* dW) {
  const Pack4 p = pack4(L, n);
  const int Nt = p.off[n];
  ef2UnpackLinK<<<blocks((size_t)L[0]->K * Nt), 256, 0, STREAM>>>(p, Nt, dW, L[0]->K);
}
__global__ void siluFwdBfK(const float* x, bf* y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = __float2bfloat16(x[t] / (1.f + __expf(-x[t])));
}
__global__ void rmsModToBfK(const float* __restrict__ x, const float* __restrict__ mod, int shift, int scale,
                            bf* __restrict__ y, float* __restrict__ xhat, float* __restrict__ inv, int rows, int C) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * C;
  const float* m = mod + (size_t)row * 6 * C;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += xr[c] * xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float iv = rsqrtf(s / C + (float)RMS_EPS);
  if (lane == 0) inv[row] = iv;
  for (int c = lane; c < C; c += 32) {
    float h = xr[c] * iv;
    xhat[(size_t)row * C + c] = h;
    y[(size_t)row * C + c] = __float2bfloat16(h * (1.f + m[scale * C + c]) + m[shift * C + c]);
  }
}
__global__ void gatedAddOutF32K(const float* __restrict__ xIn, const float* __restrict__ mod, const float* __restrict__ d,
                                float* __restrict__ xOut, int A, int C, int which) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = (int)(t % C);
  xOut[t] = xIn[t] + mod[a * 6 * C + which * C + c] * d[t];
}
__global__ void gatedAddBwdToBfK(const float* __restrict__ dx, const float* __restrict__ mod, const float* __restrict__ d,
                                 float* __restrict__ dmod, bf* __restrict__ dd, int A, int C, int which) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = (int)(t % C);
  float g = dx[t];
  dmod[a * 6 * C + which * C + c] = g * d[t];
  dd[t] = __float2bfloat16(g * mod[a * 6 * C + which * C + c]);
}
// one warp (32 lanes = HD) per (atom, part in {0, 1}, head): coalesced FP32 RMSNorm + 3D RoPE via warp shuffle
__global__ void qkPrepWarpK(float* __restrict__ qkvg, const float* __restrict__ cosT, const float* __restrict__ sinT,
                            float* __restrict__ nrm, float* __restrict__ inv, int A, int C) {
  const int heads = C / HD;
  size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int d = threadIdx.x & 31;
  if (w >= (size_t)A * 2 * heads) return;
  int h = (int)(w % heads), part = (int)((w / heads) % 2); size_t a = w / (2 * heads);
  float* x = qkvg + a * 4 * C + part * C + h * HD;
  float xv = x[d];
  float s = xv * xv;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float iv = rsqrtf(s * (1.f / HD) + (float)RMS_EPS);
  if (d == 0) inv[w] = iv;
  float nv = xv * iv;
  nrm[a * 2 * C + part * C + h * HD + d] = nv;
  float np = __shfl_xor_sync(~0u, nv, 16);
  float cs = cosT[a * 16 + (d & 15)], sn = sinT[a * 16 + (d & 15)];
  x[d] = nv * cs + (d < 16 ? -1.f : 1.f) * np * sn;
}
__global__ void qkPrepBwdWarpK(const float* __restrict__ dqk, const float* __restrict__ nrm, const float* __restrict__ inv,
                               const float* __restrict__ cosT, const float* __restrict__ sinT, float* __restrict__ dqkvg,
                               int A, int C) {
  const int heads = C / HD;
  size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int e = threadIdx.x & 31;
  if (w >= (size_t)A * 2 * heads) return;
  int h = (int)(w % heads), part = (int)((w / heads) % 2); size_t a = w / (2 * heads);
  float gv = dqk[a * 2 * C + part * C + h * HD + e];
  float nv = nrm[a * 2 * C + part * C + h * HD + e];
  float gp = __shfl_xor_sync(~0u, gv, 16);
  float cs = cosT[a * 16 + (e & 15)], sn = sinT[a * 16 + (e & 15)];
  float dn = gv * cs + (e < 16 ? 1.f : -1.f) * gp * sn;
  float dot = dn * nv;
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
  dot *= (1.f / HD);
  dqkvg[a * 4 * C + part * C + h * HD + e] = (dn - nv * dot) * inv[w];
}
// 32x32 shared-memory tiled sliding-window attention with online softmax in FP32 (no global [heads, nValid, W] matrix)
__global__ void __launch_bounds__(256)
swaFwdTiledK(const float* __restrict__ qkvg, const int* __restrict__ valid, int nValid, int hw, float scale,
             float* __restrict__ ctx, float* __restrict__ lse, int C) {
  __shared__ float Qs[32][33], Ks[32][33], Vs[32][33], Ps[32][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 32, h = blockIdx.y;
  if (r0 >= nValid) return;
  for (int m = 0; m < 4; ++m) {
    int iq = 4 * warp + m, rq = r0 + iq;
    Qs[iq][lane] = rq < nValid ? qkvg[(size_t)valid[rq] * 4 * C + h * HD + lane] : 0.f;
  }
  float o[4] = {0.f, 0.f, 0.f, 0.f};
  float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l[4] = {0.f, 0.f, 0.f, 0.f};
  const int rMax = min(nValid, r0 + 32) - 1;
  const int kStart = max(0, r0 - hw), kEnd = min(nValid, rMax + hw + 1);
  for (int kb = kStart; kb < kEnd; kb += 32) {
    __syncthreads();
    for (int m = 0; m < 4; ++m) {
      int ik = 4 * warp + m, rk = kb + ik;
      if (rk < kEnd) {
        size_t base = (size_t)valid[rk] * 4 * C + h * HD + lane;
        Ks[ik][lane] = qkvg[base + C];
        Vs[ik][lane] = qkvg[base + 2 * C];
      } else {
        Ks[ik][lane] = 0.f;
        Vs[ik][lane] = 0.f;
      }
    }
    __syncthreads();
    const int rk = kb + lane;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int iq = 4 * warp + m, rq = r0 + iq;
      bool inWin = rq < nValid && rk < kEnd && rk >= rq - hw && rk <= rq + hw;
      float s = -INFINITY;
      if (inWin) {
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) dot += Qs[iq][d] * Ks[lane][d];
        s = dot * scale;
      }
      const bool hasWin = __any_sync(~0u, inWin);
      const bool hasNaN = __any_sync(~0u, inWin && isnan(s));
      if (hasWin) {
        float tileMx = s;
        for (int off = 16; off; off >>= 1) tileMx = fmaxf(tileMx, __shfl_xor_sync(~0u, tileMx, off));
        if (hasNaN) tileMx = NAN;
        float mNew = (hasNaN || isnan(mx[m])) ? NAN : fmaxf(mx[m], tileMx);
        float alpha = (hasNaN || isnan(mx[m])) ? NAN : (mx[m] > -INFINITY ? __expf(mx[m] - mNew) : 0.f);
        float p = inWin ? __expf(s - mNew) : 0.f;
        float pSum = p;
        for (int off = 16; off; off >>= 1) pSum += __shfl_xor_sync(~0u, pSum, off);
        l[m] = l[m] * alpha + pSum;
        mx[m] = mNew;
        o[m] *= alpha;
        Ps[iq][lane] = p;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const float pj = Ps[iq][j];
          if (pj != 0.f) o[m] += pj * Vs[j][lane];
        }
        __syncwarp();
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int rq = r0 + 4 * warp + m;
    if (rq >= nValid) continue;
    ctx[(size_t)valid[rq] * C + h * HD + lane] = o[m] / l[m];
    if (lane == 0) lse[(size_t)h * nValid + rq] = mx[m] + logf(l[m]);
  }
}
__global__ void __launch_bounds__(256)
swaBwdQTiledK(const float* __restrict__ qkvg, const float* __restrict__ ctx, const float* __restrict__ dctx,
              const float* __restrict__ lse, const int* __restrict__ valid, int nValid, int hw, float scale,
              float* __restrict__ dqk, float* __restrict__ Di, int C) {
  __shared__ float Qs[32][33], dOs[32][33], Ks[32][33], Vs[32][33], dSs[32][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 32, h = blockIdx.y;
  if (r0 >= nValid) return;
  float dq[4] = {0.f, 0.f, 0.f, 0.f}, di[4], ls[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int iq = 4 * warp + m, rq = r0 + iq;
    float qv = 0.f, dov = 0.f, cv = 0.f;
    if (rq < nValid) {
      size_t a = valid[rq];
      qv = qkvg[a * 4 * C + h * HD + lane];
      dov = dctx[a * C + h * HD + lane];
      cv = ctx[a * C + h * HD + lane];
    }
    Qs[iq][lane] = qv;
    dOs[iq][lane] = dov;
    float dsum = dov * cv;
    for (int off = 16; off; off >>= 1) dsum += __shfl_xor_sync(~0u, dsum, off);
    di[m] = dsum;
    ls[m] = rq < nValid ? lse[(size_t)h * nValid + rq] : 0.f;
    if (lane == 0 && rq < nValid) Di[(size_t)h * nValid + rq] = dsum;
  }
  const int rMax = min(nValid, r0 + 32) - 1;
  const int kStart = max(0, r0 - hw), kEnd = min(nValid, rMax + hw + 1);
  for (int kb = kStart; kb < kEnd; kb += 32) {
    __syncthreads();
    for (int m = 0; m < 4; ++m) {
      int ik = 4 * warp + m, rk = kb + ik;
      if (rk < kEnd) {
        size_t base = (size_t)valid[rk] * 4 * C + h * HD + lane;
        Ks[ik][lane] = qkvg[base + C];
        Vs[ik][lane] = qkvg[base + 2 * C];
      } else {
        Ks[ik][lane] = 0.f;
        Vs[ik][lane] = 0.f;
      }
    }
    __syncthreads();
    const int rk = kb + lane;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int iq = 4 * warp + m, rq = r0 + iq;
      bool inWin = rq < nValid && rk < kEnd && rk >= rq - hw && rk <= rq + hw;
      float ds = 0.f;
      if (inWin) {
        float s = 0.f, dp = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) { s += Qs[iq][d] * Ks[lane][d]; dp += dOs[iq][d] * Vs[lane][d]; }
        float p = __expf(s * scale - ls[m]);
        ds = p * (dp - di[m]) * scale;
      }
      dSs[iq][lane] = ds;
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float dsj = dSs[iq][j];
        if (dsj != 0.f) dq[m] += dsj * Ks[j][lane];
      }
      __syncwarp();
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int rq = r0 + 4 * warp + m;
    if (rq < nValid) dqk[(size_t)valid[rq] * 2 * C + h * HD + lane] = dq[m];
  }
}
__global__ void __launch_bounds__(256)
swaBwdKVTiledK(const float* __restrict__ qkvg, const float* __restrict__ dctx, const float* __restrict__ lse,
               const float* __restrict__ Di, const int* __restrict__ valid, int nValid, int hw, float scale,
               float* __restrict__ dqk, float* __restrict__ dqkvg, int C) {
  __shared__ float Ks[32][33], Vs[32][33], Qs[32][33], dOs[32][33], Ps[32][33], dSs[32][33], lseS[32], diS[32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int k0 = blockIdx.x * 32, h = blockIdx.y;
  if (k0 >= nValid) return;
  for (int m = 0; m < 4; ++m) {
    int ik = 4 * warp + m, rk = k0 + ik;
    if (rk < nValid) {
      size_t base = (size_t)valid[rk] * 4 * C + h * HD + lane;
      Ks[ik][lane] = qkvg[base + C];
      Vs[ik][lane] = qkvg[base + 2 * C];
    } else {
      Ks[ik][lane] = 0.f;
      Vs[ik][lane] = 0.f;
    }
  }
  float dk[4] = {0.f, 0.f, 0.f, 0.f}, dv[4] = {0.f, 0.f, 0.f, 0.f};
  const int kMax = min(nValid, k0 + 32) - 1;
  const int qStart = max(0, k0 - hw), qEnd = min(nValid, kMax + hw + 1);
  for (int qb = qStart; qb < qEnd; qb += 32) {
    __syncthreads();
    for (int m = 0; m < 4; ++m) {
      int iq = 4 * warp + m, rq = qb + iq;
      if (rq < qEnd) {
        size_t a = valid[rq];
        Qs[iq][lane] = qkvg[a * 4 * C + h * HD + lane];
        dOs[iq][lane] = dctx[a * C + h * HD + lane];
      } else {
        Qs[iq][lane] = 0.f;
        dOs[iq][lane] = 0.f;
      }
    }
    if (warp == 0) {
      int rq = qb + lane;
      lseS[lane] = rq < qEnd ? lse[(size_t)h * nValid + rq] : 0.f;
      diS[lane] = rq < qEnd ? Di[(size_t)h * nValid + rq] : 0.f;
    }
    __syncthreads();
    const int rq = qb + lane;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int ik = 4 * warp + m, rk = k0 + ik;
      bool inWin = rk < nValid && rq < qEnd && rk >= rq - hw && rk <= rq + hw;
      float p = 0.f, ds = 0.f;
      if (inWin) {
        float s = 0.f, dp = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) { s += Qs[lane][d] * Ks[ik][d]; dp += dOs[lane][d] * Vs[ik][d]; }
        p = __expf(s * scale - lseS[lane]);
        ds = p * (dp - diS[lane]) * scale;
      }
      Ps[ik][lane] = p;
      dSs[ik][lane] = ds;
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float dsj = dSs[ik][j];
        if (dsj != 0.f) dk[m] += dsj * Qs[j][lane];
        const float pj = Ps[ik][j];
        if (pj != 0.f) dv[m] += pj * dOs[j][lane];
      }
      __syncwarp();
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int rk = k0 + 4 * warp + m;
    if (rk >= nValid) continue;
    size_t a = valid[rk];
    dqk[a * 2 * C + C + h * HD + lane] = dk[m];
    dqkvg[a * 4 * C + 2 * C + h * HD + lane] = dv[m];
  }
}
__global__ void gateLiveFwdToBfK(const float* __restrict__ ctx, const float* __restrict__ qkvg,
                                 const float* __restrict__ mask, bf* __restrict__ out, int A, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = (int)(t % C);
  if (mask[a] == 0.f) { out[t] = __float2bfloat16(0.f); return; }
  float g = qkvg[a * 4 * C + 3 * C + c];
  out[t] = __float2bfloat16(ctx[t] / (1.f + __expf(-g)));
}
__global__ void gateLiveBwdPackedK(const float* __restrict__ ctx, const float* __restrict__ qkvg,
                                   const float* __restrict__ mask, const float* __restrict__ d,
                                   float* __restrict__ dctx, float* __restrict__ dqkvg, int A, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = (int)(t % C);
  if (mask[a] == 0.f) {
    dctx[t] = 0.f;
    dqkvg[a * 4 * C + 3 * C + c] = 0.f;
    return;
  }
  float g = qkvg[a * 4 * C + 3 * C + c];
  float s = 1.f / (1.f + __expf(-g)), dv = d[t];
  dctx[t] = dv * s;
  dqkvg[a * 4 * C + 3 * C + c] = dv * ctx[t] * s * (1.f - s);
}

struct SwaSaveBf {
  bf *xm1, *cg, *xm2, *h, *sg;
  float *mod, *xh1, *qkvg, *nrm, *ctx, *att, *xh2, *f, *iv1, *iv2, *ivh, *lse;
};
inline SwaSaveBf swaForwardBf(const SwaStack& st, const SwaBlock& b, const AtomLayout& L, const bf* sc0, const float* x, float* out) {
  SwaSaveBf s{};
  const int A = L.A, C = st.C, Hd = st.hidden, heads = C / HD, hw = std::min(st.hw, A);
  const size_t AC = (size_t)A * C;
  s.mod = ARENA.get(AC * 6); linearFwdBf(b.adaln, sc0, s.mod, A);
  s.xh1 = ARENA.get(AC); s.iv1 = ARENA.get(A); s.xm1 = bfGet(AC);
  rmsModToBfK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, s.mod, 0, 1, s.xm1, s.xh1, s.iv1, A, C);
  s.qkvg = ARENA.get(AC * 4);
  {
    Scratch sc;
    const Linear* Lq[2] = {&b.qkv, &b.gate};
    bf* Wq = ef2PackWeights(Lq, 2);
    mmBf(s.xm1, Wq, s.qkvg, A, C, 4 * C);
  }
  s.nrm = ARENA.get(AC * 2); s.ivh = ARENA.get((size_t)A * 2 * heads);
  qkPrepWarpK<<<blocks((size_t)A * 2 * heads * 32), 256, 0, STREAM>>>(s.qkvg, L.cosT, L.sinT, s.nrm, s.ivh, A, C);
  s.lse = ARENA.get((size_t)heads * std::max(L.nValid, 1));
  s.ctx = ARENA.zeros(AC);
  if (L.nValid) {
    dim3 gr((unsigned)((L.nValid + 31) / 32), (unsigned)heads);
    swaFwdTiledK<<<gr, 256, 0, STREAM>>>(s.qkvg, L.valid, L.nValid, hw, 1.f / sqrtf((float)HD), s.ctx, s.lse, C);
  }
  s.cg = bfGet(AC); gateLiveFwdToBfK<<<blocks(AC), 256, 0, STREAM>>>(s.ctx, s.qkvg, L.mask, s.cg, A, C);
  s.att = ARENA.get(AC); linearFwdBf(b.out, s.cg, s.att, A);
  s.xh2 = ARENA.get(AC); s.iv2 = ARENA.get(A); s.xm2 = bfGet(AC);
  s.h = bfGet((size_t)A * 2 * Hd); s.sg = bfGet((size_t)A * Hd); s.f = ARENA.get(AC);
  {
    Scratch sc;
    float* x1 = ARENA.get(AC);
    gatedAddOutF32K<<<blocks(AC), 256, 0, STREAM>>>(x, s.mod, s.att, x1, A, C, 2);
    rmsModToBfK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x1, s.mod, 3, 4, s.xm2, s.xh2, s.iv2, A, C);
    linearFwdBf(b.up, s.xm2, s.h, A);
    swigluBf(s.h, s.sg, A, Hd);
    linearFwdBf(b.down, s.sg, s.f, A);
    gatedAddOutF32K<<<blocks(AC), 256, 0, STREAM>>>(x1, s.mod, s.f, out, A, C, 5);
  }
  return s;
}
inline void swaBackwardBf(SwaStack& st, SwaBlock& b, const AtomLayout& L, const bf* sc0, const SwaSaveBf& s,
                          const float* dout, float* dx, float* dsc0) {
  Scratch scratch;
  const int A = L.A, C = st.C, Hd = st.hidden, heads = C / HD, hw = std::min(st.hw, A);
  const size_t AC = (size_t)A * C;
  float* dmod = ARENA.zeros(AC * 6);
  bf* df = bfGet(AC);
  gatedAddBwdToBfK<<<blocks(AC), 256, 0, STREAM>>>(dout, s.mod, s.f, dmod, df, A, C, 5);
  bf* dsg = bfGet((size_t)A * Hd); linearBwdBf(b.down, s.sg, df, dsg, A);
  bf* dh = bfGet((size_t)A * 2 * Hd); swigluBwdBf(s.h, dsg, dh, A, Hd);
  float* dxm2 = ARENA.get(AC); linearBwdBf(b.up, s.xm2, dh, dxm2, A);
  float* dx1 = cloneR(dout, AC);
  rmsModBwdK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(s.xh2, s.iv2, s.mod, 3, 4, dxm2, dmod, dx1, A, C);
  bf* datt = bfGet(AC);
  gatedAddBwdToBfK<<<blocks(AC), 256, 0, STREAM>>>(dx1, s.mod, s.att, dmod, datt, A, C, 2);
  float* dcg = ARENA.get(AC); linearBwdBf(b.out, s.cg, datt, dcg, A);
  float* dctx = ARENA.get(AC);
  float* dqkvgF = ARENA.zeros(AC * 4);
  gateLiveBwdPackedK<<<blocks(AC), 256, 0, STREAM>>>(s.ctx, s.qkvg, L.mask, dcg, dctx, dqkvgF, A, C);
  float* dqk = ARENA.zeros(AC * 2);
  if (L.nValid) {
    float* Di = ARENA.get((size_t)heads * L.nValid);
    dim3 gr((unsigned)((L.nValid + 31) / 32), (unsigned)heads);
    const float sc = 1.f / sqrtf((float)HD);
    swaBwdQTiledK<<<gr, 256, 0, STREAM>>>(s.qkvg, s.ctx, dctx, s.lse, L.valid, L.nValid, hw, sc, dqk, Di, C);
    swaBwdKVTiledK<<<gr, 256, 0, STREAM>>>(s.qkvg, dctx, s.lse, Di, L.valid, L.nValid, hw, sc, dqk, dqkvgF, C);
  }
  qkPrepBwdWarpK<<<blocks((size_t)A * 2 * heads * 32), 256, 0, STREAM>>>(dqk, s.nrm, s.ivh, L.cosT, L.sinT, dqkvgF, A, C);
  bf* dqkvg = toBf(dqkvgF, AC * 4);
  const Linear* Lq[2] = {&b.qkv, &b.gate};
  bf* Wq = ef2PackWeights(Lq, 2);
  if (anyGrad(Lq, 2)) {
    float* dW = ARENA.get((size_t)C * 4 * C);
    mmATBf(s.xm1, dqkvg, dW, A, C, 4 * C, 0.f);
    ef2UnpackGrads(Lq, 2, dW);
  }
  float* dxm1 = ARENA.get(AC);
  mmBTBf(dqkvg, Wq, dxm1, A, C, 4 * C);
  GK(cudaMemcpyAsync(dx, dx1, AC * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
  rmsModBwdK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(s.xh1, s.iv1, s.mod, 0, 1, dxm1, dmod, dx, A, C);
  linearBwdBf(b.adaln, sc0, toBf(dmod, AC * 6), dsc0, A, true);
}
#endif

struct SwaSave { real *mod, *xh1, *iv1, *xm1, *qkvRaw, *qkv, *nrm, *ivh, *P, *ctx, *g, *cg, *att, *x1, *xh2, *iv2, *xm2, *h, *sg; };
inline SwaSave swaForward(const SwaStack& st, const SwaBlock& b, const AtomLayout& L, const real* sc0, const real* x, real* out) {
  SwaSave s{};
  const int A = L.A, C = st.C, Hd = st.hidden, heads = C / HD, hw = std::min(st.hw, A), W = 2 * hw + 1;
  const size_t AC = (size_t)A * C;
  s.mod = ARENA.get(AC * 6); b.adaln.forward(sc0, s.mod, A);
  s.xh1 = ARENA.get(AC); s.iv1 = ARENA.get(A); s.xm1 = ARENA.get(AC);
  rmsModK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, s.mod, 0, 1, s.xm1, s.xh1, s.iv1, A, C);
  s.qkvRaw = ARENA.get(AC * 3); b.qkv.forward(s.xm1, s.qkvRaw, A);
  s.qkv = cloneR(s.qkvRaw, AC * 3);
  s.nrm = ARENA.get(AC * 2); s.ivh = ARENA.get((size_t)A * 2 * heads);
  qkPrepK<<<blocks((size_t)A * 2 * heads, 128), 128, 0, STREAM>>>(s.qkvRaw, L.cosT, L.sinT, s.qkv, s.nrm, s.ivh, A, C);
  s.P = ARENA.get((size_t)heads * std::max(L.nValid, 1) * W);
  s.ctx = ARENA.zeros(AC);
  if (L.nValid) {
    swaScoresK<<<blocks((size_t)heads * L.nValid, 128), 128, 0, STREAM>>>(s.qkv, L.valid, L.nValid, hw, 1 / sqrt((real)HD), s.P, C);
    swaApplyK<<<blocks((size_t)heads * L.nValid * HD), 256, 0, STREAM>>>(s.qkv, L.valid, L.nValid, hw, s.P, s.ctx, C);
  }
  s.g = ARENA.get(AC); b.gate.forward(s.xm1, s.g, A);
  s.cg = ARENA.get(AC); gateLiveFwdK<<<blocks(AC), 256, 0, STREAM>>>(s.ctx, s.g, L.mask, s.cg, A, C);
  s.att = ARENA.get(AC); b.out.forward(s.cg, s.att, A);
  s.x1 = cloneR(x, AC); gatedAddK<<<blocks(AC), 256, 0, STREAM>>>(s.x1, s.mod, s.att, A, C, 2);
  s.xh2 = ARENA.get(AC); s.iv2 = ARENA.get(A); s.xm2 = ARENA.get(AC);
  rmsModK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(s.x1, s.mod, 3, 4, s.xm2, s.xh2, s.iv2, A, C);
  s.h = ARENA.get((size_t)A * 2 * Hd); b.up.forward(s.xm2, s.h, A);
  s.sg = ARENA.get((size_t)A * Hd); swigluK<<<blocks((size_t)A * Hd), 256, 0, STREAM>>>(s.h, s.sg, A, Hd);
  real* f = ARENA.get(AC); b.down.forward(s.sg, f, A);
  GK(cudaMemcpyAsync(out, s.x1, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  gatedAddK<<<blocks(AC), 256, 0, STREAM>>>(out, s.mod, f, A, C, 5);
  return s;
}
// dout -> dx (written), dsc0 (added: the silu'd conditioning's gradient)
inline void swaBackward(SwaStack& st, SwaBlock& b, const AtomLayout& L, const real* sc0, const real* x, const SwaSave& s,
                        const real* dout, real* dx, real* dsc0) {
  Scratch scratch;
  const int A = L.A, C = st.C, Hd = st.hidden, heads = C / HD, hw = std::min(st.hw, A), W = 2 * hw + 1;
  const size_t AC = (size_t)A * C;
  real* dmod = ARENA.zeros(AC * 6);
  // x2 = x1 + gate_f f
  real* f = ARENA.get(AC); b.down.forward(s.sg, f, A);
  real* df = ARENA.get(AC);
  gatedAddBwdK<<<blocks(AC), 256, 0, STREAM>>>(dout, s.mod, f, dmod, df, A, C, 5);
  real* dsg = ARENA.get((size_t)A * Hd); b.down.backward(s.sg, df, dsg, A);
  real* dh = ARENA.get((size_t)A * 2 * Hd); swigluBwdK<<<blocks((size_t)A * Hd), 256, 0, STREAM>>>(s.h, dsg, dh, A, Hd);
  real* dxm2 = ARENA.get(AC); b.up.backward(s.xm2, dh, dxm2, A);
  real* dx1 = cloneR(dout, AC);
  rmsModBwdK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(s.xh2, s.iv2, s.mod, 3, 4, dxm2, dmod, dx1, A, C);
  // x1 = x + gate_a att
  real* datt = ARENA.get(AC);
  gatedAddBwdK<<<blocks(AC), 256, 0, STREAM>>>(dx1, s.mod, s.att, dmod, datt, A, C, 2);
  real* dcg = ARENA.get(AC); b.out.backward(s.cg, datt, dcg, A);
  real *dctx = ARENA.get(AC), *dg = ARENA.get(AC);
  gateLiveBwdK<<<blocks(AC), 256, 0, STREAM>>>(s.ctx, s.g, L.mask, dcg, dctx, dg, A, C);
  real* dxm1 = ARENA.get(AC); b.gate.backward(s.xm1, dg, dxm1, A);
  real* dqkv = ARENA.zeros(AC * 3);
  if (L.nValid) {
    real* dS = ARENA.get((size_t)heads * L.nValid * W);
    swaScoresBwdK<<<blocks((size_t)heads * L.nValid, 128), 128, 0, STREAM>>>(s.qkv, L.valid, L.nValid, hw, 1 / sqrt((real)HD), s.P, dctx, dS, C);
    swaQKVBwdK<<<blocks((size_t)heads * L.nValid * HD), 256, 0, STREAM>>>(s.qkv, L.valid, L.nValid, hw, s.P, dS, dctx, dqkv, C);
  }
  real* dRaw = cloneR(dqkv, AC * 3);               // v passes straight; q, k through their norm and rotation
  qkPrepBwdK<<<blocks((size_t)A * 2 * heads, 128), 128, 0, STREAM>>>(dqkv, s.nrm, s.ivh, L.cosT, L.sinT, dRaw, A, C);
  b.qkv.backward(s.xm1, dRaw, dxm1, A, true);
  GK(cudaMemcpyAsync(dx, dx1, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  rmsModBwdK<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(s.xh1, s.iv1, s.mod, 0, 1, dxm1, dmod, dx, A, C);
  b.adaln.backward(sc0, dmod, dsc0, A, true);
}
// The stack: c0 conditions every block (silu'd once); x in place of out allowed.
struct SwaRun {
  std::vector<real*> acts;
  real* sc0 = nullptr;
#ifndef GRAD_F64
  bf* sc0Bf = nullptr;
  std::vector<SwaSaveBf> bfSaves;
#endif
};
inline void swaStackForward(SwaStack& st, const AtomLayout& L, const real* c0, const real* x, real* out, SwaRun& r) {
  r.acts.clear();
#ifndef GRAD_F64
  r.bfSaves.clear();
#endif
  if (L.A <= 0 || st.C <= 0) return;
  const size_t AC = (size_t)L.A * st.C;
#ifndef GRAD_F64
  if (BF16 && st.C > 0 && st.C % HD == 0 && st.hidden > 0 && st.hidden % 8 == 0) {
    r.acts.assign(st.blocks.size() + 1, nullptr);
    for (auto& p : r.acts) p = ARENA.get(AC);
    GK(cudaMemcpyAsync(r.acts[0], x, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    r.sc0Bf = bfGet(AC);
    siluFwdBfK<<<blocks(AC), 256, 0, STREAM>>>(c0, r.sc0Bf, AC);
    r.bfSaves.resize(st.blocks.size());
    for (size_t b = 0; b < st.blocks.size(); ++b)
      r.bfSaves[b] = swaForwardBf(st, st.blocks[b], L, r.sc0Bf, r.acts[b], r.acts[b + 1]);
    GK(cudaMemcpyAsync(out, r.acts.back(), AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    return;
  }
#endif
  r.sc0 = ARENA.get(AC); siluFwdK<<<blocks(AC), 256, 0, STREAM>>>(c0, r.sc0, AC);
  r.acts.assign(st.blocks.size() + 1, nullptr);
  for (auto& p : r.acts) p = ARENA.get(AC);
  GK(cudaMemcpyAsync(r.acts[0], x, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  for (size_t b = 0; b < st.blocks.size(); ++b) {
    Scratch sc;
    swaForward(st, st.blocks[b], L, r.sc0, r.acts[b], r.acts[b + 1]);
  }
  GK(cudaMemcpyAsync(out, r.acts.back(), AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}
// dout -> dx (written), dc0 (added)
inline void swaStackBackward(SwaStack& st, const AtomLayout& L, const real* c0, const SwaRun& r, const real* dout, real* dx, real* dc0) {
  if (L.A <= 0 || st.C <= 0) return;
  Scratch scratch;
  const size_t AC = (size_t)L.A * st.C;
  real* d = cloneR(dout, AC);
  real* dsc0 = ARENA.zeros(AC);
#ifndef GRAD_F64
  if (!r.bfSaves.empty()) {
    for (size_t b = st.blocks.size(); b-- > 0;) {
      Scratch sc;
      real* dIn = ARENA.get(AC);
      swaBackwardBf(st, st.blocks[b], L, r.sc0Bf, r.bfSaves[b], d, dIn, dsc0);
      GK(cudaMemcpyAsync(d, dIn, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    }
    GK(cudaMemcpyAsync(dx, d, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    siluBwdK<<<blocks(AC), 256, 0, STREAM>>>(c0, dsc0, dc0, AC);
    return;
  }
#endif
  for (size_t b = st.blocks.size(); b-- > 0;) {
    Scratch sc;
    real* o = ARENA.get(AC);
    SwaSave s = swaForward(st, st.blocks[b], L, r.sc0, r.acts[b], o);
    real* dIn = ARENA.get(AC);
    swaBackward(st, st.blocks[b], L, r.sc0, r.acts[b], s, d, dIn, dsc0);
    GK(cudaMemcpyAsync(d, dIn, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  }
  GK(cudaMemcpyAsync(dx, d, AC * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  siluBwdK<<<blocks(AC), 256, 0, STREAM>>>(c0, dsc0, dc0, AC);
}

}  // namespace ef2
}  // namespace grad
