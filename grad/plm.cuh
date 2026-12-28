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
#include "ops.cuh"
#include "plmlora.cuh"

namespace grad {
namespace plm {

struct Config {
  int C = 1152, H = 18, D = 64, F = 3072, layers = 36, vocab = 64;
  bool swiglu = true, qkNorm = true, bias = false, finalOffset = false;
  bool trans = false, tied = false;   // published (out, in) matrices; ESM2 shares the decoder with the embedding
  real residual = 1;      // the residual branch's multiplier, 1 / sqrt(layers / 36) for ESM-C
  real embedScale = 1;    // ESM2: 1 - 0.15 * 0.8
  double ropeBase = 10000;
  const real* angles = nullptr;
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

// y = x + a * u
__global__ void addScaledK(real* y, const real* x, const real* u, real a, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = x[t] + a * u[t];
}

// Cache RoPE's cosines and sines once for a training run. Rotate both projections
// together, directly in the QKV rows when there are no Q/K norms.
__global__ void rotateK(real* q, real* k, int rows, int C, int ld, int D, const int* pos, const real* angles, real sign) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)rows * C / 2) return;
  int r = i / (C / 2), d = i % (D / 2);
  const real* cs = angles + pos[r] * D + 2 * d;
  real co = cs[0], si = sign * cs[1];
  size_t j = (size_t)r * ld + (i % (C / 2)) * 2 - d;
  real a = q[j], b = q[j + D / 2], x = k[j], y = k[j + D / 2];
  q[j] = a * co - b * si; q[j + D / 2] = a * si + b * co;
  k[j] = x * co - y * si; k[j + D / 2] = x * si + y * co;
}
inline void rotate(const Config& c, real* q, real* k, int rows, int ld, const int* pos, bool inverse = false) {
  if (c.angles) {
    rotateK<<<blocks((size_t)rows * c.C / 2), 256, 0, STREAM>>>(q, k, rows, c.C, ld, c.D, pos, c.angles, inverse ? -1 : 1);
  } else {
    rope(q, rows, c.H, c.D, ld, pos, c.ropeBase, inverse);
    rope(k, rows, c.H, c.D, ld, pos, c.ropeBase, inverse);
  }
}

__global__ void scaledK(real* y, const real* x, real a, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i];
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
  LnSave normalize(const BlockLinear& l, const LayerNorm& ln, const real* src, size_t rows) {
    prepare(l, rows);
#ifndef GRAD_F64
    if (x) return lnForward(ln, src, x, rows);
#endif
    return lnForward(ln, src, input, rows);
  }
  void activate(const BlockLinear& l, const real* h, size_t rows, bool swiglu) {
    prepare(l, rows);
    auto run = [&](auto* dst) {
      if (swiglu) grad::swigluK<<<blocks(rows * l.K), 256, 0, STREAM>>>(h, dst, rows, l.K);
      else grad::geluK<<<blocks(rows * l.K), 256, 0, STREAM>>>(dst, h, rows * l.K);
    };
#ifndef GRAD_F64
    if (x) return run(x);
#endif
    run(input);
  }
#ifndef GRAD_F64
  void inputGrad(const BlockLinear& l, const bf* d, real* dx, int rows) const {
    product(CUBLAS_OP_N, CUBLAS_OP_N, l.K, rows, l.N, w ? w : toBf(l.w.w, l.w.n), l.K, d, l.N, dx);
  }
#endif
  void forward(const BlockLinear& l, real* out, int rows, unsigned long long seed) {
#ifndef GRAD_F64
    if (BF16 && l.trans) {
      Scratch scratch;
      product(CUBLAS_OP_T, CUBLAS_OP_N, l.N, rows, l.K, w ? w : toBf(l.w.w, l.w.n), l.K, x, l.K, out);
      if (l.hasBias) biasK<<<blocks((size_t)rows * l.N), 256, 0, STREAM>>>(out, l.b.w, rows, l.N);
      if (l.lora.count) lora.forward(l.lora, x, out, rows, l.K, l.N, seed);
      return;
    }
#endif
    l.forward(input, out, rows);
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
  real *qkv, *q, *k, *ctx, *x1, *h;
  real* lse = nullptr;   // the attention's logit max and log-sum, kept for its backward
};
inline Sdpa towerSdpa(const Config& c, int R, const int* seq) {
  Sdpa a;
  a.B = 1; a.H = c.H; a.Q = R; a.K = R; a.D = c.D; a.scale = 1 / sqrt((real)c.D);
  a.seqQ = seq; a.seqK = seq;
  return a;
}

// x0 [R, C] -> x2 [R, C]
inline BlockSave blockForward(const Config& c, Block& b, const real* x0, real* x2, size_t R, const Sdpa& sd,
                              const int* pos) {
  const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
  BlockSave s{};
  s.x0 = x0;
  s.l1 = s.qkvProj.normalize(b.qkv, b.ln1, x0, R);
  s.qkv = ARENA.get(R * 3 * C);
  s.qkvProj.forward(b.qkv, s.qkv, R, c.loraSeed);
  const int ld = c.qkNorm ? C : 3 * C;
  if (c.qkNorm) {
    s.q = ARENA.get(R * C); s.k = ARENA.get(R * C);
    s.lq = lnForward(b.qn, s.qkv, s.q, R, 0, 3 * C);
    s.lk = lnForward(b.kn, s.qkv + C, s.k, R, 0, 3 * C);
  } else {
    s.q = s.qkv; s.k = s.qkv + C;
  }
  rotate(c, s.q, s.k, (int)R, ld, pos);
  s.ctx = ARENA.get(R * C);
  s.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
  sdpaForward(sd, s.q, ld, s.k, ld, s.qkv + 2 * C, 3 * C, s.ctx, C, s.lse);
  s.x1 = ARENA.get(R * C);
  {
    auto mark = ARENA.mark();
    s.outProj.prepare(b.out, R, s.ctx);
    Scratch scratch{b.out.needsInput() ? ARENA.mark() : mark};
    real* u = ARENA.get(R * C);
    s.outProj.forward(b.out, u, R, c.loraSeed);
    addScaledK<<<blocks(R * C), 256, 0, STREAM>>>(s.x1, x0, u, c.residual, R * C);
  }
  s.l2 = s.up.normalize(b.fc1, b.ln2, s.x1, R);
  s.h = ARENA.get(R * F1);
  s.up.forward(b.fc1, s.h, R, c.loraSeed);
  {
    auto mark = ARENA.mark();
    s.down.activate(b.fc2, s.h, R, c.swiglu);
    Scratch scratch{b.fc2.needsInput() ? ARENA.mark() : mark};
    real* u = ARENA.get(R * C);
    s.down.forward(b.fc2, u, R, c.loraSeed);
    addScaledK<<<blocks(R * C), 256, 0, STREAM>>>(x2, s.x1, u, c.residual, R * C);
  }
  return s;
}

// dx2 -> dx0 (written; may alias dx2)
inline void blockBackward(const Config& c, Block& b, const BlockSave& s, const real* dx2, real* dx0, size_t R,
                          const Sdpa& sd, const int* pos) {
  Scratch scratch;
  const int C = c.C, F = c.F, F1 = c.swiglu ? 2 * F : F;
  if (dx0 != dx2) GK(cudaMemcpyAsync(dx0, dx2, R * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  real* du = c.residual == 1 ? dx0 : ARENA.get(R * C);
  if (du != dx0) scaledK<<<blocks(R * C), 256, 0, STREAM>>>(du, dx0, c.residual, R * C);
  {
    Scratch ff;
    real* dg = ARENA.get(R * F);
    s.down.backward(b.fc2, du, dg, R);
    real* dxn2 = ARENA.get(R * C);
#ifndef GRAD_F64
    // With no MLP weight gradients the only reader of dh is the BF16 input-gradient GEMM.
    if (BF16 && b.fc1.trans && !b.fc1.needsInput()) {
      bf* dh = bfGet(R * F1);
      if (c.swiglu) swigluBwdK<<<blocks(R * F), 256, 0, STREAM>>>(s.h, dg, dh, R, F);
      else geluBwdK<<<blocks(R * F), 256, 0, STREAM>>>(dg, s.h, R * F, dh);
      s.up.inputGrad(b.fc1, dh, dxn2, R);
    } else
#endif
    {
      real* dh = c.swiglu ? ARENA.get(R * F1) : dg;
      if (c.swiglu) swigluBwdK<<<blocks(R * F), 256, 0, STREAM>>>(s.h, dg, dh, R, F);
      else geluBwdK<<<blocks(R * F), 256, 0, STREAM>>>(dh, s.h, R * F);
      s.up.backward(b.fc1, dh, dxn2, R);
    }
    lnBackward(b.ln2, s.l2, dxn2, dx0, R, true);
  }
  if (du != dx0) scaledK<<<blocks(R * C), 256, 0, STREAM>>>(du, dx0, c.residual, R * C);
  real* dctx = ARENA.get(R * C);
  s.outProj.backward(b.out, du, dctx, R);
  real* dqkv = ARENA.get(R * 3 * C);
  const int ld = c.qkNorm ? C : 3 * C;
  real *dq = c.qkNorm ? ARENA.get(R * C) : dqkv, *dk = c.qkNorm ? ARENA.get(R * C) : dqkv + C;
  sdpaBackward(sd, s.q, ld, s.k, ld, s.qkv + 2 * C, 3 * C, dctx, C, dq, ld, dk, ld, dqkv + 2 * C, 3 * C,
               false, false, false, s.ctx, C, s.lse);
  rotate(c, dq, dk, (int)R, ld, pos, true);
  if (c.qkNorm) {
    lnBackward(b.qn, s.lq, dq, dqkv, R, false);
    lnBackward(b.kn, s.lk, dk, dqkv + C, R, false);
  }
  real* dxn1 = ARENA.get(R * C);
  s.qkvProj.backward(b.qkv, dqkv, dxn1, R);
  lnBackward(b.ln1, s.l1, dxn1, dx0, R, true);
}

// ---------------------------------------------------------------- the whole tower, rematerialised
struct Run {
  std::vector<real*> xs;      // [layers + 1]: each block's input, the last block's output
  real *out = nullptr;        // the final LayerNorm's output [R, C]
  LnSave finalSave;
  size_t R = 0;
  void ensure(const Config& c, size_t R_) {
    if (R_ == R && !xs.empty()) return;
    for (real* p : xs) GK(cudaFree(p));
    if (out) GK(cudaFree(out));
    R = R_;
    xs.assign(c.layers + 1, nullptr);
    for (auto& p : xs) GK(cudaMalloc(&p, R * c.C * sizeof(real)));
    GK(cudaMalloc(&out, R * c.C * sizeof(real)));
  }
};
// ids, seq (chain id a row), pos (RoPE position a row; null = the row) -> run.out
inline void towerForward(Tower& t, Run& run, const int* ids, const int* seq, const int* pos, size_t R,
                         int upToLayers = -1) {
  const Config& c = t.cfg;
  int L = upToLayers < 0 ? c.layers : upToLayers;
  run.ensure(c, R);
  embedK<<<blocks(R * c.C), 256, 0, STREAM>>>(ids, t.embed.w, run.xs[0], R, c.C, c.embedScale);
  for (int l = 0; l < L; ++l) {
    Scratch sc;
    blockForward(c, t.blocks[l], run.xs[l], run.xs[l + 1], R, towerSdpa(c, (int)R, seq), pos);
  }
  run.finalSave = lnForward(t.final, run.xs[L], run.out, R);   // (its stats live in the arena until the next reset)
}
// dout [R, C] (the final LayerNorm's output's gradient) -> every parameter's. dstate(l, dx), when given, adds a
// cotangent on block l's input xs[l] (ESMFold2's shim reads every hidden state: grad/ef2trunk.cuh); dx is that
// state's gradient so far
inline void towerBackward(Tower& t, Run& run, const real* dout, const int* ids, const int* seq, const int* pos,
                          int upToLayers = -1, const std::function<void(int, real*)>& dstate = nullptr) {
  const Config& c = t.cfg;
  int L = upToLayers < 0 ? c.layers : upToLayers;
  size_t R = run.R;
  real* dx; GK(cudaMallocAsync(&dx, R * c.C * sizeof(real), STREAM));
  {
    // the final norm: its stats may be gone with the caller's scratch, so recompute them
    Scratch sc;
    real* y = ARENA.get(R * c.C);
    LnSave fs = lnForward(t.final, run.xs[L], y, R);
    lnBackward(t.final, fs, dout, dx, R, false);
  }
  real* scratchOut; GK(cudaMallocAsync(&scratchOut, R * c.C * sizeof(real), STREAM));
  for (int l = L; l-- > 0;) {
    Scratch sc;
    Sdpa sd = towerSdpa(c, (int)R, seq);
    BlockSave s = blockForward(c, t.blocks[l], run.xs[l], scratchOut, R, sd, pos);
    blockBackward(c, t.blocks[l], s, dx, dx, R, sd, pos);
    if (dstate) dstate(l, dx);
  }
  if (t.embed.g) {   // (frozen: none; DETERMINISTIC: in fixed point)
    const FixedSum fs(t.embed.g, t.embed.n);
    embedBwdK<<<blocks(R * c.C), 256, 0, STREAM>>>(ids, dx, t.embed.g, R, c.C, c.embedScale, fs.fx());
    fs.finish();
  }
  GK(cudaFreeAsync(dx, STREAM)); GK(cudaFreeAsync(scratchOut, STREAM));
}

// the sequence head and a masked-LM cross entropy over the rows whose target >= 0: returns the mean loss, and
// leaves the gradient of the tower's output in dout
inline double headLoss(Tower& t, const real* x, const int* target, int count, real* dout, size_t R, bool grads = true) {
  Scratch scratch;
  const Config& c = t.cfg;
  real *h = ARENA.get(R * c.C), *g = ARENA.get(R * c.C), *gn = ARENA.get(R * c.C), *z = ARENA.get(R * c.vocab),
       *dz = ARENA.get(R * c.vocab);
  t.head.dense.forward(x, h, R);
  geluK<<<blocks(R * c.C), 256, 0, STREAM>>>(g, h, R * c.C);
  LnSave ls = lnForward(t.head.ln, g, gn, R);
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
  lnBackward(t.head.ln, ls, dgn, dg, R, false);
  geluBwdK<<<blocks(R * c.C), 256, 0, STREAM>>>(dg, h, R * c.C);
  t.head.dense.backward(x, dg, dout, R);
  double loss; GK(cudaMemcpyAsync(&loss, acc, 8, cudaMemcpyDeviceToHost, STREAM));
  GK(cudaStreamSynchronize(STREAM));
  return loss;
}

}  // namespace plm
}  // namespace grad
