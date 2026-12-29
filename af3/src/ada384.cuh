// The 384-channel pair block (OpenDDE) on an L40S (sm_89) in 8 bits, --approx: every update of the block in one chain, each kernel ending
// one update and beginning the next, so the pair is read and written four times a block and not eleven. The kernels are Bryan Briney's
// (colabfold-cuda #676); the chain is run here by one function with one buffer of its own:
//   triangle input > product > [output + incoming's input] > product > [output + row attention's input] > attention >
//   [output + column attention's input] > attention > [output + transition + single track's logits + next block's triangle input]
// What it can run is decided by the model, the shape and the card before anything of the block is computed; where the memory for it is
// refused the fold ends with an error, as another kernel would give other bytes. Every kernel's products sum in FP16: an overflow
// reruns the job without them (fl90::pvOverflowed), as Hopper's kernels do.
#pragma once
#include "ada384.h"
#if LF_ADA384 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16      // (its kernels read a BF16 pair - CODEX)
#define LF_ADA384_ON 1
namespace ada384 {
constexpr int MIN_N = 257, MAX_N = 2048;
inline bool MODEL_ON = false;      // (af3.cu, at a model's load: the models scored with it)

struct W8 { const F8* w = nullptr; float inv = 1.f; const float* invs = nullptr; };
inline std::map<std::string, W8>& packs() {
  static LF_TLS std::map<std::string, W8> c;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {      // (packed() and biasW each own their pool allocations)
      for (auto& [key, r] : c) {
        CK(cudaFreeAsync(const_cast<F8*>(r.w), STREAM));
        if (r.invs) CK(cudaFreeAsync(const_cast<float*>(r.invs), STREAM));
      }
      c.clear();
    });
    hooked = true;
  }
  return c;
}
// the power of two that brings the largest weight to at most `most`; NaN where one is infinite (E4M3 would clamp it)
inline float scaleFor(float top, float most, float& inv) {
  inv = 1.f;
  unsigned topBits = 0u;
  memcpy(&topBits, &top, 4);
  if ((topBits & 0x7F800000u) == 0x7F800000u) { inv = std::nanf(""); return std::nanf(""); }
  if (!(top > 0.f)) return 1.f;
  int k = (int)std::floor(std::log2(most / top));
  while (std::ldexp(top, k + 1) <= most) ++k;
  while (std::ldexp(top, k) > most) --k;
  inv = std::ldexp(1.f, -k);
  return std::ldexp(1.f, k);
}
template <class F>
inline const W8& packed(const std::string& key, size_t bytes, F&& make) {
  auto& c = packs();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  F8* o = poolAllocT<F8>(bytes);
  W8 r; r.w = o;
  make(o, r);
  return c[key] = r;
}
// Each cold pack needs one maximum on the host. Fetch the block's maxima
// together. References to cached and pending results stay valid across
// insertions into their respective maps until the end of block().
struct BlockPacks {
  enum Kind { Linear, Triangle, Up, Down };
  struct Request {
    std::string name;
    Kind kind;
    int width;
    const half *a = nullptr, *gate = nullptr, *last = nullptr;
    W8 result{};
    size_t elements() const {
      if (kind == Triangle) return (size_t)5 * C * C;
      return (size_t)C * width * (kind == Up ? 2 : 1);
    }
  };
  std::map<std::string, W8>& cache = packs();
  std::map<std::string, Request> todo;

  const W8& get(const std::string& name, Kind kind = Linear, int width = C) {
    const std::string key = name + "~ada384";
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    return todo.emplace(key, Request{name, kind, width}).first->second.result;
  }

  void finish() {
    if (todo.empty()) return;
    std::vector<float> maxima(todo.size());
    unsigned* deviceMax = scratch<unsigned>("ada384.top", todo.size());
    CK(cudaMemsetAsync(deviceMax, 0, todo.size() * sizeof(unsigned), STREAM));
    unsigned* d = deviceMax;
    for (auto& entry : todo) {
      auto& r = entry.second;
      if (r.kind == Triangle) {
        r.a = Wh(r.name + ".projection");
        r.gate = Wh(r.name + ".gate");
        r.last = Wh(r.name + ".gatingLinear");
        absMax(r.a, (size_t)2 * C * C, d, STREAM);
        absMax(r.gate, (size_t)2 * C * C, d, STREAM);
        absMax(r.last, (size_t)C * C, d, STREAM);
      } else {
        r.a = Wh(r.name);
        absMax(r.a, r.elements(), d, STREAM);
      }
      ++d;
    }
    CK(cudaMemcpyAsync(maxima.data(), deviceMax, maxima.size() * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    size_t i = 0;
    for (auto& entry : todo) {
      auto& r = entry.second;
      const float top = maxima[i++];
      r.result = packed(entry.first, r.elements(), [&](F8* o, W8& w) {
        const float s = scaleFor(top, r.kind == Down ? 16.f : 32.f, w.inv);
        switch (r.kind) {
          case Linear: packTN(r.a, o, C, r.width, s, STREAM); break;
          case Triangle: packTriIn(r.a, r.gate, r.last, o, s, STREAM); break;
          case Up: packW1(r.a, o, r.width, s, STREAM); break;
          case Down: packW2(r.a, o, r.width, s, STREAM); break;
        }
      });
    }
  }
};

inline const W8& biasW(const std::string& w) {      // (16 columns)
  return packed(w + "~ada384b", (size_t)C * 16, [&](F8* o, W8& r) {
    float* inv = poolAllocT<float>(16);
    packBias(Wh(w), o, inv, STREAM);
    r.invs = inv;
  });
}
// the block's own answer: the model, the shape and the card - and, after a job whose FP16 sums overflowed, no
// (as lastTrunkTransition: what the denoiser reads next is written in 16-bit)
inline bool refinerIn16(const std::string& pre) {
  static const std::string head = "refiner.blocks.";
  if (LF_ADA384_REFINER >= 2 || pre.compare(0, head.size(), head) != 0) return false;
  return LF_ADA384_REFINER == 0 || !M.has(head + std::to_string(std::atoi(pre.c_str() + head.size()) + 1) + ".singleChannels");
}
inline bool blockOn(const std::string& pre) {
  if (refinerIn16(pre)) return false;
  const std::string tr = pre + ".pairTransition";
  for (const char* t : { ".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming" }) {
    const std::string p = pre + t;
    if (isDeadTriangle(p) || triangleBiased(p) || !hasW(p + ".projection") || lenW(p + ".projection") != (size_t)2 * C * C ||
        lenW(p + ".gate") != (size_t)2 * C * C || lenW(p + ".gatingLinear") != (size_t)C * C || lenW(p + ".outputProjection") != (size_t)C * C) return false;
  }
  for (const char* t : { ".pairAttention1", ".pairAttention2" }) {
    const std::string p = pre + t;
    if (!M.has(p + ".heads") || (int)M.meta(p + ".heads") != HEADS || (int)M.meta(p + ".dimension") != 32 || isDeadGridAttention(p) ||
        hasW(p + ".gatingQueryBias") || hasW(p + ".outputProjectionBias")) return false;
  }
  if (isDeadTransition(tr) || !hasW(tr + ".transition1") || lastTrunkTransition(tr)) return false;      // (the last one stays in 16-bit)
  const size_t I = lenW(tr + ".transition1") / ((size_t)2 * C);
  return I >= 64 && I % 64 == 0 && lenW(tr + ".transition1") == (size_t)2 * C * I && lenW(tr + ".transition2") == (size_t)C * I;
}
// The buffer: six planes and the bias [head, NQ, NK]
struct Room { int np, NK, NQ; size_t plane, bias, bytes; };
inline Room roomOf(int n) {
  Room r{ (n + 15) / 16 * 16, (n + 63) / 64 * 64, (n + 127) / 128 * 128, 0, 0, 0 };
  r.plane = std::max((size_t)r.np * r.np, (size_t)n * r.NK) * C;
  r.bias = (size_t)HEADS * r.NQ * r.NK;
  const size_t tiles = (size_t)((r.np + 63) / 64);
  r.bytes = 6 * r.plane + r.bias + tiles * tiles * C * sizeof(float);      // (the last: the products' scales)
  return r;
}
inline bool on(const float* pair, const float* mask, int n, int c, bool swap) {
  if (!MODEL_ON || c != C || n < MIN_N || n > MAX_N || !swap || !PAIR16 || STAGES || TIGHT_STACK || RESIDUAL_INTO || RESIDUAL_UNTRANSPOSED) return false;
  static const bool card = ccOf() == 89 && fp8Attn() && lfmath::allowApprox() && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208;
  if (!card || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || (mask && !MASK_ALL_ONES)) return false;
  if (mg::splitting(pair)) return false;
  // (a quarter of the card at most - of its size, or of the --memory budget, not of what happens to be free: the answer is the same in
  // every fold. 12 GiB: 1,152 rows; 16: 1,344; 24: 1,664)
  size_t f, t; deviceMemInfo(&f, &t);
  return 4 * roomOf(n).bytes <= t;
}

// The last block's hand-over: the outgoing triangle's input for the block NEXT_B, if the loop has named one
inline LF_TLS std::string NEXT_B, READY_B;
inline void loopStart() { NEXT_B.clear(); READY_B.clear(); }

inline bool block(float* pair, const float* mask, int n, int c, const std::string& pre, bool swap, bool divide, bool lean) {
  const std::string nextB = NEXT_B, readyB = READY_B;
  loopStart();
  if (!on(pair, mask, n, c, swap) || !blockOn(pre)) return false;
  const std::string out = pre + ".triangleMultiplicationOutgoing", in = pre + ".triangleMultiplicationIncoming", row = pre + ".pairAttention1",
                    col = pre + ".pairAttention2", tr = pre + ".pairTransition";
  const int I = (int)(lenW(tr + ".transition1") / ((size_t)2 * C));
  BlockPacks batch;
  const W8& oW = batch.get(out + ".outputProjection");
  const W8& iW = batch.get(in + ".outputProjection");
  const W8& inW = batch.get(in, BlockPacks::Triangle);
  const W8& q1 = batch.get(qkvgWeight(row, C, C, true), BlockPacks::Linear, 4 * C);
  const W8& q2 = batch.get(qkvgWeight(col, C, C, true), BlockPacks::Linear, 4 * C);
  const W8& o1 = batch.get(row + ".outputProjection");
  const W8& o2 = batch.get(col + ".outputProjection");
  const W8& w1 = batch.get(tr + ".transition1", BlockPacks::Up, I);
  const W8& w2 = batch.get(tr + ".transition2", BlockPacks::Down, I);
  const W8* ow = readyB == pre ? nullptr : &batch.get(out, BlockPacks::Triangle);
  const std::string no = !nextB.empty() && blockOn(nextB) ? nextB + ".triangleMultiplicationOutgoing" : "";
  const W8* nw = no.empty() ? nullptr : &batch.get(no, BlockPacks::Triangle);
  if (!batch.todo.empty() && capturingNow()) return false;
  // (`lean`, a pair short of room, is an answer of the free memory: it gives back what the other updates held, and changes nothing else.
  // The buffer is one and a half FP32 pairs, where that answer turns at 18)
  if (lean) releaseScratch({ "tri.", "trib.", "grid.", "tr." });
  unsigned* ovf = fl90::pvOvfDev();      // (before anything is captured: its first ask allocates)
  fl90::PV_HACC_USED = true;
  const Room rm = roomOf(n);
  const int np = rm.np, NK = rm.NK, NQ = rm.NQ;
  // A and B are free once their product is made, a gate or a product once its output is written, Q, K, V
  // and the gate once their attention is
  const size_t plane = rm.plane;
  F8* s = scratch<F8>("ada384.planes", rm.bytes);
  F8 *A = s, *B = s + plane, *P = s + 2 * plane, *T1 = s + 3 * plane, *T2 = s + 4 * plane, *X = s + 5 * plane;
  const Attn at{ A, B, T1, X, s + 6 * plane, NK, NQ };
  float* scale = reinterpret_cast<float*>(s + 6 * plane + rm.bias);
  if (NQ > n) CK(cudaMemset2DAsync(at.bias + (size_t)n * NK, (size_t)NQ * NK, 0, (size_t)(NQ - n) * NK, HEADS, STREAM));      // (queries past the end)
  batch.finish();
  const float ratio = divide ? (float)n : 1.f, eps = 1e-5f * ratio * ratio, qScale = (1.f / sqrtf(32.f)) * 1.4426950408889634f;
  const float* m = MASK_ALL_ONES ? nullptr : mask;
  auto g = [](const std::string& w) { return W(w); };
  const std::string wb1 = paddedColumns(row + ".pairBiasProjection", C, HEADS, 16), wb2 = paddedColumns(col + ".pairBiasProjection", C, HEADS, 16);
  const W8 b1 = biasW(wb1), b2 = biasW(wb2);

  if (ow) {
    triIn(pair, m, g(out + ".leftNormInputScale"), g(out + ".leftNormInputOffset"), ow->w, A, B, T1, n, np, ow->inv / XN, ovf, STREAM);
  }
  product(A, B, P, scale, np, ovf, STREAM);
  triOutIn(P, scale, g(out + ".centerNormScale"), g(out + ".centerNormOffset"), oW.w, T1, pair, m, g(in + ".leftNormInputScale"), g(in + ".leftNormInputOffset"), inW.w,
           A, B, T2, n, np, oW.inv / XN, eps, inW.inv / XN, ovf, STREAM);
  product(A, B, P, scale, np, ovf, STREAM);
  triOutRowIn(P, scale, g(in + ".centerNormScale"), g(in + ".centerNormOffset"), iW.w, T2, pair, g(row + ".actNormScale"), g(row + ".actNormOffset"), q1.w, b1.w, b1.invs, at,
              n, np, iW.inv / XN, eps, q1.inv / XN, qScale, ovf, STREAM);
  attn(at, P, n, ovf, STREAM);
  rowOutColIn(P, o1.w, pair, g(col + ".actNormScale"), g(col + ".actNormOffset"), q2.w, b2.w, b2.invs, at, n, o1.inv, q2.inv / XN, qScale, ovf, STREAM);
  attn(at, P, n, ovf, STREAM);

  Heads h{};
  const bool heads = TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made;
  if (heads) {
    TRANS_HEADS.arm();
    const W8& hw = biasW(pre + ".singlePairLogitsProjection");
    h = Heads{ TRANS_HEADS.scale, TRANS_HEADS.offset, hw.w, hw.invs, TRANS_HEADS.out };
  }
  Next x{};
  if (nw) {
    x = Next{ m, g(no + ".leftNormInputScale"), g(no + ".leftNormInputOffset"), nw->w, nw->inv / XN, A, B, T1 };
    READY_B = nextB;
  }
  colOutTrans(P, o2.w, o2.inv, pair, g(tr + ".inputLayerNormScale"), g(tr + ".inputLayerNormOffset"), w1.w, w2.w, n, np, I, w1.inv / XN, w2.inv, h, x, ovf, STREAM);
  if (heads) TRANS_HEADS.made = true;
  return true;
}
}  // namespace ada384
#endif
