// Self-contained test, -DGRAD_F64 analytic gradcheck, parity verifier, and full-scale benchmark for grad/boltz2source.cuh.
// Compiles cleanly against both unmodified base and optimized cand headers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Minimal host reader for model.idx + model.bin (avoids pulling 1,500+ AF3 inference kernels from af3/src/trunk.cuh)
struct MiniModel {
  struct Entry { char kind = 0; size_t off = 0, len = 0; double val = 0; };
  std::vector<uint32_t> words;
  std::map<std::string, Entry> idx;
  void load(const std::string& dir) {
    words.clear(); idx.clear();
    {
      std::ifstream fb(dir + "/model.bin", std::ios::binary | std::ios::ate);
      if (!fb) { fprintf(stderr, "no %s/model.bin\n", dir.c_str()); std::exit(1); }
      const size_t bytes = (size_t)fb.tellg();
      fb.seekg(0);
      words.resize(bytes / 4);
      if (bytes) fb.read(reinterpret_cast<char*>(words.data()), (std::streamsize)bytes);
    }
    std::ifstream fi(dir + "/model.idx");
    if (!fi) { fprintf(stderr, "no %s/model.idx\n", dir.c_str()); std::exit(1); }
    std::string line;
    while (std::getline(fi, line)) {
      if (line.empty()) continue;
      std::istringstream in(line);
      char k; std::string nm; in >> k >> nm;
      Entry e{}; e.kind = k;
      if (k == 'm') in >> e.val;
      else in >> e.off >> e.len;
      idx[nm] = e;
    }
  }
  bool has(const std::string& k) const { return idx.count(k) > 0; }
  double meta(const std::string& k) const { return idx.at(k).val; }
  size_t len(const std::string& k) const { return idx.at(k).len; }
  const int* i(const std::string& k) const { return reinterpret_cast<const int*>(words.data() + idx.at(k).off); }
  const float* f(const std::string& k) const { return reinterpret_cast<const float*>(words.data() + idx.at(k).off); }
};
static MiniModel M;

#include "core.cuh"
#include "boltz2source.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static std::vector<float> makeRandF(size_t n, uint64_t seed, float scale = 0.5f) {
  std::vector<float> v(n);
  uint64_t x = seed * 2654435761ull + 17;
  for (size_t i = 0; i < n; ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const float u = ((float)((x >> 40) & 0xffffffu) / 8388608.f) - 1.f;
    // avoid exact 0 so sourceFromPortK / product checks stay well-conditioned
    v[i] = (std::fabs(u) < 0.05f ? (u >= 0.f ? 0.125f : -0.125f) : u) * scale;
  }
  return v;
}

struct SynthSpec {
  struct Src { std::string name; size_t n; bool carried; std::vector<float> val; };
  struct Bundle {
    std::string name;
    size_t n;
    // runs: first, count, kind, a, afirst, astep, b, bfirst, bstep, k
    struct Run { int first, count, kind, a, afirst, astep, b, bfirst, bstep; float k; };
    std::vector<Run> runs;
  };
  struct PortSpec {
    std::string name;
    size_t n;
    std::vector<std::string> walkLines;
    std::vector<float> val;
    bool inGraph = true;
  };
  std::vector<Src> sources;
  std::vector<Bundle> bundles;
  std::vector<PortSpec> ports;
};

static SynthSpec buildRichSmallSpec() {
  SynthSpec sp;
  auto addSrc = [&](const std::string& nm, size_t n, bool carried, uint64_t seed) {
    int id = (int)sp.sources.size();
    sp.sources.push_back({nm, n, carried, makeRandF(n, seed)});
    return id;
  };
  // 0: contiguous copy (256), 1: tied source (128), 2: transposed matrix [36, 48] (Out=36, In=48),
  // 3: folded LN scale [48] (carried), 4: folded proj [36, 48] (carried),
  // 5: row-major folded LN scale [32] (carried), 6: row-major folded proj [40, 32] (carried),
  // 7: carried B-factor head [64], 8: walk-only extra source [32], 9: negative/halved copy [96]
  const int sCont   = addSrc("trunk.lin0.weight", 256, false, 101);
  const int sTied   = addSrc("trunk.rel_pos.weight", 128, false, 102);
  const int sTrans  = addSrc("trunk.q_proj.weight", 36 * 48, false, 103);
  const int sLnC    = addSrc("atom.pair_ln.weight", 48, true, 104);
  const int sPrC    = addSrc("atom.pair_proj.weight", 36 * 48, true, 105);
  const int sLnR    = addSrc("atom.row_ln.weight", 32, true, 106);
  const int sPrR    = addSrc("atom.row_proj.weight", 40 * 32, true, 107);
  const int sBf     = addSrc("bfactor_module.bfactor.weight", 64, true, 108);
  const int sExtra  = addSrc("unused.head.weight", 32, false, 109);
  const int sScaled = addSrc("distogram.bias", 96, false, 110);
  (void)sBf;

  auto evalElem = [&](int kind, float k, int a, int ai, int b, int bi) -> float {
    if (kind == 0) return k;
    if (kind == 1) return k * sp.sources[a].val[ai];
    return k * (sp.sources[a].val[ai] * sp.sources[b].val[bi]);
  };

  // Bundle 0: contiguous + constant padding [256 + 16]
  sp.bundles.push_back({"b_cont", 272, {{0, 256, 1, sCont, 0, 1, -1, 0, 0, 1.0f},
                                        {256, 16, 0, -1, 0, 0, -1, 0, 0, 0.25f}}});
  // Bundle 1: tied source [128]
  sp.bundles.push_back({"b_tied", 128, {{0, 128, 1, sTied, 0, 1, -1, 0, 0, 1.0f}}});
  // Bundle 2: [36, 48] matrix (Out=36, In=48) stored row-major in source sTrans
  sp.bundles.push_back({"b_trans", 36 * 48, {{0, 36 * 48, 1, sTrans, 0, 1, -1, 0, 0, 1.0f}}});
  // Bundle 3 & 4: LN scale [48] and projection [36, 48] to be multiplied & transposed in walk `p ... x`
  sp.bundles.push_back({"b_lnc", 48, {{0, 48, 1, sLnC, 0, 1, -1, 0, 0, 1.0f}}});
  sp.bundles.push_back({"b_prc", 36 * 48, {{0, 36 * 48, 1, sPrC, 0, 1, -1, 0, 0, 1.0f}}});
  // Bundle 5 & 6: row-major product [40, 32] * [32] stored directly as kind=2 runs in map
  {
    SynthSpec::Bundle b{"b_prod_row", 40 * 32, {}};
    for (int r = 0; r < 40; ++r)
      b.runs.push_back({r * 32, 32, 2, sPrR, r * 32, 1, sLnR, 0, 1, 0.5f});
    sp.bundles.push_back(std::move(b));
  }
  // Bundle 7: scaled copies (-1.0 and 0.5) [96]
  sp.bundles.push_back({"b_scaled", 96, {{0, 48, 1, sScaled, 0, 1, -1, 0, 0, -1.0f},
                                         {48, 48, 1, sScaled, 48, 1, -1, 0, 0, 0.5f}}});
  // Bundle 8: extra walk-only tensor [32]
  sp.bundles.push_back({"b_extra", 32, {{0, 32, 1, sExtra, 0, 1, -1, 0, 0, 1.0f}}});

  // Port 0: slice `b` of b_cont [272]
  {
    std::vector<float> v(272);
    for (int i = 0; i < 256; ++i) v[i] = evalElem(1, 1.0f, sCont, i, -1, 0);
    for (int i = 256; i < 272; ++i) v[i] = 0.25f;
    sp.ports.push_back({"p_cont", 272, {"b p_cont b_cont 0 272"}, std::move(v), true});
  }
  // Port 1 & Port 2: two ports tied to sTied (Port 1 direct `b`, Port 2 strided/reversed + scaled via `p`)
  {
    std::vector<float> v1(128), v2(128);
    for (int i = 0; i < 128; ++i) {
      v1[i] = sp.sources[sTied].val[i];
      v2[i] = sp.sources[sTied].val[i];
    }
    sp.ports.push_back({"p_tied_a", 128, {"b p_tied_a b_tied 0 128"}, std::move(v1), true});
    sp.ports.push_back({"p_tied_b", 128, {"p p_tied_b 128 v 1 128 0 1 b_tied 0 1"}, std::move(v2), true});
  }
  // Port 3: transposed matrix [48, 36] from b_trans [36, 48] via walk `p`
  {
    std::vector<float> v(48 * 36);
    for (int r = 0; r < 48; ++r)
      for (int c = 0; c < 36; ++c)
        v[r * 36 + c] = sp.sources[sTrans].val[c * 48 + r];
    sp.ports.push_back({"p_trans", 48 * 36, {"p p_trans 1728 v 2 48 36 0 36 1 b_trans 0 1 48"}, std::move(v), true});
  }
  // Port 4: transposed folded-LN product [48, 36] = b_prc[c, r] * b_lnc[r] (`aRow == 1, aCol == 48, bRow == 1, bCol == 0`)
  {
    std::vector<float> v(48 * 36);
    for (int r = 0; r < 48; ++r)
      for (int c = 0; c < 36; ++c)
        v[r * 36 + c] = sp.sources[sPrC].val[c * 48 + r] * sp.sources[sLnC].val[r];
    sp.ports.push_back({"p_fold_trans", 48 * 36,
                        {"p p_fold_trans 1728 x 2 48 36 0 36 1 b_prc 0 1 48 b_lnc 0 1 0"},
                        std::move(v), true});
  }
  // Port 5: transposed folded-LN product along col [48, 36] with scale on col? Let's test `b_prod_row` both direct and transposed!
  {
    std::vector<float> vRow(40 * 32), vCol(32 * 40);
    for (int r = 0; r < 40; ++r)
      for (int c = 0; c < 32; ++c) {
        const float val = 0.5f * (sp.sources[sPrR].val[r * 32 + c] * sp.sources[sLnR].val[c]);
        vRow[r * 32 + c] = val;
        vCol[c * 40 + r] = val;
      }
    sp.ports.push_back({"p_fold_row", 40 * 32, {"b p_fold_row b_prod_row 0 1280"}, std::move(vRow), true});
    sp.ports.push_back({"p_fold_col", 32 * 40, {"p p_fold_col 1280 v 2 32 40 0 40 1 b_prod_row 0 1 32"}, std::move(vCol), true});
  }
  // Port 6: zeros, literals `c`, ones `o`, and scaled copies
  {
    std::vector<float> v(128, 0.f);
    for (int i = 0; i < 96; ++i) v[i] = (i < 48 ? -1.0f : 0.5f) * sp.sources[sScaled].val[i];
    for (int i = 96; i < 112; ++i) v[i] = 1.0f;
    v[120] = 3.5f; v[121] = -2.25f;
    std::vector<std::string> wl = {
      "z p_mixed 128",
      "p p_mixed 96 v 1 96 0 1 b_scaled 0 1",
      "p p_mixed 16 o 1 16 96 1"
    };
    sp.ports.push_back({"p_mixed", 128, std::move(wl), std::move(v), true});
    // adjust v[120..121] to 0 since `c` overwrites prefix [0..n); test `c` on its own port:
    sp.ports.back().val[120] = 0.f; sp.ports.back().val[121] = 0.f;
  }
  {
    std::vector<float> vc = {1.5f, -0.75f, 0.0f, 4.25f};
    sp.ports.push_back({"p_const", 4, {"c p_const 4 1.5 -0.75 0.0 4.25"}, std::move(vc), true});
  }
  // Extra walk tensor NOT in ports.all (`inGraph = false`)
  {
    std::vector<float> ve(32);
    for (int i = 0; i < 32; ++i) ve[i] = sp.sources[sExtra].val[i];
    sp.ports.push_back({"p_extra_unread", 32, {"b p_extra_unread b_extra 0 32"}, std::move(ve), false});
  }
  return sp;
}

// Realistic Boltz-2-scale synthetic map (~2,600 source tensors, ~66M source params behind ~78M port elements,
// heavy mix of transposed [In, Out] Linear projections, contiguous tensors, tied weights, constants, and folded-LN products)
static SynthSpec buildBenchScaleSpec() {
  SynthSpec sp;
  uint64_t seed = 1000;
  auto addSrc = [&](const std::string& nm, size_t n, bool carried) {
    int id = (int)sp.sources.size();
    sp.sources.push_back({nm, n, carried, makeRandF(n, ++seed)});
    return id;
  };

  // 48 trunk pairformer blocks: each has 6 transposed matrices ([128, 512]x2, [384, 1536]x2, [1536, 384], [512, 128]),
  // 4 contiguous matrices ([128, 128]x4), and 12 small LN/bias vectors (128, 384)
  const int sSharedRel = addSrc("trunk.rel_pos.weight", 139 * 128, false);
  sp.bundles.push_back({"b_shared_rel", 139 * 128, {{0, 139 * 128, 1, sSharedRel, 0, 1, -1, 0, 0, 1.0f}}});
  for (int copy = 0; copy < 4; ++copy) {
    const std::string pn = "p_shared_rel_" + std::to_string(copy);
    sp.ports.push_back({pn, 139 * 128, {"b " + pn + " b_shared_rel 0 17792"}, sp.sources[sSharedRel].val, true});
  }

  for (int blk = 0; blk < 32; ++blk) {
    const std::string B = "pf." + std::to_string(blk) + ".";
    // Transposed [Out=1536, In=384] -> port [384, 1536]
    for (int r = 0; r < 2; ++r) {
      const int Out = 1536, In = 384, N = Out * In;
      const int sid = addSrc(B + "trans_big_" + std::to_string(r), N, false);
      const std::string bn = "b_" + B + "tb_" + std::to_string(r);
      const std::string pn = "p_" + B + "tb_" + std::to_string(r);
      sp.bundles.push_back({bn, (size_t)N, {{0, N, 1, sid, 0, 1, -1, 0, 0, 1.0f}}});
      std::vector<float> pv(N);
      const float* sv = sp.sources[sid].val.data();
      for (int i = 0; i < In; ++i)
        for (int o = 0; o < Out; ++o) pv[(size_t)i * Out + o] = sv[(size_t)o * In + i];
      sp.ports.push_back({pn, (size_t)N,
                          {"p " + pn + " " + std::to_string(N) + " v 2 384 1536 0 1536 1 " + bn + " 0 1 384"},
                          std::move(pv), true});
    }
    // Contiguous [256, 1024]
    {
      const int N = 256 * 1024;
      const int sid = addSrc(B + "contig_mlp", N, false);
      const std::string bn = "b_" + B + "cm", pn = "p_" + B + "cm";
      sp.bundles.push_back({bn, (size_t)N, {{0, N, 1, sid, 0, 1, -1, 0, 0, 1.0f}}});
      sp.ports.push_back({pn, (size_t)N, {"b " + pn + " " + bn + " 0 " + std::to_string(N)}, sp.sources[sid].val, true});
    }
    // Folded LN scale [128] * transposed proj [16, 128] -> port [128, 16] (kind == 2)
    {
      const int sLn = addSrc(B + "pair_ln_scale", 128, true);
      const int sPr = addSrc(B + "pair_logits_w", 16 * 128, true);
      const std::string bLn = "b_" + B + "pln", bPr = "b_" + B + "ppr", pn = "p_" + B + "pfold";
      sp.bundles.push_back({bLn, 128, {{0, 128, 1, sLn, 0, 1, -1, 0, 0, 1.0f}}});
      sp.bundles.push_back({bPr, 16 * 128, {{0, 16 * 128, 1, sPr, 0, 1, -1, 0, 0, 1.0f}}});
      std::vector<float> pv(128 * 16);
      for (int i = 0; i < 128; ++i)
        for (int o = 0; o < 16; ++o)
          pv[i * 16 + o] = sp.sources[sPr].val[o * 128 + i] * sp.sources[sLn].val[i];
      sp.ports.push_back({pn, 128 * 16,
                          {"p " + pn + " 2048 x 2 128 16 0 16 1 " + bPr + " 0 1 128 " + bLn + " 0 1 0"},
                          std::move(pv), true});
    }
    // 16 small LN scale / offset / bias vectors per block (creates 512+ tiny runs)
    for (int v = 0; v < 16; ++v) {
      const int len = (v & 1) ? 384 : 128;
      const float k = (v % 4 == 3) ? -1.0f : 1.0f;
      const int sid = addSrc(B + "ln_" + std::to_string(v), len, false);
      const std::string bn = "b_" + B + "ln_" + std::to_string(v);
      const std::string pn = "p_" + B + "ln_" + std::to_string(v);
      sp.bundles.push_back({bn, (size_t)len, {{0, len, 1, sid, 0, 1, -1, 0, 0, k}}});
      std::vector<float> pv(len);
      for (int i = 0; i < len; ++i) pv[i] = k * sp.sources[sid].val[i];
      sp.ports.push_back({pn, (size_t)len, {"b " + pn + " " + bn + " 0 " + std::to_string(len)}, std::move(pv), true});
    }
    // Tied adaLN pair per block (2 ports -> 1 source [384 * 2])
    {
      const int len = 768;
      const int sid = addSrc(B + "adaln", len, false);
      const std::string bn = "b_" + B + "ada";
      sp.bundles.push_back({bn, (size_t)len, {{0, len, 1, sid, 0, 1, -1, 0, 0, 1.0f}}});
      for (int t = 0; t < 2; ++t) {
        const std::string pn = "p_" + B + "ada_" + std::to_string(t);
        sp.ports.push_back({pn, (size_t)len, {"b " + pn + " " + bn + " 0 768"}, sp.sources[sid].val, true});
      }
    }
    // Zero-padded feature tensor (`kind == 0`)
    {
      const std::string pn = "p_" + B + "zero_pad";
      sp.ports.push_back({pn, 256, {"z " + pn + " 256"}, std::vector<float>(256, 0.f), true});
    }
  }
  return sp;
}

static void writeMapDir(const SynthSpec& sp, const std::string& dir, std::vector<std::string>& walkOut) {
  std::filesystem::create_directories(dir);
  std::vector<int32_t> runsI, bstepI;
  std::vector<float> kF;
  for (int bi = 0; bi < (int)sp.bundles.size(); ++bi) {
    for (const auto& r : sp.bundles[bi].runs) {
      runsI.insert(runsI.end(), {bi, r.first, r.count, r.kind, r.a, r.afirst, r.astep, r.b, r.bfirst});
      bstepI.push_back(r.bstep);
      kF.push_back(r.k);
    }
  }
  std::vector<uint8_t> blob;
  std::vector<std::string> idx;
  auto putBytes = [&](char kind, const std::string& name, const void* data, size_t count) {
    const size_t off = blob.size() / 4;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    blob.insert(blob.end(), p, p + count * 4);
    idx.push_back(std::string(1, kind) + " " + name + " " + std::to_string(off) + " " + std::to_string(count));
  };
  putBytes('i', "boltz2map.runs", runsI.data(), runsI.size());
  putBytes('i', "boltz2map.bstep", bstepI.data(), bstepI.size());
  putBytes('t', "boltz2map.k", kF.data(), kF.size());
  idx.push_back("m boltz2map.bundleTensors " + std::to_string(sp.bundles.size()));
  idx.push_back("m boltz2source.count " + std::to_string(sp.sources.size()));
  for (size_t i = 0; i < sp.sources.size(); ++i) {
    idx.push_back("m boltz2source." + std::to_string(i) + ".n " + std::to_string(sp.sources[i].n));
    if (sp.sources[i].carried)
      putBytes('t', "boltz2source." + std::to_string(i), sp.sources[i].val.data(), sp.sources[i].n);
  }
  for (const auto& pt : sp.ports) {
    if (!pt.inGraph) putBytes('t', pt.name, pt.val.data(), pt.n);
  }
  {
    std::ofstream fb(dir + "/model.bin", std::ios::binary);
    fb.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
  }
  {
    std::ofstream fi(dir + "/model.idx");
    for (const auto& l : idx) fi << l << "\n";
  }
  {
    std::ofstream fn(dir + "/names.txt");
    for (const auto& b : sp.bundles) fn << b.name << "\n";
    for (const auto& s : sp.sources) fn << s.name << "\n";
  }
  walkOut.clear();
  for (const auto& pt : sp.ports)
    for (const auto& wl : pt.walkLines) walkOut.push_back(wl);
}

struct PortHold {
  std::vector<g::Param> storage;
  g::Params ps;
  void init(const SynthSpec& sp) {
    size_t cnt = 0;
    for (const auto& pt : sp.ports) if (pt.inGraph) ++cnt;
    storage.resize(cnt);
    size_t k = 0;
    for (const auto& pt : sp.ports) {
      if (!pt.inGraph) continue;
      g::allocParam(storage[k], pt.name, pt.n);
      std::vector<g::real> hr(pt.val.begin(), pt.val.end());
      GK(cudaMemcpy(storage[k].w, hr.data(), pt.n * sizeof(g::real), cudaMemcpyHostToDevice));
      auto ct = makeRandF(pt.n, 5000 + k, 0.25f);
      std::vector<g::real> gr(ct.begin(), ct.end());
      GK(cudaMemcpy(storage[k].g, gr.data(), pt.n * sizeof(g::real), cudaMemcpyHostToDevice));
      ps.add(storage[k]);
      ++k;
    }
  }
};

int main(int argc, char** argv) {
  std::string dir, dumpPath, verifyPath;
  bool doGradcheck = false, doTest = false, doBench = false;
  int iters = 40, warmup = 10;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--dir=", 6)) dir = argv[i] + 6;
    else if (!strncmp(argv[i], "--dump=", 7)) dumpPath = argv[i] + 7;
    else if (!strncmp(argv[i], "--verify=", 9)) verifyPath = argv[i] + 9;
    else if (!strcmp(argv[i], "--gradcheck")) doGradcheck = true;
    else if (!strcmp(argv[i], "--test")) doTest = true;
    else if (!strcmp(argv[i], "--bench")) doBench = true;
    else if (!strncmp(argv[i], "--iters=", 8)) iters = std::atoi(argv[i] + 8);
    else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
  }
  if (dir.empty()) { fprintf(stderr, "--dir=<scratch_map_dir> required\n"); return 1; }
  g::init();

#ifdef GRAD_F64
  if (doGradcheck) {
    SynthSpec sp = buildRichSmallSpec();
    std::vector<std::string> walk;
    writeMapDir(sp, dir, walk);
    PortHold ph; ph.init(sp);
    g::Boltz2Source bm;
    bm.init(ph.ps, walk, dir);
    bm.gather();
    bm.scatter();
    auto fwd = [&] { bm.gather(); };
    g::GradCheck gc;
    for (auto* p : bm.ps.all) gc.add(*p);
    for (auto* q : ph.ps.all) gc.output(q->w, q->g, q->n);
    const int bad = gc.run(fwd);
    printf("boltz2source -DGRAD_F64 gradcheck: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
  }
#else
  if (!dumpPath.empty() || !verifyPath.empty() || doTest) {
    SynthSpec sp = buildRichSmallSpec();
    std::vector<std::string> walk;
    writeMapDir(sp, dir, walk);
    PortHold ph; ph.init(sp);
    g::Boltz2Source bm;
    bm.init(ph.ps, walk, dir);

    // Perturb source weights slightly (like an AdamW step), then gather & scatter
    {
      auto hW = g::host(bm.w, bm.total);
      for (size_t i = 0; i < bm.params.size(); ++i) {
        const size_t off = bm.offset[i];
        for (size_t j = 0; j < bm.params[i].n; ++j)
          hW[off + j] += 0.01f * (float)((int)((i * 131 + j * 17) % 23) - 11);
      }
      GK(cudaMemcpy(bm.w, hW.data(), bm.total * sizeof(g::real), cudaMemcpyHostToDevice));
    }
    // Zero port weights first to ensure gather() writes every single element (including kind == 0 constants/zeros)
    for (auto* q : ph.ps.all) GK(cudaMemset(q->w, 0x7f, q->n * sizeof(g::real)));
    bm.gather();
    bm.scatter();
    GK(cudaStreamSynchronize(g::STREAM));

    if (!dumpPath.empty()) {
      std::ofstream f(dumpPath, std::ios::binary);
      const uint32_t nr = bm.nRuns;
      f.write(reinterpret_cast<const char*>(&nr), sizeof(nr));
      for (auto* q : ph.ps.all) {
        auto hw = g::host(q->w, q->n);
        f.write(reinterpret_cast<const char*>(hw.data()), (std::streamsize)(hw.size() * sizeof(float)));
      }
      for (const auto& p : bm.params) {
        auto hg = g::host(p.g, p.n);
        f.write(reinterpret_cast<const char*>(hg.data()), (std::streamsize)(hg.size() * sizeof(float)));
      }
      printf("dumped boltz2source reference (%u runs) to %s\n", nr, dumpPath.c_str());
    }

    int fails = 0;
    if (!verifyPath.empty()) {
      std::ifstream f(verifyPath, std::ios::binary);
      if (!f) { fprintf(stderr, "cannot open %s\n", verifyPath.c_str()); return 1; }
      uint32_t refRuns = 0;
      f.read(reinterpret_cast<char*>(&refRuns), sizeof(refRuns));
      if (refRuns != bm.nRuns) {
        fprintf(stderr, "nRuns mismatch: got %u, ref %u\n", bm.nRuns, refRuns);
        ++fails;
      }
      size_t gatherBitsDiff = 0, gatherTotal = 0;
      for (auto* q : ph.ps.all) {
        std::vector<float> refW(q->n);
        f.read(reinterpret_cast<char*>(refW.data()), (std::streamsize)(q->n * sizeof(float)));
        auto gotW = g::host(q->w, q->n);
        gatherTotal += q->n;
        for (size_t i = 0; i < q->n; ++i) {
          uint32_t a, b;
          std::memcpy(&a, &gotW[i], 4); std::memcpy(&b, &refW[i], 4);
          if (a != b) ++gatherBitsDiff;
        }
      }
      double worstScatterRel = 0;
      for (const auto& p : bm.params) {
        std::vector<float> refG(p.n);
        f.read(reinterpret_cast<char*>(refG.data()), (std::streamsize)(p.n * sizeof(float)));
        auto gotG = g::host(p.g, p.n);
        const double r = g::relRms(gotG, refG);
        worstScatterRel = std::max(worstScatterRel, r);
        if (!(r < 1e-6)) {
          fprintf(stderr, "scatter mismatch on %s: relRms %.3e\n", p.name.c_str(), r);
          ++fails;
        }
      }
      if (gatherBitsDiff != 0) {
        fprintf(stderr, "gather non-bit-exact: %zu / %zu elements differed\n", gatherBitsDiff, gatherTotal);
        ++fails;
      }
      printf("boltz2source parity vs base: nRuns %u, gather %zu/%zu bit-diffs (0-ULP), scatter worst relRms %.3e\n",
             bm.nRuns, gatherBitsDiff, gatherTotal, worstScatterRel);
    }

    if (doTest) {
      // 1. DETERMINISTIC bitwise repeatability across 5 runs
      g::setDeterministic(true);
      bm.scatter();
      auto refDet = g::host(bm.g, bm.total);
      size_t detDiffs = 0;
      for (int rep = 0; rep < 4; ++rep) {
        g::ARENA.reset();
        bm.scatter();
        auto cur = g::host(bm.g, bm.total);
        if (std::memcmp(refDet.data(), cur.data(), bm.total * sizeof(float)) != 0) ++detDiffs;
      }
      if (detDiffs) { fprintf(stderr, "DETERMINISTIC scatter differed across runs (%zu)\n", detDiffs); ++fails; }
      printf("  DETERMINISTIC scatter bitwise repeatability (5 runs): %s\n", detDiffs ? "FAIL" : "PASS (0-bit diff)");

      // The first custom destinations and frozen input must be captured by value.
      // Interleave replay with a distinct, unchanged eager set of both tables.
      {
        auto& src = bm.params[0];
        auto& port = *ph.ps.all[0];
        float *savedSrc = src.g, *savedPort = port.g, *captureG, *eagerG, *copyG;
        const size_t bytes = src.n * sizeof(float);
        GK(cudaMalloc(&captureG, bytes));
        GK(cudaMalloc(&eagerG, bytes));
        GK(cudaMalloc(&copyG, port.n * sizeof(float)));
        const cudaStream_t prev = g::STREAM;
        GK(cudaStreamCreateWithFlags(&g::STREAM, cudaStreamNonBlocking));
        GK(cudaMemcpyAsync(copyG, savedPort, port.n * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
        src.g = captureG;
        port.g = nullptr;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        GK(cudaStreamBeginCapture(g::STREAM, cudaStreamCaptureModeThreadLocal));
        bm.scatter();
        GK(cudaStreamEndCapture(g::STREAM, &graph));
        GK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        src.g = eagerG;
        port.g = copyG;
        bm.scatter();
        bool ok = true;
        for (int rep = 0; rep < 2; ++rep) {
          GK(cudaMemsetAsync(captureG, 0x7f, bytes, g::STREAM));
          GK(cudaGraphLaunch(exec, g::STREAM));
          for (float x : g::host(captureG, src.n)) if (x != 0.f) ok = false;
          GK(cudaMemsetAsync(eagerG, 0x7f, bytes, g::STREAM));
          bm.scatter();
          auto cur = g::host(eagerG, src.n);
          if (std::memcmp(cur.data(), refDet.data() + bm.offset[0], bytes)) ok = false;
        }
        if (!ok) { fprintf(stderr, "captured and eager scatter pointers crossed\n"); ++fails; }
        src.g = savedSrc;
        port.g = savedPort;
        GK(cudaGraphExecDestroy(exec));
        GK(cudaGraphDestroy(graph));
        GK(cudaStreamDestroy(g::STREAM));
        g::STREAM = prev;
        GK(cudaFree(copyG)); GK(cudaFree(eagerG)); GK(cudaFree(captureG));
      }

      // 2. EMA slab pointer swap check
      float* emaSlab = nullptr;
      GK(cudaMalloc(&emaSlab, bm.total * sizeof(float)));
      auto origW = g::host(bm.w, bm.total);
      std::vector<float> emaHost(bm.total);
      for (size_t i = 0; i < bm.total; ++i) emaHost[i] = std::isnan(origW[i]) ? 0.f : 2.0f * origW[i];
      GK(cudaMemcpy(emaSlab, emaHost.data(), bm.total * sizeof(float), cudaMemcpyHostToDevice));
      for (size_t i = 0; i < bm.params.size(); ++i) bm.params[i].w = emaSlab + bm.offset[i];
      bm.gather();
      // Port 0 first 256 elements are 1.0 * source 0 -> must double
      auto p0Ema = g::host(ph.ps.all[0]->w, 16);
      for (size_t i = 0; i < bm.params.size(); ++i) bm.params[i].w = bm.w + bm.offset[i];
      bm.gather();
      auto p0Live = g::host(ph.ps.all[0]->w, 16);
      for (int i = 0; i < 16; ++i) {
        if (std::fabs(p0Ema[i] - 2.0f * p0Live[i]) > 1e-6f) { ++fails; break; }
      }
      GK(cudaFree(emaSlab));
      printf("  EMA slab swap gather: %s\n", fails ? "FAIL" : "PASS");

      // 3. Selective frozen source parameters (checkFrozen pattern: odd, even, all)
      std::vector<float*> origParamG(bm.params.size());
      std::vector<std::vector<float>> refParamG(bm.params.size());
      bm.scatter();
      for (size_t i = 0; i < bm.params.size(); ++i) {
        origParamG[i] = bm.params[i].g;
        refParamG[i] = g::host(bm.params[i].g, bm.params[i].n);
      }
      double worstFrozenRetained = 0;
      for (int mode = 1; mode <= 3; ++mode) {
        GK(cudaMemset(bm.g, 0, bm.total * sizeof(float)));
        auto isFrozen = [&](size_t i) { return mode == 3 ? true : (mode == 1 + (int)(i % 2)); };
        for (size_t i = 0; i < bm.params.size(); ++i)
          bm.params[i].g = isFrozen(i) ? nullptr : origParamG[i];
        g::ARENA.reset();
        bm.scatter();
        GK(cudaStreamSynchronize(g::STREAM));
        for (size_t i = 0; i < bm.params.size(); ++i) {
          bm.params[i].g = origParamG[i];
          auto got = g::host(origParamG[i], bm.params[i].n);
          if (isFrozen(i)) {
            for (float x : got) if (x != 0.f) { fprintf(stderr, "wrote frozen source %s\n", bm.params[i].name.c_str()); ++fails; break; }
          } else {
            const double e = g::relRms(got, refParamG[i]);
            worstFrozenRetained = std::max(worstFrozenRetained, e);
            if (!(e <= 1e-6)) { fprintf(stderr, "retained source %s changed %.3e\n", bm.params[i].name.c_str(), e); ++fails; }
          }
        }
      }
      printf("  Selectively frozen source weights (odd/even/all): worst retained %.2e (%s)\n",
             worstFrozenRetained, fails ? "FAIL" : "PASS");

      // 4. Frozen port parameters (null P->g safety)
      float* savedP0G = ph.ps.all[0]->g;
      ph.ps.all[0]->g = nullptr;
      bm.scatter();
      auto s0AfterFreezePort = g::host(bm.params[0].g, bm.params[0].n);
      for (float x : s0AfterFreezePort) if (x != 0.f) { fprintf(stderr, "frozen port still scattered\n"); ++fails; break; }
      ph.ps.all[0]->g = savedP0G;

      // p_cont starts with a unique, vectorizable 256-float slice. Thaw it at +4 bytes.
      const size_t p0N = ph.ps.all[0]->n;
      float* shifted = nullptr;
      GK(cudaMalloc(&shifted, (p0N + 1) * sizeof(float)));
      GK(cudaMemcpyAsync(shifted + 1, savedP0G, p0N * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
      for (float* port : {shifted + 1, savedP0G}) {
        ph.ps.all[0]->g = port;
        bm.scatter();
        auto cur = g::host(bm.g, bm.total);
        if (std::memcmp(refDet.data(), cur.data(), bm.total * sizeof(float)) != 0) {
          fprintf(stderr, "redirected or restored port gradient changed scatter\n");
          ++fails;
        }
      }
      GK(cudaFree(shifted));
      g::setDeterministic(false);
      printf("  Frozen port parameter null-pg safety: %s\n", fails ? "FAIL" : "PASS");
    }
    if (fails) return 1;
  } else if (doBench) {
    const std::string bdir = dir + "_bench";
    SynthSpec sp = buildBenchScaleSpec();
    std::vector<std::string> walk;
    writeMapDir(sp, bdir, walk);
    PortHold ph; ph.init(sp);
    g::Boltz2Source bm;
    bm.init(ph.ps, walk, bdir);

    size_t portElems = 0, srcElems = 0;
    for (auto* q : ph.ps.all) portElems += q->n;
    for (const auto& p : bm.params) srcElems += p.n;

    cudaEvent_t e0, e1;
    GK(cudaEventCreate(&e0)); GK(cudaEventCreate(&e1));
    auto benchFn = [&](const char* label, bool det, auto fn) {
      g::setDeterministic(det);
      for (int w = 0; w < warmup; ++w) { g::ARENA.reset(); fn(); }
      GK(cudaStreamSynchronize(g::STREAM));
      std::vector<float> times(iters);
      for (int it = 0; it < iters; ++it) {
        g::ARENA.reset();
        GK(cudaEventRecord(e0, g::STREAM));
        fn();
        GK(cudaEventRecord(e1, g::STREAM));
        GK(cudaEventSynchronize(e1));
        GK(cudaEventElapsedTime(&times[it], e0, e1));
      }
      std::sort(times.begin(), times.end());
      const float med = times[iters / 2];
      printf("BENCH boltz2source %-16s median %.4f ms (min %.4f ms) [sources %.2fM, ports %.2fM, runs %u]\n",
             label, med, times.front(), srcElems / 1e6, portElems / 1e6, bm.nRuns);
    };
    benchFn("gather", false, [&] { bm.gather(); });
    benchFn("scatter", false, [&] { bm.scatter(); });
    benchFn("scatter_det", true, [&] { bm.scatter(); });
    g::setDeterministic(false);
    GK(cudaEventDestroy(e0)); GK(cudaEventDestroy(e1));
  }
#endif
  return 0;
}
