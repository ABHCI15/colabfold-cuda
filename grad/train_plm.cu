// grad/train-plm: masked language modelling from FASTA, from scratch or a published checkpoint.
// nvcc -O2 -std=c++17 -arch=sm_80 -o grad/train-plm grad/train_plm.cu -lcublas -lcublasLt -ldl -lcurand
#include "plmadapter.h"
#include "plmdata.h"
#include "cli.h"
#include <chrono>
#include <curand.h>
#include <memory>
#include <sstream>

using namespace grad;
using namespace grad::plm;

static const char* usage =
    "grad/train-plm --model=NAME --fasta=FILE (--init=random | --weights=PATH | --resume=FILE)\n"
    "grad/train-plm --model=NAME --weights=PATH (--lora-rank=R | --adapter=DIR | --resume=FILE) --fasta=FILE\n"
    "  NAME: esmc-300m, esmc-600m, esmc-6b, esm2-8m, esm2-35m, esm2-150m, esm2-650m, esm2-3b, esm2-15b\n"
    "  --weights=PATH    float32 masked-LM safetensors file or Hugging Face directory\n"
    "  --train-layers=N  last N blocks (default: all), plus final norm and head unless using LoRA\n"
    "  --lora-rank=R     freeze --weights and train LoRA in the selected blocks\n"
    "  --lora-alpha=A    scale by A / R (default A=R). --lora-dropout=P (default 0)\n"
    "  --lora-targets=q,v   q,k,v,o,gate,up,down or all (gate only on ESM-C)\n"
    "  --adapter=DIR     load a PEFT LoRA adapter on --weights instead of initialising one\n"
    "  --adapter-out=DIR write PEFT adapter weights and config to a new directory\n"
    "  --weights=PATH --resume=FILE  resume LoRA with the same base, adapter settings restored\n"
    "  --steps=30 --batch=4 --accumulate=1 --max-length=N --mask-rate=0.15 --seed=1\n"
    "  --lr=1e-4 --warmup=0 --weight-decay=0.01 --clip=1 --bf16|--fp32\n"
    "  --remat           replay each block in backward. With --clip=0 and --accumulate=1,\n"
    "                    also step each block as soon as its gradients are ready (except LoRA).\n"
    "  --val=FILE [--eval-every=N] --log-every=1\n"
    "  --out=FILE        write masked-LM weights. --adapter=DIR --steps=0 --out=FILE merges without FASTA\n"
    "  --save=FILE [--save-every=N]  write a restart with AdamW state\n";

struct Options {
  string model, fasta, val, weights, resume, out, save;
  bool random = false, bf16 = false, fp32 = false, remat = false;
  int steps = 30, batch = 4, accumulate = 1, limit = -1, layers = -1, seed = 1, warmup = 0;
  int every = 0, eval = 0, log = 1;
  float lr = 1e-4f, decay = 0.01f, clip = 1, rate = 0.15f;
  Config cfg;
  Adapter adapter;
  bool lora() const { return adapter.rank > 0; }
  bool stepInBackward() const { return remat && !clip && accumulate == 1 && layers > 0 && !lora(); }
  Options(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      const char* a = argv[i], *v;
      if (!strcmp(a, "--help")) { fputs(usage, stdout); exit(0); }
      else if (!strcmp(a, "--init=random")) random = true;
      else if (!strcmp(a, "--bf16")) bf16 = true;
      else if (!strcmp(a, "--fp32")) fp32 = true;
      else if (!strcmp(a, "--remat")) remat = true;
      else if ((v = cli::value(a, "--model"))) model = cli::path(a, v);
      else if ((v = cli::value(a, "--fasta"))) fasta = cli::path(a, v);
      else if ((v = cli::value(a, "--val"))) val = cli::path(a, v);
      else if ((v = cli::value(a, "--weights"))) weights = cli::path(a, v);
      else if ((v = cli::value(a, "--resume"))) resume = cli::path(a, v);
      else if ((v = cli::value(a, "--adapter"))) adapter.input = cli::path(a, v);
      else if ((v = cli::value(a, "--adapter-out"))) adapter.out = cli::path(a, v);
      else if ((v = cli::value(a, "--lora-rank"))) adapter.rank = cli::count(a, v);
      else if ((v = cli::value(a, "--lora-targets"))) adapter.list = cli::path(a, v);
      else if ((v = cli::value(a, "--lora-alpha"))) {
        adapter.alpha = cli::number(a, v);
        require(adapter.alpha > 0, "--lora-alpha must be positive");
      } else if ((v = cli::value(a, "--lora-dropout"))) {
        adapter.dropout = cli::number(a, v);
        require(adapter.dropout >= 0 && adapter.dropout < 1, "--lora-dropout must be in [0,1)");
      } else if ((v = cli::value(a, "--out"))) out = cli::path(a, v);
      else if ((v = cli::value(a, "--save"))) save = cli::path(a, v);
      else if ((v = cli::value(a, "--save-every"))) every = cli::count(a, v);
      else if ((v = cli::value(a, "--log-every"))) log = cli::count(a, v);
      else if ((v = cli::value(a, "--eval-every"))) eval = cli::count(a, v);
      else if ((v = cli::value(a, "--steps"))) steps = cli::count(a, v);
      else if ((v = cli::value(a, "--batch"))) batch = cli::count(a, v);
      else if ((v = cli::value(a, "--accumulate"))) accumulate = cli::count(a, v);
      else if ((v = cli::value(a, "--seed"))) seed = cli::count(a, v);
      else if ((v = cli::value(a, "--max-length"))) limit = cli::count(a, v);
      else if ((v = cli::value(a, "--train-layers"))) layers = cli::count(a, v);
      else if ((v = cli::value(a, "--warmup"))) warmup = cli::count(a, v);
      else if ((v = cli::value(a, "--lr"))) lr = cli::number(a, v);
      else if ((v = cli::value(a, "--weight-decay"))) decay = cli::number(a, v);
      else if ((v = cli::value(a, "--clip"))) clip = cli::number(a, v);
      else if ((v = cli::value(a, "--mask-rate"))) rate = cli::number(a, v);
      else cli::unknown(a);
    }
    require(!model.empty(), usage);
    cfg = config(model);
    int context = cfg.tied ? 1024 : 2046;
    if (limit < 0) limit = context;
    if (!weights.empty() && !resume.empty()) adapter.restore(resume, layers);
    adapter.configure(cfg, layers);
    if (lora()) require(!random && !weights.empty(), "LoRA requires --weights");
    else require(random + !weights.empty() + !resume.empty() == 1, "give one of --init=random, --weights or --resume");
    require(!fasta.empty() || (lora() && !steps && save.empty() && resume.empty() && val.empty()), usage);
    require(layers <= cfg.layers && (!random || layers == cfg.layers), "invalid --train-layers for model or initialization");
    require(limit && limit <= context, "--max-length must be 1.." + to_string(context) + " residues");
    require(batch && accumulate && (size_t)batch * ((limit + 9) / 8 * 8) <= INT_MAX / (2 * cfg.F) &&
            (size_t)batch * limit * accumulate <= INT_MAX, "invalid --batch or --accumulate");
    require(std::isfinite(lr) && lr > 0 && std::isfinite(decay) && decay >= 0 &&
            std::isfinite(clip) && clip >= 0 && rate > 0 && rate <= 1, "invalid learning rate, decay, clipping or mask rate");
    require(!(fp32 && bf16), "choose --bf16 or --fp32");
    require(!every || !save.empty(), "--save-every requires --save");
    require(!eval || !val.empty(), "--eval-every requires --val");
    require(log > 0, "--log-every must be positive");
    require(steps || !val.empty() || !out.empty() || !save.empty() || !adapter.out.empty(),
            "--steps=0 needs --val, --out, --adapter-out or --save");
    if (!adapter.out.empty()) {
      auto path = fs::absolute(adapter.out).lexically_normal();
      if (!path.has_filename()) path = path.parent_path();
      adapter.out = path.string();
      require(!fs::exists(path), "--adapter-out already exists");
      for (const string& file : {out, save})
        require(file.empty() || fs::weakly_canonical(fs::absolute(file)) != fs::weakly_canonical(path),
                "--adapter-out must differ from --save and --out");
    }
    for (const string& path : {out, save, adapter.out}) {
      if (path.empty()) continue;
      require(fs::path(path).has_filename() && fs::is_directory(fs::absolute(path).parent_path()),
              "missing output directory for " + path);
    }
    require(out.empty() || !fs::exists(out), "--out already exists");
    require(save.empty() || !fs::exists(save) || save == resume, "--save already exists and is not --resume");
    require(out.empty() || save.empty() || fs::weakly_canonical(fs::absolute(out)) != fs::weakly_canonical(fs::absolute(save)),
            "--out and --save must be different files");
  }
};

// Use the checkpoint's rotary frequencies for ESM2. Some releases store rounded
// values, which make a visible difference at later positions.
static void prepareAngles(Tower& t, const Options& o, Esm2Buffers& buffers) {
  int D = t.cfg.D;
  if (t.cfg.tied && buffers.frequency.empty())
    for (int i = 0; i < D; i += 2) buffers.frequency.push_back(1.f / powf(t.cfg.ropeBase, float(i) / D));
  std::vector<float> angles((o.limit + 2) * D);
  for (int r = 0; r < o.limit + 2; ++r)
    for (int i = 0; i < D; i += 2) {
      double a = t.cfg.tied ? r * buffers.frequency[i / 2] : r * pow(t.cfg.ropeBase, -double(i) / D);
      angles[r * D + i] = cos(a); angles[r * D + i + 1] = sin(a);
    }
  float* cs;
  GK(cudaMalloc(&cs, angles.size() * sizeof(float)));
  GK(cudaMemcpy(cs, angles.data(), angles.size() * sizeof(float), cudaMemcpyHostToDevice));
  t.cfg.angles = cs;
}

// A frozen prefix needs only its weights. Pack the other tensors in parameter
// order and keep views for named checkpoint I/O. Only the last tensor (the
// decoder bias) may have an odd size, so every matrix stays aligned.
void grad::plm::PlmAdam::init(Tower& t, int layers, bool perBlock, bool lora) {
  first = t.cfg.layers - layers;
  inBackward = perBlock;
  groups.resize(perBlock ? layers + 1 : 1);
  std::vector<Params> members(groups.size());
  size_t bytes = 0, maxBlock = 0;
  forEachParam(t, [&](const string& name, Param& p, size_t n) {
    p.name = name; p.n = n;
    int layer = name.compare(0, 7, "blocks/") ? -1 : std::stoi(name.substr(7));
    bool frozen = layer >= 0 ? layer < first : name == "embed/weights" && first;
    if (lora || frozen) { bytes += n * sizeof(float); return; }
    int i = perBlock && layer >= 0 ? 1 + layer - first : 0;
    groups[i].n += n;
    members[i].add(p);
    t.params.add(p);
    bytes += n * (i ? 12 : 16);
  });
  if (lora) forEachLora(t, [&](BlockLinear&, Lora& l) {
    for (Param* p : {&l.a, &l.b}) {
      p->name = l.names.front() + (p == &l.a ? ".lora_A" : ".lora_B");
      members[0].add(*p);
      t.params.add(*p);
      groups[0].n += p->n;
      bytes += p->n * 16;
    }
  });
  for (size_t i = 1; i < groups.size(); ++i) maxBlock = std::max(maxBlock, groups[i].n);
  bytes += maxBlock * sizeof(float);
  size_t available, total;
  GK(cudaMemGetInfo(&available, &total));
  require(bytes <= available, "weights, gradients and AdamW need at least " + to_string(bytes >> 20) +
          " MiB before activations. Try --remat --clip=0 --accumulate=1 or fine-tune fewer layers");
  real* shared = nullptr;
  if (maxBlock) GK(cudaMalloc(&shared, maxBlock * sizeof(real)));
  for (size_t i = 0; i < groups.size(); ++i) {
    auto& g = groups[i];
    GK(cudaMalloc(&g.w, g.n * sizeof(real)));
    if (i) g.g = shared;
    else GK(cudaMalloc(&g.g, g.n * sizeof(real)));
    packed.add(g);
  }
  AdamW::init(packed);
  for (size_t i = 0; i < groups.size(); ++i) {
    size_t offset = 0;
    for (auto* p : members[i].all) {
      p->w = groups[i].w + offset; p->g = groups[i].g + offset;
      moments[p] = {m[i] + offset, v[i] + offset};
      offset += p->n;
    }
  }
  // Also rebind the tied decoder now that the embedding has storage.
  forEachParam(t, [&](const string& name, Param& p, size_t n) {
    if (!p.w) allocParamFrozen(p, name, n);
  });
}

// Keep a BF16 copy for repeated forwards through the frozen prefix when it fits
// comfortably. Export still uses the original FP32 tensors.
static void cacheFrozen(Tower& t, int first) {
  if (!BF16 || !first) return;
  std::vector<BlockLinear*> layers;
  size_t n = 0, available, total;
  for (int i = 0; i < first; ++i) {
    auto& b = t.blocks[i];
    for (auto* l : {&b.qkv, &b.out, &b.fc1, &b.fc2}) {
      layers.push_back(l);
      n += l->w.n;
    }
  }
  GK(cudaMemGetInfo(&available, &total));
  if (n * sizeof(bf) > available / 4) return;
  bf* dst;
  GK(cudaMalloc(&dst, n * sizeof(bf)));
  for (auto* l : layers) {
    l->frozen = dst;
    toBf(l->w.w, dst, l->w.n);
    dst += l->w.n;
  }
}

// As in torch.nn.Linear.reset_parameters, uniform in [-1/sqrt(K), 1/sqrt(K)].
// Starting B at zero gives exactly the unadapted model on the first forward.
__global__ void initLoraK(float* a, size_t n, int K, unsigned long long seed) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = (float(dropMix(seed + i) >> 40) * (2.f / 16777216.f) - 1) * rsqrtf(float(K));
}
static void initializeLora(Tower& t, int seed) {
  forEachLora(t, [&](BlockLinear& linear, Lora& l) {
    initLoraK<<<blocks(l.a.n), 256, 0, STREAM>>>(l.a.w, l.a.n, linear.K, dropMix((uint64_t(seed) << 32) + l.id));
    GK(cudaMemsetAsync(l.b.w, 0, l.b.n * sizeof(float), STREAM));
  });
}

static void initialize(Tower& t, int seed) {
  curandGenerator_t gen;
  require(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT) == CURAND_STATUS_SUCCESS &&
          curandSetPseudoRandomGeneratorSeed(gen, seed) == CURAND_STATUS_SUCCESS &&
          curandSetStream(gen, STREAM) == CURAND_STATUS_SUCCESS, "cannot initialize cuRAND");
  std::vector<float> ones(t.cfg.C, 1.f);
  for (auto* p : t.params.all) {
    if (p->name.find("/scale") != string::npos)
      GK(cudaMemcpy(p->w, ones.data(), p->n * sizeof(float), cudaMemcpyHostToDevice));
    else if (p->name.find("/weights") != string::npos)
      require(curandGenerateNormal(gen, p->w, p->n, 0.f, 0.02f) == CURAND_STATUS_SUCCESS, "weight initialization failed");
    else GK(cudaMemsetAsync(p->w, 0, p->n * sizeof(float), STREAM));
  }
  if (t.cfg.tied) GK(cudaMemsetAsync(t.embed.w + t.cfg.C, 0, t.cfg.C * sizeof(float), STREAM));
  curandDestroyGenerator(gen);
}

template<class T>
static T* upload(const std::vector<T>& src) {
  static_assert(sizeof(T) == sizeof(float));
  T* dst = (T*)ARENA.get(src.size());
  GK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, STREAM));
  return dst;
}

template<bool backward>
__global__ void tokensK(float* table, float* x, const int* ids, const float* scale, size_t n, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int r = i / C, j = ids[r] * C + i % C;
  if (backward) atomicAdd(table + j, x[i] * scale[r]);
  else x[i] = table[j] * scale[r];
}

// Only selected rows need the final LayerNorm and vocabulary projection.
template<bool scatter>
__global__ void rowsK(float* all, float* selected, const int* index, size_t n, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  size_t j = (size_t)index[i / C] * C + i % C;
  if (scatter) all[j] = selected[i];
  else selected[i] = all[j];
}

static double pass(Tower& t, const Batch& batch, int stepTargets, int first, bool remat, bool train,
                   PlmAdam* adam = nullptr) {
  Range range(train ? "train-plm" : "eval-plm");
  ARENA.reset();
  const auto& c = t.cfg;
  int R = (int)batch.ids.size(), C = c.C, N = (int)batch.target.size();
  size_t n = (size_t)R * C, m = (size_t)N * C;
  int *ids = upload(batch.ids), *pos = upload(batch.pos), *selected = upload(batch.selected), *target = upload(batch.target);
  float* scale = upload(batch.scale);
  // B independent attention matrices, each with its own key padding mask and RoPE origin.
  Sdpa sd = towerSdpa(c, batch.length, nullptr);
  sd.B = batch.count;
  sd.keyMask = upload(batch.valid);
  float* cs = ARENA.get((size_t)R * c.D);
  rowsK<false><<<blocks((size_t)R * c.D), 256, 0, STREAM>>>(c.angles, cs, pos, (size_t)R * c.D, c.D);
  float* x = ARENA.get(n);
  tokensK<false><<<blocks(n), 256, 0, STREAM>>>(t.embed.w, x, ids, scale, n, C);
  if (!train) first = c.layers;
  std::vector<BlockSave> saves(c.layers);
  float* temp = ARENA.get(n);
  for (int l = 0; l < c.layers; ++l) {
    float* y = l < first ? temp : ARENA.get(n);
    if (l < first || remat) {
      Scratch scratch;
      saves[l].x0 = x;
      blockForward(c, t.blocks[l], x, y, R, sd, cs, false);
    } else saves[l] = blockForward(c, t.blocks[l], x, y, R, sd, cs);
    if (l < first) temp = x;
    x = y;
  }

  float *xs = ARENA.get(m), *y = ARENA.get(m), *dy = ARENA.get(m);
  rowsK<false><<<blocks(m), 256, 0, STREAM>>>(x, xs, selected, m, C);
  auto ln = lnForward(t.final, xs, y, N);
  double loss = headLoss(t, y, target, stepTargets, dy, N, train);
  require(std::isfinite(loss), "nonfinite masked-LM loss");
  if (!train) return loss;
  float* dxs = ARENA.get(m);
  lnBackward(t.final, ln, dy, dxs, N, false);
  if (first == c.layers) return loss;
  float* dx = ARENA.zeros(n);
  rowsK<true><<<blocks(m), 256, 0, STREAM>>>(dx, dxs, selected, m, C);
  for (int l = c.layers; l-- > first;) {
    Scratch scratch;
    if (adam) adam->clear(1 + l - first);
    if (remat) saves[l] = blockForward(c, t.blocks[l], saves[l].x0, nullptr, R, sd, cs);
    blockBackward(c, t.blocks[l], saves[l], dx, dx, R, sd);
    if (adam) adam->finishGroup(1 + l - first);
  }
  if (t.embed.g) tokensK<true><<<blocks(n), 256, 0, STREAM>>>(t.embed.g, dx, ids, scale, n, C);
  return loss;
}

static double seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static void evaluate(Tower& t, const Fasta& data, const Options& o, long step) {
  t.cfg.loraSeed = 0;
  double start = seconds(), loss = 0;
  size_t targets = 0;
  // Keep the validation masks and crops fixed across steps and restarts.
  Batches order(data, o.batch, o.limit, o.seed);
  for (size_t at : order.starts) {
    Batch b(data, order, at, o.batch, o.limit, o.seed, o.rate, o.cfg.tied);
    targets += b.target.size();
    loss += pass(t, b, (int)b.target.size(), 0, false, false) * b.target.size();
  }
  printf("val step %ld  sequences %zu  targets %zu  loss %.9g  %.3f s\n",
         step, data.tokens.size(), targets, loss / targets, seconds() - start);
}

static void train(const Options& o) {
  double start = seconds();
  if (!o.weights.empty()) Weights::checkConfig(o.weights, o.cfg);
  Fasta data = o.fasta.empty() ? Fasta() : Fasta(o.fasta);
  std::unique_ptr<Fasta> val;
  if (!o.val.empty()) val = std::make_unique<Fasta>(o.val);
  init();
  int dev, major;
  GK(cudaGetDevice(&dev));
  GK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  require(!o.bf16 || major >= 8, "--bf16 needs sm_80 or newer");
  ARENA.growable();
  setBf16(major >= 8 && !o.fp32);
  Tower t;
  t.cfg = o.cfg;
  t.head.present = true;
  Esm2Buffers buffers;
  PlmAdam opt;
  opt.wd = o.decay; opt.clip = o.clip;
  if (o.lora()) {
    forEachParam(t, [](const string&, Param&, size_t) {});   // dimensions before allocating the factors
    o.adapter.attach(t, o.layers);
  }
  if (o.steps || !o.resume.empty() || !o.save.empty()) opt.init(t, o.layers, o.stepInBackward(), o.lora());
  else {   // validation or weight export only, including when AdamW would not fit
    forEachParam(t, [&](const string& name, Param& p, size_t n) {
      allocParamFrozen(p, name, n);
      if (o.random) t.params.add(p);
    });
    forEachLora(t, [](BlockLinear&, Lora& l) {
      allocParamFrozen(l.a, "lora_A", l.a.n);
      allocParamFrozen(l.b, "lora_B", l.b.n);
    });
  }
  std::ostringstream settings;
  settings << o.model << " layers=" << o.layers << " fasta=" << data.fingerprint << " seed=" << o.seed
           << " batch=" << o.batch << " accumulate=" << o.accumulate << " limit=" << o.limit
           << " warmup=" << o.warmup << " bf16=" << BF16 << std::hexfloat << " mask=" << o.rate
           << " lr=" << o.lr << " wd=" << o.decay << " clip=" << o.clip;
  string base;
  if (o.lora()) {
    Weights original(t, buffers);
    original.load(o.weights);
    prepareAngles(t, o, buffers);
    base = original.fingerprint();
    settings << " lora=" << o.adapter.spec(o.layers);
  }
  Weights checkpoint(t, buffers, &opt, settings.str(), base);
  if (!o.resume.empty()) checkpoint.load(o.resume);
  else if (o.lora()) {
    if (o.adapter.input.empty()) initializeLora(t, o.seed);
    else Weights(t, buffers, nullptr, "", base).load(o.adapter.input + "/adapter_model.safetensors");
  } else if (!o.weights.empty()) Weights(t, buffers).load(o.weights);
  else initialize(t, o.seed);
  if (!o.lora()) prepareAngles(t, o, buffers);
  if (o.steps) cacheFrozen(t, o.lora() ? t.cfg.layers : t.cfg.layers - o.layers);
  GK(cudaStreamSynchronize(STREAM));
  printf("%s  %s  %zu sequences  %zu trainable parameters  %d/%d blocks  step %ld  setup %.3f s\n",
         o.model.c_str(), BF16 ? "bf16" : "fp32", data.tokens.size(), o.steps ? t.params.count() : 0,
         o.steps ? o.layers : 0, t.cfg.layers, opt.step, seconds() - start);
  if (o.lora()) {
    const auto& a = o.adapter;
    printf("LoRA  rank %d  alpha %g  dropout %g  targets %s\n", a.rank, a.alpha, a.dropout, a.tags().c_str());
  }
  if (val) evaluate(t, *val, o, opt.step);

  size_t batches = (data.tokens.size() + o.batch - 1) / o.batch;
  size_t stepsPerEpoch = (batches + o.accumulate - 1) / o.accumulate;
  std::unique_ptr<Batches> order;
  size_t total = 0;
  double elapsed = 0;
  for (int i = 0; i < o.steps; ++i) {
    double before = seconds();
    size_t epoch = opt.step / stepsPerEpoch, at = opt.step % stepsPerEpoch * o.accumulate;
    if (!order || !at) order = std::make_unique<Batches>(data, o.batch, o.limit, o.seed + epoch);
    std::vector<Batch> step;
    int targets = 0, residues = 0;
    for (size_t j = at; j < std::min(batches, at + o.accumulate); ++j) {
      auto& b = step.emplace_back(data, *order, order->starts[j], o.batch, o.limit,
                                  o.seed + epoch * data.tokens.size(), o.rate, t.cfg.tied);
      targets += (int)b.target.size();
      residues += b.residues;
    }
    // Normalize every microbatch by the whole step's target count, also at a short epoch end.
    opt.lr = opt.step < o.warmup ? o.lr * (opt.step + 1) / o.warmup : o.lr;
    opt.begin();
    double loss = 0;
    for (size_t j = 0; j < step.size(); ++j) {
      if (o.lora()) t.cfg.loraSeed = dropMix(dropMix(o.seed) ^ (epoch * batches + at + j)) | 1ULL;
      loss += pass(t, step[j], targets, opt.first, o.remat, true, opt.inBackward ? &opt : nullptr);
    }
    opt.finish();
    require(std::isfinite(opt.lastNorm), "nonfinite gradient norm");
    GK(cudaStreamSynchronize(STREAM));
    double dt = seconds() - before;
    elapsed += dt; total += residues;
    if (!i || opt.step % o.log == 0 || i + 1 == o.steps)
      printf("step %ld  residues %d  targets %d  loss %.9g  grad %.7g  lr %.7g  %.3f ms\n",
             opt.step, residues, targets, loss, opt.lastNorm, opt.lr, dt * 1000);
    if (val && (i + 1 == o.steps || (o.eval && opt.step % o.eval == 0))) evaluate(t, *val, o, opt.step);
    if (o.every && opt.step % o.every == 0 && i + 1 < o.steps) checkpoint.save(o.save);
  }
  if (total) printf("trained %zu residues in %.3f s, %.0f residues/s, arena %.0f MiB\n",
                    total, elapsed, total / elapsed, ARENA.high / 1048576.);
  if (!o.save.empty()) checkpoint.save(o.save);
  if (!o.adapter.out.empty()) o.adapter.write(t, Weights(t, buffers, nullptr, "", base));
  if (!o.out.empty()) {
    if (o.lora()) {
      setBf16(false);   // export the full-precision sum without altering the base file
      forEachLora(t, [](BlockLinear& linear, Lora& l) { l.merge(linear); });
    }
    Weights(t, buffers).save(o.out);
  }
  printf("done at step %ld in %.3f s\n", opt.step, seconds() - start);
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  try { train(Options(argc, argv)); }
  catch (const std::exception& e) { fprintf(stderr, "train-plm: %s\n", e.what()); return 1; }
  return 0;
}
