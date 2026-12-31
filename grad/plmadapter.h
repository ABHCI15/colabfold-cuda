// The train-plm LoRA options and PEFT adapter directory. Keep the base weights
// separate from both the adapter and its restart.
#pragma once
#ifndef GRAD_PLM_ADAPTER_HOST_TEST
#include "plmio.h"
#endif
#include <cfloat>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace grad::plm {

// A slot in a packed projection. PEFT names the individual linears, even when
// they have the same suffix (ESM2's attention.output.dense and output.dense).
struct Target {
  const char *tag, *esmc, *esm2;
  BlockLinear Block::*linear;
  int part, parts;
};
inline constexpr Target targets[] = {
  {"q", "self_attn.q_proj", "attention.self.query", &Block::qkv, 0, 3},
  {"k", "self_attn.k_proj", "attention.self.key", &Block::qkv, 1, 3},
  {"v", "self_attn.v_proj", "attention.self.value", &Block::qkv, 2, 3},
  {"o", "self_attn.o_proj", "attention.output.dense", &Block::out, 0, 1},
  {"gate", "mlp.gate_proj", nullptr, &Block::fc1, 0, 2},
  {"up", "mlp.up_proj", "intermediate.dense", &Block::fc1, 1, 2},
  {"down", "mlp.down_proj", "output.dense", &Block::fc2, 0, 1}
};
inline string module(const Config& c, int i, const Target& t) {
  return (c.tied ? "esm.encoder.layer." : "esmc.layers.") + to_string(i) + "." + (c.tied ? t.esm2 : t.esmc);
}

struct Adapter {
  int rank = -1;
  float alpha = -1, dropout = -1;
  string input, out, list;
  std::set<string> selected;

  // Canonical order also makes --lora-targets=v,q and q,v interchangeable on resume.
  string tags() const {
    string names;
    for (const auto& tag : selected) names += (names.empty() ? "" : ",") + tag;
    return names;
  }
  string spec(int layers) const {
    std::ostringstream s;
    s << std::setprecision(9) << layers << ' ' << rank << ' ' << alpha << ' ' << dropout << ' ' << tags();
    return s.str();
  }

  // The restart is self-contained apart from the base. Recover the adapter shape before
  // allocating any tensors. The full settings string is checked again in Weights::load.
  void restore(const string& path, int& layers) {
    require(input.empty(), "give one of --adapter or --resume");
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto header = Weights::header(in, path);
    const auto& meta = Weights::field(header, "__metadata__");
    const string& settings = Weights::field(meta, "settings").s;
    auto at = settings.rfind(" lora=");
    require(at != string::npos, "use --weights with --resume only for a LoRA restart");
    std::istringstream spec(settings.substr(at + 6));
    int n, r;
    float a, p;
    string tags, extra;
    require(bool(spec >> n >> r >> a >> p >> tags) && !(spec >> extra) &&
            n > 0 && r > 0 && std::isfinite(a) && a > 0 && std::isfinite(p) && p >= 0 && p < 1,
            "invalid LoRA restart settings");
    if (layers < 0) layers = n;
    if (rank < 0) rank = r;
    if (alpha < 0) alpha = a;
    if (dropout < 0) dropout = p;
    if (list.empty()) list = tags;
  }

  void read(const Config& c, int& layers) {
    string file = input + "/adapter_config.json";
    std::ifstream in(file, std::ios::ate);
    require(bool(in), "cannot read " + file);
    auto size = in.tellg(); in.seekg(0);
    auto cfg = Weights::json(in, size, file);
    auto field = [&](const string& k) -> const lf::Json& { return Weights::field(cfg, k); };
    require(field("peft_type").s == "LORA", "expected a PEFT LoRA adapter");
    if (auto* b = cfg.get("bias"); !lf::Json::absent(b)) require(b->s == "none", "LoRA bias is unsupported");
    for (const char* k : {"use_rslora", "use_dora", "use_qalora", "fan_in_fan_out", "lora_bias", "use_bdlora",
                          "rank_pattern", "alpha_pattern", "exclude_modules", "modules_to_save", "layer_replication",
                          "target_parameters", "trainable_token_indices", "alora_invocation_tokens", "arrow_config",
                          "megatron_config", "monteclora_config", "velora_config", "kasa_config"}) {
      auto* v = cfg.get(k);
      require(lf::Json::absent(v) || (v->kind == lf::Json::Bool && !v->b) || (v->isArray() && v->a.empty()) ||
              (v->isObject() && v->o.empty()), "unsupported LoRA setting " + string(k));
    }
    auto& r = field("r");
    require(r.isNumber() && r.n >= 1 && r.n <= c.C && std::floor(r.n) == r.n, "invalid adapter rank");
    rank = (int)r.n;
    const auto& a = field("lora_alpha");
    require(a.isNumber() && std::isfinite(a.n) && a.n > 0.0 && a.n <= (double)FLT_MAX,
            "invalid adapter alpha");
    float av = (float)a.n;
    require(std::isfinite(av) && av > 0, "invalid adapter alpha");
    alpha = av;
    if (auto* p = cfg.get("lora_dropout"); !lf::Json::absent(p)) {
      require(p->isNumber() && std::isfinite(p->n) && p->n >= 0.0 && p->n < 1.0,
              "invalid adapter dropout");
      float pv = (float)p->n;
      require(pv >= 0 && pv < 1, "invalid adapter dropout");
      dropout = pv;
    }
    const auto& mods = field("target_modules");
    require(mods.isArray() && !mods.a.empty(), "expected a list of LoRA target modules");
    std::set<string> names;
    for (const auto& s : mods.a) {
      require(s.isString() && !s.s.empty() && names.insert(s.s).second, "invalid LoRA target module");
    }
    std::set<int> only;
    bool filterLayers = false;
    auto layer = [&](const lf::Json& x) {
      require(x.isNumber() && x.n >= 0 && x.n < c.layers && x.n == std::floor(x.n), "invalid adapter layer");
      only.insert((int)x.n);
    };
    if (auto* ls = cfg.get("layers_to_transform"); !lf::Json::absent(ls)) {
      filterLayers = true;
      if (ls->isArray()) {
        require(!ls->a.empty(), "invalid adapter layer");
        for (auto& x : ls->a) layer(x);
      } else layer(*ls);
    }
    std::set<string> found;
    int first = c.layers;
    for (int i = 0; i < c.layers; ++i) {
      std::set<string> row;
      if (!filterLayers || only.count(i)) {
        for (auto& t : targets) {
          if (c.tied && !t.esm2) continue;
          string key = module(c, i, t);
          for (;;) {
            if (names.count(key)) { row.insert(t.tag); found.insert(key); }
            auto dot = key.find('.');
            if (dot == string::npos) break;
            key.erase(0, dot + 1);
          }
        }
      }
      if (row.empty() && first == c.layers) continue;
      if (first == c.layers) { first = i; selected = row; }
      require(row == selected, "LoRA needs the same targets in each of the last N blocks");
    }
    require(!selected.empty() && found == names, "unsupported LoRA target module for this model");
    require(layers < 0 || layers == c.layers - first, "adapter differs from --train-layers");
    layers = c.layers - first;
  }

  void configure(const Config& c, int& layers) {
    if (!input.empty()) {
      require(rank < 0 && alpha < 0 && dropout < 0 && list.empty(), "--adapter sets the LoRA options");
      read(c, layers);
    }
    if (layers < 0) layers = c.layers;
    if (rank < 0) {
      require(alpha < 0 && dropout < 0 && list.empty() && out.empty(), "give --lora-rank or --adapter");
      return;
    }
    require(rank > 0 && rank <= c.C && layers > 0 && layers <= c.layers, "invalid LoRA rank or --train-layers");
    if (alpha == -1) alpha = rank;
    if (dropout == -1) dropout = 0;
    require(alpha > 0 && std::isfinite(alpha) && alpha / rank > 0 && dropout >= 0 && dropout < 1,
            "invalid LoRA alpha or dropout");
    if (!input.empty()) return;
    if (list.empty()) list = "q,v";
    std::set<string> allowed;
    for (auto& t : targets) if (!c.tied || t.esm2) allowed.insert(t.tag);
    if (list == "all") { selected = allowed; return; }
    std::istringstream in(list);
    require(list.back() != ',', "empty --lora-targets entry");
    for (string tag; std::getline(in, tag, ','); )
      require(allowed.count(tag) && selected.insert(tag).second, "invalid --lora-targets entry " + tag);
  }

  void attach(Tower& t, int layers) const {
    for (int i = t.cfg.layers - layers; i < t.cfg.layers; ++i) {
      for (auto& p : targets) if (selected.count(p.tag)) {
        auto& linear = t.blocks[i].*p.linear;
        int parts = t.cfg.tied && p.linear == &Block::fc1 ? 1 : p.parts;
        int width = linear.N / parts;
        auto& l = linear.lora;
        l.rank = rank; l.scale = alpha / rank; l.dropout = dropout;
        if (!l.count) l.id = i * 8 + int(&p - targets);
        l.add(module(t.cfg, i, p), parts == 1 ? 0 : p.part * width, width, linear.K);
      }
    }
  }

  void write(Tower& t, const Weights& weights) const {
    // Explicit module paths avoid selecting other linears by suffix and also encode the layer selection.
    string tmp = out + ".tmp.XXXXXX";
    require(mkdtemp(tmp.data()), "cannot create adapter directory for " + out);
    try {
      weights.save(tmp + "/adapter_model.safetensors");
      std::ofstream cfg(tmp + "/adapter_config.json");
      cfg << std::setprecision(9) << "{\n  \"peft_type\": \"LORA\",\n  \"bias\": \"none\",\n  \"r\": " << rank
          << ",\n  \"lora_alpha\": " << alpha << ",\n  \"lora_dropout\": " << dropout
          << ",\n  \"inference_mode\": true,\n  \"target_modules\": [";
      bool first = true;
      forEachLora(t, [&](BlockLinear&, Lora& l) {
        for (const auto& name : l.names) {
          cfg << (first ? "\n" : ",\n") << "    \"" << name << "\"";
          first = false;
        }
      });
      cfg << "\n  ]\n}\n";
      cfg.close();
      require(bool(cfg) && !rename(tmp.c_str(), out.c_str()), "cannot finish " + out);
    } catch (...) {
      fs::remove_all(tmp);
      throw;
    }
  }
};

}  // namespace grad::plm
