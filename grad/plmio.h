// The released Hugging Face masked-LM weights, including both sequence heads. The three
// attention projections and ESM-C's gate and up projections are contiguous slices of one
// (out, in) matrix each. No transpose or second model-sized buffer at load or save.
#pragma once
#include "plm.cuh"
#include "adam.cuh"
#include "../cpp/featurise/json.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <unistd.h>

namespace grad::plm {
namespace fs = std::filesystem;
using std::string;
using std::to_string;

inline void require(bool ok, const string& what) {
  if (!ok) throw std::runtime_error(what);
}

inline Config config(const string& model) {
  struct Size { const char* name; int C, H, F, layers; };
  static const Size sizes[] = {{"esmc-300m", 960, 15, 2560, 30}, {"esmc-600m", 1152, 18, 3072, 36},
                               {"esmc-6b", 2560, 40, 6912, 80}, {"esm2-8m", 320, 20, 1280, 6},
                               {"esm2-35m", 480, 20, 1920, 12}, {"esm2-150m", 640, 20, 2560, 30},
                               {"esm2-650m", 1280, 20, 5120, 33}, {"esm2-3b", 2560, 40, 10240, 36},
                               {"esm2-15b", 5120, 40, 20480, 48}};
  for (const Size& s : sizes) {
    if (model != s.name) continue;
    Config c;
    c.C = s.C; c.H = s.H; c.D = s.C / s.H; c.F = s.F; c.layers = s.layers;
    c.trans = true;
    if (model.compare(0, 4, "esm2") == 0) {
      c.vocab = 33; c.swiglu = c.qkNorm = false;
      c.bias = c.finalOffset = c.tied = true;
      c.embedScale = 0.88f;
    } else c.residual = 1 / sqrt(s.layers / 36.0);
    return c;
  }
  throw std::runtime_error("unknown --model=" + model);
}

__global__ void checkTensorK(const float* v, size_t n, bool variance, int* bad) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && (!isfinite(v[i]) || (variance && v[i] < 0))) atomicExch(bad, 1);
}

// One packed update per step. With --remat, no clipping and one microbatch,
// finish each block as its backward completes. The blocks then share one gradient
// buffer. Group zero holds everything else, including the shared ESM2 embedding.
struct PlmAdam : AdamW {
  struct Moments { real* m; real* v; };
  std::map<Param*, Moments> moments;
  std::vector<Param> groups;
  Params packed;
  int first = 0;
  bool inBackward = false;
  void init(Tower& t, int layers, bool perBlock, bool lora);
  void begin() {
    if (!inBackward) { packed.zeroGrad(); return; }
    beginStep(packed);
    beginNorm();
    clear(0);
  }
  void clear(int i) { GK(cudaMemsetAsync(groups[i].g, 0, groups[i].n * sizeof(real), STREAM)); }
  void finishGroup(int i) {
    addNorm(packed, i, i + 1);
    apply(packed, i, i + 1, 1.f);
  }
  void finish() {
    if (inBackward) {
      finishGroup(0);
      lastNorm = readNorm();
    } else {
      if (!clip) lastNorm = gradNorm(packed);
      update(packed);
    }
  }
};

// ESM2 snapshots may carry rounded rotary frequencies. Keep them verbatim,
// as well as the frozen contact regression when present.
struct Esm2Buffers {
  std::vector<float> frequency, contact, bias;
};

// Bind a compact restart to the contents of the base, independent of path and
// sharding. The position is in named-tensor order. Only one word comes back to the host.
__global__ void plmFingerprintK(const float* x, size_t n, size_t offset, unsigned long long* out) {
  unsigned long long v = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x)
    v ^= dropMix(dropMix(offset + i) ^ __float_as_uint(x[i]));
  for (int d = 16; d; d >>= 1) v ^= __shfl_xor_sync(~0u, v, d);
  if (!(threadIdx.x & 31)) atomicXor(out, v);
}

struct Weights {
  struct Slice {
    float* data;
    int rows, cols;
    std::vector<float>* host = nullptr;
    size_t size() const { return (size_t)rows * (cols ? cols : 1); }
  };
  std::map<string, Slice> byName;
  bool esm2;
  PlmAdam* opt;
  string settings, base;

  Weights(Tower& t, Esm2Buffers& buffers, PlmAdam* adam = nullptr, const string& settings = "", const string& base = "")
      : esm2(t.cfg.tied && base.empty()), opt(adam), settings(settings), base(base) {
    auto add = [&](const string& key, Param& p, int rows, int cols = 0, int part = 0) {
      size_t n = (size_t)rows * (cols ? cols : 1), off = part * n;
      require(off + n <= p.n, "wrong parameter size for " + key);
      byName[key] = {p.w + off, rows, cols};
      if (opt && p.g) {
        auto mm = opt->moments.at(&p);
        byName["adam.m." + key] = {mm.m + off, rows, cols};
        byName["adam.v." + key] = {mm.v + off, rows, cols};
      }
    };
    if (!base.empty()) {   // PEFT names, separate matrices even for the packed projections
      forEachLora(t, [&](BlockLinear& linear, Lora& l) {
        for (int i = 0; i < l.count; ++i) {
          string key = "base_model.model." + l.names[i];
          add(key + ".lora_A.weight", l.a, l.rank, linear.K, i);
          add(key + ".lora_B.weight", l.b, l.width, l.rank, i);
        }
      });
      return;
    }
    auto ln = [&](const string& name, LayerNorm& l) {
      add(name + ".weight", l.g, l.C);
      if (l.b.w) add(name + ".bias", l.b, l.C);
    };
    auto lin = [&](const string& name, Linear& l, int parts = 1, int part = 0) {
      add(name + ".weight", l.w, l.N / parts, l.K, part);
      if (l.hasBias) add(name + ".bias", l.b, l.N / parts, 0, part);
    };
    add(esm2 ? "esm.embeddings.word_embeddings.weight" : "esmc.embed_tokens.weight",
        t.embed, t.cfg.vocab, t.cfg.C);
    for (int i = 0; i < t.cfg.layers; ++i) {
      Block& b = t.blocks[i];
      string a = (esm2 ? "esm.encoder.layer." : "esmc.layers.") + to_string(i) + ".";
      ln(a + (esm2 ? "attention.LayerNorm" : "input_layernorm"), b.ln1);
      lin(a + (esm2 ? "attention.self.query" : "self_attn.q_proj"), b.qkv, 3, 0);
      lin(a + (esm2 ? "attention.self.key" : "self_attn.k_proj"), b.qkv, 3, 1);
      lin(a + (esm2 ? "attention.self.value" : "self_attn.v_proj"), b.qkv, 3, 2);
      lin(a + (esm2 ? "attention.output.dense" : "self_attn.o_proj"), b.out);
      ln(a + (esm2 ? "LayerNorm" : "post_attention_layernorm"), b.ln2);
      if (esm2) {
        lin(a + "intermediate.dense", b.fc1);
        lin(a + "output.dense", b.fc2);
      } else {
        ln(a + "self_attn.q_norm", b.qn);
        ln(a + "self_attn.k_norm", b.kn);
        lin(a + "mlp.gate_proj", b.fc1, 2, 0);
        lin(a + "mlp.up_proj", b.fc1, 2, 1);
        lin(a + "mlp.down_proj", b.fc2);
      }
    }
    ln(esm2 ? "esm.encoder.emb_layer_norm_after" : "esmc.norm", t.final);
    lin("lm_head.dense", t.head.dense);
    ln("lm_head.layer_norm", t.head.ln);
    if (esm2) {
      add("lm_head.bias", t.head.out.b, t.cfg.vocab);
      byName["esm.rotary_emb.inv_freq"] = {nullptr, t.cfg.D / 2, 0, &buffers.frequency};
      byName["esm.contact_head.regression.weight"] = {nullptr, 1, t.cfg.layers * t.cfg.H, &buffers.contact};
      byName["esm.contact_head.regression.bias"] = {nullptr, 1, 0, &buffers.bias};
    } else lin("lm_head.decoder", t.head.out);
  }

  string fingerprint() const {
    Scratch scratch;
    auto* digest = reinterpret_cast<unsigned long long*>(ARENA.zeros(2));
    size_t offset = 0;
    unsigned long long host = 0, device;
    for (auto& [name, s] : byName) {
      if (s.host) {
        for (float x : *s.host) {
          unsigned bits; memcpy(&bits, &x, sizeof(bits));
          host ^= dropMix(dropMix(offset++) ^ bits);
        }
      } else {
        plmFingerprintK<<<std::min<size_t>(1024, blocks(s.size())), 256, 0, STREAM>>>(s.data, s.size(), offset, digest);
        offset += s.size();
      }
    }
    GK(cudaMemcpy(&device, digest, sizeof(device), cudaMemcpyDeviceToHost));
    return to_string(host ^ device);
  }

  void check() const {
    Scratch scratch;
    int* bad = (int*)ARENA.zeros(1);
    for (const auto& [name, s] : byName) if (!s.host)
      checkTensorK<<<blocks(s.size()), 256, 0, STREAM>>>(s.data, s.size(), name.compare(0, 7, "adam.v.") == 0, bad);
    int flag;
    GK(cudaMemcpy(&flag, bad, sizeof(flag), cudaMemcpyDeviceToHost));
    require(!flag, "nonfinite weights or invalid Adam moments");
  }

  static lf::Json json(std::ifstream& in, uint64_t n, const string& path) {
    require(n && n <= (16 << 20), "invalid JSON size in " + path);
    string bytes(n, ' ');
    require(bool(in.read(bytes.data(), n)), "truncated header in " + path);
    auto v = lf::JsonReader(bytes, true).parse();
    require(v.isObject(), "invalid JSON object in " + path);
    return v;
  }
  static lf::Json header(std::ifstream& in, const string& file) {
    require(bool(in), "cannot read " + file);
    std::streamoff end = in.tellg();
    in.seekg(0);
    uint64_t length;
    require(end >= 8 && in.read((char*)&length, 8) && length <= (uint64_t)end - 8, "bad safetensors file " + file);
    return json(in, length, file);
  }
  static const lf::Json& field(const lf::Json& v, const string& key) {
    const auto* x = v.get(key);
    require(x, "missing " + key);
    return *x;
  }
  // Shapes alone cannot distinguish different head counts or token-dropout rules.
  static void checkConfig(const string& path, const Config& c) {
    string file = path + "/config.json";
    if (!fs::is_directory(path) || !fs::exists(file)) return;
    std::ifstream in(file, std::ios::ate);
    require(bool(in), "cannot read " + file);
    auto size = in.tellg();
    in.seekg(0);
    auto cfg = json(in, size, file);
    auto check = [&](const string& key, bool ok) { require(ok, file + ": " + key + " differs from --model"); };
    auto number = [&](const string& key, double expected) {
      if (auto* v = cfg.get(key); !lf::Json::absent(v)) check(key, v->isNumber() && v->n == expected);
    };
    auto flag = [&](const string& key, bool expected) {
      if (auto* v = cfg.get(key); !lf::Json::absent(v)) check(key, v->kind == lf::Json::Bool && v->b == expected);
    };
    if (auto* v = cfg.get("model_type"); !lf::Json::absent(v)) check("model_type", v->s == (c.tied ? "esm" : "esmc"));
    number("hidden_size", c.C); number("intermediate_size", c.F); number("num_hidden_layers", c.layers);
    number("num_attention_heads", c.H); number("num_key_value_heads", c.H); number("head_dim", c.D);
    number("vocab_size", c.vocab); number("mask_token_id", 32); number("pad_token_id", 1);
    number("layer_norm_eps", 1e-5); number("rope_theta", c.ropeBase);
    if (auto* rope = cfg.get("rope_parameters"); !lf::Json::absent(rope)) {
      check("rope_parameters", rope->isObject());
      if (auto* v = rope->get("rope_theta"); !lf::Json::absent(v)) check("rope_theta", v->isNumber() && v->n == c.ropeBase);
      if (auto* v = rope->get("rope_type"); !lf::Json::absent(v)) check("rope_type", v->s == "default");
    }
    flag("tie_word_embeddings", c.tied);
    if (c.tied) {
      flag("token_dropout", true);
      if (auto* v = cfg.get("position_embedding_type"); !lf::Json::absent(v)) check("position_embedding_type", v->s == "rotary");
    }
  }
  static constexpr size_t chunk = 1 << 21;   // float32 elements
  void load(const string& path) {
    std::set<string> files, seen;
    std::map<string, string> shards;
    if (fs::is_directory(path)) {
      string file = path + "/model.safetensors", index = file + ".index.json";
      if (fs::exists(file)) files.insert(file);
      else {
        std::ifstream in(index, std::ios::ate);
        require(bool(in), "expected model.safetensors or its shard index in " + path);
        auto length = in.tellg();
        in.seekg(0);
        auto obj = json(in, length, index);
        const auto& map = field(obj, "weight_map");
        require(map.isObject() && !map.o.empty(), "invalid weight_map in " + index);
        for (const auto& [name, v] : map.o) {
          require(v.isString() && fs::path(v.s).filename() == v.s && fs::path(v.s).extension() == ".safetensors",
                  "invalid shard filename in " + index);
          shards[name] = path + "/" + v.s;
          files.insert(shards[name]);
        }
      }
    } else files.insert(path);
    std::vector<float> buf(chunk);
    for (const auto& file : files) {
      std::ifstream in(file, std::ios::binary | std::ios::ate);
      std::streamoff end = in.tellg();
      auto header = Weights::header(in, file);
      if (!base.empty()) {
        auto* meta = header.get("__metadata__");
        auto* fp = meta ? meta->get("base_fingerprint") : nullptr;
        if (opt || fp) require(fp && fp->s == base, "LoRA base weights differ");
      }
      uint64_t start = in.tellg(), bytes = end - start;
      if (opt) {
        const auto& meta = field(header, "__metadata__");
        require(field(meta, "settings").s == settings, "checkpoint model, data or training settings differ");
        string step = field(meta, "step").s;
        require(!step.empty() && step.size() <= 12 && step.find_first_not_of("0123456789") == string::npos, "invalid step");
        opt->step = std::stol(step);
      }
      std::vector<std::pair<size_t, size_t>> ranges;
      for (const auto& [name, v] : header.o) {
        if (name == "__metadata__") continue;
        const auto& offsets = field(v, "data_offsets");
        require(offsets.isArray() && offsets.a.size() == 2, "invalid offsets for " + name);
        for (const auto& x : offsets.a)
          require(x.isNumber() && x.n >= 0 && x.n <= bytes && x.n == floor(x.n), "invalid offset for " + name);
        size_t lo = offsets.a[0].n, hi = offsets.a[1].n;
        require(hi >= lo && seen.insert(name).second, "invalid or duplicate tensor " + name);
        require(shards.empty() || (shards.count(name) && shards.at(name) == file), "wrong shard for " + name);
        ranges.emplace_back(lo, hi);
        if (esm2 && !opt && (name == "esm.embeddings.position_ids" ||
                            name == "esm.embeddings.position_embeddings.weight")) continue;
        // Older ESM2 files repeat the same frequency vector in every block.
        bool rotary = esm2 && (name == "esm.rotary_embeddings.inv_freq" || name == "esm.rotary_emb.inv_freq" ||
                               name.find(".attention.self.rotary_embeddings.inv_freq") != string::npos);
        string key = rotary ? "esm.rotary_emb.inv_freq" : name;
        require(byName.count(key), "unexpected tensor " + name);
        const auto& s = byName.at(key);
        const auto& shape = field(v, "shape");
        require(field(v, "dtype").s == "F32" && shape.isArray() && shape.a.size() == (s.cols ? 2 : 1) &&
                shape.a[0].n == s.rows && (!s.cols || shape.a[1].n == s.cols) && hi - lo == s.size() * sizeof(float),
                "wrong shape or dtype (expected F32) for " + name);
        in.seekg(start + lo);
        if (s.host) {
          std::vector<float> h(s.size());
          require(bool(in.read((char*)h.data(), hi - lo)), "truncated tensor " + name);
          for (float v : h) require(std::isfinite(v) && (!rotary || v > 0), "invalid values in " + name);
          require(s.host->empty() || *s.host == h, "different rotary frequencies across layers");
          *s.host = std::move(h);
          continue;
        }
        for (size_t i = 0; i < s.size(); i += chunk) {
          size_t n = std::min(chunk, s.size() - i) * sizeof(float);
          require(bool(in.read((char*)buf.data(), n)), "truncated tensor " + name);
          GK(cudaMemcpy(s.data + i, buf.data(), n, cudaMemcpyHostToDevice));
        }
      }
      std::sort(ranges.begin(), ranges.end());
      size_t at = 0;
      for (auto [a, b] : ranges) {
        require(a == at, "gap or overlap in " + file);
        at = b;
      }
      require(at == bytes, "unclaimed data in " + file);
    }
    require(shards.empty() || shards.size() == seen.size(), "incomplete safetensors shard index");
    for (const auto& [name, s] : byName) require(s.host || seen.count(name), "missing tensor " + name);
    require(seen.count("esm.contact_head.regression.weight") == seen.count("esm.contact_head.regression.bias"),
            "incomplete ESM2 contact head");
    check();
  }

  void save(const string& path) const {
    check();
    string h = "{\"__metadata__\":{\"format\":\"pt\"";
    if (!base.empty()) h += ",\"base_fingerprint\":\"" + base + "\"";
    if (opt) h += ",\"settings\":\"" + settings + "\",\"step\":\"" + to_string(opt->step) + "\"";
    h += "}";
    size_t offset = 0;
    for (const auto& [name, s] : byName) {
      if (s.host && s.host->empty()) continue;
      size_t end = offset + s.size() * sizeof(float);
      h += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[" + to_string(s.rows) +
           (s.cols ? "," + to_string(s.cols) : "") + "],\"data_offsets\":[" + to_string(offset) + "," + to_string(end) + "]}";
      offset = end;
    }
    h += "}";
    h.append((8 - h.size() % 8) % 8, ' ');
    uint64_t length = h.size();
    std::vector<float> buf(chunk);
    string tmp = path + ".tmp.XXXXXX";
    int fd = mkstemp(tmp.data());
    require(fd >= 0, "cannot create " + path);
    FILE* out = fdopen(fd, "wb");
    try {
      require(out && fwrite(&length, 8, 1, out) == 1 && fwrite(h.data(), 1, length, out) == length, "cannot write " + tmp);
      for (const auto& [name, s] : byName) {
        if (s.host) {
          if (!s.host->empty()) require(fwrite(s.host->data(), sizeof(float), s.size(), out) == s.size(), "cannot write " + tmp);
          continue;
        }
        for (size_t i = 0; i < s.size(); i += chunk) {
          size_t n = std::min(chunk, s.size() - i) * sizeof(float);
          GK(cudaMemcpy(buf.data(), s.data + i, n, cudaMemcpyDeviceToHost));
          require(fwrite(buf.data(), 1, n, out) == n, "cannot write " + tmp);
        }
      }
      int err = fclose(out);
      out = nullptr; fd = -1;
      require(!err && !rename(tmp.c_str(), path.c_str()), "cannot finish " + path);
    } catch (...) {
      if (out) fclose(out); else if (fd >= 0) close(fd);
      unlink(tmp.c_str());
      throw;
    }
  }
};
}  // namespace grad::plm
