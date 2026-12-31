// Standalone pure-CPU regression test for grad/plmadapter.h Adapter::read() handling
// of explicit empty "layers_to_transform": [] vs absent/null/non-empty layer filters.
//
// Compile & run (no CUDA toolkit required):
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -Igrad grad/plmadapter_empty_layers_test.cpp -o /tmp/plmadapter_empty_layers_test && /tmp/plmadapter_empty_layers_test

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

// Minimal host-only stubs matching cpp/featurise/json.h and grad/plmio.h surface used by grad/plmadapter.h.
namespace lf {

struct Json {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;

  bool isNull() const { return kind == Null; }
  bool isNumber() const { return kind == Number; }
  bool isString() const { return kind == String; }
  bool isArray() const { return kind == Array; }
  bool isObject() const { return kind == Object; }
  static bool absent(const Json* v) { return !v || v->kind == Null; }
  const Json* get(const std::string& k) const {
    if (kind != Object) return nullptr;
    auto it = o.find(k);
    return it == o.end() ? nullptr : &it->second;
  }
};

struct JsonReader {
  const std::string& s;
  size_t i = 0;
  explicit JsonReader(const std::string& text, bool = true) : s(text) {}

  void ws() {
    while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
  }
  std::string parseString() {
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("expected string");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i;
        if (i >= s.size()) throw std::runtime_error("unterminated escape");
        out += s[i++];
      } else {
        out += s[i++];
      }
    }
    if (i >= s.size() || s[i] != '"') throw std::runtime_error("unterminated string");
    ++i;
    return out;
  }
  Json parseValue() {
    ws();
    if (i >= s.size()) throw std::runtime_error("unexpected end of JSON");
    Json v;
    char c = s[i];
    if (c == '{') {
      v.kind = Json::Object;
      ++i;
      ws();
      if (i < s.size() && s[i] == '}') { ++i; return v; }
      for (;;) {
        ws();
        std::string k = parseString();
        ws();
        if (i >= s.size() || s[i] != ':') throw std::runtime_error("expected ':'");
        ++i;
        v.o[k] = parseValue();
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i >= s.size() || s[i] != '}') throw std::runtime_error("expected '}'");
        ++i;
        return v;
      }
    }
    if (c == '[') {
      v.kind = Json::Array;
      ++i;
      ws();
      if (i < s.size() && s[i] == ']') { ++i; return v; }
      for (;;) {
        v.a.push_back(parseValue());
        ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i >= s.size() || s[i] != ']') throw std::runtime_error("expected ']'");
        ++i;
        return v;
      }
    }
    if (c == '"') { v.kind = Json::String; v.s = parseString(); return v; }
    if (s.compare(i, 4, "true") == 0) { v.kind = Json::Bool; v.b = true; i += 4; return v; }
    if (s.compare(i, 5, "false") == 0) { v.kind = Json::Bool; v.b = false; i += 5; return v; }
    if (s.compare(i, 4, "null") == 0) { v.kind = Json::Null; i += 4; return v; }
    char* end = nullptr;
    v.kind = Json::Number;
    v.n = std::strtod(s.c_str() + i, &end);
    if (end == s.c_str() + i || !std::isfinite(v.n)) throw std::runtime_error("invalid JSON number");
    i = (size_t)(end - s.c_str());
    return v;
  }
  Json parse() {
    Json v = parseValue();
    ws();
    if (i != s.size()) throw std::runtime_error("trailing JSON tokens");
    return v;
  }
};

}  // namespace lf

namespace grad::plm {

namespace fs = std::filesystem;
using std::string;
using std::to_string;

inline void require(bool ok, const string& what) {
  if (!ok) throw std::runtime_error(what);
}

struct Config {
  int C = 320, H = 20, D = 16, F = 1280, layers = 6, vocab = 33;
  bool tied = true;
};

struct Lora {
  int rank = 0, width = 0, count = 0;
  float scale = 1, dropout = 0;
  unsigned id = 0;
  std::vector<string> names;
  void add(const string& name, int, int, int) { ++count; names.push_back(name); }
};

struct BlockLinear {
  int K = 0, N = 0;
  Lora lora;
};

struct Block {
  BlockLinear qkv, out, fc1, fc2;
};

struct Tower {
  Config cfg;
  std::vector<Block> blocks;
};

template <class F>
inline void forEachLora(Tower& t, F f) {
  for (auto& b : t.blocks)
    for (auto* l : {&b.qkv, &b.out, &b.fc1, &b.fc2})
      if (l->lora.count) f(*l, l->lora);
}

struct Weights {
  static lf::Json json(std::ifstream& in, uint64_t n, const string& path) {
    require(n && n <= (16 << 20), "invalid JSON size in " + path);
    string bytes(n, ' ');
    require(bool(in.read(bytes.data(), (std::streamsize)n)), "truncated header in " + path);
    auto v = lf::JsonReader(bytes, true).parse();
    require(v.isObject(), "invalid JSON object in " + path);
    return v;
  }
  static lf::Json header(std::ifstream&, const string&) { return lf::Json{}; }
  static const lf::Json& field(const lf::Json& v, const string& key) {
    const auto* x = v.get(key);
    require(x != nullptr, "missing " + key);
    return *x;
  }
  void save(const string&) const {}
};

}  // namespace grad::plm

#define GRAD_PLM_ADAPTER_HOST_TEST 1
#include "plmadapter.h"

namespace {

int gFails = 0;

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++gFails;
  }
}

void writeAdapterConfig(const std::filesystem::path& dir, const std::string& jsonText) {
  std::filesystem::create_directories(dir);
  std::ofstream out(dir / "adapter_config.json", std::ios::binary);
  out << jsonText;
}

void expectReject(const std::filesystem::path& dir, const grad::plm::Config& cfg, int initLayers,
                  const std::string& jsonText, const std::string& label, const std::string& expectedSubstr) {
  writeAdapterConfig(dir, jsonText);
  grad::plm::Adapter a;
  a.input = dir.string();
  int layers = initLayers;
  bool threw = false;
  std::string got;
  try {
    a.read(cfg, layers);
  } catch (const std::runtime_error& e) {
    threw = true;
    got = e.what();
  }
  check(threw, label + ": expected rejection, but read() succeeded with layers=" + std::to_string(layers));
  if (threw && !expectedSubstr.empty()) {
    check(got.find(expectedSubstr) != std::string::npos,
          label + ": expected error containing \"" + expectedSubstr + "\", got \"" + got + "\"");
  }
}

void expectAccept(const std::filesystem::path& dir, const grad::plm::Config& cfg, int initLayers,
                  const std::string& jsonText, int wantLayers, const std::set<std::string>& wantSelected,
                  const std::string& label) {
  writeAdapterConfig(dir, jsonText);
  grad::plm::Adapter a;
  a.input = dir.string();
  int layers = initLayers;
  try {
    a.read(cfg, layers);
  } catch (const std::exception& e) {
    check(false, label + ": unexpected exception: " + e.what());
    return;
  }
  check(layers == wantLayers,
        label + ": expected layers=" + std::to_string(wantLayers) + ", got " + std::to_string(layers));
  check(a.selected == wantSelected, label + ": selected target set mismatch");
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  fs::path root = fs::temp_directory_path() / ("lf_plmadapter_empty_layers_test_" + std::to_string((long)getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);

  grad::plm::Config esm2;
  esm2.C = 320;
  esm2.layers = 6;
  esm2.tied = true;

  grad::plm::Config esmc;
  esmc.C = 960;
  esmc.layers = 8;
  esmc.tied = false;

  // 1. Explicit empty layers_to_transform MUST be rejected (not silently treated as all layers).
  expectReject(root / "empty_esm2", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query","value"],"layers_to_transform":[]})",
               "explicit_empty_esm2", "invalid adapter layer");
  expectReject(root / "empty_esm2_with_layers", esm2, 2,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query"],"layers_to_transform":[]})",
               "explicit_empty_with_train_layers", "invalid adapter layer");
  expectReject(root / "empty_esmc", esmc, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["q_proj"],"layers_to_transform":[]})",
               "explicit_empty_esmc", "invalid adapter layer");

  // 2. Absent or null layers_to_transform still means all layers.
  expectAccept(root / "absent", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query","value"]})",
               6, {"q", "v"}, "absent_all_layers");
  expectAccept(root / "null_val", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query","value"],"layers_to_transform":null})",
               6, {"q", "v"}, "null_all_layers");

  // 3. Explicit non-empty array and scalar layer index continue to work.
  expectAccept(root / "tail_array", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query","value"],"layers_to_transform":[4,5]})",
               2, {"q", "v"}, "tail_array");
  expectAccept(root / "tail_scalar", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query"],"layers_to_transform":5})",
               1, {"q"}, "tail_scalar");

  // 4. Out-of-range, non-integer, and non-contiguous layers still rejected.
  expectReject(root / "neg_layer", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query"],"layers_to_transform":[-1]})",
               "negative_layer", "invalid adapter layer");
  expectReject(root / "oob_layer", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query"],"layers_to_transform":[6]})",
               "oob_layer", "invalid adapter layer");
  expectReject(root / "frac_layer", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query"],"layers_to_transform":[1.5]})",
               "frac_layer", "invalid adapter layer");
  expectReject(root / "gap_layers", esm2, -1,
               R"({"peft_type":"LORA","r":4,"lora_alpha":8,"target_modules":["query"],"layers_to_transform":[3,5]})",
               "gap_layers", "same targets");

  fs::remove_all(root, ec);
  if (gFails != 0) {
    std::fprintf(stderr, "plmadapter_empty_layers_test: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("PASS plmadapter_empty_layers_test\n");
  return 0;
}
