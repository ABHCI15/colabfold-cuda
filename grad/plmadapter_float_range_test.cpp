// Standalone pure-CPU regression test for grad/plmadapter.h float narrowing
// range validation in Adapter::read() and finite/trailing-token validation in
// Adapter::restore().
//
// Compile & run (no CUDA toolkit required):
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -Igrad grad/plmadapter_float_range_test.cpp -o /tmp/plmadapter_float_range_test && /tmp/plmadapter_float_range_test

#include <cctype>
#include <cfloat>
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
  static lf::Json header(std::ifstream& in, const string& file) {
    require(bool(in), "cannot read " + file);
    std::streamoff end = in.tellg();
    in.seekg(0);
    uint64_t length = 0;
    require(end >= 8 && in.read((char*)&length, 8) && length <= (uint64_t)end - 8,
            "bad safetensors file " + file);
    return json(in, length, file);
  }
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

void writeCheckpoint(const std::filesystem::path& file, const std::string& settings) {
  std::filesystem::create_directories(file.parent_path());
  std::string escaped;
  for (char c : settings) {
    if (c == '\\' || c == '"') escaped += '\\';
    escaped += c;
  }
  std::string hdr = "{\"__metadata__\":{\"settings\":\"" + escaped + "\"}}";
  uint64_t len = hdr.size();
  std::ofstream out(file, std::ios::binary);
  out.write((const char*)&len, 8);
  out.write(hdr.data(), (std::streamsize)hdr.size());
}

void expectReadReject(const std::filesystem::path& dir, const grad::plm::Config& cfg,
                      const std::string& jsonText, const std::string& label,
                      const std::string& expectedSubstr) {
  writeAdapterConfig(dir, jsonText);
  grad::plm::Adapter a;
  a.input = dir.string();
  int layers = -1;
  bool threw = false;
  std::string got;
  try {
    a.read(cfg, layers);
  } catch (const std::runtime_error& e) {
    threw = true;
    got = e.what();
  }
  check(threw, label + ": expected rejection, but read() succeeded (alpha=" +
                   std::to_string(a.alpha) + ", dropout=" + std::to_string(a.dropout) + ")");
  if (threw && !expectedSubstr.empty()) {
    check(got.find(expectedSubstr) != std::string::npos,
          label + ": expected error containing \"" + expectedSubstr + "\", got \"" + got + "\"");
  }
}

void expectReadAccept(const std::filesystem::path& dir, const grad::plm::Config& cfg,
                      const std::string& jsonText, float wantAlpha, float wantDropout,
                      const std::string& label) {
  writeAdapterConfig(dir, jsonText);
  grad::plm::Adapter a;
  a.input = dir.string();
  int layers = -1;
  try {
    a.read(cfg, layers);
  } catch (const std::exception& e) {
    check(false, label + ": unexpected exception: " + e.what());
    return;
  }
  check(std::isfinite(a.alpha) && a.alpha == wantAlpha,
        label + ": alpha mismatch (got " + std::to_string(a.alpha) + ")");
  check(a.dropout == wantDropout,
        label + ": dropout mismatch (got " + std::to_string(a.dropout) + ")");
}

void expectRestoreReject(const std::filesystem::path& file, const std::string& settings,
                         const std::string& label, const std::string& expectedSubstr) {
  writeCheckpoint(file, settings);
  grad::plm::Adapter a;
  int layers = -1;
  bool threw = false;
  std::string got;
  try {
    a.restore(file.string(), layers);
  } catch (const std::runtime_error& e) {
    threw = true;
    got = e.what();
  }
  check(threw, label + ": expected restore() rejection, but succeeded (alpha=" +
                   std::to_string(a.alpha) + ", list=" + a.list + ")");
  if (threw && !expectedSubstr.empty()) {
    check(got.find(expectedSubstr) != std::string::npos,
          label + ": expected error containing \"" + expectedSubstr + "\", got \"" + got + "\"");
  }
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  fs::path root = fs::temp_directory_path() / ("lf_plmadapter_float_range_test_" + std::to_string((long)getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);

  grad::plm::Config esm2;
  esm2.C = 320;
  esm2.layers = 6;
  esm2.tied = true;

  // 1. Adapter::read: out-of-float-range lora_alpha must be rejected BEFORE casting to float
  //    (no UBSan float-cast-overflow, and must NOT convert to +inf and pass alpha > 0).
  expectReadReject(root / "alpha_1e39", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":1e39,"target_modules":["query","value"]})",
                   "alpha_1e39", "invalid adapter alpha");
  expectReadReject(root / "alpha_neg_1e39", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":-1e39,"target_modules":["query","value"]})",
                   "alpha_neg_1e39", "invalid adapter alpha");
  expectReadReject(root / "alpha_above_flt_max", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":3.5e38,"target_modules":["query","value"]})",
                   "alpha_above_flt_max", "invalid adapter alpha");
  expectReadReject(root / "alpha_underflow_zero", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":1e-300,"target_modules":["query","value"]})",
                   "alpha_underflow_zero", "invalid adapter alpha");
  expectReadReject(root / "alpha_zero", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":0,"target_modules":["query","value"]})",
                   "alpha_zero", "invalid adapter alpha");

  // 2. Adapter::read: out-of-float-range lora_dropout must be rejected BEFORE casting to float
  //    (no UBSan float-cast-overflow) and values rounding to 1.0f must be rejected.
  expectReadReject(root / "dropout_1e39", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_dropout":1e39,"target_modules":["query"]})",
                   "dropout_1e39", "invalid adapter dropout");
  expectReadReject(root / "dropout_neg_1e39", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_dropout":-1e39,"target_modules":["query"]})",
                   "dropout_neg_1e39", "invalid adapter dropout");
  expectReadReject(root / "dropout_rounds_to_1", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_dropout":0.9999999999,"target_modules":["query"]})",
                   "dropout_rounds_to_1", "invalid adapter dropout");
  expectReadReject(root / "dropout_one", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_dropout":1.0,"target_modules":["query"]})",
                   "dropout_one", "invalid adapter dropout");
  expectReadReject(root / "dropout_neg", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_dropout":-0.01,"target_modules":["query"]})",
                   "dropout_neg", "invalid adapter dropout");

  // 3. Adapter::read: valid boundary values accepted.
  expectReadAccept(root / "alpha_flt_max", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":3.4028234663852886e+38,"lora_dropout":0.05,"target_modules":["query"]})",
                   FLT_MAX, 0.05f, "alpha_flt_max");
  expectReadAccept(root / "normal_read", esm2,
                   R"({"peft_type":"LORA","r":4,"lora_alpha":8,"lora_dropout":0,"target_modules":["query","value"]})",
                   8.0f, 0.0f, "normal_read");

  // 4. Adapter::restore: non-finite alpha ("inf", "+inf", "infinity", "nan", "-inf") rejected.
  expectRestoreReject(root / "restore_inf.safetensors",
                      "esm2-8m layers=2 lora=2 4 inf 0 q,v",
                      "restore_inf", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_plus_inf.safetensors",
                      "esm2-8m layers=2 lora=2 4 +inf 0 q,v",
                      "restore_plus_inf", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_infinity.safetensors",
                      "esm2-8m layers=2 lora=2 4 infinity 0 q,v",
                      "restore_infinity", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_nan.safetensors",
                      "esm2-8m layers=2 lora=2 4 nan 0 q,v",
                      "restore_nan", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_neg_inf.safetensors",
                      "esm2-8m layers=2 lora=2 4 -inf 0 q,v",
                      "restore_neg_inf", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_dropout_inf.safetensors",
                      "esm2-8m layers=2 lora=2 4 8 inf q,v",
                      "restore_dropout_inf", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_alpha_1e39.safetensors",
                      "esm2-8m layers=2 lora=2 4 1e39 0 q,v",
                      "restore_alpha_1e39", "invalid LoRA restart settings");

  // 5. Adapter::restore: trailing junk tokens in spec must be rejected.
  expectRestoreReject(root / "restore_trailing_word.safetensors",
                      "esm2-8m layers=2 lora=2 4 8 0 q,v junk",
                      "restore_trailing_word", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_trailing_num.safetensors",
                      "esm2-8m layers=2 lora=2 4 8 0 q,v 123",
                      "restore_trailing_num", "invalid LoRA restart settings");
  expectRestoreReject(root / "restore_trailing_multi.safetensors",
                      "esm2-8m layers=2 lora=2 4 8 0 q,v extra1 extra2",
                      "restore_trailing_multi", "invalid LoRA restart settings");

  // 6. Adapter::restore: valid settings and spec() round-trip succeed.
  {
    grad::plm::Adapter src;
    src.rank = 4;
    src.alpha = 8.5f;
    src.dropout = 0.05f;
    src.selected = {"q", "v"};
    fs::path ckpt = root / "restore_valid.safetensors";
    writeCheckpoint(ckpt, "esm2-8m layers=2 seed=1 lora=" + src.spec(2));

    grad::plm::Adapter dst;
    int layers = -1;
    try {
      dst.restore(ckpt.string(), layers);
      check(layers == 2, "restore_valid layers == 2");
      check(dst.rank == 4, "restore_valid rank == 4");
      check(dst.alpha == 8.5f, "restore_valid alpha == 8.5f");
      check(dst.dropout == 0.05f, "restore_valid dropout == 0.05f");
      check(dst.list == "q,v", "restore_valid list == q,v");
    } catch (const std::exception& e) {
      check(false, std::string("restore_valid unexpected exception: ") + e.what());
    }
  }

  fs::remove_all(root, ec);
  if (gFails != 0) {
    std::fprintf(stderr, "plmadapter_float_range_test: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("PASS plmadapter_float_range_test\n");
  return 0;
}
