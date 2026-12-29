// Local F32 tensors for cf-plm. Offsets are relative to the end of the header.
// Check the whole index, then seek only to the weights the caller needs.
#pragma once
#include "../cpp/featurise/json.h"
#include <algorithm>
#include <climits>
#include <fstream>

namespace plm {
struct SafeTensors {
  using Json = lf::Json;
  std::string option;
  std::ifstream shard;
  Json header;
  std::map<std::string, size_t> positions;

  explicit SafeTensors(const std::string& flag) : option(flag) {}

  void require(bool ok, const std::string& what) const {
    if (!ok) throw std::runtime_error(option + ": " + what);
  }

  const Json& field(const Json& obj, const std::string& name) const {
    auto* v = obj.get(name);
    require(v, "missing " + name);
    return *v;
  }

  size_t integer(const Json& v, size_t limit, const std::string& name) const {
    require(v.isNumber() && v.n >= 0 && v.n <= limit && v.n == std::floor(v.n), "invalid " + name);
    return (size_t)v.n;
  }

  Json readObject(std::ifstream& in, uint64_t bytes, const std::string& path) const {
    require(bytes && bytes <= (1 << 20), "invalid JSON size in " + path);
    std::string text(bytes, ' ');
    require(bool(in.read(text.data(), bytes)), "truncated " + path);
    try {
      auto obj = lf::JsonReader(text, true).parse();
      if (!obj.isObject()) throw std::runtime_error("expected a JSON object");
      return obj;
    } catch (const std::exception& e) {
      throw std::runtime_error(option + ": " + path + ": " + e.what());
    }
  }

  void open(const std::string& path) {
    shard.open(path, std::ios::binary | std::ios::ate);
    require(bool(shard), "cannot read " + path);
    const std::streamoff end = shard.tellg();
    shard.seekg(0);
    uint64_t len;
    require(end >= 8 && shard.read(reinterpret_cast<char*>(&len), 8) && len <= (uint64_t)end - 8,
            "invalid header in " + path);
    header = readObject(shard, len, path);
    const size_t base = 8 + len, bytes = (size_t)end - base;
    std::vector<std::pair<size_t, size_t>> spans;
    for (const auto& [name, v] : header.o) {
      if (name == "__metadata__") {
        require(v.isObject(), "invalid __metadata__");
        for (const auto& entry : v.o) require(entry.second.isString(), "invalid __metadata__ value");
        continue;
      }
      const auto& pair = field(v, "data_offsets");
      require(pair.isArray() && pair.a.size() == 2, "invalid data_offsets for " + name);
      size_t a = integer(pair.a[0], bytes, name), b = integer(pair.a[1], bytes, name);
      require(b >= a, "wrong byte count for " + name);
      spans.emplace_back(a, b);
      positions[name] = base + a;
    }
    std::sort(spans.begin(), spans.end());
    size_t at = 0;
    for (auto [a, b] : spans) {
      require(a == at, "overlapping tensors or gap in " + path);
      at = b;
    }
    require(at == bytes, "unclaimed data in " + path);
  }

  // Callers bound each expected shape by the tower width and a positive int.
  size_t checkShape(const std::string& name, const std::vector<int>& dims) const {
    const auto& v = field(header, name);
    require(field(v, "dtype").s == "F32", name + " must be F32");
    const auto& shape = field(v, "shape");
    require(shape.isArray() && shape.a.size() == dims.size(), "wrong rank for " + name);
    size_t n = sizeof(float);
    for (size_t i = 0; i < dims.size(); ++i) {
      require(integer(shape.a[i], INT_MAX, name) == (size_t)dims[i], "wrong shape for " + name);
      n *= dims[i];
    }
    const auto& pair = field(v, "data_offsets");
    require((size_t)pair.a[1].n - (size_t)pair.a[0].n == n, "wrong byte count for " + name);
    return n / sizeof(float);
  }
};
}  // namespace plm
