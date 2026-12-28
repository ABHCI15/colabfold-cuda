// Standalone CPU test for single-walk weight cache validation and metadata retention in af3/src/weightcache.h.
// Build & run (no CUDA toolkit required):
//   c++ -std=c++17 -O2 -Wall -Wextra -pthread -Iaf3/src af3/weightcache_single_walk_test.cpp -ldl -o /tmp/weightcache_single_walk_test && /tmp/weightcache_single_walk_test

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

struct TestExitError : std::runtime_error {
  int code;
  explicit TestExitError(int c) : std::runtime_error("lfExit(" + std::to_string(c) + ")"), code(c) {}
};
[[noreturn]] inline void testLfExit(int code) { throw TestExitError(code); }
#define LF_WEIGHTCACHE_EXIT(code) testLfExit(code)

#include "weightcache.h"

namespace {

// The two-pass reader from common.cuh at 61fe08b9, kept here for valid fixtures only.
// Its stdio walk and BRec assembly are independent of both parts of the new loader.
inline std::vector<std::tuple<std::string, BRec, std::vector<double>>> referenceBlobRecords(const std::vector<std::string>& shards, bool forWalk) {
  struct Rec { std::string dtype; std::vector<double> shape; size_t offset, bytes; int file; };
  std::map<std::string, Rec> recs;
  int32_t convention = 0;
  for (size_t fi = 0; fi < shards.size(); ++fi) {
    FILE* f = fopen(shards[fi].c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", shards[fi].c_str()); testLfExit(1); }
    size_t at = 0;
    for (;;) {
      int32_t h[5];
      if (fread(h, 4, 5, f) != 5) break;
      std::string scope(h[0], 0), name(h[1], 0), dtype(h[2], 0);
      std::vector<int32_t> shape(h[3]);
      if (fread(scope.data(), 1, h[0], f) != (size_t)h[0] || fread(name.data(), 1, h[1], f) != (size_t)h[1] ||
          fread(dtype.data(), 1, h[2], f) != (size_t)h[2] || fread(shape.data(), 4, h[3], f) != (size_t)h[3]) {
        fprintf(stderr, "%s: a truncated record\n", shards[fi].c_str()); testLfExit(1);
      }
      at += 20 + h[0] + h[1] + h[2] + 4 * (size_t)h[3];
      recs[scope + "/" + name] = { dtype, std::vector<double>(shape.begin(), shape.end()), at, (size_t)(uint32_t)h[4], (int)fi };
      // (read by its dtype: af3-any-model writes one int32; anything else is refused rather than reinterpreted)
      if (scope == "__meta__" && name == "__convention__") {
        size_t count = 1; for (int32_t d : shape) count *= (size_t)d;
        if (dtype != "int32" || count != 1 || (uint32_t)h[4] != 4) {
          fprintf(stderr, "%s: __meta__/__convention__ is %s with %zu element(s) in %u bytes, not one int32\n",
                  shards[fi].c_str(), dtype.c_str(), count, (unsigned)(uint32_t)h[4]);
          testLfExit(1);
        }
        if (fread(&convention, 4, 1, f) != 1) { fprintf(stderr, "%s: a truncated record\n", shards[fi].c_str()); testLfExit(1); }
      }
      at += (size_t)(uint32_t)h[4];
      fseek(f, (long)at, SEEK_SET);
    }
    fclose(f);
  }
  std::vector<std::tuple<std::string, BRec, std::vector<double>>> out;
  // (named, with no data, for a weight walk: chai-1's reads this record's presence as convention 3 or later)
  if (forWalk && convention >= 3) out.emplace_back("__meta__/__convention__", BRec{}, std::vector<double>{1});
  for (auto& [name, r] : recs) {
    if (!name.compare(0, 9, "__meta__/")) continue;
    if (name.size() > 9 && !name.compare(name.size() - 9, 9, "__q_scale")) continue;
    BRec b{}; b.file = r.file; b.byteOffset = r.offset;
    size_t n = 1; for (double d : r.shape) n *= (size_t)d;
    b.elements = n;
    if (r.dtype == "float32") b.kind = 0;
    else if (r.dtype == "float16") b.kind = 1;
    else if (r.dtype == "uint16" || r.dtype == "bfloat16") b.kind = 7;
    else if (r.dtype == "int8") {
      auto sc = recs.find(name + "__q_scale");
      if (sc == recs.end() || sc->second.dtype != "float32" || r.shape.empty() || sc->second.file != r.file) {
        fprintf(stderr, "%s: int8 with no float32 __q_scale\n", name.c_str()); testLfExit(1);
      }
      b.kind = 6; b.scaleOffset = sc->second.offset; b.block = (int)r.shape.back(); b.rows = n / b.block;
      const auto& ss = sc->second.shape;
      b.rowBlocks = ss.size() == 1 ? 1 : (int)ss[0];
      if (ss.back() != r.shape.back() || (ss.size() != 1 && ss.size() != 2)) {
        fprintf(stderr, "%s: a __q_scale of an unknown layout\n", name.c_str()); testLfExit(1);
      }
    } else { fprintf(stderr, "%s: unsupported blob dtype %s\n", name.c_str(), r.dtype.c_str()); testLfExit(1); }
    out.emplace_back(name, b, r.shape);
  }
  return out;
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void appendRecord(std::string& out, const std::string& scope, const std::string& name,
                  const std::string& dtype, const std::vector<int32_t>& shape,
                  const void* payload, uint32_t payloadBytes) {
  int32_t h[5] = {(int32_t)scope.size(), (int32_t)name.size(), (int32_t)dtype.size(),
                  (int32_t)shape.size(), (int32_t)payloadBytes};
  out.append(reinterpret_cast<const char*>(h), sizeof h);
  out.append(scope);
  out.append(name);
  out.append(dtype);
  if (!shape.empty()) out.append(reinterpret_cast<const char*>(shape.data()), shape.size() * 4);
  if (payloadBytes > 0) {
    if (payload) out.append(reinterpret_cast<const char*>(payload), payloadBytes);
    else out.append(payloadBytes, '\0');
  }
}

void writeFile(const std::string& path, const std::string& data) {
  std::ofstream f(path, std::ios::binary);
  require(bool(f), "open writeFile");
  f.write(data.data(), (std::streamsize)data.size());
  require(bool(f), "flush writeFile");
}

// Minimal uncompressed ZIP writer containing stored .npy arrays (matches numpy.savez).
void writeStoredNpz(const std::string& path,
                    const std::vector<std::tuple<std::string, std::vector<int>, bool, std::vector<float>>>& arrays) {
  auto put16 = [](std::string& s, uint16_t v) {
    s.push_back((char)(v & 0xff));
    s.push_back((char)((v >> 8) & 0xff));
  };
  auto put32 = [](std::string& s, uint32_t v) {
    for (int i = 0; i < 4; ++i) s.push_back((char)((v >> (8 * i)) & 0xff));
  };
  std::string body, cd;
  uint16_t count = 0;
  for (const auto& [name, shape, fortran, vals] : arrays) {
    std::string shp = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
      shp += std::to_string(shape[i]);
      if (shape.size() == 1 || i + 1 < shape.size()) shp += ", ";
    }
    shp += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': " + std::string(fortran ? "True" : "False") +
                      ", 'shape': " + shp + ", }";
    while ((10 + hdr.size() + 1) % 16 != 0) hdr.push_back(' ');
    hdr.push_back('\n');
    std::string npy = "\x93NUMPY";
    npy.push_back(1);
    npy.push_back(0);
    put16(npy, (uint16_t)hdr.size());
    npy += hdr;
    npy.append(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));

    const uint32_t localOff = (uint32_t)body.size();
    const std::string fname = name + ".npy";
    body.append("PK\x03\x04", 4);
    put16(body, 20); put16(body, 0); put16(body, 0); put16(body, 0); put16(body, 0);
    put32(body, 0); put32(body, (uint32_t)npy.size()); put32(body, (uint32_t)npy.size());
    put16(body, (uint16_t)fname.size()); put16(body, 0);
    body += fname;
    body += npy;

    cd.append("PK\x01\x02", 4);
    put16(cd, 20); put16(cd, 20); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0);
    put32(cd, 0); put32(cd, (uint32_t)npy.size()); put32(cd, (uint32_t)npy.size());
    put16(cd, (uint16_t)fname.size()); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0);
    put32(cd, 0); put32(cd, localOff);
    cd += fname;
    ++count;
  }
  const uint32_t cdOff = (uint32_t)body.size();
  body += cd;
  body.append("PK\x05\x06", 4);
  put16(body, 0); put16(body, 0);
  put16(body, count); put16(body, count);
  put32(body, (uint32_t)cd.size());
  put32(body, cdOff);
  put16(body, 0);
  writeFile(path, body);
}

bool brecEqual(const BRec& a, const BRec& b) {
  return a.file == b.file && a.byteOffset == b.byteOffset && a.scaleOffset == b.scaleOffset &&
         a.elements == b.elements && a.dst == b.dst && a.first == b.first &&
         a.kind == b.kind && a.block == b.block && a.rows == b.rows && a.rowBlocks == b.rowBlocks;
}

bool entriesEqual(const std::vector<std::tuple<std::string, BRec, std::vector<double>>>& a,
                  const std::vector<std::tuple<std::string, BRec, std::vector<double>>>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::get<0>(a[i]) != std::get<0>(b[i])) return false;
    if (!brecEqual(std::get<1>(a[i]), std::get<1>(b[i]))) return false;
    if (std::get<2>(a[i]) != std::get<2>(b[i])) return false;
  }
  return true;
}

struct TempDir {
  std::string path;
  TempDir() {
    path = "/tmp/lf_wc_test_" + std::to_string((long)::getpid()) + "_XXXXXX";
    require(::mkdtemp(path.data()) != nullptr, "mkdtemp");
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void testParityAndOrder(const std::string& root) {
  const std::string blobRaw = root + "/model.bin.zst.raw";
  const std::string npzRaw = root + "/model.lm.npz.raw";
  std::filesystem::create_directories(blobRaw);
  std::filesystem::create_directories(npzRaw);

  std::string s0, s1;
  int32_t conv = 3;
  appendRecord(s0, "__meta__", "__convention__", "int32", {1}, &conv, 4);
  // Dense cluster of tiny records (<4 KiB window coalescing).
  for (int i = 0; i < 32; ++i) {
    appendRecord(s0, "trunk", "bias_" + std::to_string(i), "float32", {4}, nullptr, 16);
  }
  // Large tensor (>4 KiB) + int8 with 2D __q_scale in same shard.
  appendRecord(s0, "trunk", "big_f16", "float16", {64, 64}, nullptr, 64 * 64 * 2);
  appendRecord(s0, "trunk", "w_q", "int8", {16, 8}, nullptr, 16 * 8);
  const size_t wqOff = s0.size() - 16 * 8;
  appendRecord(s0, "trunk", "w_q__q_scale", "float32", {2, 8}, nullptr, 2 * 8 * 4);
  const size_t wqScaleOff = s0.size() - 2 * 8 * 4;
  // Duplicate record overridden later in s1 and in NPZ (blob-then-NPZ last-wins order).
  appendRecord(s0, "trunk", "dup_in_blob", "float32", {4}, nullptr, 16);
  appendRecord(s0, "lm", "shared_override", "float32", {2}, nullptr, 8);

  // Oversized tensor name (>4096 bytes) to exercise SlidingReader bigHdr path + bfloat16/uint16.
  const std::string longName(5000, 'x');
  appendRecord(s1, "trunk", longName, "bfloat16", {8}, nullptr, 16);
  appendRecord(s1, "trunk", "u16_w", "uint16", {6}, nullptr, 12);
  appendRecord(s1, "trunk", "dup_in_blob", "float32", {8}, nullptr, 32);
  // int8 with 1D __q_scale.
  appendRecord(s1, "trunk", "w_q1d", "int8", {4, 8}, nullptr, 32);
  const size_t wq1dOff = s1.size() - 32;
  appendRecord(s1, "trunk", "w_q1d__q_scale", "float32", {8}, nullptr, 32);
  const size_t wq1dScaleOff = s1.size() - 32;

  writeFile(blobRaw + "/000", s0);
  writeFile(blobRaw + "/001", s1);
  weightCacheComplete(blobRaw, {"000", "001"});

  // Companion NPZ raw shard overriding "lm/shared_override" with shape {4}.
  std::string sn;
  appendRecord(sn, "lm", "shared_override", "float32", {4}, nullptr, 16);
  appendRecord(sn, "lm", "only_npz", "float32", {3}, nullptr, 12);
  writeFile(npzRaw + "/000", sn);
  weightCacheComplete(npzRaw, {"000"});

  std::vector<WeightCacheRecord> cachedRecs;
  auto shards = weightCacheShards(blobRaw, &cachedRecs, 0);
  require(shards.size() == 2, "blobRaw validated 2 shards");
  auto npzShardsList = weightCacheShards(npzRaw, &cachedRecs, (int)shards.size());
  require(npzShardsList.size() == 1, "npzRaw validated 1 shard");
  shards.push_back(npzShardsList[0]);

  for (bool forWalk : {false, true}) {
    const auto fastEntries = blobRecordsFromCache(shards, cachedRecs, forWalk);
    const auto refEntries = referenceBlobRecords(shards, forWalk);
    require(entriesEqual(fastEntries, refEntries), "single-walk matches reference blobRecords identically");

    // Verify last-wins order and direct BRec fields (independent of blobRecordsFromCache).
    bool sawDup = false, sawShared = false, sawConv = false, sawLong = false, sawWq = false, sawWq1d = false;
    for (const auto& [name, b, shape] : fastEntries) {
      if (name == "__meta__/__convention__") sawConv = true;
      if (name == "trunk/dup_in_blob") { sawDup = (b.file == 1 && b.elements == 8); }
      if (name == "lm/shared_override") { sawShared = (b.file == 2 && b.elements == 4); }
      if (name == "trunk/" + longName) { sawLong = (b.file == 1 && b.kind == 7 && b.elements == 8); }
      if (name == "trunk/w_q") {
        sawWq = (b.file == 0 && b.byteOffset == wqOff && b.scaleOffset == wqScaleOff &&
                 b.elements == 128 && b.kind == 6 && b.block == 8 && b.rows == 16 && b.rowBlocks == 2 &&
                 shape == std::vector<double>({16.0, 8.0}));
      }
      if (name == "trunk/w_q1d") {
        sawWq1d = (b.file == 1 && b.byteOffset == wq1dOff && b.scaleOffset == wq1dScaleOff &&
                   b.elements == 32 && b.kind == 6 && b.block == 8 && b.rows == 4 && b.rowBlocks == 1 &&
                   shape == std::vector<double>({4.0, 8.0}));
      }
    }
    require(sawConv == forWalk, "__meta__/__convention__ presence matches forWalk");
    require(sawDup, "last same-name record across blob shards wins");
    require(sawShared, "blob-then-NPZ last-wins order preserved");
    require(sawLong, "header > 4096 B parsed accurately via bigHdr path");
    require(sawWq, "trunk/w_q direct BRec offsets, rows, block, and 2D rowBlocks exact");
    require(sawWq1d, "trunk/w_q1d direct BRec offsets, rows, block, and 1D rowBlocks exact");
  }
}

void testCorruptionAndSameSizeEdits(const std::string& root) {
  auto makeTwoShardDir = [&](const std::string& sub, bool includeSizes,
                             size_t& lastRecOffOut, std::string& s1Out) {
    const std::string dir = root + "/" + sub;
    std::filesystem::create_directories(dir);
    std::string s0, s1;
    appendRecord(s0, "trunk", "a", "float32", {4}, nullptr, 16);
    appendRecord(s1, "trunk", "b", "float32", {4}, nullptr, 16);
    lastRecOffOut = s1.size();
    appendRecord(s1, "trunk", "c", "float32", {8}, nullptr, 32);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/001", s1);
    writeFile(dir + "/done", "000\n001\n");
    if (includeSizes) {
      writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + "\n001 " + std::to_string(s1.size()) + "\n");
    }
    s1Out = s1;
    return dir;
  };

  for (bool withSizes : {true, false}) {
    const std::string tag = withSizes ? "sizes" : "legacy";

    // 1. WARP & KITE control: same-size header edit (last record payload length +1, shard size unchanged).
    {
      size_t lastOff = 0; std::string s1;
      const std::string dir = makeTwoShardDir("edit_plus1_" + tag, withSizes, lastOff, s1);
      int32_t h[5];
      std::memcpy(h, s1.data() + lastOff, sizeof h);
      h[4] += 1;  // payload length +1 with unchanged total file size
      std::memcpy(s1.data() + lastOff, h, sizeof h);
      writeFile(dir + "/001", s1);

      std::vector<WeightCacheRecord> recs;
      const auto got = weightCacheShards(dir, &recs, 0);
      require(got.empty() && recs.empty(), "same-size edit (+1 payload) rejected and leaves outRecs clean");
    }

    // 2. Same-size header edit (last record payload length -1, shard size unchanged -> 1 trailing byte < 20).
    {
      size_t lastOff = 0; std::string s1;
      const std::string dir = makeTwoShardDir("edit_minus1_" + tag, withSizes, lastOff, s1);
      int32_t h[5];
      std::memcpy(h, s1.data() + lastOff, sizeof h);
      h[4] -= 1;
      std::memcpy(s1.data() + lastOff, h, sizeof h);
      writeFile(dir + "/001", s1);

      std::vector<WeightCacheRecord> recs;
      const auto got = weightCacheShards(dir, &recs, 0);
      require(got.empty() && recs.empty(), "same-size edit (-1 payload) rejected and leaves outRecs clean");
    }

    // 3. Same-size header edit (corrupt header field h[0] > 65536).
    {
      size_t lastOff = 0; std::string s1;
      const std::string dir = makeTwoShardDir("edit_badh_" + tag, withSizes, lastOff, s1);
      int32_t h[5];
      std::memcpy(h, s1.data() + lastOff, sizeof h);
      h[0] = 70000;
      std::memcpy(s1.data() + lastOff, h, sizeof h);
      writeFile(dir + "/001", s1);

      std::vector<WeightCacheRecord> recs;
      const auto got = weightCacheShards(dir, &recs, 0);
      require(got.empty() && recs.empty(), "same-size edit (out-of-bounds h[0]) rejected and leaves outRecs clean");
    }

    // 4. WARP control: truncated last record (1 byte off payload, and mid-20B header).
    {
      size_t lastOff = 0; std::string s1;
      const std::string dir = makeTwoShardDir("trunc_payload_" + tag, withSizes, lastOff, s1);
      s1.pop_back();
      writeFile(dir + "/001", s1);
      if (withSizes) {
        // Even if sizes manifest matched the truncated size, record framing must still reject it!
        const size_t s0Sz = std::filesystem::file_size(dir + "/000");
        writeFile(dir + "/sizes", "000 " + std::to_string(s0Sz) + "\n001 " + std::to_string(s1.size()) + "\n");
      }
      std::vector<WeightCacheRecord> recs;
      const auto got = weightCacheShards(dir, &recs, 0);
      require(got.empty() && recs.empty(), "truncated last record (payload) rejected");
    }
    {
      size_t lastOff = 0; std::string s1;
      const std::string dir = makeTwoShardDir("trunc_hdr_" + tag, withSizes, lastOff, s1);
      s1.resize(lastOff + 12);
      writeFile(dir + "/001", s1);
      if (withSizes) {
        const size_t s0Sz = std::filesystem::file_size(dir + "/000");
        writeFile(dir + "/sizes", "000 " + std::to_string(s0Sz) + "\n001 " + std::to_string(s1.size()) + "\n");
      }
      std::vector<WeightCacheRecord> recs;
      const auto got = weightCacheShards(dir, &recs, 0);
      require(got.empty() && recs.empty(), "truncated last record (mid-header) rejected");
    }
  }
}

void testNpzRebuildOnSameSizeCorruption(const std::string& root) {
  const std::string npz = root + "/shim.lm.npz";
  // Include both C-order and Fortran-order float32 arrays.
  writeStoredNpz(npz, {
      {"proj_w", {2, 3}, false, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}},
      {"proj_f", {2, 2}, true, {10.f, 20.f, 30.f, 40.f}},
  });

  // 1. Cold extract populates outRecs with fileOffset=2.
  std::vector<WeightCacheRecord> rCold;
  const auto sh1 = npzShards(npz, &rCold, 2);
  require(sh1.size() == 1 && rCold.size() == 2, "npzShards cold build populates outRecs");
  require(rCold[0].file == 2 && rCold[1].file == 2, "npzShards applies fileOffset");

  // 2. Warm single-walk hit produces identical records.
  std::vector<WeightCacheRecord> rWarm;
  const auto sh2 = npzShards(npz, &rWarm, 2);
  require(sh2 == sh1 && rWarm.size() == 2 && rWarm[0].offset == rCold[0].offset && rWarm[1].offset == rCold[1].offset,
          "npzShards warm hit matches cold build");

  // 3. Apply same-size header edit (+1 payload length on last record) to published cache -> must rebuild cleanly!
  std::string raw;
  {
    std::ifstream in(sh1[0], std::ios::binary);
    raw.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  }
  // Locate second record header: first record ends at rCold[0].offset + rCold[0].bytes.
  const size_t rec1Off = rCold[0].offset + rCold[0].bytes;
  int32_t h[5];
  std::memcpy(h, raw.data() + rec1Off, sizeof h);
  h[4] += 1;
  std::memcpy(raw.data() + rec1Off, h, sizeof h);
  writeFile(sh1[0], raw);

  std::vector<WeightCacheRecord> rCheck;
  require(weightCacheShards(npz + ".raw", &rCheck, 2).empty() && rCheck.empty(),
          "corrupted npz cache rejected before rebuild");

  std::vector<WeightCacheRecord> rRebuilt;
  const auto sh3 = npzShards(npz, &rRebuilt, 2);
  require(sh3 == sh1 && rRebuilt.size() == 2 && rRebuilt[1].bytes == rCold[1].bytes,
          "npzShards rebuilds damaged cache under lock and returns valid metadata");
}

void testSlidingWindowBoundariesAndConvention(const std::string& root) {
  // 1. Exercise all 4096 B SlidingReader boundary crossings:
  //    - __meta__/__convention__ 4-byte payload straddling 4096 (4094..4098)
  //    - 20-byte record header straddling 8192
  //    - normal header (<=4096) starting before 12288 and ending past 12288
  //    - bigHdr (>4096) starting mid-window (0 < copied < 4096)
  {
    const std::string dir = root + "/win_bounds";
    std::filesystem::create_directories(dir);
    std::string s0;
    // __meta__/__convention__ header len = 20 + 8 + 14 + 5 + 0 (0D scalar shape={}, count==1) = 47 bytes.
    // Pad first record so __convention__ payload starts at offset 4094 (straddling 4096).
    const size_t padRecHdr = 20 + 1 + 3 + 7 + 4;  // 35 bytes
    const uint32_t padPayload = (uint32_t)(4094 - 47 - padRecHdr);
    appendRecord(s0, "t", "pad", "float32", {(int32_t)(padPayload / 4)}, nullptr, padPayload);
    require(s0.size() + 47 == 4094, "convention payload aligned to 4094");
    int32_t conv = 3;
    appendRecord(s0, "__meta__", "__convention__", "int32", {}, &conv, 4);
    require(s0.size() == 4098, "convention payload straddled 4096");

    // Pad so next 20-byte header starts at 8184 (straddling 8192).
    const uint32_t pad2 = (uint32_t)(8184 - s0.size() - padRecHdr);
    appendRecord(s0, "t", "pd2", "float32", {(int32_t)(pad2 / 4)}, nullptr, pad2);
    require(s0.size() == 8184, "next 20B header starts at 8184");
    appendRecord(s0, "trunk", "straddle_h20", "float32", {4}, nullptr, 16);

    // Pad so a ~300-byte normal header starts at 12100 and ends past 12288.
    const uint32_t pad3 = (uint32_t)(12100 - s0.size() - padRecHdr);
    appendRecord(s0, "t", "pd3", "float32", {(int32_t)(pad3 / 4)}, nullptr, pad3);
    require(s0.size() == 12100, "normal header starts at 12100");
    appendRecord(s0, "trunk", std::string(260, 'm'), "float16", {8}, nullptr, 16);

    // Next record starts mid-window (0 < copied < 4096) with bigHdr > 4096 bytes.
    require((s0.size() % 4096) > 64 && (s0.size() % 4096) < 4000, "bigHdr starts mid-window");
    const std::string midBigName(4500, 'z');
    appendRecord(s0, "trunk", midBigName, "float32", {2}, nullptr, 8);

    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});

    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    require(shards.size() == 1 && recs.size() == 7, "boundary-straddling shard validated");
    const auto fastE = blobRecordsFromCache(shards, recs, true);
    const auto refE = referenceBlobRecords(shards, true);
    require(entriesEqual(fastE, refE), "boundary-straddling parity exact");
    bool sawConv = false, sawBig = false;
    for (const auto& [name, b, shp] : fastE) {
      if (name == "__meta__/__convention__") sawConv = true;
      if (name == "trunk/" + midBigName && b.elements == 2) sawBig = true;
    }
    require(sawConv && sawBig, "0D scalar convention straddling 4096 and mid-window bigHdr decoded");
  }

  // 2. convention == 2 (< 3) must NOT emit __meta__/__convention__ even when forWalk == true.
  {
    const std::string dir = root + "/conv2";
    std::filesystem::create_directories(dir);
    std::string s0;
    int32_t conv = 2;
    appendRecord(s0, "__meta__", "__convention__", "int32", {1}, &conv, 4);
    appendRecord(s0, "trunk", "x", "float32", {2}, nullptr, 8);
    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    const auto fastE = blobRecordsFromCache(shards, recs, true);
    const auto refE = referenceBlobRecords(shards, true);
    require(entriesEqual(fastE, refE) && fastE.size() == 1, "convention=2 omits __meta__/__convention__");
  }

  // 3. Pre-populated *outRecs preserved untouched on multi-shard failure + high-bit h[4] rejected.
  {
    const std::string dir = root + "/highbit_h4";
    std::filesystem::create_directories(dir);
    std::string s0, s1;
    appendRecord(s0, "trunk", "ok0", "float32", {4}, nullptr, 16);
    appendRecord(s1, "trunk", "bad1", "float32", {4}, nullptr, 16);
    int32_t h[5];
    std::memcpy(h, s1.data(), sizeof h);
    h[4] = (int32_t)0x80000000u;  // negative as int32_t, 2 GiB as uint32_t
    std::memcpy(s1.data(), h, sizeof h);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/001", s1);
    writeFile(dir + "/done", "000\n001\n");
    writeFile(dir + "/sizes", "000 " + std::to_string(s0.size()) + "\n001 " + std::to_string(s1.size()) + "\n");

    std::vector<WeightCacheRecord> recs;
    WeightCacheRecord sentinel;
    sentinel.scope = "prior"; sentinel.name = "sentinel"; sentinel.file = 99;
    recs.push_back(sentinel);
    const auto got = weightCacheShards(dir, &recs, 1);
    require(got.empty() && recs.size() == 1 && recs[0].name == "sentinel" && recs[0].file == 99,
            "high-bit h[4] rejected and pre-populated outRecs left untouched across multi-shard failure");
  }
}

void testFatalValidationParity(const std::string& root) {
  auto expectExit = [](auto&& fn, const char* msg) {
    bool threw = false;
    try { fn(); } catch (const TestExitError& e) { threw = (e.code == 1); }
    require(threw, msg);
  };

  // 1. Malformed __meta__/__convention__ (wrong dtype, wrong element count, wrong byte size).
  {
    const std::string dir = root + "/bad_conv";
    std::filesystem::create_directories(dir);
    std::string s0;
    appendRecord(s0, "__meta__", "__convention__", "float32", {1}, nullptr, 4);
    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    require(shards.size() == 1 && recs.size() == 1 && !recs[0].hasConvention,
            "malformed __convention__ passes framing check");
    expectExit([&] { (void)blobRecordsFromCache(shards, recs, true); },
               "malformed __convention__ (dtype) exits in blobRecordsFromCache");
  }
  {
    const std::string dir = root + "/bad_conv_cnt";
    std::filesystem::create_directories(dir);
    std::string s0;
    appendRecord(s0, "__meta__", "__convention__", "int32", {2}, nullptr, 8);
    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    expectExit([&] { (void)blobRecordsFromCache(shards, recs, true); },
               "malformed __convention__ (count=2, bytes=8) exits in blobRecordsFromCache");
  }

  // 2. int8 missing __q_scale, cross-shard __q_scale, and bad __q_scale layout (3D).
  {
    const std::string dir = root + "/bad_int8";
    std::filesystem::create_directories(dir);
    std::string s0;
    appendRecord(s0, "trunk", "q", "int8", {4, 4}, nullptr, 16);
    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    expectExit([&] { (void)blobRecordsFromCache(shards, recs, false); },
               "int8 without __q_scale exits");
  }
  {
    const std::string dir = root + "/bad_int8_cross";
    std::filesystem::create_directories(dir);
    std::string s0, s1;
    appendRecord(s0, "trunk", "q", "int8", {4, 4}, nullptr, 16);
    appendRecord(s1, "trunk", "q__q_scale", "float32", {4}, nullptr, 16);
    writeFile(dir + "/000", s0);
    writeFile(dir + "/001", s1);
    weightCacheComplete(dir, {"000", "001"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    expectExit([&] { (void)blobRecordsFromCache(shards, recs, false); },
               "int8 with cross-shard __q_scale exits");
  }
  {
    const std::string dir = root + "/bad_int8_3d";
    std::filesystem::create_directories(dir);
    std::string s0;
    appendRecord(s0, "trunk", "q", "int8", {4, 4}, nullptr, 16);
    appendRecord(s0, "trunk", "q__q_scale", "float32", {1, 2, 4}, nullptr, 32);
    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    expectExit([&] { (void)blobRecordsFromCache(shards, recs, false); },
               "int8 with 3D __q_scale exits");
  }

  // 3. Unsupported dtype.
  {
    const std::string dir = root + "/bad_dtype";
    std::filesystem::create_directories(dir);
    std::string s0;
    appendRecord(s0, "trunk", "d", "float64", {2}, nullptr, 16);
    writeFile(dir + "/000", s0);
    weightCacheComplete(dir, {"000"});
    std::vector<WeightCacheRecord> recs;
    const auto shards = weightCacheShards(dir, &recs, 0);
    expectExit([&] { (void)blobRecordsFromCache(shards, recs, false); },
               "unsupported dtype exits");
  }
}

void testBlobZstdRebuildOnSameSizeCorruption(const std::string& root) {
  void* lib = dlopen("libzstd.so.1", RTLD_NOW);
  if (!lib) lib = dlopen("libzstd.so", RTLD_NOW);
  if (!lib) {
    std::fprintf(stderr, "NOTE: libzstd unavailable, skipping zstd blobShards rebuild test\n");
    return;
  }
  auto compressBound = (size_t(*)(size_t))dlsym(lib, "ZSTD_compressBound");
  auto compressFn = (size_t(*)(void*, size_t, const void*, size_t, int))dlsym(lib, "ZSTD_compress");
  auto isError = (unsigned(*)(size_t))dlsym(lib, "ZSTD_isError");
  if (!compressBound || !compressFn || !isError) return;

  std::string rawStream;
  int32_t conv = 3;
  appendRecord(rawStream, "__meta__", "__convention__", "int32", {1}, &conv, 4);
  appendRecord(rawStream, "af3", "w0", "int8", {8, 4}, nullptr, 32);
  appendRecord(rawStream, "af3", "w0__q_scale", "float32", {4}, nullptr, 16);
  appendRecord(rawStream, "af3", "b0", "float32", {4}, nullptr, 16);

  const size_t bound = compressBound(rawStream.size());
  std::string zst(bound, '\0');
  const size_t csz = compressFn(zst.data(), zst.size(), rawStream.data(), rawStream.size(), 1);
  require(!isError(csz), "ZSTD_compress synthetic blob");
  zst.resize(csz);

  const std::string blobPath = root + "/test_model.bin.zst";
  writeFile(blobPath, zst);

  // 1. Cold build from .bin.zst populates outRecs.
  std::vector<WeightCacheRecord> rCold;
  const auto sh1 = blobShards(blobPath, &rCold, 0);
  require(sh1.size() == 1 && rCold.size() == 4, "blobShards cold build populates outRecs");
  const auto eCold = blobRecordsFromCache(sh1, rCold, true);
  const auto eRef = referenceBlobRecords(sh1, true);
  require(entriesEqual(eCold, eRef), "blobShards cold build matches reference blobRecords");

  // 2. Warm single-walk hit matches cold build.
  std::vector<WeightCacheRecord> rWarm;
  const auto sh2 = blobShards(blobPath, &rWarm, 0);
  require(sh2 == sh1 && entriesEqual(blobRecordsFromCache(sh2, rWarm, true), eCold),
          "blobShards warm single-walk matches cold build");

  // 3. Same-size header edit (+1 payload length on last record) triggers lock + rebuild.
  std::string shardBytes;
  {
    std::ifstream in(sh1[0], std::ios::binary);
    shardBytes.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  }
  const size_t lastOff = rCold[2].offset + rCold[2].bytes;  // start of record 3 ("b0")
  int32_t h[5];
  std::memcpy(h, shardBytes.data() + lastOff, sizeof h);
  h[4] += 1;
  std::memcpy(shardBytes.data() + lastOff, h, sizeof h);
  writeFile(sh1[0], shardBytes);

  std::vector<WeightCacheRecord> rBad;
  require(weightCacheShards(blobPath + ".raw", &rBad, 0).empty() && rBad.empty(),
          "same-size header edit on blob shard rejected");

  std::vector<WeightCacheRecord> rRebuilt;
  const auto sh3 = blobShards(blobPath, &rRebuilt, 0);
  require(sh3 == sh1 && entriesEqual(blobRecordsFromCache(sh3, rRebuilt, true), eCold),
          "blobShards rebuilds damaged cache and returns valid metadata");
}

}  // namespace

int main() {
  TempDir tmp;
  testParityAndOrder(tmp.path);
  testCorruptionAndSameSizeEdits(tmp.path);
  testSlidingWindowBoundariesAndConvention(tmp.path);
  testNpzRebuildOnSameSizeCorruption(tmp.path);
  testBlobZstdRebuildOnSameSizeCorruption(tmp.path);
  testFatalValidationParity(tmp.path);
  std::printf("weightcache_single_walk_test: ok\n");
  return 0;
}
