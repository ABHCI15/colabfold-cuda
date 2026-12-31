// Regression test for af3/src/common.cuh:
//   1. Model::tryLoad() offset tie-breaking for sub-views starting at the same offset
//      as a longer parent tensor (lexicographically earlier shorter sub-view must not
//      falsely fail with "model.bin: overlapping tensors").
//   2. struct Json bounds/syntax checks on truncated/malformed inputs (escapes, unicode
//      escapes, missing ':'/'}'/']', non-numeric tokens like "[a,b]", trailing garbage).
//
// Build & run under nvcc:
//   nvcc -std=c++17 -O2 -Iaf3/src af3/src/common_tryload_json_test.cpp -lcublas -lcublasLt -o /tmp/common_tryload_json_test && /tmp/common_tryload_json_test
//
// Build & run on pure CPU (no CUDA toolkit required) by slicing struct Json and
// Model::{readMeta, tryLoad} verbatim from af3/src/common.cuh into a header passed
// via -DLF_COMMON_HOST_EXTRACT="\"/path/to/slice.inc\"":
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -DLF_COMMON_HOST_EXTRACT="\"/tmp/common_slice.inc\"" af3/src/common_tryload_json_test.cpp \
//     -o /tmp/common_tryload_json_test && /tmp/common_tryload_json_test

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#include "common.cuh"
#elif defined(LF_COMMON_HOST_EXTRACT)
namespace {
struct TestExit : std::runtime_error {
  int code;
  explicit TestExit(int c) : std::runtime_error("lfExit(" + std::to_string(c) + ")"), code(c) {}
};
[[noreturn]] inline void lfExit(int code) { throw TestExit(code); }
struct BRec {};
struct GPart {};
}  // namespace
#include LF_COMMON_HOST_EXTRACT
#else
#error "Compile with nvcc or pass -DLF_COMMON_HOST_EXTRACT=\"<extracted-slice.inc>\" from af3/src/common.cuh"
#endif

namespace fs = std::filesystem;

namespace {

int gFails = 0;

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++gFails;
  }
}

void writeDir(const fs::path& dir, const std::string& idxText, size_t binBytes) {
  fs::create_directories(dir);
  {
    std::ofstream out(dir / "model.idx", std::ios::binary);
    out << idxText;
  }
  {
    std::ofstream out(dir / "model.bin", std::ios::binary);
    std::vector<char> zeros(binBytes, 0);
    if (!zeros.empty()) out.write(zeros.data(), (std::streamsize)zeros.size());
  }
}

bool jsonMustReject(const std::string& input, const char* label) {
#if defined(__CUDACC__)
  std::fflush(stdout);
  std::fflush(stderr);
  pid_t pid = fork();
  if (pid == 0) {
    if (!std::freopen("/dev/null", "w", stderr)) _exit(99);
    (void)Json::parse(input);
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  bool rejected = WIFEXITED(status) && WEXITSTATUS(status) != 0;
#else
  bool rejected = false;
  try {
    (void)Json::parse(input);
  } catch (const TestExit& e) {
    rejected = (e.code != 0);
  }
#endif
  if (!rejected) {
    std::fprintf(stderr, "FAIL jsonMustReject(%s): accepted malformed input\n", label);
    ++gFails;
  }
  return rejected;
}

void testTryLoadSubviews(const fs::path& root) {
  // 1. Shorter sub-view ("alpha") lexicographically precedes longer parent ("beta") at offset 0.
  {
    fs::path d = root / "subview_same_offset";
    writeDir(d, "t alpha 0 4\nt beta 0 16\n", 64);
    Model m;
    std::string err;
    bool ok = m.tryLoad(d.string(), err);
    check(ok, "tryLoad sub-view at same offset before parent: " + err);
    if (ok) {
      check(m.segs.size() == 1, "expected 1 segment");
      check(m.segs[0].runs.size() == 1, "sub-view should share parent's single run");
      check(m.segs[0].runs[0].src == 0 && m.segs[0].runs[0].bytes == 64, "run should cover full parent (64 bytes)");
      check(m.index.at("alpha").devOffset == 0 && m.index.at("beta").devOffset == 0,
            "both alpha and beta should map to devOffset 0");
      check(m.segs[0].deviceBytes == 64, "deviceBytes should be 64");
      close(m.segs[0].fd);
    }
  }

  // 2. Multiple nested sub-views at offset 0 (including zero-length) + interior sub-view + non-zero offset sub-view.
  {
    fs::path d = root / "subview_nested";
    writeDir(d,
             "t a_zero 0 0\n"
             "t b_sub4 0 4\n"
             "t c_inner 4 4\n"
             "t d_parent 0 16\n"
             "t e_sub8 0 8\n"
             "t f_second_sub 18 2\n"
             "t g_second_parent 18 6\n",
             128);
    Model m;
    std::string err;
    bool ok = m.tryLoad(d.string(), err);
    check(ok, "tryLoad nested sub-views: " + err);
    if (ok) {
      check(m.segs[0].runs.size() == 2, "expected 2 runs for 2 disjoint parent spans");
      check(m.index.at("a_zero").devOffset == 0, "a_zero devOffset == 0");
      check(m.index.at("b_sub4").devOffset == 0, "b_sub4 devOffset == 0");
      check(m.index.at("c_inner").devOffset == 4, "c_inner devOffset == 4");
      check(m.index.at("d_parent").devOffset == 0, "d_parent devOffset == 0");
      check(m.index.at("e_sub8").devOffset == 0, "e_sub8 devOffset == 0");
      check(m.index.at("f_second_sub").devOffset == m.index.at("g_second_parent").devOffset,
            "second sub-view matches second parent devOffset");
      close(m.segs[0].fd);
    }
  }

  // 3. True partial overlaps must still be rejected.
  {
    fs::path d = root / "true_overlap";
    writeDir(d, "t x 0 4\nt y 2 4\n", 64);
    Model m;
    std::string err;
    bool ok = m.tryLoad(d.string(), err);
    check(!ok && err.find("overlapping tensors") != std::string::npos,
          "true partial overlap must fail with overlapping tensors");
  }
  {
    fs::path d = root / "parent_subview_then_partial";
    writeDir(d, "t a_sub 0 4\nt b_parent 0 16\nt c_partial 12 8\n", 128);
    Model m;
    std::string err;
    bool ok = m.tryLoad(d.string(), err);
    check(!ok && err.find("overlapping tensors") != std::string::npos,
          "partial overlap after valid sub-view must still fail");
  }
}

void testJsonValid() {
  Json v = Json::parse(R"({
    "empty_obj": {},
    "empty_arr": [],
    "b1": true,
    "b2": false,
    "n": null,
    "num": -12.5e1,
    "str": "a\nb\tc\"\\\/\u0041",
    "arr": [1, "x", {"k": 2}]
  })");
  check(v.t == Json::OBJ, "root is OBJ");
  check(v.get("empty_obj") && v.get("empty_obj")->t == Json::OBJ && v.get("empty_obj")->obj.empty(), "empty_obj");
  check(v.get("empty_arr") && v.get("empty_arr")->t == Json::ARR && v.get("empty_arr")->arr.empty(), "empty_arr");
  check(v.get("b1") && v.get("b1")->t == Json::BOOL && v.get("b1")->num == 1.0, "b1 == true");
  check(v.get("b2") && v.get("b2")->t == Json::BOOL && v.get("b2")->num == 0.0, "b2 == false");
  check(v.get("n") && v.get("n")->t == Json::NUL, "n == null");
  check(v.get("num") && v.get("num")->t == Json::NUM && std::fabs(v.get("num")->num - (-125.0)) < 1e-12, "num");
  check(v.get("str") && v.get("str")->t == Json::STR && v.get("str")->str == "a\nb\tc\"\\/?", "str escapes");
  check(v.get("arr") && v.get("arr")->t == Json::ARR && v.get("arr")->arr.size() == 3, "arr len 3");
}

void testJsonMalformed() {
  // Truncated objects/arrays/strings/escapes (previously read past s.size() or accepted silently).
  jsonMustReject("", "empty");
  jsonMustReject("   ", "whitespace_only");
  jsonMustReject("{", "truncated_open_obj");
  jsonMustReject("[", "truncated_open_arr");
  jsonMustReject("{\"a\"", "missing_colon_eof");
  jsonMustReject("{\"a\" 1}", "missing_colon_space");
  jsonMustReject("{\"a\":1", "missing_close_brace");
  jsonMustReject("{\"a\":1 2}", "garbage_before_close_brace");
  jsonMustReject("{\"a\":1,}", "trailing_comma_obj");
  jsonMustReject("{1:2}", "non_string_key");
  jsonMustReject("[1", "missing_close_bracket");
  jsonMustReject("[1 2]", "missing_comma_arr");
  jsonMustReject("[1,]", "trailing_comma_arr");
  jsonMustReject("\"unterminated", "unterminated_string");
  jsonMustReject("\"\\", "unterminated_escape");
  jsonMustReject("\"\\u12", "truncated_unicode_escape_2");
  jsonMustReject("\"\\u123", "truncated_unicode_escape_3");
  jsonMustReject("\"\\u", "truncated_unicode_escape_0");
  // Non-numeric tokens (previously strtod consumed 0 chars and "[a,b]" silently parsed as [0]).
  jsonMustReject("[a,b]", "ident_array");
  jsonMustReject("abc", "bare_ident");
  jsonMustReject("[nan]", "nan_literal");
  jsonMustReject("[inf]", "inf_literal");
  jsonMustReject("{\"k\":tru}", "truncated_true");
  jsonMustReject("{} trailing", "trailing_garbage");
}

}  // namespace

int main() {
  fs::path root = fs::temp_directory_path() / ("lf_common_tryload_json_test_" + std::to_string((long)getpid()));
  std::error_code ec;
  fs::remove_all(root, ec);

  testTryLoadSubviews(root);
  testJsonValid();
  testJsonMalformed();

  fs::remove_all(root, ec);
  if (gFails != 0) {
    std::fprintf(stderr, "common_tryload_json_test: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("PASS common_tryload_json_test\n");
  return 0;
}
