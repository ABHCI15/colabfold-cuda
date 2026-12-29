// nvcc -std=c++17 -O2 -Iaf3/src af3/model_load_safety_test.cu -lcublas -lcublasLt -o /tmp/model_load_safety_test && /tmp/model_load_safety_test
// Verify Model::load / tryLoad bounds, overflow checks, fd/index rollback, and safe Model::unload.
#include "common.cuh"
#include <cassert>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static int countOpenFds() {
  int n = 0;
  if (DIR* d = opendir("/proc/self/fd")) {
    while (dirent* e = readdir(d))
      if (e->d_name[0] != '.') ++n;
    closedir(d);
  }
  return n;
}

static void writeDir(const fs::path& dir, const std::string& idxText, size_t binBytes) {
  fs::create_directories(dir);
  {
    std::ofstream out(dir / "model.idx");
    out << idxText;
  }
  {
    std::ofstream out(dir / "model.bin", std::ios::binary);
    std::vector<char> zeros(binBytes, 0);
    if (!zeros.empty()) out.write(zeros.data(), (std::streamsize)zeros.size());
  }
}

static int runLoadInChild(const fs::path& baseDir, const fs::path& testDir) {
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  if (pid == 0) {
    Model m;
    if (!baseDir.empty()) m.load(baseDir.string());
    m.load(testDir.string());
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

int main() {
  fs::path root = fs::temp_directory_path() / "lf_model_load_safety_test";
  std::error_code ec;
  fs::remove_all(root, ec);

  // Valid base segment (16 float32 words = 64 bytes).
  fs::path good = root / "good";
  writeDir(good, "m meta/n 4\nt a 0 4\nt b 4 4\n", 64);

  // 1. Overflow in (offset + length) * 4: previously wrapped 64-bit size_t to 16 <= 64 and succeeded!
  fs::path overflow = root / "overflow";
  writeDir(overflow, "t wrap 4611686018427387900 8\n", 64);
  assert(runLoadInChild("", overflow) == 1);

  // 2. Truncated model.bin (length exceeds file size).
  fs::path trunc = root / "trunc";
  writeDir(trunc, "t big 0 100\n", 16);
  assert(runLoadInChild("", trunc) == 1);

  // 3. Overlapping tensors.
  fs::path overlap = root / "overlap";
  writeDir(overlap, "t x 0 4\nt y 2 4\n", 64);
  assert(runLoadInChild("", overlap) == 1);

  // 4. Duplicate key across directories.
  fs::path dup = root / "dup";
  writeDir(dup, "t a 0 4\n", 64);
  assert(runLoadInChild(good, dup) == 1);

  // 5. Missing model.bin.
  fs::path nobin = root / "nobin";
  fs::create_directories(nobin);
  { std::ofstream out(nobin / "model.idx"); out << "t orphan 0 4\n"; }

  // 6. Malformed model.idx line.
  fs::path malformed = root / "malformed";
  writeDir(malformed, "t broken_only_name\n", 64);

  // Verify in-process tryLoad leaves M.index, M.segs, and open fd count completely clean after every failure.
  Model m;
  std::string err;
  assert(m.tryLoad(good.string(), err));
  assert(m.segs.size() == 1 && m.index.size() == 3);
  const int fdsBefore = countOpenFds();

  for (const fs::path& bad : {overflow, trunc, overlap, dup, nobin, malformed}) {
    err.clear();
    assert(!m.tryLoad(bad.string(), err));
    assert(!err.empty());
    assert(m.segs.size() == 1);
    assert(m.index.size() == 3);
    assert(m.index.count("a") && m.index.count("b") && m.index.count("meta/n"));
    assert(countOpenFds() == fdsBefore);
  }

  // 7. AF2's model name is text. Numeric metadata includes nonzero subnormals.
  fs::path textMeta = root / "text_meta";
  writeDir(textMeta,
           "m meta/model model_1_ptm\n"
           "m meta/L 42\n"
           "m meta/zero 0.0\n"
           "m meta/neg -3.5e-2\n"
           "m meta/sub 5e-324\n"
           "t c 0 4\n",
           32);
  {
    Model mt;
    std::string merr;
    errno = ERANGE;  // pre-existing errno must not poison strtod
    if (!mt.tryLoad(textMeta.string(), merr)) {
      std::fprintf(stderr, "textMeta tryLoad failed: %s\n", merr.c_str());
      fs::remove_all(root, ec);
      return 1;
    }
    assert(!mt.has("meta/model") && mt.meta("meta/model", -1.0) == -1.0);
    assert(mt.textMeta.count("meta/model") == 1);
    assert(mt.has("meta/L") && mt.meta("meta/L") == 42.0);
    assert(mt.has("meta/zero") && mt.meta("meta/zero") == 0.0);
    assert(mt.has("meta/neg") && std::fabs(mt.meta("meta/neg") - (-0.035)) < 1e-12);
    assert(mt.has("meta/sub") && mt.meta("meta/sub") > 0.0 && mt.meta("meta/sub") < 1e-320);
    assert(mt.has("c") && mt.len("c") == 4);
    auto mtDropped = mt.unload(0);
    assert(mtDropped.size() == 5);  // four numeric entries and one tensor
    assert(mt.textMeta.empty());
  }

  // Verify standalone hex token (`m meta/model 0xdeadbeef`) and multi-word text (`my model`, `a b c`)
  // each followed directly by a valid record.
  fs::path hexModel = root / "hex_model";
  writeDir(hexModel, "m meta/model 0xdeadbeef\nt h 0 4\n", 16);
  fs::path multiWord2 = root / "multi_word_2";
  writeDir(multiWord2, "m meta/model my model\nm meta/L 7\nt w 0 4\n", 16);
  fs::path multiWord3 = root / "multi_word_3";
  writeDir(multiWord3, "m meta/model a b c\nt w 0 4\n", 16);
  for (const fs::path& okDir : {hexModel, multiWord2, multiWord3}) {
    Model mt;
    std::string merr;
    assert(mt.tryLoad(okDir.string(), merr));
    assert(!mt.has("meta/model"));
    assert(mt.meta("meta/model", -1.0) == -1.0);
    assert(mt.textMeta.count("meta/model") == 1);
    if (okDir == multiWord2) assert(mt.has("meta/L") && mt.meta("meta/L") == 7.0);
    assert(mt.has(okDir == hexModel ? "h" : "w"));
    mt.unload(0);
    assert(mt.textMeta.empty());
  }

  // 8. Missing/blank metadata value, ERANGE overflow/zero-underflow, duplicate keys colliding
  //    with prior numeric or text entries, and failing records after text/numeric metadata.
  fs::path blankMeta = root / "blank_meta";
  writeDir(blankMeta, "m meta/L 42\nm meta/model\n", 16);
  fs::path wsMeta = root / "ws_meta";
  writeDir(wsMeta, "m meta/model   \t \n", 16);
  fs::path dupTextMeta = root / "dup_text_meta";
  writeDir(dupTextMeta, "m meta/n model_1_ptm\n", 16);
  fs::path failAfterText = root / "fail_after_text";
  writeDir(failAfterText, "m meta/model model_1_ptm\nm meta/L 42\nt big 0 100\n", 16);
  fs::path erangePosInf = root / "erange_pos_inf";
  writeDir(erangePosInf, "m meta/model 1e500\n", 16);
  fs::path erangeNegInf = root / "erange_neg_inf";
  writeDir(erangeNegInf, "m meta/model -1e500\n", 16);
  fs::path erangeUnderflow = root / "erange_underflow";
  writeDir(erangeUnderflow, "m meta/model 1e-400\n", 16);
  fs::path erangeNegUnderflow = root / "erange_neg_underflow";
  writeDir(erangeNegUnderflow, "m meta/model -1e-400\n", 16);
  // Intra-file duplicates with text metadata first: text-then-numeric, text-then-tensor, text-then-text.
  fs::path intraTextNum = root / "intra_text_num";
  writeDir(intraTextNum, "m meta/model model_1_ptm\nm meta/model 42\n", 16);
  fs::path intraTextTensor = root / "intra_text_tensor";
  writeDir(intraTextTensor, "m meta/model model_1_ptm\nt meta/model 0 4\n", 16);
  fs::path intraTextText = root / "intra_text_text";
  writeDir(intraTextText, "m meta/model model_1_ptm\nm meta/model model_2_ptm\n", 16);

  for (const fs::path& bad : {blankMeta, wsMeta, dupTextMeta, failAfterText,
                              erangePosInf, erangeNegInf, erangeUnderflow, erangeNegUnderflow,
                              intraTextNum, intraTextTensor, intraTextText}) {
    err.clear();
    assert(!m.tryLoad(bad.string(), err));
    assert(!err.empty());
    if (bad == blankMeta || bad == wsMeta || bad == erangePosInf ||
        bad == erangeNegInf || bad == erangeUnderflow || bad == erangeNegUnderflow)
      assert(err.find("malformed metadata line for meta/model") != std::string::npos);
    if (bad == dupTextMeta || bad == intraTextNum || bad == intraTextTensor || bad == intraTextText)
      assert(err.find("is in two model directories") != std::string::npos);
    assert(m.segs.size() == 1);
    assert(m.index.size() == 3);
    assert(m.textMeta.empty());
    assert(m.meta("meta/n") == 4.0);
    assert(!m.has("meta/L") && !m.has("meta/model"));
    assert(countOpenFds() == fdsBefore);
  }

  // A failed job must leave the resident base intact and the next job free
  // to use the same keys. Access required numbers exactly as the fold does.
  const fs::path request = root / "request";
  for (const char* invalid : {"broken", "68x", "1 model", "a b c", "1e500 foo",
                              "0xdeadbeef", "0X1.fp3", "+0x10", "-0Xff", "NaN",
                              "Infinity", "-Infinity", "+inf", "1e500", "1e-400", ""}) {
    const std::string prefix = "m meta/model model_1_ptm\nm batch.tokens 16\nt job 0 4\nm meta/tokens ";
    writeDir(request, prefix + invalid + "\n", 16);
    err.clear();
    assert(!m.tryLoad(request.string(), err));
    assert(err.find("malformed metadata line for meta/tokens") != std::string::npos);
    assert(m.segs.size() == 1 && m.index.size() == 3 && m.textMeta.empty());
    assert(m.meta("meta/n") == 4.0 && countOpenFds() == fdsBefore);
    writeDir(request, prefix + "16\n", 16);
    assert(m.tryLoad(request.string(), err));
    assert(m.meta("meta/tokens") == 16.0 && m.meta("batch.tokens") == 16.0);
    assert(m.len("job") == 4 && m.textMeta.at("meta/model") == 1);
    m.unload(1);
    assert(m.segs.size() == 1 && m.index.size() == 3 && m.textMeta.empty());
    assert(countOpenFds() == fdsBefore);
  }

  // 8b. Cross-directory duplicates with text metadata first (text-then-numeric, text-then-tensor,
  //     text-then-text) and served-mode segment unload + reload.
  fs::path jobText = root / "job_text";
  writeDir(jobText, "m meta/model model_1_ptm\nm meta/L 16\nt job 0 4\n", 16);
  fs::path crossTextNum = root / "cross_text_num";
  writeDir(crossTextNum, "m meta/model 42\n", 16);
  fs::path crossTextTensor = root / "cross_text_tensor";
  writeDir(crossTextTensor, "t meta/model 0 4\n", 16);
  fs::path crossTextText = root / "cross_text_text";
  writeDir(crossTextText, "m meta/model model_2_ptm\n", 16);

  assert(m.tryLoad(jobText.string(), err));
  assert(m.segs.size() == 2);
  assert(m.index.size() == 5);
  assert(m.textMeta.size() == 1 && m.textMeta.at("meta/model") == 1);
  const int fdsTwoSegs = countOpenFds();

  for (const fs::path& bad : {crossTextNum, crossTextTensor, crossTextText}) {
    err.clear();
    assert(!m.tryLoad(bad.string(), err));
    assert(err.find("meta/model is in two model directories") != std::string::npos);
    assert(m.segs.size() == 2);
    assert(m.index.size() == 5);
    assert(m.textMeta.size() == 1 && m.textMeta.at("meta/model") == 1);
    assert(countOpenFds() == fdsTwoSegs);
  }

  // Resident --serve reload: unload seg 1, verify textMeta cleared for seg 1 only, then reload cleanly.
  auto jobDropped = m.unload(1);
  assert(jobDropped.size() == 2);  // meta/L and job (not meta/model)
  assert(m.segs.size() == 1);
  assert(m.index.size() == 3);
  assert(m.textMeta.empty());
  assert(countOpenFds() == fdsBefore);

  err.clear();
  assert(m.tryLoad(jobText.string(), err));
  assert(m.segs.size() == 2 && m.index.size() == 5);
  assert(!m.has("meta/model") && m.textMeta.size() == 1 && m.textMeta.at("meta/model") == 1);
  assert(m.has("job") && m.meta("meta/L") == 16.0);
  m.unload(1);
  assert(m.segs.size() == 1 && m.index.size() == 3 && m.textMeta.empty());
  assert(countOpenFds() == fdsBefore);

  // A model name on the base must survive unloading a numeric job.
  {
    fs::path baseText = root / "base_text";
    writeDir(baseText, "m meta/model model_1_ptm\nt base 0 4\n", 16);
    Model ms;
    std::string serr;
    assert(ms.tryLoad(baseText.string(), serr));
    assert(ms.tryLoad(good.string(), serr));
    assert(ms.textMeta.size() == 1 && ms.textMeta.at("meta/model") == 0);
    ms.unload(1);
    assert(ms.textMeta.size() == 1 && ms.textMeta.at("meta/model") == 0);
    assert(ms.tryLoad(good.string(), serr));
    assert(!ms.tryLoad(jobText.string(), serr));
    ms.unload(0);
    assert(ms.textMeta.empty());
  }

  // 9. Safe Model::unload: out-of-range seg is a no-op, valid seg shrinks segs and closes fd.
  assert(m.unload(-1).empty());
  assert(m.unload(5).empty());
  assert(m.segs.size() == 1);

  auto dropped = m.unload(0);
  assert(dropped.size() == 3);
  assert(m.segs.empty());
  assert(m.index.empty());
  assert(m.textMeta.empty());
  assert(countOpenFds() == fdsBefore - 1);

  fs::remove_all(root, ec);
  std::printf("model_load_safety_test: ok\n");
  return 0;
}
