#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#define LF_WEIGHTCACHE_EXIT(code) throw std::runtime_error("weightcache exit " + std::to_string(code))
#include "src/weightcache.h"

namespace fs = std::filesystem;

static void writeFile(const fs::path& p, const std::string& content) {
  std::ofstream out(p, std::ios::binary);
  out.write(content.data(), (std::streamsize)content.size());
}

int main() {
  const fs::path dir = fs::temp_directory_path() / ("wc_source_trim_test_" + std::to_string(getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  int err = 0;
  try {
    writeFile(dir / "model.bin.zst", "a");
    writeFile(dir / "model.int8.bin.zst", "b");

    // 1. Trailing LF newline in .source
    writeFile(dir / ".source", "https://example.invalid/weights/model.int8.bin.zst\n");
    std::string picked = findBlob(dir.string());
    if (fs::path(picked).filename() != "model.int8.bin.zst") {
      std::fprintf(stderr, "FAIL LF trim: got %s\n", picked.c_str());
      err = 1;
    }

    // 2. Trailing CRLF + spaces in .source
    writeFile(dir / ".source", "https://example.invalid/weights/model.bin.zst  \r\n");
    picked = findBlob(dir.string());
    if (fs::path(picked).filename() != "model.bin.zst") {
      std::fprintf(stderr, "FAIL CRLF trim: got %s\n", picked.c_str());
      err = 1;
    }

    // 3. Bare filename (no '/') with trailing newline
    writeFile(dir / ".source", "model.int8.bin.zst\n");
    picked = findBlob(dir.string());
    if (fs::path(picked).filename() != "model.int8.bin.zst") {
      std::fprintf(stderr, "FAIL bare name: got %s\n", picked.c_str());
      err = 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL unexpected exception: %s\n", e.what());
    err = 1;
  }
  fs::remove_all(dir);
  if (err == 0) std::printf("PASS weightcache_source_trim_test\n");
  return err;
}
