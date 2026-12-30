// nvcc -std=c++17 -O2 -Iaf3/src tests/serve_job_failure_test.cu -lcublas -lcublasLt -o /tmp/serve_job_failure_test && /tmp/serve_job_failure_test
// Verify that per-job failures inside --serve (openOut/closeOut on unwritable path, AsyncTap writer thread failure)
// fail only that job with exit code 1, unwind cleanly, and keep the server alive for subsequent jobs.
#include "common.cuh"
#undef NDEBUG  // Keep the queue waits and test assertions active under release build flags.
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static std::string waitDone(const fs::path& p, int timeoutMs = 10000) {
  auto t0 = std::chrono::steady_clock::now();
  while (!fs::exists(p)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    if (ms >= timeoutMs) {
      std::fprintf(stderr, "timed out waiting for %s\n", p.c_str());
      std::exit(1);
    }
  }
  std::ifstream in(p);
  std::string line;
  std::getline(in, line);
  return line;
}

static void submitJob(const fs::path& dir, const std::string& id, const std::string& body) {
  fs::path tmp = dir / (id + ".job.tmp");
  fs::path dst = dir / (id + ".job");
  { std::ofstream out(tmp); out << body; }
  fs::rename(tmp, dst);
}

int main() {
  std::string queue = (fs::temp_directory_path() / "lf_serve_job_failure_test.XXXXXX").string();
  if (!mkdtemp(queue.data())) {
    std::perror("mkdtemp for serve_job_failure_test");
    return 1;
  }
  const fs::path dir(queue);
  std::error_code ec;

  std::vector<std::string> ran;
  std::thread srv([&] {
    serveJobs(dir.string(), "test", [&](const std::string& input, const std::vector<std::string>&) -> int {
      ran.push_back(input);
      if (input == "bad-out") {
        FILE* f = openOut((dir / "no_such_subdir" / "out.pdb").string(), "w");
        closeOut(f, (dir / "no_such_subdir" / "out.pdb").string());
        return 0;
      }
      if (input == "bad-tap" || input == "bad-shrink") {
        float* dev = dalloc(16);
        struct Guard { float* p; ~Guard() { cudaFree(p); } } g{dev};
        TAP().reserve(2, 64);
        bool ok = TAP().offer({{dev, 64}}, [&](const char*, const std::vector<size_t>&) {
          FILE* f = openOut((dir / "no_such_subdir" / "frame.pdb").string(), "w");
          closeOut(f, (dir / "no_such_subdir" / "frame.pdb").string());
        });
        assert(ok);
        if (input == "bad-shrink") TAP().shrink(0);
        else TAP().drain();
        return 0;
      }
      if (input == "bad-model-key") {
        (void)roomFor(4096, {"serve.test"});
        (void)M.at("no_such_model_key");
        return 0;
      }
      if (input == "good-job") {
        if (!ROOM_ANSWERED.empty()) {
          std::fputs("new job inherited the previous job's room checks\n", stderr);
          return 2;
        }
        assert(TAP().slots.empty());  // the failed writer's slots were released
        TAP().reserve(2, 64);
        TAP().shrink(512);            // two slots rounded to 256 bytes each
        assert(TAP().slots.size() == 2);
        TAP().shrink(511);
        assert(TAP().slots.empty());
        FILE* f = openOut((dir / "ok.txt").string(), "w");
        fprintf(f, "ok\n");
        closeOut(f, (dir / "ok.txt").string());
        return 0;
      }
      return 1;
    });
  });

  // Job 1: openOut fails inside --serve -> must fail with 1, NOT kill server.
  submitJob(dir, "01", "bad-out\n");
  assert(waitDone(dir / "01.done") == "1");

  // Job 2: AsyncTap writer thread fails -> drain() rethrows JobFailure -> fails with 1, NOT terminate()/exit().
  submitJob(dir, "02", "bad-tap\n");
  assert(waitDone(dir / "02.done") == "1");

  // The same failure during shrink still reaches this job, after releasing its slots.
  submitJob(dir, "03", "bad-shrink\n");
  assert(waitDone(dir / "03.done") == "1");

  // Job 3b: missing model key via M.at() inside --serve -> fails with 1, NOT kill server.
  submitJob(dir, "03b", "bad-model-key\n");
  assert(waitDone(dir / "03b.done") == "1");

  submitJob(dir, "04", "good-job\n");
  const std::string goodStatus = waitDone(dir / "04.done");

  submitJob(dir, "05", "quit\n");
  srv.join();

  if (goodStatus != "0" || !fs::exists(dir / "ok.txt")) {
    std::fprintf(stderr, "job 04 failed recovery check (.done=%s)\n", goodStatus.c_str());
    fs::remove_all(dir, ec);
    return 1;
  }
  assert(ran.size() == 5);
  assert(ran[0] == "bad-out" && ran[1] == "bad-tap" && ran[2] == "bad-shrink" &&
         ran[3] == "bad-model-key" && ran[4] == "good-job");
  fs::remove_all(dir, ec);
  std::printf("serve_job_failure_test: ok\n");
  return 0;
}
