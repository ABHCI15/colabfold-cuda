// Send the trainer's crops, masks and labels to bench_plm.py in batch order.
#include "cli.h"
#include "plmdata.h"
#include <climits>
#include <cstdio>

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  using namespace grad;
  try {
    int batch = cli::count("batch", argv[2]), limit = cli::count("max-length", argv[3]);
    int steps = cli::count("steps", argv[4]);
    if (!batch || !limit || limit > 2046 || !steps || batch > INT_MAX / (limit + 9)) return 2;
    plm::Fasta data(argv[1]);
    for (size_t epoch = 0; steps; ++epoch) {
      plm::Batches order(data, batch, limit, 1 + epoch);
      for (size_t at : order.starts) {
        // Token dropout is model-side. Both towers see the same token IDs.
        plm::Batch b(data, order, at, batch, limit, 1 + epoch * data.tokens.size(), 0.15f, false);
        std::vector<int> labels(b.ids.size(), -100);
        for (size_t i = 0; i < b.target.size(); ++i) labels[b.selected[i]] = b.target[i];
        const int shape[] = {b.count, b.length};
        if (fwrite(shape, sizeof(int), 2, stdout) != 2 ||
            fwrite(b.ids.data(), sizeof(int), b.ids.size(), stdout) != b.ids.size() ||
            fwrite(labels.data(), sizeof(int), labels.size(), stdout) != labels.size()) return 1;
        if (!--steps) break;
      }
    }
    return fflush(stdout) != 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
