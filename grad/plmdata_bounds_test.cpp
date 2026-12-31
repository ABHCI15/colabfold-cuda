// Standalone pure-CPU bounds and overflow regression tests for grad/plmdata.h.
#include "plmdata.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}
#define REQ(cond, msg) require((cond), (msg), __LINE__)

template <class Fn>
bool throwsStdException(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

grad::plm::Fasta makeSampleFasta() {
  grad::plm::Fasta data;
  data.tokens.push_back(std::string(12, char(4)));
  data.tokens.push_back(std::string(20, char(5)));
  data.tokens.push_back(std::string(7, char(6)));
  return data;
}

void testValidPaths() {
  const auto data = makeSampleFasta();
  const grad::plm::Batches order(data, 2, 16, 42);
  REQ(order.records.size() == 3, "expected 3 records");
  REQ(order.starts.size() == 2, "expected 2 batch starts");

  for (bool esm2 : {false, true}) {
    for (float rate : {0.0f, 0.15f, 1.0f}) {
      const grad::plm::Batch b(data, order, 0, 2, 16, 123, rate, esm2);
      REQ(b.count == 2, "expected count == 2");
      REQ(b.length >= 8 && (b.length % 8) == 0, "expected padded multiple-of-8 length");
      REQ(b.ids.size() == size_t(b.count) * size_t(b.length), "ids size mismatch");
      REQ(b.selected.size() == b.target.size(), "selected/target size mismatch");
      REQ(!b.selected.empty(), "expected at least one selected residue");
      for (int pos : b.selected) {
        REQ(pos >= 0 && size_t(pos) < b.ids.size(), "selected position out of bounds");
      }
    }
  }

  // Trailing at == order.records.size() yields an empty batch cleanly.
  const grad::plm::Batch trailing(data, order, order.records.size(), 2, 16, 7, 0.15f, false);
  REQ(trailing.count == 0 && trailing.length == 0 && trailing.residues == 0, "trailing empty batch mismatch");

  // Default-constructed empty Fasta works cleanly with positive batch and limit.
  const grad::plm::Fasta empty;
  const grad::plm::Batches emptyOrder(empty, 4, 16, 1);
  REQ(emptyOrder.records.empty() && emptyOrder.starts.empty(), "empty Fasta batches mismatch");
  const grad::plm::Batch emptyBatch(empty, emptyOrder, 0, 4, 16, 1, 0.15f, false);
  REQ(emptyBatch.count == 0 && emptyBatch.length == 0, "empty Fasta batch mismatch");
}

void testRateAndBoundsValidation() {
  const auto data = makeSampleFasta();
  const grad::plm::Batches order(data, 2, 16, 99);

  // Non-finite and out-of-range mask rates must throw instead of causing SIGFPE / OOB / UB.
  REQ(throwsStdException([&] {
    grad::plm::Batch b(data, order, 0, 2, 16, 1, std::numeric_limits<float>::quiet_NaN(), false);
    (void)b;
  }), "NaN mask rate must be rejected");
  REQ(throwsStdException([&] {
    grad::plm::Batch b(data, order, 0, 2, 16, 1, std::numeric_limits<float>::infinity(), false);
    (void)b;
  }), "+Inf mask rate must be rejected");
  REQ(throwsStdException([&] {
    grad::plm::Batch b(data, order, 0, 2, 16, 1, -0.1f, false);
    (void)b;
  }), "negative mask rate must be rejected");
  REQ(throwsStdException([&] {
    grad::plm::Batch b(data, order, 0, 2, 16, 1, 1.5f, false);
    (void)b;
  }), "mask rate > 1.0 must be rejected");

  // Out-of-range batch offset must throw.
  REQ(throwsStdException([&] {
    grad::plm::Batch b(data, order, order.records.size() + 1, 2, 16, 1, 0.15f, false);
    (void)b;
  }), "at > order.records.size() must be rejected");

  // Zero limit must throw in both Batches and Batch.
  REQ(throwsStdException([&] {
    grad::plm::Batches bad(data, 2, 0, 1);
    (void)bad;
  }), "Batches limit == 0 must be rejected");
  REQ(throwsStdException([&] {
    grad::plm::Batch bad(data, order, 0, 2, 0, 1, 0.15f, false);
    (void)bad;
  }), "Batch limit == 0 must be rejected");

  // Out-of-range record index in order.records must throw.
  {
    grad::plm::Batches badOrder = order;
    badOrder.records[0] = data.tokens.size();
    REQ(throwsStdException([&] {
      grad::plm::Batch bad(data, badOrder, 0, 2, 16, 1, 0.15f, false);
      (void)bad;
    }), "out-of-range record index must be rejected");
  }

  // Empty token sequence in Fasta must throw instead of rng() % 0.
  {
    grad::plm::Fasta withEmpty = data;
    withEmpty.tokens[0].clear();
    grad::plm::Batches badOrder(withEmpty, 2, 16, 1);
    REQ(throwsStdException([&] {
      grad::plm::Batch bad(withEmpty, badOrder, 0, 3, 16, 1, 0.15f, false);
      (void)bad;
    }), "empty sequence in Batch must be rejected");
  }
}

void testOverflowAndWraparoundGuards() {
  const auto data = makeSampleFasta();
  constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();

  // Huge batch values must not wrap batch * 64, i + bucket, i + batch, or at + batch.
  {
    const grad::plm::Batches big1(data, kSizeMax / 64 + 1, 16, 5);
    REQ(big1.records.size() == data.tokens.size(), "big1 record count mismatch");
    REQ(big1.starts.size() == 1 && big1.starts[0] == 0, "big1 starts mismatch");

    const grad::plm::Batches big2(data, kSizeMax, 16, 5);
    REQ(big2.records.size() == data.tokens.size(), "big2 record count mismatch");
    REQ(big2.starts.size() == 1 && big2.starts[0] == 0, "big2 starts mismatch");

    // at = 1, batch = SIZE_MAX previously wrapped at + batch to 0.
    const grad::plm::Batch b(data, big2, 1, kSizeMax, kSizeMax, 7, 0.15f, false);
    REQ(b.count == 2, "at + batch wraparound broke count");
    REQ(b.length >= 8 && (b.length % 8) == 0, "huge limit broke length");
  }

  // Zero batch must throw cleanly in both Batches and Batch (tested last so unpatched fails fast above).
  {
    const grad::plm::Batches order(data, 2, 16, 1);
    REQ(throwsStdException([&] {
      grad::plm::Batch bad(data, order, 0, 0, 16, 1, 0.15f, false);
      (void)bad;
    }), "Batch batch == 0 must be rejected");
    REQ(throwsStdException([&] {
      grad::plm::Batches bad(data, 0, 16, 1);
      (void)bad;
    }), "Batches batch == 0 must be rejected");
  }
}

}  // namespace

int main() {
  testValidPaths();
  testRateAndBoundsValidation();
  testOverflowAndWraparoundGuards();
  std::printf("plmdata_bounds_test: PASS\n");
  return 0;
}
