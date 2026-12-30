// Host-only regression test for constraintTableFor() exception safety in af3/src/constraints.cuh.
// Verifies that:
//   1. If build() throws, the existing cached entry stays intact (no freed pointers in cache).
//   2. If upload() throws after evicting a previous job's cached entry, the evicted pointers are
//      removed from the cache before freeing so subsequent jobs never double-cudaFree them.
//   3. If the second upload() (table) throws, the first uploaded buffer (index) is freed rather
//      than leaked.
//   4. If the first cudaFree() fails during eviction, remaining evicted buffers are still freed
//      and the cache entry is erased so subsequent jobs never double-free.
//
// Compile & run:
//   g++ -O2 -std=c++20 -Wall -Wextra -fsanitize=address,undefined af3/test/constraints_cache_test.cpp -o /tmp/constraints_cache_test && /tmp/constraints_cache_test
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define LF_TLS thread_local

namespace {

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;

inline void CK(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error("cuda error");
}

struct FakeM {
  struct Seg { long id = 0; };
  struct Entry { int seg = 0; };
  std::vector<Seg> segs{{1}};
  std::map<std::string, Entry> entries{{"batch.contactConditioning", {0}}};

  bool has(const std::string& k) const { return entries.count(k) != 0; }
  const Entry& at(const std::string& k) const { return entries.at(k); }
  const float* f(const std::string&) const { return nullptr; }
  size_t len(const std::string&) const { return 0; }
} M;

inline bool hasW(const std::string&) { return true; }
inline void lfFailStreamJob(const std::string& msg) { throw std::runtime_error(msg); }

struct AllocTracker {
  std::set<float*> live;
  int allocCount = 0;
  int freeCount = 0;
  int doubleFreeCount = 0;
  int failAtUpload = -1;  // 1-based upload call index to throw on
  int uploadCalls = 0;
  int failAtFree = -1;    // 1-based cudaFree call index to return error on

  void reset() {
    for (float* p : live) std::free(p);
    live.clear();
    allocCount = freeCount = doubleFreeCount = uploadCalls = 0;
    failAtUpload = failAtFree = -1;
  }
} gTracker;

inline cudaError_t cudaFree(void* ptr) {
  if (!ptr) return cudaSuccess;
  float* fp = static_cast<float*>(ptr);
  ++gTracker.freeCount;
  if (gTracker.live.erase(fp) == 0) {
    ++gTracker.doubleFreeCount;
    return 1;
  }
  std::free(fp);
  if (gTracker.failAtFree > 0 && gTracker.freeCount == gTracker.failAtFree) return 2;
  return cudaSuccess;
}

template <class T>
inline T* upload(const T*, size_t n) {
  ++gTracker.uploadCalls;
  if (gTracker.failAtUpload > 0 && gTracker.uploadCalls == gTracker.failAtUpload) {
    throw std::runtime_error("simulated upload OOM");
  }
  T* p = static_cast<T*>(std::calloc(n > 0 ? n : 1, sizeof(T)));
  assert(p != nullptr);
  gTracker.live.insert(reinterpret_cast<float*>(p));
  ++gTracker.allocCount;
  return p;
}

}  // namespace

#include "../src/constraints.cuh"

int main() {
  auto makeTable = []() {
    lf::ContactTable t;
    t.index = {0.f, 1.f};
    t.table = {1.f, 2.f, 3.f, 4.f};
    t.entries = 2;
    return t;
  };

  // Job 1 succeeds and caches 2 buffers.
  M.segs[0].id = 10;
  ConstraintTable t1 = constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  assert(t1.index != nullptr && t1.table != nullptr && t1.entries == 2);
  assert(gTracker.live.size() == 2);

  // Cache hit on same segment id: no extra allocations.
  ConstraintTable t1Hit = constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  assert(t1Hit.index == t1.index && t1Hit.table == t1.table);
  assert(gTracker.allocCount == 2);

  // Case 1: build() throws on Job 1b -> previous entry remains intact and live.
  M.segs[0].id = 15;
  bool threw = false;
  try {
    (void)constraintTableFor("site.a", "batch.contactConditioning",
                             []() -> lf::ContactTable { throw std::runtime_error("bad job"); });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
  assert(gTracker.live.size() == 2);
  assert(gTracker.doubleFreeCount == 0);

  // Case 2: Job 2 fails during upload of index -> evicted Job 1 pointers are erased from cache,
  // so Job 3 must NOT double-free them.
  M.segs[0].id = 20;
  gTracker.failAtUpload = gTracker.uploadCalls + 1;
  threw = false;
  try {
    (void)constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
  assert(gTracker.doubleFreeCount == 0);
  assert(gTracker.live.empty());

  M.segs[0].id = 30;
  gTracker.failAtUpload = -1;
  ConstraintTable t3 = constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  assert(t3.index != nullptr && t3.table != nullptr);
  assert(gTracker.doubleFreeCount == 0);
  assert(gTracker.live.size() == 2);

  // Case 3: Job 4 fails during SECOND upload() (table) -> Job 4's index buffer is freed (no leak).
  M.segs[0].id = 40;
  gTracker.failAtUpload = gTracker.uploadCalls + 2;
  threw = false;
  try {
    (void)constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
  assert(gTracker.doubleFreeCount == 0);
  assert(gTracker.live.empty());

  // Case 4: First cudaFree fails during eviction of Job 5 -> second buffer is still freed
  // (no leak) and entry is erased (no double-free on Job 6).
  M.segs[0].id = 50;
  gTracker.failAtUpload = -1;
  (void)constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  assert(gTracker.live.size() == 2);

  M.segs[0].id = 60;
  gTracker.failAtFree = gTracker.freeCount + 1;
  threw = false;
  try {
    (void)constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);
  assert(gTracker.doubleFreeCount == 0);
  assert(gTracker.live.empty());

  gTracker.failAtFree = -1;
  M.segs[0].id = 70;
  (void)constraintTableFor("site.a", "batch.contactConditioning", makeTable);
  assert(gTracker.doubleFreeCount == 0);
  assert(gTracker.live.size() == 2);

  // Clean up remaining TLS allocations before exit so LeakSanitizer is happy.
  gTracker.reset();
  std::printf("constraints_cache_test: ok\n");
  return 0;
}
