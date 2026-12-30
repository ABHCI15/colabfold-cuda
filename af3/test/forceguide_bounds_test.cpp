// Regression tests for float-to-slot validation, non-finite radius rejection,
// and steric grid bounds/termination in af3/src/forceguide.cuh.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#define LF_BOLTZ2_FORCE 1
#define LF_PHYS_GUIDE 1
#define LF_TLS

struct JobFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

static void lfFailJob(const std::string& msg) { throw JobFailure(msg); }

struct MockSeg {
  long id = 0;
};

struct MockRef {
  size_t seg = 0;
};

struct MockModel {
  std::vector<MockSeg> segs{{1}};
  std::map<std::string, double> metas;
  std::map<std::string, std::vector<float>> floats;
  std::map<std::string, std::vector<int>> ints;

  void nextJob() {
    segs[0].id += 1;
    metas.clear();
    floats.clear();
    ints.clear();
  }

  bool has(const std::string& k) const {
    return floats.count(k) || ints.count(k);
  }
  size_t len(const std::string& k) const {
    auto fi = floats.find(k);
    if (fi != floats.end()) return fi->second.size();
    auto ii = ints.find(k);
    if (ii != ints.end()) return ii->second.size();
    return 0;
  }
  double meta(const std::string& k) const {
    auto it = metas.find(k);
    return it == metas.end() ? 0.0 : it->second;
  }
  const float* f(const std::string& k) const { return floats.at(k).data(); }
  const int* i(const std::string& k) const { return ints.at(k).data(); }
  MockRef at(const std::string&) const { return MockRef{0}; }
};

static MockModel M;
static int STREAM = 0;
enum MockMemcpyKind { cudaMemcpyDeviceToHost = 0, cudaMemcpyHostToDevice = 1 };
static int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, MockMemcpyKind, int) {
  if (bytes) std::memcpy(dst, src, bytes);
  return 0;
}
static int cudaStreamSynchronize(int) { return 0; }
#define CK(x) do { (void)(x); } while (0)
template <class T>
static T* scratch(const char*, size_t n) {
  static std::vector<T> buf;
  buf.assign(n, T{});
  return buf.data();
}

#include "../src/forceguide.cuh"

static int fail(const char* what) {
  std::fprintf(stderr, "forceguide_bounds_test: FAIL: %s\n", what);
  return 1;
}

template <class Fn>
static bool throwsJobFailure(Fn&& fn) {
  try {
    fn();
  } catch (const JobFailure&) {
    return true;
  }
  return false;
}

static void setupBaseBatch(double tokens = 2.0, double dense = 4.0) {
  M.nextJob();
  M.metas["batch.tokens"] = tokens;
  M.metas["batch.dense"] = dense;
  M.ints["batch.asymId"] = {0, 1};
}

int main() {
  const float nanf_v = std::numeric_limits<float>::quiet_NaN();
  const float inff_v = std::numeric_limits<float>::infinity();

  // 1. pairs(): fractional, NaN, +inf, and huge float slots/groups and NaN thresholds must be rejected.
  {
    setupBaseBatch(2.0, 4.0);  // 8 slots
    M.floats["batch.forcePairs"] = {0.5f, 1.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted fractional atom slot 0.5f");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {nanf_v, 1.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted NaN atom slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {1e30f, 1.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted 1e30f atom slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.0f, 1.0f};
    M.floats["batch.forcePairThreshold"] = {nanf_v};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    if (!throwsJobFailure([] { (void)lf::force::pairs(); }))
      return fail("pairs() accepted NaN threshold");

    // Valid pair still works.
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.forcePairs"] = {0.0f, 5.0f};
    M.floats["batch.forcePairThreshold"] = {6.0f};
    M.floats["batch.forcePairGroup"] = {0.0f};
    M.floats["batch.forcePairNegation"] = {1.0f};
    const auto& p = lf::force::pairs();
    if (!p.any || p.a.size() != 1 || p.a[0] != 0 || p.b[0] != 5 || p.groups != 1)
      return fail("pairs() failed on valid input");
  }

  // 2. planars(): out-of-range slot (>= slots) and +inf (where +inf == floor(+inf)) must be rejected.
  {
    setupBaseBatch(2.0, 4.0);  // 8 slots
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, 99.f};
    if (!throwsJobFailure([] { (void)lf::force::planars(); }))
      return fail("planars() accepted out-of-range slot 99");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, inff_v};
    if (!throwsJobFailure([] { (void)lf::force::planars(); }))
      return fail("planars() accepted +inf slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.planarIndex"] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    const auto& pl = lf::force::planars();
    if (!pl.any || pl.six.size() != 6 || pl.six[5] != 5)
      return fail("planars() failed on valid input");
  }

  // 3. stereos(), chirals(), conns(): fractional/huge/odd-length inputs must be rejected cleanly.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.stereoIndex"] = {0.f, 1.f, 2.f, 1e30f};
    M.floats["batch.stereoOrient"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::stereos(); }))
      return fail("stereos() accepted 1e30f slot");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.chiralIndex"] = {0.f, 1.f, 2.5f, 3.f};
    M.floats["batch.chiralOrient"] = {1.f};
    if (!throwsJobFailure([] { (void)lf::force::chirals(); }))
      return fail("chirals() accepted fractional slot 2.5f");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.connectedPairs"] = {0.f, 1.f, 2.f};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() accepted odd-length connectedPairs");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.connectedPairs"] = {0.f, inff_v};
    if (!throwsJobFailure([] { (void)lf::force::conns(); }))
      return fail("conns() accepted +inf connectedPairs slot");
  }

  // 4. vdw(): +inf and negative radii must be rejected.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, inff_v, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    if (!throwsJobFailure([] { (void)lf::force::vdw(); }))
      return fail("vdw() accepted +inf atom radius");

    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, -1.0f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    if (!throwsJobFailure([] { (void)lf::force::vdw(); }))
      return fail("vdw() accepted negative atom radius");
  }

  // 5. buildStericList(): non-finite and extreme finite coordinates must terminate safely without UB.
  {
    setupBaseBatch(2.0, 4.0);
    M.floats["batch.vdwRadius"] = {1.7f, 1.5f, 0.f, 0.f, 1.7f, 1.5f, 0.f, 0.f};
    const auto& vd = lf::force::vdw();
    if (!vd.any || vd.live.size() != 4) return fail("vdw() failed on valid 2-chain input");

    // Non-finite coordinate: must mark list invalid and return immediately (base hung in infinite loop).
    {
      std::vector<float> x(8 * 3, 0.f);
      std::vector<double> upd(8 * 3, 0.0);
      x[0] = inff_v;
      lf::force::StericList L;
      L.valid = true;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), upd.data(), 1.15);
      if (L.valid) return fail("buildStericList marked non-finite coordinates valid");
    }

    // Extreme finite coordinates where hi - lo overflows double to +inf: must fall back to 1x1x1 grid cleanly.
    {
      std::vector<float> x(8 * 3, 0.f);
      std::vector<double> upd(8 * 3, 0.0);
      upd[0 * 3 + 0] = -1e308;
      upd[1 * 3 + 0] = 1e308;
      upd[4 * 3 + 0] = 0.0;
      upd[5 * 3 + 0] = 1.0;
      lf::force::StericList L;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), upd.data(), 1.15);
      if (!L.valid) return fail("buildStericList failed on extreme finite coordinates");
    }

    // Normal close cross-chain pair is detected as expected.
    {
      std::vector<float> x(8 * 3, 0.f);
      std::vector<double> upd(8 * 3, 0.0);
      x[0 * 3 + 0] = 0.0f;
      x[1 * 3 + 0] = 1.5f;
      x[4 * 3 + 0] = 0.5f;
      x[5 * 3 + 0] = 20.0f;
      lf::force::StericList L;
      lf::force::buildStericList(L, vd, lf::force::BOLTZ2_GUIDANCE, x.data(), upd.data(), 1.15);
      if (!L.valid || L.a.empty()) return fail("buildStericList missed normal close cross-chain pair");
    }
  }

  std::printf("forceguide_bounds_test: ok\n");
  return 0;
}
