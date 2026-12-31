// Standalone C++17 host unit test for LF_FL_SP_CONF:
// Fresh-mask confidence.blocks.* block-sparse TriAttn on Hopper (8b/16b) & Ampere (sparsegrid80).
//
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SP_CONF=1 -DLF_FL_SP_CONF_ENV=0 af3/test_fl_sp_conf.cpp -o /tmp/test_fl_sp_conf && /tmp/test_fl_sp_conf
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -DLF_FL_SP_CONF=0 -DLF_FL_SP_CONF_ENV=0 af3/test_fl_sp_conf.cpp -o /tmp/test_fl_sp_conf_off && /tmp/test_fl_sp_conf_off
#include "src/sp_conf.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

static_assert(std::is_nothrow_destructible_v<sp_conf::Guard>,
              "sp_conf::Guard must be noexcept-destructible");

namespace {

sp_conf::CommonGate makeValidCommon(int n = 1024) {
  sp_conf::CommonGate g{};
  g.enabled = true;
  g.sparseAllowed = true;
  g.approx2 = true;
  g.allowApprox = true;
  g.fast = true;
  g.confHalf = true;
  g.trunkPair16 = true;
  g.structural = false;
  g.sharded = false;
  g.world = 1;
  g.hasShardedConf = false;
  g.hf3 = false;
  g.parallelPairformer = false;
  g.bf16TriAttBias = false;
  g.maskAllOnes = true;
  g.pairMaskNull = true;
  g.pvHaccOff = false;
  g.pvHaccHold = false;
  g.confC = 128;
  g.confHeads = 4;
  g.confDim = 32;
  g.confBlocks = 4;
  g.allBlockDimsMatch = true;
  g.n = n;
  return g;
}

sp_conf::HopperGate makeValidHopper(bool fp8, int n = 1024) {
  sp_conf::HopperGate h{};
  h.common = makeValidCommon(n);
  h.hopperKernels = true;
  h.seerCompiled = true;
  h.fp8Asked = fp8;
  h.fp8PhaseMatches = true;
  h.shortPair128 = false;
  h.hasAsymId = true;
  h.seer8Compiled = true;
  h.seer16Compiled = true;
  h.pv8tRefused = false;
  h.pv8tWillConsume = true;
  h.kv16PackWillConsume = true;
  h.minN8 = 900;
  h.short8Allowed = false;
  h.minN16 = 961;
  h.maxN = 4096;
  return h;
}

sp_conf::AmpereGate makeValidAmpere(int n = 800) {
  sp_conf::AmpereGate a{};
  a.common = makeValidCommon(n);
  a.sparseGrid80Compiled = true;
  a.hopperKernels = false;
  a.wideOn = true;
  a.wideDeviceOk = true;
  a.wideAdaptSkipConf = false;
  a.wideMinN = 600;
  a.wideKKeep = (n >= 1537) ? 192 : 128;
  a.beanOn = false;
  a.beanArchOk = false;
  a.beanMinN = 600;
  a.beanKKeep = 128;
  a.bk = 8;
  a.maxNkBlk = 512;
  return a;
}

void testCompileSwitchesAndEnv() {
#if LF_FL_SP_CONF == 0
  assert(!sp_conf::enabled());
#elif LF_FL_SP_CONF_ENV == 0
  assert(sp_conf::enabled());
#else
  const char* ev = std::getenv("AF3_FL_SP_CONF");
  assert(sp_conf::enabled() == sp_conf::parseEnvFlag(ev));
#endif
  // Pure env flag parser semantics
  assert(sp_conf::parseEnvFlag(nullptr) == true);
  assert(sp_conf::parseEnvFlag("") == false);
  assert(sp_conf::parseEnvFlag("0") == false);
  assert(sp_conf::parseEnvFlag(" 0") == false);
  assert(sp_conf::parseEnvFlag("\t-0") == false);
  assert(sp_conf::parseEnvFlag("+000") == false);
  assert(sp_conf::parseEnvFlag("abc") == false);
  assert(sp_conf::parseEnvFlag("1") == true);
  assert(sp_conf::parseEnvFlag("2") == true);
  assert(sp_conf::parseEnvFlag(" 1 ") == true);
  assert(sp_conf::parseEnvFlag("-1") == true);
  assert(sp_conf::parseEnvFlag("+7") == true);
  assert(sp_conf::parseEnvFlag("001") == true);
}

void testPrefixParsing() {
  int blk = -99;
  // Valid confidence.blocks.0..3 (both bare block prefix and pairAttention{1,2})
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.0", &blk) && blk == 0);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.1", &blk) && blk == 1);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.2", &blk) && blk == 2);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.3", &blk) && blk == 3);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.0.pairAttention1", &blk) && blk == 0);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.0.pairAttention2", &blk) && blk == 0);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.1.pairAttention1", &blk) && blk == 1);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.2.pairAttention2", &blk) && blk == 2);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.3.pairAttention1", &blk) && blk == 3);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.12.pairAttention2", &blk) && blk == 12);
  assert(sp_conf::isConfidenceBlockPrefix("confidence.blocks.0", nullptr));

  // Rejected malformed, negative, non-canonical, and non-confidence prefixes
  const char* bad[] = {
      nullptr,
      "",
      "confidence.blocks",
      "confidence.blocks.",
      "confidence.blocks.-1",
      "confidence.blocks.-1.pairAttention1",
      "confidence.blocks.+0",
      "confidence.blocks.+0.pairAttention1",
      "confidence.blocks.00",
      "confidence.blocks.01",
      "confidence.blocks.01.pairAttention1",
      "confidence.blocks.999999999999",
      "confidence.blocks.999999999999.pairAttention1",
      "confidence.blocks.0.",
      "confidence.blocks.0a",
      "confidence.blocks.0_extra",
      "confidence.blocks.0~c128",
      "confidence.blocks.0.pairAttention0",
      "confidence.blocks.0.pairAttention3",
      "confidence.blocks.0.pairAttention1.extra",
      "confidence.blocks.0.singleAttention",
      "confidence.blocks.0.pairTransition",
      "confidence.blocks.0.triangleMultiplicationIncoming",
      "confidence.decoder.blocks.0",
      "confidence.decoder.blocks.0.pairAttention1",
      "ddeConfidence.blocks.0",
      "ddeConfidence.blocks.0.pairAttention1",
      "trunk.pairformerBlocks.0",
      "trunk.pairformerBlocks.0.pairAttention1",
      "trunk.pairformerBlocks.2.pairAttention1",
      "trunk.msaBlocks.0.pairAttention1",
      "trunk.template.blocks.0.pairAttention1",
      "xconfidence.blocks.0",
  };
  for (const char* s : bad) {
    blk = 42;
    assert(!sp_conf::isConfidenceBlockPrefix(s, &blk));
    assert(blk == -1);
  }
}

void testStrictGatingAndDims() {
  // Baseline valid
  assert(sp_conf::hopperEligible(makeValidHopper(true, 1024)));
  assert(sp_conf::hopperEligible(makeValidHopper(false, 1024)));
  assert(sp_conf::ampereEligible(makeValidAmpere(800)));

  // Flip every CommonGate requirement and verify BOTH H100 (8b & 16b) and A100 reject
  auto checkCommonReject = [](auto mutate) {
    auto h8 = makeValidHopper(true, 1024);
    mutate(h8.common);
    assert(!sp_conf::hopperEligible(h8));

    auto h16 = makeValidHopper(false, 1024);
    mutate(h16.common);
    assert(!sp_conf::hopperEligible(h16));

    auto a = makeValidAmpere(1024);
    mutate(a.common);
    assert(!sp_conf::ampereEligible(a));
  };

  checkCommonReject([](sp_conf::CommonGate& c) { c.enabled = false; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.sparseAllowed = false; });      // --spatt required
  checkCommonReject([](sp_conf::CommonGate& c) { c.approx2 = false; });            // --approx=2 required
  checkCommonReject([](sp_conf::CommonGate& c) { c.allowApprox = false; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.fast = false; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.confHalf = false; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.trunkPair16 = false; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.structural = true; });          // OpenDDE excluded
  checkCommonReject([](sp_conf::CommonGate& c) { c.sharded = true; });             // sharded excluded
  checkCommonReject([](sp_conf::CommonGate& c) { c.world = 2; });                  // multi-GPU excluded
  checkCommonReject([](sp_conf::CommonGate& c) { c.hasShardedConf = true; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.hf3 = true; });                 // HelixFold3 excluded
  checkCommonReject([](sp_conf::CommonGate& c) { c.parallelPairformer = true; });  // Chai-1 excluded
  checkCommonReject([](sp_conf::CommonGate& c) { c.bf16TriAttBias = true; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.pvHaccOff = true; });           // pvRedo/WideRetry excluded
  checkCommonReject([](sp_conf::CommonGate& c) { c.pvHaccHold = true; });

  // Non-standard C / H / D dims must safely stay dense
  for (int badC : {0, 64, 192, 256, 320, 384, 448, 512}) {
    checkCommonReject([badC](sp_conf::CommonGate& c) { c.confC = badC; });
  }
  for (int badH : {0, 1, 2, 8, 12, 16}) {
    checkCommonReject([badH](sp_conf::CommonGate& c) { c.confHeads = badH; });
  }
  for (int badD : {0, 16, 48, 64}) {
    checkCommonReject([badD](sp_conf::CommonGate& c) { c.confDim = badD; });
  }
  checkCommonReject([](sp_conf::CommonGate& c) { c.confBlocks = 0; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.allBlockDimsMatch = false; });
  checkCommonReject([](sp_conf::CommonGate& c) { c.n = 0; });
}

void testHopperEligibility() {
  // 8-bit N boundaries (default MIN_N = 900, MAX_N = 4096)
  assert(!sp_conf::hopperEligible(makeValidHopper(true, 899)));
  assert(sp_conf::hopperEligible(makeValidHopper(true, 900)));
  assert(sp_conf::hopperEligible(makeValidHopper(true, 2048)));
  assert(sp_conf::hopperEligible(makeValidHopper(true, 4096)));
  assert(!sp_conf::hopperEligible(makeValidHopper(true, 4097)));

  // 8-bit short band (577..768) only when explicitly allowed
  {
    auto h = makeValidHopper(true, 640);
    assert(!sp_conf::hopperEligible(h));
    h.short8Allowed = true;
    assert(sp_conf::hopperEligible(h));
  }

  // 16-bit N boundaries (default MIN_N = 961, MAX_N = 4096)
  assert(!sp_conf::hopperEligible(makeValidHopper(false, 960)));
  assert(sp_conf::hopperEligible(makeValidHopper(false, 961)));
  assert(sp_conf::hopperEligible(makeValidHopper(false, 2048)));
  assert(sp_conf::hopperEligible(makeValidHopper(false, 4096)));
  assert(!sp_conf::hopperEligible(makeValidHopper(false, 4097)));

  // Hopper-specific rejection conditions
  {
    auto h = makeValidHopper(true, 1024);
    h.common.maskAllOnes = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.hopperKernels = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.seerCompiled = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.fp8PhaseMatches = false;  // e.g. LF_OB0_CONF16 mismatch
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.shortPair128 = true;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.hasAsymId = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.pv8tRefused = true;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.pv8tWillConsume = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(true, 1024);
    h.seer8Compiled = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(false, 1024);
    h.kv16PackWillConsume = false;
    assert(!sp_conf::hopperEligible(h));
  }
  {
    auto h = makeValidHopper(false, 1024);
    h.seer16Compiled = false;
    assert(!sp_conf::hopperEligible(h));
  }
}

void testAmpereEligibilityAndPrefixBypass() {
  // A100 wide path: MIN_N = 600, MAX_N = 4096
  assert(!sp_conf::ampereEligible(makeValidAmpere(599)));
  assert(sp_conf::ampereEligible(makeValidAmpere(600)));
  assert(sp_conf::ampereEligible(makeValidAmpere(1400)));
  assert(sp_conf::ampereEligible(makeValidAmpere(1537)));
  assert(sp_conf::ampereEligible(makeValidAmpere(4096)));
  assert(!sp_conf::ampereEligible(makeValidAmpere(4097)));

  // Mutual exclusion with Hopper
  {
    auto a = makeValidAmpere(1000);
    a.hopperKernels = true;
    assert(!sp_conf::ampereEligible(a));
  }
  // Mask handling: MASK_ALL_ONES || !t.pairMask
  {
    auto a = makeValidAmpere(1000);
    a.common.maskAllOnes = false;
    a.common.pairMaskNull = true;
    assert(sp_conf::ampereEligible(a));
    a.common.pairMaskNull = false;
    assert(!sp_conf::ampereEligible(a));
  }
  // Respect LF_SPARSE_GRID80_ADAPT_SKIP_CONF
  {
    auto a = makeValidAmpere(1000);
    a.wideAdaptSkipConf = true;
    assert(!sp_conf::ampereEligible(a));
  }
  // Bean fallback when wide is off
  {
    auto a = makeValidAmpere(599);
    a.wideOn = false;
    a.beanOn = true;
    a.beanArchOk = true;
    assert(!sp_conf::ampereEligible(a));
    a.common.n = 600;
    assert(sp_conf::ampereEligible(a));
    a.beanArchOk = false;
    assert(!sp_conf::ampereEligible(a));
  }

  // amperePre behavior when disarmed vs armed
  sp_conf::STATE = {};
  const char* c0 = "confidence.blocks.0.pairAttention1";
  const char* c1 = "confidence.blocks.1.pairAttention2";
  const char* t0 = "trunk.pairformerBlocks.0.pairAttention1";
  const char* d0 = "ddeConfidence.blocks.0.pairAttention1";
  assert(sp_conf::amperePre(c0, 128, 4, 32) == c0);

  sp_conf::STATE.ampereArmed = true;
  assert(sp_conf::amperePre(c0, 128, 4, 32) == nullptr);
  assert(sp_conf::amperePre(c1, 128, 4, 32) == nullptr);
  // Non-confidence or wrong dims remain untouched
  assert(sp_conf::amperePre(t0, 128, 4, 32) == t0);
  assert(sp_conf::amperePre(d0, 128, 4, 32) == d0);
  assert(sp_conf::amperePre(c0, 256, 4, 32) == c0);
  assert(sp_conf::amperePre(c0, 128, 8, 32) == c0);
  assert(sp_conf::amperePre(c0, 128, 4, 64) == c0);
  sp_conf::STATE = {};
}

void testSeerLayoutAndChainFloor() {
  constexpr size_t kSpBuf64 = 16u * sizeof(uint32_t) + 1024u * 4u * 64u * sizeof(uint64_t);
  static_assert(kSpBuf64 == 2097216u);
  // N = 900 -> T = 15 -> elems = 900 * 15 * 128 = 1,728,000 -> 2*elems*2 = 6,912,000
  assert(sp_conf::seer16Elems(900) == 1728000u);
  assert(sp_conf::seer16Bytes(900, 4u, 64u, kSpBuf64) == 6912000u + 65536u + 2097216u);
  // N = 4096 -> T = 64 -> elems = 4096 * 64 * 128 = 33,554,432 -> 2*elems*2 = 134,217,728
  assert(sp_conf::seer16Elems(4096) == 33554432u);
  assert(sp_conf::seer16Bytes(4096, 4u, 64u, kSpBuf64) == 134217728u + 65536u + 2097216u);

  // Chain floor mask tests
  assert(sp_conf::computeChainFloorMask(nullptr, 128) == 0ull);
  assert(sp_conf::computeChainFloorMask(nullptr, 0) == 0ull);

  // Single 128-token polymer: tiles 0 and 1 are both full unmixed -> floor == 0
  std::vector<int> poly(128, 1);
  assert(sp_conf::computeChainFloorMask(poly.data(), 128) == 0ull);

  // 128-token polymer + 5-token ligand at [128..132]: tile 2 is partial -> pins tile 2
  std::vector<int> withLig = poly;
  for (int i = 0; i < 5; ++i) withLig.push_back(2);
  assert(sp_conf::computeChainFloorMask(withLig.data(), (int)withLig.size()) == (1ull << 2));

  // 2-token ion at [0..1] (chain 9) + polymer at [2..127] (chain 1):
  // chain 1 has full tile 1; chain 9 has no full tile -> pins tile 0 only
  std::vector<int> withIon(128, 1);
  withIon[0] = 9; withIon[1] = 9;
  assert(sp_conf::computeChainFloorMask(withIon.data(), 128) == (1ull << 0));

  // Short peptide spanning tile boundary [50..79] (chain 5) inside 192-token complex:
  // chain 1 has full tile 2; chain 5 touches tiles 0 and 1 with no full tile -> pins tiles 0 and 1
  std::vector<int> spanning(192, 1);
  for (int i = 50; i < 80; ++i) spanning[i] = 5;
  assert(sp_conf::computeChainFloorMask(spanning.data(), 192) == ((1ull << 0) | (1ull << 1)));
}

int gClearMetaCalls = 0;
void mockClearSeerMeta() noexcept { ++gClearMetaCalls; }

void testGuardNormalUnwindAndServeCleanup() {
  sp_conf::STATE = {};
  gClearMetaCalls = 0;

  bool sparsePass = false;
  bool seerReady = true;
  uint64_t chainFloor = 0ull;
  bool bytes16Model = true;

  sp_conf::HostBindings hb{};
  hb.sparsePass = &sparsePass;
  hb.seerReady = &seerReady;
  hb.chainFloorMask = &chainFloor;
  hb.bytes16Model = &bytes16Model;
  hb.clearSeerMeta = &mockClearSeerMeta;

  int dummyBuf1 = 1, dummyBuf2 = 2, dummyBuf3 = 3;

  // 1. Normal Hopper 8b lifecycle (disableBytes16 = false)
  {
    int freedCount = 0;
    void* freedPtr = nullptr;
    {
      sp_conf::Guard g;
      g.armHopper(&dummyBuf1, 0x14ull, /*disableBytes16=*/false, hb);
      assert(g.active && g.hopper && !g.ampere);
      assert(sp_conf::STATE.hopperArmed);
      assert(sp_conf::hopperBlockEligible("confidence.blocks.0"));
      assert(sp_conf::hopperBlockEligible("confidence.blocks.3.pairAttention2"));
      assert(!sp_conf::hopperBlockEligible("trunk.pairformerBlocks.2"));
      assert(sparsePass == true);
      assert(seerReady == false);
      assert(chainFloor == 0x14ull);
      assert(bytes16Model == true);

      g.finish([&](void* p) { ++freedCount; freedPtr = p; });
      assert(freedCount == 1 && freedPtr == &dummyBuf1);
      assert(!g.active && !g.hopper);
      assert(!sp_conf::STATE.hopperArmed);
      assert(!sp_conf::hopperBlockEligible("confidence.blocks.0"));
      assert(sparsePass == false);
      assert(seerReady == false);
      assert(chainFloor == 0ull);
      assert(bytes16Model == true);
      assert(gClearMetaCalls == 1);
      assert(sp_conf::STATE.pendingSeerFree == nullptr);
    }
    // Destructor after finish() must be a clean no-op
    assert(freedCount == 1);
    assert(gClearMetaCalls == 1);
    assert(sp_conf::STATE.pendingSeerFree == nullptr);
  }

  // 2. Normal Hopper 16b lifecycle (disableBytes16 = true -> saves & restores bytes16Model)
  {
    bytes16Model = true;
    int freedCount = 0;
    {
      sp_conf::Guard g;
      g.armHopper(&dummyBuf2, 0x2ull, /*disableBytes16=*/true, hb);
      assert(bytes16Model == false);
      assert(sparsePass == true);
      g.finish([&](void* p) { assert(p == &dummyBuf2); ++freedCount; });
      assert(bytes16Model == true);
      assert(sparsePass == false);
      assert(freedCount == 1);
    }
    assert(bytes16Model == true);
    assert(sp_conf::STATE.pendingSeerFree == nullptr);
  }

  // 3. Exception unwinding (--serve JobFailure mid-confidence):
  //    ~Guard() noexcept must NOT touch CUDA, must disarm ALL flags + restore bytes16Model,
  //    and must defer buffer ownership to STATE.pendingSeerFree until --serve drains after sync.
  {
    bytes16Model = true;
    const int clearBefore = gClearMetaCalls;
    bool caught = false;
    try {
      sp_conf::Guard g;
      g.armHopper(&dummyBuf3, 0x9ull, /*disableBytes16=*/true, hb);
      seerReady = true;  // simulate mid-block throw between tout90 and flash90
      assert(sp_conf::STATE.hopperArmed);
      assert(bytes16Model == false);
      throw std::runtime_error("simulated --serve JobFailure");
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
    assert(!sp_conf::STATE.hopperArmed);
    assert(!sp_conf::STATE.ampereArmed);
    assert(sparsePass == false);
    assert(seerReady == false);
    assert(chainFloor == 0ull);
    assert(bytes16Model == true);
    assert(gClearMetaCalls == clearBefore + 1);
    assert(sp_conf::STATE.pendingSeerFree == &dummyBuf3);

    // Simulated --serve failed-job cleanup after cudaDeviceSynchronize()
    int serveFreed = 0;
    void* servePtr = nullptr;
    sp_conf::drainPending([&](void* p) { ++serveFreed; servePtr = p; });
    assert(serveFreed == 1 && servePtr == &dummyBuf3);
    assert(sp_conf::STATE.pendingSeerFree == nullptr);

    // Second drain (e.g. next job start) is a clean no-op
    sp_conf::drainPending([&](void*) { ++serveFreed; });
    assert(serveFreed == 1);
  }

  // 4. Ampere normal + unwinding lifecycle
  {
    {
      sp_conf::Guard g;
      g.armAmpere();
      assert(g.active && g.ampere && !g.hopper);
      assert(sp_conf::STATE.ampereArmed);
      int syncCalled = 0;
      g.finish([&](void*) { ++syncCalled; });
      assert(syncCalled == 0);
      assert(!sp_conf::STATE.ampereArmed);
    }
    bool caught = false;
    try {
      sp_conf::Guard g;
      g.armAmpere();
      assert(sp_conf::STATE.ampereArmed);
      throw std::runtime_error("simulated A100 JobFailure");
    } catch (const std::runtime_error&) {
      caught = true;
    }
    assert(caught);
    assert(!sp_conf::STATE.ampereArmed);
    assert(sp_conf::STATE.pendingSeerFree == nullptr);
  }
}

}  // namespace

int main() {
  testCompileSwitchesAndEnv();
  testPrefixParsing();
  testStrictGatingAndDims();
  testHopperEligibility();
  testAmpereEligibilityAndPrefixBypass();
  testSeerLayoutAndChainFloor();
  testGuardNormalUnwindAndServeCleanup();
  std::printf("test_fl_sp_conf: ALL PASSED (LF_FL_SP_CONF=%d LF_FL_SP_CONF_ENV=%d)\n",
              LF_FL_SP_CONF, LF_FL_SP_CONF_ENV);
  return 0;
}
