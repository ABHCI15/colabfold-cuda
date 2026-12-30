// nvcc -std=c++17 -O1 --default-stream per-thread -Iaf3/src tests/scratch_capture_promotion_test.cu -o /tmp/scratch-promotion
#include "common.cuh"
#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

static bool hasPrivateProduct() {
  auto found = SCRATCH.find("tri.prod");
  return found != SCRATCH.end() && found->second.first;
}

int main() {
  SHARED_FAMILIES = {"tri."};
  // With the normal 32 MiB threshold these are the generic f32 triangle product
  // sizes for 256 x 256 pairs, first 64 then 128 channels.
  const size_t trunkElems = SHARED_MIN / sizeof(float);
  const size_t templateElems = trunkElems / 2;
  auto* small = scratch<float>("tri.prod", templateElems);
  require(small && heldAs("tri.prod") == "tri.prod", "expected private template product");
  auto* shared = scratch<float>("tri.prod", trunkElems);
  require(shared && heldAs("tri.prod") != "tri.prod", "expected a shared trunk product");
  require(!hasPrivateProduct(), "promotion retained the private allocation");

  // A distinct private request, also given back eagerly, must be restored.
  scratch<char>("tri.private", 17);
  releaseScratch({"tri.private"});
  require(sizeScratchForCapture(), "capture sizing failed");
  require(!hasPrivateProduct(), "capture sizing recreated a retired private allocation");
  require(SCRATCH.at("tri.private").first && SCRATCH.at("tri.private").second == 17, "missing private allocation");
  require(scratch<float>("tri.prod", templateElems) == shared, "smaller request lost its shared slot");
  forgetScratch();
  std::puts("PASS private-to-shared capture sizing");
  return 0;
}
