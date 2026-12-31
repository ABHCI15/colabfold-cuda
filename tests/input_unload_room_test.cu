// nvcc -std=c++17 -O2 -Iaf3/src tests/input_unload_room_test.cu -lcublas -lcublasLt -o /tmp/input_unload_room_test
#include "common.cuh"

int main() {
  Model model;
  for (int mask = 0; mask < 8; ++mask) {
    Segment& s = model.segs.emplace_back();
    s.halfMirrors["unused"] = nullptr;
    if (mask & 4) CK(devMalloc(&s.resident, 2048));
    if (mask & 1) CK(devMalloc(&s.device, 4096));
    if (mask & 2) CK(devMalloc(&s.halfMirrors["input"], 2048));
    size_t freeBytes, totalBytes;
    deviceMemInfo(&freeBytes, &totalBytes);
    const auto observed = MEM_GEN;
    model.unload(0);
    if ((MEM_GEN != observed) != (mask != 0)) {
      std::fprintf(stderr, "unexpected memory snapshot validity after unloading input (mask %d)\n", mask);
      return 1;
    }
  }
  std::puts("input_unload_room_test: ok");
  return 0;
}
