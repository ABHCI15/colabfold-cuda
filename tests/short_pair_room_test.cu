// nvcc -std=c++17 -O2 -Iaf3/src tests/short_pair_room_test.cu -lcublas -lcublasLt -o /tmp/short_pair_room_test
#include "common.cuh"

int main() {
  constexpr size_t pairs = 64 * 64;
  constexpr int channels = 128;
  SHORT_PAIR_TIMES = 18;
  // Guarantee enough synthetic room for this pair regardless of other users of the card.
  MEM_RESERVE = 1;
  LASTING_BYTES = pairs * channels * sizeof(float) * 18 + 1;
  SHORT_PAIR_COLD_KEEP = shortPairRoomHere();
  if (shortPairRoomHere() != 0 || !shortPair(pairs, channels)) {
    std::fputs("expected the first request to have no room\n", stderr);
    return 1;
  }
  SHORT_PAIR_COLD_KEEP = 0;
  if (!shortPair(pairs, channels)) {
    std::fputs("the same job discarded its first room measurement\n", stderr);
    return 1;
  }
  SHORT_PAIR_OWN = 0;  // The next job measures its own room.
  if (shortPair(pairs, channels)) {
    std::fputs("the next job did not see the available room\n", stderr);
    return 1;
  }
  std::puts("short_pair_room_test: ok");
  return 0;
}
