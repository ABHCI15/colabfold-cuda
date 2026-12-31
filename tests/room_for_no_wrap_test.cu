// nvcc -std=c++17 -O2 -Iaf3/src tests/room_for_no_wrap_test.cu -lcublas -lcublasLt -o /tmp/room_for_no_wrap_test
//
// roomFor answers "would `bytes` more fit with an eighth of the card to spare". The sum it compares,
// `bytes + spareKept(t, 8) + LEVER_FLOOR`, is size_t: a request within that spare of SIZE_MAX wraps and the
// comparison reads as ROOM FOR AN IMPOSSIBLE REQUEST - the worst direction, since a "yes" is what grows a
// buffer. mpfaWholeRowsFit guards the same sum twice (mx8grid12host.cuh); roomFor did not.
//
// Not reachable from a job today: both callers that subtract guard their own underflow
// (diffusion.cuh "need > held ? need - held : 0", af3.cu "biasB > pairB ? biasB - pairB : 0"), and no real
// tensor comes within an exabyte of the ceiling. This holds the invariant for the caller that does not.
#include "common.cuh"
#include <cstdio>

int main() {
  size_t f = 0, t = 0;
  ++MEM_GEN;
  deviceMemInfo(&f, &t);
  if (t == 0) { std::fputs("no device total to ask against\n", stderr); return 1; }
  const size_t keep = spareKept(t, 8) + LEVER_FLOOR;

  // the ordinary answers must not move: nothing fits nowhere, a card's worth of request does not fit
  if (!roomFor(0)) { std::fputs("roomFor(0) must be yes: nothing always fits\n", stderr); return 1; }
  if (roomFor(t * 2)) { std::fputs("roomFor(twice the card) must be no\n", stderr); return 1; }

  // and a request that would wrap the sum must be refused, not granted
  for (size_t bytes : {SIZE_MAX, SIZE_MAX - 1024, SIZE_MAX - keep + 1}) {
    if (roomFor(bytes)) {
      std::fprintf(stderr, "roomFor(%zu) said yes: %zu + %zu wrapped, so an impossible request reads as room\n",
                   bytes, bytes, keep);
      return 1;
    }
  }
  std::puts("room_for_no_wrap_test: ok");
  return 0;
}
