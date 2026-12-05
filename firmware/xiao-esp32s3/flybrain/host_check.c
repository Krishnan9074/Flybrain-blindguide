// Laptop harness for tests/test_fly_onboard.py: frames (float32, FF_H x FF_W) on stdin,
// "loom side" per frame on stdout. A frame of all -1 means "reset the circuit".
#include <stdio.h>
#include "fly_flow_core.h"

int main(void) {
  static float frame[FF_N];
  float loom, side;
  static float mem[FF_SUBTYPES * FF_MAX_TAPS * FF_N];
  ff_init(mem);
  while (fread(frame, sizeof(float), FF_N, stdin) == FF_N) {
    if (frame[0] == -1.0f && frame[FF_N - 1] == -1.0f) { ff_reset(); continue; }
    ff_step(frame, &loom, &side);
    printf("%.9g %.9g\n", loom, side);
  }
  return 0;
}
