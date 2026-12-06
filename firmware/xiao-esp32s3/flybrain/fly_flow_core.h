// The fly looming circuit, per frame: T4/T5 direction cells -> LPLC2 units.
// The same arithmetic as demos/fly-flow/src/fly_flow/motion.py (FlyMotion.step with the
// benchmark's settings), on a FF_H x FF_W gray frame with values 0..1. Plain C, no Arduino:
// tests/test_fly_onboard.py compiles this file on the laptop and compares it with Python.
//
//   ff_init(memory);                  // once
//   ff_reset();                       // after every stop (filters start again)
//   ff_step(frame, &loom, &side);     // once per frame, FF_FPS times a second
//
// loom: the strongest LPLC2 unit (0 = nothing growing in view).
// side: -1 (left) .. +1 (right), where the active units are.
#pragma once
#include <math.h>
#include <string.h>
#include "fly_flow_tables.h"

#define FF_N (FF_H * FF_W)

static float ff_lp_in[FF_N];                          // photoreceptor lowpass
#define FF_LP_BYTES (sizeof(float) * FF_SUBTYPES * FF_MAX_TAPS * FF_N)  // 131 kB: give it PSRAM
static float *ff_lp;                                  // one lowpass per input of each subtype
static float ff_ch[3][FF_N];                          // ON, OFF, inverted ON
static float ff_flow[2][FF_N], ff_tmp[2][FF_N];
static unsigned char ff_started;
// what each stage did in the last frame, for a display (not used by the decision):
// mean ON and OFF contrast, mean |input| of every wire, mean response of every T4/T5 subtype,
// and the five LPLC2 units
static float ff_act_ch[2], ff_act_tap[FF_SUBTYPES][FF_MAX_TAPS], ff_act_sub[FF_SUBTYPES], ff_act_unit[5];

// mem: FF_LP_BYTES of memory that stays valid (ps_malloc on the board, a static array in tests)
static void ff_init(void *mem) { ff_lp = (float *)mem; ff_started = 0; }
static void ff_reset(void) { ff_started = 0; }

// edge pixels repeat beyond the frame, as in motion.sample()
static inline int ff_wrap(int v, int n) { return v < 0 ? 0 : v >= n ? n - 1 : v; }

// mean of f over rows y0..y1-1, cols x0..x1-1
static double ff_mean(const float *f, int y0, int y1, int x0, int x1) {
  double s = 0;
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) s += f[y * FF_W + x];
  int n = (y1 - y0) * (x1 - x0);
  return n > 0 ? s / n : 0;
}

static void ff_step(const float *frame, float *loom, float *side) {
  const int first = !ff_started;
  double act_on = 0, act_off = 0;
  // 1. photoreceptors: transient contrast, split into ON and OFF
  for (int i = 0; i < FF_N; i++) {
    if (first) ff_lp_in[i] = frame[i];
    else ff_lp_in[i] += FF_HP_ALPHA * (frame[i] - ff_lp_in[i]);
    float hp = frame[i] - ff_lp_in[i];
    ff_ch[0][i] = hp > 0 ? hp : 0;
    ff_ch[1][i] = hp < 0 ? -hp : 0;
    ff_ch[2][i] = -ff_ch[0][i];
    act_on += ff_ch[0][i];
    act_off += ff_ch[1][i];
  }
  ff_act_ch[0] = (float)(act_on / FF_N);
  ff_act_ch[1] = (float)(act_off / FF_N);
  memset(ff_flow, 0, sizeof ff_flow);
  // 2. T4a-d, T5a-d: each input read at its connectome offset, through its filter
  for (int s = 0; s < FF_SUBTYPES; s++) {
    const float px = FF_PREF[s][0], py = FF_PREF[s][1];
    double act_tap[FF_MAX_TAPS] = {0}, act_r = 0;
    for (int y = 0; y < FF_H; y++) {
      for (int x = 0; x < FF_W; x++) {
        const int i = y * FF_W + x;
        float arm[3] = {0, 0, 0};
        for (int k = 0; k < FF_NTAPS[s]; k++) {
          const ff_tap_t *t = &FF_TAPS[s][k];
          const float *c = ff_ch[t->chan];
          const int x0 = ff_wrap(x + t->ix, FF_W), x1 = ff_wrap(x + t->ix + 1, FF_W);
          const int y0 = ff_wrap(y + t->iy, FF_H), y1 = ff_wrap(y + t->iy + 1, FF_H);
          const float v = (1 - t->fx) * (1 - t->fy) * c[y0 * FF_W + x0] + t->fx * (1 - t->fy) * c[y0 * FF_W + x1] +
                          (1 - t->fx) * t->fy * c[y1 * FF_W + x0] + t->fx * t->fy * c[y1 * FF_W + x1];
          float *lp = &ff_lp[(s * FF_MAX_TAPS + k) * FF_N + i];
          *lp = first ? v : *lp + t->alpha * (v - *lp);
          const float w = t->w * *lp;
          arm[t->arm] += t->arm == 0 ? w : fabsf(w);
          act_tap[k] += fabsf(w);
        }
        // fast drive x slow facilitation / slow shunt (a three-arm correlator)
        const float r = (arm[0] > 0 ? arm[0] : 0) * arm[1] / (1 + FF_GAIN * arm[2]);
        ff_flow[0][i] += r * px;
        ff_flow[1][i] += r * py;
        act_r += r;
      }
    }
    ff_act_sub[s] = (float)(act_r / FF_N);
    for (int k = 0; k < FF_MAX_TAPS; k++) ff_act_tap[s][k] = (float)(act_tap[k] / FF_N);
  }
  ff_started = 1;
  // 3. pool the flow over 3 x 3 pixels; the outer FF_BORDER pixels are dropped (offsets wrap there)
  for (int d = 0; d < 2; d++) {
    memset(ff_tmp[d], 0, sizeof ff_tmp[d]);
    for (int y = FF_BORDER; y < FF_H - FF_BORDER; y++)
      for (int x = FF_BORDER; x < FF_W - FF_BORDER; x++) {
        float a = 0;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) a += ff_flow[d][(y + dy) * FF_W + x + dx];
        ff_tmp[d][y * FF_W + x] = a / 9.0f;
      }
  }
  // 4. LPLC2: a 2 x 2 grid of units and one in the centre; each fires only if all four of its
  //    arms see motion going OUTWARD (geometric mean), which only a growing object gives
  static const float CY[5] = {FF_H / 4.0f, FF_H / 4.0f, 3 * FF_H / 4.0f, 3 * FF_H / 4.0f, FF_H / 2.0f};
  static const float CX[5] = {FF_W / 4.0f, 3 * FF_W / 4.0f, FF_W / 4.0f, 3 * FF_W / 4.0f, FF_W / 2.0f};
  double best = 0, total = 0, weighted = 0;
  for (int u = 0; u < 5; u++) {
    const float ry = FF_H / 2.0f, rx = FF_W / 2.0f;
    int y0 = (int)fmaxf(CY[u] - ry, 0), y1 = (int)fminf(CY[u] + ry, FF_H);
    int x0 = (int)fmaxf(CX[u] - rx, 0), x1 = (int)fminf(CX[u] + rx, FF_W);
    int cy = (int)CY[u], cx = (int)CX[u];
    double a[4] = {-ff_mean(ff_tmp[0], y0, y1, x0, cx), ff_mean(ff_tmp[0], y0, y1, cx, x1),
                   -ff_mean(ff_tmp[1], y0, cy, x0, x1), ff_mean(ff_tmp[1], cy, y1, x0, x1)};
    double p = 1;
    for (int k = 0; k < 4; k++) p *= a[k] > 0 ? a[k] : 0;
    double v = pow(p, 0.25);
    ff_act_unit[u] = (float)v;
    if (v > best) best = v;
    total += v;
    weighted += v * (2.0 * CX[u] / FF_W - 1.0);
  }
  *loom = (float)best;
  *side = total > 0 ? (float)(weighted / total) : 0.0f;
}
