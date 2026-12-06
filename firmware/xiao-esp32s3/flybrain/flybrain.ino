// flybrain: the fly's looming circuit running on the XIAO ESP32-S3 Sense, on the dog's head.
//
// Camera (96 x 96 gray) -> 32 x 32 -> T4/T5 -> LPLC2 (fly_flow_core.h, wired from FlyWire)
// -> giant-fibre integration -> stop threshold. Nothing leaves the board but short lines of
// text: no pictures, so Bluetooth is enough. The same lines go out three ways:
//
//   Bluetooth LE   device "flybrain-XXXX", Nordic-UART style service: lines are notified on
//                  6E400003-..., commands (ending in a newline) are written to 6E400002-...
//   USB serial     the same lines, the same commands (for the bench)
//   Wired to dog   D6 (TX) -> the dog's RX2, D7 (RX) <- TX2, 115200 baud: on a stop the board
//                  itself sends kbkF, then kup (then kwkF when walking is on). No laptop needed.
//
// Lines the board sends (one per line, all start with @FF):
//   @FF hello <version> <wiring variant>
//   @FF state calibrating | watching | walking        and, once known:  thr <threshold>
//   @FF stop <count> <side -1..1> <seconds to contact, or -1> <loom> <threshold>
//   @FF n <ON> <OFF> <32 wires> <8 subtypes> <5 LPLC2>   (after N1: the circuit's activity, 4 a second)
//   @FF f <loom> <threshold or 0> <side> <ms per frame> <frames per second>     (a heartbeat)
//
// Commands (one line each): ? info, C calibrate again, W1 / W0 walk between stops on / off,
// T pretend a stop now (tests the whole chain without waving at it), D1 / D0 a line for every
// frame, R0 R90 R180 R270 turn the picture, M<x> threshold margin (default 1.5).
//
// The laptop side is `uv run fly-onboard` (demos/fly-flow): it speaks the alert in your ear.
// Build: firmware/xiao-esp32s3/flash.sh flybrain

#include <Arduino.h>
#include <BLE.h>
#include <Preferences.h>
#include "esp_camera.h"
#include "fly_flow_core.h"

#define VERSION "0.2.0"
#define CAM 96                 // camera frame, CAM x CAM gray; 3 x 3 pixels average into one
#define CALIBRATE_S 6.0f       // as fly-flow: the first seconds set the threshold (keep the path clear)
#define FLOOR 3.0e-4f          // never stop below this (fly-flow's floor for the fly brain)
#define TTC_N 15.2f             // exponent of the time-to-contact forecast (fitted by fly-flow-bench)
#define COOLDOWN_MS 3000       // after a stop: the dog's own backing off must not trigger another
#define DOG_RX D7
#define DOG_TX D6
#define LED_PIN 21

static Preferences prefs;
static BLEStream ble;  // Nordic-UART style service: lines out by notification, commands in
static volatile bool bleConnected = false;
static bool bleOk = false;
static String bleLine, usbLine;

static float frame32[FF_N];
static float gf = 0, thr = 0, margin = 1.5f;
static bool calibrated = false, walking = false, everyFrame = false, cameraOk = false;
static int rotate = 0;
static uint32_t stops = 0, frames = 0, tStart = 0, tNext = 0, cooldownUntil = 0, lastBeat = 0;
static float calm[128];
static int nCalm = 0;
static float hist[4];
static int nHist = 0;
static float fps = 0;
static uint32_t fpsT = 0, fpsN = 0;
// what to tell the dog, and when (so the loop never waits)
static const char *dogCmd[3];
static uint32_t dogAt[3];
static int dogN = 0;

static bool netOn = false;  // N1: also send what every cell group is doing, 4 times a second
static uint32_t lastNet = 0;

// @FF n <ON> <OFF> <32 wires: 8 subtypes x 4 inputs> <8 subtypes> <5 LPLC2 units>
static void sayNet() {
  static char buf[520];
  int n = snprintf(buf, sizeof buf, "@FF n %.2g %.2g", ff_act_ch[0], ff_act_ch[1]);
  for (int s = 0; s < FF_SUBTYPES; s++)
    for (int k = 0; k < FF_MAX_TAPS; k++) n += snprintf(buf + n, sizeof buf - n, " %.2g", ff_act_tap[s][k]);
  for (int s = 0; s < FF_SUBTYPES; s++) n += snprintf(buf + n, sizeof buf - n, " %.2g", ff_act_sub[s]);
  for (int u = 0; u < 5; u++) n += snprintf(buf + n, sizeof buf - n, " %.2g", ff_act_unit[u]);
  buf[n++] = '\n';
  Serial.write((const uint8_t *)buf, n);
  if (bleConnected) ble.write((const uint8_t *)buf, n);
}

static void say(const char *fmt, ...) {
  char buf[120];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(buf, sizeof buf - 2, fmt, ap);
  va_end(ap);
  buf[n++] = '\n';
  buf[n] = 0;
  Serial.write((const uint8_t *)buf, n);
  if (bleConnected) ble.write((const uint8_t *)buf, n);
}

static bool startCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = 15; c.pin_d1 = 17; c.pin_d2 = 18; c.pin_d3 = 16;
  c.pin_d4 = 14; c.pin_d5 = 12; c.pin_d6 = 11; c.pin_d7 = 48;
  c.pin_xclk = 10; c.pin_pclk = 13; c.pin_vsync = 38; c.pin_href = 47;
  c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_pwdn = -1; c.pin_reset = -1;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_GRAYSCALE;
  c.frame_size = FRAMESIZE_96X96;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_DRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  return esp_camera_init(&c) == ESP_OK;
}

// 96 x 96 bytes -> 32 x 32 floats in 0..1, turned `rotate` degrees clockwise
static void shrink(const uint8_t *src) {
  for (int y = 0; y < FF_H; y++)
    for (int x = 0; x < FF_W; x++) {
      int sx = x, sy = y;  // where in the upright camera picture this output pixel comes from
      if (rotate == 90) { sx = y; sy = FF_H - 1 - x; }
      else if (rotate == 180) { sx = FF_W - 1 - x; sy = FF_H - 1 - y; }
      else if (rotate == 270) { sx = FF_W - 1 - y; sy = x; }
      uint32_t a = 0;
      for (int dy = 0; dy < 3; dy++)
        for (int dx = 0; dx < 3; dx++) a += src[(3 * sy + dy) * CAM + 3 * sx + dx];
      frame32[y * FF_W + x] = a / (9.0f * 255.0f);
    }
}

static void startCalibration() {
  ff_reset();
  gf = 0; nCalm = 0; nHist = 0; calibrated = false; frames = 0; dogN = 0;
  tStart = millis();
  say("@FF state calibrating");
}

static void dog(const char *cmd, uint32_t inMs) {
  if (dogN < 3) { dogCmd[dogN] = cmd; dogAt[dogN] = millis() + inMs; dogN++; }
}

static void sendDogDue() {
  uint32_t now = millis();
  for (int i = 0; i < dogN;) {
    if ((int32_t)(now - dogAt[i]) >= 0) {
      Serial1.print(dogCmd[i]);
      Serial1.print('\n');
      for (int j = i; j < dogN - 1; j++) { dogCmd[j] = dogCmd[j + 1]; dogAt[j] = dogAt[j + 1]; }
      dogN--;
    } else i++;
  }
}

static float forecast() {  // seconds to contact from how fast ln(loom) grows over the last 4 frames
  if (nHist < 4) return -1;
  float sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (int i = 0; i < 4; i++) {
    float x = i / FF_FPS, y = logf(fmaxf(hist[i], 1e-12f));
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  float slope = (4 * sxy - sx * sy) / (4 * sxx - sx * sx);
  return slope > 0 ? TTC_N / slope : -1;
}

static void stopNow(float side, float ttc, float loom) {
  stops++;
  say("@FF stop %lu %.2f %.2f %.3g %.3g", (unsigned long)stops, side, ttc, loom, thr);
  dog("kbkF", 0);                    // back off
  dog("kup", 1500);                  // stand
  if (walking) dog("kwkF", 2600);    // and on
  ff_reset();
  gf = 0; nHist = 0;
  cooldownUntil = millis() + COOLDOWN_MS;
}

static void finishCalibration() {
  // median of the per-second peaks: one movement while calibrating cannot inflate it
  float peaks[16];
  int np = 0, w = (int)FF_FPS;
  for (int i = 5; i + w <= nCalm && np < 16; i += w) {
    float m = 0;
    for (int k = i; k < i + w; k++) m = fmaxf(m, calm[k]);
    peaks[np++] = m;
  }
  for (int i = 1; i < np; i++)
    for (int j = i; j > 0 && peaks[j] < peaks[j - 1]; j--) { float t = peaks[j]; peaks[j] = peaks[j - 1]; peaks[j - 1] = t; }
  float med = np == 0 ? 0 : (np % 2 ? peaks[np / 2] : 0.5f * (peaks[np / 2 - 1] + peaks[np / 2]));
  thr = fmaxf(margin * med, FLOOR);
  calibrated = true;
  say("@FF state %s thr %.3g", walking ? "walking" : "watching", thr);
  if (walking) dog("kwkF", 0);
}

static void handle(const String &l) {
  if (!l.length()) return;
  char c = l[0];
  float v = l.substring(1).toFloat();
  if (c == '?') {
    say("@FF hello %s %s cam %d ble %d rot %d walk %d", VERSION, FF_VARIANT, cameraOk, bleOk + (int)bleConnected, rotate, walking);
    if (calibrated) say("@FF state %s thr %.3g", walking ? "walking" : "watching", thr);
  } else if (c == 'C') startCalibration();
  else if (c == 'W') {
    walking = v != 0;
    dogN = 0;
    dog(walking ? "kwkF" : "kup", 0);
    say("@FF state %s thr %.3g", walking ? "walking" : "watching", thr);
  } else if (c == 'T') stopNow(0, -1, gf);
  else if (c == 'D') everyFrame = v != 0;
  else if (c == 'N') netOn = v != 0;
  else if (c == 'M' && v > 0) { margin = v; startCalibration(); }
  else if (c == 'R') {
    rotate = ((int)v / 90 % 4) * 90;
    prefs.putInt("rotate", rotate);
    startCalibration();
  }
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);
  Serial.begin(115200);
  Serial.setTxTimeoutMs(20);  // nobody on USB must not slow the loop
  Serial1.begin(115200, SERIAL_8N1, DOG_RX, DOG_TX);
  prefs.begin("flybrain", false);
  rotate = prefs.getInt("rotate", 0);

  ff_init(ps_malloc(FF_LP_BYTES));
  cameraOk = startCamera();

  uint64_t chip = ESP.getEfuseMac();  // the last two bytes of the board's address tell boards apart
  char name[20];
  snprintf(name, sizeof name, "flybrain-%02X%02X", (unsigned)((chip >> 32) & 0xFF), (unsigned)((chip >> 40) & 0xFF));
  ble.onConnect([](const BLEConnInfo &) { bleConnected = true; });
  ble.onDisconnect([](const BLEConnInfo &, uint8_t) { bleConnected = false; });
  bleOk = (bool)ble.begin(name);  // advertises, and again after a disconnect

  say("@FF hello %s %s cam %d", VERSION, FF_VARIANT, cameraOk);
  startCalibration();
  tNext = millis();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { handle(usbLine); usbLine = ""; }
    else if (usbLine.length() < 24) usbLine += c;
  }
  while (bleOk && ble.available()) {
    int c = ble.read();
    if (c == '\n' || c == '\r') { handle(bleLine); bleLine = ""; }
    else if (c > 0 && bleLine.length() < 24) bleLine += (char)c;
  }
  while (Serial1.available()) Serial1.read();  // the dog's echoes: not needed
  sendDogDue();

  uint32_t now = millis();
  if (!cameraOk) {  // fast blink, and keep saying so
    digitalWrite(LED_PIN, (now >> 7) & 1);
    if (now - lastBeat > 2000) { lastBeat = now; say("@FF error no camera: press the camera board onto its connector"); }
    delay(5);
    return;
  }
  if ((int32_t)(now - tNext) < 0) { delay(1); return; }
  tNext += (uint32_t)(1000.0f / FF_FPS);            // the circuit's filters assume FF_FPS
  if ((int32_t)(now - tNext) > 200) tNext = now;    // fell behind: do not burst to catch up

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return;
  bool ok = fb->width == CAM && fb->height == CAM;
  if (ok) shrink(fb->buf);
  esp_camera_fb_return(fb);
  if (!ok) return;

  uint32_t t0 = micros();
  float loom, side;
  ff_step(frame32, &loom, &side);
  gf += FF_GF_ALPHA * (loom - gf);  // giant-fibre style integration, as in the benchmark
  float ms = (micros() - t0) / 1000.0f;
  frames++;
  fpsN++;
  if (now - fpsT >= 1000) { fps = fpsN * 1000.0f / (now - fpsT); fpsN = 0; fpsT = now; }
  if (nHist < 4) hist[nHist++] = gf;
  else { hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = hist[3]; hist[3] = gf; }

  if (!calibrated) {
    if (nCalm < 128) calm[nCalm++] = gf;
    if (now - tStart >= (uint32_t)(CALIBRATE_S * 1000) && frames > 10) finishCalibration();
  } else if (gf > thr && (int32_t)(now - cooldownUntil) >= 0) {
    stopNow(side, forecast(), gf);
  }
  digitalWrite(LED_PIN, calibrated ? ((int32_t)(now - cooldownUntil) < 0 ? LOW : HIGH) : (frames >> 2) & 1);
  if (everyFrame || now - lastBeat >= 500) {
    lastBeat = now;
    say("@FF f %.3g %.3g %.2f %.1f %.1f", gf, calibrated ? thr : 0.0f, side, ms, fps);
  }
  if (netOn && now - lastNet >= 250) {
    lastNet = now;
    sayNet();
  }
}
