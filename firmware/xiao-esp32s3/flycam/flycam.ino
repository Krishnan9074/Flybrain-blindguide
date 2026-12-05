// flycam: the XIAO ESP32-S3 Sense as the robot dog's eye.
//
// Sends every camera frame as a JPEG, two ways at once:
//
//   USB cable   binary frames on the board's own USB serial port (see "USB protocol" below).
//               Works with no network. This is what `fly-collect --camera xiao` reads.
//   WiFi        the board is its own access point "flycam-XXXX" (password below). Join it, then
//               http://192.168.4.1/          a page with the live picture
//               http://192.168.4.1/capture   one JPEG
//               http://192.168.4.1/info      JSON: frame size, quality, frames sent
//               http://192.168.4.1:81/stream MJPEG (`fly-collect --camera http://192.168.4.1`)
//               It does not join the venue's WiFi, so it needs no credentials.
//
// USB protocol. The host writes one-line commands ending in \n:
//
//   ?            reply: one line of JSON starting with {"flycam":
//   S            start sending frames          X    stop
//   F <n>        frame size: 0 = 160x120, 1 = 240x240, 2 = 320x240 (default), 3 = 640x480
//   Q <n>        JPEG quality 4 (best, biggest) .. 40; default 12
//   W <0|1>      WiFi access point off / on (saved; off halves the heat and the radio noise)
//
// and each frame arrives as a 16-byte header followed by the JPEG:
//
//   "FCAM"  u32 sequence number  u32 milliseconds since boot  u32 JPEG length   (little endian)
//
// Build and flash (board: Seeed XIAO ESP32S3, PSRAM: OPI, USB mode: Hardware CDC):
//
//   firmware/xiao-esp32s3/flash.sh [/dev/cu.usbmodemXXXX]

#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"

#define FLYCAM_VERSION "0.1.0"
#define AP_PASSWORD "flybrain"  // 8 characters at least; the network name is flycam-<end of MAC>

// Camera pins of the XIAO ESP32S3 Sense expansion board (OV2640 / OV3660 / OV5640).
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 10
#define SIOD_GPIO_NUM 40
#define SIOC_GPIO_NUM 39
#define Y9_GPIO_NUM 48
#define Y8_GPIO_NUM 11
#define Y7_GPIO_NUM 12
#define Y6_GPIO_NUM 14
#define Y5_GPIO_NUM 16
#define Y4_GPIO_NUM 18
#define Y3_GPIO_NUM 17
#define Y2_GPIO_NUM 15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM 47
#define PCLK_GPIO_NUM 13
#define LED_PIN 21  // the orange user LED, lit when LOW

static const framesize_t SIZES[] = {FRAMESIZE_QQVGA, FRAMESIZE_240X240, FRAMESIZE_QVGA, FRAMESIZE_VGA};
static const char *SIZE_NAMES[] = {"160x120", "240x240", "320x240", "640x480"};

static Preferences prefs;
static bool cameraOk = false;
static bool usbStreaming = false;
static bool wifiOn = true;
static int sizeIndex = 2;
static int quality = 12;
static uint32_t usbSeq = 0;
static uint32_t httpFrames = 0;
static char apName[20] = "flycam";
static String line;

static bool startCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;
  c.pin_d1 = Y3_GPIO_NUM;
  c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;
  c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM;
  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM;
  c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM;
  c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM;
  c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;  // the largest we offer: buffers are sized for it
  c.jpeg_quality = quality;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;  // always the newest picture, never a queued old one
  if (esp_camera_init(&c) != ESP_OK) return false;
  sensor_t *s = esp_camera_sensor_get();
  s->set_framesize(s, SIZES[sizeIndex]);
  s->set_quality(s, quality);
  return true;
}

static void applySettings() {
  sensor_t *s = esp_camera_sensor_get();
  if (!s) return;
  s->set_framesize(s, SIZES[sizeIndex]);
  s->set_quality(s, quality);
}

static int infoJson(char *out, size_t n) {
  sensor_t *s = esp_camera_sensor_get();
  return snprintf(out, n,
                  "{\"flycam\":\"%s\",\"camera\":%s,\"sensor_pid\":%d,\"size\":\"%s\",\"size_index\":%d,"
                  "\"quality\":%d,\"wifi\":%s,\"ap\":\"%s\",\"ip\":\"192.168.4.1\",\"usb_streaming\":%s,"
                  "\"usb_frames\":%lu,\"http_frames\":%lu,\"uptime_ms\":%lu}",
                  FLYCAM_VERSION, cameraOk ? "true" : "false", s ? s->id.PID : 0, SIZE_NAMES[sizeIndex],
                  sizeIndex, quality, wifiOn ? "true" : "false", apName, usbStreaming ? "true" : "false",
                  (unsigned long)usbSeq, (unsigned long)httpFrames, (unsigned long)millis());
}

// ---- WiFi: access point and two small HTTP servers --------------------------------------
static const char PAGE[] =
    "<!doctype html><meta name=viewport content='width=device-width'><title>flycam</title>"
    "<body style='margin:0;background:#111;color:#ddd;font:14px sans-serif;text-align:center'>"
    "<img id=v style='width:100%;max-width:640px;image-rendering:pixelated'>"
    "<p>flycam: <a style='color:#9cf' href=/capture>/capture</a> "
    "<a style='color:#9cf' href=/info>/info</a></p>"
    "<script>v.src='http://'+location.hostname+':81/stream'</script>";

static esp_err_t pageHandler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, PAGE, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t infoHandler(httpd_req_t *req) {
  char buf[400];
  int n = infoJson(buf, sizeof buf);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, buf, n);
}

static esp_err_t captureHandler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return httpd_resp_send_500(req);
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t r = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return r;
}

#define BOUNDARY "flycamframe"
static esp_err_t streamHandler(httpd_req_t *req) {
  char head[96];
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=" BOUNDARY);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  for (;;) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) return ESP_FAIL;
    int n = snprintf(head, sizeof head,
                     "\r\n--" BOUNDARY "\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp: %lu\r\n\r\n",
                     (unsigned)fb->len, (unsigned long)millis());
    esp_err_t r = httpd_resp_send_chunk(req, head, n);
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (r != ESP_OK) return r;  // the viewer went away
    httpFrames++;
  }
}

static void startServers() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  httpd_handle_t web = NULL, stream = NULL;
  if (httpd_start(&web, &cfg) == ESP_OK) {
    httpd_uri_t page = {.uri = "/", .method = HTTP_GET, .handler = pageHandler, .user_ctx = NULL};
    httpd_uri_t info = {.uri = "/info", .method = HTTP_GET, .handler = infoHandler, .user_ctx = NULL};
    httpd_uri_t cap = {.uri = "/capture", .method = HTTP_GET, .handler = captureHandler, .user_ctx = NULL};
    httpd_register_uri_handler(web, &page);
    httpd_register_uri_handler(web, &info);
    httpd_register_uri_handler(web, &cap);
  }
  cfg.server_port = 81;  // its own server: a stream never returns, and must not block the others
  cfg.ctrl_port += 1;
  if (httpd_start(&stream, &cfg) == ESP_OK) {
    httpd_uri_t s = {.uri = "/stream", .method = HTTP_GET, .handler = streamHandler, .user_ctx = NULL};
    httpd_register_uri_handler(stream, &s);
  }
}

// ---- USB --------------------------------------------------------------------------------
static void printInfo() {
  char buf[400];
  infoJson(buf, sizeof buf);
  Serial.println(buf);
}

static void handleLine(const String &l) {
  if (l.length() == 0) return;
  char c = l[0];
  int v = l.substring(1).toInt();
  if (c == '?') {
    usbStreaming = false;  // a text reply must not land inside a frame
    printInfo();
  } else if (c == 'S') {
    usbStreaming = true;
  } else if (c == 'X') {
    usbStreaming = false;
  } else if (c == 'F' && v >= 0 && v <= 3) {
    sizeIndex = v;
    prefs.putInt("size", v);
    applySettings();
  } else if (c == 'Q' && v >= 4 && v <= 40) {
    quality = v;
    prefs.putInt("quality", v);
    applySettings();
  } else if (c == 'W') {
    prefs.putBool("wifi", v != 0);
    Serial.println("{\"flycam_note\":\"WiFi setting saved: restarting\"}");
    Serial.flush();
    delay(100);
    ESP.restart();
  }
}

static void sendUsbFrame() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    delay(5);
    return;
  }
  uint32_t head[4];
  memcpy(head, "FCAM", 4);
  head[1] = usbSeq;
  head[2] = millis();
  head[3] = fb->len;
  bool ok = Serial.write((const uint8_t *)head, sizeof head) == sizeof head &&
            Serial.write(fb->buf, fb->len) == fb->len;
  if (!ok) usbStreaming = false;  // nobody is reading: stop (the host sends S again)
  esp_camera_fb_return(fb);
  usbSeq++;
  digitalWrite(LED_PIN, (usbSeq >> 3) & 1);  // blinks while frames go out
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);
  Serial.begin(115200);  // native USB: the number is ignored, it runs at USB speed
  Serial.setTxTimeoutMs(200);
  prefs.begin("flycam", false);
  sizeIndex = constrain(prefs.getInt("size", 2), 0, 3);
  quality = constrain(prefs.getInt("quality", 12), 4, 40);
  wifiOn = prefs.getBool("wifi", true);

  cameraOk = startCamera();

  uint8_t mac[6];
  WiFi.macAddress(mac);
  snprintf(apName, sizeof apName, "flycam-%02X%02X", mac[4], mac[5]);
  if (wifiOn && cameraOk) {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(apName, AP_PASSWORD, 1 + (mac[5] % 3) * 5);  // channel 1, 6 or 11
    WiFi.setSleep(false);
    startServers();
  } else {
    WiFi.mode(WIFI_OFF);
  }
  printInfo();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      handleLine(line);
      line = "";
    } else if (line.length() < 32) {
      line += c;
    }
  }
  if (usbStreaming && cameraOk) {
    sendUsbFrame();
  } else {
    digitalWrite(LED_PIN, cameraOk ? HIGH : (millis() >> 7) & 1);  // fast blink: no camera found
    delay(5);
  }
}
