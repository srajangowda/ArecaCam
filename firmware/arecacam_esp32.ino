/*
  ArecaCam head unit v0.3 - AI-Thinker ESP32-CAM (OV2640 / compatible)
  Captures JPEG frames and uploads them over Wi-Fi to the ArecaCam App (laptop or Pi).
  The server answers each upload with a command string:
      capture=1;interval=2000;plot=P01
  so START/STOP, interval and plot ID are controlled from the server dashboard.

  Board:  "AI Thinker ESP32-CAM" (Arduino-ESP32 core 3.x; PSRAM enabled)
  IMU:    optional MPU-6050, SDA = GPIO14, SCL = GPIO15 (SD card is NOT used)
  Status: bench-test template. Not compiled or run by the author: verify on hardware.
  Note:   on core 2.x rename pin_sccb_sda/scl to pin_sscb_sda/scl.
*/
#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <math.h>

// ---------------- user settings ----------------
const char* WIFI_SSID   = "ArecaNet";                  // 2.4 GHz network (phone hotspot or router)
const char* WIFI_PASS   = "ChangeMe1234";
const char* SERVER_URL  = "http://192.168.8.10:8000";  // IP address of the computer running arecacam_app.py
const char* DEVICE_ID   = "cam1";
framesize_t FRAME_SIZE  = FRAMESIZE_UXGA;              // 1600x1200 (OV2640 max)
int JPEG_QUALITY        = 10;                          // 10 = good, lower = better/larger
// -----------------------------------------------

// AI-Thinker ESP32-CAM pin map
#define PWDN_GPIO_NUM   32
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM    0
#define SIOD_GPIO_NUM   26
#define SIOC_GPIO_NUM   27
#define Y9_GPIO_NUM     35
#define Y8_GPIO_NUM     34
#define Y7_GPIO_NUM     39
#define Y6_GPIO_NUM     36
#define Y5_GPIO_NUM     21
#define Y4_GPIO_NUM     19
#define Y3_GPIO_NUM     18
#define Y2_GPIO_NUM      5
#define VSYNC_GPIO_NUM  25
#define HREF_GPIO_NUM   23
#define PCLK_GPIO_NUM   22

#define MPU_ADDR 0x68

bool haveImu = false;
bool capturing = false;
uint32_t intervalMs = 2000;
String plotId = "P01";
uint32_t seqNo = 0;

// ---------- IMU: camera pitch above horizontal (deg) ----------
// Mount the IMU with its X axis along the camera optical axis, Z up when level.
float cameraPitch() {
  if (!haveImu) return NAN;
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return NAN;
  if (Wire.requestFrom(MPU_ADDR, 6, true) != 6) return NAN;
  int16_t ax = (Wire.read() << 8) | Wire.read();
  int16_t ay = (Wire.read() << 8) | Wire.read();
  int16_t az = (Wire.read() << 8) | Wire.read();
  return atan2((float)ax, sqrt((float)ay * ay + (float)az * az)) * 180.0 / PI;
}

bool initCamera() {
  camera_config_t c;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM; c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAME_SIZE;
  c.jpeg_quality = JPEG_QUALITY;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (!psramFound()) {                  // fall back to a small frame without PSRAM
    c.frame_size = FRAMESIZE_SVGA;
    c.fb_count = 1;
    c.fb_location = CAMERA_FB_IN_DRAM;
  }
  if (esp_camera_init(&c) != ESP_OK) return false;

  sensor_t* s = esp_camera_sensor_get();
  s->set_exposure_ctrl(s, 1);           // auto exposure
  s->set_gain_ctrl(s, 1);               // auto gain
  s->set_aec2(s, 1);                    // night-mode AEC algorithm off/on: test outdoors
  s->set_ae_level(s, -1);               // -2..2; negative helps bright-sky backlight
  s->set_whitebal(s, 1);
  return true;
}

void connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                 // lower latency, higher power
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) delay(250);
}

// parse "capture=1;interval=2000;plot=P01"
void parseCommand(const String& s) {
  int i;
  if ((i = s.indexOf("capture=")) >= 0) capturing = s.charAt(i + 8) == '1';
  if ((i = s.indexOf("interval=")) >= 0) {
    long v = s.substring(i + 9).toInt();
    if (v >= 500 && v <= 60000) intervalMs = v;
  }
  if ((i = s.indexOf("plot=")) >= 0) {
    String p = s.substring(i + 5);
    int e = p.indexOf(';');
    if (e >= 0) p = p.substring(0, e);
    p.trim();
    if (p.length() > 0 && p.length() <= 16) plotId = p;
  }
}

void pollCommand() {
  HTTPClient http;
  http.begin(String(SERVER_URL) + "/api/cmd");
  http.addHeader("X-Device", DEVICE_ID);
  if (http.GET() == 200) parseCommand(http.getString());
  http.end();
}

bool uploadFrame() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) return false;
  float pitch = cameraPitch();
  HTTPClient http;
  http.begin(String(SERVER_URL) + "/upload");
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device", DEVICE_ID);
  http.addHeader("X-Plot", plotId);
  http.addHeader("X-Seq", String(seqNo));
  http.addHeader("X-RSSI", String(WiFi.RSSI()));
  if (!isnan(pitch)) http.addHeader("X-Pitch", String(pitch, 1));
  int code = http.POST(fb->buf, fb->len);
  if (code == 200) parseCommand(http.getString());
  Serial.printf("upload %u bytes -> HTTP %d\n", (unsigned)fb->len, code);
  http.end();
  esp_camera_fb_return(fb);
  if (code == 200) seqNo++;
  return code == 200;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(14, 15);                   // SDA, SCL
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); Wire.write(0);      // wake MPU-6050
  haveImu = (Wire.endTransmission(true) == 0);
  Serial.println(haveImu ? "IMU found" : "IMU not found");

  if (!initCamera()) { Serial.println("camera init failed"); delay(5000); ESP.restart(); }
  for (int i = 0; i < 3; i++) {         // let auto-exposure settle
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
    delay(100);
  }
  connectWifi();
  Serial.println(WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString() : "no wifi");
}

void loop() {
  connectWifi();
  if (WiFi.status() != WL_CONNECTED) { delay(1000); return; }

  if (!capturing) {                     // idle: ask the server for commands
    pollCommand();
    delay(1000);
    return;
  }
  uint32_t t0 = millis();
  if (!uploadFrame()) Serial.println("upload failed");
  uint32_t used = millis() - t0;
  if (used < intervalMs) delay(intervalMs - used);
}
