#include <Arduino.h>
#include <WiFi.h>
#include "esp_http_server.h"
#include "camera_board.h"
#include "pipeline.h"
#include "viewer.h"

static const char *ssid = "Otsu-Cam";
static const char *password = "Camera160";
static uint8_t threshold = otsu::initial;
static uint32_t histogram[256];
static uint8_t *magnitude;
static uint8_t packed[otsu::pixels / 8];
static char cameraStatus[96];
static httpd_handle_t server;

static esp_err_t home(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html; charset=utf-8");
  return httpd_resp_send(req, viewer, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t failFrame(httpd_req_t *req, const char *message) {
  httpd_resp_set_status(req, "503 Service Unavailable");
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_sendstr(req, message);
}

static esp_err_t frame(httpd_req_t *req) {
  if (cameraStatus[0]) return failFrame(req, cameraStatus);
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return failFrame(req, "Camera timed out. Check the ribbon and power.");
  if (fb->width != otsu::width || fb->height != otsu::height ||
      fb->format != PIXFORMAT_GRAYSCALE || fb->len != otsu::pixels) {
    esp_camera_fb_return(fb);
    return failFrame(req, "Unexpected camera format. Expected 160 x 120 grayscale.");
  }
  uint8_t used = threshold;
  unsigned long start = micros();
  otsu::prepare(fb->buf);
  otsu::sobelHistogram(fb->buf, magnitude, histogram);
  threshold = otsu::nextThreshold(histogram, used);
  otsu::classify(magnitude, magnitude, used);
  unsigned long elapsed = micros() - start;
  for (size_t i = 0; i < sizeof(packed); ++i) {
    uint8_t bits = 0;
    for (int b = 0; b < 8; ++b)
      if (magnitude[8*i+b]) bits |= 1u << b;
    packed[i] = bits;
  }
  char runtime[24];
  snprintf(runtime, sizeof(runtime), "%lu", elapsed);
  httpd_resp_set_hdr(req, "X-Processing-Us", runtime);
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  httpd_resp_set_type(req, "application/octet-stream");
  esp_err_t result = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  if (result == ESP_OK) result = httpd_resp_send_chunk(req, (const char*)packed, sizeof(packed));
  if (result == ESP_OK) result = httpd_resp_send_chunk(req, nullptr, 0);
  return result;
}

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_AP);
  if (!WiFi.softAP(ssid, password)) { Serial.println("Wi-Fi AP failed"); return; }
  Serial.print("Open http://"); Serial.println(WiFi.softAPIP());
  esp_err_t err = startCamera();
  if (err != ESP_OK) {
    snprintf(cameraStatus, sizeof(cameraStatus), "Camera init failed (0x%x). Check sensor, ribbon and pin map.", (unsigned)err);
  } else {
    magnitude = (uint8_t*)(psramFound() ? ps_malloc(otsu::pixels) : malloc(otsu::pixels));
    if (!magnitude) strcpy(cameraStatus, "Frame buffer allocation failed. Check PSRAM settings.");
  }
  if (cameraStatus[0]) Serial.println(cameraStatus);
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.lru_purge_enable = true;
  if (httpd_start(&server, &config) != ESP_OK) { Serial.println("HTTP start failed"); return; }
  httpd_uri_t root = {};
  root.uri = "/"; root.method = HTTP_GET; root.handler = home;
  httpd_uri_t image = {};
  image.uri = "/frame"; image.method = HTTP_GET; image.handler = frame;
  httpd_register_uri_handler(server, &root);
  httpd_register_uri_handler(server, &image);
}

void loop() { delay(1000); }
