#include <Wire.h>
#include <string.h>
#include <math.h>
#include <Preferences.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>
#include <esp_system.h>
#include "argus_weights.h"   // ARGUS_W1.., SC_MEAN, SC_SCALE

#define USE_WDT 0            // 1 = сторожевой таймер, включать только когда всё стабильно
#if USE_WDT
#include <esp_task_wdt.h>
#endif

// ---------- Пины ----------
#define AO_PIN     0
#define DHT_PIN    1
#define PUMP_PIN   3
#define OLED_SDA   5
#define OLED_SCL   6
#define BTN_PIN    9         // кнопка BOOT на плате
#define OLED_ADDR  0x3C

// ---------- Измерение ----------
#define SAMPLES        30
#define OVERSAMPLE     16
#define RESULT_HOLD_MS 10000UL
#define CAL_WINDOW_MS  5000UL    // сколько ждём нажатия BOOT после старта

// ---------- Физика датчика (как в live_argus.py) ----------
#define VCC_SENSOR  5.0f
#define DIV_RATIO   2.0f         // делитель 100к + 100к
#define RL_KOHM     10.0f
#define R0_KOHM     76.8f

// Xlog "свежего" состояния в обучающих данных (ADC ~ 60 по шкале Nano).
// После калибровки чистый воздух отображается именно в это значение.
#define XLOG_FRESH_REF  0.32f

// Допустимый сигнал датчика (шкала Nano 0-1023), вне него вердикт не выдаём
#define ADC10_MIN_OK   10.0f
#define ADC10_MAX_OK   400.0f

// ---------- Термодинамика и пороги (из работы, не менять) ----------
#define P_ATM        101325.0f
#define R_GAS        8.314f
#define THRESH_WARN  4.0e-7f
#define THRESH_BAD   1.0e-6f

Adafruit_SSD1306 display(128, 64, &Wire, -1);
DHT dht(DHT_PIN, DHT22);
Preferences prefs;
bool  oledOk     = false;
bool  calibrated = false;
float xClean     = 0.0f;         // Xlog чистого воздуха, сохранённый при калибровке

// ---------- Помпа: плавный пуск (снижает бросок тока и помехи) ----------
void pumpOn() {
  for (int d = 40; d <= 255; d += 15) {   // разгон примерно за 0.3 с
    analogWrite(PUMP_PIN, d);
    delay(20);
  }
  analogWrite(PUMP_PIN, 255);
}

void pumpOff() {
  analogWrite(PUMP_PIN, 0);
}

// ---------- Служебное ----------
void kick() {
#if USE_WDT
  esp_task_wdt_reset();
#endif
}

void waitMs(unsigned long ms) {
  unsigned long t0 = millis();
  while (millis() - t0 < ms) { kick(); delay(50); }
}

// ---------- OLED с самовосстановлением ----------
bool oledAlive() {
  Wire.beginTransmission(OLED_ADDR);
  return Wire.endTransmission() == 0;
}

void oledRecover() {
  if (oledAlive()) return;
  Serial.println("OLED: no answer, reinit I2C");
  Wire.end();
  delay(20);
  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(100);
  oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
}

void oledMsg(const char *l1, const char *l2 = "", const char *l3 = "") {
  oledRecover();
  if (!oledOk) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);  display.println(l1);
  display.setCursor(0, 16); display.println(l2);
  display.setCursor(0, 32); display.println(l3);
  display.display();
}

void oledProgress(const char *title, int n) {
  oledRecover();
  if (!oledOk) return;
  char a[24], b[24];
  snprintf(a, sizeof(a), "Sample %d/%d", n, SAMPLES);
  snprintf(b, sizeof(b), "%d s left", SAMPLES - n);
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);  display.println(title);
  display.setCursor(0, 20); display.println(a);
  display.setCursor(0, 32); display.println(b);
  display.drawRect(0, 50, 128, 10, SSD1306_WHITE);
  display.fillRect(2, 52, (124 * n) / SAMPLES, 6, SSD1306_WHITE);
  display.display();
}

void oledResult(float ppm, float cm, float t, float h, const char *status) {
  oledRecover();
  if (!oledOk) return;
  char a[24], b[24];
  snprintf(a, sizeof(a), "NH3 %.1f ppm", ppm);
  snprintf(b, sizeof(b), "%.1f umol/L %s", cm * 1e6f, calibrated ? "" : "(no cal)");
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);  display.println("ARGUS RESULT (30 s)");
  display.setCursor(0, 12); display.println(a);
  display.setCursor(0, 22); display.println(b);
  display.setTextSize(2);
  display.setCursor(0, 36); display.println(status);
  display.setTextSize(1);
  display.setCursor(0, 56);
  display.printf("T%.1fC H%.0f%%", t, h);
  display.display();
}

// ---------- Статистика ----------
float medianOf(const float *a, int n) {
  float t[SAMPLES];
  memcpy(t, a, n * sizeof(float));
  for (int i = 1; i < n; i++) {
    float k = t[i];
    int j = i - 1;
    while (j >= 0 && t[j] > k) { t[j + 1] = t[j]; j--; }
    t[j + 1] = k;
  }
  return (n % 2) ? t[n / 2] : (t[n / 2 - 1] + t[n / 2]) / 2.0f;
}

float madMean(const float *a, int n, int &kept) {
  float med = medianOf(a, n);
  float dev[SAMPLES];
  for (int i = 0; i < n; i++) dev[i] = fabsf(a[i] - med);
  float mad = medianOf(dev, n);

  float sum = 0;
  kept = 0;
  if (mad == 0) {
    for (int i = 0; i < n; i++) sum += a[i];
    kept = n;
    return sum / n;
  }
  for (int i = 0; i < n; i++) {
    float z = 0.6745f * fabsf(a[i] - med) / mad;
    if (z <= 2.5f) { sum += a[i]; kept++; }
  }
  if (kept == 0) { kept = n; return med; }
  return sum / kept;
}

// ---------- Нейросеть MLP 3-16-8-1 ----------
float predictLogPPM(float xlog, float t, float h) {
  float x[3] = {xlog, t, h};
  float xs[3], h1[16], h2[8];
  for (int i = 0; i < 3; i++) xs[i] = (x[i] - SC_MEAN[i]) / SC_SCALE[i];

  for (int j = 0; j < 16; j++) {
    float s = ARGUS_B1[j];
    for (int i = 0; i < 3; i++) s += xs[i] * ARGUS_W1[i * 16 + j];
    h1[j] = s > 0 ? s : 0;
  }
  for (int j = 0; j < 8; j++) {
    float s = ARGUS_B2[j];
    for (int i = 0; i < 16; i++) s += h1[i] * ARGUS_W2[i * 8 + j];
    h2[j] = s > 0 ? s : 0;
  }
  float y = ARGUS_B3[0];
  for (int j = 0; j < 8; j++) y += h2[j] * ARGUS_W3[j];
  return y;
}

// ---------- АЦП ----------
float readPinVolts() {
  uint32_t sum = 0;
  for (int i = 0; i < OVERSAMPLE; i++) {
    sum += analogReadMilliVolts(AO_PIN);
    delayMicroseconds(200);
  }
  return (sum / (float)OVERSAMPLE) / 1000.0f;
}

float xlogFromVpin(float vpin, float &vout, float &rs) {
  vout = vpin * DIV_RATIO;
  if (vout < 0.01f) vout = 0.01f;
  if (vout > VCC_SENSOR - 0.01f) vout = VCC_SENSOR - 0.01f;
  rs = RL_KOHM * (VCC_SENSOR - vout) / vout;
  return log10f(rs / R0_KOHM);
}

// 30 замеров за 30 секунд с помпой, возвращает отфильтрованное напряжение на пине
float runMeasurement(const char *title, int &kept) {
  float buf[SAMPLES];
  unsigned long start = millis();
  pumpOn();
  for (int i = 0; i < SAMPLES; i++) {
    buf[i] = readPinVolts();
    oledProgress(title, i + 1);
    while (millis() - start < (unsigned long)(i + 1) * 1000UL) { kick(); delay(5); }
  }
  pumpOff();
  return madMean(buf, SAMPLES, kept);
}

// ---------- Калибровка нуля в чистом воздухе ----------
void calibrateClean() {
  Serial.println("CALIBRATION start (clean air, empty chamber)");
  oledMsg("CALIBRATION", "clean air,", "empty chamber");
  waitMs(2000);
  int k1, k2;
  float v1 = runMeasurement("CAL 1/2 clean air", k1);
  float v2 = runMeasurement("CAL 2/2 clean air", k2);
  float vout, rs;
  float x = xlogFromVpin((v1 + v2) / 2.0f, vout, rs);

  prefs.begin("argus", false);
  prefs.putFloat("xclean", x);
  prefs.end();
  xClean = x;
  calibrated = true;

  float adc10 = vout / VCC_SENSOR * 1023.0f;
  Serial.printf("CALIBRATION done: Xlog_clean=%.4f ADC10eq=%.1f Rs=%.2f kept=%d,%d\n",
                x, adc10, rs, k1, k2);
  char l2[24];
  snprintf(l2, sizeof(l2), "ADC10eq %.0f", adc10);
  oledMsg("CAL SAVED", l2, "");
  waitMs(3000);
}

// ---------- Setup ----------
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.printf("reset reason: %d (1=power, 3=sw, 4=panic, 5-7=wdt, 15=brownout)\n",
                (int)esp_reset_reason());

  pinMode(PUMP_PIN, OUTPUT);
  digitalWrite(PUMP_PIN, LOW);
  pinMode(BTN_PIN, INPUT_PULLUP);

  analogSetPinAttenuation(AO_PIN, ADC_11db);
  dht.begin();

  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(100000);                       // медленнее = устойчивее к помехам
  Wire.setTimeOut(100);
  oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (!oledOk) Serial.println("OLED not found (check 0x3C/0x3D, SDA/SCL)");

  prefs.begin("argus", true);
  calibrated = prefs.isKey("xclean");
  xClean = prefs.getFloat("xclean", 0.0f);
  prefs.end();

  Serial.println("OSMOS + ARGUS ESP32-C3 v2 started");
  Serial.printf("calibrated=%d xClean=%.4f\n", calibrated, xClean);

  oledMsg("OSMOS + ARGUS v2", calibrated ? "calibrated: yes" : "calibrated: NO",
          "BOOT = calibrate");

  // Окно 5 с: нажми BOOT (уже ПОСЛЕ старта, не при включении)
  unsigned long t0 = millis();
  bool doCal = false;
  while (millis() - t0 < CAL_WINDOW_MS) {
    if (digitalRead(BTN_PIN) == LOW) { doCal = true; break; }
    kick();
    delay(20);
  }
  if (doCal) calibrateClean();

#if USE_WDT
  esp_task_wdt_config_t wdt_cfg = { .timeout_ms = 15000, .idle_core_mask = 0, .trigger_panic = true };
  esp_task_wdt_reconfigure(&wdt_cfg);
  esp_task_wdt_add(NULL);
#endif
  Serial.println("setup done");
}

// ---------- Основной цикл ----------
void loop() {
  kick();
  Serial.println("cycle start");

  // 1. Замеры с помпой
  int kept = 0;
  float vpin = runMeasurement("OSMOS: pumping...", kept);

  // 2. Физика
  float vout, rs;
  float xRaw  = xlogFromVpin(vpin, vout, rs);
  float adc10 = vout / VCC_SENSOR * 1023.0f;

  if (vout < 0.05f || vout > VCC_SENSOR - 0.05f) {
    oledMsg("SENSOR ERROR", "check MQ-135 and", "divider on GPIO0");
    Serial.printf("SENSOR ERROR: Vpin=%.3f Vout=%.3f\n", vpin, vout);
    waitMs(5000);
    return;
  }

  // 3. Климат
  float t = dht.readTemperature();
  float h = dht.readHumidity();
  if (isnan(t) || isnan(h)) {
    waitMs(2200);
    t = dht.readTemperature();
    h = dht.readHumidity();
  }
  if (isnan(t) || isnan(h)) {
    oledMsg("DHT22 ERROR", "check DATA wire", "GPIO1 + 10k");
    Serial.println("DHT22 read error");
    waitMs(5000);
    return;
  }

  // 4. Защита: сигнал датчика вне разумных границ
  if (adc10 < ADC10_MIN_OK || adc10 > ADC10_MAX_OK) {
    char l2[24];
    snprintf(l2, sizeof(l2), "ADC10eq %.0f", adc10);
    oledMsg("OUT OF RANGE", l2, "check sensor");
    Serial.printf("OUT OF RANGE: ADC10eq=%.1f Vpin=%.3f kept=%d/%d\n", adc10, vpin, kept, SAMPLES);
    waitMs(RESULT_HOLD_MS);
    return;
  }

  // 5. Поправка нуля и ограничение климата диапазоном обучения сети
  float xlog = calibrated ? (xRaw - xClean + XLOG_FRESH_REF) : xRaw;

  float tc = constrain(t, SC_MEAN[1] - 3 * SC_SCALE[1], SC_MEAN[1] + 3 * SC_SCALE[1]);
  float hc = constrain(h, SC_MEAN[2] - 3 * SC_SCALE[2], SC_MEAN[2] + 3 * SC_SCALE[2]);
  bool clamped = (tc != t) || (hc != h);

  // 6. Нейросеть -> PPM -> моль/л -> статус
  float ppm = powf(10.0f, predictLogPPM(xlog, tc, hc));
  float cm  = (ppm * 1e-6f * P_ATM) / (R_GAS * (t + 273.15f)) / 1000.0f;

  const char *status = (cm < THRESH_WARN) ? "FRESH"
                     : (cm < THRESH_BAD)  ? "EARLY"
                                          : "SPOILED";

  oledResult(ppm, cm, t, h, status);
  Serial.printf("ADC10eq=%.1f Vpin=%.3f kept=%d/%d Rs=%.2f XlogRaw=%.4f Xlog=%.4f "
                "T=%.1f H=%.1f%s PPM=%.3f Cm=%.3e cal=%d %s\n",
                adc10, vpin, kept, SAMPLES, rs, xRaw, xlog, t, h,
                clamped ? "(clamped)" : "", ppm, cm, calibrated, status);

  waitMs(RESULT_HOLD_MS);
}
