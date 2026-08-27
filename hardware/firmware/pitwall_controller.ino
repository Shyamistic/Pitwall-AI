/**
 * PitWall AI — ESP32 Hardware Controller Firmware
 *
 * A physical "Pit Wall Console" that syncs with the AI engine via WebSocket.
 * Provides real-time visualization and interaction for the hackathon demo.
 *
 * Hardware:
 *   - ESP32 DevKit V1
 *   - WS2812B LED Strip (30 LEDs) on GPIO 5   → Battery SOC visualization
 *   - Green LED on GPIO 18                     → DEPLOY indicator
 *   - Yellow LED on GPIO 19                    → HOLD indicator
 *   - Red LED on GPIO 21                       → HARVEST indicator
 *   - SSD1306 OLED (I2C) on GPIO 22/23        → Strategy text display
 *   - Active Buzzer on GPIO 25                 → Overtake window alert
 *   - Button 1 (DEPLOY) on GPIO 32
 *   - Button 2 (HARVEST) on GPIO 33
 *   - Button 3 (OVERRIDE) on GPIO 34
 *
 * Communication:
 *   - Connects to WiFi and server WebSocket
 *   - Receives JSON: {soc, action, p_overtake, gap, alert, opponent_state}
 *   - Sends button presses back to server
 *
 * Budget: ~₹750 total (LED strip ₹300, buttons ₹30, buzzer ₹20, rest owned)
 */

#include <WiFi.h>
#include <WebSocketsClient.h>
#include <ArduinoJson.h>
#include <FastLED.h>
#include <Wire.h>
#include <Adafruit_SSD1306.h>

// ==================== CONFIGURATION ====================

// WiFi credentials (update for hackathon venue)
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";

// WebSocket server (laptop running FastAPI)
const char* WS_HOST = "192.168.1.200";
const uint16_t WS_PORT = 8000;
const char* WS_PATH = "/ws/hardware";

// ==================== PIN DEFINITIONS ====================

// WS2812B LED Strip
#define LED_PIN       5
#define NUM_LEDS      30

// Traffic Light LEDs (DEPLOY / HOLD / HARVEST)
#define LED_DEPLOY    18   // Green
#define LED_HOLD      19   // Yellow
#define LED_HARVEST   21   // Red

// OLED Display (I2C)
#define OLED_SDA      22
#define OLED_SCL      23
#define SCREEN_WIDTH  128
#define SCREEN_HEIGHT 64

// Buzzer
#define BUZZER_PIN    25

// Buttons (INPUT_PULLUP)
#define BTN_DEPLOY    32
#define BTN_HARVEST   33
#define BTN_OVERRIDE  34

// ==================== GLOBALS ====================

CRGB leds[NUM_LEDS];
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
WebSocketsClient webSocket;

// Current state (updated from server)
int currentSOC = 80;              // 0-100
String currentAction = "HOLD";    // DEPLOY / HARVEST / HOLD / OVERRIDE
int overtakeProb = 0;             // 0-100
float gap = 2.0;                  // seconds
String alert = "";                // Alert message
String opponentState = "MEDIUM";  // HMM inferred state
int lapNumber = 0;
bool overrideAvailable = false;

// Animation state
unsigned long lastAnimTime = 0;
int animFrame = 0;
bool buzzerActive = false;
unsigned long buzzerStartTime = 0;

// Button debounce
unsigned long lastBtnPress = 0;
const unsigned long DEBOUNCE_MS = 200;

// ==================== SETUP ====================

void setup() {
    Serial.begin(115200);
    Serial.println("\n=== PitWall AI Controller ===");

    // Init pins
    pinMode(LED_DEPLOY, OUTPUT);
    pinMode(LED_HOLD, OUTPUT);
    pinMode(LED_HARVEST, OUTPUT);
    pinMode(BUZZER_PIN, OUTPUT);
    pinMode(BTN_DEPLOY, INPUT_PULLUP);
    pinMode(BTN_HARVEST, INPUT_PULLUP);
    pinMode(BTN_OVERRIDE, INPUT_PULLUP);

    // Init LED strip
    FastLED.addLeds<WS2812B, LED_PIN, GRB>(leds, NUM_LEDS);
    FastLED.setBrightness(120);
    showStartupAnimation();

    // Init OLED
    Wire.begin(OLED_SDA, OLED_SCL);
    if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
        showOLED("PitWall AI", "Connecting...", "", "");
    }

    // Connect WiFi
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.print("WiFi connecting");
    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 30) {
        delay(500);
        Serial.print(".");
        attempts++;
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\nWiFi connected: " + WiFi.localIP().toString());
        showOLED("PitWall AI", "WiFi OK", WiFi.localIP().toString().c_str(), "");
    } else {
        Serial.println("\nWiFi FAILED - running offline demo mode");
        showOLED("PitWall AI", "OFFLINE MODE", "No WiFi", "");
    }

    // Connect WebSocket
    webSocket.begin(WS_HOST, WS_PORT, WS_PATH);
    webSocket.onEvent(webSocketEvent);
    webSocket.setReconnectInterval(3000);

    Serial.println("Setup complete. Waiting for data...");
}

// ==================== MAIN LOOP ====================

void loop() {
    webSocket.loop();
    handleButtons();
    updateAnimations();

    // If no WebSocket connection, run demo mode
    if (!webSocket.isConnected()) {
        runOfflineDemo();
    }

    delay(10);  // ~100Hz loop
}

// ==================== WEBSOCKET HANDLER ====================

void webSocketEvent(WStype_t type, uint8_t* payload, size_t length) {
    switch (type) {
        case WStype_CONNECTED:
            Serial.println("WebSocket connected!");
            showOLED("PitWall AI", "CONNECTED", "Receiving data...", "");
            break;

        case WStype_DISCONNECTED:
            Serial.println("WebSocket disconnected");
            break;

        case WStype_TEXT:
            handleServerMessage((char*)payload);
            break;
    }
}

void handleServerMessage(const char* json) {
    // Parse JSON from server
    StaticJsonDocument<512> doc;
    DeserializationError err = deserializeJson(doc, json);
    if (err) {
        Serial.print("JSON parse error: ");
        Serial.println(err.c_str());
        return;
    }

    // Extract fields
    currentSOC = doc["soc"] | 80;
    currentAction = doc["action"] | "HOLD";
    overtakeProb = doc["p_overtake"] | 0;
    gap = doc["gap"] | 2.0;
    alert = doc["alert"] | "";
    opponentState = doc["opponent_state"] | "MEDIUM";
    lapNumber = doc["lap"] | 0;
    overrideAvailable = doc["can_override"] | false;

    // Update all outputs
    updateLEDStrip();
    updateTrafficLight();
    updateOLED();
    handleAlerts();
}

// ==================== LED STRIP (Battery SOC) ====================

void updateLEDStrip() {
    int litLEDs = (currentSOC * NUM_LEDS) / 100;

    for (int i = 0; i < NUM_LEDS; i++) {
        if (i < litLEDs) {
            // Color gradient: green (high) → yellow (mid) → red (low)
            if (currentSOC > 60) {
                leds[i] = CRGB::Green;
            } else if (currentSOC > 30) {
                leds[i] = CRGB::Yellow;
            } else {
                leds[i] = CRGB::Red;
            }
        } else {
            leds[i] = CRGB::Black;
        }
    }

    // Special animations based on action
    if (currentAction == "DEPLOY") {
        // Drain animation: pulse the last lit LED
        if (litLEDs > 0 && millis() % 200 < 100) {
            leds[litLEDs - 1] = CRGB::Black;
        }
    } else if (currentAction == "HARVEST") {
        // Fill animation: pulse the next unlit LED
        if (litLEDs < NUM_LEDS && millis() % 200 < 100) {
            leds[litLEDs] = CRGB::Blue;
        }
    } else if (currentAction == "OVERRIDE") {
        // OVERRIDE: Flash all white rapidly
        if (millis() % 100 < 50) {
            fill_solid(leds, NUM_LEDS, CRGB::White);
        } else {
            fill_solid(leds, NUM_LEDS, CRGB::Black);
        }
    }

    // Critical SOC warning: flash red
    if (currentSOC < 10) {
        if (millis() % 500 < 250) {
            fill_solid(leds, NUM_LEDS, CRGB::Red);
        } else {
            fill_solid(leds, NUM_LEDS, CRGB::Black);
        }
    }

    FastLED.show();
}

// ==================== TRAFFIC LIGHT ====================

void updateTrafficLight() {
    // Turn all off first
    digitalWrite(LED_DEPLOY, LOW);
    digitalWrite(LED_HOLD, LOW);
    digitalWrite(LED_HARVEST, LOW);

    // Light the appropriate one
    if (currentAction == "DEPLOY" || currentAction == "OVERRIDE") {
        digitalWrite(LED_DEPLOY, HIGH);   // Green = GO
    } else if (currentAction == "HOLD") {
        digitalWrite(LED_HOLD, HIGH);     // Yellow = WAIT
    } else if (currentAction == "HARVEST") {
        digitalWrite(LED_HARVEST, HIGH);  // Red = CHARGE
    }
}

// ==================== OLED DISPLAY ====================

void updateOLED() {
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);

    // Line 1: Action (large)
    display.setTextSize(2);
    display.setCursor(0, 0);
    if (currentAction == "OVERRIDE") {
        display.println("BOOST!");
    } else {
        display.println(currentAction);
    }

    // Line 2: Overtake probability
    display.setTextSize(1);
    display.setCursor(0, 20);
    display.print("OVT: ");
    display.print(overtakeProb);
    display.println("%");

    // Line 3: Gap + SOC
    display.setCursor(0, 32);
    display.print("Gap:");
    display.print(gap, 1);
    display.print("s SOC:");
    display.print(currentSOC);
    display.println("%");

    // Line 4: Opponent state
    display.setCursor(0, 44);
    display.print("Opp: ");
    display.println(opponentState);

    // Line 5: Lap
    display.setCursor(0, 56);
    display.print("Lap ");
    display.print(lapNumber);
    if (overrideAvailable) {
        display.print(" [MOM READY]");
    }

    display.display();
}

void showOLED(const char* l1, const char* l2, const char* l3, const char* l4) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);  display.println(l1);
    display.setCursor(0, 16); display.println(l2);
    display.setCursor(0, 32); display.println(l3);
    display.setCursor(0, 48); display.println(l4);
    display.display();
}

// ==================== BUZZER ALERTS ====================

void handleAlerts() {
    // Buzzer on overtake window
    if (overrideAvailable && overtakeProb > 60) {
        // Short beep pattern: beep-beep-beep
        buzzPattern(3, 80, 50);
    } else if (alert == "COUNTER_TRAP") {
        // Long warning tone
        buzzPattern(1, 500, 0);
    } else if (currentSOC < 10) {
        // Critical SOC warning
        buzzPattern(2, 200, 100);
    }
}

void buzzPattern(int beeps, int onMs, int offMs) {
    for (int i = 0; i < beeps; i++) {
        digitalWrite(BUZZER_PIN, HIGH);
        delay(onMs);
        digitalWrite(BUZZER_PIN, LOW);
        if (offMs > 0) delay(offMs);
    }
}

// ==================== BUTTONS ====================

void handleButtons() {
    unsigned long now = millis();
    if (now - lastBtnPress < DEBOUNCE_MS) return;

    if (digitalRead(BTN_DEPLOY) == LOW) {
        lastBtnPress = now;
        sendButtonPress("DEPLOY");
        Serial.println("Button: DEPLOY pressed");
    }
    else if (digitalRead(BTN_HARVEST) == LOW) {
        lastBtnPress = now;
        sendButtonPress("HARVEST");
        Serial.println("Button: HARVEST pressed");
    }
    else if (digitalRead(BTN_OVERRIDE) == LOW) {
        lastBtnPress = now;
        sendButtonPress("OVERRIDE");
        Serial.println("Button: OVERRIDE pressed");
        // Visual feedback: flash all LEDs white
        fill_solid(leds, NUM_LEDS, CRGB::White);
        FastLED.show();
        delay(100);
    }
}

void sendButtonPress(const char* action) {
    if (webSocket.isConnected()) {
        StaticJsonDocument<128> doc;
        doc["type"] = "button_press";
        doc["action"] = action;
        doc["timestamp"] = millis();

        char buffer[128];
        serializeJson(doc, buffer);
        webSocket.sendTXT(buffer);
    }
}

// ==================== ANIMATIONS ====================

void showStartupAnimation() {
    // Sweep green across LED strip
    for (int i = 0; i < NUM_LEDS; i++) {
        leds[i] = CRGB::Green;
        FastLED.show();
        delay(30);
    }
    delay(300);
    // Fade out
    for (int b = 120; b >= 0; b -= 10) {
        FastLED.setBrightness(b);
        FastLED.show();
        delay(20);
    }
    FastLED.setBrightness(120);
    fill_solid(leds, NUM_LEDS, CRGB::Black);
    FastLED.show();
}

void updateAnimations() {
    // Smooth LED animations at 30 FPS
    if (millis() - lastAnimTime < 33) return;
    lastAnimTime = millis();
    animFrame++;
}

// ==================== OFFLINE DEMO MODE ====================

void runOfflineDemo() {
    // Simulates a race locally for demo without server
    static unsigned long lastUpdate = 0;
    static int demoLap = 0;
    static int demoSOC = 80;
    static String demoAction = "HOLD";

    if (millis() - lastUpdate < 3000) return;  // Update every 3 seconds
    lastUpdate = millis();

    demoLap++;
    if (demoLap > 30) demoLap = 1;

    // Simulate energy cycling
    if (demoLap % 5 == 0) {
        demoAction = "DEPLOY";
        demoSOC -= 8;
    } else if (demoSOC < 40) {
        demoAction = "HARVEST";
        demoSOC += 5;
    } else if (demoLap % 3 == 0) {
        demoAction = "OVERRIDE";
        demoSOC -= 12;
    } else {
        demoAction = "HOLD";
        demoSOC -= 1;
    }

    demoSOC = constrain(demoSOC, 5, 95);

    // Apply to outputs
    currentSOC = demoSOC;
    currentAction = demoAction;
    overtakeProb = (demoAction == "OVERRIDE") ? 82 : random(10, 45);
    gap = 0.5 + (float)random(0, 30) / 10.0;
    lapNumber = demoLap;
    overrideAvailable = (gap < 1.0);
    opponentState = (demoLap % 4 == 0) ? "LOW_HARVEST" : "MEDIUM";

    updateLEDStrip();
    updateTrafficLight();
    updateOLED();

    if (overrideAvailable && overtakeProb > 60) {
        buzzPattern(2, 60, 40);
    }

    Serial.printf("Demo Lap %d: SOC=%d%% Action=%s Gap=%.1f OvtProb=%d%%\n",
                  demoLap, demoSOC, demoAction.c_str(), gap, overtakeProb);
}
