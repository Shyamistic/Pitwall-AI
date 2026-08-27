# PitWall AI — Hardware Wiring Guide

## Components List (Total: ~₹750-900)

| # | Component | Qty | Approx Cost (INR) | Source |
|---|-----------|-----|-------------------|--------|
| 1 | ESP32 DevKit V1 | 1 | ₹0 (owned) | — |
| 2 | WS2812B LED Strip (30 LEDs, 1m) | 1 | ₹250-400 | Robocraze/Amazon |
| 3 | SSD1306 OLED 0.96" (I2C) | 1 | ₹0 (owned) | — |
| 4 | Green LED (5mm) | 1 | ₹5 | — |
| 5 | Yellow LED (5mm) | 1 | ₹5 | — |
| 6 | Red LED (5mm) | 1 | ₹5 | — |
| 7 | Active Buzzer (5V) | 1 | ₹20 | Robocraze |
| 8 | Push Buttons (12mm) | 3 | ₹30 | — |
| 9 | 330Ω Resistors | 3 | ₹5 | For LEDs |
| 10 | 1000µF Capacitor | 1 | ₹10 | For LED strip power |
| 11 | 470Ω Resistor | 1 | ₹2 | LED strip data line |
| 12 | Jumper Wires | ~20 | ₹50 | — |
| 13 | Breadboard (full-size) | 1 | ₹100 | — |
| 14 | USB Cable (power) | 1 | ₹0 (owned) | — |
| **TOTAL** | | | **~₹480-730** | |

## Wiring Diagram

```
                    ESP32 DevKit V1
                   ┌──────────────┐
                   │              │
    WS2812B Data ──│ GPIO 5      │── GPIO 18 → 330Ω → Green LED (DEPLOY)
                   │              │
    OLED SDA ──────│ GPIO 22     │── GPIO 19 → 330Ω → Yellow LED (HOLD)
    OLED SCL ──────│ GPIO 23     │── GPIO 21 → 330Ω → Red LED (HARVEST)
                   │              │
    Buzzer + ──────│ GPIO 25     │── GPIO 32 ← Button 1 (DEPLOY) ← GND
                   │              │── GPIO 33 ← Button 2 (HARVEST) ← GND
                   │              │── GPIO 34 ← Button 3 (OVERRIDE) ← GND
                   │              │
                   │ 5V ─────────│───┐
                   │ GND ────────│───┤
                   └──────────────┘   │
                                      │
                                      ▼
                        ┌─────────────────────────┐
                        │  WS2812B LED Strip      │
                        │  (30 LEDs)              │
                        │                         │
                        │  5V ← ESP32 5V (via cap)│
                        │  GND ← ESP32 GND        │
                        │  DIN ← 470Ω ← GPIO 5   │
                        └─────────────────────────┘
```

## Important Notes

1. **LED Strip Power:** The WS2812B draws up to 60mA per LED at full white. With 30 LEDs, that's 1.8A max. For the demo (partial brightness, not all white), USB power should suffice. Add 1000µF capacitor between 5V and GND near the strip.

2. **Button Wiring:** Buttons use INPUT_PULLUP, so wire between GPIO and GND (no external pullup resistor needed).

3. **OLED:** Standard I2C connection. Address 0x3C. If address conflicts, try 0x3D.

4. **Buzzer:** Active buzzer (not passive). Directly driven from GPIO 25. If buzzer draws >20mA, add a transistor (2N2222).

5. **Power:** Entire setup runs from USB. No external power supply needed for the demo.

## Arduino IDE Setup

1. Board: "ESP32 Dev Module"
2. Libraries to install:
   - FastLED (for WS2812B)
   - Adafruit SSD1306 + Adafruit GFX (for OLED)
   - ArduinoJson (for parsing server messages)
   - WebSockets (by Markus Sattler, for WebSocket client)
3. Upload speed: 921600
4. Flash size: 4MB

## Physical Enclosure Ideas

For the hackathon demo, build a "Pit Wall Console" enclosure:

```
┌─────────────────────────────────────────────────┐
│  ═══ PITWALL AI ═══                             │
│                                                 │
│  ┌─────────────────────────────────────────┐    │
│  │  ████████████████████░░░░░░░░░░░       │    │  ← LED Strip (SOC)
│  └─────────────────────────────────────────┘    │
│                                                 │
│     (●)          (●)          (●)               │  ← Traffic Light LEDs
│    GREEN        YELLOW         RED              │
│    DEPLOY        HOLD        HARVEST            │
│                                                 │
│  ┌─────────────────┐                           │
│  │  ⚡ DEPLOY      │                           │  ← OLED Display
│  │  OVT: 78%      │                           │
│  │  Gap:0.8s SOC:72%│                          │
│  │  Opp: LOW_HARVEST│                          │
│  └─────────────────┘                           │
│                                                 │
│   [DEPLOY]    [HARVEST]    [OVERRIDE]           │  ← Buttons
│                                                 │
│            🔊 (buzzer inside)                   │
└─────────────────────────────────────────────────┘
```

Materials for enclosure:
- Cardboard box (Amazon delivery box works)
- Black spray paint or construction paper
- White sticker labels for button text
- Hot glue for mounting components
- Total: ₹50-100 extra
