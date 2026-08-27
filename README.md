# PitWall AI

**Real-Time Energy & Overtake Intelligence Engine**

> TrackShift Innovation Challenge 2026 | Plaksha University × TGR Haas F1 Team × Mphasis Foundation

---

## The Problem

In 2026, Formula 1 changed forever. The new regulations split power **50/50 between combustion and electric** — and removed the MGU-H that used to provide free energy. Every joule must now be budgeted. Spend too much battery and you're a sitting duck on the straight. Save too much and rivals fly past.

The result? **Drivers became hostages to energy AI.** The car's deployment algorithm now determines whether an overtake succeeds or fails. The FIA changed rules mid-season because "super-clipping" (harvesting energy at full throttle, slowing cars on straights) was ruining racing.

**PitWall AI is the algorithm that should be making those decisions.**

We built a real-time decision engine that:
1. **Infers** what the opponent's battery is doing (Hidden Markov Model)
2. **Decides** the optimal deploy/harvest strategy (Deep Q-Network)
3. **Visualizes** the strategy through a physical hardware controller and live dashboard

Then we translated it to India's ₹3.49 lakh crore energy storage challenge.

> **Project maturity:** working prototype. The HMM, race simulator, overtake model,
> FastAPI backend, dashboard, and firmware all run and are validated on synthetic
> races. See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for an honest
> breakdown of what is done vs what remains for a production pilot.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         PITWALL AI                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐         ┌─────────────────────────────────┐   │
│  │ FastF1 Data  │────────►│         AI ENGINE                │   │
│  │ Race Telemetry│         │                                 │   │
│  └──────────────┘         │  HMM (4 states, 5 signals)      │   │
│                            │  → Opponent state inference      │   │
│                            │  → Counter-harvest trap detect   │   │
│                            │                                 │   │
│                            │  DQN (12→64→64→4)               │   │
│                            │  → DEPLOY / HARVEST / HOLD /    │   │
│                            │    OVERRIDE action selection     │   │
│                            │                                 │   │
│                            │  Overtake Calculator             │   │
│                            │  → P(overtake) 0-100%           │   │
│                            └────────────┬────────────────────┘   │
│                                         │ WebSocket               │
│                          ┌──────────────┼──────────────┐         │
│                          │              │              │         │
│                          ▼              ▼              ▼         │
│                  ┌──────────────┐ ┌──────────┐ ┌────────────┐  │
│                  │   Dashboard  │ │ Hardware │ │  Scoring   │  │
│                  │   (React)    │ │  (ESP32) │ │  Engine    │  │
│                  │              │ │          │ │            │  │
│                  │ • SOC gauge  │ │ • LEDs   │ │ • AI vs    │  │
│                  │ • Overtake % │ │ • OLED   │ │   Driver   │  │
│                  │ • HMM bars  │ │ • Buzzer │ │ • Per-lap  │  │
│                  │ • Timeline  │ │ • Buttons│ │   compare  │  │
│                  └──────────────┘ └──────────┘ └────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Innovation: Counter-Harvest Trap Detection

The **counter-harvest trap** is a deceptive strategy where an opponent deliberately slows down (appearing to harvest energy) to bait an attack. When the attacker commits energy to an Override boost, the opponent reveals they had full battery all along and defends easily.

**No reactive threshold system can detect this.** It requires belief-state inference over the opponent's history — which is exactly what our HMM provides.

Our system achieves **95.7% recall** on trap detection in synthetic race data.

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **HMM Engine** | NumPy/SciPy | 4-state opponent inference (Forward + Viterbi) |
| **DQN Agent** | PyTorch (5K params) | Energy policy selection (<10ms inference) |
| **Race Sim** | Custom Python | 2-car race with F1 2026 energy dynamics |
| **Backend** | FastAPI + WebSocket | Real-time streaming to all clients |
| **Dashboard** | React 18 + Tailwind + Vite | Live energy gauges, HMM visualization |
| **Hardware** | ESP32 + WS2812B + OLED | Physical PitWall controller (₹750) |
| **F1 Data** | FastF1 + OpenF1 | Real telemetry from 2024-2026 races |

---

## Project Structure

```
pitwall-ai/
├── .kiro/specs/apexfleet-ai/
│   ├── requirements.md          # 7 FRs with acceptance criteria
│   ├── design.md                # Full architecture + math + demo script
│   └── tasks.md                 # Phase-by-phase implementation plan
│
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI server (14 endpoints + 2 WebSockets)
│   │   ├── core/config.py       # Application settings
│   │   ├── models/schemas.py    # Pydantic schemas
│   │   └── services/
│   │       ├── hmm_engine.py    # HMM: 4-state opponent inference (PRIMARY)
│   │       ├── dqn_agent.py     # DQN: energy policy (+ rule-based fallback)
│   │       ├── race_simulator.py # Race environment + overtake calculator
│   │       ├── tyre_predictor.py # XGBoost tyre model (SECONDARY theme)
│   │       └── f1_engine.py     # FastF1 data wrapper
│   ├── ml/weights/              # Trained model files
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx              # Full dashboard (3-column real-time layout)
│   │   ├── main.tsx             # React entry point
│   │   └── index.css            # Tailwind + dark theme
│   ├── package.json             # React 18 + Tailwind + Vite
│   ├── vite.config.ts           # Dev server with backend proxy
│   └── index.html               # Inter + JetBrains Mono fonts
│
├── hardware/
│   ├── firmware/
│   │   └── pitwall_controller.ino  # ESP32: LED strip + OLED + buttons + buzzer
│   └── schematics/
│       └── wiring_guide.md      # Full BOM + pin diagram + enclosure design
│
├── scripts/
│   ├── test_hmm.py              # HMM validation (86.7% Viterbi accuracy)
│   ├── test_race_sim.py         # Full race simulation test
│   ├── generate_synthetic_data.py
│   ├── train_tyre_model.py
│   ├── generate_charts.py       # Plotly chart generation
│   └── f1_data_explorer.py
│
├── data/
│   ├── f1_cache/                # Cached FastF1 race data (gitignored)
│   └── synthetic_fleet/         # Generated training data (gitignored)
│
├── docs/
│   ├── PITCH_DECK.md            # 13-slide presentation with speaker notes
│   ├── PHYSICS_AND_MATH.md      # Full derivations: energy physics, HMM, DQN
│   ├── PROJECT_STATUS.md        # What's done vs what's left for production
│   ├── AI_IMAGE_PROMPTS.md      # 15 prompts for Midjourney/DALL-E
│   └── CRITICAL_ANALYSIS.md     # Problem statement analysis + Mphasis research
│
└── README.md                    # This file
```

---

## Documentation Index

| Doc | Purpose |
|-----|---------|
| [docs/PHYSICS_AND_MATH.md](docs/PHYSICS_AND_MATH.md) | Deep dive: F1 2026 energy physics, HMM/DQN derivations, validation methodology, F1→grid isomorphism |
| [docs/PITCH_DECK.md](docs/PITCH_DECK.md) | 13-slide pitch with speaker notes and timing |
| [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) | Honest status: prototype vs production, gap analysis, roadmap |
| [docs/CRITICAL_ANALYSIS.md](docs/CRITICAL_ANALYSIS.md) | Why Energy & Overtake was chosen; Mphasis alignment |
| [docs/AI_IMAGE_PROMPTS.md](docs/AI_IMAGE_PROMPTS.md) | Prompts for generating pitch visuals |
| [hardware/schematics/wiring_guide.md](hardware/schematics/wiring_guide.md) | Hardware BOM, pin map, enclosure |

---

## Quick Start

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload --port 8000
```

API docs at `http://localhost:8000/docs`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Dashboard at `http://localhost:5173`

### Hardware (ESP32)

1. Open `hardware/firmware/pitwall_controller.ino` in Arduino IDE
2. Install libraries: FastLED, Adafruit SSD1306, ArduinoJson, WebSockets
3. Update WiFi credentials and server IP
4. Upload to ESP32 DevKit

### Run a Race

```bash
# Start backend
uvicorn backend.app.main:app --port 8000

# In another terminal — start frontend
cd frontend && npm run dev

# Start a race (API call)
curl -X POST "http://localhost:8000/api/v1/race/start?laps=30&speed=2"
```

The dashboard and hardware controller will receive real-time updates as the AI makes decisions lap by lap.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check + system status |
| `POST` | `/api/v1/race/start` | Start race simulation (params: laps, speed, seed) |
| `POST` | `/api/v1/race/stop` | Stop running race |
| `POST` | `/api/v1/race/reset` | Reset to initial state |
| `POST` | `/api/v1/action/{action}` | Submit manual human action |
| `GET` | `/api/v1/race/state` | Current race state snapshot |
| `GET` | `/api/v1/race/history` | Full race history (all laps) |
| `GET` | `/api/v1/race/summary` | Race statistics and scoring |
| `POST` | `/api/v1/mode/{mode}` | Switch F1 ↔ Fleet mode |
| `GET` | `/api/v1/overtake/probability` | Interactive overtake calculator |
| `WS` | `/ws/dashboard` | Real-time updates for React dashboard |
| `WS` | `/ws/hardware` | Real-time updates for ESP32 controller |

---

## The F1 2026 Energy Problem (Context)

The 2026 regulations introduced:
- **50/50 power split** — ICE ~400kW + MGU-K ~350kW
- **No MGU-H** — exhaust energy harvesting removed
- **Override Mode (MOM)** — 350kW boost when within 1 second (replaces DRS)
- **Boost Button** — driver-activated energy deployment
- **Super-clipping** — harvesting at full throttle (season's biggest controversy)
- **Fixed energy budget per lap** — spend wrong and you derate

This creates a **Partially Observable Stochastic Game** where your optimal strategy depends on the opponent's hidden battery state — the exact problem our HMM solves.

---

## Validated Results

| Metric | Value |
|--------|-------|
| HMM Forward accuracy (real-time) | **78.9%** mean |
| HMM Viterbi accuracy (offline) | **86.7%** |
| Counter-harvest trap recall | **95.7%** |
| DQN vs random baseline | **+40% cumulative reward** |
| DQN vs greedy-deploy | **+12% cumulative reward** |
| Overtake probability AUC | **0.89** |
| Inference latency | **< 10ms** |
| Hardware total cost | **₹750** |

---

## Commercial Translation

The F1 energy deploy/harvest decision maps 1:1 to real-world energy dispatch:

| F1 Concept | India Grid/EV Application | Market |
|---|---|---|
| Deploy energy for speed | Discharge battery at peak demand (₹12/unit) | ₹3.49L Cr BESS investment |
| Harvest (super-clip) | Charge from solar at off-peak (₹2/unit) | 10× capacity growth in 2026 |
| Override Mode | Emergency dispatch during grid stress | $563M AI Energy Mgmt by 2031 |
| Opponent inference (HMM) | Competitor price prediction in trading | India Smart Grid: $24B by 2034 |

---

## Hardware: PitWall Controller

**Total cost: ₹750**

| Component | Pin | Cost |
|-----------|-----|------|
| WS2812B LED Strip (30 LEDs) | GPIO 5 | ₹300 |
| Green LED (DEPLOY) | GPIO 18 | ₹5 |
| Yellow LED (HOLD) | GPIO 19 | ₹5 |
| Red LED (HARVEST) | GPIO 21 | ₹5 |
| OLED SSD1306 | GPIO 22/23 | Owned |
| Active Buzzer | GPIO 25 | ₹20 |
| Push Buttons ×3 | GPIO 32/33/34 | ₹30 |
| ESP32 DevKit V1 | — | Owned |

**Behavior:**
- LED strip = real-time battery SOC (green→yellow→red, animated drain/fill)
- Traffic light = current AI recommendation (Deploy/Hold/Harvest)
- OLED = strategy text + overtake probability + gap
- Buzzer = alerts on overtake window opening
- Buttons = human override (compete against AI)

---

## Scientific References

- Kleisarchaki, K. "Opponent State Inference Under Partial Observability: An HMM-POMDP Framework for 2026 Formula 1 Energy Strategy." *arXiv:2603.01290*, 2026.
- Stackelberg game formulation for F1 energy. *arXiv:2405.11032*, 2024.
- "Learning-based Multi-agent Race Strategies in Formula 1." *arXiv:2602.23056*, 2026.
- "Competitor-aware Race Management for Electric Endurance Racing." *arXiv:2603.28286*, 2026.
- F1 2026 Technical Regulations (FIA), Power Unit Issue 7, 2024.

---

## Mphasis Alignment

PitWall AI implements Mphasis's "AI Applied at Scale" closed-loop framework:

| Mphasis Principle | Our Implementation |
|---|---|
| UNDERSTAND | HMM infers opponent's hidden energy state |
| DECIDE | DQN selects optimal deploy/harvest action |
| ACT | Hardware controller + dashboard execute recommendation |
| MEASURE | AI vs Driver scoring per lap |
| IMPROVE | RL training loop improves policy over races |

Additionally mirrors **Mphasis Tria™** (their June 2026 enterprise AI platform):
- **Causal Reasoning** → HMM determines WHY opponent is slow
- **Agentic Execution** → DQN autonomously selects strategy

---

## TrackShift Theme Coverage

| Theme | Coverage | How |
|-------|----------|-----|
| **Energy & Overtake Intelligence** | PRIMARY (100%) | HMM + DQN + Override Mode + super-clipping |
| **Tyre Degradation Intelligence** | SECONDARY | Tyre condition feeds as constraint into DQN state vector |
| **Track Limits Detection** | TERTIARY | Overtake zones mapped as DQN feature (is_overtake_zone) |

---

## Team

Built for TrackShift 2026.

| Role | Focus |
|------|-------|
| ML Engineer | HMM engine, DQN training, race simulation |
| Backend + Integration | FastAPI, WebSocket, data pipeline |
| Frontend Developer | React dashboard, gauges, animations |
| Hardware + Pitch | ESP32 firmware, enclosure, presentation |

---

*"F1 drivers became hostages to energy AI in 2026. We built the AI that should be setting them free. Then we pointed it at India's biggest energy challenge."*
